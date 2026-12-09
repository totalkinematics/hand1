"""Hand-tracking retargeting: 21 MediaPipe-format landmarks to hand1 joint angles.

Landmark order is MediaPipe Hands: 0 wrist; 1-4 thumb CMC, MCP, IP, tip; 5-8 index MCP,
PIP, DIP, tip; 9-12 middle; 13-16 ring; 17-20 pinky. Input is a (21, 3) array in any
frame and at any scale (camera or normalised image coordinates) for a RIGHT hand. Mirror
x for a left hand.

Method (docs/decisions.md D6, A1):
1. Palm fit. A similarity transform (Umeyama) maps the wrist and the four knuckles onto
   the model's, giving the landmarks in the hand frame. The model knuckles move with MCP
   abduction, so the fit and the abductions are solved in turn until they agree.
2. Fingers, analytically. The proximal bone direction gives MCP flexion and abduction
   (minus the resting fan, decisions M6). The signed bend at the PIP and DIP gives the
   coupled PIP angle (the DIP follows it through the coupler link, about 0.7 x PIP).
3. Thumb, by least squares. J13-J15 are fitted so the forward-kinematics bone directions
   match the landmark bone directions, within the joint limits.
4. The wrist and forearm roll (J16-J18) cannot be seen from hand landmarks alone, so they
   keep the caller's base values.
Only bone directions are used, so the user's hand size and proportions do not matter.
The output is always 18 finite angles clamped to the joint limits. Bad input raises
ValueError and the caller keeps its last pose.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Iterator, Mapping

import numpy as np
from scipy.optimize import least_squares

from cad import kinematics as K
from cad import parameters as P
from cad.coupler import linkage
from cad.palm import abd_point

THUMB_IDS = (1, 2, 3, 4)
FINGER_IDS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
PALM_IDS = (0, 5, 9, 13, 17)  # wrist, then the knuckles in P.FINGER_NAMES order
ARM_JOINTS = ("wrist_pitch", "wrist_yaw", "forearm_roll")
THUMB_JOINTS = ("thumb_cmc_rot", "thumb_cmc_abd", "thumb_mcp_flex")


def hand_joints() -> tuple[str, ...]:
    """Non-arm joints in live cad.parameters.JOINTS order."""
    return tuple(n for n in K.joint_names() if n not in ARM_JOINTS)


def _joint(name: str):
    for j in P.JOINTS:
        if j.name == name:
            return j
    raise KeyError(name)
PALM_ITERS, PALM_TOL_DEG = 8, 1e-4
_PALM_RANK_RATIO = 0.02  # minimum S[1]/S[0] ratio for non-collinear 3D palm alignment (CARBON-R17-1, OPUS-R18-1)
_MAX_CAMERA_INDEX = 0x7FFFFFFF  # C signed 32-bit int passed to cv2.VideoCapture (CARBON-R17-2)
MIN_COS_FLEX = 0.2  # above about 78 deg of MCP flexion, abduction is not observable
THUMB_START_FRACS = (1.0 / 6.0, 0.5, 5.0 / 6.0)  # J13 start fractions across live [lo, hi] (15, 45, 75 deg for [0, 90])
_ABD_POINTS = {f: np.asarray(abd_point(f), dtype=float) for f in P.FINGER_NAMES}
_THUMB_YOKE_U = K.PLACE_YOKE[:3, 1].copy()
_THUMB_YOKE_W = K.PLACE_YOKE[:3, 2].copy()
_THUMB_LINK = linkage("thumb")


def _as_landmarks(landmarks) -> np.ndarray:
    try:
        lm = np.asarray(landmarks, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid landmarks: {exc}") from exc
    if lm.shape != (21, 3):
        raise ValueError(f"expected (21, 3) landmarks, got {lm.shape}")
    if not np.all(np.isfinite(lm)):
        raise ValueError("landmarks contain NaN or inf")
    return lm


def _unit(v: np.ndarray) -> np.ndarray:
    if not np.all(np.isfinite(v)):
        raise ValueError("non-finite landmark vector")
    with np.errstate(over="ignore", invalid="ignore"):
        n = float(np.linalg.norm(v))
        if not (math.isfinite(n) and n > 1e-12):
            raise ValueError("two landmarks coincide or overflow")
        out = v / n
    if not np.all(np.isfinite(out)):
        raise ValueError("non-finite unit landmark vector")
    return out


def _unit_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("non-finite landmark vector")
    with np.errstate(over="ignore", invalid="ignore"):
        diff = b - a
    return _unit(diff)


def _signed_angle(a: np.ndarray, b: np.ndarray, axis: np.ndarray) -> float:
    """Angle from unit vector a to unit vector b, positive about `axis` (degrees)."""
    return math.degrees(math.atan2(float(np.dot(np.cross(a, b), axis)), float(np.dot(a, b))))


def landmarks_from_pose(
    q: Mapping[str, float] | None = None,
    *,
    scale: float = 1.0,
    rotation: np.ndarray | None = None,
    offset: np.ndarray | None = None,
) -> np.ndarray:
    """Synthetic MediaPipe-format landmarks of the model hand at pose q (wrist and roll
    ignored), optionally scaled, rotated and moved into a camera frame."""
    a = K.resolve(q)
    by_name = {j.name: j for j in P.JOINTS}
    for n in ARM_JOINTS:
        if n in by_name:
            j = by_name[n]
            a[n] = min(max(0.0, j.lo), j.hi)
    sk = K.skeleton(a)
    pts = np.zeros((21, 3))
    pts[list(THUMB_IDS)] = sk["thumb"][1:5]
    for f, ids in FINGER_IDS.items():
        pts[list(ids)] = sk[f][1:5]
    R = np.eye(3) if rotation is None else np.asarray(rotation, float)
    t = np.zeros(3) if offset is None else np.asarray(offset, float)
    return scale * pts @ R.T + t


def similarity(src, dst) -> tuple[float, np.ndarray, np.ndarray]:
    """Scale s, rotation R and offset t with dst ~= s R src + t (Umeyama, 1991)."""
    try:
        src_a = np.asarray(src, dtype=float)
        dst_a = np.asarray(dst, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid palm landmarks: {exc}") from exc
    if src_a.ndim != 2 or src_a.shape[1] != 3 or src_a.shape != dst_a.shape or src_a.shape[0] < 3:
        raise ValueError(f"expected matching (N, 3) landmarks with N >= 3, got {src_a.shape} and {dst_a.shape}")
    if not (np.all(np.isfinite(src_a)) and np.all(np.isfinite(dst_a))):
        raise ValueError("non-finite palm landmarks")
    with np.errstate(over="ignore", invalid="ignore"):
        mu_s, mu_d = src_a.mean(0), dst_a.mean(0)
        if not (np.all(np.isfinite(mu_s)) and np.all(np.isfinite(mu_d))):
            raise ValueError("overflowing palm landmarks")
        xs, xd = src_a - mu_s, dst_a - mu_d
        if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(xd))):
            raise ValueError("overflowing palm landmarks")
        var = float((xs**2).sum()) / len(src_a)
        var_d = float((xd**2).sum()) / len(dst_a)
        if not (math.isfinite(var) and var > 1e-18 and math.isfinite(var_d) and var_d > 1e-18):
            raise ValueError("palm landmarks are degenerate")
        cov = xd.T @ xs / len(src_a)
        if not np.all(np.isfinite(cov)):
            raise ValueError("overflowing palm covariance")
        try:
            s_xs = np.linalg.svd(xs, compute_uv=False)
            s_xd = np.linalg.svd(xd, compute_uv=False)
            U, S, Vt = np.linalg.svd(cov)
        except np.linalg.LinAlgError as exc:
            raise ValueError("palm SVD failed to converge") from exc
        if (
            not (np.all(np.isfinite(s_xs)) and s_xs[0] > 0.0 and s_xs[1] > _PALM_RANK_RATIO * s_xs[0])
            or not (np.all(np.isfinite(s_xd)) and s_xd[0] > 0.0 and s_xd[1] > _PALM_RANK_RATIO * s_xd[0])
            or not (np.all(np.isfinite(S)) and S[0] > 0.0 and S[1] > _PALM_RANK_RATIO * S[0])
        ):
            raise ValueError("palm landmarks are collinear or degenerate")
        D = np.eye(3)
        if np.linalg.det(U) * np.linalg.det(Vt) < 0:
            D[2, 2] = -1.0
        R = U @ D @ Vt
        s = float(np.trace(np.diag(S) @ D)) / var
        if not (math.isfinite(s) and s > 1e-12):
            raise ValueError("palm landmarks give no scale")
        t = mu_d - s * R @ mu_s
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
        raise ValueError("non-finite palm similarity transform")
    return s, R, t


def _palm_model(abd: Mapping[str, float]) -> np.ndarray:
    pts = [np.zeros(3)]
    for f in P.FINGER_NAMES:
        phi = math.radians(P.FINGER_FAN_DEG[f] + float(abd.get(f"{f}_mcp_abd", 0.0)))
        pts.append(_ABD_POINTS[f] + np.array([math.sin(phi), 0.0, math.cos(phi)]) * P.KNUCKLE_ABD_TO_FLEX)
    return np.array(pts)


def _finger_angles(f: str, pts: np.ndarray, abd_deg: float = 0.0) -> tuple[float, float | None, float]:
    """(MCP flex, MCP abduction or None if unobservable, PIP flex) in degrees.

    Uses the resolved anatomical finger plane (FINGER_FAN_DEG[f] + abd_deg) to project flexion
    and build the flexion axis so high MCP flexion (>78 deg or past 90 deg) never suffers a
    180-degree gimbal-lock axis flip (Audit 2026-12-07, hand1-firmware-app-2)."""
    mcp, pip, dip, tip = (pts[i] for i in FINGER_IDS[f])
    b1, b2, b3 = _unit_diff(mcp, pip), _unit_diff(pip, dip), _unit_diff(dip, tip)
    j_abd = _joint(f"{f}_mcp_abd")
    abd_clamped = min(max(float(abd_deg), j_abd.lo), j_abd.hi)
    phi = math.radians(P.FINGER_FAN_DEG[f] + abd_clamped)
    fwd = float(b1[0]) * math.sin(phi) + float(b1[2]) * math.cos(phi)
    if fwd > MIN_COS_FLEX:
        theta = math.atan2(float(b1[0]), float(b1[2]))
        abd: float | None = math.degrees(theta) - P.FINGER_FAN_DEG[f]
        abd_clamped = min(max(abd, j_abd.lo), j_abd.hi)
        phi = math.radians(P.FINGER_FAN_DEG[f] + abd_clamped)
        fwd = float(b1[0]) * math.sin(phi) + float(b1[2]) * math.cos(phi)
    else:
        abd = None
    flex = math.degrees(math.atan2(float(-b1[1]), fwd))
    axis = np.array([math.cos(phi), 0.0, -math.sin(phi)])  # finger flex axis in the hand frame
    # Two readings of the PIP: the joint itself, and the DIP taken back through the coupler link (decisions M5).
    bend = 0.5 * (_signed_angle(b1, b2, axis) + linkage(f).driving(_signed_angle(b2, b3, axis)))
    return flex, abd, bend


def to_hand_frame(landmarks, start: Mapping[str, float] | None = None) -> tuple[np.ndarray, dict[str, float]]:
    """Landmarks in the hand frame, and the MCP abductions used for the palm fit. An abduction the landmarks cannot show
    (its finger flexed past about 78 degrees) keeps its value from `start`, or 0 (review 2026-12-02, M18)."""
    lm = _as_landmarks(landmarks)
    base = K.clamp(start) if start is not None else K.clamp({})
    abd = {f"{f}_mcp_abd": base[f"{f}_mcp_abd"] for f in P.FINGER_NAMES}
    pts = lm
    for _ in range(PALM_ITERS):
        s, R, t = similarity(lm[list(PALM_IDS)], _palm_model(abd))
        with np.errstate(over="ignore", invalid="ignore"):
            pts = s * lm @ R.T + t
        if not np.all(np.isfinite(pts)):
            raise ValueError("overflowing transformed landmarks")
        new = dict(abd)
        for f in P.FINGER_NAMES:
            a = _finger_angles(f, pts, abd[f"{f}_mcp_abd"])[1]
            if a is not None:
                j = _joint(f"{f}_mcp_abd")
                new[j.name] = min(max(a, j.lo), j.hi)
        done = max(abs(new[k] - abd[k]) for k in abd) < PALM_TOL_DEG
        abd = new
        if done:
            break
    return pts, abd


def _thumb_bone_dirs(j13: float, j14: float, j15: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Direct 3-link thumb bone unit directions in the hand frame, matching cad.kinematics.skeleton
    without recomputing the fingers or arm (Audit 2026-12-07, hand1-firmware-app-12)."""
    r13 = math.radians(-j13)
    c13, s13 = math.cos(r13), math.sin(r13)
    ux = c13 * _THUMB_YOKE_U[0] - s13 * _THUMB_YOKE_U[1]
    uy = s13 * _THUMB_YOKE_U[0] + c13 * _THUMB_YOKE_U[1]
    uz = _THUMB_YOKE_U[2]
    wx = c13 * _THUMB_YOKE_W[0] - s13 * _THUMB_YOKE_W[1]
    wy = s13 * _THUMB_YOKE_W[0] + c13 * _THUMB_YOKE_W[1]
    wz = _THUMB_YOKE_W[2]

    cmc = P.THUMB_YOKE_DEG - P.THUMB_SPLAY_MIN_DEG - j14
    ip = _THUMB_LINK.dip(min(max(j15, 0.0), _THUMB_LINK.hi))
    a1 = math.radians(cmc)
    a2 = math.radians(cmc + j15)
    a3 = math.radians(cmc + j15 + ip)
    s1, c1 = math.sin(a1), math.cos(a1)
    s2, c2 = math.sin(a2), math.cos(a2)
    s3, c3 = math.sin(a3), math.cos(a3)
    return (
        np.array([-s1 * ux + c1 * wx, -s1 * uy + c1 * wy, -s1 * uz + c1 * wz]),
        np.array([-s2 * ux + c2 * wx, -s2 * uy + c2 * wy, -s2 * uz + c2 * wz]),
        np.array([-s3 * ux + c3 * wx, -s3 * uy + c3 * wy, -s3 * uz + c3 * wz]),
    )


def _fit_thumb(pts: np.ndarray) -> dict[str, float]:
    t0, t1, t2 = (_unit_diff(pts[a], pts[b]) for a, b in zip(THUMB_IDS, THUMB_IDS[1:]))
    lims = [_joint(n) for n in THUMB_JOINTS]
    lo, hi = [j.lo for j in lims], [j.hi for j in lims]

    def resid(x: np.ndarray) -> np.ndarray:
        m0, m1, m2 = _thumb_bone_dirs(float(x[0]), float(x[1]), float(x[2]))
        return np.array(
            [
                m0[0] - t0[0], m0[1] - t0[1], m0[2] - t0[2],
                m1[0] - t1[0], m1[1] - t1[1], m1[2] - t1[2],
                m2[0] - t2[0], m2[1] - t2[1], m2[2] - t2[2],
            ]
        )

    best = None
    mid1 = min(max(lo[1] + 0.5 * (hi[1] - lo[1]), lo[1]), hi[1])
    mid2 = min(max(lo[2] + 0.5 * (hi[2] - lo[2]), lo[2]), hi[2])
    for frac in THUMB_START_FRACS:
        j13 = min(max(lo[0] + frac * (hi[0] - lo[0]), lo[0]), hi[0])
        x0 = [j13, mid1, mid2]
        r = least_squares(resid, x0, bounds=(lo, hi), xtol=1e-10, ftol=1e-10)
        if best is None or r.cost < best.cost:
            best = r
    return dict(zip(THUMB_JOINTS, (float(v) for v in best.x)))


def retarget(landmarks, base: Mapping[str, float] | None = None) -> dict[str, float]:
    """18 joint angles for one frame of landmarks. Joints the landmarks cannot show
    (J16-J18) keep their value from `base`, or home."""
    lm = _as_landmarks(landmarks)
    out = K.clamp(base) if base is not None else K.clamp({})
    pts, abd = to_hand_frame(lm, out)
    out.update(abd)
    for f in P.FINGER_NAMES:
        flex, _, bend = _finger_angles(f, pts, abd[f"{f}_mcp_abd"])
        out[f"{f}_mcp_flex"] = flex
        out[f"{f}_pip_flex"] = bend
    out.update(_fit_thumb(pts))
    q = K.clamp(out)
    if not all(math.isfinite(v) for v in q.values()):
        raise ValueError("retargeting produced a non-finite angle")
    return q


class TeleopFilter:
    """Stateful EMA smoother and single-frame outlier/handedness-flip rejector for webcam teleop
    (Audit 2026-12-07, hand1-firmware-app-12). Stateless `retarget()` stays exact for tests."""

    def __init__(self, alpha: float = 0.4, outlier_deg: float = 45.0, confirm_frames: int = 2) -> None:
        alpha_f = K.real_degrees("alpha", alpha)
        if not (0.0 < alpha_f <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {K._preview(alpha)}")
        outlier_f = K.real_degrees("outlier_deg", outlier_deg)
        if not (outlier_f > 0.0):
            raise ValueError(f"outlier_deg must be positive and finite, got {K._preview(outlier_deg)}")
        if isinstance(confirm_frames, bool) or not isinstance(confirm_frames, int) or confirm_frames < 1:
            raise ValueError(f"confirm_frames must be an integer >= 1, got {K._preview(confirm_frames)}")
        self.alpha = alpha_f
        self.outlier_deg = outlier_f
        self.confirm_frames = confirm_frames
        self._state: dict[str, float] | None = None
        self._last_raw: dict[str, float] | None = None
        self._pending: dict[str, float] | None = None
        self._pending_count = 0

    def reset(self, seed: Mapping[str, float] | None = None) -> None:
        """Reset filter state; when `seed` is given (e.g., the live commanded pose), seed
        `_state` and `_last_raw` so a single-frame glitch on the very first frame after reset
        is rejected just like frame 2+ (OPUS-4)."""
        if seed is None:
            self._state = None
            self._last_raw = None
        else:
            q = K.clamp(seed)
            self._state = dict(q)
            self._last_raw = dict(q)
        self._pending = None
        self._pending_count = 0

    def update(self, pose: Mapping[str, float]) -> dict[str, float]:
        q = K.clamp(pose)
        if self._state is None or self._last_raw is None:
            self._state = dict(q)
            self._last_raw = dict(q)
            self._pending = None
            self._pending_count = 0
            return dict(self._state)
        # Compare against the last accepted raw input (not the lagging EMA _state) so smooth fast
        # ramps (25-35 deg/frame) and confirmed step transitions converge monotonically without
        # false staircase stalls while single-frame glitches are still rejected (NEON-5, CARBON-R1-3).
        hand_names = hand_joints()
        jump = max((abs(q[n] - self._last_raw[n]) for n in hand_names), default=0.0)
        if jump > self.outlier_deg and self.confirm_frames > 1:
            if (
                self._pending is not None
                and max((abs(q[n] - self._pending[n]) for n in hand_names), default=0.0) <= self.outlier_deg
            ):
                self._pending_count += 1
            else:
                self._pending = dict(q)
                self._pending_count = 1
            if self._pending_count < self.confirm_frames:
                held = dict(self._state)
                for n in ARM_JOINTS:
                    if n in q:
                        held[n] = q[n]
                return held
        self._last_raw = dict(q)
        self._pending = None
        self._pending_count = 0
        for n in hand_names:
            self._state[n] = self._state[n] + self.alpha * (q[n] - self._state[n])
        for n in ARM_JOINTS:
            if n in q:
                self._state[n] = q[n]
        self._state = K.clamp(self._state)
        return dict(self._state)


def hand_from_result(res) -> np.ndarray | None:
    """The first hand in a MediaPipe Hands result as 21 landmarks of a right hand, or None.

    It takes the world landmarks, in metres and the same scale on every axis: the image landmarks are fractions of the
    image's width and height, which stretches one axis against the other on any frame that is not square. Their axes
    (x right, y down, z away from the camera) are right-handed, so a right hand stays a right hand. MediaPipe names the
    hand as if the frame were mirrored, so on a webcam frame its "Right" is the operator's left hand: that one is
    mirrored into a right hand, which the right-hand model can fit (review 2026-12-02, M18)."""
    world = getattr(res, "multi_hand_world_landmarks", None)
    if not world:
        return None
    landmarks = getattr(world[0], "landmark", None)
    if not landmarks or len(landmarks) != 21:
        return None
    pts = np.array([[p.x, p.y, p.z] for p in landmarks], dtype=float)
    if pts.shape != (21, 3):
        return None
    handedness = getattr(res, "multi_handedness", None)
    if handedness:
        classification = getattr(handedness[0], "classification", None)
        if classification and getattr(classification[0], "label", None) == "Right":
            pts[:, 0] = -pts[:, 0]
    return pts


def _camera_landmarks_iter(camera: int, stop: threading.Event | None) -> Iterator[np.ndarray]:
    if stop is not None and stop.is_set():
        return
    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError("webcam teleoperation needs: uv pip install opencv-python mediapipe") from exc
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"camera {camera} did not open")
    try:
        with mp.solutions.hands.Hands(max_num_hands=1) as hands:
            while not (stop is not None and stop.is_set()):
                if not cap.isOpened():
                    if stop is not None and stop.is_set():
                        break
                    raise RuntimeError(f"camera {camera} disconnected")
                ok, frame = cap.read()
                if stop is not None and stop.is_set():
                    break
                if not ok or frame is None:
                    raise RuntimeError(f"camera {camera} disconnected / failed to read frame")
                pts = hand_from_result(hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                if stop is not None and stop.is_set():
                    break
                if pts is not None:
                    yield pts
    finally:
        cap.release()


def camera_landmarks(camera: int = 0, stop: threading.Event | None = None) -> Iterator[np.ndarray]:
    """Yield right-hand landmarks from a webcam (hand_from_result). Needs the optional `opencv-python` and
    `mediapipe` packages (decisions D6); they are not project dependencies. Checks `stop` on every frame so
    VideoCapture.release() runs promptly even when no hand is detected (Audit 2026-12-07, hand1-firmware-app-4)."""
    if isinstance(camera, bool) or not isinstance(camera, int) or not (0 <= camera <= _MAX_CAMERA_INDEX):
        raise ValueError(f"camera must be an integer in 0..{_MAX_CAMERA_INDEX}, got {K._preview(camera)}")
    return _camera_landmarks_iter(camera, stop)
