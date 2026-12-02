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
from collections.abc import Iterator, Mapping

import numpy as np
from scipy.optimize import least_squares

from cad import kinematics as K
from cad import parameters as P
from cad.coupler import linkage

THUMB_IDS = (1, 2, 3, 4)
FINGER_IDS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
PALM_IDS = (0, 5, 9, 13, 17)  # wrist, then the knuckles in P.FINGER_NAMES order
ARM_JOINTS = ("wrist_pitch", "wrist_yaw", "forearm_roll")
THUMB_JOINTS = ("thumb_cmc_rot", "thumb_cmc_abd", "thumb_mcp_flex")
PALM_ITERS, PALM_TOL_DEG = 8, 1e-4
MIN_COS_FLEX = 0.2  # above about 78 deg of MCP flexion, abduction is not observable
THUMB_STARTS = (15.0, 45.0, 75.0)  # J13 initial guesses for the least-squares fit


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if not n > 1e-12:
        raise ValueError("two landmarks coincide")
    return v / n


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
    a.update({n: 0.0 for n in ARM_JOINTS})
    sk = K.skeleton(a)
    pts = np.zeros((21, 3))
    pts[list(THUMB_IDS)] = sk["thumb"][1:5]
    for f, ids in FINGER_IDS.items():
        pts[list(ids)] = sk[f][1:5]
    R = np.eye(3) if rotation is None else np.asarray(rotation, float)
    t = np.zeros(3) if offset is None else np.asarray(offset, float)
    return scale * pts @ R.T + t


def similarity(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Scale s, rotation R and offset t with dst ~= s R src + t (Umeyama, 1991)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    var = float((xs**2).sum()) / len(src)
    if not var > 1e-18:
        raise ValueError("palm landmarks are degenerate")
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D)) / var
    if not s > 1e-12:
        raise ValueError("palm landmarks give no scale")
    return s, R, mu_d - s * R @ mu_s


def _palm_model(abd: Mapping[str, float]) -> np.ndarray:
    T = K.link_transforms(abd)
    return np.array([np.zeros(3)] + [T[f"{f}_knuckle"][:3, 3] for f in P.FINGER_NAMES])


def _finger_angles(f: str, pts: np.ndarray) -> tuple[float, float | None, float]:
    """(MCP flex, MCP abduction or None if unobservable, PIP flex) in degrees."""
    mcp, pip, dip, tip = (pts[i] for i in FINGER_IDS[f])
    b1, b2, b3 = _unit(pip - mcp), _unit(dip - pip), _unit(tip - dip)
    flex = math.degrees(math.asin(float(np.clip(-b1[1], -1.0, 1.0))))
    theta = math.atan2(float(b1[0]), float(b1[2]))
    abd = math.degrees(theta) - P.FINGER_FAN_DEG[f] if math.cos(math.radians(flex)) > MIN_COS_FLEX else None
    axis = np.array([math.cos(theta), 0.0, -math.sin(theta)])  # finger flex axis in the hand frame
    # Two readings of the PIP: the joint itself, and the DIP taken back through the coupler link (decisions M5).
    bend = 0.5 * (_signed_angle(b1, b2, axis) + linkage(f).driving(_signed_angle(b2, b3, axis)))
    return flex, abd, bend


def to_hand_frame(landmarks: np.ndarray, start: Mapping[str, float] | None = None) -> tuple[np.ndarray, dict[str, float]]:
    """Landmarks in the hand frame, and the MCP abductions used for the palm fit. An abduction the landmarks cannot show
    (its finger flexed past about 78 degrees) keeps its value from `start`, or 0 (review 2026-12-02, M18)."""
    abd = {f"{f}_mcp_abd": float((start or {}).get(f"{f}_mcp_abd", 0.0)) for f in P.FINGER_NAMES}
    pts = landmarks
    for _ in range(PALM_ITERS):
        s, R, t = similarity(landmarks[list(PALM_IDS)], _palm_model(abd))
        pts = s * landmarks @ R.T + t
        new = dict(abd)
        for f in P.FINGER_NAMES:
            a = _finger_angles(f, pts)[1]
            if a is not None:
                j = P.JOINT_BY_NAME[f"{f}_mcp_abd"]
                new[j.name] = min(max(a, j.lo), j.hi)
        done = max(abs(new[k] - abd[k]) for k in abd) < PALM_TOL_DEG
        abd = new
        if done:
            break
    return pts, abd


def _fit_thumb(pts: np.ndarray) -> dict[str, float]:
    target = [_unit(pts[b] - pts[a]) for a, b in zip(THUMB_IDS, THUMB_IDS[1:])]
    lims = [P.JOINT_BY_NAME[n] for n in THUMB_JOINTS]
    lo, hi = [j.lo for j in lims], [j.hi for j in lims]
    base = {n: 0.0 for n in ARM_JOINTS}

    def resid(x: np.ndarray) -> np.ndarray:
        q = dict(base)
        q.update(zip(THUMB_JOINTS, (float(v) for v in x)))
        sk = K.skeleton(q, strict=False)["thumb"]
        model = [_unit(sk[i + 1] - sk[i]) for i in (1, 2, 3)]
        return np.concatenate([m - t for m, t in zip(model, target)])

    best = None
    for j13 in THUMB_STARTS:
        x0 = [j13, 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])]
        r = least_squares(resid, x0, bounds=(lo, hi), xtol=1e-10, ftol=1e-10)
        if best is None or r.cost < best.cost:
            best = r
    return dict(zip(THUMB_JOINTS, (float(v) for v in best.x)))


def retarget(landmarks, base: Mapping[str, float] | None = None) -> dict[str, float]:
    """18 joint angles for one frame of landmarks. Joints the landmarks cannot show
    (J16-J18) keep their value from `base`, or home."""
    lm = np.asarray(landmarks, dtype=float)
    if lm.shape != (21, 3):
        raise ValueError(f"expected (21, 3) landmarks, got {lm.shape}")
    if not np.all(np.isfinite(lm)):
        raise ValueError("landmarks contain NaN or inf")
    out = K.clamp(base or {})
    pts, abd = to_hand_frame(lm, out)
    out.update(abd)
    for f in P.FINGER_NAMES:
        flex, _, bend = _finger_angles(f, pts)
        out[f"{f}_mcp_flex"] = flex
        out[f"{f}_pip_flex"] = bend
    out.update(_fit_thumb(pts))
    q = K.clamp(out)
    if not all(math.isfinite(v) for v in q.values()):
        raise ValueError("retargeting produced a non-finite angle")
    return q


def hand_from_result(res) -> np.ndarray | None:
    """The first hand in a MediaPipe Hands result as 21 landmarks of a right hand, or None.

    It takes the world landmarks, in metres and the same scale on every axis: the image landmarks are fractions of the
    image's width and height, which stretches one axis against the other on any frame that is not square. Their axes
    (x right, y down, z away from the camera) are right-handed, so a right hand stays a right hand. MediaPipe names the
    hand as if the frame were mirrored, so on a webcam frame its "Right" is the operator's left hand: that one is
    mirrored into a right hand, which the right-hand model can fit (review 2026-12-02, M18)."""
    if not res.multi_hand_world_landmarks:
        return None
    pts = np.array([[p.x, p.y, p.z] for p in res.multi_hand_world_landmarks[0].landmark], dtype=float)
    if res.multi_handedness and res.multi_handedness[0].classification[0].label == "Right":
        pts[:, 0] = -pts[:, 0]
    return pts


def camera_landmarks(camera: int = 0) -> Iterator[np.ndarray]:
    """Yield right-hand landmarks from a webcam (hand_from_result). Needs the optional `opencv-python` and
    `mediapipe` packages (decisions D6); they are not project dependencies."""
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
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                pts = hand_from_result(hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                if pts is not None:
                    yield pts
    finally:
        cap.release()
