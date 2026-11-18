"""hand1 wrist gimbal: forearm base, gimbal ring and hand mount.

Layout (docs/decisions.md M13). Cardan gimbal centred on the hand-frame origin:
forearm base -> J16 pitch about X -> ring -> J17 yaw about Y -> hand mount -> palm.
The base caps the forearm at FOREARM_START_Z and carries the pitch cheeks at +/-X. The
hand mount bolts under the palm's proximal face and carries the yaw cheeks at +/-Y. The
ring's |x| and |y| never exceed WRIST_GIMBAL_OD / 2, and every cheek sits KNUCKLE_GAP
outside it, so the ring keeps the two cheek pairs apart.

All three parts are built in the hand frame at the home pose. Every dimension comes
from cad/parameters.py.
"""

from __future__ import annotations

import itertools
import math

import cadquery as cq

from cad import parameters as P
from cad.fingers import _x_cyl
from cad.palm import _box
from cad.thumb import _zcyl

R_OUT = P.WRIST_GIMBAL_OD / 2
R_IN = R_OUT - P.WRIST_RING_WALL
CHEEK_IN = R_OUT + P.KNUCKLE_GAP
CHEEK_MID = CHEEK_IN + P.WRIST_CHEEK_T / 2
CHEEK_OUT = CHEEK_IN + P.WRIST_CHEEK_T
MOUNT_Z0 = P.WRIST_TO_PALM - P.WRIST_MOUNT_T
BASE_Z0 = P.FOREARM_START_Z
BASE_Z1 = BASE_Z0 + P.WRIST_BASE_T


# --- Shared placement (the kinematics and clash test reuse these) -----------------
def pitch_anchor_xy() -> list[tuple[float, float]]:
    """Pitch tendon anchors on the ring: extensor at +Y, flexor at -Y."""
    x = P.WRIST_PITCH_ANCHOR_X
    y = math.sqrt(P.WRIST_TENDON_R**2 - x**2)
    return [(x, y), (x, -y)]


def yaw_anchor_xy() -> list[tuple[float, float]]:
    """Yaw tendon anchors on the hand mount: radial at +X, ulnar at -X."""
    return [(P.WRIST_YAW_ANCHOR_X, 0.0), (-P.WRIST_YAW_ANCHOR_X, 0.0)]


def pose_ring(wp: cq.Workplane, pitch: float) -> cq.Workplane:
    """Ring from home to J16 = pitch (degrees, positive is flexion towards -Y)."""
    return wp.rotate((0, 0, 0), (1, 0, 0), pitch)


def pose_hand(wp: cq.Workplane, pitch: float, yaw: float) -> cq.Workplane:
    """Hand-side part from home to J16 = pitch, J17 = yaw (positive is radial, +X)."""
    return wp.rotate((0, 0, 0), (0, 1, 0), yaw).rotate((0, 0, 0), (1, 0, 0), pitch)


# --- Helpers -----------------------------------------------------------------------
def _seg(axis: str, r: float, a: float, b: float) -> cq.Workplane:
    """Cylinder of radius r on the X or Y axis, from coordinate a to b along it."""
    lo, hi = min(a, b), max(a, b)
    c = _x_cyl(r, hi - lo, x=(lo + hi) / 2)
    return c if axis == "x" else c.rotate((0, 0, 0), (0, 0, 1), 90)


def _cheek(axis: str, s: int, z_web: float) -> cq.Workplane:
    """Pivot cheek on `axis` at side s: a boss on the axis plus a web to z_web, with
    the 3 mm dowel press bore."""
    r, t = P.WRIST_CHEEK_R, P.WRIST_CHEEK_T
    c = s * CHEEK_MID
    z0, z1 = min(0.0, z_web), max(0.0, z_web)
    if axis == "x":
        web = _box(c - t / 2, c + t / 2, -r, r, z0, z1)
    else:
        web = _box(-r, r, c - t / 2, c + t / 2, z0, z1)
    cheek = _seg(axis, r, c - t / 2, c + t / 2).union(web)
    return cheek.cut(_seg(axis, P.BEARING_AXLE_D / 2, c - t, c + t))


# --- Parts -------------------------------------------------------------------------
def _ring_cyl(r: float, z0: float, z1: float) -> cq.Workplane:
    """Z cylinder with its seam turned 45 degrees, away from the pivot bosses on X and
    Y and the tendon anchors. A seam under a pivot cut leaves invalid topology."""
    return _zcyl(r, z0, z1).rotate((0, 0, 0), (0, 0, 1), 45)


def wrist_ring() -> cq.Workplane:
    h = P.WRIST_RING_WIDTH / 2
    part = _ring_cyl(R_OUT, -h, h).cut(_ring_cyl(R_IN, -h - 1, h + 1))
    for axis, s in itertools.product(("x", "y"), (1, -1)):
        part = part.union(_seg(axis, P.TONGUE_R_BEARING, s * P.WRIST_BOSS_INNER_R, s * (R_OUT + 1)))
    part = part.intersect(_ring_cyl(R_OUT, -h, h))
    spot = R_OUT - P.WRIST_SPOT_FACE
    depth = P.PIVOT_BEARING_W - P.BEARING_FLANGE_W
    for axis in ("x", "y"):
        for s in (1, -1):
            part = part.cut(_seg(axis, P.BEARING_FLANGE_OD / 2 + P.CLEARANCE, s * spot, s * (R_OUT + 1)))
            part = part.cut(_seg(axis, P.BEARING_POCKET_D / 2, s * (spot - depth), s * (spot + 0.01)))
        part = part.cut(_seg(axis, P.AXLE_CLEAR_BORE / 2, -R_OUT - 1, R_OUT + 1))
    for x, y in pitch_anchor_xy():
        part = part.cut(_zcyl(P.TENDON_BORE / 2, -h - 1, h + 1, x, y))
        part = part.cut(_zcyl(P.FERRULE_POCKET_D / 2, h - P.FERRULE_POCKET_DEPTH, h + 1, x, y))
    return part


def wrist_base() -> cq.Workplane:
    """Forearm cap with the pitch cheeks, bolt holes and pitch-tendon liner holes."""
    part = _zcyl(P.FOREARM_DIAMETER / 2, BASE_Z0, BASE_Z1)
    part = part.cut(_zcyl(P.WRIST_BASE_BORE / 2, BASE_Z0 - 1, BASE_Z1 + 1))
    for s in (1, -1):
        part = part.union(_cheek("x", s, BASE_Z1 - 0.5))
    for k in range(P.WRIST_BASE_BOLT_N):
        a = math.radians(45.0 + k * 360.0 / P.WRIST_BASE_BOLT_N)
        x, y = P.WRIST_BASE_BOLT_R * math.cos(a), P.WRIST_BASE_BOLT_R * math.sin(a)
        part = part.cut(_zcyl(P.M3_CLEAR / 2, BASE_Z0 - 1, BASE_Z1 + 1, x, y))
    for x, y in pitch_anchor_xy():
        part = part.cut(_zcyl(P.PTFE_BORE / 2, BASE_Z0 - 1, BASE_Z1 + 1, x, y))
    return part


def wrist_hand_mount() -> cq.Workplane:
    """Plate under the palm's proximal face with the yaw cheeks and yaw tendon anchors."""
    hx = P.WRIST_MOUNT_HALF_X
    part = _box(-hx, hx, -CHEEK_OUT, CHEEK_OUT, MOUNT_Z0, P.WRIST_TO_PALM)
    for s in (1, -1):
        part = part.union(_cheek("y", s, MOUNT_Z0 + 0.5))
    part = part.cut(_zcyl(P.WRIST_TUNNEL_DIAMETER / 2, MOUNT_Z0 - 1, P.WRIST_TO_PALM + 1))
    for x, y in P.WRIST_BOLTS:
        part = part.cut(_zcyl(P.M3_CLEAR / 2, MOUNT_Z0 - 1, P.WRIST_TO_PALM + 1, x, y))
    for x, y in yaw_anchor_xy():
        part = part.cut(_zcyl(P.TENDON_BORE / 2, MOUNT_Z0 - 1, P.WRIST_TO_PALM + 1, x, y))
        part = part.cut(
            _zcyl(P.FERRULE_POCKET_D / 2, P.WRIST_TO_PALM - P.FERRULE_POCKET_DEPTH, P.WRIST_TO_PALM + 1, x, y)
        )
    return part


def all_parts() -> dict[str, cq.Workplane]:
    return {"wrist_base": wrist_base(), "wrist_ring": wrist_ring(), "wrist_hand_mount": wrist_hand_mount()}


def _overlap(a: cq.Workplane, b: cq.Workplane) -> float:
    solids = a.intersect(b).solids().vals()
    return sum(s.Volume() for s in solids)


def pose_check(hand_parts: dict[str, cq.Workplane] | None = None) -> float:
    """Worst pairwise overlap volume (mm^3) across the corner poses of J16 and J17.
    The base is fixed, the ring follows J16, and the hand mount plus `hand_parts`
    follow J16 and J17."""
    parts = all_parts()
    hand = {"wrist_hand_mount": parts["wrist_hand_mount"], **(hand_parts or {})}
    j16, j17 = P.JOINT_BY_NAME["wrist_pitch"], P.JOINT_BY_NAME["wrist_yaw"]
    worst = 0.0
    for pitch, yaw in itertools.product((j16.lo, 0.0, j16.hi), (j17.lo, 0.0, j17.hi)):
        ring = pose_ring(parts["wrist_ring"], pitch)
        posed = {k: pose_hand(v, pitch, yaw) for k, v in hand.items()}
        pairs = [("wrist_base", parts["wrist_base"], "wrist_ring", ring)]
        for k, v in posed.items():
            pairs += [("wrist_base", parts["wrist_base"], k, v), ("wrist_ring", ring, k, v)]
        for na, a, nb, b in pairs:
            v = _overlap(a, b)
            if v > 1e-6:
                print(f"  clash pitch={pitch:+.0f} yaw={yaw:+.0f}: {na} x {nb} = {v:.3f} mm^3")
            worst = max(worst, v)
    return worst


if __name__ == "__main__":
    from cad.palm import palm
    from cad.thumb import thumb_base

    for name, wp in all_parts().items():
        shape = wp.val()
        bb = shape.BoundingBox()
        print(
            f"{name:18s} valid={shape.isValid()} solids={len(wp.solids().vals())} "
            f"vol={shape.Volume():8.0f} bbox=({bb.xlen:.1f}, {bb.ylen:.1f}, {bb.zlen:.1f})"
        )
    print(f"worst gimbal overlap={pose_check({'palm': palm(), 'thumb_base': thumb_base()}):.4f} mm^3")
