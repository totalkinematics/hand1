"""hand1 wrist gimbal: forearm base, gimbal ring and hand mount.

Layout (docs/decisions.md M13). Cardan gimbal centred on the hand-frame origin:
forearm base -> J16 pitch about X -> ring -> J17 yaw about Y -> hand mount -> palm.
The base caps the forearm at FOREARM_START_Z and carries the pitch cheeks at +/-X. The
hand mount bolts under the palm's proximal face and carries the yaw cheeks at +/-Y. The
ring's |x| and |y| never exceed WRIST_GIMBAL_OD / 2, and every cheek sits KNUCKLE_GAP
outside it, so the ring keeps the two cheek pairs apart.

Tendons (docs/decisions.md L2). Each pitch tendon wraps a sector on the ring, an arc about
the pitch axis, so its moment arm is the sector radius at every angle. Each yaw tendon
runs from an eyelet lug on a pitch cheek, on the pitch axis, to an ear of the hand mount:
pitch turns the ear about the eyelet, so it does not pull on the yaw tendons.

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
EAR_Z0 = MOUNT_Z0 - P.WRIST_YAW_EAR_DROP
BASE_Z0 = P.FOREARM_START_Z
BASE_Z1 = BASE_Z0 + P.WRIST_BASE_T
SECTOR_R = math.sqrt(P.WRIST_TENDON_R**2 - P.WRIST_PITCH_ANCHOR_X**2)  # pitch tendon arm


# --- Shared placement (the kinematics and clash test reuse these) -----------------
def pitch_anchor_xy() -> list[tuple[float, float]]:
    """Where the pitch tendons meet their sectors on the ring: extensor at +Y, flexor at -Y."""
    return [(P.WRIST_PITCH_ANCHOR_X, SECTOR_R), (P.WRIST_PITCH_ANCHOR_X, -SECTOR_R)]


def yaw_anchor_xy() -> list[tuple[float, float]]:
    """Yaw tendon anchors under the hand-mount ears: radial at +X, ulnar at -X."""
    return [(P.WRIST_YAW_ANCHOR_X, 0.0), (-P.WRIST_YAW_ANCHOR_X, 0.0)]


def yaw_eyelet_xy() -> list[tuple[float, float]]:
    """Yaw tendon eyelets on the base's pitch-cheek lugs, on the pitch axis."""
    return [(P.WRIST_YAW_EYELET_X, 0.0), (-P.WRIST_YAW_EYELET_X, 0.0)]


def yaw_tendon(yaw: float) -> tuple[float, float]:
    """(free length, moment arm about the yaw axis), mm, of the radial (+X) yaw tendon at
    J17 = yaw degrees: a straight line from its eyelet to its anchor under the ear.
    Positive yaw pulls this tendon. The ulnar tendon is its mirror, yaw_tendon(-yaw)."""
    t = math.radians(yaw)
    a, h, g = P.WRIST_YAW_ANCHOR_X, EAR_Z0, P.WRIST_YAW_EYELET_X
    dx, dz = a * math.cos(t) + h * math.sin(t) - g, -a * math.sin(t) + h * math.cos(t)
    length = math.hypot(dx, dz)
    return length, g * dz / length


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


def _along(run, r: float, z0: float, z1: float) -> cq.Workplane:
    """Cylinder of radius r about the line a rope's run lies on, between heights z0 and z1."""
    a, b = (cq.Vector(*(float(v) for v in p)) for p in run)
    d = (b - a).normalized()
    p0, p1 = a + d * ((z1 - a.z) / d.z), a + d * ((z0 - a.z) / d.z)
    return cq.Workplane("XY").add(cq.Solid.makeCylinder(r, (p1 - p0).Length, p0, d))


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


def _rim_chamfer(s: int, size: float) -> cq.Workplane:
    """What a chamfer removes from the outer rim of the yaw cheek's boss at side s: the part
    of the boss outside a cone that narrows towards the outer face. The boss turns about the
    yaw axis, so the chamfer runs all the way round it."""
    r, out = P.WRIST_CHEEK_R, s * CHEEK_OUT
    cone = cq.Solid.makeCone(r + 0.01, r - size, size, cq.Vector(0, out - s * size, 0), cq.Vector(0, s, 0))
    return _seg("y", r + 1.0, out - s * size, out + s * 0.01).cut(cq.Workplane("XY").add(cone))


def _wedge(a0: float, a1: float, s: int, x0: float, x1: float, reach: float = 60.0) -> cq.Workplane:
    """Wedge about the X axis from angle a0 to a1 (degrees from s * Y towards +Z), x0 to x1."""
    pts = [(0.0, 0.0)]
    pts += [(s * reach * math.cos(math.radians(a)), reach * math.sin(math.radians(a))) for a in (a0, (a0 + a1) / 2, a1)]
    return cq.Workplane("YZ", origin=(x0, 0, 0)).polyline(pts).close().extrude(x1 - x0)


def _sector(s: int) -> cq.Workplane:
    """Pitch sector on side s of the ring: a rib about the pitch axis whose groove floor
    carries the tendon at SECTOR_R, ending in the anchor lug."""
    x0 = P.WRIST_PITCH_ANCHOR_X - P.WRIST_SECTOR_W / 2
    x1 = x0 + P.WRIST_SECTOR_W
    a0, a_anchor, a1 = P.WRIST_SECTOR_DEG
    r_wall, r_in = SECTOR_R + P.WRIST_SECTOR_RIM, SECTOR_R - P.WRIST_SECTOR_T
    core = _seg("x", r_in, x0 - 1, x1 + 1)
    rib = _seg("x", r_wall, x0, x1).cut(core).intersect(_wedge(a0, a1, s, x0, x1))
    lug = _seg("x", r_wall + P.WRIST_SECTOR_LUG, x0, x1).cut(core).intersect(_wedge(a_anchor, a1, s, x0, x1))
    return rib.union(lug)


def _sector_cuts(s: int) -> cq.Workplane:
    """Tendon groove over the wrap range, then a tangent bore through the lug with the
    crimp seat at its far end, a slot that is wide across the rib. The groove also slots
    the ring wall under the tendon."""
    xc, gw = P.WRIST_PITCH_ANCHOR_X, P.WRIST_SINGLE_GROOVE_W / 2
    a0, a_anchor, a1 = P.WRIST_SECTOR_DEG
    floor = _seg("x", SECTOR_R - P.WRIST_TENDON_WIRE_DIAMETER / 2, xc - gw - 1, xc + gw + 1)
    groove = _seg("x", P.WRIST_GIMBAL_OD, xc - gw, xc + gw).cut(floor).intersect(_wedge(a0 - 1, a_anchor, s, xc - gw, xc + gw))
    t = math.radians(a_anchor)
    tangent = (0.0, -s * math.sin(t), math.cos(t))
    end = SECTOR_R * math.tan(math.radians(a1 - a_anchor))  # where the tangent leaves the lug

    def plane(start: float) -> cq.Workplane:
        origin = (xc, s * SECTOR_R * math.cos(t) + start * tangent[1], SECTOR_R * math.sin(t) + start * tangent[2])
        return cq.Workplane(cq.Plane(origin=origin, xDir=(1, 0, 0), normal=tangent))

    bore = plane(-0.5).circle(P.WRIST_TENDON_BORE / 2).extrude(end + 1.5)
    # Trim the lug cleanly square to the tangent at end - SPOOL_SEAT_DEPTH so the full 5.0 mm lug width
    # and extended WRIST_SECTOR_LUG = 1.8 mm height form a flat tangent-normal bearing face (>= 0.50 mm
    # margin all around the 4.0 mm OD stacked backing washer pair; >= 10.38 mm^2 PETG area -> <= 28.4 MPa at 295 N
    # (see cad/parameters.py; OPUS-R3-1, NEON-R4-6, OPUS-R13-4).
    seat = plane(end - P.SPOOL_SEAT_DEPTH).rect(P.WRIST_SECTOR_W + 2.0, 16.0).extrude(P.SPOOL_SEAT_DEPTH + 2.0)
    return groove.union(bore).union(seat)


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
    for s in (1, -1):
        part = part.union(_sector(s)).cut(_sector_cuts(s))
    return part


def wrist_base() -> cq.Workplane:
    """Forearm cap with the pitch cheeks, bolt holes, tendon liner holes and the yaw
    eyelet lugs: each lug extends a pitch cheek along the pitch axis and stays open for
    the pivot dowel. Each liner hole leans the way its rope does on its way down the forearm."""
    part = _zcyl(P.FOREARM_DIAMETER / 2, BASE_Z0, BASE_Z1)
    part = part.cut(_zcyl(P.WRIST_BASE_BORE / 2, BASE_Z0 - 1, BASE_Z1 + 1))
    for s in (1, -1):
        part = part.union(_cheek("x", s, BASE_Z1 - 0.5))
    for k in range(P.WRIST_BASE_BOLT_N):
        a = math.radians(45.0 + k * 360.0 / P.WRIST_BASE_BOLT_N)
        x, y = P.WRIST_BASE_BOLT_R * math.cos(a), P.WRIST_BASE_BOLT_R * math.sin(a)
        part = part.cut(_zcyl(P.M3_CLEAR / 2, BASE_Z0 - 1, BASE_Z1 + 1, x, y))
    from cad import wrist_bay  # each liner's hole lies along its rope's lean (decisions M22)

    runs = {name: rope.runs()[0] for name, rope in wrist_bay.ropes().items()}
    for name in ("P+", "P-"):
        part = part.cut(_along(runs[name], P.WRIST_PTFE_BORE / 2, BASE_Z0 - 1, BASE_Z1 + 1))
    r = P.WRIST_YAW_LUG_R
    for x, y in yaw_eyelet_xy():
        s = 1 if x > 0 else -1
        part = part.union(_seg("x", r, s * CHEEK_MID, x + s * P.WRIST_YAW_LUG_REACH))
        part = part.cut(_seg("x", P.BEARING_AXLE_D / 2, s * (CHEEK_MID - P.WRIST_CHEEK_T), x + s * (P.WRIST_YAW_LUG_REACH + 1)))
        part = part.cut(_along(runs["Y+" if s > 0 else "Y-"], P.WRIST_PTFE_BORE / 2, BASE_Z0 - 1, 0.0))  # the liner ends under the pitch axis
        flare = cq.Workplane("XY", origin=(x, y, 0)).circle(P.WRIST_TENDON_BORE / 2).workplane(offset=r + 0.5)
        part = part.cut(flare.circle(P.WRIST_YAW_EYELET_FLARE).loft())
    return part


def yaw_rope_contact_deg(yaw: float = 0.0, reach: float = 6.0, tol: float = 1e-3) -> float:
    """The pitch angle at which the +X yaw rope, run straight from its eyelet to its anchor under the ear at J17 = yaw
    (as yaw_tendon() runs it) and turned with the pitch about the pitch axis, first enters its eyelet lug by more than
    `tol` mm^3 within `reach` mm of the eyelet (review 2026-12-02, C21). J16's upper limit if it never does. The -X
    rope at yaw is this one's mirror at -yaw. Measured at yaw 0 only, it said about 28 degrees; at full yaw the rope
    already leans out and meets the lug far sooner (Neon re-check 2026-12-02, hand1-hardware-2 R2-1)."""
    base = wrist_base()
    (x, y), (a, _ay) = yaw_eyelet_xy()[0], yaw_anchor_xy()[0]
    t = math.radians(yaw)
    v = (a * math.cos(t) + EAR_Z0 * math.sin(t) - x, -y, -a * math.sin(t) + EAR_Z0 * math.cos(t))
    n = math.sqrt(sum(c * c for c in v))
    v = tuple(c / n for c in v)

    def touches(deg: float) -> bool:
        t = math.radians(deg)
        d = (v[0], v[1] * math.cos(t) - v[2] * math.sin(t), v[1] * math.sin(t) + v[2] * math.cos(t))
        plane = cq.Plane(origin=(x, y, 0.0), xDir=(0.0, d[2], -d[1]), normal=d)
        rod = cq.Workplane(plane).circle(P.WRIST_TENDON_WIRE_DIAMETER / 2).extrude(reach)
        return _overlap(base, rod) > tol

    lo, hi = 0.0, P.JOINT_BY_NAME["wrist_pitch"].hi
    if not touches(hi):
        return hi
    for _ in range(12):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if touches(mid) else (mid, hi)
    return hi


def yaw_rope_contact_worst_deg() -> tuple[float, float]:
    """(contact pitch, the yaw it happens at) over J17's range: the least pitch at which either yaw rope meets its lug.
    One rope over the whole yaw range covers both, as the other is its mirror."""
    j17 = P.JOINT_BY_NAME["wrist_yaw"]
    return min((yaw_rope_contact_deg(yaw), yaw) for yaw in (j17.lo, j17.lo / 2, 0.0, j17.hi / 2, j17.hi))


def wrist_hand_mount() -> cq.Workplane:
    """Plate under the palm's proximal face with the yaw cheeks and the two deepened ears that
    carry the yaw tendon anchors (NEON-R4-2, OPUS-R4-1)."""
    hx, ey = P.WRIST_MOUNT_HALF_X, P.WRIST_YAW_EAR_HALF_Y
    part = _box(-hx, hx, -CHEEK_OUT, CHEEK_OUT, MOUNT_Z0, P.WRIST_TO_PALM)
    ear = P.WRIST_YAW_ANCHOR_X + P.WRIST_YAW_EAR_REACH
    # Deepen each ear downward by WRIST_YAW_EAR_DROP (2.0 mm -> 6.0 mm ear thickness) outside |x| = hx
    # so the Ø4.2 x 3.9 mm counterbore leaves 2.90 mm clear headroom above a nominal 1.00 mm stacked
    # washer pair (2.75 mm above a worst-case 1.15 mm pair -> +0.05..0.20 mm below locked palm and
    # thumb_base; OPUS-R5-3) and 2.10 mm solid floor (>= MIN_WALL), while keeping the central bolt
    # plate at WRIST_MOUNT_T = 4.0 mm and preserving the 0.52 mm base clearance.
    part = part.union(_box(-ear, ear, -ey, ey, MOUNT_Z0, P.WRIST_TO_PALM))
    part = part.union(_box(-ear, -hx + 1.0, -ey, ey, EAR_Z0, MOUNT_Z0 + 0.5))
    part = part.union(_box(hx - 1.0, ear, -ey, ey, EAR_Z0, MOUNT_Z0 + 0.5))
    for s in (1, -1):
        part = part.union(_cheek("y", s, MOUNT_Z0 + 0.5)).cut(_rim_chamfer(s, P.WRIST_YAW_CHEEK_CHAMFER))
    part = part.cut(_zcyl(P.WRIST_TUNNEL_DIAMETER / 2, MOUNT_Z0 - 1, P.WRIST_TO_PALM + 1))
    for x, y in P.WRIST_BOLTS:
        part = part.cut(_zcyl(P.M3_CLEAR / 2, MOUNT_Z0 - 1, P.WRIST_TO_PALM + 1, x, y))
    cb_r = (P.WRIST_WASHER_OD + P.WRIST_WASHER_CLEAR) / 2
    z0 = P.WRIST_TO_PALM - P.WRIST_FERRULE_SEAT_DEPTH
    ch = P.WRIST_YAW_EAR_CHAMFER
    for x, y in yaw_anchor_xy():
        part = part.cut(_zcyl(P.WRIST_TENDON_BORE / 2, EAR_Z0 - 1, P.WRIST_TO_PALM + 1, x, y))
        # 45 deg underside exit chamfer clearing the leaning 0.8 mm yaw rope across +/-25 deg yaw
        flare = (
            cq.Workplane("XY", origin=(x, y, EAR_Z0 - 0.1))
            .circle(P.WRIST_TENDON_BORE / 2 + ch + 0.1)
            .workplane(offset=ch + 0.1)
            .circle(P.WRIST_TENDON_BORE / 2)
            .loft()
        )
        part = part.cut(flare)
        # Circular Ø4.2 x 3.9 mm counterbore seating the 1.00 mm nominal (up to 1.15 mm accepted) stacked
        # #0 316 SS backing washer pair with 2.90 mm nominal (2.75 mm worst-case) vertical headroom for
        # the 2.20 mm #2 crimp + 0.50 mm wire stub (OPUS-R5-3).
        part = part.cut(_zcyl(cb_r, z0, P.WRIST_TO_PALM + 1, x, y))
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
