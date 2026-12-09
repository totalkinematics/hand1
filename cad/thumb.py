"""hand1 thumb: opposition gear stage, CMC yoke, metacarpal and phalanges.

Layout (docs/decisions.md M12). A turret axis parallel to +Z sits under the thenar
pocket at THUMB_AXIS_XY. The thumb base fills the palm's thenar pocket and carries a
gear plate with two MF63ZZ per axle. The 16-tooth pinion carries a two-groove tendon
drum at SERVO_SPOOL_PCD, so its forearm servo turns it 1:1 and the 24-tooth rotor turns
at 1:1.5 (J13). The rotor's yoke arm leans THUMB_YOKE_DEG towards +X and carries the CMC
cheeks. The metacarpal, proximal and distal are the finger phalanx design
(cad/fingers.py) at thumb size, so CMC (J14), MCP (J15) and the coupled IP flex in one
plane on the turret.

Frames: the base is built in the hand frame. The pinion and rotor are built in a gear
frame: axis on Z through the origin, z = 0 at the face nearest the plate. The yoke and
the phalanges use the phalanx frame of cad/fingers.py. Every dimension comes from
cad/parameters.py.
"""

from __future__ import annotations

import math

import cadquery as cq

from cad import parameters as P
from cad.fingers import BEARING_JOINT, _cheeks, finger_parts, section
from cad.palm import _box, _y_cyl

DRUM_LAYER = P.THUMB_DRUM_H + P.THUMB_STACK_GAP  # gear layer starts here (gear frame)
GEAR_TOP = DRUM_LAYER + P.THUMB_GEAR_FACE_W
HUB_TOP = GEAR_TOP + P.THUMB_HUB_LEN
AXLE_TOP = P.THUMB_AXLE_LEN - P.THUMB_PLATE_T - P.THUMB_STACK_GAP  # blind end of each gear's axle bore: the dowel's end is flush with the plate's lower face
PINION_PHASE_DEG = 180.0 / P.THUMB_PINION_TEETH  # half a pitch, so a gap faces the rotor
DRUM_GROOVE_Z = (P.THUMB_DRUM_H / 3, 2 * P.THUMB_DRUM_H / 3)  # the drum's two tendon grooves (gear frame)
DRUM_ROOT_R = P.SERVO_SPOOL_PCD / 2 - P.TENDON_WIRE_DIAMETER / 2  # groove floor: the rope's centre runs at SERVO_SPOOL_PCD / 2


# --- Shared placement (the kinematics and clash test reuse these) -----------------
def rotor_origin() -> tuple[float, float, float]:
    """Gear-frame origin of the rotor in the hand frame."""
    ax, ay = P.THUMB_AXIS_XY
    return (ax, ay, P.THUMB_PLATE_Z + P.THUMB_PLATE_T + P.THUMB_STACK_GAP)


def pinion_origin() -> tuple[float, float, float]:
    x, y, z = rotor_origin()
    return (x - P.THUMB_GEAR_CENTRES, y, z)


def drum_grooves() -> list[tuple[float, float, float]]:
    """Centre of each of the drum's two groove circles in the hand frame, proximal first."""
    x, y, z = pinion_origin()
    return [(x, y, z + zc) for zc in DRUM_GROOVE_Z]


def yoke_dims() -> tuple[float, float, float, float]:
    """Yoke width, thickness, body end and CMC axis position along the yoke arm."""
    w, t = section("thumb", 0.0)
    r_sweep = math.hypot(BEARING_JOINT.tongue_r + P.CLEARANCE, t / 2)
    z_end = P.THUMB_YOKE_ARM
    return w, t, z_end, z_end + r_sweep + P.CLEARANCE


def place_yoke(wp: cq.Workplane) -> cq.Workplane:
    """Yoke frame to gear frame: the CMC axis (yoke X) lies along -Y, the yoke's flex
    direction (-Y) turns the metacarpal back towards +Z, and the arm leans
    THUMB_YOKE_DEG towards +X from the hub top."""
    return (
        wp.rotate((0, 0, 0), (0, 0, 1), -90)
        .rotate((0, 0, 0), (0, 1, 0), P.THUMB_YOKE_DEG)
        .translate((0, 0, HUB_TOP))
    )


# --- Gears -------------------------------------------------------------------------
def gear_profile(teeth: int, module: float = P.THUMB_GEAR_MODULE, flank_pts: int = 8) -> list[tuple[float, float]]:
    """Closed involute spur-gear outline, tooth 0 centred on +X, counter-clockwise."""
    pa = math.radians(P.THUMB_GEAR_PRESSURE_DEG)
    rp = module * teeth / 2
    rb, ra, rf = rp * math.cos(pa), rp + module, rp - 1.25 * module

    def inv(a: float) -> float:
        return math.tan(a) - a

    half = math.pi / (2 * teeth) + inv(pa) - P.THUMB_GEAR_BACKLASH / (4 * rp)

    def beta(r: float) -> float:  # tooth half-angle at radius r
        return half - inv(math.acos(min(rb / r, 1.0)))

    def pol(r: float, a: float) -> tuple[float, float]:
        return (r * math.cos(a), r * math.sin(a))

    r0 = max(rb, rf)
    radii = [r0 + (ra - r0) * k / (flank_pts - 1) for k in range(flank_pts)]
    pitch = 2 * math.pi / teeth
    pts: list[tuple[float, float]] = []
    for k in range(teeth):
        c = k * pitch
        if rf < r0:
            pts.append(pol(rf, c - beta(r0)))
        pts += [pol(r, c - beta(r)) for r in radii]
        pts += [pol(r, c + beta(r)) for r in reversed(radii)]
        if rf < r0:
            pts.append(pol(rf, c + beta(r0)))
        pts.append(pol(rf, c + pitch / 2))
    return pts


def root_radius(teeth: int, module: float = P.THUMB_GEAR_MODULE) -> float:
    return module * teeth / 2 - 1.25 * module


def tip_radius(teeth: int, module: float = P.THUMB_GEAR_MODULE) -> float:
    return module * teeth / 2 + module


def mesh_interference(steps: int = 24) -> float:
    """Largest overlap area (mm^2) of the two gear outlines at THUMB_GEAR_CENTRES while
    the pinion turns one tooth pitch and the rotor follows at 1:1.5. Zero means the
    teeth mesh without interference."""

    def face(teeth: int) -> cq.Face:
        pts = [cq.Vector(x, y, 0) for x, y in gear_profile(teeth)]
        return cq.Face.makeFromWires(cq.Wire.makePolygon(pts, close=True))

    pin0, rot0 = face(P.THUMB_PINION_TEETH), face(P.THUMB_DRIVEN_TEETH)
    z_axis = cq.Vector(0, 0, 1)
    worst = 0.0
    for k in range(steps):
        a = (360.0 / P.THUMB_PINION_TEETH) * k / steps
        pin = pin0.rotate(cq.Vector(), z_axis, PINION_PHASE_DEG + a)
        rot = rot0.rotate(cq.Vector(), z_axis, -a / P.THUMB_GEAR_RATIO).translate(
            cq.Vector(P.THUMB_GEAR_CENTRES, 0, 0)
        )
        worst = max(worst, pin.intersect(rot).Area())
    return worst


def _zcyl(r: float, z0: float, z1: float, x: float = 0.0, y: float = 0.0) -> cq.Workplane:
    return cq.Workplane("XY", origin=(x, y, z0)).circle(r).extrude(z1 - z0)


def _gear(teeth: int, z0: float) -> cq.Workplane:
    return cq.Workplane("XY", origin=(0, 0, z0)).polyline(gear_profile(teeth)).close().extrude(P.THUMB_GEAR_FACE_W)


def thumb_pinion_anchors() -> tuple[dict, dict]:
    """Chordal 0.80 mm (SERVO_SPOOL_ANCHOR_BORE) through-bore and open-bottom z = 0 #1 crimp-pocket geometry
    on thumb_pinion (J13 hand-end drum; audit 2026-12-07, CARBON-R3-1, NEON-R7-4, CARBON-R9-1, OPUS-R10-1).

    Both grooves enter smooth 49 deg chordal through-bores at symmetric shallow -2.14 deg pitch
    (>= 0.13 mm drill-to-flange margin above and below, keeping all three drum flanges intact 360 deg
    for the 2nd wire wrap and clearing a rigid 0.80 mm micro-drill + Ø5-8 mm pin-vise chuck from the
    groove side with 0.000 mm^3 overlap at >= PINION_REAM_MIN_EXPOSURE = 10 mm exposed bit length) and
    exit into open-bottom z = 0 rectangular crimp pockets (2.20 x 2.00 mm) with solid vertical bearing
    walls (>= 1.20 mm) behind each bore exit and all 3D B-Rep walls >= 1.23 mm."""
    r_gr = DRUM_ROOT_R
    pkt_len, pkt_w = P.THUMB_PINION_POCKET
    x0 = P.THUMB_PINION_POCKET_X0
    out = []
    for k in range(2):
        y = P.THUMB_PINION_POCKET_Y[k]
        x_in = -math.sqrt(r_gr**2 - y**2)
        z_in, z_b = P.THUMB_PINION_ANCHOR_Z[k]
        entry = (x_in, y, z_in)
        seat = (x0, y, z_b)
        ux, uy = seat[0] - entry[0], seat[1] - entry[1]
        un = math.hypot(ux, uy)
        out.append(
            {
                "groove": k,
                "entry": entry,
                "seat": seat,
                "u_xy": (ux / un, uy / un),
                "pocket_len": pkt_len,
                "pocket_w": pkt_w,
                "pocket_z_top": P.THUMB_PINION_POCKET_Z[k],
            }
        )
    return (out[0], out[1])


def pinion_turn_bounds(tot_rot_deg: float) -> tuple[list[float], tuple[float, float], tuple[float, float]]:
    """Per-groove J13 drum turn counts at mid-range, across the pure J13 stroke, and with +-CAL_TRIM_LIMIT_DEG
    trim for thumb_pinion seated at total rotation `tot_rot_deg` at J13 mid-range, with one full extra turn
    wound on each groove (OPUS-R10-2)."""
    from cad import palm as PL

    anchors = thumb_pinion_anchors()
    seats = PL.rot_seats()
    j13 = P.JOINT_BY_NAME["thumb_cmc_rot"]
    half_pure = P.THUMB_GEAR_RATIO * (j13.hi - j13.lo) / 2.0
    half_trim = half_pure + P.CAL_TRIM_LIMIT_DEG
    mids: list[float] = []
    p_lo, p_hi, t_lo, t_hi = math.inf, -math.inf, math.inf, -math.inf
    for k, anc in enumerate(anchors):
        a = anc["entry"]
        anc_deg = math.degrees(math.atan2(a[1], a[0])) % 360.0
        cx, cy, _ = drum_grooves()[k]
        tx, ty = seats[k].tangent[0] - cx, seats[k].tangent[1] - cy
        tan_hand = math.degrees(math.atan2(ty, tx)) % 360.0
        wdir = -seats[k].sense
        w_mid = (wdir * ((anc_deg + tot_rot_deg) - tan_hand)) % 360.0 + 360.0
        mids.append(w_mid / 360.0)
        p_lo, p_hi = min(p_lo, (w_mid - half_pure) / 360.0), max(p_hi, (w_mid + half_pure) / 360.0)
        t_lo, t_hi = min(t_lo, (w_mid - half_trim) / 360.0), max(t_hi, (w_mid + half_trim) / 360.0)
    return mids, (p_lo, p_hi), (t_lo, t_hi)


def _pinion_anchor_bore(k: int) -> cq.Workplane:
    """Chordal SERVO_SPOOL_ANCHOR_BORE (0.80 mm) through-bore for groove k of thumb_pinion
    (NEON-R7-4, CARBON-R9-1, OPUS-R10-1: matches #1 crimp tube 0.80 mm ID for <= 43.9 MPa PETG bearing
    stress at 27.4 N stall; symmetric shallow -2.14 deg pitch clears a rigid 0.80 mm micro-drill +
    Ø5-8 mm pin-vise chuck at >= PINION_REAM_MIN_EXPOSURE = 10 mm bit exposure from the groove side
    with zero flange contact and 360 deg intact flanges)."""
    r_drum, r_gr, gw = P.SPOOL_FLANGE_D / 2, DRUM_ROOT_R, P.SERVO_SPOOL_GROOVE_W
    zc = DRUM_GROOVE_Z[k]
    anc = thumb_pinion_anchors()[k]
    a, b = cq.Vector(*anc["entry"]), cq.Vector(*anc["seat"])
    d = (b - a).normalized()
    p0, p1 = a - d * 0.4, b + d * 0.5
    raw = cq.Workplane("XY").add(cq.Solid.makeCylinder(P.SERVO_SPOOL_ANCHOR_BORE / 2, (p1 - p0).Length, p0, d))
    clip = _zcyl(r_gr + 0.15, 0.0, P.THUMB_DRUM_H + 1.0).union(
        _zcyl(r_drum + 2.0, zc - gw / 2 + 0.02, zc + gw / 2 - 0.02)
    )
    return raw.intersect(clip)


def _pinion_anchor_pocket(k: int) -> cq.Workplane:
    """Open-bottom z = 0 rectangular #1 crimp pocket for groove k of thumb_pinion."""
    anc = thumb_pinion_anchors()[k]
    b = anc["seat"]
    ux, uy = anc["u_xy"]
    plane = cq.Plane(origin=(b[0], b[1], 0.0), xDir=(ux, uy, 0.0), normal=(0.0, 0.0, 1.0))
    return cq.Workplane(plane).center(anc["pocket_len"] / 2, 0.0).rect(anc["pocket_len"], anc["pocket_w"]).extrude(anc["pocket_z_top"])


def thumb_pinion() -> cq.Workplane:
    """16-tooth pinion over a two-groove antagonistic tendon drum with open-bottom chordal #1 crimp anchors."""
    part = _gear(P.THUMB_PINION_TEETH, DRUM_LAYER)
    part = part.union(_zcyl(root_radius(P.THUMB_PINION_TEETH) - 0.2, P.THUMB_DRUM_H - 0.5, DRUM_LAYER + 0.5))
    r_drum = P.SPOOL_FLANGE_D / 2
    part = part.union(_zcyl(r_drum, 0.0, P.THUMB_DRUM_H))
    r_groove = DRUM_ROOT_R
    gw = P.SERVO_SPOOL_GROOVE_W
    for k, zc in enumerate(DRUM_GROOVE_Z):
        ring = _zcyl(r_drum + 1.0, zc - gw / 2, zc + gw / 2).cut(_zcyl(r_groove, zc - gw, zc + gw))
        part = part.cut(ring).cut(_pinion_anchor_bore(k)).cut(_pinion_anchor_pocket(k))
    return part.cut(_zcyl(P.BEARING_AXLE_D / 2, -1.0, AXLE_TOP))


def thumb_rotor() -> cq.Workplane:
    """24-tooth rotor: spacer down to the plate bearing, gear, hub and CMC yoke."""
    part = _gear(P.THUMB_DRIVEN_TEETH, DRUM_LAYER)
    part = part.union(_zcyl(P.THUMB_HUB_R, 0.0, DRUM_LAYER + 0.5))
    part = part.union(_zcyl(P.THUMB_HUB_R, GEAR_TOP - 0.5, HUB_TOP))
    w, t, z_end, z_axis = yoke_dims()
    yoke = _box(-w / 2, w / 2, -t / 2, t / 2, -2.0, z_end).union(_cheeks(BEARING_JOINT, w, z_axis, z_end, t / 2))
    part = part.union(place_yoke(yoke))
    part = part.cut(_zcyl(P.BEARING_AXLE_D / 2, -1.0, AXLE_TOP))
    solid = part.solids().val()
    for x, y in yoke_bore_xy():
        # The bore runs the whole way out of the rotor: two leave by the yoke's back face, two cross the
        # hub and leave by its far side. Each ends in a liner seat where it leaves (decisions M16).
        z_exit = _first_inside(solid, x, y)
        bore = cq.Workplane("XY", origin=(x, y, YOKE_BORE_START)).circle(P.TENDON_BORE / 2).extrude(z_end + 0.5 - YOKE_BORE_START)
        seat = cq.Workplane("XY", origin=(x, y, YOKE_BORE_START)).circle(P.PTFE_BORE / 2)
        part = part.cut(place_yoke(bore)).cut(place_yoke(seat.extrude(z_exit + P.LINER_SEAT_DEPTH - YOKE_BORE_START)))
    return part


YOKE_BORE_START = -(2.0 + 2 * P.THUMB_HUB_R + 2.0)  # yoke-frame z the bore cutters start from: past the hub's far side


def yoke_bore_xy() -> list[tuple[float, float]]:
    """(x, y) of the four tendon bores in the yoke's frame."""
    _, t, _, _ = yoke_dims()
    y = t / 2 - P.MIN_WALL - P.TENDON_BORE / 2
    return [(sx * P.TENDON_PAIR_X, sy * y) for sx in (1, -1) for sy in (1, -1)]


def yoke_point(x: float, y: float, z: float) -> cq.Vector:
    """A yoke-frame point in the gear frame: place_yoke for a single point."""
    t = math.radians(P.THUMB_YOKE_DEG)
    x1, y1 = y, -x  # rotate -90 degrees about Z
    return cq.Vector(x1 * math.cos(t) + z * math.sin(t), y1, -x1 * math.sin(t) + z * math.cos(t) + HUB_TOP)


def _first_inside(solid: cq.Solid, x: float, y: float, step: float = 0.05) -> float:
    """Yoke-frame z at which a bore's axis, followed from YOKE_BORE_START, enters the rotor."""
    z = YOKE_BORE_START
    while z < yoke_dims()[2]:
        if solid.isInside(yoke_point(x, y, z)):
            return z
        z += step
    raise ValueError("the bore's axis never meets the rotor")


# --- Base --------------------------------------------------------------------------
def thumb_base() -> cq.Workplane:
    """Thenar-pocket block, a pillar down past the palmar face and the gear plate."""
    c, ht, hw = P.CLEARANCE, P.PALM_THICKNESS / 2, P.PALM_WIDTH / 2
    ax, ay = P.THUMB_AXIS_XY
    px = ax - P.THUMB_GEAR_CENTRES
    z0, z1 = P.THUMB_PLATE_Z, P.THUMB_PLATE_Z + P.THUMB_PLATE_T
    r = P.BEARING_POCKET_D / 2 + P.THUMB_PLATE_WALL
    block = _box(P.THENAR_X0 + c, hw, -ht, P.THENAR_Y1, P.WRIST_TO_PALM, P.THENAR_Z1 - c)
    pillar = _box(P.THENAR_X0 + c, hw, ay, -ht + 0.5, z0, z1)
    plate = _zcyl(r, z0, z1, ax, ay).union(_zcyl(r, z0, z1, px, ay)).union(_box(px, ax, ay - r, ay + r, z0, z1))
    part = block.union(pillar).union(plate)
    for z in P.THUMB_MOUNT_Z:
        part = part.cut(_y_cyl(P.M3_CLEAR / 2, 3 * P.PALM_THICKNESS, x=P.THUMB_MOUNT_X, z=z))
        # Palmar counterbore recesses ISO 4762 M3 x 16 heads 0.5 mm below y = -ht so thumb_rotor clears across J13 = 0..90 deg (NEON-R16-1).
        part = part.cut(
            cq.Workplane("XZ", origin=(P.THUMB_MOUNT_X, -ht + P.THUMB_MOUNT_CBORE_DEPTH, z))
            .circle(P.THUMB_MOUNT_CBORE_D / 2)
            .extrude(P.THUMB_MOUNT_CBORE_DEPTH + 0.5)
        )
    depth = P.PIVOT_BEARING_W - P.BEARING_FLANGE_W
    for x in (ax, px):
        part = part.cut(_zcyl(P.AXLE_CLEAR_BORE / 2, z0 - 1.0, z1 + 1.0, x, ay))
        part = part.cut(_zcyl(P.BEARING_POCKET_D / 2, z0 - 0.01, z0 + depth, x, ay))
        part = part.cut(_zcyl(P.BEARING_POCKET_D / 2, z1 - depth, z1 + 0.01, x, ay))
    return part


def all_parts() -> dict[str, cq.Workplane]:
    parts = {"thumb_base": thumb_base(), "thumb_pinion": thumb_pinion(), "thumb_rotor": thumb_rotor()}
    parts.update(finger_parts("thumb"))  # metacarpal, proximal, distal, coupler link and pad
    return parts


if __name__ == "__main__":
    for name, wp in all_parts().items():
        shape = wp.val()
        bb = shape.BoundingBox()
        print(
            f"{name:18s} valid={shape.isValid()} solids={len(wp.solids().vals())} "
            f"vol={shape.Volume():8.0f} bbox=({bb.xlen:.1f}, {bb.ylen:.1f}, {bb.zlen:.1f})"
        )
    zp, zr = P.THUMB_PINION_TEETH, P.THUMB_DRIVEN_TEETH
    print(
        f"gear centres={P.THUMB_GEAR_CENTRES:.2f} "
        f"tip overlap={tip_radius(zp) + tip_radius(zr) - P.THUMB_GEAR_CENTRES:.2f} "
        f"tip clearance={P.THUMB_GEAR_CENTRES - tip_radius(zr) - root_radius(zp):.2f} "
        f"max interference={mesh_interference():.4f} mm^2"
    )
