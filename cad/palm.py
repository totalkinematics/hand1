"""hand1 palm, palm cover and MCP knuckle blocks.

The palm and its cover are built in the hand frame (docs/decisions.md M1). Each knuckle
block is built in its finger's frame: MCP flex axis on X through the origin, finger
along +Z, +Y dorsal. The block turns about Y on two 3 mm pin stubs KNUCKLE_ABD_TO_FLEX
proximal of the flex axis. The stubs leave a NEUTRAL_AXIS_GAP window on the axis for
the flex tendons (decisions M11). Every dimension comes from cad/parameters.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cadquery as cq

from cad import parameters as P
from cad.fingers import BEARING_JOINT, _cheeks, section


# --- Shared placement (the kinematics and clash test reuse these) -----------------
def mcp_point(finger: str) -> tuple[float, float, float]:
    """MCP flex axis centre in the hand frame, at zero abduction: KNUCKLE_ABD_TO_FLEX
    out from the fixed abduction pivot along the resting fan."""
    x, y, z = abd_point(finger)
    dx, _, dz = fan_dir(finger)
    return (x + P.KNUCKLE_ABD_TO_FLEX * dx, y, z + P.KNUCKLE_ABD_TO_FLEX * dz)


def fan_dir(finger: str) -> tuple[float, float, float]:
    a = math.radians(P.FINGER_FAN_DEG[finger])
    return (math.sin(a), 0.0, math.cos(a))


def abd_point(finger: str) -> tuple[float, float, float]:
    """Abduction pivot centre in the hand frame. Fixed: the fan does not move it."""
    z_mid = P.WRIST_TO_PALM + P.PALM_LENGTH - P.MCP_INSET - P.KNUCKLE_ABD_TO_FLEX
    return (P.ABD_PIVOT_X[finger], P.MCP_Y, z_mid + P.ABD_PIVOT_Z_STEP[finger])


def stub_length() -> int:
    """Cut length of an abduction stub, mm: the whole millimetres between the end of the
    knuckle block's blind bore and the palm's face, so the stub sits just below flush."""
    return math.floor(P.PALM_THICKNESS / 2 - P.NEUTRAL_AXIS_GAP / 2 - P.ABD_STUB_WALL)


def knuckle_dims(finger: str) -> tuple[float, float, float]:
    """Block width, thickness, and the z (finger frame) where its body must end so the
    proximal phalanx sweeps past it."""
    w, t = section(finger, 0.0)
    r_sweep = math.hypot(BEARING_JOINT.tongue_r + P.CLEARANCE, t / 2)
    return w, t, -(r_sweep + P.CLEARANCE)


# --- Helpers -----------------------------------------------------------------------
def _box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> cq.Workplane:
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))


def _y_cyl(r: float, h: float, x: float = 0.0, z: float = 0.0) -> cq.Workplane:
    """Cylinder about Y, centred on (x, 0, z), `h` long."""
    return cq.Workplane("XZ", origin=(x, 0, z)).circle(r).extrude(h / 2, both=True)


def _hole_minus_y(x: float, y_face: float, z: float, d: float, depth: float) -> cq.Workplane:
    """Blind hole from the face at y_face going towards -Y (XZ normal is -Y)."""
    return cq.Workplane("XZ", origin=(x, y_face + 0.5, z)).circle(d / 2).extrude(depth + 0.5)


def _hole_plus_y(x: float, y_face: float, z: float, d: float, depth: float) -> cq.Workplane:
    """Blind hole from the face at y_face going towards +Y."""
    return cq.Workplane("XZ", origin=(x, y_face + depth, z)).circle(d / 2).extrude(depth + 0.5)


# --- Knuckle block -----------------------------------------------------------------
def abd_anchor_x(finger: str) -> float:
    """Abduction tendon anchor offset from the abduction pivot: the tendon's moment arm."""
    return knuckle_dims(finger)[0] / 2 - P.MIN_WALL - P.TENDON_BORE / 2


def knuckle(finger: str) -> cq.Workplane:
    w, t, z_end = knuckle_dims(finger)
    a = P.KNUCKLE_ABD_TO_FLEX
    back = -a - w / 2 - 1.0
    body = _y_cyl(w / 2, t, z=-a).union(_box(-w / 2, w / 2, -t / 2, t / 2, -a, z_end))
    body = body.intersect(_box(-w, w, -t, t, back, z_end))
    body = body.union(_cheeks(BEARING_JOINT, w, 0.0, z_end, t / 2))
    gap = P.NEUTRAL_AXIS_GAP / 2
    hw = P.KNUCKLE_PASSAGE_HALF_W
    body = body.cut(_box(-hw, hw, -gap, gap, back, z_end + 1.0))  # flex-tendon window
    stub0 = gap + P.ABD_STUB_WALL
    h = t / 2 - stub0 + 1.0
    for s in (1, -1):
        body = body.cut(_y_cyl(P.ABD_PIN_BORE / 2, h, z=-a).translate((0, s * (stub0 + h / 2), 0)))
        x = s * abd_anchor_x(finger)
        # NEON-R7-4: step down to SERVO_SPOOL_ANCHOR_BORE (0.80 mm) over a MIN_WALL (1.60 mm)
        # bearing shoulder behind the ferrule pocket so flattened #1 crimp stadiums stay <= 43.6 MPa
        # (< 45 MPa PETG limit) at 27.4 N stall without shifting abduction moment arms.
        z_floor = z_end - P.FERRULE_POCKET_DEPTH
        z_step = z_floor - P.MIN_WALL
        body = body.cut(
            cq.Workplane("XY", origin=(x, 0, back)).circle(P.TENDON_BORE / 2).extrude(z_step - back)
        )
        body = body.cut(
            cq.Workplane("XY", origin=(x, 0, z_step - 0.5))
            .circle(P.SERVO_SPOOL_ANCHOR_BORE / 2)
            .extrude(z_end - z_step + 1.5)
        )
        body = body.cut(
            cq.Workplane("XY", origin=(x, 0, z_floor))
            .circle(P.FERRULE_POCKET_D / 2)
            .extrude(P.FERRULE_POCKET_DEPTH + 1.0)
        )
    return body


# --- Palm --------------------------------------------------------------------------
def _slot_cutter(finger: str) -> cq.Workplane:
    """The knuckle block and flexed phalanx swept over the abduction range, plus the
    pin bore and the tendon passage, placed in the hand frame."""
    w, t, z_end = knuckle_dims(finger)
    a, c, g = P.KNUCKLE_ABD_TO_FLEX, P.CLEARANCE, P.KNUCKLE_GAP
    reach = a + P.SLOT_REACH
    # Local frame: abduction axis on Y through the origin, flex axis at z = a.
    band = _box(-w / 2 - c, w / 2 + c, -t / 2 - g, t / 2 + g, 0.0, reach).union(_y_cyl(w / 2 + c, t + 2 * g))
    relief = _box(-w / 2 - c - 0.5, w / 2 + c + 0.5, -P.PALM_THICKNESS / 2 - 1.0, 0.0, a + z_end - c, reach)
    swept = band.union(relief)
    fan = P.FINGER_FAN_DEG[finger]
    lim = P.JOINT_BY_NAME[f"{finger}_mcp_abd"].hi + P.ABD_SWEEP_MARGIN_DEG
    n = P.ABD_SWEEP_STEPS
    cutter = None
    for k in range(n):
        piece = swept.rotate((0, 0, 0), (0, 1, 0), fan + lim * (2 * k / (n - 1) - 1))
        cutter = piece if cutter is None else cutter.union(piece)
    passage = _box(-(w / 2 - 1.0), w / 2 - 1.0, -3.0, 3.0, -P.PALM_PASSAGE_LEN, 0.0)
    cutter = cutter.union(passage.rotate((0, 0, 0), (0, 1, 0), fan))
    cutter = cutter.union(_y_cyl(P.ABD_PIN_PRESS / 2, P.PALM_THICKNESS + 2.0))
    return cutter.translate(abd_point(finger))


def palm() -> cq.Workplane:
    hw, ht, z0 = P.PALM_WIDTH / 2, P.PALM_THICKNESS / 2, P.WRIST_TO_PALM
    pts = [(-hw, z0), (hw, z0), (hw, mcp_point("index")[2] - P.PALM_EDGE_DROP)]
    for f in P.FINGER_NAMES:
        x, _, z = mcp_point(f)
        dx, _, dz = fan_dir(f)
        pts.append((x + P.MCP_INSET * dx, z + P.MCP_INSET * dz))
    pts.append((-hw, mcp_point("pinky")[2] - P.PALM_EDGE_DROP))
    body = cq.Workplane("XZ").polyline(pts).close().extrude(ht, both=True)
    body = body.edges("|Y").fillet(P.PALM_CORNER_R)

    cw = P.PALM_CAVITY_HALF_W
    body = body.cut(_box(-cw, cw, -ht + P.PALM_CAVITY_FLOOR, ht + 1, z0 + P.PALM_PROX_WALL, P.PALM_CAVITY_END_Z))
    # Thicken the +X cavity wall inward over the thenar pocket roof so the shifted thumb-base M3 inserts
    # and proximal +X cover M2 insert keep >= MIN_WALL (NEON-R16-1, CARBON-R17-1).
    body = body.union(_box(cw - P.PALM_THENAR_WALL_BOSS, cw + 0.5, P.THENAR_Y1, ht - P.PALM_COVER_T, z0 + P.PALM_PROX_WALL, P.THENAR_Z1))
    # Self-supporting 45 deg-ramped inward dorsal cavity wall bosses around the other three M2 cover
    # inserts ((-37, 40), (+37, 90), (-37, 90)) so all four M2 cover inserts keep >= 2.40 mm (>= MIN_WALL)
    # inner cavity walls with zero overhang > 45 deg and palm_cover untouched (OPUS-R17-1).
    tb, y_top = P.PALM_COVER_WALL_BOSS, ht - P.PALM_COVER_T
    y_bot = y_top - P.M2_INSERT_DEPTH - P.MIN_WALL  # 6.4 mm: full MIN_WALL below the y = 8.0 mm M2 insert floor
    for sx, bz0, bz1 in ((-1, z0 + P.PALM_PROX_WALL, 46.0), (1, 84.0, P.PALM_CAVITY_END_Z + 0.5), (-1, 84.0, P.PALM_CAVITY_END_Z + 0.5)):
        pts_b = [(sx * (cw + 0.5), y_bot - tb), (sx * cw, y_bot - tb), (sx * (cw - tb), y_bot), (sx * (cw - tb), y_top), (sx * (cw + 0.5), y_top)]
        if sx < 0:
            pts_b = list(reversed(pts_b))
        body = body.union(cq.Workplane("XY", origin=(0, 0, bz0)).polyline(pts_b).close().extrude(bz1 - bz0))
    rw, (rz0, rz1) = P.PALM_RECESS_HALF_W, P.PALM_RECESS_Z
    body = body.cut(_box(-rw, rw, ht - P.PALM_COVER_T, ht + 1, rz0, rz1))
    body = body.cut(_box(P.THENAR_X0, hw + 1, -ht - 1, P.THENAR_Y1, z0 - 1, P.THENAR_Z1))
    body = body.cut(
        cq.Workplane("XY", origin=(0, 0, z0 - 1)).circle(P.WRIST_TUNNEL_DIAMETER / 2).extrude(P.PALM_PROX_WALL + 2)
    )
    for x, y in P.WRIST_BOLTS:
        body = body.cut(
            cq.Workplane("XY", origin=(x, y, z0 - 1)).circle(P.M3_INSERT_D / 2).extrude(P.M3_INSERT_DEPTH + 1)
        )
    for z in P.THUMB_MOUNT_Z:
        body = body.cut(_hole_plus_y(P.THUMB_MOUNT_X, P.THENAR_Y1, z, P.M3_INSERT_D, P.M3_INSERT_DEPTH))
    for x, z in P.PALM_COVER_SCREWS:
        body = body.cut(_hole_minus_y(x, ht - P.PALM_COVER_T, z, P.M2_INSERT_D, P.M2_INSERT_DEPTH))
    for f in P.FINGER_NAMES:
        body = body.cut(_slot_cutter(f))
    # Liner comb (decisions M16): a rib across the cavity floor, just past the wrist tunnel, with a seat
    # for each finger tendon's liner. The thumb's liners pass beside it and leave by the thenar port.
    seats = liner_seats()
    cz0, cz1 = comb_z()
    half = P.PTFE_BORE / 2 + (P.LINER_SEAT_PITCH - P.PTFE_BORE)
    xs, ys = [x for x, _ in seats.values()], [y for _, y in seats.values()]
    body = body.union(_box(min(xs) - half, max(xs) + half, -ht + P.PALM_CAVITY_FLOOR - 0.5, max(ys) + half, cz0, cz1))
    body = body.cut(seat_cutter(list(seats.values()), cz0, 1))
    px, pz = P.THENAR_PORT_XZ
    body = body.cut(_y_cyl(P.THENAR_PORT_D / 2, 2 * P.PALM_CAVITY_FLOOR + 2.0, x=px, z=pz).translate((0, -ht, 0)))
    # Thumb rotation seats (decisions M20): the J13 pair runs straight from the pinion's drum into two seats
    # through the floor, beside the comb. The boss closes each seat all round on the cavity side.
    body = body.union(rot_boss()).cut(rot_seat_cutter())
    return body.cut(_arch_cutter())


def arch_centre() -> tuple[float, float]:
    """(x, z) of the palm arch: midway between the ulnar edge and the thenar pocket, over the
    middle of the cavity."""
    z0 = P.WRIST_TO_PALM + P.PALM_PROX_WALL
    return ((P.THENAR_X0 - P.PALM_WIDTH / 2) / 2, (z0 + P.PALM_CAVITY_END_Z) / 2)


def _arch_cutter() -> cq.Workplane:
    """Sphere whose cap is PALM_ARCH_DEPTH deep and PALM_ARCH_RADIUS wide on the palmar face."""
    d, rf = P.PALM_ARCH_DEPTH, P.PALM_ARCH_RADIUS
    rs = (rf * rf + d * d) / (2 * d)
    x, z = arch_centre()
    return cq.Workplane("XY").sphere(rs).translate((x, -P.PALM_THICKNESS / 2 + d - rs, z))


# Rows of the palm liner comb, dorsal to palmar: the extensor of each flex pair runs dorsal of its flexor.
COMB_ROWS = (("pip_flex", "extensor"), ("mcp_flex", "extensor"), ("mcp_abd", "+"), ("mcp_abd", "-"), ("mcp_flex", "flexor"), ("pip_flex", "flexor"))


def comb_z() -> tuple[float, float]:
    """z of the palm liner comb's proximal and distal faces."""
    z0 = P.WRIST_TO_PALM + P.PALM_PROX_WALL + P.PALM_COMB_GAP
    return z0, z0 + P.LINER_SEAT_DEPTH + P.LINER_SEAT_FLOOR


def liner_seats() -> dict[tuple[str, str, str], tuple[float, float]]:
    """(finger, joint, tendon) -> (x, y) of its liner seat in the palm comb: one column per
    finger, radial to ulnar, and one row per tendon."""
    pitch = P.LINER_SEAT_PITCH
    return {
        (f, joint, tendon): ((1.5 - col) * pitch, (2.5 - row) * pitch)
        for col, f in enumerate(P.FINGER_NAMES)
        for row, (joint, tendon) in enumerate(COMB_ROWS)
    }


def _seat(x: float, y: float, z_open: float, direction: int) -> cq.Workplane:
    """Liner seat along Z at (x, y): a PTFE_BORE hole LINER_SEAT_DEPTH deep from z_open, going
    in `direction`, then the bare-wire bore through the floor, flared where the rope leaves."""
    d, floor = P.LINER_SEAT_DEPTH, P.LINER_SEAT_FLOOR
    lo = z_open - 0.5 * direction
    seat = cq.Workplane("XY", origin=(x, y, min(lo, z_open + d * direction))).circle(P.PTFE_BORE / 2).extrude(d + 0.5)
    z_floor = z_open + d * direction
    flare = (
        cq.Workplane("XY", origin=(x, y, z_floor))
        .circle(P.TENDON_BORE / 2)
        .workplane(offset=(floor + 0.01) * direction)
        .circle(P.LINER_FLARE_D / 2)
        .loft()
    )
    return seat.union(flare)


def seat_cutter(xy: list[tuple[float, float]], z_open: float, direction: int) -> cq.Workplane:
    """Every seat of a liner comb as one cutter."""
    out = _seat(*xy[0], z_open, direction)
    for x, y in xy[1:]:
        out = out.union(_seat(x, y, z_open, direction))
    return out


# --- Thumb rotation (J13) seats (decisions M20) ---------------------------------------
@dataclass(frozen=True)
class RotSeat:
    """One J13 rope's straight run from the drum into the palm, in the plane of its groove.
    Points are (x, y) in the hand frame at height z; d is the rope's unit direction, drum to seat."""

    z: float  # the plane of the drum's groove
    sense: int  # +1: pulling this rope turns the drum counter-clockwise seen from +Z
    tangent: tuple[float, float]  # where the rope leaves the drum's pitch circle
    d: tuple[float, float]
    face: tuple[float, float]  # where its axis enters the palmar face
    mouth: tuple[float, float]  # where the rope leaves the seat's flared floor
    shoulder: tuple[float, float]  # the liner's end
    opening: tuple[float, float]  # where the liner leaves the boss

    def at(self, xy: tuple[float, float]) -> tuple[float, float, float]:
        return (xy[0], xy[1], self.z)

    @property
    def d3(self) -> tuple[float, float, float]:
        return (self.d[0], self.d[1], 0.0)

    @property
    def normal(self) -> tuple[float, float]:
        """Unit normal to the rope in its plane, on the side with the larger y."""
        n = (-self.d[1], self.d[0])
        return n if n[1] >= 0 else (-n[0], -n[1])


ROT_SEAT_WALL = 2 * P.NOZZLE  # two perimeters round a J13 seat, and between it and the palmar face


def rot_seats() -> list[RotSeat]:
    """The two J13 seats, the drum's proximal groove first. Each rope's axis is the tangent to the
    drum's pitch circle that crosses the top of the cavity floor at THUMB_ROT_SEAT_X, on the side
    THUMB_ROT_SENSE gives. The seat sits as near the palmar face as leaves ROT_SEAT_WALL under it."""
    from cad.thumb import drum_grooves  # cad.thumb imports this module

    r, ht = P.SERVO_SPOOL_PCD / 2, P.PALM_THICKNESS / 2
    out = []
    for (cx, cy, z), x_floor, sense in zip(drum_grooves(), P.THUMB_ROT_SEAT_X, P.THUMB_ROT_SENSE):
        qx, qy = x_floor - cx, -ht + P.PALM_CAVITY_FLOOR - cy
        dist = math.hypot(qx, qy)
        base, swing = math.atan2(qy, qx), math.acos(r / dist)
        for side in (1, -1):
            a = base + side * swing
            t = (cx + r * math.cos(a), cy + r * math.sin(a))
            d = ((cx + qx - t[0]), (cy + qy - t[1]))
            n = math.hypot(*d)
            d = (d[0] / n, d[1] / n)
            if (-math.sin(a) * d[0] + math.cos(a) * d[1] > 0) == (sense > 0):
                break
        along = lambda s: (t[0] + s * d[0], t[1] + s * d[1])  # noqa: E731
        s_face = (-ht - t[1]) / d[1]
        # the seat's hole stays ROT_SEAT_WALL inside the palmar face: its lowest edge is |d_x| x radius below the axis
        s_shoulder = s_face + max(P.LINER_SEAT_FLOOR, (ROT_SEAT_WALL + abs(d[0]) * P.PTFE_BORE / 2) / d[1])
        out.append(
            RotSeat(z, sense, t, d, along(s_face), along(s_shoulder - P.LINER_SEAT_FLOOR), along(s_shoulder), along(s_shoulder + P.LINER_SEAT_DEPTH))
        )
    return out


def _hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Convex hull of 2D points, counter-clockwise (Andrew's monotone chain)."""
    pts = sorted(set(points))

    def half(seq):
        h: list[tuple[float, float]] = []
        for p in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h[:-1]

    return half(pts) + half(reversed(pts))


def rot_boss() -> cq.Workplane:
    """Boss on the cavity floor round the J13 seats: for each seat a slab in its groove's plane, a
    sleeve of ROT_SEAT_WALL round the seat's hole and everything under the sleeve down to the floor,
    so it prints without support with the palmar face down. Its end face is square to the liner."""
    w = P.PTFE_BORE / 2 + ROT_SEAT_WALL
    y_floor = -P.PALM_THICKNESS / 2 + P.PALM_CAVITY_FLOOR - 0.5  # into the floor, so the two fuse
    out = None
    for seat in rot_seats():
        nx, ny = seat.normal
        corners = [(p[0] + s * w * nx, p[1] + s * w * ny) for p in (seat.mouth, seat.opening) for s in (1, -1)]
        outline = _hull(corners + [(x, y_floor) for x, _ in corners])
        slab = cq.Workplane("XY", origin=(0, 0, seat.z - w)).polyline(outline).close().extrude(2 * w)
        out = slab if out is None else out.union(slab)
    reach = P.PALM_WIDTH
    return out.intersect(_box(-reach, reach, y_floor, reach, 0.0, 2 * reach))  # nothing of it below the floor


def _axis_cutter(seat: RotSeat) -> cq.Workplane:
    """A liner seat along a J13 rope's axis: a relief from outside the palmar face to the mouth, the
    flared bare-wire floor, then the PTFE_BORE hole to the opening."""

    def plane(xy: tuple[float, float]) -> cq.Workplane:
        return cq.Workplane(cq.Plane(origin=seat.at(xy), xDir=(0, 0, 1), normal=seat.d3))

    back = math.dist(seat.face, seat.mouth) + 3.0
    relief = plane(seat.mouth).circle(P.LINER_FLARE_D / 2).extrude(-back)
    flare = plane(seat.mouth).circle(P.LINER_FLARE_D / 2).workplane(offset=P.LINER_SEAT_FLOOR + 0.01).circle(P.TENDON_BORE / 2).loft()
    hole = plane(seat.shoulder).circle(P.PTFE_BORE / 2).extrude(P.LINER_SEAT_DEPTH + 0.5)
    return relief.union(flare).union(hole)


def rot_seat_cutter() -> cq.Workplane:
    a, b = (_axis_cutter(seat) for seat in rot_seats())
    return a.union(b)


def palm_cover() -> cq.Workplane:
    c, ht = P.CLEARANCE, P.PALM_THICKNESS / 2
    hw = P.PALM_RECESS_HALF_W - c
    z0, z1 = P.PALM_RECESS_Z[0] + c, P.PALM_RECESS_Z[1] - c
    plate = _box(-hw, hw, ht - P.PALM_COVER_T, ht, z0, z1)
    y_mid = ht - P.PALM_COVER_T / 2  # _y_cyl is centred on y = 0; move each hole onto the plate
    for x, z in P.PALM_COVER_SCREWS:
        hole = _y_cyl(P.M2_CLEAR / 2, P.PALM_COVER_T + 2.0, x=x, z=z).translate((0, y_mid, 0))
        plate = plate.cut(hole)
    return plate


def all_parts() -> dict[str, cq.Workplane]:
    parts = {"palm": palm(), "palm_cover": palm_cover()}
    parts.update({f"knuckle_{f}": knuckle(f) for f in P.FINGER_NAMES})
    return parts


if __name__ == "__main__":
    for name, wp in all_parts().items():
        shape = wp.val()
        bb = shape.BoundingBox()
        print(
            f"{name:16s} valid={shape.isValid()} solids={len(wp.solids().vals())} "
            f"vol={shape.Volume():8.0f} bbox=({bb.xlen:.1f}, {bb.ylen:.1f}, {bb.zlen:.1f})"
        )
