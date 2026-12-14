"""hand1 forearm: clamshell shells, servo spine, tendon spools, roll hub and roll base.

Layout (docs/decisions.md M3, M14). The forearm runs from FOREARM_START_Z down to
FOREARM_END_Z. Dorsal and palmar half-tubes clamp the spine plate between them with
bolted ears. Each MG90S drops through a spine cutout and hangs on its tabs. The +Y and
-Y rows are staggered half a tier, so each body passes between the opposite face's
spools. Each servo drives one two-groove spool. Below the MG90S tiers, the pitch
MG996R (J16) hangs through the spine from its +Y face, lying across the forearm with
its shaft on the +X side of the axis, under its spool (decisions L2). The yaw MG996R lies along
the forearm below it, shaft first through the spine, and four sheaves on forks bring the wrist
ropes to the two spools (cad/wrist_bay.py; decisions M22). Each shell is printed in two lengths. The
roll MG996R stands in the roll base with its shaft on the forearm axis and turns the
roll hub, which carries the shells (J18). Under the hub, the ribbon clock spring that carries the servo signals
across the roll joint is wound on a floor ring in the base, round the hub's skirt (decisions E10). The Pico and
the PCA9685 boards are on the bench, not in the base.

Every part is built in the hand frame at the home pose, except the spool, which is
built in its own frame: axis on Z, z = 0 at the horn face. Every dimension comes from
cad/parameters.py. The servo and bench-supply envelopes are nominal boxes used only by the
clash check.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cadquery as cq

from cad import parameters as P
from cad.palm import _box, _hull
from cad.thumb import _zcyl
from cad.wrist import _overlap, wrist_base

R_OUT = P.FOREARM_DIAMETER / 2
R_IN = R_OUT - P.FOREARM_WALL
T2 = P.SPINE_THICKNESS / 2
Z_TOP, Z_END = P.FOREARM_START_Z, P.FOREARM_END_Z
BASE_R = P.FOREARM_BASE_DIAMETER / 2
BASE_R_IN = BASE_R - P.ROLL_BASE_WALL
BASE_Z0 = Z_END - P.FOREARM_BASE_LENGTH
BASE_Z1 = Z_END - P.ROLL_BASE_RIM_DROP  # lowered cup rim clearing rotating radial M3 x 6 roll_hub heads (NEON-R16-2)
FLOOR_Z = BASE_Z0 + P.ROLL_BASE_FLOOR
HUB_Z0 = Z_END - P.ROLL_HUB_T
MG996R_TOP = HUB_Z0 - P.ROLL_HUB_SPIGOT - P.HORN_GAP  # the hub's spigot reaches down to the horn (decisions E10)
MG996R_X = -(P.MG996R.length / 2 - P.MG996R.shaft_offset)  # body centre; shaft on the roll axis
MG996R_TAB_Z = MG996R_TOP - P.MG996R.height + P.MG996R.tab_height
# Clock spring (decisions E10): the band, the hub's skirt inside it and the floor ring under it.
BAND_H = P.RIBBON_LAYER_CONDUCTORS * P.RIBBON_PITCH  # the band stands on its edge in the coil
BAND_T = P.RIBBON_LAYERS * P.RIBBON_LAYER_T
SERVO_CORNER_R = math.hypot(abs(MG996R_X) + P.MG996R.length / 2, P.MG996R.width / 2)  # the roll servo's farthest body corner
SKIRT_R0 = SERVO_CORNER_R + P.ROLL_SKIRT_GAP
SKIRT_R1 = SKIRT_R0 + P.ROLL_SKIRT_T
HEADS_TOP = MG996R_TAB_Z + P.MG996R.tab_thickness + P.M3_HEAD_H  # the roll servo's tab screws, heads up
COIL_FLOOR_Z0 = HEADS_TOP + P.ROLL_COIL_FLOOR_GAP
COIL_FLOOR_Z1 = COIL_FLOOR_Z0 + P.ROLL_COIL_FLOOR_T
SKIRT_Z0 = COIL_FLOOR_Z1 + 0.5  # the skirt turns just above the floor ring
SPOOL_GROOVE_Z = (P.SPOOL_HEIGHT / 3, 2 * P.SPOOL_HEIGHT / 3)  # a servo spool's two grooves, above its horn face
SEAT_LEN = P.LINER_SEAT_DEPTH + P.LINER_SEAT_FLOOR  # a liner seat along its axis: the hole and its flared floor
SEAT_W = P.PTFE_BORE / 2 + P.ROW_COMB_WALL  # half width of the sleeve of comb round a seat
F_REACH = P.FOREARM_DIAMETER  # further than anything in the forearm
ROW_COMB_T = P.SERVO_TIER_PITCH / 2 - (P.MG90S.width + 2 * P.CLEARANCE) - 2 * P.ROW_COMB_GAP  # the web between two rows of cutouts, less the gaps


# --- Shared placement (the kinematics and clash test reuse these) -----------------
def end_boss_xy() -> list[tuple[float, float]]:
    """Insert bosses at both shell ends, on the wrist-base bolt circle."""
    r, n = P.WRIST_BASE_BOLT_R, P.WRIST_BASE_BOLT_N
    angles = [math.radians(45.0 + k * 360.0 / n) for k in range(n)]
    return [(r * math.cos(a), r * math.sin(a)) for a in angles]


def boss_angles() -> list[float]:
    """Angles about Z of the shells' end bosses and of the hub's posts, degrees."""
    return [45.0 + k * 360.0 / P.WRIST_BASE_BOLT_N for k in range(P.WRIST_BASE_BOLT_N)]


HUB_SCREW_Z = Z_END + P.SHELL_BOSS_LEN / 2  # the four radial screws that hold the shells to the hub's posts


def _radial(angle: float, r: float, r0: float, r1: float, z: float) -> cq.Workplane:
    """Cylinder of radius r along the radial line at `angle` degrees about Z, from radius r0 to r1, at height z."""
    return cq.Workplane("YZ", origin=(r0, 0, z)).circle(r).extrude(r1 - r0).rotate((0, 0, 0), (0, 0, 1), angle)


def slots() -> list[tuple[int, int, int, float]]:
    """(tier, side, column, z) of every MG90S slot. Side +1 hangs on the +Y face,
    column +1 is on the radial (+X) side, z is the body centre. Tier-0 dorsal (J01/J02)
    stays at SERVO_ROW0_DORSAL_Z, tier-0 palmar (J03/J04) sits at SERVO_ROW0_PALMAR_Z,
    tier-1 dorsal (J05/J06) starts at SERVO_ROW1_DORSAL_Z (18.0 mm below J03/J04 so its
    outer liner sleeves clear J03/J04 completely), and the remaining rows step uniformly
    by SERVO_TIER_PITCH / 2 (NEON-R17-1, NEON-R18-1)."""
    out = []
    half = P.SERVO_TIER_PITCH / 2
    for tier in range(P.SERVO_TIERS):
        for side in (1, -1):
            if tier == 0 and side > 0:
                z = P.SERVO_ROW0_DORSAL_Z
            elif tier == 0 and side < 0:
                z = P.SERVO_ROW0_PALMAR_Z
            else:
                idx = 2 * tier + (0 if side > 0 else 1) - 2  # 0 for (1,+1), 1 for (1,-1), ..., 5 for (3,-1)
                z = round(P.SERVO_ROW1_DORSAL_Z - idx * half, 4)
            for col in (1, -1):
                out.append((tier, side, col, z))
    return out


def servo_y_offset(side: int, z: float) -> float:
    """Additional +Y shift (mm) of an MG90S row relative to the nominal spine face,
    from P.SERVO_ROW_Y_OFFSET: J03/J04 (tier 0, side -1) recesses +1.22 mm into the -Y
    spine face (backed by a +1.22 mm +Y boss), J05/J06 (tier 1, side +1) rises +0.87 mm
    on a +Y tab riser pad, and lower rows J07-J15 rise 0.40 mm outward on their own spine
    faces so every outer liner sleeve clears its opposite servo body (NEON-R17-1, NEON-R18-1)."""
    for tier, sd, _, rz in slots():
        if sd == side and abs(rz - z) < 1e-3:
            return P.SERVO_ROW_Y_OFFSET.get((tier, sd), 0.0)
    return 0.0


def spool_axis(side: int, col: int, z: float) -> tuple[float, float, float]:
    """Centre of a spool's horn face in the hand frame. The shaft sits at the body's
    inner end, so the two spools on one face clear each other."""
    s = P.MG90S
    x = col * (P.SERVO_COLUMN_X - (s.length / 2 - s.shaft_offset))
    y = side * (T2 - s.tab_height + s.height + P.HORN_GAP) + servo_y_offset(side, z)
    return (x, y, z)


def servo_spool_clock_deg(side: int, col: int) -> float:
    """Local +Z clocking angle (deg) of an MG90S spool on its centred 1500 us spline (NEON-R7-2,
    OPUS-R7-4): dorsal -X slots (J02, J06, J10, J14, parity='ccw') rotate 180 deg so their
    open-side crimper bays face outward (-X), away from overhead liner_thumb_cmc_rot a and
    maintaining >= CLEARANCE across the full +/-9 deg MG90S spline indexing step."""
    return 180.0 if (side > 0 and col < 0) else 0.0


def place_spool(wp: cq.Workplane, side: int, col: int, z: float) -> cq.Workplane:
    """Spool frame to hand frame: local +Z points away from the spine."""
    clk = servo_spool_clock_deg(side, col)
    if clk:
        wp = wp.rotate((0, 0, 0), (0, 0, 1), clk)
    return wp.rotate((0, 0, 0), (1, 0, 0), -90.0 * side).translate(spool_axis(side, col, z))


def mg90s_envelope(side: int, col: int, z: float) -> cq.Workplane:
    """Nominal MG90S body plus tabs, hanging on its spine seat (y = side * T2 + servo_y_offset)."""
    s = P.MG90S
    xc = col * P.SERVO_COLUMN_X
    dy = servo_y_offset(side, z)
    yb, yt = sorted((side * (T2 - s.tab_height) + dy, side * (T2 - s.tab_height + s.height) + dy))
    ya, yc = sorted((side * T2 + dy, side * (T2 + s.tab_thickness) + dy))
    zb, zt = z - s.width / 2, z + s.width / 2
    body = _box(xc - s.length / 2, xc + s.length / 2, yb, yt, zb, zt)
    return body.union(_box(xc - s.tab_span / 2, xc + s.tab_span / 2, ya, yc, zb, zt))


def mg90s_tab_screws(
    head_d: float = P.MG90S_TAB_SCREW_HEAD_D,
    head_h: float = P.MG90S_TAB_SCREW_HEAD_H,
    shank_d: float = P.MG90S_TAB_SCREW_SHANK_D,
    shank_l: float = P.MG90S_TAB_SCREW_MAX_L,
    *,
    include_spare: bool = False,
    protruding_only: bool = False,
) -> cq.Workplane:
    """Conservative solids for all 30 active MG90S tab mounting screws (32 if include_spare):
    head cylinder (covering both servo-bag Ø4.5 x 1.7 mm pan/washer heads and BOM kit
    Ø3.8 x 2.0 mm ISO 4762 M2 SHCS) unioned with an ST2.2 Ø2.2 mm shank up to shank_l under
    the head (OPUS-R18-1). With protruding_only=True (for forearm_items() clash checks against
    spine and servo envelopes), only the head and the far-face protruding shank tip past the
    spine's opposite face are included."""
    s = P.MG90S
    r_head = head_d / 2
    r_shank = shank_d / 2
    out = None
    for (_, side, col, z), joint in zip(slots(), slot_joints()):
        if joint == "spare" and not include_spare:
            continue
        dy = servo_y_offset(side, z)
        xc = col * P.SERVO_COLUMN_X
        y_base = side * (T2 + s.tab_thickness) + dy
        y_far = -side * (T2 + max(0.0, -side * dy))
        y_tip = y_base - side * shank_l
        protrude = side * (y_far - y_tip)
        for d in (1, -1):
            hx = xc + d * s.hole_spacing / 2
            head = cq.Workplane("XY").add(cq.Solid.makeCylinder(r_head, head_h, cq.Vector(hx, y_base, z), cq.Vector(0, side, 0)))
            if shank_l > 0.0:
                if protruding_only:
                    if protrude > 1e-6:
                        tip = cq.Workplane("XY").add(
                            cq.Solid.makeCylinder(r_shank, protrude, cq.Vector(hx, y_far, z), cq.Vector(0, -side, 0))
                        )
                        head = head.union(tip)
                else:
                    shank = cq.Workplane("XY").add(
                        cq.Solid.makeCylinder(r_shank, shank_l, cq.Vector(hx, y_base, z), cq.Vector(0, -side, 0))
                    )
                    head = head.union(shank)
            out = head if out is None else out.union(head)
    return out


def mg90s_tab_screw_heads(
    head_d: float = P.MG90S_TAB_SCREW_HEAD_D,
    head_h: float = P.MG90S_TAB_SCREW_HEAD_H,
    *,
    include_spare: bool = False,
) -> cq.Workplane:
    """Head-only conservative cylinders for all 30 active MG90S tab mounting screws (32 if include_spare);
    see mg90s_tab_screws() for the full head + Ø2.2 x 8.0 mm shank model (NEON-R17-1, OPUS-R18-1)."""
    return mg90s_tab_screws(head_d, head_h, shank_l=0.0, include_spare=include_spare)


def wrist_servos() -> list[tuple[str, int, float]]:
    """(joint name, flip, z) of each wrist MG996R that lies across the forearm: the pitch servo alone, since M22.
    flip is the side of the forearm axis the shaft sits on, z is the body centre. The yaw servo lies along
    the forearm below it: cad.wrist_bay.yaw_servo()."""
    return [("wrist_pitch", 1, min(z for *_, z in slots()) - P.WRIST_SERVO_GAP)]


def wrist_spool_axis(flip: int, z: float) -> tuple[float, float, float]:
    """Centre of a wrist spool's horn face in the hand frame, on the +Y side."""
    s = P.MG996R
    x = flip * (s.length / 2 - s.shaft_offset - P.WRIST_SERVO_X)
    return (x, T2 - s.tab_height + s.height + P.HORN_GAP, z)


def place_wrist_spool(wp: cq.Workplane, flip: int, z: float) -> cq.Workplane:
    return wp.rotate((0, 0, 0), (1, 0, 0), -90.0).translate(wrist_spool_axis(flip, z))


def wrist_servo_envelope(flip: int, z: float) -> cq.Workplane:
    """Nominal MG996R body plus tabs, hanging on the +Y spine face, body along X."""
    s = P.MG996R
    xc = -flip * P.WRIST_SERVO_X
    y0 = T2 - s.tab_height
    zb, zt = z - s.width / 2, z + s.width / 2
    body = _box(xc - s.length / 2, xc + s.length / 2, y0, y0 + s.height, zb, zt)
    return body.union(_box(xc - s.tab_span / 2, xc + s.tab_span / 2, T2, T2 + s.tab_thickness, zb, zt))


def roll_servo_holes() -> list[tuple[float, float]]:
    """(x, y) of the roll MG996R's four tab holes: two per tab, MG996R_HOLE_PITCH_W apart."""
    s = P.MG996R
    return [(MG996R_X + d * s.hole_spacing / 2, e * P.MG996R_HOLE_PITCH_W / 2) for d in (1, -1) for e in (1, -1)]


def mg996r_envelope() -> cq.Workplane:
    s = P.MG996R
    hw = s.width / 2
    body = _box(MG996R_X - s.length / 2, MG996R_X + s.length / 2, -hw, hw, MG996R_TOP - s.height, MG996R_TOP)
    tabs = _box(
        MG996R_X - s.tab_span / 2, MG996R_X + s.tab_span / 2, -hw, hw, MG996R_TAB_Z, MG996R_TAB_Z + s.tab_thickness
    )
    return body.union(tabs)


def wrist_spool_r(joint: str) -> float:
    """Outer radius of a wrist spool: its flange, or its base disc round the horn."""
    return max(P.WRIST_SPOOL_PCD[joint] / 2 + P.WRIST_SPOOL_FLANGE, P.MG996R_HORN_D / 2 + P.HORN_CLEAR + P.WRIST_SPOOL_WEB)


def shell_windows(side: int) -> list[tuple[float, float, float]]:
    """(half width in X, z0, z1) of the spool windows in a shell (decisions M17): one per
    MG90S row on that face, and one over that face's wrist spool."""
    top = Z_TOP - P.SHELL_WINDOW_RIM
    reach = P.SPOOL_FLANGE_D / 2 + P.MG90S_WINDOW_REACH
    half = abs(spool_axis(1, 1, 0.0)[0]) + P.SERVO_SPOOL_PCD / 2 + P.MG90S_WINDOW_SIDE
    out = [(half, z - reach, min(z + reach, top)) for z in sorted({z for _, s, _, z in slots() if s == side}, reverse=True)]
    if side > 0:  # over the pitch spool
        ws = [(abs(wrist_spool_axis(flip, z)[0]), z, name) for name, flip, z in wrist_servos()]
    else:  # over the yaw spool, which stands on the palmar face (decisions M22)
        from cad import wrist_bay

        c = wrist_bay.yaw_spool()[0]
        ws = [(abs(float(c[0])), float(c[2]), "wrist_yaw")]
    half = max(x + P.WRIST_SPOOL_PCD[n] / 2 for x, _, n in ws) + P.SHELL_WINDOW_SIDE
    z0 = max(min(z - wrist_spool_r(n) for _, z, n in ws) - P.SHELL_WINDOW_REACH, Z_END + P.SHELL_BOSS_LEN)  # above the hub's posts
    out.append((half, z0, max(z + wrist_spool_r(n) for _, z, n in ws) + P.SHELL_WINDOW_REACH))
    return out


# --- Row combs and the liner throat (decisions M21) ---------------------------------
def slot_joints() -> list[str]:
    """Joint name of the servo in each slot of slots(), 'spare' for the empty one."""
    return [j.name for j in P.JOINTS if j.servo == "MG90S"] + ["spare"]


def row_comb_z(z_row: float) -> tuple[float, float]:
    """z of the two faces of the row comb above the row of servos centred on z_row."""
    z0 = z_row + P.MG90S.width / 2 + P.CLEARANCE + P.ROW_COMB_GAP
    return z0, z0 + ROW_COMB_T


def groove_y(side: int, groove: int, z_row: float = 0.0) -> float:
    """The plane of a servo spool's groove on a face: 0 is the groove nearer the servo."""
    return spool_axis(side, 1, z_row)[1] + side * SPOOL_GROOVE_Z[groove]


@dataclass(frozen=True)
class RowSeat:
    """One rope's seat in a row comb and its straight run to the spool, in the plane y of its
    groove. Points are (x, z); d is the rope's unit direction from the seat to the spool."""

    joint: str  # the spool's joint, or 'spare'
    kind: str  # 'inner': the groove nearer the servo, from the forearm's axis. 'outer': the other groove, from outside the spool
    side: int
    col: int
    y: float
    centre: tuple[float, float]  # the spool's axis
    tangent: tuple[float, float]  # where the rope meets the spool's pitch circle
    d: tuple[float, float]
    mouth: tuple[float, float]  # where the rope leaves the seat's flared floor
    shoulder: tuple[float, float]  # the liner's end
    opening: tuple[float, float]  # where the liner enters the comb

    def at(self, xz: tuple[float, float]) -> tuple[float, float, float]:
        return (xz[0], self.y, xz[1])

    @property
    def d3(self) -> tuple[float, float, float]:
        return (self.d[0], 0.0, self.d[1])

    @property
    def tilt_deg(self) -> float:
        """The seat's angle from the forearm's axis."""
        return math.degrees(math.atan2(abs(self.d[0]), -self.d[1]))

    @property
    def winds(self) -> int:
        """Which way its spool turns to wind this rope on, seen from the spool's horn: +1 counter-clockwise, -1
        clockwise. The two spools of a row mirror each other, so their inner ropes wind on opposite ways. tools/turns.py
        takes a joint's horn turn from the seat of the tendon its angle rises on (decisions E9)."""
        rx, rz = self.tangent[0] - self.centre[0], self.tangent[1] - self.centre[1]
        return int(math.copysign(1.0, (rz * self.d[0] - rx * self.d[1]) * self.side))


def _row_seat(joint: str, kind: str, side: int, col: int, z_row: float) -> RowSeat:
    ax, _, az = spool_axis(side, col, z_row)
    r = P.SERVO_SPOOL_PCD / 2
    z0, z1 = row_comb_z(z_row)
    inner = kind == "inner"
    x = col * (P.ROW_COMB_INNER_X if inner else P.ROW_COMB_OUTER_X)

    def run(zm: float) -> tuple[tuple[float, float], tuple[float, float]]:
        """Tangent point and direction of the rope from a mouth at (x, zm): the tangent on the mouth's own side of the spool."""
        vx, vz = x - ax, zm - az
        base, swing = math.atan2(vz, vx), math.acos(r / math.hypot(vx, vz))
        pts = [(ax + r * math.cos(base + sg * swing), az + r * math.sin(base + sg * swing)) for sg in (1, -1)]
        t = min(pts, key=lambda q: abs(q[0])) if inner else max(pts, key=lambda q: abs(q[0]))
        n = math.hypot(t[0] - x, t[1] - zm)
        return t, ((t[0] - x) / n, (t[1] - zm) / n)

    # An inner seat's mouth is on the comb's face towards the spool. An outer seat's is ROW_COMB_GAP clear of
    # the path its own row's servo drops in by, so its sleeve stands past the comb's other face (row_comb).
    zm = z0 if inner else z_row + P.MG90S.width / 2 + P.ROW_COMB_GAP
    t, d = run(zm)
    back = lambda dist: (x - dist * d[0], zm - dist * d[1])  # noqa: E731
    return RowSeat(joint, kind, side, col, groove_y(side, 0 if inner else 1, z_row), (ax, az), t, d, (x, zm), back(P.LINER_SEAT_FLOOR), back(SEAT_LEN))


def row_seats() -> list[RowSeat]:
    """Every seat of every row comb: for each servo slot its inner seat, then its outer one."""
    return [_row_seat(joint, kind, side, col, z) for joint, (_, side, col, z) in zip(slot_joints(), slots()) for kind in ("inner", "outer")]


def joint_seats(joint: str) -> list[RowSeat]:
    """A joint's two seats: [inner, outer]. Its first tendon (the extensor of a flex pair) takes the inner one."""
    return [s for s in row_seats() if s.joint == joint]


def comb_rows() -> list[tuple[int, float]]:
    """(side, z of the servo row) of every row comb, from the wrist end."""
    return sorted({(side, z) for _, side, _, z in slots()}, key=lambda r: -r[1])




def _xz_prism(points: list[tuple[float, float]], y0: float, y1: float) -> cq.Workplane:
    """Prism on an outline in the XZ plane, from y0 to y1."""
    lo, hi = min(y0, y1), max(y0, y1)
    plane = cq.Plane(origin=(0, lo, 0), xDir=(1, 0, 0), normal=(0, 1, 0))  # local (u, v) = (x, -z)
    return cq.Workplane(plane).polyline([(x, -z) for x, z in points]).close().extrude(hi - lo)


def _sleeve(seat: RowSeat) -> cq.Workplane:
    """The comb round one seat: SEAT_W either side of its axis, from its mouth to its opening."""
    nx, nz = -seat.d[1], seat.d[0]
    pts = [(p[0] + sg * SEAT_W * nx, p[1] + sg * SEAT_W * nz) for p in (seat.mouth, seat.opening) for sg in (1, -1)]
    return _xz_prism(_hull(pts), seat.y - SEAT_W, seat.y + SEAT_W)


def comb_base_y(side: int, z_row: float = 0.0) -> float:
    """Top of a row comb's wall between its towers: just under the spools."""
    return spool_axis(side, 1, z_row)[1] - side * P.ROW_COMB_SPOOL_GAP


def row_comb(side: int, z_row: float) -> cq.Workplane:
    """The row comb above the row of servos at z_row on one face, in the hand frame: a wall
    across the spine on the web between two rows of cutouts, a tower on the axis with the two
    inner seats, a tower outside each spool with an outer seat, and a gate on the axis for the
    inner liners of the rows further down."""
    z0, z1 = row_comb_z(z_row)
    seats = [s for s in row_seats() if s.side == side and abs(s.centre[1] - z_row) < 1e-6]
    xs = [p[0] + sg * SEAT_W for s in seats for p in (s.mouth, s.opening) for sg in (1, -1)]
    half = max(abs(x) for x in xs)
    y_base = comb_base_y(side, z_row)

    def slab(x0: float, x1: float, y_top: float) -> cq.Workplane:
        lo, hi = sorted((side * (T2 - 0.5), y_top))
        return _box(x0, x1, lo, hi, z0, z1)

    part = slab(-half, half, y_base)
    for kind in ("inner", "outer"):
        group = [s for s in seats if s.kind == kind]
        top = group[0].y + side * SEAT_W
        if kind == "inner":
            reach = P.ROW_COMB_INNER_X + SEAT_W - P.NOZZLE  # the sleeves stand a little proud of it; a square corner there would come too near the spools
            part = part.union(slab(-reach, reach, top))
        for s in group:
            if kind == "outer":
                x0, x1 = sorted(p[0] + sg * SEAT_W for p in (s.mouth, s.opening) for sg in (1, -1))[:: 3]
                part = part.union(slab(x0, x1, top))
            part = part.union(_sleeve(s))
    g0, g1 = sorted(side * g for g in P.ROW_COMB_GATE_BY_SIDE[side])
    gate = P.LINER_LANE_PITCH / 2 + P.ROW_COMB_GATE_FIT
    part = part.cut(_box(-gate, gate, g0, g1, z0 - 1.0, z1 + SEAT_LEN))
    # The other face's servos come through the spine just past the comb, towards the wrist. With R19's
    # row spacing (J05/J06 18.0 mm below J03/J04 and J07-J15 raised 0.40 mm outward), every outer seat's
    # 3.0 mm sleeve clears the opposite servo by >= ROW_COMB_GAP with zero cutback (NEON-R18-1); keep the
    # guarded cut so any future row shift that infringes ROW_COMB_GAP is caught by per-seat collar tests.
    s, gap = P.MG90S, P.ROW_COMB_GAP
    opp_rows = [z for _, sd, _, z in slots() if sd == -side and z > z_row]
    if opp_rows:
        opp_z = min(opp_rows)
        opp_dy = servo_y_offset(-side, opp_z)
        body_z = opp_z - s.width / 2 - gap
        # Opposite-face servo body reaches side*(s.tab_height - T2) + opp_dy on this face.
        y0, y1 = sorted((-side * F_REACH, side * (s.tab_height - T2 + gap) + opp_dy))
        for col in (1, -1):
            x0, x1 = sorted((col * (P.SERVO_COLUMN_X - s.length / 2 - gap), col * (P.SERVO_COLUMN_X + s.length / 2 + gap)))
            cut_box = _box(x0, x1, y0, y1, body_z, body_z + s.width)
            if _overlap(part, cut_box) > 1e-6:
                part = part.cut(cut_box)
    for s in seats:
        part = part.cut(_seat_cutter(s))
    return part


def _seat_cutter(seat: RowSeat) -> cq.Workplane:
    """A liner seat on a row seat's axis: the flared bare-wire floor from the mouth, then the PTFE_BORE hole to the opening."""

    def plane(xz: tuple[float, float]) -> cq.Workplane:
        return cq.Workplane(cq.Plane(origin=seat.at(xz), xDir=(0, 1, 0), normal=tuple(-v for v in seat.d3)))

    flare = plane(seat.mouth).circle(P.LINER_FLARE_D / 2).workplane(offset=P.LINER_SEAT_FLOOR + 0.01).circle(P.TENDON_BORE / 2).loft()
    hole = plane(seat.shoulder).circle(P.PTFE_BORE / 2).extrude(P.LINER_SEAT_DEPTH + 2.0)  # on past the opening: nothing of the comb is in the liner's way
    lip = plane(seat.mouth).circle(P.LINER_FLARE_D / 2).extrude(-0.5)
    return flare.union(hole).union(lip)


THROAT_Z = (Z_TOP, Z_TOP + P.WRIST_BASE_T)  # the throat stands in the wrist base's bore


def throat_slots(side: int) -> list[tuple[float, float]]:
    """(x, y) of each liner's place in the throat on one face, row by row from the spine."""
    pitch = P.LINER_LANE_PITCH
    out = []
    for row, (x0, n) in enumerate(P.THROAT_ROWS):
        out += [(x0 - k * pitch, side * _throat_row_y(row)) for k in range(n)]
    return out


def _throat_row_y(row: int) -> float:
    """Distance of a row of the throat from the spine's mid-plane: the first lies CLEARANCE off the
    spine's face, and each next one sits in the hollows of the row before."""
    return T2 + P.CLEARANCE + P.PTFE_TUBE_OD / 2 + row * P.LINER_LANE_PITCH * math.sqrt(3) / 2


def _throat_windows(side: int, grow: float = 0.0) -> cq.Workplane:
    """The throat's opening on one face: one slot per row of liners, the rows open to each other
    and the first open to the spine's face. With `grow`, the same outline that much larger."""
    half = P.PTFE_TUBE_OD / 2 + P.THROAT_FIT + grow
    out = None
    for row, (x0, n) in enumerate(P.THROAT_ROWS):
        yc = _throat_row_y(row)
        y_in = T2 if row == 0 else _throat_row_y(row - 1)  # down to the spine's face, or into the row before
        y0, y1 = sorted((side * y_in, side * (yc + half)))
        box = _box(x0 - (n - 1) * P.LINER_LANE_PITCH - half, x0 + half, y0, y1, THROAT_Z[0], THROAT_Z[1])
        out = box if out is None else out.union(box)
    return out


def throat() -> cq.Workplane:
    """Frame on the spine's wrist end with one stepped window per face. Every finger and thumb
    liner passes it on its way from the gimbal into the forearm. It stands in the wrist base's bore."""
    part = None
    for side in (1, -1):
        frame = _throat_windows(side, grow=P.THROAT_WALL)
        part = frame if part is None else part.union(frame)
    bb = part.val().BoundingBox()
    part = part.union(_box(bb.xmin, bb.xmax, -T2, T2, THROAT_Z[0], THROAT_Z[1]))  # the spine carries on between the two windows
    for side in (1, -1):
        part = part.cut(_throat_windows(side).translate((0, 0, 0.0)).union(_throat_windows(side).translate((0, 0, 1.0))).union(_throat_windows(side).translate((0, 0, -0.5))))
    return part.intersect(_box(bb.xmin - 1, bb.xmax + 1, bb.ymin - 1, bb.ymax + 1, THROAT_Z[0], THROAT_Z[1]))


def psu_envelope() -> cq.Workplane:
    """Nominal box of the bench supply at its station (decisions E6): flat on the bench the roll
    base is bolted to, on the cable-hole (-Y) side, long side across X, PSU_BENCH_GAP from the base."""
    length, width, height = P.PSU_SIZE
    y1 = -(BASE_R + P.PSU_BENCH_GAP)
    return _box(-length / 2, length / 2, y1 - width, y1, BASE_Z0, BASE_Z0 + height)


# --- Helpers -----------------------------------------------------------------------
def _ears(y0: float, y1: float) -> cq.Workplane:
    out = None
    for ez in P.SHELL_EAR_Z:
        for sx in (1, -1):
            x0, x1 = sorted((sx * (R_OUT - 1.0), sx * (R_OUT + P.SHELL_EAR_REACH)))
            ear = _box(x0, x1, y0, y1, ez - P.SHELL_EAR_LEN / 2, ez + P.SHELL_EAR_LEN / 2)
            out = ear if out is None else out.union(ear)
    return out


def _ear_holes() -> cq.Workplane:
    pts = [(sx * P.SHELL_EAR_BOLT_X, ez) for ez in P.SHELL_EAR_Z for sx in (1, -1)]
    return cq.Workplane("XZ").pushPoints(pts).circle(P.M3_CLEAR / 2).extrude(T2 + P.SHELL_EAR_T + 1.0, both=True)


# --- Forearm parts -----------------------------------------------------------------
def forearm_shell(side: int) -> cq.Workplane:
    """Half-tube on the +Y (dorsal, side +1) or -Y (palmar, side -1) face of the spine."""
    tube = _zcyl(R_OUT, Z_END, Z_TOP).cut(_zcyl(R_IN, Z_END - 1.0, Z_TOP + 1.0))
    y0, y1 = sorted((side * T2, side * (R_OUT + 1.0)))
    part = tube.intersect(_box(-R_OUT - 1.0, R_OUT + 1.0, y0, y1, Z_END - 1.0, Z_TOP + 1.0))
    bosses = [(x, y) for x, y in end_boss_xy() if y * side > 0]
    for x, y in bosses:  # insert bosses at the wrist end only: the hub's posts take the other end (decisions M17)
        part = part.union(_zcyl(P.SHELL_BOSS_R, Z_TOP - P.SHELL_BOSS_LEN, Z_TOP, x, y))
    part = part.union(_ears(*sorted((side * T2, side * (T2 + P.SHELL_EAR_T)))))
    for x, y in bosses:
        part = part.cut(_zcyl(P.M3_INSERT_D / 2, Z_TOP - P.M3_INSERT_DEPTH, Z_TOP + 1.0, x, y))
    for angle in boss_angles():
        if math.sin(math.radians(angle)) * side > 0:
            part = part.cut(_radial(angle, P.M3_CLEAR / 2, R_IN - 1.0, R_OUT + 1.0, HUB_SCREW_Z))
    for half, z0, z1 in shell_windows(side):
        y0, y1 = sorted((side * (R_IN - 12.0), side * (R_OUT + 1.0)))
        part = part.cut(_box(-half, half, y0, y1, z0, z1))
    part = part.cut(_ear_holes())
    if side < 0:  # nut traps on the palmar ears
        y_face = -(T2 + P.SHELL_EAR_T)
        d = P.M3_NUT_AF / math.cos(math.pi / 6)
        for ez in P.SHELL_EAR_Z:
            for sx in (1, -1):
                trap = (
                    cq.Workplane("XZ", origin=(sx * P.SHELL_EAR_BOLT_X, y_face + P.M3_NUT_T, ez))
                    .polygon(6, d)
                    .extrude(P.M3_NUT_T + 0.5)
                )
                part = part.cut(trap)
    return part


SHELL_ENDS = ("wrist", "hub")  # the two lengths a shell is printed in (decisions M22)


def shell_split(side: int) -> float:
    return P.FOREARM_SHELL_SPLIT_Z[0 if side > 0 else 1]


def shell_piece(side: int, end: str) -> cq.Workplane:
    """One printed length of a shell. The two overlap in a half lap in the wall between two spool windows: the
    wrist length keeps the outer half of the wall there and the hub length the inner half, with
    FOREARM_SHELL_LAP_FIT between them and at each tongue's tip."""
    split, lap, fit = shell_split(side), P.FOREARM_SHELL_LAP / 2, P.FOREARM_SHELL_LAP_FIT
    r_mid = (R_IN + R_OUT) / 2
    if end == "wrist":
        keep = _box(-F_REACH, F_REACH, -F_REACH, F_REACH, split + lap, Z_TOP + 1.0)
        tongue = _zcyl(F_REACH, split - lap + fit, split + lap + 0.01).cut(_zcyl(r_mid + fit / 2, split - lap - 1.0, split + lap + 1.0))
    else:
        keep = _box(-F_REACH, F_REACH, -F_REACH, F_REACH, Z_END - 1.0, split - lap)
        tongue = _zcyl(r_mid - fit / 2, split - lap - 0.01, split + lap - fit)
    return forearm_shell(side).intersect(keep.union(tongue))


def shell_pieces() -> dict[str, cq.Workplane]:
    return {f"forearm_shell_{word}_{end}": shell_piece(side, end) for side, word in ((1, "dorsal"), (-1, "palmar")) for end in SHELL_ENDS}


def forearm_spine() -> cq.Workplane:
    s, c = P.MG90S, P.CLEARANCE
    part = _box(-R_OUT, R_OUT, -T2, T2, Z_END, Z_TOP).union(_ears(-T2, T2))
    # Tab recess pockets and riser pads from P.SERVO_ROW_Y_OFFSET: J03/J04 (-Y face recessed +1.22 mm
    # with matching +1.22 mm +Y backing boss behind tabs so full 4.0 mm PETG thread engagement stays
    # intact), J05/J06 (+Y face raised +0.87 mm), and lower rows J07-J15 (raised 0.40 mm outward on
    # their own spine faces so every outer liner sleeve clears its opposite servo body; NEON-R17-1,
    # NEON-R18-1). Span across both columns so zero thin sliver forms at x = 0.
    tab_x_max = P.SERVO_COLUMN_X + s.tab_span / 2 + c
    max_dy = max((abs(v) for v in P.SERVO_ROW_Y_OFFSET.values()), default=0.0)
    for (tier, side), dy in P.SERVO_ROW_Y_OFFSET.items():
        if dy == 0.0:
            continue
        rz = next(z for t, sd, _, z in slots() if t == tier and sd == side)
        zb, zt = rz - s.width / 2 - c, rz + s.width / 2 + c
        if side < 0 and dy > 0:
            # Recess -Y tab seat inward by dy and add matching +Y backing boss behind tabs
            part = part.union(_box(-tab_x_max, tab_x_max, T2 - 0.5, T2 + dy, zb, zt))
            part = part.cut(_box(-tab_x_max, tab_x_max, -T2 - 0.5, -T2 + dy, zb, zt))
        elif side > 0 and dy > 0:
            # Raise +Y tab seat outward by dy on a solid tab riser pad
            part = part.union(_box(-tab_x_max, tab_x_max, T2 - 0.5, T2 + dy, zb, zt))
        elif side < 0 and dy < 0:
            # Raise -Y tab seat outward by |dy| on a solid tab riser pad
            part = part.union(_box(-tab_x_max, tab_x_max, -T2 + dy, -T2 + 0.5, zb, zt))
    pts = [(col * P.SERVO_COLUMN_X, z) for _, _, col, z in slots()]
    cut = cq.Workplane("XZ").pushPoints(pts).rect(s.length + 2 * c, s.width + 2 * c).extrude(T2 + max_dy + 1.0, both=True)
    part = part.cut(cut)
    holes = [(x + d * s.hole_spacing / 2, z) for x, z in pts for d in (1, -1)]
    pilots = cq.Workplane("XZ").pushPoints(holes).circle(P.SERVO_SCREW_PILOT / 2).extrude(T2 + max_dy + 1.0, both=True)
    part = part.cut(pilots).cut(_ear_holes())
    w = P.MG996R  # wrist servo bay: body cutouts and M3 through holes for bolts and nuts
    pts = [(-flip * P.WRIST_SERVO_X, z) for _, flip, z in wrist_servos()]
    part = part.cut(
        cq.Workplane("XZ").pushPoints(pts).rect(w.length + 2 * c, w.width + 2 * c).extrude(T2 + 1.0, both=True)
    )
    holes = [
        (x + d * w.hole_spacing / 2, z + e * P.MG996R_HOLE_PITCH_W / 2) for x, z in pts for d in (1, -1) for e in (1, -1)
    ]
    part = part.cut(cq.Workplane("XZ").pushPoints(holes).circle(P.M3_CLEAR / 2).extrude(T2 + 1.0, both=True))
    nw = P.WRIST_YAW_NOTCH_W / 2  # the yaw liners cross the spine here to reach their base holes
    for sx in (1, -1):
        x0, x1 = sorted((sx * (P.WRIST_YAW_EYELET_X - nw), sx * (P.WRIST_YAW_EYELET_X + nw)))
        part = part.cut(_box(x0, x1, -T2 - 1.0, T2 + 1.0, Z_TOP - P.WRIST_YAW_NOTCH_DEPTH, Z_TOP + 1.0))
    part = part.union(throat())  # where the liners enter the forearm
    for side, z_row in comb_rows():  # and a comb above each row of spools, where they end (decisions M21)
        part = part.union(row_comb(side, z_row))
    from cad import wrist_bay

    return part.cut(wrist_bay.spine_cuts())  # the yaw servo, the crossing rope, the brackets' screws, the yaw ropes' corners (decisions M22)


def _wrist_drum_z(joint: str) -> float:
    """Where a wrist spool's drum starts, above its horn face: over the horn's pocket and its roof. The yaw
    spool's stands WRIST_YAW_DRUM_RISE higher (decisions M22)."""
    return P.MG996R_HORN_T + P.HORN_CLEAR + P.WRIST_SPOOL_WEB + (P.WRIST_YAW_DRUM_RISE if joint == "wrist_yaw" else 0.0)


def wrist_spool_groove_z(joint: str = "wrist_pitch") -> tuple[float, float]:
    """Centre heights of a wrist spool's two tendon grooves, above its horn face."""
    web, gw = P.WRIST_SPOOL_WEB, P.WRIST_SPOOL_GROOVE_W
    z_drum = _wrist_drum_z(joint)
    return (z_drum + gw / 2, z_drum + gw / 2 + gw + web)


def _zcone(r0: float, r1: float, z0: float, z1: float) -> cq.Workplane:
    return cq.Workplane("XY").workplane(offset=z0).circle(r0).workplane(offset=z1 - z0).circle(r1).loft()


def wrist_spool_height(joint: str) -> float:
    return _wrist_drum_z(joint) + 2 * (P.WRIST_SPOOL_GROOVE_W + P.WRIST_SPOOL_WEB) + P.WRIST_SPOOL_CAP_H


def _wrist_horn_pilot_top(joint: str) -> float:
    """Blind top height of the four 1.8 mm MG996R horn-screw pilots: ends 3.00 mm below the top
    flange (4.30 mm solid PETG thread engagement on pitch, 5.70 mm on yaw) so every pilot keeps
    >= 4.46 mm wall to the tapered cap exterior and >= 1.25 mm to every chordal bore and crimp bay
    (NEON-R4-5)."""
    gw, web = P.WRIST_SPOOL_GROOVE_W, P.WRIST_SPOOL_WEB
    return _wrist_drum_z(joint) + 2 * (gw + web) - 3.00


def wrist_spool_anchors(joint: str) -> tuple[dict, dict]:
    """Chordal through-bore, perpendicular-to-bore backing-washer pocket, and open-top crimp-bay
    geometry on the stepped anchor cap of both wrist spools (audit 2026-12-07, NEON-R2-1/2/3,
    OPUS-R2-2/3, OPUS-R3-1, NEON-R4-1, NEON-R4-5).

    Every groove enters a straight 1.5 mm chordal bore at the groove root (groove 0 via a 45 deg
    diagonal corridor between the M3 shaft and the four blind horn-screw pilots; groove 1 along
    the opposite outer sector) and exits cleanly onto a solid PETG bearing face oriented strictly
    perpendicular to the 3D chordal bore axis d = (B - A).normalized(). A 4.2 mm open-top
    perpendicular washer pocket (_wrist_anchor_washer_pocket, depth WRIST_WASHER_T + 0.25 = 1.25 mm)
    captures two stacked ASME #0 Type 316 stainless flat backing washers (McMaster 90107A001,
    1.57 mm ID x 3.96 mm OD x 1.00 mm stacked pair) concentric with the angled 0.80 mm wire
    (0.000 mm^3 wire-to-washer clash, 0.385 mm all-around radial wire clearance, 0.0 N downward
    edge shear into PETG, and >= 10.38 mm^2 perpendicular PETG bearing area -> <= 28.4 MPa at 295.2 N;
    see cad/parameters.py).
    Every 3D B-Rep wall (bore roof, washer pocket, horn pocket, blind pilots, M3 shaft/head,
    opposite groove, and bay walls) stays >= WRIST_SPOOL_WEB (1.20 mm), all three flanges stay
    intact 360 deg, there is zero top-face overshoot trench, and both the backing washer pair
    and #2 crimps (uncrimped 1.8-2.0 mm OD or flattened ~2.3 x 1.5 mm, checked against
    conservative 3.0 x 2.2 / 2.2 x 3.0 mm insertion envelopes) plus wide crimper jaws enter
    unobstructed from +Z."""
    gw, web = P.WRIST_SPOOL_GROOVE_W, P.WRIST_SPOOL_WEB
    z_drum = _wrist_drum_z(joint)
    z_fl_top = z_drum + 2 * (gw + web)
    grooves_z = wrist_spool_groove_z(joint)
    r_groove = P.WRIST_SPOOL_PCD[joint] / 2 - P.WRIST_TENDON_WIRE_DIAMETER / 2
    s2 = math.sqrt(2.0)

    if joint == "wrist_pitch":
        # Groove 0 (P-, wraps CW from tan=0 deg): 135 deg diagonal corridor (NEON-R5-4, NEON-R7-3 tapered inner wall)
        rm_a, rm_b, sb0 = 3.95, 4.85, 4.42
        si0 = -math.sqrt(r_groove**2 - rm_a**2)
        a0 = ((-rm_a + si0) / s2, (rm_a + si0) / s2, z_drum + 0.85)
        b0 = ((-rm_b + sb0) / s2, (rm_b + sb0) / s2, z_fl_top + 0.98)
        # Groove 1 (P+, wraps CCW from tan=356.3 deg): -Y chordal bore (NEON-R7-3 shifted + tapered for 3D Knipex 34 22 130 jaws;
        # u_end=5.90 per NEON-R12-3 clears coaxial Ø1.50 mm ream drill & straight Ø0.80 mm wire past bay exit with >= 3.02 mm pilot wall)
        y1_in = -7.55
        a1 = (-math.sqrt(r_groove**2 - y1_in**2), y1_in, grooves_z[1])
        b1 = (-2.35, -7.25, z_fl_top + 0.92)
        specs = ((a0, b0, 2.25, 2.75, 5.05, 0.60), (a1, b1, 2.20, 2.70, 5.90, 0.60))
    elif joint == "wrist_yaw":
        # Groove 0 (Y+, wraps CW from tan=327.5 deg): 45 deg diagonal corridor (NEON-R5-4, NEON-R7-3 tapered inner wall)
        rm_a, rm_b, sb0 = 3.80, 4.75, 5.30
        si0 = -math.sqrt(r_groove**2 - rm_a**2)
        a0 = ((rm_a + si0) / s2, (rm_a - si0) / s2, z_drum + 0.70)
        b0 = ((rm_b + sb0) / s2, (rm_b - sb0) / s2, z_fl_top + 1.08)
        # Groove 1 (Y-, wraps CCW from tan=203.2 deg): +Y chordal bore (NEON-R7-3 tapered inner wall for 2.20 mm #2 tubes)
        y1_in = 7.85
        a1 = (math.sqrt(r_groove**2 - y1_in**2), y1_in, grooves_z[1] - 0.05)
        b1 = (1.30, 7.35, z_fl_top + 1.08)
        specs = ((a0, b0, 2.50, 2.90, 5.25, 0.60), (a1, b1, 2.50, 2.85, 5.25, 0.60))
    else:
        raise ValueError(f"unknown wrist joint {joint!r}")

    out = []
    for k, (a_pt, b_pt, y_in_w, y_in_w_top, u_end, u_tap_start) in enumerate(specs):
        ux, uy = b_pt[0] - a_pt[0], b_pt[1] - a_pt[1]
        un = math.hypot(ux, uy)
        ux, uy = ux / un, uy / un
        vx, vy = -uy, ux
        out_sign = 1.0 if (vx * b_pt[0] + vy * b_pt[1]) >= 0 else -1.0
        d_vec = cq.Vector(b_pt[0] - a_pt[0], b_pt[1] - a_pt[1], b_pt[2] - a_pt[2]).normalized()
        out.append(
            {
                "groove": k,
                "entry": a_pt,
                "seat": b_pt,
                "z_floor": z_fl_top,
                "u_xy": (ux, uy),
                "d3": (d_vec.x, d_vec.y, d_vec.z),
                "out_sign": out_sign,
                "y_in_w": y_in_w,
                "y_in_w_top": y_in_w_top,
                "u_end": u_end,
                "u_tap_start": u_tap_start,
                "z_tap_start": z_fl_top + 0.60,
            }
        )
    return (out[0], out[1])


def wrist_pitch_anchors() -> tuple[dict, dict]:
    """Alias for wrist_spool_anchors('wrist_pitch')."""
    return wrist_spool_anchors("wrist_pitch")


def _wrist_anchor_bore(joint: str, k: int) -> cq.Workplane:
    """Chordal through-bore solid for groove k of a wrist spool, clipped cleanly to the groove
    axial span outside r_groove (zero flange cut) and terminated at the perpendicular bearing wall."""
    gw, web, hc = P.WRIST_SPOOL_GROOVE_W, P.WRIST_SPOOL_WEB, P.HORN_CLEAR
    r = P.WRIST_SPOOL_PCD[joint] / 2
    r_flange = r + P.WRIST_SPOOL_FLANGE
    r_base = max(r_flange, P.MG996R_HORN_D / 2 + hc + web)
    r_groove = r - P.WRIST_TENDON_WIRE_DIAMETER / 2
    h = wrist_spool_height(joint)
    zc = wrist_spool_groove_z(joint)[k]
    anc = wrist_spool_anchors(joint)[k]
    a, b = cq.Vector(*anc["entry"]), cq.Vector(*anc["seat"])
    d = (b - a).normalized()
    p0, p1 = a - d * 0.35, b + d * 0.6
    raw = cq.Workplane("XY").add(cq.Solid.makeCylinder(P.WRIST_TENDON_BORE / 2, (p1 - p0).Length, p0, d))
    clip = _zcyl(r_groove + 0.25, 0.0, h + 2.0).union(_zcyl(r_base + 2.0, zc - gw / 2 + 0.02, zc + gw / 2 - 0.02))
    return raw.intersect(clip)


def _wrist_anchor_bay(joint: str, k: int) -> cq.Workplane:
    """Open-top crimp and crimper-jaw bay cut into the anchor cap above the intact top flange,
    with an upward-widening inner wall above z_tap_start (NEON-R7-3) so straight-down 3D tapered
    Knipex 34 22 130 jaws clear both 2.00 mm and 2.20 mm #2 tubes with zero spool overlap while
    keeping every 3D B-Rep wall (M3 head, blind horn pilots, other bore/bay) >= WRIST_SPOOL_WEB,
    terminated behind by the tilted plane perpendicular to the 3D chordal bore vector d (NEON-R4-1)."""
    anc = wrist_spool_anchors(joint)[k]
    b = anc["seat"]
    ux, uy = anc["u_xy"]
    dx, dy, dz = anc["d3"]
    out_sign = anc["out_sign"]
    yi_lo = -out_sign * anc["y_in_w"]
    yi_hi = -out_sign * anc["y_in_w_top"]
    yo = out_sign * 7.0
    u_tap, u_end = anc["u_tap_start"], anc["u_end"]
    z_fl, z_tap = anc["z_floor"], anc["z_tap_start"]
    dh = P.WRIST_SPOOL_CAP_H + 0.50 - (z_tap - z_fl)

    pts_lo = [
        (-3.0, yi_lo),
        (u_tap, yi_lo),
        (u_tap + 0.45, yi_lo),
        (u_end, yi_lo),
        (u_end + 2.45, yi_lo + out_sign * 5.0),
        (u_end + 5.15, yo),
        (-3.0, yo),
    ]
    pts_hi = [
        (-3.0, yi_lo),
        (u_tap, yi_lo),
        (u_tap + 0.45, yi_hi),
        (u_end, yi_hi),
        (u_end + 2.45, yi_hi + out_sign * 5.0),
        (u_end + 5.15, yo),
        (-3.0, yo),
    ]
    if out_sign < 0:
        pts_lo = list(reversed(pts_lo))
        pts_hi = list(reversed(pts_hi))

    pl_lo = cq.Plane(origin=(b[0], b[1], z_fl), xDir=(ux, uy, 0.0), normal=(0.0, 0.0, 1.0))
    pl_hi = cq.Plane(origin=(b[0], b[1], z_tap), xDir=(ux, uy, 0.0), normal=(0.0, 0.0, 1.0))
    low_bay = cq.Workplane(pl_lo).polyline(pts_lo).close().extrude((z_tap - z_fl) + 0.02)
    hi_bay = cq.Workplane(pl_hi).polyline(pts_lo).close().workplane(offset=dh).polyline(pts_hi).close().loft()
    raw_bay = low_bay.union(hi_bay)
    wpl = cq.Plane(origin=(b[0], b[1], b[2]), xDir=(-uy, ux, 0.0), normal=(dx, dy, dz))
    half_fwd = cq.Workplane(wpl).rect(30.0, 30.0).extrude(20.0)
    return raw_bay.intersect(half_fwd)


def _wrist_anchor_washer_pocket(joint: str, k: int) -> cq.Workplane:
    """Open-top perpendicular-to-bore washer pocket capturing two stacked ASME #0 316 stainless
    backing washers (1.6 x 4.0 x 1.0 mm pair, slot depth 1.25 mm) strictly concentric with the
    3D chordal bore axis d = (B - A).normalized() (NEON-R4-1)."""
    anc = wrist_spool_anchors(joint)[k]
    b = anc["seat"]
    ux, uy = anc["u_xy"]
    dx, dy, dz = anc["d3"]
    cb_d = P.WRIST_WASHER_OD + P.WRIST_WASHER_CLEAR
    w_slot_d = P.WRIST_WASHER_T + 0.25
    wpl = cq.Plane(origin=(b[0], b[1], b[2]), xDir=(-uy, ux, 0.0), normal=(dx, dy, dz))
    circ = cq.Workplane(wpl).circle(cb_d / 2).extrude(w_slot_d)
    slot = (
        cq.Workplane(wpl)
        .moveTo(-cb_d / 2, 0.0)
        .lineTo(cb_d / 2, 0.0)
        .lineTo(cb_d / 2, P.WRIST_SPOOL_CAP_H + 4.0)
        .lineTo(-cb_d / 2, P.WRIST_SPOOL_CAP_H + 4.0)
        .close()
        .extrude(w_slot_d)
    )
    return circ.union(slot)


def _wrist_spool_cap(joint: str) -> cq.Workplane:
    """Tapered stepped anchor cap above the intact top flange of a wrist spool (audit 2026-12-07,
    NEON-R3-1, NEON-R4-1/5): cylindrical base r_bot from z_fl_top to z_fl_top + cyl_h keeping
    every 3D B-Rep wall (including cap_ext_void and blind horn pilots) >= WRIST_SPOOL_WEB (1.20 mm),
    tapering smoothly to r_top at h."""
    gw, web = P.WRIST_SPOOL_GROOVE_W, P.WRIST_SPOOL_WEB
    z_fl_top = _wrist_drum_z(joint) + 2 * (gw + web)
    h = wrist_spool_height(joint)
    r_bot, r_top, cyl_h = P.WRIST_SPOOL_CAP_PROFILE[joint]
    return _zcyl(r_bot, z_fl_top - 0.1, z_fl_top + cyl_h).union(_zcone(r_bot, r_top, z_fl_top + cyl_h, h))


def wrist_spool(joint: str) -> cq.Workplane:
    """Two-groove antagonistic spool for a wrist MG996R: the stock round horn sits in a pocket
    in the base disc, the drum carries two 1.85 mm grooves (two side-by-side 0.8 mm turns each),
    and the tapered stepped top anchor cap provides chordal through-bores, perpendicular-to-bore
    backing-washer pockets, and open-top crimp/jaw bays."""
    r = P.WRIST_SPOOL_PCD[joint] / 2
    web, gw, hc = P.WRIST_SPOOL_WEB, P.WRIST_SPOOL_GROOVE_W, P.HORN_CLEAR
    pocket = P.MG996R_HORN_T + hc
    z_drum = _wrist_drum_z(joint)
    z_fl_top = z_drum + 2 * (gw + web)
    h = wrist_spool_height(joint)
    r_flange = r + P.WRIST_SPOOL_FLANGE
    r_base = max(r_flange, P.MG996R_HORN_D / 2 + hc + web)
    r_groove = r - P.WRIST_TENDON_WIRE_DIAMETER / 2
    fl_bev = P.WRIST_SPOOL_FLANGE_BEVEL

    drum = _zcyl(r_base, 0.0, z_drum).union(_zcyl(r_flange, z_drum, z_fl_top - fl_bev)).union(
        _zcone(r_flange, r_flange - fl_bev, z_fl_top - fl_bev, z_fl_top)
    )
    part = drum.union(_wrist_spool_cap(joint))
    for k, zc in enumerate(wrist_spool_groove_z(joint)):
        part = part.cut(_zcyl(r_base + 1.0, zc - gw / 2, zc + gw / 2).cut(_zcyl(r_groove, zc - gw, zc + gw)))
        part = part.cut(_wrist_anchor_bore(joint, k)).cut(_wrist_anchor_bay(joint, k)).cut(_wrist_anchor_washer_pocket(joint, k))
    part = part.cut(_zcyl(P.MG996R_HORN_D / 2 + hc, -1.0, pocket))
    part = part.cut(_zcyl(P.M3_CLEAR / 2, -1.0, h + 1.0)).cut(_zcyl(P.M3_HEAD_D / 2, h - P.M3_HEAD_H, h + 1.0))
    pil_top = _wrist_horn_pilot_top(joint)
    for k in range(4):  # blind horn screw pilots turned 45 deg away from cardinal sectors (NEON-R4-5)
        a = math.radians(45.0 + 90.0 * k)
        x, y = P.MG996R_HORN_SCREW_PCD / 2 * math.cos(a), P.MG996R_HORN_SCREW_PCD / 2 * math.sin(a)
        part = part.cut(_zcyl(P.MG996R_HORN_SCREW_PILOT / 2, -1.0, pil_top, x, y))
    return part


SERVO_SPOOL_PARITIES = ("cw", "ccw")


def servo_spool_parity(side: int, col: int) -> str:
    """Winding parity of the MG90S spool at `(side, col)`: 'cw' when Groove 0 (inner) winds CW
    and Groove 1 (outer) winds CCW (`side * col > 0`: 7 active slots, bays at -X), 'ccw' for
    the exact YZ mirror (`x -> -x`, bays at +X) where Groove 0 winds CCW and Groove 1 winds CW
    (`side * col < 0`: 8 active slots, keeping J03/J07/J11/J15 bays completely clear of P-)."""
    return "cw" if side * col > 0 else "ccw"


def servo_spool_anchors(parity: str = "cw") -> tuple[dict, dict]:
    """Forward-tangent chordal 0.80 mm through-bores and outward-relieved bore-normal open-side
    crimper bays for YZ-mirrored MG90S spools (`servo_spool_cw`, `servo_spool_ccw`; audit 2026-12-07,
    NEON-R3-2, CARBON-R3-2, NEON-R4-3, OPUS-R4-2, CARBON-R4-1, NEON-R5-1, OPUS-R5-1, OPUS-R5-2,
    NEON-R6-1, OPUS-R6-1, OPUS-R6-2).

    Every active MG90S tendon enters its 0.80 mm (SERVO_SPOOL_ANCHOR_BORE, matching the #1 crimp's
    0.80 mm ID) chordal bore in the true forward winding direction (<= 62.2 deg bend across all 30
    tendons, zero backward hairpins) and exits strictly normally (90.0 deg incidence, zero blind
    exit step) through an upward-facing self-supporting bore-normal bearing wall. Under a physically
    conservative perimeter- and solid-area-conserving Beadalon #1 crimp stadium (OD 1.30 x ID 0.80 mm,
    C = pi*1.30 = 4.084 mm, solid tube+wire cross-section <= 1.021 mm^2): 0.754 mm^2 outer /
    0.693 mm^2 solid-metal bearing area at 1.47x1.00 mm (36.3 / 39.6 MPa at 27.4 N stall),
    0.699 mm^2 outer / 0.628 mm^2 solid-metal at 1.53x0.90 mm (39.2 / 43.6 MPa), and 0.825 mm^2
    for uncrimped Ø1.30 mm (33.2 MPa) — all <= 45 MPa PETG limit at 1x stall (100% unbroken >= 1.20 mm
    PETG behind the bore perimeter, >= 1.05 mm BRepClass3d-verified vertical roof above Groove 1 and
    >= 2.35 mm above Groove 0 across the full 0.05..0.95 behind-plane span) into a wide outward-relieved
    open-side crimper bay (outer deck z = 6.47 mm leaving a 1.203 mm intact 360 deg top flange above
    Groove 1, blade bay floor z = 6.07 mm across r = 2.20..6.75 mm clearing the counterbored ISO 4762
    M2 socket head at z = 5.40..7.40 mm inside the 7.60 mm cap, local crimp relief floor z = 5.25 mm
    inside r = 3.85..5.55 mm). Both widened straight blades (up to 1.45 mm/jaw at 0 open or 1.25 mm/jaw
    with +0.20 mm opening per side, directly tested) AND full 3D pivot-joint tapered jaws of the named
    slim-tip precision pliers (Knipex 34 22 130 primary and Knipex 35 22 115 alternate, each with
    +0.25 mm/side opening + printed-fit allowance) reach the bay floor with 0.0000 mm^3 overlap against
    spool and installed ISO 4762 M2 head and >= CLEARANCE (0.30 mm) against all 8 widened 43 × 27 mm bolted forearm shell
    windows (serving the 15 spools), all 4 wrist ropes, all 30 overhead PTFE liners, and all 30 bare finger ropes across the
    full +/-9 deg MG90S spline indexing step."""
    if parity not in SERVO_SPOOL_PARITIES:
        raise ValueError(f"unknown servo spool parity {parity!r}")
    r_gr = P.SERVO_SPOOL_PCD / 2 - P.TENDON_WIRE_DIAMETER / 2
    r_out = P.SERVO_SPOOL_ANCHOR_R
    z_fl = P.SERVO_SPOOL_POCKET_Z
    z_cap = P.SERVO_SPOOL_CAP_Z
    out = []
    for k in range(2):
        a_in_d, a_out_d = P.SERVO_SPOOL_ANCHOR_ANG[k]
        if parity == "ccw":
            # YZ mirror (x -> -x): keeps G0=CCW/G1=CW while shifting ccw bays to +X, away from P- at J03/J07/J11/J15 (OPUS-R6-1)
            a_in_d, a_out_d = (180.0 - a_in_d) % 360.0, (180.0 - a_out_d) % 360.0
        a_in, a_out = math.radians(a_in_d), math.radians(a_out_d)
        entry = (r_gr * math.cos(a_in), r_gr * math.sin(a_in), P.SERVO_SPOOL_ANCHOR_Z_IN[k])
        seat = (r_out * math.cos(a_out), r_out * math.sin(a_out), P.SERVO_SPOOL_ANCHOR_Z_OUT[k])
        dx, dy, dz = seat[0] - entry[0], seat[1] - entry[1], seat[2] - entry[2]
        L = math.sqrt(dx * dx + dy * dy + dz * dz)
        h_xy = math.hypot(dx, dy)
        out.append(
            {
                "groove": k,
                "entry": entry,
                "seat": seat,
                "u_xy": (dx / h_xy, dy / h_xy),
                "d3": (dx / L, dy / L, dz / L),
                "z_floor": z_fl,
                "z_cap": z_cap,
                "parity": parity,
            }
        )
    return (out[0], out[1])


def _servo_spool_half_spaces(anc: dict) -> tuple[cq.Plane, cq.Workplane, cq.Workplane, cq.Workplane]:
    """Return `(wpl, half_fwd, half_back, half_y)` for anchor `anc`'s bore-normal bearing plane and Y half-space."""
    bx, by, bz = anc["seat"]
    ux, uy = anc["u_xy"]
    dx, dy, dz = anc["d3"]
    wpl = cq.Plane(origin=(bx, by, bz), xDir=(-uy, ux, 0.0), normal=(dx, dy, dz))
    half_fwd = cq.Workplane(wpl).rect(30.0, 30.0).extrude(20.0)
    half_back = cq.Workplane(wpl).rect(30.0, 30.0).extrude(-20.0)
    yc = -10.0 if by < 0.0 else 10.0
    half_y = cq.Workplane("XY").workplane(offset=-5.0).center(0.0, yc).rect(30.0, 20.0).extrude(20.0)
    return wpl, half_fwd, half_back, half_y


def _servo_spool_pocket(k: int, parity: str = "cw") -> cq.Workplane:
    """Outward-relieved open-side bore-normal crimper bay for groove k of servo_spool (NEON-R5-1,
    OPUS-R5-1, OPUS-R6-2): combines outer deck relief above SERVO_SPOOL_BAY_DECK_Z (leaving a
    1.203 mm intact 360 deg top flange above Groove 1), wide annular blade bay down to
    SERVO_SPOOL_BAY_Z = 6.07 mm across SERVO_SPOOL_BAY_R = (2.20, 6.75), and local vertical /
    horizontal #1 crimp relief down to SERVO_SPOOL_POCKET_Z = 5.25 mm inside SERVO_SPOOL_POCKET_R,
    bounded cleanly behind by the bore-normal bearing plane."""
    anc = servo_spool_anchors(parity)[k]
    bx, by, _ = anc["seat"]
    ux, uy = anc["u_xy"]
    _, half_fwd, _, half_y = _servo_spool_half_spaces(anc)
    ro = P.SPOOL_FLANGE_D / 2
    r_bl_in, r_bl_out = P.SERVO_SPOOL_BAY_R
    r_cr_in, r_cr_out = P.SERVO_SPOOL_POCKET_R
    z_deck, z_bl = P.SERVO_SPOOL_BAY_DECK_Z, P.SERVO_SPOOL_BAY_Z
    z_cr, z_flat = P.SERVO_SPOOL_POCKET_Z, P.SERVO_SPOOL_POCKET_FLAT_Z
    w_vert, w_flat, _ = P.SERVO_SPOOL_POCKET

    t1 = _zcyl(ro + 2.0, z_deck, z_deck + 4.0).cut(_zcyl(r_bl_in, z_deck - 0.1, z_deck + 4.1)).intersect(half_fwd).intersect(half_y)
    t2 = _zcyl(r_bl_out, z_bl, z_bl + 4.0).cut(_zcyl(r_bl_in, z_bl - 0.1, z_bl + 4.1)).intersect(half_fwd).intersect(half_y)
    pl_h = cq.Plane(origin=(bx, by, z_cr), xDir=(ux, uy, 0.0), normal=(0.0, 0.0, 1.0))
    ring_cr = _zcyl(r_cr_out, z_cr, z_cr + 4.0).cut(_zcyl(r_cr_in, z_cr - 0.1, z_cr + 4.1))
    t3a = cq.Workplane(pl_h).center(2.0, 0.0).rect(6.0, w_vert).extrude(4.0).intersect(ring_cr).intersect(half_fwd).intersect(half_y)
    t3b = (
        cq.Workplane(pl_h)
        .center(2.0, 0.0)
        .rect(6.0, w_flat)
        .extrude(4.0)
        .translate((0.0, 0.0, z_flat - z_cr))
        .intersect(_zcyl(r_cr_out, z_flat, z_flat + 4.0))
        .intersect(half_fwd)
        .intersect(half_y)
    )
    return t1.union(t2).union(t3a).union(t3b)


def _servo_spool_cap(parity: str = "cw") -> cq.Workplane:
    """Chunky C-shaped stepped central anchor cap (r = 5.50 mm, z = 7.00..7.60 mm) standing
    strictly behind both bore-normal bearing planes in each anchor's Y half-space (zero < 1.20 mm
    rim slivers anywhere around the M2 screw head; NEON-R5-1, OPUS-R5-1)."""
    h, z_cap = P.SPOOL_HEIGHT, P.SERVO_SPOOL_CAP_Z
    cap_cyl = _zcyl(P.SERVO_SPOOL_CAP_R, h - 0.5, z_cap)
    parts = []
    for anc in servo_spool_anchors(parity):
        _, _, half_back, half_y = _servo_spool_half_spaces(anc)
        parts.append(cap_cyl.intersect(half_back).intersect(half_y))
    return parts[0].union(parts[1])


def _servo_spool_bore(k: int, parity: str = "cw") -> cq.Workplane:
    """Chordal 0.80 mm forward-tangent through-bore for groove k of servo_spool, clipped cleanly
    outside r_groove to the groove axial span (zero flange cut) and terminated at the bore-normal
    bearing plane (zero blind exit step, zero far-wall gouge; CARBON-R4-1, NEON-R5-1, NEON-R6-1)."""
    r_fl = P.SPOOL_FLANGE_D / 2
    r_gr = P.SERVO_SPOOL_PCD / 2 - P.TENDON_WIRE_DIAMETER / 2
    gw = P.SERVO_SPOOL_GROOVE_W
    zc = SPOOL_GROOVE_Z[k]
    anc = servo_spool_anchors(parity)[k]
    a, b = cq.Vector(*anc["entry"]), cq.Vector(*anc["seat"])
    d = (b - a).normalized()
    p0, p1 = a - d * 0.4, b + d * 2.0
    raw = cq.Workplane("XY").add(cq.Solid.makeCylinder(P.SERVO_SPOOL_ANCHOR_BORE / 2, (p1 - p0).Length, p0, d))
    clip = _zcyl(r_gr + 0.15, 0.0, anc["z_cap"] + 1.0).union(
        _zcyl(r_fl + 2.0, zc - gw / 2 + 0.02, zc + gw / 2 - 0.02)
    )
    _, _, half_back, _ = _servo_spool_half_spaces(anc)
    return raw.intersect(clip).intersect(half_back)


def servo_spool(parity: str = "cw") -> cq.Workplane:
    """Two-groove antagonistic MG90S spool keyed to the trimmed single-arm horn, with 360 deg
    intact groove flanges (1.203 mm top flange above Groove 1), YZ-mirrored forward-tangent 0.80 mm
    chordal bores ('cw' bays at -X, 'ccw' bays at +X; dorsal -X slots clocked 180 deg), C-shaped
    stepped central anchor cap (r = 5.50 mm, z = 7.60 mm), counterbored ISO 4762 M2 socket head
    (z = 5.40..7.40 mm inside the 7.60 mm cap), and wide outward-relieved open-side crimper bays
    clearing Knipex 34 22 130 / 35 22 115 tapered jaws (+0.25 mm/side) through all 8 widened 43 × 27 mm bolted forearm
    shell windows (serving the 15 spools) with >= CLEARANCE (0.30 mm) across +/-9 deg spline indexing."""
    r, h, z_cap = P.SPOOL_FLANGE_D / 2, P.SPOOL_HEIGHT, P.SERVO_SPOOL_CAP_Z
    part = _zcyl(r, 0.0, h).union(_servo_spool_cap(parity))
    r_groove = P.SERVO_SPOOL_PCD / 2 - P.TENDON_WIRE_DIAMETER / 2
    gw = P.SERVO_SPOOL_GROOVE_W
    z_m2 = P.SERVO_SPOOL_M2_FLOOR_Z
    anchors = servo_spool_anchors(parity)
    half_fwds = [_servo_spool_half_spaces(anc)[1] for anc in anchors]
    for k, zc in enumerate(SPOOL_GROOVE_Z):
        part = part.cut(_zcyl(r + 1.0, zc - gw / 2, zc + gw / 2).cut(_zcyl(r_groove, zc - gw, zc + gw)))
        part = part.cut(_servo_spool_pocket(k, parity))
    # Remove any forward collar between the two open-side bays above z_bay = 6.07 mm and outer deck z_deck = 6.47 mm
    sliver = (
        _zcyl(P.SERVO_SPOOL_BAY_R[1], P.SERVO_SPOOL_BAY_Z, z_cap + 1.0)
        .union(_zcyl(r + 2.0, P.SERVO_SPOOL_BAY_DECK_Z, z_cap + 1.0))
        .intersect(half_fwds[0])
        .intersect(half_fwds[1])
    )
    part = part.cut(sliver)
    for k in range(2):
        part = part.cut(_servo_spool_bore(k, parity))
    hc = P.HORN_CLEAR
    aw = P.MG90S_HORN_ARM_W / 2 + hc
    pocket = _zcyl(P.MG90S_HORN_HUB_D / 2 + hc, -1.0, P.MG90S_HORN_HUB_H + hc).union(
        _box(0.0, P.MG90S_HORN_ARM_LEN + hc, -aw, aw, -1.0, P.MG90S_HORN_ARM_T + hc)
    )
    part = part.cut(pocket).cut(_zcyl(P.HORN_SCREW_CLEAR / 2, -1.0, z_cap + 1.0))
    return part.cut(_zcyl(P.HORN_SCREW_HEAD_D / 2, z_m2, z_cap + 1.0))


# --- Roll joint --------------------------------------------------------------------
def _at_angle(wp: cq.Workplane, angle: float) -> cq.Workplane:
    return wp.rotate((0, 0, 0), (0, 0, 1), angle)


def _band_box(r0: float, r1: float, z0: float, z1: float) -> cq.Workplane:
    """A box across the band's path at ROLL_BAND_ANGLE: radial r0..r1, the band's height plus its fit tangentially."""
    half = BAND_H / 2 + P.ROLL_BAND_SLOT_FIT
    return _at_angle(_box(r0, r1, -half, half, z0, z1), P.ROLL_BAND_ANGLE)


def roll_hub() -> cq.Workplane:
    """Disc on the MG996R horn that runs in the base bore and carries the shells. Before the
    hub goes on the servo spline, the round horn's four small screws drive up from the horn's
    underside into the four 1.8 mm PETG pilots (audit 2026-12-07); once fitted, the centre screw
    goes in from the pocket in the hub's top face (decisions M17, E10), and one screw per post
    goes radially through each shell wall from outside. Under the disc (decisions E10):
    a spigot that reaches down to the horn, so the roll servo sits ROLL_HUB_SPIGOT lower, and a skirt
    the clock spring is wound round. The band leaves the coil through the skirt's opening and goes up
    through a slot inside it; the two supply wires go through two holes."""
    d = P.ROLL_HUB_SPIGOT
    horn_z0 = HUB_Z0 - d  # the horn's face
    part = _zcyl(BASE_R_IN - P.ROLL_CLEAR, HUB_Z0, Z_END)
    part = part.union(_zcyl(P.MG996R_HORN_D / 2 + P.HORN_CLEAR + P.ROLL_HUB_SPIGOT_WALL, horn_z0, Z_END))
    part = part.union(_zcyl(SKIRT_R1, SKIRT_Z0, HUB_Z0 + 1.0).cut(_zcyl(SKIRT_R0, SKIRT_Z0 - 1.0, HUB_Z0 + 1.0)))
    hc = P.HORN_CLEAR
    part = part.cut(_zcyl(P.MG996R_HORN_D / 2 + hc, horn_z0 - 1.0, horn_z0 + P.MG996R_HORN_T + hc))
    part = part.cut(_zcyl(P.ROLL_HUB_POCKET_R, horn_z0 + P.ROLL_HUB_T, Z_END + 1.0))  # above the horn, as thick as the hub was
    part = part.cut(_zcyl(P.M3_CLEAR / 2, horn_z0 - 1.0, Z_END + 1.0))
    for k in range(4):  # horn screws driven up from the horn underside into these 1.8 mm PETG pilots before fitting onto the spline
        a = math.radians(45.0 + 90.0 * k)
        x, y = P.MG996R_HORN_SCREW_PCD / 2 * math.cos(a), P.MG996R_HORN_SCREW_PCD / 2 * math.sin(a)
        part = part.cut(_zcyl(P.MG996R_HORN_SCREW_PILOT / 2, horn_z0 - 1.0, Z_END + 1.0, x, y))
    r_post = R_IN - P.HUB_POST_FIT
    ring = _zcyl(r_post, Z_END - 0.5, Z_END + P.SHELL_BOSS_LEN)
    for angle in boss_angles():
        block = _box(r_post - P.HUB_POST_DEPTH, r_post + 1.0, -P.HUB_POST_HALF_W, P.HUB_POST_HALF_W, Z_END - 0.5, Z_END + P.SHELL_BOSS_LEN)
        part = part.union(block.rotate((0, 0, 0), (0, 0, 1), angle).intersect(ring))
        part = part.cut(_radial(angle, P.M3_INSERT_D / 2, r_post - P.M3_INSERT_DEPTH, r_post + 1.0, HUB_SCREW_Z))
    part = part.cut(_band_box(SKIRT_R0 - 1.0, SKIRT_R1 + 1.0, SKIRT_Z0 - 1.0, HUB_Z0))  # the skirt's opening
    rs, rt = P.ROLL_BAND_SLOT_R, BAND_T / 2 + P.ROLL_BAND_SLOT_FIT
    part = part.cut(_band_box(rs - rt, rs + rt, HUB_Z0 - 1.0, Z_END + 1.0))
    for r, a in P.ROLL_POWER_HOLES:
        x, y = r * math.cos(math.radians(a)), r * math.sin(math.radians(a))
        part = part.cut(_zcyl(P.ROLL_POWER_HOLE_D / 2, HUB_Z0 - 1.0, Z_END + 1.0, x, y))
    return part


def roll_base() -> cq.Workplane:
    """Fixed cup: MG996R tab posts, the ledges the clock spring's floor ring rests on, the band's slot in the
    wall, the cable hole and the bench mounting holes."""
    part = _zcyl(BASE_R, BASE_Z0, BASE_Z1).cut(_zcyl(BASE_R_IN, FLOOR_Z, BASE_Z1 + 1.0))
    clip = _zcyl(BASE_R_IN + 0.5, FLOOR_Z - 0.5, BASE_Z1)
    s = P.MG996R
    tab_xs = [MG996R_X + d * s.hole_spacing / 2 for d in (1, -1)]
    pw = P.MG996R_POST_W / 2
    for hx in tab_xs:
        part = part.union(_box(hx - pw, hx + pw, -s.width / 2, s.width / 2, FLOOR_Z - 0.5, MG996R_TAB_Z))
    w, r0 = P.ROLL_COIL_LEDGE_W, BASE_R_IN - P.ROLL_COIL_LEDGE_W
    for a in P.ROLL_COIL_LEDGE_ANGLES:  # flat on top, 45 degrees underneath, so the cup prints upright without support
        ledge = (
            cq.Workplane("XZ")
            .polyline([(r0, COIL_FLOOR_Z0), (BASE_R_IN + 0.5, COIL_FLOOR_Z0), (BASE_R_IN + 0.5, COIL_FLOOR_Z0 - w - 0.5)])
            .close()
            .extrude(5.0, both=True)
        )
        part = part.union(_at_angle(ledge, a).intersect(clip))
    for hx, hy in roll_servo_holes():  # one insert under each of the servo's four tab holes
        part = part.cut(_zcyl(P.M3_INSERT_D / 2, MG996R_TAB_Z - P.M3_INSERT_DEPTH, MG996R_TAB_Z + 1.0, hx, hy))
    for a in P.BASE_MOUNT_ANGLES:
        x, y = P.BASE_MOUNT_R * math.cos(math.radians(a)), P.BASE_MOUNT_R * math.sin(math.radians(a))
        part = part.cut(_zcyl(P.BASE_MOUNT_D / 2, BASE_Z0 - 1.0, FLOOR_Z + 1.0, x, y))
    hole = (
        cq.Workplane("XZ", origin=(0, -BASE_R_IN + 1.0, P.BASE_CABLE_HOLE_Z))
        .circle(P.BASE_CABLE_HOLE_D / 2)
        .extrude(P.ROLL_BASE_WALL + 3.0)
    )
    half = BAND_T / 2 + P.ROLL_BAND_SLOT_FIT + 1.0  # the band turns out through the wall here: room for the bend
    slot = _at_angle(_box(BASE_R_IN - 1.0, BASE_R + 1.0, -half, half, COIL_FLOOR_Z1, HUB_Z0 - 0.5), P.BASE_BAND_SLOT_ANGLE)
    return part.cut(hole).cut(slot)


def roll_coil_floor() -> cq.Workplane:
    """Flat ring the clock spring stands on (decisions E10). It drops into the base after the roll servo and
    rests on the wall's three ledges, ROLL_COIL_FLOOR_GAP over the tab screws' heads; its hole clears the
    servo's body, and the hub's skirt turns just above its inner edge."""
    return _zcyl(BASE_R_IN - P.ROLL_CLEAR, COIL_FLOOR_Z0, COIL_FLOOR_Z1).cut(_zcyl(SKIRT_R0, COIL_FLOOR_Z0 - 1.0, COIL_FLOOR_Z1 + 1.0))


def clock_spring_envelope() -> cq.Workplane:
    """Where the band may be, nominal: between the skirt and the base's wall, the floor ring and the hub."""
    return _zcyl(BASE_R_IN - 0.01, COIL_FLOOR_Z1 + 0.01, HUB_Z0 - 0.01).cut(_zcyl(SKIRT_R1 + 0.01, COIL_FLOOR_Z0, HUB_Z0))


def roll_servo_heads() -> cq.Workplane:
    """The heads of the roll servo's four tab screws, nominal ISO 4762."""
    z0 = MG996R_TAB_Z + P.MG996R.tab_thickness
    out = None
    for x, y in roll_servo_holes():
        head = _zcyl(P.M3_HEAD_D / 2, z0, HEADS_TOP, x, y)
        out = head if out is None else out.union(head)
    return out


def hub_screw_heads() -> cq.Workplane:
    """The heads of the four rotating radial M3 x 6 hub shell screws, conservative P.M3_HEAD_D x P.M3_HEAD_H (NEON-R16-2)."""
    out = None
    for angle in boss_angles():
        head = _radial(angle, P.M3_HEAD_D / 2, R_OUT, R_OUT + P.M3_HEAD_H, HUB_SCREW_Z)
        out = head if out is None else out.union(head)
    return out


def junction_envelope(board: str) -> cq.Workplane:
    """A servo-lead junction board in the forearm (decisions E10, E12): the stripboard with its foam tape and supply
    wires under it, the headers and the plugs on them."""
    x, holes = next((x, n) for name, x, n in P.JUNCTION_BOARDS if name == board)
    half = max(P.JUNCTION_STRIPS * P.STRIPBOARD_PITCH, P.SERVO_PLUG_W) / 2
    z0 = Z_END + P.JUNCTION_Z0
    return _box(x - half, x + half, T2, T2 + sum(P.JUNCTION_STACK), z0, z0 + holes * P.STRIPBOARD_PITCH)


def shell_pieces_names() -> tuple[str, ...]:
    return tuple(f"forearm_shell_{word}_{end}" for word in ("dorsal", "palmar") for end in SHELL_ENDS)


def all_parts() -> dict[str, cq.Workplane]:
    from cad import wrist_bay

    return {
        **shell_pieces(),
        "forearm_spine": forearm_spine(),
        "servo_spool_cw": servo_spool("cw"),
        "servo_spool_ccw": servo_spool("ccw"),
        **{f"{name}_spool": wrist_spool(name) for name in P.WRIST_SERVO_JOINTS},
        **wrist_bay.printed(),
        "roll_hub": roll_hub(),
        "roll_base": roll_base(),
        "roll_coil_floor": roll_coil_floor(),
    }


# --- Clash check -------------------------------------------------------------------
def _bbox_hit(a: cq.Workplane, b: cq.Workplane, tol: float = 0.01) -> bool:
    A, B = a.val().BoundingBox(), b.val().BoundingBox()
    return (
        A.xmin < B.xmax - tol
        and B.xmin < A.xmax - tol
        and A.ymin < B.ymax - tol
        and B.ymin < A.ymax - tol
        and A.zmin < B.zmax - tol
        and B.zmin < A.zmax - tol
    )


def forearm_items(parts: dict[str, cq.Workplane] | None = None) -> dict[str, cq.Workplane]:
    """Everything that turns with J18, with all 16 MG90S slots, both wrist servos, the four sheaves and what
    carries them in."""
    from cad import wrist_bay

    parts = parts or all_parts()
    items = {k: parts[k] for k in (*shell_pieces_names(), "forearm_spine", "roll_hub")}
    items["wrist_base"] = wrist_base()
    items["hub_screw_heads"] = hub_screw_heads()
    items["mg90s_tab_screws"] = mg90s_tab_screws(protruding_only=True)
    for board, *_ in P.JUNCTION_BOARDS:
        items[f"junction_{board}"] = junction_envelope(board)
    for tier, side, col, z in slots():
        tag = f"t{tier}{'d' if side > 0 else 'p'}{'r' if col > 0 else 'u'}"
        items[f"mg90s_{tag}"] = mg90s_envelope(side, col, z)
        items[f"spool_{tag}"] = place_spool(parts[f"servo_spool_{servo_spool_parity(side, col)}"], side, col, z)
    for name, flip, z in wrist_servos():
        items[f"mg996r_{name}"] = wrist_servo_envelope(flip, z)
        items[f"spool_{name}"] = place_wrist_spool(parts[f"{name}_spool"], flip, z)
    items["mg996r_wrist_yaw"] = wrist_bay.yaw_servo_envelope()
    items["spool_wrist_yaw"] = wrist_bay.place_yaw_spool(parts["wrist_yaw_spool"])
    for name in ("wrist_fork_palmar", "wrist_fork_dorsal", "wrist_yaw_bracket_radial", "wrist_yaw_bracket_ulnar"):
        items[name] = parts[name]
    for at in wrist_bay.sheaves():
        items[f"wrist_sheave_{wrist_bay.SHEAVE_PLACE[at.name]}"] = wrist_bay.place_sheave(parts[wrist_bay.sheave_part(at.bearings)], at)
    return items


def fixed_items(parts: dict[str, cq.Workplane] | None = None) -> dict[str, cq.Workplane]:
    """Everything that stays still while J18 turns: the roll base, its servo and its tab screws' heads, the clock
    spring's floor ring and the space its band is wound in, and the bench supply."""
    parts = parts or all_parts()
    return {"roll_base": parts["roll_base"], "mg996r": mg996r_envelope(), "roll_servo_heads": roll_servo_heads(),
            "roll_coil_floor": parts["roll_coil_floor"], "clock_spring": clock_spring_envelope(), "psu": psu_envelope()}  # fmt: skip


def clash_check(parts: dict[str, cq.Workplane] | None = None) -> float:
    """Worst pairwise overlap volume (mm^3): every forearm item against every other,
    then each against the fixed base, MG996R and bench supply at J18 = lo, 0 and hi."""
    parts = parts or all_parts()
    moving = forearm_items(parts)
    fixed = fixed_items(parts)
    worst = 0.0

    def test(na: str, a: cq.Workplane, nb: str, b: cq.Workplane, tag: str) -> None:
        nonlocal worst
        if not _bbox_hit(a, b):
            return
        v = _overlap(a, b)
        if v > 1e-3:
            print(f"  clash {tag}: {na} x {nb} = {v:.3f} mm^3")
        worst = max(worst, v)

    names = list(moving)
    for i, na in enumerate(names):
        for nb in names[i + 1 :]:
            test(na, moving[na], nb, moving[nb], "static")
    still = list(fixed)
    for i, na in enumerate(still):
        for nb in still[i + 1 :]:
            test(na, fixed[na], nb, fixed[nb], "static")
    j18 = P.JOINT_BY_NAME["forearm_roll"]
    for roll in (j18.lo, 0.0, j18.hi):
        for na, a in moving.items():
            ra = a.rotate((0, 0, 0), (0, 0, 1), roll)
            for nb, b in fixed.items():
                test(na, ra, nb, b, f"roll={roll:+.0f}")
    return worst


if __name__ == "__main__":
    parts = all_parts()
    for name, wp in parts.items():
        shape = wp.val()
        bb = shape.BoundingBox()
        print(
            f"{name:22s} valid={shape.isValid()} solids={len(wp.solids().vals())} "
            f"vol={shape.Volume():8.0f} bbox=({bb.xlen:.1f}, {bb.ylen:.1f}, {bb.zlen:.1f})"
        )
    print(f"slots={len(slots())} worst forearm overlap={clash_check(parts):.4f} mm^3")
