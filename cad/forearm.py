"""hand1 forearm: clamshell shells, servo spine, tendon spools, roll hub and roll base.

Layout (docs/decisions.md M3, M14). The forearm runs from FOREARM_START_Z down to
FOREARM_END_Z. Dorsal and palmar half-tubes clamp the spine plate between them with
bolted ears. Each MG90S drops through a spine cutout and hangs on its tabs. The +Y and
-Y rows are staggered half a tier, so each body passes between the opposite face's
spools. Each servo drives one two-groove spool. Below the MG90S tiers, the two wrist
MG996R (J16, J17) hang through the spine from its +Y face, lying across the forearm with
their shafts on opposite sides of the axis, each under its own spool (decisions L2). The
roll MG996R stands in the roll base with its shaft on the forearm axis and turns the
roll hub, which carries the shells (J18).
The PCA9685 boards and the Pico stand in rails in the base, which does not turn.

Every part is built in the hand frame at the home pose, except the spool, which is
built in its own frame: axis on Z, z = 0 at the horn face. Every dimension comes from
cad/parameters.py. The servo and bench-supply envelopes are nominal boxes used only by the
clash check.
"""

from __future__ import annotations

import math

import cadquery as cq

from cad import parameters as P
from cad.palm import _box, seat_cutter
from cad.thumb import _zcyl
from cad.wrist import _overlap, wrist_base

R_OUT = P.FOREARM_DIAMETER / 2
R_IN = R_OUT - P.FOREARM_WALL
T2 = P.SPINE_THICKNESS / 2
Z_TOP, Z_END = P.FOREARM_START_Z, P.FOREARM_END_Z
BASE_R = P.FOREARM_BASE_DIAMETER / 2
BASE_R_IN = BASE_R - P.ROLL_BASE_WALL
BASE_Z0 = Z_END - P.FOREARM_BASE_LENGTH
FLOOR_Z = BASE_Z0 + P.ROLL_BASE_FLOOR
HUB_Z0 = Z_END - P.ROLL_HUB_T
MG996R_TOP = HUB_Z0 - P.HORN_GAP
MG996R_X = -(P.MG996R.length / 2 - P.MG996R.shaft_offset)  # body centre; shaft on the roll axis
MG996R_TAB_Z = MG996R_TOP - P.MG996R.height + P.MG996R.tab_height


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
    column +1 is on the radial (+X) side, z is the body centre."""
    out = []
    for tier in range(P.SERVO_TIERS):
        top = Z_TOP - P.SERVO_TOP_MARGIN - tier * P.SERVO_TIER_PITCH
        for side, frac in zip((1, -1), P.SERVO_SIDE_OFFSET):
            for col in (1, -1):
                out.append((tier, side, col, top - frac * P.SERVO_TIER_PITCH))
    return out


def spool_axis(side: int, col: int, z: float) -> tuple[float, float, float]:
    """Centre of a spool's horn face in the hand frame. The shaft sits at the body's
    inner end, so the two spools on one face clear each other."""
    s = P.MG90S
    x = col * (P.SERVO_COLUMN_X - (s.length / 2 - s.shaft_offset))
    y = side * (T2 - s.tab_height + s.height + P.HORN_GAP)
    return (x, y, z)


def place_spool(wp: cq.Workplane, side: int, col: int, z: float) -> cq.Workplane:
    """Spool frame to hand frame: local +Z points away from the spine."""
    return wp.rotate((0, 0, 0), (1, 0, 0), -90.0 * side).translate(spool_axis(side, col, z))


def mg90s_envelope(side: int, col: int, z: float) -> cq.Workplane:
    """Nominal MG90S body plus tabs, hanging on the spine face at y = side * T2."""
    s = P.MG90S
    xc = col * P.SERVO_COLUMN_X
    yb, yt = sorted((side * (T2 - s.tab_height), side * (T2 - s.tab_height + s.height)))
    ya, yc = sorted((side * T2, side * (T2 + s.tab_thickness)))
    zb, zt = z - s.width / 2, z + s.width / 2
    body = _box(xc - s.length / 2, xc + s.length / 2, yb, yt, zb, zt)
    return body.union(_box(xc - s.tab_span / 2, xc + s.tab_span / 2, ya, yc, zb, zt))


def wrist_servos() -> list[tuple[str, int, float]]:
    """(joint name, flip, z) of the two wrist MG996R, in bay order from the wrist end.
    flip is the side of the forearm axis the shaft sits on, z is the body centre."""
    z0 = min(z for *_, z in slots()) - P.WRIST_SERVO_GAP
    return [(name, flip, z0 - k * P.WRIST_SERVO_PITCH) for k, (name, flip) in enumerate(zip(P.WRIST_SERVO_JOINTS, (1, -1)))]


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
    MG90S row on that face, and one over both wrist spools in the dorsal shell."""
    top = Z_TOP - P.SHELL_WINDOW_RIM
    reach = P.SPOOL_FLANGE_D / 2 + P.SHELL_WINDOW_REACH
    half = abs(spool_axis(1, 1, 0.0)[0]) + P.SERVO_SPOOL_PCD / 2 + P.SHELL_WINDOW_SIDE
    out = [(half, z - reach, min(z + reach, top)) for z in sorted({z for _, s, _, z in slots() if s == side}, reverse=True)]
    if side > 0:
        ws = [(abs(wrist_spool_axis(flip, z)[0]), z, name) for name, flip, z in wrist_servos()]
        half = max(x + P.WRIST_SPOOL_PCD[n] / 2 for x, _, n in ws) + P.SHELL_WINDOW_SIDE
        z0 = max(min(z - wrist_spool_r(n) for _, z, n in ws) - P.SHELL_WINDOW_REACH, Z_END + P.SHELL_BOSS_LEN)  # above the hub's posts
        out.append((half, z0, max(z + wrist_spool_r(n) for _, z, n in ws) + P.SHELL_WINDOW_REACH))
    return out


def liner_seats() -> dict[str, list[tuple[float, float]]]:
    """Joint name -> (x, y) of the two liner seats of its tendon pair in the spine's comb
    (decisions M16). A joint's seats are on the face its spool is on, in one column: the
    radial column's joints at +X, the first tier nearest the middle. 'spare' is the empty slot's."""
    pitch = P.LINER_SEAT_PITCH
    y0 = T2 + P.PTFE_BORE / 2 + (pitch - P.PTFE_BORE) / 2 + 0.1
    names = [j.name for j in P.JOINTS if j.servo == "MG90S"] + ["spare"]
    out = {}
    for name, (tier, side, col, _) in zip(names, slots()):
        x = col * (tier + 0.5) * pitch
        out[name] = [(x, side * (y0 + row * pitch)) for row in (0, 1)]
    return out


def comb_block() -> tuple[float, float, float]:
    """(half x, half y, length along Z) of the liner comb at the spine's wrist end."""
    half = P.PTFE_BORE / 2 + (P.LINER_SEAT_PITCH - P.PTFE_BORE)
    xs = [abs(x) for seats in liner_seats().values() for x, _ in seats]
    ys = [abs(y) for seats in liner_seats().values() for _, y in seats]
    return max(xs) + half, max(ys) + half, P.LINER_SEAT_DEPTH + P.LINER_SEAT_FLOOR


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


def forearm_spine() -> cq.Workplane:
    s, c = P.MG90S, P.CLEARANCE
    part = _box(-R_OUT, R_OUT, -T2, T2, Z_END, Z_TOP).union(_ears(-T2, T2))
    pts = [(col * P.SERVO_COLUMN_X, z) for _, _, col, z in slots()]
    cut = cq.Workplane("XZ").pushPoints(pts).rect(s.length + 2 * c, s.width + 2 * c).extrude(T2 + 1.0, both=True)
    part = part.cut(cut)
    holes = [(x + d * s.hole_spacing / 2, z) for x, z in pts for d in (1, -1)]
    pilots = cq.Workplane("XZ").pushPoints(holes).circle(P.SERVO_SCREW_PILOT / 2).extrude(T2 + 1.0, both=True)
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
    hx, hy, length = comb_block()  # liner comb: a seat for the forearm end of every finger and thumb liner
    part = part.union(_box(-hx, hx, -hy, hy, Z_TOP - length, Z_TOP))
    return part.cut(seat_cutter([xy for seats in liner_seats().values() for xy in seats], Z_TOP, -1))


def wrist_spool_groove_z() -> tuple[float, float]:
    """Centre heights of a wrist spool's two tendon grooves, above its horn face."""
    web, gw = P.WRIST_SPOOL_WEB, P.WRIST_SPOOL_GROOVE_W
    z_drum = P.MG996R_HORN_T + P.HORN_CLEAR + web
    return (z_drum + gw / 2, z_drum + gw / 2 + gw + web)


def wrist_spool(joint: str) -> cq.Workplane:
    """Two-groove antagonistic spool for a wrist MG996R: the stock round horn sits in a
    pocket in the base disc, and the drum above it carries the joint's pitch circle."""
    r = P.WRIST_SPOOL_PCD[joint] / 2
    web, gw, hc = P.WRIST_SPOOL_WEB, P.WRIST_SPOOL_GROOVE_W, P.HORN_CLEAR
    pocket = P.MG996R_HORN_T + hc
    z_drum = pocket + web
    h = z_drum + 2 * (gw + web)
    r_flange = r + P.WRIST_SPOOL_FLANGE
    r_base = max(r_flange, P.MG996R_HORN_D / 2 + hc + web)
    part = _zcyl(r_base, 0.0, z_drum).union(_zcyl(r_flange, z_drum, h))
    r_groove = r - P.WRIST_TENDON_WIRE_DIAMETER / 2
    for k, zc in enumerate(wrist_spool_groove_z()):
        part = part.cut(_zcyl(r_base + 1.0, zc - gw / 2, zc + gw / 2).cut(_zcyl(r_groove, zc - gw, zc + gw)))
        seat = (  # a slot along the groove for the flat crimp (decisions L4)
            cq.Workplane("YZ", origin=(r_groove - P.SPOOL_SEAT_DEPTH, 0, zc))
            .rect(*P.WRIST_FERRULE_SEAT)
            .extrude(P.SPOOL_SEAT_DEPTH + 0.5)
            .rotate((0, 0, 0), (0, 0, 1), 90.0 + 180.0 * k)
        )
        part = part.cut(seat)
    part = part.cut(_zcyl(P.MG996R_HORN_D / 2 + hc, -1.0, pocket))
    part = part.cut(_zcyl(P.M3_CLEAR / 2, -1.0, h + 1.0)).cut(_zcyl(P.M3_HEAD_D / 2, h - P.M3_HEAD_H, h + 1.0))
    for k in range(4):  # horn screws, turned 45 degrees away from the ferrule seats
        a = math.radians(45.0 + 90.0 * k)
        x, y = P.MG996R_HORN_SCREW_PCD / 2 * math.cos(a), P.MG996R_HORN_SCREW_PCD / 2 * math.sin(a)
        part = part.cut(_zcyl(P.MG996R_HORN_SCREW_PILOT / 2, -1.0, h + 1.0, x, y))
    return part


def servo_spool() -> cq.Workplane:
    """Two-groove antagonistic spool keyed to the trimmed MG90S single-arm horn."""
    r, h = P.SPOOL_FLANGE_D / 2, P.SPOOL_HEIGHT
    part = _zcyl(r, 0.0, h)
    r_groove = P.SERVO_SPOOL_PCD / 2 - P.TENDON_WIRE_DIAMETER / 2
    gw = P.SERVO_SPOOL_GROOVE_W
    for k, zc in enumerate((h / 3, 2 * h / 3)):
        part = part.cut(_zcyl(r + 1.0, zc - gw / 2, zc + gw / 2).cut(_zcyl(r_groove, zc - gw, zc + gw)))
        seat = (
            cq.Workplane("YZ", origin=(r_groove - P.SPOOL_SEAT_DEPTH, 0, zc))
            .circle(P.FERRULE_POCKET_D / 2)
            .extrude(P.SPOOL_SEAT_DEPTH + 0.5)
            .rotate((0, 0, 0), (0, 0, 1), 90.0 + 180.0 * k)
        )
        part = part.cut(seat)
    hc = P.HORN_CLEAR
    aw = P.MG90S_HORN_ARM_W / 2 + hc
    pocket = _zcyl(P.MG90S_HORN_HUB_D / 2 + hc, -1.0, P.MG90S_HORN_HUB_H + hc).union(
        _box(0.0, P.MG90S_HORN_ARM_LEN + hc, -aw, aw, -1.0, P.MG90S_HORN_ARM_T + hc)
    )
    part = part.cut(pocket).cut(_zcyl(P.HORN_SCREW_CLEAR / 2, -1.0, h + 1.0))
    return part.cut(_zcyl(P.HORN_SCREW_HEAD_D / 2, h - P.HORN_SCREW_HEAD_H, h + 1.0))


# --- Roll joint --------------------------------------------------------------------
def roll_hub() -> cq.Workplane:
    """Disc on the MG996R horn that runs in the base bore and carries the shells. Every
    fastener is fitted from above or from outside (decisions M17): the horn's four screws and
    its centre screw from the top face, before the forearm is on, and then one screw through
    each shell wall into an insert in a post."""
    part = _zcyl(BASE_R_IN - P.ROLL_CLEAR, HUB_Z0, Z_END)
    hc = P.HORN_CLEAR
    part = part.cut(_zcyl(P.MG996R_HORN_D / 2 + hc, HUB_Z0 - 1.0, HUB_Z0 + P.MG996R_HORN_T + hc))
    part = part.cut(_zcyl(P.M3_CLEAR / 2, HUB_Z0 - 1.0, Z_END + 1.0))
    part = part.cut(_zcyl(P.M3_HEAD_D / 2, Z_END - P.M3_HEAD_H, Z_END + 1.0))
    for k in range(4):  # horn screws, turned 45 degrees so their heads stand clear of the spine's edge
        a = math.radians(45.0 + 90.0 * k)
        x, y = P.MG996R_HORN_SCREW_PCD / 2 * math.cos(a), P.MG996R_HORN_SCREW_PCD / 2 * math.sin(a)
        part = part.cut(_zcyl(P.MG996R_HORN_SCREW_PILOT / 2, HUB_Z0 - 1.0, Z_END + 1.0, x, y))
    r_post = R_IN - P.HUB_POST_FIT
    ring = _zcyl(r_post, Z_END - 0.5, Z_END + P.SHELL_BOSS_LEN)
    for angle in boss_angles():
        block = _box(r_post - P.HUB_POST_DEPTH, r_post + 1.0, -P.HUB_POST_HALF_W, P.HUB_POST_HALF_W, Z_END - 0.5, Z_END + P.SHELL_BOSS_LEN)
        part = part.union(block.rotate((0, 0, 0), (0, 0, 1), angle).intersect(ring))
        part = part.cut(_radial(angle, P.M3_INSERT_D / 2, r_post - P.M3_INSERT_DEPTH, r_post + 1.0, HUB_SCREW_Z))
    rs, rw, rt = P.RIBBON_SLOT_R, P.RIBBON_SLOT_W / 2, P.RIBBON_SLOT_T / 2
    return part.cut(_box(-rw, rw, rs - rt, rs + rt, HUB_Z0 - 1.0, Z_END + 1.0))


def roll_base() -> cq.Workplane:
    """Fixed cup: MG996R tab posts, board rails, cable hole and bench mounting holes."""
    part = _zcyl(BASE_R, BASE_Z0, Z_END).cut(_zcyl(BASE_R_IN, FLOOR_Z, Z_END + 1.0))
    clip = _zcyl(BASE_R_IN + 0.5, FLOOR_Z - 0.5, Z_END)
    s = P.MG996R
    tab_xs = [MG996R_X + d * s.hole_spacing / 2 for d in (1, -1)]
    pw = P.MG996R_POST_W / 2
    for hx in tab_xs:
        part = part.union(_box(hx - pw, hx + pw, -s.width / 2, s.width / 2, FLOOR_Z - 0.5, MG996R_TAB_Z))
    rail_top = FLOOR_Z + P.BOARD_RAIL_H
    slot_z0 = rail_top - P.BOARD_SLOT_DEPTH
    pca_l = P.PCA9685_SIZE[0] / 2
    xc, yb, sw = P.PCA_BOARD_XC, P.PCA_BOARD_Y, P.BOARD_SLOT_W
    rails, slots_ = [], []
    for sy in (1, -1):
        y0, y1 = sorted((sy * (yb - 2.0), sy * (yb + sw + 2.0)))
        rails.append(_box(xc - pca_l - 1.5, xc + pca_l + 1.5, y0, y1, FLOOR_Z - 0.5, rail_top))
        y0, y1 = sorted((sy * yb, sy * (yb + sw)))
        slots_.append(_box(xc - pca_l - 0.2, xc + pca_l + 0.2, y0, y1, slot_z0, rail_top + 1.0))
    px, pico_l = P.PICO_BOARD_X, P.PICO_SIZE[0] / 2
    rails.append(_box(px - 2.0, px + sw + 2.0, -pico_l - 1.5, pico_l + 1.5, FLOOR_Z - 0.5, rail_top))
    slots_.append(_box(px, px + sw, -pico_l - 0.2, pico_l + 0.2, slot_z0, rail_top + 1.0))
    rail = rails[0]
    for r in rails[1:]:
        rail = rail.union(r)
    part = part.union(rail.intersect(clip))
    for sl in slots_:
        part = part.cut(sl)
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
    return part.cut(hole)


def all_parts() -> dict[str, cq.Workplane]:
    return {
        "forearm_shell_dorsal": forearm_shell(1),
        "forearm_shell_palmar": forearm_shell(-1),
        "forearm_spine": forearm_spine(),
        "servo_spool": servo_spool(),
        **{f"{name}_spool": wrist_spool(name) for name in P.WRIST_SERVO_JOINTS},
        "roll_hub": roll_hub(),
        "roll_base": roll_base(),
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
    """Everything that turns with J18, with all 16 MG90S slots and both wrist servos in."""
    parts = parts or all_parts()
    items = {k: parts[k] for k in ("forearm_shell_dorsal", "forearm_shell_palmar", "forearm_spine", "roll_hub")}
    items["wrist_base"] = wrist_base()
    for tier, side, col, z in slots():
        tag = f"t{tier}{'d' if side > 0 else 'p'}{'r' if col > 0 else 'u'}"
        items[f"mg90s_{tag}"] = mg90s_envelope(side, col, z)
        items[f"spool_{tag}"] = place_spool(parts["servo_spool"], side, col, z)
    for name, flip, z in wrist_servos():
        items[f"mg996r_{name}"] = wrist_servo_envelope(flip, z)
        items[f"spool_{name}"] = place_wrist_spool(parts[f"{name}_spool"], flip, z)
    return items


def fixed_items(parts: dict[str, cq.Workplane] | None = None) -> dict[str, cq.Workplane]:
    """Everything that stays still while J18 turns: the roll base, its servo and the bench supply."""
    parts = parts or all_parts()
    return {"roll_base": parts["roll_base"], "mg996r": mg996r_envelope(), "psu": psu_envelope()}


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
