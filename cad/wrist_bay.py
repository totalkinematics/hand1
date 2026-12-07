"""hand1 wrist bay: the four wrist ropes, their sheaves and what carries them (decisions M22).

The pitch servo (J16) lies across the forearm as L2 put it. The yaw servo (J17) lies along the
forearm below it, put in shaft first from the dorsal face, so its spool is on the palmar face.

- The dorsal pitch rope runs straight from its sector to the pitch spool.
- The palmar pitch rope leans under the pitch servo, turns on a sheave, crosses the spine through
  a slot, turns on a second sheave and runs up to the same side of the pitch spool from below.
- Each yaw rope leans straight from its eyelet into the palmar edge strip, turns on one sheave
  and runs to the yaw spool.

A sheave runs on MF63ZZ on a 3 mm dowel pressed through two cheeks, the way a finger joint does
(decisions M10). The two crossover forks stand on the spine back to back and share two bolts. A
yaw bracket is a pedestal on the palmar face with its outer cheek hung from a wall above the sheave.

Everything is in the hand frame at the home pose. Every dimension comes from cad/parameters.py.
tools/wrist_gate.py measures this module's solids with the rest of the forearm; cad/forearm.py cuts the
spine for them and cad/build_all.py exports them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import cadquery as cq
import numpy as np

from cad import forearm as F
from cad import parameters as P
from cad import wrist as W
from cad.palm import _box
from cad.thumb import _zcyl

S = P.MG996R
T2 = P.SPINE_THICKNESS / 2
ROPE_R = P.WRIST_TENDON_WIRE_DIAMETER / 2
SHEAVE_R = P.WRIST_SHEAVE_ROOT_D / 2 + ROPE_R  # the rope's centreline on a sheave
SHEAVE_RIM_R = SHEAVE_R + P.WRIST_SHEAVE_FLANGE
SHEAVE_RIM_W = P.WRIST_SINGLE_GROOVE_W + 2 * P.WRIST_SHEAVE_RIM_WALL
BEARING_SEAT = P.PIVOT_BEARING_W - P.BEARING_FLANGE_W  # how deep an MF63ZZ sits in its pocket
ROPES = ("P+", "P-", "Y+", "Y-")
JOINT_OF = {"P+": "wrist_pitch", "P-": "wrist_pitch", "Y+": "wrist_yaw", "Y-": "wrist_yaw"}


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# --- Servos ------------------------------------------------------------------------
def pitch_servo() -> tuple[int, float]:
    """(flip, z) of the pitch MG996R, as cad.forearm places it."""
    return next((flip, z) for name, flip, z in F.wrist_servos() if name == "wrist_pitch")


def pitch_spool() -> tuple[np.ndarray, float, tuple[float, float]]:
    """(horn-face centre, tendon pitch radius, y of its two grooves) of the pitch spool."""
    flip, z = pitch_servo()
    c = np.array(F.wrist_spool_axis(flip, z))
    return c, P.WRIST_SPOOL_PCD["wrist_pitch"] / 2, tuple(c[1] + g for g in F.wrist_spool_groove_z())


@dataclass(frozen=True)
class YawServo:
    """The yaw MG996R lying along the forearm, its shaft pointing palmar through the spine."""

    x: float  # body centre, across the forearm
    tab_z: tuple[float, float]  # its tabs, hub end and wrist end
    body_z: tuple[float, float]
    shaft_z: float
    tower_y: float  # the end of its gear tower, on the palmar side
    bottom_y: float  # the far end of its body, on the dorsal side

    @property
    def horn_y(self) -> float:
        return self.tower_y - P.HORN_GAP

    @property
    def holes(self) -> list[tuple[float, float]]:
        """(x, z) of its four tab holes."""
        zc = sum(self.tab_z) / 2
        return [(self.x + e * P.MG996R_HOLE_PITCH_W / 2, zc + d * S.hole_spacing / 2) for d in (1, -1) for e in (1, -1)]


def yaw_servo() -> YawServo:
    """Its tabs lie on the dorsal face, so the body stands on the dorsal side and the gear tower comes through.
    The shaft is at the hub end, which leaves the yaw ropes their run from the sheaves."""
    _, pz = pitch_servo()
    top = pz - S.width / 2 - P.WRIST_GATE_STANDOFF - P.WRIST_YAW_SERVO_DROP
    body = (top - (S.tab_span + S.length) / 2, top - (S.tab_span - S.length) / 2)
    return YawServo(P.WRIST_YAW_SERVO_X, (top - S.tab_span, top), body, body[0] + S.shaft_offset, T2 - (S.height - S.tab_height - S.tab_thickness), T2 + S.tab_thickness + S.tab_height)


def yaw_spool() -> tuple[np.ndarray, float, tuple[float, float]]:
    """(horn-face centre, tendon pitch radius, y of its two grooves) of the yaw spool, which stands palmar."""
    ys = yaw_servo()
    return np.array([ys.x, ys.horn_y, ys.shaft_z]), P.WRIST_SPOOL_PCD["wrist_yaw"] / 2, tuple(ys.horn_y - g for g in F.wrist_spool_groove_z("wrist_yaw"))


def z_end() -> float:
    """Where the shells end."""
    return P.FOREARM_END_Z


def shell_length() -> float:
    return P.FOREARM_SHELL_LENGTH


def yaw_servo_envelope() -> cq.Workplane:
    ys, hw = yaw_servo(), S.width / 2
    body = _box(ys.x - hw, ys.x + hw, ys.tower_y, ys.bottom_y, *ys.body_z)
    return body.union(_box(ys.x - hw, ys.x + hw, T2, T2 + S.tab_thickness, *ys.tab_z))


def yaw_spool_envelope() -> cq.Workplane:
    c, _, _ = yaw_spool()
    return cq.Workplane("XZ", origin=tuple(c)).circle(F.wrist_spool_r("wrist_yaw")).extrude(F.wrist_spool_height("wrist_yaw"))  # XZ extrudes towards -Y


# --- Ropes -------------------------------------------------------------------------
@dataclass(frozen=True)
class Turn:
    """A rope turned on a sheave: it comes along d_in to the corner q and leaves along d_out."""

    q: np.ndarray
    d_in: np.ndarray
    d_out: np.ndarray

    @property
    def wrap(self) -> float:
        return math.acos(float(np.clip(self.d_in @ self.d_out, -1.0, 1.0)))

    @property
    def inward(self) -> np.ndarray:
        return _unit(self.d_out - self.d_in)

    @property
    def centre(self) -> np.ndarray:
        return self.q + SHEAVE_R / math.cos(self.wrap / 2) * self.inward

    @property
    def axis(self) -> np.ndarray:
        """The sheave's axle, turned to point towards +X or, failing that, +Y."""
        a = _unit(np.cross(self.d_in, self.d_out))
        k = 0 if abs(a[0]) > abs(a[1]) else 1
        return a if a[k] > 0 else -a

    @property
    def on(self) -> np.ndarray:
        return self.q - SHEAVE_R * math.tan(self.wrap / 2) * self.d_in

    @property
    def off(self) -> np.ndarray:
        return self.q + SHEAVE_R * math.tan(self.wrap / 2) * self.d_out

    def arc(self, n: int = 9) -> list[np.ndarray]:
        c, a0, a1 = self.centre, self.on - self.centre, self.off - self.centre
        return [c + SHEAVE_R * _unit(a0 * (1 - w) + a1 * w) for w in np.linspace(0.0, 1.0, n)]


def _turn(p_in, q, p_out) -> Turn:
    q = np.asarray(q, float)
    return Turn(q, _unit(q - np.asarray(p_in, float)), _unit(np.asarray(p_out, float) - q))


def _tangent(a, centre, radius: float, side: int) -> np.ndarray:
    """Where the straight run from a = (x, z) meets a circle about centre = (x, z): the tangent point on the +x or -x side."""
    a, c = np.asarray(a, float), np.asarray(centre, float)
    d = float(np.linalg.norm(c - a))
    base, half = math.atan2(c[1] - a[1], c[0] - a[0]), math.asin(radius / d)
    pts = [a + math.sqrt(d * d - radius * radius) * np.array([math.cos(base + sg * half), math.sin(base + sg * half)]) for sg in (1, -1)]
    return max(pts, key=lambda p: side * p[0])


@dataclass(frozen=True)
class Rope:
    name: str  # 'P+', 'P-', 'Y+', 'Y-'
    start: np.ndarray  # where it leaves the wrist: its sector's tangent point or its eyelet
    turns: tuple[Turn, ...]
    end: np.ndarray  # where it meets its spool's pitch circle
    groove: int  # which groove of its spool, 0 nearest the horn

    @property
    def joint(self) -> str:
        return JOINT_OF[self.name]

    def runs(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Its straight runs, wrist end first."""
        pts = [self.start, *[p for t in self.turns for p in (t.on, t.off)], self.end]
        return [(pts[i], pts[i + 1]) for i in range(0, len(pts), 2)]

    def points(self) -> list[np.ndarray]:
        """Its centreline from the wrist to its spool."""
        out = [self.start]
        for t in self.turns:
            out += t.arc()
        return [*out, self.end]

    @property
    def fleet_start_deg(self) -> float:
        """How far its first run leans out of the plane it leaves the wrist in: its sector's (x constant) for a
        pitch rope. A yaw rope leaves a flared eyelet, which has no plane."""
        d = _unit(self.runs()[0][1] - self.start)
        return math.degrees(math.asin(abs(d[0]))) if self.joint == "wrist_pitch" else 0.0

    @property
    def fleet_end_deg(self) -> float:
        """How far its last run leans out of its groove's plane (y constant) at the spool."""
        a, b = self.runs()[-1]
        return math.degrees(math.asin(abs(_unit(b - a)[1])))


@lru_cache(maxsize=None)
def _ropes(key) -> dict[str, Rope]:
    pc, pr, pg = pitch_spool()
    yc, yr, yg = yaw_spool()
    out = {}
    # Dorsal pitch rope: straight to the +x side of the pitch spool, in the groove further from the horn.
    s = np.array([P.WRIST_PITCH_ANCHOR_X, W.SECTOR_R, 0.0])
    t = _tangent((s[0], s[2]), (pc[0], pc[2]), pr, 1)
    out["P+"] = Rope("P+", s, (), np.array([t[0], pg[1], t[1]]), 1)
    # Palmar pitch rope: its first turn is set under its start, all but in the upright plane through its start and
    # its second turn, so the two crossover sheaves stand upright and within a degree of parallel; the second turn
    # is under the spool's +x side, in the groove nearer the horn.
    s = np.array([P.WRIST_PITCH_ANCHOR_X, -W.SECTOR_R, 0.0])
    q1 = np.array([*P.WRIST_CROSS_START, P.WRIST_CROSS_Z[0]])
    q2 = np.array([pc[0] + pr, pg[0], P.WRIST_CROSS_Z[1]])
    end = np.array([pc[0] + pr, pg[0], pc[2]])
    out["P-"] = Rope("P-", s, (_turn(s, q1, q2), _turn(q1, q2, end)), end, 0)
    # Yaw ropes: each to the outer side of the yaw spool, one in each groove.
    for name, sx, groove in (("Y+", 1, 0), ("Y-", -1, 1)):
        s = np.array([sx * P.WRIST_YAW_EYELET_X, 0.0, 0.0])
        q = np.array([sx * P.WRIST_YAW_TURN[0], *P.WRIST_YAW_TURN[1:]])
        t = _tangent((q[0], q[2]), (yc[0], yc[2]), yr, sx)
        end = np.array([t[0], yg[groove], t[1]])
        out[name] = Rope(name, s, (_turn(s, q, end),), end, groove)
    return out


def _key() -> tuple:
    return (P.WRIST_YAW_SERVO_X, P.WRIST_YAW_SERVO_DROP, P.WRIST_YAW_DRUM_RISE, P.WRIST_YAW_TURN, P.WRIST_CROSS_START, P.WRIST_CROSS_Z, pitch_servo())


def ropes() -> dict[str, Rope]:
    return _ropes(_key())


def pulls(joint: str) -> str:
    """The rope its spool winds on as the joint's angle rises: the one whose hand end that turn brings towards the
    forearm. A pitch rope's hand end is on its sector; a yaw rope's is its anchor under the hand mount's ear."""
    axis = np.array([1.0, 0.0, 0.0]) if joint == "wrist_pitch" else np.array([0.0, 1.0, 0.0])  # as cad.wrist.pose_hand turns it
    ends = {n: r.start for n, r in ropes().items() if r.joint == joint}
    if joint == "wrist_yaw":
        ends = {n: np.array([math.copysign(P.WRIST_YAW_ANCHOR_X, e[0]), 0.0, W.MOUNT_Z0]) for n, e in ends.items()}
    (name,) = [n for n, e in ends.items() if np.cross(axis, e)[2] < 0]
    return name


def spool_turn(joint: str) -> int:
    """Which way the joint's spool turns as its angle rises, seen from its horn: +1 counter-clockwise, -1
    clockwise. tools/turns.py takes each wrist joint's turn from here, and the firmware's sign for the joint is made
    from it (decisions E9)."""
    centre, _, grooves = pitch_spool() if joint == "wrist_pitch" else yaw_spool()
    a, b = ropes()[pulls(joint)].runs()[-1]
    spin = float(np.cross(b - centre, _unit(b - a))[1])  # about +Y, as the rope winds on
    horn = math.copysign(1.0, grooves[0] - centre[1])  # the side of the servo its horn is on
    return int(math.copysign(1.0, spin * horn))


@dataclass(frozen=True)
class SheaveAt:
    name: str  # 'P-1', 'P-2', 'Y+', 'Y-'
    rope: str
    turn: Turn
    bearings: int

    @property
    def half_gap(self) -> float:
        """From the sheave's mid-plane to the inner face of a cheek: half its hub, and KNUCKLE_GAP for a bearing's flange."""
        return sheave_width(self.bearings) / 2 + P.KNUCKLE_GAP

    @property
    def dowel_length(self) -> float:
        return 2 * (self.half_gap + P.CHEEK_WALL)

    @property
    def axial_play(self) -> tuple[float, float]:
        """(outward -axis play, inward +axis play) of the sheave between its cheeks, mm."""
        w = sheave_width(self.bearings)
        play_in = self.half_gap - (w / 2 + P.BEARING_FLANGE_W)
        play_out = P.WRIST_SHEAVE_OUT_PLAY if self.bearings == 1 else play_in
        return (play_out, play_in)


def stall_tension(joint: str) -> float:
    """A wrist rope's pull at its servo's stall, N (as tools/loads.py has it)."""
    volts, (a, b) = P.SERVO_BUS_V, P.MG996R_STALL_KGCM
    kgcm = a[1] + (volts - a[0]) / (b[0] - a[0]) * (b[1] - a[1])
    return kgcm * 9.80665 / 100.0 / (P.WRIST_SPOOL_PCD[joint] / 2000.0)


def sheave_load(joint: str, wrap: float) -> float:
    """What a rope at stall presses its sheave with, N."""
    return 2 * stall_tension(joint) * math.sin(wrap / 2)


def bearings_for(joint: str, wrap: float) -> int:
    """MF63ZZ a sheave needs to stay inside the bearing's static rating at servo stall."""
    return max(1, math.ceil(sheave_load(joint, wrap) / P.MF63ZZ_STATIC_N - 1e-9))


def sheaves() -> list[SheaveAt]:
    out = []
    for r in ropes().values():
        for i, t in enumerate(r.turns):
            out.append(SheaveAt(r.name + (str(i + 1) if len(r.turns) > 1 else ""), r.name, t, bearings_for(r.joint, t.wrap)))
    return out


def sheave_width(bearings: int) -> float:
    """A sheave's hub along its axle: its rim, or two bearing seats back to back."""
    return max(SHEAVE_RIM_W, bearings * BEARING_SEAT)


def base_holes() -> dict[str, tuple[np.ndarray, float]]:
    """rope -> (where it passes the middle of the wrist base's flange, the angle its liner's hole leans from the
    forearm's axis, degrees). The holes as built stand square to the flange under each rope's start."""
    zm = W.BASE_Z0 + P.WRIST_BASE_T / 2
    out = {}
    for name, r in ropes().items():
        a, b = r.runs()[0]
        d = _unit(b - a)
        out[name] = (a + d * ((zm - a[2]) / d[2]), math.degrees(math.acos(abs(d[2]))))
    return out


def pitch_hole_wall(name: str) -> float:
    """The least that is left between a pitch rope's liner hole and the wrist base's bore: the hole leans, so it
    is nearest the bore at one face of the flange."""
    a, b = ropes()[name].runs()[0]
    d = _unit(b - a)
    near = min(float(np.hypot(*(a + d * ((z - a[2]) / d[2]))[:2])) for z in (W.BASE_Z0, W.BASE_Z1))
    return near - P.WRIST_PTFE_BORE / 2 - P.WRIST_BASE_BORE / 2


# --- Parts -------------------------------------------------------------------------
def sheave(bearings: int) -> cq.Workplane:
    """An idler sheave in its own frame: axle on Z, mid-plane at z = 0. One MF63ZZ seats from the +Z face, or two
    back to back, flanges outward."""
    w, rw = sheave_width(bearings), SHEAVE_RIM_W
    part = _zcyl(SHEAVE_RIM_R, -rw / 2, rw / 2).union(_zcyl(P.WRIST_SHEAVE_HUB_D / 2, -w / 2, w / 2))
    gw = P.WRIST_SINGLE_GROOVE_W
    part = part.cut(_zcyl(SHEAVE_RIM_R + 1.0, -gw / 2, gw / 2).cut(_zcyl(P.WRIST_SHEAVE_ROOT_D / 2, -gw, gw)))
    part = part.cut(_zcyl(P.AXLE_CLEAR_BORE / 2, -w, w))
    part = part.cut(_zcyl(P.BEARING_POCKET_D / 2, w / 2 - BEARING_SEAT, w))
    if bearings > 1:
        part = part.cut(_zcyl(P.BEARING_POCKET_D / 2, -w, -w / 2 + BEARING_SEAT))
    return part


def _frame(origin, x_dir, normal) -> cq.Plane:
    return cq.Plane(origin=tuple(float(v) for v in origin), xDir=tuple(float(v) for v in x_dir), normal=tuple(float(v) for v in normal))


def place_sheave(wp: cq.Workplane, at: SheaveAt) -> cq.Workplane:
    """Sheave frame to hand frame: its axle along the turn's axis."""
    t = at.turn
    plane = _frame(t.centre, t.inward, t.axis)
    return cq.Workplane("XY").add(wp.val().located(cq.Location(plane)))


def _lbox(plane: cq.Plane, x: tuple[float, float], y: tuple[float, float], z: tuple[float, float]) -> cq.Workplane:
    """A box given in a plane's own coordinates."""
    wp = cq.Workplane(plane).transformed(offset=((x[0] + x[1]) / 2, (y[0] + y[1]) / 2, z[0]))
    return wp.rect(x[1] - x[0], y[1] - y[0]).extrude(z[1] - z[0])


def _lcyl(plane: cq.Plane, r: float, z: tuple[float, float], x: float = 0.0, y: float = 0.0) -> cq.Workplane:
    return cq.Workplane(plane).transformed(offset=(x, y, z[0])).circle(r).extrude(z[1] - z[0])


def _half(side: int) -> cq.Workplane:
    """Everything on one side of the spine's face: side +1 dorsal, -1 palmar."""
    y0, y1 = sorted((side * T2, side * F.F_REACH))
    return _box(-F.F_REACH, F.F_REACH, y0, y1, -400.0, 100.0)


def cross_sheaves() -> tuple[SheaveAt, SheaveAt]:
    a, b = (s for s in sheaves() if s.rope == "P-")
    return a, b


def cross_slot() -> cq.Workplane:
    """The palmar pitch rope's way through the spine and the two forks' feet: a round slot along its crossing run."""
    a, b = cross_sheaves()
    p0, p1 = a.turn.off, b.turn.on
    d = _unit(p1 - p0)
    plane = _frame(p0, _unit(np.cross(d, [0.0, 0.0, 1.0])), d)
    return _lcyl(plane, P.WRIST_ROPE_SLOT_R, (0.0, float(np.linalg.norm(p1 - p0))))


def cross_bolts() -> list[tuple[float, float]]:
    """(x, z) of the two M3 bolts that hold both crossover forks to the spine, through both feet."""
    a, b = cross_sheaves()
    p0, p1 = a.turn.off, b.turn.on
    x0 = float(p0[0] + (p1[0] - p0[0]) * (0.0 - p0[1]) / (p1[1] - p0[1]))  # where the rope crosses the spine's mid-plane
    z = min(a.turn.centre[2], b.turn.centre[2]) - P.WRIST_FORK_BOLT_DROP
    return [(x0 + dx, z) for dx in P.WRIST_FORK_BOLT_X]


def cross_fork(k: int) -> cq.Workplane:
    """Crossover fork k (0: on the palmar face, 1: on the dorsal face): two cheeks from the dowel to the spine's
    face and a foot on the face, which runs on towards the hub for the two bolts."""
    at = cross_sheaves()[k]
    side = 1 if at.turn.centre[1] > 0 else -1
    c, a = at.turn.centre, at.turn.axis
    y = np.array([0.0, -side, 0.0])  # towards the spine's face
    u = _unit(y - (y @ a) * a)
    plane = _frame(c, u, a)
    reach = (side * T2 - c[1]) / u[1]
    b, g, t = P.WRIST_FORK_BOSS, at.half_gap, P.CHEEK_WALL
    part = None
    for sg in (1, -1):
        cheek = _lbox(plane, (-b, reach + b), (-b, b), tuple(sorted((sg * g, sg * (g + t)))))
        cheek = cheek.union(_lcyl(plane, b, tuple(sorted((sg * g, sg * (g + t))))))
        part = cheek if part is None else part.union(cheek)
    part = part.intersect(_half(side))
    bolts = cross_bolts()
    foot_x = c[0] + u[0] * reach
    z_bolt = min(z for _, z in bolts)
    ya, yb = sorted((side * T2, side * (T2 + P.WRIST_FORK_PAD_T)))
    upper = _box(foot_x - g - t, foot_x + g + t, ya, yb, z_bolt - 3.5, c[2] + b)
    bolt_bar = _box(min(x for x, _ in bolts) - 3.5, max(x for x, _ in bolts) + 3.5, ya, yb, z_bolt - 3.5, z_bolt + 3.5)
    part = part.union(upper).union(bolt_bar)
    part = part.cut(_lcyl(plane, P.BEARING_AXLE_D / 2, (-g - t - 1.0, g + t + 1.0)))
    part = part.cut(cross_slot())
    for x, z in bolts:
        part = part.cut(cq.Workplane("XZ", origin=(x, 0, z)).circle(P.M3_CLEAR / 2).extrude(T2 + P.WRIST_FORK_PAD_T + 1.0, both=True))
    return part


def yaw_sheave(sx: int) -> SheaveAt:
    return next(s for s in sheaves() if s.name == ("Y+" if sx > 0 else "Y-"))


def yaw_bracket_screws(sx: int) -> list[np.ndarray]:
    """Where the two M3 screws of a yaw bracket meet the spine's palmar face, straddling the dowel."""
    at = yaw_sheave(sx)
    c, a = at.turn.centre, at.turn.axis
    up = _yaw_up(at)
    out = []
    for d in P.WRIST_YAW_SCREW_OFFSETS:
        p = c + d * up
        out.append(p + a * ((-T2 - p[1]) / a[1]))
    return out


def _yaw_up(at: SheaveAt) -> np.ndarray:
    """In a yaw sheave's plane, the way to the wall that carries its outer cheek: towards the wrist, where no rope runs."""
    z = np.array([0.0, 0.0, 1.0])
    return _unit(z - (z @ at.turn.axis) * at.turn.axis)


def yaw_bracket(sx: int) -> cq.Workplane:
    """Yaw bracket on side sx: a pedestal from the spine's palmar face to the sheave's inner cheek, a wall above
    the sheave's rim, and the outer cheek hung from that wall with an inward spacer boss that caps outward axial
    play on the single-bearing sheave. Two M3 inserts in the pedestal's foot."""
    at = yaw_sheave(sx)
    c, a = at.turn.centre, at.turn.axis  # a points towards the spine (+Y)
    up = _yaw_up(at)
    plane = _frame(c, up, a)
    b, g, t = P.WRIST_FORK_BOSS, at.half_gap, P.CHEEK_WALL
    top = SHEAVE_RIM_R + P.WRIST_FORK_RIM_GAP + P.WRIST_FORK_WEB
    reach = (-T2 - c[1]) / a[1]
    pw = P.WRIST_YAW_PEDESTAL
    pedestal = _lbox(plane, (-P.WRIST_YAW_FOOT, top), (-pw, pw), (g, reach + pw)).intersect(_half(-1))
    outer = _lbox(plane, (-b, top), (-b, b), (-g - t, -g)).union(_lcyl(plane, b, (-g - t, -g)))
    spacer_end = -(sheave_width(at.bearings) / 2 + P.WRIST_SHEAVE_OUT_PLAY)
    spacer = _lcyl(plane, b, (-g, spacer_end))
    wall = _lbox(plane, (top - P.WRIST_FORK_WEB, top), (-b, b), (-g - t, g + 0.1))
    part = pedestal.union(outer).union(spacer).union(wall)
    # Blind dowel bore stops at g + t (+5.05 mm) so a bottomed 10.1 mm dowel stays flush with the outer cheek.
    part = part.cut(_lcyl(plane, P.BEARING_AXLE_D / 2, (-g - t - 1.0, g + t)))
    for p in yaw_bracket_screws(sx):
        hole = cq.Workplane("XZ", origin=(float(p[0]), -T2 + 0.01, float(p[2]))).circle(P.M3_INSERT_D / 2).extrude(P.M3_INSERT_DEPTH)
        part = part.cut(hole)
    return part


def yaw_notch(sx: int) -> cq.Workplane:
    """What a yaw rope's lean cuts from the spine's wrist corner: a round slot along the rope, from the spine's end
    to where it has left the plate. Its liner's tail lies in the slot's first 15 mm, so the slot is the liner's
    hole and CLEARANCE wide."""
    r = ropes()["Y+" if sx > 0 else "Y-"]
    a, b = r.runs()[0]
    d = _unit(b - a)
    radius = P.WRIST_PTFE_BORE / 2 + P.CLEARANCE
    p0 = a + d * ((F.Z_TOP + 1.0 - a[2]) / d[2])
    far = (-T2 - radius - 0.5 - a[1]) / d[1]  # where its slot is wholly off the palmar face
    plane = _frame(p0, _unit(np.cross(d, [0.0, 1.0, 0.0])), d)
    return _lcyl(plane, radius, (0.0, float(np.linalg.norm(a + d * far - p0))))


def spine_cuts() -> cq.Workplane:
    """What the wrist bay takes out of the spine: the yaw servo's cutout and its four bolt holes, the crossing
    rope's slot, the forks' two bolt holes, the yaw brackets' four screw holes and the two yaw ropes' notches."""
    ys, c = yaw_servo(), P.CLEARANCE
    hw = S.width / 2 + c
    cut = _box(ys.x - hw, ys.x + hw, -T2 - 1.0, T2 + 1.0, ys.body_z[0] - c, ys.body_z[1] + c)
    pts = ys.holes + cross_bolts() + [(float(p[0]), float(p[2])) for sx in (1, -1) for p in yaw_bracket_screws(sx)]
    cut = cut.union(cq.Workplane("XZ").pushPoints(pts).circle(P.M3_CLEAR / 2).extrude(T2 + 1.0, both=True))
    cut = cut.union(cross_slot())
    for sx in (1, -1):
        cut = cut.union(yaw_notch(sx))
    return cut


SHEAVE_PLACE = {"P-1": "cross_palmar", "P-2": "cross_dorsal", "Y+": "yaw_radial", "Y-": "yaw_ulnar"}  # a sheave's name by where it stands


def sheave_part(bearings: int) -> str:
    """The printed sheave with that many bearings: its part name."""
    return {1: "wrist_sheave_single", 2: "wrist_sheave_double"}[bearings]


def printed() -> dict[str, cq.Workplane]:
    """The bay's printed parts: the two forks and the two yaw brackets in the hand frame, and the two kinds of
    sheave in their own."""
    out = {"wrist_fork_palmar": cross_fork(0), "wrist_fork_dorsal": cross_fork(1), "wrist_yaw_bracket_radial": yaw_bracket(1), "wrist_yaw_bracket_ulnar": yaw_bracket(-1)}
    for n in sorted({at.bearings for at in sheaves()}):
        out[sheave_part(n)] = sheave(n)
    return out


def sheave_frame(at: SheaveAt) -> np.ndarray:
    """Sheave frame to hand frame, as a 4 x 4 matrix: what place_sheave() does."""
    z, x = at.turn.axis, at.turn.inward
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, np.cross(z, x), z, at.turn.centre
    return m


def parts() -> dict[str, cq.Workplane]:
    """The bay's printed parts in the hand frame, sheaves included, each where it runs."""
    out = {k: v for k, v in printed().items() if not k.startswith("wrist_sheave")}
    for at in sheaves():
        out[f"wrist_sheave_{SHEAVE_PLACE[at.name]}"] = place_sheave(sheave(at.bearings), at)
    return out


def place_yaw_spool(wp: cq.Workplane) -> cq.Workplane:
    """Spool frame to hand frame for the yaw spool: its horn face on the yaw servo's shaft, local +Z palmar."""
    return wp.rotate((0, 0, 0), (1, 0, 0), 90.0).translate(tuple(float(v) for v in yaw_spool()[0]))
