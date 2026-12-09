"""hand1 screws: every length is computed from the parts it joins (decisions M18).

A screw into a heat-set insert is the longest preferred length that stops SCREW_BOTTOM_CLEAR
short of the bottom of the insert's hole. A screw through a nut is the shortest preferred
length that fills the nut. Each must engage SCREW_MIN_ENGAGE_D thread diameters. The docs,
the BOM's screw line and the build guide's 1:1 page all read this table.
"""

from __future__ import annotations

from dataclasses import dataclass

from cad import forearm as F
from cad import parameters as P
from cad import wrist_bay

# ISO 4762 socket-head cap screws: preferred lengths, and (head diameter, head height) by thread.
ISO_LENGTHS = (4, 5, 6, 8, 10, 12, 16, 20, 25, 30)
ISO_HEAD = {2.0: (3.8, 2.0), 3.0: (5.5, 3.0), 4.0: (7.0, 4.0)}
INSERT = {2.0: (P.M2_INSERT_DEPTH, P.M2_INSERT_LEN), 3.0: (P.M3_INSERT_DEPTH, P.M3_INSERT_LEN)}  # hole depth, insert length
NUT_T = {3.0: P.M3_NUT_T, 4.0: P.M4_NUT_T}


@dataclass(frozen=True)
class Screw:
    key: str
    thread: float
    length: int
    count: int
    where: str
    derived: str  # how the length follows from the CAD
    grip: float  # material under the head, before the thread it holds in
    engagement: float  # thread in the insert or the nut
    into: str  # "insert" or "nut"

    @property
    def name(self) -> str:
        return f"M{self.thread:g} x {self.length}"


def _fmt(x: float) -> str:
    return f"{x:g}"


def into_insert(key: str, thread: float, grip: float, count: int, where: str, what: str) -> Screw:
    depth, insert = INSERT[thread]
    length = max(n for n in ISO_LENGTHS if n <= grip + depth - P.SCREW_BOTTOM_CLEAR)
    engagement = min(length - grip, insert)
    if engagement < P.SCREW_MIN_ENGAGE_D * thread:
        raise ValueError(f"{key}: an M{thread:g} x {length} engages only {engagement:.1f} mm of its insert")
    derived = f"{_fmt(grip)} mm {what} + {_fmt(depth)} mm insert hole, less {_fmt(P.SCREW_BOTTOM_CLEAR)} mm"
    return Screw(key, thread, length, count, where, derived, grip, engagement, "insert")


def through_nut(key: str, thread: float, grip: float, count: int, where: str, what: str, sunk: bool = False) -> Screw:
    """`grip` is what the screw passes before the nut. A nut sunk in a trap is inside the stack `what` names."""
    nut = NUT_T[thread]
    length = min(n for n in ISO_LENGTHS if n >= grip + nut - 0.05)
    return Screw(key, thread, length, count, where, what if sunk else f"{what} + {_fmt(nut)} mm nut", grip, nut, "nut")


def screws() -> list[Screw]:
    ht = P.PALM_THICKNESS / 2
    tab = P.MG996R.tab_thickness
    ear = 2 * P.SHELL_EAR_T + P.SPINE_THICKNESS
    wall = P.FOREARM_WALL + P.HUB_POST_FIT
    floor = P.ROLL_BASE_FLOOR + P.BENCH_BOARD_T
    return [
        into_insert("cover", 2.0, P.PALM_COVER_T, len(P.PALM_COVER_SCREWS), "palm cover", "cover"),
        into_insert("mount", 3.0, P.WRIST_MOUNT_T, len(P.WRIST_BOLTS), "hand mount to palm", "plate"),
        into_insert("thumb", 3.0, P.THENAR_Y1 + ht - P.THUMB_MOUNT_CBORE_DEPTH, len(P.THUMB_MOUNT_Z), "thumb base to palm", "block"),
        through_nut("wrist_servo", 3.0, tab + P.SPINE_THICKNESS, 4 * len(P.WRIST_SERVO_JOINTS), "wrist servos to spine",
                    f"{_fmt(tab)} mm tab + {_fmt(P.SPINE_THICKNESS)} mm spine"),
        through_nut("fork", 3.0, 2 * P.WRIST_FORK_PAD_T + P.SPINE_THICKNESS, len(wrist_bay.cross_bolts()), "crossover forks to spine",
                    f"two {_fmt(P.WRIST_FORK_PAD_T)} mm feet + {_fmt(P.SPINE_THICKNESS)} mm spine"),
        into_insert("yaw_bracket", 3.0, P.SPINE_THICKNESS, sum(len(wrist_bay.yaw_bracket_screws(sx)) for sx in (1, -1)), "yaw brackets to spine", "spine"),
        through_nut("ear", 3.0, ear - P.M3_NUT_T, 2 * len(P.SHELL_EAR_Z), "shell ears",
                    f"two {_fmt(P.SHELL_EAR_T)} mm ears + {_fmt(P.SPINE_THICKNESS)} mm spine, nut sunk in its trap", sunk=True),
        into_insert("base", 3.0, P.WRIST_BASE_T, P.WRIST_BASE_BOLT_N, "wrist base to shells", "flange"),
        into_insert("roll_servo", 3.0, tab, len(F.roll_servo_holes()), "roll servo to posts", "tab"),
        into_insert("hub", 3.0, wall, len(F.boss_angles()), "shells to the hub's posts", "wall"),
        through_nut("bench", 4.0, floor, len(P.BASE_MOUNT_ANGLES), "roll base to the bench board",
                    f"{_fmt(P.ROLL_BASE_FLOOR)} mm floor + {_fmt(P.BENCH_BOARD_T)} mm board"),
    ]  # fmt: skip


SCREWS = {s.key: s for s in screws()}
INSERT_TORQUE_NM = P.INSERT_TORQUE_OUT_NM * P.INSERT_TORQUE_FRACTION  # M3 screw into an insert in PETG


def lengths_needed() -> dict[str, int]:
    """Screw name -> how many the build uses, over every place it is used."""
    out: dict[str, int] = {}
    for s in SCREWS.values():
        out[s.name] = out.get(s.name, 0) + s.count
    return out
