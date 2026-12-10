"""What the build guide reads from the repo: the BOM, the STL manifest, the docs' tables and
the numbers that the CAD and the load model give. Nothing here is a typed-in result."""

from __future__ import annotations

import csv
import html
import itertools
import math
import re
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import trimesh
import numpy as np

from bom import total as BOM
from cad import forearm as F
from cad import kinematics as K
from cad import parameters as P
from cad import wrist as W
from cad import wrist_bay
from cad.fingers import FINGER_JOINTS, section
from tools import loads as L
from tools import turns as T

ROOT = Path(__file__).resolve().parents[2]
# The guide is generated from these paths. Its cover names the last commit that touched one.
SOURCES = ("cad", "stl", "bom", "docs/assembly.md", "docs/wiring.md", "docs/calibration.md", "docs/safety.md",
           "docs/decisions.md", "docs/spec.md", "firmware", "app", "tools/loads.py", "tools/turns.py", "tools/guide", "README.md")  # fmt: skip
G = L.G


# --- Repo version ------------------------------------------------------------------
@lru_cache(maxsize=None)
def source_revision() -> tuple[str, str]:
    """(short SHA, date) of the last commit that changed a source of the guide."""
    out = subprocess.run(
        ["git", "log", "-1", "--format=%h %cs", "--", *SOURCES], cwd=ROOT, capture_output=True, text=True, check=True, timeout=60
    ).stdout.split()
    return out[0], out[1]


# --- Docs --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def doc(name: str) -> str:
    return (ROOT / name).read_text() if name == "README.md" else (ROOT / "docs" / name).read_text()


def doc_num(name: str, pattern: str) -> str:
    """The first group of `pattern` in a doc. A missing pattern stops the build, so the guide
    cannot keep quoting a number the doc no longer has."""
    m = re.search(pattern, doc(name))
    if not m:
        raise ValueError(f"docs/{name} no longer matches {pattern!r}")
    return m.group(1)


def section_text(name: str, heading: str) -> str:
    """Text from a heading line up to the next heading of the same or a higher level."""
    text = doc(name)
    start = text.index(heading)
    level = len(heading) - len(heading.lstrip("#"))
    m = re.search(rf"^#{{1,{level}}} ", text[start + len(heading) :], re.M)
    return text[start : start + len(heading) + m.start()] if m else text[start:]


def md_table(name: str, heading: str, nth: int = 0) -> list[list[str]]:
    """Rows (header first) of the nth markdown table under a heading."""
    tables, rows = [], []
    for line in section_text(name, heading).splitlines() + [""]:
        if line.startswith("|"):
            cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip()[1:-1])]
            if not all(set(c) <= set("-: ") for c in cells):
                rows.append(cells)
        elif rows:
            tables.append(rows)
            rows = []
    return tables[nth]


def md_list(name: str, heading: str) -> list[str]:
    """Items of the numbered or bulleted list under a heading."""
    return [m.group(1) for m in re.finditer(r"^(?:\d+\.|-) (.+)$", section_text(name, heading), re.M)]


def md(text: str) -> str:
    """Inline markdown to HTML: code, bold, and escaped pipes."""
    out = html.escape(text.replace("\\|", "|"), quote=False)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", out)


# --- BOM ---------------------------------------------------------------------------
BOM_LINES = BOM.load()
PCS = re.compile(r"\((\d+) pcs\)")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def bom_one(pattern: str) -> BOM.Line:
    lines = [ln for ln in BOM_LINES if re.search(pattern, ln.part, re.I)]
    if len(lines) != 1:
        raise ValueError(f"expected one BOM line matching {pattern!r}, got {len(lines)}")
    return lines[0]


def pieces(line: BOM.Line) -> int:
    m = PCS.search(line.part)
    return line.qty * (int(m.group(1)) if m else 1)


def is_estimate(line: BOM.Line) -> bool:
    """The Note column marks an estimate by starting with the word, or by saying to treat a price as one."""
    return line.note.startswith("Estimate") or "as an estimate" in line.note


def price_date(line: BOM.Line) -> str:
    """The date the BOM gives for the line's price: 'Price live <date>' or 'Price read ... <date>'.
    An estimate has no page read behind it, so it has no date."""
    m = re.search(r"Price (?:live|read)[^.;]*?(\d{4}-\d{2}-\d{2})", line.note)
    return m.group(1) if m else ""


def bom_number(pattern: str, line_pattern: str) -> float:
    m = re.search(pattern, bom_one(line_pattern).part)
    if not m:
        raise ValueError(f"{pattern!r} not in the BOM line {line_pattern!r}")
    return float(m.group(1))


# --- STL manifest ------------------------------------------------------------------
@dataclass(frozen=True)
class Printed:
    group: str
    part: str
    file: str
    qty: int
    material: str
    bbox: tuple[float, float, float]
    volume_mm3: float

    @property
    def grams(self) -> float:
        """Solid filament mass: PETG or TPU density times STL volume."""
        density = P.PETG_DENSITY if self.material == "PETG" else P.TPU_DENSITY
        return self.volume_mm3 * density / 1000.0


def manifest() -> list[Printed]:
    with open(ROOT / "stl" / "manifest.csv", newline="") as fh:
        return [
            Printed(r["group"], r["part"], r["file"], int(r["qty"]), r["material"],
                    (float(r["bbox_x"]), float(r["bbox_y"]), float(r["bbox_z"])), float(r["volume_mm3"]))  # fmt: skip
            for r in csv.DictReader(fh)
        ]


PRINTED = {p.part: p for p in manifest()}


# --- Numbers from the CAD and the load model ---------------------------------------
def fmt(x: float, digits: int = 1) -> str:
    """A number without a trailing '.0'."""
    s = f"{x:.{digits}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


TENDONS = {t.joint: t for t in L.tendon_loads()}
PULL_TEST_N = P.TENDON_MIN_SAFETY_FACTOR * TENDONS["wrist_yaw"].tension_n
PULL_TEST_KG = PULL_TEST_N / G
FINGER_STALL_N = max(t.tension_n for j, t in TENDONS.items() if j not in L.WRIST_JOINTS)
FINGER_STALL_KG = FINGER_STALL_N / G
FINGER_PULL_TEST_N = P.TENDON_MIN_SAFETY_FACTOR * FINGER_STALL_N
FINGER_PULL_TEST_KG = FINGER_PULL_TEST_N / G
N_SERVO = {m: sum(1 for j in P.JOINTS if j.servo == m) for m in ("MG90S", "MG996R")}
N_FINGER_TENDONS = 2 * sum(1 for j in P.JOINTS if j.name in TENDONS and j.name not in L.WRIST_JOINTS)
N_WRIST_TENDONS = 2 * len(L.WRIST_JOINTS)
SERVO_CENTRE_US = (P.SERVO_PULSE_MIN_US + P.SERVO_PULSE_MAX_US) // 2
STUB_FROM_CENTRE = P.NEUTRAL_AXIS_GAP / 2 + P.ABD_STUB_WALL  # where a knuckle block's blind stub bore ends
BEARING_SEAT = P.PIVOT_BEARING_W - P.BEARING_FLANGE_W  # pocket depth; the flange stays outside
CHEEK_OUT = W.CHEEK_OUT


def joint_width(chain: str, i: int) -> float:
    """Width across the cheeks at joint i of a finger or the thumb: the dowel's cut length."""
    return section(chain, sum(P.FINGER_LENGTHS[chain][:i]))[0]


def dowel_len(chain: str, i: int) -> float:
    """The dowel at joint i: cut to the joint's width, or the whole stock pin, centred, where the joint is wider than the
    pin (the thumb's CMC, 19 mm across an 18 mm pin: review 2026-12-01, H1M-9)."""
    d = 3 if i < 2 else 2
    return min(joint_width(chain, i), bom_number(rf"{d} x (\d+) mm", f"dowel pin {d} x"))


def horn_plastic() -> dict[str, float]:
    """Plastic between the horn and the head of the centre screw on each horn-driven part, mm (review 2026-12-01, H1M-6)."""
    from cad import forearm as F

    mg996r = P.MG996R_HORN_T + P.HORN_CLEAR
    return {
        "an MG90S spool": round(P.SERVO_SPOOL_M2_FLOOR_Z - (P.MG90S_HORN_HUB_H + P.HORN_CLEAR), 2),
        "the pitch spool": round(F.wrist_spool_height("wrist_pitch") - P.M3_HEAD_H - mg996r, 2),
        "the yaw spool": round(F.wrist_spool_height("wrist_yaw") - P.M3_HEAD_H - mg996r, 2),
        "the roll hub": round(P.ROLL_HUB_T - mg996r, 2),
    }


@lru_cache(maxsize=None)
def mg90s_turn_bounds() -> dict[str, float]:
    """Per-groove MG90S post-wind turn bounds at the documented clock (one full extra turn) and
    the single-layer pass window intersection across all 15 MG90S joints (OPUS-R8-1)."""
    tf = K.instance_transforms()
    by_j: dict[str, list] = {}
    for seat in F.row_seats():
        if seat.joint != "spare":
            by_j.setdefault(seat.joint, []).append(seat)
    mids_lo, mids_hi = [], []
    pure_lo, pure_hi = math.inf, -math.inf
    trim_lo, trim_hi = math.inf, -math.inf
    win_lo, win_hi = -180.0, 180.0
    for j, (_, side, col, _) in zip(K.MG90S_JOINTS, F.slots()):
        mg_ancs = F.servo_spool_anchors(F.servo_spool_parity(side, col))
        M = tf[f"spool_{j.code}"]
        R, t = M[:3, :3], M[:3, 3]
        half = j.ratio * (j.hi - j.lo) / 2
        if j.cross_from:
            jp = P.JOINT_BY_NAME[j.cross_from]
            half += abs(j.cross) * (jp.hi - jp.lo) / 2
        max_dev = min(half + P.CAL_TRIM_LIMIT_DEG, P.SERVO_RANGE_DEG / 2)
        joint_mids = []
        for seat in by_j[j.name]:
            p_tan = R.T @ (np.array(seat.at(seat.tangent)) - t)
            v = R.T @ np.array(seat.d3)
            tan_deg = math.degrees(math.atan2(p_tan[1], p_tan[0])) % 360.0
            wdir = 1 if (p_tan[0] * v[1] - p_tan[1] * v[0]) > 0 else -1
            a = mg_ancs[0 if seat.kind == "inner" else 1]["entry"]
            anc_deg = math.degrees(math.atan2(a[1], a[0])) % 360.0
            w0 = (wdir * (anc_deg - tan_deg)) % 360.0
            joint_mids.append((w0 + 360.0) / 360.0)
            pure_lo = min(pure_lo, (w0 + 360.0 - half) / 360.0)
            pure_hi = max(pure_hi, (w0 + 360.0 + half) / 360.0)
            trim_lo = min(trim_lo, (w0 + 360.0 - max_dev) / 360.0)
            trim_hi = max(trim_hi, (w0 + 360.0 + max_dev) / 360.0)
        joint_mids.sort()
        mids_lo.append(joint_mids[0])
        mids_hi.append(joint_mids[1])
        for sign, step in ((-1, -0.5), (1, 0.5)):
            d = 0.0
            while abs(d) < 180.0:
                nxt = d + step
                ok = True
                for seat in by_j[j.name]:
                    p_tan = R.T @ (np.array(seat.at(seat.tangent)) - t)
                    v = R.T @ np.array(seat.d3)
                    tan_deg = math.degrees(math.atan2(p_tan[1], p_tan[0])) % 360.0
                    wdir = 1 if (p_tan[0] * v[1] - p_tan[1] * v[0]) > 0 else -1
                    a = mg_ancs[0 if seat.kind == "inner" else 1]["entry"]
                    anc_deg = math.degrees(math.atan2(a[1], a[0])) % 360.0
                    w0 = (wdir * ((anc_deg + nxt) - tan_deg)) % 360.0
                    if not (w0 + 360.0 - max_dev >= 330.0 and w0 + 360.0 + max_dev <= 720.0):
                        ok = False
                        break
                if not ok:
                    break
                d = nxt
            if sign < 0:
                win_lo = max(win_lo, d)
            else:
                win_hi = min(win_hi, d)
    return {
        "mid_lo": sum(mids_lo) / len(mids_lo),
        "mid_hi": sum(mids_hi) / len(mids_hi),
        "pure_lo": pure_lo,
        "pure_hi": pure_hi,
        "trim_lo": trim_lo,
        "trim_hi": trim_hi,
        "win_lo": win_lo,
        "win_hi": win_hi,
    }


@lru_cache(maxsize=None)
def j13_pinion_turn_bounds() -> dict[str, float]:
    """J13 thumb_pinion clocking & turn bounds at mid-range (teeth +1..+2 and across ±half-tooth step),
    drum bore-mouth / blank-arc angles, and 24T rotor gear overhang (OPUS-R10-2, CARBON-R10-1)."""
    from cad import thumb as TH

    j13 = P.JOINT_BY_NAME["thumb_cmc_rot"]
    mid_j13 = (j13.lo + j13.hi) / 2.0
    base_rot = TH.PINION_PHASE_DEG + P.THUMB_GEAR_RATIO * mid_j13
    tooth_step = 360.0 / P.THUMB_PINION_TEETH
    half_tooth = tooth_step / 2.0
    mids_all: list[float] = []
    t_lo, t_hi = math.inf, -math.inf
    half_lo, half_hi = math.inf, -math.inf
    for tooth in (1, 2):
        tot = base_rot + tooth * tooth_step
        mids, _, (tl, th) = TH.pinion_turn_bounds(tot)
        mids_all.extend(mids)
        t_lo, t_hi = min(t_lo, tl), max(t_hi, th)
        for dt in (-half_tooth, 0.0, half_tooth):
            _, _, (hl, hh) = TH.pinion_turn_bounds(tot + dt)
            half_lo, half_hi = min(half_lo, hl), max(half_hi, hh)
    ancs = TH.thumb_pinion_anchors()
    mouth_arc = round(2.0 * math.degrees(math.atan2(abs(ancs[0]["entry"][1]), abs(ancs[0]["entry"][0]))))
    overhang = P.SPOOL_FLANGE_D / 2 + TH.tip_radius(P.THUMB_DRIVEN_TEETH) - P.THUMB_GEAR_CENTRES
    return {
        "mid_j13": mid_j13,
        "mid_turns": sum(mids_all) / len(mids_all),
        "t_lo": t_lo,
        "t_hi": t_hi,
        "half_tooth": half_tooth,
        "half_lo": half_lo,
        "half_hi": half_hi,
        "lo_floor": 330.0 / 360.0,
        "hi_ceil": 2.0,
        "overhang": overhang,
        "mouth_arc": mouth_arc,
        "blank_arc": 360 - mouth_arc,
    }


def stall_kgcm(servo: str) -> float:
    return L.interp(L.STALL_KGCM[servo], P.SERVO_BUS_V)


def horn_turns() -> tuple[list[str], list[str]]:
    """(clockwise, counter-clockwise): the joints whose servo has to turn its horn that way as the angle rises, seen
    from the horn. Joint.turn, which tests/test_turns.py holds to what tools/turns.py works out from the CAD."""
    codes = lambda way: [j.code for j in P.JOINTS if j.turn == way]  # noqa: E731
    return codes(-1), codes(1)


def bench_pulses() -> tuple[int, int, int]:
    """The bench sweep's quarter-range pulses on J18's output, microseconds (1000, 1500, 2000 µs: a quarter range
    short of each end). The sweep's code (docs/assembly.md section 1) takes J18's sign from cad/parameters.py,
    so they do not depend on it."""
    from app import sim

    k = next(i for i, j in enumerate(P.JOINTS) if j.name == "forearm_roll")
    up = float(doc_num("assembly.md", r"up = (\d+) \* P\.JOINT_BY_NAME\[\"forearm_roll\"\]\.sign")) * P.JOINTS[k].sign
    return tuple(sim.pulse_us(sim.servo_deg(k, [a] * len(P.JOINTS), 0.0)) for a in (-up, 0.0, up))  # J18 crosses no joint (decisions L5)


def sign_rows() -> list[list[str]]:
    """Per joint: code, servo, the horn turn its angle rises on, its sign. The turn is Joint.turn and the sign
    Joint.sign, the one firmware/config.h is generated with."""
    return [[j.code, j.servo, T.WORDS[j.turn], f"{j.sign:+d}"] for j in P.JOINTS]


def reference_turn() -> str:
    """Which way config.h takes a servo's horn to turn for a longer pulse, in words (SERVO_PULSE_TURN)."""
    ways = P.SERVO_PULSE_TURN
    if len(set(ways.values())) == 1:
        return f"{T.WORDS[next(iter(ways.values()))]} on both models"
    return " and ".join(f"{T.WORDS[w]} on the {m}" for m, w in ways.items())


@lru_cache(maxsize=None)
def tight_spots() -> dict[str, float]:
    """The three smallest moving clearances at the wrist (decisions M13, M21, L4), measured on the
    committed STLs over J16 and J17, plus the thinner of the two pitch liner-hole walls."""
    from tools.guide.render import stl

    j16, j17 = P.JOINT_BY_NAME["wrist_pitch"], P.JOINT_BY_NAME["wrist_yaw"]
    files = {i.name: i.stl for i in K.INSTANCES}
    ring_stl = stl(files["wrist_ring"])
    ring_mount = base_mount = ring_spine = math.inf
    for pitch, yaw in itertools.product((j16.lo, 0.0, j16.hi), (j17.lo, 0.0, j17.hi)):
        T = K.instance_transforms({"wrist_pitch": pitch, "wrist_yaw": yaw})
        mgr = trimesh.collision.CollisionManager()
        mgr.add_object("m", stl(files["wrist_hand_mount"]), T["wrist_hand_mount"])
        ring_mount = min(ring_mount, mgr.min_distance_single(ring_stl, T["wrist_ring"]))
        base_mount = min(base_mount, mgr.min_distance_single(stl(files["wrist_base"]), T["wrist_base"]))
    # Dense 0.5 deg J16 pitch sweep for ring pitch sectors over forearm_spine's throat (OPUS-R14-2)
    T0 = K.instance_transforms()
    spine_mgr = trimesh.collision.CollisionManager()
    spine_mgr.add_object("s", stl(files["forearm_spine"]), T0["forearm_spine"])
    n_steps = int(round((j16.hi - j16.lo) / 0.5))
    for i in range(n_steps + 1):
        pitch = j16.lo + 0.5 * i
        T = K.instance_transforms({"wrist_pitch": pitch})
        ring_spine = min(ring_spine, spine_mgr.min_distance_single(ring_stl, T["wrist_ring"]))
    wall = min(wrist_bay.pitch_hole_wall(rope) for rope in ("P+", "P-"))  # each hole leans along its rope (decisions M22)
    return {"ring_spine": ring_spine, "ring_mount": ring_mount, "base_mount": base_mount, "liner_wall": wall}


# --- Screws (cad/fasteners.py computes every length; decisions M18) ------------------
from cad.fasteners import INSERT_TORQUE_NM, ISO_HEAD, ISO_LENGTHS, SCREWS, Screw, screws  # noqa: E402, F401


def screw_name(key: str) -> str:
    return SCREWS[key].name


# --- Hardware totals the CAD needs -------------------------------------------------
def hardware_totals() -> dict[str, int]:
    """How many of each bought item the CAD and the joint map call for. Each step's callout
    draws from these, and tests/test_guide.py checks the steps add up to them."""
    chains = len(L.CHAINS)
    bearing_joints = sum(1 for j in FINGER_JOINTS if j.pocket_d)
    pin_joints = len(FINGER_JOINTS) - bearing_joints
    fingers = len(P.FINGER_NAMES)
    # palm (wrist face, thenar roof), the shells' wrist end, the hub's posts, the roll base's tab posts, the yaw brackets' feet
    n_m3 = len(P.WRIST_BOLTS) + len(P.THUMB_MOUNT_Z) + len(F.end_boss_xy()) + len(F.boss_angles()) + len(F.roll_servo_holes()) + SCREWS["yaw_bracket"].count
    sheaves = wrist_bay.sheaves()  # the wrist ropes' four idlers: MF63ZZ in each, on a dowel through two cheeks (decisions M22)
    out = {
        "mg90s": N_SERVO["MG90S"],
        "mg996r": N_SERVO["MG996R"],
        "bearing": 2 * bearing_joints * chains + 4 + 4 + sum(s.bearings for s in sheaves),
        "dowel3": bearing_joints * chains + 2 * fingers + 2 + 4 + len(sheaves),
        "dowel2": pin_joints * chains + chains,  # the last joint's pin and the coupler's dowel (decisions M5)
        "crimp1": 2 * N_FINGER_TENDONS,
        "crimp2": 2 * N_WRIST_TENDONS + 2 * fingers,  # and the two rope loops of each backlash spring (M19)
        "washer_wrist": P.WRIST_WASHER_STACK * 2 * N_WRIST_TENDONS,  # two stacked No. 0 316 SS backing washers (McMaster 90107A001) under each wrist #2 crimp (decisions L4)
        "nut_m4": len(P.BASE_MOUNT_ANGLES),
        "spring": fingers,
        "insert_m3": n_m3,
        "insert_m2": len(P.PALM_COVER_SCREWS),
        "nut_m3": 2 * len(P.SHELL_EAR_Z) + 4 * len(P.WRIST_SERVO_JOINTS) + SCREWS["fork"].count,
        "pico": 1,
        "pca9685": len(P.PCA9685_ADDRESSES),
        "psu": 1,
        "fuse": 1,
        "xt60": 1,
        "ribbon": 1,
    }
    for s in SCREWS.values():
        out[f"screw_{s.key}"] = s.count
    return out


# BOM line that supplies each hardware key (a regular expression on the Part column).
BOM_FOR = {
    "mg90s": r"MG90S", "mg996r": r"MG996R", "bearing": r"MF63ZZ", "dowel3": r"dowel pin 3 x", "dowel2": r"dowel pin 2 x",
    "crimp1": r"#1 crimp", "crimp2": r"#2 crimp", "washer_wrist": r"backing washer", "spring": r"extension spring", "insert_m3": r"insert M3 ",
    "insert_m2": r"insert M2 ", "nut_m3": r"screw kit", "pico": r"^Raspberry Pi Pico", "pca9685": r"PCA9685", "psu": r"LRS-",
    "fuse": r"fuse holder", "xt60": r"^XT60 connector", "ribbon": r"Ribbon cable", "nut_m4": r"^M4 x",
}  # fmt: skip


# --- Tendon channels (the same expressions cad/fingers.py and cad/palm.py cut with) ----
def body_end(chain: str, i: int) -> float:
    """z where phalanx i's body ends, in its own frame: its tendon anchors sit here."""
    lengths = P.FINGER_LENGTHS[chain]
    if i == len(lengths) - 1:
        return lengths[i]
    _, t_e = section(chain, sum(lengths[: i + 1]))
    return lengths[i] - math.hypot(FINGER_JOINTS[i + 1].tongue_r + P.CLEARANCE, t_e / 2) - P.CLEARANCE


def channel_start(i: int) -> float:
    """z where phalanx i's tendon channels open at its proximal end."""
    return -(FINGER_JOINTS[i].tongue_r + 1.0)
