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

from bom import total as BOM
from cad import forearm as F
from cad import kinematics as K
from cad import parameters as P
from cad import wrist as W
from cad.fingers import FINGER_JOINTS, section
from tools import loads as L

ROOT = Path(__file__).resolve().parents[2]
# The guide is generated from these paths. Its cover names the last commit that touched one.
SOURCES = ("cad", "stl", "bom", "docs/assembly.md", "docs/wiring.md", "docs/calibration.md", "docs/safety.md",
           "docs/decisions.md", "docs/spec.md", "firmware", "app", "tools/loads.py", "README.md")  # fmt: skip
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
        """Solid PETG: the upper bound the load model also uses."""
        return self.volume_mm3 * P.PETG_DENSITY / 1000.0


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


def stall_kgcm(servo: str) -> float:
    return L.interp(L.STALL_KGCM[servo], P.SERVO_BUS_V)


@lru_cache(maxsize=None)
def tight_spots() -> dict[str, float]:
    """The three smallest clearances at the wrist (decisions L4), measured on the committed
    STLs over the corner poses of J16 and J17, plus the liner-hole wall from the parameters."""
    from tools.guide.render import stl

    j16, j17 = P.JOINT_BY_NAME["wrist_pitch"], P.JOINT_BY_NAME["wrist_yaw"]
    files = {i.name: i.stl for i in K.INSTANCES}
    ring_mount = base_mount = math.inf
    for pitch, yaw in itertools.product((j16.lo, 0.0, j16.hi), (j17.lo, 0.0, j17.hi)):
        T = K.instance_transforms({"wrist_pitch": pitch, "wrist_yaw": yaw})
        mgr = trimesh.collision.CollisionManager()
        mgr.add_object("m", stl(files["wrist_hand_mount"]), T["wrist_hand_mount"])
        ring_mount = min(ring_mount, mgr.min_distance_single(stl(files["wrist_ring"]), T["wrist_ring"]))
        base_mount = min(base_mount, mgr.min_distance_single(stl(files["wrist_base"]), T["wrist_base"]))
    wall = P.WRIST_TENDON_R - P.WRIST_PTFE_BORE / 2 - P.WRIST_BASE_BORE / 2
    return {"ring_mount": ring_mount, "base_mount": base_mount, "liner_wall": wall}


# --- Screws ------------------------------------------------------------------------
# ISO 4762 socket-head cap screws: preferred lengths, and (head diameter, head height) by thread.
ISO_LENGTHS = (4, 5, 6, 8, 10, 12, 16, 20, 25, 30)
ISO_HEAD = {2.0: (3.8, 2.0), 3.0: (5.5, 3.0), 4.0: (7.0, 4.0)}


def into_insert(grip: float, hole_depth: float) -> int:
    """Longest preferred length that does not bottom in the insert's hole."""
    return max(n for n in ISO_LENGTHS if n <= grip + hole_depth)


def through_nut(stack: float) -> int:
    """Shortest preferred length that fills the nut."""
    return min(n for n in ISO_LENGTHS if n >= stack - 0.05)


@dataclass(frozen=True)
class Screw:
    key: str
    thread: float
    length: int
    count: int
    where: str
    derived: str  # how the length follows from the CAD


def screws() -> list[Screw]:
    ht = P.PALM_THICKNESS / 2
    d3, d2 = P.M3_INSERT_DEPTH, P.M2_INSERT_DEPTH
    ear = 2 * P.SHELL_EAR_T + P.SPINE_THICKNESS
    tab = P.MG996R.tab_thickness + P.SPINE_THICKNESS + P.M3_NUT_T
    hub = P.ROLL_HUB_T - P.M3_HEAD_H
    n_ear = 2 * len(P.SHELL_EAR_Z)
    n_tab = 4 * len(P.WRIST_SERVO_JOINTS)
    return [
        Screw("cover", 2.0, into_insert(P.PALM_COVER_T, d2), len(P.PALM_COVER_SCREWS), "palm cover",
              f"{fmt(P.PALM_COVER_T)} mm cover + {fmt(d2)} mm insert hole"),
        Screw("mount", 3.0, into_insert(P.WRIST_MOUNT_T, d3), len(P.WRIST_BOLTS), "hand mount to palm",
              f"{fmt(P.WRIST_MOUNT_T)} mm plate + {fmt(d3)} mm insert hole"),
        Screw("thumb", 3.0, into_insert(P.THENAR_Y1 + ht, d3), len(P.THUMB_MOUNT_Z), "thumb base to palm",
              f"{fmt(P.THENAR_Y1 + ht)} mm block + {fmt(d3)} mm insert hole"),
        Screw("wrist_servo", 3.0, through_nut(tab), n_tab, "wrist servos to spine",
              f"{fmt(P.MG996R.tab_thickness)} mm tab + {fmt(P.SPINE_THICKNESS)} mm spine + {fmt(P.M3_NUT_T)} mm nut"),
        Screw("ear", 3.0, through_nut(ear), n_ear, "shell ears",
              f"two {fmt(P.SHELL_EAR_T)} mm ears + {fmt(P.SPINE_THICKNESS)} mm spine, nut in its trap"),
        Screw("base", 3.0, into_insert(P.WRIST_BASE_T, d3), P.WRIST_BASE_BOLT_N, "wrist base to shells",
              f"{fmt(P.WRIST_BASE_T)} mm flange + {fmt(d3)} mm insert hole"),
        Screw("roll_servo", 3.0, into_insert(P.MG996R.tab_thickness, d3), 2, "roll servo to posts",
              f"{fmt(P.MG996R.tab_thickness)} mm tab + {fmt(d3)} mm insert hole"),
        Screw("hub", 3.0, into_insert(hub, d3), len(F.end_boss_xy()), "roll hub to shells",
              f"{fmt(hub)} mm under the counterbore + {fmt(d3)} mm insert hole"),
    ]  # fmt: skip


SCREWS = {s.key: s for s in screws()}


def screw_name(key: str) -> str:
    s = SCREWS[key]
    return f"M{fmt(s.thread)} x {s.length}"


# --- Hardware totals the CAD needs -------------------------------------------------
def hardware_totals() -> dict[str, int]:
    """How many of each bought item the CAD and the joint map call for. Each step's callout
    draws from these, and tests/test_guide.py checks the steps add up to them."""
    chains = len(L.CHAINS)
    bearing_joints = sum(1 for j in FINGER_JOINTS if j.pocket_d)
    pin_joints = len(FINGER_JOINTS) - bearing_joints
    fingers = len(P.FINGER_NAMES)
    n_m3 = len(P.WRIST_BOLTS) + len(P.THUMB_MOUNT_Z) + 2 * len(F.end_boss_xy()) + 2
    out = {
        "mg90s": N_SERVO["MG90S"],
        "mg996r": N_SERVO["MG996R"],
        "bearing": 2 * bearing_joints * chains + 4 + 4,
        "dowel3": bearing_joints * chains + 2 * fingers + 2 + 4,
        "dowel2": pin_joints * chains,
        "crimp1": 2 * N_FINGER_TENDONS,
        "crimp2": 2 * N_WRIST_TENDONS,
        "spring": fingers,
        "insert_m3": n_m3,
        "insert_m2": len(P.PALM_COVER_SCREWS),
        "nut_m3": 2 * len(P.SHELL_EAR_Z) + 4 * len(P.WRIST_SERVO_JOINTS),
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
    "crimp1": r"#1 crimp", "crimp2": r"#2 crimp", "spring": r"spring assortment", "insert_m3": r"insert M3 ",
    "insert_m2": r"insert M2 ", "nut_m3": r"screw kit", "pico": r"^Raspberry Pi Pico", "pca9685": r"PCA9685", "psu": r"LRS-",
    "fuse": r"fuse holder", "xt60": r"XT60", "ribbon": r"Ribbon cable",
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
