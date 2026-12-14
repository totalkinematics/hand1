"""The build guide's steps, in build order. Each step names the printed parts it fits, the
bought hardware it uses, the tools it needs, one or two short sentences and its picture.
Every number in a sentence is read from cad/parameters.py, tools/loads.py, the BOM or the docs."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import trimesh

from cad import coupler
from cad import forearm as F
from cad import kinematics as K
from cad import leads as LD
from cad import parameters as P
from cad import routes as RT
from cad import wrist as W
from cad import wrist_bay as WB
from cad.palm import COMB_ROWS, comb_z, liner_seats
from tools import loads as L
from tools import turns as TN
from tools.guide import data as D
from tools.guide import scene as S
from tools.guide import solids
from tools.guide.data import fmt
from tools.guide.figs import Fig, arrow, label, route, tag
from tools.guide.render import Item, stl, view_matrix

STAGES = (
    "Before you build", "Fingers", "Palm", "Thumb", "Wrist", "Forearm", "Tendons", "Electronics and roll base", "Calibration",
)  # fmt: skip
HALF, FULL = (112.0, 104.0), (186.0, 165.0)  # picture boxes on paper, mm: a half-page step and a full-page step
DRAWN = "index"  # the finger the x4 steps are drawn with


@dataclass
class Check:
    """A 'check before you continue' box. `added` says why the guide adds it, when the docs do not have it."""

    text: str
    added: str = ""


@dataclass
class Step:
    stage: int
    title: str
    text: str
    src: str
    printed: list[str] = field(default_factory=list)  # manifest parts this step fits, over all repeats
    show: list[tuple[str, str, int]] | None = None  # callout rows for them: (part drawn, label, count per repeat)
    hw: list[tuple] = field(default_factory=list)  # (hardware key, count per repeat[, note])
    extra: list[tuple[str, str]] = field(default_factory=list)  # (EXTRAS key, quantity text): uncounted items
    tools: list[str] = field(default_factory=list)
    fig: Fig | None = None
    more: list[Fig] = field(default_factory=list)  # further pictures, laid out under the step
    key: str = ""  # other steps refer to this one as [[key]]
    checks: list[Check] = field(default_factory=list)
    repeat: int = 1
    code: str = ""
    code_note: str = ""  # a line set above the code, saying where it is run
    code_first: bool = False  # the code goes above the table, not under it
    table: str = ""
    full: bool = False
    n: int = 0

    def hw_total(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for key, count, *_ in self.hw:
            out[key] = out.get(key, 0) + count * self.repeat
        return out


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def two_tables(head: str, rows: list[str]) -> str:
    """A long table set as two tables side by side, each under its own header row. `head` is the header row's cells."""
    half = -(-len(rows) // 2)
    side = lambda part: f"<table class='t'><tr>{head}</tr>{''.join(part)}</table>"  # noqa: E731
    return f"<div class='cols2 twocol'>{side(rows[:half])}{side(rows[half:])}</div>"


def _sign_table() -> str:
    """The horn turn each joint's angle rises on and its sign in config.h, from cad/parameters.py (decisions E9)."""
    cw, ccw = D.horn_turns()
    head = ["Joint", "Servo", "Horn turn as the angle rises", "Sign"]
    rows = ["<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in D.sign_rows()]
    note = (f"<p style='margin:1mm 0 1.5mm'>Each joint's horn has to turn one way as its angle rises, seen from the horn: clockwise at "
            f"{len(cw)} joints and counter-clockwise at {len(ccw)}, because the two spools of a row mirror each other. The sign is what the "
            "firmware multiplies by: +1 if a rising angle needs a longer pulse.</p>")
    return note + two_tables("".join(f"<th>{h}</th>" for h in head), rows)


def _rising_table() -> str:
    """What each joint does as its angle rises, with its horn turn and sign, for the direction check (calibration 5)."""
    head = ["Joint", "As its angle rises", "Horn turn", "Sign"]
    rows = []
    for j, (_, _, turn, sign) in zip(P.JOINTS, D.sign_rows()):
        words = TN.rising(j.name)
        rows.append(f"<tr><td>{j.code}</td><td>{words[0].upper() + words[1:]}</td><td style='white-space:nowrap'>{turn}</td><td>{sign}</td></tr>")
    return two_tables("".join(f"<th>{h}</th>" for h in head), rows)


# --- Callout registries ------------------------------------------------------------
def _screw_label(key: str) -> str:
    return f"{D.screw_name(key).replace(' x ', ' × ')} screw"


HW_LABEL = {
    "bearing": "MF63ZZ bearing",
    "dowel3": f"{fmt(P.BEARING_AXLE_D)} mm dowel",
    "dowel2": f"{fmt(P.PIVOT_PIN_DIAMETER)} mm dowel",
    "insert_m3": "M3 heat-set insert",
    "insert_m2": "M2 heat-set insert",
    "nut_m3": "M3 nut",
    "mg90s": "MG90S servo",
    "mg996r": "MG996R servo",
    "crimp1": "#1 crimp tube",
    "crimp2": "#2 crimp tube",
    "washer_wrist": f"No. 0 316 SS washer ({fmt(P.WRIST_WASHER_ID)}×{fmt(P.WRIST_WASHER_OD)}×{fmt(P.WRIST_WASHER_EACH_T)} mm)",
    "spring": "extension spring",
    "pico": "Raspberry Pi Pico",
    "pca9685": "PCA9685 board",
    "psu": f"{P.PSU_MODEL} supply",
    "fuse": f"fuse holder, {fmt(P.SUPPLY_FUSE_A)} A fuse",
    "xt60": "XT60 pair",
    "ribbon": "ribbon cable",
    "nut_m4": "M4 nut",
    **{f"screw_{k}": _screw_label(k) for k in D.SCREWS},
}
# Items a step uses that are not counted against the BOM: (label, where it comes from).
EXTRAS = {
    "tab_screw": (f"M2 self-tapping screw (≤ {fmt(P.MG90S_TAB_SCREW_MAX_L)} mm under head)", "servo bag"),
    "horn": ("single-arm horn", "servo bag"),
    "horn_screw": ("M2 horn screw (longer kit screw per Stage 0)", "BOM screw kit"),
    "round_horn": ("round horn", "servo bag"),
    "round_horn_screw": ("round-horn screw", "servo bag"),
    "m3_horn_screw": ("M3 horn screw (longer kit screw per Stage 0)", "BOM screw kit"),
    "rope05": (f"{fmt(P.TENDON_WIRE_DIAMETER)} mm rope", "BOM"),
    "rope08": (f"{fmt(P.WRIST_TENDON_WIRE_DIAMETER)} mm rope", "BOM"),
    "liner": (f"{fmt(P.PTFE_TUBE_ID)} × {fmt(P.PTFE_TUBE_OD)} mm liner", "BOM"),
    "liner_wrist": (f"{fmt(P.WRIST_PTFE_TUBE_ID)} × {fmt(P.WRIST_PTFE_TUBE_OD)} mm liner", "BOM"),
    "wire16": ("16 AWG wire, red and black", "BOM"),
    "resistor": ("1 kΩ resistor", "BOM"),
    "resistor10k": ("10 kΩ resistor", "BOM"),
    "stripboard": ("stripboard", "BOM"),
    "extension": (f"{fmt(P.LEAD_EXTENSION_LEN)} mm servo extension lead", "BOM"),
    "ties": ("100 mm cable tie", "BOM"),
    "headers": ("3-pin header, cut from a strip", "BOM"),
    "jumpers": ("female-to-female jumper", "BOM"),
    "shrink": ("heat-shrink", "BOM"),
    "tape": ("foam mounting tape", "BOM"),
    "forks": ("insulated #6 fork terminal", "BOM"),
    "switch": ("inline XT60 switch", "BOM"),
    "lever": ("lever connector", "BOM"),
    "mains": ("mains cord with earth", "BOM"),
    "usb": ("USB cable for the Pico", "BOM"),
    "ca": ("CA glue", "BOM"),
    "crimp2_test": ("#2 crimp tube, test piece", "BOM"),
    "washer_wrist_test": ("No. 0 316 SS washer, test", "BOM"),
    "solder": ("solder", "BOM"),
    "labels": ("labels or a marker", "not in the BOM"),
    "paint_pen": ("fine paint pen (for spool witness lines)", "not in the BOM"),
    "hookup": ("hookup wire for the logic lines", "BOM"),
    "board": (f"{fmt(P.BENCH_BOARD_T)} mm bench board", "BOM"),
    "bench_feet": (f"{fmt(P.BENCH_FOOT_H)} mm rubber bumper foot", "BOM"),
}
CONSUMABLES = ("resistor", "resistor10k", "stripboard", "extension", "ties", "headers", "jumpers", "shrink", "tape", "forks", "mains", "usb", "ca", "solder", "labels",
               "paint_pen", "hookup", "board", "bench_feet")  # listed on the tools page with the steps that use them
HEX_THREADS = sorted({s.thread for s in D.SCREWS.values()})  # every screw in the build is a socket-head screw (cad/fasteners.py)
N_METER = len(D.md_table("wiring.md", "## 4. Meter checks before the first power-up")) - 1
# Tools: (name, what the docs use it for). None of them is on the BOM.
TOOLS = {
    "printer": ("3D printer", "PETG; a direct-drive extruder for the TPU pads"),
    "calipers": ("Calipers", "servo bodies, crimp tubes, insert diameters"),
    "scale": ("Scale reading to 1 g", "telling an MG90S from an SG90"),
    "magnifier": ("Magnifier", "counting the rope's strands"),
    "rotary": ("Rotary tool, cut-off disc and file", "cutting dowels to length"),
    "press": ("Small arbor press, or a vice with soft jaws", "seating bearings and dowels"),
    "punch": (f"{fmt(P.BEARING_AXLE_D)} mm punch", "driving dowels and stubs"),
    "drills": (
        f"{fmt(P.BEARING_AXLE_D)} & {fmt(P.PIVOT_PIN_DIAMETER)} mm hand drills; {fmt(P.SERVO_SPOOL_ANCHOR_BORE)} mm DIN 338 wire drill (~30 mm)",
        f"binding dowel bores; {fmt(P.SERVO_SPOOL_ANCHOR_BORE)} mm bores (pin vise, no 1/8\" PCB)",
    ),
    "iron": ("Soldering iron with M2 and M3 insert tips", "heat-set inserts and wiring"),
    "heatgun": ("Heat gun or hot-air station", "shrinking heat-shrink"),
    "hex": (f"Hex keys for {_and([f'M{fmt(t)}' for t in HEX_THREADS])} socket screws", "kit socket screws"),
    "spanner": ("Small spanner or pliers", "holding an M3 or M4 nut that is not in a trap"),
    "drill": ("Drill and a bit that clears an M4 screw", "the bench board's four holes"),
    "driver": ("Small cross-head screwdriver", "servo-bag, PSU/board terminals & +V ADJ."),
    "cutters": ("Wire cutters", "rope, liners, wire and servo horns"),
    "crimper": (f"{P.CRIMPER_TOOL} pliers; 22–10 AWG fork crimper", "#1/#2 crimps; 18, 16 & 12 AWG forks"),
    "knife": ("Craft knife", "cutting the junction board's signal tracks"),
    "weight": (f"{fmt(D.PULL_TEST_KG, 0)}, {fmt(D.FINGER_PULL_TEST_KG, 1)} & {fmt(D.FINGER_STALL_KG, 1)} kg loads", "wrist #2 & finger #1 tests"),
    "strippers": ("Wire strippers", "18, 16 & 12 AWG, logic wires & ribbon"),
    "meter": ("Multimeter", f"the {N_METER} checks before power"),
    "gauge": ("Protractor or printed angle gauge", "setting and measuring joint angles"),
    "computer": ("Computer with uv, arduino-cli and the RP2040 core", "firmware, the app and calibration"),
    "eyes": ("Eye protection", "cutting rope and dowels"),
    "gloves": ("Gloves", "CA glue"),
}

V = view_matrix
V_FINGER = V(38, 16)
V_DORSAL = V(62, 22)
V_PALMAR = V(-52, 14)


def _verts(items: list[Item]) -> np.ndarray:
    return np.vstack([trimesh.transform_points(i.mesh.vertices, i.T) for i in items])


def _lead(items: list[Item], shift) -> tuple | None:
    """Arrow from the moved items' leading face back towards where they seat."""
    shift = np.asarray(shift, dtype=float)
    travel = float(np.linalg.norm(shift))
    if travel < 5.0:
        return None
    d = -shift / travel
    v = _verts(items)
    c = v.mean(axis=0)
    lead = c + d * float(((v - c) @ d).max())
    return arrow(lead + d * 1.0, lead + d * (travel - 0.5))


def build(name: str, old: list[Item], moves: list[tuple[list[Item], tuple]], view, marks=(), fit=HALF, **kw) -> Fig:
    """A step's picture: `old` in place, each group of `moves` shifted off its seat with an arrow back."""
    items, out = list(old), list(marks)
    for group, shift in moves:
        items += group
        a = _lead(group, shift)
        if a:
            out.append(a)
    return Fig(name, items, view, fit, out, **kw)


def each(placed, shift, pre=None, start=None) -> list[tuple[list[Item], tuple]]:
    """One move per piece of hardware, so each gets its own arrow. `start` is where the pieces
    are drawn, when that is further out than the arrow's `shift`."""
    return [(nhw([p], start if start is not None else shift, pre), shift) for p in placed]


def new(names, shift=None, pre=None) -> list[Item]:
    return S.parts(names, "new", shift, pre)


def nhw(placed, shift=None, pre=None) -> list[Item]:
    return S.hw(placed, "new", shift, pre)


def code_blocks(name: str, heading: str) -> list[str]:
    return re.findall(r"```\w*\n(.*?)```", D.section_text(name, heading), re.S)


NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five")


def _turns() -> tuple[str, int]:
    """How many turns the docs cut a finger/thumb rope for on its spool: (the docs' word, the number)."""
    word = D.doc_num("assembly.md", r"wind it (\w+) turns")
    return word, NUMBER_WORDS.index(word)


def _wrist_turns() -> tuple[str, int]:
    """How many turns the docs cut a wrist rope for on its 1.85 mm groove spool: read from the wrist section
    of docs/assembly.md rather than borrowed from the finger spool sentence (audit 2026-12-07, OPUS-R2-2)."""
    word = D.doc_num("assembly.md", r"up to (\w+) turns on the spool \(one full extra turn")
    return word, NUMBER_WORDS.index(word)


def _rope_spare() -> str:
    """What the docs leave spare at each wrist rope's spool, mm."""
    return D.doc_num("assembly.md", r"Leave (\d+) mm spare at each spool")


def _up5(mm: float) -> int:
    """A cut length, rounded up to 5 mm."""
    return int(-(-mm // 5) * 5)


def tendon_cut(joint: str, i: int) -> int:
    """Tendon i of a finger or thumb joint, cut: its run in the CAD from anchor to spool (tools.guide.scene.tendon_length)
    and the docs' spare, rounded up to 5 mm."""
    spare = float(D.doc_num("assembly.md", r"with (\d+) mm to spare"))
    return _up5(S.tendon_length(joint, i, _turns()[1]) + spare)


def wrist_rope_cut(name: str) -> int:
    """A wrist rope, cut: its run in the CAD from its crimp at the hand to its spool and the docs' spare at the spool."""
    return _up5(S.wrist_rope_length(name, _wrist_turns()[1]) + float(_rope_spare()))


WRIST_ROPE_WORDS = {"P+": "dorsal (+Y)", "P-": "palmar (-Y)", "Y+": "+X", "Y-": "-X"}


def _wrist_cuts(joint: str) -> str:
    """The two ropes of a wrist joint and the length to cut each to."""
    return _and([f"the {WRIST_ROPE_WORDS[n]} one {wrist_rope_cut(n)} mm" for n in WB.ROPES if WB.JOINT_OF[n] == joint])


def _wrist_liner_cut(joint: str) -> str:
    """The length of a wrist joint's two liners, mm: both are the same, to the millimetre."""
    cuts = {round(S.wrist_liner_length(n)) for n in WB.ROPES if WB.JOINT_OF[n] == joint}
    assert len(cuts) == 1, cuts
    return str(cuts.pop())


def _axis(link: str, k: int = 0) -> np.ndarray:
    return S.LINK0[link][:3, k]


# --- Steps -------------------------------------------------------------------------
def steps() -> list[Step]:
    out: list[Step] = []
    out += _stage0()
    out += _fingers()
    out += _palm()
    out += _thumb()
    out += _wrist()
    forearm, tendons = _forearm(), _tendons()
    # The wrist ropes are anchored at the hand and led down the forearm while it is open (decisions M22), so their
    # two anchoring steps belong to the forearm stage, just before the step that leads them round the sheaves.
    anchors = [s for s in tendons if s.key in ("wrist-pitch", "wrist-yaw")]
    for s in anchors:
        s.stage = STAGES.index("Forearm")
    at = next(i for i, s in enumerate(forearm) if s.key == "wristropes")
    out += forearm[:at] + anchors + forearm[at:]
    out += [s for s in tendons if s not in anchors]
    out += _wiring()
    out += _roll_base()
    out += _calibration()
    for n, s in enumerate(out, start=1):
        s.n = n
    refs = {f"[[{s.key}]]": f"step {s.n}" for s in out if s.key}
    for s in out:
        for token, text in refs.items():
            s.text = s.text.replace(token, text)
            s.code_note = s.code_note.replace(token, text)
            for c in s.checks:
                c.text = c.text.replace(token, text)
    return out


def _servo_table() -> str:
    names = (
        ("length", "Body length"), ("width", "Body width"), ("height", "Height to the gear tower"), ("tab_span", "Across the tabs"),
        ("tab_thickness", "Tab thickness"), ("hole_spacing", "Hole centres along the tabs"), ("hole_d", "Hole diameter"),
    )  # fmt: skip
    rows = "".join(f"<tr><td>{lab}</td><td>{fmt(getattr(P.MG90S, k))}</td><td>{fmt(getattr(P.MG996R, k))}</td></tr>" for k, lab in names)
    rows += f"<tr><td>Two holes in each tab, across the width</td><td></td><td>{fmt(P.MG996R_HOLE_PITCH_W)}</td></tr>"
    return f"<table class='t'><tr><th>Nominal, mm</th><th>MG90S</th><th>MG996R</th></tr>{rows}</table>"


def _fits_table() -> str:
    rows = D.md_table("assembly.md", "## 3. Fits and hardware")
    body = "".join("<tr>" + "".join(f"<td>{D.md(c)}</td>" for c in r) + "</tr>" for r in rows[1:])
    return "<table class='t'><tr>" + "".join(f"<th>{D.md(c)}</th>" for c in rows[0]) + f"</tr>{body}</table>"


def _stage0() -> list[Step]:
    tol = D.doc_num("assembly.md", r"vary by about ±([\d.]+) mm")
    good, fake = D.doc_num("assembly.md", r"weighs (\d+–\d+) g"), D.doc_num("assembly.md", r"near (\d+) g")
    sweep, ends = code_blocks("assembly.md", "### Check the parts on arrival")[:2]
    step_us = D.doc_num("assembly.md", r"step out from the sweep's ends (\d+) µs")
    helper = code_blocks("calibration.md", "## 1. Connect")[1]
    pulses = D.bench_pulses()
    j18 = P.JOINT_BY_NAME["forearm_roll"]
    regen = code_blocks("assembly.md", "## 1. Before you print")[0]
    m3_od, m2_od = solids.INSERT["m3"][0], solids.INSERT["m2"][0]
    slot_w, slot_t = P.WRIST_FERRULE_SEAT
    test = [
        Item(stl("index/index_intermediate.stl"), K.trans(0, 0, 0), "new"),
        Item(stl("index/index_distal.stl"), K.trans(24, 0, 0), "new"),
    ]
    return [
        Step(0, "Measure your servos", f"Clone servos vary by about ±{tol} mm. Measure two MG90S and one MG996R. If they differ from this "
             "table, edit <code>MG90S</code> and <code>MG996R</code> in <code>cad/parameters.py</code> and regenerate before you print.",
             "assembly 1", tools=["calipers", "computer"], table=_servo_table(), code=regen),
        Step(0, "Print one joint first", "Print an intermediate and a distal phalanx plus one spare <code>servo_spool_cw</code> and try each fit below. If a dowel will not seat or a "
             "bearing falls out, change <code>PIN_BORE</code> or <code>BEARING_POCKET_D</code>, regenerate, then print the rest.",
             "assembly 1, 3", tools=["printer", "press"], table=_fits_table(), full=True,
             fig=Fig("s-test-joint", test, V_FINGER, (60.0, 40.0), max_scale=1.0)),
        Step(0, "Set up the bench rig", "The servos are tested, and later centred, on a bench rig, before anything is built. Wire the "
             "supply, the switch, the lever connectors, the Pico and both boards loose on the bench: [[wire-first]] to [[wire-last]], but not "
             f"[[ribbon]] or [[junction]], which need the roll base and the forearm, and in [[supply]] the supply just lies on the bench. Pass the {N_METER} meter checks. Then close the app, which "
             "holds the Pico's serial port, start <code>uv run python -i</code> from the repo root and paste the helper below, with your "
             "Pico's port in it (<code>ls /dev/cu.usbmodem*</code> on macOS, <code>ls /dev/ttyACM*</code> on Linux). Every step with "
             "code, up to calibration, runs in this session.", "assembly 1, calibration 1", tools=["computer", "meter"], code=helper, key="rig",
             checks=[Check(f"This needs the wiring and the {N_METER} meter checks done on the bench, before anything is built. The same wiring "
                           "goes into the roll base in [[base-wiring]].")]),
        Step(0, "Bench-test every servo", f"Plug one servo at a time into board {'AB'[j18.board]} channel {j18.channel}, the {j18.code} output, "
             "whose command is the servo's own angle, and sweep it with the code below: a quarter of the pulse range each way, so no servo "
             f"is driven into an end it may not reach. Keep a servo that moves smoothly to each position, "
             f"holds without buzzing and turns about {fmt(P.SERVO_RANGE_DEG / 2)}° between the sweep's ends. An MG90S must also weigh {good} g: one near {fake} g is a "
             f"plastic-gear SG90. Return one that keeps turning. Test every MG996R the same way, without the weight.",
             "assembly 1", hw=[], tools=["scale", "computer"], code=sweep, key="bench",
             code_note="In the Python session of [[rig]], once for each servo.", code_first=True, table=_sign_table(),
             checks=[
                     Check(f"Find which way each servo model turns, once for an MG90S and once for an MG996R, before any spool is fitted. The "
                           f"sweep's pulses are {pulses[0]}, {pulses[1]}, {pulses[2]} and {pulses[1]} µs. With the shaft pointing at you, watch the "
                           "horn on the two moves that lengthen the pulse and write down counter-clockwise or clockwise. No maker's or seller's "
                           "page read says which (decisions E9)."),
                     Check(f"<code>firmware/config.h</code> is generated for a horn that turns {D.reference_turn()} "
                           "(<code>SERVO_PULSE_TURN</code> in <code>cad/parameters.py</code>), and the signs in the table are for that. Measure "
                           "both models first. Then give a model that turns the other way the other entry, +1 for counter-clockwise or -1 for "
                           "clockwise, run <code>uv run python firmware/gen_config.py</code> and reflash: every joint on that model changes sign. "
                           "Set aside a servo that turns the other way from the rest of its model."),
                     Check("Once for an MG90S and once for an MG996R, after <code>hc.stop()</code>, turn the horn gently by hand and write down "
                           "whether it turns freely or holds. A stop turns the pulses off, which releases only a servo that goes limp without them: "
                           "if a model holds, release a jam on it with the inline switch (safety 4).")]),
        Step(0, "Find each model's ends", f"Once for an MG90S and once for an MG996R, with the angle gauge behind the horn, step out from "
             f"the sweep's ends, {pulses[2]} and {pulses[0]} µs, {step_us} µs at a time with the code below. Each step holds 0.6 s and "
             "turns the outputs off before it asks, so no servo waits stalled on its stop. Type n at the first step where the horn did not "
             "move, and write down the last command that moved it at each end and the angle between.",
             "assembly 1", tools=["computer", "gauge"], code=ends, key="ends", code_note="In the Python session of [[rig]].",
             checks=[Check(f"The firmware maps {P.SERVO_PULSE_MIN_US}–{P.SERVO_PULSE_MAX_US} µs to {fmt(P.SERVO_RANGE_DEG)}° on both models "
                           "(decisions E9). If a model stops short of either end or turns more or less, J18 and the wrist would drive it into "
                           "its own stop: set <code>SERVO_PULSE_MIN_US</code>, <code>SERVO_PULSE_MAX_US</code> and <code>SERVO_RANGE_DEG</code> "
                           "for it first. One set serves both models today."),
                     Check(f"If your meter reads frequency, put it on a board's PWM pin while a servo holds: it should read "
                           f"{P.PWM_FREQUENCY_HZ} Hz. Every pulse scales with the PCA9685's clock, which the firmware takes as exactly what "
                           "NXP gives only as typical. Write the reading down with the ends.")]),
        Step(0, "Check the rope, crimp tubes, servo leads, inserts and horn screws", "", "assembly 1", tools=["magnifier", "calipers", "drills", "hex", "cutters", "eyes", "driver", "crimper", "weight"],
             table="<table class='t'><tr><th>Part</th><th>Check</th><th>If not</th></tr>"
             f"<tr><td>Both ropes, {fmt(P.TENDON_WIRE_DIAMETER)} mm and {fmt(P.WRIST_TENDON_WIRE_DIAMETER)} mm</td><td>7 strands, each twisted from "
             "7 wires (7x7)</td><td>1x7 rope: return it, use a fallback from the BOM note</td></tr>"
             f"<tr><td>#1 crimp tube &amp; MG90S spool bay ({P.CRIMPER_TOOL})</td><td>On a spare printed <code>servo_spool_cw</code> with a BOM-kit ISO 4762 M2 socket head seated at z = {fmt(P.SERVO_SPOOL_M2_FLOOR_Z, 2)}–{fmt(P.SERVO_SPOOL_M2_FLOOR_Z + P.MG90S_SPOOL_SCREW_HEAD_H, 2)} mm (inside the z = {fmt(P.SERVO_SPOOL_CAP_Z, 2)} mm cap), "
             f"confirm {P.CRIMPER_TOOL} ({fmt(P.CRIMPER_TIP_T)} × {fmt(P.CRIMPER_TIP_W)} mm tip, {fmt(2 * P.CRIMPER_TIP_T)} mm closed; or {P.CRIMPER_ALT_TOOL}, MG90S bays only; wrist spools require 34 22 130) reaches the z = {fmt(P.SERVO_SPOOL_BAY_Z, 2)} mm bay floor around an uncrimped Ø1.3 mm #1 tube "
             f"(≥ {fmt(P.CRIMPER_OPEN, 2)} mm side play, clear of the M2 head). Then run separate 60 s pull checks on crimped {fmt(P.TENDON_WIRE_DIAMETER)} mm offcuts: (1) hang {fmt(D.FINGER_PULL_TEST_KG, 1)} kg ({fmt(D.FINGER_PULL_TEST_N, 0)} N = {fmt(P.TENDON_MIN_SAFETY_FACTOR)}× stall) against a steel washer/fixture (0.8–1.0 mm hole) to proof-test #1 crimp wire slip without crushing PETG; (2) hang {fmt(D.FINGER_STALL_KG, 1)} kg ({fmt(D.FINGER_STALL_N)} N = 1× stall, ≤ 43.6 MPa &lt; 45 MPa) for 60 s through both the flat-printed bare PETG <code>servo_spool_cw</code> bore and one pre-reamed side-printed hand-end seat (<code>index_intermediate</code>, <code>index_proximal</code>, or knuckle block)</td>"
             "<td>If jaws bind, use a slimmer jaw or open <code>SERVO_SPOOL_BAY_*</code>; if the #1 crimp slips on steel, double-crimp or switch to micro-swage sleeves; if either bare-PETG seat cracks or indents permanently at 1× stall, reprint hotter / 100% infill before printing the full set</td></tr>"
             f"<tr><td>#2 crimp tube &amp; backing washers</td><td>Tube threads {fmt(P.WRIST_TENDON_WIRE_DIAMETER)} mm rope, is no more than {fmt(slot_t)} mm across, and ≤ 2.2 mm long; "
             f"McMaster 90107A001 No. 0 316 SS washer ID ≤ 1.65 mm, OD ≤ {fmt(P.WRIST_WASHER_OD)} mm, stacked pair ({P.WRIST_WASHER_STACK}×) {fmt(P.WRIST_WASHER_STACK * P.WRIST_WASHER_MIN_EACH_T, 2)}–1.15 mm (or 3× DIN 125A M1.6 / shim fallback)</td>"
             f"<td>Crimp may protrude above the Ø{fmt(P.WRIST_WASHER_OD + P.WRIST_WASHER_CLEAR)} × {fmt(P.WRIST_FERRULE_SEAT_DEPTH)} mm ear counterbore (trim stub flush / flatten tube harder, or replace oversize washers) or washers may cone under load</td></tr>"
             "<tr><td>MG90S lead</td><td>Its length from the plug to the case, and the end of the case it leaves from: note both</td>"
             "<td>Wiring 3.4's table gives, for a 175 mm and a 250 mm lead, which leads get a piece of extension lead and which are "
             "shortened ([[leads]]); for another length or exit, redo its sums with yours</td></tr>"
             f"<tr><td>Heat-set inserts</td><td>About {fmt(m3_od)} mm outside for M3, {fmt(m2_od)} mm for M2</td>"
             f"<td>They will not hold in the {fmt(P.M3_INSERT_D)} mm and {fmt(P.M2_INSERT_D)} mm holes</td></tr>"
             f"<tr><td>Horn centre screws, once per model</td><td>The shaft's thread depth and the bag's screw: a kit screw longer by the part's "
             f"plastic over the horn ({fmt(min(D.horn_plastic().values()))}–{fmt(max(D.horn_plastic().values()), 2)} mm) and 1 mm short of the "
             "thread's bottom</td><td>Write the numbers down before any spool is printed: the counterbores may need deepening</td></tr>"
             "<tr><td>Small screws in each MG996R bag</td><td>Four that fit the round horn's holes, for the roll hub and each wrist spool; "
             f"dry-fit on an MG996R spline from the horn's underside and verify all four screw heads clear the gear-tower boss across a full "
             f"turn inside the nominal {fmt(P.HORN_GAP)} mm <code>HORN_GAP</code></td>"
             "<td>The BOM does not buy them: buy screws that fit, and use flat/countersunk heads or countersink the horn if pan heads rub</td></tr></table>"),
    ]  # fmt: skip


def _finger_table() -> str:
    head = "<tr><th>Finger</th><th>MCP dowel</th><th>PIP dowel</th><th>DIP dowel</th><th>Coupler dowel</th><th>Abduction</th></tr>"
    rows = ""
    for f in P.FINGER_NAMES:
        w = [D.joint_width(f, i) for i in range(3)]
        abd = P.JOINT_BY_NAME[f"{f}_mcp_abd"].hi
        rows += (
            f"<tr><td>{f}</td><td>{fmt(P.BEARING_AXLE_D)} × {fmt(w[0])} mm</td><td>{fmt(P.BEARING_AXLE_D)} × {fmt(w[1])} mm</td>"
            f"<td>{fmt(P.PIVOT_PIN_DIAMETER)} × {fmt(w[2])} mm</td><td>{fmt(P.PIVOT_PIN_DIAMETER)} × {coupler.pin_length(f)} mm</td><td>±{fmt(abd)}°</td></tr>"
        )
    return f"<table class='t'>{head}{rows}</table>"


def _fingers() -> list[Step]:
    f = DRAWN
    pre = np.linalg.inv(S.LINK0[f"{f}_knuckle"])
    L0 = P.FINGER_LENGTHS[f][0]
    w = [D.joint_width(f, i) for i in range(3)]
    j_pip, j_mcp = P.JOINT_BY_NAME[f"{f}_pip_flex"], P.JOINT_BY_NAME[f"{f}_mcp_flex"]
    k = coupler.linkage(f)
    dip_hi = k.ratio * j_pip.hi
    side = (26.0, 0.0, -L0)  # the intermediate drawn beside the proximal
    b0, b1 = S.joint_bearings(f, 0), S.joint_bearings(f, 1)
    every = lambda part: [f"{g}_{part}" for g in P.FINGER_NAMES]  # noqa: E731
    link, prox, mid, tip = f"{f}_coupler", f"{f}_proximal", f"{f}_intermediate", f"{f}_distal"
    tp = lambda pts: trimesh.transform_points(np.atleast_2d(pts), pre)  # noqa: E731

    def push(placed, dist, base=(0, 0, 0)):  # each item pushed out along its own axis (local +Z)
        moves = []
        for mesh, T in placed:
            d = (pre @ T)[:3, 2] * dist
            moves.append((nhw([(mesh, T)], shift=np.asarray(base) + d, pre=pre), d))
        return moves

    s1 = build("s-finger-bearings", new([prox], pre=pre) + new([mid], shift=side, pre=pre),
               push(b0, 9.0) + push(b1, 9.0, side), V_FINGER)  # fmt: skip
    ear = tp(K.point(S.LINK0[prox], 0.0, k.a0[0], L0 + k.a0[1]))[0]
    out = (12.0, 0.0, 0.0)
    s2 = build("s-finger-link", S.parts([prox], pre=pre) + S.hw(b0, pre=pre), [(new([link], out, pre), out)], V_FINGER, max_scale=2.4,
               marks=[label(ear, "ear, with its\n2 mm journal", -14, -10), label(ear + (12.0, 0.0, k.length / 2), "coupler link", 14, 4)])  # fmt: skip
    s3 = build("s-finger-pip", S.parts([prox, link], pre=pre) + S.hw(b0, pre=pre),
               [(new([mid], (0, 0, 16), pre) + nhw(b1, (0, 0, 16), pre), (0, 0, 16)),
                (nhw(S.joint_dowel(f, 1), (w[1] + 6, 0, 0), pre), (w[1] + 6, 0, 0))], V_FINGER)  # fmt: skip
    old4 = S.parts([prox, link, mid], pre=pre) + S.hw(b0 + b1 + S.joint_dowel(f, 1), pre=pre)
    s4 = build("s-finger-dip", old4, [(new([tip], (0, 0, 14), pre), (0, 0, 14)),
               (nhw(S.joint_dowel(f, 2), (w[2] + 6, 0, 0), pre), (w[2] + 6, 0, 0))], V_FINGER)  # fmt: skip
    old5 = old4 + S.parts([tip], pre=pre) + S.hw(S.joint_dowel(f, 2), pre=pre)
    pin = tp(K.point(S.LINK0[tip], 0.0, *k.b0))[0]
    s5 = build("s-finger-coupler-dowel", old5, [(nhw(S.coupler_dowel(f), (w[2] + 8, 0, 0), pre), (w[2] + 8, 0, 0))], V_FINGER,
               marks=[label(pin, "through the\nlink's eye", -16, 16)])  # fmt: skip
    chain = [prox, mid, tip, link]
    s6 = build("s-finger-mcp", S.parts([f"knuckle_{f}"], pre=pre),
               [(new(chain, (0, 0, 16), pre) + nhw(S.chain_hardware(f, (1, 2)) + b0, (0, 0, 16), pre), (0, 0, 16)),
                (nhw(S.joint_dowel(f, 0), (w[0] + 6, 0, 0), pre), (w[0] + 6, 0, 0))], V_FINGER)  # fmt: skip
    t = S.finger_tendons(f)
    kt = S.knuckle_tendons(f)
    marks = [route(tp(p), "a") for p in t["first"] + t["second"] + kt["abd"]]
    marks += [
        label(tp(t["first"][0])[0], f"MCP pair\nx = +{fmt(P.TENDON_PAIR_X)} mm", 14, -6),
        label(tp(t["second"][0])[0], f"PIP pair\nx = -{fmt(P.TENDON_PAIR_X)} mm", 14, -8),
        label(tp(kt["abd"][0])[0], "abduction pair", 16, 4),
    ]
    down = (0.0, -14.0, 0.0)
    s7 = build("s-finger-pad", S.parts([p for p in S.FINGER_PARTS[f] if not p.endswith("_pad")], "ghost", pre=pre),
               [(new([f"{f}_pad"], down, pre), down)], V(62, 14), marks, fit=HALF)  # fmt: skip
    return [
        Step(1, "Bearings into the tongues", f"Before pressing bearings or dowels into the loose printed parts, hand-ream all six {fmt(P.SERVO_SPOOL_ANCHOR_BORE)} mm anchor throats per finger with a straight-shank {fmt(P.SERVO_SPOOL_ANCHOR_BORE)} mm DIN 338 HSS wire drill (~30 mm; do not use 10 mm-flute 1/8\"-shank PCB carbide bits) in a pin vise — two in the knuckle block (from the proximal -Z back face, where MCP cheeks block +Z entry; expose ≥ {fmt(P.PINION_REAM_MIN_EXPOSURE)} mm), two in the proximal phalanx, and two in the intermediate phalanx (from the distal +Z ferrule pocket; expose ≥ {fmt(P.PHALANX_REAM_MIN_EXPOSURE)} mm so Ø5–8 mm chucks clear the distal cheeks; 24 seats across all four fingers) — and verify a spare {fmt(P.TENDON_WIRE_DIAMETER)} mm wire passes each throat cleanly. Then press two MF63ZZ into the proximal tongue and two into the intermediate tongue, one from "
             "each side, flanges out.", "assembly 4.1", printed=every("proximal") + every("intermediate") + [f"knuckle_{g}" for g in P.FINGER_NAMES],
             show=[(prox, "proximal", 1), (mid, "intermediate", 1), (f"knuckle_{f}", "knuckle block", 1)], hw=[("bearing", 4)], tools=["drills", "press"],
             fig=s1, repeat=4, table=_finger_table(),
             checks=[Check("Do not hammer bearings or dowels: PETG cracks along the layer lines. Cut every dowel to the length in the table.")]),
        Step(1, "Coupler link onto the ear", f"Hook one eye of the coupler link over the {fmt(P.PIVOT_PIN_DIAMETER)} mm journal on the proximal "
             "phalanx's ear, with the link flat against the ear. The link drives the fingertip from the middle joint.", "assembly 4.2",
             printed=every("coupler"), show=[(link, "coupler link", 1)], fig=s2, repeat=4, key="link"),
        Step(1, "Middle joint (PIP)", f"Slide the intermediate tongue between the proximal cheeks, over the ear, feeding the link through the "
             f"slot until it shows at the far end. Press a {fmt(P.BEARING_AXLE_D)} mm dowel through the cheeks, the bearings and the ear. "
             f"Check 0–{fmt(j_pip.hi)}°.", "assembly 4.3", hw=[("dowel3", 1, "cut to the PIP width")],
             tools=["rotary", "press", "drills", "eyes"], fig=s3, repeat=4),
        Step(1, "Distal joint (DIP)", f"Fit the distal tongue between the intermediate cheeks, with the link's free eye in the distal "
             f"phalanx's slot, and press a {fmt(P.PIVOT_PIN_DIAMETER)} mm dowel through the cheeks.", "assembly 4.4",
             printed=every("distal"), show=[(tip, "distal", 1)], hw=[("dowel2", 1, "cut to the DIP width")],
             tools=["rotary", "press", "drills", "eyes"], fig=s4, repeat=4),
        Step(1, "Coupler dowel", f"Hold the finger straight, so the link's eye lines up with the cross bore in the distal phalanx, and press "
             f"the coupler dowel through from the side. Then flex the middle joint 0–{fmt(j_pip.hi)}°: the fingertip must follow to about "
             f"{fmt(dip_hi)}° and come back straight.", "assembly 4.5, 4.6, decisions M5",
             hw=[("dowel2", 1, "cut to the coupler length")], tools=["rotary", "press", "eyes"], fig=s5, repeat=4, key="coupler"),
        Step(1, "Knuckle joint (MCP)", f"Fit the proximal tongue between the pre-reamed knuckle block's cheeks and press a {fmt(P.BEARING_AXLE_D)} mm "
             f"dowel through. Check 0–{fmt(j_mcp.hi)}°. Each joint must turn under its own weight with no side play.", "assembly 4.7",
             hw=[("dowel3", 1, "cut to the MCP width")], tools=["rotary", "press", "drills", "eyes"], fig=s6, repeat=4),
        Step(1, "Fingertip pad, then clear the channels", f"Glue the {P.PAD_MATERIAL} pad into the recess on the distal phalanx's palmar "
             f"face. Push a spare length of {fmt(P.TENDON_WIRE_DIAMETER)} mm rope through each of the six {fmt(P.TENDON_BORE)} mm channels and pre-reamed {fmt(P.SERVO_SPOOL_ANCHOR_BORE)} mm anchor throats to confirm every path is clear of stringing.",
             "assembly 4.8, 4.9", printed=every("pad"), show=[(f"{f}_pad", "fingertip pad", 1)], extra=[("ca", ""), ("rope05", "offcut")],
             tools=["cutters", "eyes", "gloves"], fig=s7, repeat=4),
    ]  # fmt: skip


def _palm() -> list[Step]:
    ht = S.HT
    below = V(64, -24)
    s1 = build("s-palm-inserts", new(["palm"]), each(S.palm_inserts_m2(), (0, 14, 0)) + each(S.palm_inserts_wrist(), (0, 0, -14)), below)  # fmt: skip
    s2 = build("s-palm-thenar", S.parts(["palm"]) + S.hw(S.palm_inserts_wrist()), each(S.palm_inserts_thenar(), (0, -16, 0)),
               V(-38, -8), [label((P.THUMB_MOUNT_X, P.THENAR_Y1, P.THUMB_MOUNT_Z[1]), "thenar pocket roof", -16, -12)])  # fmt: skip
    palm_hw = S.palm_inserts_m2() + S.palm_inserts_wrist() + S.palm_inserts_thenar()
    moves = []
    for f in P.FINGER_NAMES:
        d = _axis(f"{f}_knuckle", 2) * 34.0
        moves.append((new(S.FINGER_PARTS[f], d) + nhw(S.chain_hardware(f), d), d))
    s3 = build("s-palm-fingers", S.parts(["palm"]) + S.hw(palm_hw), moves, V_DORSAL, fit=HALF)
    fingers = [p for f in P.FINGER_NAMES for p in S.FINGER_PARTS[f]]
    fhw = [h for f in P.FINGER_NAMES for h in S.chain_hardware(f)]
    reach = ht + 12.0
    moves = []
    for f in P.FINGER_NAMES:
        for s in (1, -1):
            moves.append((nhw(S.stubs(f, (s,)), (0, s * reach, 0)), (0, s * reach, 0)))
    s4 = build("s-palm-stubs", S.parts(["palm", *fingers]) + S.hw(palm_hw + fhw), moves, V(24, 10), fit=HALF)
    depth = ht - D.STUB_FROM_CENTRE - S.STUB_LEN
    ranges = ", ".join(f"{f} ±{fmt(P.JOINT_BY_NAME[f'{f}_mcp_abd'].hi)}°" for f in P.FINGER_NAMES)
    temp = D.doc_num("assembly.md", r"soldering iron at about (\d+) °C")
    return [
        Step(2, "Inserts: cover recess and proximal face", f"Press four M2 inserts into the cover recess and four M3 inserts into the "
             f"palm's proximal face, the one the wrist bolts to, with the iron at about {temp} °C. Keep each insert square and stop when its top is flush.", "assembly 3, 5.1",
             printed=["palm"], hw=[("insert_m2", len(P.PALM_COVER_SCREWS)), ("insert_m3", len(P.WRIST_BOLTS))], tools=["iron"], fig=s1),
        Step(2, "Inserts: thenar pocket", "Press two M3 inserts into the roof of the thenar pocket.", "assembly 5.1",
             hw=[("insert_m3", len(P.THUMB_MOUNT_Z))], tools=["iron"], fig=s2),
        Step(2, "Fingers into their slots", "Slide each finger's knuckle block into its slot until its pin bores line up with the holes in "
             "the palm's dorsal and palmar plates. The block goes in before its stubs: each stub runs from the palm plate into the block.",
             "assembly 5.2", fig=s3),
        Step(2, "Abduction stubs", f"Press a {fmt(P.ABD_PIN_PRESS)} × {fmt(S.STUB_LEN)} mm dowel through each plate into each block: eight in all. "
             f"Drive each one until its outer end is {fmt(depth)} mm below the palm's face: it then stops {fmt(D.STUB_FROM_CENTRE)} mm short of "
             f"the slot centre, which leaves the {fmt(P.NEUTRAL_AXIS_GAP)} mm tendon window. Swing each finger through its abduction range: "
             f"{ranges}. Leave the cover off.", "assembly 5.3, 5.4", hw=[("dowel3", 2 * len(P.FINGER_NAMES), f"cut to {fmt(S.STUB_LEN)} mm")],
             tools=["rotary", "punch", "press", "eyes"], fig=s4),
    ]  # fmt: skip


def _thumb() -> list[Step]:
    hand_hw = S.palm_inserts_m2() + S.palm_inserts_wrist() + S.palm_inserts_thenar()
    palm_old = S.parts(["palm"]) + S.hw(hand_hw)
    z0 = P.THUMB_PLATE_Z
    moves = []
    for mesh, T in S.plate_bearings():
        d = T[:3, 2] * 10.0
        moves.append((nhw([(mesh, T)], d), d))
    s1 = build("s-thumb-plate", new(["thumb_base"]), moves, V(-70, 12), max_scale=2.2,
               marks=[label((S.gear_axes()[1][0], S.gear_axes()[1][1] - 5.5, z0 + 3), "gear plate", -10, 12)])  # fmt: skip
    base_hw = S.plate_bearings()
    s2 = build("s-thumb-base", palm_old, [(new(["thumb_base"], (0, -30, 0)) + nhw(base_hw, (0, -30, 0)), (0, -30, 0)),
               *each(S.thumb_screws(), (0, -30, 0), start=(0, -62, 0))], V_PALMAR)  # fmt: skip
    old3 = palm_old + S.parts(["thumb_base"]) + S.hw(base_hw + S.thumb_screws())
    s3 = build("s-thumb-gears", old3, [(new(["thumb_pinion", "thumb_rotor"], (0, 0, 30)), (0, 0, 30)),
               *each(S.gear_axles(), (0, 0, 30))], V(-64, 10))  # fmt: skip
    # The thumb chain on its own, in the metacarpal's frame.
    pre = np.linalg.inv(S.LINK0["thumb_metacarpal"])
    L0 = P.THUMB_LENGTHS[0]
    side = (30.0, 0.0, -L0)
    b0, b1 = S.joint_bearings("thumb", 0), S.joint_bearings("thumb", 1)

    def push(placed, dist, base=(0, 0, 0)):
        out = []
        for mesh, T in placed:
            d = (pre @ T)[:3, 2] * dist
            out.append((nhw([(mesh, T)], shift=np.asarray(base) + d, pre=pre), d))
        return out

    s4 = build("s-thumb-bearings", new(["thumb_metacarpal"], pre=pre) + new(["thumb_proximal"], shift=side, pre=pre),
               push(b0, 9.0) + push(b1, 9.0, side), V_FINGER)  # fmt: skip
    w = [D.joint_width("thumb", i) for i in range(3)]
    tk = coupler.linkage("thumb")
    t_pt = lambda link, y, z, shift: trimesh.transform_points([K.point(S.LINK0[link], 0.0, y, z)], pre)[0] + np.asarray(shift, dtype=float)  # noqa: E731
    s5 = build("s-thumb-chain", S.parts(["thumb_metacarpal"], pre=pre) + S.hw(b0, pre=pre),
               [(new(["thumb_coupler"], (0, -18, 0), pre), (0, -18, 0)),
                (new(["thumb_proximal"], (0, 0, 16), pre) + nhw(b1, (0, 0, 16), pre), (0, 0, 16)),
                (nhw(S.joint_dowel("thumb", 1), (w[1] + 6, 0, 16), pre), (w[1] + 6, 0, 0)),
                (new(["thumb_distal"], (0, 0, 32), pre), (0, 0, 16)),
                (nhw(S.joint_dowel("thumb", 2), (w[2] + 6, 0, 32), pre), (w[2] + 6, 0, 0)),
                (nhw(S.coupler_dowel("thumb"), (-w[2] - 8, 0, 32), pre), (-w[2] - 8, 0, 0)),
                (new(["thumb_pad"], (0, -14, 32), pre), (0, -14, 0))], V_FINGER, fit=HALF,
               marks=[label(t_pt("thumb_metacarpal", tk.a0[0], L0 + tk.a0[1] + tk.length / 2, (0, -18, 0)), "coupler link,\nonto the ear first", -12, 6),
                      label(t_pt("thumb_distal", *tk.b0, (-w[2] - 8 - coupler.pin_length("thumb") / 2, 0, 32)), "coupler dowel", 8, -8),
                      label(t_pt("thumb_distal", -P.THUMB_LENGTHS[2] / 4, P.THUMB_LENGTHS[2] / 2, (0, -14, 32)), "pad", -10, -8)])  # fmt: skip
    old6 = old3 + S.parts(["thumb_pinion", "thumb_rotor"]) + S.hw(S.gear_axles())
    up = _axis("thumb_metacarpal", 2) * 22.0
    ax = _axis("thumb_metacarpal", 0) * (w[0] + 8)
    s6 = build("s-thumb-cmc", old6, [(new(S.THUMB_CHAIN, up) + nhw(S.chain_hardware("thumb", (1, 2)) + b0, up), up),
               (nhw(S.joint_dowel("thumb", 0), ax), ax)], V(-64, 10))  # fmt: skip
    j15 = P.JOINT_BY_NAME["thumb_mcp_flex"]
    return [
        Step(3, "Bearings into the gear plate", "Press two MF63ZZ into each of the two pockets of the thumb base's gear plate, one from "
             "the top face and one from the bottom, flanges out.", "assembly 6.1", printed=["thumb_base"], hw=[("bearing", 4)],
             tools=["press"], fig=s1),
        Step(3, "Thumb base into the palm", f"Bolt the thumb base into the thenar pocket with two {_screw_label('thumb')}s from the palmar "
             f"face (heads recessed {fmt(P.THUMB_MOUNT_CBORE_DEPTH - P.M3_HEAD_H)} mm inside the Ø{fmt(P.THUMB_MOUNT_CBORE_D)} × {fmt(P.THUMB_MOUNT_CBORE_DEPTH)} mm counterbores so the rotor clears across J13), tightened to {fmt(D.INSERT_TORQUE_NM, 2)} N·m. The base goes on before the gears: the rotor's hub sits in the hex key's "
             "path to both screws.", "assembly 6.2, 3", hw=[("screw_thumb", len(P.THUMB_MOUNT_Z))], tools=["hex"], fig=s2),
        Step(3, "Pinion and rotor", f"First hand-ream both {fmt(P.SERVO_SPOOL_ANCHOR_BORE)} mm chordal bores in loose <code>thumb_pinion</code> from the groove side with a straight-shank DIN 338 HSS wire drill (~30 mm; expose ≥ {fmt(P.PINION_REAM_MIN_EXPOSURE)} mm of the {fmt(P.SERVO_SPOOL_ANCHOR_BORE)} mm bit; keep the pin-vise nose outside the Ø{fmt(P.SPOOL_FLANGE_D)} drum) and verify a {fmt(P.TENDON_WIRE_DIAMETER)} mm wire passes cleanly. Then press a {fmt(P.BEARING_AXLE_D)} × {fmt(S.AXLE_LEN)} mm dowel, uncut, into each gear's blind axle bore "
             "until it stops (7 mm proud), and drop each dowel through the plate's bearings: its end sits ~0.2 mm inside the lower flange "
             f"(proud means not home). The {P.THUMB_PINION_TEETH}- and {P.THUMB_DRIVEN_TEETH}-tooth gears must mesh smoothly. "
             "Nothing holds either gear axially yet: check after every session that both sit on their bearings.",
             "assembly 6.3", printed=["thumb_pinion", "thumb_rotor"], hw=[("dowel3", 2, "uncut")], tools=["drills", "press"], fig=s3),
        Step(3, "Bearings into the thumb tongues", f"Before pressing bearings or dowels into the loose thumb phalanges, hand-ream all four {fmt(P.SERVO_SPOOL_ANCHOR_BORE)} mm anchor throats from the distal +Z ferrule pocket (two in <code>thumb_metacarpal</code> for J14 and two in <code>thumb_proximal</code> for J15) with a straight-shank DIN 338 HSS wire drill (~30 mm; expose ≥ {fmt(P.PHALANX_REAM_MIN_EXPOSURE)} mm so Ø5–8 mm chucks clear the distal cheeks — not 10 mm-flute 1/8\"-shank PCB carbide bits) and verify a spare {fmt(P.TENDON_WIRE_DIAMETER)} mm wire passes each throat cleanly. Then press two MF63ZZ into the metacarpal tongue and two into the proximal tongue, as for a "
             "finger.", "assembly 6.4", printed=["thumb_metacarpal", "thumb_proximal"], hw=[("bearing", 4)], tools=["drills", "press"], fig=s4),
        Step(3, "Thumb joints (MCP, IP)", f"Build the thumb as a finger: coupler link on the metacarpal's ear, the proximal on a "
             f"{fmt(P.BEARING_AXLE_D)} × {fmt(w[1])} mm dowel, the distal on a {fmt(P.PIVOT_PIN_DIAMETER)} × {fmt(w[2])} mm dowel, then the "
             f"coupler dowel, {fmt(P.PIVOT_PIN_DIAMETER)} × {coupler.pin_length('thumb')} mm, and the pad. Check 0–{fmt(j15.hi)}° at the MCP: "
             f"the tip follows to about {fmt(P.THUMB_IP_RATIO * j15.hi)}°.", "assembly 6.4", printed=["thumb_distal", "thumb_coupler", "thumb_pad"],
             hw=[("dowel3", 1, f"cut to {fmt(w[1])} mm"), ("dowel2", 1, f"cut to {fmt(w[2])} mm"),
                 ("dowel2", 1, f"cut to {coupler.pin_length('thumb')} mm")], extra=[("ca", "")],
             tools=["rotary", "press", "drills", "eyes", "gloves"], fig=s5),
        Step(3, "Thumb onto the rotor (CMC)", f"Fit the metacarpal tongue between the rotor's yoke cheeks and press a {fmt(P.BEARING_AXLE_D)} × "
             f"{fmt(D.dowel_len('thumb', 0))} mm dowel through, uncut, so it sits {fmt((w[0] - D.dowel_len('thumb', 0)) / 2)} mm inside each "
             "cheek's outer face.", "assembly 6.5", hw=[("dowel3", 1, "uncut")],
             tools=["press"], fig=s6),
    ]  # fmt: skip


def _wrist() -> list[Step]:
    ts = D.tight_spots()
    moves = []
    for mesh, T in S.ring_bearings():
        d = T[:3, 2] * 12.0
        moves.append((nhw([(mesh, T)], d), d))
    top = V(58, 32)
    s1 = build("s-wrist-ring", new(["wrist_ring"]), moves, top, max_scale=1.6,
               marks=[label(S.pitch_tendons()[0][0], "sector anchor lug", 8, -22)])  # fmt: skip
    ring_hw = S.ring_bearings()
    moves = [(S.parts(["wrist_ring"], "old", (0, 0, 34)) + S.hw(ring_hw, shift=(0, 0, 34)), (0, 0, 34))]
    for mesh, T in S.wrist_dowels("pitch"):
        d = T[:3, 2] * 22.0
        moves.append((nhw([(mesh, T)], d), d))
    eye = W.yaw_eyelet_xy()[0]
    s2 = build("s-wrist-pitch", new(["wrist_base"]), moves, top, fit=HALF,
               marks=[label((eye[0], 0, P.WRIST_YAW_LUG_R), "eyelet lug:\nkeep its tendon\nhole clear", -12, 12)])  # fmt: skip
    M, circles, seats = S.spool_grooves("wrist_yaw")
    pre = np.linalg.inv(M)
    sp = "spool_" + P.JOINT_BY_NAME["wrist_yaw"].code
    s3 = Fig("s-wrist-pulltest", S.parts([sp], "new", pre=pre), V(110, 26), (90.0, 50.0),
             [label(trimesh.transform_points([seats[0]], pre)[0], "open-top crimp bay", 22, 14)], max_scale=2.0)  # fmt: skip
    w_cb = P.WRIST_WASHER_OD + P.WRIST_WASHER_CLEAR
    anchors = [np.array([a[0], a[1], a[1] + (0, 0, -18)]) for a in S.yaw_tendons()]
    s4 = Fig("s-wrist-yaw-anchor", new(["wrist_hand_mount"]), V(64, 34), HALF,
             [route(a, "a") for a in anchors] + [label(anchors[0][0], f"{P.WRIST_WASHER_STACK}× washers + crimp\nØ{fmt(w_cb)} × {fmt(P.WRIST_FERRULE_SEAT_DEPTH)} mm", -12, -12),
              label(anchors[1][2], f"{fmt(P.WRIST_TENDON_WIRE_DIAMETER)} mm rope", 12, 4)])  # fmt: skip
    hand = S.PALM_SIDE
    hand_hw = (S.palm_inserts_m2() + S.palm_inserts_wrist() + S.palm_inserts_thenar() + S.plate_bearings() + S.thumb_screws()
               + S.gear_axles())  # fmt: skip
    s5 = build("s-wrist-mount", S.parts(hand) + S.hw(hand_hw), [(new(["wrist_hand_mount"], (0, 0, -22)), (0, 0, -22)),
               *each(S.mount_screws(), (0, 0, -20), start=(0, 0, -42))], V(58, -30), fit=HALF)  # fmt: skip
    lower = S.parts(["wrist_base", "wrist_ring"]) + S.hw(ring_hw + S.wrist_dowels("pitch"))
    up = (0, 0, 40)
    moves = [(S.parts(hand + ["wrist_hand_mount"], "new", up) + nhw(hand_hw + S.mount_screws(), up), up)]
    for mesh, T in S.wrist_dowels("yaw"):
        d = T[:3, 2] * 24.0
        moves.append((nhw([(mesh, T)], d), d))
    s6 = build("s-wrist-yaw", lower, moves, V(40, 14), fit=HALF)
    j16, j17 = P.JOINT_BY_NAME["wrist_pitch"], P.JOINT_BY_NAME["wrist_yaw"]
    tens = D.TENDONS
    hung = [route(a + np.array((0.0, 0.0, -22.0)), "a") for a in anchors]  # the yaw ropes, crimped into the mount in the step before
    s5.marks += hung + [label(anchors[0][2] + (0.0, 0.0, -22.0), "yaw ropes, already\ncrimped in the ears", 18, 12)]
    return [
        Step(4, "Bearings into the ring", "Press one MF63ZZ into each of the four ring bosses from outside, flange on the spot face.",
             "assembly 7.1", printed=["wrist_ring"], hw=[("bearing", 4)], tools=["press"], fig=s1),
        Step(4, "Pitch pivots (J16)", f"Lower the ring between the wrist base's cheeks with its sector anchor lugs towards the hand. Press a "
             f"{fmt(P.BEARING_AXLE_D)} × {fmt(S.WRIST_DOWEL_LEN)} mm dowel through each eyelet lug and cheek into the ring bearing, until its outer "
             "end is flush with the cheek.", "assembly 7.2", printed=["wrist_base"],
             hw=[("dowel3", 2, f"cut to {fmt(S.WRIST_DOWEL_LEN)} mm")], tools=["rotary", "punch", "press", "eyes"], fig=s2,
             checks=[Check(f"Handle the wrist base gently: the wall between each pitch liner hole and the {fmt(P.WRIST_BASE_BORE)} mm bore is "
                           f"{fmt(ts['liner_wall'], 2)} mm at its thinnest. Check both walls printed whole.")]),
        Step(4, "Pull-test one wrist crimp", f"Stack {P.WRIST_WASHER_STACK} No. 0 316 SS backing washers (McMaster 90107A001, {fmt(P.WRIST_WASHER_T)} mm pair) and a #2 tube on a {fmt(P.WRIST_TENDON_WIRE_DIAMETER)} mm offcut, crimp flat, seat in the perpendicular pocket of <code>wrist_yaw_spool</code>, and hang {fmt(D.PULL_TEST_KG, 0)} kg "
             f"({fmt(D.PULL_TEST_N, 0)} N) for 60 s. Repeat 60 s through one ear counterbore ({fmt(P.WRIST_MOUNT_T + P.WRIST_YAW_EAR_DROP - P.WRIST_FERRULE_SEAT_DEPTH)} mm floor) of <code>wrist_hand_mount</code> with {P.WRIST_WASHER_STACK} stacked backing washers.", "assembly 9",
             extra=[("rope08", "offcuts"), ("crimp2_test", "2"), ("washer_wrist_test", str(2 * P.WRIST_WASHER_STACK))], tools=["crimper", "weight", "cutters", "eyes"], fig=s3, key="pull",
             checks=[Check(f"{fmt(D.PULL_TEST_N, 0)} N is {fmt(P.TENDON_MIN_SAFETY_FACTOR)}× yaw stall ({fmt(tens['wrist_yaw'].tension_n)} N). "
                           "No seller rates what a crimp tube holds. After unloading, confirm zero slip, cracking, or creep and flat washers; if not, do not power the wrist.")]),
        Step(4, "Yaw anchors", f"Cut two {fmt(P.WRIST_TENDON_WIRE_DIAMETER)} mm yaw ropes: {_wrist_cuts('wrist_yaw')} "
             f"(run, {_wrist_turns()[0]} turns in the {fmt(P.WRIST_SPOOL_GROOVE_W, 2)} mm groove, {_rope_spare()} mm spare). Drop {P.WRIST_WASHER_STACK} stacked backing washers ({fmt(P.WRIST_WASHER_T)} mm pair) into each Ø{fmt(w_cb)} × {fmt(P.WRIST_FERRULE_SEAT_DEPTH)} mm ear counterbore, thread down, crimp a #2 tube flat on top, and trim the wire tail flush (≤ {fmt(P.FERRULE_TAIL_MAX_MM)} mm past the crimp; {fmt(P.WRIST_FERRULE_SEAT_DEPTH - P.WRIST_WASHER_T)} mm headroom, flush below palm).",
             "assembly 9 (yaw), decisions M22", printed=["wrist_hand_mount"], hw=[("crimp2", 2), ("washer_wrist", 2 * P.WRIST_WASHER_STACK)], extra=[("rope08", "2 lengths")],
             tools=["crimper", "cutters", "eyes"], fig=s4, key="yaw-anchors",
             checks=[Check(f"Lay a straightedge across the top face over both ear counterbores now to confirm both washer pairs sit flat and both crimps + ≤ {fmt(P.FERRULE_TAIL_MAX_MM)} mm stubs sit flush below the top face: solid palm and thumb base permanently cover them in [[mount]] (removing palm_cover does not expose them).")]),
        Step(4, "Hand mount onto the palm", f"After passing the straightedge flush check on both ear counterbores ([[yaw-anchors]]), bolt the hand mount to the palm's proximal face with four {_screw_label('mount')}s.",
             "assembly 7.3", hw=[("screw_mount", len(P.WRIST_BOLTS))], tools=["hex"], fig=s5, key="mount"),
        Step(4, "Yaw pivots (J17)", f"Lower the hand mount's cheeks over the ring and press the other two {fmt(P.BEARING_AXLE_D)} × "
             f"{fmt(S.WRIST_DOWEL_LEN)} mm dowels through the cheeks into the ring bearings. Lead each yaw rope down beside its eyelet lug.",
             "assembly 7.4", hw=[("dowel3", 2, f"cut to {fmt(S.WRIST_DOWEL_LEN)} mm")], tools=["rotary", "punch", "press", "eyes"], fig=s6,
             checks=[Check(f"Move the wrist by hand through pitch ±{fmt(j16.hi)}° and yaw ±{fmt(j17.hi)}° together. Two places come close here and must "
                           f"not rub (the third — the ring over the forearm spine's throat — is checked in [[wrist-on]]): the hand mount passes the "
                           f"wrist base at {ts['base_mount']:.2f} mm with both joints at their limits, and the ring's anchor lug passes the hand mount "
                           f"at {ts['ring_mount']:.2f} mm at full yaw."),
                     Check("Yaw eyelet-lug rub limit (decisions M13): each yaw rope meets its eyelet lug edge from about 27° of pitch at 0° yaw "
                           "and from about 7° at full yaw. Keep long holds and stall tests inside ±5° yaw and ±25° pitch, or inside ±7° pitch, "
                           "and inspect both eyelet lugs for grooves and both yaw ropes for broken wires after every session.")]),
    ]  # fmt: skip


def _slot_marks(side: int) -> list[tuple]:
    marks = []
    for j, (_, s, col, z) in S.MG90S_SLOTS:
        if s == side:
            marks.append(tag((col * P.SERVO_COLUMN_X, side * S.T2, z), j.code))
    _, _, col, z = F.slots()[-1]
    if side < 0:
        marks.append(tag((col * P.SERVO_COLUMN_X, side * S.T2, z), "spare"))
    if side > 0:  # both wrist servos go in from this face: the pitch one across the spine, the yaw one along it (decisions M22)
        for name, flip, z in F.wrist_servos():
            marks.append(tag((-flip * P.WRIST_SERVO_X, S.T2, z), P.JOINT_BY_NAME[name].code))
        yaw = WB.yaw_servo()
        marks.append(tag((yaw.x, S.T2, sum(yaw.body_z) / 2), P.JOINT_BY_NAME["wrist_yaw"].code))
    return marks


def _forearm() -> list[Step]:
    lay = lambda az, el: view_matrix(az, el, up="y")  # noqa: E731  the forearm lying down, wrist end to the right
    spine = ["forearm_spine"]
    dorsal = Fig("s-forearm-slots-dorsal", new(spine), V(90, 0), (90.0, 190.0), _slot_marks(1), max_scale=0.72,
                 caption="<b>+Y (dorsal) face</b>, wrist end up. The tabs of these servos rest on this face.")  # fmt: skip
    palmar = Fig("s-forearm-slots-palmar", new(spine), V(-90, 0), (90.0, 190.0), _slot_marks(-1), max_scale=0.72,
                 caption="<b>-Y (palmar) face</b>, wrist end up.")  # fmt: skip
    wrist_end = [label((0, 0, F.Z_TOP), "wrist end", -14, -16)]
    servo_moves = []
    for (mesh, T), (_, (_, side, _, _)) in zip(S.mg90s(), S.MG90S_SLOTS):
        servo_moves.append((nhw([(mesh, T)], (0, side * 42, 0)), (0, side * 42, 0)))
    view = lay(62, 26)
    wide = (186.0, 70.0)
    s3 = build("s-forearm-servos", new(spine), servo_moves, view, wrist_end, fit=wide)
    servos = S.hw(S.mg90s())
    spool_moves = []
    for j, (_, side, _, _) in S.MG90S_SLOTS:
        d = (0, side * 24, 0)
        spool_moves.append((new([f"spool_{j.code}"], d), d))
    s4 = build("s-forearm-spools", S.parts(spine) + servos, spool_moves, view, wrist_end, fit=wide)
    spools15 = [f"spool_{j.code}" for j, _ in S.MG90S_SLOTS]
    old5 = S.parts(spine + spools15) + servos
    s5 = build("s-forearm-wrist-servos", old5, [(nhw(S.wrist_servos(), (0, 46, 0)), (0, 46, 0)),
               *each(S.wrist_servo_screws(), (0, 30, 0), start=(0, 78, 0)), *each(S.wrist_servo_nuts(), (0, -30, 0))],
               view, wrist_end, fit=FULL)  # fmt: skip
    wj = [P.JOINT_BY_NAME[n] for n in P.WRIST_SERVO_JOINTS]
    wspools = [f"spool_{j.code}" for j in wj]
    lifted = np.array((0.0, 46.0, 0.0))  # the servos are drawn this far off the +Y face
    shaft16, shaft17 = (S.T0[n][:3, 3] for n in wspools)  # each spool sits on its servo's shaft
    pitch_z, yaw = F.wrist_servos()[0][2], WB.yaw_servo()
    s5.marks += [
        tag(np.array((0.0, S.T2 + P.MG996R.height / 2, pitch_z)) + lifted, wj[0].code),
        tag(np.array((yaw.x, S.T2 + P.MG996R.width / 2, sum(yaw.body_z) / 2)) + lifted, wj[1].code),
        label(np.array((shaft16[0], S.T2 + P.MG996R.height, shaft16[2])) + lifted, f"{wj[0].code}'s shaft:\n+X side, pointing up", -10, -14),
        label(np.array((shaft17[0], 0.0, shaft17[2])) + lifted, f"{wj[1].code}'s shaft: hub end,\npointing to the -Y face", 14, 16),
    ]
    wrist_hw = S.wrist_servos() + S.wrist_servo_screws() + S.wrist_servo_nuts()
    old6 = old5 + S.hw(wrist_hw)
    s6 = build("s-forearm-wrist-spools", old6, [(new(wspools[:1], (0, 30, 0)), (0, 30, 0)), (new(wspools[1:], (0, -30, 0)), (0, -30, 0))], view, fit=HALF,
               marks=[tag(S.T0[wspools[0]][:3, 3] + (0, 44, 0), wj[0].code), tag(S.T0[wspools[1]][:3, 3] + (0, -44, 0), wj[1].code),
                      label(S.T0[wspools[0]][:3, 3] + (0, 30, 6), "outer bay ~12:35\n(wrist end, opens 8:55)", -12, -16),
                      label(S.T0[wspools[1]][:3, 3] + (0, -30, 6), "outer bay ~12:20\n(wrist end, opens 8:50)", 14, 14)])  # fmt: skip
    # The four sheaves (decisions M22): each into its fork or bracket on the bench, then the brackets onto the spine.
    sheaves = WB.sheaves()

    def sheave_fig(name: str, bracket: str, k: int, out, caption: str, marks=()) -> Fig:
        """One sheave going into its fork or bracket: the sheave drawn `out` of it, its bearings either side of it and its dowel beside the cheeks."""
        at, axis = sheaves[k], sheaves[k].turn.axis
        out = np.array(out, dtype=float)
        mine = [b for b in S.sheave_bearings() if np.linalg.norm(b[1][:3, 3] - at.turn.centre) < 3.0]
        moves = [(new([S.SHEAVES[k]], tuple(out)), tuple(out))]
        for b in mine:
            side = float(np.sign((b[1][:3, 3] - at.turn.centre) @ axis)) or 1.0
            d = side * axis * 9.0
            moves.append((nhw([b], tuple(out + d)), tuple(d)))
        d = axis * (26.0 if at.bearings > 1 else -26.0)
        moves.append((nhw([S.sheave_dowels()[k]], tuple(d)), tuple(d)))
        return build(name, S.parts([bracket]), moves, lay(128, 22), fit=(88.0, 86.0), caption=caption, marks=list(marks))

    s_sheaves = sheave_fig("s-forearm-sheave-fork", "wrist_fork_palmar", 0, (0, -30, 0),
                           f"<b>A crossover fork.</b> Double sheave, two bearings, dowel {fmt(sheaves[0].dowel_length)} mm.")  # fmt: skip
    yc, ya, yup = sheaves[2].turn.centre, sheaves[2].turn.axis, WB._yaw_up(sheaves[2])
    over_rim = WB.SHEAVE_RIM_R + P.WRIST_FORK_RIM_GAP + P.WRIST_FORK_WEB / 2
    foot = np.mean(WB.yaw_bracket_screws(1), axis=0)
    s_sheaves_yaw = sheave_fig("s-forearm-sheave-bracket", "wrist_yaw_bracket_radial", 2, (0, 0, -30),
                               f"<b>A yaw bracket.</b> Single sheave, one bearing on the pedestal's side, dowel {fmt(sheaves[2].dowel_length)} mm. "
                               "The pedestal is the block whose foot, with the two insert holes, sits on the spine; the wall is the bar over the sheave's rim.",
                               marks=[label((foot[0], -S.T2, foot[2]), "pedestal: its foot\nsits on the spine", 12, -14),
                                      label(yc + yup * over_rim, "wall", 16, -4),
                                      label(yc - ya * (sheaves[2].half_gap + P.CHEEK_WALL / 2) - yup * P.WRIST_FORK_BOSS / 2, "outer cheek", -14, 12)])  # fmt: skip
    old_b = old6 + S.parts(wspools)
    fitted = S.hw(S.sheave_bearings() + S.sheave_dowels())
    palmar_side = [n for n in S.BRACKETS if n != "wrist_fork_dorsal"] + [n for n in S.SHEAVES if n != "wrist_sheave_cross_dorsal"]
    bay_spine = S.sliced("forearm_spine", (0.0, 0.0, F.wrist_servos()[0][2] + P.MG996R.width), (0.0, 0.0, -1.0), cls="old")
    bay_old = [bay_spine] + S.hw(wrist_hw) + S.parts(wspools)
    s_brackets = build("s-forearm-brackets", bay_old, [
        (new(["wrist_fork_dorsal", "wrist_sheave_cross_dorsal"], (0, 34, 0)), (0, 34, 0)),
        (new(palmar_side, (0, -34, 0)), (0, -34, 0)),
        *each(S.fork_bolts() + S.bracket_screws(), (0, 30, 0), start=(0, 70, 0)), *each(S.fork_nuts(), (0, -22, 0), start=(0, -62, 0))],
        view, fit=(100.0, 165.0), caption="The hub end of the spine, +Y face up. The MG90S rows are left out. The servo bodies hide some of "
        "the six holes in this view: the plan beside it shows them all.")  # fmt: skip
    # The same bay in plan, from the +Y face: where the six screws enter, which the servo bodies hide in the picture above.
    hole_marks = [tag((x, S.T2, z), "F") for x, z in WB.cross_bolts()]
    hole_marks += [tag((q[0], S.T2, q[2]), "B") for q in S._bracket_points()]
    hole_marks += [tag(S.T0[wspools[0]][:3, 3], wj[0].code), tag((WB.yaw_servo().x, S.T2, sum(WB.yaw_servo().body_z) / 2), wj[1].code)]
    s_holes = Fig("s-forearm-bracket-holes", [bay_spine] + S.hw(S.wrist_servos(), "ghost") + S.parts(wspools[:1], "ghost"), V(90, 0), (60.0, 120.0),
                  hole_marks, max_scale=1.1, caption="<b>+Y face</b>, wrist end up, +X on the left. F: a fork screw. B: a yaw-bracket screw. All six go in "
                  f"beside the bodies of {wj[0].code} and {wj[1].code}.")  # fmt: skip
    bay = S.parts(spine, "ghost") + S.hw(S.mg90s() + S.wrist_servos(), "ghost") + S.parts(S.SPOOLS + S.BRACKETS + S.SHEAVES, "old")
    ropes = S.wrist_ropes()

    def on_face(pts: np.ndarray, side: int) -> list[np.ndarray]:
        """The lengths of a rope that run on one face of the spine: its segments whose middle is on that side of the mid-plane."""
        runs, run = [], []
        for a, b in zip(pts[:-1], pts[1:]):
            if (a[1] + b[1]) * side > 0:
                run = run or [a]
                run.append(b)
            elif run:
                runs.append(np.array(run))
                run = []
        return runs + ([np.array(run)] if run else [])

    def rope_marks(side: int) -> list[tuple]:
        marks = [route(run, "a" if n.startswith("P") else "b") for n in ropes for run in on_face(ropes[n], side)]
        own = wj[0] if side > 0 else wj[1]
        marks.append(tag(S.T0[f"spool_{own.code}"][:3, 3] + (0, side * 12.0, 0), own.code))
        if side > 0:
            marks.append(label(ropes["P+"][0], "dorsal pitch rope", 12, 4))
            marks.append(label(sheaves[1].turn.centre, "dorsal fork: the palmar\npitch rope comes up\nthrough the slot here", 14, 6))
        else:
            marks.append(label(ropes["P-"][0], "palmar pitch rope", -12, 4))
            marks.append(label(sheaves[0].turn.centre, "palmar fork", -14, -6))
            marks.append(label(sheaves[2].turn.centre, "yaw bracket", -10, 8))
        return marks

    rope_d = Fig("s-forearm-wrist-ropes-dorsal", bay, V(90, 0), (90.0, 168.0), rope_marks(1), max_scale=0.76,
                 caption="<b>+Y face</b>, wrist end up. Solid: the pitch ropes, as far as they run on this face. No yaw rope runs here.")  # fmt: skip
    rope_p = Fig("s-forearm-wrist-ropes-palmar", bay, V(-90, 0), (90.0, 168.0), rope_marks(-1), max_scale=0.76,
                 caption="<b>-Y face</b>, wrist end up. Solid: the palmar pitch rope, as far as the slot. Dashed: the two yaw ropes.")  # fmt: skip
    wrist_ends = [n for n in S.SHELLS if n.endswith("_wrist")]
    s7_moves = []
    for side in (1, -1):
        off = np.array((0, side * 30, 0.0))
        for mesh, T in S.shell_inserts(side):
            d = T[:3, 2] * 16.0
            s7_moves.append((nhw([(mesh, T)], off + d), d))
    s7 = build("s-forearm-shell-inserts", new([n for n in wrist_ends if "dorsal" in n], (0, 30, 0)) + new([n for n in wrist_ends if "palmar" in n], (0, -30, 0)),
               s7_moves, lay(58, 30), fit=HALF)  # fmt: skip
    old8 = old_b + S.parts(S.BRACKETS + S.SHEAVES) + fitted
    ins_d, ins_p = S.shell_inserts(1), S.shell_inserts(-1)
    s8 = build("s-forearm-shells", old8, [
        (new(S.SHELL_OF[1], (0, 62, 0)) + nhw(ins_d, (0, 62, 0)), (0, 62, 0)),
        (new(S.SHELL_OF[-1], (0, -62, 0)) + nhw(ins_p, (0, -62, 0)), (0, -62, 0)),
        *each(S.ear_screws(), (0, 30, 0), start=(0, 96, 0)), *each(S.ear_nuts(), (0, -20, 0), start=(0, -84, 0))], view, fit=FULL)  # fmt: skip
    forearm_old = S.parts(spine + S.SHELLS) + S.hw(ins_d + ins_p + S.ear_screws() + S.ear_nuts())
    hand = S.PALM_SIDE + ["wrist_hand_mount", "wrist_ring", "wrist_base"]
    hand_hw = (S.ring_bearings() + S.wrist_dowels("pitch") + S.wrist_dowels("yaw") + S.mount_screws() + S.thumb_screws()
               + S.plate_bearings() + S.gear_axles())  # fmt: skip
    up = (0, 0, 44)
    s9 = build("s-forearm-wrist", forearm_old, [(S.parts(hand, "new", up) + nhw(hand_hw, up), up), *each(S.base_screws(), (0, 0, 16), start=(0, 0, 60))],
               V(48, 14), fit=FULL)  # fmt: skip
    first = S.MG90S_SLOTS[0][0].code
    roll = P.JOINT_BY_NAME["forearm_roll"]
    S_YAW_INSERTS = D.SCREWS["yaw_bracket"].count
    bay_gap = D.doc_num("assembly.md", r"a yaw bracket ([\d.]+) mm under the pitch servo's body")
    fork_gap = D.doc_num("assembly.md", r"the yaw servo ([\d.]+) mm from a fork's foot")
    rope_spare = D.doc_num("assembly.md", r"Leave (\d+) mm spare at each spool")
    # The liners in the open forearm: every route from cad/routes.py, on each face.
    inside = S.parts(spine, "ghost") + S.hw(S.mg90s() + S.wrist_servos(), "ghost") + S.parts(S.SPOOLS, "old")

    def liners(side: int) -> list[tuple]:
        marks = []
        for r in S.all_routes():
            if S.route_side(r) == side:
                marks += [route(S.forearm_run(r), "a" if S.is_inner(r) else "b"), route(r.bares[-1][1:], "k")]
        marks += [tag(S.T0[f"spool_{j.code}"][:3, 3] + (0, side * 12.0, 0), j.code) for j, (_, sd, _, _) in S.MG90S_SLOTS if sd == side]
        return marks

    lin_d = Fig("s-forearm-liners-dorsal", inside, V(90, 0), (90.0, 176.0), liners(1), max_scale=0.76, caption="<b>+Y face</b>, wrist end up.")
    lin_p = Fig("s-forearm-liners-palmar", inside, V(-90, 0), (90.0, 176.0), liners(-1), max_scale=0.76, caption="<b>-Y face</b>, wrist end up.")
    # The attic from the +X side: both faces' liners fanning out from the throat to the first combs.
    z_cut = min(z for sd, z in F.comb_rows()[:2]) - P.SPOOL_FLANGE_D / 2 - 4.0
    clip = lambda pts: pts[pts[:, 2] >= z_cut]  # noqa: E731
    attic_marks = [route(clip(S.forearm_run(r)), "a" if S.is_inner(r) else "b") for r in S.all_routes()]
    z_comb = F.row_comb_z(F.comb_rows()[0][1])
    attic_marks += [
        label((0.0, 0.0, F.THROAT_Z[1]), "throat", 8, -4),
        label((0.0, RT._lane(F.row_seats()[1], 0)[1], (F.Z_TOP + RT.attic_floor()) / 2), "attic", 8, -2),
        label((0.0, F.comb_base_y(1), z_comb[1]), "first comb,\n+Y face", 22, 12),
        label((0.0, -F.comb_base_y(1), F.row_comb_z(F.comb_rows()[1][1])[1]), "first comb,\n-Y face", -22, 12),
    ]
    near = [(m, T) for (m, T), (_, (_, _, _, z)) in zip(S.mg90s(), S.MG90S_SLOTS) if z >= z_cut]
    attic = Fig("s-forearm-attic", [S.sliced("forearm_spine", (0.0, 0.0, z_cut), (0.0, 0.0, 1.0))] + S.hw(near, "ghost"), V(0, 0), HALF, attic_marks,
                max_scale=1.5, caption="From the +X side, wrist end up, +Y face on the right. Solid: inner liners. Dashed: outer.")  # fmt: skip
    cw_codes = [j.code for j, (_, s, c, _) in S.MG90S_SLOTS if F.servo_spool_parity(s, c) == "cw"]
    ccw_codes = [j.code for j, (_, s, c, _) in S.MG90S_SLOTS if F.servo_spool_parity(s, c) == "ccw"]
    cw_csv, ccw_csv = ", ".join(cw_codes), ", ".join(ccw_codes)
    cw_short = "J" + "/".join(code[1:] for code in cw_codes)
    ccw_short = "J" + "/".join(code[1:] for code in ccw_codes)
    mg_tb = D.mg90s_turn_bounds()
    g0_flange_gap = P.SERVO_SPOOL_ANCHOR_Z_IN[0] - (F.SPOOL_GROOVE_Z[0] - P.SERVO_SPOOL_GROOVE_W / 2)
    return [
        Step(5, "Label the servos", f"Label each MG90S and its lead {first}–{S.MG90S_SLOTS[-1][0].code}, and the two wrist MG996R {wj[0].code} "
             f"and {wj[1].code}. The map shows which spine slot each one takes: {first} is nearest the wrist, and one slot stays empty.",
             "assembly 8.1, 8.3", printed=["forearm_spine"], extra=[("labels", "17")], fig=dorsal, more=[palmar], full=True),
        Step(5, "Centre every servo", f"Every servo that passed [[bench]] already sits at its centre, {D.SERVO_CENTRE_US} µs: the sweep ends "
             "there, and a shaft stays put with the power off. Do not turn one before its spool is on. If a shaft has been turned, put "
             f"that servo back on the bench rig ([[rig]]), on board {'AB'[roll.board]} channel {roll.channel}, and centre it with the line below.",
             "assembly 8.2", tools=["computer"], code=code_blocks("assembly.md", "## 8. Forearm")[0],
             code_note="In the Python session of [[rig]]. If you closed it, start it again and paste that step's helper."),
        Step(5, "MG90S into the spine", "Drop each MG90S through its cutout from its own face, so its tabs rest on that face, and fix it "
             f"with two self-tapping M2, ≤ {fmt(P.MG90S_TAB_SCREW_MAX_L)} mm under the head: measure the bag screws and use or cut ≤ {fmt(P.MG90S_TAB_SCREW_MAX_L)} mm ones. "
             "Note the intentional tab seats: J03/J04 sit in a 1.22 mm -Y recess (backed by a 1.22 mm +Y boss), J05/J06 sit on a 0.87 mm +Y riser pad, "
             "and J07–J15 sit on 0.40 mm outward riser pads so the yaw ropes clear every tab screw and every liner seat stays fully closed.",
             "assembly 8.3", hw=[("mg90s", D.N_SERVO["MG90S"])],
             extra=[("tab_screw", str(2 * D.N_SERVO["MG90S"]))], tools=["driver", "calipers", "cutters", "eyes"], fig=s3, full=True),
        Step(5, "Spools onto the MG90S", f"Ream the {fmt(P.SERVO_SPOOL_ANCHOR_BORE)} mm chordal bores by hand from the open-side crimper bay with a straight-shank DIN 338 HSS {fmt(P.SERVO_SPOOL_ANCHOR_BORE)} mm micro-drill (~30 mm wire drill; expose ≥ {fmt(P.SPOOL_REAM_MIN_EXPOSURE)} mm of the {fmt(P.SERVO_SPOOL_ANCHOR_BORE)} mm bit so Ø5–8 mm chucks clear the spool cap and rim — do not use 10 mm-flute 1/8\"-shank PCB carbide bits, which hit Groove 1's cap; stop advancing on Groove 0 as soon as the tip breaks into the groove, only {fmt(g0_flange_gap, 2)} mm above the bottom flange; the groove side is blocked by the spool flanges) if strings print tight. "
             f"Match each joint to its mirrored spool so every tendon enters forward tangentially: <code>servo_spool_cw</code> on {cw_csv} and "
             f"<code>servo_spool_ccw</code> on {ccw_csv}. Trim each single-arm horn to {fmt(P.MG90S_HORN_ARM_LEN)} mm from its centre, fit it in the spool's "
             "pocket (mark the horn-arm side on the rim with a paint pen), and clock each spool on its centred servo (wrist at 12 o'clock): on the +Y dorsal face, put "
             "CW horn arms at 9 o'clock (+X; bays at 1:30 G0 / 4:30 G1) and CCW horn arms at 3 o'clock (-X, rotated 180°; bays at 4:30 G0 / 1:30 G1, clear of overhead liners and P+); "
             "on the -Y palmar face, put both CW and CCW horn arms at 3 o'clock (+X; CW bays at 7:30 G0 / 10:30 G1, CCW bays at 4:30 G0 / 1:30 G1, clear of P-). Fix with the longer M2 socket-head screw from the BOM screw kit (per Stage 0).", "assembly 8.4",
             printed=["servo_spool_cw", "servo_spool_ccw"],
             show=[("servo_spool_cw", f"servo_spool_cw ({cw_short})", D.PRINTED["servo_spool_cw"].qty),
                   ("servo_spool_ccw", f"servo_spool_ccw ({ccw_short})", D.PRINTED["servo_spool_ccw"].qty)],
             extra=[("horn", str(D.N_SERVO["MG90S"])), ("horn_screw", str(D.N_SERVO["MG90S"])), ("paint_pen", "")], tools=["drills", "cutters", "hex"], fig=s4, full=True,
             checks=[Check("The horn's fit in the spool pocket has not been checked on hardware: the pocket is cut for a nominal "
                           f"{fmt(P.MG90S_HORN_HUB_D)} mm hub and a {fmt(P.MG90S_HORN_ARM_W)} mm wide arm. Try one before trimming the rest. "
                           f"Clocking absorbs ±9° inside every joint's [{mg_tb['win_lo']:+.1f}°, {mg_tb['win_hi']:+.1f}°] single-layer pass window; "
                           f"after winding one extra turn, verify ~{mg_tb['mid_lo']:.2f} / ~{mg_tb['mid_hi']:.2f} turns at mid-range "
                           f"({mg_tb['pure_lo']:.2f}–{mg_tb['pure_hi']:.2f} across the stroke, {mg_tb['trim_lo']:.2f}–{mg_tb['trim_hi']:.2f} with "
                           f"±{fmt(P.CAL_TRIM_LIMIT_DEG)}° trim; never &lt; ~1 turn or &gt; 2 passes) and re-index to the spline tooth nearest the clock mark if off.")]),
        Step(5, "Wrist servos into the spine", f"Drop {wj[0].code} through the large cutout that lies across the spine, from the +Y face, with "
             f"its shaft on the +X side. Put {wj[1].code} in from the +Y face too, shaft first, through the long cutout below it: it lies along "
             f"the forearm with its shaft at the hub end, and its gear tower comes through to the -Y face. Fix each by its tabs with four "
             f"{_screw_label('wrist_servo')}s and four M3 nuts on the -Y face.", "assembly 8.5, decisions M22",
             hw=[("mg996r", len(wj)), ("screw_wrist_servo", 4 * len(wj)), ("nut_m3", 4 * len(wj))], tools=["hex", "spanner"], fig=s5, full=True,
             checks=[Check(f"Not checked on hardware: the MG996R's fit in the cutout and its four tab holes. The spine's holes are "
                           f"{fmt(P.MG996R.hole_spacing)} mm apart along the tabs and {fmt(P.MG996R_HOLE_PITCH_W)} mm across. Hold a servo against "
                           "them before you fix it.")]),
        Step(5, "Wrist spools", f"Before fitting each wrist spool onto its servo, set a round horn in its pocket and drive four small screws from "
             f"the servo bag up from the horn's underside into the four blind {fmt(P.MG996R_HORN_SCREW_PILOT)} mm PETG pilots (stopping safely below the tapered cap). Clock each on its centred "
             f"spline (wrist at 12 o'clock): pitch spool ({fmt(D.PRINTED['wrist_pitch_spool'].bbox[0])} mm, {wj[0].code} on +Y) with outer bay at "
             "~12:35 (opening 8:55 radial) and diagonal bay at ~6:05 (opening 7:30); yaw spool "
             f"({fmt(D.PRINTED['wrist_yaw_spool'].bbox[0])} mm, taller, {wj[1].code} on -Y) with outer bay at ~12:20 (opening 8:50 ulnar) and "
             "diagonal bay at ~3:10 (opening 4:25 radial). Fix each with its longer M3 kit horn centre screw (per Stage 0).", "assembly 8.5",
             printed=["wrist_pitch_spool", "wrist_yaw_spool"],
             extra=[("round_horn", "2"), ("round_horn_screw", "8"), ("m3_horn_screw", "2")], tools=["driver", "hex"], fig=s6,
             checks=[Check(f"Not checked on hardware: the round horn in the spool pocket. The pocket is cut for a {fmt(P.MG996R_HORN_D)} mm horn, "
                           f"{fmt(P.MG996R_HORN_T)} mm thick, with screws on a {fmt(P.MG996R_HORN_SCREW_PCD)} mm circle. Dry-fit the horn with its four "
                           f"underside screws on the spline to confirm their heads clear the gear-tower boss in the {fmt(P.HORN_GAP)} mm gap (use flat/"
                           "countersunk heads or countersink the horn if pan heads rub); re-index on the spline if post-wind turns fall outside 1.1–1.9 passes.")]),
        Step(5, "Sheaves into their forks", f"The wrist ropes turn on four sheaves, each on a {fmt(P.BEARING_AXLE_D)} mm dowel through two "
             "cheeks, like a finger joint. Press two MF63ZZ into each double sheave, one from each side, flanges out, and one into each "
             f"single sheave. Set a double sheave between the cheeks of each crossover fork and press a dowel cut to {fmt(sheaves[0].dowel_length)} mm "
             "through the cheeks and the bearings. Set a single sheave in each yaw bracket, its bearing's flange towards the pedestal, the "
             "block whose foot sits on the spine, and its plain face towards the outer cheek's spacer boss, and press a "
             f"dowel cut to {fmt(sheaves[2].dowel_length)} mm through the outer cheek until it bottoms in the pedestal cheek's blind bore "
             "(flush with the outer cheek's face). Then press two M3 inserts into the foot of each yaw bracket.",
             "assembly 8.6, decisions M22", printed=["wrist_fork_palmar", "wrist_fork_dorsal", "wrist_yaw_bracket_radial", "wrist_yaw_bracket_ulnar",
                                                     "wrist_sheave_double", "wrist_sheave_single"],
             hw=[("bearing", sum(at.bearings for at in sheaves)), ("dowel3", len(sheaves)), ("insert_m3", S_YAW_INSERTS)],
             tools=["rotary", "press", "iron", "eyes"], fig=s_sheaves, more=[s_sheaves_yaw], full=True, key="sheaves",
             checks=[Check("Each sheave must spin freely on its dowel. Not checked on hardware: a printed sheave under a wrist rope's pull, "
                           f"{fmt(D.TENDONS['wrist_pitch'].tension_n)} N in pitch and {fmt(D.TENDONS['wrist_yaw'].tension_n)} N in yaw at stall.")]),
        Step(5, "Forks and brackets onto the spine", f"Screw each yaw bracket to the -Y face first, with two {_screw_label('yaw_bracket')}s "
             "from the +Y face: the radial bracket near the +X edge, the ulnar one near the -X edge, each with its wall, the bar over the "
             "sheave's rim, towards the wrist. Fitting the yaw brackets before the forks keeps both radial bracket screws clear for a hex key. "
             f"Then bolt the two crossover forks to the spine back to back below {wj[0].code}, the palmar fork on the "
             f"-Y face and the dorsal fork on the +Y face, with two {_screw_label('fork')}s from the +Y face and two M3 nuts. The round slot "
             f"through both feet lines up with the slot in the spine. Hold each fork nut while you tighten its screw.",
             "assembly 8.6, decisions M22", hw=[("screw_fork", D.SCREWS["fork"].count), ("nut_m3", D.SCREWS["fork"].count), ("screw_yaw_bracket", D.SCREWS["yaw_bracket"].count)],
             tools=["hex", "spanner"], fig=s_brackets, more=[s_holes], full=True,
             checks=[Check(f"Not checked on hardware: the gaps in this bay. On nominal servo sizes a yaw bracket is {bay_gap} mm under "
                           f"{wj[0].code}'s body and {wj[1].code} is {fork_gap} mm from a fork's foot. Before a rope goes in, check that nothing here touches.")]),
        Step(5, "Cut the liners", f"Every finger and thumb tendon runs in one {fmt(P.PTFE_TUBE_ID)} × {fmt(P.PTFE_TUBE_OD)} mm liner from the "
             f"hand to a seat beside its spool. Cut the {D.N_FINGER_TENDONS} liners to the lengths below and label each with its joint and "
             f"seat. A length is the liner's route in the CAD, {fmt(P.LINER_SLACK)} mm of slack for the wrist and {fmt(P.LINER_TRIM)} mm to trim "
             f"at the hand. Which tendon has which seat is fixed, and each joint's direction counts on it: {_seat_names()}.",
             "assembly 8.7, 9.5, decisions M21, E9", extra=[("liner", f"cut into {D.N_FINGER_TENDONS} lengths"), ("labels", f"for {D.N_FINGER_TENDONS} liners")],
             tools=["cutters"], table=_liner_table(), full=True,
             checks=[Check(f"Not checked on hardware: how tightly this liner bends. Bend an offcut round a {fmt(2 * P.LINER_BEND_RADIUS)} mm "
                           "former before you cut the rest. If it kinks, stop: the routes are drawn for that bend.")]),
        Step(5, "Liners into the row combs", "Push one end of each liner into its seat in the row comb above its spool, to the shoulder, "
             f"{fmt(P.LINER_SEAT_DEPTH)} mm in, and fix it with a drop of CA glue. The middle tower of a comb has the inner seats of its two "
             "spools; each outer tower has one outer seat. Lay an outer liner outside the spools nearer the wrist. Lay an inner liner down "
             "the middle: for a -X spool through the gates in the combs, for a +X spool over the combs and the spools. In the pictures a "
             "solid line is a liner to an inner seat, a dashed line a liner to an outer seat, and a thin line the bare rope from seat to spool.",
             "assembly 8.7, decisions M21", extra=[("ca", "")], tools=["gloves"], fig=lin_d, more=[lin_p], full=True, key="rowcombs"),
        Step(5, "Up through the attic and the throat", "Bring every liner up through the attic, the clear length between the first row "
             "and the wrist, and through the throat, the frame on the spine's wrist end. The table gives each liner's place in the throat, "
             f"and only the table: {_throat_rows()}. Let each liner find an easy curve, and do not pull one round a corner.",
             "assembly 8.7, decisions M21", fig=attic, table=_throat_table()),
        Step(5, "Wrist ropes round the sheaves", "These four ropes go in now: the yaw sheaves are under the shell once it is closed. Bring the "
             "wrist, with the hand on it, to the forearm's wrist end and push each rope down through its liner in the wrist base. The dorsal "
             f"pitch rope runs straight down the +Y face to the +X side of the {wj[0].code} spool, in the groove further from the servo. The "
             f"palmar pitch rope runs down the -Y face under {wj[0].code}'s body, round the palmar fork's sheave, through the slot in the spine, "
             "round the dorsal fork's sheave and up to the same side of the spool, in the groove nearer the servo. Each yaw rope runs down "
             f"the -Y face between the servo bodies and the shell, round its bracket's sheave and to the outer side of the {wj[1].code} spool: "
             f"the +X rope in the groove nearer the servo. Leave {rope_spare} mm spare at each spool and do not crimp.",
             "assembly 8.8, decisions M22", fig=rope_d, more=[rope_p], full=True, key="wristropes",
             checks=[Check("Not tried on hardware: leading these ropes with the hand hanging on them. Rest the hand on a block.")]),
        Step(5, "Servo leads", f"The {len(LD.forearm_codes())} forearm servo leads go in now, while the forearm is open. Each has a route "
             "drawn in <code>step/hand1.step</code> (<code>cad/leads.json</code>): open it and follow it. First make each lead the length "
             "its joint needs, from the table in <code>docs/wiring.md</code> section 3.4 at the lead length you measured in stage 0. At "
             f"175 mm, {_and(list(LD.extensions_needed(175.0)))} get a piece of extension lead spliced in; at 250 mm, "
             f"{_and(list(LD.extensions_needed(250.0)))}. A lead more than {fmt(P.LEAD_SPARE_MAX)} mm too long, the two MG996R leads "
             "among them, is shortened the same way rather than folded into the forearm. Make the three joints of a splice 15 mm apart, "
             "each sleeved in heat-shrink, and beep each wire through from plug to case. Then lay each lead along its route: those of "
             f"{_and([c for c, p in LD.exits().items() if p[1] < 0])} leave their servos on the -Y side and cross to the +Y face through "
             "the empty 16th MG90S slot. Tie leads that share a run together about every 40 mm and cut the tails flush; never tie one to "
             "a liner, round a spool or near a sheave. Leave every plug hanging out of the forearm's hub end for its junction board "
             "([[forearm-on]]).", "assembly 8.9, wiring 3.4, decisions E12",
             extra=[("extension", "as wiring 3.4's table gives"), ("ties", "about 20"), ("shrink", "3 sleeves a splice"), ("solder", "")],
             tools=["cutters", "strippers", "iron", "heatgun", "meter"], key="leads",
             checks=[Check("Not checked on hardware: the lead's exit on the servos you bought and how the leads lie in the forearm. A lead that "
                           "will not lie on its route without pulling on its servo or a liner is too short: lengthen it.")]),
        Step(5, "Inserts into the shells", "Each shell is two lengths. Press an M3 insert into each of the two bosses at the wrist end of "
             "each wrist-end length. The hub-end lengths have none: the roll hub's posts hold them.", "assembly 8.9", printed=list(S.SHELLS),
             hw=[("insert_m3", len(F.end_boss_xy()))], tools=["iron"], fig=s7),
        Step(5, "Close the shells", "The two lengths of a shell meet in a half lap, the wrist-end length's lip outside. Close the four "
             f"lengths over the spine, the liners and the wrist ropes. Fit eight {_screw_label('ear')}s through the ears, two rows on each "
             "length, and tighten them into M3 nuts in the palmar lengths' nut traps. Each shell has a window over every row of spools and "
             "one over its wrist spool: the tendons are wound and crimped through them.", "assembly 8.9",
             hw=[("screw_ear", 2 * len(P.SHELL_EAR_Z)), ("nut_m3", 2 * len(P.SHELL_EAR_Z))], tools=["hex"], fig=s8, full=True),
        Step(5, "Wrist onto the forearm", "Slide the wrist base down to the shells, taking up the wrist ropes' slack at the spools, and lead "
             "the liners' free ends through its bore, the ring and the wrist tunnel. Bolt the "
             f"wrist base to the distal end of the shells with four {_screw_label('base')}s. The throat stands inside the bore.",
             "assembly 8.10", hw=[("screw_base", P.WRIST_BASE_BOLT_N)], tools=["hex"], fig=s9, full=True, key="wrist-on",
             checks=[Check(f"Tilt the hand through pitch ±{fmt(wj[0].hi)}°: the ring's pitch sectors pass the spine's throat at "
                           f"{D.tight_spots()['ring_spine']:.2f} mm near full pitch and must not rub (the third and tightest moving gap at the wrist).")]),
    ]  # fmt: skip


def tendon_cuts() -> dict[str, list[tuple[str, int]]]:
    """Joint -> its two tendons as (name, length to cut in mm), from the CAD's routes. A finger or thumb tendon's name is
    the one cad.routes gives it; a wrist rope's is the face or side it runs on."""
    out = {j.name: [(RT.tendon_names(j.name)[i], tendon_cut(j.name, i)) for i in range(2)] for j in K.MG90S_JOINTS}
    for n in WB.ROPES:
        out.setdefault(WB.JOINT_OF[n], []).append((WRIST_ROPE_WORDS[n], wrist_rope_cut(n)))
    return out


def _tendon_table() -> str:
    rows = []
    cuts = tendon_cuts()
    groups = [(f, [j for j in P.JOINTS if j.name.startswith(f)]) for f in (*P.FINGER_NAMES, "thumb", "wrist")]
    for name, joints in groups:
        for j in joints:
            t = D.TENDONS[j.name]
            wrist = j.name in L.WRIST_JOINTS
            cut = "<br>".join(f"{who}: {mm}" for who, mm in cuts[j.name])
            rows.append(
                f"<tr><td>{j.code}</td><td>{j.name}</td><td style='white-space:nowrap'>{fmt(t.rope_mm)} mm</td><td>{'#2' if wrist else '#1'}</td>"
                f"<td style='white-space:nowrap'>{cut}</td><td>{fmt(t.tension_n)} N</td></tr>"
            )
    head = "<th>Joint</th><th>Name</th><th>Rope</th><th>Crimp</th><th>Cut its two tendons to, mm</th><th>At stall</th>"
    return two_tables(head, rows)


def _comb_table() -> str:
    """The palm comb's rows, as the CAD places them."""
    rows = "".join(f"<tr><td>{n}</td><td>{joint.replace('_', ' ')}</td><td>{tendon}</td></tr>" for n, (joint, tendon) in enumerate(COMB_ROWS, start=1))
    return f"<table class='t'><tr><th>Palm comb row, dorsal first</th><th>Joint</th><th>Tendon</th></tr>{rows}</table>"


def _cut_mm(r: RT.Route) -> int:
    """A liner's cut length, rounded up to 5 mm."""
    return int(-(-RT.liner_cut(r) // 5) * 5)


def _liner_table() -> str:
    """Each joint's two liners: where they end and how long to cut them, from cad/routes.py."""
    rows = []
    by_joint = {j.name: [r for r in S.all_routes() if r.joint == j.name] for j in K.MG90S_JOINTS}
    face_rows = {side: [z for sd, z in F.comb_rows() if sd == side] for side in (1, -1)}
    for j in K.MG90S_JOINTS:
        inner, outer = sorted(by_joint[j.name], key=lambda r: not S.is_inner(r))
        seat = F.joint_seats(j.name)[0]
        where = f"{'+Y' if seat.side > 0 else '-Y'} face, comb {face_rows[seat.side].index(seat.centre[1]) + 1}, {'+X' if seat.col > 0 else '-X'} spool"
        names = RT.tendon_names(j.name)
        rows.append(f"<tr><td>{j.code}</td><td>{where}</td><td>{names[0]}: {_cut_mm(inner)}</td><td>{names[1]}: {_cut_mm(outer)}</td></tr>")
    head = "<th>Joint</th><th>Its row comb, counted from the wrist</th><th>Inner seat: tendon, mm</th><th>Outer seat: tendon, mm</th>"
    return two_tables(head, rows)


def _seat_names() -> str:
    """What the liner table's tendon names mean, from the names cad.routes gives and where the CAD anchors them."""
    plus, ext, a = RT.tendon_names("index_mcp_abd")[0], RT.tendon_names("index_mcp_flex")[0], RT.tendon_names("thumb_cmc_rot")[0]
    side = "thumb" if TN.side(plus) > 0 else "little-finger"
    face = "dorsal" if TN.side(ext) > 0 else "palmar"
    return (f"<b>{plus}</b> is the abduction tendon anchored on the knuckle block's {side} side, <b>{ext}</b> is the tendon in a flex "
            f"pair's {face} channel, and <b>{a}</b> is the {P.JOINT_BY_NAME['thumb_cmc_rot'].code} rope in the drum's groove nearer the wrist")


def _throat_table() -> str:
    """Which liner takes which place in the throat, from THROAT_PLAN: each row of each face, from +X to -X."""
    code = {j.name: j.code for j in P.JOINTS}
    plan = RT.throat_plan()
    out = ""
    for side, face in ((1, "+Y"), (-1, "-Y")):
        places = F.throat_slots(side)
        who = {place: f"{code[joint]}{kind[0]}" for (joint, kind), (place, _) in plan.items() if F.joint_seats(joint)[0].side == side}
        start = 0
        for n, (_, count) in enumerate(P.THROAT_ROWS, start=1):
            cells = ", ".join(who.get(xy, "–") for xy in places[start : start + count])
            out += f"<tr><td>{face}</td><td>{n}</td><td>{cells}</td></tr>"
            start += count
    head = "<tr><th>Face</th><th>Row, from the spine</th><th>Liners from +X to -X (i: to an inner seat, o: to an outer seat)</th></tr>"
    return f"<table class='t'>{head}{out}</table>"


def throat_row_kinds() -> dict[tuple[int, int], Counter]:
    """(face, row from the spine) -> how many liners to inner and to outer seats THROAT_PLAN puts in that row of the throat."""
    out: dict[tuple[int, int], Counter] = {}
    for (joint, kind), (place, _) in RT.throat_plan().items():
        side = F.joint_seats(joint)[0].side
        at, start = F.throat_slots(side).index(place), 0
        for n, (_, count) in enumerate(P.THROAT_ROWS, start=1):
            if at < start + count:
                out.setdefault((side, n), Counter())[kind] += 1
                break
            start += count
    return out


def _throat_rows() -> str:
    """What is true of every face's rows in the throat, in words: which rows mix inner and outer liners and which hold one kind."""
    rows = throat_row_kinds()
    mixed = sorted({n for (_, n), c in rows.items() if len(c) > 1})
    single = {n: {k for (_, m), c in rows.items() if m == n for k in c} for n in sorted({n for _, n in rows} - set(mixed))}
    assert mixed and all(len(k) == 1 for k in single.values()), (mixed, single)
    words = f"row{'s' if len(mixed) > 1 else ''} {_and([str(n) for n in mixed])}, the row{'s' if len(mixed) > 1 else ''} nearest the spine, hold inner and outer liners mixed"
    for n, kinds in single.items():
        words += f", and row {n} holds only {next(iter(kinds))} ones"
    return words


def _yoke_check() -> list[Check]:
    walls = [w for w in S.yoke_bore_walls() if w > 0.0]
    if not walls:
        return []
    return [Check(f"Push a rope offcut through all four bores in the rotor's yoke before you route anything. In the STL {len(walls)} of them "
                  f"stop {fmt(max(walls), 1)} mm short of the hub's surface. A {fmt(P.TENDON_BORE)} mm drill turned by hand opens a printed bore.",
                  "cad/thumb.py cuts the yoke bores from 6 mm below the yoke; a ray down each bore in thumb_rotor.stl meets a closed end "
                  "on two of the four, so two thumb tendons cannot leave the yoke as printed")]  # fmt: skip


LEGEND = "Solid: the extensor of each pair (dorsal). Dashed: the flexor (palmar)."


def _tendons() -> list[Step]:
    f = DRAWN
    spare = D.doc_num("assembly.md", r"with (\d+) mm to spare")
    from_end = D.doc_num("assembly.md", r"about (\d+) mm from the end")
    liner_spare = D.doc_num("assembly.md", r"wrist straight, plus (\d+) mm")
    stretch = D.doc_num("assembly.md", r"stretches about (\d+) mm")
    turns = D.doc_num("assembly.md", r"wind it (\w+) turns")
    n_all = D.N_FINGER_TENDONS + D.N_WRIST_TENDONS
    # Finger: the six tendons in the finger and its knuckle block.
    t, kt = S.finger_tendons(f), S.knuckle_tendons(f)
    pre = np.linalg.inv(S.LINK0[f"{f}_knuckle"])
    tp = lambda pts: trimesh.transform_points(np.atleast_2d(pts), pre)  # noqa: E731
    ghost = S.parts(S.FINGER_PARTS[f], "ghost", pre=pre)
    marks = [route(tp(p), "a" if k == 0 else "b") for pair in (t["first"], t["second"], kt["abd"]) for k, p in enumerate(pair)]
    marks += [route(tp(p), "a" if k % 2 == 0 else "b") for k, p in enumerate(kt["window"])]
    j = {k: P.JOINT_BY_NAME[f"{f}_{k}"] for k in ("mcp_abd", "mcp_flex", "pip_flex")}
    marks += [
        label(tp(t["first"][0][0])[0], f"{j['mcp_flex'].code} anchors: proximal phalanx,\nx = +{fmt(P.TENDON_PAIR_X)} mm", 4, -16),
        label(tp(t["second"][0][0])[0], f"{j['pip_flex'].code} anchors: intermediate phalanx,\nx = -{fmt(P.TENDON_PAIR_X)} mm", -4, -14),
        label(tp(kt["abd"][0][0])[0], f"{j['mcp_abd'].code} anchors: knuckle block,\neither side of the pivot", 6, 20),
        label(tp(kt["window"][1][1])[0], f"{fmt(P.NEUTRAL_AXIS_GAP)} mm window on\nthe abduction axis", -10, 20),
        label(tp(kt["window"][0][2])[0], "to the palm", 8, -8),
    ]
    s1 = Fig("s-tendon-finger", ghost, V(28, 12, roll=-90), (186.0, 92.0), marks, max_scale=2.0, caption=LEGEND)
    # Thumb.
    tt = S.finger_tendons("thumb")
    yb = S.yoke_bores()
    thumb_parts = ["thumb_base", "thumb_pinion", "thumb_rotor", *S.THUMB_CHAIN]
    rot = S.thumb_rot_routes()
    drum = [r.wraps[0][-49:] for r in rot]  # the last turn of each rope on the drum
    tj = {k: P.JOINT_BY_NAME[f"thumb_{k}"] for k in ("cmc_rot", "cmc_abd", "mcp_flex")}
    marks = [route(p, "a" if k == 0 else "b") for pair in (tt["first"], tt["second"]) for k, p in enumerate(pair)]
    marks += [route(p, "k") for p in yb] + [route(c, "a" if k == 0 else "b") for k, c in enumerate(drum)]
    marks += [
        label(tt["first"][0][0], f"{tj['cmc_abd'].code} anchors:\nmetacarpal", 10, -10),
        label(tt["second"][0][0], f"{tj['mcp_flex'].code} anchors:\nproximal", 10, -8),
        label(drum[0][12], f"{tj['cmc_rot'].code} drum:\ntwo grooves", -10, 10),
        label(yb[0][1], "yoke bores", 10, 10),
    ]
    s2 = Fig("s-tendon-thumb", S.parts(thumb_parts, "ghost"), V(-64, 14), (112.0, 96.0), marks, max_scale=1.7, caption=LEGEND)
    # Thumb rotation: from the drum, straight into the two seats in the palm's floor, then one turn into the wrist tunnel.
    in_palm = [S.palm_run(r) for r in rot]
    marks = [route(pts, "a" if k == 0 else "b") for k, r in enumerate(rot) for pts in (r.wraps[0][-49:], r.bares[0], in_palm[k])]
    marks += [
        label(rot[1].wraps[0][-13], f"{tj['cmc_rot'].code} drum", 8, 12),
        label(rot[0].bares[0][-1], "upright seat: the groove\nnearer the wrist", 16, 14),
        label(rot[1].bares[0][-1], "leaning seat:\nthe far groove", -14, -30),
        label(in_palm[1][len(in_palm[1]) // 2], f"one quarter turn each,\n{fmt(P.LINER_BEND_RADIUS)} mm radius or more", 24, 16),
        label(in_palm[0][-1], "down the\nwrist tunnel", 18, -12),
    ]
    cut = S.sliced("palm", (0.0, 0.0, max(z for _, _, z in S.drum_grooves()) + 6.0), (0.0, 0.0, -1.0))
    s_rot = Fig("s-tendon-rot", [cut] + S.parts(["thumb_base", "thumb_pinion"]), V(168, -14, up="y"), HALF, marks, max_scale=2.6,
                caption="Seen from the wrist, back of the hand up, the palm cut away past the drum. Solid: the rope in the drum's groove nearer the wrist. Dashed: the other.")  # fmt: skip
    # Wrist pitch and yaw.
    pt, yt = S.pitch_tendons(), S.yaw_tendons()
    wrist_parts = ["wrist_base", "wrist_ring", "wrist_hand_mount"]
    px, py = P.WRIST_PITCH_ANCHOR_X, W.SECTOR_R
    marks = [route(p, "a" if k == 0 else "b") for k, p in enumerate(pt)]
    marks += [
        label(pt[0][0], f"flat lug face\n({P.WRIST_WASHER_STACK}× washers + crimp)", 12, -10),
        label(pt[0][7], f"groove on the sector,\n{fmt(py)} mm arm", 16, -2),
        label(pt[0][-2], f"liner hole in the base,\n{fmt(px)} mm towards +X and\n{fmt(py)} mm either side of\nthe forearm's axis", 14, 8),
    ]
    s3 = Fig("s-tendon-pitch", S.parts(wrist_parts[:2], "ghost"), V(22, 16), HALF, marks, max_scale=1.5,
             caption="Solid: the +Y tendon (extension). Dashed: the -Y tendon (flexion).")  # fmt: skip
    ex = P.WRIST_YAW_EYELET_X
    marks = [route(p, "a" if k == 0 else "b") for k, p in enumerate(yt)]
    marks += [
        label(yt[0][0], "crimp pocket on\nthe ear", -12, -12),
        label(yt[0][3], "eyelet lug,\non the pitch axis", -14, 4),
        label(yt[0][-1], f"liner up through the\nbase hole under the lug,\n{fmt(ex)} mm from the forearm's\naxis, ending inside the lug", -12, 6),
    ]
    s4 = Fig("s-tendon-yaw", S.parts(wrist_parts, "ghost"), V(76, 12), HALF, marks, max_scale=1.5,
             caption="Solid: the +X tendon (radial). Dashed: the -X tendon (ulnar).")  # fmt: skip
    # A spool's two grooves and seats.
    M, circles, seats = S.spool_grooves(j["mcp_flex"].name)
    pre = np.linalg.inv(M)
    tp = lambda pts: trimesh.transform_points(np.atleast_2d(pts), pre)  # noqa: E731
    marks = [route(tp(c), "a" if k == 0 else "b") for k, c in enumerate(circles)]
    marks += [label(tp(seats[0])[0], "crimp seat", 4, 18), label(tp(seats[1])[0], "crimp seat", -4, -18)]
    sp = f"spool_{j['mcp_flex'].code}"
    s5 = Fig("s-tendon-spool", S.parts([sp], "ghost", pre=pre), V(40, 32), (68.0, 80.0), marks, max_scale=2.4,
             caption="<b>A spool</b>, its servo below. Solid: the groove nearer the servo, for the rope from the inner seat. Dashed: the other "
             "groove, for the rope from the outer seat. Each groove has its own crimp seat.")  # fmt: skip
    # Forearm: which spool is which, seen from each face, with the wrist end up.
    old = S.parts(["forearm_spine"], "ghost") + S.hw(S.mg90s() + S.wrist_servos(), "ghost") + S.parts(S.SPOOLS, "old")
    notch = [np.array([(sx * ex, 0, F.Z_TOP + 4), (sx * ex, 0, F.Z_TOP - P.WRIST_YAW_NOTCH_DEPTH)]) for sx in (1, -1)]

    def face(side: int) -> list[tuple]:
        marks = [tag(S.T0[f"spool_{jj.code}"][:3, 3], jj.code) for jj, (_, s, _, _) in S.MG90S_SLOTS if s == side]
        own = P.JOINT_BY_NAME["wrist_pitch" if side > 0 else "wrist_yaw"].code  # the pitch spool is on the +Y face, the yaw spool on the -Y face (decisions M22)
        marks.append(tag(S.T0[f"spool_{own}"][:3, 3], own))
        return marks + [route(p, "a") for p in notch] + ([label(notch[1][0], "yaw liner\nnotches", 6, -3)] if side > 0 else [])

    s6 = Fig("s-tendon-forearm-dorsal", old, V(90, 0), (55.0, 88.0), face(1), max_scale=0.72, caption="<b>+Y face</b>, wrist end up")
    s6b = Fig("s-tendon-forearm-palmar", old, V(-90, 0), (55.0, 88.0), face(-1), max_scale=0.72, caption="<b>-Y face</b>, wrist end up")
    # The palm's liner comb and thenar port, and the springs' runs.
    cz0, _ = comb_z()
    seats = liner_seats()
    top = max(y for _, y in seats.values())
    px, pz = P.THENAR_PORT_XZ
    palm_ghost = S.parts(["palm"], "ghost")
    ends = (P.FINGER_NAMES[0], P.FINGER_NAMES[-1])
    marks = [tag((x, top + 8.0, cz0), f[0].upper()) for (f, jn, tn), (x, y) in seats.items() if (jn, tn) == COMB_ROWS[0] and f in ends]
    marks += [label((max(x for x, _ in seats.values()) + 3.0, top, cz0), "liner comb: a column per finger,\nindex (I) to pinky (P)", -30, 26),
              label((px, -S.HT + P.PALM_CAVITY_FLOOR, pz), "thenar port for\nthe thumb's liners", 14, -14)]  # fmt: skip
    s_comb = Fig("s-tendon-comb", palm_ghost, V_DORSAL, HALF, marks)
    spans = [route(S.gimbal_span(r), "a" if S.route_side(r) > 0 else "b") for r in S.all_routes()]
    spans += [
        label((0.0, 0.0, RT.TUNNEL_EXIT_Z), "out of the\nwrist tunnel", -16, -8),
        label((F.throat_slots(1)[0][0], F.throat_slots(1)[0][1], F.THROAT_Z[1]), "into the throat, on the\nside away from the thumb", 18, 6),
    ]
    s_gimbal = Fig("s-tendon-gimbal", S.parts(wrist_parts, "ghost"), V(118, 14), HALF, spans, max_scale=1.6,
                   caption="Solid: liners bound for the +Y face of the spine. Dashed: for the -Y face.")  # fmt: skip
    runs = [np.array(L.palm_rope(g, "mcp_flex", "extensor")) for g in P.FINGER_NAMES]
    marks = [route(r, "a") for r in runs]
    marks += [label((runs[0][0] + runs[0][1]) / 2, "spring on each\nMCP extensor", 26, -12), label(runs[-1][0], "liner comb", -14, 10)]
    s_spring = Fig("s-tendon-springs", palm_ghost, V_DORSAL, HALF, marks)
    tens = D.TENDONS
    metres = sum(mm for j in K.MG90S_JOINTS for _, mm in tendon_cuts()[j.name]) / 1000
    tail = fmt(P.WRIST_LINER_TAIL)
    j13_tb = D.j13_pinion_turn_bounds()
    return [
        Step(6, "Cut the tendons", f"There are {n_all} tendons: two per joint, both from that joint's spool. Cut the {D.N_FINGER_TENDONS} "
             f"finger and thumb tendons from the {fmt(P.TENDON_WIRE_DIAMETER)} mm rope to the lengths in the table, {fmt(metres, 1)} m in "
             f"all, and label each. A length is the tendon's run in the CAD from its anchor to its spool, {_turns()[0]} turns on the spool "
             f"and {spare} mm to spare. The four wrist tendons are {fmt(P.WRIST_TENDON_WIRE_DIAMETER)} mm rope: they were cut in "
             "[[yaw-anchors]] and [[wrist-pitch]] and are already in ([[wristropes]]).",
             "assembly 9.1, decisions M21", extra=[("rope05", f"cut into {D.N_FINGER_TENDONS} lengths"), ("labels", f"for {D.N_FINGER_TENDONS} tendons")],
             tools=["cutters", "eyes"], table=_tendon_table(), full=True),
        Step(6, "Anchor and route the finger tendons", f"Thread a #1 tube onto one end of each tendon, squeeze it flat about {from_end} mm "
             f"from the end, trim the wire tail flush (≤ {fmt(P.FERRULE_TAIL_MAX_MM)} mm past the crimp so crimp plus tail sit recessed inside the {fmt(P.FERRULE_POCKET_DEPTH)} mm ferrule pocket and clear the intermediate phalanx at full PIP flexion), seat it in its pre-reamed ferrule seat and run the rope back through its channel. The four flex tendons pass the knuckle "
             "block's window.", "assembly 9.2, 9.3", hw=[("crimp1", 6)], tools=["crimper", "cutters", "eyes"], fig=s1, repeat=4, full=True),
        Step(6, "Thumb tendons", f"Anchor {tj['cmc_abd'].code} in the metacarpal and {tj['mcp_flex'].code} in the proximal phalanx, as for a "
             f"finger (trim each wire tail flush, ≤ {fmt(P.FERRULE_TAIL_MAX_MM)} mm past the #1 crimp inside its {fmt(P.FERRULE_POCKET_DEPTH)} mm pocket), and run them back through the rotor's yoke. The {tj['cmc_rot'].code} pair anchors on the pinion's drum ([[rot-liners]]).",
             "assembly 9, decisions M12", hw=[("crimp1", 4)], tools=["crimper", "cutters", "eyes"], fig=s2, checks=_yoke_check()),
        Step(6, f"Thumb rotation tendons ({tj['cmc_rot'].code})", f"Turn both {tj['cmc_rot'].code} liners ([[wrist-on]], R ≥ {fmt(P.LINER_BEND_RADIUS)} mm) into the palm-floor boss. Trim each with {liner_spare} mm spare, seat {fmt(P.LINER_SEAT_DEPTH)} mm with CA glue. Because <code>thumb_rotor</code>'s {P.THUMB_DRIVEN_TEETH}T gear overhangs the drum {fmt(j13_tb['overhang'])} mm (blocking pinion at {fmt(P.THUMB_STACK_GAP)} mm), lift <code>thumb_rotor</code> + thumb first (or both gears), then lift <code>thumb_pinion</code>. Feed each {fmt(P.TENDON_WIRE_DIAMETER)} mm wire through its pre-reamed {fmt(P.SERVO_SPOOL_ANCHOR_BORE)} mm bore out the underside pocket, crimp #1 flat in open air ({from_end} mm from end, trim flush ≤ {fmt(P.FERRULE_TAIL_MAX_MM)} mm so stub clears pocket wall) and pull home. Re-seat <code>thumb_pinion</code> and wind one full extra turn per groove (~{j13_tb['mid_turns']:.1f} turns, ≤ 2 passes) before lowering <code>thumb_rotor</code>: clock the {j13_tb['mouth_arc']}° bore-mouth pair palmar/radial (-Y/+X) and {j13_tb['blank_arc']}° blank arc dorsal/ulnar (+Y/-X; pockets +X/+Y wrist groove, -X/-Y gear groove). Lower <code>thumb_rotor</code> into mesh at {fmt(j13_tb['mid_j13'])}° ({j13_tb['t_lo']:.2f}–{j13_tb['t_hi']:.2f} with ±{fmt(P.CAL_TRIM_LIMIT_DEG)}° trim, {j13_tb['half_lo']:.2f}–{j13_tb['half_hi']:.2f} over ±{fmt(j13_tb['half_tooth'], 2)}°, inside {j13_tb['lo_floor']:.3f}–{j13_tb['hi_ceil']:.2f}), then lead free ends up: wrist groove via ulnar side to upright seat; other via dorsal side to leaning seat.",
             "assembly 9.3, 9.4, decisions M20", hw=[("crimp1", 2)], extra=[("ca", "")], tools=["crimper", "cutters", "eyes", "gloves"], fig=s_rot, key="rot-liners"),
        Step(6, "Liners into the hand", "The liners already end in the forearm ([[rowcombs]]), and their free ends already come up through "
             f"the ring and the wrist tunnel ([[wrist-on]]). The two {tj['cmc_rot'].code} liners are in ([[rot-liners]]); these are the other "
             f"{D.N_FINGER_TENDONS - 2}. A finger's liners end in the palm's comb. The four "
             f"{tj['cmc_abd'].code} and {tj['mcp_flex'].code} liners go down through the thenar port, loop once beside the turret and end in the "
             f"thumb rotor's seats. Trim each to reach its seat with the wrist straight, plus {liner_spare} mm. Push the end in to its shoulder, "
             f"{fmt(P.LINER_SEAT_DEPTH)} mm, and fix it with a drop of CA glue.", "assembly 9.3, decisions M16, M21",
             extra=[("ca", "")], tools=["cutters", "gloves"], fig=s_gimbal, more=[s_comb], table=_comb_table(),
             checks=[Check("Move the wrist through its whole pitch and yaw by hand. No liner may pull tight or catch on the ring.")]),
        Step(6, "Wrist pitch tendons (J16)", f"Cut the two pitch ropes from the {fmt(P.WRIST_TENDON_WIRE_DIAMETER)} mm rope: "
             f"{_wrist_cuts('wrist_pitch')}. Cut two liners {_wrist_liner_cut('wrist_pitch')} mm long and glue one into each pitch liner hole "
             f"in the wrist base, its top flush with the flange's top face: it then ends {tail} mm below the flange. The hole leans the way "
             f"the rope will run down the forearm. Thread {P.WRIST_WASHER_STACK} stacked {fmt(P.WRIST_WASHER_ID)} × {fmt(P.WRIST_WASHER_OD)} × {fmt(P.WRIST_WASHER_EACH_T)} mm No. 0 316 SS backing washers ({fmt(P.WRIST_WASHER_T)} mm pair) onto one end of each rope. Squeeze a #2 tube flat on one end of each rope against the washers, trim the {fmt(P.WRIST_TENDON_WIRE_DIAMETER)} mm wire tail flush (≤ {P.WRIST_PITCH_STUB_MAX_MM:.1f} mm past the crimp so it clears the hand mount across full pitch and yaw), push the free end through the bore in "
             "its sector's anchor lug from the flat face so the washer pair seats squarely, lay the rope in the sector's "
             "groove and take it down through the ring's slot into its liner.", "assembly 9 (pitch), decisions M22", hw=[("crimp2", 2), ("washer_wrist", 2 * P.WRIST_WASHER_STACK)],
             extra=[("rope08", "2 more lengths"), ("liner_wrist", "2 lengths"), ("ca", "")], tools=["cutters", "crimper", "eyes", "gloves"],
             fig=s3, key="wrist-pitch",
             checks=[Check(f"These tendons pull {fmt(tens['wrist_pitch'].tension_n)} N at stall. Fit them only after the pull test of [[pull]] "
                           "has passed.")]),
        Step(6, "Wrist yaw tendons (J17)", f"Cut two liners {_wrist_liner_cut('wrist_yaw')} mm long. Push one up through each yaw liner hole in "
             f"the wrist base, under an eyelet lug, until it ends inside the lug with {tail} mm left below the flange, and fix it with a drop "
             "of CA glue. The hole leans the way the rope does. Then take each yaw rope down through the eyelet lug on the pitch cheek "
             "below its ear and on down its liner.", "assembly 9 (yaw), decisions M22",
             extra=[("liner_wrist", "2 lengths"), ("ca", "")], tools=["cutters", "gloves"], fig=s4, key="wrist-yaw"),
        Step(6, "Onto the spools", "Push each rope down its liner until it comes out of the liner's seat beside its spool. The rope from an "
             "inner seat goes in the groove nearer the servo, round the side of the spool that faces the middle of the forearm; the rope "
             f"from an outer seat goes in the other groove, round the spool's outer side. Through the shell's windows, wind each {turns} turns "
             f"(one full extra turn past the anchor — at most two side-by-side passes in the {fmt(P.SERVO_SPOOL_GROOVE_W)} mm groove), push its end up "
             f"through the angled {fmt(P.SERVO_SPOOL_ANCHOR_BORE)} mm forward-tangent chordal bore out its bore-normal bearing wall into the open-side crimper bay (stepped C-cap), and thread its second "
             "#1 crimp tube onto the wire. Leave that crimp loose until calibration. The four wrist ropes are already at their spools ([[wristropes]]): "
             f"wind each pitch rope round its groove through the dorsal shell's last window (one full extra turn in the {fmt(P.WRIST_SPOOL_GROOVE_W, 2)} mm groove, up to two side-by-side passes across the stroke, never a third pass), push its straight end "
             f"through the angled {fmt(P.WRIST_TENDON_BORE)} mm chordal bore into the open-top crimp bay, drop a stacked pair of {P.WRIST_WASHER_STACK} No. 0 316 SS backing washers ({fmt(P.WRIST_WASHER_T)} mm pair) into the bay's perpendicular washer pocket over the wire, and thread a #2 crimp tube onto it; "
             f"do the same for each yaw rope through the palmar shell's window, winding one full extra turn round its {fmt(P.WRIST_SPOOL_GROOVE_W, 2)} mm groove, dropping its stacked washer pair into the perpendicular pocket and threading a #2 tube. Leave those crimps loose too.",
             "assembly 9 (down the forearm), 9.5, decisions M4, M21, M22",
             hw=[("crimp1", D.N_FINGER_TENDONS), ("crimp2", D.N_WRIST_TENDONS), ("washer_wrist", P.WRIST_WASHER_STACK * D.N_WRIST_TENDONS)], tools=["crimper"],
             fig=s6, more=[s6b, s5], full=True),
        Step(6, "Backlash springs", f"Fit one {P.SPRING_PART} spring, {fmt(P.SPRING_OD, 2)} mm across and {fmt(P.SPRING_FREE_LENGTH)} mm long, "
             "in series with each finger's MCP extensor, in the palm, on the straight run between the liner comb and the knuckle block, before "
             "closing the spool crimps in calibration. Cut the tendon there, pass each end through one of the spring's end loops and back, and "
             "close each rope loop with a #2 crimp tube. Leave slack at the spool end so the spring sits mid-span in the palm cavity with ~1–2 mm "
             f"of preload when taut. It stretches about {stretch} mm under a firm pull and takes up backlash. Never stretch it more than "
             f"{fmt(P.SPRING_MAX_DEFLECTION, 2)} mm.", "assembly 9.6, decisions M19", hw=[("spring", 1), ("crimp2", 2)],
             tools=["crimper", "cutters", "eyes"], repeat=4, fig=s_spring),
    ]  # fmt: skip


def _firm() -> str:
    """The docs' fallback for a builder with no torque driver (assembly section 3), with a small first letter."""
    words = re.search(r"Without a torque driver, [^.]+", D.doc("assembly.md")).group(0)
    return words[0].lower() + words[1:]


def _roll_base() -> list[Step]:
    cup = V(52, 40)
    bolted = S.parts(["roll_base"]) + S.hw(S.bench_screws())
    s1 = build("s-roll-servo", bolted, [*each(S.post_inserts(), (0, 0, 18), start=(0, 0, 60)),
               (nhw([(solids.roll_servo(), S.I4)], (0, 0, 84)), (0, 0, 30)), *each(S.roll_servo_screws(), (0, 0, 18), start=(0, 0, 118))],
               cup, fit=(90.0, 72.0), max_scale=1.0)  # fmt: skip
    base_old = bolted + S.hw(S.post_inserts() + [(solids.roll_servo(), S.I4)] + S.roll_servo_screws())
    drop = (0, 0, 40)
    s2 = build("s-roll-ring", base_old, [(new(["roll_coil_floor"], drop), drop)], cup, fit=(90.0, 72.0), max_scale=1.0)
    wired = base_old + S.parts(["roll_coil_floor"])
    up = (0, 0, 34)
    s3 = build("s-roll-hub", wired, [(new(["roll_hub"], up) + nhw(S.hub_inserts(), up), up)], cup, fit=HALF, max_scale=1.0,
               marks=[label((0, 0, F.Z_END + 34), "horn's centre screw:\nfrom above, now", 16, -12),
                      label(S.hub_inserts()[0][1][:3, 3] + up, "post, with\nits insert", 16, 6)])  # fmt: skip
    everything = [i.name for i in K.INSTANCES if i.name not in ("roll_base", "roll_hub", "roll_coil_floor")]
    lift = (0, 0, 70)
    screws = [(nhw([(mesh, T)], T[:3, 2] * 26.0), T[:3, 2] * 26.0) for mesh, T in S.hub_screws()]
    s4 = build("s-roll-lower", wired + S.parts(["roll_hub"]) + S.hw(S.hub_inserts()), [(S.parts(everything, "new", lift), lift), *screws],
               V(52, 16), fit=(186.0, 188.0))  # fmt: skip
    n_post, n_hub = len(F.roll_servo_holes()), len(F.boss_angles())
    slack = D.doc_num("wiring.md", r"leave at least (\d+) mm of slack")
    protrude = D.SCREWS["bench"].length - P.ROLL_BASE_FLOOR - P.BENCH_BOARD_T
    return [
        Step(7, "Bolt the base down", f"Mark the empty roll base's four floor holes (square pattern at r = {fmt(P.BASE_MOUNT_R)} mm, "
             f"clear of the {len(P.ROLL_COIL_LEDGE_ANGLES)} floor-ring ledges) on a {fmt(P.BENCH_BOARD_T)} mm bench board, drill them to clear an M4 screw, "
             f"and bolt the base down with four {_screw_label('bench')}s and nuts through its floor before the servo, floor ring or clock spring goes in. "
             f"Stick four {fmt(P.BENCH_FOOT_H)} mm rubber bumper feet under the board's corners so the {fmt(protrude)} mm underside M4 nuts and screw tips "
             f"clear the workbench by {fmt(P.BENCH_FOOT_H - protrude)} mm.",
             "assembly 10.1", printed=["roll_base"],
             hw=[("screw_bench", len(P.BASE_MOUNT_ANGLES)), ("nut_m4", len(P.BASE_MOUNT_ANGLES))],
             extra=[("board", "1"), ("bench_feet", "4"), ("labels", "")], tools=["drill", "hex", "spanner"], key="roll-base"),
        Step(7, "Roll servo, floor ring and clock spring", f"Press an M3 insert into each tab post, stand the MG996R between the posts with its shaft "
             f"on the roll axis and fix it with four {_screw_label('roll_servo')}s. Lay the floor ring on its {len(P.ROLL_COIL_LEDGE_ANGLES)} ledges over "
             "the tab screws. Cut and feed the forearm supply pair, 16 AWG red and black twisted together, in through the base's cable hole, under the ring "
             f"and up beside the servo, with at least {slack} mm of slack inside the base. Wind the band of [[ribbon]] {fmt(P.RIBBON_SPRING_TURNS, 2)} turns "
             "on the ring, its lower lead out through the slot in the wall and its upper lead left free.", "assembly 10.2, 10.3, wiring 3.2, 3.4",
             printed=["roll_coil_floor"], hw=[("insert_m3", n_post), ("mg996r", 1), ("screw_roll_servo", n_post)], extra=[("wire16", "")],
             tools=["iron", "hex", "cutters"], fig=s1, more=[s2], full=True, key="coil",
             checks=[Check(f"Not checked on hardware: the MG996R's tab holes. The posts' inserts are {fmt(P.MG996R.hole_spacing)} mm apart "
                           f"along the tabs and {fmt(P.MG996R_HOLE_PITCH_W)} mm across. Hold your servo over the posts before you press the inserts.")]),
        Step(7, "Wire the bench board", "Stick the Pico, both boards and the two lever connectors onto the bench board beside the bolted base with foam tape, "
             "and move the wiring of [[wire-first]] to [[wire-last]], first done on the bench for [[rig]], onto it. Lay the supply where [[supply]] says. "
             "Strip the supply pair's lower ends, put them into the lever connectors and push the band's lower lead onto the boards' PWM pins as [[ribbon]] says, "
             "then do the meter checks again ([[wire-last]]).", "assembly 10.4, wiring 3, 3.3, 4",
             extra=[("tape", "")], tools=["driver", "strippers", "meter", "computer"], key="base-wiring"),
        Step(7, "Hub onto the roll servo", f"Before fitting the hub onto the servo spline, set the round horn in the hub's pocket and drive four "
             f"small screws from the servo bag up from the horn's underside into the four {fmt(P.MG996R_HORN_SCREW_PILOT)} mm PETG pilots, and press "
             "an M3 insert into each post from outside. With the servo centred, feed the band's upper lead up through the "
             "hub's slot and the supply pair through its two power holes, fit the hub on the servo's spline and fit the longer M3 kit horn centre screw (per Stage 0) "
             "from above.", "assembly 10.5, decisions M17, E10",
             printed=["roll_hub"], hw=[("insert_m3", n_hub)],
             extra=[("round_horn", "1"), ("round_horn_screw", "4"), ("m3_horn_screw", "1")], tools=["iron", "driver", "hex"], fig=s3, key="hub",
             checks=[Check(f"Not checked on hardware: the round horn in the hub's pocket. The pocket is cut for a {fmt(P.MG996R_HORN_D)} mm "
                           f"horn, {fmt(P.MG996R_HORN_T)} mm thick, with screws on a {fmt(P.MG996R_HORN_SCREW_PCD)} mm circle. Dry-fit the horn with its "
                           f"four underside screws on the spline to confirm their heads clear the gear-tower boss in the {fmt(P.HORN_GAP)} mm gap (use "
                           "flat/countersunk heads or countersink the horn if pan heads rub).")]),
        Step(7, "Forearm onto the hub", "Hold the forearm just above the hub and reach into its open lower end. Solder the supply "
             "pair, its two spliced branches and the band's upper lead to the boards of [[junction]] as <code>docs/wiring.md</code> section 3.4 "
             "steps 2–5 give it: bared 16 AWG along each power strip (red middle, black inboard), conductors 14–17 to the radial board. "
             "Read above 1 kΩ from +V to ground on each board, tape both boards to the spine, copper side down, and plug "
             f"the {L.N_FOREARM_SERVOS} servo leads on, signal wire outboard. Lower the forearm over the hub's four posts and fix it with "
             f"four {_screw_label('hub')}s, one through each shell wall into a post, tightened to {fmt(D.INSERT_TORQUE_NM, 2)} N·m: {_firm()}.",
             "assembly 10.6, 3, wiring 3.4", hw=[("screw_hub", n_hub)], extra=[("tape", ""), ("solder", "")],
             tools=["hex", "iron", "cutters", "strippers", "meter"],
             fig=s4, full=True, key="forearm-on"),
    ]  # fmt: skip


def _wiring() -> list[Step]:
    flash = code_blocks("README.md", "### 3. Firmware")[0]
    cut = D.doc_num("wiring.md", r"Cut a (\d+) cm length off")
    width = D.doc_num("wiring.md", r"peel two (\d+)-conductor bands")
    lower = D.doc_num("wiring.md", r"about (\d+) mm of lower lead")
    upper = D.doc_num("wiring.md", r"about (\d+) mm of upper lead")
    near = D.doc_num("wiring.md", r"within (\d+) mm of the terminal")
    n_logic = len(D.md_table("wiring.md", "### Pico to both PCA9685 boards")) - 1  # one wire a row of the pin map
    n_fore = L.N_FOREARM_SERVOS
    first = P.RIBBON_LAYER_CONDUCTORS  # one header column per ribbon layer
    return [
        Step(7, "Set board B's address", f"Bridge the A0 solder jumper on one PCA9685 with a small blob of solder. That board is B, "
             f"0x{P.PCA9685_ADDRESSES[1]:02X}. Leave board A's jumpers open, 0x{P.PCA9685_ADDRESSES[0]:02X}.", "wiring 2",
             hw=[("pca9685", len(P.PCA9685_ADDRESSES))], extra=[("solder", "")], tools=["iron"], key="wire-first"),
        Step(7, "Logic wiring", f"Cut {2 * n_logic + 3} lengths of hookup wire. Wire {n_logic} from the Pico to board A's logic header as in the "
             f"pin map, and chain board B from board A's second header with {n_logic} more, pin for pin. Solder one 1 kΩ pull-up from the OE line to 3V3 "
             "near the Pico. With the last three: a stub of at most 30 mm from the +V lever connector to one 10 kΩ resistor, sleeved in heat-shrink; "
             "a wire from that resistor's other end to GP26 (pin 31); and the Pico's own ground, GND (pin 28) to the ground lever connector. "
             "Solder the second 10 kΩ straight across GP26 and AGND (pin 33).",
             "wiring 2", hw=[("pico", 1)], extra=[("hookup", f"{2 * n_logic + 3} short lengths"), ("resistor", "1"), ("resistor10k", "2"),
             ("shrink", ""), ("solder", "")], tools=["cutters", "iron", "heatgun", "strippers"]),
        Step(7, "Mains and the supply", f"With the cord unplugged, snip any pre-tinned tips off the three 18 AWG mains pigtails (L, N, earth), "
             "strip fresh copper, crimp a red 22–16 AWG #6 fork terminal onto each (do not tin ends under screw clamps), wire L, N and earth, and "
             f"fit the terminal cover. Set the 115/230 V input switch to your mains. Lay the supply flat on the bench, {fmt(P.PSU_BENCH_GAP)} mm from "
             "the roll base on the cable-hole side.", "safety 1, wiring 1, 3", hw=[("psu", 1)], extra=[("mains", "1"), ("forks", "3 (22–16 AWG red)")],
             tools=["driver", "cutters", "strippers", "crimper"], key="supply",
             checks=[Check("The wrong switch setting can destroy the supply. Never touch the terminals or the trimmer with the cord plugged in.")]),
        Step(7, "Power lead and the servo bus", f"Fit the fuse holder with its {fmt(P.SUPPLY_FUSE_A)} A fuse in the supply's +V lead, within {near} mm "
             "of the terminal, and crimp gauge-matched #6 fork terminals onto both DC supply leads (yellow 12–10 AWG on the fuse holder's 12 AWG +V "
             "lead, blue 16–14 AWG on the 16 AWG −V lead; do not tin ends under screw clamps). Join the fuse holder's 12 AWG output lead to 16 AWG red "
             "with a soldered inline lap splice. Slide heat-shrink tubing onto every lead before soldering, then shrink it cleanly over the 12-to-16 AWG "
             "fuse splice and both +V/−V XT60 solder cups. Run 16 AWG through the inline switch to the +V lever connector, ground straight from the XT60 "
             "to the ground lever connector, and 16 AWG from the lever connectors to board B's terminal block. Board A's stays empty.", "wiring 3",
             hw=[("fuse", 1), ("xt60", 1)],
             extra=[("switch", "1"), ("lever", "2"), ("forks", "2 (1× 12–10 AWG yellow +V, 1× 16–14 AWG blue −V)"), ("wire16", ""), ("solder", ""), ("shrink", "")],
             tools=["driver", "iron", "heatgun", "cutters", "strippers", "crimper"],
             checks=[Check(f"Never fit a fuse larger than {fmt(P.SUPPLY_FUSE_A)} A and never bridge the holder. Every ground meets at one point, "
                           "the ground lever connector.")]),
        Step(7, "Ribbon clock spring", f"Cut a {cut} cm length off the ribbon, mark conductor 1's edge, peel two {width}-conductor bands off "
             f"that edge and stack them face to face. Leave about {lower} mm of lower lead and about {upper} mm of upper lead. On the lower lead, solder half a "
             "female-to-female jumper onto each signal conductor, sleeve each joint in heat-shrink and label it with its joint code: it goes onto "
             "the boards' PWM pins, as the ribbon diagram gives them, when the bench board is wired ([[base-wiring]]). The band is wound in the "
             "base at [[coil]], goes up through the hub's slot ([[hub]]) and onto the junction boards when the forearm goes on ([[forearm-on]]). "
             "Skip this step on the bench rig of [[rig]].", "wiring 3.2, 3.3",
             hw=[("ribbon", 1)], extra=[("jumpers", f"{(n_fore + 1) // 2} (cut in half)"), ("shrink", ""), ("solder", ""), ("labels", f"for {n_fore} leads")],
             tools=["cutters", "iron", "heatgun", "strippers"], key="ribbon"),
        Step(7, "Junction boards", "Two stripboards, each 3 strips wide with the strips along the forearm: cut the ulnar one "
             f"{dict((b, n) for b, _, n in P.JUNCTION_BOARDS)['ulnar']} holes long and the radial one "
             f"{dict((b, n) for b, _, n in P.JUNCTION_BOARDS)['radial']} holes long, as <code>docs/wiring.md</code> section 3.4 lays them out "
             "(outboard: signals; middle: +V; inboard: ground; row 1 at the wrist end, the hub-end row left empty for the supply). Cut "
             f"the track of the signal strips between every pair of holes. Solder {len(LD.board_codes()['ulnar'])} 3-pin headers across the ulnar "
             f"board in rows 1–{len(LD.board_codes()['ulnar'])} and {len(LD.board_codes()['radial'])} across the radial one, then trim every "
             "pin to 1 mm above the copper. First measure a servo plug pushed onto a header in a scrap of board, from the copper side to "
             "the plug's top: the CAD takes 18.1 mm, so over 19 mm, stop. The supply, its branches and the band are soldered on when the forearm goes on "
             "([[forearm-on]]). Skip this step on the bench rig of [[rig]].",
             "wiring 3.4, decisions E12", extra=[("stripboard", "1"), ("headers", str(n_fore))],
             tools=["knife", "iron", "cutters", "calipers"], key="junction"),
        Step(7, "Flash the firmware", "Install the RP2040 core, generate the configuration and compile. Hold BOOTSEL while connecting the "
             "Pico by USB, then copy <code>build/firmware/firmware.ino.uf2</code> to the drive that appears.", "README 3",
             extra=[("usb", "1")], tools=["computer"], code=shell_lines(flash), key="flash"),
        Step(7, "Meter checks, then one servo", f"Pass all {N_METER} meter checks with no servo connected. Then connect one servo on "
             f"{P.JOINT_BY_NAME['forearm_roll'].code}, board B channel {P.JOINT_BY_NAME['forearm_roll'].channel}, and run the app on the Pico's port, "
             "as [[connect]] says, before connecting the rest. Checks 7 and 8 use the app too: its Enable button sends <code>E</code> and "
             "its STOP button <code>X</code>. Plug each servo with the signal wire on the signal pin.", "wiring 4, 2, calibration 1",
             tools=["driver", "meter", "computer"], key="wire-last"),
    ]  # fmt: skip


PRE_COLS = 120  # characters of code a full-width step sets on one line


def shell_lines(code: str) -> str:
    """Shell commands with any line too long for the page carried on with a backslash before an option's flag: the
    command stays the one the docs give, and no URL is broken where the page wraps."""
    out = []
    for line in code.splitlines():
        while len(line) > PRE_COLS and " --" in line[1:]:
            cut = line.rindex(" --", 1, PRE_COLS) if " --" in line[1:PRE_COLS] else line.index(" --", 1)
            flag_end = line.index(" ", cut + 3) if " " in line[cut + 3 :] else len(line)
            head, line = line[:flag_end] + " \\", "    " + line[flag_end:].lstrip()
            out.append(head)
        out.append(line)
    return "\n".join(out) + "\n"


def wrist_presets() -> list[str]:
    """The app's gestures that move a joint whose tendons are not on (UNROUTED_JOINTS): none, now that the wrist is routed (decisions M22)."""
    from app import poses

    return [name for name, q in poses.load_presets().items() if any(q.get(j, 0.0) != P.JOINT_BY_NAME[j].home for j in P.UNROUTED_JOINTS)]


def _calibration() -> list[Step]:
    blocks = code_blocks("calibration.md", "## 1. Connect")
    trim = code_blocks("calibration.md", "## 4. Trim each joint")
    rng = code_blocks("calibration.md", "## 5. Check the range and the scale")[0]
    play = D.doc_num("calibration.md", r"with less than (\d+)° of play")
    within = D.doc_num("calibration.md", r"within (\d+)° at mid-range")
    short = D.doc_num("calibration.md", r"more than (\d+)° short of")
    rise = D.doc_num("calibration.md", r"Command each joint (\d+)° above its mid-range")
    cross_tol = D.doc_num("calibration.md", r"must read its mid-range angle at both, within (\d+)°")
    cover = S.parts(S.PALM_SIDE) + S.hw(S.palm_inserts_m2())
    s_cover = build("s-cal-cover", cover, [(new(["palm_cover"], (0, 22, 0)), (0, 22, 0)), *each(S.cover_screws(), (0, 18, 0), start=(0, 40, 0))],
                    V_DORSAL, fit=HALF)  # fmt: skip
    unrouted = " and ".join(P.JOINT_BY_NAME[n].code for n in P.UNROUTED_JOINTS)
    skip = wrist_presets()
    return [
        Step(8, "Connect", "Find the Pico's serial port (<code>ls /dev/cu.usbmodem*</code> on macOS, <code>ls /dev/ttyACM*</code> on Linux) "
             "and start the app on it. The app reads the firmware's joint limits and refuses to "
             "start if they differ from <code>cad/parameters.py</code>. Then close the app: it holds the serial port, and the helper "
             "opens the same one. For the steps below, start <code>uv run python -i</code> from the "
             "repo root and paste the helper. Close that session before you start the app again.", "calibration 1", tools=["computer"],
             code=blocks[0] + "\n" + blocks[1], key="connect",
             checks=[Check(f"You should see the app's window with {len(P.JOINTS)} sliders and the hand's status. The firmware turns the outputs "
                           f"off {P.COMMAND_TIMEOUT_MS} ms after the last <code>H</code>, <code>S</code>, <code>P</code> or <code>E</code>, so a terminal typed by hand cannot hold a pose.")]),
        Step(8, "Centre the servos", f"Command every joint to mid-range and hold it. Each servo moves to its centre, {D.SERVO_CENTRE_US} µs. "
             "While it holds, draw a paint-pen witness line across each spool's rim and its servo's case, through the shell windows." + (f" Then unplug the {unrouted} leads." if unrouted else ""), "calibration 1, 2",
             extra=[("paint_pen", "")], tools=["computer"], code=code_blocks("calibration.md", "## 2. Centre the servos")[0]),
        Step(8, "Set each tendon pair", f"One joint at a time{', all but ' + unrouted if unrouted else ''}, with the hand powered and every servo holding "
             "its centre: check the joint's witness mark lines up, set it to mid-range with the gauge, pull both tendons taut without moving "
             f"the joint or the mark, squeeze each second crimp flat straight down through the shell window using {P.CRIMPER_TOOL} ({fmt(P.CRIMPER_TIP_T)} × {fmt(P.CRIMPER_TIP_W)} mm slim-tip smooth jaws; or {P.CRIMPER_ALT_TOOL} on MG90S bays) coaxially against the bore-normal bearing wall inside the MG90S spool's open-side "
             "crimper bay (or against the wrist spool's stacked pair of No. 0 316 SS backing washers in its perpendicular pocket), trim the tail flush (~0.3 mm on MG90S spools, 1–2 mm on wrist spools), and press Enter. Each "
             f"joint must then hold its angle with less than {play}° of play.", "calibration 1, 3", tools=["gauge", "crimper", "cutters", "eyes", "computer"],
             code=code_blocks("calibration.md", "## 3. Set the tendons")[0],
             checks=[Check(f"Confirm the Stage-0 <code>servo_spool_cw</code> jaw-fit check with {P.CRIMPER_TOOL}, the steel-fixture {fmt(D.FINGER_PULL_TEST_KG, 1)} kg ({fmt(D.FINGER_PULL_TEST_N, 0)} N = {fmt(P.TENDON_MIN_SAFETY_FACTOR)}× stall) #1-crimp wire-slip proof test, and the bare-PETG {fmt(D.FINGER_STALL_KG, 1)} kg ({fmt(D.FINGER_STALL_N)} N = 1× stall, 60 s) bearing checks on both flat-printed <code>servo_spool_cw</code> and a side-printed hand-end seat (<code>index_intermediate</code>, <code>index_proximal</code>, or knuckle block) all passed before crimping J01–J15."),
                     Check(f"Before closing each finger's MCP extensor spool crimp, confirm the backlash spring fitted in Stage 6 sits clear mid-span inside the palm cavity with ~1–2 mm of preload once taut, and never stretch it past {fmt(P.SPRING_MAX_DEFLECTION, 2)} mm (decisions M19).")]),
        Step(8, "Trim each joint", f"Hold mid-range, measure the joint, and set its trim to minus the error times the joint's ratio (a "
             f"positive trim raises the angle on every joint), within "
             f"±{fmt(P.CAL_TRIM_LIMIT_DEG)} servo degrees, and within ±{fmt(P.WRIST_SERVO_END_MARGIN_DEG)} for a wrist joint (J18 forearm roll uses "
             "all 180° and has 0° spare travel, so any non-zero trim clips one end). Repeat until every "
             f"fitted joint is within {within}°, then save the trims with the outputs off: <code>hc.stop()</code>, "
             "<code>hc.save_trims()</code>, <code>hc.link.close()</code> (before replugging USB), switch servo power off, "
             "replug USB, reopen <code>hc = HandClient(SerialLink(PORT))</code>, and confirm <code>print(hc.trims())</code>."
             + (f" {unrouted} get no trim until their ropes are routed." if unrouted else ""),
             "calibration 4", tools=["gauge", "computer"], code=trim[0], key="trim"),
        Step(8, "Check the range and the scale", f"Switch servo power back on. Command each fitted joint {rise}° above mid-range, then to its low and high limit, and "
             f"measure it. Each limit is reached from a pose halfway to it: if a joint there is more than a quarter of the way off, press "
             f"Ctrl-C and correct its ratio before it goes to the limit. If a joint is more than {short}° short of or past a limit at both ends, "
             "multiply its ratio in <code>cad/parameters.py</code> by commanded travel / measured travel, regenerate <code>firmware/config.h</code> and reflash.", "calibration 5",
             tools=["gauge", "computer"], code=rng, table=_rising_table(), key="range",
             checks=[Check(f"Direction first. On each joint's first move, {rise}° up from mid-range, it must move the way the table says. If "
                           "every joint on one servo model goes the other way, that model turns the other way from what the firmware was "
                           "generated for, or was not reflashed: redo [[bench]]. If one joint alone does, its two tendons are in each other's "
                           "seats: swap them. No trim or ratio corrects a direction. Stop and leave that joint's tendons loose until it is right."),
                     Check(f"If a servo hums at a limit without moving, press Ctrl-C at once, then lower the command. A stalled MG90S draws about {fmt(P.MG90S_STALL_A)} A, "
                           f"a stalled MG996R {fmt(P.MG996R_STALL_A)} A, and both heat up within seconds.")]),
        Step(8, "Check the cross term", "Hold each PIP, and J15, at mid-range while the joint before it (the MCP, or J14) goes to its low "
             f"and its high limit. It must read its mid-range angle at both, within {cross_tol}°. If it reads e degrees more with the joint "
             "before at its high limit than at its low one (e is negative if the joint opened), set its finger's entry in <code>CROSS_RATIOS</code> "
             "to cross − e × ratio / the joint before's range (if the range check changed the MCP's ratio, scale its cross ratio by the same factor first), "
             "regenerate <code>firmware/config.h</code> and reflash. A trim cannot correct this: the term is zero at mid-range.",
             "calibration 5", tools=["gauge", "computer"], code=code_blocks("calibration.md", "## 5. Check the range and the scale")[1], key="cross",
             checks=[Check("Abduction and the PIP. Take each finger's abduction to both its limits and measure that finger's PIP each time "
                           "(the code is in calibration section 5). A change of more than 5° goes to the design's owner with the numbers: it "
                           "needs a tensioner or a new channel, not a trim.")]),
        Step(8, "Cover on, trims written down", f"Run each gesture in the app{' but ' + ' and '.join(skip) if skip else ''} and look for rubbing. "
             "Inspect the externally visible wrist anchor seats (both <code>wrist_ring</code> pitch lug flat faces and all four wrist spool perpendicular washer pockets through the shell windows) "
             "and their stacked No. 0 316 SS backing washers for flat seating and zero PETG creep, and check J17 yaw play/preload by hand (&lt; 2°; the hand-mount ear counterbores are permanently buried under solid palm and thumb base and were straightedge-checked in [[yaw-anchors]]). "
             f"Then fit the palm cover with four {_screw_label('cover')}s and write down <code>hc.trims()</code> with the date.", "calibration 6", printed=["palm_cover"],
             hw=[("screw_cover", len(P.PALM_COVER_SCREWS))], tools=["hex", "computer"], fig=s_cover),
    ]  # fmt: skip
