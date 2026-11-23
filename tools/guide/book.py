"""The build guide's steps, in build order. Each step names the printed parts it fits, the
bought hardware it uses, the tools it needs, one or two short sentences and its picture.
Every number in a sentence is read from cad/parameters.py, tools/loads.py, the BOM or the docs."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import trimesh

from cad import coupler
from cad import forearm as F
from cad import kinematics as K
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
    "Before you build", "Fingers", "Palm", "Thumb", "Wrist", "Forearm", "Tendons", "Roll base and electronics", "Calibration",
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


def _sign_table() -> str:
    """The horn turn each joint's angle rises on and its sign in config.h, from cad/parameters.py (decisions E9)."""
    cw, ccw = D.horn_turns()
    head = ["Joint", "Servo", "Horn turn as the angle rises", "Sign"]
    rows = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in D.sign_rows())
    note = (f"<p style='margin:1mm 0 1.5mm'>Each joint's horn has to turn one way as its angle rises, seen from the horn: clockwise at "
            f"{len(cw)} joints and counter-clockwise at {len(ccw)}, because the two spools of a row mirror each other. The sign is what the "
            "firmware multiplies by: +1 if a rising angle needs a longer pulse.</p>")
    return f"{note}<div style='columns:2;column-gap:8mm'><table class='t'><tr>{''.join(f'<th>{h}</th>' for h in head)}</tr>{rows}</table></div>"


def _rising_table() -> str:
    """What each joint does as its angle rises, with its horn turn and sign, for the direction check (calibration 5)."""
    head = ["Joint", "As its angle rises", "Horn turn", "Sign"]
    rows = ""
    for j, (_, _, turn, sign) in zip(P.JOINTS, D.sign_rows()):
        words = TN.rising(j.name)
        rows += f"<tr><td>{j.code}</td><td>{words[0].upper() + words[1:]}</td><td style='white-space:nowrap'>{turn}</td><td>{sign}</td></tr>"
    return f"<div style='columns:2;column-gap:8mm'><table class='t'><tr>{''.join(f'<th>{h}</th>' for h in head)}</tr>{rows}</table></div>"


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
    "tab_screw": ("M2 self-tapping screw", "servo bag"),
    "horn": ("single-arm horn", "servo bag"),
    "horn_screw": ("horn screw", "servo bag"),
    "round_horn": ("round horn", "servo bag"),
    "round_horn_screw": ("round-horn screw", "servo bag"),
    "m3_horn_screw": ("M3 horn screw", "servo bag"),
    "rope05": (f"{fmt(P.TENDON_WIRE_DIAMETER)} mm rope", "BOM"),
    "rope08": (f"{fmt(P.WRIST_TENDON_WIRE_DIAMETER)} mm rope", "BOM"),
    "liner": (f"{fmt(P.PTFE_TUBE_ID)} × {fmt(P.PTFE_TUBE_OD)} mm liner", "BOM"),
    "liner_wrist": (f"{fmt(P.WRIST_PTFE_TUBE_ID)} × {fmt(P.WRIST_PTFE_TUBE_OD)} mm liner", "BOM"),
    "wire16": ("16 AWG wire, red and black", "BOM"),
    "resistor": ("1 kΩ resistor", "BOM"),
    "perfboard": ("perfboard strip", "BOM"),
    "mains": ("mains cord with earth", "BOM"),
    "usb": ("USB cable for the Pico", "BOM"),
    "ca": ("CA glue", "BOM"),
    "crimp2_test": ("#2 crimp tube, test piece", "BOM"),
    "solder": ("solder", "BOM"),
    "labels": ("labels or a marker", "not in the BOM"),
}
CONSUMABLES = ("resistor", "perfboard", "mains", "usb", "ca", "solder", "labels")  # listed on the tools page with the steps that use them
# Tools: (name, what the docs use it for). None of them is on the BOM.
TOOLS = {
    "printer": ("3D printer", "PETG; a direct-drive extruder for the TPU pads"),
    "calipers": ("Calipers", "servo bodies, crimp tubes, insert diameters"),
    "scale": ("Scale reading to 1 g", "telling an MG90S from an SG90"),
    "magnifier": ("Magnifier", "counting the rope's strands"),
    "rotary": ("Rotary tool, cut-off disc and file", "cutting dowels to length"),
    "press": ("Small arbor press, or a vice with soft jaws", "seating bearings and dowels"),
    "punch": (f"{fmt(P.BEARING_AXLE_D)} mm punch", "driving dowels and stubs"),
    "drills": (f"{fmt(P.BEARING_AXLE_D)} mm and {fmt(P.PIVOT_PIN_DIAMETER)} mm drills, turned by hand", "reaming a bore that binds"),
    "iron": ("Soldering iron with M2 and M3 insert tips", "heat-set inserts and wiring"),
    "hex": ("Hex keys for M2 and M3 socket screws", ""),
    "driver": ("Small cross-head screwdriver", "servo-bag screws"),
    "cutters": ("Wire cutters", "rope, liners and servo horns"),
    "crimper": ("Crimping pliers", "crimp tubes"),
    "weight": (f"{fmt(D.PULL_TEST_KG, 0)} kg test load", "the wrist crimp pull test"),
    "strippers": ("Wire strippers", "16 AWG ends and the ribbon"),
    "meter": ("Multimeter", "the seven checks before power"),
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
    out += _roll_base()
    out += _wiring()
    out += _calibration()
    for n, s in enumerate(out, start=1):
        s.n = n
    refs = {f"[[{s.key}]]": f"step {s.n}" for s in out if s.key}
    for s in out:
        for token, text in refs.items():
            s.text = s.text.replace(token, text)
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
    sweep = code_blocks("assembly.md", "### Check the parts on arrival")[0]
    pulses = D.bench_pulses()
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
        Step(0, "Print one joint first", "Print an intermediate and a distal phalanx and try each fit below. If a dowel will not seat or a "
             "bearing falls out, change <code>PIN_BORE</code> or <code>BEARING_POCKET_D</code>, regenerate, then print the rest.",
             "assembly 1, 3", tools=["printer", "press"], table=_fits_table(), full=True,
             fig=Fig("s-test-joint", test, V_FINGER, (60.0, 40.0), max_scale=1.0)),
        Step(0, "Bench-test every servo", "Wire the supply, the Pico and board B ([[wire-first]] to [[wire-last]]), then plug one servo at a time "
             f"into board B channel {P.JOINT_BY_NAME['forearm_roll'].channel} and sweep it. Keep a servo that moves smoothly, holds without "
             f"buzzing, travels close to {fmt(P.SERVO_RANGE_DEG)}° and weighs {good} g. Return one that keeps turning, or weighs near {fake} g.",
             "assembly 1", hw=[], tools=["scale", "computer", "meter"], code=sweep, key="bench",
             table=_sign_table(),
             checks=[Check("This step needs the wiring and the seven meter checks done on the bench, before anything is built."),
                     Check(f"Find which way each servo model turns, once for an MG90S and once for an MG996R, before any spool is fitted. The "
                           f"sweep's pulses are {pulses[0]}, {pulses[1]}, {pulses[2]} and {pulses[1]} µs. With the shaft pointing at you, watch the "
                           "horn on the two moves that lengthen the pulse and write down counter-clockwise or clockwise. No maker's or seller's "
                           "page read says which (decisions E9)."),
                     Check(f"<code>firmware/config.h</code> is generated for a horn that turns {D.reference_turn()} "
                           "(<code>SERVO_PULSE_TURN</code> in <code>cad/parameters.py</code>), and the signs in the table are for that. Measure "
                           "both models first. Then give a model that turns the other way the other entry, +1 for counter-clockwise or -1 for "
                           "clockwise, run <code>uv run python firmware/gen_config.py</code> and reflash: every joint on that model changes sign. "
                           "Set aside a servo that turns the other way from the rest of its model.")]),
        Step(0, "Check the rope, crimp tubes, Pico and inserts", "", "assembly 1", tools=["magnifier", "calipers"],
             table="<table class='t'><tr><th>Part</th><th>Check</th><th>If not</th></tr>"
             f"<tr><td>Both ropes, {fmt(P.TENDON_WIRE_DIAMETER)} mm and {fmt(P.WRIST_TENDON_WIRE_DIAMETER)} mm</td><td>7 strands, each twisted from "
             "7 wires (7x7)</td><td>1x7 rope: return it, use a fallback from the BOM note</td></tr>"
             f"<tr><td>#2 crimp tube</td><td>Threads the {fmt(P.WRIST_TENDON_WIRE_DIAMETER)} mm rope, and is no more than {fmt(slot_t)} mm across</td>"
             f"<td>It will not enter the {fmt(slot_w)} × {fmt(slot_t)} mm wrist slots</td></tr>"
             f"<tr><td>Pico</td><td>Bare board, no header pins</td><td>It will not fit the {fmt(P.BOARD_SLOT_W)} mm rail slot</td></tr>"
             f"<tr><td>Heat-set inserts</td><td>About {fmt(m3_od)} mm outside for M3, {fmt(m2_od)} mm for M2</td>"
             f"<td>They will not hold in the {fmt(P.M3_INSERT_D)} mm and {fmt(P.M2_INSERT_D)} mm holes</td></tr></table>"),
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
               marks=[label(pin, "through the\nlink's eye", -14, 8)])  # fmt: skip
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
        Step(1, "Bearings into the tongues", "Press two MF63ZZ into the proximal tongue and two into the intermediate tongue, one from "
             "each side, flanges out.", "assembly 4.1", printed=every("proximal") + every("intermediate"),
             show=[(prox, "proximal", 1), (mid, "intermediate", 1)], hw=[("bearing", 4)], tools=["press"],
             fig=s1, repeat=4, table=_finger_table(),
             checks=[Check("Do not hammer bearings or dowels: PETG cracks along the layer lines. Cut every dowel to the length in the table.")]),
        Step(1, "Coupler link onto the ear", f"Hook one eye of the coupler link over the {fmt(P.PIVOT_PIN_DIAMETER)} mm journal on the proximal "
             "phalanx's ear, with the link flat against the ear. The link drives the fingertip from the middle joint.", "assembly 4.2",
             printed=every("coupler"), show=[(link, "coupler link", 1)], fig=s2, repeat=4),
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
             hw=[("dowel2", 1, "cut to the coupler length")], tools=["rotary", "press", "eyes"], fig=s5, repeat=4),
        Step(1, "Knuckle joint (MCP)", f"Fit the proximal tongue between the knuckle block's cheeks and press a {fmt(P.BEARING_AXLE_D)} mm "
             f"dowel through. Check 0–{fmt(j_mcp.hi)}°. Each joint must turn under its own weight with no side play.", "assembly 4.7",
             printed=[f"knuckle_{g}" for g in P.FINGER_NAMES], show=[(f"knuckle_{f}", "knuckle block", 1)],
             hw=[("dowel3", 1, "cut to the MCP width")], tools=["rotary", "press", "drills", "eyes"], fig=s6, repeat=4),
        Step(1, "Fingertip pad, then clear the channels", f"Glue the {P.PAD_MATERIAL} pad into the recess on the distal phalanx's palmar "
             f"face. Push a spare length of rope through each of the six {fmt(P.TENDON_BORE)} mm channels to clear any stringing.",
             "assembly 4.8, 4.9", printed=every("pad"), show=[(f"{f}_pad", "fingertip pad", 1)], extra=[("ca", ""), ("rope05", "offcut")],
             tools=["cutters", "gloves"], fig=s7, repeat=4),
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
        Step(2, "Inserts: cover recess and wrist face", f"Press four M2 inserts into the cover recess and four M3 inserts into the proximal "
             f"face, with the iron at about {temp} °C. Keep each insert square and stop when its top is flush.", "assembly 3, 5.1",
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
               *each(S.gear_axles(), (0, 0, -30))], V(-64, 10))  # fmt: skip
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
    s5 = build("s-thumb-chain", S.parts(["thumb_metacarpal"], pre=pre) + S.hw(b0, pre=pre),
               [(new(["thumb_proximal"], (0, 0, 16), pre) + nhw(b1, (0, 0, 16), pre), (0, 0, 16)),
                (nhw(S.joint_dowel("thumb", 1), (w[1] + 6, 0, 16), pre), (w[1] + 6, 0, 0)),
                (new(["thumb_distal"], (0, 0, 32), pre), (0, 0, 16)),
                (nhw(S.joint_dowel("thumb", 2), (w[2] + 6, 0, 32), pre), (w[2] + 6, 0, 0))], V_FINGER, fit=HALF)  # fmt: skip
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
             f"face, tightened to {fmt(D.INSERT_TORQUE_NM, 2)} N·m. The base goes on before the gears: the rotor's hub sits in the hex key's "
             "path to both screws.", "assembly 6.2, 3", hw=[("screw_thumb", len(P.THUMB_MOUNT_Z))], tools=["hex"], fig=s2),
        Step(3, "Pinion and rotor", f"Fit the pinion and the rotor on {fmt(P.BEARING_AXLE_D)} × {fmt(S.AXLE_LEN)} mm dowels, uncut, through the "
             f"plate bearings. The {P.THUMB_PINION_TEETH}- and {P.THUMB_DRIVEN_TEETH}-tooth gears must turn smoothly with a little backlash.",
             "assembly 6.2", printed=["thumb_pinion", "thumb_rotor"], hw=[("dowel3", 2, "uncut")], tools=["press"], fig=s3),
        Step(3, "Bearings into the thumb tongues", "Press two MF63ZZ into the metacarpal tongue and two into the proximal tongue, as for a "
             "finger.", "assembly 6.3", printed=["thumb_metacarpal", "thumb_proximal"], hw=[("bearing", 4)], tools=["press"], fig=s4),
        Step(3, "Thumb joints (MCP, IP)", f"Build the thumb as a finger: coupler link on the metacarpal's ear, the proximal on a "
             f"{fmt(P.BEARING_AXLE_D)} × {fmt(w[1])} mm dowel, the distal on a {fmt(P.PIVOT_PIN_DIAMETER)} × {fmt(w[2])} mm dowel, then the "
             f"coupler dowel, {fmt(P.PIVOT_PIN_DIAMETER)} × {coupler.pin_length('thumb')} mm, and the pad. Check 0–{fmt(j15.hi)}° at the MCP: "
             f"the tip follows to about {fmt(P.THUMB_IP_RATIO * j15.hi)}°.", "assembly 6.4", printed=["thumb_distal", "thumb_coupler", "thumb_pad"],
             hw=[("dowel3", 1, f"cut to {fmt(w[1])} mm"), ("dowel2", 1, f"cut to {fmt(w[2])} mm"),
                 ("dowel2", 1, f"cut to {coupler.pin_length('thumb')} mm")], extra=[("ca", "")],
             tools=["rotary", "press", "drills", "eyes", "gloves"], fig=s5),
        Step(3, "Thumb onto the rotor (CMC)", f"Fit the metacarpal tongue between the rotor's yoke cheeks and press a {fmt(P.BEARING_AXLE_D)} × "
             f"{fmt(w[0])} mm dowel through.", "assembly 6.3", hw=[("dowel3", 1, f"cut to {fmt(w[0])} mm")],
             tools=["rotary", "press", "eyes"], fig=s6),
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
             [label(trimesh.transform_points([seats[0]], pre)[0], "crimp slot", 12, 8)], max_scale=2.0)  # fmt: skip
    slot_w, slot_t = P.WRIST_FERRULE_SEAT
    anchors = [np.array([a[0], a[1], a[1] + (0, 0, -18)]) for a in S.yaw_tendons()]
    s4 = Fig("s-wrist-yaw-anchor", new(["wrist_hand_mount"]), V(64, 34), HALF,
             [route(a, "a") for a in anchors] + [label(anchors[0][0], f"crimp pocket\n{fmt(slot_w)} × {fmt(slot_t)} mm", -12, -12),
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
    return [
        Step(4, "Bearings into the ring", "Press one MF63ZZ into each of the four ring bosses from outside, flange on the spot face.",
             "assembly 7.1", printed=["wrist_ring"], hw=[("bearing", 4)], tools=["press"], fig=s1),
        Step(4, "Pitch pivots (J16)", f"Lower the ring between the wrist base's cheeks with its sector anchor lugs towards the hand. Press a "
             f"{fmt(P.BEARING_AXLE_D)} × {fmt(S.WRIST_DOWEL_LEN)} mm dowel through each eyelet lug and cheek into the ring bearing, until its outer "
             "end is flush with the cheek.", "assembly 7.2", printed=["wrist_base"],
             hw=[("dowel3", 2, f"cut to {fmt(S.WRIST_DOWEL_LEN)} mm")], tools=["rotary", "punch", "press", "eyes"], fig=s2,
             checks=[Check(f"Handle the wrist base gently: the wall between each pitch liner hole and the {fmt(P.WRIST_BASE_BORE)} mm bore is "
                           f"{fmt(ts['liner_wall'], 2)} mm at its thinnest. Check both walls printed whole.")]),
        Step(4, "Pull-test one wrist crimp", f"Crimp one #2 tube flat on an offcut of the {fmt(P.WRIST_TENDON_WIRE_DIAMETER)} mm rope, seat it "
             f"in a wrist spool's slot and hang {fmt(D.PULL_TEST_KG, 0)} kg ({fmt(D.PULL_TEST_N, 0)} N) from the rope.", "assembly 9",
             extra=[("rope08", "offcut"), ("crimp2_test", "1")], tools=["crimper", "weight", "cutters", "eyes"], fig=s3, key="pull",
             checks=[Check(f"{fmt(D.PULL_TEST_N, 0)} N is {fmt(P.TENDON_MIN_SAFETY_FACTOR)} times the yaw tendon's {fmt(tens['wrist_yaw'].tension_n)} N "
                           "at stall. No seller rates what a crimp tube holds. If the crimp slips or the slot cracks, do not power the wrist.")]),
        Step(4, "Yaw anchors", f"Thread a length of {fmt(P.WRIST_TENDON_WIRE_DIAMETER)} mm rope down through each ear of the hand mount. Squeeze "
             f"a #2 tube flat on its top end and seat it in the ear's pocket, flat side across the slot's {fmt(slot_w)} mm width.",
             "assembly 9 (yaw)", printed=["wrist_hand_mount"], hw=[("crimp2", 2)], extra=[("rope08", "2 lengths")],
             tools=["crimper", "cutters", "eyes"], fig=s4,
             checks=[Check("These two crimps are covered by the palm in the next step. Seat them now.")]),
        Step(4, "Hand mount onto the palm", f"Bolt the hand mount to the palm's proximal face with four {_screw_label('mount')}s.",
             "assembly 7.3", hw=[("screw_mount", len(P.WRIST_BOLTS))], tools=["hex"], fig=s5),
        Step(4, "Yaw pivots (J17)", f"Lower the hand mount's cheeks over the ring and press the other two {fmt(P.BEARING_AXLE_D)} × "
             f"{fmt(S.WRIST_DOWEL_LEN)} mm dowels through the cheeks into the ring bearings. Lead each yaw rope down beside its eyelet lug.",
             "assembly 7.3", hw=[("dowel3", 2, f"cut to {fmt(S.WRIST_DOWEL_LEN)} mm")], tools=["rotary", "punch", "press", "eyes"], fig=s6,
             checks=[Check(f"Move the wrist by hand through pitch ±{fmt(j16.hi)}° and yaw ±{fmt(j17.hi)}° together. Two places come close and must "
                           f"not rub: the ring's anchor lug passes the hand mount at {fmt(ts['ring_mount'], 2)} mm at full yaw, and the hand mount "
                           f"passes the wrist base at {fmt(ts['base_mount'], 2)} mm with both joints at their limits.")]),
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
    wrist_end = [label((0, 0, F.Z_TOP), "wrist end", -8, -10)]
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
    wrist_hw = S.wrist_servos() + S.wrist_servo_screws() + S.wrist_servo_nuts()
    old6 = old5 + S.hw(wrist_hw)
    s6 = build("s-forearm-wrist-spools", old6, [(new(wspools[:1], (0, 30, 0)), (0, 30, 0)), (new(wspools[1:], (0, -30, 0)), (0, -30, 0))], view, fit=HALF,
               marks=[tag(S.T0[wspools[0]][:3, 3] + (0, 44, 0), wj[0].code), tag(S.T0[wspools[1]][:3, 3] + (0, -44, 0), wj[1].code)])  # fmt: skip
    # The four sheaves (decisions M22): each into its fork or bracket on the bench, then the brackets onto the spine.
    sheaves = WB.sheaves()

    def sheave_fig(name: str, bracket: str, k: int, out, caption: str) -> Fig:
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
        return build(name, S.parts([bracket]), moves, lay(128, 22), fit=(88.0, 86.0), caption=caption)

    s_sheaves = sheave_fig("s-forearm-sheave-fork", "wrist_fork_palmar", 0, (0, -30, 0),
                           f"<b>A crossover fork.</b> Double sheave, two bearings, dowel {fmt(sheaves[0].dowel_length)} mm.")  # fmt: skip
    s_sheaves_yaw = sheave_fig("s-forearm-sheave-bracket", "wrist_yaw_bracket_radial", 2, (0, 0, -30),
                               f"<b>A yaw bracket.</b> Single sheave, one bearing on the pedestal's side, dowel {fmt(sheaves[2].dowel_length)} mm.")  # fmt: skip
    old_b = old6 + S.parts(wspools)
    fitted = S.hw(S.sheave_bearings() + S.sheave_dowels())
    palmar_side = [n for n in S.BRACKETS if n != "wrist_fork_dorsal"] + [n for n in S.SHEAVES if n != "wrist_sheave_cross_dorsal"]
    bay_old = [S.sliced("forearm_spine", (0.0, 0.0, F.wrist_servos()[0][2] + P.MG996R.width), (0.0, 0.0, -1.0), cls="old")] + S.hw(wrist_hw) + S.parts(wspools)
    s_brackets = build("s-forearm-brackets", bay_old, [
        (new(["wrist_fork_dorsal", "wrist_sheave_cross_dorsal"], (0, 34, 0)), (0, 34, 0)),
        (new(palmar_side, (0, -34, 0)), (0, -34, 0)),
        *each(S.fork_bolts() + S.bracket_screws(), (0, 30, 0), start=(0, 70, 0)), *each(S.fork_nuts(), (0, -22, 0), start=(0, -62, 0))],
        view, fit=FULL, caption="The hub end of the spine, +Y face up. The MG90S rows are left out.")  # fmt: skip
    bay = S.parts(spine, "ghost") + S.hw(S.mg90s() + S.wrist_servos(), "ghost") + S.parts(S.SPOOLS + S.BRACKETS + S.SHEAVES, "old")
    ropes = S.wrist_ropes()

    def rope_marks(side: int) -> list[tuple]:
        marks = [route(ropes[n], "a" if n.startswith("P") else "b") for n in ropes]
        own = wj[0] if side > 0 else wj[1]
        marks.append(tag(S.T0[f"spool_{own.code}"][:3, 3] + (0, side * 12.0, 0), own.code))
        if side > 0:
            marks.append(label(ropes["P+"][0], "dorsal pitch rope", 12, 4))
            marks.append(label(sheaves[1].turn.centre, "dorsal fork", 14, 2))
        else:
            marks.append(label(ropes["P-"][0], "palmar pitch rope", -12, 4))
            marks.append(label(sheaves[0].turn.centre, "palmar fork", -14, -6))
            marks.append(label(sheaves[2].turn.centre, "yaw bracket", -10, 8))
        return marks

    rope_d = Fig("s-forearm-wrist-ropes-dorsal", bay, V(90, 0), (90.0, 176.0), rope_marks(1), max_scale=0.76, caption="<b>+Y face</b>, wrist end up.")
    rope_p = Fig("s-forearm-wrist-ropes-palmar", bay, V(-90, 0), (90.0, 176.0), rope_marks(-1), max_scale=0.76,
                 caption="<b>-Y face</b>, wrist end up. Solid: the pitch ropes. Dashed: the yaw ropes.")  # fmt: skip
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
    return [
        Step(5, "Label the servos", f"Label each MG90S and its lead {first}–{S.MG90S_SLOTS[-1][0].code}, and the two wrist MG996R {wj[0].code} "
             f"and {wj[1].code}. The map shows which spine slot each one takes: {first} is nearest the wrist, and one slot stays empty.",
             "assembly 8.1, 8.3", printed=["forearm_spine"], extra=[("labels", "17")], fig=dorsal, more=[palmar], full=True),
        Step(5, "Centre every servo", f"On the bench rig of [[bench]], command every joint to mid-range so each servo sits at its centre, "
             f"{D.SERVO_CENTRE_US} µs. The shafts stay put with the power off: do not turn one before its spool is on.",
             "assembly 8.2, calibration 2", tools=["computer"], code=code_blocks("calibration.md", "## 2. Centre the servos")[0]),
        Step(5, "MG90S into the spine", "Drop each MG90S through its cutout from its own face, so its tabs rest on that face, and fix it "
             "with two M2 self-tapping screws from the servo bag.", "assembly 8.3", hw=[("mg90s", D.N_SERVO["MG90S"])],
             extra=[("tab_screw", str(2 * D.N_SERVO["MG90S"]))], tools=["driver"], fig=s3, full=True),
        Step(5, "Spools onto the MG90S", f"Trim each single-arm horn to {fmt(P.MG90S_HORN_ARM_LEN)} mm from its centre, fit it in a spool's "
             "pocket, and fix the spool to its servo with the horn screw.", "assembly 8.4", printed=["servo_spool"],
             extra=[("horn", str(D.N_SERVO["MG90S"])), ("horn_screw", str(D.N_SERVO["MG90S"]))], tools=["cutters", "driver"], fig=s4, full=True,
             checks=[Check("The horn's fit in the spool pocket has not been checked on hardware: the pocket is cut for a nominal "
                           f"{fmt(P.MG90S_HORN_HUB_D)} mm hub and a {fmt(P.MG90S_HORN_ARM_W)} mm wide arm. Try one before trimming the rest.")]),
        Step(5, "Wrist servos into the spine", f"Drop {wj[0].code} through the large cutout that lies across the spine, from the +Y face, with "
             f"its shaft on the +X side. Put {wj[1].code} in from the +Y face too, shaft first, through the long cutout below it: it lies along "
             f"the forearm with its shaft at the hub end, and its gear tower comes through to the -Y face. Fix each by its tabs with four "
             f"{_screw_label('wrist_servo')}s and four M3 nuts on the -Y face.", "assembly 8.5, decisions M22",
             hw=[("mg996r", len(wj)), ("screw_wrist_servo", 4 * len(wj)), ("nut_m3", 4 * len(wj))], tools=["hex"], fig=s5, full=True,
             checks=[Check(f"Not checked on hardware: the MG996R's fit in the cutout and its four tab holes. The spine's holes are "
                           f"{fmt(P.MG996R.hole_spacing)} mm apart along the tabs and {fmt(P.MG996R_HOLE_PITCH_W)} mm across. Hold a servo against "
                           "them before you fix it.")]),
        Step(5, "Wrist spools", f"Fix a round horn in each wrist spool's pocket with four screws from the servo bag. The pitch spool, "
             f"{fmt(D.PRINTED['wrist_pitch_spool'].bbox[0])} mm across, goes on {wj[0].code}, on the +Y face; the yaw spool, "
             f"{fmt(D.PRINTED['wrist_yaw_spool'].bbox[0])} mm across and the taller of the two, on {wj[1].code}, on the -Y face. Fit each with "
             "the M3 horn screw.", "assembly 8.5",
             printed=["wrist_pitch_spool", "wrist_yaw_spool"],
             extra=[("round_horn", "2"), ("round_horn_screw", "8"), ("m3_horn_screw", "2")], tools=["driver", "hex"], fig=s6,
             checks=[Check(f"Not checked on hardware: the round horn in the spool pocket. The pocket is cut for a {fmt(P.MG996R_HORN_D)} mm horn, "
                           f"{fmt(P.MG996R_HORN_T)} mm thick, with screws on a {fmt(P.MG996R_HORN_SCREW_PCD)} mm circle.")]),
        Step(5, "Sheaves into their forks", f"The wrist ropes turn on four sheaves, each on a {fmt(P.BEARING_AXLE_D)} mm dowel through two "
             "cheeks, like a finger joint. Press two MF63ZZ into each double sheave, one from each side, flanges out, and one into each "
             f"single sheave. Set a double sheave between the cheeks of each crossover fork and press a dowel cut to {fmt(sheaves[0].dowel_length)} mm "
             "through the cheeks and the bearings. Set a single sheave in each yaw bracket, its bearing's flange towards the pedestal, on a "
             f"dowel cut to {fmt(sheaves[2].dowel_length)} mm. Then press two M3 inserts into the foot of each yaw bracket.",
             "assembly 8.6, decisions M22", printed=["wrist_fork_palmar", "wrist_fork_dorsal", "wrist_yaw_bracket_radial", "wrist_yaw_bracket_ulnar",
                                                     "wrist_sheave_double", "wrist_sheave_single"],
             hw=[("bearing", sum(at.bearings for at in sheaves)), ("dowel3", len(sheaves)), ("insert_m3", S_YAW_INSERTS)],
             tools=["rotary", "press", "iron"], fig=s_sheaves, more=[s_sheaves_yaw], full=True, key="sheaves",
             checks=[Check("Each sheave must spin freely on its dowel. Not checked on hardware: a printed sheave under a wrist rope's pull, "
                           f"{fmt(D.TENDONS['wrist_pitch'].tension_n)} N in pitch and {fmt(D.TENDONS['wrist_yaw'].tension_n)} N in yaw at stall.")]),
        Step(5, "Forks and brackets onto the spine", f"Bolt the two forks to the spine back to back below {wj[0].code}, the palmar fork on the "
             f"-Y face and the dorsal fork on the +Y face, with two {_screw_label('fork')}s from the +Y face and two M3 nuts. The round slot "
             f"through both feet lines up with the slot in the spine. Screw each yaw bracket to the -Y face with two {_screw_label('yaw_bracket')}s "
             "from the +Y face: the radial bracket near the +X edge, the ulnar one near the -X edge, each with its wall towards the wrist.",
             "assembly 8.6, decisions M22", hw=[("screw_fork", D.SCREWS["fork"].count), ("nut_m3", D.SCREWS["fork"].count), ("screw_yaw_bracket", D.SCREWS["yaw_bracket"].count)],
             tools=["hex"], fig=s_brackets, full=True,
             checks=[Check(f"Not checked on hardware: the gaps in this bay. On nominal servo sizes a yaw bracket is {bay_gap} mm under "
                           f"{wj[0].code}'s body and {wj[1].code} is {fork_gap} mm from a fork's foot. Before a rope goes in, check that nothing here touches.")]),
        Step(5, "Cut the liners", f"Every finger and thumb tendon runs in one {fmt(P.PTFE_TUBE_ID)} × {fmt(P.PTFE_TUBE_OD)} mm liner from the "
             f"hand to a seat beside its spool. Cut the {D.N_FINGER_TENDONS} liners to the lengths below and label each with its joint and "
             f"seat. A length is the liner's route in the CAD, {fmt(P.LINER_SLACK)} mm of slack for the wrist and {fmt(P.LINER_TRIM)} mm to trim "
             f"at the hand. Which tendon has which seat is fixed, and each joint's direction counts on it: {_seat_names()}.",
             "assembly 8.7, 9.5, decisions M21, E9", extra=[("liner", f"{D.N_FINGER_TENDONS} lengths"), ("labels", str(D.N_FINGER_TENDONS))],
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
             "and the wrist, and through the throat, the frame on the spine's wrist end. The table gives each liner's place in the throat: "
             "the outer liners take the row on the spine. Let each liner find an easy curve, and do not pull one round a corner.",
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
             "assembly 8.10", hw=[("screw_base", P.WRIST_BASE_BOLT_N)], tools=["hex"], fig=s9, full=True),
    ]  # fmt: skip


def _tendon_table() -> str:
    rows = ""
    groups = [(f, [j for j in P.JOINTS if j.name.startswith(f)]) for f in (*P.FINGER_NAMES, "thumb", "wrist")]
    for name, joints in groups:
        for j in joints:
            t = D.TENDONS[j.name]
            wrist = j.name in L.WRIST_JOINTS
            rows += (
                f"<tr><td>{j.code}</td><td>{j.name}</td><td>2</td><td>{fmt(t.rope_mm)} mm</td><td>{'#2' if wrist else '#1'}</td>"
                f"<td>{fmt(t.tension_n)} N</td></tr>"
            )
    head = "<tr><th>Joint</th><th>Name</th><th>Tendons</th><th>Rope</th><th>Crimp</th><th>At stall</th></tr>"
    return f"<div style='columns:2;column-gap:8mm'><table class='t'>{head}{rows}</table></div>"


def _comb_table() -> str:
    """The palm comb's rows, as the CAD places them."""
    rows = "".join(f"<tr><td>{n}</td><td>{joint.replace('_', ' ')}</td><td>{tendon}</td></tr>" for n, (joint, tendon) in enumerate(COMB_ROWS, start=1))
    return f"<table class='t'><tr><th>Palm comb row, dorsal first</th><th>Joint</th><th>Tendon</th></tr>{rows}</table>"


def _cut_mm(r: RT.Route) -> int:
    """A liner's cut length, rounded up to 5 mm."""
    return int(-(-RT.liner_cut(r) // 5) * 5)


def _liner_table() -> str:
    """Each joint's two liners: where they end and how long to cut them, from cad/routes.py."""
    rows = ""
    by_joint = {j.name: [r for r in S.all_routes() if r.joint == j.name] for j in K.MG90S_JOINTS}
    face_rows = {side: [z for sd, z in F.comb_rows() if sd == side] for side in (1, -1)}
    for j in K.MG90S_JOINTS:
        inner, outer = sorted(by_joint[j.name], key=lambda r: not S.is_inner(r))
        seat = F.joint_seats(j.name)[0]
        where = f"{'+Y' if seat.side > 0 else '-Y'} face, comb {face_rows[seat.side].index(seat.centre[1]) + 1}, {'+X' if seat.col > 0 else '-X'} spool"
        names = RT.tendon_names(j.name)
        rows += f"<tr><td>{j.code}</td><td>{where}</td><td>{names[0]} {_cut_mm(inner)}</td><td>{names[1]} {_cut_mm(outer)}</td></tr>"
    head = "<tr><th>Joint</th><th>Its row comb, counted from the wrist</th><th>Inner seat, mm</th><th>Outer seat, mm</th></tr>"
    return f"<div style='columns:2;column-gap:8mm'><table class='t'>{head}{rows}</table></div>"


def _seat_names() -> str:
    """What the liner table's tendon names mean, from the names cad.routes gives and where the CAD anchors them."""
    plus, ext, a = RT.tendon_names("index_mcp_abd")[0], RT.tendon_names("index_mcp_flex")[0], RT.tendon_names("thumb_cmc_rot")[0]
    side = "thumb" if TN.side(plus) > 0 else "little-finger"
    face = "dorsal" if TN.side(ext) > 0 else "palmar"
    return (f"<b>{plus}</b> is the abduction tendon anchored on the knuckle block's {side} side, an <b>{ext}</b> the tendon in a flex "
            f"pair's {face} channel, and <b>{a}</b> the {P.JOINT_BY_NAME['thumb_cmc_rot'].code} rope in the drum's groove nearer the wrist")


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
        label(pt[0][0], "crimp seat in\nthe anchor lug", 12, -10),
        label(pt[0][7], f"groove on the sector,\n{fmt(py)} mm arm", 16, -2),
        label(pt[0][-2], f"liner hole at\n({fmt(px)}, ±{fmt(py)}) mm", 14, 8),
    ]
    s3 = Fig("s-tendon-pitch", S.parts(wrist_parts[:2], "ghost"), V(22, 16), HALF, marks, max_scale=1.5,
             caption="Solid: the +Y tendon (extension). Dashed: the -Y tendon (flexion).")  # fmt: skip
    ex = P.WRIST_YAW_EYELET_X
    marks = [route(p, "a" if k == 0 else "b") for k, p in enumerate(yt)]
    marks += [
        label(yt[0][0], "crimp pocket on\nthe ear", -12, -12),
        label(yt[0][3], "eyelet lug,\non the pitch axis", -14, 4),
        label(yt[0][-1], f"liner up through\nthe hole at (±{fmt(ex)}, 0) mm,\nending inside the lug", -12, 6),
    ]
    s4 = Fig("s-tendon-yaw", S.parts(wrist_parts, "ghost"), V(76, 12), HALF, marks, max_scale=1.5,
             caption="Solid: the +X tendon (radial). Dashed: the -X tendon (ulnar).")  # fmt: skip
    # A spool's two grooves and seats.
    M, circles, seats = S.spool_grooves(j["mcp_flex"].name)
    pre = np.linalg.inv(M)
    tp = lambda pts: trimesh.transform_points(np.atleast_2d(pts), pre)  # noqa: E731
    marks = [route(tp(c), "a" if k == 0 else "b") for k, c in enumerate(circles)]
    marks += [label(tp(seats[0])[0], "extensor seat", 4, 18), label(tp(seats[1])[0], "flexor seat", -4, -18)]
    sp = f"spool_{j['mcp_flex'].code}"
    s5 = Fig("s-tendon-spool", S.parts([sp], "ghost", pre=pre), V(40, 32), (68.0, 80.0), marks, max_scale=2.4)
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
    marks += [label((runs[0][0] + runs[0][1]) / 2, "spring on each\nMCP extensor", 16, -6), label(runs[-1][0], "liner comb", -14, 10)]
    s_spring = Fig("s-tendon-springs", palm_ghost, V_DORSAL, HALF, marks)
    tens = D.TENDONS
    return [
        Step(6, "Cut the tendons", f"There are {n_all} tendons: two per joint, both from that joint's spool. Cut each with {spare} mm to "
             f"spare. The four wrist tendons are {fmt(P.WRIST_TENDON_WIRE_DIAMETER)} mm rope and are already in ([[wristropes]]); the rest "
             f"are {fmt(P.TENDON_WIRE_DIAMETER)} mm.",
             "assembly 9.1", extra=[("rope05", f"{D.N_FINGER_TENDONS} lengths")], tools=["cutters", "eyes"],
             table=_tendon_table(), full=True),
        Step(6, "Anchor and route the finger tendons", f"Thread a #1 tube onto one end of each tendon, squeeze it flat about {from_end} mm "
             "from the end, seat it in its ferrule seat and run the rope back through its channel. The four flex tendons pass the knuckle "
             "block's window.", "assembly 9.2, 9.3", hw=[("crimp1", 6)], tools=["crimper"], fig=s1, repeat=4, full=True),
        Step(6, "Thumb tendons", f"Anchor {tj['cmc_abd'].code} in the metacarpal and {tj['mcp_flex'].code} in the proximal phalanx, as for a "
             f"finger, and run them back through the rotor's yoke. The {tj['cmc_rot'].code} pair winds on the pinion's drum, one tendon per groove.",
             "assembly 9, decisions M12", hw=[("crimp1", 6)], tools=["crimper"], fig=s2, checks=_yoke_check()),
        Step(6, f"Thumb rotation tendons ({tj['cmc_rot'].code})", f"The two {tj['cmc_rot'].code} liners come up the wrist tunnel with the others. "
             f"Give each one quarter turn, no tighter than {fmt(P.LINER_BEND_RADIUS)} mm in radius, into its seat in the boss on the palm's floor, "
             "beside the comb, and push it in to the shoulder. Thread each rope through its liner and seat: it comes out of the palmar face "
             "beside the drum. The rope from the upright seat goes in the drum's groove nearer the wrist, round the drum's ulnar side. The "
             "rope from the leaning seat goes in the other groove, over the drum's dorsal side. Each must run straight from the palm to the drum.",
             "assembly 9.3, 9.4, decisions M20", extra=[("ca", "")], tools=["cutters", "gloves"], fig=s_rot),
        Step(6, "Liners into the hand", "The liners already end in the forearm ([[rowcombs]]). Lead their free ends from the throat up through "
             "the ring and the wrist tunnel. A finger's liners end in the palm's comb. The four "
             f"{tj['cmc_abd'].code} and {tj['mcp_flex'].code} liners go down through the thenar port, loop once beside the turret and end in the "
             f"thumb rotor's seats. Trim each to reach its seat with the wrist straight, plus {liner_spare} mm. Push the end in to its shoulder, "
             f"{fmt(P.LINER_SEAT_DEPTH)} mm, and fix it with a drop of CA glue.", "assembly 9.3, decisions M16, M21",
             extra=[("ca", "")], tools=["cutters", "gloves"], fig=s_gimbal, more=[s_comb], table=_comb_table(),
             checks=[Check("Move the wrist through its whole pitch and yaw by hand. No liner may pull tight or catch on the ring.")]),
        Step(6, "Wrist pitch tendons (J16)", f"Push each tendon through the bore in its sector's anchor lug from the open end, so its flat "
             "#2 crimp seats in the lug. Lay the rope in the sector's groove and take it down through the ring's slot into its liner hole "
             "in the wrist base, which leans the way the rope will run down the forearm.", "assembly 9 (pitch)", hw=[("crimp2", 2)],
             extra=[("rope08", "2 more lengths"), ("liner_wrist", "2 lengths")], tools=["crimper"], fig=s3, key="wrist-pitch",
             checks=[Check(f"These tendons pull {fmt(tens['wrist_pitch'].tension_n)} N at stall. Fit them only after the pull test of [[pull]] "
                           "has passed.")]),
        Step(6, "Wrist yaw tendons (J17)", "Take each yaw rope down through the eyelet lug on the pitch cheek below its ear. Its liner comes "
             "up through the base hole, leaning the way the rope does, and ends inside the lug.", "assembly 9 (yaw)",
             extra=[("liner_wrist", "2 lengths")], fig=s4, key="wrist-yaw"),
        Step(6, "Onto the spools", "Push each rope down its liner until it comes out of the liner's seat beside its spool. The rope from an "
             "inner seat goes in the groove nearer the servo, round the side of the spool that faces the middle of the forearm; the rope "
             f"from an outer seat goes in the other groove, round the spool's outer side. Through the shell's windows, wind each {turns} turns "
             "and seat its second crimp tube in the spool's seat. Leave that crimp loose until calibration. The four wrist ropes are already "
             f"at their spools ([[wristropes]]): wind each pitch rope round its groove through the dorsal shell's last window and each yaw "
             "rope through the palmar shell's, and thread a #2 crimp tube onto each for the spool's slot. Leave those crimps loose too.",
             "assembly 9 (down the forearm), 9.5, decisions M4, M21, M22",
             hw=[("crimp1", D.N_FINGER_TENDONS), ("crimp2", D.N_WRIST_TENDONS)], tools=["crimper"],
             fig=s6, more=[s6b, s5], full=True),
        Step(6, "Backlash springs", f"Fit one {P.SPRING_PART} spring, {fmt(P.SPRING_OD, 2)} mm across and {fmt(P.SPRING_FREE_LENGTH)} mm long, "
             "in series with each finger's MCP extensor, in the palm, on the straight run between the liner comb and the knuckle block. Cut "
             "the tendon there, pass each end through one of the spring's end loops and back, and close each rope loop with a #2 crimp "
             f"tube. It stretches about {stretch} mm under a firm pull and takes up backlash. Never stretch it more than "
             f"{fmt(P.SPRING_MAX_DEFLECTION, 2)} mm.", "assembly 9.6, decisions M19", hw=[("spring", 1), ("crimp2", 2)],
             tools=["crimper", "cutters", "eyes"], repeat=4, fig=s_spring),
    ]  # fmt: skip


def _roll_base() -> list[Step]:
    cup = V(52, 40)
    s1 = build("s-roll-servo", new(["roll_base"]), [*each(S.post_inserts(), (0, 0, 18), start=(0, 0, 60)),
               (nhw([(solids.roll_servo(), S.I4)], (0, 0, 84)), (0, 0, 30)), *each(S.roll_servo_screws(), (0, 0, 18), start=(0, 0, 118))],
               cup, fit=HALF, max_scale=1.0)  # fmt: skip
    base_old = S.parts(["roll_base"]) + S.hw(S.post_inserts() + [(solids.roll_servo(), S.I4)] + S.roll_servo_screws())
    ya = P.PCA_BOARD_Y + P.PCB_T / 2
    zb = solids.SLOT_Z0 + P.PCA9685_SIZE[1] + 46
    s2 = build("s-roll-boards", base_old, [(nhw(S.boards(), (0, 0, 46)), (0, 0, 46))], cup, fit=HALF,
               marks=[tag((P.PCA_BOARD_XC, ya, zb), "A"), tag((P.PCA_BOARD_XC, -ya, zb), "B"),
                      tag((P.PICO_BOARD_X, 0, solids.SLOT_Z0 + P.PICO_SIZE[1] + 46), "Pico")])  # fmt: skip
    wired = base_old + S.hw(S.boards())
    up = (0, 0, 34)
    s3 = build("s-roll-hub", wired, [(new(["roll_hub"], up) + nhw(S.hub_inserts(), up), up)], cup, fit=HALF, max_scale=1.0,
               marks=[label((0, 0, F.Z_END + 34), "horn's centre screw:\nfrom above, now", 16, -12),
                      label(S.hub_inserts()[0][1][:3, 3] + up, "post, with\nits insert", 16, 6)])  # fmt: skip
    everything = [i.name for i in K.INSTANCES if i.name not in ("roll_base", "roll_hub")]
    lift = (0, 0, 70)
    screws = [(nhw([(mesh, T)], T[:3, 2] * 26.0), T[:3, 2] * 26.0) for mesh, T in S.hub_screws()]
    s4 = build("s-roll-lower", wired + S.parts(["roll_hub"]) + S.hw(S.hub_inserts()), [(S.parts(everything, "new", lift), lift), *screws],
               V(52, 16), fit=(186.0, 200.0))  # fmt: skip
    n_post, n_hub = len(F.roll_servo_holes()), len(F.boss_angles())
    return [
        Step(7, "Roll servo into the base", f"Press an M3 insert into each tab post under each of the servo's four tab holes. Stand the "
             f"MG996R between the posts with its shaft on the roll axis and fix it with four {_screw_label('roll_servo')}s.", "assembly 10.1",
             printed=["roll_base"], hw=[("insert_m3", n_post), ("mg996r", 1), ("screw_roll_servo", n_post)], tools=["iron", "hex"], fig=s1,
             checks=[Check(f"Not checked on hardware: the MG996R's tab holes. The posts' inserts are {fmt(P.MG996R.hole_spacing)} mm apart "
                           f"along the tabs and {fmt(P.MG996R_HOLE_PITCH_W)} mm across. Hold your servo over the posts before you press the inserts.")]),
        Step(7, "Boards into their rails", f"Slide PCA9685 board A into the rail at y = +{fmt(P.PCA_BOARD_Y)} mm, board B into the rail at "
             f"y = -{fmt(P.PCA_BOARD_Y)} mm and the Pico into the rail at x = {fmt(P.PICO_BOARD_X)} mm.", "assembly 10.2, wiring 1",
             hw=[("pca9685", len(P.PCA9685_ADDRESSES)), ("pico", 1)], fig=s2),
        Step(7, "Wire the base and bolt it down", "Do [[wire-first]] to [[wire-last]] now, while the cup is open. Then bolt the "
             f"base to a {fmt(P.BENCH_BOARD_T)} mm bench board with four {_screw_label('bench')}s and nuts through its floor.",
             "assembly 10.3, 10.4", hw=[("screw_bench", len(P.BASE_MOUNT_ANGLES)), ("nut_m4", len(P.BASE_MOUNT_ANGLES))], tools=["hex"]),
        Step(7, "Hub onto the roll servo", "Fix the round horn in the hub's pocket with four screws from the servo bag, from the hub's top "
             "face, and press an M3 insert into each post from outside. With the servo centred, fit the hub on the servo's spline and fit "
             "the horn's M3 centre screw from above.", "assembly 10.5, decisions M17", printed=["roll_hub"], hw=[("insert_m3", n_hub)],
             extra=[("round_horn", "1"), ("round_horn_screw", "4"), ("m3_horn_screw", "1")], tools=["iron", "driver", "hex"], fig=s3,
             checks=[Check(f"Not checked on hardware: the round horn in the hub's pocket. The pocket is cut for a {fmt(P.MG996R_HORN_D)} mm "
                           f"horn, {fmt(P.MG996R_HORN_T)} mm thick, with screws on a {fmt(P.MG996R_HORN_SCREW_PCD)} mm circle.")]),
        Step(7, "Forearm onto the hub", f"Lower the forearm over the hub's four posts, with the ribbon through the hub's slot. Fix it with "
             f"four {_screw_label('hub')}s, one through each shell wall into a post, tightened to {fmt(D.INSERT_TORQUE_NM, 2)} N·m.",
             "assembly 10.6", hw=[("screw_hub", n_hub)], tools=["hex"], fig=s4, full=True),
    ]  # fmt: skip


def _wiring() -> list[Step]:
    flash = code_blocks("README.md", "### 3. Firmware")[0]
    cut = D.doc_num("wiring.md", r"into two (\d+) cm lengths")
    peel = D.doc_num("wiring.md", r"Peel (\d+) conductors")
    lead = D.doc_num("wiring.md", r"about (\d+) mm of lead at each end")
    strip = D.doc_num("wiring.md", r"Remove (\d+) mm of insulation")
    near = D.doc_num("wiring.md", r"within (\d+) mm of the terminal")
    return [
        Step(7, "Set board B's address", f"Bridge the A0 solder jumper on one PCA9685 with a small blob of solder. That board is B, "
             f"0x{P.PCA9685_ADDRESSES[1]:02X}. Leave board A's jumpers open, 0x{P.PCA9685_ADDRESSES[0]:02X}.", "wiring 2",
             extra=[("solder", "")], tools=["iron"], key="wire-first"),
        Step(7, "Logic wiring", "Wire the Pico to board A's logic header as in the pin map, chain board B from board A's second header, "
             "and solder one 1 kΩ pull-up from the OE line to 3V3 near the Pico.", "wiring 2", extra=[("resistor", "1"), ("solder", "")],
             tools=["iron", "strippers"]),
        Step(7, "Mains and the supply", f"With the cord unplugged, wire the supply's L, N and earth terminals and fit the terminal cover. "
             f"Set the 115/230 V input switch to your mains. Lay the supply flat on the bench, {fmt(P.PSU_BENCH_GAP)} mm from the roll base on the "
             "cable-hole side.", "safety 1, wiring 1", hw=[("psu", 1)], extra=[("mains", "1")], tools=["driver"],
             checks=[Check("The wrong switch setting can destroy the supply. Never touch the terminals or the trimmer with the cord plugged in.")]),
        Step(7, "Power lead", f"Fit the fuse holder with its {fmt(P.SUPPLY_FUSE_A)} A fuse in the supply's +V lead, within {near} mm of the "
             f"terminal. Run 16 AWG to the XT60 and on to both boards' terminal blocks as in the power diagram. Strip {strip} mm at each end and "
             "tin it.", "wiring 3", hw=[("fuse", 1), ("xt60", 1)], extra=[("wire16", ""), ("solder", "")], tools=["iron", "strippers"],
             checks=[Check(f"Never fit a fuse larger than {fmt(P.SUPPLY_FUSE_A)} A and never bridge the holder. Every ground meets at one point, "
                           "the supply's -V terminal.")]),
        Step(7, "Ribbon clock spring", f"Cut the ribbon into two {cut} cm lengths, peel {peel} conductors off each and stack them. Wind the "
             f"band {fmt(P.RIBBON_SPRING_TURNS, 2)} turns at {fmt(P.RIBBON_SLOT_R)} mm radius in the roll base, with about {lead} mm of lead at each "
             "end, and take it up through the hub's slot. A strip of perfboard joins it to the servo leads in the forearm.", "wiring 3",
             hw=[("ribbon", 1)], extra=[("perfboard", "1"), ("solder", "")], tools=["cutters", "iron", "strippers"]),
        Step(7, "Flash the firmware", "Install the RP2040 core, generate the configuration and compile. Hold BOOTSEL while connecting the "
             "Pico by USB, then copy <code>build/firmware/firmware.ino.uf2</code> to the drive that appears.", "README 3",
             extra=[("usb", "1")], tools=["computer"], code=flash),
        Step(7, "Meter checks, then one servo", "Pass all seven meter checks with no servo connected. Then connect one servo on "
             f"{P.JOINT_BY_NAME['forearm_roll'].code}, board B channel {P.JOINT_BY_NAME['forearm_roll'].channel}, and run the app before "
             "connecting the rest. Plug each servo into its channel with the signal wire towards the board's PWM row.", "wiring 4, 2",
             tools=["meter", "computer"], key="wire-last"),
    ]  # fmt: skip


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
    cover = S.parts(S.PALM_SIDE) + S.hw(S.palm_inserts_m2())
    s_cover = build("s-cal-cover", cover, [(new(["palm_cover"], (0, 22, 0)), (0, 22, 0)), *each(S.cover_screws(), (0, 18, 0), start=(0, 40, 0))],
                    V_DORSAL, fit=HALF)  # fmt: skip
    unrouted = " and ".join(P.JOINT_BY_NAME[n].code for n in P.UNROUTED_JOINTS)
    skip = wrist_presets()
    return [
        Step(8, "Connect", "Find the Pico's serial port and start the app on it. The app reads the firmware's joint limits and refuses to "
             "start if they differ from <code>cad/parameters.py</code>. For the steps below, start <code>uv run python -i</code> from the "
             "repo root and paste the helper.", "calibration 1", tools=["computer"], code=blocks[0] + "\n" + blocks[1],
             checks=[Check(f"You should see the app's window with {len(P.JOINTS)} sliders and the hand's status. The firmware turns the outputs "
                           f"off {P.COMMAND_TIMEOUT_MS} ms after the last command, so a terminal typed by hand cannot hold a pose.")]),
        Step(8, "Centre the servos", f"Command every joint to mid-range. Each servo moves to its centre, {D.SERVO_CENTRE_US} µs, and stays "
             "there with the power off." + (f" Then unplug the {unrouted} leads." if unrouted else ""), "calibration 1, 2",
             tools=["computer"], code=code_blocks("calibration.md", "## 2. Centre the servos")[0]),
        Step(8, "Set each tendon pair", f"Power off. For each joint{' but ' + unrouted if unrouted else ''}: set it to its mid-range angle with the gauge, pull "
             "both tendons of the pair taut by hand without moving the joint, and close the second crimp against the spool's seat. Each "
             f"joint must then hold its angle with less than {play}° of play.", "calibration 1, 3", tools=["gauge", "crimper"]),
        Step(8, "Trim each joint", f"Hold mid-range, measure the joint, and set its trim to minus the error times the joint's ratio (a "
             f"positive trim raises the angle on every joint), within "
             f"±{fmt(P.CAL_TRIM_LIMIT_DEG)} servo degrees, and within ±{fmt(P.WRIST_SERVO_END_MARGIN_DEG)} for a wrist joint. Repeat until every "
             f"fitted joint is within {within}°, then save the trims." + (f" {unrouted} get no trim until their ropes are routed." if unrouted else ""),
             "calibration 4", tools=["gauge", "computer"], code=trim[0] + "\n" + trim[1]),
        Step(8, "Check the range and the scale", f"Command each fitted joint {rise}° above mid-range, then to its low and high limit, and "
             f"measure it. If a joint is more than {short}° short of or past a limit at both ends, correct its ratio in "
             "<code>cad/parameters.py</code>, regenerate <code>firmware/config.h</code> and reflash.", "calibration 5",
             tools=["gauge", "computer"], code=rng, table=_rising_table(),
             checks=[Check(f"Direction first. On each joint's first move, {rise}° up from mid-range, it must move the way the table says. If "
                           "every joint on one servo model goes the other way, that model turns the other way from what the firmware was "
                           "generated for, or was not reflashed: redo [[bench]]. If one joint alone does, its two tendons are in each other's "
                           "seats: swap them. No trim or ratio corrects a direction. Stop and leave that joint's tendons loose until it is right."),
                     Check(f"If a servo hums at a limit without moving, lower the command. A stalled MG90S draws about {fmt(P.MG90S_STALL_A)} A, "
                           f"a stalled MG996R {fmt(P.MG996R_STALL_A)} A, and both heat up within seconds.")]),
        Step(8, "Cover on, trims written down", f"Run each gesture in the app{' but ' + ' and '.join(skip) if skip else ''} and look for rubbing. Fit the palm cover with four "
             f"{_screw_label('cover')}s. Write down <code>hc.trims()</code> with the date.", "calibration 6", printed=["palm_cover"],
             hw=[("screw_cover", len(P.PALM_COVER_SCREWS))], tools=["hex", "computer"], fig=s_cover),
    ]  # fmt: skip
