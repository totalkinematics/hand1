"""Lay the guide out as one HTML document: US Letter pages, a fixed grid, one stylesheet.

US Letter, because the BOM is bought from US sellers in dollars, so that is the paper the
builder has, and the 1:1 screw page is only true at 100% on the paper it was laid out for.
The text block is 186 mm wide, which also fits A4 at 100%.
"""

from __future__ import annotations

import hashlib
import html
import math
import re
from decimal import Decimal

import numpy as np

from bom import total as BOM
from cad import coupler
from cad import forearm as F
from cad import kinematics as K
from cad import parameters as P
from tools import loads as L
from tools.guide import book as B
from tools.guide import data as D
from tools.guide import scene as S
from tools.guide import solids
from tools.guide.data import fmt, md
from tools.guide.figs import ACCENT, ACCENT_DARK, Fig, label, route, side_label, tag
from tools.guide.render import INK, Item, stl, view_matrix

PAGE_W, PAGE_H = 215.9, 279.4  # US Letter, mm
MARGIN_X, TOP, BOTTOM = 15.0, 19.0, 15.0
BODY_H = PAGE_H - TOP - BOTTOM
MM_PER_PT = 25.4 / 72
BAR_MM, BAR_H = 50.0, 2.0  # the calibration bar on the 1:1 page, mm
BAR_FILL = "#141415"  # one step off the ink colour, so tests can find the bar in the PDF
CAPTION_MIN = 80.0  # a caption may be this wide under a narrower picture, mm
TITLE = "hand1 build guide"
HASH_SLOT = "0" * 16

CSS = f"""
@page {{ size: 8.5in 11in; margin: 0 }}
* {{ box-sizing: border-box }}
html, body {{ margin: 0; padding: 0 }}
body {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; font-size: 8.6pt; line-height: 1.34; color: {INK};
  font-variant-ligatures: none; font-feature-settings: "liga" 0, "clig" 0;
  -webkit-print-color-adjust: exact; print-color-adjust: exact }}
code, pre {{ font-family: Menlo, monospace; font-size: 0.86em }}
.page {{ width: {PAGE_W}mm; height: {PAGE_H}mm; position: relative; overflow: hidden; break-after: page;
  padding: {TOP}mm {MARGIN_X}mm {BOTTOM}mm {MARGIN_X}mm }}
.head {{ position: absolute; top: 9mm; left: {MARGIN_X}mm; right: {MARGIN_X}mm; display: flex; justify-content: space-between;
  font-size: 6.6pt; letter-spacing: .09em; text-transform: uppercase; border-bottom: .25mm solid {INK}; padding-bottom: 1.5mm }}
.foot {{ position: absolute; bottom: 7mm; left: {MARGIN_X}mm; right: {MARGIN_X}mm; display: flex; justify-content: space-between;
  align-items: baseline; font-size: 6.6pt; color: #555 }}
.foot b {{ font-size: 9.5pt; color: {INK} }}
.tab {{ position: absolute; right: 0; width: 7mm; height: 23mm; background: {INK}; color: #fff; display: flex; align-items: center;
  justify-content: center; border-radius: 1.2mm 0 0 1.2mm; font-weight: 700; font-size: 11pt }}
h1 {{ font-size: 19pt; line-height: 1.1; margin: 0 0 1.5mm; font-weight: 700; letter-spacing: -.01em }}
h2 {{ font-size: 10.5pt; margin: 5mm 0 1.6mm; font-weight: 700 }}
h1 + .lead {{ margin: 0 0 4mm; max-width: 150mm; font-size: 9.2pt }}
p {{ margin: 0 0 1.6mm }}
table.t {{ border-collapse: collapse; width: 100%; font-size: 7.3pt; line-height: 1.28 }}
table.t th {{ text-align: left; font-weight: 700; border-bottom: .25mm solid {INK}; padding: 0 1.4mm .9mm 0; vertical-align: bottom }}
table.t td {{ border-bottom: .1mm solid #bbb; padding: .8mm 1.4mm .8mm 0; vertical-align: top }}
.tools-col table.t {{ font-size: 7.0pt; line-height: 1.22 }}
.tools-col table.t td {{ padding: .45mm 1.3mm .45mm 0 }}
table.t td.r, table.t th.r {{ text-align: right; padding-right: 3mm; padding-left: 1.4mm; white-space: nowrap }}
table.t tr.cat td {{ font-weight: 700; border-bottom: .25mm solid {INK}; padding-top: 3mm }}
table.t tr.sub td {{ font-weight: 700; border-bottom: 0; padding-bottom: 1mm }}
table.t tr.sub td:first-child {{ text-align: right; padding-right: 3mm }}
table.t tr.total td {{ font-weight: 700; border-top: .25mm solid {INK}; border-bottom: .25mm solid {INK}; padding-top: 1.4mm }}
table.t small, .row small {{ font-size: 6.2pt; color: #555; display: block }}
a {{ color: inherit; text-decoration: none }}
.est {{ font-weight: 700; color: {ACCENT_DARK} }}
b.hold {{ display: block; font-size: 0.9em; color: {ACCENT_DARK} }}
.nb {{ font-weight: 700; color: {ACCENT_DARK}; white-space: nowrap }}
img.fig {{ display: block }}
.cap {{ font-size: 6.8pt; line-height: 1.25; margin-top: 1mm; max-width: 110mm }}

.stage {{ display: flex; align-items: baseline; gap: 3mm; margin: 0 0 3mm }}
.stage .k {{ font-size: 8pt; letter-spacing: .09em; text-transform: uppercase }}
.step {{ display: grid; grid-template-columns: 66mm 1fr; column-gap: 6mm; border-top: .25mm solid {INK}; padding: 2.4mm 0 3mm }}
.step.full {{ grid-template-columns: 1fr }}
.step .sl > .hd {{ display: flex; align-items: baseline; gap: 2.6mm; margin-bottom: 1.6mm }}
.num {{ font-size: 21pt; font-weight: 700; line-height: 1; letter-spacing: -.02em }}
.step h3 {{ font-size: 10pt; margin: 0; font-weight: 700; line-height: 1.15 }}
.rep {{ font-size: 10pt; font-weight: 700; border: .3mm solid {INK}; border-radius: 1mm; padding: 0 1.4mm; white-space: nowrap }}
.call {{ border: .3mm solid {INK}; border-radius: 1.6mm; padding: 1.2mm 1.6mm; margin: 0 0 2mm; display: flex; flex-wrap: wrap;
  column-gap: 3mm; row-gap: .6mm }}
.row {{ display: flex; align-items: center; gap: 1.6mm; min-height: 8mm; font-size: 7.6pt; line-height: 1.2; width: 100% }}
.row > span:last-child {{ min-width: 0; overflow-wrap: anywhere }}
.step.full .row {{ width: auto; min-width: 42mm }}
.row .th {{ width: 14mm; height: 10mm; display: flex; align-items: center; justify-content: center; flex: none }}
.row .q {{ font-weight: 700; font-size: 9.5pt; min-width: 6mm; text-align: right; flex: none }}
.check {{ border-left: 1.1mm solid {ACCENT}; padding: .6mm 0 .8mm 2mm; margin: 1.6mm 0; font-size: 7.8pt }}
.check b.k {{ display: block; font-size: 6.2pt; letter-spacing: .09em; text-transform: uppercase; color: {ACCENT_DARK} }}
.meta {{ font-size: 6.4pt; color: #555; margin-top: 1.4mm }}
.sr {{ display: flex; align-items: center; justify-content: center; gap: 4mm; flex-wrap: wrap }}
.step.full .top {{ display: grid; grid-template-columns: 66mm 1fr; column-gap: 6mm }}
.under {{ grid-column: 1 / -1; margin-top: 1.6mm }}
pre {{ background: #f2f2f0; border-radius: 1mm; padding: 1.4mm 1.8mm; margin: 1.4mm 0 0; font-size: 6.4pt; line-height: 1.35;
  white-space: pre-wrap; overflow-wrap: anywhere }}
.note {{ font-size: 7.6pt; margin: 1.4mm 0 0 }}

.cover h1 {{ font-size: 54pt; letter-spacing: -.03em; margin: 0 }}
.cover .sub {{ font-size: 13pt; margin: 1mm 0 0 }}
.cover .art {{ position: absolute; left: 0; right: 0; top: 58mm; display: flex; justify-content: center }}
.cover .ver {{ position: absolute; left: {MARGIN_X}mm; right: {MARGIN_X}mm; bottom: 14mm; display: flex; justify-content: space-between;
  border-top: .25mm solid {INK}; padding-top: 2mm; font-size: 8pt }}
.cols2 {{ display: grid; grid-template-columns: 1fr 1fr; column-gap: 8mm }}
.twocol {{ align-items: start }}
.cols3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; column-gap: 6mm }}
.grid5 {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 2mm 2mm }}
.cell {{ border: .2mm solid #bbb; border-radius: 1.4mm; padding: 1.2mm 1.4mm; font-size: 6.6pt; line-height: 1.25; min-height: 39mm }}
.cell .th {{ height: 22mm; display: flex; align-items: center; justify-content: center }}
.cell b {{ font-size: 7.2pt; display: block; overflow-wrap: anywhere }}
.bag {{ border-top: .25mm solid {INK}; padding: 1.4mm 0 1.6mm; display: grid; grid-template-columns: 30mm 1fr; column-gap: 4mm }}
.bag .n {{ font-size: 15pt; font-weight: 700; line-height: 1 }}
.bag .items {{ display: grid; grid-template-columns: repeat(3, 1fr); column-gap: 3mm; row-gap: 0 }}
.bag .row {{ min-width: 0 }}
ol.list, ul.list {{ margin: 0; padding-left: 4.4mm }}
ol.list li, ul.list li {{ margin-bottom: 1.1mm }}
svg text {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; font-variant-ligatures: none; font-feature-settings: "liga" 0, "clig" 0 }}
"""


# --- Small pieces ------------------------------------------------------------------
class Doc:
    """Collects the pages and every figure they use."""

    def __init__(self) -> None:
        self.pages: list[tuple[str, str, str, str]] = []  # (tab, section, body, extra class)
        self.figs: dict[str, Fig] = {}
        self.anchors: dict[str, int] = {}

    def img(self, fig: Fig, cls: str = "fig") -> str:
        self.figs[fig.name] = fig
        w, h = fig.size_mm()
        tag_ = f'<img class="{cls}" src="{fig.file}?k={fig.key()}" style="width:{w:.1f}mm;height:{h:.1f}mm" alt="{fig.name}">'
        # a caption wraps under its own picture, so two pictures with long captions still stand side by side
        return f"<div class=figc style='max-width:{max(w, CAPTION_MIN):.1f}mm'>{tag_}<div class=cap>{fig.caption}</div></div>" if fig.caption else tag_

    def page(self, tab: str, section: str, body: str, cls: str = "", anchor: str = "") -> None:
        if anchor:
            self.anchors[anchor] = len(self.pages) + 1
        self.pages.append((tab, section, body, cls))


def esc(text: str) -> str:
    return html.escape(text, quote=False)


def table(rows: list[list[str]], right: tuple[int, ...] = (), raw: bool = False) -> str:
    def cell(tagname: str, i: int, c: str) -> str:
        return f"<{tagname}{' class=r' if i in right else ''}>{c if raw else md(c)}</{tagname}>"

    head = "".join(cell("th", i, c) for i, c in enumerate(rows[0]))
    body = "".join("<tr>" + "".join(cell("td", i, c) for i, c in enumerate(r)) + "</tr>" for r in rows[1:])
    return f"<table class=t><tr>{head}</tr>{body}</table>"


def two_col(rows: list[list[str]], right: tuple[int, ...] = ()) -> str:
    """A long table set as two tables side by side, each under its own header row."""
    half = -(-(len(rows) - 1) // 2)
    return f"<div class='cols2 twocol'>{table([rows[0], *rows[1 : 1 + half]], right)}{table([rows[0], *rows[1 + half :]], right)}</div>"


THUMB_VIEW = view_matrix(38, 24)


def part_thumb(part: str, fit=(14.0, 10.0), prefix: str = "t") -> Fig:
    p = D.PRINTED[part]
    return Fig(f"{prefix}-{part}", [Item(stl(p.file), np.eye(4), "old")], THUMB_VIEW, fit, max_scale=1.2, pad=(0.4, 0.4, 0.4, 0.4))


def hw_thumb(key: str) -> Fig | None:
    lay = S.to((1, 0, 0))
    mesh = None
    if key == "bearing":
        mesh = (solids.bearing(), lay)
    elif key == "dowel3":
        mesh = (solids.dowel(P.BEARING_AXLE_D, S.AXLE_LEN), lay)
    elif key == "dowel2":
        mesh = (solids.dowel(P.PIVOT_PIN_DIAMETER, D.bom_number(r"2 x (\d+) mm", r"dowel pin 2 x")), lay)
    elif key in ("insert_m3", "insert_m2"):
        mesh = (solids.insert(key[-2:]), lay)
    elif key == "nut_m3":
        mesh = (solids.nut(), lay)
    elif key == "washer_wrist":
        mesh = (solids.washer(), lay)
    elif key.startswith("screw_"):
        s = D.SCREWS[key[6:]]
        mesh = (solids.screw(s.thread, float(s.length)), lay)
    elif key == "mg90s":
        mesh = (solids.mg90s(*F.slots()[0][1:]), S.to((0, 1, 0)))
    elif key == "mg996r":
        mesh = (solids.roll_servo(), np.eye(4))
    elif key == "pca9685":
        mesh = (solids.pca9685(), np.eye(4))
    elif key == "pico":
        mesh = (solids.pico(), np.eye(4))
    elif key == "psu":
        mesh = (solids.psu(), np.eye(4))
    if mesh is None:
        return None
    return Fig(f"h-{key}", [Item(mesh[0], mesh[1], "metal")], THUMB_VIEW, (14.0, 10.0), max_scale=1.6, pad=(0.4, 0.4, 0.4, 0.4))


def wbr(name: str) -> str:
    """A part's name, free to wrap after an underscore and nowhere else."""
    return name.replace("_", "_<wbr>")


def row(doc: Doc, thumb: Fig | None, qty: str, text: str, note: str = "") -> str:
    th = doc.img(thumb) if thumb else ""
    small = f"<small>{note}</small>" if note else ""
    return f'<div class=row><span class=th>{th}</span><span class=q>{qty}</span><span>{text}{small}</span></div>'


_COUNTED_NOTE = re.compile(r"^(\d+)\s*(?:\((.+)\)|,\s*(.+))$")


def _parse_extra_qty(qty: str) -> tuple[int | None, str]:
    """Split a step extra's quantity string into (integer_count_or_None, detail_note)."""
    if qty.isdigit():
        return int(qty), ""
    m = _COUNTED_NOTE.match(qty)
    if m:
        return int(m.group(1)), (m.group(2) or m.group(3)).strip()
    return None, qty


def extra_row(doc: Doc, key: str, qty: str) -> str:
    text, origin = B.EXTRAS[key]
    n, detail = _parse_extra_qty(qty)
    note = f"<span class=nb>{origin}</span>" if origin == "not in the BOM" else (origin if origin != "BOM" else "")
    return row(doc, None, f"{n}×" if n is not None else "", text, " ".join(x for x in (detail, note) if x))


# --- Steps -------------------------------------------------------------------------
def callout(doc: Doc, step: B.Step) -> str:
    rows = []
    shown = step.show if step.show is not None else [(p, p, D.PRINTED[p].qty) for p in step.printed]
    for part, text, count in shown:
        # a step drawn for one finger and done for each names the file it is drawn with
        note = f"{wbr(part)} and the other fingers'" if step.repeat > 1 and text != part else ""
        rows.append(row(doc, part_thumb(part), f"{count}×", wbr(text), note))
    for key, count, *note in step.hw:
        rows.append(row(doc, hw_thumb(key), f"{count}×", B.HW_LABEL[key], note[0] if note else ""))
    for key, qty in step.extra:
        rows.append(extra_row(doc, key, qty))
    return f"<div class=call>{''.join(rows)}</div>" if rows else ""


UNIT = re.compile(r"(\d) (mm|cm|kg|g|N|A|V|ms|µs|°C|AWG|turns)\b")
RANGE = re.compile(r"(\d+(?:\.\d+)?–\d+(?:\.\d+)?°?)")


def tidy(text: str) -> str:
    """Keep a number with its unit, and a range in one piece, when a line breaks."""
    return RANGE.sub(r"<span style='white-space:nowrap'>\1</span>", UNIT.sub("\\1\u00a0\\2", text))


def step_html(doc: Doc, step: B.Step) -> str:
    rep = f"<span class=rep>×{step.repeat}</span>" if step.repeat > 1 else ""
    head = f"<div class=hd><span class=num>{step.n}</span><h3>{esc(step.title)}</h3>{rep}</div>"
    checks = "".join(f"<div class=check><b class=k>Check before you continue</b>{tidy(c.text)}</div>" for c in step.checks)
    tools = " · ".join(B.TOOLS[t][0] for t in step.tools)
    meta = f"<div class=meta>{'<b>Tools</b> ' + tools + '<br>' if tools else ''}<b>Source</b> {esc(step.src)}</div>"
    text = f"<p>{tidy(step.text)}</p>" if step.text else ""
    figs = "".join(doc.img(f) for f in ([step.fig] if step.fig else []) + step.more)
    code = (f"<p class=note>{step.code_note}</p>" if step.code_note else "") + (f"<pre>{esc(step.code.rstrip())}</pre>" if step.code else "")
    under = code + (f"<div style='margin-top:2mm'>{step.table}</div>" if step.table else "") if step.code_first else (step.table or "") + code
    under = f"<div class=under>{under}</div>" if under else ""
    if step.full:
        top = f"<div class=top><div class=sl>{head}{callout(doc, step)}</div><div>{text}{checks}{meta}</div></div>"
        return f"<section class='step full'>{top}{under}<div class=sr style='margin-top:2mm'>{figs}</div></section>"
    left = f"<div class=sl>{head}{callout(doc, step)}{text}{checks}{meta}</div>"
    right = f"<div class=sr>{figs}</div>" if figs else "<div></div>"
    if not figs:  # no picture: the text takes the full width, in two columns
        return f"<section class='step full'><div class=top><div class=sl>{head}{callout(doc, step)}</div><div>{text}{checks}{meta}</div></div>{under}</section>"
    return f"<section class=step>{left}{right}{under}</section>"


def _lines(text: str, per_line: int) -> int:
    plain = re.sub(r"<[^>]+>", "", text)
    return max(1, math.ceil(len(plain) / per_line))


def _table_height(table_html: str) -> float:
    """A table's height: 4.9 mm a row, plus a line for each line past the first that its fullest cell takes. A
    cell is taken to hold about 150 characters a line shared between the row's columns, since each cell wraps
    in its own column and not across the row. A two-column table is half as tall."""
    h = 0.0
    for r in re.findall(r"<tr.*?</tr>", table_html, re.S):
        cells = [len(re.sub(r"<[^>]+>", "", c)) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)] or [len(re.sub(r"<[^>]+>", "", r))]
        per_line = max(18.0, 150.0 / len(cells))
        h += 4.9 + 3.3 * max(0, max(math.ceil(n / per_line) for n in cells) - 1)
    return h / 2 + 5 if "twocol" in table_html else h


def step_height(step: B.Step) -> float:
    """Estimated height of a step block in mm, for packing pages. tools.guide's Chrome
    measurement refuses to print a page whose content passes the footer, so an estimate
    that runs short stops the build instead of clipping a page."""
    rows = len(step.show if step.show is not None else step.printed) + len(step.hw) + len(step.extra)
    figs = ([step.fig] if step.fig else []) + step.more
    wide = step.full or not figs
    noted = sum(1 for _, qty in step.extra if qty)  # an extra's quantity is a second line under its name (.row small)
    call = (rows * 8.4 + noted * 3.0 + 4.5) if rows else 0.0
    per = 84 if wide else 50
    words = (_lines(step.text, per) * 4.05 if step.text else 0) + sum(4.6 + _lines(c.text, per + 6) * 3.7 + 3.2 for c in step.checks) + 4.5
    under = 0.0
    if step.table:
        under += 3 + _table_height(step.table)
    if step.code:
        under += 5 + 3.1 * sum(_lines(ln, B.PRE_COLS) for ln in step.code.rstrip().splitlines())
        under += 3.6 * _lines(step.code_note, 130) + 1.5 if step.code_note else 0.0
    head = 9.0 + (4.0 if len(step.title) > 26 and not wide else 0.0)
    if wide:
        fig_h = 0.0
        if figs:
            sizes = [f.size_mm() for f in figs]
            one_row = sum(w for w, _ in sizes) + 4 * (len(sizes) - 1) <= PAGE_W - 2 * MARGIN_X + 0.5
            fig_h = (max(h for _, h in sizes) if one_row else sum(h for _, h in sizes) + 4 * (len(sizes) - 1)) + 2
            fig_h += 7.0 if any(f.caption for f in figs) else 0.0
        return max(head + call, words) + under + fig_h + 6
    return max(head + call + words, max(f.size_mm()[1] + (7.0 if f.caption else 0.0) for f in figs)) + under + 6


def stage_pages(doc: Doc, stage: int, steps: list[B.Step], title: str | None = None, intro: str = "", first_extra: float = 0.0,
                tail: tuple[str, float] | None = None, anchor: str = "") -> None:
    """Pack a stage's steps onto pages. `tail` is (html, height in mm) to set after the last step."""
    name = title or B.STAGES[stage]
    budget = BODY_H - 3
    pages: list[list[B.Step]] = [[]]
    used = 13.0 + first_extra
    for s in steps:
        h = step_height(s)
        if pages[-1] and used + h > budget:
            pages.append([])
            used = 0.0
        pages[-1].append(s)
        used += h
    tails = [""] * len(pages)
    if tail:
        if used + tail[1] > budget:
            pages.append([])
            tails.append("")
        tails[-1] = tail[0]
    for k, group in enumerate(pages):
        head = ""
        if k == 0:
            head = f"<div class=stage><h1>{esc(name)}</h1><span class=k>Stage {stage} · steps {steps[0].n}–{steps[-1].n}</span></div>{intro}"
        doc.page(str(stage), name, head + "".join(step_html(doc, s) for s in group) + tails[k], anchor=anchor if k == 0 else "")


# --- Front matter ------------------------------------------------------------------
POSE = {
    **{f"{f}_mcp_flex": 12.0 for f in P.FINGER_NAMES}, **{f"{f}_pip_flex": 18.0 for f in P.FINGER_NAMES},
    "thumb_cmc_rot": 30.0, "thumb_cmc_abd": 25.0, "thumb_mcp_flex": 15.0,
}  # fmt: skip


def posed(q: dict[str, float], cls: str = "old") -> list[Item]:
    T = K.instance_transforms(q)
    return [Item(stl(i.stl), T[i.name], cls) for i in K.INSTANCES]


def cover(doc: Doc) -> None:
    sha, date = D.source_revision()
    art = Fig("cover", posed(POSE), view_matrix(52, 16), (170.0, 196.0), max_scale=0.42)
    n = len(P.JOINTS)
    body = (
        f"<h1>hand1</h1><p class=sub>Build guide · {n}-DoF tendon hand, wrist, forearm and roll base</p>"
        f"<div class=art>{doc.img(art)}</div>"
        f"<div class=ver><span>Generated from totalkinematics/hand1 at <b>{sha}</b>, {date}</span>"
        f"<span>{len(D.PRINTED)} STL files · {sum(p.qty for p in D.PRINTED.values())} prints · {len(D.BOM_LINES)} BOM lines · "
        f"${BOM.total(D.BOM_LINES)} USD</span></div>"
    )
    doc.pages.append(("", "", body, "cover"))


def overview(doc: Doc) -> None:
    T = S.LINK0
    code = lambda name: P.JOINT_BY_NAME[name].code  # noqa: E731
    marks = []
    for f in P.FINGER_NAMES:
        k = T[f"{f}_knuckle"]
        marks += [
            tag(K.point(k, y=S.HT, z=-P.KNUCKLE_ABD_TO_FLEX), code(f"{f}_mcp_abd"), 0, 1.2),
            tag(K.point(k, y=S.HT), code(f"{f}_mcp_flex"), 0, -1.2),
            tag(K.point(T[f"{f}_intermediate"], y=S.HT), code(f"{f}_pip_flex")),
        ]
    marks += [
        tag(K.point(T["thumb_rotor"], z=4.0), code("thumb_cmc_rot"), -6, 5),
        tag(K.point(T["thumb_metacarpal"]), code("thumb_cmc_abd"), -2, 0),
        tag(K.point(T["thumb_proximal"]), code("thumb_mcp_flex")),
        tag((S.W.CHEEK_OUT, 0, 0), code("wrist_pitch"), -7, 2),
        tag((0, S.W.CHEEK_OUT, 0), code("wrist_yaw"), 11, -2),
        tag((0, P.FOREARM_BASE_DIAMETER / 2, F.Z_END), code("forearm_roll"), 0, 5),
        side_label(K.point(T["middle_proximal"], z=30.0), "Fingers", "r", -10),
        side_label((-P.PALM_WIDTH / 2, 0, P.WRIST_TO_PALM + 50), "Palm", "r", 0),
        side_label(K.point(T["thumb_proximal"], z=10.0), "Thumb", "l", -6),
        side_label((0, S.W.CHEEK_OUT, -4), "Wrist", "r", 8),
        side_label((-P.FOREARM_DIAMETER / 2, 0, -120), "Forearm", "r", 0),
        side_label((-P.FOREARM_BASE_DIAMETER / 2, 0, F.BASE_Z0 + 30), "Roll base", "r", 0),
    ]
    art = Fig("overview", posed({}), view_matrix(72, 12), (120.0, 218.0), marks, max_scale=0.47, pad=(20, 2, 24, 8))
    count = {m: D.N_SERVO[m] for m in D.N_SERVO}
    groups = [
        ("Fingers", "J01–J12", "Four fingers, three driven joints each: MCP abduction, MCP flex, PIP flex. The DIP is coupled to the PIP."),
        ("Palm", "", "One body with the four knuckle slots, the tendon cavity under a cover, and the thenar pocket."),
        ("Thumb", "J13–J15", f"A {P.THUMB_PINION_TEETH}:{P.THUMB_DRIVEN_TEETH} gear turret for opposition, then CMC and MCP flex."),
        ("Wrist", "J16–J17", "A gimbal: base, ring and hand mount, on four pivots."),
        ("Forearm and roll base", "J18", f"A spine with {count['MG90S']} MG90S and two MG996R between two shells, on a hub that an MG996R "
         "turns in the fixed base. The Pico and both PCA9685 boards sit beside it."),
    ]  # fmt: skip
    side_html = "".join(f"<h2>{g}{' · ' + j if j else ''}</h2><p>{t}</p>" for g, j, t in groups)
    rows = [["Joint", "Name", "Servo", "Range"]] + [[j.code, j.name, j.servo, f"{fmt(j.lo)}° to {fmt(j.hi)}°"] for j in P.JOINTS]
    body = (
        "<h1>What you are building</h1>"
        f"<p class=lead>{len(P.JOINTS)} joints, each with its own servo, pulled by pairs of steel tendons. Frame: +Z towards the fingertips, "
        "+X towards the thumb, +Y towards the back of the hand.</p>"
        f"<div style='display:grid;grid-template-columns:1fr 60mm;column-gap:6mm'><div>{doc.img(art)}</div>"
        f"<div>{side_html}<h2>Joints</h2>{table(rows)}</div></div>"
    )
    doc.page("0", B.STAGES[0], body)


def bed_need() -> str:
    """The bed the prints need, from their footprints in the docs' orientation: the longest print that must lie
    square along the bed sets its length, and the longest of all lies along the diagonal."""
    along = max((p for p in D.PRINTED.values() if not is_diagonal(p)), key=lambda p: footprint(p)[0])
    across = max((p for p in D.PRINTED.values() if is_diagonal(p)), key=lambda p: footprint(p)[0], default=None)
    tall = max(D.PRINTED.values(), key=lambda p: p.bbox[orientation(p)[1]] if orientation(p)[1] is not None else 0.0)
    need = footprint(along)[0]
    if across is None:
        text = (f"The bed must be at least {fmt(need)} mm long: <code>{along.part}</code> is {fmt(need)} mm and lies square along it, so a "
                f"{fmt(P.PRINT_BED[0])} mm bed leaves {fmt((P.PRINT_BED[0] - need) / 2, 2)} mm at each end.")
    else:
        a, b = footprint(across)
        square = (a + b) / math.sqrt(2)
        text = (f"The bed must be at least {fmt(max(square, need))} mm square: the longest print, <code>{across.part}</code> at {fmt(a)} mm, "
                f"lies along the diagonal, which takes a square of {fmt(square)} mm. The longest that lies square along the bed is "
                f"<code>{along.part}</code>, {fmt(need)} mm, so each forearm shell is printed in two lengths.")
    height = tall.bbox[orientation(tall)[1]]
    return text + f" The tallest print, <code>{tall.part}</code>, stands {fmt(height)} mm. Everything fits {' × '.join(fmt(b) for b in P.PRINT_BED)} mm."


def tools_page(doc: Doc, steps: list[B.Step]) -> None:
    uses: dict[str, list[int]] = {}
    for s in steps:
        for t in s.tools:
            uses.setdefault(t, []).append(s.n)
    settings = D.md_table("assembly.md", "## 2. Printing", 0)
    printer = (
        f"<p>{bed_need()} Material and settings as the docs give them:</p>{table(settings)}"
        "<p style='margin-top:1mm'>Which parts need supports is noted part by part in the print plan, from page {{page:print}}.</p>"
        f"<p style='margin-top:2mm'><b>The fingertip pads are {P.PAD_MATERIAL}, and TPU needs a direct-drive extruder.</b> A Bowden printer may not "
        f"feed it. Without one, cut the pads from {fmt(P.FINGER_PAD_THICKNESS)} mm rubber sheet (the option in the BOM's TPU line).</p>"
    )
    rows = [["Tool", "Used for", "Steps"]]
    for key, (name, why) in B.TOOLS.items():
        if key in uses:
            rows.append([name, why, ", ".join(map(str, uses[key]))])
    unused = [k for k in B.TOOLS if k not in uses]
    assert not unused, f"tools no step uses: {unused}"
    setup = B.code_blocks("README.md", "### 1. Python environment")[0]
    consum = [["Also needed", "Steps", "In the BOM?"]]
    for key, (name, origin) in B.EXTRAS.items():
        if key not in B.CONSUMABLES:
            continue
        ns = [s.n for s in steps if any(k == key for k, _ in s.extra)]
        if ns:
            consum.append([name, ", ".join(map(str, ns)), "in the BOM" if origin == "BOM" else "<span class=nb>not in the BOM</span>"])
    body = (
        "<h1>Tools and equipment</h1><p class=lead>Only what a step uses. "
        "<span class=nb>None of the tools is in the BOM</span>: the BOM buys the hand's parts, not the bench.</p>"
        f"<div class=cols2><div><h2>Printer</h2>{printer}<h2>Computer</h2><p>Install uv and arduino-cli, then from the repo root:</p>"
        f"<pre>{esc(setup.rstrip())}</pre><p style='margin-top:2mm'>The RP2040 core for arduino-cli is installed in [[flash]]. The Pico is "
        "powered and programmed over USB.</p>"
        "</div>"
        f"<div class=tools-col><h2>Hand tools and instruments</h2>{table(rows)}</div></div>"
    )
    doc.page("0", B.STAGES[0], body, anchor="tools")
    doc.page("0", B.STAGES[0], "<h1>Consumables and bench parts</h1><p class=lead>What the steps use besides the parts in their boxes, "
             f"with the steps that use each.</p>{table(consum, raw=True)}", anchor="consumables")


def estimate_flag(line: BOM.Line) -> str:
    if line.note.startswith("Estimate"):
        return "estimate"
    return "part estimate" if "as an estimate" in line.note else ""


def shopping(doc: Doc) -> None:
    lines = D.BOM_LINES
    cats: dict[str, list[BOM.Line]] = {}
    for ln in lines:
        cats.setdefault(ln.category, []).append(ln)
    sub = BOM.by_category(lines)
    dates = sorted({D.price_date(ln) for ln in lines} - {""})
    est = sum((ln.total for ln in lines if estimate_flag(ln) == "estimate"), Decimal("0.00"))
    rows = ""
    for cat, group in cats.items():
        rows += f"<tr class=cat><td colspan=6>{esc(cat)}</td></tr>"  # a heading above its lines, so the subtotal under them reads as theirs
        for ln in group:
            flag = estimate_flag(ln)
            when = D.price_date(ln) or "–"
            # a hold or a rule for choosing the part, so the shopping list cannot buy what the docs hold back
            # (Neon re-check 2026-12-02, hand1-hardware-6 R6-1)
            gate = re.search(r"On hold[^:]*|Choose before ordering:[^.]*", ln.note)
            gate_html = f"<b class=hold>{esc(gate.group(0))}</b>" if gate else ""
            rows += (
                f"<tr class=bom><td>{esc(ln.part)}{gate_html}<small><a href='{html.escape(ln.link)}'>{esc(ln.link)}</a></small></td>"
                f"<td class=r>{ln.qty}</td><td>{esc(ln.supplier)}</td><td class=r>${ln.unit_price}</td><td class=r>${ln.total}</td>"
                f"<td style='white-space:nowrap'>{when}{f'<br><span class=est>{flag}</span>' if flag else ''}</td></tr>"
            )
        rows += f"<tr class=sub><td colspan=4>{esc(cat)} subtotal</td><td class=r>${sub[cat]}</td><td></td></tr>"
    rows += f"<tr class=total><td colspan=4>Total, {len(lines)} lines</td><td class=r id=bomtotal>${BOM.total(lines)}</td><td>USD</td></tr>"
    head = "<tr><th>Part and link</th><th class=r>Qty</th><th>Seller</th><th class=r>Unit</th><th class=r>Line</th><th>Price read</th></tr>"
    half = len(lines) // 2
    intro = (
        f"<p class=lead>The BOM, line for line, from <code>bom/bom.csv</code>. Prices were read on {' and '.join(dates)}; a line marked "
        f"<span class=est>estimate</span> has no page read behind it (${est} of the total), and the second MG996R pack is the "
        f"<span class=est>part estimate</span>. The BOM's Note column, in the repo, lists alternates and what to reject.</p>"
    )
    del half
    # As many pages as it takes: split the table where each page fits.
    parts = re.findall(r"<tr class=(?:bom|sub|cat|total)>.*?</tr>", rows, re.S)
    assert "".join(parts) == rows, "a row of the shopping list is left out of its pages"
    pages_: list[list[str]] = []
    while parts:
        page, used = [], 0.0
        room = BODY_H - (60 if not pages_ else 22)  # the first page also carries the intro
        while parts and used < room:
            r = parts[0]
            if "class=bom" not in r:
                used += 6.0 if "class=cat" in r else 4.6
            else:
                used += 7.9 + (3.0 if "class=hold" in r else 0) + (3.0 if len(re.sub(r"<[^>]+>", "", r.split("<b class=hold>")[0].split("<small>")[0])) > 75 else 0) + (
                    2.9 if len(re.findall(r"https://[^<]+", r)[0]) > 118 else 0)
            page.append(parts.pop(0))
        while parts and "class=sub" in parts[0]:  # a subtotal stays under its lines
            page.append(parts.pop(0))
        subs = [i for i, r in enumerate(page) if "class=sub" in r]
        if parts and subs and "class=sub" not in page[-1]:  # break at the end of a category where one ends on the page
            parts[:0], page = page[subs[-1] + 1 :], page[: subs[-1] + 1]
        while page and "class=cat" in page[-1]:  # a heading goes over the page with its lines
            parts.insert(0, page.pop())
        if parts and "class=bom" in parts[0]:  # a category that runs over the page gets its heading again
            going = re.findall(r"<tr class=cat><td colspan=6>(.*?)</td></tr>", "".join(page))[-1]
            parts.insert(0, f"<tr class=cat><td colspan=6>{going.removesuffix(', continued')}, continued</td></tr>")
        pages_.append(page)
    for i, page in enumerate(pages_):
        title, lead = ("Shopping list", intro) if i == 0 else ("Shopping list, continued", "")
        doc.page("0", B.STAGES[0], f"<h1>{title}</h1>{lead}<table class=t>{head}{''.join(page)}</table>", anchor="shopping" if i == 0 else "")
    printed = [["Printed part", "Qty", "Volume, cm³", "Solid, g"]]
    small = lambda v: f"{v:.1f}" if round(v, 1) > 0 else f"{v:.2f}"  # noqa: E731  one decimal, two for a part too small to show in one
    for p in D.PRINTED.values():
        printed.append([f"`{p.part}`", str(p.qty), small(p.qty * p.volume_mm3 / 1000), small(p.qty * p.grams)])
    total_g = sum(p.qty * p.grams for p in D.PRINTED.values())
    printed.append(["**All prints**", f"**{sum(p.qty for p in D.PRINTED.values())}**", "", f"**{fmt(total_g, 0)}**"])
    note = (
        f"<p>Filament estimate: each STL's volume from <code>stl/manifest.csv</code> times PETG at {fmt(P.PETG_DENSITY, 2)} g/cm³ "
        f"(and {P.PAD_MATERIAL} at {fmt(P.TPU_DENSITY, 2)} g/cm³), as if printed solid. That is an upper bound of {fmt(total_g, 0)} g; "
        f"at the docs' infill the parts weigh less, and supports and failed prints add to it. Allow 0.70–0.90 kg of PETG in all — "
        f"note the linked SUNLU \"1 kg\" spool lists 0.82 kg item weight, so a second spool may be needed. The five fingertip pads are "
        f"{P.PAD_MATERIAL}, about 1 g in all.</p>"
    )
    doc.page("0", B.STAGES[0], f"<h1>Print it yourself</h1>{note}{two_col(printed, right=(1, 2, 3))}")


# Which CAD axis points up on the bed, for each row of the docs' orientation table (assembly section 2).
# cad/fingers.py puts every joint bore on X; the palm, cover and shells are thin along Y; the spine stands on its X edge; gears,
# wrist parts, roll parts and spools have their flat face normal to Z.
PHALANGES = ("thumb_metacarpal", "thumb_proximal", "thumb_distal")
EARED = tuple(L.CHAIN_LINKS[chain][0] for chain in L.CHAINS)  # each chain's first link carries the coupler ear (decisions M5)
ORIENT = {  # the docs' row for a part group: (CAD axis that points up, which parts it covers)
    "Coupler links": (0, lambda p: p.part.endswith("_coupler")),
    "Fingertip pads (TPU)": (1, lambda p: p.part.endswith("_pad")),
    "First phalanges and the thumb's metacarpal": (0, lambda p: p.part in EARED),
    "Other phalanges and knuckle blocks": (0, lambda p: p.group in P.FINGER_NAMES or p.part in PHALANGES),
    "Palm": (1, lambda p: p.part == "palm"),
    "Palm cover": (1, lambda p: p.part == "palm_cover"),
    "Spine": (0, lambda p: p.part == "forearm_spine"),
    "Forearm shells": (1, lambda p: p.part.startswith("forearm_shell")),
    "Thumb base": (2, lambda p: p.part == "thumb_base"),
    "Thumb pinion and rotor": (2, lambda p: p.part in ("thumb_pinion", "thumb_rotor")),
    "Wrist ring, base, hand mount": (2, lambda p: p.group == "wrist"),
    "Roll base": (2, lambda p: p.part == "roll_base"),
    "Roll hub": (2, lambda p: p.part == "roll_hub"),
    "Roll coil floor": (2, lambda p: p.part == "roll_coil_floor"),
    "Servo spools": (2, lambda p: "spool" in p.part),
    "Wrist forks and yaw brackets": (1, lambda p: p.part.startswith(("wrist_fork", "wrist_yaw_bracket"))),
    "Wrist sheaves": (2, lambda p: p.part.startswith("wrist_sheave")),
}


def orientation(p: D.Printed) -> tuple[str, int | None]:
    """(the docs' words for how the part lies on the bed, the CAD axis that points up)."""
    rows = {r[0]: r[1] for r in D.md_table("assembly.md", "## 2. Printing", 1)[1:]}
    for name, (axis, match) in ORIENT.items():
        if match(p):
            return rows[name], axis
    return "", None


def footprint(p: D.Printed) -> tuple[float, float]:
    """A print's footprint on the bed in the docs' orientation, longer side first."""
    _, axis = orientation(p)
    dims = sorted((d for k, d in enumerate(p.bbox) if k != axis), reverse=True) if axis is not None else sorted(p.bbox, reverse=True)[:2]
    return dims[0], dims[1]


PLATE_GAP = 5.0


def is_diagonal(p: D.Printed) -> bool:
    """Whether a print is too long to lie square on the bed with PLATE_GAP at each end, and is laid along the diagonal instead."""
    a, b = footprint(p)
    return a > P.PRINT_BED[0] - 2 * PLATE_GAP and (a + b) / math.sqrt(2) <= P.PRINT_BED[0] - 2 * PLATE_GAP


def plates() -> list[list[tuple[D.Printed, float, float, float, float]]]:
    """Print batches: every print's footprint, in the docs' orientation, shelf-packed onto beds.
    Each entry is (print, x, y, width, height) of the box it takes on the bed. A print longer than
    the bed less PLATE_GAP at each end lies along the diagonal if that fits, and takes the square
    round it; if not, it lies centred along the bed and takes a shelf of its own."""
    gap = PLATE_GAP
    bed_x, bed_y = P.PRINT_BED[0] - 2 * gap, P.PRINT_BED[1] - 2 * gap
    todo = []
    for p in D.PRINTED.values():
        a, b = footprint(p)
        if is_diagonal(p):
            a = b = (a + b) / math.sqrt(2)
        todo += [(p, a, b)] * p.qty
    materials = list(dict.fromkeys(p.material for p in D.PRINTED.values()))
    todo.sort(key=lambda t: materials.index(t[0].material))  # one material to a plate; the sort is stable, so manifest order holds within each
    out, shelf_y, shelf_h, x = [[]], 0.0, 0.0, 0.0
    for p, a, b in todo:  # manifest order keeps each subassembly together
        w, h = (a, b) if a <= bed_x or a > P.PRINT_BED[1] - 2 * gap else (b, a)
        long = w > bed_x  # centred along the bed, with what margin is left
        if x + w > bed_x or (long and x > 0):
            shelf_y, x, shelf_h = shelf_y + shelf_h + gap, 0.0, 0.0
        if shelf_y + h > bed_y or (out[-1] and out[-1][-1][0].material != p.material):
            out.append([])
            shelf_y, x, shelf_h = 0.0, 0.0, 0.0
        out[-1].append((p, (P.PRINT_BED[0] - w) / 2 if long else gap + x, gap + shelf_y, w, h))
        x += w + gap
        shelf_h = max(shelf_h, h)
    return out


def _long_prints_note() -> str:
    """What the print plan says about the prints that do not fit the bed with the usual margin."""
    out = []
    centred: dict[float, list[str]] = {}
    for p in D.PRINTED.values():
        a, _ = footprint(p)
        if is_diagonal(p):
            out.append(f"<code>{p.part}</code> is {fmt(a)} mm long and lies along the bed's diagonal.")
        elif a > P.PRINT_BED[0] - 2 * PLATE_GAP:
            centred.setdefault(a, []).append(f"<code>{p.part}</code>")
    for a, names in centred.items():
        one = len(names) == 1
        out.append(f"{' and '.join(names)} {'is' if one else 'are'} {fmt(a)} mm long: {'it lies' if one else 'each lies'} centred, with "
                   f"{fmt((P.PRINT_BED[0] - a) / 2, 2)} mm of bed left at each end, so print {'it' if one else 'them'} without a skirt or a brim.")  # fmt: skip
    return " ".join(out)


def print_plan(doc: Doc) -> None:
    batches = plates()
    where = {}
    for n, batch in enumerate(batches, start=1):
        for p, *_ in batch:
            where.setdefault(p.part, []).append(n)
    cells = []
    for p in D.PRINTED.values():
        words, axis = orientation(p)
        how = md(words) if words else "<span class=nb>orientation not in the docs</span>"
        ns = sorted(set(where[p.part]))
        cells.append(
            f"<div class=cell><div class=th>{doc.img(part_thumb(p.part, (32.0, 21.0), 'pp'))}</div><b>{p.part.replace('_', '_<wbr>')}</b>"
            f"{p.qty}× {p.material} · plate {', '.join(map(str, ns))}<br>{how}</div>"
        )
    k = 0.2  # plates drawn at 1:5
    bx, by = P.PRINT_BED[0], P.PRINT_BED[1]
    svgs = []
    for n, batch in enumerate(batches, start=1):
        rects = ""
        for p, x, y, w, h in batch:
            if is_diagonal(p):  # drawn as it lies, along the diagonal of the square it takes
                a, b = footprint(p)
                cx, cy = (x + w / 2) * k, (by - y - h / 2) * k
                rects += (
                    f'<rect x="{cx - a * k / 2:.2f}" y="{cy - b * k / 2:.2f}" width="{a * k:.2f}" height="{b * k:.2f}" fill="#E2E2DE" stroke="{INK}" '
                    f'stroke-width=".15" transform="rotate(-45 {cx:.2f} {cy:.2f})"/>'
                )
            else:
                rects += f'<rect x="{x * k:.2f}" y="{(by - y - h) * k:.2f}" width="{w * k:.2f}" height="{h * k:.2f}" fill="#E2E2DE" stroke="{INK}" stroke-width=".15"/>'

        svgs.append(
            f'<div><svg width="{bx * k}mm" height="{by * k}mm" viewBox="0 0 {bx * k} {by * k}"><rect width="{bx * k}" height="{by * k}" fill="#fff" '
            f'stroke="{INK}" stroke-width=".3"/>{rects}</svg><div style="font-size:6.6pt"><b>Plate {n}</b> · {len(batch)} print{'s' if len(batch) > 1 else ''} · {batch[0][0].material}</div></div>'
        )
    n_files, n_prints = len(D.PRINTED), sum(p.qty for p in D.PRINTED.values())
    n_tpu = sum(p.qty for p in D.PRINTED.values() if p.material != "PETG")
    per_page = 20
    for i in range(0, len(cells), per_page):
        title = "Print plan" if i == 0 else "Print plan, continued"
        intro = ""
        if i == 0:
            intro = (
                f"<p class=lead>{n_files} files, {n_prints} prints: {n_prints - n_tpu} in PETG and the {n_tpu} fingertip pads in {P.PAD_MATERIAL}, which "
                "needs a direct-drive extruder. The orientation under each part is the docs' wording. Supports only where it says so. Each picture "
                "shows the part as it sits in the hand, not as it lies on the bed, and each is scaled to its card, so the pictures do not compare in size.</p>"
            )
        doc.page("0", B.STAGES[0], f"<h1>{title}</h1>{intro}<div class=grid5>{''.join(cells[i : i + per_page])}</div>", anchor="print" if i == 0 else "")
    # The batches take a page of their own: with the wrist's sheaves and the shells in two lengths they no longer fit under the last parts.
    reprint_notice = (
        "<div class=check style='margin-top:3mm;font-size:7.6pt;line-height:1.3'><b class=k>Reprint notice (upgrading from an earlier print run)</b>"
        "If you already printed parts from an earlier revision of this repo, reprint these 34 updated STLs before assembly: "
        "<code>forearm_shell_dorsal_hub</code>, <code>forearm_shell_dorsal_wrist</code>, <code>forearm_shell_palmar_hub</code>, <code>forearm_shell_palmar_wrist</code>, "
        "<code>forearm_spine</code>, <code>roll_base</code>, <code>servo_spool_cw</code> (7×), <code>servo_spool_ccw</code> (8×, replacing legacy <code>servo_spool</code>), "
        "<code>wrist_fork_dorsal</code>, <code>wrist_fork_palmar</code>, <code>wrist_pitch_spool</code>, "
        "<code>wrist_yaw_bracket_radial</code>, <code>wrist_yaw_bracket_ulnar</code>, <code>wrist_yaw_spool</code>, "
        "<code>wrist_base</code>, <code>wrist_hand_mount</code>, <code>wrist_ring</code>, "
        "<code>palm</code>, <code>thumb_base</code>, <code>thumb_pinion</code>, <code>thumb_metacarpal</code>, <code>thumb_proximal</code>, "
        "<code>index_proximal</code>, <code>index_intermediate</code>, <code>knuckle_index</code>, "
        "<code>middle_proximal</code>, <code>middle_intermediate</code>, <code>knuckle_middle</code>, "
        "<code>ring_proximal</code>, <code>ring_intermediate</code>, <code>knuckle_ring</code>, "
        "<code>pinky_proximal</code>, <code>pinky_intermediate</code>, and <code>knuckle_pinky</code>. "
        "All other 21 STLs (distal phalanges, couplers, pads, palm cover, thumb rotor, roll hub, roll coil floor, and wrist sheaves) are unchanged.</div>"
    )
    batches_html = (
        f"<h1>Print plan: batches on a {fmt(bx)} × {fmt(by)} mm bed</h1><p class=lead>Footprints in the orientation the parts pages give, {fmt(5)} mm "
        "apart, drawn at 1:5. A plate holds one material, and the batches keep each subassembly together; your slicer may fit more per plate. "
        + _long_prints_note() + "</p>"
        f"<div style='display:flex;gap:4mm;flex-wrap:wrap'>{''.join(svgs)}</div>{reprint_notice}"
    )
    doc.page("0", B.STAGES[0], batches_html)


def sorting(doc: Doc, steps: list[B.Step]) -> None:
    bags = ""
    for stage in range(1, len(B.STAGES)):
        mine = [s for s in steps if s.stage == stage]
        items = []
        for s in mine:
            for part in s.printed:
                items.append(row(doc, part_thumb(part), f"{D.PRINTED[part].qty}×", wbr(part)))
        totals: dict[str, int] = {}
        for s in mine:
            for key, n in s.hw_total().items():
                totals[key] = totals.get(key, 0) + n
        merged: dict[str, tuple[str, int]] = {}  # one row a size: two places that take the same screw share a row
        for key, n in totals.items():
            first, count = merged.get(B.HW_LABEL[key], (key, 0))
            merged[B.HW_LABEL[key]] = (first, count + n)
        for text, (key, n) in merged.items():
            items.append(row(doc, hw_thumb(key), f"{n}×", text))
        extras: dict[str, list[str]] = {}
        for s in mine:
            for key, qty in s.extra:
                extras.setdefault(key, []).append(qty)
        for key, qtys in extras.items():
            text, origin = B.EXTRAS[key]
            parsed = [_parse_extra_qty(q) for q in qtys]
            if all(n is not None for n, _ in parsed):
                count = f"{sum(n for n, _ in parsed if n is not None)}×"
                if len(parsed) == 1:
                    detail_note = parsed[0][1]
                else:
                    details = [d if re.match(r"^\d+×", d) else f"{n}× {d}" for n, d in parsed if d]
                    detail_note = "; ".join(details)
            else:
                count, detail_note = "", ""  # counted only where every step that uses it counts it
            origin_note = "<span class=nb>not in the BOM</span>" if origin == "not in the BOM" else origin if origin != "BOM" else ""
            note = " ".join(x for x in (detail_note, origin_note) if x)
            items.append(row(doc, None, count, text, note))
        bags += (
            f"<div class=bag><div><div class=n>{stage}</div><b>{esc(B.STAGES[stage])}</b><br>"
            f"<span class=meta>steps {mine[0].n}–{mine[-1].n}</span></div><div class=items>{''.join(items)}</div></div>"
        )
    intro = (
        "<p class=lead>Sort the printed parts and the hardware into one tray per stage before you start. Counts are for the whole stage. "
        "Every screw and cut dowel is drawn at full size on page {{page:scale}}.</p>"
    )
    # The bags run over three pages: the forearm's tray, with the wrist's sheaves and brackets, has a page with the tendons'.
    chunks = bags.split("<div class=bag>")[1:]
    doc.page("0", B.STAGES[0], f"<h1>Parts sorting</h1>{intro}" + "".join("<div class=bag>" + c for c in chunks[:4]), anchor="sorting")
    doc.page("0", B.STAGES[0], "<h1>Parts sorting, continued</h1>" + "".join("<div class=bag>" + c for c in chunks[4:6]))
    doc.page("0", B.STAGES[0], "<h1>Parts sorting, continued</h1>" + "".join("<div class=bag>" + c for c in chunks[6:]))


def one_to_one(doc: Doc) -> None:
    """Every screw, insert, nut, bearing and cut dowel in side view at full size, in millimetres."""
    w = PAGE_W - 2 * MARGIN_X
    out, y = [], 6.0

    def text(x: float, yy: float, s: str, size: float = 2.5, weight: int = 400, anchor: str = "start") -> str:
        return f'<text x="{x:.2f}" y="{yy:.2f}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{esc(s)}</text>'

    def outline(x: float, yc: float, length: float, d: float, head: tuple[float, float] | None = None) -> str:
        s = ""
        if head:
            s += f'<rect x="{x - head[1]:.2f}" y="{yc - head[0] / 2:.2f}" width="{head[1]:.2f}" height="{head[0]:.2f}"/>'
        return s + f'<rect x="{x:.2f}" y="{yc - d / 2:.2f}" width="{length:.2f}" height="{d:.2f}"/>'

    bx = 3.0
    out.append(f'<rect id="bar" x="{bx}" y="{y}" width="{BAR_MM}" height="{BAR_H}" fill="{BAR_FILL}" stroke="none"/>')
    for k in range(6):
        out.append(f'<path d="M{bx + k * 10} {y + BAR_H}v2.2"/>' + text(bx + k * 10, y + 7.2, str(k * 10), 2.2, anchor="middle"))
    out.append(text(BAR_MM + 9, y + 2, f"This bar is {fmt(BAR_MM)} mm long. Print at 100%, not “fit to page”, and measure it.", 2.9, 700))
    out.append(text(BAR_MM + 9, y + 6.4, "If it is not, the outlines below are not full size.", 2.6))
    y += 17
    out.append(text(0, y, "Screws: lay the screw on its outline, head against the step", 3.2, 700))
    y += 5
    col = [0.0, w / 2]
    yy = [y, y]
    for i, s in enumerate(D.SCREWS.values()):
        c = i % 2
        hd, hh = D.ISO_HEAD[s.thread]
        out.append(outline(col[c] + 6, yy[c] + 4, s.length, s.thread, (hd, hh)))
        out.append(text(col[c] + 34, yy[c] + 3.2, f"{D.screw_name(s.key).replace(' x ', ' × ')} · {s.count}× · {s.where}", 2.7, 700))
        out.append(text(col[c] + 34, yy[c] + 6.8, s.derived, 2.25))
        yy[c] += 12
    y = max(yy) + 4
    out.append(text(0, y, "Inserts, nuts, washer and bearing", 3.2, 700))
    y += 5
    x = 0.0
    for size in ("m3", "m2"):
        od, length, thread = solids.INSERT[size]
        out.append(outline(x + 2, y + 4, length, od))
        out.append(text(x + 10, y + 3.2, f"M{fmt(thread)} insert", 2.7, 700) + text(x + 10, y + 6.8, f"{fmt(od)} mm outside × {fmt(length)} mm", 2.25))
        x += 46
    out.append(outline(x + 2, y + 4, P.M3_NUT_T, P.M3_NUT_AF))
    out.append(text(x + 8, y + 3.2, "M3 nut", 2.7, 700) + text(x + 8, y + 6.8, f"{fmt(P.M3_NUT_AF)} mm across flats", 2.25))
    x += 40
    fw = P.BEARING_FLANGE_W
    out.append(outline(x + 2, y + 4, P.PIVOT_BEARING_W - fw, P.PIVOT_BEARING_OD) + outline(x + 2 + P.PIVOT_BEARING_W - fw, y + 4, fw, P.BEARING_FLANGE_OD))
    out.append(text(x + 9, y + 3.2, "MF63ZZ", 2.7, 700))
    out.append(text(x + 9, y + 6.8, f"{fmt(P.PIVOT_BEARING_ID)} × {fmt(P.PIVOT_BEARING_OD)} × {fmt(P.PIVOT_BEARING_W)} mm, flange {fmt(P.BEARING_FLANGE_OD)} mm", 2.25))
    y += 11
    m4_af = 7.0  # ISO 4032 M4 hex nut across flats
    out.append(outline(2, y + 4, P.M4_NUT_T, m4_af))
    out.append(text(10, y + 3.2, "M4 nut", 2.7, 700) + text(10, y + 6.8, f"{fmt(m4_af)} mm across flats × {fmt(P.M4_NUT_T)} mm", 2.25))
    out.append(outline(64, y + 4, P.WRIST_WASHER_EACH_T, P.WRIST_WASHER_OD))
    out.append(text(69, y + 3.2, "No. 0 316 SS washer", 2.7, 700))
    out.append(text(69, y + 6.8, f"{fmt(P.WRIST_WASHER_ID)} × {fmt(P.WRIST_WASHER_OD)} × {fmt(P.WRIST_WASHER_EACH_T)} mm ({P.WRIST_WASHER_STACK}× stacked per wrist seat)", 2.25))
    y += 13
    out.append(text(0, y, "Dowels: cut to these lengths, then check each on its outline", 3.2, 700))
    y += 5
    d3, d2 = P.BEARING_AXLE_D, P.PIVOT_PIN_DIAMETER
    cuts: list[tuple[float, float, str]] = [
        (d3, S.AXLE_LEN, "uncut · 2× gear axles"),
        (d3, S.WRIST_DOWEL_LEN, "4× wrist pivots"),
        *((d3, length, f"{sum(1 for s in S.WB.sheaves() if s.dowel_length == length)}× {'fork' if length > 10.5 else 'yaw'} sheaves")
          for length in sorted({s.dowel_length for s in S.WB.sheaves()}, reverse=True)),
        (d3, S.STUB_LEN, f"{2 * len(P.FINGER_NAMES)}× abduction stubs"),
    ]
    names = {"index": "index", "middle": "middle", "ring": "ring", "pinky": "pinky", "thumb": "thumb"}
    for chain in L.CHAINS:
        joints = ("CMC", "MCP", "IP") if chain == "thumb" else ("MCP", "PIP", "DIP")
        for i, jn in enumerate(joints):
            n = D.dowel_len(chain, i)
            cuts.append((d2 if i == 2 else d3, n, f"{names[chain]} {jn}" + (", uncut, centred" if n < D.joint_width(chain, i) else "")))
        cuts.append((d2, float(coupler.pin_length(chain)), f"{names[chain]} coupler"))
    yy = [y, y, y]
    cols = [0.0, w / 3, 2 * w / 3]
    for i, (d, length, what) in enumerate(cuts):
        c = i % 3
        out.append(outline(cols[c] + 1, yy[c] + 2.5, length, d))
        out.append(text(cols[c] + 22, yy[c] + 3.4, f"{fmt(d)} × {fmt(length)} mm · {what}", 2.4))
        yy[c] += 7.2
    y = max(yy) + 4
    svg = (
        f'<svg width="{w:.1f}mm" height="{y:.1f}mm" viewBox="0 0 {w:.1f} {y:.1f}" fill="none" stroke="{INK}" stroke-width=".2">'
        f'<g>{"".join(out)}</g></svg>'
    ).replace("<text ", f'<text fill="{INK}" stroke="none" ')
    intro = (
        "<p class=lead>Full size; lengths from <code>cad/fasteners.py</code> (insert screws stop "
        f"{fmt(P.SCREW_BOTTOM_CLEAR)} mm short of hole bottom; M3 in inserts to {fmt(D.INSERT_TORQUE_NM, 2)} N·m, {B._firm()}). "
        "Screw kit lengths were not read: verify these six plus 16× longer ISO 4762 M2 × 6/8 (15 + 1 test) and "
        "3× longer M3 × 10/12/14/16 horn screws (wrist spools need M3 × 14/16; buy separately if omitted).</p>"
    )
    doc.page("0", B.STAGES[0], f"<h1>Screws and pins at 1:1</h1>{intro}{svg}", anchor="scale")


# --- Wiring diagrams ---------------------------------------------------------------
def _svg(w: float, h: float, body: str) -> str:
    return (
        f'<svg width="{w:.1f}mm" height="{h:.1f}mm" viewBox="0 0 {w:.1f} {h:.1f}" fill="none" stroke="{INK}" stroke-width=".25">'
        f"{body}</svg>"
    ).replace("<text ", f'<text fill="{INK}" stroke="none" ')


def _t(x: float, y: float, s: str, size: float = 2.5, weight: int = 400, anchor: str = "start", extra: str = "") -> str:
    return f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" {extra}>{esc(s)}</text>'


def pin_map_svg() -> str:
    rows = D.md_table("wiring.md", "### Pico to both PCA9685 boards")[1:]
    w, h = 186.0, 74.0
    out = [f'<rect x="2" y="6" width="44" height="{h - 8}" rx="1.5"/>', _t(24, 4, "Raspberry Pi Pico", 2.8, 700, "middle")]
    for bx, name, addr in ((92, "PCA9685 board A", P.PCA9685_ADDRESSES[0]), (146, "PCA9685 board B", P.PCA9685_ADDRESSES[1])):
        out.append(f'<rect x="{bx}" y="6" width="38" height="44" rx="1.5"/>')
        out.append(_t(bx + 19, 4, f"{name} · 0x{addr:02X}", 2.8, 700, "middle"))
    dy = 8.4
    for k, (pin, signal, pca, note) in enumerate(rows):
        y = 12 + k * dy
        out.append(_t(44, y + 0.9, pin, 2.3, 700, "end") + _t(94, y + 0.9, pca.split(" ")[0], 2.3, 700) + _t(148, y + 0.9, pca.split(" ")[0], 2.3, 700))
        out.append(f'<path d="M46 {y}H92M130 {y}H146" stroke-width=".45"/>' + _t(69, y - 1.1, signal, 2.1, anchor="middle"))
        if note:
            out.append(_t(69, y + 3.2, note.replace("(decisions E1)", "").strip(), 1.9, anchor="middle"))
    oe = 12 + 2 * dy
    v33 = 12 + 3 * dy
    out.append(f'<path d="M50 {oe}V{v33}" stroke="{ACCENT_DARK}" stroke-width=".6"/><rect x="48.6" y="{oe + 2.2}" width="2.8" height="4.0" fill="#fff" stroke="{ACCENT_DARK}" stroke-width=".4"/>')
    # E11 rail-sense divider (top 10 kOhm to +V lever, bottom 10 kOhm shunt between GP26 pin 31 and AGND pin 33) & star ground (GND pin 28)
    y_rs = 12 + 5 * dy
    y_ag = 12 + 6 * dy
    y_sg = 69.8
    out.append(_t(44, y_rs + 0.9, "GP26 (pin 31)", 2.1, 700, "end") + f'<path d="M46 {y_rs}H92" stroke="{ACCENT_DARK}" stroke-width=".45"/>')
    out.append(f'<rect x="65" y="{y_rs - 1.4}" width="8" height="2.8" fill="#fff" stroke="{ACCENT_DARK}" stroke-width=".4"/>' + _t(69, y_rs - 2.2, "10 kΩ (top)", 1.9, anchor="middle"))
    out.append(_t(94, y_rs + 0.9, "+V lever connector [rail sense E11]", 2.0))
    out.append(_t(44, y_ag + 0.9, "AGND (pin 33)", 2.1, 700, "end") + f'<path d="M46 {y_ag}H50M50 {y_rs}V{y_ag}" stroke="{ACCENT_DARK}" stroke-width=".6"/>')
    out.append(f'<circle cx="50" cy="{y_rs}" r=".75" fill="{ACCENT_DARK}" stroke="none"/><circle cx="50" cy="{y_ag}" r=".75" fill="{ACCENT_DARK}" stroke="none"/>')
    out.append(f'<rect x="48.6" y="{y_rs + 2.2}" width="2.8" height="4.0" fill="#fff" stroke="{ACCENT_DARK}" stroke-width=".4"/>' + _t(53.5, y_rs + 4.9, "10 kΩ (bottom), GP26 to AGND", 1.9))
    out.append(_t(44, y_sg + 0.9, "GND (pin 28)", 2.1, 700, "end") + f'<path d="M46 {y_sg}H92" stroke-width=".45"/>' + _t(94, y_sg + 0.9, "ground lever connector [star ground E10/E11]", 2.0))
    return _svg(w, h, "".join(out))


def channel_map_svg() -> str:
    w, cell = 186.0, 10.6
    out = []
    for b, name in enumerate(("A", "B")):
        y = 8 + b * 22
        out.append(_t(0, y + 6.4, f"Board {name}", 2.8, 700) + _t(0, y + 10, f"0x{P.PCA9685_ADDRESSES[b]:02X}", 2.3))
        for ch in range(16):
            x = 16 + ch * cell
            j = next((j for j in P.JOINTS if j.board == b and j.channel == ch), None)
            fill = "#E2E2DE" if j else "#fff"
            out.append(f'<rect x="{x:.2f}" y="{y}" width="{cell - 0.8:.2f}" height="12" rx=".8" fill="{fill}"/>')
            out.append(_t(x + (cell - 0.8) / 2, y - 1.2, str(ch), 2.0, anchor="middle"))
            if j:
                out.append(_t(x + (cell - 0.8) / 2, y + 5.4, j.code, 2.6, 700, "middle"))
                out.append(_t(x + (cell - 0.8) / 2, y + 9.4, j.servo, 1.55, anchor="middle"))
    return _svg(w, 46.0, "".join(out))


GROUND_BYPASSES = ((0, 2), (2, 4))  # (from box, to box): ground runs under the fuse holder and under the switch, which break +V only


def power_svg() -> str:
    near = D.doc_num("wiring.md", r"within (\d+) mm of the terminal")
    boxes = [
        (0, f"{P.PSU_MODEL}", f"trimmed to {P.SERVO_BUS_V:.2f} V"), (40, "Fuse holder", f"{fmt(P.SUPPLY_FUSE_A)} A blade fuse"),
        (80, "XT60", "socket | plug"), (120, "Switch", "inline, breaks +V"), (160, "Lever connectors", "+V | ground, star point"),
    ]  # fmt: skip
    out = []
    for x, a, b in boxes:
        out.append(f'<rect x="{x}" y="8" width="26" height="14" rx="1.2"/>' + _t(x + 13, 14, a, 2.5, 700, "middle") + _t(x + 13, 18.4, b, 1.9, anchor="middle"))
    for x, *_ in boxes[:-1]:  # +V crosses every gap
        out.append(f'<path d="M{x + 26} 12H{x + 40}" stroke="{ACCENT_DARK}" stroke-width=".7"/>')
    for a, b in GROUND_BYPASSES:  # ground crosses none: it runs under the boxes that only break +V
        out.append(f'<path d="M{boxes[a][0] + 26} 18V27H{boxes[b][0]}V18" stroke-width=".7"/>')
    out.append(_t(33, 6, f"+V, within {near} mm", 2.0, anchor="middle") + _t(53, 30.4, "-V, 16 AWG black", 2.0, anchor="middle"))
    out.append(_t(133, 30.4, "ground, 16 AWG black", 2.0, anchor="middle"))
    out.append(_t(73, 10.6, "16 AWG red", 1.9, anchor="middle") + _t(153, 10.6, "16 AWG red", 1.9, anchor="middle"))
    out.append('<path d="M173 22V38" stroke-width=".7"/>' + _t(171, 33, "to board B (J18) and the forearm pair (J01–J17)", 2.0, anchor="end"))
    out.append(_t(171, 38.2, "+V via 10 kΩ / 10 kΩ divider to Pico GP26 (pin 31) & AGND (pin 33); ground to Pico GND (pin 28)", 1.9, anchor="end"))
    return _svg(186.0, 41.0, "".join(out))


RIBBON = "### 3.2 Ribbon clock spring (decisions E7, E10)"


def ribbon_svg() -> str:
    rows = D.md_table("wiring.md", RIBBON)[1:]
    total = max(int(r[0].split("–")[1]) for r in rows)
    k = 186.0 / total
    out = []
    for i, (span, use) in enumerate(rows):
        a, b = (int(v) for v in span.split("–"))
        fill = ("#fff", "#F99A55", "#CBCBC6")[i % 3]
        out.append(f'<rect x="{(a - 1) * k:.2f}" y="4" width="{(b - a + 1) * k:.2f}" height="7" fill="{fill}"/>')
        out.append(_t((a - 1) * k + 1, 15.4, f"{span}: {use}", 2.2))
    for n in range(1, total):
        out.append(f'<path d="M{n * k:.2f} 4v7" stroke-width=".08"/>')
    return _svg(186.0, 17.0, "".join(out))


def bench_fig() -> Fig:
    top = view_matrix(0, 0, up="y")  # looking down the forearm axis: +X right, +Y up
    items = [S.part("roll_base", "old"), Item(solids.psu(), np.eye(4), "metal")]
    r = P.FOREARM_BASE_DIAMETER / 2
    z = F.BASE_Z0 + P.PSU_SIZE[2]
    marks = [
        route(np.array([(0, -r, z), (0, -r - P.PSU_BENCH_GAP, z)]), "a"),
        label((0, -r - P.PSU_BENCH_GAP / 2, z), f"{fmt(P.PSU_BENCH_GAP)} mm", 14, 0),
        label((0, -r, P.BASE_CABLE_HOLE_Z), "cable hole", 20, -6),
        label((-60, -r - P.PSU_BENCH_GAP - P.PSU_SIZE[1] / 2, z), f"{P.PSU_MODEL}\n{' × '.join(fmt(d) for d in P.PSU_SIZE)} mm", 0, 0),
    ]
    return Fig("bench", items, top, (90.0, 62.0), marks, max_scale=0.3, pad=(2, 2, 2, 2))


def wiring_pages(doc: Doc, steps: list[B.Step]) -> None:
    first = (
        "<p class=lead>Read the safety pages before you connect mains power. The pin map and channel map below are generated from "
        "<code>cad/parameters.py</code>, which the firmware and the app also read.</p>"
        f"<h2>Pin map: Pico to both boards, one I2C bus</h2>{pin_map_svg()}"
        f"<h2>Servo channels</h2>{channel_map_svg()}"
        f"<h2>Power</h2>{power_svg()}"
        f"<h2>Ribbon clock spring: {D.md_table('wiring.md', RIBBON)[-1][0].split('–')[1]} conductors, signals only</h2>{ribbon_svg()}"
    )
    doc.page("7", "Wiring", f"<h1>Wiring</h1>{first}", anchor="wiring")
    checks = D.md_table("wiring.md", "## 4. Meter checks before the first power-up")
    current = D.md_table("wiring.md", "### 3.1 Supply current (decisions E6, L2)", 1)
    bench = (
        "<div style='display:grid;grid-template-columns:1fr 86mm;column-gap:6mm;align-items:start'>"
        f"<div><h2>On the bench</h2>{doc.img(bench_fig())}</div>"
        f"<div><h2>Supply current</h2>{table(current)}<p style='margin-top:2mm'>The supply covers every servo stalled at once with "
        f"{L.supply_margin():.0%} to spare. Its own overload trip is above what the wiring should carry, so the "
        f"{fmt(P.SUPPLY_FUSE_A)} A fuse protects the wiring.</p></div></div>"
    )
    meter = (
        "<h2 id=meter>Meter checks before the first power-up</h2><p>Meter on DC volts and resistance, no servos connected. Do all "
        f"{len(checks) - 1}, in order.</p>{table(checks)}{bench}"
    )
    stage_pages(doc, 7, steps, title="Wiring steps", tail=(meter, 20 + _table_height(table(checks)) + 70))


# --- Calibration, safety, back page ------------------------------------------------
def lst(items: list[str], kind: str = "ul") -> str:
    return f"<{kind} class=list>" + "".join(f"<li>{md(i)}</li>" for i in items) + f"</{kind}>"


def calibration_tables() -> str:
    mid = [["Joint", "Name", "Mid-range", "Ratio", "Servo travel"]]
    for j in P.JOINTS:
        waits = j.name in P.UNROUTED_JOINTS
        mid.append([j.code, j.name, "no ropes yet" if waits else f"{fmt((j.lo + j.hi) / 2)}°", f"{j.ratio:.4f}", f"{j.ratio * (j.hi - j.lo) + 1e-9:.1f}°"])
    unrouted = " and ".join(P.JOINT_BY_NAME[n].code for n in P.UNROUTED_JOINTS)
    waiting = f" {unrouted} are not set, trimmed or checked until their ropes have a route." if unrouted else ""
    return (
        "<h2>Mid-range, ratio and servo travel for every joint</h2>"
        "<p>Mid-range is the angle to set by hand in the tendon step. The ratio is servo degrees per joint degree. These ratios are "
        f"computed from the CAD; none has been measured on a built hand.{waiting}</p>"
        f"{two_col(mid, right=(2, 3, 4))}"
    )


def safety_pages(doc: Doc, steps: list[B.Step]) -> None:
    checklist = D.md_list("safety.md", "## 6. Before every session")
    stop = D.md_table("safety.md", "## 4. Stopping the hand")
    mains = D.md_list("safety.md", "## 1. Mains and the power supply")
    power = D.md_list("safety.md", "## 2. Servo power and stalls")
    moving = D.md_list("safety.md", "## 3. Moving parts")
    building = D.md_list("safety.md", "## 7. Building safely")
    t = D.TENDONS
    loads = [
        ["At stall, on the 5.5 V bus".replace("5.5", fmt(P.SERVO_BUS_V)), "MG90S", "MG996R"],
        ["Servo torque", f"{D.stall_kgcm('MG90S'):.2f} kg·cm", f"{D.stall_kgcm('MG996R'):.1f} kg·cm"],
        ["Current", f"about {fmt(P.MG90S_STALL_A)} A", f"{fmt(P.MG996R_STALL_A)} A"],
        ["Tendon tension", f"{fmt(t['index_mcp_flex'].tension_n)} N", f"{fmt(t['wrist_pitch'].tension_n)} N pitch, {fmt(t['wrist_yaw'].tension_n)} N yaw"],
    ]
    all_stalled = (f"<p style='margin-top:2mm'>With every servo stalled at once the bus carries {L.all_stalled_a():.1f} A, against the supply's "
                   f"limit of {L.supply_limit_a():.1f} A.</p>")  # fmt: skip
    body = (
        f"<h1>Safety</h1><p class=lead>hand1 runs from a mains supply and moves {len(P.JOINTS)} geared servos. Go through the checklist "
        "before every session.</p>"
        f"<div class=cols2><div><h2>Before every session</h2>{lst(checklist, 'ol')}<h2>Stopping the hand</h2>{table(stop)}"
        "<p style='margin-top:2mm'>After any stop the hand stays off until you press Enable or send <code>E</code>. With the outputs off, a servo "
        "that goes limp without pulses lets go; a servo that holds its position without pulses (common on digital MG996R) keeps pulling until you "
        "cut servo power at the inline switch (bench-tested in assembly section 1). On a stop the app puts its sliders back at the open pose, so its "
        "next Enable opens the hand.</p></div>"
        f"<div><h2>Mains and the supply</h2>{lst(mains)}<h2>Loads</h2>{table(loads)}{all_stalled}</div></div>"
    )
    doc.page("S", "Safety", body, anchor="safety")
    body2 = (
        "<h1>Safety, continued</h1><p class=lead>Moving-part hazards, coupled self-collision zones and servo-rail rules "
        "(<code>docs/safety.md</code>, sections 2–3).</p>"
        f"<div class=cols2><div><h2>Moving parts</h2>{lst(moving)}</div>"
        f"<div><h2>Servo power and stalls</h2>{lst(power)}</div></div>"
    )
    doc.page("S", "Safety", body2)
    j18 = P.JOINT_BY_NAME["forearm_roll"]
    rows = [
        ["What you see", "Check", "Source"],
        ["No joint moves", f"The app must show the hand's status and Enable must be pressed: after boot, a stop or {P.COMMAND_TIMEOUT_MS} ms of "
         "silence the outputs stay off until `E`.", "wiring 5, safety 4"],
        ["No joint moves, app enabled", "Meter check 7: the OE line must read below 0.3 V after `E`. If not, GP6 is not driving it.".replace(
            "0.3 V", D.doc_num("wiring.md", r"\| Below ([\d.]+ V) \|")), "wiring 4"],
        ["No joint moves, OE is low", f"The XT60 is connected, the inline switch is on, the {fmt(P.SUPPLY_FUSE_A)} A fuse is whole and the supply reads "
         f"{P.SERVO_BUS_V:.2f} V (meter check 2).", "wiring 3, 4"],
        ["The app refuses to start", "The firmware's joint limits differ from `cad/parameters.py`. Regenerate `firmware/config.h` and reflash.",
         "calibration 1"],
        ["One joint does not move", f"Its servo plug: the right board and channel from the channel map, signal wire towards the PWM row. Then "
         f"swap in a spare servo on {j18.code}'s channel to test the servo alone.", "wiring 2, assembly 1"],
        ["One joint moves, then goes slack", "A crimp has slipped or is still loose at the spool. Redo that pair's tendon step.", "calibration 3"],
        ["A joint moves the wrong way", "If every joint on one servo model does, that model turns the other way from what the firmware was "
         "generated for, or the firmware was not reflashed: redo [[bench]]. If one joint alone does, its two tendons are in each other's "
         "seats, at the spool or at the hand, or its two wrist ropes are in each other's grooves: swap them ([[range]]). Or its servo is "
         "plugged into a neighbour's channel. No trim or ratio corrects a direction.", "calibration 5, assembly 9, wiring 2"],
        ["A joint stops short at both ends", "Its real moment arm differs from the model's: correct the joint's ratio.", "calibration 5"],
        ["A joint is offset but travels fully", f"Set its trim, within ±{fmt(P.CAL_TRIM_LIMIT_DEG)} servo degrees, and within "
         f"±{fmt(P.WRIST_SERVO_END_MARGIN_DEG)} for a wrist joint ([[trim]]).", "calibration 4"],
        ["A servo hums at a limit", "The joint is at a hard stop. Lower the command or check the tendon routing. Do not leave it there.",
         "calibration 5"],
        ["A finger joint binds by hand", f"Ream its bore with a {fmt(P.BEARING_AXLE_D)} mm or {fmt(P.PIVOT_PIN_DIAMETER)} mm drill turned by hand.",
         "assembly 4"],
        ["A fingertip does not follow its middle joint", "The last joint has no tendon: the coupler link alone drives it. The link is off "
         "the journal on the ear or off its dowel, or was left out: refit it ([[link]] to [[coupler]]). If it is in and rubs, clear its "
         "slot of strings with a thin blade.", "assembly 4"],
    ]  # fmt: skip
    links = [p for p in D.PRINTED if p.endswith("_coupler")]
    assert len(links) == len(L.CHAINS), "the troubleshooting page takes every chain to have a coupler link in stl/"
    enforce = D.md_table("safety.md", "## 5. What the firmware enforces")
    body = (
        "<h1>Troubleshooting</h1><p class=lead>If a joint does not move, or moves the wrong way. Every check is from the docs named in its row.</p>"
        f"{table(rows)}<div class=cols2><div><h2>What the firmware enforces</h2>{table(enforce)}</div>"
        f"<div><h2>While building</h2>{lst(building)}</div></div>"
        "<p style='margin-top:2mm'>These rules are tested on the firmware's logic compiled for a computer. They have not been run on a built hand.</p>"
    )
    doc.page("S", "Safety", body, anchor="trouble")


def back_page(doc: Doc, steps: list[B.Step]) -> None:
    gaps = D.md_list("README.md", "## Known gaps and unverified items")
    cad_gaps = D.md_list("assembly.md", "## 11. What is still open")
    sha, date = D.source_revision()
    sources = [
        ["What", "Where in the repo"],
        ["Dimensions, joint map, limits, ratios, signs", "`cad/parameters.py`"],
        ["Parts and placements", "`cad/*.py`, `cad/kinematics.py`"],
        ["Printable files", "`stl/`, `stl/manifest.csv`"],
        ["Shopping list", "`bom/bom.csv`, `bom/total.py`"],
        ["Loads, tensions, currents", "`tools/loads.py`"],
        ["Which way each horn turns", "`tools/turns.py`"],
        ["Build, wiring, calibration, safety", "`docs/assembly.md`, `docs/wiring.md`, `docs/calibration.md`, `docs/safety.md`"],
        ["Why each choice was made", "`docs/decisions.md`, `docs/spec.md`"],
        ["Firmware and app", "`firmware/`, `app/`"],
        ["This guide", "`tools/guide/`: `uv run python -m tools.guide`"],
    ]
    items = "".join(f"<li>{md(g)}</li>" for g in gaps)
    # The docs' list refers to its own sections: here each reference says which document it means, so none reads as a step of this guide.
    cad_gaps = [re.sub(r"\((section \d)", r"(docs/assembly.md \1", g).replace("and the build guide)", "and this guide)") for g in cad_gaps]
    cad = "".join(f"<li>{md(g)}</li>" for g in cad_gaps)
    two = "columns:2;column-gap:8mm;font-size:7.8pt;line-height:1.32"
    keep = "<style>.keep li { break-inside: avoid }</style>"
    first = (
        "<h1>Not verified on hardware</h1><p class=lead>No hand has been built from these files yet. This page and the next are the repo's own "
        f"list of what that leaves open.</p>{keep}<ul class='list keep' style='{two}'>{items}</ul>"
        f"<h2>Source files</h2>{table(sources)}"
    )
    doc.page("R", "Reference", first, anchor="back")
    second = (
        "<h1>Still open in the design</h1><p class=lead>What the CAD and the docs have not settled (<code>docs/assembly.md</code>, section 11).</p>"
        f"<ul class='list keep' style='{two}'>{cad}</ul>"
        f"<h2>Checks before you continue</h2><p>Steps {', '.join(str(s.n) for s in steps if s.checks)} carry a check box: a hardware fit that "
        "no file can settle, or something to do before the next step covers it.</p>"
        f"<p style='margin-top:3mm'>Generated from totalkinematics/hand1 at <b>{sha}</b> ({date}). Pictures are rendered from the STL files "
        "and from hardware solids built from the parameters. Numbers in the text are read from the source files when the guide is built.</p>"
    )
    doc.page("R", "Reference", second)


# --- The document ------------------------------------------------------------------
TAB_TOP = {"0": 22, "1": 47, "2": 72, "3": 97, "4": 122, "5": 147, "6": 172, "7": 197, "8": 222, "S": 247, "R": 247}


def build() -> tuple[str, dict[str, Fig]]:
    """(the HTML document, every figure it uses by name)."""
    doc = Doc()
    steps = B.steps()
    wiring = [s for s in steps if s.src.startswith(("wiring", "safety 1", "README 3"))]
    cover(doc)
    overview(doc)
    tools_page(doc, steps)
    shopping(doc)
    print_plan(doc)
    sorting(doc, steps)
    one_to_one(doc)
    stage_pages(doc, 0, [s for s in steps if s.stage == 0], title="Check before you build")
    finger_intro = (
        f"<p class=lead>Build four: index, middle, ring and pinky. The steps are drawn for the {B.DRAWN} finger; the others differ only "
        "in size. Work one finger at a time and keep its parts together.</p>"
    )
    for stage in range(1, 7):
        mine = [s for s in steps if s.stage == stage and s not in wiring]
        stage_pages(doc, stage, mine, intro=finger_intro if stage == 1 else "", first_extra=12.0 if stage == 1 else 0.0)
    wiring_pages(doc, wiring)
    stage_pages(doc, 7, [s for s in steps if s.stage == 7 and s not in wiring], title="Roll base and forearm")
    cal = [s for s in steps if s.stage == 8]
    stage_pages(doc, 8, cal[:3], title="Calibration and first power", intro=(
        "<p class=lead>Do the meter checks first and read the safety pages. Order: centre the servos, set the tendons, trim each joint, "
        "check the range.</p>"), first_extra=10.0, tail=(calibration_tables(), 66.0))  # fmt: skip
    stage_pages(doc, 8, cal[3:], title="Calibration, continued")
    safety_pages(doc, steps)
    back_page(doc, steps)
    refs = {f"[[{s.key}]]": f"step {s.n}" for s in steps if s.key}
    refs.update({f"{{{{page:{name}}}}}": str(n) for name, n in doc.anchors.items()})
    for k, (tab, section, body, cls) in enumerate(doc.pages):
        for token, text in refs.items():
            body = body.replace(token, text)
        assert "[[" not in body and "{{page:" not in body, f"page {k + 1} has a reference to nothing: {re.findall(r'[[][[][^]]*]]|{{page:[^}]*}}', body)}"
        doc.pages[k] = (tab, section, body, cls)

    sha, date = D.source_revision()
    out = []
    total = len(doc.pages)
    for n, (tab, section, body, cls) in enumerate(doc.pages, start=1):
        if cls == "cover":
            out.append(f"<div class='page cover' id=p{n}>{body}</div>")
            continue
        head = f"<div class=head><span>hand1 build guide</span><span>{esc(section)}</span></div>"
        foot = f"<div class=foot><span>{sha} · {date}</span><b>{n}</b></div>"
        mark = f"<div class=tab style='top:{TAB_TOP[tab]}mm'>{tab}</div>"
        out.append(f"<div class=page id=p{n} data-tab='{tab}'>{head}{body}{foot}{mark}</div>")
    del total
    doc_html = (
        f"<!doctype html>\n<html lang=en><head><meta charset=utf-8><title>{TITLE} {sha} {HASH_SLOT}</title>"
        f"<style>{CSS}</style></head><body>\n" + "\n".join(out) + "\n</body></html>\n"
    )
    return stamp(doc_html), doc.figs


def content_hash(doc_html: str) -> str:
    """Hash of the document with its own hash slot blanked. Every picture's key is in its URL, so
    this one value pins the text, the layout and the pictures."""
    blank = re.sub(r"(<title>[^<]* )[0-9a-f]{16}(</title>)", rf"\g<1>{HASH_SLOT}\g<2>", doc_html, count=1)
    return hashlib.sha256(blank.encode()).hexdigest()[:16]


def stamp(doc_html: str) -> str:
    return doc_html.replace(f"{HASH_SLOT}</title>", f"{content_hash(doc_html)}</title>", 1)
