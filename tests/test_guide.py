"""The build guide (docs/guide/) is generated from the repo and says what the repo says.

The shopping list is the BOM, every STL is printed and fitted exactly once, the steps'
hardware adds up to what the CAD needs, the numbers in the text are read from their
sources when the guide is built, the 1:1 page is 1:1 in the PDF, and the committed HTML,
pictures and PDF are the ones the generator makes.
"""

from __future__ import annotations

import html
import json
import os
import re
import subprocess
import sys
import zlib
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from bom import total as BOM
from cad import parameters as P
from cad.fingers import FINGER_JOINTS
from tools import loads as L
from tools.guide import __main__ as G
from tools.guide import book, data, pages

ROOT = Path(__file__).resolve().parents[1]
MM = 72 / 25.4  # points per millimetre


@pytest.fixture(scope="module")
def built():
    return pages.build()


@pytest.fixture(scope="module")
def steps():
    return book.steps()


@pytest.fixture(scope="module")
def committed() -> str:
    return G.HTML.read_text()


def text_of(fragment: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", fragment)).strip()


# --- Shopping list -----------------------------------------------------------------
def shopping_rows(doc: str) -> list[dict[str, str]]:
    rows = []
    for tr in re.findall(r"<tr class=bom>(.*?)</tr>", doc, re.S):
        cells = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)
        part, link = cells[0].split("<small>")
        part, _, gate = part.partition("<b class=hold>")  # a hold or a choosing rule printed under the part (R6-1)
        rows.append(
            {
                "part": text_of(part),
                "gate": text_of(gate),
                "link": html.unescape(re.search(r"href='([^']+)'", link).group(1)),
                "link_text": text_of(link),
                "qty": text_of(cells[1]),
                "supplier": text_of(cells[2]),
                "unit": text_of(cells[3]),
                "line": text_of(cells[4]),
                "read": text_of(cells[5].replace("<br>", " ")),
            }
        )
    return rows


def test_shopping_list_is_the_bom_line_for_line(committed):
    lines = BOM.load()
    rows = shopping_rows(committed)
    assert len(rows) == len(lines)
    by_part = {r["part"]: r for r in rows}
    assert len(by_part) == len(rows), "a BOM line is listed twice"
    for ln in lines:
        r = by_part.get(ln.part)
        assert r, f"not in the shopping list: {ln.part}"
        assert (r["link"], r["link_text"]) == (ln.link, ln.link), ln.part
        assert (r["qty"], r["supplier"]) == (str(ln.qty), ln.supplier), ln.part
        assert (r["unit"], r["line"]) == (f"${ln.unit_price}", f"${ln.total}"), ln.part
    # Lines keep the BOM's order inside each category, and each category's subtotal is shown.
    for cat, sub in BOM.by_category(lines).items():
        want = [ln.part for ln in lines if ln.category == cat]
        assert [r["part"] for r in rows if r["part"] in want] == want, cat
        # a category's heading stands over its lines and its subtotal under them, so no subtotal reads as the next group's heading
        name = html.escape(cat, quote=False)
        head, foot = f"<tr class=cat><td colspan=6>{name}</td></tr>", f"<td colspan=4>{name} subtotal</td><td class=r>${sub}</td>"
        assert committed.count(head) == 1 and committed.count(foot) == 1, cat
        first, last = committed.index(html.escape(want[0], quote=False)), committed.index(html.escape(want[-1], quote=False))
        assert committed.index(head) < first <= last < committed.index(foot), cat
    for page in re.findall(r"<h1>Shopping list.*?</table>", committed, re.S):  # on each page the rows start under a heading and end on a subtotal or the total
        kinds = re.findall(r"<tr class=(\w+)>", page)
        assert kinds[0] == "cat" and kinds[-1] in ("sub", "total"), kinds


def test_shopping_total_is_the_scripts_total(committed):
    shown = re.search(r"<td class=r id=bomtotal>\$([\d.]+)</td>", committed).group(1)
    assert Decimal(shown) == BOM.total(BOM.load())
    out = subprocess.run([sys.executable, str(ROOT / "bom" / "total.py")], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert f"TOTAL ${shown} USD" in out.stdout
    assert f"${shown} USD" in re.search(r"<div class=ver>.*?</div>", committed, re.S).group(0)  # and on the cover


def test_shopping_list_dates_each_price_or_marks_it_an_estimate(committed):
    """A read price carries the date in the BOM's Note; an estimate is marked and carries none.
    The estimates add up to the figure the README gives."""
    rows = {r["part"]: r for r in shopping_rows(committed)}
    estimates = Decimal("0.00")
    for ln in BOM.load():
        read = rows[ln.part]["read"]
        if ln.note.startswith("Estimate"):
            assert read == "– estimate", ln.part
            estimates += ln.total
        else:
            date = re.match(r"\d{4}-\d{2}-\d{2}", read)
            assert date and f"Price live {date.group(0)}" in ln.note or f"{date.group(0)}:" in ln.note, ln.part
            assert ("estimate" in read) == ("as an estimate" in ln.note), ln.part
    readme = re.search(r"\$([\d.]+) of that is estimates", (ROOT / "README.md").read_text()).group(1)
    assert estimates == Decimal(readme)
    assert f"${readme} of the total" in committed


# --- Printed parts -----------------------------------------------------------------
def test_every_stl_is_in_the_print_plan_once(committed):
    # A name may wrap at an underscore and nowhere else: forearm_shell_dorsal_wrist is wider than its card.
    assert "break-all" not in re.search(r"\.cell b \{[^}]*\}", committed).group(0)
    cells = re.findall(
        r"<div class=cell>.*?<b>([\w]+)</b>(\d+)× ([\w ]+?) · plate ([\d, ]+)<br>(.*?)</div>",
        committed.replace("_<wbr>", "_"), re.S,
    )
    assert committed.count("_<wbr>") >= sum(name.count("_") for name in data.PRINTED)
    assert Counter(c[0] for c in cells) == Counter(list(data.PRINTED)), "print plan and stl/manifest.csv differ"
    table = dict(r for r in data.md_table("assembly.md", "## 2. Printing", 1)[1:])
    expected_how = {data.md(v) for v in table.values()}
    for part, qty, material, _, how in cells:
        p = data.PRINTED[part]
        assert (int(qty), material) == (p.qty, p.material), part
        assert (ROOT / "stl" / p.file).is_file(), part
        assert f'alt="pp-{part}"' in committed, f"{part} is not drawn in the print plan"
        assert how in expected_how or "orientation not in the docs" in how, part
    assert sum(int(c[1]) for c in cells) == sum(p.qty for p in data.PRINTED.values())
    # NEON-R20-2: Zero raw Markdown backticks in rendered guide HTML outside <pre>, <code>, <style>, <svg>
    visible = text_of(re.sub(r"<(style|svg|pre|code)\b[^>]*>.*?</\1>", "", committed, flags=re.S | re.I))
    assert "`" not in visible, f"NEON-R20-2: literal backtick leaked into rendered guide HTML ({visible.count('`')})"


def test_print_batches_hold_every_print_and_fit_the_bed():
    batches = pages.plates()
    assert Counter(p.part for b in batches for p, *_ in b) == Counter({p.part: p.qty for p in data.PRINTED.values()})
    for batch in batches:
        boxes = [(x, y, x + w, y + h) for _, x, y, w, h in batch]
        for x0, y0, x1, y1 in boxes:
            assert 0 <= x0 and 0 <= y0 and x1 <= P.PRINT_BED[0] and y1 <= P.PRINT_BED[1]
        for i, a in enumerate(boxes):
            for b in boxes[i + 1 :]:
                assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1], "two prints overlap on a plate"


def test_every_stl_is_fitted_in_exactly_one_step(steps, committed):
    used = Counter(part for s in steps for part in s.printed)
    assert set(used) <= set(data.PRINTED), f"a step names a part that does not exist: {set(used) - set(data.PRINTED)}"
    missing = sorted(set(data.PRINTED) - set(used))
    assert not missing, f"no step fits: {missing}"
    assert all(n == 1 for n in used.values()), f"fitted in more than one step: {[p for p, n in used.items() if n != 1]}"
    for s in steps:  # and the callout a builder sees shows a real part for each
        for drawn, _, count in s.show or []:
            assert drawn in s.printed and count >= 1, (s.n, drawn)
        rows = s.show if s.show is not None else [(p, p, data.PRINTED[p].qty) for p in s.printed]
        assert sum(c for _, _, c in rows) * s.repeat == sum(data.PRINTED[p].qty for p in s.printed), s.title
        for drawn, *_ in rows:
            assert f'alt="t-{drawn}"' in committed, drawn


# --- Hardware ----------------------------------------------------------------------
def step_totals(steps) -> Counter:
    total: Counter = Counter()
    for s in steps:
        total.update(s.hw_total())
    return total


def test_step_hardware_adds_up_to_the_cad(steps):
    assert dict(step_totals(steps)) == data.hardware_totals()


def test_step_hardware_matches_what_the_bom_and_joint_map_say(steps):
    """The same counts from other places: the joint map, the BOM's own 'needed' notes, and the
    CAD's hole lists."""
    total = step_totals(steps)
    for model, key in (("MG90S", "mg90s"), ("MG996R", "mg996r")):
        assert total[key] == sum(1 for j in P.JOINTS if j.servo == model)
    needed = lambda pattern: int(re.search(r"(\d+) needed", data.bom_one(pattern).note).group(1))  # noqa: E731
    from cad import wrist_bay

    sheaves = wrist_bay.sheaves()  # the wrist ropes' four idlers (decisions M22): two bearings where the rope turns a quarter turn, one where it turns less
    assert [s.bearings for s in sheaves] == [2, 2, 1, 1]
    assert total["bearing"] == needed(r"MF63ZZ") == 2 * 5 * sum(1 for j in FINGER_JOINTS if j.pocket_d) + 4 + 4 + sum(s.bearings for s in sheaves)
    assert total["dowel3"] == needed(r"dowel pin 3 x") and total["insert_m3"] == needed(r"insert M3 ")
    assert total["screw_fork"] == len(wrist_bay.cross_bolts()) == 2 and total["screw_yaw_bracket"] == 4
    assert total["crimp1"] == needed(r"#1 crimp") and total["crimp2"] == needed(r"#2 crimp")
    assert total["washer_wrist"] == needed(r"backing washer") == P.WRIST_WASHER_STACK * 2 * data.N_WRIST_TENDONS
    tendon_joints = [j for j in P.JOINTS if j.name != "forearm_roll"]
    # two tendons a joint, two ends each, and the two rope loops of each finger's backlash spring (decisions M19)
    assert total["crimp1"] + total["crimp2"] == 2 * 2 * len(tendon_joints) + 2 * len(P.FINGER_NAMES)
    assert total["spring"] == len(P.FINGER_NAMES) and total["dowel2"] == 2 * 5  # a DIP pin and a coupler dowel per chain
    assert total["insert_m2"] == total["screw_cover"] == len(P.PALM_COVER_SCREWS)
    assert total["screw_mount"] == len(P.WRIST_BOLTS) and total["screw_thumb"] == len(P.THUMB_MOUNT_Z)
    assert total["screw_ear"] == 2 * len(P.SHELL_EAR_Z) and total["nut_m3"] == total["screw_ear"] + total["screw_wrist_servo"] + total["screw_fork"]
    for key, pattern in data.BOM_FOR.items():
        assert total[key] <= data.pieces(data.bom_one(pattern)), f"{key}: the steps use more than the BOM buys"


def test_screw_lengths_follow_from_the_cad():
    for s in data.SCREWS.values():
        assert s.length in data.ISO_LENGTHS and s.count > 0
    d3 = P.M3_INSERT_DEPTH
    insert_len = data.bom_number(r"x ([\d.]+) mm", r"insert M3 ")
    for key, grip in (("mount", P.WRIST_MOUNT_T), ("base", P.WRIST_BASE_T), ("thumb", P.THENAR_Y1 + P.PALM_THICKNESS / 2 - P.THUMB_MOUNT_CBORE_DEPTH)):
        length = data.SCREWS[key].length
        assert grip + insert_len - 1.0 <= length <= grip + d3, f"{key}: M3 x {length} for a {grip} mm grip"
    assert data.SCREWS["ear"].length >= 2 * P.SHELL_EAR_T + P.SPINE_THICKNESS


# --- Numbers -----------------------------------------------------------------------
def test_quoted_numbers_match_their_sources(committed):
    plain = text_of(committed).replace(" ", " ")
    yaw = next(t for t in L.tendon_loads() if t.joint == "wrist_yaw")
    pull = P.TENDON_MIN_SAFETY_FACTOR * yaw.tension_n
    assert f"hang {pull / L.G:.0f} kg ({pull:.0f} N)" in plain and f"{pull:.0f} N" == "295 N"
    assert f"trimmed to {P.SERVO_BUS_V:.2f} V" in plain and "5.50 V" in plain
    assert f"its {P.SUPPLY_FUSE_A:.0f} A fuse" in plain and f"{P.SUPPLY_FUSE_A:.0f} A blade fuse" in plain
    assert "115/230 V input switch" in plain
    for j in P.JOINTS:  # ratio, mid-range and servo travel of every joint
        mid = "noropesyet" if j.name in P.UNROUTED_JOINTS else f"{(j.lo + j.hi) / 2:g}°"  # a joint named in UNROUTED_JOINTS is not set: none is, since M22
        row = f"{j.code}{j.name}{mid}{j.ratio:.4f}{j.ratio * (j.hi - j.lo) + 1e-9:.1f}°"
        assert row in plain.replace(" ", "").replace("\n", ""), j.code
    for servo, table in L.STALL_KGCM.items():  # stall torque at the bus voltage
        kgcm = L.interp(table, P.SERVO_BUS_V)
        assert (f"{kgcm:.2f} kg·cm" if servo == "MG90S" else f"{kgcm:.1f} kg·cm") in plain, servo
    for joint in L.WRIST_JOINTS:
        t = next(t for t in L.tendon_loads() if t.joint == joint)
        assert f"{t.tension_n:.1f} N" in plain, joint
    assert f"{L.all_stalled_a():.1f} A" in plain and f"{L.supply_limit_a():.1f} A" in plain
    assert f"{P.COMMAND_TIMEOUT_MS} ms" in plain


def test_tight_spots_are_measured_and_agree_with_decisions_l4(committed, steps):
    plain = text_of(committed).replace(" ", " ")
    spots = data.tight_spots()
    row = next(ln for ln in (ROOT / "docs" / "decisions.md").read_text().splitlines() if ln.startswith("| L4 |"))
    assert f"at {spots['ring_mount']:.2f} mm at full yaw" in row and f"is {spots['liner_wall']:.2f} mm" in row
    assert f"at {spots['ring_spine']:.2f} mm" in row
    assert spots["ring_spine"] >= P.CLEARANCE
    assert (f"{spots['ring_spine']:.2f}", f"{spots['ring_mount']:.2f}", f"{spots['base_mount']:.2f}", f"{spots['liner_wall']:.2f}") == (
        "0.35",
        "1.00",
        "0.52",
        "1.02",
    )  # OPUS-R14-2 ring pitch-sector over spine throat; OPUS-R3-1 flat backing-washer lug face opened ring-mount from 0.74; M13 opened base-mount from 0.11; M22 leaned the liner holes, which thickened the wall from 0.40
    assert "one nozzle width. Check both walls" not in plain and f"is {spots['liner_wall']:.2f} mm at its thinnest" in plain
    assert f"at {spots['ring_spine']:.2f} mm near full pitch" in plain
    assert f"at {spots['ring_mount']:.2f} mm at full yaw" in plain
    assert f"at {spots['base_mount']:.2f} mm with both joints at their limits" in plain
    assert f"is {data.fmt(spots['liner_wall'], 2)} mm at its thinnest" in plain
    # OPUS-R15-2: the 0.35 mm ring-to-spine rub check belongs on key='wrist-on' (Step 46), not Step 29 (before the spine is fitted).
    by_title = {s.title: s for s in steps}
    s_yaw = by_title["Yaw pivots (J17)"]
    s_wrist_on = next(s for s in steps if s.key == "wrist-on")
    yaw_checks = " ".join(c.text for c in s_yaw.checks)
    wrist_on_checks = " ".join(c.text for c in s_wrist_on.checks)
    ring_spine_needle = f"at {spots['ring_spine']:.2f} mm near full pitch"
    assert "Two places come close" in yaw_checks and f"step {s_wrist_on.n}" in yaw_checks
    assert ring_spine_needle not in yaw_checks, f"OPUS-R15-2: ring-spine check still on Step {s_yaw.n}: {yaw_checks}"
    assert ring_spine_needle in wrist_on_checks and "must not rub" in wrist_on_checks, (
        f"OPUS-R15-2: ring-spine check missing on wrist-on Step {s_wrist_on.n}: {wrist_on_checks}"
    )
    p_bodies = page_bodies(committed)
    yaw_page = text_of(next(b for b in p_bodies.values() if "<h3>Yaw pivots (J17)</h3>" in b)).replace(" ", " ")
    wrist_on_page = text_of(next(b for b in p_bodies.values() if "<h3>Wrist onto the forearm</h3>" in b)).replace(" ", " ")
    assert ring_spine_needle not in yaw_page and f"step {s_wrist_on.n}" in yaw_page
    assert ring_spine_needle in wrist_on_page and "must not rub" in wrist_on_page


PROBE = """
import json
from cad import parameters as P
P.SUPPLY_FUSE_A, P.SERVO_BUS_V, P.TENDON_MIN_SAFETY_FACTOR, P.MG90S_HORN_ARM_LEN = 30.0, 5.2, 4.0, 5.5
P.CAL_TRIM_LIMIT_DEG, P.PINION_REAM_MIN_EXPOSURE = 15.0, 12.0
P.SPOOL_REAM_MIN_EXPOSURE, P.PHALANX_REAM_MIN_EXPOSURE = 17.0, 24.0
P.FERRULE_TAIL_MAX_MM, P.WRIST_PITCH_STUB_MAX_MM, P.SPRING_MAX_DEFLECTION = 0.4, 0.8, 9.54
from tools import loads as L
from tools.guide import book, data, pages
import re, html
steps = book.steps()
doc = " ".join([s.text + " ".join(c.text for c in s.checks) for s in steps] + [pages.power_svg()])
plain = html.unescape(re.sub(r"<[^>]+>", " ", doc))
yaw = next(t for t in L.tendon_loads() if t.joint == "wrist_yaw")
j13_tb = data.j13_pinion_turn_bounds()
print(json.dumps({"plain": plain, "pull": 4.0 * yaw.tension_n, "j13_t": f"{j13_tb['t_lo']:.2f}–{j13_tb['t_hi']:.2f}", "j13_half": f"{j13_tb['half_lo']:.2f}–{j13_tb['half_hi']:.2f}"}))
"""


def test_numbers_are_read_when_the_guide_is_built():
    """Change parameters before the guide's modules load: the sentences must follow.
    A number typed into tools/guide would stay as it was."""
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    out = subprocess.run([sys.executable, "-c", PROBE], cwd=ROOT, capture_output=True, text=True, timeout=300, env=env)
    assert out.returncode == 0, out.stderr[-2000:]
    got = json.loads(out.stdout.strip().splitlines()[-1])
    plain = got["plain"]
    assert "30 A fuse" in plain and "30 A blade fuse" in plain and "25 A" not in plain
    assert "trimmed to 5.20 V" in plain and "5.50 V" not in plain
    assert f"({got['pull']:.0f} N)" in plain and f"hang {got['pull'] / L.G:.0f} kg" in plain and "295 N" not in plain
    assert "horn to 5.5 mm from its centre" in plain and "horn to 4.5 mm" not in plain
    assert "±15° trim" in plain and "±20° trim" not in plain
    assert got["j13_t"] in plain and "1.12–1.69" not in plain
    assert got["j13_half"] in plain and "1.09–1.72" not in plain
    assert "expose ≥ 12 mm" in plain and "expose ≥ 10 mm" not in plain
    assert "expose ≥ 17 mm" in plain and "expose ≥ 15 mm" not in plain
    assert "expose ≥ 24 mm" in plain and "expose ≥ 22 mm" not in plain
    assert "≤ 0.4 mm" in plain and "≤ 0.5 mm" not in plain and "0.5 mm stubs" not in plain and "≤ 0.4 mm stubs" in plain
    assert "≤ 0.8 mm" in plain and "≤ 1.0 mm" not in plain
    assert "9.54 mm" in plain and "10.67 mm" not in plain


def test_guide_source_has_no_typed_results():
    """The spot-check values never appear as literals in the generator."""
    source = "".join(p.read_text() for p in sorted((ROOT / "tools" / "guide").glob("*.py")))
    for literal in ("295", "5.50", "25 A", "0.74", "0.11", "36.4", "19.2", "98.4", "86.2", "373.25", "1.14–1.69", "1.12–1.69", "1.09–1.72", "10.67", "0.5 mm stubs"):
        assert literal not in source, f"{literal!r} is typed into tools/guide"


# --- The PDF -----------------------------------------------------------------------
def pdf_streams(data_: bytes):
    for m in re.finditer(rb"stream\r?\n", data_):
        end = data_.find(b"endstream", m.end())
        try:
            yield zlib.decompress(data_[m.end() : end])
        except zlib.error:
            continue


def filled_rects(stream: bytes, colour: bytes) -> list[tuple[float, float]]:
    """(width, height) in points of every rectangle filled with `colour`, through the
    transform in force where it is drawn. Reads the q, Q, cm, rg and re operators."""
    ctm = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    stack, fill, nums, out = [], b"", [], []
    for tok in stream.split():
        try:
            nums.append(float(tok))
            continue
        except ValueError:
            pass
        if tok == b"q":
            stack.append((ctm, fill))
        elif tok == b"Q" and stack:
            ctm, fill = stack.pop()
        elif tok == b"cm" and len(nums) >= 6:
            a, b, c, d, e, f = nums[-6:]
            A, B, C, D, E, F = ctm
            ctm = (a * A + b * C, a * B + b * D, c * A + d * C, c * B + d * D, e * A + f * C + E, e * B + f * D + F)
        elif tok == b"rg" and len(nums) >= 3:
            fill = b" ".join(b"%.4f" % v for v in nums[-3:])
        elif tok == b"re" and len(nums) >= 4 and fill == colour:
            w, h = nums[-2:]
            out.append((abs(w * ctm[0]), abs(h * ctm[3])))
        nums = []
    return out


def test_fifty_mm_bar_is_fifty_mm_in_the_pdf(committed):
    """The 1:1 page is true to size: its calibration bar is drawn at 50 mm in the HTML and
    measures 50 mm in the PDF's own units, on a US Letter page."""
    assert f'<rect id="bar" x="3.0" y="6.0" width="{pages.BAR_MM}" height="{pages.BAR_H}" fill="{pages.BAR_FILL}"' in committed
    assert pages.BAR_MM == 50.0
    svg = re.search(r'<svg width="([\d.]+)mm" height="([\d.]+)mm" viewBox="0 0 ([\d.]+) ([\d.]+)"[^>]*><g><rect id="bar"', committed)
    assert svg and svg.group(1) == svg.group(3) and svg.group(2) == svg.group(4), "the 1:1 drawing's units are not millimetres"
    pdf = G.PDF.read_bytes()
    rgb = bytes.fromhex(pages.BAR_FILL[1:])
    colour = b" ".join(b"%.4f" % (v / 255) for v in rgb)
    rects = [r for s in pdf_streams(pdf) for r in filled_rects(s, colour)]
    assert len(rects) == 1, f"expected one bar in the PDF, found {len(rects)}"
    assert rects[0][0] == pytest.approx(pages.BAR_MM * MM, abs=0.05), f"the bar is {rects[0][0] / MM:.2f} mm long in the PDF"
    assert rects[0][1] == pytest.approx(pages.BAR_H * MM, abs=0.05)
    boxes = set(re.findall(rb"/MediaBox\s*\[([^\]]*)\]", pdf))
    assert boxes == {b"0 0 612 792"}, "every page is US Letter"


def test_committed_html_is_what_the_generator_writes(built, committed):
    doc, _ = built
    assert doc == committed, "docs/guide/hand1-build-guide.html is stale: run uv run python -m tools.guide"


def test_committed_pictures_are_the_generators(built, committed):
    """Every picture the HTML uses is committed with the key the generator computes for it
    (meshes, poses, view, marks and renderer code), nothing else is in img/, and rendering
    again gives the same bytes."""
    _, figs = built
    used = dict(re.findall(r'src="img/([\w-]+)\.svg\?k=([0-9a-f]+)"', committed))
    assert set(used) == set(figs)
    img = G.OUT / "img"
    assert {p.stem for p in img.glob("*")} == set(figs), "img/ holds a file the guide does not use"
    for name, fig in figs.items():
        on_disk = re.search(r'data-key="([0-9a-f]*)"', (img / f"{name}.svg").read_text()[:300]).group(1)
        assert on_disk == fig.key() == used[name], f"{name}.svg is stale"
    for name in ("s-finger-dip", "t-palm", "h-bearing", "s-wrist-pitch"):
        assert figs[name].svg() == (img / f"{name}.svg").read_text(), f"{name}.svg does not render the same again"


def test_committed_pdf_was_printed_from_the_committed_html(committed):
    pdf = G.PDF.read_bytes()
    title = G.pdf_title(pdf)
    want = pages.content_hash(committed)
    expected_title = G.html_title(committed)
    assert expected_title == f"{pages.TITLE} {data.source_revision()[0]} {want}", (
        f"HTML <title> {expected_title!r} does not match expected revision/hash"
    )
    assert title == expected_title, f"the PDF was printed from another HTML: {title!r} != {expected_title!r}"
    n_pages = G.count_pages(committed)
    assert n_pages > 0 and G.count_pdf_pages(pdf) == n_pages
    assert len(pdf) < 40e6


EXPECTED_GUIDE_SOURCES = (
    "cad",
    "stl",
    "bom",
    "docs/assembly.md",
    "docs/wiring.md",
    "docs/calibration.md",
    "docs/safety.md",
    "docs/decisions.md",
    "docs/spec.md",
    "firmware",
    "app",
    "tools/loads.py",
    "tools/turns.py",
    "tools/guide",
    "README.md",
)


def test_cover_names_the_source_revision(committed):
    """OPUS-R24-7: Assert cover source revision against an independent expected source list
    that includes tools/guide/ (and excludes generated docs/guide/)."""
    assert set(data.SOURCES) == set(EXPECTED_GUIDE_SOURCES), (
        f"tools/guide/data.SOURCES drifted: {sorted(set(data.SOURCES) ^ set(EXPECTED_GUIDE_SOURCES))}"
    )
    assert "tools/guide" in data.SOURCES and "docs/guide" not in data.SOURCES
    sha, date = data.source_revision()
    head = subprocess.run(
        ["git", "log", "-1", "--format=%h %cs", "--", *EXPECTED_GUIDE_SOURCES],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert head.stdout.split() == [sha, date]
    assert f"at <b>{sha}</b>, {date}" in committed


def test_no_page_runs_past_its_footer():
    if not Path(G.CHROME).exists():
        pytest.skip(f"Chrome is not at {G.CHROME}: the page layout cannot be measured")
    expected_pages = G.count_pages(G.HTML.read_text())
    rows = G.measure(G.HTML)
    assert len(rows) == expected_pages > 0, f"measured {len(rows)} pages, expected {expected_pages}"
    over = [(page, mm) for page, mm, _ in rows if mm > 0]
    assert not over, f"content passes the footer: {over}"


# --- Tendon paths ------------------------------------------------------------------
def test_tendon_routes_run_inside_real_channels():
    """Every finger and thumb tendon in the routing pictures runs down a bore the STL has:
    a ray along each straight run, from inside the bore, leaves the part without touching it."""
    from cad import kinematics as K
    from tools.guide import scene as S

    def clear(part: str, a, b) -> bool:
        return len(S.ray_hits(part, a, b)) == 0

    checked = 0
    for chain in (*P.FINGER_NAMES, "thumb"):
        links = S.CHAIN[chain]
        t = S.finger_tendons(chain)
        for pts in t["first"]:
            assert clear(links[0], pts[0], pts[1]), f"{chain}: first flex pair leaves its channel"
        for pts in t["second"]:
            assert clear(links[1], pts[0], pts[1]) and clear(links[0], pts[2], pts[3]), f"{chain}: second flex pair"
        checked += 4
    for f in P.FINGER_NAMES:
        for pts in S.knuckle_tendons(f)["abd"]:
            assert clear(f"knuckle_{f}", pts[0], pts[1]), f"{f}: abduction pair"
            checked += 1
    for r in S.thumb_rot_routes():  # J13: from under the palm, through the floor and its seat, into the cavity
        drum_end = r.bares[0]
        u = (drum_end[-1] - drum_end[0]) / np.linalg.norm(drum_end[-1] - drum_end[0])
        assert clear("palm", drum_end[1] - 2.0 * u, r.liner[1] + 2.0 * u), f"{r.name} leaves its bore in the palm"
        checked += 1
    for r in S.all_routes():  # every rope leaves its liner's seat in a row comb by a real bore, towards its spool
        seat_end, mouth, tangent = r.bares[-1]
        u = (tangent - seat_end) / np.linalg.norm(tangent - seat_end)
        assert clear("forearm_spine", r.liner[-2] - 2.0 * u, tangent - 0.5 * u), f"{r.name} leaves its bore in the row comb"
        checked += 1
    for pts in S.yoke_bores():  # open along their length; a closed end is the builder's check, below
        assert clear("thumb_rotor", pts[0], pts[0] + 0.98 * (pts[1] - pts[0])), "thumb yoke bore"
    for pts in S.yaw_tendons():  # through the ear, then down the liner hole in the wrist base
        assert clear("wrist_hand_mount", pts[0], pts[1]) and clear("wrist_base", pts[2], pts[4]), "yaw tendon"
    for pts in S.pitch_tendons():
        assert clear("wrist_base", pts[-2], pts[-1]), "pitch tendon through its liner hole"
    assert checked == 60 and K.INSTANCES


def test_closed_yoke_bores_are_flagged_to_the_builder(steps):
    """Two of the rotor's four yoke bores end inside the hub in the committed STL. While that
    is so, the thumb tendon step must tell the builder to check them."""
    from tools.guide import scene as S

    walls = S.yoke_bore_walls()
    assert len(walls) == 4
    closed = [w for w in walls if w > 0.0]
    thumb = next(s for s in steps if s.title == "Thumb tendons")
    flagged = [c for c in thumb.checks if "yoke" in c.text]
    assert bool(closed) == bool(flagged)
    if closed:
        assert f"{len(closed)} of them" in flagged[0].text and f"{max(closed):.1f}".rstrip("0").rstrip(".") in flagged[0].text


def test_tools_page_states_the_bed_the_prints_need(committed):
    """The printer line gives the bed the prints need in the orientation the docs print them in: the print that
    lies on the diagonal and the square it takes, the longest print that lies square along the bed, and the
    tallest. The shells are longer than the bed, so each is in two lengths (decisions M22)."""
    need = pages.bed_need()
    shells = [p for p in data.PRINTED.values() if p.part.startswith("forearm_shell")]
    spine = data.PRINTED["forearm_spine"]
    assert len(shells) == 4 and P.FOREARM_SHELL_LENGTH > P.PRINT_BED[0] > max(max(p.bbox) for p in shells)
    longest = max(shells, key=lambda p: max(p.bbox))
    a, b = pages.footprint(spine)
    square = (a + b) / 2**0.5
    assert a == max(spine.bbox) > P.PRINT_BED[0] - 2 * pages.PLATE_GAP and pages.is_diagonal(spine) and not any(pages.is_diagonal(p) for p in shells)
    assert f"at least {square:.1f} mm square" in need and f"<code>forearm_spine</code> at {a:g} mm, lies along the diagonal" in need and f"a square of {square:.1f} mm" in need
    assert f"<code>{longest.part}</code>, {data.fmt(max(longest.bbox))} mm" in need and "each forearm shell is printed in two lengths" in need
    assert f"Everything fits {' × '.join(f'{v:g}' for v in P.PRINT_BED)} mm" in need
    assert square <= P.PRINT_BED[0] - 2 * pages.PLATE_GAP
    page = committed[committed.index("<h1>Tools and equipment</h1>") :]
    page = page[: page.index("</div></div>")]
    flat = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", page)))
    assert re.sub(r"<[^>]+>", "", need) in flat, "the committed guide's tools page does not carry the bed line"


def test_wrist_bay_pictures_tag_each_spool_and_servo_on_its_own_face(steps):
    """Decisions M22 moved the yaw servo and put its spool on the palmar face. The slot map tags both wrist servos
    on the face they go in from; the spool pictures tag J16 on the dorsal face and J17 on the palmar one; and the
    1:1 page has the sheaves' dowels."""
    from cad import wrist_bay

    by_title = {s.title: s for s in steps}

    def tags(fig) -> list[str]:
        return [m[2] for m in fig.marks if m[0] == "tag"]

    label_step = by_title["Label the servos"]
    assert {"J16", "J17"} <= set(tags(label_step.fig)) and not {"J16", "J17"} & set(tags(label_step.more[0])), "both wrist servos go in from the +Y face"
    yaw = wrist_bay.yaw_servo()
    j17 = next(m for m in label_step.fig.marks if m[0] == "tag" and m[2] == "J17")
    assert yaw.body_z[0] < j17[1][2] < yaw.body_z[1] and abs(j17[1][0] - yaw.x) < 1e-6
    spools = by_title["Onto the spools"]
    dorsal, palmar = spools.fig, spools.more[0]
    assert "J16" in tags(dorsal) and "J17" not in tags(dorsal) and "J17" in tags(palmar) and "J16" not in tags(palmar)
    ropes = by_title["Wrist ropes round the sheaves"]
    assert "J16" in tags(ropes.fig) and "J17" in tags(ropes.more[0])
    # Each face's picture draws a rope only where it runs on that face: no yaw rope on the +Y face, and the palmar pitch
    # rope there only from the dorsal fork to its spool.
    for fig, side in ((ropes.fig, 1), (ropes.more[0], -1)):
        runs = [m for m in fig.marks if m[0] == "route"]
        assert runs and all(((m[1][:-1, 1] + m[1][1:, 1]) * side > 0).all() for m in runs), side
    assert not [m for m in ropes.fig.marks if m[0] == "route" and m[2] == "b"], "a yaw rope is drawn on the +Y face"
    assert sum(1 for m in ropes.more[0].marks if m[0] == "route" and m[2] == "b") == 2 and sum(1 for m in ropes.fig.marks if m[0] == "route") == 2
    assert "Dashed: the two yaw ropes" in ropes.more[0].caption and "No yaw rope runs here" in ropes.fig.caption
    html_text = text_of(G.HTML.read_text())
    for at in wrist_bay.sheaves():
        assert f"{at.dowel_length:g}" in html_text
    assert "2× fork sheaves" in html_text and "2× yaw sheaves" in html_text


def test_bench_test_measures_each_servo_model_and_gives_the_sign_table(steps):
    """Decisions E9. The bench test, where a servo first moves, has the builder find which way each servo model turns for
    a longer pulse, says what the firmware was generated for and what to change if a model turns the other way,
    and gives every joint's horn turn and sign. All of it is read from cad/parameters.py when the guide is built."""
    by_title = {s.title: s for s in steps}
    bench = by_title["Bench-test every servo"]
    said = " ".join(c.text for c in bench.checks)
    lo, mid, hi = data.bench_pulses()
    quarter = (P.SERVO_PULSE_MAX_US - P.SERVO_PULSE_MIN_US) // 4  # a quarter range short of each end (H1E-07)
    assert (lo, mid, hi) == (P.SERVO_PULSE_MIN_US + quarter, 1500, P.SERVO_PULSE_MAX_US - quarter) and f"The sweep's pulses are {lo}, {mid}, {hi} and {mid} µs" in said
    assert "once for an MG90S and once for an MG996R, before any spool is fitted" in said and "With the shaft pointing at you" in said
    assert "No maker's or seller's page read says which (decisions E9)" in said and "Measure both models first" in said
    assert f"is generated for a horn that turns {data.reference_turn()}" in said and data.reference_turn() == "counter-clockwise on both models"
    assert "<code>SERVO_PULSE_TURN</code> in <code>cad/parameters.py</code>" in said and "<code>uv run python firmware/gen_config.py</code> and reflash" in said
    assert 'up = 45 * P.JOINT_BY_NAME["forearm_roll"].sign' in bench.code and "no sign for a joint" not in said
    ends = by_title["Find each model's ends"]  # the ends are found once per model, stepwise (review 2026-12-01, H1E-07)
    assert "for a in range(54, 99, 9):" in ends.code and "turns the outputs off before it asks" in ends.text and "One set serves both models today" in ends.checks[0].text
    assert "KeyboardInterrupt" not in ends.code and "Ctrl-C" not in ends.text  # review 2026-12-02, M17: never stalled waiting for a key
    assert "range(54, 99, 9)" not in bench.code and ends.n == bench.n + 1
    cells = [re.findall(r"<td[^>]*>(.*?)</td>", tr) for tr in re.findall(r"<tr>(.*?)</tr>", bench.table)]
    rows = [c for c in cells if c]
    assert rows == data.sign_rows() == [[j.code, j.servo, {1: "counter-clockwise", -1: "clockwise"}[j.turn], f"{j.sign:+d}"] for j in P.JOINTS]
    cw, ccw = data.horn_turns()
    assert f"clockwise at {len(cw)} joints and counter-clockwise at {len(ccw)}" in bench.table and len(cw) + len(ccw) == len(P.JOINTS)


def test_range_check_starts_with_a_check_that_each_joint_moves_the_commanded_way(steps):
    """The range check moves each joint up from mid-range first and says, per joint, what a rising angle looks like, with
    its horn turn and sign, and what a joint that runs backwards means."""
    from tools import turns as T

    by_title = {s.title: s for s in steps}
    rng = by_title["Check the range and the scale"]
    rise = data.doc_num("calibration.md", r"Command each joint (\d+)° above its mid-range")
    assert f"Command each fitted joint {rise}° above mid-range, then to its low and high limit" in rng.text
    assert f"for a in dict.fromkeys((MID[j.name] + {rise}, j.lo, j.hi)):" in rng.code
    said = " ".join(c.text for c in rng.checks)
    assert f"Direction first. On each joint's first move, {rise}° up from mid-range, it must move the way the table says" in said
    assert f"redo step {by_title['Bench-test every servo'].n}" in rng_text(rng, steps) and "No trim or ratio corrects a direction" in said
    assert "every joint on one servo model goes the other way" in said and "one joint alone does" in said and "no sign for a joint" not in said
    rows = [re.findall(r"<td[^>]*>(.*?)</td>", tr) for tr in re.findall(r"<tr>(.*?)</tr>", rng.table)]
    rows = [r for r in rows if r]
    assert len(rows) == len(P.JOINTS)
    for (code, looks, turn, sign), j in zip(rows, P.JOINTS):
        want = T.rising(j.name)
        assert (code, looks, turn, sign) == (j.code, want[0].upper() + want[1:], T.WORDS[j.turn], f"{j.sign:+d}"), j.code
    trim = by_title["Trim each joint"].text
    assert "a positive trim raises the angle on every joint" in trim
    liners = by_title["Cut the liners"].text
    assert "<b>+</b> is the abduction tendon anchored on the knuckle block's thumb side" in liners
    assert "<b>extensor</b> is the tendon in a flex pair's dorsal channel" in liners and "<b>a</b> is the J13 rope in the drum's groove nearer the wrist" in liners


def rng_text(step, steps) -> str:
    """A step's check text with its references to other steps filled in, as the guide prints them."""
    keys = {s.key: s.n for s in steps if s.key}
    return re.sub(r"\[\[([\w-]+)\]\]", lambda m: f"step {keys[m.group(1)]}", " ".join(c.text for c in step.checks))


def test_the_sign_table_follows_the_servo_model_when_the_guide_is_built(monkeypatch):
    """Change which way a servo model turns and the guide's sign table, its words for what config.h was generated
    for and the bench sweep's pulses are read again: the MG90S joints change sign, the pulses do not."""
    before = data.sign_rows()
    monkeypatch.setitem(P.SERVO_PULSE_TURN, "MG90S", -1)
    after = data.sign_rows()
    for a, b, j in zip(before, after, P.JOINTS):
        assert a[:3] == b[:3] and int(b[3]) == (-int(a[3]) if j.servo == "MG90S" else int(a[3])), j.code
    assert data.reference_turn() == "clockwise on the MG90S and counter-clockwise on the MG996R"
    assert f"<td>{P.JOINTS[0].code}</td><td>MG90S</td><td>clockwise</td><td>+1</td>" in book._sign_table()
    bench = next(s for s in book._stage0() if s.title == "Bench-test every servo")  # the step, built again
    said = " ".join(c.text for c in bench.checks)
    assert "is generated for a horn that turns clockwise on the MG90S and counter-clockwise on the MG996R" in said
    assert f"<td>{P.JOINTS[0].code}</td><td>MG90S</td><td>clockwise</td><td>+1</td>" in bench.table
    monkeypatch.setitem(P.SERVO_PULSE_TURN, "MG996R", -1)
    assert data.reference_turn() == "clockwise on both models" and data.bench_pulses() == (1000, 1500, 2000)
    monkeypatch.setattr(P, "SERVO_PULSE_MIN_US", 600)  # the pulses in the step's text are the simulator's, not typed
    assert data.bench_pulses() == (1075, 1550, 2025)
    bench = next(s for s in book._stage0() if s.title == "Bench-test every servo")
    assert "The sweep's pulses are 1075, 1550, 2025 and 1550 µs" in " ".join(c.text for c in bench.checks)


# --- The proofread of 2026-11-22: order, cross-references, plates, lengths ---------------------
def page_bodies(doc: str) -> dict[int, str]:
    """Page number -> that page's HTML."""
    return {int(n): body for n, body in re.findall(r"<div class='?page[^>]*? id=p(\d+)[^>]*>(.*?)(?=\n<div class=|\n</body>)", doc, re.S)}


def test_python_helper_is_set_up_before_any_step_uses_it(steps):
    """A step whose code calls the helper (hc, hold, MID) comes after a step that has the builder paste it, and
    says which step that was unless it prints the helper itself or is a calibration step, which all follow Connect.
    The bench test has only one servo plugged in, on J18's output, so nothing before calibration poses any joint but J18:
    after a stop the firmware refuses E until a new pose (decisions E11), so the bench sends MID, J18's output at its
    centre, or MID with J18 moved."""
    by_title = {s.title: s for s in steps}
    defines = [s for s in steps if "hc = HandClient(" in s.code]
    uses = [s for s in steps if re.search(r"\bhc\.|\bhold\(|\bMID\b", s.code)]
    assert [s.title for s in defines] == ["Set up the bench rig", "Connect"] and len(uses) >= 6
    rig, connect = defines
    for s in uses:
        assert s.n >= rig.n, f"step {s.n} uses the helper before step {rig.n} sets it up"
        if s in defines:
            continue
        if s.stage == book.STAGES.index("Calibration"):
            assert s.n > connect.n, s.title
        else:
            assert f"step {rig.n}" in s.code_note, f"step {s.n} does not say where its helper comes from"
            for arg in re.findall(r"set_pose\((.*?)\)\s*(?:#|;|$)", s.code, re.M):
                assert re.fullmatch(r'MID|\{\*\*MID, "forearm_roll": [^,{}]+\}', arg), (
                    f"step {s.n} poses a joint other than J18, but only the bench rig's one servo is plugged in: {arg}"
                )
    assert "uv run python -i" in rig.text and "close the app" in rig.text and "ls /dev/cu.usbmodem*" in rig.text
    bench, centre = by_title["Bench-test every servo"], by_title["Centre every servo"]
    assert rig.n < bench.n < centre.n < connect.n
    # Centring: the sweep ends on the centre pulse, so a servo that passed is centred, and one that was turned goes back on J18's output.
    assert data.bench_pulses()[1] == data.SERVO_CENTRE_US and "for a in (-up, 0, up, 0):" in bench.code
    j18 = P.JOINT_BY_NAME["forearm_roll"]
    assert "hc.set_pose(MID); hc.enable()" in centre.code and f"board {'AB'[j18.board]} channel {j18.channel}" in centre.text
    assert f"step {bench.n}" in centre.text and f"step {rig.n}" in centre.text
    # The weight test is the MG90S's, and the bench step explains the J18 output it uses.
    assert "An MG90S must also weigh" in bench.text and "Test every MG996R the same way, without the weight" in bench.text
    assert f"the {j18.code} output" in bench.text and "whose command is the servo's own angle" in bench.text
    connect_text = connect.text
    assert connect_text.index("close the app") < connect_text.index("paste the helper"), "the app and the helper would hold the same port"


def test_every_cross_reference_points_at_the_step_or_page_it_names(steps, committed):
    by_key = {s.key: s for s in steps if s.key}
    by_title = {s.title: s for s in steps}
    assert len(by_key) == len([s for s in steps if s.key]), "two steps share a key"
    assert "[[" not in committed and "{{page:" not in committed, "a reference was left unfilled"
    assert "next page" not in committed and "in the next step" not in committed, "a relative reference breaks when the pages move"
    for n in map(int, re.findall(r"\bsteps? (\d+)", text_of(committed))):
        assert 1 <= n <= len(steps), f"step {n} does not exist"
    pages_ = page_bodies(committed)

    def page_of(heading: str) -> int:
        return next(n for n, body in pages_.items() if f"<h1>{heading}</h1>" in body)

    assert f"drawn at full size on page {page_of('Screws and pins at 1:1')}" in pages_[page_of("Parts sorting")]
    assert f"in the print plan, from page {page_of('Print plan')}" in pages_[page_of("Tools and equipment")]
    # The bench rig is the wiring steps less the ribbon and the junction board, which need the roll base and the forearm (decisions E10).
    rig, ribbon, junction, hub, on = by_key["rig"], by_key["ribbon"], by_key["junction"], by_key["hub"], by_key["forearm-on"]
    first, last, coil = by_key["wire-first"], by_key["wire-last"], by_key["coil"]
    # Audit 2026-12-07 (HAND1-CAD-BOM-GUIDE-8, NEON-R16-3): wiring, ribbon prep, junction notice, flash and meter checks precede bolting roll_base, laying coil floor, bench wiring, hub & forearm closure.
    roll_base = by_key["roll-base"]
    assert first.n < by_key["supply"].n < ribbon.n < junction.n < last.n < roll_base.n < coil.n < hub.n < on.n
    assert f"step {first.n} to step {last.n}, but not step {ribbon.n} or step {junction.n}" in rig.text
    base = by_key["base-wiring"]
    assert f"step {ribbon.n}" in base.text and f"step {last.n}" in base.text and f"step {rig.n}" in base.text and "cup" not in base.text
    assert roll_base.n < coil.n < base.n < hub.n and f"step {ribbon.n}" in coil.text and "roll_coil_floor" in coil.printed
    # The ribbon cannot be wound, go through the hub's slot or reach the junction before those steps: its step says when each happens.
    for s in (coil, base, hub, on):
        assert f"(step {s.n})" in ribbon.text or f"at step {s.n}" in ribbon.text, s.title
    assert "feed the band's upper lead up through the hub's slot and the supply pair through its two power holes" in hub.text
    assert f"step {junction.n}" in on.text and f"(step {on.n})" in junction.text
    assert ("stripboard", "1") in junction.extra and not any(k == "stripboard" for k, _ in on.extra) and "perfboard" not in book.EXTRAS
    # The wrist's liners are seated where their step says, and the later steps point back at it.
    rot, hand = by_key["rot-liners"], by_title["Liners into the hand"]
    assert f"step {by_key['wrist-on'].n}" in rot.text and "Trim each" in rot.text and "CA glue" in rot.text and rot.n < hand.n
    assert f"step {rot.n}" in hand.text and f"step {by_key['wrist-on'].n}" in hand.text and "Lead their free ends" not in hand.text
    assert f"in step {by_key['mount'].n}" in by_key["yaw-anchors"].checks[0].text
    trouble = text_of(pages_[page_of("Troubleshooting")])
    assert f"redo step {by_key['bench'].n}" in trouble and f"(step {by_key['link'].n} to step {by_key['coupler'].n})" in trouble
    assert f"(step {by_key['range'].n})" in trouble and f"(step {by_key['trim'].n})" in trouble


def test_no_plate_mixes_materials_and_supports_are_noted_on_the_parts_that_need_them(committed):
    batches = pages.plates()
    for n, batch in enumerate(batches, start=1):
        assert len({p.material for p, *_ in batch}) == 1, f"plate {n} mixes {sorted({p.material for p, *_ in batch})}"
    tpu = [n for n, batch in enumerate(batches, start=1) if batch[0][0].material != "PETG"]
    assert len(tpu) == 1 and len(batches[tpu[0] - 1]) == sum(p.qty for p in data.PRINTED.values() if p.material != "PETG")
    cells = dict(re.findall(r"<div class=cell>.*?<b>([\w]+)</b>\d+× [\w ]+? · plate [\d, ]+<br>(.*?)</div>", committed.replace("_<wbr>", "_"), re.S))
    assert set(pages.EARED) == {f"{f}_proximal" for f in P.FINGER_NAMES} | {"thumb_metacarpal"}
    for part, how in cells.items():  # a card says "support" only where the docs' row for that part does
        p = data.PRINTED[part]
        assert ("support under the coupler ear" in how) == (part in pages.EARED), part
        if p.group in P.FINGER_NAMES and not part.endswith(("_pad", "_coupler")) and part not in pages.EARED:
            assert how.endswith("no supports"), part
    for n, batch in enumerate(batches, start=1):
        assert f"<b>Plate {n}</b> · {len(batch)} print{'s' if len(batch) > 1 else ''} · {batch[0][0].material}" in committed
    assert "A plate holds one material" in committed and "as it sits in the hand, not as it lies on the bed" in committed


def test_part_names_wrap_at_underscores_only_and_tables_keep_their_headers(committed, steps):
    for part in data.PRINTED:
        if "_" in part:
            assert f"<span>{part}<" not in committed and f"<span>{part.replace('_', '_<wbr>')}<" in committed, part
    assert not re.search(r"columns:2[^>]*>\s*<table", committed), "a table split by CSS columns has no header over its second half"
    halves = re.findall(r"<div class='cols2 twocol'>(.*?)</div>", committed, re.S)
    assert len(halves) >= 6
    for pair in halves:
        tables = re.findall(r"<table.*?</table>", pair, re.S)
        heads = [re.search(r"<tr>(<th.*?)</tr>", t, re.S).group(1) for t in tables]
        assert len(tables) == 2 and heads[0] == heads[1], "the second half of a table has another header, or none"
    # No command is cut inside a word: a line of code fits the width it is set in, and the long one is carried on with a backslash.
    assert "word-break: break-all" not in committed
    for s in steps:
        for line in s.code.splitlines():
            assert len(line) <= book.PRE_COLS, f"step {s.n}: {line}"
    flash = next(s for s in steps if s.key == "flash")
    assert "--additional-urls \\\n    https://" in flash.code and flash.code.replace(" \\\n    ", " ") == book.code_blocks("README.md", "### 3. Firmware")[0]
    tools = next(b for b in page_bodies(committed).values() if "<h1>Tools and equipment</h1>" in b)
    consumables = next(b for b in page_bodies(committed).values() if "<h1>Consumables and bench parts</h1>" in b)
    assert "https://" not in tools and f"installed in step {flash.n}" in tools and "<th>In the BOM?</th>" in consumables


def test_throat_text_says_what_the_cad_table_says(steps):
    """Decisions M21. The step's words about the throat's rows are worked out from THROAT_PLAN, like its table: on each
    face the two rows nearest the spine hold liners to inner and to outer seats mixed, and the third only inner ones."""
    from cad import forearm as F
    from cad import routes as RT

    step = next(s for s in steps if s.title == "Up through the attic and the throat")
    kinds = book.throat_row_kinds()
    assert sum(sum(c.values()) for c in kinds.values()) == len(RT.throat_plan()) == data.N_FINGER_TENDONS
    rows = [re.findall(r"<td>(.*?)</td>", tr) for tr in re.findall(r"<tr>(.*?)</tr>", step.table)]
    rows = [r for r in rows if r]
    assert len(rows) == 2 * len(P.THROAT_ROWS)
    for face, n, cells in rows:
        ends = Counter({"i": "inner", "o": "outer"}[c[-1]] for c in cells.split(", ") if c != "–")
        assert ends == kinds[(1 if face == "+Y" else -1, int(n))], (face, n)
    for (side, n), c in kinds.items():  # what the sentence claims, held to the plan itself
        assert (len(c) == 2) == (n in (1, 2)) and (n != 3 or set(c) == {"inner"}), (side, n, c)
    assert "rows 1 and 2, the rows nearest the spine, hold inner and outer liners mixed, and row 3 holds only inner ones" in step.text
    docs = (ROOT / "docs" / "assembly.md").read_text()
    for text in (step.text, docs):
        assert "outer liners take the row" not in text
    assert "the two rows nearest the spine hold inner and outer liners mixed, and the third row only inner ones" in docs
    assert F.throat_slots(1)[0][1] < F.throat_slots(1)[-1][1], "row 1 is the row on the spine"


def test_every_tendon_and_wrist_liner_has_a_length_from_the_cad_routes(steps):
    """Decisions M21, M22. The tendon table gives a length for each of the 34 tendons, worked out from cad/routes.py and
    cad/wrist_bay.py with the docs' turns and spare; the wrist ropes' lengths are also in the steps that cut them."""
    from cad import routes as RT
    from cad import wrist as W
    from cad import wrist_bay as WB
    from tools.guide import scene as S

    by_title = {s.title: s for s in steps}
    cuts = book.tendon_cuts()
    assert sum(len(v) for v in cuts.values()) == data.N_FINGER_TENDONS + data.N_WRIST_TENDONS == 34
    word, turns = book._turns()
    assert (word, turns) == ("two", 2)
    spare = float(data.doc_num("assembly.md", r"with (\d+) mm to spare"))
    step = by_title["Cut the tendons"]
    plain = text_of(step.table.replace("<br>", " ").replace("</td>", " "))
    routes = {r.name: r for r in S.all_routes()}
    total = 0.0
    for j in [j for j in P.JOINTS if j.servo == "MG90S"]:
        for i, (name, mm) in enumerate(cuts[j.name]):
            r = routes[f"{j.name} {name}"]
            run = S.tendon_length(j.name, i, turns)
            assert mm % 5 == 0 and 0 <= mm - (run + spare) < 5, (j.code, name)
            # the rope is longer than its liner as fitted, by its run in the hand and at the spool
            assert run > RT.liner_cut(r) - P.LINER_TRIM + r.bare_length + turns * np.pi * P.SERVO_SPOOL_PCD - 1e-6, (j.code, name)
            assert f"{name}: {mm}" in plain, (j.code, name)
            total += mm
    bought = data.bom_one(r"wire rope 0\.5 mm")
    metres = bought.qty * float(re.search(r"(\d+) m$", bought.part).group(1))
    assert total / 1000 <= metres and f"{total / 1000:.1f}".rstrip("0").rstrip(".") + " m in all" in step.text
    assert abs(total / 1000 - float(re.search(r"at least (\d+) m needed", bought.note).group(1))) < 1.0, "the BOM's note and the table disagree"
    rope_spare = float(data.doc_num("assembly.md", r"Leave (\d+) mm spare at each spool"))
    wrist_word, wrist_turns = book._wrist_turns()
    assert (wrist_word, wrist_turns) == ("two", 2)
    wrist_total = 0.0
    for name in WB.ROPES:
        rope = WB.ropes()[name]
        run = S.wrist_rope_length(name, wrist_turns)
        mm = book.wrist_rope_cut(name)
        assert run > RT.length(np.array(rope.points())) and 0 <= mm - (run + rope_spare) < 5, name
        cutter = by_title["Yaw anchors" if rope.joint == "wrist_yaw" else "Wrist pitch tendons (J16)"]
        assert f"the {book.WRIST_ROPE_WORDS[name]} one {mm} mm" in cutter.text and f"{book.WRIST_ROPE_WORDS[name]}: {mm}" in plain, name
        assert "cutters" in cutter.tools and "eyes" in cutter.tools and "crimper" in cutter.tools, cutter.title
        wrist_total += mm
    assert book.wrist_rope_cut("P-") > book.wrist_rope_cut("P+"), "the palmar pitch rope crosses the spine, so it is the longer"
    bought = data.bom_one(r"wire rope 0\.8 mm")
    assert wrist_total / 1000 <= bought.qty * float(re.search(r"(\d+) m$", bought.part).group(1))
    # The wrist liners: glued guides that end WRIST_LINER_TAIL below the flange, their lengths from the same routes.
    pitch, yaw = by_title["Wrist pitch tendons (J16)"], by_title["Wrist yaw tendons (J17)"]
    for step_, joint, top in ((pitch, "wrist_pitch", W.BASE_Z1), (yaw, "wrist_yaw", 0.0)):
        lengths = [S.wrist_liner_length(n) for n in WB.ROPES if WB.JOINT_OF[n] == joint]
        assert all(top - W.BASE_Z0 + P.WRIST_LINER_TAIL <= v < 1.02 * (top - W.BASE_Z0 + P.WRIST_LINER_TAIL) for v in lengths), joint
        assert f"Cut two liners {round(lengths[0])} mm long" in step_.text and f"{P.WRIST_LINER_TAIL:g} mm" in step_.text, joint
        assert "glue" in step_.text and any(k == "ca" for k, _ in step_.extra) and "gloves" in step_.tools
    assert "Squeeze a #2 tube flat on one end of each rope" in pitch.text


def test_steps_list_the_tools_their_work_needs(steps, committed):
    """Every step that cuts a dowel lists the rotary tool and eye protection; the hex keys cover every thread a screw
    has; a step with a nut that sits in no trap lists something to hold it; and what a step uses that the BOM does
    not buy is marked so."""
    by_title = {s.title: s for s in steps}
    for s in steps:
        if any(k.startswith("dowel") and note and "cut" in note[0] and "uncut" not in note[0] for k, _, *note in s.hw):
            assert {"rotary", "eyes"} <= set(s.tools), f"step {s.n} cuts a dowel"
    # NEON-R10-1: every step combining wire cutters with steel wire rope cutting/trimming must list eye protection.
    for s in steps:
        if "cutters" not in s.tools:
            continue
        has_rope = any(k in ("rope05", "rope08") for k, *_ in s.extra)
        low = (s.text + " " + s.table).lower()
        cuts_steel_wire = has_rope or "trim flush" in low or "trim the tail" in low or "cut the tendon" in low
        if cuts_steel_wire:
            assert "eyes" in s.tools, f"NEON-R10-1: step {s.n} ({s.title}) cuts/trims steel wire rope without 'eyes'"
    assert "eyes" in by_title["Fingertip pad, then clear the channels"].tools
    assert "eyes" in by_title["Thumb rotation tendons (J13)"].tools
    for title in ("Anchor and route the finger tendons", "Thumb tendons"):
        assert {"crimper", "cutters", "eyes"} <= set(by_title[title].tools), f"NEON-R11-1: {title} missing cutters/eyes"
    # NEON-R11-3 / OPUS-R12-4 / NEON-R12-1,2,5 / OPUS-R12-5: full 73-step tool & consumable parity
    # across marking, paint-pen, labeling (plus no stale labels/paint_pen), heat-shrink, stripping,
    # cutting, multimeter, and crimping.
    for s in steps:
        low = s.text.lower()
        low_all = (s.text + " " + " ".join(c.text for c in s.checks)).lower()
        tools = set(s.tools)
        extras = {k for k, _ in s.extra}
        hws = {k for k, *_ in s.hw}
        # 1. Paint-pen marking <-> paint_pen extra
        if "paint-pen" in low or "paint pen" in low:
            assert "paint_pen" in extras, f"step {s.n} ({s.title}) omits paint_pen in extra"
        if "paint_pen" in extras:
            assert "paint-pen" in low or "paint pen" in low, f"step {s.n} ({s.title}) has stale paint_pen in extra"
        # 2. Any general marking instruction (excluding references to existing marks) -> labels or paint_pen
        for m in re.finditer(r"\bmark\b", low):
            ctx = low[max(0, m.start() - 20) : min(len(low), m.end() + 25)]
            if not any(ok in ctx for ok in ("witness mark", "clock mark", "the mark")):
                assert {"labels", "paint_pen"} & extras, f"OPUS-R12-4: step {s.n} ({s.title}) marks ({ctx!r}) without labels/paint_pen"
        # 3. Labeling <-> labels extra (and no stale labels!)
        if re.search(r"\blabel\b", low):
            assert "labels" in extras, f"step {s.n} ({s.title}) instructs labeling without labels in extra"
        if "labels" in extras:
            assert re.search(r"\blabel\b|\bmark\b", low), f"NEON-R12-5: step {s.n} ({s.title}) has stale labels in extra"
        # 4. Heat-shrink sleeving & XT60 / power-splice soldering -> shrink extra & heatgun tool (NEON-R12-1, OPUS-R12-5, OPUS-R13-2)
        if re.search(r"heat[- ]shrink|\bsleeve\b|lap splice|xt60 solder cup", low) or "xt60" in hws:
            assert "shrink" in extras, f"NEON-R12-1/OPUS-R12-5: step {s.n} ({s.title}) omits shrink in extra"
        if "shrink" in extras:
            assert "heatgun" in tools, f"OPUS-R13-2: step {s.n} ({s.title}) consumes heat-shrink without heatgun in tools"
        # 5. Multimeter checks -> meter tool; repeating/running the 10 meter checks also requires computer (and driver outside Stage-0 rig overview) (NEON-R14-3, CARBON-R14-1)
        if "meter checks" in low or "read above 1 kω" in low or "[[wire-last]]" in low or "step 61" in low:
            assert "meter" in tools, f"step {s.n} ({s.title}) omits meter in tools"
        if "meter checks" in low or "[[wire-last]]" in low or "step 61" in low:
            assert "computer" in tools, f"NEON-R14-3/CARBON-R14-1: step {s.n} ({s.title}) runs meter checks without computer in tools"
            if s.key != "rig":
                assert "driver" in tools, f"NEON-R14-3/CARBON-R14-1: step {s.n} ({s.title}) runs meter checks without driver in tools"
        # 6. Wire-termination stripping (18/16/12 AWG, hookup, ribbon, mains, supply pair) -> strippers tool
        if re.search(r"\bstrip\b", low) or (
            (({"wire16", "hookup", "mains"} & extras) or "ribbon" in hws or "supply pair" in low)
            and re.search(r"\bsolder\b|lever connector|fork terminal", low)
            and s.key != "rig"
        ):
            assert "strippers" in tools, f"NEON-R12-5: step {s.n} ({s.title}) terminates wire without strippers"
        # 7. Cutting/snipping/trimming wire, rope, liners, ribbon, or servo horns -> cutters tool
        for m in re.finditer(r"\b(cut|snip|trim)\b", low):
            ctx = low[max(0, m.start() - 18) : min(len(low), m.end() + 28)]
            if s.stage == 8 and m.group(1) == "trim" and "tail" not in ctx and "flush" not in ctx:
                continue
            if any(ok in ctx for ok in ("cut to", "dowel", "cut for", "cut the track", "piece of stripboard", "trim window", "trim(", "trims", "trimmed to")):
                continue
            assert "cutters" in tools, f"NEON-R12-5: step {s.n} ({s.title}) cuts/trims ({ctx!r}) without cutters"
        # 8. Crimping crimps or fork terminals -> crimper tool
        if ("forks" in extras or re.search(r"\bcrimp\b", low)) and "do not crimp" not in low and "already" not in low_all[:80]:
            if re.search(r"crimp a|crimp #|crimp gauge|squeeze.*crimp|close each.*crimp|crimp tube", low):
                assert "crimper" in tools, f"step {s.n} ({s.title}) crimps without crimper"
        # 9. PSU/board screw terminals & +V ADJ. meter-check trim -> driver tool (NEON-R13-2, NEON-R14-3, CARBON-R14-1)
        if s.key != "rig" and re.search(r"screw clamps|terminal block|wire l, n|meter checks|\[\[wire-last\]\]|step 61", low):
            assert "driver" in tools, f"NEON-R13-2/NEON-R14-3: step {s.n} ({s.title}) fastens screw terminals or trims +V ADJ. without driver"
    # Pin exact Stage 7/8 & BOM heat-shrink / fork / driver parity expectations (NEON-R12-1,2,4,5; OPUS-R12-1,4,5; NEON-R13-1,2; OPUS-R13-2)
    assert any(k == "paint_pen" for k, _ in by_title["Spools onto the MG90S"].extra)
    centre = by_title["Centre the servos"]
    assert any(k == "paint_pen" for k, _ in centre.extra) and not any(k == "labels" for k, _ in centre.extra)
    assert any(k == "labels" for k, _ in by_title["Ribbon clock spring"].extra)
    assert "heatgun" in by_title["Logic wiring"].tools
    assert "heatgun" in by_title["Ribbon clock spring"].tools
    s_mains = by_title["Mains and the supply"]
    assert {"driver", "cutters", "strippers", "crimper"} <= set(s_mains.tools)
    assert any(k == "forks" and "22–16 AWG" in v for k, v in s_mains.extra)
    s_power = by_title["Power lead and the servo bus"]
    assert {"driver", "iron", "heatgun", "cutters", "strippers", "crimper"} <= set(s_power.tools)
    assert any(k == "shrink" for k, _ in s_power.extra)
    assert any(k == "forks" and "12–10 AWG" in v and "16–14 AWG" in v for k, v in s_power.extra)
    assert "heat-shrink" in s_power.text.lower() and "lap splice" in s_power.text.lower() and "xt60 solder cups" in s_power.text.lower()
    s_meter = by_title["Meter checks, then one servo"]
    assert {"driver", "meter", "computer"} <= set(s_meter.tools), f"NEON-R13-2: Step 61 tools={s_meter.tools}"
    # NEON-R13-1: Stage 7 Parts Sorting (p15) must never emit a blank count for fork terminals; it displays 5× + 3-gauge split.
    p15 = page_bodies(committed)[15]
    fork_rows = re.findall(r"<div class=row><span class=th></span><span class=q>([^<]*)</span><span>([^<]*fork terminal[^<]*(?:<small>.*?</small>)?)</span></div>", p15)
    assert fork_rows, "NEON-R13-1: fork terminal row missing from Stage 7 Parts Sorting (p15)"
    fork_total = 0
    for q_txt, body_txt in fork_rows:
        assert q_txt.endswith("×") and q_txt[:-1].isdigit(), f"NEON-R13-1: blank or non-integer fork count on p15: {(q_txt, body_txt)!r}"
        fork_total += int(q_txt[:-1])
    assert fork_total == 5, f"NEON-R13-1: expected 5 total fork terminals on p15, got {fork_total} ({fork_rows})"
    fork_blob = " ".join(b for _, b in fork_rows)
    for gauge in ("22–16 AWG", "16–14 AWG", "12–10 AWG"):
        assert gauge in fork_blob, f"NEON-R13-1: Stage 7 Parts Sorting (p15) missing {gauge!r} in {fork_blob!r}"
    # NEON-R14-2: _parse_extra_qty handles both "N (note)" and "N, note" (not cut-length specs); jumpers render 9× + "cut in half" on both p15 and Step 58, and no numeric-count extra renders a blank qty.
    assert pages._parse_extra_qty("9 (cut in half)") == (9, "cut in half")
    assert pages._parse_extra_qty("9, cut in half") == (9, "cut in half")
    assert pages._parse_extra_qty("13 short lengths") == (None, "13 short lengths")
    assert pages._parse_extra_qty("2 lengths") == (None, "2 lengths")
    for s in steps:
        for k, qty in s.extra:
            if re.match(r"^\d+(?:\s*(?:\(|,)|$)", qty):
                n_val, _ = pages._parse_extra_qty(qty)
                assert n_val is not None and n_val > 0, f"NEON-R14-2: step {s.n} extra {(k, qty)!r} failed integer parse"
    jumper_p15 = re.findall(r"<div class=row><span class=th></span><span class=q>([^<]*)</span><span>(female-to-female jumper(?:<small>.*?</small>)?)</span></div>", p15)
    assert jumper_p15 == [("9×", "female-to-female jumper<small>cut in half</small>")], f"NEON-R14-2: unexpected p15 jumper row: {jumper_p15!r}"
    p_bodies = page_bodies(committed)
    step58_page = next(b for b in p_bodies.values() if "<h3>Ribbon clock spring</h3>" in b)
    jumper_s58 = re.findall(r"<div class=row><span class=th></span><span class=q>([^<]*)</span><span>(female-to-female jumper(?:<small>.*?</small>)?)</span></div>", step58_page)
    assert jumper_s58 == [("9×", "female-to-female jumper<small>cut in half</small>")], f"NEON-R14-2: unexpected Step 58 jumper row: {jumper_s58!r}"
    # No extra row on p15 or any step page may leave <span class=q></span> blank when its text/small note begins with a discrete count
    for pno, body in p_bodies.items():
        for q_txt, item_txt in re.findall(r"<div class=row><span class=th></span><span class=q>([^<]*)</span><span>(.*?)</span></div>", body):
            if q_txt == "":
                sm = re.search(r"<small>(.*?)</small>", item_txt)
                if sm:
                    assert not re.match(r"^\d+(?:\s*(?:\(|,)|$)", sm.group(1)), f"NEON-R14-2: blank qty with numeric count on p{pno}: {item_txt!r}"
    # Every use named in bom/bom.csv's heat-shrink row maps to a step listing shrink
    shrink_steps = [s for s in steps if any(k == "shrink" for k, _ in s.extra)]
    shrink_text = " ".join(s.text.lower() for s in shrink_steps)
    assert {"Logic wiring", "Power lead and the servo bus", "Ribbon clock spring"} <= {s.title for s in shrink_steps}
    for use_needle in ("10 kω resistor", "12-to-16 awg fuse splice", "xt60 solder cups", "jumper"):
        assert use_needle in shrink_text, f"OPUS-R12-5: heat-shrink step text missing {use_needle!r}"
    s_coil = by_title["Roll servo, floor ring and clock spring"]
    assert {"iron", "hex", "cutters"} <= set(s_coil.tools)
    sheaves = by_title["Sheaves into their forks"]
    assert "cut to" in sheaves.text and {"rotary", "eyes"} <= set(sheaves.tools)
    threads = sorted({s.thread for s in data.SCREWS.values()})
    assert threads == [2, 3, 4] and book.TOOLS["hex"][0] == "Hex keys for M2, M3 and M4 socket screws"
    roll_base = by_title["Bolt the base down"]
    assert {"drill", "hex", "spanner"} <= set(roll_base.tools) and ("board", "1") in roll_base.extra and "drill them to clear an M4 screw" in roll_base.text
    assert any(k in ("labels", "paint_pen") for k, _ in roll_base.extra), "OPUS-R12-4/NEON-R16-3: Step 62 missing marking tool"
    base = by_title["Wire the bench board"]
    assert {"driver", "strippers", "meter", "computer"} <= set(base.tools) and ("tape", "") in base.extra
    s_forearm_on = by_title["Forearm onto the hub"]
    assert {"hex", "iron", "cutters", "strippers"} <= set(s_forearm_on.tools)
    assert data.SCREWS["bench"].thread == 4 and "clears an M4 screw" in book.TOOLS["drill"][0]
    for s in steps:  # the shell ears' nuts sit in traps; the others are held
        if any(k in ("nut_m3", "nut_m4") for k, *_ in s.hw) and "nut traps" not in s.text:
            assert "spanner" in s.tools, f"step {s.n} has a loose nut and nothing to hold it"
    logic = by_title["Logic wiring"]
    n_logic = len(data.md_table("wiring.md", "### Pico to both PCA9685 boards")) - 1
    assert ("hookup", f"{2 * n_logic + 3} short lengths") in logic.extra and f"Cut {2 * n_logic + 3} lengths of hookup wire" in logic.text  # the divider's lever stub, its wire to GP26 and the Pico's own ground (C19)
    assert "GND (pin 28) to the ground lever connector" in logic.text and "across GP26 and AGND (pin 33)" in logic.text
    # The BOM buys the hookup wire, the jumpers and the bench board since the 2026-12-01 review (H1E-10); only labels are not bought.
    assert [ln for ln in data.BOM_LINES if re.search(r"hook-?up", ln.part, re.I)] and [ln for ln in data.BOM_LINES if re.search(r"jumper wire", ln.part, re.I)]
    for key in ("hookup", "board", "jumpers", "stripboard", "headers", "tape", "resistor10k"):
        assert book.EXTRAS[key][1] == "BOM" and key in book.CONSUMABLES
    assert book.EXTRAS["labels"][1] == "not in the BOM" and "labels" in book.CONSUMABLES
    assert book.EXTRAS["paint_pen"][1] == "not in the BOM" and "paint_pen" in book.CONSUMABLES
    consumables = next(b for b in page_bodies(committed).values() if "<h1>Consumables and bench parts</h1>" in b)
    assert consumables.count("<span class=nb>not in the BOM</span>") == 2
    firm = "stop when the head seats and the screw turns firm"
    assert firm in by_title["Forearm onto the hub"].text and firm in committed[committed.index("<h1>Screws and pins at 1:1</h1>") :]


def test_troubleshooting_and_pictures_say_what_the_cad_has(steps, built, committed):
    doc, figs = built
    by_title = {s.title: s for s in steps}
    trouble = text_of(next(b for b in page_bodies(committed).values() if "<h1>Troubleshooting</h1>" in b))
    # No row calls a part missing from the CAD that stl/ has: every chain has its coupler link.
    assert "not in the CAD" not in trouble and "DIP joints flop" not in trouble
    assert all(f"{chain}_coupler" in data.PRINTED for chain in L.CHAINS) and "the coupler link alone drives it" in trouble
    assert "every joint on one servo model" in trouble and "in each other's seats" in trouble and "No trim or ratio corrects a direction" in trouble
    assert f"±{P.CAL_TRIM_LIMIT_DEG:g} servo degrees, and within ±{P.WRIST_SERVO_END_MARGIN_DEG:g} for a wrist joint" in trouble
    # The power diagram: ground runs under the fuse holder and under the switch, which break +V only, and crosses no gap (decisions E10).
    svg = pages.power_svg()
    assert re.findall(r'd="M(\d+) 18H', svg) == [] and 'd="M26 18V27H80V18"' in svg and 'd="M106 18V27H160V18"' in svg
    assert svg.count('stroke="#fff"') == 0 and "Board A" not in svg and "Switch" in svg and "Lever connectors" in svg
    # The thumb's joints step draws everything its parts box lists.
    chain = figs["s-thumb-chain"]
    said = [m[2] for m in chain.marks if m[0] == "label"]
    assert any("coupler link" in t for t in said) and "coupler dowel" in said and "pad" in said
    assert sum(1 for it in chain.items if it.cls == "new") >= 4 and sum(1 for m in chain.marks if m[0] == "arrow") >= 7
    # The wrist servos are tagged where they go in, and the bracket's pedestal is named in the picture and the text.
    servos = by_title["Wrist servos into the spine"].fig
    assert {"J16", "J17"} <= {m[2] for m in servos.marks if m[0] == "tag"} and sum("shaft" in m[2] for m in servos.marks if m[0] == "label") == 2
    sheaves = by_title["Sheaves into their forks"]
    assert "the pedestal, the block whose foot sits on the spine" in sheaves.text
    assert any(m[0] == "label" and m[2].startswith("pedestal") for m in sheaves.more[0].marks)
    brackets = by_title["Forks and brackets onto the spine"]
    holes = [m[2] for m in brackets.more[0].marks if m[0] == "tag"]
    assert holes.count("F") == data.SCREWS["fork"].count and holes.count("B") == data.SCREWS["yaw_bracket"].count
    assert "its wall, the bar over the sheave's rim, towards the wrist" in brackets.text
    assert "yaw ropes, already" in " ".join(m[2] for m in by_title["Hand mount onto the palm"].fig.marks if m[0] == "label")
    loads = text_of(next(b for b in page_bodies(committed).values() if "<h1>Safety</h1>" in b))
    assert f"every servo stalled at once the bus carries {L.all_stalled_a():.1f} A, against the supply's limit of {L.supply_limit_a():.1f} A" in loads
    assert "215 × 115 × 30 mm" in loads and "215 x 115" not in doc
    assert "servos go limp." not in loads and "holds its position without pulses" in loads and "inline switch" in loads


def test_a_joint_wider_than_its_dowel_takes_the_whole_pin():
    """Review 2026-12-01, H1M-9: the thumb's CMC is wider than the 18 mm stock pin, so the cut list, the CMC step and the
    assembly table fit that pin whole and centred, and no dowel is cut longer than its pin."""
    stock = data.bom_number(r"3 x (\d+) mm", r"dowel pin 3 x")
    chains = (*P.FINGER_NAMES, "thumb")
    assert [(c, i) for c in chains for i in range(2) if data.joint_width(c, i) > stock] == [("thumb", 0)]
    assert all(data.dowel_len(c, i) == min(data.joint_width(c, i), stock) for c in chains for i in range(2))
    w = data.joint_width("thumb", 0)
    text = (ROOT / "docs" / "assembly.md").read_text()
    assert f"The thumb's CMC is {w:g} mm across, wider than the {stock:g} mm dowel" in text
    assert f"{(w - stock) / 2:g} mm inside each cheek's outer face" in text


def test_the_horn_screw_check_gives_the_cads_plastic():
    """Review 2026-12-01, H1M-6: assembly section 1 gives the plastic each horn-driven part puts between the horn and the
    centre screw's head, as the CAD has it."""
    text = (ROOT / "docs" / "assembly.md").read_text()
    for part, mm in data.horn_plastic().items():
        assert f"{mm:g} mm on {part}" in text, part


def test_step_parts_panel_introduces_named_part_families_before_use(steps):
    """OPUS-R9-2 + CARBON-R9-2: every manifest part family named for handling in a build step's text
    must appear in that step's printed/show panel or an earlier step's, and Stage 0 Step 6 must
    name index_intermediate (printed in Step 2) and list every tool its check table requires."""
    seen: set[str] = set()
    stage1_families = {
        r"\bknuckle block\b": {f"knuckle_{f}" for f in P.FINGER_NAMES},
        r"\bproximal (?:phalanx|tongue|cheeks)\b": {f"{f}_proximal" for f in P.FINGER_NAMES},
        r"\bintermediate (?:phalanx|tongue|cheeks)\b": {f"{f}_intermediate" for f in P.FINGER_NAMES},
        r"\bcoupler link\b": {f"{f}_coupler" for f in P.FINGER_NAMES},
        r"\bdistal (?:phalanx|tongue)\b": {f"{f}_distal" for f in P.FINGER_NAMES},
        r"\b(?:fingertip|tpu) pad\b": {f"{f}_pad" for f in P.FINGER_NAMES},
    }
    for s in steps:
        seen.update(s.printed)
        if s.stage == 1:
            low = s.text.lower()
            for pattern, family in stage1_families.items():
                if re.search(pattern, low):
                    assert family <= seen, f"OPUS-R9-2: Stage 1 Step {s.n} ({s.title}) names {pattern!r} before {sorted(family - seen)} appear in printed"
        elif s.stage >= 2:
            # Any explicit <code>part_name</code> matching a manifest STL in the step body (excluding Stage 4 pull test on spare wrist_yaw_spool)
            if s.key == "pull":
                continue
            for code_part in re.findall(r"<code>([\w]+)</code>", s.text):
                if code_part in data.PRINTED:
                    assert code_part in seen, f"OPUS-R9-2: Stage {s.stage} Step {s.n} ({s.title}) names {code_part!r} before it appears in printed"
    step6 = next(s for s in steps if s.stage == 0 and "Check the rope" in s.title)
    assert "index_intermediate" in step6.table
    assert {"magnifier", "calipers", "drills", "hex", "cutters", "eyes", "driver", "crimper", "weight"} <= set(step6.tools)
    step7 = next(s for s in steps if s.title == "Bearings into the tongues")
    assert all(f"knuckle_{f}" in step7.printed for f in P.FINGER_NAMES)
    assert any(p == "knuckle_index" for p, _, _ in (step7.show or []))


def test_print_pdf_retries_into_fresh_temp_and_never_accepts_stale_pdf(tmp_path, monkeypatch):
    """NEON-R22-1 / CARBON-R22-1: print_pdf() renders to a fresh temporary output file in pdf.parent,
    only atomically replaces pdf on rc=0 with non-empty valid PDF bytes, never returns a stale
    pre-existing PDF on rc=2 without retrying, and cleans up all staging files on failure."""
    html_file = tmp_path / "guide.html"
    html_file.write_text("<html><head><title>fresh</title></head><body>ok</body></html>")
    pdf_file = tmp_path / "guide.pdf"
    stale_bytes = b"%PDF-1.4\n/Title (stale)\n%%EOF\n"
    fresh_bytes = b"%PDF-1.4\n/Title (fresh)\n%%EOF\n"

    def _pdf_arg(cmd: list[str]) -> Path:
        return Path(next(a.split("=", 1)[1] for a in cmd if a.startswith("--print-to-pdf=")))

    # (a) rc=2 with pre-existing stale PDF retries into a fresh temp file and succeeds on attempt 2
    pdf_file.write_bytes(stale_bytes)
    calls: list[Path] = []

    def fake_retry_ok(cmd, **_kw):
        out = _pdf_arg(cmd)
        assert out.resolve() != pdf_file.resolve() and out.parent.parent.resolve() == pdf_file.parent.resolve()
        calls.append(out)
        if len(calls) == 1:
            return subprocess.CompletedProcess(cmd, 2, b"", b"transient chrome failure")
        out.write_bytes(fresh_bytes)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(G.subprocess, "run", fake_retry_ok)
    G.print_pdf(html_file, pdf_file)
    assert len(calls) == 2
    assert pdf_file.read_bytes() == fresh_bytes
    assert sorted(p.name for p in tmp_path.iterdir()) == ["guide.html", "guide.pdf"]

    # (b) Exhausted rc=2 raises CalledProcessError without overwriting stale PDF and leaves no temp file
    pdf_file.write_bytes(stale_bytes)
    calls.clear()

    def fake_all_rc2(cmd, **_kw):
        out = _pdf_arg(cmd)
        calls.append(out)
        if len(calls) == 1:
            out.write_bytes(b"%PDF-1.4\n/Title (partial_rc2)\n%%EOF\n")
        return subprocess.CompletedProcess(cmd, 2, b"", b"crashpad exit 2")

    monkeypatch.setattr(G.subprocess, "run", fake_all_rc2)
    with pytest.raises(subprocess.CalledProcessError) as exc_info:
        G.print_pdf(html_file, pdf_file)
    assert exc_info.value.returncode == 2
    assert len(calls) == 2
    assert pdf_file.read_bytes() == stale_bytes
    assert sorted(p.name for p in tmp_path.iterdir()) == ["guide.html", "guide.pdf"]

    # (c) rc=0 with empty/missing temp output retries; exhausted rc=0 empty raises RuntimeError
    pdf_file.write_bytes(stale_bytes)
    calls.clear()

    def fake_empty_then_ok(cmd, **_kw):
        out = _pdf_arg(cmd)
        calls.append(out)
        if len(calls) == 1:
            out.write_bytes(b"")
            return subprocess.CompletedProcess(cmd, 0, b"", b"")
        out.write_bytes(fresh_bytes)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(G.subprocess, "run", fake_empty_then_ok)
    G.print_pdf(html_file, pdf_file)
    assert len(calls) == 2 and pdf_file.read_bytes() == fresh_bytes
    assert sorted(p.name for p in tmp_path.iterdir()) == ["guide.html", "guide.pdf"]

    pdf_file.write_bytes(stale_bytes)
    calls.clear()

    def fake_all_empty(cmd, **_kw):
        calls.append(_pdf_arg(cmd))
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(G.subprocess, "run", fake_all_empty)
    with pytest.raises(RuntimeError, match="without producing a valid PDF"):
        G.print_pdf(html_file, pdf_file)
    assert len(calls) == 2 and pdf_file.read_bytes() == stale_bytes
    assert sorted(p.name for p in tmp_path.iterdir()) == ["guide.html", "guide.pdf"]

    # (d) NEON-R23-3 / CARBON-R23-1: reject non-%PDF- header even when ending with %%EOF
    pdf_file.write_bytes(stale_bytes)
    calls.clear()

    def fake_bad_header_then_ok(cmd, **_kw):
        out = _pdf_arg(cmd)
        calls.append(out)
        out.write_bytes(b"NOT_A_PDF_HEADER%%EOF" if len(calls) == 1 else fresh_bytes)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(G.subprocess, "run", fake_bad_header_then_ok)
    G.print_pdf(html_file, pdf_file)
    assert len(calls) == 2 and pdf_file.read_bytes() == fresh_bytes

    pdf_file.write_bytes(stale_bytes)
    calls.clear()

    def fake_all_bad_header(cmd, **_kw):
        out = _pdf_arg(cmd)
        calls.append(out)
        out.write_bytes(b"NOT_A_PDF_HEADER%%EOF")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(G.subprocess, "run", fake_all_bad_header)
    with pytest.raises(RuntimeError, match="without producing a valid PDF"):
        G.print_pdf(html_file, pdf_file)
    assert len(calls) == 2 and pdf_file.read_bytes() == stale_bytes
    assert sorted(p.name for p in tmp_path.iterdir()) == ["guide.html", "guide.pdf"]

    # (e) OPUS-R24-4 (M3): reject truncated PDF (%PDF- header present, missing %%EOF)
    pdf_file.write_bytes(stale_bytes)
    calls.clear()
    truncated_bytes = b"%PDF-1.4\n/Title (truncated)\n"

    def fake_truncated_then_ok(cmd, **_kw):
        out = _pdf_arg(cmd)
        calls.append(out)
        out.write_bytes(truncated_bytes if len(calls) == 1 else fresh_bytes)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(G.subprocess, "run", fake_truncated_then_ok)
    G.print_pdf(html_file, pdf_file)
    assert len(calls) == 2 and pdf_file.read_bytes() == fresh_bytes

    pdf_file.write_bytes(stale_bytes)
    calls.clear()

    def fake_all_truncated(cmd, **_kw):
        out = _pdf_arg(cmd)
        calls.append(out)
        out.write_bytes(truncated_bytes)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(G.subprocess, "run", fake_all_truncated)
    with pytest.raises(RuntimeError, match="without producing a valid PDF"):
        G.print_pdf(html_file, pdf_file)
    assert len(calls) == 2 and pdf_file.read_bytes() == stale_bytes
    assert sorted(p.name for p in tmp_path.iterdir()) == ["guide.html", "guide.pdf"]

    # (f) NEON-R23-3 / CARBON-R23-1: relative Path arguments resolve cleanly to file:// URI
    monkeypatch.chdir(tmp_path)
    seen_uris: list[str] = []

    def fake_relative_ok(cmd, **_kw):
        seen_uris.append(cmd[-1])
        out = _pdf_arg(cmd)
        out.write_bytes(fresh_bytes)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(G.subprocess, "run", fake_relative_ok)
    G.print_pdf(Path("guide.html"), Path("sub/rel.pdf"))
    assert seen_uris == [html_file.resolve().as_uri()]
    assert (tmp_path / "sub" / "rel.pdf").read_bytes() == fresh_bytes


def test_measure_retries_empty_dom_and_nonzero_exit(tmp_path, monkeypatch):
    """NEON-R22-1: measure() retries when Chrome returns an empty/missing <pre id="measure"> DOM
    or non-zero exit code, and raises RuntimeError (never bare AssertionError) when DOM attempts exhaust."""
    html_file = tmp_path / "guide.html"
    html_file.write_text("<html><head><title>t</title></head><body><div class=page id=p1></div></body></html>")
    good_dom = '<html><body><pre id="measure">[["p1", -2.5, [40.0]]]</pre></body></html>'

    # (a) rc=0 empty DOM on attempt 0 retries and succeeds on attempt 1
    calls = 0

    def fake_empty_then_good(cmd, **_kw):
        nonlocal calls
        calls += 1
        return subprocess.CompletedProcess(cmd, 0, "" if calls == 1 else good_dom, "")

    monkeypatch.setattr(G.subprocess, "run", fake_empty_then_good)
    assert G.measure(html_file) == [("p1", -2.5, [40.0])]
    assert calls == 2

    # (b) Exhausted rc=0 empty DOM raises RuntimeError (not AssertionError)
    calls = 0

    def fake_all_empty_dom(cmd, **_kw):
        nonlocal calls
        calls += 1
        return subprocess.CompletedProcess(cmd, 0, "<html><body></body></html>", "")

    monkeypatch.setattr(G.subprocess, "run", fake_all_empty_dom)
    with pytest.raises(RuntimeError, match="DOM dump missing"):
        G.measure(html_file)
    assert calls == 2

    # (c) Exhausted rc=0 malformed JSON in <pre id="measure"> retries and raises RuntimeError
    calls = 0

    def fake_bad_json(cmd, **_kw):
        nonlocal calls
        calls += 1
        return subprocess.CompletedProcess(cmd, 0, '<pre id="measure">{not json</pre>', "")

    monkeypatch.setattr(G.subprocess, "run", fake_bad_json)
    with pytest.raises(RuntimeError, match="DOM dump missing or invalid"):
        G.measure(html_file)
    assert calls == 2

    # (d) rc=2 retries and succeeds on rc=0; exhausted rc=2 raises CalledProcessError
    calls = 0

    def fake_rc2_then_good(cmd, **_kw):
        nonlocal calls
        calls += 1
        if calls == 1:
            return subprocess.CompletedProcess(cmd, 2, good_dom, "exit 2")
        return subprocess.CompletedProcess(cmd, 0, good_dom, "")

    monkeypatch.setattr(G.subprocess, "run", fake_rc2_then_good)
    assert G.measure(html_file) == [("p1", -2.5, [40.0])]
    assert calls == 2

    calls = 0

    def fake_all_rc2_dom(cmd, **_kw):
        nonlocal calls
        calls += 1
        return subprocess.CompletedProcess(cmd, 2, good_dom, "exit 2")

    monkeypatch.setattr(G.subprocess, "run", fake_all_rc2_dom)
    with pytest.raises(subprocess.CalledProcessError) as exc_info:
        G.measure(html_file)
    assert exc_info.value.returncode == 2 and calls == 2

    # (e) NEON-R23-3 / CARBON-R23-1: empty [] payload never vacuously passes; retries and raises RuntimeError
    calls = 0

    def fake_empty_list_then_good(cmd, **_kw):
        nonlocal calls
        calls += 1
        return subprocess.CompletedProcess(cmd, 0, '<pre id="measure">[]</pre>' if calls == 1 else good_dom, "")

    monkeypatch.setattr(G.subprocess, "run", fake_empty_list_then_good)
    assert G.measure(html_file) == [("p1", -2.5, [40.0])]
    assert calls == 2

    for bad_payload in (
        "[]",
        "null",
        "123",
        '{"p1": -1.0}',
        "[1]",
        '[["p1", -2.5]]',
        '[[1, -2.5, [40.0]]]',
        '[["p1", true, [40.0]]]',
        '[["p1", "bad", [40.0]]]',
        '[["p1", -2.5, "bad"]]',
        '[["p1", -2.5, [false]]]',
        # OPUS-R24-4 (M5): reject non-finite JSON numbers (NaN/Infinity) in overflow or step heights
        '[["p1", NaN, [40.0]]]',
        '[["p1", Infinity, [40.0]]]',
        '[["p1", -Infinity, [40.0]]]',
        '[["p1", -2.5, [NaN]]]',
        '[["p1", -2.5, [Infinity]]]',
    ):
        calls = 0

        def fake_invalid_payload(cmd, *, _payload=bad_payload, **_kw):
            nonlocal calls
            calls += 1
            return subprocess.CompletedProcess(cmd, 0, f'<pre id="measure">{_payload}</pre>', "")

        monkeypatch.setattr(G.subprocess, "run", fake_invalid_payload)
        with pytest.raises(RuntimeError, match="DOM dump missing or invalid"):
            G.measure(html_file)
        assert calls == 2, f"payload {bad_payload!r} did not retry cleanly"

    # (f) Page-count mismatch (1 measured row for 2-page HTML) and 0-page HTML both retry and fail
    two_page_html = tmp_path / "two.html"
    two_page_html.write_text(
        "<html><head><title>t</title></head><body>"
        "<div class=page id=p1></div><div class='page cover' id=p2></div></body></html>"
    )
    assert G.count_pages(two_page_html.read_text()) == 2
    calls = 0

    def fake_short_list(cmd, **_kw):
        nonlocal calls
        calls += 1
        return subprocess.CompletedProcess(cmd, 0, good_dom, "")

    monkeypatch.setattr(G.subprocess, "run", fake_short_list)
    with pytest.raises(RuntimeError, match="DOM dump missing or invalid"):
        G.measure(two_page_html)
    assert calls == 2

    zero_page_html = tmp_path / "zero.html"
    zero_page_html.write_text("<html><head><title>t</title></head><body><div class=pages></div></body></html>")
    assert G.count_pages(zero_page_html.read_text()) == 0
    calls = 0

    def fake_zero_list(cmd, **_kw):
        nonlocal calls
        calls += 1
        return subprocess.CompletedProcess(cmd, 0, '<pre id="measure">[]</pre>', "")

    monkeypatch.setattr(G.subprocess, "run", fake_zero_list)
    with pytest.raises(RuntimeError, match="DOM dump missing or invalid"):
        G.measure(zero_page_html)
    assert calls == 2

    # (g) Relative Path works cleanly in measure()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(G.subprocess, "run", lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, good_dom, ""))
    assert G.measure(Path("guide.html")) == [("p1", -2.5, [40.0])]


def test_pdf_title_and_count_pages_parsers():
    """OPUS-R24-2 & NEON-R24-I1: pdf_title() decodes ISO 32000-1 literal (balanced parens, escapes,
    octal) and hex strings cleanly, and count_pages() ignores HTML comments, <style>, and <script>."""
    # Literal strings: escaped parens, nested balanced parens, escaped backslash, line continuation
    assert G.pdf_title(rb"/Title (hand1 build guide \(draft\) 123)") == "hand1 build guide (draft) 123"
    assert G.pdf_title(rb"/Title (hand1 (v2) guide)") == "hand1 (v2) guide"
    assert G.pdf_title(rb"/Title (foo\\)") == "foo\\"
    assert G.pdf_title(b"/Title (hand1 \\\nbuild guide)") == "hand1 build guide"
    # Octal escapes: UTF-16BE BOM and Latin-1 accented characters
    assert G.pdf_title(rb"/Title (\376\377\000h\000i)") == "hi"
    assert G.pdf_title(rb"/Title (caf\351)") == "café"
    # Hex strings: Skia UTF-16BE, embedded whitespace, odd nibble right-padded with 0
    assert G.pdf_title(rb"/Title <FEFF00680069>") == "hi"
    assert G.pdf_title(rb"/Title<FE FF 0068 0069>") == "hi"
    assert G.pdf_title(rb"/Title <414>") == "A@"
    # UTF-8 BOM text string (PDF 2.0)
    assert G.pdf_title(rb"/Title (\357\273\277hand1 \342\200\224 guide)") == "hand1 — guide"
    # Missing, prefix-colliding, or malformed titles fail closed to empty string
    assert G.pdf_title(b"%PDF-1.4\n%%EOF\n") == ""
    assert G.pdf_title(rb"/TitleOther (wrong)") == ""
    assert G.pdf_title(rb"/Title (unterminated") == ""
    assert G.pdf_title(rb"/Title <ZZZZ>") == ""

    # count_pages() ignores comments, style, and script, and matches case-insensitively
    sample_html = (
        "<html><head><title>hand1 &amp; test</title>"
        "<style>/* <div class=page> */</style>"
        "<script>const x = '<div class=\"page\">';</script></head><body>"
        "<!-- <div class=page id=p0></div> -->"
        "<div class=page id=p1></div>"
        "<DIV CLASS='cover page' id=p2></DIV>"
        "<div class=pages></div>"
        "</body></html>"
    )
    assert G.count_pages(sample_html) == 2
    assert G.html_title(sample_html) == "hand1 & test"


def test_guide_main_validates_overflow_title_page_count_and_writes_pdf_atomically(tmp_path, monkeypatch, capsys):
    """OPUS-R24-3 & NEON-R24-I1: main() reuses count_pages(), enforces overflow guard (M9), exact
    PDF /Title == HTML <title> (M8), and exact PDF page count == count_pages(), and stages the PDF
    atomically so a failed check never overwrites an existing PDF or leaves temp staging files."""
    out_dir = tmp_path / "docs" / "guide"
    img_dir = out_dir / "img"
    img_dir.mkdir(parents=True)
    html_path = out_dir / "hand1-build-guide.html"
    pdf_path = out_dir / "hand1-build-guide.pdf"
    (img_dir / "obsolete.svg").write_text("<svg/>")

    raw_doc = (
        f"<!doctype html><html><head><title>{pages.TITLE} abc1234 {pages.HASH_SLOT}</title></head>"
        "<body><!-- <div class=page> -->"
        "<div class='page cover' id=p1></div><div class=page id=p2></div></body></html>"
    )
    stamped_doc = pages.stamp(raw_doc)
    want = pages.content_hash(stamped_doc)
    expected_title = G.html_title(stamped_doc)
    assert expected_title == f"{pages.TITLE} abc1234 {want}"

    class _FakeFig:
        def write(self) -> bool:
            (img_dir / "keep.svg").write_text("<svg/>")
            return True

    monkeypatch.setattr(G, "OUT", out_dir)
    monkeypatch.setattr(G, "HTML", html_path)
    monkeypatch.setattr(G, "PDF", pdf_path)
    monkeypatch.setattr(G.pages.D, "ROOT", tmp_path)
    monkeypatch.setattr(G.pages, "build", lambda: (stamped_doc, {"keep": _FakeFig()}))

    # (a) --no-pdf writes HTML and figures, prunes stale SVGs, prints count_pages(), skips PDF
    assert G.main(["--no-pdf"]) == 0
    out_text = capsys.readouterr().out
    assert "2 pages, 1 pictures (1 rendered)" in out_text
    assert html_path.read_text() == stamped_doc
    assert sorted(p.name for p in img_dir.iterdir()) == ["keep.svg"]
    assert not pdf_path.exists()

    # (b) Overflow detected (kills M9): returns 1, prints stderr, never calls print_pdf or touches PDF
    stale_pdf = b"%PDF-1.4\n/Title (old)\n/Type /Page\n/Type /Page\n%%EOF\n"
    pdf_path.write_bytes(stale_pdf)
    called_print = False

    def fail_if_print(*_a, **_kw):
        nonlocal called_print
        called_print = True

    monkeypatch.setattr(G, "measure", lambda _p: [("p1", -1.5, []), ("p2", 0.6, [])])
    monkeypatch.setattr(G, "print_pdf", fail_if_print)
    assert G.main([]) == 1
    assert not called_print
    assert "p2 by 0.6 mm" in capsys.readouterr().err
    assert pdf_path.read_bytes() == stale_pdf

    # (c) Substring-only / mismatched PDF /Title (kills M8): returns 1, leaves existing PDF untouched
    monkeypatch.setattr(G, "measure", lambda _p: [("p1", -1.5, []), ("p2", -2.0, [])])
    for bad_title in (f"garbage abc1234 {want}", f"{pages.TITLE} abc1234 0000000000000000"):
        bad_pdf = f"%PDF-1.4\n/Title ({bad_title})\n/Type /Page\n/Type /Page\n%%EOF\n".encode("latin-1")
        monkeypatch.setattr(G, "print_pdf", lambda _h, dst, _b=bad_pdf: dst.write_bytes(_b))
        assert G.main([]) == 1
        assert "does not match" in capsys.readouterr().err
        assert pdf_path.read_bytes() == stale_pdf
        assert sorted(p.name for p in out_dir.iterdir()) == ["hand1-build-guide.html", "hand1-build-guide.pdf", "img"]

    # (d) PDF page-count mismatch: returns 1, leaves existing PDF untouched, cleans up staging dir
    wrong_pages_pdf = f"%PDF-1.4\n/Title ({expected_title})\n/Type /Page\n%%EOF\n".encode("latin-1")
    monkeypatch.setattr(G, "print_pdf", lambda _h, dst: dst.write_bytes(wrong_pages_pdf))
    assert G.main([]) == 1
    assert "1 pages, expected 2" in capsys.readouterr().err
    assert pdf_path.read_bytes() == stale_pdf
    assert sorted(p.name for p in out_dir.iterdir()) == ["hand1-build-guide.html", "hand1-build-guide.pdf", "img"]

    # (e) Exact title & page count: atomically installs PDF and exits 0 with zero staging leftovers
    good_pdf = f"%PDF-1.4\n/Title ({expected_title})\n/Type /Page\n/Type /Page\n%%EOF\n".encode("latin-1")
    monkeypatch.setattr(G, "print_pdf", lambda _h, dst: dst.write_bytes(good_pdf))
    assert G.main([]) == 0
    ok_out = capsys.readouterr().out
    assert "2 pages" in ok_out and f"hash {want}" in ok_out
    assert pdf_path.read_bytes() == good_pdf
    assert sorted(p.name for p in out_dir.iterdir()) == ["hand1-build-guide.html", "hand1-build-guide.pdf", "img"]
