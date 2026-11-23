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
        rows.append(
            {
                "part": text_of(part),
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
        assert f"<td colspan=4>{html.escape(cat, quote=False)}</td><td class=r>${sub}</td>" in committed, cat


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
    for part, qty, material, _, how in cells:
        p = data.PRINTED[part]
        assert (int(qty), material) == (p.qty, p.material), part
        assert (ROOT / "stl" / p.file).is_file(), part
        assert f'alt="pp-{part}"' in committed, f"{part} is not drawn in the print plan"
        assert text_of(how) in table.values() or "orientation not in the docs" in how, part
    assert sum(int(c[1]) for c in cells) == sum(p.qty for p in data.PRINTED.values())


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
    for key, grip in (("mount", P.WRIST_MOUNT_T), ("base", P.WRIST_BASE_T), ("thumb", P.THENAR_Y1 + P.PALM_THICKNESS / 2)):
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
        row = f"{j.code}{j.name}{mid}{j.ratio:.4f}{j.ratio * (j.hi - j.lo):.1f}°"
        assert row in plain.replace(" ", "").replace("\n", ""), j.code
    for servo, table in L.STALL_KGCM.items():  # stall torque at the bus voltage
        kgcm = L.interp(table, P.SERVO_BUS_V)
        assert (f"{kgcm:.2f} kg·cm" if servo == "MG90S" else f"{kgcm:.1f} kg·cm") in plain, servo
    for joint in L.WRIST_JOINTS:
        t = next(t for t in L.tendon_loads() if t.joint == joint)
        assert f"{t.tension_n:.1f} N" in plain, joint
    assert f"{L.all_stalled_a():.1f} A" in plain and f"{L.supply_limit_a():.1f} A" in plain
    assert f"{P.COMMAND_TIMEOUT_MS} ms" in plain


def test_tight_spots_are_measured_and_agree_with_decisions_l4(committed):
    plain = text_of(committed).replace(" ", " ")
    spots = data.tight_spots()
    row = next(ln for ln in (ROOT / "docs" / "decisions.md").read_text().splitlines() if ln.startswith("| L4 |"))
    assert f"at {spots['ring_mount']:.2f} mm at full yaw" in row and f"is {spots['liner_wall']:.2f} mm" in row
    assert (f"{spots['ring_mount']:.2f}", f"{spots['base_mount']:.2f}", f"{spots['liner_wall']:.2f}") == ("0.74", "0.52", "1.02")  # decisions M13 opened the second from 0.11; M22 leaned the liner holes, which thickened the third from 0.40
    assert "one nozzle width. Check both walls" not in plain and f"is {spots['liner_wall']:.2f} mm at its thinnest" in plain
    assert f"at {spots['ring_mount']:.2f} mm at full yaw" in plain
    assert f"at {spots['base_mount']:.2f} mm with both joints at their limits" in plain
    assert f"is {data.fmt(spots['liner_wall'], 2)} mm at its thinnest" in plain


PROBE = """
import json
from cad import parameters as P
P.SUPPLY_FUSE_A, P.SERVO_BUS_V, P.TENDON_MIN_SAFETY_FACTOR, P.MG90S_HORN_ARM_LEN = 30.0, 5.2, 4.0, 5.5
from tools import loads as L
from tools.guide import book, pages
import re, html
steps = book.steps()
doc = " ".join([s.text + " ".join(c.text for c in s.checks) for s in steps] + [pages.power_svg()])
plain = html.unescape(re.sub(r"<[^>]+>", " ", doc))
yaw = next(t for t in L.tendon_loads() if t.joint == "wrist_yaw")
print(json.dumps({"plain": plain, "pull": 4.0 * yaw.tension_n}))
"""


def test_numbers_are_read_when_the_guide_is_built():
    """Change four parameters before the guide's modules load: the sentences must follow.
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


def test_guide_source_has_no_typed_results():
    """The spot-check values never appear as literals in the generator."""
    source = "".join(p.read_text() for p in sorted((ROOT / "tools" / "guide").glob("*.py")))
    for literal in ("295", "5.50", "25 A", "0.74", "0.11", "36.4", "19.2", "98.4", "86.2", "373.25"):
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
    assert re.search(rf"<title>{pages.TITLE} \w+ {want}</title>", committed), "the HTML's own hash is wrong"
    assert title.endswith(want), f"the PDF was printed from another HTML: {title!r} against {want}"
    assert data.source_revision()[0] in title
    n_pages = len(re.findall(r"<div class='?page", committed))
    assert len(re.findall(rb"/Type\s*/Page\b", pdf)) == n_pages
    assert len(pdf) < 40e6


def test_cover_names_the_source_revision(committed):
    sha, date = data.source_revision()
    head = subprocess.run(["git", "log", "-1", "--format=%h %cs", "--", *data.SOURCES], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert head.stdout.split() == [sha, date]
    assert f"at <b>{sha}</b>, {date}" in committed


def test_no_page_runs_past_its_footer():
    if not Path(G.CHROME).exists():
        pytest.skip(f"Chrome is not at {G.CHROME}: the page layout cannot be measured")
    over = [(page, mm) for page, mm, _ in G.measure(G.HTML) if mm > 0]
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
    assert f"<code>{longest.part}</code>, {max(longest.bbox):g} mm" in need and "each forearm shell is printed in two lengths" in need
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
    assert sum(1 for m in ropes.fig.marks if m[0] == "route") == 4 == sum(1 for m in ropes.more[0].marks if m[0] == "route")
    html_text = text_of(G.HTML.read_text())
    for at in wrist_bay.sheaves():
        assert f"{at.dowel_length:g}" in html_text
    assert "2× fork sheaves" in html_text and "2× yaw sheaves" in html_text


def test_bench_test_measures_each_servo_model_and_gives_the_sign_table(steps):
    """Decisions E9. Step 3, where a servo first moves, has the builder find which way each servo model turns for
    a longer pulse, says what the firmware was generated for and what to change if a model turns the other way,
    and gives every joint's horn turn and sign. All of it is read from cad/parameters.py when the guide is built."""
    by_title = {s.title: s for s in steps}
    bench = by_title["Bench-test every servo"]
    said = " ".join(c.text for c in bench.checks)
    lo, mid, hi = data.bench_pulses()
    assert (lo, mid, hi) == (P.SERVO_PULSE_MIN_US, 1500, P.SERVO_PULSE_MAX_US) and f"The sweep's pulses are {lo}, {mid}, {hi} and {mid} µs" in said
    assert "once for an MG90S and once for an MG996R, before any spool is fitted" in said and "With the shaft pointing at you" in said
    assert "No maker's or seller's page read says which (decisions E9)" in said and "Measure both models first" in said
    assert f"is generated for a horn that turns {data.reference_turn()}" in said and data.reference_turn() == "counter-clockwise on both models"
    assert "<code>SERVO_PULSE_TURN</code> in <code>cad/parameters.py</code>" in said and "<code>uv run python firmware/gen_config.py</code> and reflash" in said
    assert 'up = 90 * P.JOINT_BY_NAME["forearm_roll"].sign' in bench.code and "no sign for a joint" not in said
    cells = [re.findall(r"<td[^>]*>(.*?)</td>", tr) for tr in re.findall(r"<tr>(.*?)</tr>", bench.table)]
    rows = [c for c in cells if c]
    assert rows == data.sign_rows() == [[j.code, j.servo, {1: "counter-clockwise", -1: "clockwise"}[j.turn], f"{j.sign:+d}"] for j in P.JOINTS]
    cw, ccw = data.horn_turns()
    assert f"clockwise at {len(cw)} joints and counter-clockwise at {len(ccw)}" in bench.table and len(cw) + len(ccw) == len(P.JOINTS)


def test_range_check_starts_with_a_check_that_each_joint_moves_the_commanded_way(steps):
    """Step 68 moves each joint up from mid-range first and says, per joint, what a rising angle looks like, with
    its horn turn and sign, and what a joint that runs backwards means."""
    from tools import turns as T

    by_title = {s.title: s for s in steps}
    rng = by_title["Check the range and the scale"]
    rise = data.doc_num("calibration.md", r"Command each joint (\d+)° above its mid-range")
    assert f"Command each fitted joint {rise}° above mid-range, then to its low and high limit" in rng.text
    assert f"for a in (MID[j.name] + {rise}, j.lo, j.hi):" in rng.code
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
    assert "an <b>extensor</b> the tendon in a flex pair's dorsal channel" in liners and "<b>a</b> the J13 rope in the drum's groove nearer the wrist" in liners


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
    assert data.reference_turn() == "clockwise on both models" and data.bench_pulses() == (P.SERVO_PULSE_MIN_US, 1500, P.SERVO_PULSE_MAX_US)
    monkeypatch.setattr(P, "SERVO_PULSE_MIN_US", 600)  # the pulses in the step's text are the simulator's, not typed
    assert data.bench_pulses() == (600, 1550, P.SERVO_PULSE_MAX_US)
    bench = next(s for s in book._stage0() if s.title == "Bench-test every servo")
    assert f"The sweep's pulses are 600, 1550, {P.SERVO_PULSE_MAX_US} and 1550 µs" in " ".join(c.text for c in bench.checks)
