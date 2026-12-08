"""Acceptance check 7.3 (docs/spec.md): BOM links, quantities, fits and budget.

No network access: the prices were read on 2026-11-18 (decisions D10) or 2026-11-21 (E6)
and the Note column marks every estimate. These tests check the file itself, the totals script, that
the BOM covers what the CAD and joint map need, and that the bought parts fit the CAD.
"""

from __future__ import annotations

import re
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from bom import total as T
from cad import parameters as P
from cad.fingers import FINGER_JOINTS

ROOT = Path(__file__).resolve().parents[1]
LINES = T.load()
CEILING = Decimal("600.00")  # spec 7.3 as amended by decisions D9
PCS = re.compile(r"\((\d+) pcs\)")


def find(pattern: str) -> list[T.Line]:
    return [line for line in LINES if re.search(pattern, line.part, re.I)]


def one(pattern: str) -> T.Line:
    lines = find(pattern)
    assert len(lines) == 1, f"expected one BOM line matching {pattern!r}, got {len(lines)}"
    return lines[0]


def pieces(line: T.Line) -> int:
    """Items bought on a line: quantity times the '(N pcs)' pack size in the part name."""
    m = PCS.search(line.part)
    return line.qty * (int(m.group(1)) if m else 1)


def number(pattern: str, text: str) -> float:
    m = re.search(pattern, text)
    assert m, f"{pattern!r} not found in {text!r}"
    return float(m.group(1))


def run_total(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "bom" / "total.py"), *args], cwd=ROOT, capture_output=True, text=True, timeout=60
    )


def test_bom_csv_is_valid_rfc4180_with_exact_column_count():
    """NEON-R4-4: every row of bom/bom.csv must have exact header column count (no unquoted
    commas overflowing into csv.DictReader's None key and silently truncating notes)."""
    import csv

    path = ROOT / "bom" / "bom.csv"
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows, "bom/bom.csv is empty"
    header = rows[0]
    assert header == list(T.COLUMNS), f"unexpected BOM header: {header}"
    bad = [(idx, len(r)) for idx, r in enumerate(rows[1:], start=2) if len(r) != len(header)]
    assert not bad, f"NEON-R4-4: malformed CSV column counts in bom/bom.csv (line, cols): {bad}"
    with open(path, newline="", encoding="utf-8") as fh:
        for idx, d in enumerate(csv.DictReader(fh), start=2):
            assert None not in d, f"NEON-R4-4: bom/bom.csv line {idx} overflows columns: {d[None]!r}"
            assert all(v is not None for v in d.values()), f"NEON-R4-4: bom/bom.csv line {idx} missing columns"


def test_every_line_has_link_quantity_and_price():
    assert len(LINES) >= 15
    for line in LINES:
        assert line.link.startswith("https://"), line.part
        assert line.qty > 0 and line.unit_price > 0, line.part
        assert line.supplier and line.category, line.part


READ_DATES = ("2026-11-18", "2026-11-21", "2026-12-01")  # decisions D10; the supply, rope and servo pages of E6, L4, E8


def test_every_price_is_dated_or_marked_as_an_estimate():
    for line in LINES:
        assert any(d in line.note for d in READ_DATES) or "estimate" in line.note.lower(), line.part


def test_total_is_within_the_ceiling():
    assert T.BUDGET == CEILING
    assert T.total(LINES) <= CEILING


def test_script_prints_total_and_exits_zero():
    r = run_total()
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"TOTAL ${T.total(LINES)} USD" in r.stdout
    assert "within budget" in r.stdout


def test_script_fails_when_over_budget():
    r = run_total("--budget", "100.00")
    assert r.returncode == 1
    assert "OVER BUDGET" in r.stdout


@pytest.mark.parametrize(
    "row, message",
    [
        ("Servo,1,Actuators,Shop,http://example.com,1.00,", "https"),
        ("Servo,0,Actuators,Shop,https://example.com,1.00,", "quantity"),
        ("Servo,1,Actuators,Shop,https://example.com,abc,", "unit price"),
    ],
)
def test_loader_rejects_bad_rows(tmp_path: Path, row: str, message: str):
    path = tmp_path / "bom.csv"
    path.write_text(",".join(T.COLUMNS) + "\n" + row + "\n")
    with pytest.raises(ValueError, match=message):
        T.load(path)


def test_servo_counts_cover_the_joint_map():
    """Every servo the joint map needs, plus three MG90S spares for duds found by the
    arrival test (decisions D10). The wrist joints need two MG996R of their own (L2)."""
    assert sum(1 for j in P.JOINTS if j.servo == "MG996R") == 3
    for model, spares in (("MG90S", 3), ("MG996R", 0)):
        need = sum(1 for j in P.JOINTS if j.servo == model)
        assert sum(pieces(line) for line in find(model)) >= need + spares, model


def test_bearing_packs_cover_the_cad():
    """Two MF63ZZ per bearing joint in each finger and the thumb, two per thumb gear
    axle, one per wrist pivot, plus the wrist bay sheaves' bearings (decisions M7, M12, M13, M22)."""
    from cad import wrist_bay

    per_chain = 2 * sum(1 for j in FINGER_JOINTS if j.pocket_d)
    need = 5 * per_chain + 4 + 4 + sum(at.bearings for at in wrist_bay.sheaves())
    assert need == 34
    assert sum(pieces(line) for line in find("MF63ZZ")) >= need


def test_power_supply_is_the_model_the_load_model_rates():
    """Decisions E6: one supply, the model whose ratings cad/parameters.py carries, with its
    fuse. Mean Well makes no LRS-100-6 and no LRS-150-5, and the LRS-100-5 is too small."""
    supply = one(r"\bLRS-")
    assert P.PSU_MODEL in supply.part and P.PSU_MODEL == "LRS-200-5"
    assert f"{P.SERVO_BUS_V} V" in supply.part
    for wrong in (r"LRS-100-6", r"LRS-150-5", r"LRS-100-5 enclosed"):
        assert not find(wrong), wrong
    assert number(r"with ([\d.]+) A fuse", one(r"fuse holder").part) == P.SUPPLY_FUSE_A


def test_tendon_wire_is_bare_7x7_at_each_cad_diameter():
    """One rope for the fingers and thumb, one for the wrist (decisions L4)."""
    lines = find(r"wire rope")
    assert sorted(number(r"rope ([\d.]+) mm", line.part) for line in lines) == pytest.approx(
        sorted((P.TENDON_WIRE_DIAMETER, P.WRIST_TENDON_WIRE_DIAMETER))
    )
    for line in lines:
        assert "7x7" in line.part
        assert "coated" not in line.part.lower() and "nylon" not in line.part.lower()


def test_crimp_tubes_fit_their_rope_and_their_seat():
    assert len(find(r"crimp")) == 2
    finger, wrist = one(r"#1 crimp"), one(r"#2 crimp")
    assert number(r"([\d.]+) mm hole", finger.part) > P.TENDON_WIRE_DIAMETER
    assert number(r"([\d.]+) mm OD", finger.part) < P.FERRULE_POCKET_D
    width, thickness = P.WRIST_FERRULE_SEAT  # a slot for the tube squeezed flat (decisions L4)
    assert number(r"([\d.]+) mm hole", wrist.part) > P.WRIST_TENDON_WIRE_DIAMETER
    assert number(r"([\d.]+) mm OD", wrist.part) < thickness < width
    assert width > P.WRIST_TENDON_BORE + 1.0  # the flat crimp cannot follow the rope into its bore
    assert pieces(wrist) >= 2 * 2 * len(P.WRIST_SERVO_JOINTS)  # two tendons a joint, two ends each


def test_bom_buys_enough_liner_for_every_route():
    """The 30 finger and thumb liners, cut to cad/routes.py's lengths, come out of the 1 x 2 mm tube the BOM buys."""
    from cad import routes

    line = one(r"PTFE tube 1 mm ID")
    bought_mm = line.qty * number(r"OD ([\d.]+) m$", line.part) * 1000.0
    need_mm = sum(routes.liner_cut(r) for r in routes.routes())
    assert need_mm <= bought_mm, f"the liners need {need_mm / 1000:.2f} m and the BOM buys {bought_mm / 1000:.1f} m"
    assert f"cut to {need_mm / 1000:.1f} m in all" in line.note and f"{bought_mm / 1000:.0f} m:" in line.note


def test_ptfe_liners_are_the_two_cad_sizes():
    sizes = {(number(r"([\d.]+) mm ID", ln.part), number(r"x ([\d.]+) mm OD", ln.part)) for ln in find(r"PTFE tube")}
    assert sizes == {(P.PTFE_TUBE_ID, P.PTFE_TUBE_OD), (P.WRIST_PTFE_TUBE_ID, P.WRIST_PTFE_TUBE_OD)}
    assert P.PTFE_TUBE_ID >= 2 * P.TENDON_WIRE_DIAMETER  # the rope runs free in its liner
    assert P.WRIST_PTFE_TUBE_ID >= 2 * P.WRIST_TENDON_WIRE_DIAMETER


@pytest.mark.parametrize(
    "size, hole_d, hole_depth",
    [("M3", P.M3_INSERT_D, P.M3_INSERT_DEPTH), ("M2", P.M2_INSERT_D, P.M2_INSERT_DEPTH)],
)
def test_heat_set_inserts_match_the_cad_holes(size: str, hole_d: float, hole_depth: float):
    """A heat-set insert needs a little interference: 0.1 to 0.6 mm over the hole."""
    line = one(rf"heat-set insert {size} ")
    od = number(r"([\d.]+) mm OD", line.part)
    assert 0.1 < od - hole_d <= 0.6, f"{size} insert OD {od} mm for a {hole_d} mm hole"
    assert number(r"x ([\d.]+) mm", line.part) <= hole_depth


def test_spec_and_decisions_agree_with_the_bom():
    """The spec, README and decisions D9 all quote the total bom/total.py computes and
    the ceiling it enforces."""
    total = f"${T.total(LINES)} USD"
    spec = (ROOT / "docs" / "spec.md").read_text()
    assert f"sum(Total) <= {T.BUDGET} USD" in spec, "spec 7.3 ceiling"
    assert f"**{total} total BOM**" in spec, "spec section 3 cost row"
    assert f"Confirmed total: {total}." in spec, "spec 7.3 confirmed total"
    assert f"real-price total is **{total}**" in spec, "spec 4.1 parts budget"
    assert f"**{total}**" in (ROOT / "README.md").read_text(), "README BOM section"
    decisions = (ROOT / "docs" / "decisions.md").read_text()
    d9 = next(line for line in decisions.splitlines() if line.startswith("| D9 |"))
    assert total in d9, "update decisions D9 with the BOM total"
    assert f"${T.BUDGET}" in d9


# --- Screws, and what the build guide found the BOM lacked (decisions M18, D9) ----------------
def test_every_screw_length_is_computed_from_what_it_joins():
    """Into an insert: the longest stock length that stops SCREW_BOTTOM_CLEAR short of the
    bottom of the hole, with the thread engaged. Through a nut: the shortest that fills it."""
    from cad import fasteners as Fz

    assert [s.key for s in Fz.screws()] == ["cover", "mount", "thumb", "wrist_servo", "fork", "yaw_bracket", "ear", "base", "roll_servo", "hub", "bench"]
    for s in Fz.screws():
        longer = [n for n in Fz.ISO_LENGTHS if n > s.length]
        shorter = [n for n in Fz.ISO_LENGTHS if n < s.length]
        if s.into == "insert":
            depth, insert = Fz.INSERT[s.thread]
            assert s.length <= s.grip + depth - P.SCREW_BOTTOM_CLEAR, f"{s.key}: {s.name} bottoms in its insert's hole"
            assert not longer or longer[0] > s.grip + depth - P.SCREW_BOTTOM_CLEAR, f"{s.key}: a longer screw would fit"
            assert s.engagement == pytest.approx(min(s.length - s.grip, insert)) and s.engagement >= P.SCREW_MIN_ENGAGE_D * s.thread
        else:
            assert s.length >= s.grip + Fz.NUT_T[s.thread] - 0.05, f"{s.key}: {s.name} does not fill its nut"
            assert not shorter or shorter[-1] < s.grip + Fz.NUT_T[s.thread] - 0.05, f"{s.key}: a shorter screw would do"
    assert Fz.SCREWS["roll_servo"].count == 4 and Fz.SCREWS["hub"].count == 4 and Fz.SCREWS["cover"].name == "M2 x 5"
    assert number(r"x ([\d.]+) mm", one(r"heat-set insert M3 ").part) == P.M3_INSERT_LEN
    assert number(r"x ([\d.]+) mm", one(r"heat-set insert M2 ").part) == P.M2_INSERT_LEN


def test_screw_lengths_are_in_the_bom_and_the_assembly_guide():
    from cad import fasteners as Fz

    kit, m4 = one(r"screw kit"), one(r"^M4 x")
    text = (ROOT / "docs" / "assembly.md").read_text()
    for name, count in Fz.lengths_needed().items():
        if name.startswith("M4"):
            assert name in m4.part and pieces(m4) >= count
        else:
            assert f"{name} ({count})" in kit.note, f"the screw kit's note does not list {name}"
    for s in Fz.screws():
        where = s.where[0].upper() + s.where[1:]
        assert f"| {s.name.replace(' x ', ' × ')} | {s.count} | {where} |" in text, f"assembly section 3 does not list {s.key}"
    nuts = sum(s.count for s in Fz.screws() if s.into == "nut" and s.thread == 3.0)
    assert f"the {nuts} M3 nuts" in kit.note


def test_ribbon_note_peels_the_bands_the_clock_spring_uses():
    """Review 2026-12-02, M19 (and CH-7 of the 2026-12-01 check): since decisions E10 the clock spring is one 50 cm length peeled into
    RIBBON_LAYERS bands of RIBBON_LAYER_CONDUCTORS, but the BOM still said to cut two lengths and peel each to 34."""
    note = one(r"Ribbon cable 40-conductor").note
    wiring = (ROOT / "docs" / "wiring.md").read_text()
    cut = re.search(r"Cut a (\d+) cm length off", wiring).group(1)
    assert "34 conductors" not in note and "two 50 cm lengths" not in note
    assert f"one {cut} cm length" in note and f"{P.RIBBON_LAYERS} bands of {P.RIBBON_LAYER_CONDUCTORS} conductors" in note


def test_bom_buys_what_the_build_uses():
    """What the build guide's steps use and the BOM did not buy, each with a dated price or
    marked as an estimate, and the counts and masses its notes quote."""
    import csv

    from tools.guide import data

    for pattern in (r"^M4 x 20", r"1\.0 kOhm", r"USB cable", r"Cyanoacrylate", r"Solder wire", r"AC power cord"):
        line = one(pattern)
        assert "2026-11-21" in line.note or "Estimate" in line.note, line.part
    # the electrical build of decisions E10 and E11 (review 2026-12-01, H1E-10)
    for pattern in (r"10 kOhm", r"Hook-up wire", r"jumper wires", r"male header", r"Stripboard", r"fuses 25 A", r"XT60 power switch", r"lever connectors",
                    r"fork terminals", r"Heat shrink", r"foam mounting tape", r"Plywood"):
        line = one(pattern)
        assert "2026-12-01" in line.note or "Estimate" in line.note, line.part
    hw = data.hardware_totals()
    assert (hw["dowel3"], hw["dowel2"], hw["insert_m3"], hw["bearing"], hw["nut_m3"]) == (28, 10, 22, 34, 18)  # the wrist's four sheaves added 4, 0, 4, 6 and 2 (decisions M22)
    assert one(r"dowel pin 3 x").note.startswith(f"{hw['dowel3']} needed") and one(r"dowel pin 2 x").note.startswith(f"{hw['dowel2']} needed")
    assert one(r"heat-set insert M3 ").note.startswith(f"{hw['insert_m3']} needed")
    with open(ROOT / "stl" / "manifest.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    petg = [r for r in rows if r["material"] == "PETG"]
    grams = sum(float(r["volume_mm3"]) * int(r["qty"]) for r in petg) * P.PETG_DENSITY / 1000.0
    note = one(r"PETG filament").note
    assert f"The {sum(int(r['qty']) for r in petg)} PETG prints of {len(petg)} files: {grams:.0f} g solid" in note
    spring = one(r"extension spring")
    assert P.SPRING_PART in spring.part and f"{P.SPRING_OD} mm OD x {P.SPRING_FREE_LENGTH} mm" in spring.part and spring.qty >= len(P.FINGER_NAMES)
    for figure in (f"rate {P.SPRING_RATE} N/mm", f"{P.SPRING_MAX_DEFLECTION} mm of stretch", f"{P.SPRING_MAX_LOAD_N} N"):
        assert figure in spring.note
    tpu = one(r"TPU")
    assert P.PAD_MATERIAL.split()[1] in tpu.part and "direct-drive extruder" in tpu.note and "1.6 mm" in tpu.note


def test_wrist_rope_bom_matches_guide_cuts_and_assembly_spare():
    """NEON-R2-6: bom/bom.csv 0.8 mm wrist rope total and spare length must match
    sum(tools.guide.book.wrist_rope_cut(...)) and docs/assembly.md."""
    from cad import wrist_bay as WB
    from tools.guide import book

    spare_mm = int(book._rope_spare())
    wrist_total_m = sum(book.wrist_rope_cut(name) for name in WB.ROPES) / 1000.0
    note = one(r"wire rope 0\.8 mm").note
    assert f"about {wrist_total_m:.2f} m needed with {spare_mm} mm spare each" in note, (
        f"BOM 0.8 mm rope note drifts from guide cuts ({wrist_total_m:.2f} m, {spare_mm} mm spare): {note}"
    )


def test_fork_terminals_cover_all_psu_screw_wire_gauges():
    """NEON-R12-2 / OPUS-R12-1 / OPUS-R12-5: the BOM's insulated fork terminals and the guide's
    crimper row must cover every wire gauge clamped under the PSU's screw terminals (12 AWG fuse-holder
    +V lead, 16 AWG DC -V lead, and 18 AWG AC mains pigtails), and the heat-shrink note must reflect
    actual heat-shrink joints (no stale 'switch joints')."""
    from tools.guide import book

    fuse_awg = int(number(r"(\d+)\s*AWG", one(r"fuse holder").part))
    dc_awg = int(number(r"(\d+)\s*AWG", one(r"silicone wire").part))
    mains_awg = int(number(r"(\d+)\s*AWG", one(r"AC power cord").part))
    assert (fuse_awg, dc_awg, mains_awg) == (12, 16, 18)

    forks = one(r"fork terminals")
    m = re.search(r"(\d+)-(\d+)\s*AWG", forks.part)
    assert m, f"fork terminal BOM line missing AWG range: {forks.part!r}"
    awg_lo, awg_hi = sorted((int(m.group(1)), int(m.group(2))))
    for label, awg in (("fuse holder +V", fuse_awg), ("DC -V", dc_awg), ("AC mains", mains_awg)):
        assert awg_lo <= awg <= awg_hi, f"{label} ({awg} AWG) outside BOM fork range {awg_lo}-{awg_hi} AWG"

    wiring_s3 = (ROOT / "docs" / "wiring.md").read_text()
    wiring_s3 = wiring_s3[wiring_s3.index("## 3. Power wiring") : wiring_s3.index("### 3.1 ")]
    for awg in (fuse_awg, dc_awg, mains_awg):
        assert f"{awg} AWG" in wiring_s3, f"docs/wiring.md §3 missing {awg} AWG"

    crimper_row = " ".join(book.TOOLS["crimper"])
    assert "22–10 AWG" in crimper_row and "18" in crimper_row and "16" in crimper_row and "12 AWG" in crimper_row, crimper_row

    shrink = one(r"Heat shrink")
    assert "switch joints" not in shrink.note.lower(), f"OPUS-R12-5: stale 'switch joints' in BOM heat-shrink note: {shrink.note}"
    for needle in ("ribbon-to-jumper", "fuse-lead splice", "XT60"):
        assert needle.lower() in shrink.note.lower(), f"BOM heat-shrink note missing {needle!r}: {shrink.note}"
