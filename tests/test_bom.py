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


def test_every_line_has_link_quantity_and_price():
    assert len(LINES) >= 15
    for line in LINES:
        assert line.link.startswith("https://"), line.part
        assert line.qty > 0 and line.unit_price > 0, line.part
        assert line.supplier and line.category, line.part


READ_DATES = ("2026-11-18", "2026-11-21")  # decisions D10; the supply, rope and servo pages of E6, L4, E8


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
    axle, one per wrist pivot (decisions M7, M12, M13)."""
    per_chain = 2 * sum(1 for j in FINGER_JOINTS if j.pocket_d)
    need = 5 * per_chain + 4 + 4
    assert need == 28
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


def test_pico_is_the_bare_board_for_the_rail_slot():
    assert "no headers" in one(r"Raspberry Pi Pico").part.lower()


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
