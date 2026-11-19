"""Acceptance check 7.3 (docs/spec.md): BOM links, quantities and budget.

No network access: the links were checked by hand on 2026-11-18 and the Note column
records what could not be verified. These tests check the file itself, the totals
script, and that the BOM covers what the CAD and joint map need.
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


def find(pattern: str) -> list[T.Line]:
    return [line for line in LINES if re.search(pattern, line.part, re.I)]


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


def test_servo_counts_match_the_joint_map():
    for model in ("MG90S", "MG996R"):
        need = sum(1 for j in P.JOINTS if j.servo == model)
        assert sum(line.qty for line in find(model)) == need, model


def test_bearing_packs_cover_the_cad():
    """Two MF63ZZ per bearing joint in each finger and the thumb, two per thumb gear
    axle, one per wrist pivot (decisions M7, M12, M13)."""
    per_chain = 2 * sum(1 for j in FINGER_JOINTS if j.pocket_d)
    need = 5 * per_chain + 4 + 4
    have = sum(line.qty * 20 for line in find("MF63ZZ"))
    assert need == 28
    assert have >= need


def test_power_supply_is_a_real_model():
    assert not find(r"LRS-100-6"), "Mean Well makes no LRS-100-6 (decisions E6)"
    assert find(r"LRS-100-5")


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
