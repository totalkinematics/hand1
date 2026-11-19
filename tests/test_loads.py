"""Load model checks (tools/loads.py; docs/decisions.md L1, L2).

The numbers come from cad/parameters.py and the STL meshes. A safety factor below 1.0
fails here on purpose: a weak wrist is reported, never hidden (decisions L2).
"""

from __future__ import annotations

import math

import pytest

from cad import parameters as P
from tools import loads as L


def test_stall_torque_is_interpolated_from_the_datasheet():
    for volts, kgcm in P.MG90S_STALL_KGCM:
        assert L.interp(P.MG90S_STALL_KGCM, volts) == pytest.approx(kgcm)
    with pytest.raises(ValueError):
        L.interp(P.MG90S_STALL_KGCM, P.MG90S_STALL_KGCM[-1][0] + 1.0)
    assert P.MG90S_STALL_KGCM[0][0] <= P.SERVO_BUS_V <= P.MG90S_STALL_KGCM[-1][0]


def test_tension_is_servo_torque_over_spool_radius():
    tau = L.stall_nm()
    assert L.tension_n(tau) == pytest.approx(tau / (P.SERVO_SPOOL_PCD / 2 / 1000.0))


def test_continuous_fraction_comes_from_the_spec_currents():
    n = sum(1 for j in P.JOINTS if j.servo == "MG90S")
    assert L.continuous_fraction() == pytest.approx(P.SPEC_CONTINUOUS_BUS_A / (n * P.MG90S_STALL_A))
    assert 0.0 < L.continuous_fraction() <= 1.0


@pytest.mark.parametrize("chain", L.CHAINS)
def test_fingertip_force_uses_cad_moment_arms_and_lengths(chain: str):
    c = L.chain_load(chain)
    t = L.tension_n(L.stall_nm())
    lengths = P.FINGER_LENGTHS[chain]
    assert c.lever_mcp == pytest.approx(sum(lengths))
    assert lengths[1] + lengths[2] < c.lever_pip < lengths[1] + 2 * lengths[2]
    assert 0.0 < c.arm_pip <= c.arm_mcp < P.FINGER_THICKNESS[chain] / 2
    assert c.tip_stall == pytest.approx(min(t * c.arm_mcp / c.lever_mcp, t * c.arm_pip / c.lever_pip))
    assert c.tip_cont == pytest.approx(c.tip_stall * L.continuous_fraction())


def test_pinch_and_payload_follow_the_chain_forces():
    assert L.pinch_n() == pytest.approx(min(L.chain_load("index").tip_stall, L.chain_load("thumb").tip_stall))
    assert 0.0 < L.payload_g(continuous=True) < L.payload_g()


def test_hand_mass_counts_printed_parts_and_hardware():
    m = L.mass_com(L.HAND_LINKS)
    assert m.grams == pytest.approx(m.printed_g + m.hardware_g)
    assert m.printed_g > 100.0 and m.hardware_g > 5.0
    assert all(math.isfinite(c) for c in m.com)
    assert m.com[2] > P.WRIST_TO_PALM  # the centre of mass is in the hand, distal of the wrist


def test_spec_loads_section_matches_the_model():
    assert L.spec_section() == L.render(), "run: uv run python tools/loads.py --write-spec"


@pytest.mark.parametrize("case", ("stall", "continuous"))
@pytest.mark.parametrize("joint", L.WRIST_JOINTS)
def test_wrist_safety_factor_is_at_least_one(joint: str, case: str):
    w = L.wrist_load(joint)
    sf = w.sf_stall if case == "stall" else w.sf_cont
    delivered = w.deliver_stall_nm if case == "stall" else w.deliver_cont_nm
    assert sf >= 1.0, (
        f"{joint} {case}: needs {w.need_nm:.3f} N*m, delivers {delivered:.3f} N*m, "
        f"safety factor {sf:.2f}. See docs/decisions.md L2."
    )
