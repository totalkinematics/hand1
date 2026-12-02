"""Load model checks (tools/loads.py; docs/decisions.md L1, L2).

The numbers come from cad/parameters.py and the STL meshes. A safety factor below 1.0
fails here on purpose: a weak wrist is reported, never hidden (decisions L2). The wrist
servos, their spools, their end margin and the supply against every servo stalled at
once (decisions E6) are checked here too.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from cad import parameters as P
from cad import wrist as W
from cad.palm import abd_anchor_x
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
    n = sum(1 for j in P.JOINTS if j.name != "forearm_roll")  # the 17 forearm servos share the grasp current
    assert n == 17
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


# --- Wrist drive (decisions L2) ------------------------------------------------------
@pytest.mark.parametrize("joint", L.WRIST_JOINTS)
def test_wrist_torque_comes_from_its_mg996r_on_its_own_spool(joint: str):
    w = L.wrist_load(joint)
    assert P.JOINT_BY_NAME[joint].servo == "MG996R"
    spool = P.WRIST_SPOOL_PCD[joint] / 2
    assert w.spool_mm == pytest.approx(spool)
    assert w.tension_stall_n == pytest.approx(L.stall_nm(P.MG996R_STALL_KGCM) / (spool / 1000.0))
    # Each idler sheave the rope turns on loses the larger of the two friction figures read (decisions M22). The
    # palmar pitch rope crosses the spine on two; each yaw rope turns on one.
    assert w.sheaves == L.wrist_sheaves(joint) == {"wrist_pitch": 2, "wrist_yaw": 1}[joint]
    keep = (1.0 - max(P.SHEAVE_FRICTION)) ** w.sheaves
    assert max(P.SHEAVE_FRICTION) == 0.05 and keep < 1.0
    assert w.deliver_stall_nm == pytest.approx(w.tension_stall_n * w.arm_min_mm / 1000.0 * keep)
    assert w.deliver_cont_nm == pytest.approx(w.deliver_stall_nm * L.continuous_fraction())
    assert 0.0 < w.arm_min_mm <= w.arm_mm
    bare = L.wrist_load(joint, sheaves=0)
    assert bare.sf_stall == pytest.approx(w.sf_stall / keep) and bare.sf_cont > w.sf_cont >= 1.0
    assert (round(float(w.sf_stall), 2), round(float(w.sf_cont), 2)) == {"wrist_pitch": (2.42, 1.21), "wrist_yaw": (4.23, 2.12)}[joint]


def test_pitch_tendon_arm_is_the_sector_radius():
    """The pitch tendon wraps an arc about the pitch axis, so one arm holds at every angle."""
    arm, arm_min = L.wrist_tendon_mm("wrist_pitch")
    assert arm == arm_min == pytest.approx(math.hypot(*W.pitch_anchor_xy()[0][1:]))
    assert arm == pytest.approx(math.sqrt(P.WRIST_TENDON_R**2 - P.WRIST_PITCH_ANCHOR_X**2))


def test_yaw_tendon_arm_and_travel_follow_the_eyelet_and_anchor():
    j = P.JOINT_BY_NAME["wrist_yaw"]
    length0, arm0 = W.yaw_tendon(0.0)
    assert length0 == pytest.approx(math.hypot(P.WRIST_YAW_ANCHOR_X - P.WRIST_YAW_EYELET_X, W.MOUNT_Z0))
    assert arm0 == pytest.approx(P.WRIST_YAW_EYELET_X * W.MOUNT_Z0 / length0)
    arm, arm_min = L.wrist_tendon_mm("wrist_yaw")
    assert arm == pytest.approx((W.yaw_tendon(j.lo)[0] - W.yaw_tendon(j.hi)[0]) / math.radians(j.hi - j.lo))
    assert arm_min == pytest.approx(min(W.yaw_tendon(a)[1] for a in np.linspace(j.lo, j.hi, 201)))
    assert arm_min < arm0  # the arm is largest at the centre, so the check uses the ends


def test_yaw_tendon_pair_never_tightens():
    """Both yaw tendons share one spool: what one pays out the other takes up. Over the
    range their free lengths must add up to no more than at the centre, or the pair
    binds. Up to 0.5 mm of slack at the ends is accepted."""
    j = P.JOINT_BY_NAME["wrist_yaw"]
    centre = 2 * W.yaw_tendon(0.0)[0]
    for a in np.linspace(j.lo, j.hi, 51):
        total = W.yaw_tendon(float(a))[0] + W.yaw_tendon(-float(a))[0]
        assert centre - 0.5 <= total <= centre + 1e-9, f"yaw {a:.1f}: pair length {total:.3f} vs {centre:.3f} mm"


@pytest.mark.parametrize("joint", L.WRIST_JOINTS)
def test_wrist_servo_keeps_its_end_margin(joint: str):
    """Decisions L2: the joint's full range leaves WRIST_SERVO_END_MARGIN_DEG of servo
    travel unused at each end, in the model and in the ratio the firmware is given."""
    j, w = P.JOINT_BY_NAME[joint], L.wrist_load(joint)
    assert P.WRIST_SERVO_END_MARGIN_DEG >= 10.0
    assert w.margin_deg >= P.WRIST_SERVO_END_MARGIN_DEG, f"{joint}: {w.margin_deg:.2f} deg"
    assert (P.SERVO_RANGE_DEG - j.ratio * (j.hi - j.lo)) / 2 >= P.WRIST_SERVO_END_MARGIN_DEG
    assert j.ratio == pytest.approx(L.joint_ratio(joint), abs=5e-4)


def test_supply_covers_every_servo_stalled_at_once():
    """Decisions E6: the supply's limit at the bus voltage (its watts, not its amps, above 5 V)
    exceeds every servo stalled at once by at least 10 %. The spec's peak figure is lower
    than that worst case, so covering the peak alone is not enough."""
    stalled = sum({"MG90S": P.MG90S_STALL_A, "MG996R": P.MG996R_STALL_A}[j.servo] for j in P.JOINTS)
    assert stalled == pytest.approx(15 * 1.0 + 3 * 2.3)  # the MG996R sheet's 2.5 A at 6 V, scaled to 5.5 V (review 2026-12-01, H1E-08)
    assert L.all_stalled_a() == pytest.approx(stalled)
    assert L.supply_limit_a() == pytest.approx(min(P.PSU_RATED_A, P.PSU_RATED_W / P.SERVO_BUS_V))
    assert P.SUPPLY_MARGIN_MIN >= 0.10
    assert L.supply_limit_a() >= (1.0 + P.SUPPLY_MARGIN_MIN) * stalled, (
        f"supply {L.supply_limit_a():.1f} A, every servo stalled {stalled:.1f} A: see docs/decisions.md E6"
    )
    assert L.supply_margin() == pytest.approx(L.supply_limit_a() / stalled - 1.0)
    assert L.peak_stall_a() == pytest.approx(P.SPEC_PEAK_STALL_A + 2 * (P.MG996R_STALL_A - P.MG90S_STALL_A))
    assert L.continuous_bus_a() < L.peak_stall_a() < stalled
    assert P.PSU_ADJUST_V[0] <= P.SERVO_BUS_V <= P.PSU_ADJUST_V[1]  # the trimmer reaches the bus voltage
    report = L.render()  # the generator of spec section 4.5 states the same worst case
    assert f"Every servo stalled at once draws {stalled:.1f} A" in report
    assert f"The {P.PSU_MODEL} delivers {P.PSU_RATED_W / P.SERVO_BUS_V:.1f} A" in report


def test_supply_fuse_sits_between_the_load_and_the_supply():
    """Decisions E6: the fuse holds with every servo stalled, and blows below both the
    supply's limit and the lowest current at which the supply's own overload trip may act."""
    assert (1.0 + P.SUPPLY_MARGIN_MIN) * L.all_stalled_a() <= P.SUPPLY_FUSE_A <= L.supply_limit_a()
    assert P.SUPPLY_FUSE_A < P.PSU_OVERLOAD[0] * P.PSU_RATED_W / P.SERVO_BUS_V


# --- Tendon rope (decisions L4) ----------------------------------------------------------
TENDON_JOINTS = [j for j in P.JOINTS if j.name != "forearm_roll"]


def test_rope_rating_is_the_makers_row_not_thicker_than_the_rope():
    lb = 4.4482216152605
    assert (0.018, 35.0) in P.ROPE_7X7_BREAK_LB and (0.031, 130.0) in P.ROPE_7X7_BREAK_LB  # Loos's rows
    assert L.rope_break_n(0.5) == pytest.approx(35.0 * lb)  # 0.018 in is 0.457 mm
    assert L.rope_break_n(0.8) == pytest.approx(130.0 * lb)  # 0.031 in is 0.787 mm
    assert L.rope_break_n(0.6) == L.rope_break_n(0.5)  # 0.024 in is 0.610 mm, thicker than a 0.6 mm rope
    with pytest.raises(ValueError):
        L.rope_break_n(0.4)


def test_every_tendon_joint_is_in_the_rope_check():
    loads = L.tendon_loads()
    assert [t.joint for t in loads] == [j.name for j in TENDON_JOINTS] and len(loads) == 17
    by = {t.joint: t for t in loads}
    for joint in L.WRIST_JOINTS:
        assert by[joint].tension_n == pytest.approx(L.wrist_load(joint).tension_stall_n)
        assert by[joint].rope_mm == P.WRIST_TENDON_WIRE_DIAMETER
    report = L.render()  # the generator of spec section 4.5 shows each wrist tendon and the worst finger tendon
    for t in [min((t for t in loads if t.joint not in L.WRIST_JOINTS), key=lambda t: t.sf), *(by[j] for j in L.WRIST_JOINTS)]:
        assert f"| {t.servo} | {t.rope_mm} | {t.break_n:.0f} | {t.tension_n:.1f} | {t.sf:.2f} |" in report
    assert "Tendon check fails" not in report


@pytest.mark.parametrize("joint", TENDON_JOINTS, ids=lambda j: f"{j.code}_{j.name}")
def test_tendon_rope_holds_three_times_its_stall_tension(joint):
    """Decisions L4: rated breaking strength over the tension at servo stall is at least 3,
    for every tendon, on the rope and spool that joint really has."""
    t = next(x for x in L.tendon_loads() if x.joint == joint.name)
    stall_nm = L.interp(L.STALL_KGCM[joint.servo], P.SERVO_BUS_V) * L.G / 100.0
    spool_mm = P.WRIST_SPOOL_PCD.get(joint.name, P.SERVO_SPOOL_PCD) / 2
    rope = P.WRIST_TENDON_WIRE_DIAMETER if joint.name in P.WRIST_SERVO_JOINTS else P.TENDON_WIRE_DIAMETER
    assert t.tension_n == pytest.approx(stall_nm / (spool_mm / 1000.0))
    assert t.rope_mm == rope and t.break_n == pytest.approx(L.rope_break_n(rope))
    assert t.sf == pytest.approx(t.break_n / t.tension_n)
    assert P.TENDON_MIN_SAFETY_FACTOR >= 3.0
    assert t.sf >= P.TENDON_MIN_SAFETY_FACTOR, (
        f"{joint.name}: {t.tension_n:.0f} N at stall on {rope} mm rope rated {t.break_n:.0f} N, "
        f"safety factor {t.sf:.2f}. See docs/decisions.md L4."
    )


# --- Joint scale (decisions L3) --------------------------------------------------------
@pytest.mark.parametrize("joint", P.JOINTS, ids=lambda j: f"{j.code}_{j.name}")
def test_joint_ratio_is_the_models_arm_over_spool(joint):
    """Every Joint.ratio the firmware is given equals the load model's tendon moment arm
    over the spool radius, to the four decimals typed in cad/parameters.py."""
    assert joint.ratio == pytest.approx(L.joint_ratio(joint.name), abs=5e-5)


def test_joint_ratio_model_reads_the_cad_arms():
    spool = P.SERVO_SPOOL_PCD / 2
    for f in P.FINGER_NAMES:
        c = L.chain_load(f)
        assert L.joint_ratio(f"{f}_mcp_abd") == pytest.approx(abd_anchor_x(f) / spool)
        assert L.joint_ratio(f"{f}_mcp_flex") == pytest.approx(c.arm_mcp / spool)
        assert L.joint_ratio(f"{f}_pip_flex") == pytest.approx(c.arm_pip / spool)
    thumb = L.chain_load("thumb")
    assert L.joint_ratio("thumb_cmc_abd") == pytest.approx(thumb.arm_mcp / spool)
    assert L.joint_ratio("thumb_mcp_flex") == pytest.approx(thumb.arm_pip / spool)
    assert L.joint_ratio("thumb_cmc_rot") == pytest.approx(P.THUMB_DRIVEN_TEETH / P.THUMB_PINION_TEETH)
    assert L.joint_ratio("forearm_roll") == 1.0
    for joint in L.WRIST_JOINTS:
        assert L.joint_ratio(joint) == pytest.approx(L.wrist_tendon_mm(joint)[0] / (P.WRIST_SPOOL_PCD[joint] / 2))
    assert not any(j.ratio == 1.0 for j in P.JOINTS if j.name != "forearm_roll")  # no tendon joint is left unscaled


# --- Cross term (decisions L5; review 2026-12-01, H1M-1) ---------------------------------
@pytest.mark.parametrize("joint", P.JOINTS, ids=lambda j: f"{j.code}_{j.name}")
def test_cross_ratio_is_the_models_arm_over_spool(joint):
    """Every Joint.cross the firmware is given equals the model's, to the four decimals typed in cad/parameters.py:
    the travel the crossed joint's turn gives the tendon a rise of this joint takes in, over the spool radius."""
    assert joint.cross == pytest.approx(L.cross_ratio(joint.name), abs=5e-5)


def test_each_pip_pair_crosses_its_mcp_at_the_mcp_pairs_arm():
    """Each PIP pair, and the thumb's J15 pair, runs through the first phalanx at the same offset as that phalanx's own
    pair, so the cross arm is the first joint's own arm. Its sign is the same where both rises take in the flexor, and
    the other way at the thumb, whose J14 rises on its extensor (decisions E9)."""
    crossed = {j.name: j.cross_from for j in P.JOINTS if j.cross_from}
    assert crossed == {**{f"{f}_pip_flex": f"{f}_mcp_flex" for f in P.FINGER_NAMES}, "thumb_mcp_flex": "thumb_cmc_abd"}
    assert all(L.cross_ratio(j.name) == 0.0 for j in P.JOINTS if not j.cross_from)
    for name, before in crossed.items():
        chain = name.split("_", 1)[0]
        arm = L.chain_load(chain).arm_mcp
        assert abs(L.cross_ratio(name)) == pytest.approx(arm / L.spool_r_mm(name), rel=1e-6), name
        assert abs(L.cross_ratio(name)) == pytest.approx(L.joint_ratio(before), rel=1e-6), name
        assert (L.cross_ratio(name) > 0) == (chain != "thumb"), name
