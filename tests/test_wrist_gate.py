"""The wrist ropes' gate (tools/wrist_gate.py; decisions M22).

The four wrist ropes have no route yet. Two families of fixes were measured and neither passes.
These tests rerun the gate and hold docs/decisions.md M22 and docs/assembly.md section 11 to its
figures, so the record cannot drift from the CAD it was measured on. If one of the "fails" tests
starts to pass, a route may exist: close the item in the docs, do not loosen the test.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest

from cad import forearm as F
from cad import parameters as P
from tools import loads as L
from tools import wrist_gate as G

ROOT = Path(__file__).resolve().parents[1]
ROW = next(ln for ln in (ROOT / "docs" / "decisions.md").read_text().splitlines() if ln.startswith("| M22 |"))
OPEN = (ROOT / "docs" / "assembly.md").read_text().split("## 11. What is still open")[1]


@pytest.fixture(scope="module")
def standing_a() -> list[G.Result]:
    return G.standing_stage_a()


@pytest.fixture(scope="module")
def standing_b() -> list[G.Result]:
    return G.standing_stage_b(deeper=(0.0, 7.0))


@pytest.fixture(scope="module")
def lying_b() -> list[G.Result]:
    return G.lying_stage_b(lower=(0.0, 20.0))


def test_gate_holds_a_rope_and_a_part_to_their_own_rules():
    """The gate's own arithmetic, on solids placed a known distance apart: a rope needs ROUTE_CLEARANCE, a part
    CLEARANCE, both are measured to the shells' inner radius, and a rope may touch its own spool."""
    z = F.Z_END + 20.0  # in the bay, clear of the hub and the MG90S rows
    part = G.box(-2.0, 2.0, -2.0, 2.0, z - 2.0, z + 2.0)
    rope = G.tube([(-6.0, 2.0 + G.ROPE + 0.6, z), (6.0, 2.0 + G.ROPE + 0.6, z)])  # 0.6 mm above the box
    gaps = {(g.a, g.b): g for g in G.measure({"yaw_body": part, "rope_Y+": rope}, {"Y+": "yaw"}, F.Z_END)}
    pair = gaps["yaw_body", "rope_Y+"]
    assert pair.gap == pytest.approx(0.6, abs=0.01) and pair.need == P.ROUTE_CLEARANCE and pair.margin == pytest.approx(0.6 - P.ROUTE_CLEARANCE, abs=0.01)
    wall = gaps["yaw_body", "shell wall"]
    assert wall.gap == pytest.approx(F.R_IN - math.hypot(2.0, 2.0), abs=0.01) and wall.need == P.CLEARANCE
    assert gaps["rope_Y+", "shell wall"].need == P.ROUTE_CLEARANCE
    own = G.measure({"yaw_spool": part, "rope_Y+": rope}, {"Y+": "yaw"}, F.Z_END)
    assert not any({g.a, g.b} == {"yaw_spool", "rope_Y+"} for g in own), "a rope is not held clear of the spool it winds on"
    far = G.box(20.0, 24.0, -2.0, 2.0, z - 2.0, z + 2.0)
    part_gap = next(g for g in G.measure({"yaw_body": part, "pitch_body": far}, {}, F.Z_END) if (g.a, g.b) == ("yaw_body", "pitch_body"))
    assert part_gap.gap == pytest.approx(18.0, abs=0.01) and part_gap.need == P.CLEARANCE
    assert (P.ROUTE_CLEARANCE, P.CLEARANCE) == (1.0, 0.3)


def test_no_spool_position_gives_both_ropes_of_a_pair_a_straight_run():
    """Option (b), measured: one straight run for each rope to a spool lying on either face, the spool's axis
    swept over the bay and 60 mm past it, with only the rope drawn. Each pitch rope alone has a run on its own
    face; a yaw rope has none; and no position serves both ropes of a pair."""
    single, pairs = G.straight_runs()
    assert len(G.STRAIGHT_X) == 15 and len(G.STRAIGHT_Z) == 7 and G.STRAIGHT_Z[0] == pytest.approx(F.wrist_servos()[0][2])
    assert f"{len(G.STRAIGHT_X)} places across the forearm and {len(G.STRAIGHT_Z)} along it" in ROW and "60 mm further" in ROW
    assert {k: round(v.clear, 2) for k, v in single.items()} == {"P+": 1.53, "P-": 1.86, "Y+": 0.11, "Y-": 0.11}
    assert single["P+"].where["face"] == 1 and single["P-"].where["face"] == -1, "each pitch rope's run is on its own face"
    for rope in ("P+", "P-"):
        assert single[rope].clear >= P.ROUTE_CLEARANCE and f"{single[rope].clear:.2f} mm" in ROW
    for rope in ("Y+", "Y-"):
        assert single[rope].clear < P.ROUTE_CLEARANCE and single[rope].off_plane > P.FLEET_ANGLE_MAX_DEG["grooved"]
    assert f"{single['Y+'].clear:.2f} mm at best, {single['Y+'].off_plane:.1f}° out of plane" in ROW and f"{single['P+'].off_plane:.1f}° out of its groove's plane" in ROW
    assert set(pairs) == set(P.WRIST_SERVO_JOINTS)
    for joint, both in pairs.items():
        assert both.clear == 0.0, f"{joint}: a spool position now gives both ropes a straight run of {both.clear:.2f} mm: see decisions M22"
    assert "the best pair hits something, 0.00 mm, for pitch and for yaw" in ROW
    # why: the pairs leave the wrist far wider than their spools, and spools that wide would undo L3
    spans = G.pair_spans()
    assert set(spans) == set(P.WRIST_SERVO_JOINTS) == set(P.UNROUTED_JOINTS)
    for joint, (apart, spool) in spans.items():
        assert apart > spool + 2 * P.ROUTE_CLEARANCE, joint
        assert f"{apart:.1f} mm apart" in ROW and f"{spool:.1f} mm spool" in ROW
    assert spans["wrist_pitch"] == pytest.approx((41.7, 23.5), abs=0.05) and spans["wrist_yaw"] == pytest.approx((68.0, 20.6), abs=0.05)
    pitch = L.wrist_load("wrist_pitch")
    as_wide = pitch.sf_cont * pitch.spool_mm / (spans["wrist_pitch"][0] / 2)  # the same servo on a spool as wide as the pair
    assert as_wide == pytest.approx(0.75, abs=0.01) and as_wide < 1.0 and "about 0.75" in ROW
    assert spans["wrist_yaw"][0] < 2 * F.R_IN < spans["wrist_yaw"][0] + 2 * (P.WRIST_SPOOL_FLANGE + P.CLEARANCE) + 0.1  # a 68 mm spool with its flanges does not turn in the bore
    assert f"{2 * F.R_IN:.1f} mm bore" in ROW and "cannot work on any layout" not in ROW


def test_a_yaw_rope_cannot_run_beside_the_rows_but_can_lean_into_the_palmar_strip():
    have, need = G.edge_gap()
    assert (have, need) == pytest.approx((2.69, 2.80), abs=0.005) and have < need
    assert f"{have:.2f} mm where {need:.2f} are needed" in ROW
    free, as_is, point, _ = G.yaw_lean(-1)
    assert free >= P.ROUTE_CLEARANCE > as_is, "the palmar lean clears the servos, and the spine's notch only once it is cut deeper"
    assert (free, as_is) == pytest.approx((1.59, 0.96), abs=0.02) and point == (29.5, -17.0)
    lean = math.degrees(math.atan2(math.hypot(P.WRIST_YAW_EYELET_X - point[0], point[1]), -(G.LAST_ROW_Z - P.SPOOL_FLANGE_D / 2 - 1.5)))
    assert f"to ({point[0]:.1f}, {point[1]:.1f}) mm" in ROW and f"{lean:.1f}° from the forearm's axis" in ROW
    assert f"{free:.2f} mm from the nearest servo ({as_is:.2f} mm from the spine" in ROW and "the worse of the two ropes" in ROW
    dorsal, _, _, _ = G.yaw_lean(1)
    assert dorsal < P.ROUTE_CLEARANCE and dorsal == pytest.approx(0.82, abs=0.02) and f"the dorsal strip gives {dorsal:.2f} mm" in ROW


def test_standing_servos_fit_alone_only_with_the_hubs_posts_turned(standing_a):
    best = standing_a[0]
    assert best.margin >= -1e-6 and best.growth == pytest.approx(2.50, abs=0.005) and best.what["post_turn"] != 0.0
    assert f"{best.growth:.2f} mm longer" in ROW and f"turned {abs(best.what['post_turn']):.0f}°" in ROW
    as_built = max(r.margin for r in standing_a if r.what["post_turn"] == 0.0)
    assert as_built == pytest.approx(-0.96, abs=0.01) and f"the margin to the pitch spool is {as_built:.2f} mm" in ROW
    assert all(g.b.startswith("post") and g.a == "pitch_spool" for r in standing_a if r.what["post_turn"] == 0.0 for g in r.worst[:1])


def test_standing_bay_fails_once_the_yaw_ropes_and_sheaves_are_in(standing_b):
    assert standing_b and all(r.margin < 0 for r in standing_b), "a standing layout now passes stage B: see decisions M22"
    by_depth = {deep: max(r.margin for r in standing_b if r.what["deeper"] == deep) for deep in (0.0, 7.0)}
    assert by_depth == pytest.approx({0.0: -2.59, 7.0: -3.28}, abs=0.01)
    assert f"the best margin is {by_depth[0.0]:.2f} mm" in ROW and f"{by_depth[7.0]:.2f} mm at 7.0" in ROW
    worst = standing_b[0].worst[0]
    assert {worst.a.split("_")[0], worst.b.split("_")[0]} == {"pitch", "sheave"}, "the sheave meets the other servo"
    assert f"{2 * G.SHEAVE_RIM_R:.1f} mm across" in ROW and f"{standing_b[0].margin:.1f} mm" in OPEN.replace("2.6 mm", "-2.6 mm")


def test_lying_bay_with_leaning_yaw_ropes_fails(lying_b):
    assert lying_b and all(r.margin < 0 for r in lying_b), "a lying layout now passes stage B: see decisions M22"
    by_move = {down: max(r.margin for r in lying_b if r.growth == down) for down in (0.0, 20.0)}
    assert by_move == pytest.approx({0.0: -1.74, 20.0: -1.01}, abs=0.01)
    assert f"{by_move[0.0]:.2f} mm where the servo is and {by_move[20.0]:.2f} mm with it 20 mm nearer the hub" in ROW
    assert "miss by 1.0 to 1.7 mm" in OPEN
    assert lying_b[0].worst[0].a.startswith("lean_") and lying_b[0].worst[0].b.startswith("mg90s_t3d")  # the dorsal servos that come through the spine
    for y in G.LYING_GROOVE_Y:
        assert f"{-y:.2f}" in ROW
    assert f"{math.sqrt((F.R_IN - P.ROUTE_CLEARANCE - G.ROPE) ** 2 - G.LYING_GROOVE_Y[0] ** 2):.1f} mm from the axis" in ROW


def test_sheave_bearing_friction_and_fleet_figures_are_sourced_and_quoted():
    src = (ROOT / "cad" / "parameters.py").read_text()
    for cited in ("nsk.com/engineering/mf63zzmc5-apn.html", "read 2026-11-22", "Friction is between around 3% and 5% per sheave", "maximum fleet angle is 5° for a grooved drum"):
        assert cited in src, cited
    assert "as reported, not quoted" in src and "caged" not in src and "caged" not in ROW and "cut short" in ROW  # how far the NSK read goes
    assert (P.MF63ZZ_DYNAMIC_N, P.MF63ZZ_STATIC_N, P.SHEAVE_FRICTION, P.FLEET_ANGLE_MAX_DEG) == (230.0, 74.0, (0.03, 0.05), {"grooved": 5.0, "ungrooved": 3.0})
    assert P.WRIST_SHEAVE_ROOT_D == pytest.approx(P.ROPE_7X7_SHEAVE_RATIO_FLOOR * P.WRIST_TENDON_WIRE_DIAMETER) == 12.8
    assert f"{P.WRIST_SHEAVE_ROOT_D} mm at the root" in ROW and "16 times" in ROW
    for joint in P.WRIST_SERVO_JOINTS:  # the spools' own ratio at the groove's root, which a sheave at the floor is under
        root = P.WRIST_SPOOL_PCD[joint] - P.WRIST_TENDON_WIRE_DIAMETER
        assert P.ROPE_7X7_SHEAVE_RATIO_FLOOR < root / P.WRIST_TENDON_WIRE_DIAMETER < P.ROPE_7X7_SHEAVE_RATIO and f"{root / P.WRIST_TENDON_WIRE_DIAMETER:.1f}" in ROW
    quarter = math.pi / 2
    for joint, press, factor in (("wrist_pitch", 122, 1.21), ("wrist_yaw", 139, 1.06)):
        assert round(2 * G.STALL_N[joint] * math.sin(quarter / 2)) == press and G.bearings_for(joint, quarter) == 2
        assert G.bearing_static_factor(joint, quarter) == pytest.approx(factor, abs=0.005) and f"{press} N" in ROW and f"{factor:.2f}" in ROW
    one = 2 * math.degrees(math.asin(P.MF63ZZ_STATIC_N / (2 * G.STALL_N["wrist_yaw"])))  # the wrap one bearing carries at yaw stall
    assert G.bearings_for("wrist_yaw", math.radians(one - 0.5)) == 1 and G.bearings_for("wrist_yaw", math.radians(one + 0.5)) == 2
    assert f"under {one:.0f}° of wrap one bearing" in ROW
    floor = 1.0  # the wrist's safety-factor floor (tests/test_loads.py)
    for joint in P.WRIST_SERVO_JOINTS:
        w = L.wrist_load(joint)
        for n in (1, 2):
            stall, cont = G.with_sheaves(joint, n)
            assert (stall, cont) == pytest.approx((w.sf_stall * 0.95**n, w.sf_cont * 0.95**n)) and cont >= floor
            assert f"{stall:.2f} / {cont:.2f}" in ROW, f"{joint} with {n} sheaves"
    assert "3 to 5 %" in ROW and "5° on a grooved drum and 3° on a plain one" in ROW and "HTTP 429" in ROW


def test_decisions_m22_is_open_and_the_wrist_stays_unrouted():
    """Until a fix is built the docs must keep saying the wrist has no route, in every place a builder reads."""
    assert "**option (C) passes the gate; not built yet**" in ROW and "Neither way passes" in ROW and "UNROUTED_JOINTS" in ROW
    assert P.UNROUTED_JOINTS == P.WRIST_SERVO_JOINTS == ("wrist_pitch", "wrist_yaw")
    assert "four wrist ropes have no route" in OPEN and "decisions M22" in OPEN and "leave the J16 and J17 leads unplugged" in OPEN
    assert "Do not wind or power the wrist until one does" in OPEN and "neither fits yet" in OPEN
    readme = (ROOT / "README.md").read_text()
    assert "decisions M22" in readme and "calibration skips J16 and J17" in readme
    assert "grid, not a proof" in ROW and len(re.findall(r"an estimate", ROW)) >= 2  # what the row must not overstate
    assert "Not tried:" in ROW and "shells printed upright" in ROW and "a different servo" in ROW


# --- Option (A): pushrods on the two horns ------------------------------------------
def test_pushrod_solver_keeps_each_rod_and_its_ratios_are_the_slope_of_the_servo_angle():
    """The linkage solver on its own: a rod never changes length, a servo's ratio is how fast its angle changes
    with the joint, and a square layout gives the ratios a lever gives."""
    n = 91
    for x in G.PUSHROD_BEST.values():
        k = G.pushrod_poses(x, n)
        assert k["short"] == 0.0
        rods = np.linalg.norm(k["hand_ball"] - k["crank_ball"], axis=2)
        assert np.ptp(rods, axis=0).max() < 1e-9, "a rod changes length over the range"
        angle, row = k["angle"].reshape(n, n, 2), k["row"].reshape(n, n, 2, 2)
        j16, j17 = P.JOINT_BY_NAME["wrist_pitch"], P.JOINT_BY_NAME["wrist_yaw"]
        by_pitch = np.gradient(angle, (j16.hi - j16.lo) / (n - 1), axis=0)
        by_yaw = np.gradient(angle, (j17.hi - j17.lo) / (n - 1), axis=1)
        assert np.abs(by_pitch[1:-1, 1:-1] - row[1:-1, 1:-1, :, 0]).max() < 1e-2  # a central difference over a degree
        assert np.abs(by_yaw[1:-1, 1:-1] - row[1:-1, 1:-1, :, 1]).max() < 1e-2
    # A square layout: each crank square to its rod at home, each rod along the forearm, each hand ball level with the gimbal.
    r, shaft = 20.0, F.wrist_spool_axis(1, 0.0)[0]
    square = (r, r, r - shaft, G.CRANK_PLANE_Y, 0.0, r - shaft, G.CRANK_PLANE_Y, 0.0, 0.0, 0.0)
    k = G.pushrod_poses(square, 3)
    home = 4  # the middle of 3 x 3 poses
    assert np.allclose(k["angle"][home], 0.0, atol=1e-9) and np.allclose(k["mu_crank"][home], 90.0) and np.allclose(k["mu_hand"][home], 90.0)
    assert np.allclose(np.abs(k["row"][home, :, 0]), G.CRANK_PLANE_Y / r) and np.allclose(np.abs(k["row"][home, :, 1]), (r - shaft) / r)
    assert k["row"][home, 0, 1] * k["row"][home, 1, 1] < 0 < k["row"][home, 0, 0] * k["row"][home, 1, 0], "the rods share pitch and oppose in yaw"


def test_option_a_pushrods_fail_the_safety_floor_at_the_sourced_transmission_limit():
    """Option (A), gated: at the transmission angle the source asks, no pushrod candidate reaches a continuous
    safety factor of 1.0, on one axis or in the worst load direction. M22 is held to the figures."""
    src = (ROOT / "cad" / "parameters.py").read_text()
    for cited in ("ocw.metu.edu.tr/pluginfile.php/6466/mod_resource/content/6/ch7/7-1.htm", "exceeds 40° or 50°", "static.rapidonline.com/pdf/12-1426_v1.pdf", '"max. Kippwinkel" 30°', "does not say whether"):
        assert cited in src, cited
    lim, floor = P.TRANSMISSION_ANGLE_MIN_DEG, P.TRANSMISSION_ANGLE_FLOOR_DEG
    assert (lim, floor, P.ROD_END_TILT_DEG, P.ROD_END_TENSILE_N, P.PUSHROD_D) == (40.0, 30.0, 30.0, (800.0, 400.0), 3.0)
    assert G.SERVO_SWING == P.SERVO_RANGE_DEG / 2 - P.WRIST_SERVO_END_MARGIN_DEG == 80.0
    need, cont = G.wrist_need(), G.STALL_NM * L.continuous_fraction()
    assert need == pytest.approx((L.wrist_load("wrist_pitch").need_nm, L.wrist_load("wrist_yaw").need_nm)) and need == pytest.approx((0.671, 0.672), abs=0.0005)
    assert cont == pytest.approx(0.507, abs=0.0005) and f"{need[0]:.3f} N·m of pitch and {need[1]:.3f} of yaw" in ROW and f"{cont:.3f} N·m continuous" in ROW
    assert f"a ratio of {need[0] / cont:.2f}" in ROW
    # one servo alone on an axis
    lone = G.lone_crank_bound(lim)
    assert lone == pytest.approx((90 - lim) / 45 * cont / need[0]) and lone < 1.0 and f"at most {lone:.2f} continuous" in ROW
    assert G.lone_crank_bound(floor) == pytest.approx(1.007, abs=0.001)  # a mean, so even 30 degrees leaves a real crank under the floor
    # two servos sharing: the typed candidates, each inside every rule the search weighs
    best = {key: G.pushrod_best(*key) for key in G.PUSHROD_BEST}
    for (limit, _), f in best.items():
        assert min(f.mu_crank, f.mu_hand) >= limit and f.travel <= G.SERVO_SWING and f.reach <= 0.0
    a40, d40, a30, d30 = best[lim, "axis"], best[lim, "direction"], best[floor, "axis"], best[floor, "direction"]
    assert max(a40.sf_pitch, a40.sf_yaw, d40.sf_direction) < 1.0, "a pushrod candidate now reaches the floor at the sourced limit: see decisions M22"
    assert (min(a40.sf_pitch, a40.sf_yaw), d40.sf_direction, d40.sf_stall) == pytest.approx((0.806, 0.742, 1.483), abs=0.002)
    assert f"{min(a40.sf_pitch, a40.sf_yaw):.2f} continuous on each axis taken alone" in ROW and f"{d40.sf_direction:.2f} with gravity in the worst direction" in ROW and f"{d40.sf_stall:.2f} at stall" in ROW
    # at the brief's fallback one axis at a time would pass and the worst direction would not: the rule that decides
    assert min(a30.sf_pitch, a30.sf_yaw) >= 1.0 > a30.sf_direction and a30.sf_direction == pytest.approx(0.804, abs=0.002) and d30.sf_direction == pytest.approx(0.891, abs=0.002)
    assert f"{min(a30.sf_pitch, a30.sf_yaw):.2f} on each axis alone and {d30.sf_direction:.2f} in the worst direction" in ROW
    # the 40 degree candidate's other figures, and the gate's own table
    assert (d40.mu_crank, d40.mu_hand, d40.travel, d40.tilt_hand, d40.rod_n, d40.length) == pytest.approx((40.0, 42.1, 51.3, 30.6, 76.1, 225.4), abs=0.06)
    for quoted in (f"{d40.mu_crank:.1f}° at a crank and {d40.mu_hand:.1f}° at the hand", f"servo travel {d40.travel:.1f}°", f"rod end tilt {d40.tilt_hand:.1f}°", f"{d40.rod_n:.0f} N in a rod", f"{G.rod_euler_n(d40.length):.0f} N to buckle", f"{d40.length:.0f} mm long"):
        assert quoted in ROW, quoted
    assert G.rod_euler_n(d40.length) == pytest.approx(math.pi**3 * P.STEEL_E_MPA * P.PUSHROD_D**4 / (64 * d40.length**2)) and "modulus an estimate" in ROW
    gate = G.pushrod_gate(lim)
    assert gate == {"transmission": True, "travel": True, "inside the shells": True, "safety factor, continuous": False, "safety factor, stall": True, "rod end tilt": False, "rod end load": True, "rod buckling": True, "clearance": False}
    assert G.pushrod_gate(floor)["safety factor, continuous"] is False
    hit = G.pushrod_clearance(G.PUSHROD_BEST[lim, "direction"])
    assert hit.gap == 0.0 and hit.b.startswith(("spool_", "mg90s_")) and "did not weigh the rods' clearance" in ROW and "they hit the MG90S rows" in ROW
    assert "does not pass" in ROW and "Nothing was drawn or bought" in ROW and "fails on every reading" in ROW


def test_a_short_pushrod_search_finds_nothing_better_than_the_typed_candidates():
    """PUSHROD_BEST is typed in. A short run of the search it came from must not beat it."""
    for (limit, by), x in G.PUSHROD_BEST.items():
        _, short = G.pushrod_search(limit, by, maxiter=60, popsize=15)
        typed = G.pushrod_figures(x)
        score = (lambda f: f.sf_direction) if by == "direction" else (lambda f: min(f.sf_pitch, f.sf_yaw))
        feasible = short is not None and min(short.mu_crank, short.mu_hand) >= limit and short.travel <= G.SERVO_SWING and short.reach <= 0.0
        assert not feasible or score(short) <= score(typed) + 0.01, (limit, by)


# --- Options (B) and (C): the yaw servo along the forearm, sheaves on forks -----------
from cad import wrist_bay as B  # noqa: E402


@pytest.fixture(scope="module")
def bay() -> list[G.Gap]:
    return G.bay_gaps()


def _gap(gaps: list[G.Gap], a: str, b: str) -> G.Gap:
    return next(g for g in gaps if {g.a, g.b} == {a, b})


def test_wrist_rope_turns_are_tangent_and_each_rope_meets_its_spool_on_its_pitch_circle():
    """cad/wrist_bay.py's own geometry: a sheave's rope leaves and joins its runs without a kink, the two
    crossover sheaves stand in one plane, and each rope ends tangent to its spool, in a groove's plane."""
    ropes = B.ropes()
    assert set(ropes) == set(B.ROPES) and [len(ropes[n].turns) for n in B.ROPES] == [0, 2, 1, 1]
    for at in B.sheaves():
        tn = at.turn
        for p, d in ((tn.on, tn.d_in), (tn.off, tn.d_out)):
            assert np.linalg.norm(p - tn.centre) == pytest.approx(B.SHEAVE_R) and abs((p - tn.centre) @ d) < 1e-9, at.name  # tangent
        assert abs(tn.axis @ tn.d_in) < 1e-9 and abs(tn.axis @ tn.d_out) < 1e-9, "the sheave lies in the plane of its two runs"
        arc = tn.arc()
        assert all(np.linalg.norm(p - tn.centre) == pytest.approx(B.SHEAVE_R) for p in arc)
    a, b = B.cross_sheaves()
    apart = math.degrees(math.acos(min(1.0, float(a.turn.axis @ b.turn.axis))))
    assert apart < 1.0 and abs(a.turn.axis[2]) < 0.02 and abs(b.turn.axis[2]) < 1e-9, "the two crossover sheaves stand upright and all but parallel, so their forks' feet lie back to back"
    for name, (centre, radius, grooves) in (("P+", B.pitch_spool()), ("P-", B.pitch_spool()), ("Y+", B.yaw_spool()), ("Y-", B.yaw_spool())):
        r = ropes[name]
        p0, p1 = r.runs()[-1]
        d = (p1 - p0)[[0, 2]] / np.linalg.norm((p1 - p0)[[0, 2]])
        off = (p1 - centre)[[0, 2]]
        assert np.linalg.norm(off) == pytest.approx(radius) and abs(off @ d) < 1e-6, f"{name} is not tangent to its spool"
        assert r.end[1] == pytest.approx(grooves[r.groove])
    # each pair pulls its spool opposite ways: turning moment about the spool's axis (+Y) of a pull back along the rope
    for pair, centre in ((("P+", "P-"), B.pitch_spool()[0]), (("Y+", "Y-"), B.yaw_spool()[0])):
        turn = []
        for name in pair:
            p0, p1 = ropes[name].runs()[-1]
            turn.append(float(np.cross(p1 - centre, p0 - p1)[1]))
        assert turn[0] * turn[1] < 0, pair
    assert ropes["P+"].groove != ropes["P-"].groove and ropes["Y+"].groove != ropes["Y-"].groove
    # the yaw spool's grooves lie either side of where the yaw ropes turn
    lo, hi = sorted(B.yaw_spool()[2])
    assert lo < P.WRIST_YAW_TURN[1] < hi and (lo, hi) == pytest.approx((-20.0, -17.3))


def test_wrist_bay_parts_are_single_solids_with_their_dowels_bolts_and_slot():
    parts = B.parts()
    assert set(parts) == {"wrist_fork_palmar", "wrist_fork_dorsal", "wrist_yaw_bracket_radial", "wrist_yaw_bracket_ulnar", "sheave_P-1", "sheave_P-2", "sheave_Y+", "sheave_Y-"}
    for name, wp in parts.items():
        assert wp.val().isValid() and len(wp.solids().vals()) == 1, name
    import cadquery as cq

    def hits(wp, solid) -> float:
        return sum(v.Volume() for v in wp.intersect(solid).solids().vals())

    for at, fork in zip(B.cross_sheaves(), (parts["wrist_fork_palmar"], parts["wrist_fork_dorsal"])):
        tn = at.turn
        plane = B._frame(tn.centre, tn.inward, tn.axis)
        dowel = B._lcyl(plane, P.BEARING_AXLE_D / 2 - 0.05, (-at.dowel_length / 2, at.dowel_length / 2))
        assert hits(fork, dowel) < 1e-6, "the dowel's bore is not open through both cheeks"
        for sg in (1, -1):  # and each cheek is there, either side of the sheave
            probe = B._lcyl(plane, P.WRIST_FORK_BOSS - 0.3, tuple(sorted((sg * (at.half_gap + 0.5), sg * (at.half_gap + P.CHEEK_WALL - 0.5))))).cut(B._lcyl(plane, P.BEARING_AXLE_D / 2 + 0.3, (-9.0, 9.0)))
            assert hits(fork, probe) == pytest.approx(probe.val().Volume(), rel=1e-3)
        along = tn.d_out if at.name == "P-1" else -tn.d_in  # from this fork's sheave towards the other, through its foot
        rope = B._lcyl(B._frame(tn.q, np.cross(along, [0, 0, 1.0]), along), B.ROPE_R + P.ROUTE_CLEARANCE - 0.01, (0.0, 20.0))
        assert hits(fork, rope) < 1e-6, "the crossing rope has no slot through the fork's foot"
        for x, z in B.cross_bolts():
            assert hits(fork, cq.Workplane("XZ", origin=(x, 0, z)).circle(P.M3_CLEAR / 2 - 0.05).extrude(20.0, both=True)) < 1e-6
    for sx, name in ((1, "wrist_yaw_bracket_radial"), (-1, "wrist_yaw_bracket_ulnar")):
        at, bracket = B.yaw_sheave(sx), parts[name]
        plane = B._frame(at.turn.centre, B._yaw_up(at), at.turn.axis)
        assert hits(bracket, B._lcyl(plane, P.BEARING_AXLE_D / 2 - 0.05, (-at.half_gap - P.CHEEK_WALL, at.half_gap + P.CHEEK_WALL))) < 1e-6
        assert bracket.val().BoundingBox().ymax == pytest.approx(-F.T2, abs=1e-6), "the pedestal stands on the spine's palmar face"
        for q in B.yaw_bracket_screws(sx):
            insert = cq.Workplane("XZ", origin=(float(q[0]), -F.T2 - 0.01, float(q[2]))).circle(P.M3_INSERT_D / 2 - 0.05).extrude(P.M3_INSERT_DEPTH - 0.2)
            wall = cq.Workplane("XZ", origin=(float(q[0]), -F.T2 - 0.01, float(q[2]))).circle(P.M3_INSERT_D / 2 + P.MIN_WALL - 0.3).extrude(P.M3_INSERT_DEPTH - 0.1).cut(cq.Workplane("XZ", origin=(float(q[0]), -F.T2 - 0.01, float(q[2]))).circle(P.M3_INSERT_D / 2 + 0.05).extrude(P.M3_INSERT_DEPTH))
            assert hits(bracket, insert) < 1e-6 and hits(bracket, wall) == pytest.approx(wall.val().Volume(), rel=1e-3), "an insert has no hole, or no wall round it"
    for n in (1, 2):  # a sheave seats its bearings and passes its dowel and its rope
        wheel = B.sheave(n)
        assert hits(wheel, B._zcyl(P.BEARING_AXLE_D / 2, -5.0, 5.0)) < 1e-6
        seat = B._zcyl(P.BEARING_POCKET_D / 2 - 0.02, B.sheave_width(n) / 2 - B.BEARING_SEAT + 0.02, 5.0)
        assert hits(wheel, seat) < 1e-6
        ring = B._zcyl(B.SHEAVE_R + B.ROPE_R, -B.ROPE_R, B.ROPE_R).cut(B._zcyl(B.SHEAVE_R - B.ROPE_R + 0.01, -1.0, 1.0))
        assert hits(wheel, ring) < 1e-6, "the groove is not open for the rope"
        assert wheel.val().BoundingBox().xmax == pytest.approx(B.SHEAVE_RIM_R) and B.SHEAVE_RIM_R == G.SHEAVE_RIM_R


def test_candidate_bay_clears_every_part_and_rope_by_its_rule(bay):
    """One scene: both servos and spools, the spine with every cut, the four brackets, the four sheaves, every bolt
    head and nut, and all four ropes, against each other, the forearm as built, the shells and the hub."""
    solids, spool_of, z_end = G.bay_scene()
    assert {n for n in solids if n.startswith(("lean_", "rope_"))} == {"lean_P+", "lean_P-", "lean_Y+", "lean_Y-", "rope_P-", "rope_Y+", "rope_Y-"}
    assert len([n for n in solids if n.startswith("sheave_")]) == 4 and len([n for n in solids if "head" in n or "nut" in n]) == 8
    assert {"pitch_body", "pitch_spool", "yaw_body", "yaw_spool", "spine_plate", "spine_fork_palmar", "spine_fork_dorsal", "spine_bracket_radial", "spine_bracket_ulnar"} <= set(solids)
    assert spool_of == {"P+": "pitch", "P-": "pitch", "Y+": "yaw", "Y-": "yaw"} and z_end == B.z_end() == pytest.approx(-272.0)
    assert G.MOUNTED == {("pitch_body", "spine_plate"), ("yaw_body", "spine_plate"), ("spine_plate", "hub")}, "only what is bolted or stood together is let touch"
    assert len(bay) == 458 and f"Of {len(bay)} gaps" in ROW
    assert all(g.margin >= 0.0 for g in bay), [(g.a, g.b, round(g.gap, 2)) for g in bay if g.margin < 0][:5]
    assert all(g.need == (P.ROUTE_CLEARANCE if G._is_rope(g.a) or G._is_rope(g.b) else P.CLEARANCE) for g in bay)
    # every rope is held to the recut spine above the bay, to the shells and to the forearm as built
    for rope in ("lean_P+", "lean_P-", "lean_Y+", "lean_Y-", "rope_P-", "rope_Y+", "rope_Y-"):
        others = {g.b if g.a == rope else g.a for g in bay if rope in (g.a, g.b)}
        assert {"spine above the bay", "shell wall", "pitch_body", "yaw_body", "spine_plate"} <= others, rope
    three = [g for g in bay if g.b != "hub"][:3]
    assert [(g.a, g.b) for g in three] == [("sheave_Y-_-", "shell wall"), ("pitch_body", "spine_bracket_radial"), ("yaw_body", "spine_fork_palmar")]
    assert [round(g.margin, 2) for g in three] == [0.03, 0.07, 0.08] and round(three[0].gap, 2) == 0.33
    assert "0.03 mm (a yaw sheave's rim, 0.33 mm from the shell), 0.07 mm (a yaw bracket under the pitch servo) and 0.08 mm (the yaw servo beside a fork's foot)" in ROW
    for a, b, gap, words in (("lean_Y+", "mg90s_t3dr", 1.17, "1.17 mm from the nearest servo"), ("lean_P+", "spool_J01", 1.49, "1.49 mm over the first spool it passes"), ("pitch_body", "lean_P-", 1.18, "leans under the pitch servo (1.18 mm)")):
        assert _gap(bay, a, b).gap == pytest.approx(gap, abs=0.006) and words in ROW, words
    assert _gap(bay, "lean_Y+", "spine above the bay").gap == pytest.approx(P.WRIST_ROPE_SLOT_R - B.ROPE_R, abs=0.02) and "wrist corners recut" in ROW
    # nothing of the bay reaches the shells, so the roll joint cannot bring it against the base or the supply
    assert all(G.reach(m) < G.R_IN for n, m in solids.items() if n != "spine_plate")
    assert min(float(m.vertices[:, 2].min()) for m in solids.values()) >= z_end - 1e-6


def test_candidate_sheaves_meet_the_rules_m22_set_for_a_rope_on_a_sheave():
    ropes, sheaves = B.ropes(), {s.name: s for s in B.sheaves()}
    assert {n: (round(math.degrees(s.turn.wrap), 1), s.bearings) for n, s in sheaves.items()} == {"P-1": (88.6, 2), "P-2": (93.6, 2), "Y+": (31.6, 1), "Y-": (21.8, 1)}
    factor = {n: s.bearings * P.MF63ZZ_STATIC_N / B.sheave_load(B.JOINT_OF[s.rope], s.turn.wrap) for n, s in sheaves.items()}
    assert {n: round(v, 2) for n, v in factor.items()} == {"P-1": 1.23, "P-2": 1.18, "Y+": 1.38, "Y-": 1.99} and min(factor.values()) >= 1.0
    for joint in P.WRIST_SERVO_JOINTS:
        assert B.stall_tension(joint) == pytest.approx(G.STALL_N[joint]), "cad/wrist_bay.py and tools/loads.py disagree on the rope's pull"
    assert B.bearings_for("wrist_pitch", math.pi / 2) == G.bearings_for("wrist_pitch", math.pi / 2) == 2
    for quoted in ("wraps of 31.6° and 21.8°, one MF63ZZ each, static factors 1.38 and 1.99", "turns 88.6° on a sheave on the palmar face", "turns 93.6° on a second sheave", "two MF63ZZ (static factors 1.23 and 1.18)"):
        assert quoted in ROW, quoted
    fleet = {n: (round(r.fleet_start_deg, 1), round(r.fleet_end_deg, 1)) for n, r in ropes.items()}
    assert fleet == {"P+": (3.7, 1.1), "P-": (1.0, 0.0), "Y+": (0.0, 1.8), "Y-": (0.0, 2.0)}
    assert max(max(v) for v in fleet.values()) <= P.FLEET_ANGLE_MAX_DEG["grooved"] and "1.8° and 2.0° out of plane" in ROW and "leaves its sector 3.7° out of plane" in ROW
    assert G.with_sheaves("wrist_pitch", 2) == pytest.approx((2.42, 1.21), abs=0.005) and G.with_sheaves("wrist_yaw", 1) == pytest.approx((4.23, 2.12), abs=0.005)
    assert "2.42 / 1.21 in pitch and 4.23 / 2.12 in yaw" in ROW
    walls = (B.pitch_hole_wall("P+"), B.pitch_hole_wall("P-"))
    as_built = P.WRIST_TENDON_R - P.WRIST_PTFE_BORE / 2 - P.WRIST_BASE_BORE / 2
    assert walls == pytest.approx((1.37, 1.07), abs=0.005) and min(walls) > as_built == pytest.approx(0.40) and "leave 1.37 and 1.07 mm of wall to its bore (0.40 mm as built)" in ROW
    assert all(G.bay_sheave_rules().values()), G.bay_sheave_rules()
    ys = B.yaw_servo()
    assert f"{-ys.x:.1f} mm to the ulnar side" in ROW and f"{P.WRIST_YAW_DRUM_RISE} mm higher" in ROW and "17.30 and 20.00 mm from the spine's mid-plane" in ROW
    assert f"(±{P.WRIST_YAW_TURN[0]}, {P.WRIST_YAW_TURN[1]}, {P.WRIST_YAW_TURN[2]}) mm" in ROW


def test_option_b_fails_on_the_bed_alone_and_option_c_passes_every_rule(bay):
    b, c = G.option_b(), G.option_c()
    assert [k for k, v in b.items() if not v] == ["shells fit the bed in one piece"], b
    assert all(c.values()) and len(c) == 11, c
    bed = min(P.PRINT_BED[:2])
    assert B.shell_length() == pytest.approx(246.0) and B.shell_length() > bed == 220.0 and f"the shells would be {B.shell_length():.1f} mm long" in ROW
    assert f"the bay is {P.WRIST_SHEAVE_BAY} mm deep where L2's was {P.FOREARM_WRIST_BAY:.0f}" in ROW
    assert B.yaw_servo().tab_z[0] - B.z_end() >= P.CLEARANCE, "the shells end above the yaw servo's tabs"
    assert B.z_end() - F.Z_END == pytest.approx(-30.5) and "measured, it is 30.5 mm" in ROW
    pieces = G.shell_pieces()
    lengths = [round(z1 - z0, 1) for z0, z1 in pieces.values()]
    assert lengths == [123.0, 126.0, 106.0, 143.0] and max(lengths) <= bed and "lengths of 123.0, 126.0, 106.0 and 143.0 mm" in ROW
    assert f"divided at z = {P.FOREARM_SHELL_SPLIT_Z[0]} mm and the palmar one at {P.FOREARM_SHELL_SPLIT_Z[1]} mm" in ROW and f"{P.FOREARM_SHELL_LAP:.0f} mm half lap" in ROW
    assert "z = -32, -115, -180 and -262 mm" in ROW and P.SHEAVE_BAY_EAR_Z == (-32.0, -115.0, -180.0, -262.0) and len(P.SHEAVE_BAY_EAR_Z) == len(P.SHELL_EAR_Z)
    length, thick, square, height = G.spine_bed()
    assert (length, round(thick, 1), round(square, 1), height) == (250.0, 39.1, 204.4, 92.0) and square <= bed < length and height <= P.PRINT_BED[2]
    assert "250.0 mm long and 39.1 mm thick over its combs" in ROW and "a square of 204.4 mm" in ROW
    assert "passes the gate" in ROW and "no other layout was searched" in ROW and "fails" not in ROW.split("**(C)")[1].split("**Not tried")[0]
