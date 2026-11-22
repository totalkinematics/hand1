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
    """Until a fix passes the gate the docs must keep saying so, in every place a builder reads."""
    assert "**open: no fix passes yet**" in ROW and "Neither way passes" in ROW and "UNROUTED_JOINTS" in ROW
    assert P.UNROUTED_JOINTS == P.WRIST_SERVO_JOINTS == ("wrist_pitch", "wrist_yaw")
    assert "four wrist ropes have no route" in OPEN and "decisions M22" in OPEN and "leave the J16 and J17 leads unplugged" in OPEN
    assert "Do not wind or power the wrist until one does" in OPEN and "neither fits yet" in OPEN
    readme = (ROOT / "README.md").read_text()
    assert "decisions M22" in readme and "calibration skips J16 and J17" in readme
    assert "grid, not a proof" in ROW and len(re.findall(r"an estimate", ROW)) >= 2  # what the row must not overstate
