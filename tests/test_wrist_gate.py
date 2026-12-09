"""The wrist ropes' gate (tools/wrist_gate.py; decisions M22).

The wrist bay is measured on the forearm as it is built: both wrist servos and spools, the spine with every
cut, the four sheaves, their forks and brackets, every bolt head and nut and all four ropes. These tests rerun
that and hold docs/decisions.md M22 to its figures, so the record cannot drift from the CAD. Option (A), the
pushrod drive that failed, is rerun too. M22's first two sheave layouts and its sweep of straight runs were
measured on the forearm as it stood before this bay; tools/wrist_gate.py at commit c4d3e72 reruns those.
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
BEFORE = "e24b38c"  # the commit the wrist bay was built on: what M22's "where it was" figures are read from
CLOSED = "1af258f"  # the reviewed commit at which the bay closed
# What M22 quotes from those two commits, recorded here so the suite runs in a shallow clone or an export, where neither
# commit exists (review 2026-12-02, M17). test_recorded_history_matches_git checks them against git when it can.
CLOSED_PETG_G = 666.48076  # PETG mass of stl/manifest.csv at CLOSED
BEFORE_PETG_G = 620.35817  # and at BEFORE
BEFORE_PARTS = frozenset((
    "forearm_shell_dorsal", "forearm_shell_palmar", "forearm_spine", "index_coupler", "index_distal", "index_intermediate", "index_pad",
    "index_proximal", "knuckle_index", "knuckle_middle", "knuckle_pinky", "knuckle_ring", "middle_coupler", "middle_distal",
    "middle_intermediate", "middle_pad", "middle_proximal", "palm", "palm_cover", "pinky_coupler", "pinky_distal", "pinky_intermediate",
    "pinky_pad", "pinky_proximal", "ring_coupler", "ring_distal", "ring_intermediate", "ring_pad", "ring_proximal", "roll_base", "roll_hub",
    "servo_spool", "thumb_base", "thumb_coupler", "thumb_distal", "thumb_metacarpal", "thumb_pad", "thumb_pinion", "thumb_proximal",
    "thumb_rotor", "wrist_base", "wrist_hand_mount", "wrist_pitch_spool", "wrist_ring", "wrist_yaw_spool",
))  # stl/manifest.csv's parts at BEFORE
BEFORE_CONFIG_SHA256 = "f9561bf86f8ba9e11e3b2be746ffa319ba5590c11f366a81d4f04b34537b4284"  # firmware/config.h at BEFORE (e24b38c)


def _parse_config_joint_ratios(text: str, *, allowed_fields: tuple[int, ...] = (12, 13)) -> dict[str, tuple[str, str]]:
    """Parse every row of JOINTS[] in firmware/config.h across 10-field (BEFORE), 12-field
    (firmware-app), and 13-field (cad-guide) JointConfig layouts, returning {name: (code, ratio_literal)}.
    Merge-safe semantic replacement for brittle byte-hash pins (OPUS-R20-4)."""
    m_tbl = re.search(r"static const JointConfig JOINTS\[[^\]]*\]\s*=\s*\{(.*?)\n\};", text, re.S)
    assert m_tbl, "firmware/config.h missing JOINTS[] table"
    rows = re.findall(r"\{([^{}]+)\}", m_tbl.group(1))
    assert len(rows) == len(P.JOINTS), f"expected {len(P.JOINTS)} joint rows in config.h, got {len(rows)}"
    out: dict[str, tuple[str, str]] = {}
    for row in rows:
        fields = [f.strip() for f in row.split(",")]
        assert len(fields) in allowed_fields, f"unexpected JointConfig field count {len(fields)} (allowed {allowed_fields}): {row}"
        code = fields[0].strip('"')
        name = fields[1].strip('"')
        ratio_lit = fields[5]
        assert re.fullmatch(r"\d+(?:\.\d+)?f", ratio_lit), f"invalid ratio literal {ratio_lit!r} for {code} {name}"
        if len(fields) in (12, 13):
            assert fields[6] in ("+1", "-1"), f"invalid sign {fields[6]!r} for {code} {name}"
        assert name not in out, f"duplicate joint {name!r} in config.h"
        out[name] = (code, ratio_lit)
    return out


def _assert_config_ratios_match_parameters(text: str) -> dict[str, tuple[str, str]]:
    """Assert every joint row in firmware/config.h matches P.JOINT_BY_NAME[name].ratio formatted
    exactly as firmware/gen_config.py formats float literals (f'{float(v)!r}f')."""
    parsed = _parse_config_joint_ratios(text, allowed_fields=(12, 13))
    assert set(parsed) == set(P.JOINT_BY_NAME), (set(parsed), set(P.JOINT_BY_NAME))
    for j in P.JOINTS:
        code, ratio_lit = parsed[j.name]
        want = f"{float(j.ratio)!r}f"
        assert code == j.code, f"config.h code mismatch for {j.name}: {code!r} != {j.code!r}"
        assert ratio_lit == want, f"OPUS-R20-4: config.h {j.code} {j.name} ratio literal {ratio_lit!r} != live {want!r}"
    return parsed


def _manifest_petg_g(text: str) -> float:
    import csv

    return sum(float(r["volume_mm3"]) * int(r["qty"]) for r in csv.DictReader(text.splitlines()) if r["material"] == "PETG") * P.PETG_DENSITY / 1000.0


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
    assert need == pytest.approx((L.wrist_load("wrist_pitch").need_nm, L.wrist_load("wrist_yaw").need_nm)) and need == pytest.approx((0.671, 0.673), abs=0.0005)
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
    assert hit.gap == 0.0 and hit.b.startswith(("spool_", "mg90s_", "forearm_spine")) and "did not weigh the rods' clearance" in ROW and "they hit the MG90S rows" in ROW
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
    assert lo < P.WRIST_YAW_TURN[1] < hi and (lo, hi) == pytest.approx((-20.175, -17.125))


def test_each_wrist_spool_turns_clockwise_seen_from_its_horn_as_its_angle_rises():
    """The way the wrist ropes lie fixes which way each wrist servo has to turn: clockwise, seen from the horn, for
    both. The firmware gives each joint a sign for that (servo = 90 + sign * (ratio * (joint - mid) + trim), every
    ratio positive; decisions E9), made from this turn and the turn an MG996R makes for a longer pulse, which the
    bench test measures."""
    from cad import wrist as W

    def lowered(point, axis: str, deg: float) -> float:
        """How far a turn of the hand about that axis, as cad.wrist.pose_hand makes it, brings the point down the forearm."""
        x, y, z = point
        t = math.radians(deg)
        return z - (y * math.sin(t) + z * math.cos(t) if axis == "x" else -x * math.sin(t) + z * math.cos(t))

    ropes = B.ropes()
    assert lowered(ropes["P-"].start, "x", 5.0) > 0 > lowered(ropes["P+"].start, "x", 5.0)  # flexion takes in the palmar rope
    anchor = lambda sx: (sx * P.WRIST_YAW_ANCHOR_X, 0.0, W.EAR_Z0)  # noqa: E731
    assert lowered(anchor(1), "y", 5.0) > 0 > lowered(anchor(-1), "y", 5.0) and W.yaw_tendon(5.0)[0] < W.yaw_tendon(0.0)[0]
    assert (B.pulls("wrist_pitch"), B.pulls("wrist_yaw")) == ("P-", "Y+")
    assert (B.spool_turn("wrist_pitch"), B.spool_turn("wrist_yaw")) == (-1, -1), "both clockwise, seen from the horn"
    # The pitch spool's horn is on the dorsal side and the yaw spool's on the palmar one, so the two shafts turn opposite ways in the hand's frame.
    assert B.pitch_spool()[2][0] > B.pitch_spool()[0][1] and B.yaw_spool()[2][0] < B.yaw_spool()[0][1]
    firmware = (ROOT / "firmware" / "src" / "kinematics.cpp").read_text()
    assert all(j.ratio > 0 for j in P.JOINTS) and "float d = c.ratio * (clamp_joint(j, q[j]) - mid_deg(j));" in firmware
    assert "(float)c.sign * (d + trim_deg)" in firmware  # the cross term (decisions L5) is added to d, inside the sign
    for name in P.WRIST_SERVO_JOINTS:
        j = P.JOINT_BY_NAME[name]
        assert j.turn == B.spool_turn(name) == -1 and j.sign == -P.SERVO_PULSE_TURN["MG996R"], name
    cal = (ROOT / "docs" / "calibration.md").read_text()
    assert "| J16 | wrist_pitch | 1.7750 | 159.8° | palmar rope | clockwise | -1 |" in cal and "| J17 | wrist_yaw | 3.1969 | 159.8° | +X rope | clockwise | -1 |" in cal
    opened = (ROOT / "docs" / "assembly.md").read_text().split("## 11. What is still open")[1]
    assert "need their spool to turn clockwise" not in opened and "was not read" not in opened  # closed with decisions E9


def test_wrist_bay_parts_are_single_solids_with_their_dowels_bolts_and_slot():
    parts = B.parts()
    assert set(parts) == {"wrist_fork_palmar", "wrist_fork_dorsal", "wrist_yaw_bracket_radial", "wrist_yaw_bracket_ulnar", *(f"wrist_sheave_{place}" for place in B.SHEAVE_PLACE.values())}
    assert set(B.printed()) == {"wrist_fork_palmar", "wrist_fork_dorsal", "wrist_yaw_bracket_radial", "wrist_yaw_bracket_ulnar", "wrist_sheave_single", "wrist_sheave_double"}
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


def test_wrist_bay_clears_every_part_and_rope_by_its_rule(bay):
    """One scene: both servos and spools, the spine with every cut, the four brackets, the four sheaves, every bolt
    head and nut, and all four ropes, against each other, the forearm as built, the shells and the hub."""
    solids, spool_of, z_end = G.bay_scene()
    assert {n for n in solids if n.startswith(("lean_", "rope_"))} == {"lean_P+", "lean_P-", "lean_Y+", "lean_Y-", "rope_P-", "rope_Y+", "rope_Y-"}
    assert len([n for n in solids if n.startswith("sheave_")]) == 4
    fixings = [n for n in solids if "head" in n or "nut" in n]  # the forks' two bolts and nuts, the brackets' four screws, and each servo's four screws and nuts
    assert len(fixings) == 8 + 16 and sum(1 for n in fixings if n.startswith(("pitch_", "yaw_"))) == 16
    hub_end = min(z for _, z in B.yaw_servo().holes)
    nut = _gap(bay, "yaw_nut2", "hub")
    assert nut.gap == pytest.approx(hub_end - P.M3_NUT_AF / math.sqrt(3) - F.Z_END, abs=0.02) and nut.gap >= P.CLEARANCE > nut.gap - 1.0, "the yaw servo's hub-end nuts set the bay's depth"
    assert "with the shells 1 mm shorter, the nuts of the yaw servo's hub-end screws stand 0.28 mm into the roll hub" in ROW and round(1.0 - nut.gap, 2) == 0.28
    assert {"pitch_body", "pitch_spool", "yaw_body", "yaw_spool", "spine_plate", "spine_fork_palmar", "spine_fork_dorsal", "spine_bracket_radial", "spine_bracket_ulnar"} <= set(solids)
    assert spool_of == {"P+": "pitch", "P-": "pitch", "Y+": "yaw", "Y-": "yaw"} and z_end == F.Z_END == pytest.approx(-273.0)
    assert G.MOUNTED == {("pitch_body", "spine_plate"), ("yaw_body", "spine_plate"), ("spine_plate", "hub")}, "only what is bolted or stood together is let touch"
    assert len(bay) == 1517 and f"Of {len(bay)} gaps" in ROW
    assert all(g.margin >= 0.0 for g in bay), [(g.a, g.b, round(g.gap, 2)) for g in bay if g.margin < 0][:5]
    assert all(g.need == (P.ROUTE_CLEARANCE if G._is_rope(g.a) or G._is_rope(g.b) else P.CLEARANCE) for g in bay)
    # every rope is held to the recut spine above the bay, to the shells and to the forearm as built
    for rope in ("lean_P+", "lean_P-", "lean_Y+", "lean_Y-", "rope_P-", "rope_Y+", "rope_Y-"):
        others = {g.b if g.a == rope else g.a for g in bay if rope in (g.a, g.b)}
        assert {"spine above the bay", "shell wall", "pitch_body", "yaw_body", "spine_plate"} <= others, rope
    three = [g for g in bay if g.b != "hub"][:3]
    assert [(g.a, g.b) for g in three] == [("sheave_Y-_-(out)", "shell wall"), ("lean_Y+", "mg90s_tab_screws"), ("lean_Y-", "mg90s_tab_screws")]
    assert [round(g.margin, 2) for g in three] == [0.02, 0.03, 0.03] and [round(g.gap, 2) for g in three] == [0.32, 1.03, 1.03]
    assert "0.02 mm (the ulnar yaw sheave at full outward axial play, 0.32 mm from the shell), 0.03 mm (the symmetric yaw ropes 1.03 mm from the nearest conservative MG90S tab screw heads), followed by 0.04 mm (the radial yaw sheave at full inward axial play, 0.34 mm from the palmar fork) and 0.05 mm (the yaw servo body 0.35 mm from the palmar fork, and each yaw sheave's 0.35 mm axial gap to its outer cheek's spacer boss)" in ROW
    for a, b, gap, words in (("lean_Y+", "mg90s_tab_screws", 1.03, "1.03 mm from the nearest MG90S tab screw head"), ("lean_P+", "spool_J01", 1.11, "1.11 mm over the J01 spool"), ("pitch_body", "lean_P-", 1.18, "leans under the pitch servo (1.18 mm)")):
        assert _gap(bay, a, b).gap == pytest.approx(gap, abs=0.006) and words in ROW, words
    # each yaw rope passes the spine's recut corner in a slot cut for its liner's tail, and the crossing rope its own slot
    # (exact OCCT gap = 1.5000 mm; faceted cq_mesh slot with 64-section rope gives 1.419 mm)
    assert _gap(bay, "lean_Y+", "spine above the bay").gap == pytest.approx(P.WRIST_PTFE_BORE / 2 + P.CLEARANCE - B.ROPE_R, abs=0.09) and "wrist corners recut" in ROW  # a faceted slot
    assert _gap(bay, "spine_plate", "rope_P-").gap == pytest.approx(P.WRIST_ROPE_SLOT_R - B.ROPE_R, abs=0.02) and P.WRIST_ROPE_SLOT_R - B.ROPE_R >= P.ROUTE_CLEARANCE
    # nothing of the bay reaches the shells, so the roll joint cannot bring it against the base or the supply
    assert all(G.reach(m) < G.R_IN for n, m in solids.items() if n != "spine_plate")
    assert min(float(m.vertices[:, 2].min()) for m in solids.values()) >= z_end - 1e-6


def test_wrist_sheaves_meet_the_rules_m22_set_for_a_rope_on_a_sheave():
    ropes, sheaves = B.ropes(), {s.name: s for s in B.sheaves()}
    assert {n: (round(math.degrees(s.turn.wrap), 1), s.bearings) for n, s in sheaves.items()} == {"P-1": (88.6, 2), "P-2": (93.6, 2), "Y+": (31.6, 1), "Y-": (21.7, 1)}
    factor = {n: s.bearings * P.MF63ZZ_STATIC_N / B.sheave_load(B.JOINT_OF[s.rope], s.turn.wrap) for n, s in sheaves.items()}
    assert {n: round(v, 2) for n, v in factor.items()} == {"P-1": 1.23, "P-2": 1.18, "Y+": 1.38, "Y-": 2.00} and min(factor.values()) >= 1.0
    for joint in P.WRIST_SERVO_JOINTS:
        assert B.stall_tension(joint) == pytest.approx(G.STALL_N[joint]), "cad/wrist_bay.py and tools/loads.py disagree on the rope's pull"
    assert B.bearings_for("wrist_pitch", math.pi / 2) == B.bearings_for("wrist_yaw", math.pi / 2) == 2 and B.bearings_for("wrist_yaw", math.radians(40.0)) == 1
    for quoted in ("wraps of 31.6° and 21.7°, one MF63ZZ each, static factors 1.38 and 2.00", "turns 88.6° on a sheave on the palmar face", "turns 93.6° on a second sheave", "two MF63ZZ (static factors 1.23 and 1.18)"):
        assert quoted in ROW, quoted
    fleet = {n: (round(r.fleet_start_deg, 1), round(r.fleet_end_deg, 1)) for n, r in ropes.items()}
    assert fleet == {"P+": (3.7, 1.3), "P-": (1.0, 0.0), "Y+": (0.0, 1.6), "Y-": (0.0, 2.8)}
    assert max(max(v) for v in fleet.values()) <= P.FLEET_ANGLE_MAX_DEG["grooved"] and "1.6° and 2.8° out of plane" in ROW and "leaves its sector 3.7° out of plane" in ROW
    assert G.with_sheaves("wrist_pitch", 2) == pytest.approx((2.42, 1.21), abs=0.005) and G.with_sheaves("wrist_yaw", 1) == pytest.approx((4.21, 2.11), abs=0.005)
    assert "2.42 / 1.21 in pitch and 4.21 / 2.11 in yaw" in ROW
    walls = (B.pitch_hole_wall("P+"), B.pitch_hole_wall("P-"))
    as_built = P.WRIST_TENDON_R - P.WRIST_PTFE_BORE / 2 - P.WRIST_BASE_BORE / 2
    assert walls == pytest.approx((1.34, 1.02), abs=0.005) and min(walls) > as_built and as_built == pytest.approx(0.40)
    assert "leave 1.34 and 1.02 mm of wall to its bore at their thinnest (0.40 mm as built)" in ROW
    assert all(G.bay_sheave_rules().values()), G.bay_sheave_rules()
    ys = B.yaw_servo()
    assert f"{-ys.x:.1f} mm to the ulnar side" in ROW and f"{P.WRIST_YAW_DRUM_RISE} mm higher" in ROW and "17.125 and 20.175 mm from the spine's mid-plane" in ROW
    assert f"(±{P.WRIST_YAW_TURN[0]:.2f}, {P.WRIST_YAW_TURN[1]:.2f}, {P.WRIST_YAW_TURN[2]:.1f}) mm" in ROW


def test_option_b_fails_on_the_bed_alone_and_option_c_passes_every_rule(bay):
    b, c = G.option_b(), G.option_c()
    assert [k for k, v in b.items() if not v] == ["shells fit the bed in one piece"], b
    assert all(c.values()) and len(c) == 11, c
    bed = min(P.PRINT_BED[:2])
    assert B.shell_length() == P.FOREARM_SHELL_LENGTH == pytest.approx(247.0) and B.shell_length() > bed == 220.0 and f"so the shells are {B.shell_length():.1f} mm long" in ROW
    l2_bay = 15.0  # both servos across the forearm (decisions L2)
    assert f"the bay is {P.FOREARM_WRIST_BAY} mm deep where L2's was {l2_bay:.0f}" in ROW
    assert B.yaw_servo().tab_z[0] - F.Z_END >= P.CLEARANCE, "the shells end above the yaw servo's tabs"
    assert P.FOREARM_WRIST_BAY - l2_bay == pytest.approx(31.5) and "measured, it is 31.5 mm" in ROW and "The forearm is 31.5 mm longer" in ROW
    pieces = G.shell_pieces()
    lengths = [round(z1 - z0, 1) for z0, z1 in pieces.values()]
    assert lengths == [125.2, 124.8, 109.2, 140.8] and max(lengths) <= bed and "lengths of 125.2, 124.8, 109.2 and 140.8 mm" in ROW
    assert f"divided at z = {P.FOREARM_SHELL_SPLIT_Z[0]} mm and the palmar one at {P.FOREARM_SHELL_SPLIT_Z[1]} mm" in ROW and f"{P.FOREARM_SHELL_LAP:.0f} mm half lap" in ROW
    assert "z = -32, -115, -180 and -262 mm" in ROW and P.SHELL_EAR_Z == (-32.0, -115.0, -180.0, -262.0)
    length, thick, square, height = G.spine_bed()
    assert (length, round(thick, 1), round(square, 1), height) == (251.0, 40.4, 206.1, 92.0) and square <= bed < length and height <= P.PRINT_BED[2]
    assert "251.0 mm long and 40.4 mm thick over its combs" in ROW and "a square of 206.1 mm" in ROW
    assert "passes the gate" in ROW and "no other layout was searched" in ROW and "fails" not in ROW.split("**(C) The same bay")[1].split("**Not tried")[0]


def test_sheave_bearing_friction_and_fleet_figures_are_sourced_and_quoted():
    src = (ROOT / "cad" / "parameters.py").read_text()
    for cited in ("nsk.com/engineering/mf63zzmc5-apn.html", "read 2026-11-22", "Friction is between around 3% and 5% per sheave", "maximum fleet angle is 5° for a grooved drum"):
        assert cited in src, cited
    assert "as reported, not quoted" in src and "caged" not in src and "caged" not in ROW and "cut short" in ROW  # how far the NSK read goes
    assert (P.MF63ZZ_DYNAMIC_N, P.MF63ZZ_STATIC_N, P.SHEAVE_FRICTION, P.FLEET_ANGLE_MAX_DEG) == (230.0, 74.0, (0.03, 0.05), {"grooved": 5.0, "ungrooved": 3.0})
    assert P.WRIST_SHEAVE_ROOT_D == pytest.approx(P.ROPE_7X7_SHEAVE_RATIO_FLOOR * P.WRIST_TENDON_WIRE_DIAMETER) == 12.8
    assert f"{P.WRIST_SHEAVE_ROOT_D} mm at the root" in ROW and "16 times" in ROW
    assert "3 to 5 %" in ROW and "5° on a grooved drum and 3° on a plain one" in ROW and "HTTP 429" in ROW
    for joint in P.WRIST_SERVO_JOINTS:  # the friction figure is in the load model, on the rope with the most sheaves
        n = L.wrist_sheaves(joint)
        assert G.with_sheaves(joint, n) == pytest.approx((L.wrist_load(joint).sf_stall, L.wrist_load(joint).sf_cont))
        assert G.with_sheaves(joint, 0)[1] == pytest.approx(L.wrist_load(joint).sf_cont / (1 - max(P.SHEAVE_FRICTION)) ** n)


def test_decisions_m22_is_closed_and_says_what_the_bay_changed():
    """The wrist is routed: the docs say so in every place a builder reads, and M22's account of what option (C)
    changed is the manifest's, the load model's and the BOM's."""
    import csv

    assert "**closed: option (C) is built**" in ROW and "`UNROUTED_JOINTS` is empty" in ROW and P.UNROUTED_JOINTS == ()
    assert "Neither of those two passed" in ROW and "commit c4d3e72" in ROW and "(A) failed, (B) failed on the bed alone, and **(C) passed and is built**" in ROW
    assert "grid, not a proof" in ROW and len(re.findall(r"an estimate", ROW)) >= 2 and "Not tried:" in ROW and "shells printed upright" in ROW
    with (ROOT / "stl" / "manifest.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    files, prints = len(rows), sum(int(r["qty"]) for r in rows)
    assert "53 files and 69 prints where there were 45 and 59" in ROW
    assert (files, prints) == (53 + 2, 69 + 1)  # E10 added roll_coil_floor (+1 file, +1 print); R5 split servo_spool into mirrored cw/ccw (+1 file, +0 prints)
    names = {r["part"]: int(r["qty"]) for r in rows}
    for part, qty in (("wrist_fork_palmar", 1), ("wrist_fork_dorsal", 1), ("wrist_yaw_bracket_radial", 1), ("wrist_yaw_bracket_ulnar", 1), ("wrist_sheave_single", 2), ("wrist_sheave_double", 2)):
        assert names[part] == qty and f"`{part}`" in ROW, part
    assert {n for n in names if n.startswith("forearm_shell")} == set(F.shell_pieces_names())
    # M22's own figure is the mass when the bay closed: decisions E10 has since reshaped the roll parts, so it is the
    # reviewed commit's, recorded above (test_recorded_history_matches_git checks the record against git)
    petg, before = CLOSED_PETG_G, BEFORE_PETG_G
    assert f"{petg:.1f} g where it was {before:.1f}" in ROW and before == pytest.approx(620.4, abs=0.05) and 40.0 < petg - before < 50.0
    old = BEFORE_PARTS
    assert len(old) == 45 and {n for n in names if n not in old} == {*F.shell_pieces_names(), *B.printed(), "roll_coil_floor", "servo_spool_cw", "servo_spool_ccw"}  # E10 roll_coil_floor; R5 mirrored servo spools
    bearings = sum(s.bearings for s in B.sheaves())
    assert bearings == 6 and "six more MF63ZZ (34 where 28)" in ROW
    lengths = sorted({round(s.dowel_length, 1) for s in B.sheaves()})
    assert lengths == [10.1, 10.8] and "two cut to 10.8 mm, two to 10.1 mm" in ROW
    for joint, was, now in (("wrist_pitch", (2.68, 1.34), (2.42, 1.21)), ("wrist_yaw", (4.44, 2.22), (4.21, 2.11))):
        w, bare = L.wrist_load(joint), L.wrist_load(joint, sheaves=0)
        assert (round(float(w.sf_stall), 2), round(float(w.sf_cont), 2)) == now and (round(float(bare.sf_stall), 2), round(float(bare.sf_cont), 2)) == was
    assert "fall to 2.42 / 1.21 and 4.21 / 2.11" in ROW
    assert [P.JOINT_BY_NAME[n].ratio for n in P.WRIST_SERVO_JOINTS] == [1.775, 3.1969]
    assert "M22 left the ratios of L3 and `firmware/config.h` unchanged (J17 was later updated 3.1970→3.1969 for deepened `EAR_Z0 = 20.0 mm`, `NEON-R5-2`)" in ROW
    # M22 left the firmware's table as it was; later audit R6 (NEON-R5-2) updated only J17's ratio
    # (3.197 -> 3.1969) for the deepened EAR_Z0 = 20.0 mm ear. Parse the joint table semantically
    # across both 12-field (firmware-app) and 13-field (cad-guide) layouts so cross-slice layout
    # changes merge cleanly while every joint ratio stays pinned to P.JOINT_BY_NAME (OPUS-R20-4).
    now = (ROOT / "firmware" / "config.h").read_text()
    _assert_config_ratios_match_parameters(now)
    opened = (ROOT / "docs" / "assembly.md").read_text().split("## 11. What is still open")[1]
    assert "four wrist ropes have no route" not in opened and "every rope's route to its spool, the four wrist ropes included" in opened
    for figure in ("0.32 mm from the shell", "0.34 mm from the palmar fork", "0.37 mm under the pitch servo's body", "0.35 mm from a fork's foot", "0.39 mm from the dorsal shell", "3.7° out of the groove's plane", "1.18 to 2.00"):
        assert figure in opened, figure
    readme = (ROOT / "README.md").read_text()
    assert "decisions M22" in readme and "calibration skips J16 and J17" not in readme and "as little as 0.02 mm" in readme


def test_recorded_history_matches_git():
    """The figures recorded above are git's at those commits. A shallow clone or an export has neither commit: skip."""
    import csv
    import hashlib
    import subprocess

    def show(rev: str, path: str) -> str | None:
        out = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=ROOT, capture_output=True, text=True, timeout=60)
        return out.stdout if out.returncode == 0 else None

    closed, was, config = show(CLOSED, "stl/manifest.csv"), show(BEFORE, "stl/manifest.csv"), show(BEFORE, "firmware/config.h")
    if None in (closed, was, config):
        pytest.skip(f"{CLOSED} or {BEFORE} is not in this clone")
    assert _manifest_petg_g(closed) == pytest.approx(CLOSED_PETG_G, abs=1e-4)
    assert _manifest_petg_g(was) == pytest.approx(BEFORE_PETG_G, abs=1e-4)
    assert {r["part"] for r in csv.DictReader(was.splitlines())} == BEFORE_PARTS
    assert hashlib.sha256(config.encode()).hexdigest() == BEFORE_CONFIG_SHA256
    # OPUS-R6-3 / OPUS-R20-4: prove semantically against git's BEFORE commit (10-field) that every
    # joint ratio in current firmware/config.h matches P.JOINT_BY_NAME and the ONLY ratio diff vs
    # BEFORE is J17's 3.197f -> 3.1969f EAR_Z0 update (merge-safe across 12- and 13-field layouts).
    before_ratios = _parse_config_joint_ratios(config, allowed_fields=(10,))
    now_ratios = _assert_config_ratios_match_parameters((ROOT / "firmware" / "config.h").read_text())
    ratio_diffs = {name: (before_ratios[name][1], now_ratios[name][1]) for name in before_ratios if before_ratios[name] != now_ratios[name]}
    assert ratio_diffs == {"wrist_yaw": ("3.197f", "3.1969f")}, ratio_diffs


def test_config_ratio_parser_is_merge_safe_across_12_and_13_field_layouts():
    """OPUS-R20-4 / OPUS-R21-1: Semantic joint-ratio parser is strictly layout-independent across
    both 12-field (firmware-app, no coupled column) and 13-field (cad-guide, with coupled column)
    firmware/config.h layouts, passing on either on-disk layout with J17 = 3.1969f while rejecting
    a stale J17 = 3.197f ratio in BOTH layouts."""
    head_cfg = (ROOT / "firmware" / "config.h").read_text()
    _assert_config_ratios_match_parameters(head_cfg)

    m_tbl = re.search(r"static const JointConfig JOINTS\[[^\]]*\]\s*=\s*\{(.*?)\n\};", head_cfg, re.S)
    assert m_tbl, "firmware/config.h missing JOINTS[] table"
    head_rows = re.findall(r"\{([^{}]+)\}", m_tbl.group(1))
    field_counts = {len([f.strip() for f in r.split(",")]) for r in head_rows}
    assert field_counts in ({12}, {13}), f"unexpected on-disk JointConfig field counts: {field_counts}"
    on_disk_fields = next(iter(field_counts))

    if on_disk_fields == 13:
        cfg_13 = head_cfg
        sim_12_lines = []
        for ln in head_cfg.splitlines():
            if "uint8_t coupled;" in ln:
                continue
            m_row = re.match(r'^(\s*\{)([^{}]+)(\},?)$', ln)
            if m_row and '"J' in m_row.group(2):
                parts = [f.strip() for f in m_row.group(2).split(",")]
                assert len(parts) == 13
                parts.pop(10)
                ln = f"{m_row.group(1)}{', '.join(parts)}{m_row.group(3)}"
            sim_12_lines.append(ln)
        cfg_12 = "\n".join(sim_12_lines) + "\n"
    else:
        cfg_12 = head_cfg
        sim_13_lines = []
        for ln in head_cfg.splitlines():
            if re.match(r"^\s*float cross;", ln):
                sim_13_lines.append("  uint8_t coupled;  // 1: PIP drives DIP, 2: thumb MCP drives IP, 0: none")
            m_row = re.match(r'^(\s*\{)([^{}]+)(\},?)$', ln)
            if m_row and '"J' in m_row.group(2):
                parts = [f.strip() for f in m_row.group(2).split(",")]
                assert len(parts) == 12
                jname = parts[1].strip('"')
                coupled = "1" if jname.endswith("_pip_flex") else ("2" if jname == "thumb_mcp_flex" else "0")
                parts.insert(10, coupled)
                ln = f"{m_row.group(1)}{', '.join(parts)}{m_row.group(3)}"
            sim_13_lines.append(ln)
        cfg_13 = "\n".join(sim_13_lines) + "\n"

    # Both layouts must parse strictly at their own field count and pass ratio parity
    assert _parse_config_joint_ratios(cfg_12, allowed_fields=(12,))["wrist_yaw"] == ("J17", "3.1969f")
    assert _parse_config_joint_ratios(cfg_13, allowed_fields=(13,))["wrist_yaw"] == ("J17", "3.1969f")
    for cfg in (cfg_12, cfg_13):
        parsed = _assert_config_ratios_match_parameters(cfg)
        assert parsed["wrist_yaw"] == ("J17", "3.1969f")

    # Mutating J17 to stale 3.197f must fail in BOTH 12-field and 13-field layouts
    stale_lit = "3.197f"
    for cfg in (cfg_12, cfg_13):
        mutated = re.sub(r'("J17",\s*"wrist_yaw",[^}]+?)\b3\.1969f\b', rf"\g<1>{stale_lit}", cfg, count=1)
        assert mutated != cfg
        with pytest.raises(AssertionError, match=r"J17 wrist_yaw ratio literal '3\.197f' != live '3\.1969f'"):
            _assert_config_ratios_match_parameters(mutated)
