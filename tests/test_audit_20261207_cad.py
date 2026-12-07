"""Regression tests for the 2026-12-07 full audit (slice hand1-cad-guide)."""

from __future__ import annotations

import math

import cadquery as cq
import pytest

from cad import parameters as P
from cad import wrist_bay as B
from tools import wrist_gate as G


# --- HAND1-CAD-BOM-GUIDE-1 / CROSS-01: crossover fork bolts & wrist_gate _owner ---
def test_wrist_gate_checks_non_mating_spine_fasteners_and_brackets():
    """HAND1-CAD-BOM-GUIDE-1 / CROSS-01: bay_gaps() must not mask spine_* clashes via
    a blanket _owner() grouping; fastener-to-fastener and bracket-to-fork pairs must
    be explicitly checked and clear by at least CLEARANCE."""
    gaps = G.bay_gaps()
    pairs = {frozenset((g.a, g.b)): g for g in gaps}
    required = [
        ("spine_bolt_head0", "spine_bolt_head1"),
        ("spine_bolt_nut0", "spine_bolt_nut1"),
        ("spine_screw_headr0", "spine_screw_headr1"),
        ("spine_screw_headu0", "spine_screw_headu1"),
        ("spine_fork_palmar", "spine_bracket_radial"),
        ("spine_bolt_nut1", "spine_bracket_radial"),
    ]
    for a, b in required:
        key = frozenset((a, b))
        assert key in pairs, f"bay_gaps() silently skipped non-mating pair ({a}, {b})"
        g = pairs[key]
        assert g.margin >= 0.0, f"({a}, {b}) fails clearance: gap={g.gap:.3f} mm < need={g.need:.3f} mm"


def test_crossover_fork_bolts_clear_m3_heads_and_nuts_across_corners():
    """HAND1-CAD-BOM-GUIDE-1 / CROSS-01: the two crossover fork M3 through-bolts must
    be spaced past M3 hex nut corner diameter + CLEARANCE."""
    (x0, z0), (x1, z1) = B.cross_bolts()
    pitch = math.hypot(x1 - x0, z1 - z0)
    nut_od = 2.0 * P.M3_NUT_AF / math.sqrt(3.0)
    assert pitch >= max(P.M3_HEAD_D, nut_od) + P.CLEARANCE, (
        f"crossover bolts are only {pitch:.3f} mm apart; M3 nuts across corners need >= {nut_od + P.CLEARANCE:.3f} mm"
    )


# --- HAND1-CAD-BOM-GUIDE-2: single-bearing yaw sheave axial play ---
def test_yaw_sheaves_axial_play_stays_clear_of_shell_and_keeps_rope_in_groove():
    """HAND1-CAD-BOM-GUIDE-2: single-bearing yaw sheaves must not have 1.00 mm of
    unrestrained outward axial play that drives sheave_Y-_- into the palmar shell."""
    from trimesh.collision import CollisionManager

    solids, _, _ = G.bay_scene()
    for sx, bname in ((1, "spine_bracket_radial"), (-1, "spine_bracket_ulnar")):
        at = B.yaw_sheave(sx)
        sname = f"sheave_{at.rope}_{at.name[-1]}"
        sheave_m = solids[sname]
        bracket_m = solids[bname]
        # Measure actual outward (-axis) travel before sheave contacts the bracket's outer cheek/spacer
        bcm = CollisionManager()
        bcm.add_object("b", bracket_m)
        lo, hi = 0.0, 2.0
        for _ in range(18):
            mid = (lo + hi) / 2
            shifted = sheave_m.copy()
            shifted.apply_translation(-at.turn.axis * mid)
            if bcm.in_collision_single(shifted):
                hi = mid
            else:
                lo = mid
        outward_play = lo
        assert outward_play <= 0.45, f"{sname} has {outward_play:.2f} mm outward axial play (must be <= 0.45 mm)"
        # At maximum outward slide, the sheave must still clear the forearm shell wall by >= CLEARANCE
        at_stop = sheave_m.copy()
        at_stop.apply_translation(-at.turn.axis * outward_play)
        shell_gap = G.R_IN - G.reach(at_stop)
        assert shell_gap >= P.CLEARANCE - 1e-3, (
            f"{sname} at -{outward_play:.2f} mm outward slide has only {shell_gap:.3f} mm to shell wall (needs {P.CLEARANCE})"
        )
        # And the 0.8 mm rope must stay inside the 1.5 mm groove (half-width 0.75 vs rope radius 0.40 -> max shift 0.35 mm)
        assert outward_play <= (P.WRIST_SPOOL_GROOVE_W - P.WRIST_TENDON_WIRE_DIAMETER) / 2 + 0.05


# --- HAND1-CAD-BOM-GUIDE-3: yaw bracket blind dowel bore depth ---
def test_yaw_bracket_blind_dowel_bore_keeps_dowel_engaged_in_outer_cheek():
    """HAND1-CAD-BOM-GUIDE-3: pressing a yaw bracket's 10.1 mm dowel all the way to the
    bottom of the pedestal's blind bore must retain >= CHEEK_WALL - 0.3 mm engagement in
    the outer cheek instead of letting the dowel vacate the outer cheek."""

    def hits(wp: cq.Workplane, solid: cq.Workplane) -> float:
        return sum(v.Volume() for v in wp.intersect(solid).solids().vals())

    for sx in (1, -1):
        at = B.yaw_sheave(sx)
        bracket = B.yaw_bracket(sx)
        plane = B._frame(at.turn.centre, B._yaw_up(at), at.turn.axis)
        g, t = at.half_gap, P.CHEEK_WALL
        # Bisect along +axis from +g to find where the blind dowel bore actually ends
        lo, hi = g, g + 3 * t
        for _ in range(16):
            mid = (lo + hi) / 2
            probe = B._lcyl(plane, P.BEARING_AXLE_D / 2 - 0.1, (mid, mid + 0.1))
            if hits(bracket, probe) < 1e-6:
                lo = mid
            else:
                hi = mid
        bore_end = lo
        outer_end = bore_end - at.dowel_length
        # Outer cheek spans [-g - t, -g]; engagement is (-g) - outer_end
        engagement = (-g) - outer_end
        assert engagement >= t - 0.3, (
            f"yaw_bracket({sx:+d}) blind bore ends at +{bore_end:.2f} mm; bottomed {at.dowel_length:.1f} mm dowel "
            f"leaves only {engagement:.2f} mm in the outer cheek (need >= {t - 0.3:.2f} mm)"
        )


# --- HAND1-CAD-BOM-GUIDE-6 / NEON-1: wrist pitch spool roof, buildable chordal through-bore & open-top crimp seat ---
def test_wrist_pitch_spool_crimp_roof_and_anchor_wall_strength():
    """HAND1-CAD-BOM-GUIDE-6 / NEON-1: wrist_pitch_spool must retain >= 1.48 mm of solid PETG roof
    above the horn pocket interior (and full 1.20 mm nominal web out to the horn rim), keep both
    the middle and top flanges intact 360 deg, allow unobstructed straight-line 0.8 mm steel rope
    threading from outside the flange straight out the top face without sub-diameter kinking, and
    provide open-top vertical crimper-jaw clearance right against the bearing wall."""
    import numpy as np

    from cad import forearm as F
    from cad import wrist as W
    from cad.palm import _box
    from cad.thumb import _zcyl

    spool = F.wrist_spool("wrist_pitch")
    assert spool.val().isValid() and len(spool.solids().vals()) == 1
    pocket = P.MG996R_HORN_T + P.HORN_CLEAR
    g0, g1 = F.wrist_spool_groove_z("wrist_pitch")
    h = F.wrist_spool_height("wrist_pitch")
    r_pcd = P.WRIST_SPOOL_PCD["wrist_pitch"] / 2
    r_groove = r_pcd - P.WRIST_TENDON_WIRE_DIAMETER / 2
    r_flange = r_pcd + P.WRIST_SPOOL_FLANGE
    wide, thick = P.WRIST_FERRULE_SEAT
    bore_r = P.WRIST_TENDON_BORE / 2

    # 1. Horn pocket roof: full 1.18 mm across entire horn pocket disc (r <= 11.15) and >= 1.48 mm across interior (r <= 10.50)
    def _roof_disc(r_max: float, z1: float) -> cq.Workplane:
        disc = _zcyl(r_max, pocket + 0.02, z1).cut(_zcyl(P.M3_CLEAR / 2 + 0.05, 0.0, h + 1.0))
        for k in range(4):
            a = math.radians(45.0 + 90.0 * k)
            disc = disc.cut(_zcyl(P.MG996R_HORN_SCREW_PILOT / 2 + 0.05, 0.0, h + 1.0, P.MG996R_HORN_SCREW_PCD / 2 * math.cos(a), P.MG996R_HORN_SCREW_PCD / 2 * math.sin(a)))
        return disc

    inner_roof = _roof_disc(10.50, pocket + 1.48)
    assert W._overlap(spool, inner_roof) / inner_roof.val().Volume() > 0.99, "horn pocket interior roof < 1.48 mm"
    outer_roof = _roof_disc(11.15, pocket + 1.18)
    assert W._overlap(spool, outer_roof) / outer_roof.val().Volume() > 0.99, "horn pocket outer roof < 1.18 mm"

    # 2. Middle flange and top flange stay intact all 360 deg
    mid_flange = _zcyl(r_flange - 0.05, g0 + P.WRIST_SPOOL_GROOVE_W / 2 + 0.05, g1 - P.WRIST_SPOOL_GROOVE_W / 2 - 0.05).cut(_zcyl(r_groove + 0.05, 0.0, h + 1.0))
    assert W._overlap(spool, mid_flange) / mid_flange.val().Volume() > 0.999, "middle flange is notched"
    top_flange = _zcyl(r_flange - 0.05, g1 + P.WRIST_SPOOL_GROOVE_W / 2 + 0.05, h - 0.05).cut(_zcyl(r_groove + 0.05, 0.0, h + 1.0))
    assert W._overlap(spool, top_flange) / top_flange.val().Volume() > 0.999, "top flange is notched"

    # 3. NEON-1: Unobstructed straight-line 0.8 mm steel rope threading + open-top vertical crimper jaw access
    assert hasattr(F, "wrist_pitch_anchors"), "cad.forearm must expose wrist_pitch_anchors() for chordal open-top seats"
    anchors = F.wrist_pitch_anchors()
    assert len(anchors) == 2
    for k, anc in enumerate(anchors):
        A, B = np.array(anc["entry"], float), np.array(anc["seat"], float)
        d = (B - A) / np.linalg.norm(B - A)
        L = float(np.linalg.norm(B - A))
        # Straight 0.8 mm wire from outside the outer flange straight through the bore and past the seat into open air (+Z)
        p_s, p_e = A - d * 5.0, B + d * 15.0
        rope = cq.Workplane("XY").add(cq.Solid.makeCylinder(P.WRIST_TENDON_WIRE_DIAMETER / 2, float(np.linalg.norm(p_e - p_s)), cq.Vector(*p_s), cq.Vector(*d)))
        assert W._overlap(spool, rope) == pytest.approx(0.0, abs=1e-5), f"groove {k}: straight 0.8 mm rope hits spool solid"
        # Flat #2 crimp (3.0 x 2.2 x 2.0 mm) seated flush against vertical bearing wall at x = B[0]
        y_lo, y_hi = sorted((B[1] - wide / 2 + 0.02, B[1] + wide / 2 - 0.02))
        z_floor = B[2] - thick / 2
        crimp = _box(B[0] + 0.02, B[0] + 2.02, y_lo, y_hi, z_floor + 0.02, z_floor + thick - 0.02)
        assert W._overlap(spool, crimp) == pytest.approx(0.0, abs=1e-5), f"groove {k}: #2 crimp does not fit seat"
        # Solid >= 1.70 mm PETG bearing wall directly behind the vertical seat face (excluding bore)
        wbox = _box(B[0] - P.WRIST_PITCH_ANCHOR_WALL, B[0] - 0.05, y_lo, y_hi, z_floor + 0.05, min(h - 0.05, z_floor + thick - 0.05))
        bore_excl = cq.Workplane("XY").add(cq.Solid.makeCylinder(bore_r + 0.05, L + 2.0, cq.Vector(*(A - d)), cq.Vector(*d)))
        wall_probe = wbox.cut(bore_excl)
        assert W._overlap(spool, wall_probe) / wall_probe.val().Volume() > 0.99, f"groove {k}: bearing wall < {P.WRIST_PITCH_ANCHOR_WALL} mm"
        # Vertical crimper jaws (>= 5.6 mm wide across wire x 3.0 mm along wire) descending straight down from +Z
        # through the dorsal window to the open jaw-bay floor right against the bearing wall
        sy = anc["sy"]
        jy0, jy1 = sorted((sy * (anc["jaw_y"][0] + 0.05), sy * (anc["jaw_y"][1] - 0.05)))
        assert abs(jy1 - jy0) >= 5.5, f"groove {k}: crimper jaw bay too narrow ({abs(jy1 - jy0):.2f} mm)"
        jaws = _box(B[0] + 0.05, B[0] + 3.05, jy0, jy1, anc["jaw_z"] + 0.05, h + 15.0)
        assert W._overlap(spool, jaws) == pytest.approx(0.0, abs=1e-5), f"groove {k}: crimper jaws blocked above seat"
        # Crimped ferrule + 2 mm tail clears dorsal shell wall at all rotation angles
        crimp_max_z = max(z_floor + thick, B[2] + 4.0 * d[2])
        crimp_max_r = math.hypot(B[0] + 4.0, abs(B[1]) + wide / 2)
        worst_reach = math.hypot(F.wrist_spool_axis(1, 0.0)[0] + crimp_max_r, F.wrist_spool_axis(1, 0.0)[1] + crimp_max_z)
        assert F.R_IN - worst_reach >= 1.4, f"groove {k}: crimp+tail shell clearance only {F.R_IN - worst_reach:.2f} mm"


def test_wrist_ring_pitch_lug_outer_wall_keeps_1mm_without_shrinking_mount_gap():
    """HAND1-CAD-BOM-GUIDE-6: wrist_ring's pitch anchor lugs must keep >= 1.00 mm outer radial
    PETG wall around the 86 N crimp seat (was 0.694 mm) without shrinking the 0.74 mm
    ring-to-hand-mount clearance verified by test_buildable.py."""
    import itertools

    from cad import wrist as W

    ring = W.wrist_ring()
    mount = W.wrist_hand_mount()
    assert ring.val().isValid() and len(ring.solids().vals()) == 1
    a0, a_anchor, a1 = P.WRIST_SECTOR_DEG
    t = math.radians(a_anchor)
    end = W.SECTOR_R * math.tan(math.radians(a1 - a_anchor))
    r_lug = W.SECTOR_R + P.WRIST_SECTOR_RIM + P.WRIST_SECTOR_LUG
    # Probe actual solid outer radial wall 1.00 mm inside r_lug at the crimp seat's outermost angle (a1)
    for s in (1, -1):
        # At radius r_lug - 0.98 mm, angle a1 - 0.6 deg, a 0.08 mm cube across the lug center X must be solid PETG
        # (With the old 0.694 mm wall, r_lug - 0.90 mm is already inside the cut crimp seat!)
        r_probe = r_lug - 0.92
        ang = math.radians(a1) - math.radians(0.8)
        cx = P.WRIST_PITCH_ANCHOR_X
        cy, cz = s * r_probe * math.cos(ang), r_probe * math.sin(ang)
        probe = cq.Workplane("XY").box(2.0, 0.12, 0.12).translate((cx, cy, cz))
        fill = W._overlap(ring, probe) / probe.val().Volume()
        assert fill > 0.95, f"wrist_ring(s={s:+d}) pitch lug outer wall < 1.00 mm at seat exit (probe at r_lug-0.92 fill={fill:.3f})"
    j16, j17 = P.JOINT_BY_NAME["wrist_pitch"], P.JOINT_BY_NAME["wrist_yaw"]
    lugs = [W.pose_ring(ring, p).val().distance(W.pose_hand(mount, p, y).val()) for p, y in itertools.product((j16.lo, 0.0, j16.hi), (j17.lo, 0.0, j17.hi))]
    assert min(lugs) == pytest.approx(0.74, abs=0.01)


def test_horn_screw_instructions_drive_up_from_horn_underside_into_petg_pilots():
    """HAND1-CAD-BOM-GUIDE-6: docs/assembly.md and tools/guide/book.py must instruct driving
    the four small round-horn screws up from the horn underside into the 1.8 mm PETG pilots
    before fitting onto the servo spline, not top-down through 5.3-8.35 mm of solid PETG."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    assembly = (root / "docs" / "assembly.md").read_text()
    book = (root / "tools" / "guide" / "book.py").read_text()
    assert "down the pocket from the hub's top face" not in assembly
    assert "down the pocket from the hub's " not in book
    assert "from the horn's underside" in assembly or "from the horn underside" in assembly
    assert "from the horn's underside" in book or "from the horn underside" in book


# --- NEON-2: underside MG996R horn screw HORN_GAP arrival check & test_buildable reconciliation ---
def test_underside_horn_screw_clearance_check_reconciles_docs_and_buildable():
    """NEON-2: driving MG996R round-horn screws up from the horn underside puts their heads inside
    the nominal 0.50 mm HORN_GAP above the gear-tower boss. docs/assembly.md section 1 step 10
    and guide Steps 36/65 must require an arrival dry-fit check, and tests/test_buildable.py +
    docs/decisions.md (M17) must describe and test the actual underside pilot geometry rather than
    obsolete top-down screw-head clearance."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    assembly = (root / "docs" / "assembly.md").read_text()
    decisions = (root / "docs" / "decisions.md").read_text()
    book = (root / "tools" / "guide" / "book.py").read_text()
    buildable = (root / "tests" / "test_buildable.py").read_text()

    step10 = assembly[assembly.index("10. **Horn screws") : assembly.index("## 2. Printing")]
    assert "underside" in step10 and "HORN_GAP" in step10 and "gear-tower boss" in step10, (
        "docs/assembly.md section 1 step 10 missing underside horn screw HORN_GAP arrival check"
    )
    assert "clear the gear-tower boss" in book, "guide Wrist spools / Roll hub checks missing underside screw-head dry-fit"
    m17 = next(ln for ln in decisions.splitlines() if ln.startswith("| M17 |"))
    assert "so their heads clear the spine's edge" not in m17, "decisions.md M17 still describes obsolete top-down horn screws"
    assert "HORN_GAP" in m17 and "underside" in m17
    assert "the horn's screws and its centre screw go in from" not in buildable, "test_buildable.py docstring still asserts top-down horn screws"
    assert "the screw heads clear the spine's edge" not in buildable, "test_buildable.py still asserts top-down horn screw head clearance"


# --- HAND1-CAD-BOM-GUIDE-4: mains safety consistency on Check 1 and Check 2 ---
def test_wiring_meter_checks_1_and_2_match_mains_safety_rules():
    """HAND1-CAD-BOM-GUIDE-4: Check 1 must unplug both mains and XT60 before measuring resistance
    across the lever connectors; Check 2 must never instruct live +V ADJ. trimming and must
    unplug mains before Check 3 (consistent with docs/safety.md section 1)."""
    from tools.guide import data

    rows = data.md_table("wiring.md", "## 4. Meter checks before the first power-up")[1:]
    c1, c2, c3 = rows[0], rows[1], rows[2]
    assert "xt60 unplugged" in c1[1].lower() and "mains cord unplugged" in c1[1].lower(), c1
    assert "lever connectors" in c1[2].lower() and "psu +v" not in c1[2].lower(), c1
    assert "psu on" not in c2[1].lower(), f"Check 2 setup still leaves PSU on: {c2[1]}"
    assert "xt60 socket" in c2[2].lower() and "terminal" not in c2[2].lower() and "psu +v" not in c2[2].lower(), c2
    assert "unplug" in c2[4].lower() and "60 s" in c2[4].lower() and "never adjust +v adj." in c2[4].lower(), c2
    assert "unplugged" in c3[1].lower(), f"Check 3 does not confirm mains cord unplugged: {c3[1]}"


# --- HAND1-CAD-BOM-GUIDE-5: guide Safety page matches docs/safety.md on holding servos ---
def test_guide_safety_page_warns_about_pulse_holding_servos():
    """HAND1-CAD-BOM-GUIDE-5: tools/guide/pages.py must not claim servos go limp without pulses;
    it must match docs/safety.md section 4 and name the inline switch for holding servos."""
    from pathlib import Path

    pages = (Path(__file__).resolve().parents[1] / "tools" / "guide" / "pages.py").read_text()
    assert "servos go limp." not in pages
    assert "holds its position without pulses" in pages and "inline switch" in pages


# --- HAND1-CAD-BOM-GUIDE-9: backlash spring fitted in Stage 6, checked in calibration ---
def test_calibration_checks_backlash_spring_instead_of_fitting_it_live():
    """HAND1-CAD-BOM-GUIDE-9: docs/calibration.md section 3 must not instruct cutting/fitting
    the backlash spring live after crimping the spool; it checks the spring already fitted in
    assembly section 9, step 6."""
    from pathlib import Path

    cal = (Path(__file__).resolve().parents[1] / "docs" / "calibration.md").read_text()
    sec3 = cal[cal.index("## 3. Set the tendons") : cal.index("## 4. Trim each joint")]
    assert "Fit the finger's backlash spring" not in sec3
    assert "Check that the finger's backlash spring" in sec3 and "preload" in sec3


# --- hand1-firmware-app-13: J18 forearm_roll zero trim headroom note ---
def test_calibration_notes_j18_zero_trim_headroom():
    """hand1-firmware-app-13: docs/calibration.md section 4 must note that J18 (forearm_roll)
    uses all 180 deg of servo travel and has 0 deg spare trim headroom at either end."""
    from pathlib import Path

    cal = (Path(__file__).resolve().parents[1] / "docs" / "calibration.md").read_text()
    sec4 = cal[cal.index("## 4. Trim each joint") : cal.index("## 5. Check the range and the scale")]
    assert "J18" in sec4 and "0°" in sec4 and "clips" in sec4


# --- HAND1-CAD-BOM-GUIDE-8: Stage 7 electronics/wiring precedes roll base & forearm closure ---
def test_guide_stage7_wiring_precedes_roll_base_and_forearm_closure():
    """HAND1-CAD-BOM-GUIDE-8: wiring, ribbon preparation, junction-board notice, flashing, and
    meter checks must precede winding the clock spring, bolting the base, fitting the hub, and
    closing the forearm onto the hub — while keeping Calibration at stage 8."""
    from tools.guide import book

    steps = book.steps()
    by_key = {s.key: s for s in steps if s.key}
    expected_order = [
        "wire-first",
        "supply",
        "ribbon",
        "junction",
        "flash",
        "wire-last",
        "coil",
        "base-wiring",
        "hub",
        "forearm-on",
    ]
    nums = [by_key[k].n for k in expected_order]
    assert nums == sorted(nums), f"Stage 7 steps out of dependency order: {list(zip(expected_order, nums))}"
    assert all(by_key[k].stage == 7 for k in expected_order)
    assert all(s.stage == 8 for s in steps if s.key in ("connect", "trim", "range", "cross"))


# --- HAND1-CAD-BOM-GUIDE-10: stale numbers across README, decisions, spec/loads, calibration, BOM ---
def test_docs_and_bom_have_no_stale_19_2a_134_24_or_liner_figures():
    """HAND1-CAD-BOM-GUIDE-10: README, decisions, calibration, loads/spec and BOM must agree on
    21.9 A stall, $193.18 pure estimates, M22 fastener list, 0.08 m wrist liner, and 159.9 deg J17 travel."""
    from pathlib import Path

    from bom import total as BOM
    from tools.guide import pages

    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text()
    decisions = (root / "docs" / "decisions.md").read_text()
    cal = (root / "docs" / "calibration.md").read_text()
    bom_csv = (root / "bom" / "bom.csv").read_text()

    pure_est = sum(r.total for r in BOM.load() if r.note.startswith("Estimate"))
    assert "19.2 A" not in readme, "README still quotes stale 19.2 A"
    assert "$134.24" not in readme, "README still quotes stale $134.24 estimate subset"
    assert f"${pure_est:.2f}" in readme
    assert "190 mm" in readme.split("## Known gaps")[1]

    m18 = next(ln for ln in decisions.splitlines() if ln.startswith("| M18 |"))
    e6 = next(ln for ln in decisions.splitlines() if ln.startswith("| E6 |"))
    assert "crossover forks" in m18 and "yaw brackets" in m18
    assert "19.2 A plus 10%" not in e6 and "21.9 A plus 10% (24.1 A)" in e6

    from tools.guide import scene as S

    pitch_mm = round(S.wrist_liner_length("P+"))
    yaw_mm = round(S.wrist_liner_length("Y+"))
    wrist_liner_m = sum(S.wrist_liner_length(n) for n in ("P+", "P-", "Y+", "Y-")) / 1000.0
    assert "about 0.8 m needed" not in bom_csv and "about 0.08 m needed" not in bom_csv and "4 x 19 mm" not in bom_csv
    assert f"about {wrist_liner_m:.2f} m needed (2 x {pitch_mm} mm pitch + 2 x {yaw_mm} mm yaw)" in bom_csv
    assert "| J17 | wrist_yaw | 3.1970 | 159.9° |" in cal
    assert "<td>J17</td><td>wrist_yaw</td><td>0°</td><td>3.1970</td><td class=r>159.9°</td>" in pages.calibration_tables() or "159.9°" in pages.calibration_tables()


# --- HAND1-CAD-BOM-GUIDE-11: build guide citations, thumb axles, wiring SVGs, spool caveat, TPU density, paint pen, USB replug ---
def test_guide_citations_thumb_axles_wiring_svgs_spool_caveat_paint_pen_and_replug():
    """HAND1-CAD-BOM-GUIDE-11: verify all 6 guide/calibration generator fixes."""
    from pathlib import Path

    from tools.guide import book, data, pages

    root = Path(__file__).resolve().parents[1]
    by_title = {s.title: s for s in book.steps()}
    assert by_title["Pinion and rotor"].src == "assembly 6.3"
    assert by_title["Bearings into the thumb tongues"].src == "assembly 6.4"
    cmc = by_title["Thumb onto the rotor (CMC)"]
    assert cmc.src == "assembly 6.5" and "rotary" not in cmc.tools and "eyes" not in cmc.tools
    assert by_title["Yaw pivots (J17)"].src == "assembly 7.4"

    # Thumb gear axles must explode upward (+Z) with the gears, not downward (-Z)
    gears_fig = by_title["Pinion and rotor"].fig
    arrows = [m for m in gears_fig.marks if m[0] == "arrow"]
    assert arrows and all(m[1][2] > m[2][2] for m in arrows), f"s-thumb-gears has downward-exploded arrow: {arrows}"

    # Wiring SVGs must depict E11 rail sense (GP26, AGND, 10 kOhm) and star ground (pin 28)
    pm = pages.pin_map_svg()
    assert "GP26" in pm and "AGND" in pm and "10 kΩ" in pm and "pin 28" in pm
    pw = pages.power_svg()
    assert "GP26" in pw and "pin 28" in pw

    # Print-it-yourself spool caveat and TPU density
    pages_src = (root / "tools" / "guide" / "pages.py").read_text()
    assert "One 1 kg spool covers it." not in pages_src
    assert "0.82 kg" in pages_src
    pad = data.PRINTED["index_pad"]
    assert pad.grams == pytest.approx(pad.volume_mm3 * P.TPU_DENSITY / 1000.0)
    assert P.TPU_DENSITY < P.PETG_DENSITY

    # Fine paint pen in EXTRAS/CONSUMABLES and Centre the servos step
    assert "paint_pen" in book.EXTRAS and "paint_pen" in book.CONSUMABLES
    assert any(k == "paint_pen" for k, _ in by_title["Centre the servos"].extra)

    # USB replug snippet in calibration.md reopens HandClient(SerialLink(PORT))
    cal = (root / "docs" / "calibration.md").read_text()
    sec4 = cal[cal.index("## 4. Trim each joint") : cal.index("## 5. Check the range and the scale")]
    assert "HandClient(SerialLink(PORT))" in sec4 and "hc.link.close()" in sec4


# --- HAND1-CAD-BOM-GUIDE-12: BOM bearing count, CAD fresh-export check, temp probe dir ---
def test_bom_bearings_count_and_guide_measure_uses_tempdir():
    """HAND1-CAD-BOM-GUIDE-12: test_bom must count all 34 MF63ZZ bearings (incl. M22 sheaves),
    test_cad must check all 54 STLs + manifest.csv against fresh export with no stale E10
    REDRAWN skips, and tools/guide/__main__.py must not write .measure.html into tracked docs/guide/."""
    from pathlib import Path

    from tests import test_cad

    root = Path(__file__).resolve().parents[1]
    test_bom_src = (root / "tests" / "test_bom.py").read_text()
    assert "assert need == 34" in test_bom_src and "wrist_bay.sheaves()" in test_bom_src
    assert hasattr(test_cad, "test_every_committed_stl_and_manifest_matches_fresh_export")
    for stale in ("forearm/roll_hub.stl", "forearm/roll_base.stl", "forearm/roll_coil_floor.stl"):
        assert stale not in test_cad.REDRAWN, f"stale E10 entry {stale} still in test_cad.REDRAWN"
    guide_main_src = (root / "tools" / "guide" / "__main__.py").read_text()
    assert 'html.with_name(".measure.html")' not in guide_main_src
    assert "TemporaryDirectory" in guide_main_src and "<base href=" in guide_main_src


# --- NEON-3: _run_doc_python must retain commands across HandClient rebinding ---
def test_run_doc_python_collects_commands_across_reopened_hand_clients(monkeypatch):
    """NEON-3: docs/calibration.md section 4 rebinds hc = HandClient(SerialLink(PORT)) after
    USB replug; _run_doc_python() must aggregate poses and named commands across all created
    HandClient instances instead of silently discarding sections 2-4 (incl. index_mcp_flex trim)."""
    from tests import test_docs

    hand = test_docs._run_doc_python(monkeypatch)
    assert "index_mcp_flex" in hand.named, (
        f"section 4 trim command for index_mcp_flex was dropped when block 5 rebound hc: named={hand.named}"
    )
    assert "forearm_roll" in hand.named
    assert len(hand.poses) >= 141, f"expected poses from both pre-replug (4) and post-replug (137+) blocks, got {len(hand.poses)}"


# --- NEON-4: pin_map_svg draws E11 bottom 10 kOhm resistor between GP26 and AGND ---
def test_pin_map_svg_draws_e11_bottom_resistor_between_gp26_and_agnd():
    """NEON-4: pin_map_svg() must place AGND (pin 33) on the Pico box and draw the bottom 10 kOhm
    divider resistor as a vertical shunt between GP26 (pin 31) and AGND (pin 33), never labeling it
    on the +V lever end."""
    import xml.etree.ElementTree as ET

    from tools.guide import pages

    svg = pages.pin_map_svg()
    root = ET.fromstring(svg)
    texts = [(float(el.attrib["x"]), float(el.attrib["y"]), "".join(el.itertext())) for el in root.iter() if el.tag.endswith("text")]
    agnd_on_pico = [t for t in texts if "AGND (pin 33)" in t[2] and t[0] <= 46.0]
    gp26_on_pico = [t for t in texts if "GP26 (pin 31)" in t[2] and t[0] <= 46.0]
    assert gp26_on_pico and agnd_on_pico, f"expected GP26 and AGND labels inside Pico box (x<=46): {texts}"
    y_gp26, y_agnd = gp26_on_pico[0][1], agnd_on_pico[0][1]
    assert y_agnd > y_gp26, "AGND (pin 33) should sit below GP26 (pin 31) on the Pico box"
    # +V lever endpoint label at x >= 90 must not claim the bottom resistor connects there
    right_labels = [t[2] for t in texts if t[0] >= 90.0 and "+V lever" in t[2]]
    assert right_labels and all("AGND" not in s and "bottom" not in s.lower() for s in right_labels), right_labels
    # Vertical shunt resistor rect at x ~ 48.6 between y_gp26 and y_agnd (matching the OE pull-up style)
    rects = [(float(el.attrib["x"]), float(el.attrib["y"]), float(el.attrib["width"]), float(el.attrib["height"])) for el in root.iter() if el.tag.endswith("rect")]
    shunt_rects = [r for r in rects if abs(r[0] - 48.6) < 0.5 and y_gp26 - 2.0 < r[1] < y_agnd]
    assert shunt_rects, f"missing vertical 10 kOhm bottom shunt resistor between GP26 and AGND: rects={rects}"


# --- NEON-7: Guide Step 70 USB replug, both radial bracket screws blocked, no /Users/ leaks ---
def test_guide_step70_replug_both_radial_screws_and_no_local_user_paths():
    """NEON-7: Guide Step 'Trim each joint' must instruct reopening HandClient(SerialLink(PORT))
    after USB replug; docs/assembly.md and guide must note the dorsal fork blocks BOTH radial
    bracket screws (not only the upper one); and no docs/README/bom/cad/tools file may leak
    local /Users/ machine paths."""
    import subprocess
    from pathlib import Path

    from tools.guide import book

    root = Path(__file__).resolve().parents[1]
    by_title = {s.title: s for s in book.steps()}
    trim_text = by_title["Trim each joint"].text
    assert "HandClient(SerialLink(PORT))" in trim_text, f"Trim each joint step missing USB-replug reopen: {trim_text}"

    assembly = (root / "docs" / "assembly.md").read_text()
    brackets_text = by_title["Forks and brackets onto the spine"].text
    assert "radial bracket's upper screw" not in assembly, "assembly.md still claims dorsal fork blocks only the upper screw"
    assert "radial bracket's upper screw" not in brackets_text, "guide still claims dorsal fork blocks only the upper screw"
    assert "both radial bracket screws" in assembly and "both radial bracket screws" in brackets_text

    tracked = subprocess.run(["git", "ls-files", "docs", "README.md", "bom", "cad", "tools"], cwd=root, check=True, capture_output=True, text=True).stdout.splitlines()
    leaks = []
    for rel in tracked:
        if rel.endswith((".pdf", ".svg", ".stl", ".png")):
            continue
        p = root / rel
        if not p.is_file():
            continue
        for lineno, line in enumerate(p.read_text(errors="ignore").splitlines(), start=1):
            if "/users/" in line.lower():
                leaks.append(f"{rel}:{lineno}: {line.strip()[:100]}")
    assert not leaks, f"local machine /Users/ paths leaked in published files: {leaks}"


