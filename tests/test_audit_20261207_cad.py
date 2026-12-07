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
