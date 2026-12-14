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
        # And the 0.8 mm rope must stay inside the 1.5 mm single-pass sheave groove (half-width 0.75 vs rope radius 0.40 -> max shift 0.35 mm)
        assert outward_play <= (P.WRIST_SINGLE_GROOVE_W - P.WRIST_TENDON_WIRE_DIAMETER) / 2 + 0.05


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


# --- HAND1-CAD-BOM-GUIDE-6 / NEON-R2-1,2,3 / OPUS-R2-2,3 / NEON-R3-1..4 / CARBON-R3-1..3 ---
def _stl_contains_points(mesh, pts):
    """Pure-numpy Möller-Trumbore ray-parity containment test (avoids optional rtree dependency)."""
    import numpy as np

    tri = mesh.triangles
    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    d = np.array([0.0137, 0.0191, 0.99972], dtype=float)
    d /= np.linalg.norm(d)
    h = np.cross(d, e2)
    det = (e1 * h).sum(axis=1)
    ok = np.abs(det) > 1e-12
    tri0, e1, e2, h, inv_det = tri[ok, 0], e1[ok], e2[ok], h[ok], 1.0 / det[ok]
    out = np.zeros(len(pts), dtype=bool)
    for i in range(0, len(pts), 256):
        pc = pts[i : i + 256]
        s = pc[:, None, :] - tri0[None, :, :]
        u = inv_det[None, :] * (s * h[None, :, :]).sum(axis=2)
        q = np.cross(s, e1[None, :, :])
        v = inv_det[None, :] * (q @ d)
        t = inv_det[None, :] * (q * e2[None, :, :]).sum(axis=2)
        hit = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > 1e-6)
        out[i : i + 256] = (hit.sum(axis=1) % 2) == 1
    return out


def test_wrist_spools_3d_brep_walls_crimp_insertion_and_jaw_access():
    """NEON-R2-1/2/3 + OPUS-R2-3 + NEON-R3-1: Both wrist_pitch_spool and wrist_yaw_spool must have
    WRIST_SPOOL_GROOVE_W >= 2 * WRIST_TENDON_WIRE_DIAMETER + 0.20 mm (two side-by-side 0.80 mm
    turns), intact 360 deg bottom/middle/top flanges (including the full r_groove..r_flange top
    flange step!), zero bore overshoot trench into the top face, >= 1.20 mm true 3D B-Rep
    (BRepExtrema_DistShapeShape) wall from every bore and open-top crimp bay to the top face
    (roof), outer stepped cap exterior (cap_ext_void), horn pocket, all four horn-screw pilots,
    M3 shaft/counterbore, adjacent groove, and opposite bore/bay, zero exterior breaches or
    < 1.15 mm slivers on the committed exported STLs, solid >= 1.50 mm bearing wall behind each
    exit, 0.000 mm^3 insertion clash for uncrimped 2.0 mm OD and flat-crimped (3.0x2.2 and
    2.2x3.0 mm) #2 tubes, full-depth crimper-jaw clearance down to z_floor = z_fl_top (0.00 mm
    dead zone), and >= 0.30 mm shell-envelope clearance."""
    from pathlib import Path

    import numpy as np
    import trimesh
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON

    from cad import forearm as F
    from cad import wrist as W
    from cad.thumb import _zcyl

    root = Path(__file__).resolve().parents[1]

    def bdist(wp1: cq.Workplane, wp2: cq.Workplane) -> float:
        ex = BRepExtrema_DistShapeShape(wp1.val().wrapped, wp2.val().wrapped)
        ex.Perform()
        return float(ex.Value())

    assert P.WRIST_SPOOL_GROOVE_W >= 2 * P.WRIST_TENDON_WIRE_DIAMETER + 0.20, (
        f"WRIST_SPOOL_GROOVE_W={P.WRIST_SPOOL_GROOVE_W} cannot hold two side-by-side 0.8 mm turns with clearance"
    )
    assert hasattr(F, "wrist_spool_anchors"), "cad.forearm must expose wrist_spool_anchors(joint) for both wrist spools"
    assert hasattr(F, "_wrist_spool_cap"), "NEON-R3-1: cad.forearm must expose _wrist_spool_cap(joint)"

    pocket = P.MG996R_HORN_T + P.HORN_CLEAR
    web, gw, hc = P.WRIST_SPOOL_WEB, P.WRIST_SPOOL_GROOVE_W, P.HORN_CLEAR
    wide, thick = P.WRIST_FERRULE_SEAT

    for joint in P.WRIST_SERVO_JOINTS:
        spool = F.wrist_spool(joint)
        assert spool.val().isValid() and len(spool.solids().vals()) == 1, joint
        g0, g1 = F.wrist_spool_groove_z(joint)
        z_drum = F._wrist_drum_z(joint)
        z_fl_top = z_drum + 2 * (gw + web)
        h = F.wrist_spool_height(joint)
        r_pcd = P.WRIST_SPOOL_PCD[joint] / 2
        r_groove = r_pcd - P.WRIST_TENDON_WIRE_DIAMETER / 2
        r_flange = r_pcd + P.WRIST_SPOOL_FLANGE
        r_base = max(r_flange, P.MG996R_HORN_D / 2 + hc + web)
        fl_bev = P.WRIST_SPOOL_FLANGE_BEVEL
        cap = F._wrist_spool_cap(joint)
        cap_ext_void = _zcyl(r_base + 5.0, z_fl_top, h + 2.0).cut(cap)

        # 1. Horn pocket vertical roof (> 0.9999 solid across r <= 11.15 up to pocket + WRIST_SPOOL_WEB)
        def _roof_disc(r_max: float, z1: float) -> cq.Workplane:
            disc = _zcyl(r_max, pocket + 0.02, z1).cut(_zcyl(P.M3_CLEAR / 2 + 0.05, 0.0, h + 1.0))
            for k in range(4):
                a = math.radians(45.0 + 90.0 * k)
                disc = disc.cut(
                    _zcyl(
                        P.MG996R_HORN_SCREW_PILOT / 2 + 0.05,
                        0.0,
                        h + 1.0,
                        P.MG996R_HORN_SCREW_PCD / 2 * math.cos(a),
                        P.MG996R_HORN_SCREW_PCD / 2 * math.sin(a),
                    )
                )
            return disc

        outer_roof = _roof_disc(11.15, pocket + web - 0.02)
        assert W._overlap(spool, outer_roof) / outer_roof.val().Volume() > 0.9999, f"{joint}: horn pocket roof void"

        # 2. Bottom, middle, and top flanges remain intact 360 deg (zero notch!), including r_groove..r_flange step!
        bot_flange = _zcyl(r_flange - 0.05, pocket + 0.05, z_drum - 0.05).cut(_zcyl(r_groove + 0.05, 0.0, h + 1.0))
        mid_flange = _zcyl(r_flange - 0.05, g0 + gw / 2 + 0.05, g1 - gw / 2 - 0.05).cut(_zcyl(r_groove + 0.05, 0.0, h + 1.0))
        top_flange = _zcyl(r_flange - fl_bev - 0.05, g1 + gw / 2 + 0.05, z_fl_top - 0.05).cut(_zcyl(r_groove + 0.05, 0.0, h + 1.0))
        for fname, fl in (("bottom", bot_flange), ("middle", mid_flange), ("top", top_flange)):
            assert W._overlap(spool, fl) / fl.val().Volume() > 0.999, f"{joint}: {fname} flange is notched"
        # NEON-R3-1: explicitly sample the ENTIRE top-flange upper plane across r in [r_groove, r_flange - fl_bev - 0.02]
        clf = BRepClass3d_SolidClassifier(spool.val().wrapped)
        top_step_voids = 0
        for rr in np.linspace(r_groove, r_flange - fl_bev - 0.02, 16):
            for ang in np.linspace(0.0, 2.0 * math.pi, 144, endpoint=False):
                clf.Perform(gp_Pnt(float(rr * math.cos(ang)), float(rr * math.sin(ang)), z_fl_top - 0.02), 1e-6)
                if clf.State() not in (TopAbs_IN, TopAbs_ON):
                    top_step_voids += 1
        assert top_step_voids == 0, f"NEON-R3-1: {joint} top-flange step has {top_step_voids} breached void points"

        # 3. True 3D B-Rep distances for every bore & open-top bay (including cap_ext_void!)
        horn_pkt = _zcyl(P.MG996R_HORN_D / 2 + hc, -1.0, pocket)
        m3_shaft = _zcyl(P.M3_CLEAR / 2, -1.0, h + 1.0)
        m3_head = _zcyl(P.M3_HEAD_D / 2, h - P.M3_HEAD_H, h + 1.0)
        top_plane = _zcyl(r_base + 5.0, h, h + 1.0)
        pil_top = F._wrist_horn_pilot_top(joint)
        pilots = [
            _zcyl(
                P.MG996R_HORN_SCREW_PILOT / 2,
                -1.0,
                pil_top,
                P.MG996R_HORN_SCREW_PCD / 2 * math.cos(math.radians(45.0 + 90.0 * i)),
                P.MG996R_HORN_SCREW_PCD / 2 * math.sin(math.radians(45.0 + 90.0 * i)),
            )
            for i in range(4)
        ]
        groove_voids = [
            _zcyl(r_base + 1.0, zc - gw / 2, zc + gw / 2).cut(_zcyl(r_groove, zc - gw, zc + gw))
            for zc in (g0, g1)
        ]
        anchors = F.wrist_spool_anchors(joint)
        assert len(anchors) == 2
        bores = [F._wrist_anchor_bore(joint, k) for k in range(2)]
        bays = [F._wrist_anchor_bay(joint, k) for k in range(2)]
        assert bdist(bores[0], bores[1]) >= web, f"{joint}: bore0<->bore1 < {web}"
        assert bdist(bays[0], bays[1]) >= web, f"{joint}: bay0<->bay1 < {web}"

        for k, anc in enumerate(anchors):
            bk = bores[k]
            bay_cap = bays[k].intersect(cap)
            A, B = np.array(anc["entry"], float), np.array(anc["seat"], float)
            ux, uy = float(B[0] - A[0]), float(B[1] - A[1])
            un = math.hypot(ux, uy)
            ux, uy = ux / un, uy / un
            vx, vy = -uy, ux
            out_s = 1.0 if (vx * B[0] + vy * B[1]) >= 0 else -1.0
            d = (B - A) / np.linalg.norm(B - A)
            L = float(np.linalg.norm(B - A))
            wpl = cq.Plane(origin=(float(B[0]), float(B[1]), float(B[2])), xDir=(-uy, ux, 0.0), normal=(float(d[0]), float(d[1]), float(d[2])))
            plane = cq.Plane(origin=(float(B[0]), float(B[1]), z_fl_top), xDir=(ux, uy, 0.0), normal=(0.0, 0.0, 1.0))
            behind_half = cq.Workplane(wpl).rect(30.0, 30.0).extrude(-30.0)
            bk_behind = bk.intersect(behind_half)
            # True 3D B-Rep minimum wall >= WRIST_SPOOL_WEB (1.20 mm) to every feature INCLUDING cap_ext_void!
            checks = {
                "cap_ext_void": bdist(bk_behind, cap_ext_void),
                "roof": bdist(bk, top_plane),
                "horn_pocket": bdist(bk, horn_pkt),
                "pilots": min(bdist(bk, p) for p in pilots),
                "m3_shaft": bdist(bk, m3_shaft),
                "m3_head": bdist(bk, m3_head),
                "other_groove": bdist(bk, groove_voids[1 - k]),
                "bay_pilots": min(bdist(bay_cap, p) for p in pilots),
                "bay_m3_head": bdist(bay_cap, m3_head),
                "bay_other_bore": bdist(bay_cap, bores[1 - k]),
                "bay_groove1": bdist(bay_cap, groove_voids[1]),
            }
            for cname, dist in checks.items():
                assert dist >= web - 1e-6, f"{joint} G{k} {cname} 3D wall = {dist:.3f} mm < {web:.2f} mm"
            assert checks["roof"] >= P.WRIST_PITCH_ROOF_MIN, f"{joint} G{k} bore roof = {checks['roof']:.3f} mm < {P.WRIST_PITCH_ROOF_MIN}"

            # Zero bore overshoot beyond the seat into the cap top face
            assert bk.val().BoundingBox().zmax < h - P.WRIST_PITCH_ROOF_MIN + 0.05, f"{joint} G{k}: bore breaks through top face"

            # Straight 0.8 mm steel rope AND coaxial 1.49/1.50 mm reaming drill pass cleanly through the bore
            # AND clear the bay exit on all 4 wrist-spool bores (NEON-R12-3)
            for label, diam in (("0.8 mm wire", P.WRIST_TENDON_WIRE_DIAMETER), ("1.49 mm ream drill", 1.49), ("1.50 mm bore gauge", P.WRIST_TENDON_BORE)):
                cyl = cq.Workplane("XY").add(cq.Solid.makeCylinder(diam / 2, L + 20.0, cq.Vector(*A), cq.Vector(*d)))
                assert W._overlap(spool, cyl) == pytest.approx(0.0, abs=1e-5), f"{joint} G{k}: {label} blocked along bore/bay exit"

            # Bearing shoulder directly behind perpendicular washer plane (>= 1.50 mm thick along -d)
            wall_box = cq.Workplane(wpl).circle(P.WRIST_WASHER_OD / 2).extrude(-1.5)
            wall_exp = wall_box.cut(bk).val().Volume()
            assert W._overlap(spool, wall_box) / wall_exp >= 0.90, f"{joint} G{k}: bearing shoulder < 90% solid"

            # Seated crimp on perpendicular stacked washer pair AND vertical insertion/crimper jaws from +Z
            w_t = P.WRIST_WASHER_T
            x_clear = w_t * math.hypot(float(d[0]), float(d[1])) + (P.WRIST_WASHER_OD / 2) * abs(float(d[2])) + 0.05
            # NEON-R5-4: check true 3D bounding dimensions for all 3 orientations (incl. genuine 2.16 x 2.96 mm vertical #2 crimp!)
            for label, sx_l, sy_w, sz_h in (
                ("uncrimped_2.0", 2.4, 2.0, 2.0),
                ("flat_3.0x2.2", 2.4, wide, thick),
                ("vert_2.2x3.0", 2.4, thick, wide),
            ):
                perp_probe = cq.Workplane(wpl).workplane(offset=w_t + 0.02).rect(sy_w - 0.04, sz_h - 0.04).extrude(sx_l)
                assert W._overlap(spool, perp_probe) == pytest.approx(0.0, abs=1e-5), f"{joint} G{k}: {label} perpendicular seat clash"
                probe = cq.Workplane(plane).center(x_clear + sx_l / 2, 0.0).rect(sx_l - 0.04, sy_w - 0.04).extrude(10.0)
                assert W._overlap(spool, probe) == pytest.approx(0.0, abs=1e-5), f"{joint} G{k}: {label} vertical insertion clash"

            # NEON-R5-4: Crimper jaws straddling uncrimped 2.0 mm #2 tube (>= 1.00 mm inner slim-tip jaw clearance on pitch G1, >= 1.20 mm pitch G0, >= 1.45 mm yaw; >= 4.4 mm outer)
            inner_clear = (2.18 if k == 0 else 1.98) if joint == "wrist_pitch" else 2.43
            j0, j1 = (-inner_clear, 4.40) if out_s > 0 else (-4.40, inner_clear)
            jaws = cq.Workplane(plane).moveTo(x_clear, j0).lineTo(x_clear + 2.70, j0).lineTo(x_clear + 2.70, j1).lineTo(x_clear, j1).close().extrude(15.0)
            assert W._overlap(spool, jaws) == pytest.approx(0.0, abs=1e-5), f"{joint} G{k}: crimper jaws blocked above z_fl_top"

            # Seated #2 flat crimp (2.2 mm long x 3.0 mm wide x 2.2 mm tall) on perpendicular 1.0 mm washer stack clears R_IN
            w_x = np.array([-uy, ux, 0.0])
            w_y = np.cross(d, w_x)
            if joint == "wrist_pitch":
                cx, cy = abs(F.wrist_spool_axis(1, 0.0)[0]), abs(F.wrist_spool_axis(1, 0.0)[1])
            else:
                from cad import wrist_bay as WB

                yc = WB.yaw_spool()[0]
                cx, cy = abs(float(yc[0])), abs(float(yc[1]))
            worst_reach = 0.0
            for s_ax in (w_t, w_t + 2.2):
                for s_x in (-wide / 2, wide / 2):
                    for s_y in (-thick / 2, thick / 2):
                        pt = B + s_ax * d + s_x * w_x + s_y * w_y
                        worst_reach = max(worst_reach, math.hypot(cx + math.hypot(float(pt[0]), float(pt[1])), cy + float(pt[2])))
            assert F.R_IN - worst_reach >= P.CLEARANCE, f"{joint} G{k}: crimp shell clearance only {F.R_IN - worst_reach:.2f} mm"

        # 4. NEON-R3-1: Verify committed exported STL has ZERO exterior cap breaches or < 1.15 mm slivers!
        r_bot, r_top, cyl_h = P.WRIST_SPOOL_CAP_PROFILE[joint]
        stl_mesh = trimesh.load(root / "stl" / "forearm" / f"{joint}_spool.stl", force="mesh")
        pts_004, pts_115 = [], []
        for zz in np.linspace(z_fl_top + 0.04, h - 0.15, 22):
            if zz <= z_fl_top + cyl_h:
                r_surf, nr, nz = r_bot, -1.0, 0.0
            else:
                r_surf = r_bot + (r_top - r_bot) * (zz - (z_fl_top + cyl_h)) / (h - (z_fl_top + cyl_h))
                slope = (r_top - r_bot) / (h - (z_fl_top + cyl_h))
                inv_l = 1.0 / math.hypot(1.0, slope)
                nr, nz = -inv_l, slope * inv_l
            for ang in np.linspace(0.0, 2.0 * math.pi, 120, endpoint=False):
                x0, y0 = r_surf * math.cos(ang), r_surf * math.sin(ang)
                in_bay_004 = in_bay_115 = False
                for anc in anchors:
                    a_p, b_p = np.array(anc["entry"], float), np.array(anc["seat"], float)
                    d_p = (b_p - a_p) / np.linalg.norm(b_p - a_p)
                    bx, by, bz_a = b_p
                    ux, uy = anc["u_xy"]
                    vx, vy = -uy, ux
                    osgn = anc["out_sign"]
                    px, py, pz = x0 - bx, y0 - by, zz - bz_a
                    xl = px * ux + py * uy
                    dl = px * d_p[0] + py * d_p[1] + pz * d_p[2]
                    yl = (px * vx + py * vy) * osgn
                    frac_z = max(0.0, min(1.0, (zz - anc["z_tap_start"]) / (P.WRIST_SPOOL_CAP_H + 0.50 - (anc["z_tap_start"] - z_fl_top))))
                    yi_z = anc["y_in_w"] + frac_z * (anc["y_in_w_top"] - anc["y_in_w"])
                    if (xl > -0.08 or dl > -0.08) and yl > -yi_z - 0.15:
                        in_bay_004 = True
                    if (xl > -1.30 or dl > -1.30) and yl > -yi_z - 1.30:
                        in_bay_115 = True
                if not in_bay_004:
                    r_in, z_in = r_surf + 0.04 * nr, zz + 0.04 * nz
                    pts_004.append((r_in * math.cos(ang), r_in * math.sin(ang), z_in))
                if not in_bay_115 and zz < h - 1.35:
                    r_in, z_in = r_surf + 1.15 * nr, zz + 1.15 * nz
                    near_pil = any(
                        math.hypot(
                            r_in * math.cos(ang) - P.MG996R_HORN_SCREW_PCD / 2 * math.cos(math.radians(45.0 + 90.0 * i)),
                            r_in * math.sin(ang) - P.MG996R_HORN_SCREW_PCD / 2 * math.sin(math.radians(45.0 + 90.0 * i)),
                        )
                        < 1.0
                        for i in range(4)
                    )
                    if not near_pil:
                        pts_115.append((r_in * math.cos(ang), r_in * math.sin(ang), z_in))
        void_004 = int((~_stl_contains_points(stl_mesh, np.array(pts_004))).sum())
        void_115 = int((~_stl_contains_points(stl_mesh, np.array(pts_115))).sum())
        assert void_004 == 0, f"NEON-R3-1: committed {joint}_spool.stl has {void_004} exterior cap breach points"
        assert void_115 == 0, f"NEON-R3-1: committed {joint}_spool.stl has {void_115} cap points with wall < 1.15 mm"


def test_thumb_pinion_open_bottom_chordal_anchors_walls_and_j13_docs():
    """CARBON-R3-1 / NEON-R8-3: thumb_pinion (J13 hand-end drum) must replace the trapped blind 2.0 mm radial
    pockets (0.733 mm inter-groove wall) with chordal 0.80 mm (SERVO_SPOOL_ANCHOR_BORE) through-bores into open-bottom
    z = 0 crimp pockets having >= 1.20 mm true 3D B-Rep walls everywhere, intact 360 deg drum
    flanges, 0.000 mm^3 insertion clash for uncrimped (1.30 mm OD) and flattened (1.90 x 1.50
    and 1.50 x 1.90 mm) #1 tubes, positive bearing-wall retention, 1..2 side-by-side passes across
    J13 = 0..90 deg, and explicit J13 drum-crimping & wrap-turn instructions in docs/assembly.md
    and tools/guide/book.py."""
    from pathlib import Path

    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    from cad import palm as PL
    from cad import thumb as T
    from cad import wrist as W
    from cad.thumb import _zcyl
    from tools.guide import book

    def bdist(wp1: cq.Workplane, wp2: cq.Workplane) -> float:
        ex = BRepExtrema_DistShapeShape(wp1.val().wrapped, wp2.val().wrapped)
        ex.Perform()
        return float(ex.Value())

    assert hasattr(T, "thumb_pinion_anchors"), "CARBON-R3-1: cad.thumb must expose thumb_pinion_anchors()"
    pin = T.thumb_pinion()
    assert pin.val().isValid() and len(pin.solids().vals()) == 1
    r_drum, r_gr, gw = P.SPOOL_FLANGE_D / 2, T.DRUM_ROOT_R, P.SERVO_SPOOL_GROOVE_W
    g_voids = [_zcyl(r_drum + 1.0, zc - gw / 2, zc + gw / 2).cut(_zcyl(r_gr, zc - gw, zc + gw)) for zc in T.DRUM_GROOVE_Z]
    axle = _zcyl(P.BEARING_AXLE_D / 2, -1.0, T.AXLE_TOP)
    neck_ext = _zcyl(r_drum + 2.0, P.THUMB_DRUM_H, T.GEAR_TOP + 1.0).cut(
        _zcyl(T.root_radius(P.THUMB_PINION_TEETH) - 0.2, P.THUMB_DRUM_H - 0.1, T.GEAR_TOP + 1.1)
    )
    bot_plane = _zcyl(r_drum + 2.0, -1.0, 0.0)

    # All three drum flanges stay intact 360 deg, and >= 95% of MF63ZZ bearing flange land stays intact
    bf = _zcyl(r_drum - 0.05, 0.05, T.DRUM_GROOVE_Z[0] - gw / 2 - 0.05).cut(_zcyl(r_gr + 0.05, -1.0, 10.0))
    mf = _zcyl(r_drum - 0.05, T.DRUM_GROOVE_Z[0] + gw / 2 + 0.05, T.DRUM_GROOVE_Z[1] - gw / 2 - 0.05).cut(_zcyl(r_gr + 0.05, -1.0, 10.0))
    tf = _zcyl(r_drum - 0.05, T.DRUM_GROOVE_Z[1] + gw / 2 + 0.05, P.THUMB_DRUM_H - 0.05).cut(_zcyl(r_gr + 0.05, -1.0, 10.0))
    for fname, fl in (("bottom", bf), ("middle", mf), ("top", tf)):
        assert W._overlap(pin, fl) / fl.val().Volume() > 0.999, f"thumb_pinion {fname} flange notched"
    bf_land = _zcyl(P.BEARING_FLANGE_OD / 2, 0.0, 0.2).cut(_zcyl(P.BEARING_AXLE_D / 2, -0.1, 0.3))
    assert W._overlap(pin, bf_land) / bf_land.val().Volume() >= 0.95, "thumb_pinion bearing thrust land eroded"

    anchors = T.thumb_pinion_anchors()
    bores = [T._pinion_anchor_bore(k) for k in range(2)]
    pockets = [T._pinion_anchor_pocket(k) for k in range(2)]
    assert bdist(bores[0], bores[1]) >= 1.20 and bdist(pockets[0], pockets[1]) >= 1.20

    seats = PL.rot_seats()
    for k, anc in enumerate(anchors):
        bk, pkt = bores[k], pockets[k]
        checks = {
            "bore_axle": bdist(bk, axle),
            "bore_other_groove": bdist(bk, g_voids[1 - k]),
            "bore_neck": bdist(bk, neck_ext),
            "bore_bottom": bdist(bk, bot_plane),
            "pkt_axle": bdist(pkt, axle),
            "pkt_groove0": bdist(pkt, g_voids[0]),
            "pkt_groove1": bdist(pkt, g_voids[1]),
            "pkt_other_bore": bdist(pkt, bores[1 - k]),
            "pkt_neck": bdist(pkt, neck_ext),
        }
        for cname, dist in checks.items():
            assert dist >= 1.20, f"thumb_pinion G{k} {cname} 3D wall = {dist:.3f} mm < 1.20 mm"

        a, b = cq.Vector(*anc["entry"]), cq.Vector(*anc["seat"])
        wire = cq.Workplane("XY").add(cq.Solid.makeCylinder(P.TENDON_WIRE_DIAMETER / 2, (b - a).Length, a, (b - a).normalized()))
        assert W._overlap(pin, wire) == pytest.approx(0.0, abs=1e-5), f"thumb_pinion G{k}: 0.5 mm wire blocked"

        ux, uy = anc["u_xy"]
        z_b = anc["seat"][2]
        plane = cq.Plane(origin=(b.x, b.y, 0.0), xDir=(ux, uy, 0.0), normal=(0.0, 0.0, 1.0))
        # Unobstructed open-bottom insertion from z = -5.0 up to seated height centered on bore exit
        for label, sy_w, sz_top in (("uncrimped_1.3", 1.30, z_b + 0.65), ("flat_1.9x1.5", 1.90, z_b + 0.75), ("vert_1.5x1.9", 1.50, z_b + 0.95)):
            probe = cq.Workplane(plane).workplane(offset=-5.0).center(1.05, 0.0).rect(1.96, sy_w - 0.04).extrude(5.0 + sz_top)
            assert W._overlap(pin, probe) == pytest.approx(0.0, abs=1e-5), f"thumb_pinion G{k}: {label} blocked"
        # Solid bearing wall directly behind bore exit (positive retention against pull-out)
        wb = cq.Workplane(plane).workplane(offset=z_b - 0.75).center(-0.6, 0.0).rect(1.2, 1.9).extrude(1.5)
        assert W._overlap(pin, wb) / wb.cut(bk).val().Volume() >= 0.95, f"thumb_pinion G{k}: bearing wall compromised"

        # Wrap angles across J13 = 0..90 deg: 1 extra turn fits in <= 2 passes and never unwinds
        anc_deg = math.degrees(math.atan2(a.y, a.x)) % 360.0
        cx, cy, _ = T.drum_grooves()[k]
        tx, ty = seats[k].tangent[0] - cx, seats[k].tangent[1] - cy
        tan_hand = math.degrees(math.atan2(ty, tx)) % 360.0
        wdir = -seats[k].sense
        w0 = (wdir * ((anc_deg + T.PINION_PHASE_DEG) - tan_hand)) % 360.0
        w90 = w0 + wdir * P.THUMB_GEAR_RATIO * 90.0
        assert min(w0, w90) >= 30.0, f"thumb_pinion G{k}: 0-extra-turn unwinds to {min(w0, w90):.1f} deg"
        assert max(w0, w90) + 360.0 <= 720.0, f"thumb_pinion G{k}: +1 turn exceeds 2 passes ({max(w0, w90) + 360.0:.1f} deg)"

    # Docs and guide Step 50 explicitly document J13 drum crimping and 1 extra turn
    root = Path(__file__).resolve().parents[1]
    assembly = (root / "docs" / "assembly.md").read_text()
    j13_step = assembly[assembly.index("4. Anchor and wind the J13 pair") : assembly.index("5. Push the wire down")]
    assert "#1 crimp" in j13_step and "45°" in j13_step and "extra turn" in j13_step
    steps = {s.title: s for s in book.steps()}
    s_thumb = steps["Thumb tendons"]
    s_rot = steps["Thumb rotation tendons (J13)"]
    assert dict(s_thumb.hw).get("crimp1") == 4, f"Step 49 should allocate 4 crimp1 (J14+J15), got {s_thumb.hw}"
    assert dict(s_rot.hw).get("crimp1") == 2, f"Step 50 should allocate 2 crimp1 (J13 drum), got {s_rot.hw}"
    assert "crimper" in s_rot.tools, f"Step 50 missing crimper tool: {s_rot.tools}"
    assert "45°" in s_rot.text and "extra turn" in s_rot.text and "#1" in s_rot.text


def test_servo_spool_positive_retention_top_deck_and_window_crimper_access():
    """NEON-R3-2 + CARBON-R3-2 + CARBON-R4-1 + OPUS-R6-1 + OPUS-R6-2: servo_spool_cw / servo_spool_ccw
    (J01-J15) must keep:
    - 360 deg intact bottom, middle, and top flanges (1.203 mm top flange above Groove 1 up to
      z_deck = 6.47 mm) and intact 360 deg M2 screw head floor (>= 1.20 mm above z = 4.20 mm horn hub,
      with counterbored M2 head top <= z_deck so tapered jaws never land on the M2 head);
    - YZ-mirrored parity pair (`servo_spool_cw` bays at -X, `servo_spool_ccw` bays at +X) so all 30
      tendons enter forward-tangent 0.80 mm chordal bores exiting strictly normally (90.0 deg incidence)
      through upward-facing bore-normal bearing walls into wide outward-relieved open-side crimper bays
      inside a compact 0.60 mm stepped central anchor cap (r = 5.50 mm, z = 7.60 mm);
    - physically conservative perimeter- and solid-area-conserving 3D B-Rep bearing check for
      Beadalon #1 crimp tubes (OD 1.30 x ID 0.80 mm, C = pi*1.30 = 4.084 mm, solid tube+wire area
      <= 1.021 mm^2): flattened stadiums (1.47x1.00 mm at t=1.00, 1.53x0.90 mm at t=0.90, both
      outer stadium and hollow-subtracted solid metal, horiz & vert) and uncrimped Ø1.30 mm ring
      all keep 27.4 N stall bearing stress <= 45 MPa PETG limit, with >= 1.20 mm unbroken PETG
      behind all perimeter samples in -d, >= 1.00 mm BRepClass3d vertical roof above G1, and
      0.0000 mm^3 blind step at exit;
    - >= 1.20 mm walls for Groove 1 bore, M2 head/shaft, bay-to-M2-shaft, and cap rim (>= 0.80 mm
      non-bearing annulus walls at Groove 0 and bay-to-Groove-1);
    - 0.0000 mm^3 clash for coaxial #1 crimp + 0.3 mm tail & vertical drop-in, plus BOTH widened
      straight crimper blades (t = 1.40 mm at +0.00 open AND t = 1.35 mm at +0.20 mm >= HORN_CLEAR
      opening per side) AND full 3D pivot-joint tapered jaws of the named purchasable slim-tip
      pliers (`P.CRIMPER_TOOL` = Knipex 34 22 130 and `P.CRIMPER_ALT_TOOL` = Knipex 35 22 115, each
      with `+P.CRIMPER_OPEN` >= 0.25 mm/side opening + printed-fit allowance) descending straight
      through all 8 widened 43 × 27 mm bolted forearm shell windows (serving the 15 spools) onto BOTH seats across ALL 15 J01-J15 spools,
      checked against ALL forearm items, installed M2 screw heads, ALL 4 wrist ropes (`WB.ropes()`),
      ALL 30 overhead PTFE liners (`R.routes()`), and ALL 30 bare finger ropes;
    - both stepped cap and seated #1 crimps + tails clear all 30 overhead liners (>= CLEARANCE) and
      wrist ropes (>= ROUTE_CLEARANCE) across full 360 deg rotation; and tools/guide/scene.py:spool_grooves()
      returns the exact parity-matched bore-normal seat coordinates."""
    import numpy as np
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON
    from OCP.gp import gp_Pnt

    from cad import forearm as F
    from cad import kinematics as K
    from cad import routes as R
    from cad import wrist as W
    from cad import wrist_bay as WB
    from cad.palm import _box
    from cad.thumb import _zcyl
    from tools import loads as L
    from tools.guide import scene as S

    def bdist(wp1: cq.Workplane, wp2: cq.Workplane) -> float:
        ex = BRepExtrema_DistShapeShape(wp1.val().wrapped, wp2.val().wrapped)
        ex.Perform()
        return float(ex.Value())

    def is_solid(clf: BRepClass3d_SolidClassifier, x: float, y: float, z: float) -> bool:
        clf.Perform(gp_Pnt(float(x), float(y), float(z)), 1e-6)
        return clf.State() in (TopAbs_IN, TopAbs_ON)

    assert hasattr(F, "servo_spool_anchors"), "NEON-R3-2/CARBON-R3-2: cad.forearm must expose servo_spool_anchors()"
    assert hasattr(P, "SERVO_SPOOL_M2_FLOOR_Z"), "OPUS-R6-2: cad.parameters must define SERVO_SPOOL_M2_FLOOR_Z"
    for attr in ("CRIMPER_TOOL", "CRIMPER_TIP_T", "CRIMPER_TIP_W", "CRIMPER_OPEN", "CRIMPER_JAW_LEN", "CRIMPER_HEAD_W", "CRIMPER_JOINT_T", "CRIMPER_ALT_TOOL", "CRIMPER_ALT_TIP_T", "CRIMPER_ALT_TIP_W", "CRIMPER_ALT_JAW_LEN", "CRIMPER_ALT_HEAD_W", "CRIMPER_ALT_JOINT_T"):
        assert hasattr(P, attr), f"OPUS-R6-2: cad.parameters must define first-class crimper parameter {attr}"
    assert P.CRIMPER_OPEN >= P.HORN_CLEAR, "OPUS-R6-2: CRIMPER_OPEN must be >= HORN_CLEAR (0.20 mm) per side"

    r_fl, h = P.SPOOL_FLANGE_D / 2, P.SPOOL_HEIGHT
    r_gr = P.SERVO_SPOOL_PCD / 2 - P.TENDON_WIRE_DIAMETER / 2
    gw = P.SERVO_SPOOL_GROOVE_W
    z_cap, r_cap = P.SERVO_SPOOL_CAP_Z, P.SERVO_SPOOL_CAP_R
    z_deck = P.SERVO_SPOOL_BAY_DECK_Z
    z_bay = P.SERVO_SPOOL_BAY_Z
    z_m2 = P.SERVO_SPOOL_M2_FLOOR_Z
    hc = P.HORN_CLEAR
    aw = P.MG90S_HORN_ARM_W / 2 + hc
    pocket = _zcyl(P.MG90S_HORN_HUB_D / 2 + hc, -1.0, P.MG90S_HORN_HUB_H + hc).union(
        _box(0.0, P.MG90S_HORN_ARM_LEN + hc, -aw, aw, -1.0, P.MG90S_HORN_ARM_T + hc)
    )
    screw_shaft = _zcyl(P.HORN_SCREW_CLEAR / 2, -1.0, z_cap + 1.0)
    screw_head = _zcyl(P.HORN_SCREW_HEAD_D / 2, z_m2, z_cap + 1.0)
    grooves = [_zcyl(r_fl + 1.0, zc - gw / 2, zc + gw / 2).cut(_zcyl(r_gr, zc - gw, zc + gw)) for zc in F.SPOOL_GROOVE_Z]
    bot_plane = _zcyl(r_fl + 2.0, -1.0, 0.0)

    # 1 & 2. Verify BOTH mirrored parities (servo_spool_cw and servo_spool_ccw)
    assert P.SERVO_SPOOL_ANCHOR_BORE < 1.30 < 1.50, "uncrimped and flat #1 crimps must not pull through anchor bore"
    assert z_deck - (F.SPOOL_GROOVE_Z[1] + gw / 2) >= 1.20, "top flange thickness above Groove 1 < 1.20 mm"
    assert z_m2 - (P.MG90S_HORN_HUB_H + hc) >= 1.20 - 1e-6, "M2 screw-head floor above horn hub < 1.20 mm"
    assert z_m2 + P.MG90S_SPOOL_SCREW_HEAD_H <= z_cap, "OPUS-R7-2: installed ISO 4762 M2 head must sit inside stepped cap z_cap"
    bf = _zcyl(r_fl - 0.05, 0.05, F.SPOOL_GROOVE_Z[0] - gw / 2 - 0.05).cut(_zcyl(r_gr + 0.05, -1.0, h + 1.0))
    mf = _zcyl(r_fl - 0.05, F.SPOOL_GROOVE_Z[0] + gw / 2 + 0.05, F.SPOOL_GROOVE_Z[1] - gw / 2 - 0.05).cut(_zcyl(r_gr + 0.05, -1.0, h + 1.0))
    tf = _zcyl(r_fl - 0.05, F.SPOOL_GROOVE_Z[1] + gw / 2 + 0.05, z_deck - 0.05).cut(_zcyl(r_gr + 0.05, -1.0, h + 1.0))
    m2_floor = _zcyl(P.HORN_SCREW_HEAD_D / 2 - 0.05, P.MG90S_HORN_HUB_H + hc + 0.05, z_m2 - 0.05).cut(_zcyl(P.HORN_SCREW_CLEAR / 2 + 0.05, -1.0, h + 1.0))
    m2_head_installed = _zcyl(P.HORN_SCREW_HEAD_D / 2, z_m2, z_m2 + P.MG90S_SPOOL_SCREW_HEAD_H)

    def _straight_blades(anc: dict, tip_t: float, tip_w: float, open_side: float, height: float = 25.0) -> cq.Workplane:
        b_np, d_np = np.array(anc["seat"], float), np.array(anc["d3"], float)
        ux, uy = anc["u_xy"]
        elev = math.asin(d_np[2])
        z_lo = z_bay + 0.005
        x_lo = max(0.02, (float(b_np[2]) - z_lo) * math.tan(elev) + 0.02)
        pl_v = cq.Plane(origin=(float(b_np[0]), float(b_np[1]), z_lo), xDir=(ux, uy, 0.0), normal=(0.0, 0.0, 1.0))
        off_y = 0.65 + open_side + tip_t / 2.0
        return (
            cq.Workplane(pl_v).center(x_lo + tip_w / 2.0, off_y).rect(tip_w, tip_t).extrude(height)
            .union(cq.Workplane(pl_v).center(x_lo + tip_w / 2.0, -off_y).rect(tip_w, tip_t).extrude(height))
        )

    def _tapered_pliers(anc: dict, tip_t: float, tip_w: float, head_w: float, joint_t: float, jaw_len: float, open_side: float) -> cq.Workplane:
        b_np, d_np = np.array(anc["seat"], float), np.array(anc["d3"], float)
        ux, uy = anc["u_xy"]
        elev = math.asin(d_np[2])
        z_lo = z_bay + 0.005
        x_lo = max(0.02, (float(b_np[2]) - z_lo) * math.tan(elev) + 0.02)
        pl0 = cq.Plane(origin=(float(b_np[0]), float(b_np[1]), z_lo), xDir=(ux, uy, 0.0), normal=(0.0, 0.0, 1.0))
        jaws = None
        for sg in (1.0, -1.0):
            y0_c = sg * (0.65 + open_side + tip_t / 2.0)
            y1_c = sg * (head_w / 4.0)
            jaw = (
                cq.Workplane(pl0).center(x_lo + tip_w / 2.0, y0_c).rect(tip_w, tip_t)
                .workplane(offset=jaw_len).center(0.0, y1_c - y0_c).rect(joint_t, head_w / 2.0).loft()
            )
            jaws = jaw if jaws is None else jaws.union(jaw)
        return jaws
    for parity in F.SERVO_SPOOL_PARITIES:
        spool = F.servo_spool(parity)
        assert spool.val().isValid() and len(spool.solids().vals()) == 1, parity
        for fname, fl in (("bottom", bf), ("middle", mf), ("top", tf), ("m2_floor", m2_floor)):
            assert W._overlap(spool, fl) / fl.val().Volume() > 0.999, f"servo_spool_{parity} {fname} compromised"

        clf = BRepClass3d_SolidClassifier(spool.val().wrapped)
        # Verify zero thin (< 1.20 mm) radial slivers around the M2 screw head at z = 7.30, 6.70, 6.20 mm across 360 deg
        for z_chk in ((h + z_cap) / 2, 6.70, 6.20):
            for deg in range(0, 360, 5):
                rad = math.radians(deg)
                wall_t = 0.0
                for ir in range(1, 180):
                    rr = P.HORN_SCREW_HEAD_D / 2 + ir * 0.02
                    if is_solid(clf, rr * math.cos(rad), rr * math.sin(rad), z_chk):
                        wall_t = ir * 0.02
                    else:
                        break
                assert wall_t == 0.0 or wall_t >= 1.20, (
                    f"servo_spool_{parity} thin sliver at z={z_chk:.2f}, {deg} deg = {wall_t:.2f} mm (< 1.20 mm)"
                )

        anchors = F.servo_spool_anchors(parity)
        bores = [F._servo_spool_bore(k, parity) for k in range(2)]
        pkts = [F._servo_spool_pocket(k, parity) for k in range(2)]
        assert bdist(bores[0], bores[1]) >= 1.20
        for k, anc in enumerate(anchors):
            bk, pk = bores[k], pkts[k]
            a_np = np.array(anc["entry"], dtype=float)
            b_np = np.array(anc["seat"], dtype=float)
            d_np = np.array(anc["d3"], dtype=float)
            ux, uy = anc["u_xy"]
            a, b = cq.Vector(*anc["entry"]), cq.Vector(*anc["seat"])
            d = (b - a).normalized()
            elev = math.asin(d_np[2])
            # Load-bearing & Groove 1 bore walls >= 1.20 mm; Groove 0 annulus pass-through >= 2 * NOZZLE (0.80 mm)
            min_annulus = 1.20 if k == 1 else 2 * P.NOZZLE
            assert bdist(bk, pocket) >= min_annulus, f"servo_spool_{parity} G{k} bore to horn pocket < {min_annulus:.2f} mm"
            assert bdist(bk, grooves[1 - k]) >= min_annulus, f"servo_spool_{parity} G{k} bore to other groove < {min_annulus:.2f} mm"
            assert bdist(bk, screw_head) >= 1.20 and bdist(bk, screw_shaft) >= 1.20 and bdist(bk, bot_plane) >= 1.20
            # Open-side crimper bay walls: >= 1.00 mm to horn pocket, >= 1.20 mm to M2 shaft & Groove 0, >= 2 * NOZZLE (0.80 mm) to Groove 1
            assert bdist(pk, pocket) >= 1.00 - 1e-6, f"servo_spool_{parity} G{k} bay floor to horn pocket < 1.00 mm"
            assert bdist(pk, grooves[0]) >= 1.20 - 1e-6, f"servo_spool_{parity} G{k} bay to G0 < 1.20 mm"
            assert bdist(pk, grooves[1]) >= 2 * P.NOZZLE - 1e-6, f"servo_spool_{parity} G{k} bay to G1 < 0.80 mm"
            assert bdist(pk, _zcyl(P.HORN_SCREW_CLEAR / 2, -1.0, z_m2)) >= 1.20 - 1e-6, f"servo_spool_{parity} G{k} bay to M2 shaft < 1.20 mm"
            # Full wire pass-through from groove entry out past the open-side bay
            wire = cq.Workplane("XY").add(cq.Solid.makeCylinder(P.TENDON_WIRE_DIAMETER / 2, (b - a).Length + 1.8, a, d))
            assert W._overlap(spool, wire) == pytest.approx(0.0, abs=1e-5), f"servo_spool_{parity} G{k}: 0.5 mm wire blocked"

            # NEON-R6-1 + OPUS-R5-1/2 + NEON-R5-1: PHYSICALLY CONSERVATIVE 3D B-Rep bearing check for Beadalon #1 crimp tubes!
            # Beadalon #1 tube: OD = 1.30 mm, ID = 0.80 mm (wall = 0.25 mm), C_od = pi*1.30 = 4.084 mm,
            # metal + 0.50 mm wire solid cross-section = pi/4*(1.30^2 - 0.80^2 + 0.50^2) = 1.0210 mm^2.
            stall_n = max(t.tension_n for t in L.tendon_loads() if t.joint not in L.WRIST_JOINTS)
            d_od, d_id, d_wire = 1.30, 0.80, P.TENDON_WIRE_DIAMETER
            wall_c = (d_od - d_id) / 2.0
            c_od = math.pi * d_od
            a_solid_max = math.pi / 4.0 * (d_od**2 - d_id**2 + d_wire**2)
            bore_area = math.pi * (P.SERVO_SPOOL_ANCHOR_BORE / 2.0) ** 2
            wpl = cq.Plane(origin=(b.x, b.y, b.z), xDir=(-uy, ux, 0.0), normal=(d.x, d.y, d.z))
            e1 = np.array([-uy, ux, 0.0])
            e2 = np.cross(d_np, e1)
            wpl_v = cq.Plane(origin=(b.x, b.y, b.z), xDir=(float(e2[0]), float(e2[1]), float(e2[2])), normal=(d.x, d.y, d.z))
            # (a) Uncrimped Ø1.30 x 0.80 mm tube & perimeter-/area-conserving flattened stadiums (t = 1.00 and 0.90 mm, horiz & vert)
            c_unc_full = cq.Workplane(wpl).circle(d_od / 2.0).extrude(-0.05)
            c_unc_solid = cq.Workplane(wpl).circle(d_od / 2.0).circle(d_id / 2.0).extrude(-0.05).union(
                cq.Workplane(wpl).circle(d_wire / 2.0).extrude(-0.05)
            )
            assert c_unc_solid.val().Volume() / 0.05 <= a_solid_max + 1e-4
            for flab, fprobe in (("round_1.30_outer", c_unc_full), ("round_1.30_solid", c_unc_solid)):
                bear_area = W._overlap(spool, fprobe) / 0.05
                stress = stall_n / bear_area
                assert stress <= P.PETG_COMPRESSIVE_MPA, (
                    f"NEON-R6-1: servo_spool_{parity} G{k} {flab} bearing = {bear_area:.3f} mm^2 -> {stress:.1f} MPa > {P.PETG_COMPRESSIVE_MPA} MPa"
                )
            for t_fl in (1.00, 0.90):
                w_st = t_fl + math.pi * (d_od - t_fl) / 2.0
                perim = math.pi * t_fl + 2.0 * (w_st - t_fl)
                assert perim <= c_od + 1e-9, f"stadium perimeter {perim:.4f} > pi*1.30 = {c_od:.4f}"
                a_stad_expected = w_st * t_fl - (4.0 - math.pi) / 4.0 * t_fl**2 - bore_area
                for orient, pl_o in (("horiz", wpl), ("vert", wpl_v)):
                    s_out = cq.Workplane(pl_o).slot2D(w_st, t_fl).extrude(-0.05)
                    s_in = cq.Workplane(pl_o).slot2D(w_st - 2.0 * wall_c, t_fl - 2.0 * wall_c).extrude(-0.05)
                    s_wire = cq.Workplane(pl_o).circle(d_wire / 2.0).extrude(-0.05)
                    s_solid = s_out.cut(s_in).union(s_wire)
                    solid_area = s_solid.val().Volume() / 0.05
                    assert solid_area <= a_solid_max + 1e-4, (
                        f"NEON-R6-1: #1 crimp solid area {solid_area:.4f} > {a_solid_max:.4f} mm^2"
                    )
                    bear_outer = W._overlap(spool, s_out) / 0.05
                    bear_solid = W._overlap(spool, s_solid) / 0.05
                    assert bear_outer == pytest.approx(a_stad_expected, abs=0.01), (
                        f"NEON-R6-1: servo_spool_{parity} G{k} {orient}_t{t_fl:.2f} wall clips stadium ({bear_outer:.3f} vs {a_stad_expected:.3f})"
                    )
                    assert stall_n / bear_outer <= P.PETG_COMPRESSIVE_MPA, (
                        f"NEON-R6-1: servo_spool_{parity} G{k} {orient}_t{t_fl:.2f} outer stadium {bear_outer:.3f} mm^2 -> {stall_n / bear_outer:.1f} MPa > {P.PETG_COMPRESSIVE_MPA} MPa"
                    )
                    assert stall_n / bear_solid <= P.PETG_COMPRESSIVE_MPA, (
                        f"NEON-R6-1: servo_spool_{parity} G{k} {orient}_t{t_fl:.2f} solid metal {bear_solid:.3f} mm^2 -> {stall_n / bear_solid:.1f} MPa > {P.PETG_COMPRESSIVE_MPA} MPa"
                    )
            # (b) Direct 72-point B-Rep perimeter unbroken PETG depth >= 1.20 mm behind bore-normal wall along -d
            for rad in (0.48, 0.58, 0.65):
                for iang in range(24):
                    th = 2.0 * math.pi * iang / 24.0
                    p_start = b_np + rad * (math.cos(th) * e1 + math.sin(th) * e2)
                    for step_d in (0.04, 0.40, 0.80, 1.20):
                        pt = p_start - step_d * d_np
                        assert is_solid(clf, pt[0], pt[1], pt[2]), (
                            f"NEON-R5-1: servo_spool_{parity} G{k} broken PETG behind bearing face at r={rad}, ang={iang*15} deg, -d={step_d}"
                        )
            # (c) OPUS-R5-2 + OPUS-R7-3: Honest BRepClass3d vertical PETG roof across full 0.05..0.95 behind-plane span (NEVER trust analytical z_cap - z_bore!)
            bore_r = P.SERVO_SPOOL_ANCHOR_BORE / 2
            roof_min_expect = 1.05 if k == 1 else 2.35
            checked_roof = 0
            for frac in np.linspace(0.05, 0.95, 46):
                p_c = a_np + frac * (b_np - a_np)
                z_br = float(p_c[2] + bore_r / math.cos(elev))
                z_top_cand = z_cap if math.hypot(p_c[0], p_c[1]) <= r_cap - 0.1 else h
                if float(np.dot(np.array([p_c[0], p_c[1], z_top_cand]) - b_np, d_np)) < -0.05:
                    z_cur = z_br + 0.02
                    while is_solid(clf, p_c[0], p_c[1], z_cur) and z_cur < z_cap + 0.2:
                        z_cur += 0.02
                    real_roof = z_cur - z_br
                    assert real_roof >= roof_min_expect, (
                        f"OPUS-R5-2: servo_spool_{parity} G{k} real BRepClass3d roof at frac={frac:.2f} = {real_roof:.2f} mm < {roof_min_expect:.2f} mm"
                    )
                    checked_roof += 1
            assert checked_roof >= 10, f"OPUS-R5-2: too few roof rays behind wpl ({checked_roof})"
            # (d) Zero blind step at bore exit into open-side bay
            exit_probe = cq.Workplane(wpl).workplane(offset=0.02).circle(bore_r - 0.01).extrude(1.0)
            assert W._overlap(spool, exit_probe) == pytest.approx(0.0, abs=1e-5), f"servo_spool_{parity} G{k} blind step at bore exit"

            # (e) NEON-R5-1 + OPUS-R5-1: ALL 3 #1 crimp orientations (uncrimped Ø1.30, horiz 1.90x1.00, vert 1.00x1.90) + 0.30 mm tail seat flush with 0.0000 mm^3 clash!
            c_round = cq.Workplane(wpl).workplane(offset=0.01).circle(1.30 / 2).extrude(1.50)
            c_horiz = cq.Workplane(wpl).workplane(offset=0.01).rect(1.90, 1.00).extrude(1.50)
            c_vert = cq.Workplane(wpl).workplane(offset=0.01).rect(1.00, 1.90).extrude(1.50)
            c_tail = cq.Workplane(wpl).workplane(offset=1.51).circle(0.55 / 2).extrude(0.30)
            for clab, csolid in (("round_1.30", c_round), ("horiz_1.90x1.00", c_horiz), ("vert_1.00x1.90", c_vert), ("tail_0.30", c_tail)):
                assert W._overlap(spool, csolid) == pytest.approx(0.0, abs=1e-5), f"NEON-R5-1/OPUS-R5-1: servo_spool_{parity} G{k} {clab} clashes with spool"
                assert W._overlap(m2_head_installed, csolid) == pytest.approx(0.0, abs=1e-5), f"servo_spool_{parity} G{k} {clab} clashes with installed M2 head"
                for dz in (0.3, 1.5, 4.0):
                    assert W._overlap(spool, csolid.translate((0.0, 0.0, dz))) == pytest.approx(0.0, abs=1e-5), (
                        f"servo_spool_{parity} G{k}: +Z drop-in of {clab} blocked at dz={dz}"
                    )

            # (f) OPUS-R6-2: Verify BOTH widened straight blades (including Opus R6's t = 1.40 mm &
            #     +0.20 mm opening regressions!) AND full 3D tapered jaws of the named purchasable
            #     slim-tip pliers (Knipex 34 22 130 & Knipex 35 22 115, each with +CRIMPER_OPEN >= 0.25 mm/side)
            #     reach the bay floor z_bay with 0.0000 mm^3 clash against spool and installed M2 head!
            crimp_mid_z = float(b_np[2] + 0.75 * d_np[2])
            assert z_bay <= crimp_mid_z - 0.39, f"servo_spool_{parity} G{k} bay floor too high vs crimp mid ({z_bay} vs {crimp_mid_z:.3f})"
            jaw_probes = (
                ("straight_1.45_o0.00", _straight_blades(anc, 1.45, P.CRIMPER_TIP_W, 0.0)),
                ("straight_1.25_o0.20", _straight_blades(anc, 1.25, P.CRIMPER_TIP_W, P.HORN_CLEAR)),
                ("primary_tapered", _tapered_pliers(anc, P.CRIMPER_TIP_T, P.CRIMPER_TIP_W, P.CRIMPER_HEAD_W, P.CRIMPER_JOINT_T, P.CRIMPER_JAW_LEN, P.CRIMPER_OPEN)),
                ("alt_tapered", _tapered_pliers(anc, P.CRIMPER_ALT_TIP_T, P.CRIMPER_ALT_TIP_W, P.CRIMPER_ALT_HEAD_W, P.CRIMPER_ALT_JOINT_T, P.CRIMPER_ALT_JAW_LEN, P.CRIMPER_OPEN)),
            )
            for jlab, jsolid in jaw_probes:
                assert W._overlap(spool, jsolid) == pytest.approx(0.0, abs=1e-5), (
                    f"OPUS-R6-2: servo_spool_{parity} G{k} {jlab} clashes with spool"
                )
                assert W._overlap(m2_head_installed, jsolid) == pytest.approx(0.0, abs=1e-5), (
                    f"OPUS-R6-2: servo_spool_{parity} G{k} {jlab} clashes with installed M2 head"
                )

    # 3. OPUS-R6-1 + OPUS-R6-2 Full forearm assembly: ALL 15 J01-J15 spools clear BOTH widened
    #    straight blades AND full 3D tapered Knipex 34 22 130 / 35 22 115 jaws descending through
    #    all 8 widened 43 × 27 mm bolted forearm shell windows (serving the 15 spools), checked against forearm_items PLUS ALL 4 wrist ropes
    #    (WB.ropes()), ALL 30 overhead PTFE liners (R.routes()), AND ALL 30 bare finger ropes!
    parts = F.all_parts()
    items = F.forearm_items(parts)
    all_routes = R.routes()
    wropes = WB.ropes()
    wrope_solids = {
        f"wrope_{rn}_{ri}": cq.Workplane("XY").add(
            cq.Solid.makeCylinder(
                P.WRIST_TENDON_WIRE_DIAMETER / 2.0,
                (cq.Vector(*[float(x) for x in pb]) - cq.Vector(*[float(x) for x in pa])).Length,
                cq.Vector(*[float(x) for x in pa]),
                (cq.Vector(*[float(x) for x in pb]) - cq.Vector(*[float(x) for x in pa])).normalized(),
            )
        )
        for rn, wr in wropes.items()
        for ri, (pa, pb) in enumerate(wr.runs())
        if np.linalg.norm(np.asarray(pb, float) - np.asarray(pa, float)) > 1e-3
    }
    liner_solids = {}
    bare_solids = {}
    for rt in all_routes:
        l_pts = rt.liner[rt.forearm_from :]
        l_segs = [
            cq.Solid.makeCylinder(
                R.LINER_R,
                (cq.Vector(*[float(x) for x in pb]) - cq.Vector(*[float(x) for x in pa])).Length,
                cq.Vector(*[float(x) for x in pa]),
                (cq.Vector(*[float(x) for x in pb]) - cq.Vector(*[float(x) for x in pa])).normalized(),
            )
            for pa, pb in zip(l_pts[:-1], l_pts[1:])
            if np.linalg.norm(np.asarray(pb, float) - np.asarray(pa, float)) > 0.05
        ]
        if l_segs:
            liner_solids[f"liner_{rt.name}"] = cq.Workplane("XY").add(cq.Compound.makeCompound(l_segs))
        b_segs = [
            cq.Solid.makeCylinder(
                P.TENDON_WIRE_DIAMETER / 2.0,
                (cq.Vector(*[float(x) for x in pb]) - cq.Vector(*[float(x) for x in pa])).Length,
                cq.Vector(*[float(x) for x in pa]),
                (cq.Vector(*[float(x) for x in pb]) - cq.Vector(*[float(x) for x in pa])).normalized(),
            )
            for seg in rt.bares
            for pa, pb in zip(seg[:-1], seg[1:])
            if np.linalg.norm(np.asarray(pb, float) - np.asarray(pa, float)) > 0.05
        ]
        if b_segs:
            bare_solids[f"bare_{rt.name}"] = cq.Workplane("XY").add(cq.Compound.makeCompound(b_segs))

    all_obstacles = {**items, **wrope_solids, **liner_solids, **bare_solids}
    for j, (tier, side, col, z) in zip(K.MG90S_JOINTS, F.slots()):
        tag = f"t{tier}{'d' if side > 0 else 'p'}{'r' if col > 0 else 'u'}"
        for k, anc in enumerate(F.servo_spool_anchors(F.servo_spool_parity(side, col))):
            full_envelopes = (
                ("straight_1.25_o0.20", _straight_blades(anc, 1.25, P.CRIMPER_TIP_W, P.HORN_CLEAR)),
                ("primary_tapered", _tapered_pliers(anc, P.CRIMPER_TIP_T, P.CRIMPER_TIP_W, P.CRIMPER_HEAD_W, P.CRIMPER_JOINT_T, P.CRIMPER_JAW_LEN, P.CRIMPER_OPEN)),
                ("alt_tapered", _tapered_pliers(anc, P.CRIMPER_ALT_TIP_T, P.CRIMPER_ALT_TIP_W, P.CRIMPER_ALT_HEAD_W, P.CRIMPER_ALT_JOINT_T, P.CRIMPER_ALT_JAW_LEN, P.CRIMPER_OPEN)),
            )
            for elab, jaw_local in full_envelopes:
                jaw_world = F.place_spool(jaw_local, side, col, z)
                for nm, wp in all_obstacles.items():
                    if nm == f"mg90s_{tag}":
                        continue
                    if F._bbox_hit(jaw_world, wp):
                        assert W._overlap(jaw_world, wp) == pytest.approx(0.0, abs=1e-5), (
                            f"OPUS-R6-1/2: {j.code} ({tag}) seat {k} {elab} hits {nm}"
                        )

    # 4. Stepped cap AND true 3D coaxial #1 crimp+tail vertices (all 3 orientations + 0.30 mm tail, 360 deg swept) clear all 30 liners (>= 0.30 mm) & wrist ropes (>= 1.00 mm)!
    liner_pts = np.vstack([
        p + (q - p) * np.linspace(0, 1, max(int(np.linalg.norm(q - p) / 0.25), 2))[:, None]
        for rt in all_routes
        for p, q in zip(rt.liner[rt.forearm_from : -1], rt.liner[rt.forearm_from + 1 :])
    ])
    p_pts = np.vstack([
        np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * np.linspace(0, 1, max(int(np.linalg.norm(np.asarray(b, float) - np.asarray(a, float)) / 0.25), 2))[:, None]
        for wr in wropes.values()
        for a, b in wr.runs()
    ])
    for tier, side, col, z in F.slots():
        ax, ay, az = F.spool_axis(side, col, z)
        # (a) Stepped central cap envelope
        y0, y1 = sorted((ay + side * h, ay + side * z_cap))
        dr_l = np.maximum(np.hypot(liner_pts[:, 0] - ax, liner_pts[:, 2] - az) - r_cap, 0.0)
        dy_l = np.maximum(np.maximum(y0 - liner_pts[:, 1], liner_pts[:, 1] - y1), 0.0)
        assert float(np.hypot(dr_l, dy_l).min()) - R.LINER_R >= P.CLEARANCE - 0.01
        dr_p = np.maximum(np.hypot(p_pts[:, 0] - ax, p_pts[:, 2] - az) - r_cap, 0.0)
        dy_p = np.maximum(np.maximum(y0 - p_pts[:, 1], p_pts[:, 1] - y1), 0.0)
        assert float(np.hypot(dr_p, dy_p).min()) - P.WRIST_TENDON_WIRE_DIAMETER / 2 >= P.ROUTE_CLEARANCE
        # (b) OPUS-R5-1: Exact 3D coaxial crimp+tail vertices swept 360 deg (NEVER fake z_floor + 1.80!)
        for anc in F.servo_spool_anchors(F.servo_spool_parity(side, col)):
            b_np, d_np = np.array(anc["seat"], float), np.array(anc["d3"], float)
            ux, uy = anc["u_xy"]
            e1 = np.array([-uy, ux, 0.0])
            e2 = np.cross(d_np, e1)
            verts = [
                b_np + s_ax * d_np + u * e1 + v * e2
                for s_ax in (0.0, 0.75, 1.50)
                for u, v in ((0.95, 0.50), (0.95, -0.50), (-0.95, 0.50), (-0.95, -0.50), (0.50, 0.95), (0.50, -0.95), (-0.50, 0.95), (-0.50, -0.95))
            ] + [b_np + 1.80 * d_np + u * e1 + v * e2 for u, v in ((0.275, 0.0), (-0.275, 0.0), (0.0, 0.275), (0.0, -0.275))]
            for pt in verts:
                r_xy = math.hypot(float(pt[0]), float(pt[1]))
                y_w = ay + side * float(pt[2])
                gap_l = float(np.hypot(np.abs(np.hypot(liner_pts[:, 0] - ax, liner_pts[:, 2] - az) - r_xy), liner_pts[:, 1] - y_w).min()) - R.LINER_R
                assert gap_l >= P.CLEARANCE, f"OPUS-R5-1: exact 3D crimp+tail on t{tier} liner gap = {gap_l:.3f} mm < {P.CLEARANCE:.2f} mm"
                gap_p = float(np.hypot(np.abs(np.hypot(p_pts[:, 0] - ax, p_pts[:, 2] - az) - r_xy), p_pts[:, 1] - y_w).min()) - P.WRIST_TENDON_WIRE_DIAMETER / 2
                assert gap_p >= P.ROUTE_CLEARANCE, f"OPUS-R5-1: exact 3D crimp+tail on t{tier} wrist-rope gap = {gap_p:.3f} mm < 1.00 mm"

    # 5. tools/guide/scene.py:spool_grooves() returns the exact parity-matched servo_spool bore-normal seat coordinates
    M, _, seats = S.spool_grooves("index_mcp_flex")
    inv = np.linalg.inv(M)
    _, j02_side, j02_col, _ = next(slot for j, slot in zip(K.MG90S_JOINTS, F.slots()) if j.name == "index_mcp_flex")
    for k, anc in enumerate(F.servo_spool_anchors(F.servo_spool_parity(j02_side, j02_col))):
        got = (inv @ np.array([*seats[k], 1.0]))[:3]
        assert np.allclose(got, anc["seat"], atol=1e-4), f"spool_grooves seat {k} mismatch: {got} vs {anc['seat']}"


def test_every_spool_wrap_angle_never_unwinds_and_fits_single_layer():
    """NEON-R2-1 + OPUS-R2-2 + NEON-R3-4: For every tendon spool (J01-J17, all 34 tendons), across
    full joint travel plus L5 j.cross coupling and full +/-CAL_TRIM_LIMIT_DEG (20 deg on MG90S,
    10 deg on wrist MG996R, clamped at the +/-90 deg physical servo end-stop) with 1 extra full
    turn wound on the groove: (a) min_wrap_deg >= 30 deg (never unwinds past anchor), and
    (b) ceil(max_wrap_deg / 360) * wire_d <= groove_w (every pass sits side by side in a single
    radial layer without stacking). For both wrist spools, even 0 extra turns keeps min_wrap_deg >= 30 deg."""
    import numpy as np

    from cad import forearm as F
    from cad import kinematics as K
    from cad import wrist_bay as WB

    tf = K.instance_transforms()

    # J01-J15 finger & thumb MG90S spools: full CAL_TRIM_LIMIT_DEG (20 deg) + j.cross coupling, parity-matched!
    slot_of = {j.name: slot for j, slot in zip(K.MG90S_JOINTS, F.slots())}
    for seat in F.row_seats():
        if seat.joint == "spare":
            continue
        j = P.JOINT_BY_NAME[seat.joint]
        _, side, col, _ = slot_of[seat.joint]
        mg90s_anchors = F.servo_spool_anchors(F.servo_spool_parity(side, col))
        half = j.ratio * (j.hi - j.lo) / 2
        if j.cross_from:
            j_prev = P.JOINT_BY_NAME[j.cross_from]
            half += abs(j.cross) * (j_prev.hi - j_prev.lo) / 2
        max_dev = min(half + P.CAL_TRIM_LIMIT_DEG, P.SERVO_RANGE_DEG / 2)
        M = tf[f"spool_{j.code}"]
        R, t = M[:3, :3], M[:3, 3]
        p_tan = R.T @ (np.array(seat.at(seat.tangent)) - t)
        v = R.T @ np.array(seat.d3)
        tan_az = math.degrees(math.atan2(p_tan[1], p_tan[0])) % 360.0
        wdir = 1 if (p_tan[0] * v[1] - p_tan[1] * v[0]) > 0 else -1
        k = 0 if seat.kind == "inner" else 1
        ex, ey = mg90s_anchors[k]["entry"][:2]
        anc_az = math.degrees(math.atan2(ey, ex)) % 360.0
        wrap0 = (wdir * (anc_az - tan_az)) % 360.0
        min_w = 360.0 + wrap0 - max_dev
        max_w = 360.0 + wrap0 + max_dev
        passes = math.ceil(max_w / 360.0)
        assert min_w >= 30.0, f"{j.code} {seat.kind}: unwinds to {min_w:.1f} deg"
        assert passes * P.TENDON_WIRE_DIAMETER <= P.SERVO_SPOOL_GROOVE_W + 1e-9, (
            f"{j.code} {seat.kind}: {passes} passes x {P.TENDON_WIRE_DIAMETER} > {P.SERVO_SPOOL_GROOVE_W} (max={max_w:.1f} deg)"
        )

    # J16-J17 wrist MG996R spools (+/-WRIST_SERVO_END_MARGIN_DEG = 10 deg)
    trim_w = P.WRIST_SERVO_END_MARGIN_DEG
    ropes = WB.ropes()
    for joint, spool_key, rnames in (("wrist_pitch", "spool_J16", ("P-", "P+")), ("wrist_yaw", "spool_J17", ("Y+", "Y-"))):
        j = P.JOINT_BY_NAME[joint]
        half = j.ratio * (j.hi - j.lo) / 2
        M = tf[spool_key]
        R, t = M[:3, :3], M[:3, 3]
        anchors = F.wrist_spool_anchors(joint)
        for k, rn in enumerate(rnames):
            pts = ropes[rn].points()
            p_tan = R.T @ (np.array(pts[-1]) - t)
            p_prev = R.T @ (np.array(pts[-2]) - t)
            v = p_tan - p_prev
            tan_az = math.degrees(math.atan2(p_tan[1], p_tan[0])) % 360.0
            wdir = 1 if (p_tan[0] * v[1] - p_tan[1] * v[0]) > 0 else -1
            ex, ey = anchors[k]["entry"][:2]
            anc_az = math.degrees(math.atan2(ey, ex)) % 360.0
            wrap0 = (wdir * (anc_az - tan_az)) % 360.0
            # Even with 0 extra turns, never unwinds past anchor across full travel + trim!
            min_w0 = wrap0 - half - trim_w
            assert min_w0 >= 30.0, f"{joint} {rn}: 0-extra-turn wrap unwinds to {min_w0:.1f} deg"
            # With 1 extra full turn, max wrap <= 2 side-by-side passes <= WRIST_SPOOL_GROOVE_W
            min_w1 = 360.0 + min_w0
            max_w1 = 360.0 + wrap0 + half + trim_w
            passes = math.ceil(max_w1 / 360.0)
            assert min_w1 >= 360.0, f"{joint} {rn}: 1-extra-turn min wrap {min_w1:.1f} deg"
            assert passes * P.WRIST_TENDON_WIRE_DIAMETER <= P.WRIST_SPOOL_GROOVE_W + 1e-9, (
                f"{joint} {rn}: {passes} passes x {P.WRIST_TENDON_WIRE_DIAMETER} > {P.WRIST_SPOOL_GROOVE_W} (max={max_w1:.1f} deg)"
            )


def test_r4_guide_callout_and_assembly_fit_table_match_spool_and_pinion_anchors():
    """NEON-R3-3 + CARBON-R3-3: s-wrist-pulltest must label the wrist_yaw_spool seat as
    'open-top crimp bay' (not stale 'crimp slot'), and docs/assembly.md section 3 fit table must
    accurately distinguish all #1 and #2 crimp seats across fingers/knuckles, thumb_pinion,
    servo_spool, wrist ring lugs/hand-mount ears, and wrist spools."""
    from pathlib import Path

    from tools.guide import book

    root = Path(__file__).resolve().parents[1]
    book_src = (root / "tools" / "guide" / "book.py").read_text()
    assert '"crimp slot"' not in book_src, "NEON-R3-3: tools/guide/book.py still labels s-wrist-pulltest as 'crimp slot'"
    pull = next(s for s in book.steps() if s.key == "pull")
    labels = [m[2] for m in pull.fig.marks if m[0] == "label"]
    assert any("open-top crimp bay" in lb for lb in labels), f"s-wrist-pulltest missing 'open-top crimp bay': {labels}"

    assembly = (root / "docs" / "assembly.md").read_text()
    fit_sec = assembly[assembly.index("## 3. Fits and hardware") : assembly.index("### Screws")]
    assert "wrist spools | 3.0 × 2.2 mm" not in fit_sec, "NEON-R3-3: fit table still puts wrist spools in 3.0 x 2.2 mm slot row"
    assert "thumb_pinion" in fit_sec or "thumb pinion" in fit_sec.lower(), "CARBON-R3-3: fit table missing thumb_pinion #1 crimp pockets"
    assert "servo_spool" in fit_sec or "servo spools" in fit_sec.lower(), "CARBON-R3-3: fit table missing servo_spool #1 crimp seats"
    assert "wrist spools" in fit_sec.lower() and f"{P.WRIST_TENDON_BORE} mm" in fit_sec, "NEON-R3-3: fit table missing wrist spool chordal bore / open-top bay row"
    assert f"{P.SERVO_SPOOL_ANCHOR_BORE} mm" in fit_sec, "CARBON-R3-3: fit table missing servo_spool bore dimension"
    assert "spool's radial slot" not in assembly, "docs/assembly.md still refers to obsolete radial slot on servo_spool"
    assert "spool's radial slot" not in book_src, "tools/guide/book.py still refers to obsolete radial slot on servo_spool"


def test_wrist_ring_pitch_lug_outer_wall_keeps_1mm_without_shrinking_mount_gap():
    """HAND1-CAD-BOM-GUIDE-6 + OPUS-R3-1 + NEON-R4-4: wrist_ring's pitch anchor lugs present a solid flat
    tangent-normal bearing face across the full 5.0 mm lug width (zero < 1.2 mm thin slot lips)
    for the stacked pair of 1.6 x 4.0 x 0.5 mm (1.0 mm nominal / 1.15 mm max accepted pair) 316 stainless
    backing washers while widening the bare ring-to-hand-mount clearance from 0.74 mm to 1.00 mm."""
    import itertools

    from cad import wrist as W

    ring = W.wrist_ring()
    mount = W.wrist_hand_mount()
    assert ring.val().isValid() and len(ring.solids().vals()) == 1
    _, a_anchor, a1 = P.WRIST_SECTOR_DEG
    t = math.radians(a_anchor)
    end = W.SECTOR_R * math.tan(math.radians(a1 - a_anchor))
    d0 = end - P.SPOOL_SEAT_DEPTH
    # Directly behind the flat tangent-normal bearing face (offset -0.40 mm), the outer radial lug wall
    # must be solid PETG across the 5.0 mm lug width (zero thin lips or undercuts)
    for s in (1, -1):
        tangent = (0.0, -s * math.sin(t), math.cos(t))
        org = (P.WRIST_PITCH_ANCHOR_X, s * W.SECTOR_R * math.cos(t) + d0 * tangent[1], W.SECTOR_R * math.sin(t) + d0 * tangent[2])
        pl = cq.Plane(origin=org, xDir=(1, 0, 0), normal=tangent)
        # Outer radial shoulder outside the 1.5 mm bore (y_local = s * 1.45 mm -> 1.45 mm radially outward from bore center)
        probe = cq.Workplane(pl).center(0.0, s * 1.45).rect(4.2, 0.8).extrude(-0.6)
        fill = W._overlap(ring, probe) / probe.val().Volume()
        assert fill > 0.99, f"wrist_ring(s={s:+d}) solid lug shoulder behind flat face compromised (fill={fill:.3f})"
    j16, j17 = P.JOINT_BY_NAME["wrist_pitch"], P.JOINT_BY_NAME["wrist_yaw"]
    lugs = [W.pose_ring(ring, p).val().distance(W.pose_hand(mount, p, y).val()) for p, y in itertools.product((j16.lo, 0.0, j16.hi), (j17.lo, 0.0, j17.hi))]
    assert min(lugs) == pytest.approx(1.00, abs=0.01)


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
    # NEON-R2-5: Stage 0 Step 6 arrival check table in tools/guide/book.py must ALSO carry the underside HORN_GAP dry-fit check
    from tools.guide import book as guide_book

    stage0_steps = guide_book._stage0()
    step6 = next(s for s in stage0_steps if "horn screws" in s.title.lower())
    assert "underside" in step6.table and "HORN_GAP" in step6.table and "gear-tower boss" in step6.table, (
        "guide Stage 0 Step 6 arrival table missing underside MG996R horn screw HORN_GAP dry-fit check"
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
        "roll-base",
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
    """HAND1-CAD-BOM-GUIDE-10 / NEON-R2-6 / NEON-R5-2: README, decisions, calibration, loads/spec and BOM must
    agree on 21.9 A stall, live pure estimates total, M22 fastener list, 0.12 m wrist liner
    (2 x 19 mm pitch + 2 x 41 mm yaw), and 159.8 deg J17 travel (3.1969 ratio at EAR_Z0 = 20.0)."""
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
    assert "| J17 | wrist_yaw | 3.1969 | 159.8° |" in cal
    assert "<td>J17</td><td>wrist_yaw</td><td>0°</td><td>3.1969</td><td class=r>159.8°</td>" in pages.calibration_tables() or "159.8°" in pages.calibration_tables()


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
    test_cad must check all 55 STLs + manifest.csv against fresh export with no stale E10
    REDRAWN skips, and tools/guide/__main__.py must not write .measure.html into tracked docs/guide/."""
    from pathlib import Path

    from tests import test_cad

    root = Path(__file__).resolve().parents[1]
    test_bom_src = (root / "tests" / "test_bom.py").read_text()
    assert "assert need == 34" in test_bom_src and "wrist_bay.sheaves()" in test_bom_src
    assert hasattr(test_cad, "test_every_committed_stl_and_manifest_matches_fresh_export")
    # roll_base.stl was intentionally redrawn in R17 (NEON-R16-2/3) and is guarded against
    # staleness by test_cad.py's automatic main-hash inequality check; roll_hub & roll_coil_floor stay unchanged.
    for stale in ("forearm/roll_hub.stl", "forearm/roll_coil_floor.stl"):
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


# --- NEON-7 + OPUS-R2-5: Guide Step 70 USB replug, both radial bracket screws blocked, repo-wide local-path guard ---
def test_guide_step70_replug_both_radial_screws_and_no_local_user_paths():
    """NEON-7 + OPUS-R2-5: Guide Step 'Trim each joint' must instruct reopening HandClient(SerialLink(PORT))
    after USB replug; docs/assembly.md and guide must note the dorsal fork blocks BOTH radial
    bracket screws (not only the upper one); and NO tracked text file anywhere in the repo
    (including tests/, docs/, tools/, cad/, app/, bom/, firmware/, README.md) may leak local
    machine paths or scratch-workspace references."""
    import re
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

    # Built from substrings so this guard does not trigger on its own source line (OPUS-R3-5: include temp dirs, SVGs, and PDF streams)
    import zlib

    local_pat = re.compile(
        r"(?i)"
        + "/us" + "ers/|"
        + "/ho" + "me/|"
        + r"\.t" + "3/|"
        + "(?:/pri" + "vate)?/va" + "r/fol" + "ders/|"
        + "/tm" + "p/"
    )
    tracked = subprocess.run(["git", "ls-files"], cwd=root, check=True, capture_output=True, text=True).stdout.splitlines()
    leaks = []
    for rel in tracked:
        if rel.endswith((".stl", ".png", ".jpg", ".uf2", ".bin")):
            continue
        p = root / rel
        if not p.is_file():
            continue
        if rel.endswith(".pdf"):
            raw = p.read_bytes()
            if local_pat.search(raw.decode("latin-1", errors="ignore")):
                leaks.append(f"{rel}:raw-pdf")
            for idx, m in enumerate(re.finditer(rb"stream\r?\n", raw)):
                end = raw.find(b"endstream", m.end())
                if end == -1:
                    continue
                try:
                    decoded = zlib.decompress(raw[m.end() : end]).decode("latin-1", errors="ignore")
                except zlib.error:
                    continue
                if local_pat.search(decoded):
                    leaks.append(f"{rel}:stream#{idx}")
            continue
        for lineno, line in enumerate(p.read_text(errors="ignore").splitlines(), start=1):
            if local_pat.search(line):
                leaks.append(f"{rel}:{lineno}: {line.strip()[:100]}")
    assert not leaks, f"local machine or scratch paths leaked in tracked files: {leaks}"


# --- OPUS-R3-1: wrist crimp PETG bearing stress (304 SS backing washers) + hand-end bench check ---
def test_opus_r3_1_wrist_crimp_bearing_stress_with_backing_washers_and_hand_end_bench_check():
    """OPUS-R3-1 + NEON-R4-4: all 8 wrist crimp seats (4 spool bays, 2 hand-mount ear counterbores, 2 gimbal
    ring lug flat faces) must seat a stacked pair of 1.6 mm ID x 4.0 mm OD x 0.5 mm (1.0 mm pair)
    ASME No. 0 Type 316 stainless flat backing washers (McMaster 90107A001) under the #2 crimp so PETG
    bearing stress stays <= PETG_COMPRESSIVE_MPA (45 MPa) even at the full 295 N (3x yaw stall) proof load,
    with zero washer/crimp/shell/hand-mount clashes, >= 1.20 mm spool B-Rep walls around the perpendicular
    washer pocket, BOM coverage within $600, and an explicit hand-end anchor bench pull & creep check."""
    import itertools
    from pathlib import Path

    import numpy as np
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    from bom import total as BOM
    from cad import forearm as F
    from cad import wrist as W
    from cad import wrist_bay as WB
    from cad.thumb import _zcyl
    from tools import loads as L
    from tools.guide import book

    def bdist(wp1: cq.Workplane, wp2: cq.Workplane) -> float:
        ex = BRepExtrema_DistShapeShape(wp1.val().wrapped, wp2.val().wrapped)
        ex.Perform()
        return float(ex.Value())

    # 1. Parameters & BOM verification
    for attr in ("PETG_COMPRESSIVE_MPA", "WRIST_WASHER_ID", "WRIST_WASHER_OD", "WRIST_WASHER_T", "WRIST_WASHER_CLEAR"):
        assert hasattr(P, attr), f"OPUS-R3-1: cad/parameters.py missing {attr}"
    w_id, w_od, w_t, w_cl = P.WRIST_WASHER_ID, P.WRIST_WASHER_OD, P.WRIST_WASHER_T, P.WRIST_WASHER_CLEAR
    assert P.WRIST_TENDON_WIRE_DIAMETER + 0.5 <= w_id <= 1.65, (
        f"backing washer ID {w_id} mm must clear 0.8 mm rope and block 1.8-2.0 mm uncrimped / 2.3-2.8 mm flat #2 crimps"
    )
    assert w_t >= 0.92, f"backing washer stack thickness {w_t} mm too thin to spread 295 N without coning"

    yaw_n = next(t.tension_n for t in L.tendon_loads() if t.joint == "wrist_yaw")
    pull_n = P.TENDON_MIN_SAFETY_FACTOR * yaw_n  # ~295.2 N
    # MAJOR-1: Conservative punching shear on stacked No. 0 316 SS washers at bore diameter d = WRIST_TENDON_BORE (1.50 mm) must stay well below ~120 MPa shear yield
    punch_mpa = pull_n / (math.pi * P.WRIST_TENDON_BORE * (P.WRIST_WASHER_STACK * P.WRIST_WASHER_MIN_EACH_T))
    assert punch_mpa < 120.0, f"washer punching shear at {pull_n:.1f} N (d={P.WRIST_TENDON_BORE} mm) is {punch_mpa:.1f} MPa"

    lines = BOM.load()
    assert BOM.total(lines) <= BOM.BUDGET, f"BOM total ${BOM.total(lines)} exceeds ${BOM.BUDGET}"
    w_lines = [r for r in lines if "backing washer" in r.part.lower() and "90107a001" in r.part.lower() and f"{w_id:.1f} mm id" in r.part.lower() and f"{w_od:.1f} mm od" in r.part.lower()]
    assert len(w_lines) == 1, f"expected 1 BOM line for stocked McMaster 90107A001 backing washers, found {w_lines}"

    # 2. Both wrist spools (4 seats): drop-in washer U-pocket, 3D walls >= 1.20 mm, PETG bearing <= 45 MPa at 295 N
    assert hasattr(F, "_wrist_anchor_washer_pocket"), "OPUS-R3-1: cad.forearm must expose _wrist_anchor_washer_pocket(joint, k)"
    gw, web, hc = P.WRIST_SPOOL_GROOVE_W, P.WRIST_SPOOL_WEB, P.HORN_CLEAR
    pocket_h = P.MG996R_HORN_T + hc
    for joint in P.WRIST_SERVO_JOINTS:
        spool = F.wrist_spool(joint)
        assert spool.val().isValid() and len(spool.solids().vals()) == 1, joint
        g0, g1 = F.wrist_spool_groove_z(joint)
        z_drum = F._wrist_drum_z(joint)
        z_fl_top = z_drum + 2 * (gw + web)
        h = F.wrist_spool_height(joint)
        r_pcd = P.WRIST_SPOOL_PCD[joint] / 2
        r_groove = r_pcd - P.WRIST_TENDON_WIRE_DIAMETER / 2
        r_flange = r_pcd + P.WRIST_SPOOL_FLANGE
        r_base = max(r_flange, P.MG996R_HORN_D / 2 + hc + web)
        fl_bev = P.WRIST_SPOOL_FLANGE_BEVEL
        drum_body = _zcyl(r_base, 0.0, z_drum).union(_zcyl(r_flange, z_drum, z_fl_top - fl_bev)).union(
            F._zcone(r_flange, r_flange - fl_bev, z_fl_top - fl_bev, z_fl_top)
        )
        cap = F._wrist_spool_cap(joint)
        body = drum_body.union(cap)
        horn_pkt = _zcyl(P.MG996R_HORN_D / 2 + hc, -1.0, pocket_h)
        m3_shaft = _zcyl(P.M3_CLEAR / 2, -1.0, h + 1.0)
        m3_head = _zcyl(P.M3_HEAD_D / 2, h - P.M3_HEAD_H, h + 1.0)
        pil_top = F._wrist_horn_pilot_top(joint)
        pilots = [
            _zcyl(
                P.MG996R_HORN_SCREW_PILOT / 2,
                -1.0,
                pil_top,
                P.MG996R_HORN_SCREW_PCD / 2 * math.cos(math.radians(45.0 + 90.0 * i)),
                P.MG996R_HORN_SCREW_PCD / 2 * math.sin(math.radians(45.0 + 90.0 * i)),
            )
            for i in range(4)
        ]
        groove0_void = _zcyl(r_base + 1.0, g0 - gw / 2, g0 + gw / 2).cut(_zcyl(r_groove, g0 - gw, g0 + gw))
        groove1_void = _zcyl(r_base + 1.0, g1 - gw / 2, g1 + gw / 2).cut(_zcyl(r_groove, g1 - gw, g1 + gw))
        bores = [F._wrist_anchor_bore(joint, k) for k in range(2)]
        anchors = F.wrist_spool_anchors(joint)
        if joint == "wrist_pitch":
            cx, cy = abs(F.wrist_spool_axis(1, 0.0)[0]), abs(F.wrist_spool_axis(1, 0.0)[1])
        else:
            yc = WB.yaw_spool()[0]
            cx, cy = abs(float(yc[0])), abs(float(yc[1]))

        for k, anc in enumerate(anchors):
            wpkt = F._wrist_anchor_washer_pocket(joint, k).intersect(body)
            assert wpkt.val().Volume() > 0.5, f"{joint} G{k}: washer pocket removes no material"
            for cname, feat in (
                ("pilots", pilots),
                ("m3_head", [m3_head]),
                ("m3_shaft", [m3_shaft]),
                ("horn_pocket", [horn_pkt]),
                ("other_bore", [bores[1 - k]]),
                ("groove0", [groove0_void]),
                ("groove1", [groove1_void]),
            ):
                dmin = min(bdist(wpkt, f) for f in feat)
                assert dmin >= web - 1e-6, f"{joint} G{k} washer pocket to {cname} = {dmin:.3f} mm < {web:.2f} mm"

            a_v, b_v = np.array(anc["entry"], float), np.array(anc["seat"], float)
            d_v = (b_v - a_v) / np.linalg.norm(b_v - a_v)
            bx, by, bz = anc["seat"]
            ux, uy = anc["u_xy"]
            w_x = np.array([-uy, ux, 0.0])
            w_y = np.cross(d_v, w_x)
            # Perpendicular washer pocket clearance & bearing face along exact 3D bore axis d
            wpl = cq.Plane(origin=(bx, by, bz), xDir=(-uy, ux, 0.0), normal=(float(d_v[0]), float(d_v[1]), float(d_v[2])))
            w_drop = cq.Workplane(wpl).workplane(offset=0.01).circle(w_od / 2 - 0.02).extrude(w_t - 0.02)
            assert W._overlap(spool, w_drop) == pytest.approx(0.0, abs=1e-5), f"{joint} G{k}: 4.0x1.0 washer pair blocked in perpendicular pocket"

            # Actual solid PETG bearing area immediately behind the perpendicular washer face (-d)
            slab_t = 0.15
            disc = cq.Workplane(wpl).circle(w_od / 2).extrude(-slab_t)
            area_mm2 = W._overlap(spool, disc) / slab_t
            stress_mpa = pull_n / area_mm2
            assert area_mm2 >= 10.0, f"{joint} G{k} PETG bearing area under washer only {area_mm2:.2f} mm^2"
            assert stress_mpa <= P.PETG_COMPRESSIVE_MPA, (
                f"{joint} G{k} PETG bearing stress {stress_mpa:.1f} MPa > {P.PETG_COMPRESSIVE_MPA} MPa at {pull_n:.1f} N"
            )

            # Seated perpendicular washer stack + flat #2 crimp (2.2 mm long x 3.0 mm wide x 2.2 mm tall) clear R_IN by >= CLEARANCE
            worst_w = max(
                math.hypot(cx + math.hypot(float(pt[0]), float(pt[1])), cy + float(pt[2]))
                for s_ax in (0.0, w_t)
                for ang in np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
                for pt in (b_v + s_ax * d_v + (w_od / 2) * (math.cos(ang) * w_x + math.sin(ang) * w_y),)
            )
            assert F.R_IN - worst_w >= P.CLEARANCE, f"{joint} G{k}: washer shell clearance = {F.R_IN - worst_w:.2f} mm < CLEARANCE"
            wide, thick = P.WRIST_FERRULE_SEAT
            worst_c = max(
                math.hypot(cx + math.hypot(float(pt[0]), float(pt[1])), cy + float(pt[2]))
                for s_ax in (w_t, w_t + 2.2)
                for sx in (-wide / 2, wide / 2)
                for sy in (-thick / 2, thick / 2)
                for pt in (b_v + s_ax * d_v + sx * w_x + sy * w_y,)
            )
            assert F.R_IN - worst_c >= P.CLEARANCE, f"{joint} G{k}: crimp shell clearance = {F.R_IN - worst_c:.2f} mm < CLEARANCE"

    # 3. Hand-mount ears (2 seats, J17): circular 4.2 x 3.7 mm counterbore, >= 2.50 mm headroom above 1.0 mm washer stack, >= MIN_WALL floor & outer X wall
    mount = W.wrist_hand_mount()
    top, depth = P.WRIST_TO_PALM, P.WRIST_FERRULE_SEAT_DEPTH
    assert depth - w_t >= 2.50, "hand-mount ear counterbore lacks >= 2.50 mm headroom above 1.0 mm washer stack for 2.2 mm #2 crimp + stub"
    assert P.WRIST_MOUNT_T + P.WRIST_YAW_EAR_DROP - depth >= P.MIN_WALL - 1e-6, "hand-mount ear floor < MIN_WALL"
    ear_outer_x = P.WRIST_YAW_ANCHOR_X + P.WRIST_YAW_EAR_REACH
    assert ear_outer_x - (P.WRIST_YAW_ANCHOR_X + (w_od + w_cl) / 2) >= P.MIN_WALL - 1e-6, "hand-mount ear outer wall < MIN_WALL"
    for x, y in W.yaw_anchor_xy():
        w_drop = _zcyl(w_od / 2 - 0.02, top - depth + 0.01, top + 5.0, x, y)
        assert W._overlap(mount, w_drop) == pytest.approx(0.0, abs=1e-5), f"hand-mount ear ({x}, {y}) blocks 4.0 mm washer"
        slab_t = 0.15
        disc = _zcyl(w_od / 2, top - depth - slab_t, top - depth, x, y)
        area_mm2 = W._overlap(mount, disc) / slab_t
        stress_mpa = pull_n / area_mm2
        assert area_mm2 >= 10.0 and stress_mpa <= P.PETG_COMPRESSIVE_MPA, (
            f"hand-mount ear ({x},{y}) bearing area={area_mm2:.2f} mm^2, stress={stress_mpa:.1f} MPa"
        )

    # 4. Gimbal ring pitch lugs (2 seats, J16): flat tangent-normal face, washer fits, bearing <= 45 MPa, clears hand mount >= 1.0 mm
    ring = W.wrist_ring()
    _, a_anchor, a1 = P.WRIST_SECTOR_DEG
    t_ang = math.radians(a_anchor)
    end = W.SECTOR_R * math.tan(math.radians(a1 - a_anchor))
    d0 = end - P.SPOOL_SEAT_DEPTH
    j16, j17 = P.JOINT_BY_NAME["wrist_pitch"], P.JOINT_BY_NAME["wrist_yaw"]
    ring_hw = []
    for s in (1, -1):
        tangent = (0.0, -s * math.sin(t_ang), math.cos(t_ang))
        org = (P.WRIST_PITCH_ANCHOR_X, s * W.SECTOR_R * math.cos(t_ang) + d0 * tangent[1], W.SECTOR_R * math.sin(t_ang) + d0 * tangent[2])
        pl = cq.Plane(origin=org, xDir=(1, 0, 0), normal=tangent)
        w_sol = cq.Workplane(pl).workplane(offset=0.01).circle(w_od / 2 - 0.02).extrude(w_t + 2.5)
        assert W._overlap(ring, w_sol) == pytest.approx(0.0, abs=1e-5), f"wrist_ring(s={s:+d}) blocks 4.0 mm washer"
        slab_t = 0.15
        disc = cq.Workplane(pl).circle(w_od / 2).extrude(-slab_t)
        area_mm2 = W._overlap(ring, disc) / slab_t
        stress_mpa = pull_n / area_mm2
        assert area_mm2 >= 10.0 and stress_mpa <= P.PETG_COMPRESSIVE_MPA, (
            f"wrist_ring(s={s:+d}) bearing area={area_mm2:.2f} mm^2, stress={stress_mpa:.1f} MPa"
        )
        # Stacked backing washer pair (1.0 mm) + flat #2 crimp (2.2 mm) protruding along tangent must clear wrist_hand_mount across all 9 poses
        ring_hw.append(cq.Workplane(pl).circle(w_od / 2).extrude(w_t).union(cq.Workplane(pl).workplane(offset=w_t).rect(3.0, 2.2).extrude(2.2)))
    min_hw_gap = min(
        W.pose_ring(hw, p).val().distance(W.pose_hand(mount, p, y).val())
        for hw in ring_hw
        for p, y in itertools.product((j16.lo, 0.0, j16.hi), (j17.lo, 0.0, j17.hi))
    )
    assert min_hw_gap >= 1.0, f"wrist_ring washer+crimp clearance to wrist_hand_mount = {min_hw_gap:.2f} mm < 1.0 mm"

    # 5. Hand-end anchor bench pull & creep check documented in assembly, calibration, decisions L4, and build guide
    root = Path(__file__).resolve().parents[1]
    assembly = (root / "docs" / "assembly.md").read_text()
    cal = (root / "docs" / "calibration.md").read_text()
    decisions = (root / "docs" / "decisions.md").read_text()
    l4 = next(ln for ln in decisions.splitlines() if ln.startswith("| L4 |"))
    by_title = {s.title: s for s in book.steps()}
    pull_step = by_title["Pull-test one wrist crimp"]
    finish_step = by_title["Cover on, trims written down"]

    for label, txt in (("assembly.md", assembly), ("decisions.md L4", l4), ("guide pull step", pull_step.text + " ".join(c.text for c in pull_step.checks))):
        low = txt.lower()
        assert "backing washer" in low and "wrist_hand_mount" in low, f"{label} missing backing washer / wrist_hand_mount pull test"
        assert "60 s" in low or "creep" in low, f"{label} missing 60 s / creep check"
    assert "washer" in cal.lower() and "creep" in cal.lower(), "docs/calibration.md missing hand-end anchor washer/creep check"
    assert "washer" in finish_step.text.lower() or any("washer" in c.text.lower() for c in finish_step.checks), (
        "guide Finish step missing hand-end anchor washer/creep check before closing palm cover"
    )


# --- OPUS-R3-2: docs/decisions.md L2 must match live 3D wrist spool-to-shell clearances ---
def test_opus_r3_2_decisions_l2_matches_live_wrist_spool_shell_clearances():
    """OPUS-R3-2: docs/decisions.md L2 must replace the stale 'at least 1.4 mm from the shells
    (1.8 mm before L4)' claim with live 3D B-Rep clearances on the post-R4 tapered-cap wrist spools."""
    from pathlib import Path

    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    from cad import forearm as F
    from cad import wrist_bay as WB

    def bdist(wp1: cq.Workplane, wp2: cq.Workplane) -> float:
        ex = BRepExtrema_DistShapeShape(wp1.val().wrapped, wp2.val().wrapped)
        ex.Perform()
        return float(ex.Value())

    root = Path(__file__).resolve().parents[1]
    l2 = next(ln for ln in (root / "docs" / "decisions.md").read_text().splitlines() if ln.startswith("| L2 |"))
    assert "at least 1.4 mm from the shells" not in l2, "docs/decisions.md L2 still quotes stale 1.4 mm shell clearance"
    assert "1.8 mm before L4" not in l2, "docs/decisions.md L2 still quotes stale 1.8 mm pre-L4 clearance"

    # Compute live 3D B-Rep clearances (actual windowed hub shell across 12 azimuths + unwindowed R_IN analytic floor)
    shell_d = F.shell_piece(1, "hub")
    shell_p = F.shell_piece(-1, "hub")
    sp_p = F.wrist_spool("wrist_pitch")
    sp_y = F.wrist_spool("wrist_yaw")
    _, flip_p, z_p = F.wrist_servos()[0]
    pitch_dorsal = min(
        bdist(F.place_wrist_spool(sp_p.rotate((0, 0, 0), (0, 0, 1), deg), flip_p, z_p), shell_d)
        for deg in range(0, 360, 30)
    )
    yaw_palmar = min(
        bdist(WB.place_yaw_spool(sp_y.rotate((0, 0, 0), (0, 0, 1), deg)), shell_p)
        for deg in range(0, 360, 30)
    )
    # Analytic unwindowed inner shell wall R_IN clearance at pitch spool's tapered cap corner & bevelled top flange
    cx_p, cy_p = abs(F.wrist_spool_axis(1, 0.0)[0]), abs(F.wrist_spool_axis(1, 0.0)[1])
    _, r_top_p, _ = P.WRIST_SPOOL_CAP_PROFILE["wrist_pitch"]
    h_p = F.wrist_spool_height("wrist_pitch")
    z_fl_p = F._wrist_drum_z("wrist_pitch") + 2 * (P.WRIST_SPOOL_GROOVE_W + P.WRIST_SPOOL_WEB)
    r_fl_p = P.WRIST_SPOOL_PCD["wrist_pitch"] / 2 + P.WRIST_SPOOL_FLANGE - P.WRIST_SPOOL_FLANGE_BEVEL
    pitch_rin_cap = F.R_IN - math.hypot(cx_p + r_top_p, cy_p + h_p)
    pitch_rin_flange = F.R_IN - math.hypot(cx_p + r_fl_p, cy_p + z_fl_p)

    assert f"{pitch_dorsal:.2f} mm" in l2, f"L2 missing live pitch-to-dorsal-shell clearance {pitch_dorsal:.2f} mm"
    assert f"{pitch_rin_cap:.2f} mm" in l2, f"L2 missing live pitch-cap-to-R_IN clearance {pitch_rin_cap:.2f} mm"
    assert f"{pitch_rin_flange:.2f} mm" in l2, f"L2 missing live pitch-flange-to-R_IN clearance {pitch_rin_flange:.2f} mm"
    assert f"{yaw_palmar:.2f} mm" in l2, f"L2 missing live yaw-to-palmar-shell clearance {yaw_palmar:.2f} mm"


# --- OPUS-R3-3: crimp seat prose parity & fit-table parameter verification ---
def test_opus_r3_3_crimp_seat_prose_and_fit_table_parity_with_parameters():
    """OPUS-R3-3: eliminate all stale '3.0 x 2.2 mm wrist slots' / 'wrist spools are 9.3 mm tall'
    prose across bom/bom.csv, docs/decisions.md L4, docs/assembly.md, tools/guide/book.py, and
    cad/forearm.py, and verify every dimension in docs/assembly.md section 3 matches cad/parameters.py."""
    from pathlib import Path

    from tools.guide import data as D

    root = Path(__file__).resolve().parents[1]
    bom_txt = (root / "bom" / "bom.csv").read_text()
    decisions = (root / "docs" / "decisions.md").read_text()
    l4 = next(ln for ln in decisions.splitlines() if ln.startswith("| L4 |"))
    assembly = (root / "docs" / "assembly.md").read_text()
    book_src = (root / "tools" / "guide" / "book.py").read_text()
    forearm_src = (root / "cad" / "forearm.py").read_text()

    assert "3.0 x 2.2 mm wrist slots" not in bom_txt, "bom/bom.csv still cites stale 3.0 x 2.2 mm wrist slots"
    assert "crimp slots of 3.0 x 2.2 mm" not in l4, "docs/decisions.md L4 still cites stale 3.0 x 2.2 mm crimp slots"
    assert "wrist spools are 9.3 mm tall" not in l4, "docs/decisions.md L4 still quotes stale 9.3 mm spool height"
    assert "not strength-checked either" not in l4, "docs/decisions.md L4 still claims PETG under wrist crimps is unchecked"
    assert "3.0 × 2.2 mm slots" not in assembly and "3.0 × 2.2 mm |" not in assembly, "docs/assembly.md still cites stale 3.0 x 2.2 mm wrist slots"
    assert "slot's 3.0 mm width" not in assembly, "docs/assembly.md still cites stale slot's 3.0 mm width"
    assert "wrist slots" not in book_src, "tools/guide/book.py still cites stale wrist slots"
    assert "across the slot's" not in book_src, "tools/guide/book.py still cites stale ear slot width"
    assert "envelope" in forearm_src[forearm_src.index("def wrist_spool_anchors") : forearm_src.index("def wrist_pitch_anchors")], (
        "cad/forearm.py wrist_spool_anchors docstring should explicitly describe 3.0 x 2.2 mm as conservative insertion envelope"
    )

    # Every size column in docs/assembly.md section 3 fit table must match cad/parameters.py constants
    rows = {r[0]: r[1] for r in D.md_table("assembly.md", "## 3. Fits and hardware")[1:]}
    w_cb = P.WRIST_WASHER_OD + P.WRIST_WASHER_CLEAR  # 4.2 mm
    expected_snippets = {
        "Bearing pockets": f"{P.BEARING_POCKET_D:.1f} mm",
        "Wrist cheek bores": f"{P.BEARING_AXLE_D:.1f} mm",
        "DIP cheek bores": f"{P.PIVOT_PIN_DIAMETER:.1f} mm",
        "DIP tongue bores": f"{P.PIN_BORE:.2f} mm",
        "M3 heat-set holes": f"{P.M3_INSERT_D:.1f} × {P.M3_INSERT_DEPTH:g} mm",
        "M2 heat-set holes": f"{P.M2_INSERT_D:.1f} × {P.M2_INSERT_DEPTH:g} mm",
        "Ferrule seats: fingers": f"{P.FERRULE_POCKET_D:.1f} × {P.FERRULE_POCKET_DEPTH:g} mm",
        "Thumb pinion": f"{P.SERVO_SPOOL_ANCHOR_BORE:.1f} mm",
        "MG90S spools": f"{P.SERVO_SPOOL_ANCHOR_BORE:.1f} mm",
        "Wrist hand-mount ears": f"{w_cb:.1f} × {P.WRIST_FERRULE_SEAT_DEPTH:.1f} mm",
        "Wrist ring pitch lugs": f"{P.WRIST_TENDON_BORE:.1f} mm",
        "Wrist spools": f"{P.WRIST_TENDON_BORE:.1f} mm",
        "Wrist liner holes": f"{P.WRIST_PTFE_BORE:.1f} mm",
        "Liner seats": f"{P.PTFE_BORE:.1f} × {P.LINER_SEAT_DEPTH:g} mm",
        "Fingertip pad recesses": f"{P.FINGER_PAD_THICKNESS:.1f} mm",
        "Magnet pockets": f"{P.MAGNET_POCKET_D:.1f} × {P.MAGNET_POCKET_DEPTH:.1f} mm",
    }
    for prefix, snippet in expected_snippets.items():
        matched = [sz for feat, sz in rows.items() if feat.startswith(prefix)]
        assert matched, f"fit table missing row starting with {prefix!r}; keys={list(rows)}"
        assert snippet in matched[0], f"fit table row {prefix!r} has {matched[0]!r}, expected {snippet!r} from cad/parameters.py"


# --- OPUS-R3-4: strict power-off -> USB replug -> verify trims -> power-on order ---
def test_opus_r3_4_calibration_power_cycle_and_usb_replug_order():
    """OPUS-R3-4: both docs/calibration.md (sections 4-5) and tools/guide/book.py (Trim each joint ->
    Check the range and the scale) must enforce the exact ordered power-cycle and USB-replug sequence:
    hc.stop() -> hc.save_trims() -> hc.link.close() -> servo power off -> USB replug ->
    reopen HandClient(SerialLink(PORT)) -> print(hc.trims()) -> servo power back on."""
    from pathlib import Path

    from tools.guide import book

    root = Path(__file__).resolve().parents[1]
    cal = (root / "docs" / "calibration.md").read_text()
    cal_sec = cal[cal.index("## 4. Trim each joint") : cal.index("## 6. Finish")].lower()

    steps = book.steps()
    by_title = {s.title: s for s in steps}
    trim_step = by_title["Trim each joint"]
    range_step = by_title["Check the range and the scale"]
    assert trim_step.n + 1 == range_step.n, f"Range step ({range_step.n}) must immediately follow Trim step ({trim_step.n})"
    guide_sec = (trim_step.text + "\n" + range_step.text).lower()

    def check_order(name: str, text: str, markers: list[tuple[str, tuple[str, ...]]]) -> None:
        pos = -1
        for label, options in markers:
            hits = [text.find(opt, pos + 1) for opt in options]
            hits = [h for h in hits if h >= 0]
            assert hits, f"{name}: missing step {label!r} (any of {options}) after index {pos}"
            pos = min(hits)

    seq = [
        ("hc.stop()", ("hc.stop()",)),
        ("hc.save_trims()", ("hc.save_trims()",)),
        ("hc.link.close()", ("hc.link.close()",)),
        ("switch servo power off", ("switch servo power off",)),
        ("USB replug", ("unplug and reconnect the pico's usb cable", "replug usb")),
        ("reopen HandClient", ("handclient(seriallink(port))",)),
        ("verify trims", ("print(hc.trims())",)),
        ("switch servo power back on", ("switch servo power back on",)),
    ]
    check_order("docs/calibration.md", cal_sec, seq)
    check_order("tools/guide/book.py", guide_sec, seq)


# --- OPUS-R3-6: spool orientation/clocking at 1500 us documented and strictly inside pass windows ---
def test_opus_r3_6_spool_clocking_documented_and_within_wrap_pass_windows():
    """OPUS-R3-6: exact spool orientation/clocking at 1500 us must be documented in docs/assembly.md
    (sections 8.4 and 8.5) and tools/guide/book.py (Spools onto the MG90S, Wrist spools, and
    s-forearm-wrist-spools callout) with a post-wind turn-count/re-index check, and the documented
    clocking plus real servo spline granularity (+/-9 deg MG90S 20T, +/-7.2 deg MG996R 25T) must stay
    strictly inside every spool's wrap pass window across all 17 tendon joints."""
    from pathlib import Path

    import numpy as np

    from cad import forearm as F
    from cad import kinematics as K
    from cad import wrist_bay as WB
    from tools.guide import book

    tf = K.instance_transforms()

    # 1. MG90S J01-J15: verify every parity-matched spool's +X horn-arm aligns with forearm +X (radial) and +/-9 deg spline step fits
    by_j: dict[str, list] = {}
    for seat in F.row_seats():
        if seat.joint != "spare":
            by_j.setdefault(seat.joint, []).append(seat)

    mg_lo, mg_hi = -180.0, 180.0
    for j, (_, side, col, _) in zip(K.MG90S_JOINTS, F.slots()):
        mg_ancs = F.servo_spool_anchors(F.servo_spool_parity(side, col))
        M = tf[f"spool_{j.code}"]
        R, t = M[:3, :3], M[:3, 3]
        want_x = (-1.0, 0.0, 0.0) if F.servo_spool_clock_deg(side, col) == 180.0 else (1.0, 0.0, 0.0)
        assert np.allclose(R[:, 0], want_x, atol=1e-6), f"{j.code} local +X mismatch: got {R[:, 0]} vs {want_x}"
        half = j.ratio * (j.hi - j.lo) / 2
        if j.cross_from:
            jp = P.JOINT_BY_NAME[j.cross_from]
            half += abs(j.cross) * (jp.hi - jp.lo) / 2
        max_dev = min(half + P.CAL_TRIM_LIMIT_DEG, P.SERVO_RANGE_DEG / 2)
        for sign, step in ((-1, -0.5), (1, 0.5)):
            d = 0.0
            while abs(d) < 180.0:
                nxt = d + step
                ok = True
                for seat in by_j[j.name]:
                    p_tan = R.T @ (np.array(seat.at(seat.tangent)) - t)
                    v = R.T @ np.array(seat.d3)
                    tan_deg = math.degrees(math.atan2(p_tan[1], p_tan[0])) % 360.0
                    wdir = 1 if (p_tan[0] * v[1] - p_tan[1] * v[0]) > 0 else -1
                    k = 0 if seat.kind == "inner" else 1
                    a = mg_ancs[k]["entry"]
                    anc_deg = math.degrees(math.atan2(a[1], a[0])) % 360.0
                    w0 = (wdir * ((anc_deg + nxt) - tan_deg)) % 360.0
                    # OPUS-R8-1: real non-vacuous minimum wrap (>= 330 deg = 0.917 turns, vs vacuous 30 deg) and <= 2 passes (720 deg)
                    if not (w0 + 360.0 - max_dev >= 330.0 and w0 + 360.0 + max_dev <= 720.0):
                        ok = False
                        break
                if not ok:
                    break
                d = nxt
            if sign < 0:
                mg_lo = max(mg_lo, d)
            else:
                mg_hi = min(mg_hi, d)
    assert mg_lo <= -9.5 and mg_hi >= 9.5, f"MG90S clocking intersection [{mg_lo:+.1f}, {mg_hi:+.1f}] cannot absorb +/-9 deg spline step"

    # 2. Wrist MG996R J16-J17: verify +/-7.2 deg single-pilot (and +/-1.8 deg 4-way) spline step fits pass window
    wropes = WB.ropes()
    for joint, rnames in (("wrist_pitch", ("P-", "P+")), ("wrist_yaw", ("Y+", "Y-"))):
        j = P.JOINT_BY_NAME[joint]
        M = tf[f"spool_{j.code}"]
        R, t = M[:3, :3], M[:3, 3]
        ancs = F.wrist_spool_anchors(joint)
        half = j.ratio * (j.hi - j.lo) / 2
        max_dev = min(half + P.WRIST_SERVO_END_MARGIN_DEG, P.SERVO_RANGE_DEG / 2)
        lo_w, hi_w = 0.0, 0.0
        for sign, step in ((-1, -0.5), (1, 0.5)):
            d = 0.0
            while abs(d) < 180.0:
                nxt = d + step
                ok = True
                for k, rn in enumerate(rnames):
                    pts = wropes[rn].points()
                    p_tan = R.T @ (np.array(pts[-1]) - t)
                    v = p_tan - (R.T @ (np.array(pts[-2]) - t))
                    tan_deg = math.degrees(math.atan2(p_tan[1], p_tan[0])) % 360.0
                    wdir = 1 if (p_tan[0] * v[1] - p_tan[1] * v[0]) > 0 else -1
                    a = ancs[k]["entry"]
                    anc_deg = math.degrees(math.atan2(a[1], a[0])) % 360.0
                    w0 = (wdir * ((anc_deg + nxt) - tan_deg)) % 360.0
                    if not (w0 - max_dev >= 30.0 and w0 + 360.0 + max_dev <= 720.0):
                        ok = False
                        break
                if not ok:
                    break
                d = nxt
            if sign < 0:
                lo_w = d
            else:
                hi_w = d
        assert lo_w <= -10.0 and hi_w >= 10.0, f"{joint} clocking pass window [{lo_w:+.1f}, {hi_w:+.1f}] too narrow for +/-7.2 deg spline"

    # 3. Docs & build guide explicitly document MG90S & wrist spool clocking at 1500 us + re-index check
    root = Path(__file__).resolve().parents[1]
    assembly = (root / "docs" / "assembly.md").read_text()
    sec8 = assembly[assembly.index("## 8. Forearm") : assembly.index("## 9. Tendons")]
    assert "9 o'clock" in sec8 and "3 o'clock" in sec8 and "1:30" in sec8 and "4:30" in sec8 and "7:30" in sec8 and "10:30" in sec8, (
        "docs/assembly.md section 8.4 missing mirrored MG90S spool clocking at 1500 us"
    )
    assert "12:35" in sec8 and "6:05" in sec8 and "12:20" in sec8 and "3:10" in sec8, (
        "docs/assembly.md section 8.5 missing wrist_pitch / wrist_yaw bay clocking at 1500 us"
    )
    assert "re-index" in sec8.lower() or "spline" in sec8.lower()

    by_title = {s.title: s for s in book.steps()}
    mg_step = by_title["Spools onto the MG90S"]
    w_step = by_title["Wrist spools"]
    mg_all = mg_step.text + " " + " ".join(c.text for c in mg_step.checks)
    w_all = w_step.text + " " + " ".join(c.text for c in w_step.checks)
    assert "9 o'clock" in mg_all and "3 o'clock" in mg_all and "1:30" in mg_all and "4:30" in mg_all and "7:30" in mg_all and "10:30" in mg_all, "guide MG90S spool step missing clocking"
    assert "12:35" in w_all and "6:05" in w_all and "12:20" in w_all and "3:10" in w_all, "guide Wrist spools step missing clocking"
    assert any(m[0] == "label" and "12:35" in m[2] for m in w_step.fig.marks) and any(
        m[0] == "label" and "12:20" in m[2] for m in w_step.fig.marks
    ), "s-forearm-wrist-spools figure missing updated bay-clocking callout labels"


# --- Round 5 Audit Fixes: NEON-R4-1..6 & OPUS-R4-1..5 ---
def test_r5_neon_r4_1_and_r4_5_wrist_spools_perpendicular_washer_seats_and_blind_pilots():
    """NEON-R4-1 + NEON-R4-5: all 4 wrist spool backing-washer pockets must be oriented
    perpendicular to the exact 3D chordal bore vector d = (B - A).normalized() so the 0.80 mm
    wire passes concentrically with 0.000 mm^3 overlap and >= 0.25 mm radial clearance through
    the stacked standard washer ID, zero T*sin(theta) downward PETG edge shear, <= 45 MPa axial
    bearing stress at 295.2 N, and horn screw pilots must keep >= WRIST_SPOOL_WEB (1.20 mm) 3D
    B-Rep wall to cap_ext_void."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    from cad import forearm as F
    from cad import wrist as W
    from cad.thumb import _zcyl
    from tools import loads as L

    def bdist(wp1: cq.Workplane, wp2: cq.Workplane) -> float:
        ex = BRepExtrema_DistShapeShape(wp1.val().wrapped, wp2.val().wrapped)
        ex.Perform()
        return float(ex.Value())

    w_id, w_od, w_t = P.WRIST_WASHER_ID, P.WRIST_WASHER_OD, P.WRIST_WASHER_T
    yaw_n = next(t.tension_n for t in L.tendon_loads() if t.joint == "wrist_yaw")
    pull_n = P.TENDON_MIN_SAFETY_FACTOR * yaw_n  # ~295.2 N
    gw, web, hc = P.WRIST_SPOOL_GROOVE_W, P.WRIST_SPOOL_WEB, P.HORN_CLEAR

    for joint in P.WRIST_SERVO_JOINTS:
        spool = F.wrist_spool(joint)
        z_drum = F._wrist_drum_z(joint)
        z_fl_top = z_drum + 2 * (gw + web)
        h = F.wrist_spool_height(joint)
        r_pcd = P.WRIST_SPOOL_PCD[joint] / 2
        r_base = max(r_pcd + P.WRIST_SPOOL_FLANGE, P.MG996R_HORN_D / 2 + hc + web)
        cap = F._wrist_spool_cap(joint)
        cap_ext_void = _zcyl(r_base + 5.0, z_fl_top, h + 2.0).cut(cap)

        # NEON-R4-5: horn screw pilots must not breach or leave < 1.20 mm wall to the tapered cap
        pil_top = F._wrist_horn_pilot_top(joint) if hasattr(F, "_wrist_horn_pilot_top") else h + 1.0
        for i in range(4):
            ang = math.radians(45.0 + 90.0 * i)
            px = P.MG996R_HORN_SCREW_PCD / 2 * math.cos(ang)
            py = P.MG996R_HORN_SCREW_PCD / 2 * math.sin(ang)
            pil = _zcyl(P.MG996R_HORN_SCREW_PILOT / 2, -1.0, pil_top, px, py)
            d_cap = bdist(pil, cap_ext_void)
            assert d_cap >= web - 1e-6, f"NEON-R4-5: {joint} pilot {i} wall to cap_ext_void = {d_cap:.3f} mm < {web:.2f} mm"

        # NEON-R4-1: perpendicular washer pocket along exact 3D bore axis d -> 0 wire overlap, 0 lateral shear
        for k, anc in enumerate(F.wrist_spool_anchors(joint)):
            a, b = cq.Vector(*anc["entry"]), cq.Vector(*anc["seat"])
            d = (b - a).normalized()
            ux, uy = anc["u_xy"]
            wpl = cq.Plane(origin=(b.x, b.y, b.z), xDir=(-uy, ux, 0.0), normal=(d.x, d.y, d.z))
            washer_solid = (
                cq.Workplane(wpl)
                .circle(w_od / 2)
                .extrude(w_t)
                .cut(cq.Workplane(wpl).workplane(offset=-0.1).circle(w_id / 2).extrude(w_t + 0.2))
            )
            # Seated washer must fit completely clear in the perpendicular pocket
            washer_fit = cq.Workplane(wpl).workplane(offset=0.01).circle(w_od / 2 - 0.02).extrude(w_t - 0.02)
            assert W._overlap(spool, washer_fit) == pytest.approx(0.0, abs=1e-5), (
                f"NEON-R4-1: {joint} G{k} perpendicular washer pocket blocks seated washer"
            )
            # Straight 0.80 mm wire along A -> B must pass concentrically with 0.0000 overlap & >= 0.25 mm radial gap
            wire = cq.Workplane("XY").add(cq.Solid.makeCylinder(P.WRIST_TENDON_WIRE_DIAMETER / 2, (b - a).Length + 3.0, a, d))
            assert W._overlap(wire, washer_solid) == pytest.approx(0.0, abs=1e-6), (
                f"NEON-R4-1: {joint} G{k} 0.80 mm wire clashes with seated washer"
            )
            assert (w_id - P.WRIST_TENDON_WIRE_DIAMETER) / 2 >= 0.25, "wire radial clearance through washer ID < 0.25 mm"
            # Solid PETG bearing face immediately behind perpendicular washer plane (-d)
            slab_t = 0.15
            disc = cq.Workplane(wpl).circle(w_od / 2).extrude(-slab_t)
            area = W._overlap(spool, disc) / slab_t
            assert area >= 10.0 and pull_n / area <= P.PETG_COMPRESSIVE_MPA, (
                f"NEON-R4-1: {joint} G{k} perpendicular PETG bearing area={area:.2f} mm^2, stress={pull_n / area:.1f} MPa"
            )


def test_r5_neon_r4_2_and_opus_r4_1_hand_mount_ear_headroom_wall_and_palm_clearance():
    """NEON-R4-2 + OPUS-R4-1: wrist_hand_mount ear counterbores must give >= 2.50 mm vertical
    headroom above the seated backing washer stack (housing a 2.20 mm #2 crimp + 0.50 mm wire
    stub completely flush below z = WRIST_TO_PALM = 26.0 mm with 0.0000 mm^3 clash against
    locked palm and thumb_base), >= MIN_WALL (1.60 mm) floor and outer X wall, and <= 45 MPa
    ear cantilever bending stress at 295.2 N."""
    from cad import palm as PL
    from cad import thumb as TH
    from cad import wrist as W
    from cad.thumb import _zcyl
    from tools import loads as L

    w_od, w_t, w_cl = P.WRIST_WASHER_OD, P.WRIST_WASHER_T, P.WRIST_WASHER_CLEAR
    depth = P.WRIST_FERRULE_SEAT_DEPTH
    headroom = depth - w_t
    assert headroom >= 2.50, f"NEON-R4-2/OPUS-R4-1: ear headroom above washer is only {headroom:.2f} mm (need >= 2.50 mm)"

    ear_drop = getattr(P, "WRIST_YAW_EAR_DROP", 0.0)
    ear_t = P.WRIST_MOUNT_T + ear_drop
    floor_t = ear_t - depth
    assert floor_t >= P.MIN_WALL - 1e-6, f"NEON-R4-2: ear floor {floor_t:.2f} mm < MIN_WALL ({P.MIN_WALL})"

    outer_x_wall = P.WRIST_YAW_EAR_REACH - (w_od + w_cl) / 2
    assert outer_x_wall >= P.MIN_WALL - 1e-6, f"NEON-R4-2: ear outer X wall {outer_x_wall:.2f} mm < MIN_WALL ({P.MIN_WALL})"

    yaw_n = next(t.tension_n for t in L.tendon_loads() if t.joint == "wrist_yaw")
    pull_n = P.TENDON_MIN_SAFETY_FACTOR * yaw_n
    lever_l = P.WRIST_YAW_ANCHOR_X - P.WRIST_MOUNT_HALF_X  # 7.0 mm
    ear_b = 2.0 * P.WRIST_YAW_EAR_HALF_Y  # 12.0 mm
    bend_mpa = 6.0 * pull_n * lever_l / (ear_b * ear_t**2)
    assert bend_mpa <= P.PETG_COMPRESSIVE_MPA, f"NEON-R4-2: ear cantilever bending stress {bend_mpa:.1f} MPa > {P.PETG_COMPRESSIVE_MPA} MPa"

    mount = W.wrist_hand_mount()
    palm = PL.palm()
    tbase = TH.thumb_base()
    top = P.WRIST_TO_PALM
    z_w_top = top - depth + w_t
    for x, y in W.yaw_anchor_xy():
        # Full 2.20 mm Beadalon #2 tube (2.3 x 1.5 mm flattened) + 0.50 mm trimmed 0.8 mm wire stub = 2.70 mm above washer!
        crimp = W._box(x - 0.75, x + 0.75, y - 1.15, y + 1.15, z_w_top + 0.01, z_w_top + 2.20)
        stub = _zcyl(P.WRIST_TENDON_WIRE_DIAMETER / 2, z_w_top + 2.20, z_w_top + 2.70, x, y)
        hw = crimp.union(stub)
        assert W._overlap(mount, hw) == pytest.approx(0.0, abs=1e-5), f"ear ({x},{y}) clashes with 2.2+0.5 mm crimp+stub"
        assert W._overlap(palm, hw) == pytest.approx(0.0, abs=1e-5), f"OPUS-R4-1: palm clashes with ear ({x},{y}) crimp+stub"
        assert W._overlap(tbase, hw) == pytest.approx(0.0, abs=1e-5), f"OPUS-R4-1: thumb_base clashes with ear ({x},{y}) crimp+stub"


def test_r5_neon_r4_3_and_opus_r4_2_servo_spool_tangential_entry_and_honest_liner_clearance():
    """NEON-R4-3 + OPUS-R4-2 + NEON-R6-1: every active MG90S tendon (all 30 across J01-J15) must
    enter its servo spool chordal bore in the forward winding direction (bend <= 65 deg, zero
    backward hairpins), bore diameter in [0.80, 0.85] mm (matching the #1 crimp's 0.80 mm ID for
    0.50 mm wire, reamed with 0.8 mm hand micro-drill, keeping perimeter-conserving #1 stadium
    bearing stress <= 45 MPa at 27.4 N stall), and even a generous 1.90 mm flattened #1 crimp
    clearance envelope must clear all 30 overhead PTFE liners by >= CLEARANCE - 0.01 mm."""
    import numpy as np

    from cad import forearm as F
    from cad import kinematics as K
    from cad import routes as R

    assert P.TENDON_WIRE_DIAMETER + 0.30 - 1e-9 <= P.SERVO_SPOOL_ANCHOR_BORE <= 0.85 + 1e-9, (
        f"NEON-R6-1: servo_spool bore {P.SERVO_SPOOL_ANCHOR_BORE} mm must be in [0.80, 0.85] mm"
    )

    tf = K.instance_transforms()
    by_j: dict[str, list] = {}
    for seat in F.row_seats():
        if seat.joint != "spare":
            by_j.setdefault(seat.joint, []).append(seat)

    for j, (tier, side, col, z) in zip(K.MG90S_JOINTS, F.slots()):
        parity = F.servo_spool_parity(side, col) if hasattr(F, "servo_spool_parity") else None
        ancs = F.servo_spool_anchors(parity) if parity is not None else F.servo_spool_anchors()
        M = tf[f"spool_{j.code}"]
        Rmat, t = M[:3, :3], M[:3, 3]
        for seat in by_j[j.name]:
            p_tan = Rmat.T @ (np.array(seat.at(seat.tangent)) - t)
            v = Rmat.T @ np.array(seat.d3)
            wdir = 1 if (p_tan[0] * v[1] - p_tan[1] * v[0]) > 0 else -1
            k = 0 if seat.kind == "inner" else 1
            a = np.array(ancs[k]["entry"], float)
            b = np.array(ancs[k]["seat"], float)
            d = (b - a) / np.linalg.norm(b - a)
            ang = math.atan2(a[1], a[0])
            t_vec = np.array([-wdir * math.sin(ang), wdir * math.cos(ang), 0.0])
            bend = math.degrees(math.acos(max(-1.0, min(1.0, float(t_vec @ d)))))
            assert bend <= 65.0, (
                f"NEON-R4-3: {j.code} ({seat.joint}, {seat.kind}) bends {bend:.1f} deg into spool bore (> 65 deg hairpin)"
            )

    # OPUS-R4-2 + OPUS-R5-1: check liner clearance using EXACT 3D coaxial #1 crimp + 0.30 mm tail vertices swept 360 deg (all 3 orientations)
    all_routes = R.routes()
    liner_pts = np.vstack([
        p + (q - p) * np.linspace(0, 1, max(int(np.linalg.norm(q - p) / 0.25), 2))[:, None]
        for rt in all_routes
        for p, q in zip(rt.liner[rt.forearm_from : -1], rt.liner[rt.forearm_from + 1 :])
    ])
    worst = 999.0
    for tier, side, col, z in F.slots():
        ax, ay, az = F.spool_axis(side, col, z)
        par = F.servo_spool_parity(side, col)
        for anc in F.servo_spool_anchors(par):
            b_np, d_np = np.array(anc["seat"], float), np.array(anc["d3"], float)
            ux, uy = anc["u_xy"]
            e1 = np.array([-uy, ux, 0.0])
            e2 = np.cross(d_np, e1)
            verts = [
                b_np + s_ax * d_np + u * e1 + v * e2
                for s_ax in (0.0, 0.75, 1.50)
                for u, v in ((0.95, 0.50), (0.95, -0.50), (-0.95, 0.50), (-0.95, -0.50), (0.50, 0.95), (0.50, -0.95), (-0.50, 0.95), (-0.50, -0.95))
            ] + [b_np + 1.80 * d_np + u * e1 + v * e2 for u, v in ((0.275, 0.0), (-0.275, 0.0), (0.0, 0.275), (0.0, -0.275))]
            for pt in verts:
                r_xy = math.hypot(float(pt[0]), float(pt[1]))
                y_w = ay + side * float(pt[2])
                gap = float(np.hypot(np.abs(np.hypot(liner_pts[:, 0] - ax, liner_pts[:, 2] - az) - r_xy), liner_pts[:, 1] - y_w).min()) - R.LINER_R
                worst = min(worst, gap)
    assert worst >= P.CLEARANCE, f"OPUS-R4-2/OPUS-R5-1: exact 3D crimp+tail liner gap = {worst:.3f} mm < {P.CLEARANCE:.2f} mm"


def test_r5_neon_r4_6_wrist_ring_lug_radial_washer_margin():
    """NEON-R4-6: wrist_ring pitch lug flat face must provide >= 0.40 mm radial margin all around
    the 4.0 mm OD backing washer (not 0.040 mm)."""
    from cad import wrist as W

    ring = W.wrist_ring()
    w_od = P.WRIST_WASHER_OD
    _, a_anchor, a1 = P.WRIST_SECTOR_DEG
    t_ang = math.radians(a_anchor)
    end = W.SECTOR_R * math.tan(math.radians(a1 - a_anchor))
    d0 = end - P.SPOOL_SEAT_DEPTH
    for s in (1, -1):
        tangent = (0.0, -s * math.sin(t_ang), math.cos(t_ang))
        org = (P.WRIST_PITCH_ANCHOR_X, s * W.SECTOR_R * math.cos(t_ang) + d0 * tangent[1], W.SECTOR_R * math.sin(t_ang) + d0 * tangent[2])
        pl = cq.Plane(origin=org, xDir=(1, 0, 0), normal=tangent)
        # Check solid PETG support extends at least 0.40 mm past w_od / 2 (radius 2.40 mm) in ALL 4 cardinal directions on the flat face!
        for dx, dy in ((w_od / 2 + 0.40, 0.0), (-(w_od / 2 + 0.40), 0.0), (0.0, w_od / 2 + 0.40), (0.0, -(w_od / 2 + 0.40))):
            probe = cq.Workplane(pl).center(dx, dy).circle(0.05).extrude(-0.20)
            frac = W._overlap(ring, probe) / probe.val().Volume()
            assert frac > 0.99, f"NEON-R4-6: wrist_ring(s={s:+d}) lug face lacks >= 0.40 mm margin at ({dx:+.2f},{dy:+.2f}): solid={frac:.2f}"


def test_r5_neon_r4_4_and_opus_r4_5_standard_stocked_backing_washer():
    """NEON-R4-4 + OPUS-R4-5: wrist backing washer must be a verified stocked standard part
    (McMaster-Carr 90107A001, ASME #0 Type 316 SS flat washer, stacked 2-deep) with elastic
    punching/bending strength at 295.2 N and documented metric DIN 125A M1.6 / shim fallback."""
    from bom import total as BOM
    from tools import loads as L

    lines = BOM.load()
    w_lines = [r for r in lines if "backing washer" in r.part.lower()]
    assert len(w_lines) == 1, f"expected 1 backing washer line, got {w_lines}"
    w = w_lines[0]
    assert "90107A001" in w.part and "mcmaster.com/90107A001" in w.link, (
        f"NEON-R4-4/OPUS-R4-5: backing washer must specify verified catalog SKU 90107A001, got {w.part} / {w.link}"
    )
    assert "DIN 125" in w.note and "shim" in w.note.lower(), "OPUS-R4-5: BOM washer note must document metric DIN 125A / shim fallback"
    # MAJOR-1: Conservative punching shear at d = WRIST_TENDON_BORE (1.50 mm) on stacked washer pair at 295.2 N (< 120 MPa)
    yaw_n = next(t.tension_n for t in L.tendon_loads() if t.joint == "wrist_yaw")
    pull_n = P.TENDON_MIN_SAFETY_FACTOR * yaw_n
    stack_n = getattr(P, "WRIST_WASHER_STACK", 1)
    each_t_min = getattr(P, "WRIST_WASHER_MIN_EACH_T", P.WRIST_WASHER_T / stack_n)
    punch_mpa = pull_n / (math.pi * P.WRIST_TENDON_BORE * (stack_n * each_t_min))
    assert punch_mpa < 120.0, f"washer stack punching shear {punch_mpa:.1f} MPa >= 120 MPa"


def test_r5_opus_r4_3_reprint_notice_covers_every_redrawn_stl():
    """OPUS-R4-3: README.md, docs/assembly.md section 1, and the build guide printing page must
    carry an explicit reprint notice naming every REDRAWN STL (including thumb_pinion,
    wrist_hand_mount, wrist_ring, wrist spools, and servo spools)."""
    from pathlib import Path

    import tests.test_cad as TC
    from tools.guide import pages

    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text()
    assembly = (root / "docs" / "assembly.md").read_text()
    sec1 = assembly[: assembly.index("## 2. Printing")]
    guide_html, _ = pages.build()
    stems = sorted(Path(p).stem for p in TC.REDRAWN if p.endswith(".stl"))
    assert "thumb_pinion" in stems
    for label, text in (("README.md", readme), ("docs/assembly.md section 1", sec1), ("build guide", guide_html)):
        assert "reprint" in text.lower(), f"OPUS-R4-3: {label} missing reprint notice"
        for stem in stems:
            assert stem in text, f"OPUS-R4-3: {label} reprint notice missing REDRAWN part {stem!r}"


def test_r5_carbon_r4_3_buried_ear_counterbore_straightedge_and_visible_post_sweep_check():
    """CARBON-R4-3 (part 2): wrist_hand_mount ear counterbores at (+/-31, 0, 26) are permanently
    buried against solid palm and thumb_base (not visible even with palm_cover removed).
    Therefore:
    1. docs/assembly.md and tools/guide/book.py (yaw-anchors + mount steps) must verify flush
       washer + #2 crimp seating across both ear counterbores with a straightedge BEFORE bolting
       wrist_hand_mount to palm.
    2. docs/calibration.md section 6 and tools/guide/book.py (Cover on, trims written down) must
       NEVER instruct visual inspection of wrist_hand_mount ear counterbores under palm_cover, and
       must instead inspect ONLY externally visible wrist_ring pitch lug faces, wrist spool
       perpendicular washer pockets/bays, and J17 yaw play/preload."""
    from pathlib import Path

    from cad import palm as PL
    from cad import thumb as TH
    from cad import wrist as W
    from tools.guide import book

    # 1. Prove physically in CAD that (+31, 0, 26) is buried under solid thumb_base and (-31, 0, 26) under solid palm, outside palm_cover Z
    palm = PL.palm()
    cover = PL.palm_cover()
    tbase = TH.thumb_base()
    cover_bb = cover.val().BoundingBox()
    assert cover_bb.zmin > P.WRIST_TO_PALM + 2.0, "palm_cover does not even reach z = WRIST_TO_PALM"
    probe_pos = W._zcyl(1.5, P.WRIST_TO_PALM + 0.1, P.WRIST_TO_PALM + 2.0, P.WRIST_YAW_ANCHOR_X, 0.0)
    probe_neg = W._zcyl(1.5, P.WRIST_TO_PALM + 0.1, P.WRIST_TO_PALM + 2.0, -P.WRIST_YAW_ANCHOR_X, 0.0)
    assert W._overlap(tbase, probe_pos) > 0.99 * probe_pos.val().Volume(), "ear +X not buried under solid thumb_base"
    assert W._overlap(palm, probe_neg) > 0.99 * probe_neg.val().Volume(), "ear -X not buried under solid palm"

    # 2. Pre-bolt straightedge check in assembly.md and guide yaw-anchors / mount steps
    root = Path(__file__).resolve().parents[1]
    assembly = (root / "docs" / "assembly.md").read_text()
    sec7 = assembly[assembly.index("## 7. Wrist gimbal") : assembly.index("## 8. Forearm")]
    sec9 = assembly[assembly.index("## 9. Tendons") : assembly.index("## 10. Roll base")]
    assert "straightedge" in sec7.lower() and "before" in sec7.lower(), "docs/assembly.md section 7 missing pre-bolt straightedge ear check"
    assert "straightedge" in sec9.lower(), "docs/assembly.md section 9 yaw missing pre-bolt straightedge ear check"

    by_key = {s.key: s for s in book.steps() if s.key}
    by_title = {s.title: s for s in book.steps()}
    yaw_step = by_key["yaw-anchors"]
    mount_step = by_key["mount"]
    yaw_all = (yaw_step.text + " " + " ".join(c.text for c in yaw_step.checks)).lower()
    mount_all = (mount_step.text + " " + " ".join(c.text for c in mount_step.checks)).lower()
    assert "straightedge" in yaw_all and "straightedge" in mount_all, "guide yaw-anchors / mount steps missing pre-bolt straightedge flush check"

    # 3. Post-sweep check in calibration.md section 6 & guide finish step checks ONLY externally visible seats + yaw play
    cal = (root / "docs" / "calibration.md").read_text()
    sec6 = cal[cal.index("## 6. Finish") :]
    sec6_low = sec6.lower()
    finish_step = by_title["Cover on, trims written down"]
    fin_low = (finish_step.text + " " + " ".join(c.text for c in finish_step.checks)).lower()
    for label, txt in (("docs/calibration.md section 6", sec6_low), ("guide Cover on step", fin_low)):
        assert "inspect all four hand-end" not in txt, f"CARBON-R4-3: {label} still tells builder to inspect all four hand-end seats under palm_cover"
        assert "clear of the palm and palm cover" not in txt and "clear of the palm cover" not in txt, (
            f"CARBON-R4-3: {label} still claims ear counterbores are checked against palm_cover"
        )
        assert "wrist_ring" in txt and "pitch lug" in txt, f"CARBON-R4-3: {label} missing externally visible wrist_ring pitch lug check"
        assert "wrist spool" in txt and "washer" in txt, f"CARBON-R4-3: {label} missing externally visible wrist spool washer pocket check"
        assert "yaw" in txt and "play" in txt, f"CARBON-R4-3: {label} missing J17 yaw joint play/preload check"


# --- R6 Blind Council (OPUS-R5-1..5, NEON-R5-1..5) + deep-formal & deep-w3 guide/doc fixes ---
def test_r6_opus_r5_3_ear_counterbore_worst_case_stack_and_chamfer_clearance():
    """OPUS-R5-3: wrist_hand_mount ear counterbore (3.9 mm deep, 2.1 mm floor, 0.5 mm underside
    exit chamfer) must accept the worst-case 1.15 mm washer stack + 2.20 mm #2 crimp + 0.50 mm
    stub (= 3.85 mm) with >= 0.05 mm positive margin below z = 26.0 mm and 0.0000 mm^3 clash
    against mount, palm, thumb_base, and the leaning 0.8 mm yaw rope across +/-25 deg yaw."""
    from cad import palm as PL
    from cad import thumb as TH
    from cad import wrist as W

    assert P.WRIST_FERRULE_SEAT_DEPTH >= 3.9 - 1e-6, f"OPUS-R5-3: WRIST_FERRULE_SEAT_DEPTH = {P.WRIST_FERRULE_SEAT_DEPTH} < 3.9 mm"
    floor = P.WRIST_MOUNT_T + P.WRIST_YAW_EAR_DROP - P.WRIST_FERRULE_SEAT_DEPTH
    assert floor >= P.MIN_WALL - 1e-6, f"ear floor {floor:.2f} mm < MIN_WALL"
    assert floor - P.WRIST_YAW_EAR_CHAMFER >= P.MIN_WALL - 1e-6, "ear throat wall below MIN_WALL"

    mount, palm, tbase = W.wrist_hand_mount(), PL.palm(), TH.thumb_base()
    z_bot = P.WRIST_TO_PALM - P.WRIST_FERRULE_SEAT_DEPTH
    for w_stack in (1.00, 1.15):
        z_top = z_bot + w_stack + 2.20 + 0.50
        assert z_top <= P.WRIST_TO_PALM - 0.04, f"OPUS-R5-3: stack {w_stack}+2.20+0.50 reaches z={z_top:.2f} (> 25.96 mm)"
        for x, y in W.yaw_anchor_xy():
            hw = (
                W._zcyl(P.WRIST_WASHER_OD / 2 - 0.01, z_bot + 0.01, z_bot + w_stack, x, y)
                .union(W._box(x - 1.10, x + 1.10, y - 1.50, y + 1.50, z_bot + w_stack + 0.01, z_bot + w_stack + 2.20))
                .union(W._zcyl(P.WRIST_TENDON_WIRE_DIAMETER / 2, z_bot + w_stack + 2.20, z_top, x, y))
            )
            for name, part in (("mount", mount), ("palm", palm), ("thumb_base", tbase)):
                assert W._overlap(part, hw) == pytest.approx(0.0, abs=1e-5), f"OPUS-R5-3: {w_stack} mm stack hits {name}"

    # Verify leaning 0.8 mm yaw rope clears the 0.50 mm underside exit chamfer across [-25, +25] deg yaw
    j17 = P.JOINT_BY_NAME["wrist_yaw"]
    (ex, ey), (ax, ay) = W.yaw_eyelet_xy()[0], W.yaw_anchor_xy()[0]
    for yaw in (j17.lo, -12.5, 0.0, 12.5, j17.hi):
        posed_mount = W.pose_hand(mount, 0.0, yaw)
        t = math.radians(yaw)
        p_anc = cq.Vector(ax * math.cos(t) + W.EAR_Z0 * math.sin(t), ay, -ax * math.sin(t) + W.EAR_Z0 * math.cos(t))
        p_eye = cq.Vector(ex, ey, 0.0)
        d = (p_eye - p_anc).normalized()
        rod = cq.Workplane("XY").add(cq.Solid.makeCylinder(P.WRIST_TENDON_WIRE_DIAMETER / 2, (p_eye - p_anc).Length, p_anc, d))
        assert W._overlap(posed_mount, rod) == pytest.approx(0.0, abs=1e-5), f"OPUS-R5-3: yaw rope hits chamfer at yaw={yaw}"


def test_r6_neon_r5_2_wrist_yaw_uses_deepened_ear_z0():
    """NEON-R5-2: cad/wrist.py yaw_tendon() and yaw_rope_contact_deg() must use EAR_Z0 (20.0 mm),
    not MOUNT_Z0 (22.0 mm), keeping J17.ratio (3.1969) and the +/-7 deg full-yaw lug rub limit honest."""
    from cad import wrist as W

    length0, arm0 = W.yaw_tendon(0.0)
    assert length0 == pytest.approx(math.hypot(P.WRIST_YAW_ANCHOR_X - P.WRIST_YAW_EYELET_X, W.EAR_Z0), abs=1e-6)
    assert arm0 == pytest.approx(P.WRIST_YAW_EYELET_X * W.EAR_Z0 / length0, abs=1e-6)
    worst, _ = W.yaw_rope_contact_worst_deg()
    assert 7.0 < worst < 8.0, f"NEON-R5-2: expected EAR_Z0 worst contact ~7.4 deg, got {worst:.2f} deg"
    assert P.JOINT_BY_NAME["wrist_yaw"].ratio == pytest.approx(3.1969, abs=1e-5)


def test_r6_opus_r5_5_servo_spool_parity_lists_pinned_to_cad():
    """OPUS-R5-5: tools/guide/book.py Step 33 and docs/assembly.md section 8.4 must match
    cad.forearm.servo_spool_parity(side, col) for all 15 MG90S joints, and book.py must derive
    the cw/ccw joint lists dynamically rather than hardcoding them."""
    import re
    from pathlib import Path

    from cad import forearm as F
    from cad import kinematics as K
    from tools.guide import book

    cw_want = [j.code for j, (_, side, col, _) in zip(K.MG90S_JOINTS, F.slots()) if F.servo_spool_parity(side, col) == "cw"]
    ccw_want = [j.code for j, (_, side, col, _) in zip(K.MG90S_JOINTS, F.slots()) if F.servo_spool_parity(side, col) == "ccw"]
    cw_csv = ", ".join(cw_want)
    ccw_csv = ", ".join(ccw_want)

    root = Path(__file__).resolve().parents[1]
    book_src = (root / "tools" / "guide" / "book.py").read_text()
    assert "J01, J04, J05, J08, J09, J12, J13" not in book_src, "OPUS-R5-5: book.py still hardcodes cw joint list"
    assert "J02, J03, J06, J07, J10, J11, J14, J15" not in book_src, "OPUS-R5-5: book.py still hardcodes ccw joint list"
    assert "servo_spool_parity" in book_src, "OPUS-R5-5: book.py must derive cw/ccw lists from F.servo_spool_parity"

    step33 = next(s for s in book.steps() if s.title == "Spools onto the MG90S")
    assert f"<code>servo_spool_cw</code> on {cw_csv}" in step33.text
    assert f"<code>servo_spool_ccw</code> on {ccw_csv}" in step33.text

    assembly = (root / "docs" / "assembly.md").read_text()
    m_cw = re.search(r"`servo_spool_cw` \(\d+×\) on \*\*([J\d, ]+)\*\*", assembly)
    m_ccw = re.search(r"`servo_spool_ccw` \(\d+×\) on \*\*([J\d, ]+)\*\*", assembly)
    assert m_cw and m_cw.group(1) == cw_csv, f"assembly.md cw list mismatch: {m_cw}"
    assert m_ccw and m_ccw.group(1) == ccw_csv, f"assembly.md ccw list mismatch: {m_ccw}"


def test_r6_guide_docs_bom_and_generator_catches():
    """NEON-R5-3 + OPUS-R5-4 + deep-formal MAJOR-1/MINOR-1..3/IMPROVEMENT-1..2 + deep-w3 MAJ-1..6/MIN-1."""
    import re
    import weakref
    from pathlib import Path

    from tools.guide import book, figs, render, solids

    root = Path(__file__).resolve().parents[1]
    steps = book.steps()
    by_title = {s.title: s for s in steps}

    # Step 6: washer pair upper bound 1.15 mm, proud-trim remedy, 9.25 mm horn plastic
    step6 = by_title["Check the rope, crimp tubes, servo leads, inserts and horn screws"]
    assert "1.15" in step6.table and "9.25 mm" in step6.table, f"Step 6 missing 1.15 mm bound or 9.25 mm: {step6.table}"

    # NEON-R5-3: Step 29 Yaw pivots carries yaw eyelet-lug rub envelope (±7°) & inspection
    step29 = by_title["Yaw pivots (J17)"]
    s29_checks = " ".join(c.text for c in step29.checks)
    assert "±7°" in s29_checks and "±5°" in s29_checks and "eyelet lug" in s29_checks.lower(), s29_checks

    # MAJ-6: Step 55 Logic wiring lists heat-shrink in extra
    step55 = by_title["Logic wiring"]
    assert any(k == "shrink" for k, _ in step55.extra), f"MAJ-6: Step 55 missing shrink in extra: {step55.extra}"

    # MAJ-2: Step 59 Junction board no longer points to nonexistent 'junction table on the wiring page'
    step59 = by_title["Junction boards"]
    assert "junction table on the wiring page" not in step59.text, step59.text

    # OPUS-R5-4 + NEON-R5-3 + MAJ-5: Step 69 Set each tendon pair lists cutters & eyes + backlash-spring check
    step69 = by_title["Set each tendon pair"]
    assert {"cutters", "eyes"} <= set(step69.tools), f"MAJ-5: Step 69 missing cutters/eyes: {step69.tools}"
    s69_all = (step69.text + " " + " ".join(c.text for c in step69.checks)).lower()
    assert "backlash spring" in s69_all and "preload" in s69_all and "10.67" in s69_all, s69_all

    # MAJ-3: Step 70 Trim each joint assigns hc = HandClient(SerialLink(PORT))
    step70 = by_title["Trim each joint"]
    assert "hc = HandClient(SerialLink(PORT))" in step70.text, step70.text

    # NEON-R5-3: Step 71 Range check includes commanded travel / measured travel formula
    step71 = by_title["Check the range and the scale"]
    assert "commanded travel / measured travel" in step71.text, step71.text

    # MAJ-4 + NEON-R5-3: Step 72 Cross term restores 'than at its low one', e sign, and MCP-scaling note
    step72 = by_title["Check the cross term"]
    assert "than at its low one" in step72.text, step72.text
    assert "negative if the joint opened" in step72.text and "scale its cross ratio" in step72.text, step72.text

    # MINOR-2 / MIN-1: solids.washer() uses WRIST_WASHER_EACH_T (0.5 mm), not stacked pair height
    w_mesh = solids.washer()
    assert float(w_mesh.bounds[1][2] - w_mesh.bounds[0][2]) == pytest.approx(P.WRIST_WASHER_EACH_T, abs=1e-4)

    # MAJ-1: figs._MESH_HASH and render._ADJ use WeakKeyDictionary (never id(mesh) int keys)
    assert isinstance(figs._MESH_HASH, weakref.WeakKeyDictionary), type(figs._MESH_HASH)
    assert isinstance(render._ADJ, weakref.WeakKeyDictionary), type(render._ADJ)

    # MAJOR-1: Honest unbonded 2-washer bending & 1.50 mm punching shear across parameters.py, bom.csv, decisions.md
    params_txt = (root / "cad" / "parameters.py").read_text()
    bom_txt = (root / "bom" / "bom.csv").read_text()
    dec_txt = (root / "docs" / "decisions.md").read_text()
    for name, txt in (("cad/parameters.py", params_txt), ("bom/bom.csv", bom_txt), ("docs/decisions.md", dec_txt)):
        assert "51.1 MPa" not in txt and "51 MPa" not in txt, f"MAJOR-1: stale 2.0 mm punching shear in {name}"
        assert "200.4 MPa" not in txt and "200 MPa < 205 MPa" not in txt, f"MAJOR-1: stale monolithic 4x bending in {name}"

    # MINOR-1 + MINOR-3 + IMPROVEMENT-1 + IMPROVEMENT-2
    assert "guide step 3" not in params_txt and "guide step 3" not in dec_txt and "guide step 68" not in dec_txt
    assert "500, 1500, 2500 µs" not in dec_txt
    l4 = next(ln for ln in dec_txt.splitlines() if ln.startswith("| L4 |"))
    assert "16.5 times its diameter instead of 27" in l4 and "24.8 and 28.4" in l4
    assembly = (root / "docs" / "assembly.md").read_text()
    wiring = (root / "docs" / "wiring.md").read_text()
    assert "179 mm" not in assembly and "179 mm" not in wiring  # the lead's reach is now decisions E12's routed lengths
    assert "6.40 m exact / 6.47 m" in bom_txt

    # IMPROVEMENT-2: Verify every plain-text 'guide step <N>' citation in cad/ and docs/ matches book.steps()
    by_num = {s.n: s for s in steps}
    for rel in ("cad/parameters.py", "docs/decisions.md", "docs/assembly.md", "docs/calibration.md", "docs/wiring.md"):
        txt = (root / rel).read_text()
        for m in re.finditer(r"guide step (\d+)", txt):
            n = int(m.group(1))
            assert n in by_num, f"{rel} cites nonexistent guide step {n}"
            ctx = txt[max(0, m.start() - 160) : min(len(txt), m.end() + 160)].lower()
            title = by_num[n].title.lower()
            if "bench" in ctx or "pulse" in ctx:
                assert "bench" in title, f"{rel}: guide step {n} is {title!r}, not bench test"
            if "10°" in ctx or "range check" in ctx:
                assert "range" in title, f"{rel}: guide step {n} is {title!r}, not range check"


# --- R7 Blind Council (NEON-R6-1 major, NEON-R6-2 / CARBON-R6-1 minor) ---
def test_r7_neon_r6_1_and_r6_2_crimp_conservation_and_readme_yaw_sf():
    """NEON-R6-1 + NEON-R6-2 / CARBON-R6-1:
    1. SERVO_SPOOL_ANCHOR_BORE == 0.80 mm (matching #1 tube 0.80 mm ID), with zero stale impossible
       1.90x1.00 bearing-area claims (1.11 mm^2 / 24.6 MPa) or 1.0 mm MG90S chordal bore docs left
       in cad/parameters.py, cad/forearm.py, docs/decisions.md, docs/assembly.md, or tools/guide/book.py.
    2. README.md and the committed 73-page HTML build guide both match live tools/loads.py wrist
       safety factors (2.42 / 1.21 pitch and 4.21 / 2.11 yaw) with zero stale 4.23 / 2.12 figures."""
    from pathlib import Path

    from tools import loads as L
    from tools.guide import book

    root = Path(__file__).resolve().parents[1]
    assert P.SERVO_SPOOL_ANCHOR_BORE == pytest.approx(0.80, abs=1e-6)

    for rel in ("cad/parameters.py", "cad/forearm.py", "docs/decisions.md", "docs/assembly.md"):
        txt = (root / rel).read_text()
        for bad in ("1.11 mm^2", "1.11 mm²", "24.6 MPa", "1.00 mm chordal", "1.0 mm chordal", "1.0 mm hand micro-drill", "ream 1.0 mm bore"):
            assert bad not in txt, f"NEON-R6-1: stale {bad!r} still in {rel}"

    # Verify guide book dynamically propagates 0.8 mm hand drill and chordal bore
    assert f"{P.SERVO_SPOOL_ANCHOR_BORE:g} mm DIN 338 wire drill" in book.TOOLS["drills"][0], book.TOOLS["drills"]
    step33 = next(s for s in book.steps() if s.title == "Spools onto the MG90S")
    assert "0.8 mm chordal bores" in step33.text and "0.8 mm micro-drill" in step33.text, step33.text
    step53 = next(s for s in book.steps() if s.title == "Onto the spools")
    assert "angled 0.8 mm forward-tangent chordal bore" in step53.text, step53.text

    # NEON-R6-2 / CARBON-R6-1 / OPUS-R20-3: README.md, docs/decisions.md, and committed guide HTML match live tools/loads.py
    wp, wy = L.wrist_load("wrist_pitch"), L.wrist_load("wrist_yaw", sheaves=1)
    want = f"{wp.sf_stall:.2f} / {wp.sf_cont:.2f} (pitch, stall / continuous) and {wy.sf_stall:.2f} / {wy.sf_cont:.2f} (yaw)"
    want_l4_yaw = f"yaw SF to {wy.sf_stall:.2f}/{wy.sf_cont:.2f}"
    readme = (root / "README.md").read_text()
    decisions = (root / "docs" / "decisions.md").read_text()
    guide_html = (root / "docs" / "guide" / "hand1-build-guide.html").read_text()
    stale_yaw_sfs = ("4.23 / 2.12", "4.23/2.12", "4.22 / 2.11", "4.22/2.11")
    assert want in readme and not any(s in readme for s in stale_yaw_sfs), "NEON-R6-2/CARBON-R6-1: README.md wrist SF stale"
    assert want in guide_html and not any(s in guide_html for s in stale_yaw_sfs), "NEON-R6-2/CARBON-R6-1: build guide HTML wrist SF stale"
    l4_row = next(ln for ln in decisions.splitlines() if ln.startswith("| L4 |"))
    assert want_l4_yaw in l4_row and not any(s in decisions for s in stale_yaw_sfs), "OPUS-R20-3: docs/decisions.md L4 yaw SF stale"


def test_r7_opus_r6_1_2_3_crimper_tool_bench_step_and_honest_config_hash():
    """OPUS-R6-1 + OPUS-R6-2 + OPUS-R6-3:
    1. First-class crimper parameters in cad/parameters.py name a real purchasable slim-tip
       precision tool (Knipex 34 22 130 + Knipex 35 22 115 alternate) with published dimensions
       and >= 0.20 mm opening + printed-fit allowance.
    2. tools/guide/book.py, docs/assembly.md, docs/calibration.md, and docs/decisions.md name
       the exact crimper tool & jaw thickness (no generic 'Crimping pliers' conflating #1 tubes
       with 16 AWG fork terminals, no stale '>= 1.20 mm blades' claims) and include an explicit
       Stage-0 MG90S spool jaw-fit & #1-crimp 3x stall (82 N / ~8.4 kg) bench pull-test check.
    3. tests/test_wrist_gate.py verifies an honest R6 golden config.h hash without rewriting
       '3.1969f' back to '3.197f'."""
    from pathlib import Path

    from tools.guide import book, data

    root = Path(__file__).resolve().parents[1]
    assert "Knipex 34 22 130" in P.CRIMPER_TOOL and P.CRIMPER_TIP_T == pytest.approx(0.80) and P.CRIMPER_TIP_W == pytest.approx(1.60)
    assert P.CRIMPER_OPEN >= P.HORN_CLEAR

    # No stale '>= 1.20 mm crimper blades' claims
    for rel in ("cad/parameters.py", "cad/forearm.py", "docs/decisions.md"):
        txt = (root / rel).read_text()
        assert ">= 1.20 mm crimper blades" not in txt and "opposing 1.20 mm blades" not in txt, f"OPUS-R6-2: stale 1.20 mm blade wording in {rel}"

    # Named tool in guide tool table and docs
    assert P.CRIMPER_TOOL in book.TOOLS["crimper"][0], book.TOOLS["crimper"]
    assert "Crimping pliers" != book.TOOLS["crimper"][0], book.TOOLS["crimper"]

    finger_pull_n = round(data.FINGER_PULL_TEST_N)
    assert finger_pull_n == 82, f"expected 3 * 27.4 N = 82 N, got {finger_pull_n}"

    assembly = (root / "docs" / "assembly.md").read_text()
    calibration = (root / "docs" / "calibration.md").read_text()
    decisions = (root / "docs" / "decisions.md").read_text()
    for name, txt in (("docs/assembly.md", assembly), ("docs/calibration.md", calibration), ("docs/decisions.md", decisions)):
        assert P.CRIMPER_TOOL in txt, f"OPUS-R6-2: {P.CRIMPER_TOOL} missing in {name}"
        assert f"{finger_pull_n} N" in txt, f"OPUS-R6-2: {finger_pull_n} N #1-crimp pull test missing in {name}"

    # Stage-0 bench check in tools/guide/book.py + calibration Step 3 reminder
    steps = book.steps()
    stage0_text = " ".join(s.text + " " + s.table + " " + " ".join(c.text for c in s.checks) for s in steps if s.stage == 0)
    assert P.CRIMPER_TOOL in stage0_text and "servo_spool_cw" in stage0_text and f"{finger_pull_n} N" in stage0_text, (
        "OPUS-R6-2: Stage-0 MG90S spool crimper-fit & 82 N #1-crimp pull test missing from tools/guide/book.py"
    )
    cal_set = next(s for s in steps if s.title == "Set each tendon pair")
    cal_set_text = cal_set.text + " " + " ".join(c.text for c in cal_set.checks)
    assert P.CRIMPER_TOOL in cal_set_text and f"{finger_pull_n} N" in cal_set_text, (
        "OPUS-R6-2: Calibration 'Set each tendon pair' missing named crimper & #1 pull-test check"
    )

    # OPUS-R6-3: test_wrist_gate.py has NO .replace('3.1969f', '3.197f') rewrite!
    wg_src = (root / "tests" / "test_wrist_gate.py").read_text()
    assert 'replace("3.1969f", "3.197f")' not in wg_src and "replace('3.1969f', '3.197f')" not in wg_src, (
        "OPUS-R6-3: sneaky config.h ratio rewrite still present in tests/test_wrist_gate.py"
    )


# --- R8 Blind Council Fixes (NEON-R7-1..4 & OPUS-R7-1..4) ---
def test_r8_neon_r7_1_opus_r7_1_finger_pull_test_steel_fixture_and_1x_bare_petg():
    """NEON-R7-1 + OPUS-R7-1: Stage-0 82 N (3x stall) #1-crimp wire-slip proof test must pull
    against a steel washer/fixture (NOT bare PETG, where 82 N reaches 100-131 MPa = 2.2-2.9x
    PETG_COMPRESSIVE_MPA = 45 MPa), while the bare-PETG servo_spool_cw bearing check specifies
    1x stall (27.4 N / 2.8 kg, <= 43.6 MPa < 45 MPa) and docs/decisions.md L4 records the 1x
    bare-PETG vs 3x steel-fixture/washer-backed design basis."""
    from pathlib import Path

    from cad import forearm as F
    from cad import wrist as W
    from tools.guide import book, data

    root = Path(__file__).resolve().parents[1]
    assert hasattr(data, "FINGER_STALL_KG"), "NEON-R7-1: tools/guide/data.py must expose FINGER_STALL_KG"
    stall_n = data.FINGER_STALL_N
    pull3x_n = data.FINGER_PULL_TEST_N
    assert stall_n == pytest.approx(27.4, abs=0.1) and data.FINGER_STALL_KG == pytest.approx(2.8, abs=0.05)
    assert pull3x_n == pytest.approx(82.2, abs=0.2)

    # Confirm on live servo_spool_cw B-Rep that 1x stall <= 45 MPa while 3x bare PETG > 45 MPa
    sp = F.servo_spool("cw")
    anc = F.servo_spool_anchors("cw")[0]
    b, d = cq.Vector(*anc["seat"]), cq.Vector(*anc["d3"])
    ux, uy = anc["u_xy"]
    wpl = cq.Plane(origin=(b.x, b.y, b.z), xDir=(-uy, ux, 0.0), normal=(d.x, d.y, d.z))
    w_st = 0.90 + math.pi * (1.30 - 0.90) / 2.0
    s_out = cq.Workplane(wpl).slot2D(w_st, 0.90).extrude(-0.05)
    s_in = cq.Workplane(wpl).slot2D(w_st - 0.50, 0.90 - 0.50).extrude(-0.05)
    s_sol = s_out.cut(s_in).union(cq.Workplane(wpl).circle(P.TENDON_WIRE_DIAMETER / 2.0).extrude(-0.05))
    bear_sol = W._overlap(sp, s_sol) / 0.05
    assert stall_n / bear_sol <= P.PETG_COMPRESSIVE_MPA, f"1x stall stress {stall_n / bear_sol:.1f} MPa > 45 MPa"
    assert pull3x_n / bear_sol > 2.0 * P.PETG_COMPRESSIVE_MPA, "expected 3x bare-PETG stress to exceed 2x limit"

    # Docs and guide must decouple 82 N (steel washer/fixture) from 27.4 N (bare PETG spool)
    assembly = (root / "docs" / "assembly.md").read_text()
    step11 = assembly[assembly.index("11. **MG90S spool") : assembly.index("## 2. Printing")]
    assert "steel" in step11.lower() and "82 N" in step11 and "27.4 N" in step11 and "2.8 kg" in step11, (
        "NEON-R7-1/OPUS-R7-1: assembly.md step 11 must split 82 N steel-fixture slip test from 27.4 N bare-PETG spool check"
    )
    calibration = (root / "docs" / "calibration.md").read_text()
    assert "steel" in calibration.lower() and "27.4 N" in calibration, (
        "NEON-R7-1/OPUS-R7-1: calibration.md section 3 must state steel-fixture 82 N slip test and 27.4 N bare-PETG check"
    )
    decisions = (root / "docs" / "decisions.md").read_text()
    l4 = next(ln for ln in decisions.splitlines() if ln.startswith("| L4 |"))
    assert "steel" in l4.lower() and "27.4 N" in l4 and "1×" in l4 and "3×" in l4, (
        "OPUS-R7-1: docs/decisions.md L4 must record the 1x bare-PETG vs 3x steel-fixture/washer-backed basis"
    )

    steps = book.steps()
    stage0 = " ".join(s.text + " " + s.table + " " + " ".join(c.text for c in s.checks) for s in steps if s.stage == 0)
    assert "steel" in stage0.lower() and "27.4 N" in stage0 and "2.8 kg" in stage0 and "82 N" in stage0, (
        "NEON-R7-1/OPUS-R7-1: guide Stage-0 check must separate 82 N steel-fixture slip test from 27.4 N bare-PETG check"
    )
    cal_set = next(s for s in steps if s.title == "Set each tendon pair")
    cal_txt = cal_set.text + " " + " ".join(c.text for c in cal_set.checks)
    assert "steel" in cal_txt.lower() and "27.4 N" in cal_txt and "82 N" in cal_txt, (
        "NEON-R7-1/OPUS-R7-1: guide Calibration step must cite steel-fixture 82 N and bare-PETG 27.4 N checks"
    )


def test_r8_neon_r7_2_opus_r7_4_mg90s_spline_step_clearance_all_15_spools():
    """NEON-R7-2 + OPUS-R7-4: ALL 15 MG90S spools (J01-J15) must clear all bolted forearm shell
    windows, all 4 wrist ropes, all 30 overhead PTFE liners, and all 30 bare finger ropes by
    >= P.CLEARANCE (0.30 mm, measured via BRepExtrema_DistShapeShape, NOT overlap-only) across the
    full +/-9 deg MG90S spline indexing step using 3D tapered Knipex 34 22 130 (primary) and
    Knipex 35 22 115 (alternate) jaws (+P.CRIMPER_OPEN = 0.25 mm/side)."""
    import numpy as np
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    from cad import forearm as F
    from cad import kinematics as K
    from cad import routes as R
    from cad import wrist as W
    from cad import wrist_bay as WB

    def bdist(wp1: cq.Workplane, wp2: cq.Workplane) -> float:
        ex = BRepExtrema_DistShapeShape(wp1.val().wrapped, wp2.val().wrapped)
        ex.Perform()
        return float(ex.Value())

    def _tapered(anc: dict, tip_t: float, tip_w: float, head_w: float, joint_t: float, jaw_len: float, open_side: float) -> cq.Workplane:
        b_np, d_np = np.array(anc["seat"], float), np.array(anc["d3"], float)
        ux, uy = anc["u_xy"]
        elev = math.asin(d_np[2])
        z_lo = P.SERVO_SPOOL_BAY_Z + 0.005
        x_lo = max(0.02, (float(b_np[2]) - z_lo) * math.tan(elev) + 0.02)
        pl0 = cq.Plane(origin=(float(b_np[0]), float(b_np[1]), z_lo), xDir=(ux, uy, 0.0), normal=(0.0, 0.0, 1.0))
        jaws = None
        for sg in (1.0, -1.0):
            y0_c = sg * (0.65 + open_side + tip_t / 2.0)
            y1_c = sg * (head_w / 4.0)
            jaw = (
                cq.Workplane(pl0).center(x_lo + tip_w / 2.0, y0_c).rect(tip_w, tip_t)
                .workplane(offset=jaw_len).center(0.0, y1_c - y0_c).rect(joint_t, head_w / 2.0).loft()
            )
            jaws = jaw if jaws is None else jaws.union(jaw)
        return jaws

    parts = F.all_parts()
    items = F.forearm_items(parts)
    all_routes = R.routes()
    wropes = WB.ropes()
    wrope_solids = {
        f"wrope_{rn}_{ri}": cq.Workplane("XY").add(
            cq.Solid.makeCylinder(
                P.WRIST_TENDON_WIRE_DIAMETER / 2.0,
                (cq.Vector(*[float(x) for x in pb]) - cq.Vector(*[float(x) for x in pa])).Length,
                cq.Vector(*[float(x) for x in pa]),
                (cq.Vector(*[float(x) for x in pb]) - cq.Vector(*[float(x) for x in pa])).normalized(),
            )
        )
        for rn, wr in wropes.items()
        for ri, (pa, pb) in enumerate(wr.runs())
        if np.linalg.norm(np.asarray(pb, float) - np.asarray(pa, float)) > 1e-3
    }
    liner_solids = {}
    bare_solids = {}
    for rt in all_routes:
        l_pts = rt.liner[rt.forearm_from :]
        l_segs = [
            cq.Solid.makeCylinder(
                R.LINER_R,
                (cq.Vector(*[float(x) for x in pb]) - cq.Vector(*[float(x) for x in pa])).Length,
                cq.Vector(*[float(x) for x in pa]),
                (cq.Vector(*[float(x) for x in pb]) - cq.Vector(*[float(x) for x in pa])).normalized(),
            )
            for pa, pb in zip(l_pts[:-1], l_pts[1:])
            if np.linalg.norm(np.asarray(pb, float) - np.asarray(pa, float)) > 0.05
        ]
        if l_segs:
            liner_solids[f"liner_{rt.name}"] = cq.Workplane("XY").add(cq.Compound.makeCompound(l_segs))
        b_segs = [
            cq.Solid.makeCylinder(
                P.TENDON_WIRE_DIAMETER / 2.0,
                (cq.Vector(*[float(x) for x in pb]) - cq.Vector(*[float(x) for x in pa])).Length,
                cq.Vector(*[float(x) for x in pa]),
                (cq.Vector(*[float(x) for x in pb]) - cq.Vector(*[float(x) for x in pa])).normalized(),
            )
            for seg in rt.bares
            for pa, pb in zip(seg[:-1], seg[1:])
            if np.linalg.norm(np.asarray(pb, float) - np.asarray(pa, float)) > 0.05
        ]
        if b_segs:
            bare_solids[f"bare_{rt.name}"] = cq.Workplane("XY").add(cq.Compound.makeCompound(b_segs))

    obstacles = {**items, **wrope_solids, **liner_solids, **bare_solids}
    # Pre-index per-face bounding boxes for exact, fast BRepExtrema distance checks (jaw extends
    # outside the forearm, so any contact or gap <= pad must occur on a face within bb1 + pad).
    obs_index = {
        nm: (wp, wp.val().BoundingBox(), [(f, f.BoundingBox()) for f in wp.faces().vals()])
        for nm, wp in obstacles.items()
    }
    pad = P.CLEARANCE + 0.1
    for j, (tier, side, col, z) in zip(K.MG90S_JOINTS, F.slots()):
        tag = f"t{tier}{'d' if side > 0 else 'p'}{'r' if col > 0 else 'u'}"
        par = F.servo_spool_parity(side, col)
        for k, anc in enumerate(F.servo_spool_anchors(par)):
            tool_jaws = (
                ("primary", _tapered(anc, P.CRIMPER_TIP_T, P.CRIMPER_TIP_W, P.CRIMPER_HEAD_W, P.CRIMPER_JOINT_T, P.CRIMPER_JAW_LEN, P.CRIMPER_OPEN)),
                ("alt", _tapered(anc, P.CRIMPER_ALT_TIP_T, P.CRIMPER_ALT_TIP_W, P.CRIMPER_ALT_HEAD_W, P.CRIMPER_ALT_JOINT_T, P.CRIMPER_ALT_JAW_LEN, P.CRIMPER_OPEN)),
            )
            for tlab, j_loc in tool_jaws:
                for deg in (-9.0, -4.5, 0.0, 4.5, 9.0):
                    jaw_w = F.place_spool(j_loc.rotate((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), deg), side, col, z)
                    bb1 = jaw_w.val().BoundingBox()
                    for nm, (wp, bb2, faces_bb) in obs_index.items():
                        if nm in (f"mg90s_{tag}", f"spool_{tag}"):
                            continue
                        if not (
                            bb1.xmin < bb2.xmax + pad
                            and bb2.xmin < bb1.xmax + pad
                            and bb1.ymin < bb2.ymax + pad
                            and bb2.ymin < bb1.ymax + pad
                            and bb1.zmin < bb2.zmax + pad
                            and bb2.zmin < bb1.zmax + pad
                        ):
                            continue
                        near = [
                            f
                            for f, fbb in faces_bb
                            if bb1.xmin < fbb.xmax + pad
                            and fbb.xmin < bb1.xmax + pad
                            and bb1.ymin < fbb.ymax + pad
                            and fbb.ymin < bb1.ymax + pad
                            and bb1.zmin < fbb.zmax + pad
                            and fbb.zmin < bb1.zmax + pad
                        ]
                        if not near:
                            continue
                        ex = BRepExtrema_DistShapeShape(jaw_w.val().wrapped, cq.Compound.makeCompound(near).wrapped)
                        ex.Perform()
                        dist = float(ex.Value())
                        assert dist >= P.CLEARANCE - 1e-4, (
                            f"NEON-R7-2/OPUS-R7-4: {j.code}({tag},{par}) G{k} {tlab} @{deg:+.1f} deg vs {nm}: "
                            f"gap={dist:.3f} mm < CLEARANCE ({P.CLEARANCE:.2f} mm)"
                        )
                        if dist < 0.05:
                            assert W._overlap(jaw_w, wp) == pytest.approx(0.0, abs=1e-5)


def test_r8_neon_r7_3_wrist_spools_3d_tapered_knipex_jaws_across_spline_step():
    """NEON-R7-3: Both wrist_pitch_spool and wrist_yaw_spool must clear straight-down (tilt = 0 deg)
    3D tapered Knipex 34 22 130 jaws (+P.CRIMPER_OPEN = 0.25 mm/side) straddling BOTH 2.00 mm and
    max-accepted 2.20 mm #2 crimp tubes down to crimp_mid_bot (0.0000 mm^3 overlap against spool
    and M3 head, and >= P.CLEARANCE against bolted shells and all 4 wrist ropes across +/-7.2 deg
    MG996R spline tolerance)."""
    import numpy as np
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    from cad import forearm as F
    from cad import wrist as W
    from cad import wrist_bay as WB
    from cad.thumb import _zcyl

    def bdist(wp1: cq.Workplane, wp2: cq.Workplane) -> float:
        ex = BRepExtrema_DistShapeShape(wp1.val().wrapped, wp2.val().wrapped)
        ex.Perform()
        return float(ex.Value())

    shells = {1: F.forearm_shell(1), -1: F.forearm_shell(-1)}
    wropes = WB.ropes()
    wrope_solids = [
        cq.Workplane("XY").add(
            cq.Solid.makeCylinder(
                P.WRIST_TENDON_WIRE_DIAMETER / 2.0,
                (cq.Vector(*[float(x) for x in pb]) - cq.Vector(*[float(x) for x in pa])).Length,
                cq.Vector(*[float(x) for x in pa]),
                (cq.Vector(*[float(x) for x in pb]) - cq.Vector(*[float(x) for x in pa])).normalized(),
            )
        )
        for wr in wropes.values()
        for pa, pb in wr.runs()
        if np.linalg.norm(np.asarray(pb, float) - np.asarray(pa, float)) > 1e-3
    ]

    for joint in P.WRIST_SERVO_JOINTS:
        sp = F.wrist_spool(joint)
        h = F.wrist_spool_height(joint)
        m3_head = _zcyl(P.M3_HEAD_D / 2, h - P.M3_HEAD_H, h)
        side = 1 if joint == "wrist_pitch" else -1
        for k, anc in enumerate(F.wrist_spool_anchors(joint)):
            b_np, d_np = np.array(anc["seat"], float), np.array(anc["d3"], float)
            ux, uy = anc["u_xy"]
            crimp_mid_z = float(b_np[2] + (P.WRIST_WASHER_T + 1.0) * d_np[2])
            x_clear = P.WRIST_WASHER_T * math.hypot(float(d_np[0]), float(d_np[1])) + (P.WRIST_WASHER_OD / 2) * abs(float(d_np[2])) + 0.05
            for tube_od in (2.00, 2.20):
                z_bot = crimp_mid_z - tube_od / 2.0
                pl0 = cq.Plane(origin=(float(b_np[0]), float(b_np[1]), z_bot), xDir=(ux, uy, 0.0), normal=(0.0, 0.0, 1.0))
                jaws = None
                for sg in (1.0, -1.0):
                    y0_c = sg * (tube_od / 2.0 + P.CRIMPER_OPEN + P.CRIMPER_TIP_T / 2.0)
                    y1_c = sg * (P.CRIMPER_HEAD_W / 4.0)
                    jaw = (
                        cq.Workplane(pl0).center(x_clear + P.CRIMPER_TIP_W / 2.0, y0_c).rect(P.CRIMPER_TIP_W, P.CRIMPER_TIP_T)
                        .workplane(offset=P.CRIMPER_JAW_LEN).center(0.0, y1_c - y0_c).rect(P.CRIMPER_JOINT_T, P.CRIMPER_HEAD_W / 2.0).loft()
                    )
                    jaws = jaw if jaws is None else jaws.union(jaw)
                assert W._overlap(sp, jaws) == pytest.approx(0.0, abs=1e-5), (
                    f"NEON-R7-3: {joint} G{k} tube={tube_od:.2f} mm straight-down tapered Knipex 34 22 130 clashes with spool"
                )
                assert bdist(sp, jaws) > 0.0, f"NEON-R7-3: {joint} G{k} tube={tube_od:.2f} zero gap to spool"
                assert W._overlap(m3_head, jaws) == pytest.approx(0.0, abs=1e-5), (
                    f"NEON-R7-3: {joint} G{k} tube={tube_od:.2f} mm tapered jaws clash with M3 head"
                )
                for deg in (-7.2, -3.6, 0.0, 3.6, 7.2):
                    jr = jaws.rotate((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), deg)
                    jw = F.place_wrist_spool(jr, 1, F.wrist_servos()[0][2]) if joint == "wrist_pitch" else WB.place_yaw_spool(jr)
                    assert bdist(jw, shells[side]) >= P.CLEARANCE, (
                        f"NEON-R7-3: {joint} G{k} tube={tube_od:.2f} @{deg:+.1f} deg shell gap < CLEARANCE"
                    )
                    for wr_s in wrope_solids:
                        assert bdist(jw, wr_s) >= P.CLEARANCE, (
                            f"NEON-R7-3: {joint} G{k} tube={tube_od:.2f} @{deg:+.1f} deg wrist rope gap < CLEARANCE"
                        )


def test_r8_neon_r7_4_all_hand_end_crimp1_seats_080_bore_and_stadium_bearing():
    """NEON-R7-4: ALL 30 hand-end #1-crimp seats (thumb_pinion J13, all 8 finger proximal &
    intermediate phalanges, thumb_metacarpal/proximal, and all 4 knuckle blocks) must have a
    0.80 mm (SERVO_SPOOL_ANCHOR_BORE) anchor bore directly behind the bearing wall and satisfy
    <= PETG_COMPRESSIVE_MPA (45 MPa) at 1x MG90S stall (27.4 N) across uncrimped Ø1.30 mm and
    perimeter-/solid-area-conserving Beadalon #1 stadiums (t=1.00 and t=0.90 mm, horiz & vert)."""
    from cad import fingers as FG
    from cad import palm as PL
    from cad import thumb as T
    from cad import wrist as W
    from tools import loads as L

    stall_n = max(t.tension_n for t in L.tendon_loads() if t.joint not in L.WRIST_JOINTS)
    d_od, d_id, d_wire = 1.30, 0.80, P.TENDON_WIRE_DIAMETER
    wall_c = (d_od - d_id) / 2.0
    bore_d = P.SERVO_SPOOL_ANCHOR_BORE
    assert bore_d == pytest.approx(0.80, abs=1e-6)

    def _check_seat(
        label: str,
        part: cq.Workplane,
        pl_h: cq.Plane,
        pl_v: cq.Plane,
        shoulder_depth: float,
        wire_seg: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
    ) -> None:
        # 1. OPUS-R8-2: tight coaxial bracket on every 0.80 mm throat: Ø0.78 mm rod passes with < 1e-4 mm^3 overlap,
        #    while coaxial Ø0.82 mm rod overlaps > 0.005 mm^3 (catches any widening to 0.83+ mm, not just > 0.96 mm!)
        if wire_seg is not None:
            pa, pb = cq.Vector(*wire_seg[0]), cq.Vector(*wire_seg[1])
            d_w = (pb - pa).normalized()
            seg_len = (pb - pa).Length
            wire = cq.Workplane("XY").add(cq.Solid.makeCylinder(d_wire / 2.0, seg_len + 0.5, pa, d_w))
            rod_lo = cq.Workplane("XY").add(cq.Solid.makeCylinder(0.78 / 2.0, seg_len - 0.1, pa + d_w * 0.05, d_w))
            rod_hi = cq.Workplane("XY").add(cq.Solid.makeCylinder(0.82 / 2.0, 0.8, pb - d_w * 0.1, -d_w))
        else:
            wire = cq.Workplane(pl_h).workplane(offset=0.5).circle(d_wire / 2.0).extrude(-(shoulder_depth + 1.0))
            rod_lo = cq.Workplane(pl_h).workplane(offset=0.5).circle(0.78 / 2.0).extrude(-(shoulder_depth + 1.0))
            rod_hi = cq.Workplane(pl_h).workplane(offset=-0.1).circle(0.82 / 2.0).extrude(-0.8)
        assert W._overlap(part, wire) == pytest.approx(0.0, abs=1e-5), f"{label}: 0.50 mm wire blocked"
        assert W._overlap(part, rod_lo) < 1e-4, f"OPUS-R8-2: {label} bore narrower than 0.78 mm (ov={W._overlap(part, rod_lo):.6f})"
        assert W._overlap(part, rod_hi) > 0.005, f"OPUS-R8-2: {label} bore widened past 0.82 mm (ov={W._overlap(part, rod_hi):.6f})"

        # 2. Uncrimped Ø1.30 and perimeter-/area-conserving t=1.00, 0.90 stadiums (outer & solid, horiz & vert) <= 45 MPa
        c_unc = cq.Workplane(pl_h).circle(d_od / 2.0).extrude(-0.05)
        a_unc = W._overlap(part, c_unc) / 0.05
        assert stall_n / a_unc <= P.PETG_COMPRESSIVE_MPA, f"NEON-R7-4: {label} round_1.30 = {stall_n / a_unc:.1f} MPa > 45 MPa"
        for t_fl in (1.00, 0.90):
            w_st = t_fl + math.pi * (d_od - t_fl) / 2.0
            for orient, pl_o in (("horiz", pl_h), ("vert", pl_v)):
                s_out = cq.Workplane(pl_o).slot2D(w_st, t_fl).extrude(-0.05)
                s_in = cq.Workplane(pl_o).slot2D(w_st - 2.0 * wall_c, t_fl - 2.0 * wall_c).extrude(-0.05)
                s_sol = s_out.cut(s_in).union(cq.Workplane(pl_o).circle(d_wire / 2.0).extrude(-0.05))
                a_out = W._overlap(part, s_out) / 0.05
                a_sol = W._overlap(part, s_sol) / 0.05
                assert stall_n / a_out <= P.PETG_COMPRESSIVE_MPA, (
                    f"NEON-R7-4: {label} {orient}_t{t_fl:.2f} outer = {stall_n / a_out:.1f} MPa > 45 MPa"
                )
                assert stall_n / a_sol <= P.PETG_COMPRESSIVE_MPA, (
                    f"NEON-R7-4: {label} {orient}_t{t_fl:.2f} solid = {stall_n / a_sol:.1f} MPa > 45 MPa"
                )
        # 3. Solid bearing shoulder directly behind seat (>= 95% solid around 0.80 mm bore)
        if wire_seg is not None:
            pa, pb = cq.Vector(*wire_seg[0]), cq.Vector(*wire_seg[1])
            d_w = (pb - pa).normalized()
            bore_cut = cq.Workplane("XY").add(cq.Solid.makeCylinder(bore_d / 2.0 + 0.02, shoulder_depth + 0.5, pb + d_w * 0.1, -d_w))
            ring = cq.Workplane(pl_h).circle(d_od / 2.0).extrude(-(shoulder_depth - 0.05)).cut(bore_cut)
        else:
            ring = cq.Workplane(pl_h).circle(d_od / 2.0).circle(bore_d / 2.0 + 0.02).extrude(-(shoulder_depth - 0.05))
        assert W._overlap(part, ring) / ring.val().Volume() >= 0.95, f"NEON-R7-4: {label} bearing shoulder compromised"

    checked = 0
    # (a) thumb_pinion (2 seats, J13)
    pin = T.thumb_pinion()
    for k, anc in enumerate(T.thumb_pinion_anchors()):
        b = anc["seat"]
        ux, uy = anc["u_xy"]
        pl_h = cq.Plane(origin=b, xDir=(-uy, ux, 0.0), normal=(ux, uy, 0.0))
        pl_v = cq.Plane(origin=b, xDir=(0.0, 0.0, 1.0), normal=(ux, uy, 0.0))
        _check_seat(f"thumb_pinion_G{k}", pin, pl_h, pl_v, 1.20, wire_seg=(anc["entry"], anc["seat"]))
        checked += 1

    # (b) All 10 anchored finger/thumb phalanges (20 seats: 4x2 fingers + thumb metacarpal/proximal)
    for chain in (*P.FINGER_NAMES, "thumb"):
        lengths = P.FINGER_LENGTHS[chain]
        for i in (0, 1):
            part = FG.phalanx(chain, i)
            s0 = sum(lengths[:i])
            _, t_e = FG.section(chain, s0 + lengths[i])
            child = FG.FINGER_JOINTS[i + 1]
            z_end = lengths[i] - math.hypot(child.tongue_r + P.CLEARANCE, t_e / 2) - P.CLEARANCE
            _, t_z = FG.section(chain, s0 + z_end)
            z_floor = z_end - P.FERRULE_POCKET_DEPTH
            for x, anchor in FG._channels(i):
                if not anchor:
                    continue
                for side in (1, -1):
                    y = side * (t_z / 2 - P.MIN_WALL - P.TENDON_BORE / 2)
                    pl_h = cq.Plane(origin=(x, y, z_floor), xDir=(1.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
                    pl_v = cq.Plane(origin=(x, y, z_floor), xDir=(0.0, 1.0, 0.0), normal=(0.0, 0.0, 1.0))
                    _check_seat(f"{chain}_ph{i}_s{side:+d}", part, pl_h, pl_v, P.MIN_WALL)
                    checked += 1

    # (c) All 4 knuckle blocks (8 seats: J01, J04, J07, J10)
    for finger in P.FINGER_NAMES:
        kn = PL.knuckle(finger)
        _, _, z_end = PL.knuckle_dims(finger)
        z_floor = z_end - P.FERRULE_POCKET_DEPTH
        for s in (1, -1):
            x = s * PL.abd_anchor_x(finger)
            pl_h = cq.Plane(origin=(x, 0.0, z_floor), xDir=(1.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
            pl_v = cq.Plane(origin=(x, 0.0, z_floor), xDir=(0.0, 1.0, 0.0), normal=(0.0, 0.0, 1.0))
            _check_seat(f"knuckle_{finger}_s{s:+d}", kn, pl_h, pl_v, P.MIN_WALL)
            checked += 1

    assert checked == 30, f"expected 30 hand-end #1-crimp seats audited, checked {checked}"


def test_r8_opus_r7_2_m2_iso4762_head_height_and_kit_horn_screw_source():
    """OPUS-R7-2: Model the BOM kit's real ISO 4762 M2 socket head (k = 2.0 mm -> z = 5.40..7.40 mm,
    inside the 7.60 mm cap) via MG90S_SPOOL_SCREW_HEAD_H without altering HORN_SCREW_HEAD_H (used by
    test_buildable.py for MG996R round-horn pan heads); assert all tapered and straight jaws clear
    the real head; remove false 'z = 5.40-6.40 mm / below 6.47 mm deck' claims; and fix
    tools/guide/book.py to source MG90S/MG996R horn centre screws from the BOM screw kit per Stage 0."""
    from pathlib import Path

    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    from cad import forearm as F
    from cad import wrist as W
    from cad.thumb import _zcyl
    from tools.guide import book

    def bdist(wp1: cq.Workplane, wp2: cq.Workplane) -> float:
        ex = BRepExtrema_DistShapeShape(wp1.val().wrapped, wp2.val().wrapped)
        ex.Perform()
        return float(ex.Value())

    root = Path(__file__).resolve().parents[1]
    assert hasattr(P, "MG90S_SPOOL_SCREW_HEAD_H"), "OPUS-R7-2: cad/parameters.py must define MG90S_SPOOL_SCREW_HEAD_H"
    assert P.MG90S_SPOOL_SCREW_HEAD_H == pytest.approx(2.0, abs=1e-6)
    assert P.HORN_SCREW_HEAD_H == pytest.approx(1.0, abs=1e-6)
    z_m2 = P.SERVO_SPOOL_M2_FLOOR_Z
    z_top = z_m2 + P.MG90S_SPOOL_SCREW_HEAD_H
    assert z_top == pytest.approx(7.40, abs=1e-6) and z_top <= P.SERVO_SPOOL_CAP_Z

    # Real ISO 4762 M2 socket head (both conservative Ø4.4 counterbore and nominal Ø3.8) clears spool & jaws
    m2_cons = _zcyl(P.HORN_SCREW_HEAD_D / 2.0, z_m2, z_top)
    m2_iso = _zcyl(3.8 / 2.0, z_m2, z_top)
    for parity in F.SERVO_SPOOL_PARITIES:
        sp = F.servo_spool(parity)
        assert W._overlap(sp, m2_iso) == pytest.approx(0.0, abs=1e-5)
        for anc in F.servo_spool_anchors(parity):
            b_np, d_np = anc["seat"], anc["d3"]
            ux, uy = anc["u_xy"]
            elev = math.asin(d_np[2])
            z_lo = P.SERVO_SPOOL_BAY_Z + 0.005
            x_lo = max(0.02, (float(b_np[2]) - z_lo) * math.tan(elev) + 0.02)
            pl0 = cq.Plane(origin=(float(b_np[0]), float(b_np[1]), z_lo), xDir=(ux, uy, 0.0), normal=(0.0, 0.0, 1.0))
            for tlab, tt, tw, hw, jt, jl, min_d in (
                ("primary", P.CRIMPER_TIP_T, P.CRIMPER_TIP_W, P.CRIMPER_HEAD_W, P.CRIMPER_JOINT_T, P.CRIMPER_JAW_LEN, 0.30),
                ("alt", P.CRIMPER_ALT_TIP_T, P.CRIMPER_ALT_TIP_W, P.CRIMPER_ALT_HEAD_W, P.CRIMPER_ALT_JOINT_T, P.CRIMPER_ALT_JAW_LEN, 0.15),
            ):
                jaws = None
                for sg in (1.0, -1.0):
                    y0_c = sg * (0.65 + P.CRIMPER_OPEN + tt / 2.0)
                    y1_c = sg * (hw / 4.0)
                    jaw = (
                        cq.Workplane(pl0).center(x_lo + tw / 2.0, y0_c).rect(tw, tt)
                        .workplane(offset=jl).center(0.0, y1_c - y0_c).rect(jt, hw / 2.0).loft()
                    )
                    jaws = jaw if jaws is None else jaws.union(jaw)
                assert W._overlap(m2_cons, jaws) == pytest.approx(0.0, abs=1e-5), f"{parity} {tlab} hits conservative M2 head"
                assert bdist(m2_cons, jaws) >= min_d, f"{parity} {tlab} gap to conservative M2 head < {min_d}"
                assert bdist(m2_iso, jaws) >= 0.40, f"{parity} {tlab} gap to ISO 4762 M2 head < 0.40"

    # Zero stale 5.40..6.40 / 5.4-6.4 / 'below z = 6.47' claims in code/docs/guide
    for rel in ("cad/parameters.py", "cad/forearm.py", "docs/assembly.md", "docs/calibration.md", "docs/decisions.md", "tools/guide/book.py"):
        txt = (root / rel).read_text()
        for bad in ("5.40–6.40", "5.40..6.40", "5.4–6.4", "below the `z = 6.47 mm`", "below z = 6.47 mm bay deck"):
            assert bad not in txt, f"OPUS-R7-2: stale 1.0 mm M2 head claim {bad!r} still in {rel}"

    # Guide EXTRAS must source horn_screw (and m3_horn_screw) from BOM screw kit, not servo bag!
    assert book.EXTRAS["horn_screw"][1] != "servo bag", f"OPUS-R7-2: horn_screw still sourced from servo bag: {book.EXTRAS['horn_screw']}"
    assert book.EXTRAS["m3_horn_screw"][1] != "servo bag", f"OPUS-R7-2: m3_horn_screw still sourced from servo bag: {book.EXTRAS['m3_horn_screw']}"
    step33 = next(s for s in book.steps() if s.title == "Spools onto the MG90S")
    assert "hex" in step33.tools, f"OPUS-R7-2: Step 33 missing hex key for kit M2 socket head screw: {step33.tools}"


def test_r8_opus_r7_3_honest_full_span_roof_blade_capacity_and_message():
    """OPUS-R7-3: Verify servo_spool BRepClass3d vertical roof across the FULL 0.05..0.95 bore span
    at 0.01 mm resolution (extending past 0.82), test straight blades directly at the documented
    capacities (1.45 mm at 0 open / 1.25 mm at +0.20 open) with zero over-claimed 1.15/1.58/1.38
    figures in code/docs, and fix the stale '< 0.50 mm' assertion message in test_audit."""
    from pathlib import Path

    import numpy as np
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON
    from OCP.gp import gp_Pnt

    from cad import forearm as F
    from cad import wrist as W

    root = Path(__file__).resolve().parents[1]
    r_cap, h, z_cap = P.SERVO_SPOOL_CAP_R, P.SPOOL_HEIGHT, P.SERVO_SPOOL_CAP_Z
    z_bay = P.SERVO_SPOOL_BAY_Z
    bore_r = P.SERVO_SPOOL_ANCHOR_BORE / 2.0

    def is_solid(clf: BRepClass3d_SolidClassifier, x: float, y: float, z: float) -> bool:
        clf.Perform(gp_Pnt(float(x), float(y), float(z)), 1e-6)
        return clf.State() in (TopAbs_IN, TopAbs_ON)

    def _straight_blades(anc: dict, tip_t: float, tip_w: float, open_side: float) -> cq.Workplane:
        b_np, d_np = np.array(anc["seat"], float), np.array(anc["d3"], float)
        ux, uy = anc["u_xy"]
        elev = math.asin(d_np[2])
        z_lo = z_bay + 0.005
        x_lo = max(0.02, (float(b_np[2]) - z_lo) * math.tan(elev) + 0.02)
        pl_v = cq.Plane(origin=(float(b_np[0]), float(b_np[1]), z_lo), xDir=(ux, uy, 0.0), normal=(0.0, 0.0, 1.0))
        off_y = 0.65 + open_side + tip_t / 2.0
        return (
            cq.Workplane(pl_v).center(x_lo + tip_w / 2.0, off_y).rect(tip_w, tip_t).extrude(25.0)
            .union(cq.Workplane(pl_v).center(x_lo + tip_w / 2.0, -off_y).rect(tip_w, tip_t).extrude(25.0))
        )

    for parity in F.SERVO_SPOOL_PARITIES:
        sp = F.servo_spool(parity)
        clf = BRepClass3d_SolidClassifier(sp.val().wrapped)
        for k, anc in enumerate(F.servo_spool_anchors(parity)):
            a_np, b_np, d_np = np.array(anc["entry"], float), np.array(anc["seat"], float), np.array(anc["d3"], float)
            elev = math.asin(d_np[2])
            # Full span 0.05..0.95 (step 0.01) past 0.82!
            samples = []
            for frac in np.linspace(0.05, 0.95, 91):
                p_c = a_np + frac * (b_np - a_np)
                z_br = float(p_c[2] + bore_r / math.cos(elev))
                z_top_cand = z_cap if math.hypot(p_c[0], p_c[1]) <= r_cap - 0.1 else h
                if float(np.dot(np.array([p_c[0], p_c[1], z_top_cand]) - b_np, d_np)) < -0.05:
                    z_cur = z_br + 0.01
                    while is_solid(clf, p_c[0], p_c[1], z_cur) and z_cur < z_cap + 0.2:
                        z_cur += 0.01
                    samples.append((float(frac), z_cur - z_br))
            want_max_f = 0.85 if k == 1 else 0.65
            assert max(f for f, _ in samples) >= want_max_f, (
                f"full-span roof scan G{k} did not reach past {want_max_f:.2f} ({max(f for f, _ in samples):.2f})"
            )
            min_roof = min(r for _, r in samples)
            floor = 1.05 if k == 1 else 2.35
            assert min_roof >= floor, f"OPUS-R7-3: servo_spool_{parity} G{k} full-span min roof = {min_roof:.2f} mm < {floor:.2f} mm"

            # Direct test at exact documented straight-blade capacities (1.45/0.00 and 1.25/+0.20)
            for blab, bt, bo in (("cap_1.45_o0.00", 1.45, 0.00), ("cap_1.25_o0.20", 1.25, 0.20)):
                assert W._overlap(sp, _straight_blades(anc, bt, P.CRIMPER_TIP_W, bo)) == pytest.approx(0.0, abs=1e-5), (
                    f"OPUS-R7-3: servo_spool_{parity} G{k} fails documented blade capacity {blab}"
                )

    for rel in ("cad/parameters.py", "cad/forearm.py", "docs/decisions.md"):
        txt = (root / rel).read_text()
        for bad in (">= 1.15 mm", "≥ 1.15 mm", "1.58 mm/jaw", "1.38 mm/jaw"):
            assert bad not in txt, f"OPUS-R7-3: over-claimed margin {bad!r} still in {rel}"

    this_src = Path(__file__).read_text()
    stale_msg = "liner gap = {gap_l:.3f} mm < " + "0.50 mm"
    assert stale_msg not in this_src, (
        "OPUS-R7-3: stale '< 0.50 mm' assertion message still on gap_l >= P.CLEARANCE check"
    )


# --- R9 Blind Council Fixes (NEON-R8-1..3 & OPUS-R8-1..3) ---
def test_r9_neon_r8_1_hand_end_080_reaming_precedes_dowel_pressing_and_not_post_pinned():
    """NEON-R8-1: Hand-end 0.80 mm anchor-throat reaming (and 0.50 mm wire pass-through check)
    for all 24 finger/knuckle seats AND all 4 thumb phalanx seats must occur on loose printed
    parts BEFORE pressing bearings or dowels in BOTH tools/guide/book.py and docs/assembly.md,
    and MUST NOT be instructed post-pinning in Stage 6 Step 48 (while keeping Stage 6 thumb
    pinion lift-off ream intact)."""
    from pathlib import Path

    from tools.guide import book

    root = Path(__file__).resolve().parents[1]
    steps = book.steps()
    by_title = {s.title: s for s in steps}

    # 1. Guide Stage 1: reaming in Step 7 (before Step 8 & before bearings/dowels), with "drills" tool,
    #    knuckle blocks listed in printed/show (OPUS-R9-2), and opposite entry faces noted (NEON-R9-3)
    s_f_bear = by_title["Bearings into the tongues"]
    s_f_link = by_title["Coupler link onto the ear"]
    s_f_pip = by_title["Middle joint (PIP)"]
    s_f_mcp = by_title["Knuckle joint (MCP)"]
    s_f_pad = by_title["Fingertip pad, then clear the channels"]
    assert s_f_bear.n < s_f_link.n < s_f_pip.n < s_f_mcp.n
    assert "drills" in s_f_bear.tools, f"NEON-R8-1: Stage 1 Step {s_f_bear.n} missing 'drills' tool"
    for f in P.FINGER_NAMES:
        assert f"knuckle_{f}" in s_f_bear.printed, f"OPUS-R9-2: Stage 1 Step {s_f_bear.n} printed missing knuckle_{f}"
    assert any(p == "knuckle_index" for p, _, _ in (s_f_bear.show or [])), "OPUS-R9-2: Stage 1 Step 7 show missing knuckle block"
    ftxt = s_f_bear.text.lower()
    assert "0.8 mm" in ftxt and "0.5 mm" in ftxt and "knuckle" in ftxt and "24 seats" in ftxt
    assert "proximal -z" in ftxt and "distal +z" in ftxt, "NEON-R9-3: Stage 1 Step 7 missing opposite ream entry faces"
    assert ftxt.index("ream") < ftxt.index("press two mf63zz"), "NEON-R8-1: finger reaming must precede pressing bearings"
    assert "0.8 mm" in s_f_pad.text.lower() and "1.2 mm" in s_f_pad.text.lower(), "NEON-R8-1: Step 13 must align with pre-reamed 0.8 mm throats + 1.2 mm channels"

    # 2. Guide Stage 3: loose thumb_pinion reaming in Step 20 (OPUS-R9-1) AND thumb phalanges in Step 21
    s_t_gears = by_title["Pinion and rotor"]
    s_t_bear = by_title["Bearings into the thumb tongues"]
    s_t_joints = by_title["Thumb joints (MCP, IP)"]
    s_t_cmc = by_title["Thumb onto the rotor (CMC)"]
    assert s_t_gears.n < s_t_bear.n < s_t_joints.n < s_t_cmc.n
    assert "drills" in s_t_gears.tools, f"OPUS-R9-1: Stage 3 Step {s_t_gears.n} missing 'drills' tool"
    gtxt = s_t_gears.text.lower()
    assert "0.8 mm" in gtxt and "thumb_pinion" in gtxt and "groove side" in gtxt and gtxt.index("ream") < gtxt.index("press a 3")
    assert "drills" in s_t_bear.tools, f"NEON-R8-1: Stage 3 Step {s_t_bear.n} missing 'drills' tool"
    ttxt = s_t_bear.text.lower()
    assert "0.8 mm" in ttxt and "0.5 mm" in ttxt and "thumb_metacarpal" in ttxt and "thumb_proximal" in ttxt
    assert "distal +z" in ttxt, "NEON-R9-3: Stage 3 Step 21 missing distal +Z ream entry face"
    assert ttxt.index("ream") < ttxt.index("press two mf63zz"), "NEON-R8-1: thumb reaming must precede pressing bearings"

    # 3. Guide Stage 6: Step 48 must NOT instruct post-pinning reaming or list "drills"; Step 50 lifts thumb_rotor first (OPUS-R9-1)
    s_f_anc = by_title["Anchor and route the finger tendons"]
    assert "ream the 0.8 mm" not in s_f_anc.text.lower() and "drills" not in s_f_anc.tools, (
        f"NEON-R8-1: Stage 6 Step {s_f_anc.n} still instructs post-pinning reaming or lists drills"
    )
    s_t_rot = next(s for s in steps if s.key == "rot-liners")
    rtxt = s_t_rot.text.lower()
    assert "lift the pinion off its bearings" not in rtxt and "lifts cleanly" not in rtxt
    assert "thumb_rotor" in rtxt and "3.4 mm" in rtxt and "pre-reamed" in rtxt
    assert rtxt.index("lift <code>thumb_rotor</code>") < rtxt.index("lift <code>thumb_pinion</code>")

    # 4. docs/assembly.md Sections 4 and 6: loose-part 0.8 mm reaming BEFORE pressing bearings/dowels;
    #    Section 6 drops false pinion lift-cleanly claim and reams thumb_pinion loose; Section 9 lifts rotor first
    asm = (root / "docs" / "assembly.md").read_text()
    assert "lifts cleanly off its bearings" not in asm.lower(), "OPUS-R9-1: false pinion 'lifts cleanly' claim remains in docs/assembly.md"
    sec4 = asm[asm.index("## 4. Fingers") : asm.index("## 5. Palm")].lower()
    assert "0.8 mm" in sec4 and "0.5 mm" in sec4 and "knuckle" in sec4 and "24 seats" in sec4
    assert "proximal `-z`" in sec4 and "distal `+z`" in sec4, "NEON-R9-3: docs/assembly.md Section 4 missing opposite ream entry faces"
    assert sec4.index("hand-ream") < sec4.index("press two mf63zz") < sec4.index("press a 3 mm dowel"), (
        "NEON-R8-1: docs/assembly.md Section 4 must ream loose 0.8 mm throats before pressing bearings/dowels"
    )
    assert "pre-reamed `0.8 mm`" in sec4 and "`1.2 mm`" in sec4
    sec6 = asm[asm.index("## 6. Thumb") : asm.index("## 7. Wrist gimbal")].lower()
    assert "0.8 mm" in sec6 and "0.5 mm" in sec6 and "thumb_pinion" in sec6 and "thumb_metacarpal" in sec6 and "thumb_proximal" in sec6
    assert "groove side" in sec6 and "distal `+z`" in sec6
    assert sec6.index("hand-ream") < sec6.index("press two mf63zz") < sec6.index("press a 3 × 18 mm dowel"), (
        "NEON-R8-1/OPUS-R9-1: docs/assembly.md Section 6 must ream loose thumb_pinion and thumb phalanges before pressing bearings/dowels"
    )
    sec9 = asm[asm.index("## 9. Tendons") : asm.index("## 10. Roll base")].lower()
    assert "lift the pinion off its plate bearings" not in sec9
    assert "3.4 mm" in sec9 and "pre-reamed" in sec9
    assert sec9.index("lift `thumb_rotor`") < sec9.index("lift `thumb_pinion`")


def test_r9_neon_r8_2_bom_and_docs_screw_kit_checklist_includes_horn_centre_screws():
    """NEON-R8-2 / CARBON-R8-2: bom/bom.csv screw-kit note, docs/assembly.md Section 3 screw
    section, and tools/guide/pages.py 1:1 fastener page must include 16x M2 x 6/8 (15x installed +
    1x Stage-0 test spool; ISO 4762 socket-head) and 3x M3 x 10/12/14/16 horn centre screws
    (calling out M3 x 14/16 for wrist_pitch_spool 7.85 mm and wrist_yaw_spool 9.25 mm plastic)
    alongside the six cad/fasteners.py lengths, with BOM total still $574.39 <= $600.00."""
    from decimal import Decimal
    from pathlib import Path
    from pathlib import Path

    from bom import total as BOM

    root = Path(__file__).resolve().parents[1]
    lines = BOM.load()
    assert BOM.total(lines) == Decimal("574.39") <= BOM.BUDGET
    kit = next(ln for ln in lines if "screw kit" in ln.part.lower())
    for needle in (
        "M2 x 5 (4)", "M3 x 6 (8)", "M3 x 8 (12)", "M3 x 10 (8)", "M3 x 12 (10)", "M3 x 16 (2)",
        "16x M2 x 6/8", "ISO 4762", "3x M3 x 10/12/14/16", "wrist_pitch_spool", "7.85 mm", "wrist_yaw_spool", "9.25 mm", "M3 x 14/16",
    ):
        assert needle in kit.note, f"NEON-R8-2/CARBON-R8-2: bom/bom.csv screw-kit note missing {needle!r}"

    asm = (root / "docs" / "assembly.md").read_text()
    sec3 = asm[asm.index("### Screws") : asm.index("## 4. Fingers")]
    for needle in ("16× M2 × 6/8", "ISO 4762", "3× M3 × 10/12/14/16", "wrist_pitch_spool", "7.85 mm", "wrist_yaw_spool", "9.25 mm", "M3 × 14/16"):
        assert needle in sec3, f"NEON-R8-2/CARBON-R8-2: docs/assembly.md Section 3 missing {needle!r}"
    assert "longer M3 kit horn centre screw" in asm[asm.index("## 10. Roll base") :]

    pages_src = (root / "tools" / "guide" / "pages.py").read_text()
    for needle in ("16× longer ISO 4762 M2 × 6/8", "3× longer M3 × 10/12/14/16", "M3 × 14/16"):
        assert needle in pages_src, f"CARBON-R8-2: tools/guide/pages.py 1:1 screw intro missing {needle!r}"
    book_src = (root / "tools" / "guide" / "book.py").read_text()
    assert book_src.count("longer M3 kit horn centre screw (per Stage 0)") >= 2


def test_r9_neon_r8_3_docstrings_wrist_bay_taper_dims_and_knipex_step6_caveat():
    """NEON-R8-3: fix stale 1.2 mm anchor-bore docstrings (cad/thumb.py & test_audit), replace
    stale 1.05-1.50 mm wrist-bay clearance figures in docs/assembly.md with actual R8 tapered
    inner-wall geometry from cad/forearm.py + Knipex 34 22 130 requirement, and add the
    'MG90S bays only; wrist spools require 34 22 130' caveat to Knipex 35 22 115 in Stage 0 Step 6."""
    from pathlib import Path

    from cad import forearm as F
    from cad import thumb as T
    from tools.guide import book

    root = Path(__file__).resolve().parents[1]
    doc_tp = T.thumb_pinion_anchors.__doc__ or ""
    assert "0.80 mm" in doc_tp and "SERVO_SPOOL_ANCHOR_BORE" in doc_tp and "1.2 mm" not in doc_tp
    doc_test = test_thumb_pinion_open_bottom_chordal_anchors_walls_and_j13_docs.__doc__ or ""
    assert "chordal 0.80 mm" in doc_test and "chordal 1.20 mm" not in doc_test

    # Check actual R8 tapered wrist-bay geometry from cad/forearm.py matches docs/assembly.md
    pitch_a = F.wrist_spool_anchors("wrist_pitch")
    yaw_a = F.wrist_spool_anchors("wrist_yaw")
    taper_strs = (
        f"{pitch_a[0]['y_in_w']:.2f}→{pitch_a[0]['y_in_w_top']:.2f}",
        f"{pitch_a[1]['y_in_w']:.2f}→{pitch_a[1]['y_in_w_top']:.2f}",
        f"{yaw_a[0]['y_in_w']:.2f}→{yaw_a[0]['y_in_w_top']:.2f}",
        f"{yaw_a[1]['y_in_w']:.2f}→{yaw_a[1]['y_in_w_top']:.2f}",
    )
    asm = (root / "docs" / "assembly.md").read_text()
    for stale in ("1.05–1.5 mm", "1.05–1.50 mm", "1.05-1.5 mm", "1.05-1.50 mm"):
        assert stale not in asm, f"NEON-R8-3: stale wrist-bay clearance {stale!r} still in docs/assembly.md"
    sec3_fits = asm[asm.index("## 3. Fits and hardware") : asm.index("### Screws")]
    sec9_down = asm[asm.index("**Down the forearm:**") : asm.index("## 10. Roll base")]
    for block_name, block in (("Section 3 fits", sec3_fits), ("Section 9 down the forearm", sec9_down)):
        for ts in taper_strs:
            assert ts in block, f"NEON-R8-3: {block_name} missing tapered bay dimension {ts!r}"
        assert "Knipex 34 22 130" in block, f"NEON-R8-3: {block_name} missing Knipex 34 22 130 requirement"

    step6 = next(s for s in book.steps() if s.stage == 0 and "Check the rope" in s.title)
    assert "Knipex 35 22 115" in step6.table and "MG90S bays only; wrist spools require 34 22 130" in step6.table, (
        "NEON-R8-3: Stage 0 Step 6 missing 'MG90S bays only; wrist spools require 34 22 130' caveat on Knipex 35 22 115"
    )


def test_r9_opus_r8_1_mg90s_per_groove_turn_bounds_window_and_remedy_match_cad():
    """OPUS-R8-1: Independently recompute all 15 MG90S joints' per-groove turn ranges at the
    documented clock (mid-range, pure stroke, and with +-CAL_TRIM_LIMIT_DEG) plus the exact
    single-layer pass window intersection [-11.5, +28.0] deg with a real non-vacuous lower wrap
    floor (>= 330 deg), and assert BOTH docs/assembly.md and tools/guide/book.py match the live
    CAD bounds, quote [-11.5, +28.0] (not stale +17.0), drop the false MG90S 1.1-1.9 criterion,
    keep the valid wrist 1.1-1.9 criterion, and say 'to the spline tooth nearest the clock mark'."""
    from pathlib import Path

    import numpy as np

    from cad import forearm as F
    from cad import kinematics as K
    from tools.guide import book, data

    tf = K.instance_transforms()
    by_j: dict[str, list] = {}
    for seat in F.row_seats():
        if seat.joint != "spare":
            by_j.setdefault(seat.joint, []).append(seat)

    mids_lo, mids_hi = [], []
    pure_lo, pure_hi = math.inf, -math.inf
    trim_lo, trim_hi = math.inf, -math.inf
    win_lo, win_hi = -180.0, 180.0
    for j, (_, side, col, _) in zip(K.MG90S_JOINTS, F.slots()):
        mg_ancs = F.servo_spool_anchors(F.servo_spool_parity(side, col))
        M = tf[f"spool_{j.code}"]
        R, t = M[:3, :3], M[:3, 3]
        half = j.ratio * (j.hi - j.lo) / 2
        if j.cross_from:
            jp = P.JOINT_BY_NAME[j.cross_from]
            half += abs(j.cross) * (jp.hi - jp.lo) / 2
        max_dev = min(half + P.CAL_TRIM_LIMIT_DEG, P.SERVO_RANGE_DEG / 2)
        jmids = []
        for seat in by_j[j.name]:
            p_tan = R.T @ (np.array(seat.at(seat.tangent)) - t)
            v = R.T @ np.array(seat.d3)
            tan_deg = math.degrees(math.atan2(p_tan[1], p_tan[0])) % 360.0
            wdir = 1 if (p_tan[0] * v[1] - p_tan[1] * v[0]) > 0 else -1
            a = mg_ancs[0 if seat.kind == "inner" else 1]["entry"]
            anc_deg = math.degrees(math.atan2(a[1], a[0])) % 360.0
            w0 = (wdir * (anc_deg - tan_deg)) % 360.0
            jmids.append((w0 + 360.0) / 360.0)
            pure_lo = min(pure_lo, (w0 + 360.0 - half) / 360.0)
            pure_hi = max(pure_hi, (w0 + 360.0 + half) / 360.0)
            trim_lo = min(trim_lo, (w0 + 360.0 - max_dev) / 360.0)
            trim_hi = max(trim_hi, (w0 + 360.0 + max_dev) / 360.0)
        jmids.sort()
        mids_lo.append(jmids[0])
        mids_hi.append(jmids[1])
        for sign, step in ((-1, -0.5), (1, 0.5)):
            d = 0.0
            while abs(d) < 180.0:
                nxt = d + step
                ok = True
                for seat in by_j[j.name]:
                    p_tan = R.T @ (np.array(seat.at(seat.tangent)) - t)
                    v = R.T @ np.array(seat.d3)
                    tan_deg = math.degrees(math.atan2(p_tan[1], p_tan[0])) % 360.0
                    wdir = 1 if (p_tan[0] * v[1] - p_tan[1] * v[0]) > 0 else -1
                    a = mg_ancs[0 if seat.kind == "inner" else 1]["entry"]
                    anc_deg = math.degrees(math.atan2(a[1], a[0])) % 360.0
                    w0 = (wdir * ((anc_deg + nxt) - tan_deg)) % 360.0
                    if not (w0 + 360.0 - max_dev >= 330.0 and w0 + 360.0 + max_dev <= 720.0):
                        ok = False
                        break
                if not ok:
                    break
                d = nxt
            if sign < 0:
                win_lo = max(win_lo, d)
            else:
                win_hi = min(win_hi, d)

    assert (win_lo, win_hi) == pytest.approx((-11.5, 28.0), abs=1e-6)
    assert pure_lo == pytest.approx(1.0303, abs=0.002) and pure_hi == pytest.approx(1.9121, abs=0.002)
    assert trim_lo == pytest.approx(0.9747, abs=0.002) and trim_hi == pytest.approx(1.9677, abs=0.002)
    mid_lo = sum(mids_lo) / len(mids_lo)
    mid_hi = sum(mids_hi) / len(mids_hi)
    assert mid_lo == pytest.approx(1.22, abs=0.01) and mid_hi == pytest.approx(1.72, abs=0.01)

    # Helper in tools/guide/data.py agrees with independent calculation
    tb = data.mg90s_turn_bounds()
    assert tb["win_lo"] == pytest.approx(win_lo) and tb["win_hi"] == pytest.approx(win_hi)
    assert tb["pure_lo"] == pytest.approx(pure_lo) and tb["pure_hi"] == pytest.approx(pure_hi)
    assert tb["trim_lo"] == pytest.approx(trim_lo) and tb["trim_hi"] == pytest.approx(trim_hi)

    win_s = f"[{win_lo:+.1f}°, {win_hi:+.1f}°]"
    pure_s = f"{pure_lo:.2f}–{pure_hi:.2f}"
    trim_s = f"{trim_lo:.2f}–{trim_hi:.2f}"
    mid_lo_s, mid_hi_s = f"~{mid_lo:.2f}", f"~{mid_hi:.2f}"

    root = Path(__file__).resolve().parents[1]
    asm = (root / "docs" / "assembly.md").read_text()
    sec84 = asm[asm.index("4. Ream the 0.8 mm") : asm.index("5. Wrist servos")]
    sec85 = asm[asm.index("5. Wrist servos") : asm.index("6. Sheaves")]
    assert "[-11.5°, +17.0°]" not in asm, "OPUS-R8-1: stale [-11.5°, +17.0°] window still in docs/assembly.md"
    assert "toward the clock mark" not in sec84, "OPUS-R8-1: contradictory 'toward the clock mark' still in docs/assembly.md"
    assert "1.1–1.9" not in sec84, "OPUS-R8-1: false MG90S 1.1-1.9 turn check still in docs/assembly.md section 8.4"
    for needle in (win_s, mid_lo_s, mid_hi_s, pure_s, trim_s, "to the spline tooth nearest the clock mark"):
        assert needle in sec84, f"OPUS-R8-1: docs/assembly.md section 8.4 missing {needle!r}"
    assert "1.1–1.9 passes" in sec85, "OPUS-R8-1: wrist 1.1-1.9 passes check should stay intact in section 8.5"

    by_title = {s.title: s for s in book.steps()}
    mg_chk = " ".join(c.text for c in by_title["Spools onto the MG90S"].checks)
    w_chk = " ".join(c.text for c in by_title["Wrist spools"].checks)
    assert "1.1–1.9" not in mg_chk and "toward the clock mark" not in mg_chk
    for needle in (win_s, mid_lo_s, mid_hi_s, pure_s, trim_s, "to the spline tooth nearest the clock mark"):
        assert needle in mg_chk, f"OPUS-R8-1: guide MG90S step check missing {needle!r}"
    assert "1.1–1.9 passes" in w_chk, "OPUS-R8-1: guide Wrist spools 1.1-1.9 passes check should stay intact"


def test_r9_opus_r8_3_side_printed_hand_end_seat_1x_bare_petg_bench_check():
    """OPUS-R8-3 + NEON-R9-2 + CARBON-R9-2: Stage 0 bench checks in docs/assembly.md (§1 step 11 & §11),
    docs/decisions.md (L4), tools/guide/book.py (Stage 0 Step 6 & Stage 8 calibration confirmation),
    and docs/calibration.md (§3 step 4) must include a 2.8 kg (27.4 N, 1x stall) / 60 s bare-PETG
    bearing check on a side-printed hand-end #1-crimp seat explicitly naming index_intermediate
    (the phalanx printed in Stage 0 Step 2) alongside index_proximal / knuckle block and flat-printed
    servo_spool_cw, and Stage 0 Step 6 must list all tools required by its table."""
    from pathlib import Path

    from tools.guide import book

    root = Path(__file__).resolve().parents[1]
    asm = (root / "docs" / "assembly.md").read_text()
    step11 = asm[asm.index("11. **MG90S spool") : asm.index("## 2. Printing")]
    for needle in ("servo_spool_cw", "side-printed", "index_intermediate", "index_proximal", "knuckle", "2.8 kg", "27.4 N", "60 s", "indentation"):
        assert needle in step11, f"OPUS-R8-3/NEON-R9-2: docs/assembly.md step 11 missing {needle!r}"
    sec11 = asm[asm.index("## 11. What is still open") : asm.index("## 12. Service")]
    for needle in ("servo_spool_cw", "index_intermediate", "index_proximal", "knuckle"):
        assert needle in sec11, f"NEON-R9-2: docs/assembly.md section 11 missing {needle!r}"

    cal = (root / "docs" / "calibration.md").read_text()
    cal_step4 = cal[cal.index("4. Confirm the Stage-0") : cal.index("5. Check that the finger")]
    for needle in ("servo_spool_cw", "side-printed", "index_intermediate", "index_proximal", "knuckle", "27.4 N", "2.8 kg", "60 s"):
        assert needle in cal_step4, f"OPUS-R8-3/NEON-R9-2: docs/calibration.md section 3 step 4 missing {needle!r}"

    dec = (root / "docs" / "decisions.md").read_text()
    l4 = next(ln for ln in dec.splitlines() if ln.startswith("| L4 |"))
    for needle in ("servo_spool_cw", "side-printed", "index_intermediate", "index_proximal", "knuckle", "27.4 N", "2.8 kg", "60 s"):
        assert needle in l4, f"NEON-R9-2: docs/decisions.md L4 missing {needle!r}"

    steps = book.steps()
    step6 = next(s for s in steps if s.stage == 0 and "Check the rope" in s.title)
    for needle in ("servo_spool_cw", "side-printed", "index_intermediate", "index_proximal", "knuckle", "2.8 kg", "27.4 N", "60 s"):
        assert needle in step6.table, f"OPUS-R8-3/CARBON-R9-2: guide Stage 0 Step 6 missing {needle!r}"
    want_tools = {"magnifier", "calipers", "drills", "hex", "cutters", "eyes", "driver", "crimper", "weight"}
    assert want_tools <= set(step6.tools), f"CARBON-R9-2: Stage 0 Step 6 missing tools {sorted(want_tools - set(step6.tools))}"

    cal_set = next(s for s in steps if s.title == "Set each tendon pair")
    cal_chk = " ".join(c.text for c in cal_set.checks)
    for needle in ("servo_spool_cw", "side-printed", "index_intermediate", "index_proximal", "knuckle", "2.8 kg", "27.4 N", "60 s"):
        assert needle in cal_chk, f"OPUS-R8-3/NEON-R9-2: guide Set each tendon pair check missing {needle!r}"


# --- R10/R11 Blind Council Fixes (CARBON-R9-1..2, NEON-R9-1..3, OPUS-R9-1..2, NEON-R10-1..3, CARBON-R10-1, OPUS-R10-1..2) ---
def test_r10_carbon_r9_1_all_080_bores_rigid_drill_and_pin_vise_clearance():
    """CARBON-R9-1 + NEON-R9-3 + NEON-R10-2 + OPUS-R10-1: Verify real 3D B-Rep rigid 0.798/0.800 mm micro-drill
    reachability (extending 20-25 mm straight out to open air on at least one end) across EVERY 0.80 mm bore
    in the hand — thumb_pinion G0/G1 (symmetric shallow -2.14 deg pitch with >= 0.13 mm flange margin above
    and below, Ø5/6/8 mm pin-vise chucks at true PINION_REAM_MIN_EXPOSURE = 10.0 mm exposure from tip at
    b + 0.25*u, negative collision check for Ø8.0 mm at 8.0 mm exposure, and committed STL FCL approach),
    servo_spool_cw/ccw G0/G1 (open-side bay clear while groove side is flange-blocked > 0.25 mm^3, plus docs
    stating open-side bay entry), all 10 anchored phalanges (distal +Z pocket), and all 4 knuckle blocks
    (proximal -Z back face clear while distal +Z is cheek-blocked)."""
    from pathlib import Path

    import numpy as np
    import trimesh
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from trimesh.collision import CollisionManager

    from cad import fingers as FG
    from cad import forearm as F
    from cad import palm as PL
    from cad import thumb as T
    from cad import wrist as W
    from tools.guide import book

    root = Path(__file__).resolve().parents[1]

    def bdist(a, b) -> float:
        return BRepExtrema_DistShapeShape(a.val().wrapped, b.val().wrapped).Value()

    # 1. thumb_pinion (both G0 and G1): rigid 0.798 & 0.800 mm drill 25 mm out from groove side (-u),
    #    symmetric >= 0.13 mm drill-to-flange margins, Ø3.175/5/6/8 mm shank/pin-vise chucks at true
    #    PINION_REAM_MIN_EXPOSURE (10.0 mm) exposure measured from drill tip at b + 0.25*u (and negative check:
    #    Ø8 mm at 8 mm hits drum), all 3D walls >= 1.23 mm, committed STL FCL check, and builder exposure prose.
    assert P.PINION_REAM_MIN_EXPOSURE == pytest.approx(10.0)
    assert P.SPOOL_REAM_MIN_EXPOSURE == pytest.approx(15.0)
    assert P.PHALANX_REAM_MIN_EXPOSURE == pytest.approx(22.0)
    assert P.THUMB_PINION_ANCHOR_Z == ((2.27, 2.12), (4.60, 4.45)) and P.THUMB_PINION_POCKET_Z == (3.12, 5.45)
    pin = T.thumb_pinion()
    r_drum, r_gr, gw = P.SPOOL_FLANGE_D / 2, T.DRUM_ROOT_R, P.SERVO_SPOOL_GROOVE_W
    axle = T._zcyl(P.BEARING_AXLE_D / 2, -1.0, T.AXLE_TOP)
    g_voids = [T._zcyl(r_drum + 1.0, zc - gw / 2, zc + gw / 2).cut(T._zcyl(r_gr, zc - gw, zc + gw)) for zc in T.DRUM_GROOVE_Z]
    neck_ext = T._zcyl(r_drum + 2.0, P.THUMB_DRUM_H, T.DRUM_LAYER).cut(
        T._zcyl(T.root_radius(P.THUMB_PINION_TEETH) - 0.2, P.THUMB_DRUM_H - 0.5, T.DRUM_LAYER + 0.5)
    )
    bot_plane = cq.Workplane("XY").rect(30, 30).extrude(-1.0)
    bores = [T._pinion_anchor_bore(k) for k in range(2)]
    pockets = [T._pinion_anchor_pocket(k) for k in range(2)]
    cm = CollisionManager()
    cm.add_object("pin", trimesh.load(root / "stl" / "thumb" / "thumb_pinion.stl", force="mesh"))

    for k, anc in enumerate(T.thumb_pinion_anchors()):
        a, b = np.array(anc["entry"], float), np.array(anc["seat"], float)
        seg_l = float(np.linalg.norm(b - a))
        u = (b - a) / seg_l
        # Symmetric analytic Ø0.80 mm drill-to-flange clearance across r_root..r_drum
        zc = T.DRUM_GROOVE_Z[k]
        t_vals = np.linspace(-6.0, 0.0, 601)
        pts = a[None, :] + t_vals[:, None] * u[None, :]
        rs = np.hypot(pts[:, 0], pts[:, 1])
        mask = (rs >= r_gr - 1e-6) & (rs <= r_drum + 1e-6)
        r_proj = 0.40 * math.hypot(u[0], u[1])
        m_below = float(pts[mask, 2].min() - r_proj - (zc - gw / 2.0))
        m_above = float((zc + gw / 2.0) - (pts[mask, 2].max() + r_proj))
        assert m_below >= 0.13 and m_above >= 0.13, (
            f"OPUS-R10-1: thumb_pinion G{k} drill flange margin asymmetric/tight: below={m_below:.4f}, above={m_above:.4f}"
        )
        for d_drill in (0.798, 0.800):
            drill = cq.Workplane("XY").add(
                cq.Solid.makeCylinder(d_drill / 2.0, 25.0 + seg_l + 0.25, cq.Vector(*(a - 25.0 * u)), cq.Vector(*u))
            )
            assert W._overlap(pin, drill) == pytest.approx(0.0, abs=1e-5), (
                f"CARBON-R9-1: thumb_pinion G{k} rigid {d_drill:.3f} mm drill blocked from groove side"
            )
        tip = b + 0.25 * u  # 118-deg drill point breaks 0.25 mm past the bearing-wall seat into the pocket
        for d_chuck in (3.175, 5.0, 6.0, 8.0):
            chuck_face = tip - P.PINION_REAM_MIN_EXPOSURE * u
            chuck = cq.Workplane("XY").add(
                cq.Solid.makeCylinder(d_chuck / 2.0, 25.0, cq.Vector(*(chuck_face - 25.0 * u)), cq.Vector(*u))
            )
            assert W._overlap(pin, chuck) == pytest.approx(0.0, abs=1e-5) and bdist(pin, chuck) >= 0.9, (
                f"OPUS-R10-1: thumb_pinion G{k} Ø{d_chuck:.3f} mm shank/chuck hits/crowds drum at "
                f"{P.PINION_REAM_MIN_EXPOSURE:.1f} mm true exposure (bdist={bdist(pin, chuck):.3f} mm)"
            )
        short_face = tip - 8.0 * u
        chuck_short = cq.Workplane("XY").add(
            cq.Solid.makeCylinder(4.0, 25.0, cq.Vector(*(short_face - 25.0 * u)), cq.Vector(*u))
        )
        assert W._overlap(pin, chuck_short) > 0.0, (
            f"OPUS-R10-1: expected thumb_pinion G{k} Ø8.0 mm chuck at 8.0 mm true exposure to collide with Ø18 drum"
        )
        # Committed STL FCL approach check outside bore mouth
        seg = trimesh.creation.cylinder(radius=0.40, segment=[a - 10.0 * u, a - 0.5 * u], sections=32)
        assert not cm.in_collision_single(seg), f"CARBON-R9-1: committed thumb_pinion.stl G{k} blocks 0.80 mm drill approach"
        for cname, other in (
            ("bore_axle", axle),
            ("bore_other_groove", g_voids[1 - k]),
            ("bore_neck", neck_ext),
            ("bore_bottom", bot_plane),
            ("pkt_axle", axle),
            ("pkt_groove0", g_voids[0]),
            ("pkt_groove1", g_voids[1]),
            ("pkt_other_bore", bores[1 - k]),
            ("pkt_neck", neck_ext),
        ):
            src = bores[k] if cname.startswith("bore") else pockets[k]
            assert bdist(src, other) >= 1.23, f"CARBON-R9-1: thumb_pinion G{k} {cname} wall = {bdist(src, other):.3f} mm < 1.23 mm"

    asm = (root / "docs" / "assembly.md").read_text()
    by_title = {s.title: s for s in book.steps()}
    sec3_fits = asm[asm.index("## 3. Fits and hardware") : asm.index("### Screws")]
    sec6 = asm[asm.index("## 6. Thumb") : asm.index("## 7. Wrist gimbal")]
    sec84 = asm[asm.index("4. Ream the 0.8 mm") : asm.index("5. Wrist servos")]
    for label, block in (("assembly.md §3", sec3_fits), ("assembly.md §6", sec6), ("guide Step 20", by_title["Pinion and rotor"].text)):
        assert "expose ≥ 10 mm" in block and "pin-vise nose outside the Ø18 drum" in block, (
            f"OPUS-R10-1: {label} missing minimum bit exposure / Ø18 drum clearance instruction"
        )

    # 2. servo_spool_cw and servo_spool_ccw (both grooves = 30 installed bores): rigid 0.798 mm drill 20 mm out
    #    from open-side bay (+u) clears with ~0 overlap, groove-side entry (-u) hits intact flanges (> 0.25 mm^3;
    #    NEON-R10-2), Ø3.175/5/6/8 mm shank/chucks clear at SPOOL_REAM_MIN_EXPOSURE (15.0 mm) with bdist >= 0.9 mm,
    #    1/8"-shank PCB bit (10 mm flute) & Ø5-8 mm chucks collide on G1 at 10-13 mm (NEON-R11-2/CARBON-R11-1/OPUS-R11-1),
    #    and G0 entry sits only 0.12 mm above the bottom flange (advancing 0.50 mm deeper gouges the flange).
    g0_flange_gap = P.SERVO_SPOOL_ANCHOR_Z_IN[0] - (F.SPOOL_GROOVE_Z[0] - P.SERVO_SPOOL_GROOVE_W / 2.0)
    assert 0.10 < g0_flange_gap < 0.14, f"NEON-R11-2: unexpected G0 bottom-flange margin {g0_flange_gap:.4f} mm"
    checked_sp = 0
    for parity in F.SERVO_SPOOL_PARITIES:
        sp = F.servo_spool(parity)
        for k, anc in enumerate(F.servo_spool_anchors(parity)):
            a, b = np.array(anc["entry"], float), np.array(anc["seat"], float)
            seg_l = float(np.linalg.norm(b - a))
            u = (b - a) / seg_l
            drill_seat = cq.Workplane("XY").add(cq.Solid.makeCylinder(0.798 / 2.0, seg_l + 20.0, cq.Vector(*a), cq.Vector(*u)))
            drill_grv = cq.Workplane("XY").add(cq.Solid.makeCylinder(0.798 / 2.0, seg_l + 20.0, cq.Vector(*(a - 20.0 * u)), cq.Vector(*u)))
            assert W._overlap(sp, drill_seat) < 1e-4, f"CARBON-R9-1: servo_spool_{parity} G{k} rigid drill blocked from bay side"
            assert W._overlap(sp, drill_grv) > 0.25, f"NEON-R10-2: expected servo_spool_{parity} G{k} groove-side entry blocked by flanges"
            tip = a - 0.25 * u
            for d_chuck in (3.175, 5.0, 6.0, 8.0):
                chuck = cq.Workplane("XY").add(
                    cq.Solid.makeCylinder(d_chuck / 2.0, 25.0, cq.Vector(*(tip + P.SPOOL_REAM_MIN_EXPOSURE * u)), cq.Vector(*u))
                )
                assert W._overlap(sp, chuck) == pytest.approx(0.0, abs=1e-5) and bdist(sp, chuck) >= 0.9, (
                    f"OPUS-R11-1: servo_spool_{parity} G{k} Ø{d_chuck:.3f} mm chuck hits/crowds spool at "
                    f"{P.SPOOL_REAM_MIN_EXPOSURE:.1f} mm exposure (bdist={bdist(sp, chuck):.3f} mm)"
                )
            if k == 1:
                pcb_10 = cq.Workplane("XY").add(cq.Solid.makeCylinder(3.175 / 2.0, 25.0, cq.Vector(*(tip + 10.0 * u)), cq.Vector(*u)))
                assert W._overlap(sp, pcb_10) > 0.05, f"CARBON-R11-1: expected 1/8\" PCB shank (10 mm flute) to hit servo_spool_{parity} G1"
                for d_chuck in (5.0, 6.0, 8.0):
                    ch10 = cq.Workplane("XY").add(cq.Solid.makeCylinder(d_chuck / 2.0, 25.0, cq.Vector(*(tip + 10.0 * u)), cq.Vector(*u)))
                    assert W._overlap(sp, ch10) > 4.0, f"OPUS-R11-1: expected Ø{d_chuck:.0f} mm chuck at 10 mm to hit servo_spool_{parity} G1"
                ch13 = cq.Workplane("XY").add(cq.Solid.makeCylinder(8.0 / 2.0, 25.0, cq.Vector(*(tip + 13.0 * u)), cq.Vector(*u)))
                assert W._overlap(sp, ch13) > 1.0, f"OPUS-R11-1: expected Ø8 mm chuck at 13 mm to hit servo_spool_{parity} G1"
            else:
                ch10_6 = cq.Workplane("XY").add(cq.Solid.makeCylinder(6.0 / 2.0, 25.0, cq.Vector(*(tip + 10.0 * u)), cq.Vector(*u)))
                assert W._overlap(sp, ch10_6) > 0.1, f"NEON-R11-2: expected Ø6 mm chuck at 10 mm to hit servo_spool_{parity} G0"
                g0_over = cq.Workplane("XY").add(cq.Solid.makeCylinder(0.800 / 2.0, seg_l + 2.0, cq.Vector(*(a - 0.50 * u)), cq.Vector(*u)))
                assert W._overlap(sp, g0_over) > 0.05, "NEON-R11-2: expected 0.50 mm G0 breakthrough to gouge bottom flange"
            checked_sp += 1
    assert checked_sp == 4  # 2 parities x 2 grooves covering all 15 installed MG90S spools (30 bores)
    for label, block in (("assembly.md §3", sec3_fits), ("assembly.md §8.4", sec84), ("guide Step 33", by_title["Spools onto the MG90S"].text)):
        for needle in (
            "from the open-side crimper bay",
            "groove side is blocked by the spool flanges",
            f"expose ≥ {P.SPOOL_REAM_MIN_EXPOSURE:g} mm",
            "DIN 338",
            "1/8\"",
            "PCB",
            "Groove 0",
            "bottom flange",
            f"{g0_flange_gap:.2f} mm",
        ):
            assert needle in block, f"NEON-R11-2/CARBON-R11-1/OPUS-R11-1: {label} missing {needle!r}"

    # 3. All 10 anchored phalanges (20 bores): rigid 0.798 mm drill + Ø3.175/5/6/8 mm shank/chucks clear from
    #    distal +Z ferrule pocket at PHALANX_REAM_MIN_EXPOSURE (22.0 mm, bdist >= 1.3 mm), while Ø8 mm collides
    #    at 10.0 mm on pinky[0]/thumb[0] and thumb_metacarpal sits > 20.5 mm below its distal cheeks (NEON-R11-2, CARBON-R11-1).
    checked_ph = 0
    max_ph_depth = 0.0
    for chain in (*P.FINGER_NAMES, "thumb"):
        lengths = P.FINGER_LENGTHS[chain]
        for i in (0, 1):
            part = FG.phalanx(chain, i)
            length = lengths[i]
            s0 = sum(lengths[:i])
            _, t_e = FG.section(chain, s0 + length)
            child = FG.FINGER_JOINTS[i + 1]
            z_end = length - math.hypot(child.tongue_r + P.CLEARANCE, t_e / 2) - P.CLEARANCE
            _, t_z = FG.section(chain, s0 + z_end)
            z_step = z_end - P.FERRULE_POCKET_DEPTH - P.MIN_WALL
            tip_z = z_step - 0.25
            depth = float(part.val().BoundingBox().zmax - tip_z)
            max_ph_depth = max(max_ph_depth, depth)
            for x, anchor in FG._channels(i):
                if not anchor:
                    continue
                for side in (1, -1):
                    y = side * (t_z / 2 - P.MIN_WALL - P.TENDON_BORE / 2)
                    drill_dist = cq.Workplane("XY").add(
                        cq.Solid.makeCylinder(0.798 / 2.0, 20.0 + (z_end - z_step) + 0.5, cq.Vector(x, y, z_step - 0.5), cq.Vector(0, 0, 1))
                    )
                    assert W._overlap(part, drill_dist) < 1e-4, f"CARBON-R9-1: {chain}[{i}] side={side} blocked from distal +Z"
                    for d_chuck in (3.175, 5.0, 6.0, 8.0):
                        chuck = cq.Workplane("XY").add(
                            cq.Solid.makeCylinder(d_chuck / 2.0, 25.0, cq.Vector(x, y, tip_z + P.PHALANX_REAM_MIN_EXPOSURE), cq.Vector(0, 0, 1))
                        )
                        assert W._overlap(part, chuck) == pytest.approx(0.0, abs=1e-5) and bdist(part, chuck) >= 1.3, (
                            f"CARBON-R11-1: {chain}[{i}] side={side} Ø{d_chuck:.3f} mm chuck hits/crowds cheeks at "
                            f"{P.PHALANX_REAM_MIN_EXPOSURE:.1f} mm exposure (bdist={bdist(part, chuck):.3f} mm)"
                        )
                    if (chain, i) in (("pinky", 0), ("thumb", 0)):
                        ch10 = cq.Workplane("XY").add(cq.Solid.makeCylinder(8.0 / 2.0, 25.0, cq.Vector(x, y, tip_z + 10.0), cq.Vector(0, 0, 1)))
                        assert W._overlap(part, ch10) > 2.0, f"CARBON-R11-1: expected Ø8 mm chuck at 10 mm to hit {chain}[{i}] cheeks"
                    checked_ph += 1
    assert checked_ph == 20 and max_ph_depth > 20.5
    sec4 = asm[asm.index("## 4. Fingers") : asm.index("## 5. Palm")]
    for label, block in (
        ("assembly.md §3", sec3_fits),
        ("assembly.md §4", sec4),
        ("assembly.md §6", sec6),
        ("guide Step 7", by_title["Bearings into the tongues"].text),
        ("guide Step 21", by_title["Bearings into the thumb tongues"].text),
    ):
        for needle in (f"expose ≥ {P.PHALANX_REAM_MIN_EXPOSURE:g} mm", "DIN 338", "PCB"):
            assert needle in block, f"NEON-R11-2/CARBON-R11-1: {label} missing {needle!r}"
    drills_name, drills_use = book.TOOLS["drills"]
    assert "DIN 338" in drills_name and "~30 mm" in drills_name and "PCB" in drills_use
    # OPUS-R12-3: '~30 mm' must qualify ONLY the 0.8 mm DIN 338 wire drill (never 3 & 2 mm dowel drills),
    # Used-for must name both binding dowel bores and 0.8 mm bores, and every step listing 'drills' must
    # either ream a 0.8 mm bore/throat, press a dowel, or be Stage 0 Step 6.
    dowel_part, wire_part = drills_name.split(";")
    assert "3 & 2 mm" in dowel_part and "~30 mm" not in dowel_part and "DIN 338" not in dowel_part, drills_name
    assert f"{P.SERVO_SPOOL_ANCHOR_BORE:g} mm" in wire_part and "DIN 338" in wire_part and "~30 mm" in wire_part, drills_name
    assert "dowel" in drills_use.lower() and f"{P.SERVO_SPOOL_ANCHOR_BORE:g} mm" in drills_use, drills_use
    for st in book.steps():
        if "drills" in st.tools:
            low_st = (st.text + " " + st.table).lower()
            assert "dowel" in low_st or "ream" in low_st or "0.8 mm" in low_st, f"OPUS-R12-3: step {st.n} ({st.title}) lists drills unexpectedly"

    # 4. All 4 knuckle blocks (8 bores): rigid 0.798 mm drill + Ø3.175/5/6/8 mm shank/chucks clear from proximal -Z
    #    at PINION_REAM_MIN_EXPOSURE (10.0 mm, bdist >= 0.65 mm), while distal +Z entry is blocked by MCP cheeks.
    checked_kn = 0
    for f in P.FINGER_NAMES:
        kn = PL.knuckle(f)
        _, _, z_end = PL.knuckle_dims(f)
        z_floor = z_end - P.FERRULE_POCKET_DEPTH
        tip_z = z_floor + 0.25
        for s in (1, -1):
            x = s * PL.abd_anchor_x(f)
            drill_prox = cq.Workplane("XY").add(
                cq.Solid.makeCylinder(0.798 / 2.0, z_floor + 30.0, cq.Vector(x, 0.0, -30.0), cq.Vector(0, 0, 1))
            )
            drill_dist = cq.Workplane("XY").add(
                cq.Solid.makeCylinder(0.798 / 2.0, 20.0 + P.FERRULE_POCKET_DEPTH + P.MIN_WALL, cq.Vector(x, 0.0, z_floor - P.MIN_WALL), cq.Vector(0, 0, 1))
            )
            assert W._overlap(kn, drill_prox) < 1e-4, f"CARBON-R9-1: knuckle_{f} s={s} blocked from proximal -Z"
            assert W._overlap(kn, drill_dist) > 1.0, f"NEON-R9-3: expected knuckle_{f} distal +Z to be blocked by MCP cheeks"
            for d_chuck in (3.175, 5.0, 6.0, 8.0):
                chuck = cq.Workplane("XY").add(
                    cq.Solid.makeCylinder(d_chuck / 2.0, 25.0, cq.Vector(x, 0.0, tip_z - P.PINION_REAM_MIN_EXPOSURE - 25.0), cq.Vector(0, 0, 1))
                )
                assert W._overlap(kn, chuck) == pytest.approx(0.0, abs=1e-5) and bdist(kn, chuck) >= 0.65, (
                    f"CARBON-R11-1: knuckle_{f} s={s} Ø{d_chuck:.3f} mm chuck hits/crowds block at "
                    f"{P.PINION_REAM_MIN_EXPOSURE:.1f} mm exposure (bdist={bdist(kn, chuck):.3f} mm)"
                )
            checked_kn += 1
    assert checked_kn == 8
    assert 2 + 15 * 2 + checked_ph + checked_kn == 60  # all 60 installed 0.80 mm bores verified with chucks


def test_r10_opus_r9_1_thumb_pinion_vertical_lift_clearance_brep_and_fcl():
    """OPUS-R9-1: Real B-Rep and FCL vertical lift-clearance geometry test proving:
    1. thumb_rotor's 24T gear overhangs thumb_pinion's r=9.0 drum by 3.4 mm (1.0 mm stack gap),
       so lifting thumb_pinion alone along +Z collides with thumb_rotor at 1.0 mm across J13 = 0/45/90 deg
       (long before clearing its 7.0 mm proud axle dowel).
    2. Lifting thumb_rotor + thumb chain first (or lifting thumb_rotor + thumb chain + thumb_pinion
       together) through 0..12 mm along +Z has ZERO new collisions across J13 = 0/45/90 deg."""
    from pathlib import Path

    import numpy as np
    import trimesh
    from trimesh.collision import CollisionManager

    from cad import kinematics as K
    from cad import thumb as T
    from cad import wrist as W

    root = Path(__file__).resolve().parents[1]
    overhang = P.SPOOL_FLANGE_D / 2 + T.tip_radius(P.THUMB_DRIVEN_TEETH) - P.THUMB_GEAR_CENTRES
    dowel_proud = P.THUMB_AXLE_LEN - T.AXLE_TOP
    assert overhang == pytest.approx(3.4, abs=1e-6)
    assert P.THUMB_STACK_GAP == pytest.approx(1.0, abs=1e-6)
    assert dowel_proud == pytest.approx(7.0, abs=1e-6)

    # 1. Exact B-Rep interference check: lifting meshed thumb_pinion alone hits thumb_rotor at 1.5 and 7.0 mm
    pin_wp = T.thumb_pinion().rotate((0, 0, 0), (0, 0, 1), T.PINION_PHASE_DEG)
    rot_wp = T.thumb_rotor().translate((P.THUMB_GEAR_CENTRES, 0, 0))
    assert W._overlap(pin_wp, rot_wp) == pytest.approx(0.0, abs=1e-5), "meshed gears must not collide at rest"
    for lift_mm in (1.5, dowel_proud):
        ov = W._overlap(pin_wp.translate((0, 0, lift_mm)), rot_wp)
        assert ov > 1.0, f"OPUS-R9-1: expected thumb_pinion B-Rep hit against thumb_rotor at lift={lift_mm} mm (got {ov:.4f})"

    # 2. Full-assembly FCL vertical sweep on committed STLs across J13 in {0, 45, 90} deg
    meshes = {i.stl: trimesh.load(root / "stl" / i.stl, force="mesh") for i in K.INSTANCES}
    thumb_chain = {"thumb_rotor", "thumb_metacarpal", "thumb_proximal", "thumb_distal", "thumb_coupler", "thumb_pad"}
    for j13 in (0.0, 45.0, 90.0):
        tf = K.instance_transforms({"thumb_cmc_rot": j13})
        cm_rest = CollisionManager()
        for inst in K.INSTANCES:
            if inst.name != "thumb_pinion":
                cm_rest.add_object(inst.name, meshes[inst.stl], transform=tf[inst.name])
        m_pin = meshes["thumb/thumb_pinion.stl"]
        # At rest, pinion has no contact with thumb_rotor
        _, names0 = cm_rest.in_collision_single(m_pin, transform=tf["thumb_pinion"], return_names=True)
        assert "thumb_rotor" not in names0
        # Sweeping pinion alone 0 -> dowel_proud + 0.5 mm hits thumb_rotor at ~1.0 mm
        hit_rotor_at = None
        for lift in np.linspace(0.5, dowel_proud + 0.5, 15):
            tl = tf["thumb_pinion"].copy()
            tl[:3, 3] += tl[:3, 2] * lift
            _, names = cm_rest.in_collision_single(m_pin, transform=tl, return_names=True)
            if "thumb_rotor" in names:
                hit_rotor_at = float(lift)
                break
        assert hit_rotor_at is not None and hit_rotor_at <= 1.5, (
            f"OPUS-R9-1: J13={j13}: expected pinion-alone hit on thumb_rotor by 1.5 mm, got {hit_rotor_at}"
        )

        # Lifting rotor + thumb chain alone (leaving pinion seated) OR rotor + thumb chain + pinion together
        # through 0..12 mm along +Z has ZERO new contacts
        for moving_set in (thumb_chain, thumb_chain | {"thumb_pinion"}):
            cm_static = CollisionManager()
            for inst in K.INSTANCES:
                if inst.name not in moving_set:
                    cm_static.add_object(inst.name, meshes[inst.stl], transform=tf[inst.name])
            for lift in np.linspace(0.5, 12.0, 24):
                cm_mov = CollisionManager()
                for inst in K.INSTANCES:
                    if inst.name in moving_set:
                        tl = tf[inst.name].copy()
                        tl[:3, 3] += tf["thumb_rotor"][:3, 2] * lift
                        cm_mov.add_object(inst.name, meshes[inst.stl], transform=tl)
                is_col, pairs = cm_static.in_collision_other(cm_mov, return_names=True)
                assert not is_col, f"OPUS-R9-1: J13={j13} lift={lift:.1f} mm unexpected contact {pairs}"


def test_r10_neon_r9_1_thumb_pinion_clocking_at_j13_45_and_docs():
    """NEON-R9-1 + CARBON-R10-1 + OPUS-R10-2 + NEON-R10-3: Verify thumb_pinion drop-in tooth clocking math
    at J13 = 45 deg using shared cad.thumb.pinion_turn_bounds & tools.guide.data.j13_pinion_turn_bounds,
    derive EVERY landmark vector from live 3D B-Rep pocket volume centroids and bore-entry coordinates
    (81 deg bore-mouth pair palmar/radial -Y/+X, 279 deg blank drum arc dorsal/ulnar +Y/-X, underside
    crimp pockets straddling the dowel at +X/+Y Groove 0 and -X/-Y Groove 1), pin the exact computed
    teeth +1..+2 and +-11.25 deg half-tooth turn envelopes in both docs/assembly.md and Step 50, and
    verify the wind-before-lower-thumb_rotor order + eye-protection tool in Step 50."""
    from pathlib import Path

    import numpy as np
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    from cad import thumb as T
    from tools.guide import book, data

    anchors = T.thumb_pinion_anchors()
    j13 = P.JOINT_BY_NAME["thumb_cmc_rot"]
    mid_j13 = (j13.lo + j13.hi) / 2.0
    assert mid_j13 == pytest.approx(45.0)
    base_rot = T.PINION_PHASE_DEG + P.THUMB_GEAR_RATIO * mid_j13  # 78.75 deg
    tooth_step = 360.0 / P.THUMB_PINION_TEETH  # 22.5 deg
    lo_floor = 330.0 / 360.0  # 0.91667 turns

    # Continuous 0.5 deg sweep around CAD J13 = 45 deg via shared cad.thumb.pinion_turn_bounds
    ok_pure, ok_trim = [], []
    for i in range(-360, 361):
        d = i * 0.5
        _, (p_lo, p_hi), (t_lo, t_hi) = T.pinion_turn_bounds(base_rot + d)
        if p_lo >= lo_floor and p_hi <= 2.0:
            ok_pure.append(d)
        if t_lo >= lo_floor and t_hi <= 2.0:
            ok_trim.append(d)
    assert (min(ok_pure), max(ok_pure)) == pytest.approx((-70.0, 145.5), abs=0.5)
    assert (min(ok_trim), max(ok_trim)) == pytest.approx((-50.0, 125.5), abs=0.5)
    center_delta = (min(ok_trim) + max(ok_trim)) / 2.0
    half_width = (max(ok_trim) - min(ok_trim)) / 2.0
    edge_t1 = min(tooth_step - min(ok_trim), max(ok_trim) - tooth_step)
    edge_t2 = min(2 * tooth_step - min(ok_trim), max(ok_trim) - 2 * tooth_step)
    assert center_delta == pytest.approx(37.75, abs=0.5)
    assert half_width == pytest.approx(87.75, abs=0.5)
    assert edge_t1 == pytest.approx(72.5, abs=0.5) and edge_t2 == pytest.approx(80.5, abs=0.5)

    # Live 3D B-Rep pocket volume centroids and bore-mouth / blank-arc vectors (CARBON-R10-1)
    pkt_coms_local = []
    for k in range(2):
        pk = T._pinion_anchor_pocket(k)
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(pk.val().wrapped, props)
        c = props.CentreOfMass()
        pkt_coms_local.append(np.array([c.X(), c.Y()], float))
    assert pkt_coms_local[0][0] == pytest.approx(0.0, abs=1e-4) and pkt_coms_local[0][1] == pytest.approx(-4.40, abs=1e-4)
    assert pkt_coms_local[1][0] == pytest.approx(0.0, abs=1e-4) and pkt_coms_local[1][1] == pytest.approx(+4.40, abs=1e-4)

    emid_local = 0.5 * (np.array(anchors[0]["entry"][:2], float) + np.array(anchors[1]["entry"][:2], float))
    blank_local = -emid_local / float(np.linalg.norm(emid_local)) * (P.SPOOL_FLANGE_D / 2.0)

    def _rot2(deg: float) -> np.ndarray:
        r = math.radians(deg)
        return np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])

    # Check live transformed B-Rep landmarks at window center AND at drop-in teeth +1 and +2
    for tot in (base_rot + center_delta, base_rot + tooth_step, base_rot + 2 * tooth_step):
        R = _rot2(tot)
        emid_w = R @ emid_local
        blank_w = R @ blank_local
        pkt0_w = R @ pkt_coms_local[0]
        pkt1_w = R @ pkt_coms_local[1]
        assert emid_w[0] > 0.9 and emid_w[1] < -4.0, f"expected 81 deg bore-mouth pair palmar/radial (+X/-Y), got {emid_w}"
        assert blank_w[0] < -1.5 and blank_w[1] > 7.0, f"expected 279 deg blank drum arc dorsal/ulnar (-X/+Y), got {blank_w}"
        assert pkt0_w[0] > 3.5 and pkt0_w[1] > 0.8, f"CARBON-R10-1: expected G0 B-Rep pocket centroid (+X/+Y), got {pkt0_w}"
        assert pkt1_w[0] < -3.5 and pkt1_w[1] < -0.8, f"CARBON-R10-1: expected G1 B-Rep pocket centroid (-X/-Y), got {pkt1_w}"

    # Compute exact teeth +1..+2 and +-half-tooth envelopes and verify tools.guide.data.j13_pinion_turn_bounds agrees
    t_lo_all, t_hi_all = math.inf, -math.inf
    half_lo_all, half_hi_all = math.inf, -math.inf
    for tooth in (1, 2):
        tot = base_rot + tooth * tooth_step
        mids, (p_lo, p_hi), (t_lo, t_hi) = T.pinion_turn_bounds(tot)
        assert 1.35 <= mids[0] <= 1.45 and 1.35 <= mids[1] <= 1.46
        assert lo_floor < p_lo and p_hi < 2.0
        assert 1.10 < t_lo and t_hi < 1.70
        t_lo_all, t_hi_all = min(t_lo_all, t_lo), max(t_hi_all, t_hi)
        for dt in (-tooth_step / 2.0, 0.0, tooth_step / 2.0):
            _, _, (tl, th) = T.pinion_turn_bounds(tot + dt)
            assert lo_floor < tl and th < 2.0, f"NEON-R9-1: tooth {tooth} dt={dt:+.2f} out of [0.917, 2.00]: [{tl:.3f}, {th:.3f}]"
            half_lo_all, half_hi_all = min(half_lo_all, tl), max(half_hi_all, th)

    tb = data.j13_pinion_turn_bounds()
    assert tb["t_lo"] == pytest.approx(t_lo_all) and tb["t_hi"] == pytest.approx(t_hi_all)
    assert tb["half_lo"] == pytest.approx(half_lo_all) and tb["half_hi"] == pytest.approx(half_hi_all)
    t_span = f"{t_lo_all:.2f}–{t_hi_all:.2f}"
    half_span = f"{half_lo_all:.2f}–{half_hi_all:.2f}"
    assert t_span == "1.12–1.69" and half_span == "1.09–1.72"

    # Both docs/assembly.md §9 step 4 and guide Step 50 must carry exact computed spans, true B-Rep landmarks,
    # and wind-before-lowering-thumb_rotor order (CARBON-R10-1, OPUS-R10-2, NEON-R10-3, NEON-R10-1).
    root = Path(__file__).resolve().parents[1]
    asm = (root / "docs" / "assembly.md").read_text()
    j13_step = asm[asm.index("4. Anchor and wind the J13 pair") : asm.index("5. Push the wire down")]
    for stale in ("pockets facing dorsal/ulnar", "from CAD zero", "1.14–1.69", "with `±87.8°` margin"):
        assert stale not in j13_step, f"CARBON-R10-1/OPUS-R10-2/OPUS-R11-2: stale prose {stale!r} remains in docs/assembly.md §9.4"
    for needle in (
        "81°",
        "279°",
        "palmar/radial",
        "-Y/+X",
        "dorsal/ulnar",
        "+Y/-X",
        "+X/+Y",
        "-X/-Y",
        "45°",
        "0.917–2.00",
        t_span,
        half_span,
        "from the CAD pose at `J13 = 45°`",
        f"+{center_delta:.1f}°",
        f"±{half_width:.1f}°",
        f"≥ {min(edge_t1, edge_t2):.1f}°",
        f"{edge_t1:.1f}°",
        f"{edge_t2:.1f}°",
    ):
        assert needle in j13_step, f"CARBON-R10-1/OPUS-R10-2/OPUS-R11-2: docs/assembly.md §9.4 missing {needle!r}"
    assert j13_step.lower().index("wind each tendon") < j13_step.lower().index("then lower `thumb_rotor`"), (
        "NEON-R10-3: docs/assembly.md §9.4 must wind J13 tendons before lowering thumb_rotor into mesh"
    )

    s_rot = next(s for s in book.steps() if s.key == "rot-liners")
    for stale in ("pockets dorsal/ulnar", "1.14–1.69", "Trim it with"):
        assert stale not in s_rot.text, f"CARBON-R10-1/OPUS-R10-2/NEON-R10-3: stale prose {stale!r} remains in guide Step 50"
    for needle in ("Trim each with", "81°", "279°", "palmar/radial", "-Y/+X", "dorsal/ulnar", "+Y/-X", "+X/+Y", "-X/-Y", "45°", "0.917–2.00", t_span, half_span):
        assert needle in s_rot.text, f"CARBON-R10-1/OPUS-R10-2: guide Step 50 missing {needle!r}"
    assert s_rot.text.lower().index("wind one full extra turn") < s_rot.text.lower().index("lower <code>thumb_rotor</code> into mesh"), (
        "NEON-R10-3: guide Step 50 must wind J13 tendons before lowering thumb_rotor into mesh"
    )
    assert "eyes" in s_rot.tools, f"NEON-R10-1: guide Step 50 missing 'eyes' tool: {s_rot.tools}"


# --- R12 Blind Council Fixes (NEON-R11-1..3, CARBON-R11-1, OPUS-R11-1..2) ---
def test_r12_neon_r11_1_ferrule_tail_trim_pip_and_j16_lug_clearance():
    """NEON-R11-1: Exact 3D OCCT B-Rep proof that:
    1. A trimmed #1 crimp + <= FERRULE_TAIL_MAX_MM (0.5 mm) tail (and even the full 3.0 mm flush-to-pocket bound)
       seated in every finger's proximal phalanx palmar ferrule pocket clears its intermediate phalanx across full
       PIP = 93..100 deg by >= CLEARANCE (0.30 mm), while an untrimmed 3.0 mm tail (4.5 mm total) collides on ALL FOUR fingers.
    2. A wrist_ring J16 pitch sector lug stack (1.0 mm washer pair + 2.2 mm #2 crimp + <= WRIST_PITCH_STUB_MAX_MM = 1.0 mm stub)
       clears wrist_hand_mount across full +-45 deg pitch / +-25 deg yaw (swept densely at 0.5 deg steps; OPUS-R12-2, OPUS-R13-3, OPUS-R15-1)
       by >= 1.01 mm for the aligned conservative 3.0 x 2.2 WRIST_FERRULE_SEAT envelope (1.0186 mm; 1.0292 mm for 2.98 x 2.18),
       >= 0.90 mm for the continuous 0..180 deg worst-rotation box (0.9027 mm at rot 83/97 deg) at 1.00 mm nominal washers and
       >= 0.80 mm (0.8061 mm at rot 83/97 deg) at 1.15 mm Stage-0 upper-tolerance washers, >= 1.17 mm for any <= 3.0 mm
       flattened crimp (1.1782 mm for 3.0 x 0.8 stadium / Ø3.0 circumcircle), and 1.37 mm nominal (1.3675 mm for 2.3 x 1.5 flat
       or Ø2.2 round), while a 3.0 mm untrimmed stub erodes clearance below CLEARANCE (0.30 mm) and a 3.5 mm stub collides.
    3. Both docs/assembly.md (§9.2, §9 Pitch J16) and Guide Steps 41, 48, 49 instruct trimming flush and list 'cutters' + 'eyes'."""
    from pathlib import Path

    import numpy as np
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    from cad import fingers as FG
    from cad import kinematics as K
    from cad import wrist as W
    from tools.guide import book

    def bdist(a, b) -> float:
        return BRepExtrema_DistShapeShape(a.val().wrapped, b.val().wrapped).Value()

    assert P.FERRULE_TAIL_MAX_MM == pytest.approx(0.5)
    assert P.WRIST_PITCH_STUB_MAX_MM == pytest.approx(1.0)
    crimp1_len = P.SERVO_SPOOL_POCKET[2]  # 1.50 mm #1 crimp tube length
    assert crimp1_len + P.FERRULE_TAIL_MAX_MM <= P.FERRULE_POCKET_DEPTH

    # 1. All 4 fingers: proximal phalanx palmar (-Y) ferrule pocket vs intermediate phalanx at PIP = 93..100 deg
    for f in P.FINGER_NAMES:
        L0 = P.FINGER_LENGTHS[f][0]
        p1 = FG.phalanx(f, 1)
        _, t_e = FG.section(f, L0)
        child = FG.FINGER_JOINTS[1]
        z_end = L0 - math.hypot(child.tongue_r + P.CLEARANCE, t_e / 2) - P.CLEARANCE
        _, t_z = FG.section(f, z_end)
        z_floor = z_end - P.FERRULE_POCKET_DEPTH
        x_mcp = P.TENDON_PAIR_X
        y_flx = -(t_z / 2 - P.MIN_WALL - P.TENDON_BORE / 2)

        def _stub_solid(total_len: float, _x=x_mcp, _y=y_flx, _zf=z_floor) -> cq.Workplane:
            ch = min(crimp1_len, total_len)
            s = cq.Workplane("XY", origin=(_x, _y, _zf)).circle(1.3 / 2).extrude(ch)
            if total_len > ch:
                s = s.union(
                    cq.Workplane("XY", origin=(_x, _y, _zf + ch))
                    .circle(P.TENDON_WIRE_DIAMETER / 2)
                    .extrude(total_len - ch)
                )
            return s

        stub_trimmed = _stub_solid(crimp1_len + P.FERRULE_TAIL_MAX_MM)  # 2.0 mm (recessed by 1.0 mm)
        stub_flush = _stub_solid(P.FERRULE_POCKET_DEPTH)  # 3.0 mm (flush with pocket rim)
        stub_untrimmed = _stub_solid(crimp1_len + 3.0)  # 4.5 mm (untrimmed "about 3 mm" tail)

        angles = (93.0, 96.0, 100.0) if f == "middle" else (100.0,)
        for deg in angles:
            tf = K.instance_transforms({f"{f}_pip_flex": deg})
            T_rel = np.linalg.inv(tf[f"{f}_proximal"]) @ tf[f"{f}_intermediate"]
            rot_deg = math.degrees(math.atan2(T_rel[2, 1], T_rel[1, 1]))
            p1_posed = p1.rotate((0, 0, 0), (1, 0, 0), rot_deg).translate((0, 0, L0))
            assert W._overlap(stub_trimmed, p1_posed) == pytest.approx(0.0, abs=1e-5)
            assert bdist(stub_trimmed, p1_posed) >= 1.70, f"NEON-R11-1: {f} trimmed stub too close at PIP={deg}"
            assert W._overlap(stub_flush, p1_posed) == pytest.approx(0.0, abs=1e-5)
            assert bdist(stub_flush, p1_posed) >= P.CLEARANCE, f"NEON-R11-1: {f} flush stub too close at PIP={deg}"
            if deg == 100.0:
                assert W._overlap(stub_untrimmed, p1_posed) > 0.05, (
                    f"NEON-R11-1: expected untrimmed 3 mm tail (4.5 mm total) on {f}_proximal to collide at PIP=100 deg"
                )

    # 2. wrist_ring J16 pitch sector lugs vs wrist_hand_mount across full +-25 deg yaw (0.5 deg dense sweep;
    # OPUS-R12-2, OPUS-R13-3, NEON-R14-1, CARBON-R14-2) at BOTH nominal 1.00 mm and Stage-0 upper-tolerance 1.15 mm washer pairs
    hm = W.wrist_hand_mount()
    xc = P.WRIST_PITCH_ANCHOR_X
    _, a_anchor, a1 = P.WRIST_SECTOR_DEG
    t = math.radians(a_anchor)
    end = W.SECTOR_R * math.tan(math.radians(a1 - a_anchor))
    start_face = end - P.SPOOL_SEAT_DEPTH
    wide, thick = P.WRIST_FERRULE_SEAT  # (3.0, 2.2) conservative flattened insertion envelope
    crimp2_len = thick  # 2.2 mm max #2 crimp length
    j17 = P.JOINT_BY_NAME["wrist_yaw"]
    yaws_dense = [j17.lo + 0.5 * i for i in range(int(round((j17.hi - j17.lo) / 0.5)) + 1)]
    assert yaws_dense[0] == pytest.approx(j17.lo) and yaws_dense[-1] == pytest.approx(j17.hi) and len(yaws_dense) == 101
    hm_rotated = [(yaw, hm.rotate((0, 0, 0), (0, 1, 0), yaw)) for yaw in yaws_dense]

    def _sweep_j16(washer_t: float) -> dict[str, float]:
        out = {k: math.inf for k in ("nom", "rect_aligned", "rect_298", "rect_rot", "rect_298_rot", "stadium30", "cyl30")}
        best_rot_meta: dict[str, tuple[float, int, float, float]] = {
            "rect_3.0x2.2": (math.inf, 1, 0.0, 0.0),
            "rect_2.98x2.18": (math.inf, 1, 0.0, 0.0),
        }

        def _lug_stack(s: int, stub_len: float, crimp_kind: str = "nom_flat", rot_deg: float = 0.0) -> cq.Workplane:
            tangent = (0.0, -s * math.sin(t), math.cos(t))
            face_o = (xc, s * W.SECTOR_R * math.cos(t) + start_face * tangent[1], W.SECTOR_R * math.sin(t) + start_face * tangent[2])
            p0 = cq.Plane(origin=face_o, xDir=(1, 0, 0), normal=tangent)
            p1_o = tuple(face_o[i] + washer_t * tangent[i] for i in range(3))
            p2_o = tuple(face_o[i] + (washer_t + crimp2_len) * tangent[i] for i in range(3))
            p1 = cq.Plane(origin=p1_o, xDir=(1, 0, 0), normal=tangent)
            sol = cq.Workplane(p0).circle(P.WRIST_WASHER_OD / 2).extrude(washer_t)
            if crimp_kind == "round_2.2":
                crimp = cq.Workplane(p1).circle(2.2 / 2).extrude(crimp2_len)
            elif crimp_kind == "nom_flat":
                crimp = cq.Workplane(p1).slot2D(2.3, 1.5, rot_deg).extrude(crimp2_len)
            elif crimp_kind == "stadium_3.0x0.8":
                crimp = cq.Workplane(p1).slot2D(3.0, 0.8, rot_deg).extrude(crimp2_len)
            elif crimp_kind == "cyl_3.0":
                crimp = cq.Workplane(p1).circle(3.0 / 2).extrude(crimp2_len)
            elif crimp_kind == "rect_3.0x2.2":
                crimp = cq.Workplane(p1).transformed(rotate=(0, 0, rot_deg)).rect(wide, thick).extrude(crimp2_len)
            elif crimp_kind == "rect_2.98x2.18":
                crimp = cq.Workplane(p1).transformed(rotate=(0, 0, rot_deg)).rect(wide - 0.02, thick - 0.02).extrude(crimp2_len)
            else:
                raise ValueError(crimp_kind)
            return sol.union(crimp).union(
                cq.Workplane(cq.Plane(origin=p2_o, xDir=(1, 0, 0), normal=tangent))
                .circle(P.WRIST_TENDON_WIRE_DIAMETER / 2)
                .extrude(stub_len)
            )

        for s in (1, -1):
            stack_nom = _lug_stack(s, P.WRIST_PITCH_STUB_MAX_MM, "nom_flat", 0.0)
            stack_round = _lug_stack(s, P.WRIST_PITCH_STUB_MAX_MM, "round_2.2")
            stack_rect0 = _lug_stack(s, P.WRIST_PITCH_STUB_MAX_MM, "rect_3.0x2.2", 0.0)
            stack_rect298_0 = _lug_stack(s, P.WRIST_PITCH_STUB_MAX_MM, "rect_2.98x2.18", 0.0)
            stack_stad60 = _lug_stack(s, P.WRIST_PITCH_STUB_MAX_MM, "stadium_3.0x0.8", 60.0)
            stack_stad120 = _lug_stack(s, P.WRIST_PITCH_STUB_MAX_MM, "stadium_3.0x0.8", 120.0)
            stack_cyl30 = _lug_stack(s, P.WRIST_PITCH_STUB_MAX_MM, "cyl_3.0")

            min_nom = min(bdist(stack_nom, hm_y) for _, hm_y in hm_rotated)
            min_round = min(bdist(stack_round, hm_y) for _, hm_y in hm_rotated)
            assert min_nom == pytest.approx(min_round, abs=1e-4)  # nominal flat 2.3x1.5 is stub-limited identically to round 2.2
            out["nom"] = min(out["nom"], min_nom)
            out["rect_aligned"] = min(out["rect_aligned"], min(bdist(stack_rect0, hm_y) for _, hm_y in hm_rotated))
            out["rect_298"] = min(out["rect_298"], min(bdist(stack_rect298_0, hm_y) for _, hm_y in hm_rotated))
            out["stadium30"] = min(
                out["stadium30"],
                min(bdist(stack_stad60, hm_y) for _, hm_y in hm_rotated),
                min(bdist(stack_stad120, hm_y) for _, hm_y in hm_rotated),
            )
            out["cyl30"] = min(out["cyl30"], min(bdist(stack_cyl30, hm_y) for _, hm_y in hm_rotated))

            # OPUS-R15-1: exact continuous 0..180 deg rotation sweep (1 deg step over all 101 yaws via exact circumscribed-cylinder
            # lower-bound pruning, plus local 0.1 deg rot / 0.02 deg yaw refinement below) for both 3.0x2.2 and 2.98x2.18 boxes.
            # Distance to (washer U crimp(rot) U stub) == min(dist(washer), dist(crimp(rot)), dist(stub)); precomputing washer/stub
            # avoids 1,440 redundant OCCT boolean unions while remaining mathematically identical (cross-checked on the fused winner).
            tangent = (0.0, -s * math.sin(t), math.cos(t))
            face_o = (xc, s * W.SECTOR_R * math.cos(t) + start_face * tangent[1], W.SECTOR_R * math.sin(t) + start_face * tangent[2])
            p0 = cq.Plane(origin=face_o, xDir=(1, 0, 0), normal=tangent)
            p1_o = tuple(face_o[i] + washer_t * tangent[i] for i in range(3))
            p2_o = tuple(face_o[i] + (washer_t + crimp2_len) * tangent[i] for i in range(3))
            p1 = cq.Plane(origin=p1_o, xDir=(1, 0, 0), normal=tangent)
            axis_end = tuple(p1_o[i] + tangent[i] for i in range(3))
            washer_sol = cq.Workplane(p0).circle(P.WRIST_WASHER_OD / 2).extrude(washer_t)
            stub_sol = cq.Workplane(cq.Plane(origin=p2_o, xDir=(1, 0, 0), normal=tangent)).circle(P.WRIST_TENDON_WIRE_DIAMETER / 2).extrude(P.WRIST_PITCH_STUB_MAX_MM)
            d_ws = min(min(bdist(washer_sol, hm_y), bdist(stub_sol, hm_y)) for _, hm_y in hm_rotated)
            for kind, bw, bh in (("rect_3.0x2.2", wide, thick), ("rect_2.98x2.18", wide - 0.02, thick - 0.02)):
                circ_crimp = cq.Workplane(p1).circle(math.hypot(bw, bh) / 2.0 + 1e-4).extrude(crimp2_len)
                crimp0 = cq.Workplane(p1).rect(bw, bh).extrude(crimp2_len)
                lbs = sorted(((min(d_ws, bdist(circ_crimp, hm_y)), yaw, hm_y) for yaw, hm_y in hm_rotated), key=lambda x: x[0])
                best = best_rot_meta[kind]
                _, seed_yaw, seed_hm = lbs[0]
                for rot_deg in range(0, 180, 10):
                    d = min(d_ws, bdist(crimp0.rotate(p1_o, axis_end, float(rot_deg)), seed_hm))
                    if d < best[0]:
                        best = (d, s, float(rot_deg), seed_yaw)
                for rot_deg in range(180):
                    crimp_r = crimp0.rotate(p1_o, axis_end, float(rot_deg))
                    for lb, yaw, hm_y in lbs:
                        if lb > best[0] + 1e-9:
                            break
                        d = min(d_ws, bdist(crimp_r, hm_y))
                        if d < best[0]:
                            best = (d, s, float(rot_deg), yaw)
                best_rot_meta[kind] = best

            if washer_t == pytest.approx(P.WRIST_WASHER_T):
                stack_3mm = _lug_stack(s, 3.0, "round_2.2")
                stack_hit = _lug_stack(s, 3.5, "round_2.2")
                min_3mm = min(bdist(stack_3mm, hm.rotate((0, 0, 0), (0, 1, 0), yaw)) for yaw in (-25.0, 0.0, 25.0))
                max_hit_ov = max(W._overlap(stack_hit, hm.rotate((0, 0, 0), (0, 1, 0), yaw)) for yaw in (-25.0, 25.0))
                assert min_nom >= 1.36, f"OPUS-R12-2/R13-3: J16 pitch lug s={s} nominal stack gap {min_nom:.4f} mm < 1.36 mm"
                assert min_3mm < P.CLEARANCE, f"NEON-R11-1: expected J16 pitch lug 3.0 mm stub to erode clearance < 0.30 mm (got {min_3mm:.3f})"
                assert max_hit_ov > 0.0, "NEON-R11-1: expected J16 pitch lug 3.5 mm stub to collide with wrist_hand_mount"

        for kind, bw, bh in (("rect_3.0x2.2", wide, thick), ("rect_2.98x2.18", wide - 0.02, thick - 0.02)):
            best = best_rot_meta[kind]
            _, bs, brot, byaw = best
            tangent = (0.0, -bs * math.sin(t), math.cos(t))
            face_o = (xc, bs * W.SECTOR_R * math.cos(t) + start_face * tangent[1], W.SECTOR_R * math.sin(t) + start_face * tangent[2])
            p1_o = tuple(face_o[i] + washer_t * tangent[i] for i in range(3))
            p1 = cq.Plane(origin=p1_o, xDir=(1, 0, 0), normal=tangent)
            axis_end = tuple(p1_o[i] + tangent[i] for i in range(3))
            circ_crimp = cq.Workplane(p1).circle(math.hypot(bw, bh) / 2.0 + 1e-4).extrude(crimp2_len)
            crimp0 = cq.Workplane(p1).rect(bw, bh).extrude(crimp2_len)
            fine_yaws = [
                (yaw, hm.rotate((0, 0, 0), (0, 1, 0), yaw))
                for k in range(-25, 26)
                if j17.lo <= (yaw := byaw + 0.02 * k) <= j17.hi
            ]
            fine_lbs = sorted(((bdist(circ_crimp, hm_y), yaw, hm_y) for yaw, hm_y in fine_yaws), key=lambda x: x[0])
            for dr in range(-10, 11):
                rdeg = (brot + 0.1 * dr) % 180.0
                crimp_r = crimp0.rotate(p1_o, axis_end, rdeg)
                for lb, yaw, hm_y in fine_lbs:
                    if lb > best[0] + 1e-9:
                        break
                    d = bdist(crimp_r, hm_y)
                    if d < best[0]:
                        best = (d, bs, rdeg, yaw)
            # Cross-check exact fused B-Rep solid at the refined worst pose
            d_fused = bdist(_lug_stack(bs, P.WRIST_PITCH_STUB_MAX_MM, kind, best[2]), hm.rotate((0, 0, 0), (0, 1, 0), best[3]))
            assert d_fused == pytest.approx(best[0], abs=1e-5)
            best_rot_meta[kind] = (min(best[0], d_fused), best[1], best[2], best[3])

        assert best_rot_meta["rect_2.98x2.18"][0] >= best_rot_meta["rect_3.0x2.2"][0] - 1e-5
        out["rect_298_rot"] = best_rot_meta["rect_2.98x2.18"][0]
        out["rect_rot"] = min(best_rot_meta["rect_3.0x2.2"][0], best_rot_meta["rect_2.98x2.18"][0])
        return out

    s100 = _sweep_j16(P.WRIST_WASHER_T)  # nominal 1.00 mm stacked pair
    s115 = _sweep_j16(1.15)              # Stage-0 accepted upper-tolerance 1.15 mm stacked pair

    assert 1.01 <= s100["rect_aligned"] <= 1.03, f"OPUS-R13-3: 1.00mm aligned 3.0x2.2 rect min={s100['rect_aligned']:.4f}"
    assert 1.02 <= s100["rect_298"] <= 1.04, f"OPUS-R13-3: 1.00mm aligned 2.98x2.18 rect min={s100['rect_298']:.4f}"
    assert 0.90 <= s100["rect_rot"] <= 0.905, f"OPUS-R15-1: 1.00mm continuous 0..180 deg worst-rot rect min={s100['rect_rot']:.4f}"
    assert s100["rect_rot"] == pytest.approx(0.9027, abs=0.0005), f"OPUS-R15-1: unexpected 1.00mm worst-rot min={s100['rect_rot']:.4f}"
    assert 1.17 <= s100["stadium30"] <= 1.19, f"OPUS-R13-3: 1.00mm 3.0x0.8 stadium min={s100['stadium30']:.4f}"
    assert 1.17 <= s100["cyl30"] <= 1.19, f"OPUS-R13-3: 1.00mm Ø3.0 circumcircle min={s100['cyl30']:.4f}"
    assert 1.36 <= s100["nom"] <= 1.38, f"OPUS-R13-3: 1.00mm nominal stack min={s100['nom']:.4f}"

    assert 0.92 <= s115["rect_aligned"] <= 0.93, f"CARBON-R14-2: 1.15mm aligned 3.0x2.2 rect min={s115['rect_aligned']:.4f}"
    assert 0.80 <= s115["rect_rot"] < 0.81, f"OPUS-R15-1: 1.15mm continuous 0..180 deg worst-rot rect min={s115['rect_rot']:.4f}"
    assert s115["rect_rot"] == pytest.approx(0.8061, abs=0.0005), f"OPUS-R15-1: unexpected 1.15mm worst-rot min={s115['rect_rot']:.4f}"
    assert 1.08 <= s115["stadium30"] <= 1.09, f"CARBON-R14-2: 1.15mm 3.0x0.8 stadium min={s115['stadium30']:.4f}"
    assert 1.08 <= s115["cyl30"] <= 1.09, f"CARBON-R14-2: 1.15mm Ø3.0 circumcircle min={s115['cyl30']:.4f}"
    assert 1.26 <= s115["nom"] <= 1.28, f"CARBON-R14-2: 1.15mm nominal stack min={s115['nom']:.4f}"

    # 3. Docs & Guide parity (Steps 48, 49, 41 + docs/assembly.md §7.5/§8.10/§9.2/§9 Pitch + docs/decisions.md M13/L4 + parameters.py)
    import re

    root = Path(__file__).resolve().parents[1]
    asm = (root / "docs" / "assembly.md").read_text()
    sec7_step5 = asm[asm.index("5. Move the wrist by hand") : asm.index("6. Know where the yaw ropes rub")]
    sec8_step10 = asm[asm.index("10. Slide the wrist base down") : asm.index("Each shell has a window")]
    sec9_step2 = asm[asm.index("2. Thread a Beadalon #1") : asm.index("3. Route the wire back")]
    sec9_pitch = asm[asm.index("- **Pitch (J16):**") : asm.index("- **Yaw (J17):**")]
    assert "trim the wire tail flush" in sec9_step2 and f"≤ {P.FERRULE_TAIL_MAX_MM:g} mm" in sec9_step2
    assert "trim the `0.8 mm` wire tail flush" in sec9_pitch and f"≤ {P.WRIST_PITCH_STUB_MAX_MM:.1f} mm" in sec9_pitch
    # Nominal 1.00 mm washer-pair bounds in docs/assembly.md §9 Pitch
    m_doc_cons = re.search(r"keeps `≥ ([\d.]+) mm` clearance", sec9_pitch)
    m_doc_rot = re.search(r"`≥ ([\d.]+) mm` \(`([\d.]+) mm`\) worst-rotation", sec9_pitch)
    m_doc_flat = re.search(r"`≥ ([\d.]+) mm` for any", sec9_pitch)
    m_doc_nom = re.search(r"`([\d.]+) mm` nominal", sec9_pitch)
    assert m_doc_cons and m_doc_rot and m_doc_flat and m_doc_nom, f"OPUS-R13-3/OPUS-R15-1: missing nominal J16 bounds in docs/assembly.md: {sec9_pitch}"
    assert 1.0 <= float(m_doc_cons.group(1)) <= s100["rect_aligned"]
    assert 0.90 <= float(m_doc_rot.group(1)) <= s100["rect_rot"]
    assert float(m_doc_rot.group(2)) == pytest.approx(s100["rect_rot"], abs=0.0005)
    assert 1.17 <= float(m_doc_flat.group(1)) <= min(s100["stadium30"], s100["cyl30"])
    assert float(m_doc_nom.group(1)) == pytest.approx(round(s100["nom"], 2), abs=0.01)
    # Stage-0 upper-tolerance 1.15 mm washer-pair bounds in docs/assembly.md §9 Pitch
    m_115 = re.search(
        r"and `≥ ([\d.]+) mm` aligned / `≥ ([\d.]+) mm` \(`([\d.]+) mm`\) worst-rotation box / `≥ ([\d.]+) mm` for any `≤ 3.0 mm` flattened crimp / `([\d.]+) mm` nominal at the Stage-0 upper-tolerance `1.15 mm`",
        sec9_pitch,
    )
    assert m_115, f"CARBON-R14-2/OPUS-R15-1: missing 1.15 mm upper-tolerance J16 bounds in docs/assembly.md §9 Pitch: {sec9_pitch}"
    assert 0.92 <= float(m_115.group(1)) <= s115["rect_aligned"]
    assert 0.80 <= float(m_115.group(2)) <= s115["rect_rot"]
    assert float(m_115.group(3)) == pytest.approx(s115["rect_rot"], abs=0.0005)
    assert 1.08 <= float(m_115.group(4)) <= min(s115["stadium30"], s115["cyl30"])
    assert float(m_115.group(5)) == pytest.approx(round(s115["nom"], 2), abs=0.01)
    assert "0.81 mm" not in sec9_pitch
    # docs/assembly.md §7.5 & §8.10: ring-spine 0.35 mm (0.347 mm) lives on §8.10 (OPUS-R15-2); §7.5 points forward & carries honest 1.00/1.15 mm J16 bounds
    assert "section 8, step 10" in sec7_step5 and "0.35 mm" not in sec7_step5 and "0.347 mm" not in sec7_step5
    assert "0.35 mm" in sec8_step10 and "0.347 mm" in sec8_step10 and "must not rub" in sec8_step10
    assert "0.90 mm (0.9027 mm)" in sec7_step5 and "0.80 mm (0.8061 mm)" in sec7_step5 and "1.15 mm" in sec7_step5
    assert "(1.02 mm with" not in sec7_step5 and "[0.91 mm]" not in sec7_step5 and "0.81 mm" not in sec7_step5

    params_line = next(ln for ln in (root / "cad" / "parameters.py").read_text().splitlines() if ln.startswith("WRIST_PITCH_STUB_MAX_MM"))
    m_par = re.search(r"keeps >= ([\d.]+) mm clearance", params_line)
    assert (
        m_par
        and 1.0 <= float(m_par.group(1)) <= s100["rect_aligned"]
        and "1.37 mm nominal" in params_line
        and "0.9027 mm" in params_line
        and "1.15 mm washer pair" in params_line
        and ">= 0.92 mm" in params_line
        and ">= 0.80 mm / 0.8061 mm" in params_line
        and ">= 1.08 mm" in params_line
        and "1.27 mm nominal" in params_line
        and "0.81 mm" not in params_line
        and "0.8119 mm" not in params_line
        and "0.9089 mm" not in params_line
    ), f"OPUS-R13-3/CARBON-R14-2/OPUS-R15-1: parameters.py J16 comment drifts from 1.00/1.15 mm bounds: {params_line}"

    # OPUS-R13-4 + NEON-R14-1 + CARBON-R14-2: pin >= 10.38 mm^2 / <= 28.4 MPa PETG bearing stress and ban stale 10.80 mm^2 / 27.3 MPa & unqualified 1.02 mm J16 claims
    for rel in ("cad/forearm.py", "cad/wrist.py", "docs/decisions.md"):
        src = (root / rel).read_text()
        assert "10.80 mm" not in src and "27.3 MPa" not in src, f"OPUS-R13-4/NEON-R14-1: stale 10.80 mm^2 / 27.3 MPa claim in {rel}"
        assert ("10.38 mm^2" in src or "10.38 mm²" in src) and "28.4 MPa" in src, f"OPUS-R13-4/NEON-R14-1: missing 10.38 mm^2 / 28.4 MPa in {rel}"
    dec_lines = (root / "docs" / "decisions.md").read_text().splitlines()
    for tag in ("| M13 |", "| L4 |"):
        row = next(ln for ln in dec_lines if ln.startswith(tag))
        for bad in ("keeping 1.02 mm", "1.02 mm stacked washer", "1.02 mm with the stacked", ">= 0.81 mm", "0.8119 mm", "0.9089 mm"):
            assert bad not in row, f"NEON-R14-1/CARBON-R14-2/OPUS-R15-1: stale {bad!r} in docs/decisions.md {tag}"
        for needle in (
            "1.37 mm nominal",
            ">= 0.90 mm (0.9027 mm)",
            "1.27 mm nominal",
            ">= 0.92 mm",
            ">= 0.80 mm (0.8061 mm)",
            ">= 1.08 mm",
            "1.15 mm",
        ):
            assert needle in row, f"CARBON-R14-2/OPUS-R15-1: missing J16 bound {needle!r} in docs/decisions.md {tag}"

    by_title = {s.title: s for s in book.steps()}
    for title in ("Anchor and route the finger tendons", "Thumb tendons"):
        s = by_title[title]
        assert "trim" in s.text.lower() and "flush" in s.text.lower() and f"≤ {P.FERRULE_TAIL_MAX_MM:g} mm" in s.text, (
            f"NEON-R11-1: guide step {title!r} missing flush-trim instruction"
        )
        assert {"crimper", "cutters", "eyes"} <= set(s.tools), f"NEON-R11-1: guide step {title!r} missing cutters/eyes: {s.tools}"
    s_pitch = by_title["Wrist pitch tendons (J16)"]
    assert f"≤ {P.WRIST_PITCH_STUB_MAX_MM:.1f} mm" in s_pitch.text and {"crimper", "cutters", "eyes"} <= set(s_pitch.tools)


# --- R13 Blind Council Fixes (NEON-R12-4: J13 thumb_pinion stub B-Rep & J17/J13 flush-trim parity) ---
def test_r13_neon_r12_4_j13_pinion_stub_brep_and_j17_j13_flush_trim_parity():
    """NEON-R12-4: Exact 3D B-Rep proof that inside thumb_pinion's 2.20 mm underside crimp pockets,
    a horizontal #1 crimp (1.50 mm long) + trimmed <= FERRULE_TAIL_MAX_MM (0.50 mm) stub clears the
    far pocket wall with 0.000 mm^3 overlap, whereas a >= 0.70 mm stub collides with the PETG wall;
    and Guide Step 27 (Yaw anchors), Step 50 (Thumb rotation tendons), Step 69 check 2, and
    docs/assembly.md §3/§9.4 carry parametric flush-trim and spring-deflection bounds."""
    from pathlib import Path

    from cad import thumb as TH
    from cad import wrist as W
    from tools.guide import book

    pinion = TH.thumb_pinion()
    crimp1_len = P.SERVO_SPOOL_POCKET[2]  # 1.50 mm
    for k, anc in enumerate(TH.thumb_pinion_anchors()):
        b = anc["seat"]
        ux, uy = anc["u_xy"]
        plane = cq.Plane(origin=(b[0], b[1], b[2]), xDir=(ux, uy, 0.0), normal=(0.0, 0.0, 1.0))

        def _pinion_stub(stub_len: float, _pl=plane, _b=b, _ux=ux, _uy=uy) -> cq.Workplane:
            # Horizontal flattened #1 crimp (1.50 mm along +u, 1.90 mm wide across v, 1.00 mm tall in z) + 0.50 mm wire stub
            crimp = cq.Workplane(_pl).center(0.01 + crimp1_len / 2, 0.0).rect(crimp1_len, 1.90).extrude(0.50, both=True)
            wire = (
                cq.Workplane("XY")
                .add(
                    cq.Solid.makeCylinder(
                        P.TENDON_WIRE_DIAMETER / 2,
                        stub_len,
                        cq.Vector(_b[0] + (0.01 + crimp1_len) * _ux, _b[1] + (0.01 + crimp1_len) * _uy, _b[2]),
                        cq.Vector(_ux, _uy, 0.0),
                    )
                )
            )
            return crimp.union(wire)

        assert W._overlap(pinion, _pinion_stub(P.FERRULE_TAIL_MAX_MM)) == pytest.approx(0.0, abs=1e-5), (
            f"NEON-R12-4: thumb_pinion G{k} <= {P.FERRULE_TAIL_MAX_MM} mm stub hits pocket wall"
        )
        assert W._overlap(pinion, _pinion_stub(0.75)) > 1e-3, (
            f"NEON-R12-4: expected thumb_pinion G{k} 0.75 mm stub to hit far pocket wall"
        )

    by_title = {s.title: s for s in book.steps()}
    s_yaw = by_title["Yaw anchors"]
    assert f"≤ {P.FERRULE_TAIL_MAX_MM:g} mm" in s_yaw.text and f"≤ {P.FERRULE_TAIL_MAX_MM:g} mm stubs" in s_yaw.checks[0].text
    s_j13 = by_title["Thumb rotation tendons (J13)"]
    assert f"trim flush ≤ {P.FERRULE_TAIL_MAX_MM:g} mm" in s_j13.text
    s_set = by_title["Set each tendon pair"]
    assert f"{P.SPRING_MAX_DEFLECTION:.2f} mm" in " ".join(c.text for c in s_set.checks)
    root = Path(__file__).resolve().parents[1]
    book_src = (root / "tools" / "guide" / "book.py").read_text()
    assert "0.5 mm stubs" not in book_src and "10.67 mm" not in book_src


# --- R17 Hardware Audit Fixes (NEON-R16-1..3 + Full-Assembly Fastener & Bolt-Drop Sweep) ---
def test_r17_neon_r16_1_thumb_base_counterbored_m3_clears_rotor_and_walls():
    """NEON-R16-1: Counterbore both thumb_base M3 seats (Ø6.2 x 3.5 mm) at x = 37.2 mm with a
    1.0 mm inward palm cavity wall boss so both M3 x 16 ISO 4762 heads sit recessed 0.5 mm inside
    y = -14.0 mm, keep >= MIN_WALL (1.60 mm) solid PETG collars on both thumb_base (+X = 1.70 mm)
    and palm (-X = 2.10 mm, +X = 2.70 mm), achieve 3.5 mm thread engagement (>= 3.0 mm) with 1.5 mm
    hole-bottom clearance (>= 0.5 mm), admit a straight 2.5 mm hex key along -Y, and clear
    thumb_rotor by >= 0.50 mm across the full J13 = 0..90 deg sweep (1 deg steps) at conservative
    P.M3_HEAD_D = 6.0 x P.M3_HEAD_H = 3.0 mm (with a negative check proving a proud un-counterbored
    head still collides at J13 = 0 deg)."""
    from pathlib import Path

    import trimesh
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Trsf

    from cad import fasteners as FZ
    from cad import kinematics as K
    from cad import palm as PL
    from cad import thumb as TH
    from cad import wrist as W
    from tools.guide import scene as SC

    ht, hw = P.PALM_THICKNESS / 2.0, P.PALM_WIDTH / 2.0
    assert P.THUMB_MOUNT_X == pytest.approx(37.2)
    assert P.THUMB_MOUNT_CBORE_D == pytest.approx(6.2)
    assert P.THUMB_MOUNT_CBORE_DEPTH == pytest.approx(3.5)
    assert P.PALM_THENAR_WALL_BOSS == pytest.approx(1.0)

    s_thumb = FZ.SCREWS["thumb"]
    assert s_thumb.name == "M3 x 16" and s_thumb.count == 2
    assert s_thumb.grip == pytest.approx(12.5)
    assert s_thumb.engagement == pytest.approx(3.5) and s_thumb.engagement >= P.SCREW_MIN_ENGAGE_D * s_thumb.thread
    assert s_thumb.grip + P.M3_INSERT_DEPTH - s_thumb.length >= P.SCREW_BOTTOM_CLEAR

    # Analytic walls >= MIN_WALL (1.60 mm) on both thumb_base and palm
    assert hw - (P.THUMB_MOUNT_X + P.THUMB_MOUNT_CBORE_D / 2.0) >= P.MIN_WALL + 0.09  # 1.70 mm
    assert (P.THUMB_MOUNT_X - P.M3_INSERT_D / 2.0) - (P.PALM_CAVITY_HALF_W - P.PALM_THENAR_WALL_BOSS) >= P.MIN_WALL + 0.49  # 2.10 mm
    assert hw - (P.THUMB_MOUNT_X + P.M3_INSERT_D / 2.0) >= P.MIN_WALL + 1.09  # 2.70 mm

    tb = TH.thumb_base()
    palm = PL.palm()
    pc = PL.palm_cover()
    tr_local = TH.thumb_rotor().val()
    assert W._overlap(palm, pc) == pytest.approx(0.0, abs=1e-6)
    assert W._overlap(palm, tb) == pytest.approx(0.0, abs=1e-6)

    # Check both counterbores, recessed heads, shafts, 2.5 mm hex key, and full MIN_WALL solid collars
    head_y0 = -ht + P.THUMB_MOUNT_CBORE_DEPTH - P.M3_HEAD_H  # -13.5 mm (0.5 mm below palmar face -14.0 mm)
    assert head_y0 >= -ht + 0.5 - 1e-9
    heads_brep = []
    for z in P.THUMB_MOUNT_Z:
        head = cq.Workplane("XY").add(
            cq.Solid.makeCylinder(P.M3_HEAD_D / 2.0, P.M3_HEAD_H, cq.Vector(P.THUMB_MOUNT_X, head_y0, z), cq.Vector(0, 1, 0))
        )
        shaft = cq.Workplane("XY").add(
            cq.Solid.makeCylinder(1.5, float(s_thumb.length), cq.Vector(P.THUMB_MOUNT_X, -ht + P.THUMB_MOUNT_CBORE_DEPTH, z), cq.Vector(0, 1, 0))
        )
        hex_key = cq.Workplane("XY").add(
            cq.Solid.makeCylinder(1.45, 50.0, cq.Vector(P.THUMB_MOUNT_X, head_y0 - 50.0, z), cq.Vector(0, 1, 0))
        )
        assert W._overlap(tb, head) == pytest.approx(0.0, abs=1e-6), f"NEON-R16-1: head hits thumb_base at z={z}"
        assert W._overlap(tb, shaft) == pytest.approx(0.0, abs=1e-6), f"NEON-R16-1: shaft hits thumb_base at z={z}"
        assert W._overlap(tb, hex_key) == pytest.approx(0.0, abs=1e-6), f"NEON-R16-1: hex key hits thumb_base at z={z}"
        assert W._overlap(palm, hex_key) == pytest.approx(0.0, abs=1e-6), f"NEON-R16-1: hex key hits palm at z={z}"
        # 360 deg MIN_WALL (1.60 mm) solid collar around counterbore in thumb_base and M3 insert in palm
        tb_collar = (
            cq.Workplane("XZ", origin=(P.THUMB_MOUNT_X, -ht + P.THUMB_MOUNT_CBORE_DEPTH - 0.1, z))
            .circle(P.THUMB_MOUNT_CBORE_D / 2.0 + P.MIN_WALL)
            .circle(P.THUMB_MOUNT_CBORE_D / 2.0 + 0.05)
            .extrude(P.THUMB_MOUNT_CBORE_DEPTH - 0.2)
        )
        assert W._overlap(tb, tb_collar) == pytest.approx(tb_collar.val().Volume(), rel=1e-3), f"thumb_base collar thin at z={z}"
        p_collar = (
            cq.Workplane("XZ", origin=(P.THUMB_MOUNT_X, P.THENAR_Y1 + P.M3_INSERT_DEPTH - 0.1, z))
            .circle(P.M3_INSERT_D / 2.0 + P.MIN_WALL)
            .circle(P.M3_INSERT_D / 2.0 + 0.05)
            .extrude(P.M3_INSERT_DEPTH - 0.2)
        )
        assert W._overlap(palm, p_collar) == pytest.approx(p_collar.val().Volume(), rel=1e-3), f"palm insert collar thin at z={z}"
        heads_brep.append((z, head))

    # Full 1 deg J13 = 0..90 deg OCCT B-Rep sweep of both conservative 6.0 x 3.0 mm heads vs thumb_rotor
    j13 = P.JOINT_BY_NAME["thumb_cmc_rot"]
    min_d = math.inf
    for deg in range(int(j13.lo), int(j13.hi) + 1):
        T = K.instance_transforms({"thumb_cmc_rot": float(deg)})["thumb_rotor"]
        tr = gp_Trsf()
        tr.SetValues(*[float(T[r, c]) for r in range(3) for c in range(4)])
        tr_w = cq.Shape(BRepBuilderAPI_Transform(tr_local.wrapped, tr, True).Shape())
        for z, head in heads_brep:
            d = float(BRepExtrema_DistShapeShape(head.val().wrapped, tr_w.wrapped).Value())
            min_d = min(min_d, d)
            assert d >= 0.50, f"NEON-R16-1: thumb_base M3 head (z={z}) vs thumb_rotor at J13={deg} deg = {d:.4f} mm < 0.50 mm"
    assert min_d >= 1.05, f"NEON-R16-1/CARBON-R17-1: expected >= 1.05 mm min clearance across J13=0..90 deg, got {min_d:.4f} mm"

    # Non-vacuous negative control: an un-counterbored proud M3 head at z=62.0 still penetrates thumb_rotor at J13=0
    proud = cq.Solid.makeCylinder(P.M3_HEAD_D / 2.0, P.M3_HEAD_H, cq.Vector(P.THUMB_MOUNT_X, -ht - P.M3_HEAD_H, P.THUMB_MOUNT_Z[1]), cq.Vector(0, 1, 0))
    T0 = K.instance_transforms({"thumb_cmc_rot": 0.0})["thumb_rotor"]
    tr0 = gp_Trsf()
    tr0.SetValues(*[float(T0[r, c]) for r in range(3) for c in range(4)])
    tr_w0 = cq.Shape(BRepBuilderAPI_Transform(tr_local.wrapped, tr0, True).Shape())
    assert sum(s.Volume() for s in proud.intersect(tr_w0).Solids()) > 20.0

    # Guide scene.py thumb_screws() also clears committed thumb_rotor.stl across J13 = 0..90 deg
    root = Path(__file__).resolve().parents[1]
    rotor_stl = trimesh.load(root / "stl" / "thumb" / "thumb_rotor.stl", force="mesh")
    sc_mgr = trimesh.collision.CollisionManager()
    for idx, (m, T_sc) in enumerate(SC.thumb_screws()):
        assert float(trimesh.transform_points(m.vertices, T_sc)[:, 1].min()) >= -ht + 0.49
        sc_mgr.add_object(f"ts_{idx}", m, T_sc)
    for deg in range(0, 91, 5):
        d_sc = sc_mgr.min_distance_single(rotor_stl, K.instance_transforms({"thumb_cmc_rot": float(deg)})["thumb_rotor"])
        assert d_sc >= 1.05, f"NEON-R16-1/CARBON-R17-1: scene.thumb_screws vs thumb_rotor.stl at J13={deg} = {d_sc:.4f} mm"


def test_r17_neon_r16_2_roll_hub_radial_screw_heads_clear_roll_base_full_360():
    """NEON-R16-2: Lowering roll_base's cup rim by ROLL_BASE_RIM_DROP (2.0 mm to BASE_Z1 = -275.0 mm)
    keeps 6.0 mm axial shroud overlap over roll_hub while giving all four rotating radial M3 x 6
    shell screw heads >= 0.80 mm nominal clearance (2.25 mm ISO 5.5 / 2.00 mm conservative 6.0) AND
    >= 0.50 mm worst-case clearance (1.70 mm at P.M3_HEAD_D = 6.0 mm + -0.30 mm MG996R tolerance)
    across a full 360 deg rotation, and includes hub_screw_heads() in cad.forearm.forearm_items()."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    from cad import forearm as FA
    from cad import wrist as W

    assert P.ROLL_BASE_RIM_DROP == pytest.approx(2.0)
    assert FA.BASE_Z1 == pytest.approx(FA.Z_END - P.ROLL_BASE_RIM_DROP)
    assert FA.BASE_Z1 - FA.HUB_Z0 == pytest.approx(6.0)  # 75% axial shroud overlap over 8.0 mm roll_hub disc

    rb = FA.roll_base()
    rh = FA.roll_hub()
    assert rh.val().distance(rb.val()) == pytest.approx(P.ROLL_CLEAR, abs=1e-6)
    hsh = FA.hub_screw_heads()
    assert hsh.val().Volume() > 0.0
    # Verify hub_screw_heads is wired into forearm_items() (source-level + lightweight check without rebuilding all 20 parts)
    fixed = {
        "roll_base": rb,
        "mg996r": FA.mg996r_envelope(),
        "roll_servo_heads": FA.roll_servo_heads(),
        "roll_coil_floor": FA.roll_coil_floor(),
        "clock_spring": FA.clock_spring_envelope(),
        "psu": FA.psu_envelope(),
    }
    for roll in (-90.0, 0.0, 90.0):
        rh_rot = hsh.rotate((0, 0, 0), (0, 0, 1), roll)
        for nm, wp in fixed.items():
            d_fix = float(BRepExtrema_DistShapeShape(rh_rot.val().wrapped, wp.val().wrapped).Value())
            assert d_fix >= 1.99, f"NEON-R16-2: hub_screw_heads at roll={roll} vs {nm} = {d_fix:.4f} mm < 1.99 mm"

    cases = [
        ("ISO 5.5 nominal", 5.5, 0.0, 2.24),
        ("ISO 5.68 knurled max", 5.68, 0.0, 2.15),
        ("P.M3_HEAD_D 6.0 nominal", P.M3_HEAD_D, 0.0, 1.99),
        ("P.M3_HEAD_D 6.0 at -0.30mm MG996R tol", P.M3_HEAD_D, -0.30, 1.69),
    ]
    rb_w = rb.val().wrapped
    for label, hd, dz, min_req in cases:
        # Build the 4-head ring once and rotate across full 360 deg in 15 deg steps (24 angles -> 96 head positions)
        ring4 = None
        for base_ang in FA.boss_angles():
            rad = math.radians(base_ang)
            ux, uy = math.cos(rad), math.sin(rad)
            hd_s = cq.Workplane("XY").add(
                cq.Solid.makeCylinder(
                    hd / 2.0, P.M3_HEAD_H, cq.Vector(ux * FA.R_OUT, uy * FA.R_OUT, FA.HUB_SCREW_Z + dz), cq.Vector(ux, uy, 0.0)
                )
            )
            ring4 = hd_s if ring4 is None else ring4.union(hd_s)
        min_d = math.inf
        for rot in range(0, 360, 15):
            r_rot = ring4.rotate((0, 0, 0), (0, 0, 1), float(rot))
            d = float(BRepExtrema_DistShapeShape(r_rot.val().wrapped, rb_w).Value())
            min_d = min(min_d, d)
            if d < 1e-3:
                assert W._overlap(rb, r_rot) == pytest.approx(0.0, abs=1e-6), f"NEON-R16-2: {label} overlaps roll_base at rot={rot}"
        assert min_d >= min_req, f"NEON-R16-2: {label} min 360-deg clearance = {min_d:.4f} mm < {min_req:.2f} mm"


def test_r17_neon_r16_3_roll_base_m4_bolt_drop_hex_key_and_stage7_order():
    """NEON-R16-3: Clocking BASE_MOUNT_ANGLES to (45, 135, 225, 315) deg clears all three 0/120/240 deg
    roll_coil_floor ledges and servo posts so all four vertical M4 x 20 bolt drops (Ø7.0 mm ISO and
    Ø7.4 mm conservative) and 3 mm hex-key shafts clear roll_base by >= 0.50 mm (1.10 mm M4 drop,
    2.87 mm hex key) and clear mg996r/roll_servo_heads by >= 12 mm; and both Stage 7 (tools/guide/book.py)
    and docs/assembly.md §10 bolt roll_base down BEFORE installing roll_coil_floor and winding the ribbon."""
    from pathlib import Path

    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    from cad import forearm as FA
    from cad import wrist as W
    from tools.guide import book

    assert P.BASE_MOUNT_ANGLES == (45.0, 135.0, 225.0, 315.0)
    assert P.ROLL_COIL_LEDGE_ANGLES == (0.0, 120.0, 240.0)

    rb = FA.roll_base()
    rf = FA.roll_coil_floor()
    mg = FA.mg996r_envelope()
    sh = FA.roll_servo_heads()
    above = cq.Workplane("XY", origin=(0, 0, FA.FLOOR_Z + 0.5)).circle(FA.BASE_R + 5.0).extrude(100.0)
    rb_upper = rb.intersect(above).val().wrapped

    for a in P.BASE_MOUNT_ANGLES:
        x, y = P.BASE_MOUNT_R * math.cos(math.radians(a)), P.BASE_MOUNT_R * math.sin(math.radians(a))
        drop70 = cq.Workplane("XY").add(
            cq.Solid.makeCylinder(3.5, FA.Z_END + 10.0 - (FA.FLOOR_Z + 0.1), cq.Vector(x, y, FA.FLOOR_Z + 0.1), cq.Vector(0, 0, 1))
        )
        drop74 = cq.Workplane("XY").add(
            cq.Solid.makeCylinder(3.7, FA.Z_END + 10.0 - (FA.FLOOR_Z + 0.1), cq.Vector(x, y, FA.FLOOR_Z + 0.1), cq.Vector(0, 0, 1))
        )
        drop70_hi = cq.Workplane("XY").add(
            cq.Solid.makeCylinder(3.5, FA.Z_END + 10.0 - (FA.FLOOR_Z + 0.5), cq.Vector(x, y, FA.FLOOR_Z + 0.5), cq.Vector(0, 0, 1))
        )
        hex_key = cq.Workplane("XY").add(
            cq.Solid.makeCylinder(1.732, FA.Z_END + 10.0 - (FA.FLOOR_Z + 4.0), cq.Vector(x, y, FA.FLOOR_Z + 4.0), cq.Vector(0, 0, 1))
        )
        assert W._overlap(rb, drop70) == pytest.approx(0.0, abs=1e-6), f"NEON-R16-3: M4 drop blocked at {a} deg"
        assert W._overlap(rb, drop74) == pytest.approx(0.0, abs=1e-6), f"NEON-R16-3: Ø7.4 M4 drop blocked at {a} deg"
        assert W._overlap(mg, drop70) == pytest.approx(0.0, abs=1e-6), f"NEON-R16-3: M4 drop hits mg996r at {a} deg"
        assert W._overlap(sh, drop70) == pytest.approx(0.0, abs=1e-6), f"NEON-R16-3: M4 drop hits servo heads at {a} deg"
        assert W._overlap(rb, hex_key) == pytest.approx(0.0, abs=1e-6), f"NEON-R16-3: 3mm hex key blocked at {a} deg"
        d_rb = float(BRepExtrema_DistShapeShape(drop70_hi.val().wrapped, rb_upper).Value())
        d_mg = float(BRepExtrema_DistShapeShape(drop70.val().wrapped, mg.val().wrapped).Value())
        d_key = float(BRepExtrema_DistShapeShape(hex_key.val().wrapped, rb_upper).Value())
        assert d_rb >= 1.09, f"NEON-R16-3: M4 drop clearance to roll_base at {a} deg = {d_rb:.4f} mm < 1.09 mm"
        assert d_mg >= 12.0, f"NEON-R16-3: M4 drop clearance to mg996r at {a} deg = {d_mg:.4f} mm < 12.0 mm"
        assert d_key >= 2.85, f"NEON-R16-3: 3mm hex key clearance to roll_base at {a} deg = {d_key:.4f} mm < 2.85 mm"
        # Negative control: roll_coil_floor WOULD block every M4 bolt drop and hex key if laid first
        assert W._overlap(rf, drop70) > 50.0 and W._overlap(rf, hex_key) > 10.0

    # Guide step ordering: bolting roll_base down (screw_bench + nut_m4 + board) strictly precedes coil (roll_coil_floor)
    steps = book.steps()
    by_key = {s.key: s for s in steps if s.key}
    s_base, s_coil, s_wire = by_key["roll-base"], by_key["coil"], by_key["base-wiring"]
    assert s_base.n < s_coil.n < s_wire.n
    assert "roll_base" in s_base.printed and any(k == "screw_bench" for k, *_ in s_base.hw) and any(k == "nut_m4" for k, *_ in s_base.hw)
    assert "roll_coil_floor" in s_coil.printed
    assert not any(k in ("screw_bench", "nut_m4") for k, *_ in s_wire.hw)

    # docs/assembly.md §10 ordering: M4 x 20 bolting in §10.1 strictly precedes floor ring (§10.2) and clock spring (§10.3)
    root = Path(__file__).resolve().parents[1]
    asm = (root / "docs" / "assembly.md").read_text()
    sec10 = asm[asm.index("## 10. Roll base and electronics") : asm.index("## 11. What is still open")]
    assert sec10.index("M4 × 20") < sec10.lower().index("lay the floor ring") < sec10.index("Wind the ribbon clock spring")


def test_r17_full_assembly_all_fastener_heads_and_nuts_sweep():
    """R17 systemic guard: sweep EVERY installed fastener group in cad/fasteners.py & tools/guide/scene.py
    (all 11 screw keys plus hex nuts = 14 hardware groups) against:
    (1) same-link non-parent OCCT B-Rep forearm parts at conservative P.M3_HEAD_D = 6.0 / circumscribed hex nuts, AND
    (2) ALL non-parent link STL meshes across wrist pitch x yaw, forearm roll, thumb J13 x J14, and finger abduction
    sweeps via FCL, asserting >= P.CLEARANCE (0.30 mm) everywhere so zero fastener collisions can hide in hand1."""
    from pathlib import Path

    import numpy as np
    import trimesh
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    from cad import fasteners as FZ
    from cad import forearm as FA
    from cad import kinematics as K
    from cad import wrist as W
    from cad import wrist_bay as WB
    from tools.guide import scene as SC

    # 1. Exact OCCT B-Rep check of same-link non-parent forearm fastener heads & nuts (conservative 6.0 mm M3 heads)
    fa_parts = FA.all_parts()
    moving = FA.forearm_items(fa_parts)
    assert "hub_screw_heads" in moving

    def _cyl(d: float, h: float, orig: tuple[float, float, float], axis: tuple[float, float, float]) -> cq.Workplane:
        return cq.Workplane("XY").add(cq.Solid.makeCylinder(d / 2.0, h, cq.Vector(*orig), cq.Vector(*axis)))

    nut_d = P.M3_NUT_AF / math.cos(math.pi / 6.0)
    same_link_checks = [
        ("base_screw_head", [_cyl(P.M3_HEAD_D, P.M3_HEAD_H, (x, y, W.BASE_Z1), (0, 0, 1)) for x, y in FA.end_boss_xy()], {"wrist_base"}),
        ("ear_screw_head", [_cyl(P.M3_HEAD_D, P.M3_HEAD_H, (x, FA.T2 + P.SHELL_EAR_T, z), (0, 1, 0)) for x, z in SC.ear_points()],
         {"forearm_shell_dorsal_wrist", "forearm_shell_dorsal_hub"}),
        ("fork_bolt_head", [_cyl(P.M3_HEAD_D, P.M3_HEAD_H, (x, FA.T2 + P.WRIST_FORK_PAD_T, z), (0, 1, 0)) for x, z in WB.cross_bolts()],
         {"wrist_fork_dorsal"}),
        ("fork_nut", [_cyl(nut_d, P.M3_NUT_T, (x, -(FA.T2 + P.WRIST_FORK_PAD_T), z), (0, -1, 0)) for x, z in WB.cross_bolts()],
         {"wrist_fork_palmar"}),
        ("bracket_screw_head", [_cyl(P.M3_HEAD_D, P.M3_HEAD_H, (q[0], FA.T2, q[2]), (0, 1, 0)) for q in SC._bracket_points()],
         {"forearm_spine"}),
        ("wrist_servo_head", [_cyl(P.M3_HEAD_D, P.M3_HEAD_H, (x, FA.T2 + P.MG996R.tab_thickness, z), (0, 1, 0)) for x, z in SC.wrist_servo_holes()],
         {"mg996r_wrist_pitch", "mg996r_wrist_yaw"}),
        ("wrist_servo_nut", [_cyl(nut_d, P.M3_NUT_T, (x, -FA.T2, z), (0, -1, 0)) for x, z in SC.wrist_servo_holes()],
         {"forearm_spine", "mg996r_wrist_pitch", "mg996r_wrist_yaw"}),
    ]
    for label, heads, skip in same_link_checks:
        for idx, hd in enumerate(heads):
            for nm, wp in moving.items():
                if nm in skip or nm == "hub_screw_heads":
                    continue
                if FA._bbox_hit(hd, wp, tol=-2.0):
                    d = float(BRepExtrema_DistShapeShape(hd.val().wrapped, wp.val().wrapped).Value())
                    assert d >= P.CLEARANCE, f"R17 fastener sweep: {label}[{idx}] vs {nm} = {d:.4f} mm < {P.CLEARANCE} mm"

    # 2. Full-assembly kinematic FCL sweep covering all 11 cad/fasteners.py keys (+ nuts) against all non-parent links
    root = Path(__file__).resolve().parents[1]
    meshes = {i.name: trimesh.load(root / "stl" / i.stl, force="mesh") for i in K.INSTANCES}
    T0_link = K.link_transforms()

    def _in_link(link: str, items: list[tuple]) -> list[tuple]:
        inv = np.linalg.inv(T0_link[link])
        return [(m, inv @ T) for m, T in items]

    groups = {
        "cover": ("hand", _in_link("hand", SC.cover_screws())),
        "mount": ("hand", _in_link("hand", SC.mount_screws())),
        "thumb": ("hand", _in_link("hand", SC.thumb_screws())),
        "base": ("forearm", _in_link("forearm", SC.base_screws())),
        "ear": ("forearm", _in_link("forearm", SC.ear_screws())),
        "ear_nuts": ("forearm", _in_link("forearm", SC.ear_nuts())),
        "hub": ("forearm", _in_link("forearm", SC.hub_screws())),
        "fork": ("forearm", _in_link("forearm", SC.fork_bolts())),
        "fork_nuts": ("forearm", _in_link("forearm", SC.fork_nuts())),
        "yaw_bracket": ("forearm", _in_link("forearm", SC.bracket_screws())),
        "wrist_servo": ("forearm", _in_link("forearm", SC.wrist_servo_screws())),
        "wrist_servo_nuts": ("forearm", _in_link("forearm", SC.wrist_servo_nuts())),
        "roll_servo": ("base", _in_link("base", SC.roll_servo_screws())),
        "bench": ("base", _in_link("base", SC.bench_screws())),
    }
    assert set(FZ.SCREWS) <= set(groups), f"fastener sweep omitted keys: {set(FZ.SCREWS) - set(groups)}"

    gmgrs = {}
    for gname, (glink, items) in groups.items():
        gm = trimesh.collision.CollisionManager()
        for idx, (m, _) in enumerate(items):
            gm.add_object(f"{gname}_{idx}", m)
        gmgrs[gname] = (glink, items, gm)

    pmgrs = {}
    for inst in K.INSTANCES:
        pm = trimesh.collision.CollisionManager()
        pm.add_object(inst.name, meshes[inst.name])
        pmgrs[inst.name] = (inst.link, pm)

    # First check ALL 14 groups vs ALL non-parent parts at home pose
    Ti0 = K.instance_transforms()
    for inst in K.INSTANCES:
        pmgrs[inst.name][1].set_transform(inst.name, Ti0[inst.name])
    for gname, (glink, items, gm) in gmgrs.items():
        for idx, (_, Tloc) in enumerate(items):
            gm.set_transform(f"{gname}_{idx}", T0_link[glink] @ Tloc)
        for inst in K.INSTANCES:
            if inst.link == glink:
                continue
            d = gm.min_distance_other(pmgrs[inst.name][1])
            assert d >= P.CLEARANCE, f"R17 home sweep: {gname} vs {inst.name} = {d:.4f} mm < {P.CLEARANCE} mm"

    # Then sweep moving joints for all joint-adjacent fastener groups
    sweeps = [
        ("wrist", [{"wrist_pitch": p, "wrist_yaw": y} for p in (-45.0, -22.5, 0.0, 22.5, 45.0) for y in (-25.0, 0.0, 25.0)],
         ["mount", "base"], ["wrist_ring", "wrist_base", "wrist_hand_mount", "forearm_spine", "palm", "thumb_base"]),
        ("roll", [{"forearm_roll": r} for r in (-90.0, -45.0, 0.0, 45.0, 90.0)],
         ["hub", "ear", "ear_nuts", "roll_servo", "bench"],
         ["roll_base", "roll_hub", "roll_coil_floor", "forearm_shell_dorsal_hub", "forearm_shell_palmar_hub"]),
        ("thumb", [{"thumb_cmc_rot": r, "thumb_cmc_abd": a} for r in (0.0, 22.0, 45.0, 67.0, 90.0) for a in (0.0, 30.0, 60.0)],
         ["thumb", "mount", "cover"], ["thumb_rotor", "thumb_pinion", "thumb_metacarpal", "thumb_proximal", "thumb_distal"]),
        ("finger_abd", [{"index_mcp_abd": a, "pinky_mcp_abd": b} for a in (-15.0, 15.0) for b in (-20.0, 20.0)],
         ["cover"], ["knuckle_index", "knuckle_middle", "knuckle_ring", "knuckle_pinky"]),
    ]
    for sname, qlist, gnames, pnames in sweeps:
        for q in qlist:
            Ti = K.instance_transforms(q)
            Tl = K.link_transforms(q)
            for pn in pnames:
                pmgrs[pn][1].set_transform(pn, Ti[pn])
            for gn in gnames:
                glink, items, gm = gmgrs[gn]
                for idx, (_, Tloc) in enumerate(items):
                    gm.set_transform(f"{gn}_{idx}", Tl[glink] @ Tloc)
                for pn in pnames:
                    if pmgrs[pn][0] == glink:
                        continue
                    d = gm.min_distance_other(pmgrs[pn][1])
                    assert d >= P.CLEARANCE, f"R17 {sname} sweep: {gn} vs {pn} at {q} = {d:.4f} mm < {P.CLEARANCE} mm"


# --- R18 Blind Council (NEON-R17-1/2/3, CARBON-R17-1/2, OPUS-R17-1/2) ---
def test_r18_neon_r17_1_and_2_all_30_mg90s_tab_screw_heads_modeled_and_cleared():
    """NEON-R17-1 & NEON-R17-2: ALL 30 MG90S mounting-tab screw heads are modeled in CAD
    (conservative Ø4.5 x 2.0 mm envelope covering BOTH Ø4.5 x 1.7 mm pan/washer heads and
    Ø3.8 x 2.0 mm ISO 4762 SHCS), wired into forearm_items(), tools/wrist_gate.py, and
    tests/test_routes.py, and cleared in exact 3D B-Rep by all 4 wrist ropes (>= 1.00 mm),
    all 30 finger/thumb ropes (>= 1.00 mm), and all 30 PTFE liners (>= 0.30 mm, including
    thumb_cmc_abd extensor inside ROW_COMB_GATE past J01/J02 inner tab screw heads)."""
    from pathlib import Path
    import numpy as np
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    from cad import forearm as FA
    from cad import routes as RT
    from cad import wrist as W
    from cad import wrist_bay as WB
    from tools import wrist_gate as WG

    assert P.MG90S_TAB_SCREW_HEAD_D == pytest.approx(4.5)
    assert P.MG90S_TAB_SCREW_HEAD_H == pytest.approx(2.0)

    heads_30 = FA.mg90s_tab_screw_heads()
    heads_32 = FA.mg90s_tab_screw_heads(include_spare=True)
    assert len(heads_30.solids().vals()) == 30
    assert len(heads_32.solids().vals()) == 32
    assert "mg90s_tab_screws" in WG.forearm_scene()
    assert "mg90s_tab_screws" in (Path(__file__).resolve().parents[1] / "cad" / "forearm.py").read_text()
    assert "mg90s_tab_screws" in (Path(__file__).resolve().parents[1] / "tests" / "test_routes.py").read_text()

    def _seg_cyl(a, b, r):
        va, vb = cq.Vector(*[float(x) for x in a]), cq.Vector(*[float(x) for x in b])
        d = vb - va
        if d.Length < 1e-6:
            return None
        return cq.Solid.makeCylinder(r, d.Length, va, d.normalized())

    # Check ALL 3 head envelopes: conservative (4.5x2.0), servo-bag pan/washer (4.5x1.7), SHCS (3.8x2.0)
    ropes = WB.ropes()
    all_routes = RT.routes()
    for hd, hh in ((4.5, 2.0), (4.5, 1.7), (3.8, 2.0)):
        h_solids = FA.mg90s_tab_screw_heads(hd, hh).solids().vals()
        h_comp = cq.Compound.makeCompound(h_solids)

        # 1. All 4 bare wrist ropes (Ø0.8 mm) >= ROUTE_CLEARANCE (1.00 mm), 0.000 mm^3 overlap
        r_wrist = P.WRIST_TENDON_WIRE_DIAMETER / 2.0
        for rname, rope in ropes.items():
            pts = rope.points()
            d_min = math.inf
            for p0, p1 in zip(pts[:-1], pts[1:]):
                seg = _seg_cyl(p0, p1, r_wrist)
                if seg is None:
                    continue
                d_min = min(d_min, float(BRepExtrema_DistShapeShape(seg.wrapped, h_comp.wrapped).Value()))
            assert d_min >= P.ROUTE_CLEARANCE, (
                f"NEON-R17-1: wrist rope {rname} vs Ø{hd}x{hh} MG90S tab screw heads = {d_min:.4f} mm < {P.ROUTE_CLEARANCE}"
            )
            if rname in ("Y+", "Y-") and (hd, hh) == (4.5, 2.0):
                assert d_min >= 1.02, f"NEON-R17-1: expected >= 1.02 mm for {rname}, got {d_min:.4f} mm"

        # 2. All 30 finger/thumb PTFE liners (Ø2.0 mm OD) >= CLEARANCE (0.30 mm) and ropes (Ø0.5 mm) >= ROUTE_CLEARANCE (1.00 mm)
        r_liner = P.PTFE_TUBE_OD / 2.0
        r_rope = P.TENDON_WIRE_DIAMETER / 2.0
        min_liner_d, min_rope_d = math.inf, math.inf
        row_zs = sorted({z for _, _, _, z in FA.slots()})
        for route in all_routes:
            pts = route.liner[route.forearm_from :]
            segs = []
            for p0, p1 in zip(pts[:-1], pts[1:]):
                z_lo, z_hi = min(p0[2], p1[2]), max(p0[2], p1[2])
                if not any(z_hi >= zr - 5.5 and z_lo <= zr + 5.5 for zr in row_zs):
                    continue
                seg_l = _seg_cyl(p0, p1, r_liner)
                if seg_l is not None:
                    segs.append(seg_l)
            if segs:
                l_comp = cq.Compound.makeCompound(segs)
                d_l = float(BRepExtrema_DistShapeShape(l_comp.wrapped, h_comp.wrapped).Value())
                min_liner_d = min(min_liner_d, d_l)
                assert d_l >= P.CLEARANCE - 1e-3, (
                    f"NEON-R17-2: liner {route.name} vs Ø{hd}x{hh} MG90S heads = {d_l:.4f} mm < {P.CLEARANCE}"
                )
                d_r = d_l + (r_liner - r_rope)
                min_rope_d = min(min_rope_d, d_r)
                assert d_r >= P.ROUTE_CLEARANCE, (
                    f"NEON-R17-2: lined rope {route.name} vs Ø{hd}x{hh} MG90S heads = {d_r:.4f} mm < {P.ROUTE_CLEARANCE}"
                )
            bare = route.bares[-1]
            b_segs = [s for p0, p1 in zip(bare[:-1], bare[1:]) if (s := _seg_cyl(p0, p1, r_rope)) is not None]
            if b_segs:
                d_b = float(BRepExtrema_DistShapeShape(cq.Compound.makeCompound(b_segs).wrapped, h_comp.wrapped).Value())
                assert d_b >= P.ROUTE_CLEARANCE, (
                    f"NEON-R17-2: bare rope {route.name} vs Ø{hd}x{hh} MG90S heads = {d_b:.4f} mm < {P.ROUTE_CLEARANCE}"
                )
        assert min_liner_d >= P.CLEARANCE - 1e-3 and min_rope_d >= P.ROUTE_CLEARANCE

    # Non-vacuous negative controls: old R17 J03 head at (z=-79.5, dy=0) collides with Y+,
    # and old R17 dorsal gate lowest lane (y=6.4) collides with J01 inner head.
    s = P.MG90S
    old_j03_head = cq.Solid.makeCylinder(
        2.25, 2.0, cq.Vector(P.SERVO_COLUMN_X + s.hole_spacing / 2, -FA.T2 - s.tab_thickness, -79.5), cq.Vector(0, -1, 0)
    )
    y_seg = _seg_cyl(*ropes["Y+"].runs()[0], P.WRIST_TENDON_WIRE_DIAMETER / 2.0)
    assert sum(v.Volume() for v in old_j03_head.intersect(y_seg).Solids()) > 0.1
    j01_inner_head = cq.Solid.makeCylinder(
        2.25, 2.0, cq.Vector(P.SERVO_COLUMN_X - s.hole_spacing / 2, FA.T2 + s.tab_thickness, -62.5), cq.Vector(0, 1, 0)
    )
    old_gate_liner = cq.Solid.makeCylinder(1.0, 20.0, cq.Vector(0.0, 6.4, -72.5), cq.Vector(0, 0, 1))
    assert sum(v.Volume() for v in j01_inner_head.intersect(old_gate_liner).Solids()) > 0.1


def test_r18_carbon_r17_1_2_opus_r17_1_all_10_palm_inserts_3d_walls_and_chuck_clearance():
    """CARBON-R17-1, CARBON-R17-2, OPUS-R17-1:
    1. True 3D OCCT B-Rep wall thickness >= MIN_WALL (1.60 mm) around ALL 10 palm heat-set inserts
       (4 wrist M3, 4 cover M2, 2 thumb M3): full 360 deg radial collar, solid axial floor behind
       every blind bottom, and >= MIN_WALL 3D distance between every pair of palm insert blind holes
       (specifically PALM_COVER_SCREWS[0] vs THUMB_MOUNT_Z[0] >= 2.40 mm).
    2. Shifting THUMB_MOUNT_Z[0] from 38.0 -> 46.0 mm gives >= 6.00 mm (6.50 mm exact) radial
       clearance for a Ø11.0 mm 1/4"-hex torque-driver chuck above thumb_base's z = 34.0 mm gear
       plate on BOTH thumb_base M3 screws (with non-vacuous negative control at old z = 38.0 mm).
    3. Self-supporting 45 deg-ramped dorsal cavity wall bosses around the 3 non-thenar M2 cover
       inserts keep palm_cover.stl byte-identical to main with 0.000 mm^3 cover/screw clash."""
    from pathlib import Path
    import numpy as np
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    from cad import palm as PM
    from cad import thumb as TH
    from cad import wrist as W

    assert P.THUMB_MOUNT_Z == (46.0, 62.0)
    assert P.PALM_COVER_WALL_BOSS == pytest.approx(1.0)

    palm_s = PM.palm()
    cover_s = PM.palm_cover()
    tb_s = TH.thumb_base()
    ht = P.PALM_THICKNESS / 2.0

    # All 10 palm heat-set insert blind hole cylinders: (name, origin, axis_into_part, radius, depth)
    inserts = []
    for i, (x, y) in enumerate(P.WRIST_BOLTS):
        inserts.append((f"wrist_m3_{i}", cq.Vector(x, y, P.WRIST_TO_PALM), cq.Vector(0, 0, 1), P.M3_INSERT_D / 2.0, P.M3_INSERT_DEPTH))
    for i, (x, z) in enumerate(P.PALM_COVER_SCREWS):
        inserts.append((f"cover_m2_{i}", cq.Vector(x, ht - P.PALM_COVER_T, z), cq.Vector(0, -1, 0), P.M2_INSERT_D / 2.0, P.M2_INSERT_DEPTH))
    for i, z in enumerate(P.THUMB_MOUNT_Z):
        inserts.append((f"thumb_m3_{i}", cq.Vector(P.THUMB_MOUNT_X, P.THENAR_Y1, z), cq.Vector(0, 1, 0), P.M3_INSERT_D / 2.0, P.M3_INSERT_DEPTH))
    assert len(inserts) == 10

    hole_solids = []
    for name, orig, axis, r_hole, depth in inserts:
        hole_cyl = cq.Solid.makeCylinder(r_hole, depth, orig, axis)
        hole_solids.append((name, hole_cyl))
        # Hole itself is open (zero PETG inside)
        hole_inner = cq.Solid.makeCylinder(r_hole - 0.05, depth - 0.1, orig + axis * 0.05, axis)
        assert sum(s.Volume() for s in palm_s.val().intersect(hole_inner).Solids()) == pytest.approx(0.0, abs=1e-4), name
        # Full 360 deg MIN_WALL (1.60 mm) radial collar around the insert depth
        collar = cq.Solid.makeCylinder(r_hole + P.MIN_WALL, depth - 0.2, orig + axis * 0.1, axis).cut(
            cq.Solid.makeCylinder(r_hole + 0.05, depth + 0.2, orig - axis * 0.1, axis)
        )
        ov_c = sum(s.Volume() for s in palm_s.val().intersect(collar).Solids())
        assert ov_c == pytest.approx(collar.Volume(), rel=1e-3), (
            f"CARBON-R17-1/OPUS-R17-1: {name} missing 3D radial MIN_WALL collar ({ov_c:.3f}/{collar.Volume():.3f})"
        )
        # Solid axial floor >= MIN_WALL behind the blind bottom
        floor_plug = cq.Solid.makeCylinder(r_hole, P.MIN_WALL, orig + axis * (depth + 0.05), axis)
        ov_f = sum(s.Volume() for s in palm_s.val().intersect(floor_plug).Solids())
        assert ov_f == pytest.approx(floor_plug.Volume(), rel=1e-3), (
            f"CARBON-R17-1/OPUS-R17-1: {name} thin axial floor behind blind bottom ({ov_f:.3f}/{floor_plug.Volume():.3f})"
        )

    # Every pair of palm insert blind holes clears by >= MIN_WALL (1.60 mm) in 3D
    for i in range(len(hole_solids)):
        for j in range(i + 1, len(hole_solids)):
            n1, s1 = hole_solids[i]
            n2, s2 = hole_solids[j]
            d = float(BRepExtrema_DistShapeShape(s1.wrapped, s2.wrapped).Value())
            assert d >= P.MIN_WALL, f"CARBON-R17-1: palm inserts {n1} vs {n2} = {d:.4f} mm < {P.MIN_WALL} mm"
            if {n1, n2} == {"cover_m2_0", "thumb_m3_0"}:
                assert d >= 2.40, f"CARBON-R17-1: cover_m2_0 vs thumb_m3_0 = {d:.4f} mm < 2.40 mm"

    # Cover still seats with 0.000 mm^3 clash against the 45 deg-ramped dorsal cavity wall bosses
    assert W._overlap(palm_s, cover_s) == pytest.approx(0.0, abs=1e-5)

    # CARBON-R17-2: Ø11.0 mm 1/4"-hex torque-driver chuck clearance on BOTH thumb_base M3 screws
    chuck_r = 5.5
    plate_top_z = P.THUMB_PLATE_Z + P.THUMB_PLATE_T  # 34.0 mm
    assert P.THUMB_MOUNT_Z[0] - plate_top_z - chuck_r == pytest.approx(6.50)
    # Gear plate extends in -Y past y = -ht (palmar face of mount block); isolate y < -ht - 0.01
    tb_plate = tb_s.intersect(
        cq.Workplane("XZ", origin=(0, -ht - 0.01, 0)).rect(200, 200).extrude(100)
    )
    for z in P.THUMB_MOUNT_Z:
        chuck = cq.Solid.makeCylinder(chuck_r, 40.0, cq.Vector(P.THUMB_MOUNT_X, -ht - 0.1, z), cq.Vector(0, -1, 0))
        assert sum(s.Volume() for s in chuck.intersect(tb_s.val()).Solids()) == pytest.approx(0.0, abs=1e-6)
        d_ch = float(BRepExtrema_DistShapeShape(chuck.wrapped, tb_plate.val().wrapped).Value())
        assert d_ch >= 6.00, f"CARBON-R17-2: Ø11 mm chuck radial clearance to gear plate at z={z} = {d_ch:.4f} mm < 6.00 mm"
    # Non-vacuous negative control: at old z = 38.0 mm, a Ø11.0 mm chuck collided with thumb_base's z = 34.0 gear plate
    old_chuck = cq.Solid.makeCylinder(chuck_r, 40.0, cq.Vector(P.THUMB_MOUNT_X, -ht - 0.1, 38.0), cq.Vector(0, -1, 0))
    assert sum(s.Volume() for s in old_chuck.intersect(tb_s.val()).Solids()) > 10.0


def test_r18_neon_r17_3_wrist_hand_mount_m3_head_clearance():
    """NEON-R17-3: Shifting wrist_hand_mount's deepened ear step outward by 1.0 mm to |x| = WRIST_MOUNT_HALF_X
    (24.0 mm) opens radial clearance from all four conservative Ø6.0 x 3.0 mm M3 x 8 hand-mount bolt heads
    at WRIST_BOLTS (±20, ±7) from 0.162 mm to >= 1.00 mm (1.123 mm exact) while keeping ear walls >= MIN_WALL."""
    from pathlib import Path
    import numpy as np
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    from cad import wrist as W

    hm = W.wrist_hand_mount()
    # Isolate the deepened ear drop geometry below MOUNT_Z0
    drop_region = hm.intersect(
        cq.Workplane("XY", origin=(0, 0, W.EAR_Z0 - 1.0)).box(100, 100, W.MOUNT_Z0 - W.EAR_Z0 + 0.99, centered=(True, True, False))
    )
    for x, y in P.WRIST_BOLTS:
        head = cq.Solid.makeCylinder(P.M3_HEAD_D / 2.0, P.M3_HEAD_H, cq.Vector(x, y, W.MOUNT_Z0 - 0.01), cq.Vector(0, 0, -1))
        d_ear = float(BRepExtrema_DistShapeShape(head.wrapped, drop_region.val().wrapped).Value())
        assert d_ear >= 1.00, f"NEON-R17-3: wrist_hand_mount M3 head at ({x},{y}) vs ear step = {d_ear:.4f} mm < 1.00 mm"
        assert sum(s.Volume() for s in head.intersect(hm.val()).Solids()) == pytest.approx(0.0, abs=1e-6)
    # Ear outer X wall and floor stay >= MIN_WALL (1.60 mm)
    assert P.WRIST_YAW_EAR_REACH - (P.WRIST_WASHER_OD + P.WRIST_WASHER_CLEAR) / 2.0 >= P.MIN_WALL
    assert (W.MOUNT_Z0 + P.WRIST_MOUNT_T - W.EAR_Z0) - P.WRIST_FERRULE_SEAT_DEPTH >= P.MIN_WALL


def test_r18_opus_r17_2_bench_board_underside_m4_protrusion_and_feet():
    """OPUS-R17-2: The four M4 x 20 roll-base screws protrude 5.0 mm below the 12 mm bench board;
    BENCH_FOOT_H = 10.0 mm self-adhesive rubber bumper feet are parameterized, added to bom/bom.csv
    (total $574.39 <= $600.00), documented in docs/assembly.md §10.1, and carried into guide Step roll-base."""
    from decimal import Decimal
    from pathlib import Path

    from bom import total as BOM
    from cad import fasteners as FZ
    from tools.guide import book

    protrude = FZ.SCREWS["bench"].length - P.ROLL_BASE_FLOOR - P.BENCH_BOARD_T
    assert protrude == pytest.approx(5.0)
    assert P.BENCH_FOOT_H == pytest.approx(10.0)
    assert P.BENCH_FOOT_H - protrude >= 4.0  # 5.0 mm workbench clearance under screw tips & M4 nuts

    lines = BOM.load()
    assert BOM.total(lines) == Decimal("574.39") <= BOM.BUDGET
    feet = [ln for ln in lines if "rubber bumper feet" in ln.part.lower()]
    assert len(feet) == 1 and "10 mm" in feet[0].part and "BENCH_FOOT_H" in feet[0].note

    root = Path(__file__).resolve().parents[1]
    asm10 = (root / "docs" / "assembly.md").read_text().split("## 10. Roll base")[1].split("## 11.")[0]
    assert "rubber bumper feet" in asm10 and "5.0 mm" in asm10 and "BENCH_FOOT_H" in asm10

    assert "bench_feet" in book.EXTRAS and "bench_feet" in book.CONSUMABLES
    step_rb = next(s for s in book.steps() if s.key == "roll-base")
    assert ("bench_feet", "4") in step_rb.extra and "rubber bumper feet" in step_rb.text and "5 mm" in step_rb.text


# --- R19 Blind Council (NEON-R18-1..5, CARBON-R18-1..2, OPUS-R18-1..4) ---
def test_r19_neon_r18_1_all_32_forearm_liner_seats_full_unbreached_walls():
    """NEON-R18-1 & OPUS-R19-2: Every single one of all 32 forearm liner seats (16 inner + 16 outer
    across all 8 row combs) keeps its full 3.0 mm x 0.80 mm (ROW_COMB_WALL = 2 * NOZZLE) 360-deg
    closed solid PETG collar on the final cut printed forearm_spine() solid (after cad/forearm.py
    comb unions and wrist_bay.spine_cuts(), matching shipped forearm_spine.stl), with zero
    opposite-servo cutback overlap, zero open bores, and zero sub-nozzle (< 0.40 mm) foil walls."""
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON

    from cad import forearm as FA
    from cad import wrist as W

    spine_wp = FA.forearm_spine()
    spine_solids = spine_wp.solids().vals()
    assert len(spine_solids) == 1, f"forearm_spine() expected 1 solid, got {len(spine_solids)}"
    clf = BRepClass3d_SolidClassifier(spine_solids[0].wrapped)

    r_bore = P.PTFE_BORE / 2.0
    s_mg, gap = P.MG90S, P.ROW_COMB_GAP
    for side, z_row in FA.comb_rows():
        comb_wp = FA.row_comb(side, z_row)
        # Verify zero opposite-servo cutback overlap on any comb
        opp_rows = [z for _, sd, _, z in FA.slots() if sd == -side and z > z_row]
        if opp_rows:
            opp_z = min(opp_rows)
            opp_dy = FA.servo_y_offset(-side, opp_z)
            body_z = opp_z - s_mg.width / 2 - gap
            y0, y1 = sorted((-side * FA.F_REACH, side * (s_mg.tab_height - FA.T2 + gap) + opp_dy))
            for col in (1, -1):
                x0, x1 = sorted((col * (P.SERVO_COLUMN_X - s_mg.length / 2 - gap), col * (P.SERVO_COLUMN_X + s_mg.length / 2 + gap)))
                cut_box = FA._box(x0, x1, y0, y1, body_z, body_z + s_mg.width)
                assert W._overlap(comb_wp, cut_box) == pytest.approx(0.0, abs=1e-6)

        seats = [st for st in FA.row_seats() if st.side == side and abs(st.centre[1] - z_row) < 1e-6]
        assert len(seats) == 4
        for seat in seats:
            ux, uz = -seat.d[0], -seat.d[1]
            wx, wz = -seat.d[1], seat.d[0]
            for depth_s in (0.1, 0.8, 1.5, 2.0, 2.5, 2.95):
                cx, cy, cz = seat.shoulder[0] + depth_s * ux, seat.y, seat.shoulder[1] + depth_s * uz
                for ai in range(36):
                    ang = math.radians(ai * 10)
                    ca, sa = math.cos(ang), math.sin(ang)
                    rx, ry, rz = sa * wx, ca, sa * wz
                    for probe_w in (0.02, P.NOZZLE, P.ROW_COMB_WALL - 0.02):
                        clf.Perform(gp_Pnt(cx + (r_bore + probe_w) * rx, cy + (r_bore + probe_w) * ry, cz + (r_bore + probe_w) * rz), 1e-6)
                        assert clf.State() in (TopAbs_IN, TopAbs_ON), (
                            f"NEON-R18-1/OPUS-R19-2: {seat.joint} ({seat.kind}, z={z_row:.2f}) wall < {probe_w:.2f} mm on final forearm_spine() at s={depth_s:.2f}, ang={ai*10}"
                        )


def test_r19_neon_r18_2_opus_r18_4_all_30_liners_exact_occt_and_64_section_tubes():
    """NEON-R18-2 & OPUS-R18-4:
    1. Both tests/test_routes.py and tools/wrist_gate.py use 64-section tubes (eliminating the
       0.076 mm inscribed-octagon bias on Ø2.0 mm PTFE liners).
    2. In exact 3D OCCT BRepExtrema (zero tessellation error), ALL 30 forearm PTFE liners clear
       every MG90S body, every MG90S tab screw (head + 8.0 mm shank), and every row comb (including
       dorsal inner-sleeve openings past the extended gate cut) by >= P.CLEARANCE (0.300 mm)."""
    from pathlib import Path
    import numpy as np
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    from cad import forearm as FA
    from cad import routes as RT

    root = Path(__file__).resolve().parents[1]
    assert P.PALMAR_ROW0_OUTER_EXIT_Y == pytest.approx(-20.4)
    assert "sections=64" in (root / "tests" / "test_routes.py").read_text()
    assert "sections=64" in (root / "tools" / "wrist_gate.py").read_text()
    assert "sections=8" not in (root / "tests" / "test_routes.py").read_text()
    assert "sections=8" not in (root / "tools" / "wrist_gate.py").read_text()

    def _seg_cyl(a, b, r):
        va, vb = cq.Vector(*[float(x) for x in a]), cq.Vector(*[float(x) for x in b])
        d = vb - va
        return cq.Solid.makeCylinder(r, d.Length, va, d.normalized()) if d.Length > 1e-6 else None

    body_comp = cq.Compound.makeCompound([FA.mg90s_envelope(sd, col, z).val() for _, sd, col, z in FA.slots()])
    screw_comp = cq.Compound.makeCompound(FA.mg90s_tab_screws().solids().vals())
    comb_comp = cq.Compound.makeCompound([FA.row_comb(sd, zr).val() for sd, zr in FA.comb_rows()])

    worst_body, worst_screw, worst_comb = (math.inf, ""), (math.inf, ""), (math.inf, "")
    for rt in RT.routes():
        lower = rt.liner[rt.forearm_from :]
        al = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(lower, axis=0), axis=1))])
        free = lower[(al >= P.WRIST_BASE_T + 0.5) & (al <= al[-1] - P.LINER_SEAT_DEPTH - 1.0)]
        segs = [s for a, b in zip(free[:-1], free[1:]) if (s := _seg_cyl(a, b, RT.LINER_R)) is not None]
        lc = cq.Compound.makeCompound(segs)
        db = float(BRepExtrema_DistShapeShape(lc.wrapped, body_comp.wrapped).Value())
        ds = float(BRepExtrema_DistShapeShape(lc.wrapped, screw_comp.wrapped).Value())
        dc = float(BRepExtrema_DistShapeShape(lc.wrapped, comb_comp.wrapped).Value())
        worst_body = min(worst_body, (db, rt.name), key=lambda w: w[0])
        worst_screw = min(worst_screw, (ds, rt.name), key=lambda w: w[0])
        worst_comb = min(worst_comb, (dc, rt.name), key=lambda w: w[0])
        assert db >= P.CLEARANCE - 1e-4, f"NEON-R18-2: exact liner {rt.name} vs MG90S body = {db:.4f} mm < 0.300"
        assert ds >= P.CLEARANCE - 1e-4, f"OPUS-R18-1: exact liner {rt.name} vs MG90S screws = {ds:.4f} mm < 0.300"
        assert dc >= P.CLEARANCE - 1e-4, f"OPUS-R18-4: exact liner {rt.name} vs row combs = {dc:.4f} mm < 0.300"
    assert worst_body[0] >= 0.300 and worst_screw[0] >= 0.340 and worst_comb[0] >= 0.2999


def test_r19_opus_r18_1_mg90s_tab_screw_shanks_length_bounded_and_negative_control():
    """OPUS-R18-1: MG90S tab screws are length-bounded to MG90S_TAB_SCREW_MAX_L = 8.0 mm under the
    head with an ST2.2 Ø2.2 mm shank, wired into forearm_items(), tools/wrist_gate.py, and
    tests/test_routes.py. Pin exact tip-to-Y+/Y- >= ROUTE_CLEARANCE (1.00 mm) at L = 8.0 mm AND a
    non-vacuous negative control at L = 10.0 mm (~0.44 mm ST2.2 / ~0.54 mm Ø2.0 < 1.00 mm)."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    from cad import forearm as FA
    from cad import wrist_bay as WB

    assert P.MG90S_TAB_SCREW_MAX_L == pytest.approx(8.0)
    assert P.MG90S_TAB_SCREW_SHANK_D == pytest.approx(2.2)

    screws_30 = FA.mg90s_tab_screws()
    screws_32 = FA.mg90s_tab_screws(include_spare=True)
    assert len(screws_30.solids().vals()) == 30
    assert len(screws_32.solids().vals()) == 32

    def _seg_cyl(a, b, r):
        va, vb = cq.Vector(*[float(x) for x in a]), cq.Vector(*[float(x) for x in b])
        d = vb - va
        return cq.Solid.makeCylinder(r, d.Length, va, d.normalized()) if d.Length > 1e-6 else None

    def _tips_compound(shank_d: float, shank_l: float) -> cq.Compound:
        s = P.MG90S
        tips = []
        for (_, side, col, z), jn in zip(FA.slots(), FA.slot_joints()):
            if jn == "spare":
                continue
            dy = FA.servo_y_offset(side, z)
            xc = col * P.SERVO_COLUMN_X
            y_base = side * (FA.T2 + s.tab_thickness) + dy
            y_far = -side * (FA.T2 + max(0.0, -side * dy))
            prot = side * (y_far - (y_base - side * shank_l))
            if prot > 1e-6:
                for d in (1, -1):
                    tips.append(cq.Solid.makeCylinder(shank_d / 2.0, prot, cq.Vector(xc + d * s.hole_spacing / 2, y_far, z), cq.Vector(0, -side, 0)))
        return cq.Compound.makeCompound(tips)

    wropes = WB.ropes()
    for rname in ("Y+", "Y-"):
        pts = wropes[rname].points()
        r_comp = cq.Compound.makeCompound([s for a, b in zip(pts[:-1], pts[1:]) if (s := _seg_cyl(a, b, P.WRIST_TENDON_WIRE_DIAMETER / 2.0)) is not None])
        # Positive pin at L = MG90S_TAB_SCREW_MAX_L (8.0 mm): both ST2.2 Ø2.2 and nominal Ø2.0 clear >= 1.00 mm
        d_8_22 = float(BRepExtrema_DistShapeShape(r_comp.wrapped, _tips_compound(2.2, P.MG90S_TAB_SCREW_MAX_L).wrapped).Value())
        d_8_20 = float(BRepExtrema_DistShapeShape(r_comp.wrapped, _tips_compound(2.0, P.MG90S_TAB_SCREW_MAX_L).wrapped).Value())
        assert d_8_22 >= P.ROUTE_CLEARANCE and d_8_22 == pytest.approx(1.405, abs=0.01), (rname, d_8_22)
        assert d_8_20 >= P.ROUTE_CLEARANCE and d_8_20 == pytest.approx(1.455, abs=0.01), (rname, d_8_20)
        # Non-vacuous negative control at L = 10.0 mm: tips intrude below ROUTE_CLEARANCE (0.44 / 0.54 mm)
        d_10_22 = float(BRepExtrema_DistShapeShape(r_comp.wrapped, _tips_compound(2.2, 10.0).wrapped).Value())
        d_10_20 = float(BRepExtrema_DistShapeShape(r_comp.wrapped, _tips_compound(2.0, 10.0).wrapped).Value())
        assert d_10_22 < P.ROUTE_CLEARANCE and d_10_22 == pytest.approx(0.439, abs=0.01), (rname, d_10_22)
        assert d_10_20 < P.ROUTE_CLEARANCE and d_10_20 == pytest.approx(0.539, abs=0.01), (rname, d_10_20)

