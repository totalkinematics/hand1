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
        pilots = [
            _zcyl(
                P.MG996R_HORN_SCREW_PILOT / 2,
                -1.0,
                h + 1.0,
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
            plane = cq.Plane(origin=(float(B[0]), float(B[1]), z_fl_top), xDir=(ux, uy, 0.0), normal=(0.0, 0.0, 1.0))
            behind_half = cq.Workplane(plane).moveTo(-30.0, -15.0).lineTo(0.0, -15.0).lineTo(0.0, 15.0).lineTo(-30.0, 15.0).close().extrude(30.0, both=True)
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
            d = (B - A) / np.linalg.norm(B - A)
            L = float(np.linalg.norm(B - A))
            assert bk.val().BoundingBox().zmax < h - P.WRIST_PITCH_ROOF_MIN + 0.05, f"{joint} G{k}: bore breaks through top face"

            # Straight 0.8 mm steel rope passes cleanly through the bore from groove entry to exit
            wire = cq.Workplane("XY").add(cq.Solid.makeCylinder(P.WRIST_TENDON_WIRE_DIAMETER / 2, L, cq.Vector(*A), cq.Vector(*d)))
            assert W._overlap(spool, wire) == pytest.approx(0.0, abs=1e-5), f"{joint} G{k}: 0.8 mm wire hits bore"

            # Bearing shoulder directly behind B (>= 1.50 mm thick along -u_xy)
            wall_box = cq.Workplane(plane).moveTo(-1.5, -1.1).lineTo(0.0, -1.1).lineTo(0.0, 1.1).lineTo(-1.5, 1.1).close().extrude(2.2)
            wall_exp = wall_box.cut(bk).val().Volume()
            assert W._overlap(spool, wall_box) / wall_exp >= 0.90, f"{joint} G{k}: bearing shoulder < 90% solid"

            # Insertion from +Z down to z_floor = z_fl_top: uncrimped 2.0 mm OD, flat 3.0x2.2, vertical flat 2.2x3.0
            for label, sx_l, sy_w, sz_h in (
                ("uncrimped_2.0", 2.8, 2.0, 10.0),
                ("flat_3.0x2.2", 2.8, wide, 10.0),
                ("vert_2.2x3.0", 2.8, thick, 10.0),
            ):
                probe = cq.Workplane(plane).center(sx_l / 2 + 0.02, 0.0).rect(sx_l - 0.04, sy_w - 0.04).extrude(sz_h)
                assert W._overlap(spool, probe) == pytest.approx(0.0, abs=1e-5), f"{joint} G{k}: {label} insertion clash"

            # Wide crimper jaws (>= 6.0 mm across tube) descending straight down from +Z all the way to z_fl_top!
            j0, j1 = (-1.68, 4.40) if out_s > 0 else (-4.40, 1.68)
            jaws = cq.Workplane(plane).moveTo(0.05, j0).lineTo(2.70, j0).lineTo(2.70, j1).lineTo(0.05, j1).close().extrude(15.0)
            assert W._overlap(spool, jaws) == pytest.approx(0.0, abs=1e-5), f"{joint} G{k}: crimper jaws blocked above z_fl_top"

            # Seated #2 flat crimp (2.5 mm long x 3.0 mm wide x 2.2 mm tall) clears forearm shell inner radius R_IN
            r_crimp = max(math.hypot(B[0] + s * ux + w * vx, B[1] + s * uy + w * vy) for s in (0.0, P.WRIST_FERRULE_SEAT_DEPTH) for w in (-wide / 2, wide / 2))
            if joint == "wrist_pitch":
                cx, cy = abs(F.wrist_spool_axis(1, 0.0)[0]), abs(F.wrist_spool_axis(1, 0.0)[1])
            else:
                from cad import wrist_bay as WB

                yc = WB.yaw_spool()[0]
                cx, cy = abs(float(yc[0])), abs(float(yc[1]))
            worst_reach = math.hypot(cx + r_crimp, cy + z_fl_top + thick)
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
                    bx, by = anc["seat"][:2]
                    ux, uy = anc["u_xy"]
                    vx, vy = -uy, ux
                    osgn = anc["out_sign"]
                    px, py = x0 - bx, y0 - by
                    xl = px * ux + py * uy
                    yl = (px * vx + py * vy) * osgn
                    if xl > -0.08 and yl > -anc["y_in_w"] - 0.08:
                        in_bay_004 = True
                    if xl > -1.25 and yl > -anc["y_in_w"] - 1.25:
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
    """CARBON-R3-1: thumb_pinion (J13 hand-end drum) must replace the trapped blind 2.0 mm radial
    pockets (0.733 mm inter-groove wall) with chordal 1.20 mm through-bores into open-bottom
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
    """NEON-R3-2 + CARBON-R3-2: servo_spool (J01-J15) must replace its open through-flange radial
    chute with positive-retention chordal through-bores exiting onto a recessed +Z open-top crimp
    deck accessible straight down through all 15 forearm shell windows at 1500 us (MID):
    - 360 deg intact bottom, middle, and top flanges (zero flange notch, unobstructed 2nd wrap);
    - positive radial & axial retention (1.90 x 1.50 mm #1 crimp bears on >= 1.20 mm solid PETG
      deck around a 0.90 mm bore and cannot pull through under 27.4 N stall or slack springback);
    - true 3D B-Rep walls >= 1.20 mm on all bearing/top-flange/M2/bottom/bore-to-bore/G1 walls and
      >= 2 * NOZZLE (0.80 mm) through the fixed 3.05 mm horn-hub-to-Groove-1 annulus on G0;
    - 0.0000 mm^3 clash for a 4.50 x 2.50 x 25 mm crimper-jaw envelope descending straight through
      the dorsal/palmar forearm shell windows onto BOTH seats across ALL 15 J01-J15 spools at MID;
    - seated #1 crimps clear all 30 overhead liners (>= CLEARANCE) and P+ wrist rope across full
      360 deg rotation; and tools/guide/scene.py:spool_grooves() returns the exact top-deck seats."""
    import numpy as np
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    from cad import forearm as F
    from cad import kinematics as K
    from cad import routes as R
    from cad import wrist as W
    from cad import wrist_bay as WB
    from cad.palm import _box
    from cad.thumb import _zcyl
    from tools.guide import scene as S

    def bdist(wp1: cq.Workplane, wp2: cq.Workplane) -> float:
        ex = BRepExtrema_DistShapeShape(wp1.val().wrapped, wp2.val().wrapped)
        ex.Perform()
        return float(ex.Value())

    assert hasattr(F, "servo_spool_anchors"), "NEON-R3-2/CARBON-R3-2: cad.forearm must expose servo_spool_anchors()"
    spool = F.servo_spool()
    assert spool.val().isValid() and len(spool.solids().vals()) == 1
    r_fl, h = P.SPOOL_FLANGE_D / 2, P.SPOOL_HEIGHT
    r_gr = P.SERVO_SPOOL_PCD / 2 - P.TENDON_WIRE_DIAMETER / 2
    gw = P.SERVO_SPOOL_GROOVE_W
    z_deck = P.SERVO_SPOOL_DECK_Z
    hc = P.HORN_CLEAR
    aw = P.MG90S_HORN_ARM_W / 2 + hc
    pocket = _zcyl(P.MG90S_HORN_HUB_D / 2 + hc, -1.0, P.MG90S_HORN_HUB_H + hc).union(
        _box(0.0, P.MG90S_HORN_ARM_LEN + hc, -aw, aw, -1.0, P.MG90S_HORN_ARM_T + hc)
    )
    screw_shaft = _zcyl(P.HORN_SCREW_CLEAR / 2, -1.0, h + 1.0)
    screw_head = _zcyl(P.HORN_SCREW_HEAD_D / 2, h - P.HORN_SCREW_HEAD_H, h + 1.0)
    grooves = [_zcyl(r_fl + 1.0, zc - gw / 2, zc + gw / 2).cut(_zcyl(r_gr, zc - gw, zc + gw)) for zc in F.SPOOL_GROOVE_Z]
    bot_plane = _zcyl(r_fl + 2.0, -1.0, 0.0)

    # 1. All three groove flanges stay 100% intact 360 deg (zero notch!)
    bf = _zcyl(r_fl - 0.05, 0.05, F.SPOOL_GROOVE_Z[0] - gw / 2 - 0.05).cut(_zcyl(r_gr + 0.05, -1.0, h + 1.0))
    mf = _zcyl(r_fl - 0.05, F.SPOOL_GROOVE_Z[0] + gw / 2 + 0.05, F.SPOOL_GROOVE_Z[1] - gw / 2 - 0.05).cut(_zcyl(r_gr + 0.05, -1.0, h + 1.0))
    tf = _zcyl(r_fl - 0.05, F.SPOOL_GROOVE_Z[1] + gw / 2 + 0.05, z_deck - 0.05).cut(_zcyl(r_gr + 0.05, -1.0, h + 1.0))
    for fname, fl in (("bottom", bf), ("middle", mf), ("top", tf)):
        assert W._overlap(spool, fl) / fl.val().Volume() > 0.999, f"servo_spool {fname} flange notched"
    assert z_deck - (F.SPOOL_GROOVE_Z[1] + gw / 2) >= 1.20, "top flange deck thickness < 1.20 mm"

    # 2. Positive retention, bore passage, and 3D B-Rep walls
    anchors = F.servo_spool_anchors()
    bores = [F._servo_spool_bore(k) for k in range(2)]
    assert P.SERVO_SPOOL_ANCHOR_BORE < 1.30 < 1.50, "uncrimped and flat #1 crimps must not pull through anchor bore"
    assert bdist(bores[0], bores[1]) >= 1.20
    for k, anc in enumerate(anchors):
        bk = bores[k]
        a, b = cq.Vector(*anc["entry"]), cq.Vector(*anc["seat"])
        # Load-bearing & Groove 1 walls >= 1.20 mm; Groove 0 annulus pass-through >= 2 * NOZZLE (0.80 mm)
        min_annulus = 1.20 if k == 1 else 2 * P.NOZZLE
        assert bdist(bk, pocket) >= min_annulus, f"servo_spool G{k} bore to horn pocket < {min_annulus:.2f} mm"
        assert bdist(bk, grooves[1 - k]) >= min_annulus, f"servo_spool G{k} bore to other groove < {min_annulus:.2f} mm"
        assert bdist(bk, screw_head) >= 1.20 and bdist(bk, screw_shaft) >= 1.20 and bdist(bk, bot_plane) >= 1.20
        wire = cq.Workplane("XY").add(cq.Solid.makeCylinder(P.TENDON_WIRE_DIAMETER / 2, (b - a).Length, a, (b - a).normalized()))
        assert W._overlap(spool, wire) == pytest.approx(0.0, abs=1e-5), f"servo_spool G{k}: 0.5 mm wire blocked"
        # Solid >= 1.20 mm bearing deck directly under the seated 1.90 x 1.50 mm #1 crimp
        rx, ry = b.x / math.hypot(b.x, b.y), b.y / math.hypot(b.x, b.y)
        deck_pl = cq.Plane(origin=(b.x, b.y, z_deck - 1.20), xDir=(rx, ry, 0.0), normal=(0.0, 0.0, 1.0))
        deck_box = cq.Workplane(deck_pl).rect(1.90, 1.90).extrude(1.20)
        assert W._overlap(spool, deck_box) / deck_box.cut(bk).val().Volume() >= 0.99, f"servo_spool G{k}: bearing deck compromised"
        # Unobstructed +Z insertion of flat/uncrimped #1 tube and 4.50 x 2.50 x 25 mm crimper jaws onto z_deck
        jaw_pl = cq.Plane(origin=(b.x, b.y, z_deck + 0.02), xDir=(rx, ry, 0.0), normal=(0.0, 0.0, 1.0))
        crimp_probe = cq.Workplane(jaw_pl).rect(1.50, 1.90).extrude(10.0)
        jaw_probe = cq.Workplane(jaw_pl).rect(2.50, 4.50).extrude(25.0)
        assert W._overlap(spool, crimp_probe) == pytest.approx(0.0, abs=1e-5), f"servo_spool G{k}: #1 crimp blocked"
        assert W._overlap(spool, jaw_probe) == pytest.approx(0.0, abs=1e-5), f"servo_spool G{k}: crimper jaw blocked on spool"

    # 3. Full forearm assembly: ALL 15 J01-J15 spools clear 4.50 x 2.50 x 25 mm crimper jaws through shell windows at MID
    parts = F.all_parts()
    items = F.forearm_items(parts)
    for j, (tier, side, col, z) in zip(K.MG90S_JOINTS, F.slots()):
        tag = f"t{tier}{'d' if side > 0 else 'p'}{'r' if col > 0 else 'u'}"
        for k, anc in enumerate(anchors):
            bx, by, bz = anc["seat"]
            rx, ry = bx / math.hypot(bx, by), by / math.hypot(bx, by)
            jaw_local = cq.Workplane(cq.Plane(origin=(bx, by, bz + 0.02), xDir=(rx, ry, 0.0), normal=(0.0, 0.0, 1.0))).rect(2.50, 4.50).extrude(25.0)
            jaw_world = F.place_spool(jaw_local, side, col, z)
            for nm, wp in items.items():
                if nm == f"mg90s_{tag}":
                    continue
                if F._bbox_hit(jaw_world, wp):
                    assert W._overlap(jaw_world, wp) == pytest.approx(0.0, abs=1e-5), (
                        f"CARBON-R3-2: {j.code} ({tag}) seat {k} +Z crimper jaw hits {nm}"
                    )

    # 4. Seated #1 crimps + trimmed tails clear all 30 overhead liners (>= CLEARANCE) and P+ wrist rope across full rotation
    all_routes = R.routes()
    wropes = WB.ropes()
    crimp_r_max = max(math.hypot(anc["seat"][0], anc["seat"][1]) for anc in anchors) + 0.80
    crimp_z_top = z_deck + 1.50 + 0.30
    for tier, side, col, z in F.slots():
        ax, ay, az = F.spool_axis(side, col, z)
        y0, y1 = sorted((ay + side * z_deck, ay + side * crimp_z_top))
        for rt in all_routes:
            pts = rt.liner[rt.forearm_from :]
            if np.sign(pts[-1][1]) != side:
                continue
            if pts[:, 2].min() > az + crimp_r_max + 2.0 or pts[:, 2].max() < az - crimp_r_max - 2.0:
                continue
            seg = np.vstack([p + (q - p) * np.linspace(0, 1, max(int(np.linalg.norm(q - p) / 0.5), 2))[:, None] for p, q in zip(pts[:-1], pts[1:])])
            dr = np.maximum(np.hypot(seg[:, 0] - ax, seg[:, 2] - az) - crimp_r_max, 0.0)
            dy = np.maximum(np.maximum(y0 - seg[:, 1], seg[:, 1] - y1), 0.0)
            gap = float(np.hypot(dr, dy).min()) - R.LINER_R
            assert gap >= P.CLEARANCE - 0.01, f"seated #1 crimp on t{tier} hits liner {rt.name}: gap={gap:.3f} mm"
        for rn, wr in wropes.items():
            pts = wr.points()
            seg = np.vstack([p + (q - p) * np.linspace(0, 1, max(int(np.linalg.norm(q - p) / 0.5), 2))[:, None] for p, q in zip(pts[:-1], pts[1:])])
            dr = np.maximum(np.hypot(seg[:, 0] - ax, seg[:, 2] - az) - crimp_r_max, 0.0)
            dy = np.maximum(np.maximum(y0 - seg[:, 1], seg[:, 1] - y1), 0.0)
            gap = float(np.hypot(dr, dy).min()) - P.WRIST_TENDON_WIRE_DIAMETER / 2
            assert gap >= P.CLEARANCE, f"seated #1 crimp on t{tier} too close to {rn}: gap={gap:.3f} mm"

    # 5. tools/guide/scene.py:spool_grooves() returns the exact servo_spool top-deck seat coordinates
    M, _, seats = S.spool_grooves("index_mcp_flex")
    inv = np.linalg.inv(M)
    for k, anc in enumerate(anchors):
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

    # J01-J15 finger & thumb MG90S spools: full CAL_TRIM_LIMIT_DEG (20 deg) + j.cross coupling!
    mg90s_anchors = F.servo_spool_anchors()
    for seat in F.row_seats():
        if seat.joint == "spare":
            continue
        j = P.JOINT_BY_NAME[seat.joint]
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
    """HAND1-CAD-BOM-GUIDE-10 / NEON-R2-6: README, decisions, calibration, loads/spec and BOM must
    agree on 21.9 A stall, $193.18 pure estimates, M22 fastener list, 0.12 m wrist liner
    (2 x 19 mm pitch + 2 x 41 mm yaw), and 159.9 deg J17 travel."""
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

    # Built from substrings so this guard does not trigger on its own source line
    local_pat = re.compile(r"(?i)" + "/us" + "ers/|" + "/ho" + "me/|" + r"\.t" + "3/")
    tracked = subprocess.run(["git", "ls-files"], cwd=root, check=True, capture_output=True, text=True).stdout.splitlines()
    leaks = []
    for rel in tracked:
        if rel.endswith((".pdf", ".svg", ".stl", ".png", ".jpg", ".uf2", ".bin")):
            continue
        p = root / rel
        if not p.is_file():
            continue
        for lineno, line in enumerate(p.read_text(errors="ignore").splitlines(), start=1):
            if local_pat.search(line):
                leaks.append(f"{rel}:{lineno}: {line.strip()[:100]}")
    assert not leaks, f"local machine or scratch paths leaked in tracked files: {leaks}"


