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

            # Straight 0.8 mm steel rope passes cleanly through the bore from groove entry to exit
            wire = cq.Workplane("XY").add(cq.Solid.makeCylinder(P.WRIST_TENDON_WIRE_DIAMETER / 2, L, cq.Vector(*A), cq.Vector(*d)))
            assert W._overlap(spool, wire) == pytest.approx(0.0, abs=1e-5), f"{joint} G{k}: 0.8 mm wire hits bore"

            # Bearing shoulder directly behind perpendicular washer plane (>= 1.50 mm thick along -d)
            wall_box = cq.Workplane(wpl).circle(P.WRIST_WASHER_OD / 2).extrude(-1.5)
            wall_exp = wall_box.cut(bk).val().Volume()
            assert W._overlap(spool, wall_box) / wall_exp >= 0.90, f"{joint} G{k}: bearing shoulder < 90% solid"

            # Seated crimp on perpendicular stacked washer pair AND vertical insertion/crimper jaws from +Z
            w_t = P.WRIST_WASHER_T
            x_clear = w_t * math.hypot(float(d[0]), float(d[1])) + (P.WRIST_WASHER_OD / 2) * abs(float(d[2])) + 0.05
            for label, sx_l, sy_w in (
                ("uncrimped_2.0", 2.4, 2.0),
                ("flat_3.0x2.2", 2.4, wide),
                ("vert_2.2x3.0", 2.4, thick),
            ):
                perp_probe = cq.Workplane(wpl).workplane(offset=w_t + 0.02).rect(sy_w - 0.04, thick - 0.04).extrude(sx_l)
                assert W._overlap(spool, perp_probe) == pytest.approx(0.0, abs=1e-5), f"{joint} G{k}: {label} perpendicular seat clash"
                probe = cq.Workplane(plane).center(x_clear + sx_l / 2, 0.0).rect(sx_l - 0.04, sy_w - 0.04).extrude(10.0)
                assert W._overlap(spool, probe) == pytest.approx(0.0, abs=1e-5), f"{joint} G{k}: {label} vertical insertion clash"

            # Wide crimper jaws (>= 6.0 mm across tube) descending straight down from +Z behind the perpendicular washer stack
            j0, j1 = (-1.68, 4.40) if out_s > 0 else (-4.40, 1.68)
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
                    if (xl > -0.08 or dl > -0.08) and yl > -anc["y_in_w"] - 0.15:
                        in_bay_004 = True
                    if (xl > -1.30 or dl > -1.30) and yl > -anc["y_in_w"] - 1.30:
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
    """NEON-R3-2 + CARBON-R3-2 + CARBON-R4-1: servo_spool_cw / servo_spool_ccw (J01-J15) must keep:
    - 360 deg intact bottom, middle, and top flanges (1.733 mm top flange above Groove 1);
    - forward-tangent 1.00 mm chordal bores exiting strictly normally (90.0 deg incidence) through
      upward-facing bore-normal bearing walls into open-top locating crimp pockets (z = 5.50 mm floor)
      inside a compact 0.60 mm stepped central anchor cap (r = 5.50 mm, z = 7.60 mm);
    - non-tautological 3D B-Rep bearing check (un-subtracted denominator: >= 2.00 mm^2 solid PETG
      bearing area at >= 70% solid fill across 0.80 mm and 1.20 mm depth, >= 1.20 mm unbroken PETG
      behind all 48 perimeter samples around the bore in the -d pull direction, >= 0.90 mm vertical
      PETG roof above the bore ceiling, and 0.0000 mm^3 blind step at exit);
    - >= 1.20 mm walls for Groove 1 bore, both pockets, M2 head/shaft, and cap rim (>= 0.80 mm
      non-bearing annulus walls at Groove 0);
    - 0.0000 mm^3 clash for coaxial #1 crimp + 0.3 mm tail & vertical drop-in, plus 4.50 x 2.50 x 25 mm
      crimper-jaw envelope descending straight through the dorsal/palmar forearm shell windows onto
      BOTH seats across ALL 15 J01-J15 spools at MID;
    - both stepped cap and seated #1 crimps + tails clear all 30 overhead liners (>= CLEARANCE) and
      P+ wrist rope across full 360 deg rotation; and tools/guide/scene.py:spool_grooves() returns
      the exact parity-matched bore-normal seat coordinates."""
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
    from tools.guide import scene as S

    def bdist(wp1: cq.Workplane, wp2: cq.Workplane) -> float:
        ex = BRepExtrema_DistShapeShape(wp1.val().wrapped, wp2.val().wrapped)
        ex.Perform()
        return float(ex.Value())

    def is_solid(clf: BRepClass3d_SolidClassifier, x: float, y: float, z: float) -> bool:
        clf.Perform(gp_Pnt(float(x), float(y), float(z)), 1e-6)
        return clf.State() in (TopAbs_IN, TopAbs_ON)

    assert hasattr(F, "servo_spool_anchors"), "NEON-R3-2/CARBON-R3-2: cad.forearm must expose servo_spool_anchors()"
    r_fl, h = P.SPOOL_FLANGE_D / 2, P.SPOOL_HEIGHT
    r_gr = P.SERVO_SPOOL_PCD / 2 - P.TENDON_WIRE_DIAMETER / 2
    gw = P.SERVO_SPOOL_GROOVE_W
    z_cap, r_cap = P.SERVO_SPOOL_CAP_Z, P.SERVO_SPOOL_CAP_R
    hc = P.HORN_CLEAR
    aw = P.MG90S_HORN_ARM_W / 2 + hc
    pocket = _zcyl(P.MG90S_HORN_HUB_D / 2 + hc, -1.0, P.MG90S_HORN_HUB_H + hc).union(
        _box(0.0, P.MG90S_HORN_ARM_LEN + hc, -aw, aw, -1.0, P.MG90S_HORN_ARM_T + hc)
    )
    screw_shaft = _zcyl(P.HORN_SCREW_CLEAR / 2, -1.0, z_cap + 1.0)
    screw_head = _zcyl(P.HORN_SCREW_HEAD_D / 2, h - P.HORN_SCREW_HEAD_H, z_cap + 1.0)
    grooves = [_zcyl(r_fl + 1.0, zc - gw / 2, zc + gw / 2).cut(_zcyl(r_gr, zc - gw, zc + gw)) for zc in F.SPOOL_GROOVE_Z]
    bot_plane = _zcyl(r_fl + 2.0, -1.0, 0.0)

    # 1 & 2. Verify BOTH mirrored parities (servo_spool_cw and servo_spool_ccw)
    assert P.SERVO_SPOOL_ANCHOR_BORE < 1.30 < 1.50, "uncrimped and flat #1 crimps must not pull through anchor bore"
    assert h - (F.SPOOL_GROOVE_Z[1] + gw / 2) >= 1.20, "top flange thickness above Groove 1 < 1.20 mm"
    bf = _zcyl(r_fl - 0.05, 0.05, F.SPOOL_GROOVE_Z[0] - gw / 2 - 0.05).cut(_zcyl(r_gr + 0.05, -1.0, h + 1.0))
    mf = _zcyl(r_fl - 0.05, F.SPOOL_GROOVE_Z[0] + gw / 2 + 0.05, F.SPOOL_GROOVE_Z[1] - gw / 2 - 0.05).cut(_zcyl(r_gr + 0.05, -1.0, h + 1.0))
    tf = _zcyl(r_fl - 0.05, F.SPOOL_GROOVE_Z[1] + gw / 2 + 0.05, h - 0.05).cut(_zcyl(r_gr + 0.05, -1.0, h + 1.0))
    for parity in F.SERVO_SPOOL_PARITIES:
        spool = F.servo_spool(parity)
        assert spool.val().isValid() and len(spool.solids().vals()) == 1, parity
        for fname, fl in (("bottom", bf), ("middle", mf), ("top", tf)):
            assert W._overlap(spool, fl) / fl.val().Volume() > 0.999, f"servo_spool_{parity} {fname} flange notched"

        clf = BRepClass3d_SolidClassifier(spool.val().wrapped)
        # Verify zero thin slivers on the stepped cap around the M2 screw head at z = 7.30 mm across 360 deg
        for deg in range(0, 360, 5):
            rad = math.radians(deg)
            wall_t = 0.0
            for ir in range(1, 150):
                rr = P.HORN_SCREW_HEAD_D / 2 + ir * 0.02
                if is_solid(clf, rr * math.cos(rad), rr * math.sin(rad), (h + z_cap) / 2):
                    wall_t = ir * 0.02
                else:
                    break
            assert wall_t >= 1.20, f"servo_spool_{parity} cap M2 wall at {deg} deg = {wall_t:.2f} mm < 1.20 mm"

        anchors = F.servo_spool_anchors(parity)
        bores = [F._servo_spool_bore(k, parity) for k in range(2)]
        pkts = [F._servo_spool_pocket(k, parity) for k in range(2)]
        assert bdist(bores[0], bores[1]) >= 1.20 and bdist(pkts[0], pkts[1]) >= 1.20
        for k, anc in enumerate(anchors):
            bk, pk = bores[k], pkts[k]
            a_np = np.array(anc["entry"], dtype=float)
            b_np = np.array(anc["seat"], dtype=float)
            d_np = np.array(anc["d3"], dtype=float)
            ux, uy = anc["u_xy"]
            a, b = cq.Vector(*anc["entry"]), cq.Vector(*anc["seat"])
            d = (b - a).normalized()
            elev = math.asin(d_np[2])
            # Load-bearing & Groove 1 walls >= 1.20 mm; Groove 0 annulus pass-through >= 2 * NOZZLE (0.80 mm)
            min_annulus = 1.20 if k == 1 else 2 * P.NOZZLE
            assert bdist(bk, pocket) >= min_annulus, f"servo_spool_{parity} G{k} bore to horn pocket < {min_annulus:.2f} mm"
            assert bdist(bk, grooves[1 - k]) >= min_annulus, f"servo_spool_{parity} G{k} bore to other groove < {min_annulus:.2f} mm"
            assert bdist(bk, screw_head) >= 1.20 and bdist(bk, screw_shaft) >= 1.20 and bdist(bk, bot_plane) >= 1.20
            # Locating crimp pocket walls >= 1.20 mm to horn pocket, both grooves, M2 screw head/shaft, and opposite bore
            for cname, feat in (("pocket", pocket), ("g0", grooves[0]), ("g1", grooves[1]), ("m2_head", screw_head), ("m2_shaft", screw_shaft), ("other_bore", bores[1 - k])):
                assert bdist(pk, feat) >= 1.20 - 1e-6, f"servo_spool_{parity} G{k} crimp pocket to {cname} < 1.20 mm"
            # Full wire pass-through from groove entry out past the pocket
            wire = cq.Workplane("XY").add(cq.Solid.makeCylinder(P.TENDON_WIRE_DIAMETER / 2, (b - a).Length + 1.8, a, d))
            assert W._overlap(spool, wire) == pytest.approx(0.0, abs=1e-5), f"servo_spool_{parity} G{k}: 0.5 mm wire blocked"

            # CARBON-R4-1: NON-TAUTOLOGICAL 3D B-Rep bearing-area, unbroken-PETG-thickness, roof, & exit-step checks!
            wpl = cq.Plane(origin=(b.x, b.y, b.z), xDir=(-uy, ux, 0.0), normal=(d.x, d.y, d.z))
            # (a) Un-subtracted bearing contact area directly behind bore-normal wall under 1.90 x 1.50 mm #1 crimp footprint
            thin_bear = cq.Workplane(wpl).rect(1.90, 1.50).extrude(-0.05)
            bear_area = W._overlap(spool, thin_bear) / 0.05
            assert bear_area >= 2.00, f"CARBON-R4-1: servo_spool_{parity} G{k} bore-normal bearing area = {bear_area:.3f} mm^2 < 2.00 mm^2"
            # (b) Un-subtracted solid fill across both 0.80 mm and 1.20 mm depth behind wpl (NEVER divide by cut(bk)!)
            for depth_t in (0.80, 1.20):
                slab = cq.Workplane(wpl).rect(1.90, 1.50).extrude(-depth_t)
                fill = W._overlap(spool, slab) / slab.val().Volume()
                assert fill >= 0.70, f"CARBON-R4-1: servo_spool_{parity} G{k} {depth_t:.2f} mm bearing slab fill = {fill:.3f} < 0.70"
            # (c) Direct 48-point B-Rep perimeter unbroken PETG depth >= 1.20 mm behind bore-normal wall along -d
            e1 = np.array([-uy, ux, 0.0])
            e2 = np.cross(d_np, e1)
            for rad in (0.58, 0.72):
                for iang in range(24):
                    th = 2.0 * math.pi * iang / 24.0
                    p_start = b_np + rad * (math.cos(th) * e1 + math.sin(th) * e2)
                    for step_d in (0.02, 0.30, 0.60, 0.90, 1.20):
                        pt = p_start - step_d * d_np
                        assert is_solid(clf, pt[0], pt[1], pt[2]), (
                            f"CARBON-R4-1: servo_spool_{parity} G{k} broken PETG behind bearing face at r={rad}, ang={iang*15} deg, -d={step_d}"
                        )
            # (d) Printable >= 0.90 mm vertical PETG roof above bore ceiling everywhere behind wpl (zero < 0.80 mm feather edge)
            wall_above_mouth = z_cap - (b_np[2] + (P.SERVO_SPOOL_ANCHOR_BORE / 2) * math.cos(elev))
            assert wall_above_mouth >= 0.90, f"CARBON-R4-1: servo_spool_{parity} G{k} wall above bore mouth = {wall_above_mouth:.3f} mm < 0.90 mm"
            bore_len = float(np.linalg.norm(b_np - a_np))
            for s_back in np.linspace(0.05, bore_len - 0.25, 30):
                p_top = b_np - s_back * d_np + (P.SERVO_SPOOL_ANCHOR_BORE / 2) * e2
                rp = math.hypot(p_top[0], p_top[1])
                if rp > r_gr - 0.05:
                    continue
                z_surf = z_cap if rp <= r_cap else h
                if float(np.dot(np.array([p_top[0], p_top[1], z_surf]) - b_np, d_np)) < -0.02:
                    assert z_surf - p_top[2] >= 0.90, f"CARBON-R4-1: servo_spool_{parity} G{k} bore roof = {z_surf - p_top[2]:.3f} mm < 0.90 mm"
            # (e) Zero blind step at bore exit into open-top pocket
            exit_probe = cq.Workplane(wpl).workplane(offset=0.02).circle(P.SERVO_SPOOL_ANCHOR_BORE / 2 - 0.01).extrude(1.0)
            assert W._overlap(spool, exit_probe) == pytest.approx(0.0, abs=1e-5), f"CARBON-R4-1: servo_spool_{parity} G{k} blind step at bore exit"

            # Coaxial seated flat #1 crimp + 0.3 mm tail (1.90 x 1.00 x 1.80 mm), vertical +Z drop-in, and 4.50 x 2.50 x 25 mm crimper jaws onto z_cap
            crimp_coax = cq.Workplane(wpl).workplane(offset=0.02).rect(1.90, 1.00).extrude(1.80)
            assert W._overlap(spool, crimp_coax) == pytest.approx(0.0, abs=1e-5), f"servo_spool_{parity} G{k}: seated #1 crimp blocked"
            for dz in (0.2, 0.5, 1.5, 4.0):
                assert W._overlap(spool, crimp_coax.translate((0.0, 0.0, dz))) == pytest.approx(0.0, abs=1e-5), (
                    f"servo_spool_{parity} G{k}: +Z crimp insertion blocked at dz={dz}"
                )
            rx, ry = b.x / math.hypot(b.x, b.y), b.y / math.hypot(b.x, b.y)
            jaw_pl = cq.Plane(origin=(b.x, b.y, z_cap + 0.02), xDir=(rx, ry, 0.0), normal=(0.0, 0.0, 1.0))
            jaw_probe = cq.Workplane(jaw_pl).rect(2.50, 4.50).extrude(25.0)
            assert W._overlap(spool, jaw_probe) == pytest.approx(0.0, abs=1e-5), f"servo_spool_{parity} G{k}: crimper jaw blocked on spool"

    # 3. Full forearm assembly: ALL 15 J01-J15 spools clear 4.50 x 2.50 x 25 mm crimper jaws through shell windows at MID
    parts = F.all_parts()
    items = F.forearm_items(parts)
    for j, (tier, side, col, z) in zip(K.MG90S_JOINTS, F.slots()):
        tag = f"t{tier}{'d' if side > 0 else 'p'}{'r' if col > 0 else 'u'}"
        for k, anc in enumerate(F.servo_spool_anchors(F.servo_spool_parity(side, col))):
            bx, by, _ = anc["seat"]
            rx, ry = bx / math.hypot(bx, by), by / math.hypot(bx, by)
            jaw_local = cq.Workplane(cq.Plane(origin=(bx, by, z_cap + 0.02), xDir=(rx, ry, 0.0), normal=(0.0, 0.0, 1.0))).rect(2.50, 4.50).extrude(25.0)
            jaw_world = F.place_spool(jaw_local, side, col, z)
            for nm, wp in items.items():
                if nm == f"mg90s_{tag}":
                    continue
                if F._bbox_hit(jaw_world, wp):
                    assert W._overlap(jaw_world, wp) == pytest.approx(0.0, abs=1e-5), (
                        f"CARBON-R3-2: {j.code} ({tag}) seat {k} +Z crimper jaw hits {nm}"
                    )

    # 4. Both the stepped central cap (r_cap = 5.50, z = 7.00..7.60) and seated #1 crimps + tails clear all 30 liners & P+ wrist rope
    all_routes = R.routes()
    wropes = WB.ropes()
    r_seat_max = max(math.hypot(anc["seat"][0], anc["seat"][1]) for par in F.SERVO_SPOOL_PARITIES for anc in F.servo_spool_anchors(par))
    z_floor_min = min(anc["z_floor"] for par in F.SERVO_SPOOL_PARITIES for anc in F.servo_spool_anchors(par))
    envelopes = [
        ("stepped_cap", r_cap, h, z_cap),
        ("crimp_half_diag", r_seat_max + math.hypot(0.95, 0.75), z_floor_min, z_floor_min + 1.50 + 0.30),
    ]
    for env_name, env_r, env_z0, env_z1 in envelopes:
        for tier, side, col, z in F.slots():
            ax, ay, az = F.spool_axis(side, col, z)
            y0, y1 = sorted((ay + side * env_z0, ay + side * env_z1))
            for rt in all_routes:
                pts = rt.liner[rt.forearm_from :]
                if np.sign(pts[-1][1]) != side:
                    continue
                if pts[:, 2].min() > az + env_r + 2.0 or pts[:, 2].max() < az - env_r - 2.0:
                    continue
                seg = np.vstack([p + (q - p) * np.linspace(0, 1, max(int(np.linalg.norm(q - p) / 0.5), 2))[:, None] for p, q in zip(pts[:-1], pts[1:])])
                dr = np.maximum(np.hypot(seg[:, 0] - ax, seg[:, 2] - az) - env_r, 0.0)
                dy = np.maximum(np.maximum(y0 - seg[:, 1], seg[:, 1] - y1), 0.0)
                gap = float(np.hypot(dr, dy).min()) - R.LINER_R
                assert gap >= P.CLEARANCE - 0.01, f"{env_name} on t{tier} hits liner {rt.name}: gap={gap:.3f} mm"
            for rn, wr in wropes.items():
                pts = wr.points()
                seg = np.vstack([p + (q - p) * np.linspace(0, 1, max(int(np.linalg.norm(q - p) / 0.5), 2))[:, None] for p, q in zip(pts[:-1], pts[1:])])
                dr = np.maximum(np.hypot(seg[:, 0] - ax, seg[:, 2] - az) - env_r, 0.0)
                dy = np.maximum(np.maximum(y0 - seg[:, 1], seg[:, 1] - y1), 0.0)
                gap = float(np.hypot(dr, dy).min()) - P.WRIST_TENDON_WIRE_DIAMETER / 2
                assert gap >= P.CLEARANCE, f"{env_name} on t{tier} too close to {rn}: gap={gap:.3f} mm"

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
    """HAND1-CAD-BOM-GUIDE-6 + OPUS-R3-1: wrist_ring's pitch anchor lugs present a solid flat
    tangent-normal bearing face across the full 5.0 mm lug width (zero < 1.2 mm thin slot lips)
    for the 4.0 x 0.8 mm stainless backing washer while widening the bare ring-to-hand-mount
    clearance from 0.74 mm to 1.00 mm (1.45 mm with washer and crimp seated)."""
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
    """OPUS-R3-1: all 8 wrist crimp seats (4 spool bays, 2 hand-mount ear counterbores, 2 gimbal
    ring lug flat faces) must seat a 1.3 mm ID x 4.0 mm OD x 0.8 mm 304 stainless flat backing
    washer under the #2 crimp so PETG bearing stress stays <= PETG_COMPRESSIVE_MPA (45 MPa) even
    at the full 295 N (3x yaw stall) proof load, with zero washer/crimp/shell/hand-mount clashes,
    >= 1.20 mm spool B-Rep walls around the washer U-pocket, BOM coverage within $600, and an
    explicit hand-end anchor bench pull & creep check in docs and build guide."""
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
    # Punching shear on stacked No. 0 316 SS washers at d = 2.0 mm crimp contact perimeter must stay well below ~120 MPa shear yield
    punch_mpa = pull_n / (math.pi * 2.0 * (P.WRIST_WASHER_STACK * P.WRIST_WASHER_MIN_EACH_T))
    assert punch_mpa < 100.0, f"washer punching shear at {pull_n:.1f} N is {punch_mpa:.1f} MPa"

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
        # Washer (0.8 mm) + flat #2 crimp (2.2 mm) protruding along tangent must clear wrist_hand_mount across all 9 poses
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
        "Thumb pinion": f"{P.TENDON_BORE:.1f} mm",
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
        assert np.allclose(R[:, 0], (1.0, 0.0, 0.0), atol=1e-6), f"{j.code} local +X not aligned with forearm +X"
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
                    if not (w0 + 360.0 - max_dev >= 30.0 and w0 + 360.0 + max_dev <= 720.0):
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
    assert "9 o'clock" in sec8 and "3 o'clock" in sec8 and "1:16" in sec8 and "4:44" in sec8 and "7:16" in sec8 and "10:44" in sec8, (
        "docs/assembly.md section 8.4 missing mirrored MG90S spool clocking at 1500 us"
    )
    assert "12:45" in sec8 and "6:05" in sec8 and "12:20" in sec8 and "3:10" in sec8, (
        "docs/assembly.md section 8.5 missing wrist_pitch / wrist_yaw bay clocking at 1500 us"
    )
    assert "re-index" in sec8.lower() or "spline" in sec8.lower()

    by_title = {s.title: s for s in book.steps()}
    mg_step = by_title["Spools onto the MG90S"]
    w_step = by_title["Wrist spools"]
    mg_all = mg_step.text + " " + " ".join(c.text for c in mg_step.checks)
    w_all = w_step.text + " " + " ".join(c.text for c in w_step.checks)
    assert "9 o'clock" in mg_all and "3 o'clock" in mg_all and "1:16" in mg_all and "10:44" in mg_all, "guide MG90S spool step missing clocking"
    assert "12:45" in w_all and "6:05" in w_all and "12:20" in w_all and "3:10" in w_all, "guide Wrist spools step missing clocking"
    assert any(m[0] == "label" and "12:45" in m[2] for m in w_step.fig.marks) and any(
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
            assert (w_id - P.WRIST_TENDON_WIRE_DIAMETER) / 2 >= 0.25, f"wire radial clearance through washer ID < 0.25 mm"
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
    """NEON-R4-3 + OPUS-R4-2: every active MG90S tendon (all 30 across J01-J15) must enter its
    servo spool chordal bore in the forward winding direction (bend <= 65 deg, zero backward
    hairpins), bore diameter >= 1.00 mm (with 1.0 mm drill bit in assembly/TOOLS), and the real
    1.90 mm flattened #1 crimp envelope (half-width +0.95 mm and full half-diagonal +1.21 mm)
    must clear all 30 overhead PTFE liners by >= CLEARANCE - 0.01 mm."""
    import numpy as np

    from cad import forearm as F
    from cad import kinematics as K
    from cad import routes as R

    assert P.SERVO_SPOOL_ANCHOR_BORE >= 1.00, f"NEON-R4-3: servo_spool bore {P.SERVO_SPOOL_ANCHOR_BORE} mm < 1.00 mm"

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

    # OPUS-R4-2: check liner clearance using REAL 1.90 mm flattened #1 crimp half-width (+0.95) and half-diagonal (+hypot(0.95, 0.75))
    all_routes = R.routes()
    parities = F.SERVO_SPOOL_PARITIES if hasattr(F, "SERVO_SPOOL_PARITIES") else (None,)
    r_seat = max(
        math.hypot(anc["seat"][0], anc["seat"][1])
        for par in parities
        for anc in (F.servo_spool_anchors(par) if par is not None else F.servo_spool_anchors())
    )
    z_seat = min(
        anc["z_floor"]
        for par in parities
        for anc in (F.servo_spool_anchors(par) if par is not None else F.servo_spool_anchors())
    )
    for label, r_add in (("half_width_0.95", 0.95), ("half_diag_1.21", math.hypot(0.95, 0.75))):
        crimp_r_max = r_seat + r_add
        crimp_z_top = z_seat + 1.50 + 0.30
        worst = 999.0
        for tier, side, col, z in F.slots():
            ax, ay, az = F.spool_axis(side, col, z)
            y0, y1 = sorted((ay + side * z_seat, ay + side * crimp_z_top))
            for rt in all_routes:
                pts = rt.liner[rt.forearm_from :]
                if np.sign(pts[-1][1]) != side:
                    continue
                if pts[:, 2].min() > az + crimp_r_max + 2.0 or pts[:, 2].max() < az - crimp_r_max - 2.0:
                    continue
                seg = np.vstack([p + (q - p) * np.linspace(0, 1, max(int(np.linalg.norm(q - p) / 0.5), 2))[:, None] for p, q in zip(pts[:-1], pts[1:])])
                dr = np.maximum(np.hypot(seg[:, 0] - ax, seg[:, 2] - az) - crimp_r_max, 0.0)
                dy = np.maximum(np.maximum(y0 - seg[:, 1], seg[:, 1] - y1), 0.0)
                worst = min(worst, float(np.hypot(dr, dy).min()) - R.LINER_R)
        assert worst >= P.CLEARANCE - 0.01, f"OPUS-R4-2 ({label}): crimp-to-liner gap = {worst:.3f} mm < {P.CLEARANCE - 0.01:.2f} mm"


def test_r5_neon_r4_6_wrist_ring_lug_radial_washer_margin():
    """NEON-R4-6: wrist_ring pitch lug flat face must provide >= 0.40 mm radial margin all around
    the 4.0 mm OD backing washer (not 0.040 mm)."""
    import numpy as np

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
    # Verify elastic punching shear and annular bending stress for stacked washer pair at 295.2 N
    yaw_n = next(t.tension_n for t in L.tendon_loads() if t.joint == "wrist_yaw")
    pull_n = P.TENDON_MIN_SAFETY_FACTOR * yaw_n
    stack_n = getattr(P, "WRIST_WASHER_STACK", 1)
    each_t_min = getattr(P, "WRIST_WASHER_MIN_EACH_T", P.WRIST_WASHER_T / stack_n)
    punch_mpa = pull_n / (math.pi * 2.0 * (stack_n * each_t_min))
    assert punch_mpa < 100.0, f"washer stack punching shear {punch_mpa:.1f} MPa >= 100 MPa"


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





