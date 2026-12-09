"""Acceptance check 7.5 (docs/spec.md, decisions D5): no parts clash across each joint's range.

The committed STLs are posed by cad/kinematics.py, the same forward kinematics the app
uses. Contacts are found with trimesh's FCL CollisionManager on the real meshes. Parts
on the same rigid link may touch, since they are bolted together. Parts on different
links must not touch.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import trimesh

from cad import kinematics as K
from cad import parameters as P

ROOT = Path(__file__).resolve().parents[1]
STL_DIR = ROOT / "stl"
SAMPLES = 17  # per joint, endpoints included
FINGER_MARGIN = 0.5  # mm between neighbouring fingers (decisions M6)
TOGETHER = {"index_mcp_abd": -15.0, "ring_mcp_abd": 15.0, "pinky_mcp_abd": 20.0}
LINK = {i.name: i.link for i in K.INSTANCES}


@pytest.fixture(scope="module")
def meshes() -> dict[str, trimesh.Trimesh]:
    return {s: trimesh.load(STL_DIR / s, force="mesh") for s in {i.stl for i in K.INSTANCES}}


@pytest.fixture(scope="module")
def manager(meshes) -> trimesh.collision.CollisionManager:
    mgr = trimesh.collision.CollisionManager()
    for name, m in K.instance_transforms().items():
        stl = next(i.stl for i in K.INSTANCES if i.name == name)
        mgr.add_object(name, meshes[stl], m)
    return mgr


def contacts(mgr: trimesh.collision.CollisionManager, q: dict[str, float] | None) -> list[tuple[str, str]]:
    for name, m in K.instance_transforms(q).items():
        mgr.set_transform(name, m)
    _, names = mgr.in_collision_internal(return_names=True)
    return sorted({tuple(sorted(p)) for p in names if LINK[p[0]] != LINK[p[1]]})


def test_every_stl_is_placed_at_its_manifest_quantity():
    with open(STL_DIR / "manifest.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    used = Counter(i.stl for i in K.INSTANCES)
    assert set(used) == {r["file"] for r in rows}
    for r in rows:
        assert used[r["file"]] == int(r["qty"]), r["file"]


def test_home_pose_has_designed_gaps(meshes, manager):
    assert contacts(manager, None) == []
    T = K.instance_transforms()
    for child, parent in K.LINK_PARENT.items():
        if parent is None:
            continue
        pm = trimesh.collision.CollisionManager()
        for i in K.INSTANCES:
            if i.link == parent:
                pm.add_object(i.name, meshes[i.stl], T[i.name])
        gap = min(pm.min_distance_single(meshes[i.stl], T[i.name]) for i in K.INSTANCES if i.link == child)
        # A coupler link turns on a printed 2 mm journal on its parent's ear: a running fit, like a dowel in its bore.
        designed = (P.PIN_BORE - P.PIVOT_PIN_DIAMETER) / 2 if child.endswith("_coupler") else P.CLEARANCE
        # The band's slot splits the base's bore (decisions E10), so its facets no longer line up with the hub's and the meshes
        # read up to 0.02 mm under the CAD's 0.3 mm: tests/test_buildable.py holds the exact gap on the CAD.
        slack = 0.02 if (parent, child) == ("base", "forearm") else 0.01
        assert gap >= designed - slack, f"{parent} -> {child}: {gap:.3f} mm"


@pytest.mark.parametrize("joint", P.JOINTS, ids=lambda j: f"{j.code}_{j.name}")
def test_joint_sweeps_full_range_without_clash(manager, joint):
    hits: dict[tuple[str, str], list[float]] = {}
    for a in np.linspace(joint.lo, joint.hi, SAMPLES):
        for pair in contacts(manager, {joint.name: float(a)}):
            hits.setdefault(pair, []).append(round(float(a), 1))
    assert not hits, f"{joint.code} {joint.name} clashes: {hits}"


def test_fingers_together_keep_margin(meshes):
    T = K.instance_transforms(TOGETHER)
    mgrs = {}
    for f in P.FINGER_NAMES:
        m = trimesh.collision.CollisionManager()
        for i in K.INSTANCES:
            if i.link.startswith(f"{f}_"):
                m.add_object(i.name, meshes[i.stl], T[i.name])
        mgrs[f] = m
    for a, b in zip(P.FINGER_NAMES, P.FINGER_NAMES[1:]):
        gap = mgrs[a].min_distance_other(mgrs[b])
        assert gap >= FINGER_MARGIN, f"{a}-{b}: {gap:.2f} mm"


def test_all_app_presets_and_wrist_combinations_are_clash_free(manager):
    """Audit 2026-12-07 (HAND1-CAD-BOM-GUIDE-7): every built-in app preset must clear all
    inter-link meshes, both at neutral wrist and combined with wrist pitch/yaw/roll corners."""
    from app import poses

    j16, j17, j18 = (P.JOINT_BY_NAME[n] for n in ("wrist_pitch", "wrist_yaw", "forearm_roll"))
    presets = poses.load_presets()
    assert len(presets) >= 9
    for name, q in presets.items():
        assert contacts(manager, q) == [], f"preset {name} clashes: {contacts(manager, q)}"
    # Also combine representative multi-joint hand presets with simultaneous wrist/roll corners
    for name in ("open", "fist", "pinch", "spread"):
        base = presets[name]
        for pitch in (j16.lo, j16.hi):
            for yaw in (j17.lo, j17.hi):
                pose = {**base, "wrist_pitch": pitch, "wrist_yaw": yaw, "forearm_roll": j18.hi}
                assert contacts(manager, pose) == [], f"preset {name} + wrist({pitch},{yaw}) clashes"


def test_every_app_preset_passes_self_collision_free():
    """Audit 2026-12-07 (OPUS-R2-1, NEON-R2-4): every built-in app preset is FCL-clear on the
    real meshes and must be accepted by cad.kinematics.self_collision_free(q)."""
    from app import poses

    presets = poses.load_presets()
    assert len(presets) >= 9
    for name, q in presets.items():
        zones = K.self_collision_zones(q)
        assert K.self_collision_free(q), f"built-in preset {name} falsely rejected by self_collision_free(): zones={zones}"


def test_multi_joint_combined_flexion_and_fist_safe_envelope(manager):
    """Audit 2026-12-07 (HAND1-CAD-BOM-GUIDE-7): verify multi-joint combined poses inside the
    documented collision-free workspace (simultaneous MCP+PIP curls, full 4-finger fist + opposed
    thumb + wrist corners, and symmetric adjacent abduction convergence)."""
    # Index, middle, ring clear at simultaneous full MCP (90) + PIP (100) flexion
    for f in ("index", "middle", "ring"):
        q = {f"{f}_mcp_flex": 90.0, f"{f}_pip_flex": 100.0}
        assert contacts(manager, q) == [], f"{f} full curl (90, 100) clashes"
    # Pinky clears up to (90, 98) and (88, 100)
    assert contacts(manager, {"pinky_mcp_flex": 90.0, "pinky_pip_flex": 98.0}) == []
    assert contacts(manager, {"pinky_mcp_flex": 88.0, "pinky_pip_flex": 100.0}) == []
    # Full 4-finger fist (85, 95) with thumb outside, and opposed flexed thumb (90, 16, 80) alone, across wrist corners
    fist_safe = {
        **{f"{f}_mcp_flex": 85.0 for f in P.FINGER_NAMES},
        **{f"{f}_pip_flex": 95.0 for f in P.FINGER_NAMES},
        "thumb_cmc_rot": 45.0,
        "thumb_cmc_abd": 40.0,
        "thumb_mcp_flex": 30.0,
    }
    opposed_thumb = {"thumb_cmc_rot": 90.0, "thumb_cmc_abd": 16.0, "thumb_mcp_flex": 80.0}
    for label, base in (("fist_safe", fist_safe), ("opposed_thumb", opposed_thumb)):
        for pitch, yaw, roll in ((-45.0, -25.0, -90.0), (0.0, 0.0, 0.0), (45.0, 25.0, 90.0)):
            q = {**base, "wrist_pitch": pitch, "wrist_yaw": yaw, "forearm_roll": roll}
            assert contacts(manager, q) == [], f"{label} at wrist({pitch},{yaw},{roll}) clashes"
    # Symmetric adjacent finger convergence safe envelope
    assert contacts(manager, {"index_mcp_abd": -7.0, "middle_mcp_abd": 7.0}) == []
    assert contacts(manager, {"middle_mcp_abd": -7.0, "ring_mcp_abd": 7.0}) == []
    assert contacts(manager, {"ring_mcp_abd": -10.0, "pinky_mcp_abd": 10.0}) == []
    # Opposed thumb flexion safe envelope at zero CMC abduction
    assert contacts(manager, {"thumb_cmc_rot": 90.0, "thumb_cmc_abd": 0.0, "thumb_mcp_flex": 56.0}) == []


def test_documented_multi_joint_self_collision_boundaries(manager):
    """Audit 2026-12-07 (HAND1-CAD-BOM-GUIDE-7, OPUS-R1-1, NEON-6): independent per-joint limits
    admit four coupled multi-joint self-collision zones across the 18-DOF joint box. Verify the
    exact boundaries on the real STLs, assert cad.kinematics.self_collision_free() rejects every
    colliding boundary pose, and verify docs/safety.md, docs/spec.md, and docs/decisions.md
    document all four zones accurately without claiming an incomplete three-zone list."""
    # Zone 1: pinky curl into palm (touches above 98.38 deg PIP at MCP 90, 88.35 deg MCP at PIP 100)
    assert contacts(manager, {"pinky_mcp_flex": 90.0, "pinky_pip_flex": 98.0}) == []
    assert ("palm", "pinky_distal") in contacts(manager, {"pinky_mcp_flex": 90.0, "pinky_pip_flex": 98.5})
    assert contacts(manager, {"pinky_mcp_flex": 88.0, "pinky_pip_flex": 100.0}) == []
    assert ("palm", "pinky_distal") in contacts(manager, {"pinky_mcp_flex": 88.5, "pinky_pip_flex": 100.0})

    # Zone 2: adjacent finger convergence AND deeply-curled resting-fan tip crossover
    assert ("knuckle_index", "knuckle_middle") in contacts(manager, {"index_mcp_abd": -15.0, "middle_mcp_abd": 10.0})
    assert ("knuckle_middle", "knuckle_ring") in contacts(manager, {"middle_mcp_abd": -10.0, "ring_mcp_abd": 15.0})
    assert ("knuckle_pinky", "knuckle_ring") in contacts(manager, {"ring_mcp_abd": -15.0, "pinky_mcp_abd": 20.0})
    assert ("index_distal", "middle_distal") in contacts(
        manager, {"index_mcp_flex": 85.0, "index_pip_flex": 75.0, "middle_mcp_flex": 85.0, "middle_pip_flex": 75.0}
    )

    # Zone 3 (NEON-6, OPUS-R1-1, NEON-R2-4): opposed thumb into palm & knuckle_index from rot 9.82 deg to 90 deg;
    # thumb_cmc_abd >= 18 deg clears full 80 deg flex across ALL rot, whereas 16 deg still collides at rot 45-75 deg.
    for rot in (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0):
        assert contacts(manager, {"thumb_cmc_rot": rot, "thumb_cmc_abd": 18.0, "thumb_mcp_flex": 80.0}) == [], f"rot={rot} abd=18 clashed"
    for rot in (9.85, 9.95, 30.0):
        q_z3 = {"thumb_cmc_rot": rot, "thumb_cmc_abd": 0.0, "thumb_mcp_flex": 80.0}
        assert ("palm", "thumb_distal") in contacts(manager, q_z3), f"expected palm/thumb_distal contact at rot={rot}"
        assert not K.self_collision_free(q_z3), f"self_collision_free() missed Zone 3 contact at rot={rot}"
        assert K.pair_in_documented_zones("palm", "thumb_distal", q_z3), f"pair_in_documented_zones() missed rot={rot}"
    assert ("palm", "thumb_distal") in contacts(manager, {"thumb_cmc_rot": 60.0, "thumb_cmc_abd": 16.0, "thumb_mcp_flex": 80.0})
    hit_rot45 = contacts(manager, {"thumb_cmc_rot": 45.0, "thumb_cmc_abd": 0.0, "thumb_mcp_flex": 80.0})
    assert ("palm", "thumb_distal") in hit_rot45 and ("knuckle_index", "thumb_distal") in hit_rot45

    # Zone 4 (OPUS-R1-1): thumb <-> index rigid contact persists up to maximum 60 deg thumb abduction
    z4_cases = [
        ({"thumb_cmc_rot": 90.0, "thumb_cmc_abd": 16.0, "thumb_mcp_flex": 80.0, "index_mcp_flex": 90.0}, ("index_proximal", "thumb_distal")),
        ({"thumb_cmc_rot": 90.0, "thumb_cmc_abd": 16.0, "thumb_mcp_flex": 40.0, "index_mcp_flex": 60.0, "index_pip_flex": 30.0}, ("index_intermediate", "thumb_distal")),
        ({"thumb_cmc_rot": 90.0, "thumb_cmc_abd": 60.0, "thumb_mcp_flex": 80.0, "index_mcp_flex": 90.0, "index_pip_flex": 50.0}, ("index_intermediate", "thumb_distal")),
    ]
    for q, expected_pair in z4_cases:
        assert expected_pair in contacts(manager, q), f"expected {expected_pair} contact at {q}"
        assert not K.self_collision_free(q), f"self_collision_free() failed to reject colliding Zone 4 pose {q}"

    safety = (ROOT / "docs" / "safety.md").read_text()
    spec = (ROOT / "docs" / "spec.md").read_text()
    decisions = (ROOT / "docs" / "decisions.md").read_text()
    for doc, name in ((safety, "docs/safety.md"), (spec, "docs/spec.md")):
        assert "three zones" not in doc.lower() and "three multi-joint" not in doc.lower(), f"{name} still claims incomplete three-zone list"
        for needle in ("98.3°", "98°", "18°", "knuckle_index", "60°", "self_collision_free"):
            assert needle in doc, f"{name} missing quantified self-collision detail ({needle})"
    assert "self_collision_free" in decisions and "18°" in decisions


def test_seeded_workspace_sweep_matches_documented_collision_zones_and_safe_guard(manager):
    """Audit 2026-12-07 (OPUS-R1-1, NEON-6): sample 500 seeded random 18-DOF in-limit poses across
    the full joint box. Assert (1) every pose accepted by cad.kinematics.self_collision_free() has
    zero FCL mesh collisions (zero false negatives), and (2) every contact pair observed anywhere
    in the joint box belongs to one of the four documented physical zones."""
    rng = np.random.default_rng(20261207)
    n_guard_safe = 0
    n_colliding = 0
    for idx in range(500):
        q = {j.name: float(rng.uniform(j.lo, j.hi)) for j in P.JOINTS}
        cs = contacts(manager, q)
        guard_ok = K.self_collision_free(q)
        if guard_ok:
            n_guard_safe += 1
            assert not cs, f"sample {idx} accepted by self_collision_free() but collided: {cs} at {q}"
        if cs:
            n_colliding += 1
            for a, b in cs:
                assert K.pair_in_documented_zones(a, b, q), f"sample {idx} unexpected contact {(a, b)} outside documented zones at {q}"
    n_clear = 500 - n_colliding
    accept_ratio = n_guard_safe / n_clear
    assert accept_ratio >= 0.90, f"safe guard FP rate too high: accepted {n_guard_safe}/{n_clear} ({100 * accept_ratio:.1f}%) clear poses (need >= 90%)"
    assert n_colliding >= 100, f"expected >= 100 colliding poses in full-box sweep, saw {n_colliding}"


def test_pair_in_documented_zones_uses_exact_link_membership():
    """OPUS-R14-1: pair_in_documented_zones() must classify strictly by exact instance->link
    membership in _ZONE_PAIRS rather than part-name substrings, so out-of-zone pairs whose names
    contain 'palm' ('forearm_shell_palmar_*'), 'ring' ('wrist_ring'), or 'thumb' ('thumb_rotor',
    'thumb_pinion') are never misclassified as documented zones."""
    q_pinky = {"pinky_mcp_flex": 90.0, "pinky_pip_flex": 100.0}
    q_adj = {"ring_mcp_abd": 15.0, "middle_mcp_abd": -10.0}
    q_thumb = {"thumb_cmc_rot": 30.0, "thumb_cmc_abd": 0.0, "thumb_mcp_flex": 80.0}

    # The four OPUS-R14-1 substring-spoofed out-of-zone pairs plus sub-link/gear guards must ALL return False
    out_of_zone = [
        ("pinky_distal", "forearm_shell_palmar_wrist", q_pinky),
        ("wrist_ring", "middle_proximal", q_adj),
        ("thumb_rotor", "forearm_shell_palmar_hub", q_thumb),
        ("thumb_pinion", "palm", q_thumb),
        ("thumb_rotor", "palm", q_thumb),
        ("thumb_pinion", "index_distal", q_thumb),
        ("pinky_distal", "wrist_hand_mount", q_pinky),
        ("thumb_distal", "wrist_hand_mount", q_thumb),
        ("thumb_distal", "ring_distal", q_thumb),
        ("unknown_part", "palm", q_pinky),
    ]
    for a, b, q in out_of_zone:
        assert not K.pair_in_documented_zones(a, b, q), f"OPUS-R14-1: out-of-zone pair {(a, b)} misclassified as True"
        assert not K.pair_in_documented_zones(b, a, q), f"OPUS-R14-1: reversed out-of-zone pair {(b, a)} misclassified as True"

    # Positive in-zone pairs across all four documented zones must return True
    in_zone = [
        ("palm", "pinky_distal", q_pinky),
        ("knuckle_middle", "knuckle_ring", q_adj),
        ("palm", "thumb_distal", q_thumb),
        ("knuckle_index", "thumb_distal", q_thumb),
        ("index_intermediate", "thumb_distal", q_thumb),
    ]
    for a, b, q in in_zone:
        assert K.pair_in_documented_zones(a, b, q), f"OPUS-R14-1: valid in-zone pair {(a, b)} returned False"
        assert K.pair_in_documented_zones(b, a, q), f"OPUS-R14-1: reversed valid in-zone pair {(b, a)} returned False"


def _clip_poly_halfspace(poly: np.ndarray, normal: np.ndarray, offset: float, keep_le: bool) -> np.ndarray | None:
    """Clip a 3D convex polygon (Nx3) against normal·x + offset <= 0 (keep_le=True) or >= 0 (False)."""
    d = poly @ normal + offset
    if not keep_le:
        d = -d
    inside = d <= 1e-11
    if inside.all():
        return poly
    if not inside.any():
        return None
    out = []
    n = len(poly)
    for i in range(n):
        j = (i + 1) % n
        pi, pj = poly[i], poly[j]
        di, dj = d[i], d[j]
        ii, ij = inside[i], inside[j]
        if ii:
            out.append(pi)
        if ii != ij:
            denom = di - dj
            t = min(max(float(di / denom) if abs(denom) > 1e-15 else 0.0, 0.0), 1.0)
            out.append(pi + t * (pj - pi))
    return np.array(out) if len(out) >= 3 else None


def _exact_triangle_uncovered_max(tri: np.ndarray, part_eqs: list[np.ndarray], tol: float = 0.002) -> float:
    """Exact half-space polygon subtraction: subtract every convex polytope (A x + b <= tol) from
    triangle `tri` (3x3). Returns <= tol iff the entire triangle (vertices, edges, interior) lies
    inside the union of polytopes; otherwise returns > tol (worst signed distance on the residual
    uncovered polygon(s))."""
    rem = [tri]
    for eq in part_eqs:
        if not rem:
            return -1.0
        A, b = eq[:, :3], eq[:, 3] - tol
        next_rem = []
        for poly in rem:
            vals = poly @ A.T + b
            if vals.max() <= 1e-11:
                continue
            if (vals.min(axis=0) > 1e-11).any():
                next_rem.append(poly)
                continue
            cur = poly
            for hi in range(len(b)):
                cvals = cur @ A[hi] + b[hi]
                if cvals.max() <= 1e-11:
                    continue
                if cvals.min() >= -1e-11:
                    next_rem.append(cur)
                    cur = None
                    break
                out_p = _clip_poly_halfspace(cur, A[hi], b[hi], keep_le=False)
                if out_p is not None:
                    next_rem.append(out_p)
                cur = _clip_poly_halfspace(cur, A[hi], b[hi], keep_le=True)
                if cur is None:
                    break
        rem = next_rem
    if not rem:
        return -1.0
    pts = np.vstack([p for p in rem] + [p.mean(axis=0, keepdims=True) for p in rem])
    best = np.full(len(pts), np.inf)
    for eq in part_eqs:
        best = np.minimum(best, (pts @ eq[:, :3].T + eq[:, 3]).max(axis=1))
    return float(best.max())


def test_collision_outer_polytopes_strictly_contain_every_locked_stl_vertex(meshes):
    """Audit 2026-12-07 (OPUS-R2-1, NEON-R2-4, OPUS-R13-1): mathematically verify that EVERY
    triangle (vertices, edges, and full interior) of EVERY hand/finger/thumb STL mesh lies
    strictly inside the union of its link's precomputed outer convex polytopes in
    cad._collision_hulls to <= 0.002 mm, proving zero false negatives against FCL with zero
    discretization gap."""
    from scipy.spatial import ConvexHull

    from cad import _collision_hulls as CH

    # Self-test the exact subtraction guard on a synthetic straddling triangle whose vertices lie
    # in two disjoint boxes (x in [-2, -1] and [1, 2]) while its midpoint at x=0 sits 1.0 mm outside.
    box_lo = np.array([[x, y, z] for x in (-2.0, -1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])
    box_hi = np.array([[x, y, z] for x in (1.0, 2.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])
    synth_eqs = [ConvexHull(box_lo).equations, ConvexHull(box_hi).equations]
    synth_tri = np.array([[-1.5, 0.0, 0.0], [-1.5, 0.5, 0.0], [1.5, 0.0, 0.0]])
    assert _exact_triangle_uncovered_max(synth_tri, synth_eqs, tol=0.002) > 0.5

    hulls = CH.load_hulls()
    inst_by_link: dict[str, list] = {}
    for inst in K.INSTANCES:
        if inst.link in ("base", "forearm", "ring"):
            continue
        inst_by_link.setdefault(inst.link, []).append(inst)

    total_meshes = 0
    total_faces = 0
    for link, insts in inst_by_link.items():
        assert link in hulls, f"missing outer polytopes for link {link}"
        part_eqs = [ConvexHull(verts).equations for verts, _, _ in hulls[link][0]]
        for inst in insts:
            total_meshes += 1
            m = meshes[inst.stl]
            verts = trimesh.transform_points(m.vertices, inst.local)
            faces = m.faces
            total_faces += len(faces)
            # 1. Per-vertex containment across all polytopes
            v_sd = np.stack([(verts @ eq[:, :3].T + eq[:, 3]).max(axis=1) for eq in part_eqs], axis=0)
            best_v = v_sd.min(axis=0)
            assert float(best_v.max()) <= 0.002, f"{link}/{inst.name}: vertex outside outer polytopes by {float(best_v.max()):.4f} mm"
            # 2. Fast exact algebraic pass: triangles whose 3 vertices all lie in one common convex polytope
            t_sd = np.maximum(np.maximum(v_sd[:, faces[:, 0]], v_sd[:, faces[:, 1]]), v_sd[:, faces[:, 2]])
            strad_idx = np.where(t_sd.min(axis=0) > 0.002)[0]
            # 3. Exact half-space subtraction proof for every triangle straddling polytope boundaries (OPUS-R13-1)
            for fi in strad_idx:
                f0, f1, f2 = faces[fi]
                cand = [k for k in range(len(part_eqs)) if min(v_sd[k, f0], v_sd[k, f1], v_sd[k, f2]) <= 0.002]
                rest = [k for k in range(len(part_eqs)) if k not in cand]
                ordered_eqs = [part_eqs[k] for k in cand + rest]
                out_dist = _exact_triangle_uncovered_max(verts[faces[fi]], ordered_eqs, tol=0.002)
                assert out_dist <= 0.002, (
                    f"OPUS-R13-1: {link}/{inst.name} tri {fi} extends outside outer polytope union by {out_dist:.4f} mm"
                )
    assert total_meshes == 35 and total_faces >= 290_000, (total_meshes, total_faces)


# --- Servos in the forearm, and the gimbal's corner poses (decisions L2) ---------------
# These use the CAD solids, because the servo bodies are nominal envelopes, not printed
# parts, so they are not in stl/.
@pytest.fixture(scope="module")
def forearm_cad():
    from cad import forearm

    parts = forearm.all_parts()
    return forearm, parts, forearm.forearm_items(parts)


def test_forearm_holds_every_servo_and_spool_over_the_roll_range(forearm_cad):
    """Every MG90S, both wrist MG996R and every spool against each other, the shells and
    the spine, then against the fixed roll base and roll servo at J18 = lo, 0 and hi."""
    forearm, parts, items = forearm_cad
    assert {f"mg996r_{n}" for n in P.WRIST_SERVO_JOINTS} <= set(items)
    assert {f"spool_{n}" for n in P.WRIST_SERVO_JOINTS} <= set(items)
    assert forearm.clash_check(parts) == pytest.approx(0.0, abs=1e-3)


def test_supply_fits_its_bench_station(forearm_cad):
    """Decisions E6: the supply is not printed or carried. It lies flat on the bench the roll
    base is bolted to, on the cable-hole side, PSU_BENCH_GAP from the base. Its box is the
    datasheet's, it touches nothing fixed, and nothing that turns with J18 comes nearer to
    it than the base does. (clash_check, above, also counts it at every roll angle.)"""
    forearm, parts, items = forearm_cad
    assert set(forearm.fixed_items(parts)) == {"roll_base", "mg996r", "roll_servo_heads", "roll_coil_floor", "clock_spring", "psu"}  # what clash_check holds still
    psu = forearm.fixed_items(parts)["psu"].val()
    bb = psu.BoundingBox()
    assert (bb.xlen, bb.ylen, bb.zlen) == pytest.approx(P.PSU_SIZE)
    assert P.PSU_SIZE == (215.0, 115.0, 30.0)  # LRS-200-SPEC, case 207
    assert bb.zmin == pytest.approx(forearm.BASE_Z0)  # on the bench plane, under nothing
    assert bb.ymax < -P.FOREARM_BASE_DIAMETER / 2 and bb.xmin < 0.0 < bb.xmax  # on the cable-hole (-Y) side
    assert P.PSU_BENCH_GAP >= 2 * P.BASE_CABLE_HOLE_D  # the leads leave the 10 mm hole and bend
    assert psu.distance(parts["roll_base"].val()) == pytest.approx(P.PSU_BENCH_GAP, abs=0.01)
    assert forearm._overlap(forearm.psu_envelope(), parts["roll_base"]) == pytest.approx(0.0, abs=1e-6)
    j18 = P.JOINT_BY_NAME["forearm_roll"]
    for roll in (j18.lo, 0.0, j18.hi):
        for name, wp in items.items():
            gap = psu.distance(wp.rotate((0, 0, 0), (0, 0, 1), roll).val())
            assert gap >= P.PSU_BENCH_GAP, f"{name} at roll {roll:+.0f}: {gap:.1f} mm from the supply"


BAY_PARTS = ("mg996r_wrist", "spool_wrist", "wrist_fork", "wrist_yaw_bracket", "wrist_sheave")  # the wrist bay's own: tools/wrist_gate.py holds each of their gaps to its rule


def test_wrist_servos_fit_their_slots(forearm_cad):
    """Each wrist MG996R passes its spine cutout with the sliding clearance and its four tab holes line up with
    through holes in the spine. The pitch servo lies across the forearm and keeps 1 mm from the shells, the MG90S
    and their spools (decisions L2); the yaw servo lies along it, shaft first through the spine (decisions M22)."""
    from cad import wrist_bay

    forearm, parts, items = forearm_cad
    s, c = P.MG996R, P.CLEARANCE
    spine = parts["forearm_spine"]
    servos = forearm.wrist_servos()
    assert [n for n, _, _ in servos] == ["wrist_pitch"]
    assert [j.name for j in P.JOINTS if j.servo == "MG996R" and j.name != "forearm_roll"] == ["wrist_pitch", "wrist_yaw"] == list(P.WRIST_SERVO_JOINTS)
    assert s.hole_spacing / 2 > s.length / 2 + c + P.M3_CLEAR / 2  # the holes clear the cutout
    assert s.hole_spacing / 2 + P.M3_CLEAR / 2 < s.tab_span / 2  # and sit inside the tabs
    ys = wrist_bay.yaw_servo()
    y0 = P.SPINE_THICKNESS / 2 - s.tab_height
    bodies = {  # (the body less 0.01 mm of its clearance, a bar 2 c wider than the body across its narrow way, its tab holes)
        "wrist_pitch": (
            lambda g, xc=-servos[0][1] * P.WRIST_SERVO_X, z=servos[0][2]: forearm._box(xc - s.length / 2 - g, xc + s.length / 2 + g, y0, y0 + s.height, z - s.width / 2 - g, z + s.width / 2 + g),
            [(-servos[0][1] * P.WRIST_SERVO_X + d * s.hole_spacing / 2, servos[0][2] + e * P.MG996R_HOLE_PITCH_W / 2) for d in (1, -1) for e in (1, -1)],
        ),
        "wrist_yaw": (lambda g: forearm._box(ys.x - s.width / 2 - g, ys.x + s.width / 2 + g, ys.tower_y, ys.bottom_y, ys.body_z[0] - g, ys.body_z[1] + g), ys.holes),
    }
    assert ys.body_z[1] - ys.body_z[0] == pytest.approx(s.length) and ys.tab_z[1] - ys.tab_z[0] == pytest.approx(s.tab_span) and len(ys.holes) == 4
    assert ys.tower_y < -P.SPINE_THICKNESS / 2 < P.SPINE_THICKNESS / 2 < ys.bottom_y, "the yaw servo's gear tower comes through to the palmar face"
    assert ys.shaft_z == pytest.approx(ys.body_z[0] + s.shaft_offset) and ys.tab_z[1] < servos[0][2] - s.width / 2, "below the pitch servo, shaft at the hub end"
    for name, (body, holes) in bodies.items():
        assert forearm._overlap(body(c - 0.01), spine) == pytest.approx(0.0, abs=1e-6), f"{name}: body does not pass the spine"
        assert forearm._overlap(body(2 * c).intersect(forearm._box(-99, 99, -1.0, 1.0, -999, 99)), spine) > 0.0, f"{name}: cutout is looser than the sliding clearance"
        for hx, hz in holes:
            hole = forearm._box(hx - 1.0, hx + 1.0, -1.0, 1.0, hz - 1.0, hz + 1.0)
            assert forearm._overlap(hole, spine) == pytest.approx(0.0, abs=1e-6), f"{name}: no hole at ({hx}, {hz})"
        env, spool = items[f"mg996r_{name}"].val(), items[f"spool_{name}"].val()
        assert env.distance(spool) == pytest.approx(P.HORN_GAP, abs=0.01)
        for other, wp in items.items():
            if other in (f"mg996r_{name}", f"spool_{name}", "forearm_spine"):
                continue
            floor = P.CLEARANCE if other.startswith(BAY_PARTS) or name == "wrist_yaw" else 1.0
            assert env.distance(wp.val()) >= floor - 0.01, f"{name} servo to {other}"
            if not other.startswith("mg996r_"):
                assert spool.distance(wp.val()) >= floor, f"{name} spool to {other}"
    # the yaw spool stands on the palmar face, the pitch spool on the dorsal one
    assert items["spool_wrist_yaw"].val().BoundingBox().ymax < 0 < items["spool_wrist_pitch"].val().BoundingBox().ymin
    assert items["spool_wrist_yaw"].val().BoundingBox().ylen == pytest.approx(forearm.wrist_spool_height("wrist_yaw")) == pytest.approx(forearm.wrist_spool_height("wrist_pitch") + P.WRIST_YAW_DRUM_RISE)


def test_wrist_spools_turn_clear_over_the_servo_travel(forearm_cad):
    from cad import wrist_bay

    forearm, _, items = forearm_cad
    axes = {name: forearm.wrist_spool_axis(flip, z) for name, flip, z in forearm.wrist_servos()}
    axes["wrist_yaw"] = tuple(float(v) for v in wrist_bay.yaw_spool()[0])
    assert set(axes) == set(P.WRIST_SERVO_JOINTS)
    for name, (x, y, z) in axes.items():
        j = P.JOINT_BY_NAME[name]
        half = j.ratio * (j.hi - j.lo) / 2
        for a in np.linspace(-half, half, 5):
            turned = items[f"spool_{name}"].rotate((x, y, z), (x, y + 1.0, z), float(a))
            for other, wp in items.items():
                if other != f"spool_{name}" and forearm._bbox_hit(turned, wp):
                    assert forearm._overlap(turned, wp) == pytest.approx(0.0, abs=1e-3), f"{name} spool at {a:.0f} x {other}"


def test_wrist_tendon_path_fits_its_rope_liner_and_crimp(forearm_cad):
    """Decisions L4: the wrist tendons are 0.8 mm rope. A probe the size of the rope, of its
    liner or of its flat crimp must pass every bore, groove and seat on the wrist tendons'
    way, and a probe one size up must not, so no feature is left at the finger tendon's size."""
    import math

    from cad import wrist as W

    forearm, parts, _ = forearm_cad
    wparts = W.all_parts()
    base, ring, mount = wparts["wrist_base"], wparts["wrist_ring"], wparts["wrist_hand_mount"]
    rope, liner = P.WRIST_TENDON_WIRE_DIAMETER, P.WRIST_PTFE_TUBE_OD
    bore = P.WRIST_TENDON_BORE - 0.02  # a rod that just passes the wrist's bare-wire bore, and not the finger's
    assert bore > P.TENDON_BORE
    assert rope > P.TENDON_WIRE_DIAMETER and liner > P.PTFE_TUBE_OD
    assert P.WRIST_TENDON_BORE - rope == pytest.approx(P.TENDON_BORE - P.TENDON_WIRE_DIAMETER)
    assert P.WRIST_SINGLE_GROOVE_W - rope == pytest.approx(P.SERVO_SPOOL_GROOVE_W - P.TENDON_WIRE_DIAMETER)
    assert P.WRIST_SPOOL_GROOVE_W >= 2 * rope + 0.20, "wrist spools must hold two side-by-side 0.8 mm turns with clearance"
    assert P.WRIST_PTFE_BORE == pytest.approx(liner + P.PTFE_BORE - P.PTFE_TUBE_OD)
    assert P.WRIST_YAW_NOTCH_W > P.WRIST_PTFE_BORE  # the yaw liner passes the spine notch

    def hit(part, probe) -> float:
        return W._overlap(part, probe)

    def rod(d: float, x: float, y: float, z0: float, z1: float):
        return W._zcyl(d / 2, z0, z1, x, y)

    # Wrist base: every liner hole lies along its rope's lean and takes the 3 mm liner, and each eyelet takes the
    # rope above it (decisions M22: the ropes lean on their way down the forearm, so their holes do).
    from cad import wrist_bay

    runs = {name: r.runs()[0] for name, r in wrist_bay.ropes().items()}
    assert set(runs) == {"P+", "P-", "Y+", "Y-"}
    for name, run in runs.items():
        assert hit(base, W._along(run, liner / 2, W.BASE_Z0, W.BASE_Z1)) == pytest.approx(0.0, abs=1e-6), f"{name}: its liner does not pass the flange along the rope"
        assert hit(base, W._along(run, (P.WRIST_PTFE_BORE + 0.2) / 2, W.BASE_Z0, W.BASE_Z1)) > 0.0
        start = run[0]
        lean = math.degrees(math.acos(abs((run[1] - run[0])[2]) / float(np.linalg.norm(run[1] - run[0]))))
        assert 0.5 < lean < 6.0 and wrist_bay.base_holes()[name][1] == pytest.approx(lean)
        assert hit(base, rod(liner, float(start[0]), float(start[1]), W.BASE_Z0, W.BASE_Z1)) > 0.0, f"{name}: its hole still stands square under its start"
    for (x, y), name in zip(W.yaw_eyelet_xy(), ("Y+", "Y-")):
        assert runs[name][0][:2] == pytest.approx((x, y)), "the yaw rope starts at its eyelet"
        assert hit(base, W._along(runs[name], liner / 2, -P.WRIST_YAW_LUG_R, -0.01)) == pytest.approx(0.0, abs=1e-6), "liner inside the lug"
        assert hit(base, rod(bore, x, y, 0.0, P.WRIST_YAW_LUG_R)) == pytest.approx(0.0, abs=1e-6), "eyelet throat"
    for (x, y), name in zip(W.pitch_anchor_xy(), ("P+", "P-")):
        assert runs[name][0][:2] == pytest.approx((x, y)), "the pitch rope starts where it leaves its sector"

    # Hand mount: rope through each deep ear, and stacked 4.0 x 1.0..1.15 mm backing washer pair + real >= 2.20 mm #2 crimp + 0.50 mm stub in its Ø4.2 x 3.9 mm counterbore (0.0000 mm^3 clash against mount, palm, and thumb_base, even at 1.15 mm max accepted pair thickness; OPUS-R5-3).
    from cad import palm as PL
    from cad import thumb as TH

    palm_part, thumb_base = PL.palm(), TH.thumb_base()
    wide, thick = P.WRIST_FERRULE_SEAT
    top, depth = P.WRIST_TO_PALM, P.WRIST_FERRULE_SEAT_DEPTH
    w_od, w_t = P.WRIST_WASHER_OD, P.WRIST_WASHER_T
    assert P.WRIST_MOUNT_T + P.WRIST_YAW_EAR_DROP - depth >= P.MIN_WALL
    assert depth - w_t >= 2.90 - 1e-6, "OPUS-R5-3: ear counterbore lacks >= 2.90 mm headroom for nominal 1.00 mm (or 1.15 mm max accepted) washer stack + 2.20 mm crimp + 0.50 mm stub"
    for w_stack_t in (w_t, 1.15):
        z_w_top = top - depth + w_stack_t
        for x, y in W.yaw_anchor_xy():
            if w_stack_t == w_t:
                assert hit(mount, rod(bore, x, y, W.EAR_Z0, top)) == pytest.approx(0.0, abs=1e-6)
                assert hit(mount, rod(P.WRIST_TENDON_BORE + 0.2, x, y, W.EAR_Z0, top - depth)) > 0.0
            washer = W._zcyl(w_od / 2 - 0.01, top - depth + 0.01, z_w_top, x, y)
            assert hit(mount, washer) == pytest.approx(0.0, abs=1e-6), f"backing washer pair ({w_stack_t} mm) in ear counterbore"
            crimp = W._box(x - thick / 2 + 0.01, x + thick / 2 - 0.01, y - wide / 2 + 0.01, y + wide / 2 - 0.01, z_w_top + 0.01, z_w_top + 2.20)
            stub = W._zcyl(P.WRIST_TENDON_WIRE_DIAMETER / 2, z_w_top + 2.20, z_w_top + 2.70, x, y)
            crimp_hw = crimp.union(stub)
            assert hit(mount, crimp_hw) == pytest.approx(0.0, abs=1e-6), f"2.20+0.50 mm crimp+stub on {w_stack_t} mm washer pair clashes with mount"
            assert hit(palm_part, crimp_hw) == pytest.approx(0.0, abs=1e-6), f"OPUS-R5-3: 2.20+0.50 mm crimp+stub on {w_stack_t} mm washer pair clashes with palm"
            assert hit(thumb_base, crimp_hw) == pytest.approx(0.0, abs=1e-6), f"OPUS-R5-3: 2.20+0.50 mm crimp+stub on {w_stack_t} mm washer pair clashes with thumb_base"
            if w_stack_t == w_t:
                assert hit(mount, washer.translate((0, 0, -0.5))) > 0.0  # the counterbore is blind

    # Ring: the rope lies in each sector's groove over the whole wrap, and passes the anchor lug.
    a0, a_anchor, a1 = P.WRIST_SECTOR_DEG
    xc, r = P.WRIST_PITCH_ANCHOR_X, W.SECTOR_R
    for s in (1, -1):
        def band(d: float):
            outer = W._seg("x", r + d / 2, xc - d / 2 + 0.01, xc + d / 2 - 0.01)
            inner = W._seg("x", r - d / 2 + 0.01, xc - d, xc + d)
            return outer.cut(inner).intersect(W._wedge(a0, a_anchor, s, xc - d, xc + d))

        assert hit(ring, band(rope)) == pytest.approx(0.0, abs=1e-6), "rope in the sector groove"
        assert hit(ring, band(rope + 0.4)) > 0.0  # the floor is at the rope's radius: the arm is the sector's
        t = math.radians(a_anchor)
        tangent = (0.0, -s * math.sin(t), math.cos(t))
        end = r * math.tan(math.radians(a1 - a_anchor))
        import cadquery as cq

        plane = cq.Plane(origin=(xc, s * r * math.cos(t), r * math.sin(t)), xDir=(1, 0, 0), normal=tangent)
        assert hit(ring, cq.Workplane(plane).circle(bore / 2).extrude(end)) == pytest.approx(0.0, abs=1e-6)
        washer_r = cq.Workplane(plane).workplane(offset=end - P.SPOOL_SEAT_DEPTH + 0.01).circle(w_od / 2 - 0.01).extrude(w_t)
        assert hit(ring, washer_r) == pytest.approx(0.0, abs=1e-6), "backing washer on ring lug flat face"
        flat = cq.Workplane(plane).workplane(offset=end - P.SPOOL_SEAT_DEPTH + w_t + 0.01).rect(wide - 0.02, thick - 0.02)
        assert hit(ring, flat.extrude(P.SPOOL_SEAT_DEPTH)) == pytest.approx(0.0, abs=1e-6), "crimp above washer on ring lug"

    # Spools: the rope lies on each groove's pitch circle, and the backing washer + flat crimp fit the bay.
    for name in P.WRIST_SERVO_JOINTS:
        spool, pcr = parts[f"{name}_spool"], P.WRIST_SPOOL_PCD[name] / 2
        for zc in forearm.wrist_spool_groove_z(name):
            def turn(d: float):
                return W._zcyl(pcr + d / 2 + 2.0, zc - d / 2 + 0.01, zc + d / 2 - 0.01).cut(W._zcyl(pcr - d / 2 + 0.01, zc - d, zc + d))

            assert hit(spool, turn(rope)) == pytest.approx(0.0, abs=1e-6), f"{name}: rope in the spool groove"
            assert hit(spool, turn(rope + 0.4)) > 0.0
        for k, zc in enumerate(forearm.wrist_spool_groove_z(name)):
            anc = forearm.wrist_spool_anchors(name)[k]
            a, b = cq.Vector(*anc["entry"]), cq.Vector(*anc["seat"])
            d = (b - a).normalized()
            lead = cq.Workplane("XY").add(cq.Solid.makeCylinder(bore / 2, (b - a).Length, a, d))
            assert hit(spool, lead) == pytest.approx(0.0, abs=1e-6), f"{name}: chordal anchor bore {k}"
            ux, uy = anc["u_xy"]
            wpl = cq.Plane(origin=(b.x, b.y, b.z), xDir=(-uy, ux, 0.0), normal=(d.x, d.y, d.z))
            washer_s = cq.Workplane(wpl).workplane(offset=0.01).circle(w_od / 2 - 0.01).extrude(w_t - 0.01)
            assert hit(spool, washer_s) == pytest.approx(0.0, abs=1e-6), f"{name}: perpendicular backing washer pocket {k}"
            crimp_s = cq.Workplane(wpl).workplane(offset=w_t + 0.02).rect(wide - 0.04, thick - 0.04).extrude(2.2)
            assert hit(spool, crimp_s) == pytest.approx(0.0, abs=1e-6), f"{name}: crimp seated on perpendicular washer {k}"
            x_clear = w_t + (w_od / 2) * abs(d.z) + 0.05
            plane = cq.Plane(origin=(b.x, b.y, anc["z_floor"]), xDir=(ux, uy, 0.0), normal=(0.0, 0.0, 1.0))
            flat = cq.Workplane(plane).center(x_clear + P.SPOOL_SEAT_DEPTH / 2, 0.0).rect(P.SPOOL_SEAT_DEPTH - 0.02, wide - 0.02).extrude(10.0)
            assert hit(spool, flat) == pytest.approx(0.0, abs=1e-6), f"{name}: open-top crimp seat & insertion {k}"

    # The wider sector lug still clears the hand mount at every corner of pitch and yaw.
    j16, j17 = P.JOINT_BY_NAME["wrist_pitch"], P.JOINT_BY_NAME["wrist_yaw"]
    for pitch in (j16.lo, 0.0, j16.hi):
        for yaw in (j17.lo, 0.0, j17.hi):
            gap = W.pose_ring(ring, pitch).val().distance(W.pose_hand(mount, pitch, yaw).val())
            assert gap >= 2 * P.CLEARANCE, f"ring to hand mount {gap:.2f} mm at pitch {pitch:+.0f} yaw {yaw:+.0f}"


def test_the_docs_say_where_a_yaw_rope_meets_its_eyelet_lug():
    """Review 2026-12-02, C21: nothing at the eyelet turns a yaw rope. Past some pitch the rope bends over the lug's
    edge, below J16's limit; the lug's 4 mm radius caps any flare at about 32 degrees, so the cure is a redesign and the
    owner's. Until then the assembly guide and decisions M13 quote the angle the solid gives, so neither claims more."""
    from cad import wrist as W

    deg = W.yaw_rope_contact_deg()
    j16 = P.JOINT_BY_NAME["wrist_pitch"]
    assert 0 < deg < j16.hi  # the defect stands; when a redesign clears it, rewrite this test and both sentences
    # Neon re-check 2026-12-02, hand1-hardware-2 R2-1 + NEON-R5-2: deepened EAR_Z0 = 20.0 mm shifts full-yaw
    # lug contact down to ~7.4 deg, so the safe full-yaw pitch limit tightens from ±8° to ±7°.
    worst, _yaw = W.yaw_rope_contact_worst_deg()
    assert 7.0 < worst < 8.0 and all(W.yaw_rope_contact_deg(y) > 25.0 for y in (-5.0, 5.0))
    docs = ROOT / "docs"
    guide = (docs / "assembly.md").read_text()
    assert f"from about {deg:.0f}° of pitch either way" in guide and f"from about {worst:.0f}° of pitch" in guide
    assert "yaw inside ±5° and pitch inside ±25°, or with pitch inside ±7°" in guide
    m13 = next(ln for ln in (docs / "decisions.md").read_text().splitlines() if ln.startswith("| M13 |"))
    assert f"From about {deg:.0f}° of pitch either way" in m13 and f"from about {worst:.0f}° at full yaw" in m13


def test_gimbal_clears_at_every_corner_pose():
    """Base, ring, hand mount, palm and thumb base at every corner of J16 x J17: covers
    the pitch sectors, the yaw eyelet lugs and the hand-mount ears with both axes moved."""
    from cad import wrist
    from cad.palm import palm
    from cad.thumb import thumb_base

    assert wrist.pose_check({"palm": palm(), "thumb_base": thumb_base()}) == pytest.approx(0.0, abs=1e-6)
