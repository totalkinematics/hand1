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
        assert gap >= designed - 0.01, f"{parent} -> {child}: {gap:.3f} mm"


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
    assert set(forearm.fixed_items(parts)) == {"roll_base", "mg996r", "psu"}  # what clash_check holds still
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


def test_wrist_servos_fit_their_slots(forearm_cad):
    """Each wrist MG996R drops through its spine cutout with the sliding clearance, its
    four tab holes line up with through holes in the spine, and it keeps 1 mm from the
    shells and its neighbours."""
    forearm, parts, items = forearm_cad
    s, c = P.MG996R, P.CLEARANCE
    spine = parts["forearm_spine"]
    servos = forearm.wrist_servos()
    assert [n for n, _, _ in servos] == [j.name for j in P.JOINTS if j.servo == "MG996R" and j.name != "forearm_roll"]
    assert s.hole_spacing / 2 > s.length / 2 + c + P.M3_CLEAR / 2  # the holes clear the cutout
    assert s.hole_spacing / 2 + P.M3_CLEAR / 2 < s.tab_span / 2  # and sit inside the tabs
    for name, flip, z in servos:
        xc = -flip * P.WRIST_SERVO_X
        y0 = P.SPINE_THICKNESS / 2 - s.tab_height
        grown = forearm._box(
            xc - s.length / 2 - c + 0.01, xc + s.length / 2 + c - 0.01, y0, y0 + s.height,
            z - s.width / 2 - c + 0.01, z + s.width / 2 + c - 0.01,
        )  # fmt: skip
        assert forearm._overlap(grown, spine) == pytest.approx(0.0, abs=1e-6), f"{name}: body does not pass the spine"
        tight = forearm._box(xc - s.length / 2 - 2 * c, xc + s.length / 2 + 2 * c, -1.0, 1.0, z - 1.0, z + 1.0)
        assert forearm._overlap(tight, spine) > 0.0, f"{name}: cutout is looser than the sliding clearance"
        for d in (1, -1):
            for e in (1, -1):
                hx, hz = xc + d * s.hole_spacing / 2, z + e * P.MG996R_HOLE_PITCH_W / 2
                hole = forearm._box(hx - 1.0, hx + 1.0, -1.0, 1.0, hz - 1.0, hz + 1.0)
                assert forearm._overlap(hole, spine) == pytest.approx(0.0, abs=1e-6), f"{name}: no hole at ({hx}, {hz})"
        env, spool = items[f"mg996r_{name}"].val(), items[f"spool_{name}"].val()
        assert env.distance(spool) == pytest.approx(P.HORN_GAP, abs=0.01)
        for other, wp in items.items():
            if other in (f"mg996r_{name}", f"spool_{name}", "forearm_spine"):
                continue
            floor = P.HORN_GAP if other.startswith("spool_wrist") else 1.0
            assert env.distance(wp.val()) >= floor - 0.01, f"{name} servo to {other}"
            if not other.startswith("mg996r_"):
                assert spool.distance(wp.val()) >= 1.0, f"{name} spool to {other}"


def test_wrist_spools_turn_clear_over_the_servo_travel(forearm_cad):
    forearm, _, items = forearm_cad
    for name, flip, z in forearm.wrist_servos():
        j = P.JOINT_BY_NAME[name]
        half = j.ratio * (j.hi - j.lo) / 2
        x, y, _ = forearm.wrist_spool_axis(flip, z)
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
    assert P.WRIST_SPOOL_GROOVE_W - rope == pytest.approx(P.SERVO_SPOOL_GROOVE_W - P.TENDON_WIRE_DIAMETER)
    assert P.WRIST_PTFE_BORE == pytest.approx(liner + P.PTFE_BORE - P.PTFE_TUBE_OD)
    assert P.WRIST_YAW_NOTCH_W > P.WRIST_PTFE_BORE  # the yaw liner passes the spine notch

    def hit(part, probe) -> float:
        return W._overlap(part, probe)

    def rod(d: float, x: float, y: float, z0: float, z1: float):
        return W._zcyl(d / 2, z0, z1, x, y)

    # Wrist base: every liner hole takes the 3 mm liner, and each eyelet takes the rope above it.
    for x, y in W.pitch_anchor_xy() + W.yaw_eyelet_xy():
        assert hit(base, rod(liner, x, y, W.BASE_Z0, W.BASE_Z1)) == pytest.approx(0.0, abs=1e-6), f"liner hole at ({x}, {y:.1f})"
        assert hit(base, rod(P.WRIST_PTFE_BORE + 0.2, x, y, W.BASE_Z0, W.BASE_Z1)) > 0.0
    for x, y in W.yaw_eyelet_xy():
        assert hit(base, rod(liner, x, y, -P.WRIST_YAW_LUG_R, 0.0)) == pytest.approx(0.0, abs=1e-6), "liner inside the lug"
        assert hit(base, rod(bore, x, y, 0.0, P.WRIST_YAW_LUG_R)) == pytest.approx(0.0, abs=1e-6), "eyelet throat"

    # Hand mount: rope through each ear, and the flat crimp in its slot with a floor left under it.
    wide, thick = P.WRIST_FERRULE_SEAT
    top, depth = P.WRIST_TO_PALM, P.WRIST_FERRULE_SEAT_DEPTH
    assert P.WRIST_MOUNT_T - depth >= 1.5
    for x, y in W.yaw_anchor_xy():
        assert hit(mount, rod(bore, x, y, W.MOUNT_Z0, top)) == pytest.approx(0.0, abs=1e-6)
        assert hit(mount, rod(P.WRIST_TENDON_BORE + 0.2, x, y, W.MOUNT_Z0, top - depth)) > 0.0
        crimp = W._box(x - thick / 2 + 0.01, x + thick / 2 - 0.01, y - wide / 2 + 0.01, y + wide / 2 - 0.01, top - depth + 0.01, top)
        assert hit(mount, crimp) == pytest.approx(0.0, abs=1e-6), "crimp slot in the ear"
        assert hit(mount, crimp.translate((0, 0, -0.5))) > 0.0  # the slot is blind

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
        flat = cq.Workplane(plane).workplane(offset=end - P.SPOOL_SEAT_DEPTH + 0.01).rect(wide - 0.02, thick - 0.02)
        assert hit(ring, flat.extrude(P.SPOOL_SEAT_DEPTH)) == pytest.approx(0.0, abs=1e-6), "crimp slot in the lug"

    # Spools: the rope lies on each groove's pitch circle, and the flat crimp fits its slot.
    for name in P.WRIST_SERVO_JOINTS:
        spool, pcr = parts[f"{name}_spool"], P.WRIST_SPOOL_PCD[name] / 2
        for zc in forearm.wrist_spool_groove_z():
            def turn(d: float):
                return W._zcyl(pcr + d / 2 + 2.0, zc - d / 2 + 0.01, zc + d / 2 - 0.01).cut(W._zcyl(pcr - d / 2 + 0.01, zc - d, zc + d))

            assert hit(spool, turn(rope)) == pytest.approx(0.0, abs=1e-6), f"{name}: rope in the spool groove"
            assert hit(spool, turn(rope + 0.4)) > 0.0
        for k, zc in enumerate(forearm.wrist_spool_groove_z()):
            r_groove = pcr - rope / 2
            flat = W._box(r_groove - P.SPOOL_SEAT_DEPTH + 0.01, r_groove, -wide / 2 + 0.01, wide / 2 - 0.01, zc - thick / 2 + 0.01, zc + thick / 2 - 0.01)
            assert hit(spool, flat.rotate((0, 0, 0), (0, 0, 1), 90.0 + 180.0 * k)) == pytest.approx(0.0, abs=1e-6), f"{name}: crimp slot {k}"

    # The wider sector lug still clears the hand mount at every corner of pitch and yaw.
    j16, j17 = P.JOINT_BY_NAME["wrist_pitch"], P.JOINT_BY_NAME["wrist_yaw"]
    for pitch in (j16.lo, 0.0, j16.hi):
        for yaw in (j17.lo, 0.0, j17.hi):
            gap = W.pose_ring(ring, pitch).val().distance(W.pose_hand(mount, pitch, yaw).val())
            assert gap >= 2 * P.CLEARANCE, f"ring to hand mount {gap:.2f} mm at pitch {pitch:+.0f} yaw {yaw:+.0f}"


def test_gimbal_clears_at_every_corner_pose():
    """Base, ring, hand mount, palm and thumb base at every corner of J16 x J17: covers
    the pitch sectors, the yaw eyelet lugs and the hand-mount ears with both axes moved."""
    from cad import wrist
    from cad.palm import palm
    from cad.thumb import thumb_base

    assert wrist.pose_check({"palm": palm(), "thumb_base": thumb_base()}) == pytest.approx(0.0, abs=1e-6)
