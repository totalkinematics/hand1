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
        assert gap >= P.CLEARANCE - 0.01, f"{parent} -> {child}: {gap:.3f} mm"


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
