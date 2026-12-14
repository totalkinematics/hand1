"""Acceptance checks 7.1 and 7.2 (docs/spec.md): CAD export and watertight meshes.

No hardware needed. The export test runs cad/build_all.py headless into a temporary
folder and compares the result with the committed stl/, so a CAD change without a
re-export fails here.
"""

from __future__ import annotations

import collections
import csv
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path

import cadquery as cq
import numpy as np
from cadquery.occ_impl.geom import BoundBox
import pytest
import trimesh

from cad import build_all
from cad import parameters as P
from cad.fingers import FINGER_JOINTS
from cad.palm import mcp_point

ROOT = Path(__file__).resolve().parents[1]
STL_DIR = ROOT / "stl"
STL_FILES = sorted(STL_DIR.rglob("*.stl"))
BBOX_KEYS = ("bbox_x", "bbox_y", "bbox_z")


def read_manifest(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def extents(rel: str) -> np.ndarray:
    return trimesh.load(STL_DIR / rel, force="mesh").extents


def _step_dir(stl_out: Path) -> Path:
    """Where the fresh export's STEP files go: beside its STLs, so the STL folder holds only STLs."""
    return stl_out.parent / f"{stl_out.name}_step"


@pytest.fixture(scope="module")
def fresh_export(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[dict[str, str]]]:
    out = tmp_path_factory.mktemp("stl")
    subprocess.run(
        [sys.executable, str(ROOT / "cad" / "build_all.py"), "--out", str(out), "--step-out", str(_step_dir(out))],
        cwd=ROOT,
        check=True,
        timeout=900,
        capture_output=True,
    )
    return out, read_manifest(out / "manifest.csv")


# --- 7.1 CAD generation and export -------------------------------------------------
def test_build_all_exports_every_part(fresh_export):
    out, manifest = fresh_export
    assert manifest, "build_all wrote an empty manifest"
    assert {r["group"] for r in manifest} == set(build_all.GROUPS)
    for row in manifest:
        assert (out / row["file"]).stat().st_size > 84, f"{row['file']} is empty"
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*.stl")) == sorted(r["file"] for r in manifest)


def test_committed_stls_match_cad(fresh_export):
    _, fresh = fresh_export
    committed = read_manifest(STL_DIR / "manifest.csv")
    assert [r["file"] for r in fresh] == [r["file"] for r in committed], "stl/ is stale: rerun cad/build_all.py"
    assert sorted(r["file"] for r in committed) == sorted(p.relative_to(STL_DIR).as_posix() for p in STL_FILES)
    for a, b in zip(fresh, committed):
        assert a["qty"] == b["qty"], a["file"]
        for k in BBOX_KEYS:
            assert float(a[k]) == pytest.approx(float(b[k]), abs=0.01), f"{a['file']} {k}: rerun cad/build_all.py"
        assert float(a["volume_mm3"]) == pytest.approx(float(b["volume_mm3"]), abs=1.0), a["file"]


def test_every_committed_stl_and_manifest_matches_fresh_export(fresh_export):
    """HAND1-CAD-BOM-GUIDE-12: every committed file under stl/ (all STLs + manifest.csv,
    with no REDRAWN exclusions) must match a fresh cad/build_all.py export byte-for-byte."""
    import hashlib

    out, _ = fresh_export
    here = sorted(p.relative_to(STL_DIR).as_posix() for p in STL_DIR.rglob("*") if p.is_file())
    fresh = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert here == fresh, "stl/ file list differs from fresh cad/build_all.py export"
    assert "manifest.csv" in here and sum(n.endswith(".stl") for n in here) == len(STL_FILES) >= 54
    for name in here:
        want = hashlib.sha256((out / name).read_bytes()).hexdigest()
        got = hashlib.sha256((STL_DIR / name).read_bytes()).hexdigest()
        assert got == want, f"stl/{name} differs from fresh cad/build_all.py export: rerun cad/build_all.py"


def test_every_cut_removes_material(monkeypatch):
    """A cutter placed off its part removes nothing and leaves a hole out silently."""
    original = cq.Workplane.cut
    noop: collections.Counter[str] = collections.Counter()
    marker = f"{os.sep}cad{os.sep}"

    def vol(wp: cq.Workplane) -> float:
        return sum(s.Volume() for s in wp.solids().vals())

    def checked(self, other, *args, **kwargs):
        out = original(self, other, *args, **kwargs)
        if abs(vol(self) - vol(out)) < 1e-6:
            frames = [f for f in traceback.extract_stack()[:-1] if marker in f.filename]
            where = f"{Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else "?"
            noop[where] += 1
        return out

    monkeypatch.setattr(cq.Workplane, "cut", checked)
    from cad import fingers, forearm, palm, thumb, wrist

    for mod in (fingers, palm, thumb, wrist, forearm):
        mod.all_parts()
    assert not noop, f"cuts that remove no material (file:line -> count): {dict(noop)}"


# --- 7.2 Watertight meshes, bounding boxes ------------------------------------------
def test_stl_folder_is_populated():
    assert len(STL_FILES) >= 30


@pytest.mark.parametrize("path", STL_FILES, ids=lambda p: p.stem)
def test_stl_is_watertight_and_manifold(path: Path):
    mesh = trimesh.load(path, force="mesh")
    edges = mesh.edges_sorted
    shared_twice = trimesh.grouping.group_rows(edges, require_count=2)
    assert mesh.is_watertight
    assert mesh.is_winding_consistent
    assert len(shared_twice) * 2 == len(edges), "non-manifold edges"
    assert mesh.volume > 0


def test_stl_bbox_matches_manifest_and_fits_bed():
    for row in read_manifest(STL_DIR / "manifest.csv"):
        ext = extents(row["file"])
        expect = [float(row[k]) for k in BBOX_KEYS]
        assert np.allclose(ext, expect, atol=0.1), f"{row['file']}: mesh {ext} vs CAD {expect}"
        assert build_all.fits_bed(tuple(ext)), f"{row['file']} does not fit {P.PRINT_BED}"


def test_key_dimensions_match_parameters():
    palm = extents("palm/palm.stl")
    assert palm[0] == pytest.approx(P.PALM_WIDTH, abs=0.1)
    assert palm[1] == pytest.approx(P.PALM_THICKNESS, abs=0.1)
    assert palm[2] == pytest.approx(P.PALM_LENGTH, abs=0.5)
    ring = extents("wrist/wrist_ring.stl")
    assert ring[0] == pytest.approx(P.WRIST_GIMBAL_OD, abs=0.1)
    assert ring[1] == pytest.approx(P.WRIST_GIMBAL_OD, abs=0.1)
    assert P.FOREARM_SHELL_LENGTH == pytest.approx(P.FOREARM_LENGTH + P.FOREARM_WRIST_BAY + P.FOREARM_ATTIC) == pytest.approx(247.0)  # decisions L2, M21, M22
    for side in ("dorsal", "palmar"):  # each shell in two lengths, which overlap in a half lap
        wrist, hub = (extents(f"forearm/forearm_shell_{side}_{end}.stl") for end in ("wrist", "hub"))
        assert wrist[2] + hub[2] == pytest.approx(P.FOREARM_SHELL_LENGTH + P.FOREARM_SHELL_LAP - 2 * P.FOREARM_SHELL_LAP_FIT, abs=0.1)
        assert max(wrist[2], hub[2]) <= min(P.PRINT_BED[:2])
        for shell in (wrist, hub):
            assert shell[1] == pytest.approx(P.FOREARM_DIAMETER / 2 - P.SPINE_THICKNESS / 2, abs=0.1)
    base = extents("forearm/roll_base.stl")
    assert base[0] == pytest.approx(P.FOREARM_BASE_DIAMETER, abs=0.1)
    assert base[2] == pytest.approx(P.FOREARM_BASE_LENGTH - P.ROLL_BASE_RIM_DROP, abs=0.1)


@pytest.mark.parametrize("finger", [*P.FINGER_NAMES, "thumb"])
def test_phalanx_lengths_match_parameters(finger: str):
    """Joint-to-joint length = mesh length minus the tongue behind the proximal axis
    and what stands past the distal axis: the cheek boss, or on the first phalanx the
    coupler ear's lobe round pivot A (decisions M5)."""
    from cad import coupler

    names = ("metacarpal", "proximal", "distal") if finger == "thumb" else ("proximal", "intermediate", "distal")
    for i, name in enumerate(names):
        z = extents(f"{finger}/{finger}_{name}.stl")[2]
        behind = FINGER_JOINTS[i].tongue_r
        past = FINGER_JOINTS[i + 1].tongue_r if i + 1 < len(names) else 0.0
        if i == 0:
            past = max(past, coupler.linkage(finger).a0[1] + coupler.R_EYE)
        assert z - behind - past == pytest.approx(P.FINGER_LENGTHS[finger][i], abs=0.1), f"{finger}_{name}"


def test_hand_length_is_190_mm():
    """Spec 4.1, decisions M9: palm proximal face to middle fingertip."""
    tip = mcp_point("middle")[2] + sum(P.MIDDLE_LENGTHS)
    assert tip - P.WRIST_TO_PALM == pytest.approx(190.0, abs=0.01)


def test_thumb_gears_mesh_without_interference():
    from cad import thumb

    assert P.THUMB_GEAR_RATIO == pytest.approx(1.5)
    assert P.THUMB_GEAR_CENTRES == pytest.approx(16.0)
    assert thumb.mesh_interference() == pytest.approx(0.0, abs=1e-6)


# --- Parts that are being printed (decisions M22) ------------------------------------
LOCKED_FOLDERS = ("index", "middle", "ring", "pinky", "thumb")  # locked distal phalanges, couplers, pads and thumb_rotor (anchored phalanges, knuckles, thumb_pinion and thumb_base are in REDRAWN)
# palm_cover stays byte-identical to main; the 34 updated STLs (including palm & thumb_base for
# NEON-R16-1 counterbored M3 seats, forearm/roll_base for NEON-R16-2/3 lowered rim & 45/135/225/315 deg
# bench mount pattern, the 14 hand-end anchored parts with stepped 0.80 mm anchor throats,
# thumb/thumb_pinion.stl, the 4 forearm shells with widened 43 x 27 mm MG90S windows,
# wrist/wrist_ring.stl, and wrist/wrist_hand_mount.stl) are explicitly listed in REDRAWN
# (with reprint notices in README.md and docs/assembly.md section 1).
UNTOUCHED = ("palm/palm_cover.stl",)


def _locked(names, *, redrawn: tuple[str, ...] = ()) -> list[str]:
    return sorted(
        n for n in names
        if (n.split("/")[0] in LOCKED_FOLDERS or "coupler" in n or "pad" in n or n in UNTOUCHED)
        and n not in redrawn
    )


def _main_ref() -> str:
    """Resolve the branch-lock ref: prefer local 'main', fall back to 'origin/main',
    and fail explicitly (never silently skip) if neither exists (OPUS-R18-3)."""
    for ref in ("main", "origin/main"):
        if subprocess.run(["git", "rev-parse", "--verify", "-q", ref], cwd=ROOT, capture_output=True, timeout=30).returncode == 0:
            return ref
    pytest.fail("branch lock needs main: run `git fetch origin main:main`")


def _on_main(path: str) -> bytes:
    ref = _main_ref()
    return subprocess.run(["git", "show", f"{ref}:stl/{path}"], cwd=ROOT, check=True, capture_output=True, timeout=60).stdout


def test_finger_thumb_coupler_and_pad_stls_are_byte_identical_to_main(fresh_export):
    """Every locked finger, thumb, coupler, pad, and palm_cover STL (16 unchanged
    finger/thumb/coupler/pad parts — 5 distal phalanges, 5 couplers, 5 pads, thumb_rotor —
    plus UNTOUCHED palm_cover; excluding explicitly REDRAWN hand-end anchored parts,
    thumb_pinion, thumb_base, and palm) must remain byte-identical to main. Both the committed
    files and what cad/build_all.py writes now are held to main."""
    import hashlib

    ref = _main_ref()
    listed = subprocess.run(["git", "ls-tree", "-r", "--name-only", ref, "stl"], cwd=ROOT, check=True, capture_output=True, text=True, timeout=60).stdout.split()
    main_stls = {n.removeprefix("stl/") for n in listed if n.endswith(".stl")}
    pre_audit_main = any(old in main_stls for old in REPLACED_ON_MAIN)
    active_redrawn = REDRAWN if pre_audit_main else ()
    on_main = _locked(main_stls, redrawn=active_redrawn)
    here = _locked((p.relative_to(ROOT / "stl").as_posix() for p in (ROOT / "stl").rglob("*.stl")), redrawn=active_redrawn)
    out, _ = fresh_export
    fresh = _locked((p.relative_to(out).as_posix() for p in out.rglob("*.stl")), redrawn=active_redrawn)
    assert on_main == here == fresh, "a locked part was added, removed or renamed"
    # Pre-audit main (ef18ba1): 16 unchanged finger/thumb/coupler/pad STLs + UNTOUCHED (palm_cover).
    # Post-merge main (already carries Audit 2026-12-07 STLs): ALL 32 finger/thumb/coupler/pad STLs + UNTOUCHED.
    want_locked = (16 if pre_audit_main else 32) + len(UNTOUCHED)
    assert len(on_main) == want_locked and sum(1 for n in on_main if "coupler" in n) == 5 and sum(1 for n in on_main if "pad" in n) == 5
    for name in on_main:
        want = hashlib.sha256(_on_main(name)).hexdigest()
        assert hashlib.sha256((ROOT / "stl" / name).read_bytes()).hexdigest() == want, f"stl/{name} differs from main"
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == want, f"cad/build_all.py no longer writes main's {name}"


# --- Branch lock vs main (decisions E9 / Audit 2026-12-07) -----------------------------
# Files under stl/ this branch intentionally redraws relative to main (all other 21 STLs —
# 5 distal phalanges, 5 couplers, 5 TPU pads, palm_cover, thumb_rotor, roll_hub, roll_coil_floor,
# and 2 wrist sheaves — stay byte-identical to main; test_every_committed_stl_and_manifest_matches_fresh_export
# checks ALL 55 STLs + manifest.csv against fresh cad/build_all.py with zero exclusions; relative
# to a pre-audit main the staleness guard below fails if any REDRAWN entry already matches main,
# and once main has merged Audit 2026-12-07 active_redrawn collapses to () so all 55 STLs + manifest
# are locked to main with zero exclusions).
# - Audit 2026-12-07 R2–R17: wrist_pitch_spool, wrist_yaw_spool, wrist_ring, wrist_hand_mount,
#   YZ-mirrored servo_spool_cw / servo_spool_ccw (replacing legacy servo_spool.stl), the 4 forearm
#   shells, thumb_pinion, the 14 hand-end anchored phalanges and knuckle blocks, the wrist bay
#   brackets/forks/spine/wrist_base, palm & thumb_base (NEON-R16-1 counterbored M3 x 16 seats at
#   x = 37.2 mm + 1.0 mm palm cavity wall boss), and roll_base (NEON-R16-2 lowered rim by 2.0 mm +
#   NEON-R16-3 45/135/225/315 deg square M4 bench mount pattern clear of ledges); manifest.csv
REDRAWN: tuple[str, ...] = (
    "forearm/forearm_shell_dorsal_hub.stl",
    "forearm/forearm_shell_dorsal_wrist.stl",
    "forearm/forearm_shell_palmar_hub.stl",
    "forearm/forearm_shell_palmar_wrist.stl",
    "forearm/forearm_spine.stl",
    "forearm/roll_base.stl",
    "forearm/servo_spool_cw.stl",
    "forearm/servo_spool_ccw.stl",
    "forearm/wrist_fork_dorsal.stl",
    "forearm/wrist_fork_palmar.stl",
    "forearm/wrist_pitch_spool.stl",
    "forearm/wrist_yaw_bracket_radial.stl",
    "forearm/wrist_yaw_bracket_ulnar.stl",
    "forearm/wrist_yaw_spool.stl",
    "index/index_intermediate.stl",
    "index/index_proximal.stl",
    "index/knuckle_index.stl",
    "middle/knuckle_middle.stl",
    "middle/middle_intermediate.stl",
    "middle/middle_proximal.stl",
    "palm/palm.stl",
    "pinky/knuckle_pinky.stl",
    "pinky/pinky_intermediate.stl",
    "pinky/pinky_proximal.stl",
    "ring/knuckle_ring.stl",
    "ring/ring_intermediate.stl",
    "ring/ring_proximal.stl",
    "thumb/thumb_base.stl",
    "thumb/thumb_metacarpal.stl",
    "thumb/thumb_pinion.stl",
    "thumb/thumb_proximal.stl",
    "wrist/wrist_base.stl",
    "wrist/wrist_hand_mount.stl",
    "wrist/wrist_ring.stl",
    "manifest.csv",
)
REPLACED_ON_MAIN: tuple[str, ...] = ("forearm/servo_spool.stl",)


def test_every_stl_and_the_manifest_are_byte_identical_to_main(fresh_export):
    """Every file under stl/ not listed in REDRAWN (or REPLACED_ON_MAIN) keeps main's exact bytes
    (none added, removed, or silently drifted). Both committed files and fresh cad/build_all.py output
    are held to main."""
    import hashlib

    ref = _main_ref()
    listed = subprocess.run(["git", "ls-tree", "-r", "--name-only", ref, "stl"], cwd=ROOT, check=True, capture_output=True, text=True, timeout=60).stdout.split("\n")
    main_all = {n.removeprefix("stl/") for n in listed if n}
    pre_audit_main = any(old in main_all for old in REPLACED_ON_MAIN)
    active_redrawn = REDRAWN if pre_audit_main else ()
    active_replaced = REPLACED_ON_MAIN if pre_audit_main else ()
    on_main = sorted(n for n in main_all if n not in active_redrawn and n not in active_replaced)
    here = sorted(p.relative_to(STL_DIR).as_posix() for p in STL_DIR.rglob("*") if p.is_file() and p.relative_to(STL_DIR).as_posix() not in active_redrawn)
    out, _ = fresh_export
    fresh = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p.relative_to(out).as_posix() not in active_redrawn)
    assert on_main == here == fresh, "a file under stl/ was added, removed or renamed"
    for old in active_replaced:
        assert old in main_all and not (STL_DIR / old).exists() and not (out / old).exists(), f"replaced file {old} still present or not on main"
    assert ("manifest.csv" in on_main) == ("manifest.csv" not in active_redrawn) and sum(n.endswith(".stl") for n in on_main) == len(STL_FILES) - sum(n.endswith(".stl") for n in active_redrawn) >= 21
    for name in on_main:
        want = hashlib.sha256(_on_main(name)).hexdigest()
        assert hashlib.sha256((STL_DIR / name).read_bytes()).hexdigest() == want, f"stl/{name} differs from main"
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == want, f"cad/build_all.py no longer writes main's {name}"
    # OPUS-R2-4: REDRAWN must never carry stale exemptions relative to a pre-audit main; once main
    # has already merged Audit 2026-12-07 (all 55 STLs live on main), active_redrawn is () so ALL
    # 55 STLs + manifest.csv are held byte-identical to main above with zero exclusions.
    for name in active_redrawn:
        assert (STL_DIR / name).is_file(), f"stl/{name} in REDRAWN does not exist"
        if name in main_all:
            assert hashlib.sha256((STL_DIR / name).read_bytes()).hexdigest() != hashlib.sha256(_on_main(name)).hexdigest(), (
                f"stl/{name} now matches main: remove it from REDRAWN"
            )


# --- STEP: the exact solids, for CAD and CAM (cad/step_export.py) ---------------------
STEP_DIR = ROOT / "step"


def test_committed_step_parts_match_fresh_export(fresh_export):
    """step/ holds one STEP per printed part, byte for byte what cad/build_all.py writes now, and a manifest
    that lists the same parts, quantities and sizes as stl/manifest.csv."""
    import hashlib

    out, stl_manifest = fresh_export
    fresh = _step_dir(out)
    parts = lambda d: sorted(p.relative_to(d).as_posix() for p in d.rglob("*.step") if p.name != "hand1.step")  # noqa: E731
    assert parts(STEP_DIR) == parts(fresh), "step/ is stale: rerun cad/build_all.py"
    for name in [*parts(STEP_DIR), "manifest.csv"]:
        assert hashlib.sha256((STEP_DIR / name).read_bytes()).digest() == hashlib.sha256((fresh / name).read_bytes()).digest(), (
            f"step/{name} differs from a fresh export: rerun cad/build_all.py"
        )
    step_manifest = read_manifest(STEP_DIR / "manifest.csv")
    assert [r["file"].removesuffix(".step") for r in step_manifest] == [r["file"].removesuffix(".stl") for r in stl_manifest]
    for a, b in zip(step_manifest, stl_manifest):
        assert (a["qty"], a["material"], a["volume_mm3"]) == (b["qty"], b["material"], b["volume_mm3"]), a["file"]


@pytest.mark.parametrize("row", read_manifest(STEP_DIR / "manifest.csv"), ids=lambda r: r["part"])
def test_step_part_is_one_valid_solid_matching_its_stl(row):
    """Each part file opens as one valid solid of the part's volume, and its STL is a tessellation of that same
    solid: same exact size and volume."""
    shape = cq.importers.importStep(str(STEP_DIR / row["file"])).val()
    assert shape.isValid() and len(shape.Solids()) == 1
    assert shape.Volume() == pytest.approx(float(row["volume_mm3"]), rel=1e-4, abs=1.0)
    exact = BoundBox._fromTopoDS(shape.wrapped, optimal=True)
    mesh = trimesh.load(STL_DIR / row["file"].replace(".step", ".stl"), force="mesh")
    assert (exact.xlen, exact.ylen, exact.zlen) == pytest.approx(tuple(mesh.extents), abs=2 * P.STL_TOLERANCE + 0.01)
    assert mesh.volume == pytest.approx(shape.Volume(), rel=1e-2)


def test_assembled_hand_step_places_every_part(fresh_export):
    """step/hand1.step holds every printed part and every bought part the CAD places, named, at the home pose
    that cad/kinematics.py gives: the same overall size as a fresh export and as the posed STL meshes."""
    from cad import kinematics as K
    from cad import step_export

    text = (STEP_DIR / "hand1.step").read_text()
    products = set(re.findall(r"PRODUCT\('([^']*)'", text))
    assert {"servo_spool_cw", "servo_spool_ccw", "hand1"} <= products, "a shared part lost its own name"
    bought = step_export.hardware()
    hardware = [name for _, name, _, _ in bought]
    missing = {i.name for i in K.INSTANCES} | set(hardware) | {f"{i.link}_body" for i in K.INSTANCES}
    assert not missing - products, f"hand1.step lacks {sorted(missing - products)}: rerun cad/build_all.py"
    shape = cq.importers.importStep(str(STEP_DIR / "hand1.step")).val()
    assert len(shape.Solids()) == len(K.INSTANCES) + sum(len(wp.val().Solids()) for _, _, wp, _ in bought)  # a cable too tight to sweep is its runs
    fresh = cq.importers.importStep(str(_step_dir(fresh_export[0]) / "hand1.step")).val()
    a, b = shape.BoundingBox(), fresh.BoundingBox()
    assert (a.xmin, a.xmax, a.ymin, a.ymax, a.zmin, a.zmax) == pytest.approx((b.xmin, b.xmax, b.ymin, b.ymax, b.zmin, b.zmax), abs=0.01)
    T = K.instance_transforms({})
    meshes = [trimesh.load(STL_DIR / i.stl, force="mesh").apply_transform(T[i.name]) for i in K.INSTANCES]
    lo = np.min([m.bounds[0] for m in meshes], axis=0)
    hi = np.max([m.bounds[1] for m in meshes], axis=0)
    assert np.all(lo >= np.array((a.xmin, a.ymin, a.zmin)) - 0.05) and np.all(hi <= np.array((a.xmax, a.ymax, a.zmax)) + 0.05)
    assert a.zmax == pytest.approx(hi[2], abs=0.05), "the fingertips are not where the kinematics put them"
