"""Export every hand1 printable part to stl/ and step/.

Usage: uv run python cad/build_all.py [--out DIR] [--step-out DIR]

STEP files and the assembled hand go to step/ (cad/step_export.py).

Each part is checked before export: it must be a valid single solid and fit the print
bed (PRINT_BED), square to it or turned on its diagonal. STLs go to <out>/<group>/<part>.stl
in the spec's folders (index, middle, ring, pinky, thumb, palm, wrist, forearm), and
<out>/manifest.csv lists every file with its print quantity and bounding box. Old STLs
under <out> are removed first, so a renamed part leaves no stale file behind. Every
dimension, including the mesh tolerances, comes from cad/parameters.py.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cadquery as cq  # noqa: E402

from cad import fingers, forearm, palm, step_export, thumb, wrist  # noqa: E402
from cad import parameters as P  # noqa: E402

GROUPS = (*P.FINGER_NAMES, "thumb", "palm", "wrist", "forearm")


def material(name: str) -> str:
    """Every part is PETG except the fingertip pads (decisions M15)."""
    return P.PAD_MATERIAL if name.endswith("_pad") else "PETG"


def part_table() -> list[tuple[str, str, cq.Workplane, int]]:
    """(group, part name, workplane, print quantity) for every printable part."""
    n_spools = sum(1 for j in P.JOINTS if j.servo == "MG90S")  # every MG90S drives one spool
    sp_counts = {p: 0 for p in forearm.SERVO_SPOOL_PARITIES}
    for (_, side, col, _), jname in zip(forearm.slots(), forearm.slot_joints()):
        if jname != "spare":
            sp_counts[forearm.servo_spool_parity(side, col)] += 1
    assert sum(sp_counts.values()) == n_spools
    rows: list[tuple[str, str, cq.Workplane, int]] = []
    palm_parts = palm.all_parts()
    for f in P.FINGER_NAMES:
        rows += [(f, k, v, 1) for k, v in fingers.finger_parts(f).items()]
        rows.append((f, f"knuckle_{f}", palm_parts.pop(f"knuckle_{f}"), 1))
    rows += [("palm", k, v, 1) for k, v in palm_parts.items()]
    rows += [("thumb", k, v, 1) for k, v in thumb.all_parts().items()]
    rows += [("wrist", k, v, 1) for k, v in wrist.all_parts().items()]
    from cad import wrist_bay

    qty = {
        **{f"servo_spool_{p}": c for p, c in sp_counts.items()},
        **{wrist_bay.sheave_part(n): sum(1 for at in wrist_bay.sheaves() if at.bearings == n) for n in (1, 2)},
    }
    rows += [("forearm", k, v, qty.get(k, 1)) for k, v in forearm.all_parts().items()]
    return rows


def fits_bed(dims: tuple[float, float, float]) -> bool:
    """Whether a box of these sizes fits the printer: square to the bed in some orientation, or lying with its
    footprint turned 45 degrees on the bed (a footprint a x b then needs a square of (a + b) / sqrt 2)."""
    bx, by, bz = P.PRINT_BED
    for x, y, z in itertools.permutations(dims):
        if z <= bz and ((x <= bx and y <= by) or (x + y) / math.sqrt(2) <= min(bx, by)):
            return True
    return False


def export_all(out: Path, rows: list[tuple[str, str, cq.Workplane, int]] | None = None) -> list[dict[str, str]]:
    out.mkdir(parents=True, exist_ok=True)
    for old in out.rglob("*.stl"):
        old.unlink()
    manifest: list[dict[str, str]] = []
    for group, name, wp, qty in rows if rows is not None else part_table():
        shape = wp.val()
        n_solids = len(wp.solids().vals())
        if not shape.isValid() or n_solids != 1:
            raise RuntimeError(f"{name}: valid={shape.isValid()} solids={n_solids}")
        bb = shape.BoundingBox()
        dims = (bb.xlen, bb.ylen, bb.zlen)
        if not fits_bed(dims):
            raise RuntimeError(f"{name}: {dims} does not fit the {P.PRINT_BED} bed")
        path = out / group / f"{name}.stl"
        path.parent.mkdir(parents=True, exist_ok=True)
        cq.exporters.export(wp, str(path), tolerance=P.STL_TOLERANCE, angularTolerance=P.STL_ANGULAR_TOLERANCE)
        manifest.append(
            {
                "group": group,
                "part": name,
                "file": path.relative_to(out).as_posix(),
                "qty": str(qty),
                "material": material(name),
                "bbox_x": f"{bb.xlen:.2f}",
                "bbox_y": f"{bb.ylen:.2f}",
                "bbox_z": f"{bb.zlen:.2f}",
                "volume_mm3": f"{shape.Volume():.0f}",
            }
        )
    with open(out / "manifest.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "stl", help="output folder (default: stl/)")
    ap.add_argument("--step-out", type=Path, default=ROOT / "step", help="STEP folder (default: step/)")
    args = ap.parse_args(argv)
    t0 = time.time()
    rows = part_table()
    manifest = export_all(args.out, rows)
    step_export.write_all([(g, n, wp, q, material(n)) for g, n, wp, q in rows], args.step_out)
    for row in manifest:
        print(f"{row['file']:40s} qty={row['qty']:>2s} bbox=({row['bbox_x']}, {row['bbox_y']}, {row['bbox_z']})")
    n_prints = sum(int(r["qty"]) for r in manifest)
    print(f"{len(manifest)} STL and STEP files, {n_prints} prints, {time.time() - t0:.1f} s -> {args.out}, {args.step_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
