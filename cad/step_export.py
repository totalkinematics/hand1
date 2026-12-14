"""hand1 as STEP: one file per printed part, and the whole hand assembled at its home pose.

STEP keeps the exact B-rep the CadQuery source builds, so Fusion 360, SolidWorks, Onshape or FreeCAD open
real faces and edges (for CAM, drawings or edits), not the triangles of an STL. Every file is in
millimetres, in the hand frame of cad/parameters.py: Z along the forearm towards the fingers, Y out of the
back of the hand.

  step/<group>/<part>.step   each printed part, named, with its print colour
  step/hand1.step            every printed part placed by cad/kinematics.py at the home pose, one
                             component per moving body (forearm, ring, hand, each phalanx...), with the
                             servos, the forearm junction boards, the clock spring and the bench
                             supply as nominal boxes, and the routed servo leads, supply wires and
                             band as tubes (cad/leads.json)
  step/manifest.csv          each part file with its print quantity, volume and size

cad/build_all.py writes all of it with the STLs, so the two never drift apart.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import cadquery as cq
import numpy as np
from OCP.gp import gp_Trsf

from cad import forearm as F
from cad import kinematics as K
from cad import leads as LD
from cad import parameters as P
from cad import wrist_bay

PETG = cq.Color(0.80, 0.80, 0.78)
TPU = cq.Color(0.12, 0.12, 0.12)
MG90S_BLUE = cq.Color(0.16, 0.24, 0.55)
MG996R_BLACK = cq.Color(0.08, 0.08, 0.08)
BOARD_GREEN = cq.Color(0.10, 0.45, 0.20)
RIBBON_GREY = cq.Color(0.65, 0.65, 0.70)
LEAD_BROWN = cq.Color(0.45, 0.28, 0.15)
SUPPLY_RED = cq.Color(0.75, 0.10, 0.10)
SUPPLY_BLACK = cq.Color(0.10, 0.10, 0.10)
CABLE_COLOURS = {"band": RIBBON_GREY, "+V": SUPPLY_RED, "ground": SUPPLY_BLACK, "lead": LEAD_BROWN}
PSU_SILVER = cq.Color(0.60, 0.62, 0.65)
_STAMP = re.compile(r"FILE_NAME\('[^']*','[^']*'")


def location(m: np.ndarray) -> cq.Location:
    t = gp_Trsf()
    t.SetValues(*(float(v) for v in m[:3, :4].ravel()))
    return cq.Location(t)


def _pin_header(path: Path, name: str) -> None:
    """OCCT stamps the export time into FILE_NAME. Pin it, so an unchanged part rewrites the same bytes."""
    text = path.read_text()
    path.write_text(_STAMP.sub(f"FILE_NAME('{name}','2026-01-01T00:00:00'", text, count=1))


def save(assy: cq.Assembly, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assy.export(str(path), "STEP")
    _pin_header(path, path.stem)


def colour(material: str) -> cq.Color:
    return TPU if material != "PETG" else PETG


def hardware() -> list[tuple[str, str, cq.Workplane, cq.Color]]:
    """(link, name, solid in the hand frame at the home pose, colour) of the bought parts with a place in the
    CAD: the servos, the forearm junction, the clock spring's band and the bench supply. Nominal boxes, the
    same ones cad/forearm.py checks the printed parts against."""
    out = []
    for j, (_, side, col, z) in zip(K.MG90S_JOINTS, F.slots()):
        out.append(("forearm", f"MG90S {j.code} {j.name}", F.mg90s_envelope(side, col, z), MG90S_BLUE))
    for name, flip, z in F.wrist_servos():
        j = P.JOINT_BY_NAME[name]
        out.append(("forearm", f"MG996R {j.code} {name}", F.wrist_servo_envelope(flip, z), MG996R_BLACK))
    yaw = P.JOINT_BY_NAME["wrist_yaw"]
    out.append(("forearm", f"MG996R {yaw.code} wrist_yaw", wrist_bay.yaw_servo_envelope(), MG996R_BLACK))
    roll = P.JOINT_BY_NAME["forearm_roll"]
    out.append(("base", f"MG996R {roll.code} forearm_roll", F.mg996r_envelope(), MG996R_BLACK))
    for board, *_ in P.JUNCTION_BOARDS:
        out.append(("forearm", f"servo junction board {board}", F.junction_envelope(board), BOARD_GREEN))
    out.append(("base", "ribbon clock spring", F.clock_spring_envelope(), RIBBON_GREY))
    for c in LD.cables().values():  # routed cables (decisions E12): tubes of each cable's half-thickness
        kind = "band" if c.name in LD.BANDS else c.name.split()[-1] if c.name.split()[-1] in ("+V", "ground") else "lead"
        out.append(("forearm", f"cable {c.name}", cq.Workplane().add(LD.solid(c)), CABLE_COLOURS[kind]))
    out.append(("base", "bench supply LRS-200-5", F.psu_envelope(), PSU_SILVER))
    return out


def write_parts(rows: Iterable[tuple[str, str, cq.Workplane, int, str]], out: Path) -> dict[str, cq.Shape]:
    """One STEP per printed part. Returns each part's shape by its stl/ path, for the assembly."""
    out.mkdir(parents=True, exist_ok=True)
    for old in out.rglob("*.step"):
        old.unlink()
    shapes: dict[str, cq.Shape] = {}
    manifest = []
    for group, name, wp, qty, material in rows:
        shape = wp.val()
        save(cq.Assembly(shape, name=name, color=colour(material)), out / group / f"{name}.step")
        shapes[f"{group}/{name}.stl"] = shape
        bb = shape.BoundingBox()
        manifest.append(
            {
                "group": group,
                "part": name,
                "file": f"{group}/{name}.step",
                "qty": str(qty),
                "material": material,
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
    return shapes


def assembly(shapes: dict[str, cq.Shape], materials: dict[str, str], q: dict[str, float] | None = None) -> cq.Assembly:
    """The whole hand at pose q (home by default): one sub-assembly per rigid body, named for it."""
    links = K.link_transforms(q or {})
    bodies: dict[str, cq.Assembly] = {}

    def body(link: str) -> cq.Assembly:
        if link not in bodies:
            bodies[link] = cq.Assembly(name=f"{link}_body", loc=location(links[link]))
        return bodies[link]

    uses = Counter(inst.stl for inst in K.INSTANCES)
    shared: dict[str, cq.Assembly] = {}
    for inst in K.INSTANCES:
        part = Path(inst.stl).stem
        if uses[inst.stl] == 1:
            body(inst.link).add(shapes[inst.stl], name=inst.name, loc=location(inst.local), color=colour(materials[inst.stl]))
            continue
        # A part used more than once is one shared component named for the part, placed by an occurrence named for
        # its place, so CAD tools list it as servo_spool_cw (x7) rather than under its first place's name.
        if inst.stl not in shared:
            shared[inst.stl] = cq.Assembly(shapes[inst.stl], name=part, color=colour(materials[inst.stl]))
        body(inst.link).add(cq.Assembly(name=inst.name, loc=location(inst.local)).add(shared[inst.stl]))
    for link, name, wp, col in hardware():
        body(link).add(wp.val(), name=name, color=col)
    root = cq.Assembly(name="hand1")
    for link in sorted(bodies, key=list(links).index):
        root.add(bodies[link])
    return root


def write_all(rows: Iterable[tuple[str, str, cq.Workplane, int, str]], out: Path) -> None:
    rows = list(rows)
    shapes = write_parts(rows, out)
    materials = {f"{g}/{n}.stl": m for g, n, _, _, m in rows}
    save(assembly(shapes, materials), out / "hand1.step")
