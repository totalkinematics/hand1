"""hand1 finger phalanges (index, middle, ring, pinky).

Each phalanx is built in its own frame: the proximal joint axis lies on X through the
origin, the phalanx runs along +Z, +Y is dorsal and the finger flexes towards -Y. The
distal joint axis sits at z = phalanx length. Every dimension comes from
cad/parameters.py.

Joint layout (docs/decisions.md M7, M10): the child carries a rounded tongue, the parent
two cheeks around it. MCP and PIP tongues hold MF63ZZ bearings on a 3 mm axle pressed
into the cheeks; the DIP turns on a 2 mm dowel. Cheek webs run 45 degrees
dorsal-proximal from the axle, and the parent body ends outside the child's swept
radius, so nothing clashes over 0..100 degrees of flexion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cadquery as cq

from cad import parameters as P

PHALANX_NAMES = ("proximal", "intermediate", "distal")


@dataclass(frozen=True)
class JointKind:
    tongue_r: float  # tongue radius about the joint axis
    tongue_bore: float  # through bore in the tongue
    pocket_d: float  # bearing pocket diameter, 0 for none
    pocket_depth: float
    cheek_bore: float  # press bore in the parent's cheeks


BEARING_JOINT = JointKind(
    P.TONGUE_R_BEARING,
    P.AXLE_CLEAR_BORE,
    P.BEARING_POCKET_D,
    P.PIVOT_BEARING_W - P.BEARING_FLANGE_W,
    P.BEARING_AXLE_D,
)
PIN_JOINT = JointKind(P.TONGUE_R_PIN, P.PIN_BORE, 0.0, 0.0, P.PIVOT_PIN_DIAMETER)
FINGER_JOINTS = (BEARING_JOINT, BEARING_JOINT, PIN_JOINT)  # MCP, PIP, DIP


def section(finger: str, s: float) -> tuple[float, float]:
    """Width and thickness at distance s (mm) from the MCP axis along the finger."""
    total = sum(P.FINGER_LENGTHS[finger])
    k = 1.0 - (1.0 - P.FINGER_TAPER) * min(max(s / total, 0.0), 1.0)
    return P.FINGER_WIDTH[finger] * k, P.FINGER_THICKNESS[finger] * k


def tongue_width(joint_width: float) -> float:
    return joint_width - 2 * P.CHEEK_WALL - 2 * P.KNUCKLE_GAP


def _x_cyl(r: float, width: float, z: float = 0.0, x: float = 0.0) -> cq.Workplane:
    """Cylinder about X, centred on (x, 0, z), `width` long."""
    return cq.Workplane("YZ", origin=(x, 0, z)).circle(r).extrude(width / 2, both=True)


def _loft(w0: float, t0: float, z0: float, w1: float, t1: float, z1: float) -> cq.Workplane:
    def sk(w: float, t: float, z: float) -> cq.Sketch:
        r = min(P.FINGER_CORNER_R, w / 2 - 0.5, t / 2 - 0.5)
        return cq.Sketch().rect(w, t).vertices().fillet(r).moved(cq.Location(cq.Vector(0, 0, z)))

    return cq.Workplane("XY").placeSketch(sk(w0, t0, z0), sk(w1, t1, z1)).loft()


def _tongue(kind: JointKind, width: float, a: float) -> cq.Workplane:
    t = _x_cyl(kind.tongue_r, width).union(
        cq.Workplane("XY").box(width, 2 * kind.tongue_r, a + 1.0, centered=(True, True, False))
    )
    t = t.cut(_x_cyl(kind.tongue_bore / 2, width + 2.0))
    if kind.pocket_d:
        for sgn in (1, -1):
            x = sgn * (width / 2 - kind.pocket_depth / 2 + 0.01)
            t = t.cut(_x_cyl(kind.pocket_d / 2, kind.pocket_depth + 0.02, x=x))
    return t


def _cheeks(kind: JointKind, joint_w: float, z_axis: float, z_body_end: float, half_t: float) -> cq.Workplane:
    tw = tongue_width(joint_w)
    reach = z_axis - z_body_end
    lw = 3 * reach + 2 * half_t
    out = None
    for sgn in (1, -1):
        x = sgn * (tw / 2 + P.KNUCKLE_GAP + P.CHEEK_WALL / 2)
        disc = _x_cyl(kind.tongue_r, P.CHEEK_WALL, z=z_axis, x=x)
        web = (
            cq.Workplane("XY")
            .box(P.CHEEK_WALL, 2 * kind.tongue_r, lw, centered=(True, True, False))
            .translate((0, 0, -lw))
            .rotate((0, 0, 0), (1, 0, 0), 45)  # -Z turns towards +Y, -Z: dorsal-proximal
            .translate((x, 0, z_axis))
        )
        clip = (
            cq.Workplane("XY")
            .box(P.CHEEK_WALL + 0.2, 2 * half_t, reach + 1.0 + kind.tongue_r, centered=(True, True, False))
            .translate((x, 0, z_body_end - 1.0))
        )
        cheek = disc.union(web.intersect(clip))
        cheek = cheek.cut(_x_cyl(kind.cheek_bore / 2, P.CHEEK_WALL + 1.0, z=z_axis, x=x))
        out = cheek if out is None else out.union(cheek)
    return out


def _channels(i: int) -> list[tuple[float, bool]]:
    """(x, is_anchor) tendon channels: MCP tendons anchor in the proximal phalanx,
    PIP tendons pass through it and anchor in the intermediate. The DIP is linked."""
    x = P.TENDON_PAIR_X
    return [[(-x, False), (x, True)], [(-x, True)], []][i]


def phalanx(finger: str, i: int) -> cq.Workplane:
    lengths = P.FINGER_LENGTHS[finger]
    length = lengths[i]
    s0 = sum(lengths[:i])
    w_j, _ = section(finger, s0)
    w_e, t_e = section(finger, s0 + length)
    kind = FINGER_JOINTS[i]
    a = kind.tongue_r + P.CLEARANCE
    is_tip = i == len(lengths) - 1
    if is_tip:
        z_end = length
    else:
        child = FINGER_JOINTS[i + 1]
        r_max = math.hypot(child.tongue_r + P.CLEARANCE, t_e / 2)  # child's swept radius
        z_end = length - r_max - P.CLEARANCE
    w_a, t_a = section(finger, s0 + a)
    w_z, t_z = section(finger, s0 + z_end)
    body = _loft(w_a, t_a, a, w_z, t_z, z_end)
    if is_tip:
        body = body.faces(">Z").edges().fillet(P.FINGERTIP_FILLET)
    part = body.union(_tongue(kind, tongue_width(w_j), a))
    if not is_tip:
        part = part.union(_cheeks(child, w_e, length, z_end, t_z / 2))
    z0 = -(kind.tongue_r + 1.0)
    for x, anchor in _channels(i):
        for side in (1, -1):
            y = side * (t_z / 2 - P.MIN_WALL - P.TENDON_BORE / 2)
            part = part.cut(
                cq.Workplane("XY", origin=(x, y, z0)).circle(P.TENDON_BORE / 2).extrude(z_end - z0 + 0.5)
            )
            if anchor:
                part = part.cut(
                    cq.Workplane("XY", origin=(x, y, z_end - P.FERRULE_POCKET_DEPTH))
                    .circle(P.FERRULE_POCKET_D / 2)
                    .extrude(P.FERRULE_POCKET_DEPTH + 1.0)
                )
    return part


def finger_parts(finger: str) -> dict[str, cq.Workplane]:
    return {f"{finger}_{n}": phalanx(finger, i) for i, n in enumerate(PHALANX_NAMES)}


def all_parts() -> dict[str, cq.Workplane]:
    return {k: v for f in P.FINGER_NAMES for k, v in finger_parts(f).items()}


if __name__ == "__main__":
    for name, wp in all_parts().items():
        shape = wp.val()
        bb = shape.BoundingBox()
        print(
            f"{name:22s} valid={shape.isValid()} solids={len(wp.solids().vals())} "
            f"vol={shape.Volume():8.0f} bbox=({bb.xlen:.1f}, {bb.ylen:.1f}, {bb.zlen:.1f})"
        )
