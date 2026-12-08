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

The last joint is driven by the one before it through a printed link (cad/coupler.py,
decisions M5). The palmar corners of every phalanx are rounded, each distal phalanx has a
recess for a TPU pad, and the first two phalanges carry a magnet pocket (decisions M15).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cadquery as cq

from cad import coupler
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


def dorsal_radius(w: float, t: float) -> float:
    return min(P.FINGER_CORNER_R, w / 2 - 0.5, t / 2 - 0.5)


def palmar_radius(w: float, t: float) -> float:
    """Corner radius on the palmar side: FINGER_PALMAR_ROUND of the half width, so the flat
    band that the tendon channels sit over keeps 1 - FINGER_PALMAR_ROUND of it."""
    return min(P.FINGER_PALMAR_ROUND * w / 2, t / 2 - 0.5)


def _loft(w0: float, t0: float, z0: float, w1: float, t1: float, z1: float) -> cq.Workplane:
    def sk(w: float, t: float, z: float) -> cq.Sketch:
        s = cq.Sketch().rect(w, t).vertices("<Y").fillet(palmar_radius(w, t)).reset().vertices(">Y").fillet(dorsal_radius(w, t))
        return s.moved(cq.Location(cq.Vector(0, 0, z)))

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
    PIP tendons pass through it and anchor in the intermediate. The distal phalanx has no
    tendon: the coupler link drives it from the PIP (cad/coupler.py)."""
    x = P.TENDON_PAIR_X
    return [[(-x, False), (x, True)], [(-x, True)], []][i]


def pad_span(finger: str) -> tuple[float, float, float]:
    """(half width, z start, z end) of the fingertip pad's recess in the distal phalanx:
    MIN_WALL inside the tip's outline, and starting MIN_WALL past the coupler's dowel."""
    lengths = P.FINGER_LENGTHS[finger]
    w_tip, _ = section(finger, sum(lengths))
    z0 = P.COUPLER[finger][3] + P.PIVOT_PIN_DIAMETER / 2 + P.MIN_WALL
    return w_tip / 2 - P.MIN_WALL, z0, lengths[2] - P.MIN_WALL


def _tip_body(finger: str) -> cq.Workplane:
    lengths = P.FINGER_LENGTHS[finger]
    s0, a = sum(lengths[:2]), PIN_JOINT.tongue_r + P.CLEARANCE
    body = _loft(*section(finger, s0 + a), a, *section(finger, s0 + lengths[2]), lengths[2])
    return body.faces(">Z").edges().fillet(P.FINGERTIP_FILLET)


def _pad(finger: str, fit: float) -> cq.Workplane:
    """The layer FINGER_PAD_THICKNESS deep under the distal phalanx's palmar face, inside the
    pad's outline shrunk by `fit`: the recess with fit = 0, the pad itself with PAD_FIT."""
    hw, z0, z1 = pad_span(finger)
    body = _tip_body(finger)
    t = P.FINGER_THICKNESS[finger]
    box = cq.Workplane("XY").box(2 * (hw - fit), t, z1 - z0 - 2 * fit, centered=(True, False, False)).translate((0, -t, z0 + fit))
    return body.intersect(box).cut(body.translate((0, P.FINGER_PAD_THICKNESS, 0)))


def pad(finger: str) -> cq.Workplane:
    """TPU fingertip pad, in the distal phalanx's frame. It brings the palmar face back to
    the phalanx's outline."""
    return _pad(finger, P.PAD_FIT)


def magnet_pocket(finger: str, i: int) -> tuple[float, float, float]:
    """(x of the pocket floor, y, z) of the magnet pocket in phalanx i's radial (+X) face: on
    the middle of the face's flat, two nozzle widths past the tongue (decisions M15)."""
    s0 = sum(P.FINGER_LENGTHS[finger][:i])
    z = FINGER_JOINTS[i].tongue_r + P.CLEARANCE + P.MAGNET_POCKET_D / 2 + 2 * P.NOZZLE
    w, t = section(finger, s0 + z)
    return w / 2 - P.MAGNET_POCKET_DEPTH, (palmar_radius(w, t) - dorsal_radius(w, t)) / 2, z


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
            if anchor:
                # NEON-R7-4: step down to SERVO_SPOOL_ANCHOR_BORE (0.80 mm) over a MIN_WALL (1.60 mm)
                # bearing shoulder behind the ferrule pocket so flattened #1 crimp stadiums stay <= 43.6 MPa
                # (< 45 MPa PETG limit) at 27.4 N stall without shifting tendon moment arms.
                z_floor = z_end - P.FERRULE_POCKET_DEPTH
                z_step = z_floor - P.MIN_WALL
                part = part.cut(
                    cq.Workplane("XY", origin=(x, y, z0)).circle(P.TENDON_BORE / 2).extrude(z_step - z0)
                )
                part = part.cut(
                    cq.Workplane("XY", origin=(x, y, z_step - 0.5))
                    .circle(P.SERVO_SPOOL_ANCHOR_BORE / 2)
                    .extrude(z_end - z_step + 1.0)
                )
                part = part.cut(
                    cq.Workplane("XY", origin=(x, y, z_floor))
                    .circle(P.FERRULE_POCKET_D / 2)
                    .extrude(P.FERRULE_POCKET_DEPTH + 1.0)
                )
            else:
                part = part.cut(
                    cq.Workplane("XY", origin=(x, y, z0)).circle(P.TENDON_BORE / 2).extrude(z_end - z0 + 0.5)
                )
    if i == 0:  # the coupler: the ear on the phalanx before the intermediate, slots in the other two
        part = part.union(coupler.ear(finger, z_end))
    elif i == 1:
        part = part.cut(coupler.intermediate_cut(finger))
    else:
        part = part.cut(coupler.distal_cut(finger, w_j)).cut(_pad(finger, 0.0))
    if i < 2:
        x, y, z = magnet_pocket(finger, i)
        part = part.cut(cq.Workplane("YZ", origin=(x, 0, 0)).center(y, z).circle(P.MAGNET_POCKET_D / 2).extrude(w_j))
    return part


def finger_parts(finger: str) -> dict[str, cq.Workplane]:
    """A chain's printed parts: three phalanges, the coupler link and the fingertip pad."""
    names = ("metacarpal", "proximal", "distal") if finger == "thumb" else PHALANX_NAMES
    parts = {f"{finger}_{n}": phalanx(finger, i) for i, n in enumerate(names)}
    parts[f"{finger}_coupler"] = coupler.link(finger)
    parts[f"{finger}_pad"] = pad(finger)
    return parts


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
