"""hand1 PIP-to-DIP coupler: a printed 4-bar link in each finger and the thumb (decisions M5).

The intermediate phalanx is the ground link. The phalanx before it (proximal; the thumb's
metacarpal) carries pivot A on a thin ear that stands in a slot in the intermediate's tongue.
The distal phalanx carries pivot B on a 2 mm dowel through its body. The link joins A to B
and crosses from the dorsal side of the first joint to the palmar side of the second, so
flexing the first joint pulls the distal phalanx into flexion and a grip load puts the link
in tension.

Plane geometry is written as (y, z) in a joint's frame: y dorsal, z distal, the joint axis at
the origin. P.COUPLER gives, per chain, A as (radius, angle from +Z towards +Y) on the first
joint and B as (y, z) on the second. The link length follows from the straight finger.
The first half of this module is plain math, which cad/kinematics.py uses. The solids follow.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

from cad import parameters as P

CHAINS = (*P.FINGER_NAMES, "thumb")
SAMPLES = 20  # steps of the driving joint over its range, for the swept slots

# Layers across the finger (x): the slot starts just clear of the PIP tendon bore.
X0 = -P.TENDON_PAIR_X + P.TENDON_BORE / 2 + P.COUPLER_BORE_WALL
EAR_X = (X0 + P.CLEARANCE, X0 + P.CLEARANCE + P.COUPLER_PLATE_T)
LINK_X = (EAR_X[1] + P.COUPLER_GAP, EAR_X[1] + P.COUPLER_GAP + P.COUPLER_PLATE_T)
X1 = LINK_X[1] + P.CLEARANCE
R_PIN = P.PIVOT_PIN_DIAMETER / 2
R_EYE = P.PIN_BORE / 2 + P.COUPLER_EYE_WALL  # link eye, and the ear's lobe round pivot A
R_RING = P.AXLE_CLEAR_BORE / 2 + 2 * P.COUPLER_EYE_WALL  # ear round the first joint's axle


def _rot(v: tuple[float, float], deg: float) -> tuple[float, float]:
    """Rotate (y, z) by deg, +Y towards +Z: the sense of cad.kinematics.rot('x', deg)."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return (v[0] * c - v[1] * s, v[0] * s + v[1] * c)


def _ang(v: tuple[float, float]) -> float:
    return math.atan2(v[1], v[0])


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass(frozen=True)
class Linkage:
    chain: str
    joint: str  # the driving joint
    hi: float  # its range, degrees from 0
    ratio: float  # the coupling the firmware and the load model assume
    ground: float  # first joint axis to second joint axis
    a0: tuple[float, float]  # pivot A from the first joint's axis, on the phalanx before it
    b0: tuple[float, float]  # pivot B from the second joint's axis, on the distal phalanx
    length: float  # A to B

    def dip(self, deg: float) -> float:
        """Second-joint angle at a first-joint angle, degrees: the closed 4-bar."""
        a = _rot(self.a0, -deg)
        p = (a[0], a[1] - self.ground)
        pn, b = math.hypot(*p), math.hypot(*self.b0)
        m = (pn * pn + b * b - self.length**2) / (2 * pn * b)
        if abs(m) > 1.0:
            raise ValueError(f"{self.chain}: the coupler cannot close at {deg} degrees")
        p0 = (self.a0[0], self.a0[1] - self.ground)
        branch = math.copysign(1.0, _wrap(_ang(p0) - _ang(self.b0)))  # the branch that is straight at 0
        return math.degrees(_wrap(_ang(p) - _ang(self.b0) - branch * math.acos(m)))

    def driving(self, dip_deg: float) -> float:
        """The driving-joint angle that gives a coupled-joint angle: dip() inverted by bisection
        (dip() only rises over the range). Values outside what the linkage reaches are clamped."""
        lo, hi = 0.0, self.hi
        if dip_deg <= self.dip(lo):
            return lo
        if dip_deg >= self.dip(hi):
            return hi
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if self.dip(mid) < dip_deg else (lo, mid)
        return (lo + hi) / 2

    def pivots(self, deg: float) -> tuple[tuple[float, float], tuple[float, float]]:
        """A and B in the intermediate phalanx's frame (its first joint at the origin)."""
        b = _rot(self.b0, self.dip(deg))
        return _rot(self.a0, -deg), (b[0], b[1] + self.ground)

    def link_angle(self, deg: float) -> float:
        """Rotation about X that turns +Z onto A-to-B, in the frame of the phalanx carrying A."""
        a, b = self.pivots(deg)
        u = _rot((b[0] - a[0], b[1] - a[1]), deg)
        return math.degrees(math.atan2(-u[0], u[1]))

    def worst_error(self, steps: int = 200) -> tuple[float, float]:
        """(largest |second joint - ratio x first joint|, the first-joint angle it occurs at)."""
        angles = [self.hi * k / steps for k in range(steps + 1)]
        return max((abs(self.dip(t) - self.ratio * t), t) for t in angles)


@lru_cache(maxsize=None)
def linkage(chain: str) -> Linkage:
    radius, alpha, yb, zb = P.COUPLER[chain]
    a0 = (radius * math.sin(math.radians(alpha)), radius * math.cos(math.radians(alpha)))
    ground = P.FINGER_LENGTHS[chain][1]
    name, ratio = ("thumb_mcp_flex", P.THUMB_IP_RATIO) if chain == "thumb" else (f"{chain}_pip_flex", P.PIP_DIP_RATIO)
    length = math.hypot(a0[0] - yb, a0[1] - ground - zb)
    return Linkage(chain, name, P.JOINT_BY_NAME[name].hi, ratio, ground, a0, (yb, zb), length)


def pin_length(chain: str) -> float:
    """Cut length of pivot B's dowel: the distal phalanx's width at B, less 1 mm so it sits below flush."""
    from cad.fingers import palmar_radius, section

    lengths = P.FINGER_LENGTHS[chain]
    yb, zb = P.COUPLER[chain][2:]
    w, t = section(chain, lengths[0] + lengths[1] + zb)
    r = palmar_radius(w, t)
    drop = max(0.0, r - (yb + t / 2))  # how far B sits inside the palmar corner's arc
    return math.floor(w - 2 * (r - math.sqrt(r * r - drop * drop)) - 1.0)


# --- Solids --------------------------------------------------------------------------
import cadquery as cq  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402


def _disc(c: tuple[float, float], r: float, n: int = 24) -> list[tuple[float, float]]:
    return [(c[0] + r * math.cos(2 * math.pi * k / n), c[1] + r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def _prism(points: list[tuple[float, float]], x: tuple[float, float], z_shift: float = 0.0) -> cq.Workplane:
    """Convex hull of (y, z) points, extruded across x."""
    hull = ConvexHull(points)
    pts = [(points[i][0], points[i][1] + z_shift) for i in hull.vertices]
    return cq.Workplane("YZ", origin=(x[0], 0, 0)).polyline(pts).close().extrude(x[1] - x[0])


def _x_cyl(c: tuple[float, float], r: float, x: tuple[float, float], z_shift: float = 0.0) -> cq.Workplane:
    return cq.Workplane("YZ", origin=(x[0], 0, 0)).center(c[0], c[1] + z_shift).circle(r).extrude(x[1] - x[0])


def _union(solids: list[cq.Workplane]) -> cq.Workplane:
    out = solids[0]
    for s in solids[1:]:
        out = out.union(s)
    return out


def ear(chain: str, z_root: float) -> cq.Workplane:
    """The plate that carries pivot A, in the frame of the phalanx before the intermediate:
    a ring round the first joint's axle, a root back to the body's end face at z_root, a lobe
    out to A, and a printed 2 mm journal that the link's eye turns on."""
    k = linkage(chain)
    z0 = P.FINGER_LENGTHS[chain][0]
    root = (0.0, z_root - z0 + R_RING - 1.0)  # the root's round end sinks 1 mm into the body
    plate = _prism(_disc((0, 0), R_RING) + _disc(root, R_RING), EAR_X, z0)
    plate = plate.union(_prism(_disc((0, 0), R_EYE) + _disc(k.a0, R_EYE), EAR_X, z0))
    plate = plate.cut(_x_cyl((0, 0), P.AXLE_CLEAR_BORE / 2, (EAR_X[0] - 1, EAR_X[1] + 1), z0))
    return plate.union(_x_cyl(k.a0, R_PIN, (EAR_X[1] - 0.1, LINK_X[1]), z0))


def link(chain: str) -> cq.Workplane:
    """The coupler link in its own frame: pivot A at the origin, pivot B at z = length."""
    k = linkage(chain)
    a, b = (0.0, 0.0), (0.0, k.length)
    part = _prism(_disc(a, P.COUPLER_BAR_W / 2) + _disc(b, P.COUPLER_BAR_W / 2), LINK_X)
    part = part.union(_x_cyl(a, R_EYE, LINK_X)).union(_x_cyl(b, R_EYE, LINK_X))
    for c in (a, b):
        part = part.cut(_x_cyl(c, P.PIN_BORE / 2, (LINK_X[0] - 1, LINK_X[1] + 1)))
    return part


def _angles(k: Linkage) -> list[float]:
    return [k.hi * i / SAMPLES for i in range(SAMPLES + 1)]


def slot_x1(chain: str) -> float:
    """Far side of the slot in the intermediate. Where less than a nozzle width would be left
    before the bearing pocket's floor, the slot opens into the pocket: the flanged bearing
    seats on the tongue's face, not on that floor."""
    from cad.fingers import BEARING_JOINT, section, tongue_width

    web = tongue_width(section(chain, P.FINGER_LENGTHS[chain][0])[0]) / 2 - BEARING_JOINT.pocket_depth
    return web + P.COUPLER_GAP if web - X1 < P.NOZZLE else X1


@lru_cache(maxsize=None)
def intermediate_cut(chain: str) -> cq.Workplane:
    """What the ear and the link sweep in the intermediate phalanx over the joint's range,
    grown by the sliding clearance."""
    k = linkage(chain)
    g = P.CLEARANCE
    angles = _angles(k)
    reach = P.TONGUE_R_BEARING + 1.0  # the ear's root, as far as the tongue reaches
    ear_x = (X0, EAR_X[1] + g)
    root = [p for t in angles for p in _disc(_rot((0.0, -reach), -t), R_RING + g)]
    lobe = [p for t in angles for p in _disc(_rot(k.a0, -t), R_EYE + g)]
    solids = [_prism(root + _disc((0, 0), R_RING + g), ear_x), _prism(lobe + _disc((0, 0), R_EYE + g), ear_x)]
    link_x = (LINK_X[0] - g, slot_x1(chain))
    outlines = [_disc(a, R_EYE + g) + _disc(b, R_EYE + g) for a, b in (k.pivots(t) for t in angles)]
    solids += [_prism(p + q, link_x) for p, q in zip(outlines, outlines[1:])]
    return _union(solids)


@lru_cache(maxsize=None)
def distal_cut(chain: str, width: float) -> cq.Workplane:
    """What the link sweeps in the distal phalanx, grown by the sliding clearance, and the
    press bore for pivot B's dowel across the phalanx."""
    k = linkage(chain)
    g = P.CLEARANCE
    outlines = []
    for t in _angles(k):
        a, _ = k.pivots(t)
        a_d = _rot((a[0], a[1] - k.ground), -k.dip(t))  # A seen from the distal phalanx
        outlines.append(_disc(a_d, R_EYE + g) + _disc(k.b0, R_EYE + g))
    solids = [_prism(p + q, (LINK_X[0] - g, X1)) for p, q in zip(outlines, outlines[1:])]
    solids.append(_x_cyl(k.b0, R_PIN, (-width, width)))
    return _union(solids)
