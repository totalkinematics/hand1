"""Servo leads in the forearm, the junction board's rows, and the supply wires and band that feed it (decisions E12).

Each forearm servo's lead runs from where it leaves the case to the top of its plug on the junction board. A lead
leaves its case at the end nearest the output shaft, low on the case (`P.LEAD_EXIT_OFF`, `P.MG90S_LEAD_EXIT_H`,
`P.MG996R_LEAD_EXIT_H`). Leads from the palmar half cross the spine through the spare MG90S slot's cutout: no servo
goes in that slot. The two supply wires and the band come up through the roll hub on the radial side and run under
the yaw servo's body to the board's hub end.

The routes are `cad/leads.json`, written by `tools/lead_routes.py`. This module reads them and checks them against
the CAD: each cable clear of every fixed part by its own radius, clear of every spool, sheave and moving rope even
with a flat lead turned on edge, and never more than `P.LEAD_FILL_MAX` of a free cross-section it runs through.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cadquery as cq
import numpy as np

from cad import forearm as F
from cad import kinematics as K
from cad import parameters as P
from cad import routes as R
from cad import wrist_bay as W

ROUTES_FILE = Path(__file__).with_name("leads.json")
VOXEL = 0.5  # occupancy grid for the fill check, mm


def forearm_codes() -> tuple[str, ...]:
    """The 17 forearm joints, in the junction boards' row order: the ulnar board's from the wrist end, then the radial's."""
    return (*(j.code for j in K.MG90S_JOINTS), "J16", "J17")


def boards() -> dict[str, tuple[float, int]]:
    """Each junction board's +V strip x and holes along."""
    return {name: (x, holes) for name, x, holes in P.JUNCTION_BOARDS}


def board_codes() -> dict[str, tuple[str, ...]]:
    """The joints on each board, one header a row and one empty row: the ulnar board takes the first."""
    codes, out = forearm_codes(), {}
    for name, (_, holes) in boards().items():
        out[name], codes = codes[: holes - 1], codes[holes - 1 :]
    assert not codes, codes
    return out


def board_of(code: str) -> str:
    return next(name for name, codes in board_codes().items() if code in codes)


def outboard(board: str) -> float:
    """+1 or -1: the side of the board its signal strip is on, away from the yaw servo."""
    return float(np.sign(boards()[board][0]))


def board_half_width() -> float:
    return max(P.JUNCTION_STRIPS * P.STRIPBOARD_PITCH, P.SERVO_PLUG_W) / 2


def strip_x(board: str, strip: str) -> float:
    """x of a board's signal, +V or ground strip."""
    x = boards()[board][0]
    return x + outboard(board) * {"signal": 1, "+V": 0, "ground": -1}[strip] * P.STRIPBOARD_PITCH


def slot_tag(tier: int, side: int, col: int) -> str:
    return f"t{tier}{'d' if side > 0 else 'p'}{'r' if col > 0 else 'u'}"


def spare_slot() -> tuple[int, int, int, float]:
    """The one MG90S slot with no servo: the slots after the 15 MG90S joints."""
    slots = F.slots()
    assert len(slots) == len(K.MG90S_JOINTS) + 1
    return slots[-1]


@cache
def spine_openings() -> tuple[tuple[float, float, float, float], ...]:
    """(x0, x1, z0, z1) of every opening through the spine inside the shell."""
    cut = F.forearm_spine().intersect(cq.Workplane().box(4 * F.R_IN, 0.2, 400.0).translate((0, 0, -150.0)))
    face = max(cut.faces("|Y").vals(), key=lambda f: f.Area())
    out = []
    for wire in face.innerWires():
        b = wire.BoundingBox()
        if max(abs(b.xmin), abs(b.xmax)) < F.R_IN:
            out.append((b.xmin, b.xmax, b.zmin, b.zmax))
    return tuple(sorted(out, key=lambda o: (o[2], o[0])))


def window() -> tuple[float, float, float, float]:
    """The spare slot's spine cutout, where the palmar leads cross to the +Y face."""
    _, _, col, z = spare_slot()
    x = col * P.SERVO_COLUMN_X
    hits = [o for o in spine_openings() if o[0] < x < o[1] and o[2] < z < o[3]]
    assert len(hits) == 1, hits
    return hits[0]


def fastener_centres() -> list[tuple[float, float]]:
    """(x, z) of each M3 clearance hole through the spine inside the shell: a head or a nut sits on each face."""
    out = []
    for x0, x1, z0, z1 in spine_openings():
        d = x1 - x0
        if abs(d - P.M3_CLEAR) < 0.2 and abs(z1 - z0 - d) < 0.2:
            out.append(((x0 + x1) / 2, (z0 + z1) / 2))
    return out


def fastener_envelopes() -> dict[str, cq.Solid]:
    r, h = P.FASTENER_ENVELOPE_D / 2, P.FASTENER_ENVELOPE_Y
    return {
        f"m3_at_{x:.1f}_{z:.1f}": cq.Solid.makeCylinder(r, 2 * h, cq.Vector(x, -h, z), cq.Vector(0, 1, 0)) for x, z in fastener_centres()
    }


def exits() -> dict[str, np.ndarray]:
    """Where each forearm servo's lead route starts: LEAD_EXIT_OFF out from the case's shaft end, at its exit height."""
    out = {}
    s = P.MG90S
    for j, (_, side, col, z) in zip(K.MG90S_JOINTS, F.slots()):
        bottom = side * (F.T2 - s.tab_height) + F.servo_y_offset(side, z)
        face = col * (P.SERVO_COLUMN_X - s.length / 2)  # the shaft's end: F.spool_axis
        out[j.code] = np.array([face - col * P.LEAD_EXIT_OFF, bottom + side * P.MG90S_LEAD_EXIT_H, z])
    m = P.MG996R
    ((_, flip, z),) = F.wrist_servos()
    face = flip * (m.length / 2 - P.WRIST_SERVO_X)  # the shaft's end: F.wrist_spool_axis
    out["J16"] = np.array([face + flip * P.LEAD_EXIT_OFF, F.T2 - m.tab_height + P.MG996R_LEAD_EXIT_H, z])
    ys = W.yaw_servo()
    end = min(ys.body_z, key=lambda e: abs(e - ys.shaft_z))
    out["J17"] = np.array([ys.x, ys.bottom_y - P.MG996R_LEAD_EXIT_H, end + np.sign(end - ys.shaft_z) * P.LEAD_EXIT_OFF])
    return out


def board_z(board: str) -> tuple[float, float]:
    z0 = F.Z_END + P.JUNCTION_Z0
    return z0, z0 + boards()[board][1] * P.STRIPBOARD_PITCH


def plug_top() -> float:
    return F.T2 + sum(P.JUNCTION_STACK)


def rows() -> dict[str, np.ndarray]:
    """The top of each servo's plug, where its lead ends: each board's first joint in the row nearest the wrist."""
    out = {}
    for board, codes in board_codes().items():
        _, z1 = board_z(board)
        for i, code in enumerate(codes):
            out[code] = np.array([boards()[board][0], plug_top(), z1 - (i + 0.5) * P.STRIPBOARD_PITCH])
    return out


def _wire_ends(board: str) -> dict[str, np.ndarray]:
    """Where a supply wire's insulation stops at a board's hub end, under its +V or ground strip. The two sit one
    wire's width apart, a little wider than the strips' pitch, and their bared ends step onto the strips."""
    z0, _ = board_z(board)
    y = F.T2 + P.JUNCTION_STACK[0] + P.JUNCTION_STACK[1] / 2
    spread = max(P.SUPPLY_WIRE_OD - P.STRIPBOARD_PITCH, 0.0) / 2 * outboard(board)
    return {
        "+V": np.array([strip_x(board, "+V") + spread, y, z0 - P.SUPPLY_WIRE_OD / 2]),
        "ground": np.array([strip_x(board, "ground") - spread, y, z0 - P.SUPPLY_WIRE_OD / 2]),
    }


SUPPLY = ("supply +V", "supply ground")
BRANCH = ("branch +V", "branch ground")
SPLICE = ("splice +V", "splice ground")
BANDS = ("band", "band radial")


def hole_tops() -> list[np.ndarray]:
    return [np.array([r * np.cos(np.radians(a)), r * np.sin(np.radians(a)), F.Z_END]) for r, a in P.ROLL_POWER_HOLES]


def supply_ends() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each supply wire: from the top of its hole in the roll hub to the ulnar board."""
    ends = _wire_ends("ulnar")
    return {name: (top, ends[pol]) for name, top, pol in zip(SUPPLY, hole_tops(), ("+V", "ground"))}


def splices() -> dict[str, np.ndarray]:
    """Where each supply wire's branch to the radial board is spliced on: a point of the wire's route."""
    return {pol: np.asarray(p, float) for pol, p in json.loads(ROUTES_FILE.read_text())["splices"].items()}


def branch_ends(splice: dict[str, np.ndarray] | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each branch: from its splice to the radial board."""
    splice = splices() if splice is None else splice
    ends = _wire_ends("radial")
    return {name: (np.asarray(splice[pol], float), ends[pol]) for name, pol in zip(BRANCH, ("+V", "ground"))}


def band_conductors(name: str) -> int:
    return len(board_codes()["ulnar" if name == "band" else "radial"])


def band_ends() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each part of the band: from the hub's slot up to its board's outboard edge at the board's first row, beside
    the signal strip, where its conductors part to their pins."""
    a = np.radians(P.ROLL_BAND_ANGLE)
    start = np.array([P.ROLL_BAND_SLOT_R * np.cos(a), P.ROLL_BAND_SLOT_R * np.sin(a), F.Z_END])
    out = {}
    for name, board in zip(BANDS, ("ulnar", "radial")):
        r = cable_size(name)[0]
        x = boards()[board][0] + outboard(board) * (board_half_width() + r + 0.3)
        out[name] = (start, np.array([x, F.T2 + r + 0.3, rows()[board_codes()[board][0]][2]]))
    return out


@dataclass(frozen=True)
class Cable:
    name: str
    points: np.ndarray
    radius: float  # how close a fixed part may come to its centreline
    edge: float  # how close a moving part may come, before LEAD_MOVING_GAP
    area: float  # its cross-section, for the fill check

    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum())


def cable_size(name: str) -> tuple[float, float, float]:
    if name in SUPPLY or name in BRANCH:
        r = P.SUPPLY_WIRE_OD / 2
    elif name in SPLICE:
        r = P.SPLICE_D / 2
    elif name in BANDS:
        r = float(np.sqrt(band_conductors(name) * P.RIBBON_PITCH * P.RIBBON_LAYER_T / (np.pi * P.BAND_PACKING)))
    else:
        return P.LEAD_T / 2, P.LEAD_W / 2, P.LEAD_W * P.LEAD_T
    return r, r, float(np.pi * r * r)


def ends(splice: dict[str, np.ndarray] | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """First and last point of every planned cable: leads, supply wires, their branches and the band."""
    out = {code: (exits()[code], rows()[code]) for code in forearm_codes()}
    out.update(supply_ends())
    out.update(branch_ends(splice))
    out.update(band_ends())
    return out


def splice_at(points: np.ndarray, i: int) -> np.ndarray:
    """A splice as a short run along its wire, centred on the wire's point i."""
    d = points[min(i + 1, len(points) - 1)] - points[max(i - 1, 0)]
    d = d / np.linalg.norm(d)
    return np.array([points[i] - d * P.SPLICE_LEN / 2, points[i] + d * P.SPLICE_LEN / 2])


def splice_cables(routes: dict[str, np.ndarray], splice: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {}
    for name, sname, pol in zip(SPLICE, SUPPLY, ("+V", "ground")):
        pts = routes[sname]
        i = int(np.argmin(np.linalg.norm(pts - splice[pol], axis=1)))
        assert np.allclose(pts[i], splice[pol], atol=0.01), (sname, pts[i], splice[pol])
        out[name] = splice_at(pts, i)
    return out


@cache
def cables() -> dict[str, Cable]:
    data = json.loads(ROUTES_FILE.read_text())["routes"]
    routes = {name: np.asarray(pts, float) for name, pts in data.items()}
    routes.update(splice_cables(routes, splices()))
    return {name: Cable(name, pts, *cable_size(name)) for name, pts in routes.items()}


def needed_length(code: str) -> float:
    """Lead length a servo needs: its route plus LEAD_SLACK for dressing it and for its plug's housing."""
    return cables()[code].length() + P.LEAD_SLACK


def extensions_needed(lead: float = min(P.MG90S_LEAD_LENGTHS)) -> tuple[str, ...]:
    """The MG90S joints whose lead is too short at this lead length, the BOM's worst case by default."""
    return tuple(j.code for j in K.MG90S_JOINTS if needed_length(j.code) > lead)


def lead_length(code: str, mg90s: float = min(P.MG90S_LEAD_LENGTHS)) -> float:
    """The lead a servo comes with: the MG996R's nominal one, or the MG90S length given."""
    return P.MG996R_LEAD_LENGTH if code in ("J16", "J17") else mg90s


def lead_fit(code: str, mg90s: float = min(P.MG90S_LEAD_LENGTHS)) -> str:
    """What a lead of this length needs: "extend" (a piece of extension lead spliced in), "shorten" (a piece cut out
    and the ends spliced, so no loop of spare lead has to be stowed) or "as is"."""
    spare = lead_length(code, mg90s) - needed_length(code)
    return "extend" if spare < 0 else "shorten" if spare > P.LEAD_SPARE_MAX else "as is"


# --- What the cables must clear -----------------------------------------------------------------
@cache
def obstacles() -> tuple[dict[str, cq.Shape], dict[str, cq.Shape]]:
    """(fixed, moving): every forearm part but the spare slot's servo and spool, the junction board and the
    fastener heads and nuts on the spine; and the box each spool and sheave turns in."""
    items = F.forearm_items()
    tag = slot_tag(*spare_slot()[:3])
    for k in (f"mg90s_{tag}", f"spool_{tag}"):
        items.pop(k)
    fixed, moving = {}, {}
    for k, wp in items.items():
        s = wp.val()
        if k.startswith(("spool", "wrist_sheave")):
            b = s.BoundingBox()
            moving[k] = cq.Solid.makeBox(b.xlen, b.ylen, b.zlen, cq.Vector(b.xmin, b.ymin, b.zmin))
        else:
            fixed[k] = s
    fixed.update(fastener_envelopes())
    return fixed, moving


@cache
def lines() -> tuple[tuple[str, np.ndarray, float, bool], ...]:
    """(name, points, radius, moving) of every liner, bare tendon and wrist rope."""
    out = []
    for r in R.routes({}) + R.thumb_rot_routes({}):
        out.append((f"liner {r.name}", np.asarray(r.liner, float), P.PTFE_TUBE_OD / 2, False))
        out += [(f"bare {r.name} {i}", np.asarray(b, float), P.TENDON_WIRE_DIAMETER / 2, True) for i, b in enumerate(r.bares)]
    for name, rope in W.ropes().items():
        out.append((f"rope {name}", np.asarray(rope.points(), float), P.WRIST_TENDON_WIRE_DIAMETER / 2, True))
    return tuple(out)


def _segment_distances(a: np.ndarray, b: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Shortest distance from segment ab to each segment A[i]B[i]."""
    d1, D2, r = b - a, B - A, a - A
    aa, ee = d1 @ d1, np.einsum("ij,ij->i", D2, D2)
    f, c, bb = np.einsum("ij,ij->i", D2, r), r @ d1, D2 @ d1
    den = aa * ee - bb * bb
    ok = den > 1e-12
    s = np.where(ok, np.clip((bb * f - c * ee) / np.where(ok, den, 1.0), 0.0, 1.0), 0.0)
    t = np.where(ee > 1e-12, (bb * s + f) / np.where(ee > 1e-12, ee, 1.0), 0.0)
    s = np.where(t < 0, np.clip(-c / aa, 0.0, 1.0), np.where(t > 1, np.clip((bb - c) / aa, 0.0, 1.0), s))
    t = np.clip(t, 0.0, 1.0)
    return np.linalg.norm(a + s[:, None] * d1 - (A + t[:, None] * D2), axis=1)


@cache
def _line_segments() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    A, B, rad, mov, names = [], [], [], [], []
    for name, pts, r, m in lines():
        for p, q in zip(pts[:-1], pts[1:]):
            A.append(p), B.append(q), rad.append(r), mov.append(m), names.append(name)
    return np.array(A), np.array(B), np.array(rad), np.array(mov), tuple(names)


def segment_gaps(a: np.ndarray, b: np.ndarray, skip: tuple[str, ...] = ()) -> list[tuple[float, str, bool]]:
    """(surface distance from the centreline, what, moving) for everything within 10 mm of segment ab."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    lo, hi = np.minimum(a, b) - 10.0, np.maximum(a, b) + 10.0
    edge = cq.Edge.makeLine(cq.Vector(*a), cq.Vector(*b)).wrapped
    out = []
    fixed, moving = obstacles()
    for group, is_moving in ((fixed, False), (moving, True)):
        for name, shape in group.items():
            if name in skip:
                continue
            bb = shape.BoundingBox()
            if bb.xmax < lo[0] or bb.xmin > hi[0] or bb.ymax < lo[1] or bb.ymin > hi[1] or bb.zmax < lo[2] or bb.zmin > hi[2]:
                continue
            out.append((BRepExtrema_DistShapeShape(edge, shape.wrapped).Value(), name, is_moving))
    A, B, rad, mov, names = _line_segments()
    d = _segment_distances(np.asarray(a, float), np.asarray(b, float), A, B) - rad
    for i in np.nonzero(d < 10.0)[0]:
        out.append((float(d[i]), names[i], bool(mov[i])))
    return out


def margins(cable: Cable) -> list[tuple[float, int, str]]:
    """(margin, segment, what) for every segment: how far each thing within reach is beyond what the cable must
    keep from it. Negative is a clash. The last segment ends on the board, so it is not checked against it, and a
    supply wire's or the band's first rises out of its hole in the hub, so it is not checked against the hub."""
    out = []
    n = len(cable.points) - 1
    for i, (a, b) in enumerate(zip(cable.points[:-1], cable.points[1:])):
        skip = tuple(f"junction_{b}" for b in boards()) if i == n - 1 else ()
        if i == 0 and (cable.name in SUPPLY or cable.name in BANDS):
            skip += ("roll_hub",)  # it rises out of its hole in the hub
        for d, what, moving in segment_gaps(a, b, skip):
            need = cable.edge + P.LEAD_MOVING_GAP if moving else cable.radius
            out.append((d - need, i, what))
    return out


# --- Fill ---------------------------------------------------------------------------------------
@cache
def grids() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boolean voxel grids, at VOXEL, inside the shell from below the hub's top up past the top tier, of what the
    cables must not enter: (fixed, moving, origin). Fixed: the shell, the hub and every fixed part, and the
    liners. Moving: the spool and sheave boxes, the bare tendons and the wrist ropes."""
    import trimesh

    lo = np.array([-F.R_IN - 1.0, -F.R_IN - 1.0, F.Z_END - 2.0])
    hi = np.array([F.R_IN + 1.0, F.R_IN + 1.0, -40.0])
    shape = np.ceil((hi - lo) / VOXEL).astype(int)
    fixed_occ, moving_occ = np.zeros(shape, bool), np.zeros(shape, bool)
    c = lo[:2] + VOXEL * (np.indices(shape[:2]).transpose(1, 2, 0) + 0.5)
    fixed_occ |= (np.hypot(c[..., 0], c[..., 1]) > F.R_IN)[:, :, None]
    fixed_occ[:, :, : int(round((F.Z_END - lo[2]) / VOXEL))] = True
    occ = moving_occ

    def mark_box(b) -> None:
        i0 = np.clip(np.floor((np.array([b.xmin, b.ymin, b.zmin]) - lo) / VOXEL).astype(int), 0, shape - 1)
        i1 = np.clip(np.ceil((np.array([b.xmax, b.ymax, b.zmax]) - lo) / VOXEL).astype(int), 0, shape)
        moving_occ[i0[0] : i1[0], i0[1] : i1[1], i0[2] : i1[2]] = True

    fixed, moving = obstacles()
    for shape_ in moving.values():
        mark_box(shape_.BoundingBox())
    occ = fixed_occ
    for shape_ in fixed.values():
        v, f = shape_.tessellate(0.05, 0.3)
        mesh = trimesh.Trimesh([(p.x, p.y, p.z) for p in v], f)
        pts = mesh.voxelized(VOXEL, max_iter=20).fill().points
        ii = np.floor((pts - lo) / VOXEL).astype(int)
        ii = ii[np.all((ii >= 0) & (ii < shape), axis=1)]
        occ[ii[:, 0], ii[:, 1], ii[:, 2]] = True
    for _, pts, r, is_moving in lines():
        occ = moving_occ if is_moving else fixed_occ
        for p, q in zip(pts[:-1], pts[1:]):
            n = max(2, int(np.linalg.norm(q - p) / (VOXEL / 2)) + 1)
            for t in np.linspace(0.0, 1.0, n):
                x = p + t * (q - p)
                i0 = np.clip(np.floor((x - r - lo) / VOXEL).astype(int), 0, shape - 1)
                i1 = np.clip(np.ceil((x + r - lo) / VOXEL).astype(int), 0, shape)
                occ[i0[0] : i1[0], i0[1] : i1[1], i0[2] : i1[2]] = True
    return fixed_occ, moving_occ, lo


def occupancy() -> tuple[np.ndarray, np.ndarray]:
    fixed_occ, moving_occ, lo = grids()
    return fixed_occ | moving_occ, lo


def crossings(cable: Cable, axis: int, value: float) -> list[np.ndarray]:
    """Where a cable's centreline crosses the plane coordinate[axis] = value."""
    out = []
    for a, b in zip(cable.points[:-1], cable.points[1:]):
        if a[axis] < value <= b[axis] or b[axis] < value <= a[axis]:  # a route's own first point is not a crossing
            t = (value - a[axis]) / (b[axis] - a[axis])
            out.append(a + t * (b - a))
    return out


def fills(axis: int, value: float) -> list[tuple[float, float, tuple[str, ...]]]:
    """(fill, free area in mm^2, cables) for each free region of the plane that cables cross."""
    from scipy import ndimage

    occ, lo = occupancy()
    k = int((value - lo[axis]) / VOXEL)
    if not 0 <= k < occ.shape[axis]:
        return []
    free = ~np.take(occ, k, axis=axis)
    lab, _ = ndimage.label(free)
    other = [i for i in range(3) if i != axis]
    found: dict[int, list[str]] = {}
    for cable in cables().values():
        for p in crossings(cable, axis, value):
            ij = np.floor((p[other] - lo[other]) / VOXEL).astype(int)
            win = lab[max(ij[0] - 2, 0) : ij[0] + 3, max(ij[1] - 2, 0) : ij[1] + 3]
            labels = [v for v in np.unique(win) if v]
            if labels:  # nearest free region: a centreline sits within two voxels of free space
                found.setdefault(int(labels[0]), []).append(cable.name)
    out = []
    for region, names in found.items():
        area = float((lab == region).sum()) * VOXEL * VOXEL
        used = sum(cables()[n].area for n in names)
        out.append((used / area, area, tuple(sorted(names))))
    return out


# --- Solids for the assembly --------------------------------------------------------------------
def solid(cable: Cable) -> cq.Shape:
    """The cable as a round tube of its fixed-part radius, for the assembled hand's STEP: a circle swept along the
    route with rounded corners, or, where a corner is too tight for a valid sweep, a cylinder for each run and a
    sphere at each corner, left unfused (a boolean of tangent spheres and cylinders can drop most of the tube)."""
    pts = [cq.Vector(*map(float, p)) for p in cable.points]
    d = (pts[1] - pts[0]).normalized()
    side = d.cross(cq.Vector(0, 0, 1) if abs(d.z) < 0.9 else cq.Vector(1, 0, 0))
    want = np.pi * cable.radius**2 * cable.length()
    tube = None
    with contextlib.suppress(Exception):  # OCCT raises plain errors on a failed sweep; fall back below
        tube = (
            cq.Workplane(cq.Plane(origin=pts[0], xDir=side, normal=d))
            .circle(cable.radius)
            .sweep(cq.Workplane().add(cq.Wire.makePolygon(pts)), transition="round")
            .val()
        )
    if tube is not None and tube.isValid() and len(tube.Solids()) == 1 and abs(tube.Volume() / want - 1) < 0.05:
        return tube
    parts = []
    for a, b in zip(cable.points[:-1], cable.points[1:]):
        v = b - a
        n = float(np.linalg.norm(v))
        if n > 1e-6:
            parts.append(cq.Solid.makeCylinder(cable.radius, n, cq.Vector(*a), cq.Vector(*(v / n))))
    parts += [cq.Solid.makeSphere(cable.radius, cq.Vector(*p), angleDegrees1=-90, angleDegrees2=90) for p in cable.points[1:-1]]
    return cq.Compound.makeCompound(parts)
