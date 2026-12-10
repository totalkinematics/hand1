"""Tendon routes (cad/routes.py; decisions M20, M21).

A route is a polyline through the CAD. These tests hold each one to the parts it runs in
(a seat takes its liner, a bore passes its rope), keep it clear of every other part over
the joint ranges that move anything near it, and hold every wrap and bend to a ratio a
cable maker gives for 7x7 rope.

Clearances are measured on the committed STLs, posed by cad/kinematics.py, with trimesh's
FCL collision manager: a rope or a liner is a tube of its own radius. tests/test_cad.py
holds the STLs to the CAD. The servos are not printed, so their nominal envelopes come
from cad/forearm.py. The seats themselves are probed on CAD solids built fresh here.
"""

from __future__ import annotations

import itertools
import math
import re
from pathlib import Path

import cadquery as cq
import numpy as np
import pytest
import trimesh

from cad import forearm as F
from cad import kinematics as K
from cad import palm, routes, thumb
from cad import parameters as P
from cad import wrist as W
from cad import wrist_bay
from tools import attic
from tools import loads as L

ROOT = Path(__file__).resolve().parents[1]
HT = P.PALM_THICKNESS / 2
FLOOR_TOP = -HT + P.PALM_CAVITY_FLOOR
LINER, ROPE = routes.LINER_R, routes.ROPE_R
J13, J14, J15 = (P.JOINT_BY_NAME[n] for n in ("thumb_cmc_rot", "thumb_cmc_abd", "thumb_mcp_flex"))
J16, J17 = P.JOINT_BY_NAME["wrist_pitch"], P.JOINT_BY_NAME["wrist_yaw"]
overlap = W._overlap


def tube(pts: np.ndarray, radius: float) -> trimesh.Trimesh:
    """A polyline as a solid tube of the given radius (64-sided so inscribed error <= 0.0012 mm on Ø2 mm liners; NEON-R18-2, OPUS-R18-4)."""
    segs = [trimesh.creation.cylinder(radius=radius, segment=[a, b], sections=64) for a, b in zip(pts[:-1], pts[1:]) if np.linalg.norm(b - a) > 1e-6]
    return trimesh.util.concatenate(segs)


def arc_length(pts: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])


def cq_mesh(wp: cq.Workplane) -> trimesh.Trimesh:
    """A CAD solid as a mesh, for the collision manager."""
    verts, tris = wp.val().tessellate(0.05, 0.2)
    return trimesh.Trimesh([(v.x, v.y, v.z) for v in verts], tris)


class Scene:
    """Every printed part at a pose, less the parts a route is allowed to touch, plus any
    bought part given as (name, mesh, the link it is fixed to)."""

    def __init__(self, meshes: dict[str, trimesh.Trimesh], skip: tuple[str, ...] = (), extras: tuple = ()):
        self.mgr = trimesh.collision.CollisionManager()
        self.names = [i.name for i in K.INSTANCES if i.name not in skip]
        self.extras = [(name, link) for name, _, link in extras if name not in skip]
        for i in K.INSTANCES:
            if i.name not in skip:
                self.mgr.add_object(i.name, meshes[i.stl], np.eye(4))
        for name, mesh, _ in extras:
            if name not in skip:
                self.mgr.add_object(name, mesh, np.eye(4))

    def gap(self, q: dict[str, float] | None, body: trimesh.Trimesh) -> tuple[float, str]:
        """Smallest distance from the body to any part at pose q, and that part's name."""
        T = K.instance_transforms(q)
        for name in self.names:
            self.mgr.set_transform(name, T[name])
        links = K.link_transforms(q)
        for name, link in self.extras:
            self.mgr.set_transform(name, links[link])
        return self.mgr.min_distance_single(body, return_name=True)


@pytest.fixture(scope="module")
def meshes() -> dict[str, trimesh.Trimesh]:
    return {s: trimesh.load(ROOT / "stl" / s, force="mesh") for s in {i.stl for i in K.INSTANCES}}


@pytest.fixture(scope="module")
def palm_cad() -> cq.Workplane:
    return palm.palm()


def along(seat: palm.RotSeat, xy: tuple[float, float], s: float) -> tuple[float, float, float]:
    """The point s mm past xy along a J13 rope's axis, towards the cavity."""
    return (xy[0] + s * seat.d[0], xy[1] + s * seat.d[1], seat.z)


def rod(seat: palm.RotSeat, a, b, radius: float, bore: float = 0.0) -> cq.Workplane:
    """Cylinder (a ring, with a bore) on a J13 rope's axis between two points on it."""
    a, b = cq.Vector(*a), cq.Vector(*b)
    out = cq.Workplane("XY").add(cq.Solid.makeCylinder(radius, (b - a).Length, a, b - a))
    return out.cut(cq.Workplane("XY").add(cq.Solid.makeCylinder(bore, (b - a).Length + 2.0, a - (b - a).normalized(), b - a))) if bore else out


# --- Thumb rotation (J13): the seats ----------------------------------------------------
def test_j13_ropes_leave_the_drum_on_opposite_tangents_in_their_groove_planes():
    seats, grooves = palm.rot_seats(), thumb.drum_grooves()
    assert len(seats) == len(grooves) == 2 and sorted(s.sense for s in seats) == [-1, 1], "the pair must turn the drum both ways"
    assert thumb.pinion_origin()[:2] == grooves[0][:2] == grooves[1][:2]
    for seat, (cx, cy, cz), x_floor in zip(seats, grooves, P.THUMB_ROT_SEAT_X):
        assert seat.z == pytest.approx(cz), "the rope leaves the plane of its groove"
        tx, ty = seat.tangent[0] - cx, seat.tangent[1] - cy
        assert math.hypot(tx, ty) == pytest.approx(P.SERVO_SPOOL_PCD / 2)  # on the drum's pitch circle
        assert tx * seat.d[0] + ty * seat.d[1] == pytest.approx(0.0, abs=1e-9), "the rope is not tangent to the drum"
        assert (tx * seat.d[1] - ty * seat.d[0] > 0) == (seat.sense > 0)  # and on the side its sense says
        assert math.hypot(*seat.d) == pytest.approx(1.0) and seat.d[1] > 0.5, "the rope meets the palm at a workable angle"
        s_floor = (FLOOR_TOP - seat.tangent[1]) / seat.d[1]
        assert seat.tangent[0] + s_floor * seat.d[0] == pytest.approx(x_floor)
        assert seat.face[1] == pytest.approx(-HT)
        assert math.dist(seat.mouth, seat.shoulder) == pytest.approx(P.LINER_SEAT_FLOOR)
        assert math.dist(seat.shoulder, seat.opening) == pytest.approx(P.LINER_SEAT_DEPTH)
        assert seat.opening[1] > FLOOR_TOP, "the liner must leave its seat inside the cavity"
        flange = math.sqrt((P.SPOOL_FLANGE_D / 2) ** 2 - (P.SERVO_SPOOL_PCD / 2) ** 2)  # tangent run still between the flanges
        assert math.dist(seat.tangent, seat.face) >= flange + P.CLEARANCE, "the palm would meet the drum's flange"
    for route in routes.thumb_rot_routes():  # the bare run is one straight line: no fleet angle, no guide to rub on
        v = np.diff(route.bares[0], axis=0)
        assert np.allclose(np.cross(v[0], v[1:]), 0.0, atol=1e-9) and np.all(v @ v[0] >= 0) and v[0] @ v[0] > 0


def test_j13_seats_take_a_liner_to_the_shoulder_and_pass_the_rope(palm_cad):
    seats = palm.rot_seats()
    for seat in seats:
        liner = rod(seat, along(seat, seat.shoulder, 0.05), along(seat, seat.opening, 4.0), LINER)
        assert overlap(palm_cad, liner) == pytest.approx(0.0, abs=1e-6), "a liner does not enter its seat"
        ring = rod(seat, along(seat, seat.shoulder, -0.6), along(seat, seat.shoulder, -0.1), LINER, bore=P.TENDON_BORE / 2 + 0.25)
        assert overlap(palm_cad, ring) == pytest.approx(ring.val().Volume(), rel=0.02), "the seat has no shoulder"
        rope = rod(seat, along(seat, seat.face, -4.0), along(seat, seat.opening, 4.0), ROPE)
        assert overlap(palm_cad, rope) == pytest.approx(0.0, abs=1e-6), "the rope does not pass its seat"
        # the boss closes the seat all round, for its whole depth, with two perimeters of wall
        grip = rod(seat, along(seat, seat.shoulder, 0.1), along(seat, seat.opening, -0.1), P.PTFE_BORE / 2 + palm.ROT_SEAT_WALL - 0.05, bore=P.PTFE_BORE / 2 + 0.05)
        assert overlap(palm_cad, grip) == pytest.approx(grip.val().Volume(), rel=0.01), "the seat is open on one side"
        skin = min(xy[1] for xy in (seat.shoulder, seat.opening)) - abs(seat.d[0]) * P.PTFE_BORE / 2 + HT
        assert skin >= palm.ROT_SEAT_WALL - 1e-9, "the seat breaks through the palmar face"
    assert palm.ROT_SEAT_WALL == 2 * P.NOZZLE


def test_j13_seats_keep_their_walls_and_the_boss_prints_on_the_floor(palm_cad):
    a, b = palm.rot_seats()
    pa = np.array([along(a, a.mouth, s) for s in np.linspace(0.0, P.LINER_SEAT_FLOOR + P.LINER_SEAT_DEPTH, 60)])
    pb = np.array([along(b, b.mouth, s) for s in np.linspace(0.0, P.LINER_SEAT_FLOOR + P.LINER_SEAT_DEPTH, 60)])
    apart = float(np.min(np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2)))
    assert apart >= P.PTFE_BORE + 2 * P.NOZZLE, f"the two J13 seats are {apart:.2f} mm apart"
    z0, z1 = palm.comb_z()  # and from the comb's seats, which run along Z
    comb = np.array([(x, y, z) for x, y in palm.liner_seats().values() for z in np.linspace(z0, z1, 12)])
    for pts in (pa, pb):
        apart = float(np.min(np.linalg.norm(pts[:, None, :] - comb[None, :, :], axis=2)))
        assert apart >= P.PTFE_BORE + 2 * P.NOZZLE, f"a J13 seat is {apart:.2f} mm from a seat of the comb"
    boss = palm.rot_boss().val().BoundingBox()
    assert boss.ymin >= FLOOR_TOP - 0.5 - 1e-6, "the boss shows on the palmar face"
    assert boss.ymax <= HT - P.PALM_COVER_T - P.ROUTE_CLEARANCE  # under the cover
    assert boss.xmax <= P.THENAR_X0 - P.MIN_WALL and boss.zmin >= P.WRIST_TO_PALM + P.PALM_PROX_WALL  # in the cavity, clear of the thenar pocket
    bb = palm_cad.val().BoundingBox()
    assert (bb.xlen, bb.ylen) == pytest.approx((P.PALM_WIDTH, P.PALM_THICKNESS)), "nothing stands proud of the palm"
    # every layer of the boss rests on the one under it when the palm is printed palmar face down
    for seat in (a, b):
        nx, ny = seat.normal
        w = P.PTFE_BORE / 2 + palm.ROT_SEAT_WALL
        top = [(p[0] + s * w * nx, p[1] + s * w * ny) for p in (seat.mouth, seat.opening) for s in (1, -1)]
        for x, y in top:
            if y > FLOOR_TOP:
                assert palm_cad.solids().val().isInside(cq.Vector(x, (y + FLOOR_TOP) / 2 - 0.05, seat.z)), "the boss overhangs"


def test_palm_comb_stands_clear_of_the_j13_liners_planes():
    """The J13 liners leave their seats in the planes of the drum's grooves and cross in front of
    the comb: the comb's face must be past the farther plane by a liner's radius and the clearance."""
    need = max(z for _, _, z in thumb.drum_grooves()) + LINER + P.ROUTE_CLEARANCE
    assert palm.comb_z()[0] >= need, f"comb face at {palm.comb_z()[0]:.2f}, needed {need:.2f}"
    assert palm.comb_z()[0] == pytest.approx(P.WRIST_TO_PALM + P.PALM_PROX_WALL + P.PALM_COMB_GAP)


# --- Thumb rotation (J13): the route -----------------------------------------------------
def thumb_poses() -> list[dict[str, float]]:
    """J13 over its range with the thumb's two flex joints at their ends and middle, then the
    fingers closed, then the wrist at its corners."""
    out = []
    for a13 in np.linspace(J13.lo, J13.hi, 9):
        for a14, a15 in itertools.product((J14.lo, (J14.lo + J14.hi) / 2, J14.hi), (J15.lo, (J15.lo + J15.hi) / 2, J15.hi)):
            out.append({J13.name: float(a13), J14.name: a14, J15.name: a15})
    fist = {f"{f}_{j}": P.JOINT_BY_NAME[f"{f}_{j}"].hi for f in P.FINGER_NAMES for j in ("mcp_flex", "pip_flex")}
    out += [{**fist, J13.name: a} for a in (J13.lo, J13.hi)]
    out += [{J16.name: p, J17.name: y} for p, y in itertools.product((J16.lo, J16.hi), (J17.lo, J17.hi))]
    return out


def test_j13_bare_ropes_clear_every_other_part_over_the_thumbs_range(meshes):
    """From the drum to the palm each rope runs in the open under the palm. Nothing may come
    within ROUTE_CLEARANCE of it: not the rotor, the yoke or the thumb as J13, J14 and J15 turn."""
    scene = Scene(meshes, skip=("palm", "thumb_pinion"))  # it leaves the pinion's groove and enters the palm's bore
    worst = (math.inf, "", {})
    for q in thumb_poses():
        for route in routes.thumb_rot_routes(q):
            gap, name = scene.gap(q, tube(route.bares[0][:2], ROPE))
            worst = min(worst, (gap, name, q), key=lambda w: w[0])
    assert worst[0] >= P.ROUTE_CLEARANCE, f"{worst[1]} is {worst[0]:.2f} mm from a J13 rope at {worst[2]}"
    assert worst[0] == pytest.approx(3.35, abs=0.05) and worst[1] == "thumb_rotor"  # the figure decisions M20 quotes


def test_j13_liners_turn_into_the_wrist_tunnel(meshes):
    liners = [routes.thumb_rot_palm_liner(k) for k in range(2)]
    mouth = P.WRIST_TO_PALM + P.PALM_PROX_WALL
    room = P.WRIST_TUNNEL_DIAMETER / 2 - LINER
    for k, pts in enumerate(liners):
        assert pts[-1][2] == pytest.approx(routes.TUNNEL_EXIT_Z)
        end = np.diff(pts[-2:], axis=0)[0]
        assert np.allclose(end / np.linalg.norm(end), (0.0, 0.0, -1.0)), "the liner leaves the tunnel along it"
        inside = pts[pts[:, 2] <= mouth]
        r = float(np.hypot(inside[:, 0], inside[:, 1]).max())
        assert r <= room - P.CLEARANCE, f"J13 liner {k} is {r:.2f} mm off the tunnel's axis, {room:.2f} mm fits"
        assert routes.radius_of_curvature(pts[1:]) >= P.LINER_BEND_RADIUS - 1e-6
    a, b = (np.array([p + (q - p) * t for p, q in zip(pts[1:-1], pts[2:]) for t in np.linspace(0, 1, 6)]) for pts in liners)
    apart = float(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)))
    assert apart >= P.PTFE_TUBE_OD + P.CLEARANCE, f"the two J13 liners pass {apart:.2f} mm apart, centre to centre"
    # Past its seat a liner touches nothing in the palm, and stays ROUTE_CLEARANCE from everything else.
    home = Scene(meshes, skip=tuple(i.name for i in K.INSTANCES if i.name not in ("palm", "wrist_hand_mount")))
    palm_only = Scene(meshes, skip=tuple(i.name for i in K.INSTANCES if i.name != "palm"))
    cover_only = Scene(meshes, skip=tuple(i.name for i in K.INSTANCES if i.name != "palm_cover"))
    rest = Scene(meshes, skip=("palm", "wrist_hand_mount"))
    worst_palm, worst_cover = math.inf, math.inf
    for q in (None, {J13.name: J13.hi}, {J13.name: J13.hi, J14.name: J14.hi, J15.name: J15.hi}):
        hand = K.link_transforms(q)["hand"]
        for k in range(2):
            liner = routes.apply(hand, routes.thumb_rot_palm_liner(k))
            free = liner[arc_length(liner) >= P.LINER_SEAT_DEPTH + 1.0]
            tmesh = tube(free, LINER)
            gap, name = home.gap(q, tmesh)
            assert gap >= P.CLEARANCE, f"J13 liner {k} is {gap:.2f} mm from the {name}"
            gap, name = rest.gap(q, tmesh)
            assert gap >= P.ROUTE_CLEARANCE, f"J13 liner {k} is {gap:.2f} mm from {name} at {q}"
            if q is None:
                worst_palm = min(worst_palm, palm_only.gap(None, tmesh)[0])
                worst_cover = min(worst_cover, cover_only.gap(None, tmesh)[0])
    row_m20 = next(ln for ln in (ROOT / "docs" / "decisions.md").read_text().splitlines() if ln.startswith("| M20 |"))
    m_m20 = re.search(r"keeps (\d+\.\d+) mm from the palm, at the tunnel's mouth, and (\d+\.\d+) mm from the cover", row_m20)
    assert m_m20, f"OPUS-R24-1: docs/decisions.md M20 missing J13 palm/cover clearances: {row_m20}"
    assert m_m20.group(1) == f"{worst_palm:.2f}", f"M20 palm clearance {m_m20.group(1)} != live {worst_palm:.4f}"
    assert m_m20.group(2) == f"{worst_cover:.1f}", f"M20 cover clearance {m_m20.group(2)} != live {worst_cover:.4f}"


def test_wraps_and_bends_meet_the_cable_makers_ratios():
    """Sava: 40 times the rope for a 7x7 pulley's root to maximise life, and low life under 16.
    The new bends meet 40. The drum, like the spec's spools, sits between the two."""
    assert (P.ROPE_7X7_SHEAVE_RATIO, P.ROPE_7X7_SHEAVE_RATIO_FLOOR) == (40.0, 16.0)  # the page's figures
    assert P.LINER_BEND_RADIUS == pytest.approx(P.ROPE_7X7_SHEAVE_RATIO * P.TENDON_WIRE_DIAMETER / 2 + P.PTFE_TUBE_ID / 2) == 10.5
    everything = routes.routes()
    assert len(everything) == 30 == 2 * len(K.MG90S_JOINTS)
    for route in everything:
        assert routes.liner_bend_ratio(route.bend_radius) >= P.ROPE_7X7_SHEAVE_RATIO - 1e-6, route.name
        assert len(route.wraps) == len(route.root_radii) == len(route.bares) == (2 if route.joint == "thumb_cmc_rot" else 1)
        for root in route.root_radii:  # the drum and every spool: over the floor, and under the figure for a long life
            assert routes.sheave_ratio(root) >= P.ROPE_7X7_SHEAVE_RATIO_FLOOR, route.name
            assert routes.sheave_ratio(root) == pytest.approx(27.0) == routes.sheave_ratio(P.SERVO_SPOOL_PCD / 2 - P.TENDON_WIRE_DIAMETER / 2)
    for route in routes.thumb_rot_routes():
        assert np.allclose(np.linalg.norm(route.wraps[0][:, :2] - np.array(thumb.pinion_origin()[:2]), axis=1), P.SERVO_SPOOL_PCD / 2)
    row = next(ln for ln in (ROOT / "docs" / "decisions.md").read_text().splitlines() if ln.startswith("| M20 |"))
    assert "27 times" in row and "40 times" in row and "sixteen" in row, "decisions M20 must say the drum and spools are under Sava's 40"


# --- Row combs and the throat (decisions M21): the seats ----------------------------------
SEATS = F.row_seats()


@pytest.fixture(scope="module")
def spine_cad() -> cq.Workplane:
    return F.forearm_spine()


OUTER_GRIP = P.LINER_SEAT_DEPTH - 0.1  # mm of an outer seat's depth that the comb closes all round (full 3.0 mm depth since R19 NEON-R18-1)


def xz_rod(seat: F.RowSeat, a: tuple[float, float], b: tuple[float, float], radius: float, bore: float = 0.0) -> cq.Workplane:
    """Cylinder (a ring, with a bore) on a row seat's axis between two (x, z) points on it."""
    return rod(seat, seat.at(a), seat.at(b), radius, bore)


def back(seat: F.RowSeat, xz: tuple[float, float], s: float) -> tuple[float, float]:
    """The point s mm from xz along a row seat's axis, away from the spool."""
    return (xz[0] - s * seat.d[0], xz[1] - s * seat.d[1])


def test_every_rope_meets_its_spool_in_its_grooves_plane_on_a_tangent():
    """No fleet angle and no guide to rub on: each rope's bare run is one straight line in the
    plane of its groove, tangent to the spool's pitch circle, and a spool's two ropes leave it on
    opposite sides so that one servo pulls either."""
    assert len(SEATS) == 32 and [s.joint for s in SEATS[::2]] == F.slot_joints() and sum(s.joint == "spare" for s in SEATS) == 2
    r = P.SERVO_SPOOL_PCD / 2
    for (_, side, col, z), inner, outer in zip(F.slots(), SEATS[::2], SEATS[1::2]):
        ax, ay, az = F.spool_axis(side, col, z)
        assert (inner.kind, outer.kind) == ("inner", "outer") and inner.centre == outer.centre == (ax, az)
        assert inner.y == pytest.approx(ay + side * P.SPOOL_HEIGHT / 3) and outer.y == pytest.approx(ay + side * 2 * P.SPOOL_HEIGHT / 3)
        turns = []
        for seat in (inner, outer):
            tx, tz = seat.tangent[0] - ax, seat.tangent[1] - az
            assert math.hypot(tx, tz) == pytest.approx(r), "the rope does not meet the pitch circle"
            assert tx * seat.d[0] + tz * seat.d[1] == pytest.approx(0.0, abs=1e-9), "the rope is not tangent to its spool"
            assert math.hypot(*seat.d) == pytest.approx(1.0) and seat.d[1] < 0 and seat.tilt_deg <= 25.0
            assert math.dist(seat.mouth, seat.shoulder) == pytest.approx(P.LINER_SEAT_FLOOR)
            assert math.dist(seat.shoulder, seat.opening) == pytest.approx(P.LINER_SEAT_DEPTH)
            assert math.dist(seat.mouth, (ax, az)) >= P.SPOOL_FLANGE_D / 2 + P.CLEARANCE, "the comb would meet the spool's flange"
            turns.append(tx * seat.d[1] - tz * seat.d[0] > 0)
        assert turns[0] != turns[1], "the pair must turn the spool both ways"
        assert abs(inner.tangent[0]) < abs(ax) < abs(outer.tangent[0])  # one inside the spool, one outside it
    for route in routes.routes():
        bare = route.bares[-1]
        v = np.diff(bare, axis=0)
        assert np.allclose(np.cross(v[0], v[1:]), 0.0, atol=1e-9) and np.all(v @ v[0] > 0), f"{route.name}: the bare run bends"
        assert np.ptp(bare[:, 1]) == pytest.approx(0.0, abs=1e-9), f"{route.name}: the rope leaves its groove's plane"


def test_row_combs_seat_every_liner_and_pass_every_rope(spine_cad):
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON

    assert F.ROW_COMB_T == pytest.approx(2.10) and len(F.comb_rows()) == 8
    liners = together([xz_rod(s, back(s, s.shoulder, 0.05), back(s, s.opening, 4.0), LINER) for s in SEATS])
    assert overlap(spine_cad, liners) == pytest.approx(0.0, abs=1e-6), "a liner does not enter its seat"
    rings = together([xz_rod(s, back(s, s.shoulder, -0.6), back(s, s.shoulder, -0.1), LINER, bore=P.TENDON_BORE / 2 + 0.25) for s in SEATS])
    assert overlap(spine_cad, rings) == pytest.approx(volume(rings), rel=0.02), "a seat has no shoulder"
    ropes = together([xz_rod(s, back(s, s.mouth, -4.0), back(s, s.opening, 4.0), ROPE) for s in SEATS])
    assert overlap(spine_cad, ropes) == pytest.approx(0.0, abs=1e-6), "a rope does not pass its seat"
    # NEON-R18-1 & OPUS-R19-2: Per-seat collar check directly on the final cut printed
    # forearm_spine() solid (NEVER pool all 32 seats under rel=0.01, and NEVER probe only the
    # stand-alone row_comb() before wrist_bay.spine_cuts()!). Every inner AND outer seat on every
    # row comb must keep its full 0.80 mm (ROW_COMB_WALL = 2 * NOZZLE) 360-deg solid PETG enclosure
    # across its entire 3.0 mm depth, with zero open bores and zero < NOZZLE foil walls.
    grip = lambda s: P.LINER_SEAT_DEPTH - 0.1 if s.kind == "inner" else OUTER_GRIP  # noqa: E731
    spine_solids = spine_cad.solids().vals()
    assert len(spine_solids) == 1, f"forearm_spine() expected 1 solid, got {len(spine_solids)}"
    clf = BRepClass3d_SolidClassifier(spine_solids[0].wrapped)
    r_bore = P.PTFE_BORE / 2.0
    for s in SEATS:
        collar = xz_rod(
            s,
            back(s, s.shoulder, 0.1),
            back(s, s.shoulder, grip(s)),
            r_bore + P.ROW_COMB_WALL - 0.05,
            bore=r_bore + 0.05,
        )
        ov_c = overlap(spine_cad, collar)
        assert ov_c == pytest.approx(collar.val().Volume(), rel=1e-3), (
            f"NEON-R18-1/OPUS-R19-2: {s.joint} ({s.kind}, z={s.centre[1]:.2f}) missing collar wall on forearm_spine() ({ov_c:.4f}/{collar.val().Volume():.4f} mm^3)"
        )
        # Direct BRepClass3d 360-deg wall-thickness audit on final forearm_spine() along s = 0.1..2.9 mm (zero open bores, zero < NOZZLE foil walls)
        ux, uz = -s.d[0], -s.d[1]
        wx, wz = -s.d[1], s.d[0]
        for depth_s in (0.2, 1.0, 1.8, 2.4, 2.9):
            cx, cy, cz = s.shoulder[0] + depth_s * ux, s.y, s.shoulder[1] + depth_s * uz
            for ai in range(18):
                ang = math.radians(ai * 20)
                ca, sa = math.cos(ang), math.sin(ang)
                rx, ry, rz = sa * wx, ca, sa * wz
                for probe_w in (0.02, P.NOZZLE, P.ROW_COMB_WALL - 0.02):
                    clf.Perform(gp_Pnt(cx + (r_bore + probe_w) * rx, cy + (r_bore + probe_w) * ry, cz + (r_bore + probe_w) * rz), 1e-6)
                    assert clf.State() in (TopAbs_IN, TopAbs_ON), (
                        f"NEON-R18-1/OPUS-R19-2: {s.joint} ({s.kind}) wall breached/thinned on forearm_spine() at s={depth_s:.1f} ang={ai*20} w={probe_w:.2f}"
                    )
    # The liners of the rows further down pass each comb on the forearm's axis: through its gate, or over it.
    passing = []
    for side, z_row in F.comb_rows():
        z0, z1 = F.row_comb_z(z_row)
        passing += [zcyl(LINER, z0 - 2.0, z1 + F.SEAT_LEN, 0.0, side * y) for y in P.LANE_INNER_LOW_Y_BY_SIDE[side]]
        passing += [zcyl(LINER, z0 - 2.0, z1 + F.SEAT_LEN, x, side * y) for x, y in P.LANE_INNER_HIGH_XY]
    assert overlap(spine_cad, together(passing)) == pytest.approx(0.0, abs=1e-6), "a comb stands in a lane"
    for side in (1, -1):
        g0, g1 = P.ROW_COMB_GATE_BY_SIDE[side]
        low_y = P.LANE_INNER_LOW_Y_BY_SIDE[side]
        assert min(low_y) - LINER - g0 >= P.CLEARANCE - 1e-9 and g1 - max(low_y) - LINER >= P.CLEARANCE - 1e-9
    for a, b in itertools.combinations(SEATS, 2):  # two perimeters between any two seats
        if a.side == b.side and a.centre[1] == b.centre[1]:
            pa = np.array([a.at(back(a, a.mouth, t)) for t in np.linspace(0.0, F.SEAT_LEN, 12)])
            pb = np.array([b.at(back(b, b.mouth, t)) for t in np.linspace(0.0, F.SEAT_LEN, 12)])
            assert float(np.min(np.linalg.norm(pa[:, None] - pb[None], axis=2))) >= P.PTFE_BORE + 2 * P.NOZZLE


def together(solids: list[cq.Workplane]) -> cq.Workplane:
    out = solids[0]
    for s in solids[1:]:
        out = out.union(s)
    return out


def volume(wp: cq.Workplane) -> float:
    return sum(s.Volume() for s in wp.solids().vals())


def test_row_combs_stand_clear_of_the_servos_and_let_them_drop_in(spine_cad):
    """Each comb keeps ROW_COMB_GAP from the cutout on each side, and at least that from every servo
    body and spool. A servo still drops into its cutout from its own face: its body and tabs,
    swept out along that face's normal, meet nothing of the spine."""
    servos = [(side, F.mg90s_envelope(side, col, z)) for _, side, col, z in F.slots()]
    spools_by_par = {par: F.servo_spool(par) for par in F.SERVO_SPOOL_PARITIES}
    spools = [F.place_spool(spools_by_par[F.servo_spool_parity(side, col)], side, col, z) for _, side, col, z in F.slots()]
    for side, z_row in F.comb_rows():
        comb = F.row_comb(side, z_row).val()
        z0, z1 = F.row_comb_z(z_row)
        assert z0 - (z_row + P.MG90S.width / 2 + P.CLEARANCE) == pytest.approx(P.ROW_COMB_GAP)
        gap = min(comb.distance(body.val()) for _, body in servos)
        assert gap >= P.ROW_COMB_GAP - 1e-6, f"the comb above z = {z_row} is {gap:.2f} mm from a servo"
        gap = min(comb.distance(sp.val()) for sp in spools)
        assert gap >= P.ROW_COMB_GAP - 1e-6, f"the comb above z = {z_row} is {gap:.2f} mm from a spool"
    reach = P.FOREARM_DIAMETER
    s = P.MG90S
    for _, side, col, z in F.slots():
        body = F.mg90s_envelope(side, col, z)
        bb = body.val().BoundingBox()
        y_seat = side * F.T2 + F.servo_y_offset(side, z)
        y0, y1 = (y_seat + 0.01, reach) if side > 0 else (-reach, y_seat - 0.01)
        path = palm._box(bb.xmin, bb.xmax, y0, y1, bb.zmin, bb.zmax)  # the tabs' outline, from the tab seat face outwards
        assert overlap(spine_cad, path) == pytest.approx(0.0, abs=1e-6), "a row comb is in a servo's way into its cutout"
    for name, flip, z in F.wrist_servos():
        bb = F.wrist_servo_envelope(flip, z).val().BoundingBox()
        assert overlap(spine_cad, palm._box(bb.xmin, bb.xmax, F.T2 + 0.01, reach, bb.zmin, bb.zmax)) == pytest.approx(0.0, abs=1e-6), name
    assert s.width + 2 * P.CLEARANCE + 2 * P.ROW_COMB_GAP + F.ROW_COMB_T == pytest.approx(P.SERVO_TIER_PITCH / 2)


def test_throat_holds_every_liner_inside_the_wrist_bases_bore(spine_cad):
    places = {side: F.throat_slots(side) for side in (1, -1)}
    assert all(len(v) == sum(n for _, n in P.THROAT_ROWS) for v in places.values())
    assert F.THROAT_Z == (F.Z_TOP, F.Z_TOP + P.WRIST_BASE_T)
    for side in (1, -1):
        xy = places[side]
        for a, b in itertools.combinations(xy, 2):
            assert math.dist(a, b) >= P.LINER_LANE_PITCH - 1e-9
        assert min(abs(y) for _, y in xy) - LINER - F.T2 == pytest.approx(P.CLEARANCE)  # the first row lies off the spine's face
        liners = together([zcyl(LINER, F.Z_TOP - 3.0, F.THROAT_Z[1] + 3.0, x, y) for x, y in xy[:: 2]])
        liners = liners.union(together([zcyl(LINER, F.Z_TOP - 3.0, F.THROAT_Z[1] + 3.0, x, y) for x, y in xy[1::2]]))
        assert overlap(spine_cad, liners) == pytest.approx(0.0, abs=1e-6), "a liner does not pass the throat"
        used = {place for place, _ in P.THROAT_PLAN[side].values()}
        want = {routes.plan_key(s) for s in SEATS if s.side == side and s.joint != "spare"}
        assert set(P.THROAT_PLAN[side]) == want and len(used) == len(want) and used <= set(range(len(xy))), "THROAT_PLAN is not one place per liner"
        assert all(0.0 <= delay <= P.ATTIC_STEP for _, delay in P.THROAT_PLAN[side].values())
    assert overlap(spine_cad, F.throat()) == pytest.approx(volume(F.throat()), rel=1e-3), "the throat is not on the spine"
    frame = F.throat().val()
    bb = frame.BoundingBox()
    corner = max(math.hypot(x, y) for x in (bb.xmin, bb.xmax) for y in (bb.ymin, bb.ymax))
    assert corner <= P.WRIST_BASE_BORE / 2 - P.ROUTE_CLEARANCE, f"the throat's corner is {corner:.2f} mm from the axis in a {P.WRIST_BASE_BORE / 2} mm bore"
    assert frame.distance(W.wrist_base().val()) >= P.ROUTE_CLEARANCE
    band = P.WRIST_PITCH_ANCHOR_X - P.WRIST_SECTOR_W / 2  # the pitch sectors sweep past the base's bore from here towards +X
    assert max(x for xy in places.values() for x, _ in xy) + LINER + P.ROUTE_CLEARANCE <= band, "a place in the throat is under the pitch sectors"


zcyl = thumb._zcyl


# --- The attic (decisions M21) ---------------------------------------------------------------
def test_attic_is_as_short_as_the_liners_bends_allow():
    """SERVO_TOP_MARGIN is the least, to half a millimetre, at which every liner's S-bend across
    the attic fits at LINER_BEND_RADIUS. It was 2.5 mm, which no liner can be routed in: see the
    next test for why that does not rest on the bend radius chosen here."""
    need = routes.attic_need()
    assert need <= P.SERVO_TOP_MARGIN < need + 0.5, f"SERVO_TOP_MARGIN is {P.SERVO_TOP_MARGIN}, the liners need {need:.2f}"
    assert routes.attic_span() >= 2 * P.LINER_BEND_RADIUS  # the outer liners move further sideways than two bend radii
    assert P.FOREARM_ATTIC == P.SERVO_TOP_MARGIN - 2.5 and P.FOREARM_SHELL_LENGTH == P.FOREARM_LENGTH + P.FOREARM_WRIST_BAY + P.FOREARM_ATTIC
    for seat in SEATS:  # and each liner's run across it is built with that bend and no tighter
        if seat.joint != "spare":
            place, delay = routes.throat_plan()[(seat.joint, seat.kind)]
            run = routes.attic_run(seat, place, delay)
            assert routes.radius_of_curvature(run) >= P.LINER_BEND_RADIUS - 1e-6
            assert np.allclose(run[-1], routes.attic_exit(seat))


def test_first_row_of_servos_could_not_stay_under_the_wrist():
    """Why the servos moved (the brief allows it only if a path cannot be routed otherwise). With the
    first row 2.5 mm under the wrist base, as it was, its spools' outer tangents are outside the
    base's bore, where no liner can come down, and the comb's floor to the first servo's tabs
    left half a millimetre to move a liner sideways. Turning the rope round under the row
    instead does not fit either: the gap between two rows' spools is narrower than a U-turn on
    the spools' own radius, the tightest bend already in the design."""
    r = P.SERVO_SPOOL_PCD / 2
    ax, ay, _ = F.spool_axis(1, 1, 0.0)
    outer = math.hypot(ax + r, ay + 2 * P.SPOOL_HEIGHT / 3)
    assert outer == pytest.approx(25.22, abs=0.01) and outer > P.WRIST_BASE_BORE / 2 + LINER
    gap = P.SERVO_TIER_PITCH - P.SPOOL_FLANGE_D  # between the flanges of two rows on one face
    assert gap == pytest.approx(13.8) and gap < 2 * r + P.PTFE_TUBE_OD + 2 * P.ROUTE_CLEARANCE
    old_margin, old_pitch, old_side_offset = 2.5, 34.0, (0.25, 0.75)
    assert old_margin + old_side_offset[0] * old_pitch - P.MG90S.width / 2 - (P.LINER_SEAT_DEPTH + P.LINER_SEAT_FLOOR) == pytest.approx(0.5)


def test_throat_plan_is_what_the_search_finds():
    """THROAT_PLAN is typed from tools/attic.py. The same search must give the same table."""
    for side in (1, -1):
        score, plan = attic.best_plan(side, seeds=12, rounds=40000)
        assert plan == P.THROAT_PLAN[side], f"rerun tools/attic.py: side {side} now gives {plan}"
        assert score >= P.PTFE_TUBE_OD - 1e-6


# --- Down the forearm (decisions M21): the routes -------------------------------------------
@pytest.fixture(scope="module")
def all_routes() -> list[routes.Route]:
    return routes.routes()


def forearm_part(route: routes.Route) -> np.ndarray:
    """A route's liner from the throat's top to its end on its seat's shoulder."""
    return route.liner[route.forearm_from :]


def tag(tier: int, side: int, col: int) -> str:
    return f"t{tier}{'d' if side > 0 else 'p'}{'r' if col > 0 else 'u'}"


def _mg90s_face_servo_names(names, side: int) -> set[str]:
    """NEON-R24-2: Strictly match MG90S servo body envelopes on one face ('d' for +1, 'p' for -1),
    excluding 'mg90s_tab_screws' and opposite-face servos."""
    if side not in (1, -1):
        raise ValueError(f"side must be 1 or -1, got {side!r}")
    pat = re.compile(rf"mg90s_t\d{'d' if side > 0 else 'p'}[ru]")
    return {n for n in names if pat.fullmatch(n)}


def test_opposite_face_mg90s_scene_filter_excludes_tab_screws_and_same_face_servos():
    """NEON-R24-2: Pin the exact per-face MG90S servo-body member sets so mg90s_tab_screws and
    same-face servos can never leak into M21's opposite-face servo clearance scene."""
    bought_names = [f"mg90s_{tag(t, s, c)}" for t, s, c, _ in F.slots()] + [
        "mg90s_tab_screws",
        "mg996r_wrist_pitch",
        "mg996r_wrist_yaw",
        "mg996r_roll",
        "supply",
        "wrist_liner_P+",
    ]
    dorsal = _mg90s_face_servo_names(bought_names, 1)
    palmar = _mg90s_face_servo_names(bought_names, -1)
    assert dorsal == {f"mg90s_t{t}d{c}" for t in range(4) for c in ("r", "u")}
    assert palmar == {f"mg90s_t{t}p{c}" for t in range(4) for c in ("r", "u")}
    assert dorsal.isdisjoint(palmar)
    assert "mg90s_tab_screws" not in dorsal | palmar
    assert len(dorsal) == 8 and len(palmar) == 8


@pytest.fixture(scope="module")
def bought() -> tuple:
    """The parts in and under the forearm that are bought, not printed: (name, mesh, link). Every
    MG90S slot is filled, the spare one too. The wrist liners' tails are the 15 mm of 2 x 3 mm
    liner glued in each of the wrist base's four holes."""
    out = [(f"mg90s_{tag(t, s, c)}", cq_mesh(F.mg90s_envelope(s, c, z)), "forearm") for t, s, c, z in F.slots()]
    out.append(("mg90s_tab_screws", cq_mesh(F.mg90s_tab_screws()), "forearm"))
    out += [(f"mg996r_{name}", cq_mesh(F.wrist_servo_envelope(flip, z)), "forearm") for name, flip, z in F.wrist_servos()]
    out.append(("mg996r_wrist_yaw", cq_mesh(wrist_bay.yaw_servo_envelope()), "forearm"))
    out += [("mg996r_roll", cq_mesh(F.mg996r_envelope()), "base"), ("supply", cq_mesh(F.psu_envelope()), "base")]
    for name, rope in wrist_bay.ropes().items():  # each tail lies along its rope's lean (decisions M22)
        out.append((f"wrist_liner_{name}", cq_mesh(W._along(rope.runs()[0], P.WRIST_PTFE_TUBE_OD / 2, WRIST_TAIL_Z, W.BASE_Z1)), "forearm"))
    return tuple(out)


WRIST_TAIL_Z = W.BASE_Z1 - P.WRIST_LINER_TAIL - P.WRIST_BASE_T  # where a wrist liner's tail ends


ROLL = P.JOINT_BY_NAME["forearm_roll"]


def test_forearm_ropes_clear_every_spool_servo_and_shell_over_the_roll_range(meshes, bought, all_routes):
    """Each rope, from the throat to its spool, keeps ROUTE_CLEARANCE from every spool but its own,
    every servo body, both shells, the hub, the wrist base, the wrist liners' tails, and the fixed
    roll base, roll servo and supply at roll -90, 0 and +90 degrees. Inside its liner the rope is
    the liner's centreline. The liner itself touches nothing but its seat and the throat."""
    spool_of = {j.name: f"spool_{j.code}" for j in K.MG90S_JOINTS}
    scenes: dict[str, Scene] = {}
    worst_rope, worst_liner, worst_bare = (math.inf, "", ""), (math.inf, "", ""), (math.inf, "", "")
    assert P.ROUTE_CLEARANCE >= 1.0  # the brief's floor
    for route in all_routes:
        own = spool_of[route.joint]
        if own not in scenes:
            scenes[own] = Scene(meshes, skip=("forearm_spine", own), extras=bought)
        lower = forearm_part(route)
        along = arc_length(lower)
        lined = lower[(along >= P.WRIST_BASE_T) & (along <= along[-1] - P.LINER_SEAT_DEPTH)]
        bare = route.bares[-1][1:]  # from the seat's mouth to the spool
        start = bare[0] + (bare[1] - bare[0]) / np.linalg.norm(bare[1] - bare[0]) * (P.ROUTE_CLEARANCE + ROPE)  # once it is out of its comb
        for roll in (ROLL.lo, 0.0, ROLL.hi):
            q = {ROLL.name: roll}
            turn = K.link_transforms(q)["forearm"]
            rope = scenes[own].gap(q, tube(routes.apply(turn, lined), ROPE))
            worst_rope = min(worst_rope, (*rope, route.name), key=lambda w: w[0])
            out = scenes[own].gap(q, tube(routes.apply(turn, np.array([start, bare[1]])), ROPE))
            worst_bare = min(worst_bare, (*out, route.name), key=lambda w: w[0])
    assert worst_rope[0] >= P.ROUTE_CLEARANCE, f"{worst_rope[2]} passes {worst_rope[0]:.2f} mm from {worst_rope[1]}"
    assert worst_bare[0] >= P.ROUTE_CLEARANCE, f"{worst_bare[2]} runs bare {worst_bare[0]:.2f} mm from {worst_bare[1]}"
    # The liners: nothing but their seats and the throat, the spine included.
    everything = Scene(meshes, extras=bought)
    all_printed = tuple(i.name for i in K.INSTANCES)
    spine_scene = Scene(meshes, skip=tuple(n for n in all_printed if n != "forearm_spine"))
    spool_scene = Scene(meshes, skip=tuple(n for n in all_printed if not n.startswith("spool_")))
    # NEON-R24-2: Separate strict per-face MG90S servo-body scenes (excludes mg90s_tab_screws & same-face servos)
    dorsal_servo_names = _mg90s_face_servo_names((n for n, _, _ in bought), 1)
    palmar_servo_names = _mg90s_face_servo_names((n for n, _, _ in bought), -1)
    dorsal_servos = Scene(meshes, skip=all_printed + tuple(n for n, _, _ in bought if n not in dorsal_servo_names), extras=bought)
    palmar_servos = Scene(meshes, skip=all_printed + tuple(n for n, _, _ in bought if n not in palmar_servo_names), extras=bought)
    assert dorsal_servos.names == [] and palmar_servos.names == []
    assert {n for n, _ in dorsal_servos.extras} == {f"mg90s_t{t}d{c}" for t in range(4) for c in ("r", "u")}
    assert {n for n, _ in palmar_servos.extras} == {f"mg90s_t{t}p{c}" for t in range(4) for c in ("r", "u")}
    assert "mg90s_tab_screws" not in {n for n, _ in dorsal_servos.extras} | {n for n, _ in palmar_servos.extras}
    joint_side = {jn: side for jn, (_, side, _, _) in zip(F.slot_joints(), F.slots()) if jn != "spare"}
    t0d_scene = Scene(meshes, skip=all_printed + tuple(n for n, _, _ in bought if n not in ("mg90s_t0dr", "mg90s_t0du")), extras=bought)
    t0p_scene = Scene(meshes, skip=all_printed + tuple(n for n, _, _ in bought if n not in ("mg90s_t0pr", "mg90s_t0pu")), extras=bought)
    j0304_names = {P.JOINTS[2].name, P.JOINTS[3].name}
    j0506_names = {P.JOINTS[4].name, P.JOINTS[5].name}
    worst_liner_gate = (math.inf, "", "")
    worst_liner_spool = (math.inf, "", "")
    worst_liner_servo = (math.inf, "", "")
    worst_j0304_over_j0102 = (math.inf, "", "")
    worst_j0506_over_j0304 = (math.inf, "", "")
    for route in all_routes:
        lower = forearm_part(route)
        along = arc_length(lower)
        free = lower[(along >= P.WRIST_BASE_T + 0.5) & (along <= along[-1] - P.LINER_SEAT_DEPTH - 1.0)]
        tmesh = tube(free, LINER)
        gap, name = everything.gap(None, tmesh)
        worst_liner = min(worst_liner, (gap, name, route.name), key=lambda w: w[0])
        gap_g, name_g = spine_scene.gap(None, tmesh)
        worst_liner_gate = min(worst_liner_gate, (gap_g, name_g, route.name), key=lambda w: w[0])
        gap_s, name_s = spool_scene.gap(None, tmesh)
        worst_liner_spool = min(worst_liner_spool, (gap_s, name_s, route.name), key=lambda w: w[0])
        opp_scene = palmar_servos if joint_side[route.joint] > 0 else dorsal_servos
        gap_m, name_m = opp_scene.gap(None, tmesh)
        worst_liner_servo = min(worst_liner_servo, (gap_m, name_m, route.name), key=lambda w: w[0])
        if route.joint in j0304_names:
            gap_0, name_0 = t0d_scene.gap(None, tmesh)
            worst_j0304_over_j0102 = min(worst_j0304_over_j0102, (gap_0, name_0, route.name), key=lambda w: w[0])
        if route.joint in j0506_names:
            gap_1, name_1 = t0p_scene.gap(None, tmesh)
            worst_j0506_over_j0304 = min(worst_j0506_over_j0304, (gap_1, name_1, route.name), key=lambda w: w[0])
        out = route.bares[-1][1:]
        start = out[0] + (out[1] - out[0]) / np.linalg.norm(out[1] - out[0]) * (P.ROUTE_CLEARANCE + ROPE)
        gap, _ = spine_scene.gap(None, tube(np.array([start, out[1]]), ROPE))
        assert gap >= P.ROUTE_CLEARANCE, f"{route.name} runs bare {gap:.2f} mm from the spine"
    assert worst_liner[0] >= P.CLEARANCE - 1e-3, f"the liner of {worst_liner[2]} is {worst_liner[0]:.2f} mm from {worst_liner[1]}"
    # OPUS-R22 note (d) / NEON-R23-1: Parse docs/decisions.md M21's actual text and assert every forearm
    # clearance figure individually against live geometry (no min() collapsing of per-category figures).
    assert worst_rope[0] == pytest.approx(1.05, abs=0.02) and worst_bare[0] == pytest.approx(2.76, abs=0.05) and worst_liner[0] == pytest.approx(0.30, abs=0.01)
    row_m21 = next(ln for ln in (ROOT / "docs" / "decisions.md").read_text().splitlines() if ln.startswith("| M21 |"))
    m_rope = re.search(r"In the forearm every rope keeps (\d+\.\d+) mm or more", row_m21)
    assert m_rope and m_rope.group(1) == f"{worst_rope[0]:.2f}", (
        f"M21 forearm rope clearance {m_rope and m_rope.group(1)} != live {worst_rope[0]:.4f}"
    )
    m_bare = re.search(r"its bare run keeps (\d+\.\d+) mm from them", row_m21)
    assert m_bare and m_bare.group(1) == f"{worst_bare[0]:.2f}", (
        f"M21 forearm bare-run clearance {m_bare and m_bare.group(1)} != live {worst_bare[0]:.4f}"
    )
    m_liner = re.search(
        r"A liner's own surface touches nothing but its seat and the throat: "
        r"(\d+\.\d+) mm in a gate, (\d+\.\d+) mm over a spool, (\d+\.\d+) mm over a servo of the other face "
        r"\((\d+\.\d+) mm exact at J03/J04 over J01/J02 with `PALMAR_ROW0_OUTER_EXIT_Y = -20\.4 mm`, "
        r"(\d+\.\d+) mm at J05/J06 over J03/J04;",
        row_m21,
    )
    assert m_liner, f"docs/decisions.md M21 missing forearm liner clearance figures: {row_m21}"
    assert m_liner.group(1) == f"{worst_liner_gate[0]:.2f}", (
        f"M21 gate liner clearance {m_liner.group(1)} != live {worst_liner_gate[0]:.4f} ({worst_liner_gate[2]} <-> {worst_liner_gate[1]})"
    )
    assert m_liner.group(2) == f"{worst_liner_spool[0]:.2f}", (
        f"M21 spool liner clearance {m_liner.group(2)} != live {worst_liner_spool[0]:.4f} ({worst_liner_spool[2]} <-> {worst_liner_spool[1]})"
    )
    assert m_liner.group(3) == f"{worst_liner_servo[0]:.2f}", (
        f"M21 opposite-servo liner clearance {m_liner.group(3)} != live {worst_liner_servo[0]:.4f} ({worst_liner_servo[2]} <-> {worst_liner_servo[1]})"
    )
    assert worst_liner_servo[1] in (palmar_servo_names if joint_side[worst_liner_servo[2].split()[0]] > 0 else dorsal_servo_names)
    assert m_liner.group(4) == f"{worst_j0304_over_j0102[0]:.3f}", (
        f"M21 J03/J04-over-J01/J02 liner clearance {m_liner.group(4)} != live {worst_j0304_over_j0102[0]:.4f}"
    )
    assert m_liner.group(5) == f"{worst_j0506_over_j0304[0]:.3f}", (
        f"M21 J05/J06-over-J03/J04 liner clearance {m_liner.group(5)} != live {worst_j0506_over_j0304[0]:.4f}"
    )


def test_no_two_liners_share_space_in_the_forearm(all_routes):
    """NEON-R21-2 / CARBON-R21-2: Every same-face pair of forearm liners clears PTFE_TUBE_OD
    under exact Ericson §5.1.9 segment-to-segment polyline distance (no vertex-sampling bias)."""
    runs = {r.name: forearm_part(r) for r in all_routes}
    worst = (math.inf, "", "")
    for a, b in itertools.combinations(runs, 2):
        if abs(np.sign(runs[a][-1][1]) - np.sign(runs[b][-1][1])) > 0:  # the spine is between the two faces' liners
            continue
        d = routes.polyline_seg_dist(runs[a], runs[b])
        worst = min(worst, (d, a, b), key=lambda w: w[0])
    assert worst[0] >= P.PTFE_TUBE_OD - 1e-6, f"{worst[1]} and {worst[2]} are {worst[0]:.2f} mm apart, centre to centre"


def test_attic_exact_seg_seg_distance_matches_m21_and_catches_oblique_crossings(monkeypatch, capsys):
    """NEON-R21-2 / CARBON-R21-2: tools/attic.py uses shared exact Ericson §5.1.9 polyline
    segment-to-segment distance (`cad.routes.polyline_seg_dist`), its conservatively floored
    +Y/-Y scores and CLI summary match docs/decisions.md M21 verbatim, and exact segment distance
    catches an oblique < 2.00 mm crossing that 0.25 mm and 0.50 mm vertex-sampled grids miss."""
    row_m21 = next(ln for ln in (ROOT / "docs" / "decisions.md").read_text().splitlines() if ln.startswith("| M21 |"))
    m = re.search(
        r"no two liners come nearer than (\d+\.\d+) mm, centre to centre, on the \+Y face and (\d+\.\d+) mm on the -Y face",
        row_m21,
    )
    assert m, f"docs/decisions.md M21 missing attic spacing figures: {row_m21}"
    m21_plus, m21_minus = float(m.group(1)), float(m.group(2))

    # 1. Exact scores from tools/attic.py and CLI main() output match M21 verbatim after floor_mm()
    score_plus = attic.plan_score(1)
    score_minus = attic.plan_score(-1)
    assert attic.floor_mm(score_plus) == pytest.approx(m21_plus, abs=1e-9) == pytest.approx(2.03, abs=1e-9)
    assert attic.floor_mm(score_minus) == pytest.approx(m21_minus, abs=1e-9) == pytest.approx(2.06, abs=1e-9)
    assert score_plus >= P.PTFE_TUBE_OD and score_minus >= P.PTFE_TUBE_OD
    assert attic.floor_mm(2.037986) == 2.03 and attic.floor_mm(2.065572) == 2.06
    monkeypatch.setattr(attic, "best_plan", lambda side, *_a, **_kw: (attic.plan_score(side), P.THROAT_PLAN[side]))
    assert attic.main([]) == 0
    cli_out = capsys.readouterr().out
    assert f"1: {P.THROAT_PLAN[1]},  # liners at least {m21_plus:.2f} mm apart, centre to centre" in cli_out
    assert f"-1: {P.THROAT_PLAN[-1]},  # liners at least {m21_minus:.2f} mm apart, centre to centre" in cli_out

    # 2. Synthetic oblique crossing at exact perpendicular clearance 1.995 mm (< PTFE_TUBE_OD = 2.00 mm)
    #    whose mid-segment crossing falls halfway between vertices on both 0.25 mm and 0.50 mm grids:
    #    vertex sampling overestimates >= 2.00 mm while exact Ericson §5.1.9 catches 1.995 mm < 2.00 mm.
    seg_a = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.25]])
    seg_b = np.array([[1.995, -0.625, 0.625], [1.995, 0.625, 0.625]])
    exact = attic.gap(seg_a, seg_b)
    assert exact == pytest.approx(routes.polyline_seg_dist(seg_a, seg_b), abs=1e-12)
    assert exact == pytest.approx(routes.seg_seg_dist_3d(seg_a[0], seg_a[1], seg_b[0], seg_b[1]), abs=1e-12)
    assert exact == pytest.approx(1.995, abs=1e-12) and exact < P.PTFE_TUBE_OD

    for step in (0.25, 0.50):
        def _sample(pts: np.ndarray, st: float = step) -> np.ndarray:
            n = max(int(math.ceil(float(np.linalg.norm(pts[1] - pts[0])) / st)), 1)
            return np.array([pts[0] + (pts[1] - pts[0]) * i / n for i in range(n + 1)])

        sa, sb = _sample(seg_a), _sample(seg_b)
        sampled_dist = float(np.sqrt(((sa[:, None, :] - sb[None, :, :]) ** 2).sum(axis=2).min()))
        assert sampled_dist >= P.PTFE_TUBE_OD, f"step={step} expected to overestimate >= 2.00 mm, got {sampled_dist:.6f}"

    # 3. Degenerate, parallel, and overlapping segment edge cases
    assert routes.seg_seg_dist_3d([0, 0, 0], [1, 0, 0], [0, 2, 0], [1, 2, 0]) == pytest.approx(2.0, abs=1e-12)
    assert routes.seg_seg_dist_3d([0, 0, 0], [2, 0, 0], [1, 0, 0], [3, 0, 0]) == pytest.approx(0.0, abs=1e-12)
    assert routes.polyline_seg_dist(np.array([[1.0, 2.0, 3.0]]), np.array([[1.0, 5.0, 3.0]])) == pytest.approx(3.0, abs=1e-12)


# --- The four wrist ropes (decisions M22) ------------------------------------------------------
def test_wrist_ropes_run_clear_from_the_wrist_to_their_spools_over_the_roll_range(meshes, bought, all_routes):
    """Each wrist rope, from the end of its liner's tail to its spool, keeps ROUTE_CLEARANCE from everything it
    does not run on: the printed parts as exported (the spine with its cuts, the shells with their windows and
    joints, the brackets, the other sheaves and spools, the hub), every servo body, the 30 liners and their
    ropes, the other three wrist liners, and the fixed roll base, roll servo and supply at roll -90, 0 and +90
    degrees. It runs on its own sheaves and its own spool, and nothing else."""
    extras = list(bought)
    for r in all_routes:
        extras += [(f"liner {r.name}", tube(forearm_part(r), LINER), "forearm"), (f"rope {r.name}", tube(r.bares[-1], ROPE), "forearm")]
    wrist_rope = P.WRIST_TENDON_WIRE_DIAMETER / 2
    ropes = wrist_bay.ropes()
    assert set(ropes) == {"P+", "P-", "Y+", "Y-"} and {r.joint for r in ropes.values()} == {J16.name, J17.name}
    worst = (math.inf, "", "")
    by_rope: dict[str, tuple[float, str]] = {}
    for name, rope in ropes.items():
        own = [f"wrist_sheave_{wrist_bay.SHEAVE_PLACE[s.name]}" for s in wrist_bay.sheaves() if s.rope == name]
        assert len(own) == len(rope.turns)
        scene = Scene(meshes, skip=(f"spool_{P.JOINT_BY_NAME[rope.joint].code}", f"wrist_liner_{name}", *own), extras=tuple(extras))
        a, b = rope.runs()[0]
        d = (b - a) / np.linalg.norm(b - a)
        start = a + d * ((WRIST_TAIL_Z - a[2]) / d[2]) + d * (P.ROUTE_CLEARANCE + wrist_rope)  # once it is out of its liner
        line = np.array([start, *rope.points()[1:]])
        assert np.all(np.linalg.norm(np.diff(line, axis=0), axis=1) > 0)
        rope_worst = (math.inf, "")
        for roll in (ROLL.lo, 0.0, ROLL.hi):
            q = {ROLL.name: roll}
            gap, other = scene.gap(q, tube(routes.apply(K.link_transforms(q)["forearm"], line), wrist_rope))
            rope_worst = min(rope_worst, (gap, other), key=lambda w: w[0])
            worst = min(worst, (gap, other, name), key=lambda w: w[0])
            assert gap >= P.ROUTE_CLEARANCE, f"{name} passes {gap:.2f} mm from {other} at roll {roll:+.0f}"
        by_rope[name] = rope_worst
        # where it turns, it lies in its sheave's groove: on the pitch circle, in the sheave's mid-plane
        for at in (s for s in wrist_bay.sheaves() if s.rope == name):
            local = np.linalg.inv(wrist_bay.sheave_frame(at))
            for p in at.turn.arc():
                x, y, z = (local @ np.array([*p, 1.0]))[:3]
                assert abs(z) < 1e-9 and math.hypot(x, y) == pytest.approx(wrist_bay.SHEAVE_R)
    # R18/R19 (NEON-R17-1, OPUS-R18-1): with all 30 conservative Ø4.5 x 2.0 mm heads + Ø2.2 x 8.0 mm shanks modeled,
    # symmetric Y+/Y- clear the J03/J04 outer tab screw heads by 1.03 mm (and J01/J02 tips by 1.40 mm; >= ROUTE_CLEARANCE)
    # while P- in its spine slot keeps its 1.10 mm clearance.
    assert worst[0] == pytest.approx(1.03, abs=0.02) and worst[1] == "mg90s_tab_screws" and worst[2] in ("Y+", "Y-"), worst
    assert by_rope["P-"][0] == pytest.approx(1.10, abs=0.02) and by_rope["P-"][1].startswith(("wrist_fork", "forearm_spine")), by_rope["P-"]
    # a wrist liner's tail touches nothing but its own hole and the corner cut for it
    for name in ropes:
        scene = Scene(meshes, skip=("wrist_base", f"wrist_liner_{name}"), extras=tuple(extras))
        run = ropes[name].runs()[0]
        tail = cq_mesh(W._along(run, P.WRIST_PTFE_TUBE_OD / 2, WRIST_TAIL_Z, W.BASE_Z0 - 0.5))
        gap, other = scene.gap(None, tail)
        assert gap >= P.CLEARANCE - 1e-3, f"the tail of {name}'s liner is {gap:.2f} mm from {other}"


def test_ptfe_liners_are_not_rated_for_the_load_they_carry():
    """A liner held at both ends carries its rope's tension in compression. The figure the docs give: the
    tube's wall area and the stress on it at servo stall, for a finger liner. A wrist rope would press a 2 x 3 mm
    liner twice as hard if it were run the whole way, which is why it is not: it turns on sheaves instead
    (decisions M22). No maker's figure for the tube was read."""
    from tools import loads as L

    def wall(od: float, bore: float) -> float:
        return math.pi * (od**2 - bore**2) / 4

    pull = {t.joint: t.tension_n for t in L.tendon_loads()}
    finger = max(pull[j.name] for j in K.MG90S_JOINTS) / wall(P.PTFE_TUBE_OD, P.PTFE_TUBE_ID)
    wrist = [pull[j.name] / wall(P.WRIST_PTFE_TUBE_OD, P.WRIST_PTFE_TUBE_ID) for j in (J16, J17)]
    assert finger == pytest.approx(11.6, abs=0.05) and wrist == pytest.approx([22.0, 25.1], abs=0.05)
    section = (ROOT / "docs" / "assembly.md").read_text().split("## 11. What is still open")[1]
    assert f"{finger:.1f} MPa" in section and min(wrist) > 1.8 * finger
    row = next(ln for ln in (ROOT / "docs" / "decisions.md").read_text().splitlines() if ln.startswith("| M21 |"))
    assert f"{wrist[0]:.1f} to {wrist[1]:.1f} MPa" in row


def wrist_grid() -> list[dict[str, float]]:
    return [{J16.name: float(p), J17.name: float(y)} for p, y in itertools.product(np.linspace(J16.lo, J16.hi, 9), np.linspace(J17.lo, J17.hi, 5))]


def test_liners_cross_the_gimbal_clear_and_never_run_out_of_slack(meshes):
    """Over the wrist's pitch and yaw, at 45 poses: every liner's span from the wrist tunnel to the
    throat (modelled independently as a clamped elastic rod; OPUS-R24-1) keeps ROUTE_CLEARANCE from
    the ring with its pitch sectors, the wrist base and the hand mount; no bend falls under
    LINER_BEND_RADIUS; no liner's path grows past the LINER_SLACK it is cut with; and inflating any
    cross-section slice narrower than 65% random-packing (145 mm²) still keeps >= ROUTE_CLEARANCE
    from the gimbal across every slice and pose. A rope's bare runs do not change at all, which is
    what the load model assumes."""
    from scipy.spatial import ConvexHull

    gimbal = Scene(meshes, skip=tuple(i.name for i in K.INSTANCES if i.name not in ("wrist_ring", "wrist_base", "wrist_hand_mount")))
    home = {r.name: r for r in routes.routes()}
    worst, grow, bend = (math.inf, "", "", {}), (0.0, ""), (math.inf, "")
    sphere_template = trimesh.creation.icosphere(subdivisions=1, radius=LINER)
    r_pack_65 = math.sqrt((len(home) * math.pi * LINER**2 / 0.65) / math.pi)
    slice_min_gap = {k: math.inf for k in range(1, 10)}
    slice_min_area = {k: math.inf for k in range(1, 10)}
    slice_min_inflated = {k: math.inf for k in range(1, 10)}
    for q in wrist_grid():
        pose_routes = routes.routes(q)
        spans: list[tuple[np.ndarray, np.ndarray]] = []
        for r in pose_routes:
            span = r.liner[r.gimbal_from : r.forearm_from + 1]  # from the wrist tunnel's exit to the top of the throat
            al = arc_length(span)
            spans.append((span, al))
            gap, name = gimbal.gap(q, tube(span[al >= 3.0], LINER))  # once it is out of the hand mount's hole
            worst = min(worst, (gap, name, r.name, q), key=lambda w: w[0])
            grow = max(grow, (r.liner_length - home[r.name].liner_length, r.name), key=lambda w: w[0])
            bend = min(bend, (r.bend_radius, r.name), key=lambda w: w[0])
            assert r.bare_length == pytest.approx(home[r.name].bare_length, abs=1e-9), f"{r.name}: a bare run changes with the wrist"
        # OPUS-R24-1: Bound flexible-bundle packing expansion across slices s = 0.1..0.9 at every pose
        for k in range(1, 10):
            frac = k / 10.0
            pts_k = np.empty((len(spans), 3))
            for idx_r, (sp, al) in enumerate(spans):
                target = frac * al[-1]
                j_seg = min(int(np.searchsorted(al, target)), len(sp) - 1)
                if j_seg == 0:
                    pts_k[idx_r] = sp[0]
                else:
                    t_seg = (target - al[j_seg - 1]) / max(float(al[j_seg] - al[j_seg - 1]), 1e-12)
                    pts_k[idx_r] = sp[j_seg - 1] + t_seg * (sp[j_seg] - sp[j_seg - 1])
            slice_mesh = trimesh.util.concatenate([sphere_template.copy().apply_translation(pt) for pt in pts_k])
            sgap, _ = gimbal.gap(q, slice_mesh)
            c = pts_k.mean(axis=0)
            _, _, vt = np.linalg.svd(pts_k - c)
            hull = ConvexHull((pts_k - c) @ vt[:2].T)
            a_grown = float(hull.volume + hull.area * LINER + math.pi * LINER**2)
            dr_need = max(0.0, r_pack_65 - math.sqrt(a_grown / math.pi))
            slice_min_gap[k] = min(slice_min_gap[k], sgap)
            slice_min_area[k] = min(slice_min_area[k], a_grown)
            slice_min_inflated[k] = min(slice_min_inflated[k], sgap - dr_need)
    assert worst[0] >= P.ROUTE_CLEARANCE, f"the liner of {worst[2]} passes {worst[0]:.2f} mm from {worst[1]} at {worst[3]}"
    assert bend[0] >= P.LINER_BEND_RADIUS - 1e-6, f"{bend[1]} bends at {bend[0]:.2f} mm"
    assert grow[0] <= P.LINER_SLACK, f"{grow[1]} grows {grow[0]:.2f} mm, more than its slack"
    assert worst[0] == pytest.approx(1.28, abs=0.05) and grow[0] == pytest.approx(3.65, abs=0.1)  # the figures decisions M21 quotes
    for k in range(1, 10):
        assert slice_min_inflated[k] >= P.ROUTE_CLEARANCE, (
            f"OPUS-R24-1: slice s={k / 10:.1f} inflated 65%-pack clearance {slice_min_inflated[k]:.2f} mm < {P.ROUTE_CLEARANCE} "
            f"(raw gap {slice_min_gap[k]:.2f} mm, min grown area {slice_min_area[k]:.1f} mm²)"
        )
    assert min(slice_min_inflated[k] for k in range(1, 7)) >= 2.40  # central waist preserves >= 2.49 mm at 65% packing
    assert min(slice_min_area[k] for k in (8, 9)) >= 180.0  # near the throat, bundle is already fanned past 65%-pack area
    row_m21 = next(ln for ln in (ROOT / "docs" / "decisions.md").read_text().splitlines() if ln.startswith("| M21 |"))
    m_gimbal = re.search(
        r"keeps (\d+\.\d+) mm or more from the ring, the base and the hand mount; "
        r"its path grows by (\d+\.\d+) mm at most, against the (\d+(?:\.\d+)?) mm of slack",
        row_m21,
    )
    assert m_gimbal, f"docs/decisions.md M21 missing gimbal clearance/growth figures: {row_m21}"
    assert m_gimbal.group(1) == f"{worst[0]:.2f}", f"M21 gimbal clearance {m_gimbal.group(1)} != live {worst[0]:.4f}"
    assert m_gimbal.group(2) == f"{grow[0]:.2f}", f"M21 gimbal path growth {m_gimbal.group(2)} != live {grow[0]:.4f}"
    assert float(m_gimbal.group(3)) == pytest.approx(P.LINER_SLACK, abs=1e-9)
    for j in K.MG90S_JOINTS:  # the load model's side of it
        assert L.lined_tendon_wrist_travel_mm(j.name) == 0.0
    with pytest.raises(ValueError):
        L.lined_tendon_wrist_travel_mm("wrist_yaw")


def test_wrist_gimbal_independent_rod_model_and_docs_honesty(all_routes):
    """OPUS-R24-1: Pin the exact independent-rod wrist tunnel/gimbal overlap metrics, tunnel/throat
    packing geometry, and honest caveats in docs/decisions.md (M20, M21) and docs/assembly.md §11
    so neither docs nor tests conceal the lack of a 30-tube gimbal contact solver."""
    # 1. Tunnel exit nominal points (z = TUNNEL_EXIT_Z)
    exit_xy = {r.name: r.liner[r.gimbal_from][:2] for r in all_routes}
    exit_pairs = sorted((float(np.linalg.norm(exit_xy[a] - exit_xy[b])), a, b) for a, b in itertools.combinations(exit_xy, 2))
    exit_under = [(d, a, b) for d, a, b in exit_pairs if d < P.PTFE_TUBE_OD]
    assert len(exit_under) == 3, f"expected 3 nominal tunnel-exit overlaps around J13 b, got {exit_under}"
    worst_exit_d, worst_a, worst_b = exit_under[0]
    assert {worst_a, worst_b} == {"index_mcp_flex extensor", "thumb_cmc_rot b"}
    assert worst_exit_d == pytest.approx(0.424, abs=0.001)
    finger_exit = {n: xy for n, xy in exit_xy.items() if not n.startswith("thumb_")}
    min_finger_pitch = min(float(np.linalg.norm(finger_exit[a] - finger_exit[b])) for a, b in itertools.combinations(finger_exit, 2))
    assert min_finger_pitch >= P.PTFE_TUBE_OD

    # 2. Gimbal span independent-rod overlaps at home pose (exact Ericson §5.1.9)
    spans = {r.name: r.liner[r.gimbal_from : r.forearm_from + 1] for r in all_routes}
    span_under = sum(
        1
        for a, b in itertools.combinations(spans, 2)
        if routes.polyline_seg_dist(spans[a], spans[b]) < P.PTFE_TUBE_OD
    )
    assert span_under == 97, f"expected 97 independent-rod gimbal-span pairs < PTFE_TUBE_OD, got {span_under}"

    # 3. Throat slot pitch >= 2.10 mm > PTFE_TUBE_OD on both faces; Ø16 mm tunnel solid fill = 46.9%
    min_throat_pitch = min(
        math.dist(a, b)
        for side in (1, -1)
        for a, b in itertools.combinations(F.throat_slots(side), 2)
    )
    assert min_throat_pitch >= 2.10 - 1e-9 and min_throat_pitch > P.PTFE_TUBE_OD
    solid_area = len(all_routes) * math.pi * LINER**2
    tunnel_area = math.pi * (P.WRIST_TUNNEL_DIAMETER / 2) ** 2
    fill_pct = 100.0 * solid_area / tunnel_area
    assert fill_pct == pytest.approx(46.9, abs=0.1)

    # 4. Pin honest caveats & live figures in docs/decisions.md (M20, M21) and docs/assembly.md §11
    dec_lines = (ROOT / "docs" / "decisions.md").read_text().splitlines()
    row_m20 = next(ln for ln in dec_lines if ln.startswith("| M20 |"))
    row_m21 = next(ln for ln in dec_lines if ln.startswith("| M21 |"))
    assert f"{fill_pct:.1f}% solid fill" in row_m20 and f"{worst_exit_d:.3f} mm" in row_m20, row_m20
    assert "measured individually against the rigid palm" in row_m20, row_m20
    assert "independent rod" in row_m21 and "no liner-to-liner contact solver" in row_m21, row_m21
    assert f"`{span_under}` of 435 modelled pairs pass < 2.0 mm" in row_m21, row_m21
    assert f"`{len(exit_under)}` at the nominal tunnel exit, worst `{worst_exit_d:.3f} mm`" in row_m21, row_m21
    assert f"≥ {min_throat_pitch:.2f} mm pitch" in row_m21, row_m21
    sec11 = (ROOT / "docs" / "assembly.md").read_text().split("## 11. What is still open")[1]
    assert f"{span_under} modelled pairs pass < 2.0 mm" in sec11 and f"{fill_pct:.1f}% solid fill" in sec11, sec11


def test_printed_parts_fit_the_bed_the_way_they_are_printed():
    """Each length of a shell lies on its split face along the bed, and the spine stands on its long edge
    (docs/assembly.md section 2): the forearm must fit a 220 mm bed that way, not just in some way. The shells
    are longer than the bed, so each is in two lengths; the spine is longer too, and is turned on the bed's
    diagonal, where a footprint a x b needs a square of (a + b) / sqrt 2 (decisions M22)."""
    parts = F.all_parts()
    bed_x, bed_y, bed_z = P.PRINT_BED
    assert P.FOREARM_SHELL_LENGTH > bed_y, "a shell in one piece would fit: see decisions M22"
    lengths = {}
    for name in F.shell_pieces_names():
        bb = parts[name].val().BoundingBox()
        lengths[name] = bb.zlen
        assert bb.zlen <= bed_y and bb.xlen <= bed_x and bb.ylen <= bed_z, name
    for side in ("dorsal", "palmar"):
        assert lengths[f"forearm_shell_{side}_wrist"] + lengths[f"forearm_shell_{side}_hub"] == pytest.approx(P.FOREARM_SHELL_LENGTH + P.FOREARM_SHELL_LAP - 2 * P.FOREARM_SHELL_LAP_FIT)
    bb = parts["forearm_spine"].val().BoundingBox()  # on edge: its length and its thickness on the bed, its width upwards
    assert bb.zlen == pytest.approx(P.FOREARM_SHELL_LENGTH + P.WRIST_BASE_T) and bb.zlen > bed_y, "the spine no longer needs the diagonal"
    assert (bb.zlen + bb.ylen) / math.sqrt(2) <= min(bed_x, bed_y) and bb.xlen <= bed_z
    for name in ("wrist_fork_palmar", "wrist_fork_dorsal", "wrist_yaw_bracket_radial", "wrist_yaw_bracket_ulnar", "wrist_sheave_single", "wrist_sheave_double"):
        bb = parts[name].val().BoundingBox()
        assert max(bb.xlen, bb.ylen, bb.zlen) <= 30.0, name


# --- Which way a spool turns (decisions E9) -------------------------------------------------
def test_the_two_spools_of_a_row_wind_opposite_ways_so_every_joint_has_a_sign():
    """A seat's rope meets its spool on the seat's own side, so the two spools of a row are mirror images: winding
    the same rope of a pair on turns one clockwise and the other counter-clockwise, seen from the horn. That is
    why one direction for every servo could not work, and why the firmware has a sign per joint. tools/turns.py
    takes each joint's horn turn from RowSeat.winds, which is measured here against the turns the guide draws."""
    from tools import turns as T

    seats = [s for s in F.row_seats() if s.joint != "spare"]
    for seat in seats:
        _, wrap = routes._spool_end(seat)  # the turns the guide draws: the way the rope carries on round the spool
        c = np.array([seat.centre[0], seat.y, seat.centre[1]])
        spin = np.cross(wrap[0] - c, wrap[1] - wrap[0])[1]  # about +Y; the horn is on the face the servo hangs on
        assert seat.winds == (1 if spin * seat.side > 0 else -1), (seat.joint, seat.kind)
    for joint in {s.joint for s in seats}:
        inner, outer = F.joint_seats(joint)
        assert inner.winds == -outer.winds, "a pair turns its spool both ways"
    rows = {}
    for seat in seats:
        if seat.kind == "outer":
            rows.setdefault((seat.side, round(seat.centre[1], 3)), {})[seat.col] = seat.winds
    assert all(r[1] == -r[-1] for r in rows.values() if len(r) == 2) and sum(len(r) == 2 for r in rows.values()) >= 7
    # every MG90S joint's turn is the winds of the seat its angle rises on, and both turns are in the table
    for j in K.MG90S_JOINTS:
        assert j.turn == F.joint_seats(j.name)[T.raises(j.name)].winds, j.code
    assert {j.turn for j in K.MG90S_JOINTS} == {1, -1}
    # so the firmware has a sign for every joint, every ratio stays a magnitude, and assembly 11 no longer lists it
    config = (ROOT / "firmware" / "config.h").read_text()
    fields = config.split("struct JointConfig {")[1].split("};")[0]
    assert "float ratio;" in fields and "int8_t sign;" in fields and all(j.ratio > 0 for j in P.JOINTS)
    opened = (ROOT / "docs" / "assembly.md").read_text().split("## 11. What is still open")[1]
    assert "has no sign for a joint" not in opened and "Which way the servos turn" not in opened
    assert "no trim or ratio corrects a direction" in (ROOT / "docs" / "calibration.md").read_text()


def _liner_turning_deg(pts: np.ndarray) -> float:
    """Total turning angle (degrees) along a liner polyline (sum of angles between consecutive non-zero segments)."""
    d = np.diff(pts, axis=0)
    norms = np.linalg.norm(d, axis=1)
    d = d[norms > 1e-12]
    u = d / np.linalg.norm(d, axis=1, keepdims=True)
    return float(np.degrees(np.arccos(np.clip(np.sum(u[:-1] * u[1:], axis=1), -1.0, 1.0))).sum())


def test_decisions_m21_liner_turning_ptfe_totals_and_attic_cli_doc_match_live_model(all_routes):
    """OPUS-R22-F1 + unscored notes (a) & (b): Parse docs/decisions.md M21's actual text and assert
    its liner bend-angle range, worst route (J13's first rope), PTFE cut totals (exact & 5 mm guide),
    and BOM bought length directly against live cad/routes.py and bom/bom.csv; also pin tools/attic.py
    docstring CLI option (--seeds) to its argparse flag."""
    from bom import total as BOM

    row_m21 = next(ln for ln in (ROOT / "docs" / "decisions.md").read_text().splitlines() if ln.startswith("| M21 |"))

    # 1. Liner total turning angle range and worst route (J13's first rope)
    turns = sorted((_liner_turning_deg(r.liner), r) for r in all_routes)
    lo_deg, _lo_route = turns[0]
    hi_deg, hi_route = turns[-1]
    hi_code = P.JOINT_BY_NAME[hi_route.joint].code
    m_turn = re.search(
        r"A liner turns through (\d+(?:\.\d+)?)° to (\d+(?:\.\d+)?)° in all between its two ends \((J\d+)'s first rope the most\)",
        row_m21,
    )
    assert m_turn, f"OPUS-R22-F1: docs/decisions.md M21 missing liner turning-angle range: {row_m21}"
    assert m_turn.group(1) == f"{lo_deg:.1f}", f"OPUS-R22-F1: M21 min turning {m_turn.group(1)}° != live {lo_deg:.4f}°"
    assert m_turn.group(2) == f"{hi_deg:.1f}", f"OPUS-R22-F1: M21 max turning {m_turn.group(2)}° != live {hi_deg:.4f}°"
    assert m_turn.group(3) == hi_code and hi_route.name == f"{hi_route.joint} a", (m_turn.group(3), hi_code, hi_route.name)
    assert "108° to 421°" not in row_m21

    # 2. PTFE 1 x 2 mm cut total (exact & 5 mm rounded guide total) and BOM bought length
    cut_exact_m = sum(routes.liner_cut(r) for r in all_routes) / 1000.0
    cut_guide_m = sum(int(-(-routes.liner_cut(r) // 5) * 5) for r in all_routes) / 1000.0
    ptfe_line = next(ln for ln in BOM.load() if "PTFE tube 1 mm ID x 2 mm OD" in ln.part)
    bought_m = ptfe_line.qty * float(re.search(r"(\d+(?:\.\d+)?)\s*m$", ptfe_line.part).group(1))
    m_ptfe = re.search(
        r"The (\d+) liners add up to (\d+\.\d+) m exact \((\d+\.\d+) m rounded up to 5 mm in the build guide\) of the (\d+(?:\.\d+)?) m bought\.",
        row_m21,
    )
    assert m_ptfe, f"OPUS-R22 note (a): docs/decisions.md M21 missing live PTFE cut/bought totals: {row_m21}"
    assert int(m_ptfe.group(1)) == len(all_routes)
    assert m_ptfe.group(2) == f"{cut_exact_m:.2f}", f"M21 exact PTFE total {m_ptfe.group(2)} != live {cut_exact_m:.4f}"
    assert m_ptfe.group(3) == f"{cut_guide_m:.2f}", f"M21 5 mm guide PTFE total {m_ptfe.group(3)} != live {cut_guide_m:.4f}"
    assert float(m_ptfe.group(4)) == pytest.approx(bought_m, abs=1e-9) and cut_guide_m < bought_m
    assert "5.3 m of the 6 m bought" not in row_m21

    # 3. OPUS-R24-6: Pin M21's attic_need() figure directly to live routes.attic_need()
    m_need = re.search(r"`attic_need\(\)` gives (\d+\.\d+)\)", row_m21)
    assert m_need, f"OPUS-R24-6: docs/decisions.md M21 missing attic_need() figure: {row_m21}"
    assert m_need.group(1) == f"{routes.attic_need():.2f}", (
        f"OPUS-R24-6: M21 attic_need() {m_need.group(1)} != live {routes.attic_need():.4f}"
    )

    # 4. tools/attic.py docstring matches real argparse option --seeds (not --seed)
    attic_doc = attic.__doc__ or ""
    assert "[--seeds N]" in attic_doc and "[--seed N]" not in attic_doc, attic_doc.splitlines()[:5]


def test_attic_cli_validates_seeds_and_rounds_ranges(monkeypatch, capsys):
    """CARBON-R23-IMP-1 / OPUS-R24-5 / NEON-R24-I2: tools/attic.py validates side in (1, -1),
    rejects --seeds < 1 and --rounds < 0, guards outer_plan against infeasible candidates, and
    fails closed (non-zero exit, INFEASIBLE on stderr) when no feasible >= PTFE_TUBE_OD plan is found."""
    for bad_argv, expected_err in (
        (["--seeds", "0"], "must be >= 1"),
        (["--seeds", "-2"], "must be >= 1"),
        (["--rounds", "-1"], "must be >= 0"),
    ):
        with pytest.raises(SystemExit) as exc_info:
            attic.main(bad_argv)
        assert exc_info.value.code == 2
        assert expected_err in capsys.readouterr().err

    for bad_side in (0, 2, -2, True, False):
        with pytest.raises(ValueError, match="side must be 1 or -1"):
            attic.best_plan(bad_side, seeds=1, rounds=0)
        with pytest.raises(ValueError, match="side must be 1 or -1"):
            attic.plan_score(bad_side)
        with pytest.raises(ValueError, match="side must be 1 or -1"):
            attic.Face(bad_side)

    with pytest.raises(ValueError, match="seeds must be >= 1"):
        attic.best_plan(1, seeds=0, rounds=10)
    with pytest.raises(ValueError, match="rounds must be >= 0"):
        attic.best_plan(1, seeds=1, rounds=-1)

    # outer_plan raises explicit ValueError (not TypeError) when no outer candidate fits
    class _EmptyFace:
        side = 1
        seats = [s for s in F.row_seats() if s.side == 1 and s.joint != "spare"]

        def run(self, *_a):
            return None

    with pytest.raises(ValueError, match="no feasible outer attic plan fits"):
        attic.outer_plan(_EmptyFace())  # type: ignore[arg-type]

    # Real --seeds 1 --rounds 0 yields overlapping (< PTFE_TUBE_OD) liners and main() fails closed with rc=1
    score0, plan0 = attic.best_plan(1, seeds=1, rounds=0)
    assert len(plan0) == len(P.THROAT_PLAN[1]) and score0 < P.PTFE_TUBE_OD
    assert attic.main(["--seeds", "1", "--rounds", "0"]) == 1
    captured = capsys.readouterr()
    assert "INFEASIBLE" in captured.err and "THROAT_PLAN =" not in captured.out

    # Negative -1.0 bend-did-not-fit sentinel also fails closed with rc=1
    monkeypatch.setattr(attic, "best_plan", lambda side, *_a, **_kw: (-1.0, P.THROAT_PLAN[side]))
    assert attic.main(["--seeds", "1", "--rounds", "0"]) == 1
    captured = capsys.readouterr()
    assert "INFEASIBLE" in captured.err and "bend did not fit" in captured.err and "THROAT_PLAN =" not in captured.out

    seen: list[tuple[int, int, int]] = []

    def fake_best_plan(side: int, seeds: int, rounds: int):
        seen.append((side, seeds, rounds))
        return attic.plan_score(side), P.THROAT_PLAN[side]

    monkeypatch.setattr(attic, "best_plan", fake_best_plan)
    assert attic.main(["--seeds", "1", "--rounds", "0"]) == 0
    assert seen == [(1, 1, 0), (-1, 1, 0)]
