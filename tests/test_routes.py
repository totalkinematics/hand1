"""Tendon routes (cad/routes.py; decisions M20).

A route is a polyline through the CAD. These tests hold each one to the parts it runs in
(a seat takes its liner, a bore passes its rope), keep it clear of every other part over
the joint ranges that move anything near it, and hold every wrap and bend to a ratio a
cable maker gives for 7x7 rope.

Clearances are measured on the committed STLs, posed by cad/kinematics.py, with trimesh's
FCL collision manager: a rope or a liner is a tube of its own radius. tests/test_cad.py
holds the STLs to the CAD. The seats themselves are probed on CAD solids built fresh here.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import cadquery as cq
import numpy as np
import pytest
import trimesh

from cad import kinematics as K
from cad import palm, routes, thumb
from cad import parameters as P
from cad import wrist as W

ROOT = Path(__file__).resolve().parents[1]
HT = P.PALM_THICKNESS / 2
FLOOR_TOP = -HT + P.PALM_CAVITY_FLOOR
LINER, ROPE = routes.LINER_R, routes.ROPE_R
J13, J14, J15 = (P.JOINT_BY_NAME[n] for n in ("thumb_cmc_rot", "thumb_cmc_abd", "thumb_mcp_flex"))
J16, J17 = P.JOINT_BY_NAME["wrist_pitch"], P.JOINT_BY_NAME["wrist_yaw"]
overlap = W._overlap


def tube(pts: np.ndarray, radius: float) -> trimesh.Trimesh:
    """A polyline as a solid tube of the given radius."""
    segs = [trimesh.creation.cylinder(radius=radius, segment=[a, b], sections=8) for a, b in zip(pts[:-1], pts[1:]) if np.linalg.norm(b - a) > 1e-6]
    return trimesh.util.concatenate(segs)


def arc_length(pts: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])


class Scene:
    """Every printed part at a pose, less the parts a route is allowed to touch."""

    def __init__(self, meshes: dict[str, trimesh.Trimesh], skip: tuple[str, ...] = ()):
        self.mgr = trimesh.collision.CollisionManager()
        self.names = [i.name for i in K.INSTANCES if i.name not in skip]
        for i in K.INSTANCES:
            if i.name not in skip:
                self.mgr.add_object(i.name, meshes[i.stl], np.eye(4))

    def gap(self, q: dict[str, float] | None, body: trimesh.Trimesh) -> tuple[float, str]:
        """Smallest distance from the body to any part at pose q, and that part's name."""
        T = K.instance_transforms(q)
        for name in self.names:
            self.mgr.set_transform(name, T[name])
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
        v = np.diff(route.bare, axis=0)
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
            gap, name = scene.gap(q, tube(route.bare[:2], ROPE))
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
    rest = Scene(meshes, skip=("palm", "wrist_hand_mount"))
    for q in (None, {J13.name: J13.hi}, {J13.name: J13.hi, J14.name: J14.hi, J15.name: J15.hi}):
        for k, route in enumerate(routes.thumb_rot_routes(q)):
            free = route.liner[arc_length(route.liner) >= P.LINER_SEAT_DEPTH + 1.0]
            gap, name = home.gap(q, tube(free, LINER))
            assert gap >= P.CLEARANCE, f"J13 liner {k} is {gap:.2f} mm from the {name}"
            gap, name = rest.gap(q, tube(free, LINER))
            assert gap >= P.ROUTE_CLEARANCE, f"J13 liner {k} is {gap:.2f} mm from {name} at {q}"


def test_wraps_and_bends_meet_the_cable_makers_ratios():
    """Sava: 40 times the rope for a 7x7 pulley's root to maximise life, and low life under 16.
    The new bends meet 40. The drum, like the spec's spools, sits between the two."""
    assert (P.ROPE_7X7_SHEAVE_RATIO, P.ROPE_7X7_SHEAVE_RATIO_FLOOR) == (40.0, 16.0)  # the page's figures
    assert P.LINER_BEND_RADIUS == pytest.approx(P.ROPE_7X7_SHEAVE_RATIO * P.TENDON_WIRE_DIAMETER / 2 + P.PTFE_TUBE_ID / 2) == 10.5
    for route in routes.thumb_rot_routes():
        assert routes.liner_bend_ratio(route.bend_radius) >= P.ROPE_7X7_SHEAVE_RATIO - 1e-6, route.name
        drum = routes.sheave_ratio(route.root_radius)
        assert drum >= P.ROPE_7X7_SHEAVE_RATIO_FLOOR, route.name
        assert drum == pytest.approx(27.0) == routes.sheave_ratio(P.SERVO_SPOOL_PCD / 2 - P.TENDON_WIRE_DIAMETER / 2)
        assert np.allclose(np.linalg.norm(route.wrap[:, :2] - np.array(thumb.pinion_origin()[:2]), axis=1), P.SERVO_SPOOL_PCD / 2)
    row = next(ln for ln in (ROOT / "docs" / "decisions.md").read_text().splitlines() if ln.startswith("| M20 |"))
    assert "27 times" in row and "40 times" in row and "sixteen" in row, "decisions M20 must say the drum and spools are under Sava's 40"
