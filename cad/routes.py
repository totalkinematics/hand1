"""hand1 tendon routes: where a rope runs between its seats, as polylines.

A route is what the printed parts have to leave room for. Each is built from the same
placement functions as the parts it runs in (cad/palm.py, cad/thumb.py) and posed by
cad/kinematics.py, so a CAD change moves the route with it. tests/test_routes.py holds
every route clear of every other part, and every bend above its least radius.

Thumb rotation, J13 (decisions M20). The pair winds on the pinion's drum, one rope in each
groove, in opposite directions. Each rope leaves the drum along a tangent, in its groove's
plane, and runs bare and straight into a liner seat through the palm's floor
(cad.palm.rot_seats). From the seat it is in a liner: straight on for THUMB_ROT_LINER_LEAD,
a quarter turn of LINER_BEND_RADIUS towards the wrist, and down the wrist tunnel.

Every point is in the base frame at the pose given, and every dimension comes from
cad/parameters.py.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from cad import kinematics as K
from cad import parameters as P
from cad import palm, thumb
from cad import wrist as W

ROPE_R, LINER_R = P.TENDON_WIRE_DIAMETER / 2, P.PTFE_TUBE_OD / 2
STEP = 0.5  # spacing of the points along a curved run, mm
TUNNEL_EXIT_Z = W.MOUNT_Z0  # where a liner leaves the wrist tunnel, hand frame: the hand mount's proximal face


@dataclass(frozen=True)
class Route:
    """One rope, from its drum to the end of what is modelled. Arrays are (n, 3) points in
    the base frame, in rope order.
    wrap: the rope's centreline on the drum, a turn and a half back from where it leaves.
    bare: the straight run with no liner, from the drum to the liner's end in its seat.
    liner: the liner's centreline, from that end on."""

    name: str
    wrap: np.ndarray
    bare: np.ndarray
    liner: np.ndarray
    root_radius: float  # of the groove floor the rope bears on where it wraps
    bend_radius: float  # least centreline radius anywhere along the liner

    @property
    def liner_length(self) -> float:
        return length(self.liner)

    @property
    def bare_length(self) -> float:
        return length(self.bare)


def length(pts: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def apply(m: np.ndarray, pts) -> np.ndarray:
    """Points (n, 3) through a 4x4 transform."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    return pts @ m[:3, :3].T + m[:3, 3]


def radius_of_curvature(pts: np.ndarray) -> float:
    """Least radius of the circle through each three consecutive points of a polyline.
    A straight run gives infinity."""
    a, b, c = pts[:-2], pts[1:-1], pts[2:]
    ab, bc, ca = np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)  # twice the triangle's area
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(area2 > 1e-9, ab * bc * ca / (2 * area2), np.inf)
    return float(r.min()) if len(r) else math.inf


def sheave_ratio(root_radius: float, rope_d: float = P.TENDON_WIRE_DIAMETER) -> float:
    """Root diameter over rope diameter of something a rope wraps: the figure Sava's table gives."""
    return 2 * root_radius / rope_d


def liner_bend_ratio(centre_radius: float) -> float:
    """The same ratio for a bend in a liner of that centreline radius: the rope bears on the
    inside of the liner's bore, PTFE_TUBE_ID / 2 inside the centreline."""
    return sheave_ratio(centre_radius - P.PTFE_TUBE_ID / 2)


# --- Thumb rotation (J13) ----------------------------------------------------------
def thumb_rot_palm_liner(k: int) -> np.ndarray:
    """A J13 liner in the hand frame, from its end on the seat's shoulder: out of the seat,
    THUMB_ROT_LINER_LEAD straight on, a quarter turn of LINER_BEND_RADIUS towards -Z, then
    straight down the wrist tunnel to its exit."""
    seat = palm.rot_seats()[k]
    r, lead = P.LINER_BEND_RADIUS, P.THUMB_ROT_LINER_LEAD[k]
    d, down = np.array(seat.d3), np.array([0.0, 0.0, -1.0])
    start = np.array(seat.at(seat.opening)) + lead * d
    n = max(int(math.ceil(r * math.pi / 2 / STEP)), 8)
    arc = [start + r * math.sin(t) * d + r * (1 - math.cos(t)) * down for t in np.linspace(0.0, math.pi / 2, n + 1)]
    end = arc[-1]
    if end[2] < TUNNEL_EXIT_Z:
        raise ValueError("the J13 liner's bend ends below the wrist tunnel")
    pts = [np.array(seat.at(seat.shoulder)), np.array(seat.at(seat.opening)), *arc]
    if end[2] - TUNNEL_EXIT_Z > 1e-9:
        pts.append(np.array([end[0], end[1], TUNNEL_EXIT_Z]))
    return np.array(pts)


def thumb_rot_route(k: int, q: Mapping[str, float] | None = None, *, strict: bool = True) -> Route:
    """Rope k of the J13 pair (0: the drum's proximal groove) at joint values q, as far as the
    wrist tunnel's exit."""
    seat = palm.rot_seats()[k]
    hand = K.link_transforms(q, strict=strict)["hand"]
    cx, cy, cz = thumb.drum_grooves()[k]
    # A turn and a half back from the tangent point, the way the rope winds on: against the sense it pulls in.
    a0 = math.atan2(seat.tangent[1] - cy, seat.tangent[0] - cx)
    turn = np.linspace(-1.5 * 2 * math.pi * seat.sense, 0.0, 145)
    rr = P.SERVO_SPOOL_PCD / 2
    wrap = np.stack([cx + rr * np.cos(a0 + turn), cy + rr * np.sin(a0 + turn), np.full_like(turn, cz)], axis=1)
    bare = np.array([seat.at(seat.tangent), seat.at(seat.face), seat.at(seat.mouth), seat.at(seat.shoulder)])
    liner = thumb_rot_palm_liner(k)
    return Route(f"thumb_cmc_rot {'ab'[k]}", apply(hand, wrap), apply(hand, bare), apply(hand, liner), thumb.DRUM_ROOT_R, radius_of_curvature(liner[1:]))


def thumb_rot_routes(q: Mapping[str, float] | None = None, *, strict: bool = True) -> list[Route]:
    return [thumb_rot_route(k, q, strict=strict) for k in range(2)]
