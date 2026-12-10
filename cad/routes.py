"""hand1 tendon routes: where a rope runs between its seats, as polylines.

A route is what the printed parts have to leave room for. Each is built from the same
placement functions as the parts it runs in (cad/palm.py, cad/thumb.py, cad/forearm.py) and
posed by cad/kinematics.py, so a CAD change moves the route with it. tests/test_routes.py
holds every route clear of every other part, and every bend above its least radius.

Thumb rotation, J13, hand end (decisions M20). The pair winds on the pinion's drum, one rope
in each groove, in opposite directions. Each rope leaves the drum along a tangent, in its
groove's plane, and runs bare and straight into a liner seat through the palm's floor
(cad.palm.rot_seats). From the seat it is in a liner: straight on for THUMB_ROT_LINER_LEAD,
a quarter turn of LINER_BEND_RADIUS towards the wrist, and down the wrist tunnel.

Across the wrist and down the forearm (decisions M21). Every finger and thumb rope is in one
liner from its seat in the hand to its seat in the row comb above its spool. The liner is
held at its two seats only. From the wrist tunnel's exit it crosses the gimbal to its place
in the throat on the spine's wrist end; that span is a flexible tube, modelled independently
per liner as the cubic that leaves the tunnel and enters the throat along their axes, which
is the shape a thin elastic rod clamped at both ends takes to first order. Because no
liner-to-liner contact or bundle-packing solver is run across the open tunnel or gimbal,
independent-rod centrelines pass closer than PTFE_TUBE_OD in mid-span (97 pairs at home) and
at three nominal tunnel-exit spots beside J13 b; the real flexible tubes self-pack and deflect
around one another inside the Ø16 mm tunnel (46.9% solid fill) and the open gimbal bore, and
enter distinct >= 2.10 mm throat slots. Below the throat it is built from straight runs and
arcs of LINER_BEND_RADIUS (verified pairwise >= PTFE_TUBE_OD on each face by exact Ericson
§5.1.9 distance): an S-bend across the attic to its lane, down the lane past the rows before
its own, a step to the slot nearest its seat one row early, and a last S-bend into the seat.
From the seat's mouth the rope runs bare and straight to its spool, in the plane of its
groove and tangent to it.

Every point is in the base frame at the pose given, and every dimension comes from
cad/parameters.py.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from scipy.optimize import linear_sum_assignment

from cad import forearm as F
from cad import kinematics as K
from cad import parameters as P
from cad import palm, thumb
from cad import wrist as W

ROPE_R, LINER_R = P.TENDON_WIRE_DIAMETER / 2, P.PTFE_TUBE_OD / 2
STEP = 0.5  # spacing of the points along a curved run, mm
TUNNEL_EXIT_Z = W.MOUNT_Z0  # where a liner leaves the wrist tunnel, hand frame: the hand mount's proximal face


@dataclass(frozen=True)
class Route:
    """One rope. Arrays are (n, 3) points in the base frame, in order from the hand to the spool.
    wraps: the rope's centreline on each drum or spool it winds on, a turn and a half.
    bares: each straight run with no liner, between a drum or spool and the liner's end in its seat.
    liner: the liner's centreline from one end to the other. A finger's starts at the wrist
    tunnel's exit: its run inside the palm is decisions M16's and is not modelled.
    root_radii: of the groove floor the rope bears on at each wrap.
    bend_radius: least centreline radius anywhere along the liner."""

    name: str
    joint: str
    wraps: tuple[np.ndarray, ...]
    bares: tuple[np.ndarray, ...]
    liner: np.ndarray
    root_radii: tuple[float, ...]
    bend_radius: float
    gimbal_from: int = 0  # index into liner of the point at the wrist tunnel's exit
    forearm_from: int = 0  # index into liner of the point at the top of the throat

    @property
    def liner_length(self) -> float:
        return length(self.liner)

    @property
    def bare_length(self) -> float:
        return sum(length(b) for b in self.bares)


def length(pts: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def seg_seg_dist_3d(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
    """Exact 3D minimum Euclidean distance between two line segments [p1, q1] and [p2, q2]
    using Ericson, Real-Time Collision Detection §5.1.9 (NEON-R21-2 / CARBON-R21-2)."""
    return polyline_seg_dist(np.asarray([p1, q1], dtype=float), np.asarray([p2, q2], dtype=float))


def polyline_seg_dist(a: np.ndarray, b: np.ndarray) -> float:
    """Exact 3D minimum Euclidean distance between two polylines `a` and `b` using vectorized
    Ericson §5.1.9 segment-to-segment distance (eliminates vertex-sampling upward bias;
    OPUS-R20-2 / NEON-R21-2 / CARBON-R21-2)."""
    a = np.atleast_2d(np.asarray(a, dtype=float))
    b = np.atleast_2d(np.asarray(b, dtype=float))
    if len(a) == 1:
        a = np.vstack([a, a])
    if len(b) == 1:
        b = np.vstack([b, b])
    p1 = a[:-1, None, :]
    d1 = a[1:, None, :] - p1
    p2 = b[None, :-1, :]
    d2 = b[None, 1:, :] - p2
    r = p1 - p2
    aa = np.sum(d1 * d1, axis=-1)
    ee = np.sum(d2 * d2, axis=-1)
    ff = np.sum(d2 * r, axis=-1)
    cc = np.sum(d1 * r, axis=-1)
    bb = np.sum(d1 * d2, axis=-1)
    eps = 1e-12
    safe_a = np.where(aa > eps, aa, 1.0)
    safe_e = np.where(ee > eps, ee, 1.0)
    denom = aa * ee - bb * bb
    non_par = denom > eps * safe_a * safe_e
    s = np.where(non_par, np.clip((bb * ff - cc * ee) / np.where(non_par, denom, 1.0), 0.0, 1.0), 0.0)
    t = (bb * s + ff) / safe_e
    s = np.where(t < 0.0, np.clip(-cc / safe_a, 0.0, 1.0), s)
    t = np.where(t < 0.0, 0.0, t)
    s = np.where(t > 1.0, np.clip((bb - cc) / safe_a, 0.0, 1.0), s)
    t = np.where(t > 1.0, 1.0, t)
    s = np.where(ee <= eps, np.clip(-cc / safe_a, 0.0, 1.0), s)
    t = np.where(ee <= eps, 0.0, t)
    s = np.where(aa <= eps, 0.0, s)
    t = np.where(aa <= eps, np.where(ee <= eps, 0.0, np.clip(ff / safe_e, 0.0, 1.0)), t)
    diff = (p1 + d1 * s[..., None]) - (p2 + d2 * t[..., None])
    return float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))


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


def _drum_end(k: int) -> tuple[np.ndarray, np.ndarray]:
    """Rope k of the J13 pair in the hand frame: its turns on the drum and its bare run into the palm."""
    seat = palm.rot_seats()[k]
    cx, cy, cz = thumb.drum_grooves()[k]
    # A turn and a half back from the tangent point, the way the rope winds on: against the sense it pulls in.
    a0 = math.atan2(seat.tangent[1] - cy, seat.tangent[0] - cx)
    turn = np.linspace(-1.5 * 2 * math.pi * seat.sense, 0.0, 145)
    rr = P.SERVO_SPOOL_PCD / 2
    wrap = np.stack([cx + rr * np.cos(a0 + turn), cy + rr * np.sin(a0 + turn), np.full_like(turn, cz)], axis=1)
    bare = np.array([seat.at(seat.tangent), seat.at(seat.face), seat.at(seat.mouth), seat.at(seat.shoulder)])
    return wrap, bare


# --- Across the wrist --------------------------------------------------------------
TUNNEL_FILL = P.WRIST_TUNNEL_FILL  # a finger liner sits in the tunnel where its seat in the palm's comb is, drawn in by this factor


def hermite(p0, t0, p1, t1, n: int) -> np.ndarray:
    """Cubic from p0 to p1 that leaves along unit vector t0 and arrives along t1, with both
    end tangents as long as the chord: one independent clamped elastic rod, to first order
    (no inter-liner contact repulsion across the gimbal bundle; decisions M21)."""
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    m = np.linalg.norm(p1 - p0)
    s = np.linspace(0.0, 1.0, n)[:, None]
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    return h00 * p0 + h10 * m * np.asarray(t0) + h01 * p1 + h11 * m * np.asarray(t1)


def tendon_names(joint: str) -> tuple[str, str]:
    """The names of a joint's two tendons, first one first: the first takes the spool's inner groove."""
    if joint.endswith("mcp_abd"):
        return ("+", "-")
    return ("a", "b") if joint == "thumb_cmc_rot" else ("extensor", "flexor")


def tunnel_point(joint: str, i: int) -> tuple[float, float]:
    """(x, y) in the hand frame at which tendon i of a joint leaves the wrist tunnel. J13's two are
    where its liners come down (decisions M20). A finger's is its seat in the palm's comb drawn
    in by TUNNEL_FILL, and the thumb's four J14 and J15 liners take the places left on the
    radial and ulnar sides: nominal independent-rod endpoints in a flexible bundle that self-packs
    inside the Ø16 mm tunnel (46.9% solid fill; not a pairwise-disjoint packing, so J13 b lands
    0.424 mm from nominal index_mcp_flex extensor)."""
    if joint == "thumb_cmc_rot":
        x, y, _ = thumb_rot_palm_liner(i)[-1]
        return float(x), float(y)
    step = P.LINER_SEAT_PITCH * TUNNEL_FILL
    if joint.startswith("thumb"):
        k = 2 * ("cmc_abd", "mcp_flex").index(joint.split("_", 1)[1]) + i
        return ((-2.5 * step, 0.5 * step), (-2.5 * step, -0.5 * step), (2.5 * step, -0.5 * step), (2.5 * step, -1.5 * step))[k]
    finger, kind = joint.split("_", 1)
    x, y = palm.liner_seats()[(finger, kind, tendon_names(joint)[i])]
    return x * TUNNEL_FILL, y * TUNNEL_FILL


# --- Down the forearm --------------------------------------------------------------
def s_bend_length(lateral: float, r: float = P.LINER_BEND_RADIUS) -> float:
    """Least length along the forearm in which a liner can move sideways by `lateral` and come
    back parallel, with no bend tighter than r: two arcs, with a straight between them once
    the arcs are quarter turns."""
    return 2 * r if lateral >= 2 * r else math.sqrt(max(4 * r * lateral - lateral * lateral, 0.0))


def s_bend(p0, p1, r: float = P.LINER_BEND_RADIUS) -> np.ndarray:
    """Points from p0 to p1, both headed along -Z: an arc of radius r, the straight tangent to
    both arcs, and the mirrored arc, all in the plane of -Z and the sideways move. p0 itself is
    left out. Raises if the move does not fit in the length given."""
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    side = (p1 - p0)[:2]
    lat, run = float(np.linalg.norm(side)), float(p0[2] - p1[2])
    if lat < 1e-9:
        return np.array([p1])
    if run < s_bend_length(lat, r) - 1e-9:
        raise ValueError(f"an S-bend of {lat:.2f} mm sideways needs {s_bend_length(lat, r):.2f} mm and has {run:.2f}")
    u = np.array([side[0] / lat, side[1] / lat, 0.0])
    down = np.array([0.0, 0.0, -1.0])
    cx, cz = lat - 2 * r, run  # from the first arc's centre to the second's, sideways and along
    dist = math.hypot(cx, cz)
    theta = math.atan2(cx, cz) + math.asin(min(2 * r / dist, 1.0))  # the angle both arcs turn through
    n = max(int(math.ceil(r * theta / STEP)), 2)
    first = [p0 + r * (1 - math.cos(t)) * u + r * math.sin(t) * down for t in np.linspace(0.0, theta, n + 1)[1:]]
    second = [p1 - r * (1 - math.cos(t)) * u - r * math.sin(t) * down for t in np.linspace(theta, 0.0, n + 1)]
    return np.array(first + second)


def _lane(seat: F.RowSeat, slot: int) -> tuple[float, float]:
    """(x, y) of a lane slot for the liner of a row seat. An inner liner's slot 0 is the one nearest
    its seat. An outer liner keeps one lane: slot k - 1 for row k of its face."""
    if seat.kind == "inner" and seat.col > 0:
        x, y = P.LANE_INNER_HIGH_XY[slot]
        return x, seat.side * y
    if seat.kind == "inner":
        return 0.0, seat.side * P.LANE_INNER_LOW_Y_BY_SIDE[seat.side][slot]
    x, y = P.LANE_OUTER_XY[slot]
    return seat.col * x, seat.side * y


def _face_rows(side: int) -> list[float]:
    """z of the servo rows on one face, from the wrist end."""
    return [z for s, z in F.comb_rows() if s == side]


def _row(seat: F.RowSeat) -> int:
    """A seat's row on its face, counted from the wrist end."""
    return _face_rows(seat.side).index(seat.centre[1])


def attic_floor() -> float:
    """z at which every liner is in its lane: ROUTE_CLEARANCE above the first row comb and its seats."""
    z_first = max(z for _, z in F.comb_rows())
    top = max(s.opening[1] for s in F.row_seats() if s.centre[1] == z_first)
    return top + P.ROUTE_CLEARANCE


def _tilt(seat: F.RowSeat) -> tuple[float, float]:
    """A seat's angle from the forearm's axis, radians, and the side (+1: towards +X) its rope leaves to."""
    return math.atan2(abs(seat.d[0]), -seat.d[1]), (1.0 if seat.d[0] > 0 else -1.0)


def _pre_arc(seat: F.RowSeat) -> np.ndarray:
    """Where a liner headed along -Z starts the last arc that turns it onto its seat's axis."""
    r = P.LINER_BEND_RADIUS
    tilt, sx = _tilt(seat)
    ox, oz = seat.opening
    return np.array([ox - sx * r * (1 - math.cos(tilt)), seat.y, oz + r * math.sin(tilt)])


def _into_seat(seat: F.RowSeat) -> np.ndarray:
    """The last arc onto the seat's axis, then down the seat to its shoulder. The start point is left out."""
    r = P.LINER_BEND_RADIUS
    tilt, sx = _tilt(seat)
    p = _pre_arc(seat)
    n = max(int(math.ceil(r * tilt / STEP)), 2)
    arc = [p + np.array([sx * r * (1 - math.cos(t)), 0.0, -r * math.sin(t)]) for t in np.linspace(0.0, tilt, n + 1)[1:]]
    return np.array(arc + [np.array(seat.at(seat.shoulder))])


def _combined_palmar_exit(seat: F.RowSeat, y_target: float = P.PALMAR_ROW0_OUTER_EXIT_Y) -> np.ndarray:
    """Smooth C1 two-arc 3D transition from vertical (-Z) at y = y_target directly onto a recessed
    palmar tier-0 outer seat's tilted axis at seat.opening (radius >= LINER_BEND_RADIUS everywhere),
    so the liner clears tier-0 dorsal (J01/J02) servo bodies immediately above the seat (NEON-R17-1)."""
    r = P.LINER_BEND_RADIUS + 0.01
    p0 = np.array(seat.at(seat.opening), dtype=float)
    t0 = np.array([-seat.d[0], 0.0, -seat.d[1]], dtype=float)
    t0 /= np.linalg.norm(t0)
    e_y = np.array([0.0, -1.0, 0.0])
    e_x = np.array([t0[2], 0.0, -t0[0]])
    if e_x[0] * t0[0] > 0:
        e_x = -e_x
    tan_tilt = -t0[0] / e_x[0]

    def eval_a1(a1: float):
        s_phi = tan_tilt / math.tan(a1)
        c_phi = math.sqrt(max(1.0 - s_phi * s_phi, 0.0))
        n = c_phi * e_y + s_phi * e_x
        p1 = p0 + r * math.sin(a1) * t0 + r * (1.0 - math.cos(a1)) * n
        t1 = math.cos(a1) * t0 + math.sin(a1) * n
        beta = math.atan2(-t1[1], t1[2])
        y2 = p1[1] - r * (1.0 - math.cos(beta))
        return y2, p1, t1, n, beta

    lo, hi = math.atan(tan_tilt) + 1e-4, math.pi / 2 - 0.01
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if eval_a1(mid)[0] > y_target:
            lo = mid
        else:
            hi = mid
    a1 = 0.5 * (lo + hi)
    _, p1, t1, n, beta = eval_a1(a1)
    n1 = max(int(math.ceil(r * a1 / STEP)), 4)
    arc1 = [p0 + r * math.sin(a) * t0 + r * (1.0 - math.cos(a)) * n for a in np.linspace(0.0, a1, n1 + 1)]
    m = np.array([0.0, math.cos(beta), math.sin(beta)])
    n2 = max(int(math.ceil(r * beta / STEP)), 4)
    arc2 = [p1 + r * math.sin(b) * t1 + r * (1.0 - math.cos(b)) * m for b in np.linspace(0.0, beta, n2 + 1)[1:]]
    return np.array(arc1 + arc2)[::-1]


def attic_exit(seat: F.RowSeat) -> np.ndarray:
    """Where a liner ends its S-bend across the attic. A liner of a face's first row ends it over its
    seat: at the start of its last arc on the +Y face, which has nothing above it, and at the
    attic's floor on the -Y face, where the +Y face's first servos reach through the spine below.
    For recessed palmar tier-0 outer seats (J03/J04; NEON-R17-1), the liner runs past J01/J02's
    palmar bottom at PALMAR_ROW0_OUTER_EXIT_Y before a C1 two-arc 3D entry directly into its seat.
    Every other liner ends it in its lane at the attic's floor."""
    k = _row(seat)
    floor = attic_floor()
    pre = _pre_arc(seat)
    if k == 0:
        if seat.side < 0 and seat.kind == "outer" and F.servo_y_offset(seat.side, seat.centre[1]) > 0:
            top = _combined_palmar_exit(seat)[0]
            return np.array([top[0], top[1], floor])
        return pre if pre[2] >= floor else np.array([pre[0], pre[1], floor])
    x, y = _lane(seat, k - 1)
    return np.array([x, y, floor])


def plan_key(seat: F.RowSeat) -> str:
    """A liner's name in THROAT_PLAN: its row on its face from the wrist, its column (r: +X, u: -X)
    and its seat (i: inner, o: outer)."""
    return f"{_row(seat)}{'r' if seat.col > 0 else 'u'}{seat.kind[0]}"


def throat_plan() -> dict[tuple[str, str], tuple[tuple[float, float], float]]:
    """(joint, kind) -> ((x, y) of the liner's place in the throat, how far it runs straight on
    below the throat before it turns), from THROAT_PLAN. tools/attic.py searched the places and
    the delays for the widest gap between any two liners across the attic."""
    out = {}
    for side in (1, -1):
        places = F.throat_slots(side)
        table = P.THROAT_PLAN[side]
        for seat in F.row_seats():
            if seat.side == side and seat.joint != "spare":
                index, delay = table[plan_key(seat)]
                out[(seat.joint, seat.kind)] = (places[index], delay)
    return out


def attic_span() -> float:
    """Length along the forearm of every liner's S-bend across the attic. All are the same, so
    two liners that move sideways by the same amount stay a fixed distance apart: the attic
    below the throat, less the one ATTIC_STEP a liner may run straight on first, down to the
    highest point at which any liner must be over its seat or in its lane."""
    top = max(float(attic_exit(s)[2]) for s in F.row_seats() if s.joint != "spare")
    return F.THROAT_Z[0] - P.ATTIC_STEP - top


def attic_run(seat: F.RowSeat, place: tuple[float, float], delay: float) -> np.ndarray:
    """A liner from the top of the throat to the end of its run across the attic, forearm frame:
    straight on for its delay, the S-bend, then straight on to where its lane or its seat takes over."""
    x, y = place
    end = attic_exit(seat)
    pts = [np.array([x, y, F.THROAT_Z[1]]), np.array([x, y, F.THROAT_Z[0]])]
    if delay > 0:
        pts.append(np.array([x, y, F.THROAT_Z[0] - delay]))
    turn = np.array([end[0], end[1], pts[-1][2] - attic_span()])
    pts += list(s_bend(pts[-1], turn))
    if turn[2] - end[2] > 1e-9:
        pts.append(end)
    return np.array(pts)


SEAT_RISE = F.SEAT_LEN - F.ROW_COMB_T  # an inner seat stands this far above its comb, towards the wrist


def forearm_liner(seat: F.RowSeat) -> np.ndarray:
    """A liner in the forearm frame, from the top of the throat to its end on its seat's shoulder."""
    place, delay = throat_plan()[(seat.joint, seat.kind)]
    rows = _face_rows(seat.side)
    k = _row(seat)
    pts = list(attic_run(seat, place, delay))

    def to(p, start_z: float | None = None) -> None:
        """Straight down to start_z, then an S-bend to p."""
        if start_z is not None and start_z < pts[-1][2] - 1e-9:
            pts.append(np.array([pts[-1][0], pts[-1][1], start_z]))
        pts.extend(s_bend(pts[-1], np.asarray(p, dtype=float)))

    def below(i: int) -> float:
        """Just under the comb of row i of this face: clear of it."""
        return F.row_comb_z(rows[i])[0] - P.ROUTE_CLEARANCE

    def above(i: int) -> float:
        """Just over the comb of row i and its inner seats."""
        return F.row_comb_z(rows[i])[1] + SEAT_RISE + P.ROUTE_CLEARANCE

    pre = _pre_arc(seat)
    def past(i: int) -> float:
        """Just under the spools of row i: clear of their flanges at x = 0 (spools sit at x = +/-11, r = 9)."""
        return rows[i] - P.SPOOL_FLANGE_D / 2

    for i in range(1, k if seat.kind == "inner" else 0):
        # Past the spools of row i - 1, every inner liner still in its lane steps one slot nearer its seat.
        # By then that row's own liner has left the slot it steps into.
        nxt = _lane(seat, k - 1 - i)
        to((nxt[0], nxt[1], above(i)), start_z=past(i - 1))
    if k and seat.kind == "inner":
        # First to its groove's plane, less LANE_INNER_SPLIT so the row's two liners stay apart, still on
        # the axis where it passes between the spools of the row before; then sideways to its seat, below them.
        to((0.0, pre[1] + seat.side * seat.col * P.LANE_INNER_SPLIT, past(k - 1)), start_z=below(k - 1))
        to(pre)
    elif k:
        to(pre, start_z=below(k - 1))
    elif seat.side < 0 and seat.kind == "outer" and F.servo_y_offset(seat.side, seat.centre[1]) > 0:
        entry = _combined_palmar_exit(seat)
        pts.extend(entry)
        pts.append(np.array(seat.at(seat.shoulder)))
        return np.array(pts)
    elif pre[2] < pts[-1][2] - 1e-9:
        pts.append(pre)
    pts.extend(_into_seat(seat))
    return np.array(pts)


def attic_need() -> float:
    """The least SERVO_TOP_MARGIN at which every liner's S-bend across the attic fits, at
    LINER_BEND_RADIUS: the present margin less what attic_span() has to spare over the longest
    S-bend any liner needs."""
    need = 0.0
    for seat in F.row_seats():
        if seat.joint != "spare":
            place, _ = throat_plan()[(seat.joint, seat.kind)]
            need = max(need, s_bend_length(float(np.hypot(*(attic_exit(seat)[:2] - np.array(place))))))
    return P.SERVO_TOP_MARGIN - (attic_span() - need)


def _spool_end(seat: F.RowSeat) -> tuple[np.ndarray, np.ndarray]:
    """A rope's bare run from its seat to its spool and its turns on the spool, forearm frame."""
    cx, cz = seat.centre
    bare = np.array([seat.at(seat.shoulder), seat.at(seat.mouth), seat.at(seat.tangent)])
    a0 = math.atan2(seat.tangent[1] - cz, seat.tangent[0] - cx)
    way = 1.0 if (seat.tangent[0] - cx) * seat.d[1] - (seat.tangent[1] - cz) * seat.d[0] > 0 else -1.0  # the way the rope carries on round the spool
    turn = np.linspace(0.0, way * 1.5 * 2 * math.pi, 145)
    rr = P.SERVO_SPOOL_PCD / 2
    wrap = np.stack([cx + rr * np.cos(a0 + turn), np.full_like(turn, seat.y), cz + rr * np.sin(a0 + turn)], axis=1)
    return bare, wrap


SPOOL_ROOT_R = P.SERVO_SPOOL_PCD / 2 - P.TENDON_WIRE_DIAMETER / 2


def route(joint: str, i: int, q: Mapping[str, float] | None = None, *, strict: bool = True) -> Route:
    """Tendon i (0 or 1) of an MG90S joint at joint values q: the whole of what is modelled.
    Across the wrist gimbal the liner is an independent clamped cubic from its nominal tunnel
    exit to its throat slot (no inter-liner contact solver); below the throat all same-face
    liners are pairwise disjoint >= PTFE_TUBE_OD."""
    T = K.link_transforms(q, strict=strict)
    hand, forearm = T["hand"], T["forearm"]
    seat = F.joint_seats(joint)[i]
    lower = apply(forearm, forearm_liner(seat))
    if joint == "thumb_cmc_rot":
        in_palm = apply(hand, thumb_rot_palm_liner(i))
    else:
        x, y = tunnel_point(joint, i)
        in_palm = apply(hand, [(x, y, TUNNEL_EXIT_Z)])
    leave, enter = hand[:3, :3] @ np.array([0.0, 0.0, -1.0]), forearm[:3, :3] @ np.array([0.0, 0.0, -1.0])
    n = max(int(math.ceil(np.linalg.norm(lower[0] - in_palm[-1]) / STEP)), 8)
    across = hermite(in_palm[-1], leave, lower[0], enter, n + 1)
    liner = np.vstack([in_palm, across[1:], lower[1:]])
    bends = min(radius_of_curvature(across), radius_of_curvature(lower), radius_of_curvature(in_palm[1:]) if len(in_palm) > 2 else math.inf)
    bare, wrap = _spool_end(seat)
    wraps, bares, roots = [apply(forearm, wrap)], [apply(forearm, bare)], [SPOOL_ROOT_R]
    if joint == "thumb_cmc_rot":
        drum, run = _drum_end(i)
        wraps, bares, roots = [apply(hand, drum), *wraps], [apply(hand, run), *bares], [thumb.DRUM_ROOT_R, *roots]
    name = f"{joint} {tendon_names(joint)[i]}"
    return Route(name, joint, tuple(wraps), tuple(bares), liner, tuple(roots), bends, len(in_palm) - 1, len(in_palm) + len(across) - 2)


def routes(q: Mapping[str, float] | None = None, *, strict: bool = True) -> list[Route]:
    """All 30 finger and thumb ropes."""
    return [route(j.name, i, q, strict=strict) for j in K.MG90S_JOINTS for i in range(2)]


def thumb_rot_route(k: int, q: Mapping[str, float] | None = None, *, strict: bool = True) -> Route:
    """Rope k of the J13 pair (0: the drum's proximal groove, which takes the spool's inner groove)."""
    return route("thumb_cmc_rot", k, q, strict=strict)


def thumb_rot_routes(q: Mapping[str, float] | None = None, *, strict: bool = True) -> list[Route]:
    return [thumb_rot_route(k, q, strict=strict) for k in range(2)]


def liner_cut(r: Route) -> float:
    """Length a liner is cut to before it is fitted, from the route at home: what is modelled, the
    run inside the palm that is not, LINER_SLACK for the wrist, and LINER_TRIM to trim at the hand."""
    if r.joint == "thumb_cmc_rot":
        in_palm = 0.0  # the whole liner is modelled, seat to seat
    elif r.joint.startswith("thumb"):
        in_palm = P.THUMB_FLEX_LINER_PALM_RUN
    else:
        in_palm = palm.comb_z()[0] + P.LINER_SEAT_DEPTH - TUNNEL_EXIT_Z  # straight up the tunnel to its seat in the palm's comb
    return r.liner_length + in_palm + P.LINER_SLACK + P.LINER_TRIM
