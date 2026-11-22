"""hand1 wrist ropes: what was measured when two families of fixes were tried (decisions M22).

Usage: uv run python tools/wrist_gate.py

The four wrist ropes (J16 pitch, J17 yaw) have no route from the wrist base to their spools
(docs/assembly.md section 11). This tool is the gate a fix has to pass before any part is
drawn for it. It builds a candidate wrist bay from plain solids (servo bodies and tabs, spools
at their flange radius, idler sheaves with their hub and rim, ropes as tubes), puts it in the
forearm as it is built (every MG90S, every spool, the 30 liners and their ropes, the spine and
its row combs), and measures every gap against its rule:

- a rope to anything it does not run in: ROUTE_CLEARANCE;
- a part to a part: CLEARANCE;
- anything to the shells: the same two figures, measured to the shells' inner radius.

A candidate passes only if no gap is short. Length is not a rule: a bay may be made deeper, and
the growth of the forearm is reported beside the margin.

Two families are tried, one staged pass each.

Standing. Both MG996R stand along the forearm, one on each face of the spine, with their spools
towards the roll hub. Each rope comes down the forearm, turns a quarter turn on a sheave and
runs level to its spool, so no rope leaves a groove's plane. Stage A is the servos and spools
alone. Stage B adds the two yaw ropes and their sheaves.

Lying. The pitch servo stays as built. The yaw servo hangs from the palmar face, the present
mount mirrored, and may be moved towards the hub. Each yaw rope leans straight from its eyelet
on the wrist to one sheave and runs on in its groove's plane.

Options (B) and (C) are one candidate, the yaw servo along the forearm with every sheave on a fork, built as
real parts by cad/wrist_bay.py and measured here with the spine, the brackets and their bolts in the scene.
(B) asks it to fit the bed with its shells in one piece, (C) with each shell in two lengths.

Option (A), a drive with no ropes, is gated here too: a crank on each horn and a pushrod to the hand. It is
solved as a linkage and held to its own rules (transmission angle, servo travel, safety factor, rod ends).

Every dimension comes from cad/parameters.py. tests/test_wrist_gate.py holds decisions M22 to
what this prints.
"""

from __future__ import annotations

import itertools
import math
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from trimesh.collision import CollisionManager  # noqa: E402

from cad import forearm as F  # noqa: E402
from cad import kinematics as K  # noqa: E402
from cad import parameters as P  # noqa: E402
from cad import routes  # noqa: E402
from cad import wrist as W  # noqa: E402
from tools import loads as L  # noqa: E402

S = P.MG996R
R_IN = F.R_IN
ROPE = P.WRIST_TENDON_WIRE_DIAMETER / 2
SHEAVE_PITCH_R = P.WRIST_SHEAVE_ROOT_D / 2 + ROPE  # the rope's centreline on a sheave
SHEAVE_RIM_R = SHEAVE_PITCH_R + P.WRIST_SHEAVE_FLANGE
SHEAVE_RIM_W = P.WRIST_SPOOL_GROOVE_W + 2 * P.WRIST_SHEAVE_RIM_WALL
SPOOL_H = P.MG996R_HORN_T + P.HORN_CLEAR + P.WRIST_SPOOL_WEB + 2 * (P.WRIST_SPOOL_GROOVE_W + P.WRIST_SPOOL_WEB)  # cad.forearm.wrist_spool
LAST_ROW_Z = min(z for *_, z in F.slots())  # the MG90S row nearest the hub: on the palmar face
# How near the wrist a standing servo's far end may come, per face: under the palmar row's bodies, which come
# through the spine, on the dorsal face; under that row's spools on the palmar face.
STANDING_TOP = {1: LAST_ROW_Z - P.MG90S.width / 2 - P.WRIST_GATE_STANDOFF, -1: LAST_ROW_Z - P.SPOOL_FLANGE_D / 2 - P.WRIST_GATE_STANDOFF}
STANDING_D = P.SPINE_THICKNESS / 2 + P.CLEARANCE  # a standing servo's near face, from the spine's mid-plane
EYELET = {"Y+": (P.WRIST_YAW_EYELET_X, 0.0, 0.0), "Y-": (-P.WRIST_YAW_EYELET_X, 0.0, 0.0)}  # where a yaw rope turns down, on the pitch axis
STALL_N = {t.joint: t.tension_n for t in L.tendon_loads()}


# --- Plain solids ------------------------------------------------------------------
def box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> trimesh.Trimesh:
    b = trimesh.creation.box(extents=(x1 - x0, y1 - y0, z1 - z0))
    b.apply_translation(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    return b


def cylinder(radius: float, a, b) -> trimesh.Trimesh:
    return trimesh.creation.cylinder(radius=radius, segment=[np.asarray(a, float), np.asarray(b, float)], sections=48)


def disc(centre, axis, radius: float, width: float) -> trimesh.Trimesh:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return cylinder(radius, np.asarray(centre) - axis * width / 2, np.asarray(centre) + axis * width / 2)


def tube(points, radius: float = ROPE) -> trimesh.Trimesh:
    segs = [trimesh.creation.cylinder(radius=radius, segment=[a, b], sections=8) for a, b in zip(points[:-1], points[1:]) if np.linalg.norm(np.asarray(b) - np.asarray(a)) > 1e-6]
    return trimesh.util.concatenate(segs)


def cq_mesh(wp) -> trimesh.Trimesh:
    verts, tris = wp.val().tessellate(0.05, 0.2)
    return trimesh.Trimesh([(v.x, v.y, v.z) for v in verts], tris)


def reach(mesh: trimesh.Trimesh) -> float:
    """How far from the forearm's axis a solid reaches."""
    return float(np.hypot(mesh.vertices[:, 0], mesh.vertices[:, 1]).max())


def tangents(a, centre, radius: float) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """The two straight runs from point a to a circle, in the circle's plane: (tangent point, unit direction,
    which way a pull along the rope turns the circle: +1 or -1)."""
    a, centre = np.asarray(a, float), np.asarray(centre, float)
    d = float(np.linalg.norm(centre - a))
    if d <= radius + 0.5:
        return []
    base, half = math.atan2(centre[1] - a[1], centre[0] - a[0]), math.asin(radius / d)
    out = []
    for sg in (1, -1):
        u = np.array([math.cos(base + sg * half), math.sin(base + sg * half)])
        t = a + math.sqrt(d * d - radius * radius) * u
        arm = t - centre
        out.append((t, u, int(np.sign(arm[0] * -u[1] - arm[1] * -u[0]))))
    return out


# --- The forearm as it is built ----------------------------------------------------
@lru_cache(maxsize=None)
def forearm_scene() -> dict[str, trimesh.Trimesh]:
    """Everything that turns with J18 at home, in the forearm's frame: the printed parts, every MG90S and both
    wrist servos as their envelopes, and the 30 liners with their ropes' bare runs."""
    meshes = {s: trimesh.load(ROOT / "stl" / s, force="mesh") for s in {i.stl for i in K.INSTANCES}}
    T = K.instance_transforms(None)
    out = {}
    for i in K.INSTANCES:
        if i.link == "forearm":
            m = meshes[i.stl].copy()
            m.apply_transform(T[i.name])
            out[i.name] = m
    for tier, side, col, z in F.slots():
        out[f"mg90s_t{tier}{'d' if side > 0 else 'p'}{'r' if col > 0 else 'u'}"] = cq_mesh(F.mg90s_envelope(side, col, z))
    for name, flip, z in F.wrist_servos():
        out[f"mg996r_{name}"] = cq_mesh(F.wrist_servo_envelope(flip, z))
    for r in routes.routes():
        out[f"liner {r.name}"] = tube(r.liner[r.forearm_from :], routes.LINER_R)
        out[f"rope {r.name}"] = tube(r.bares[-1], routes.ROPE_R)
    return out


WRIST_SPOOLS = tuple(f"spool_{P.JOINT_BY_NAME[n].code}" for n in P.WRIST_SERVO_JOINTS)
REDRAWN = ("mg996r_", "wrist_base", "roll_hub", "forearm_shell", *WRIST_SPOOLS)  # what a new bay replaces, or is measured another way


@lru_cache(maxsize=None)
def field(spine: bool = True) -> CollisionManager:
    """The forearm less what a new wrist bay redraws: the wrist servos and their spools, the hub, and the spine
    below the last row of MG90S. The shells are left out and measured as a radius; the wrist base is left out
    because a rope's hole in it moves with the rope. Without `spine`, the spine is left out too."""
    mgr = CollisionManager()
    for name, mesh in forearm_scene().items():
        if name.startswith(REDRAWN) or (name == "forearm_spine" and not spine):
            continue
        if name == "forearm_spine":
            keep = (mesh.vertices[mesh.faces][:, :, 2] > LAST_ROW_Z - P.SPOOL_FLANGE_D / 2 - P.WRIST_GATE_STANDOFF).all(axis=1)
            mesh = trimesh.Trimesh(mesh.vertices, mesh.faces[keep], process=False)
        mgr.add_object(name, mesh)
    return mgr


def hub_posts(z_end: float, turn: float) -> dict[str, trimesh.Trimesh]:
    """The roll hub's top and its four posts (decisions M17), with the shell ending at z_end and the posts turned
    by `turn` degrees from where they are."""
    r_post = R_IN - P.HUB_POST_FIT
    out = {"hub": cylinder(F.BASE_R_IN - P.ROLL_CLEAR, (0, 0, z_end - P.ROLL_HUB_T), (0, 0, z_end))}
    for k, angle in enumerate(F.boss_angles()):
        post = box(r_post - P.HUB_POST_DEPTH, r_post, -P.HUB_POST_HALF_W, P.HUB_POST_HALF_W, z_end, z_end + P.SHELL_BOSS_LEN)
        post.apply_transform(trimesh.transformations.rotation_matrix(math.radians(angle + turn), [0, 0, 1]))
        out[f"post{k}"] = post
    return out


# --- Measuring ---------------------------------------------------------------------
@dataclass(frozen=True)
class Gap:
    margin: float  # the gap less what the rule asks: negative is a failure
    gap: float
    need: float
    a: str
    b: str


def _is_rope(name: str) -> bool:
    return name.startswith(("rope_", "lean_"))


def _owner(name: str) -> str:
    return name.split("_")[1] if name.startswith(("rope_", "lean_", "sheave_")) else name.split("_")[0]


def measure(moving: dict[str, trimesh.Trimesh], spool_of: dict[str, str], z_end: float, turn: float = 0.0, spine: bool = True) -> list[Gap]:
    """Every gap of a candidate bay, worst first. moving: its solids. spool_of: rope -> the servo whose spool
    it winds on. A rope may touch its own sheave and spool; a servo's own body, tabs and spool belong together.
    Without `spine`, the spine as built is left out of the field: the candidate brings its own."""
    fixed = hub_posts(z_end, turn)
    mgr = {}
    for name, mesh in {**moving, **fixed}.items():
        mgr[name] = CollisionManager()
        mgr[name].add_object(name, mesh)
    out = []
    for name, mesh in moving.items():
        need = P.ROUTE_CLEARANCE if _is_rope(name) else P.CLEARANCE
        gap, other = field(spine).min_distance_single(mesh, return_name=True)
        out.append(Gap(gap - need, gap, need, name, other))
        if not name.startswith("spine_plate"):  # the spine's edges are the wall between the shells
            out.append(Gap(R_IN - reach(mesh) - need, R_IN - reach(mesh), need, name, "shell wall"))
        if not name.startswith("lean_"):  # the lean runs beside the MG90S rows, far above the hub
            for other in fixed:
                gap = mgr[name].min_distance_other(mgr[other])
                out.append(Gap(gap - need, gap, need, name, other))
    for a, b in itertools.combinations(list(moving), 2):
        if _owner(a) == _owner(b):
            continue
        rope_part = {_is_rope(a), _is_rope(b)} == {True, False}
        if rope_part:
            rope, part = (a, b) if _is_rope(a) else (b, a)
            if part == f"{spool_of[_owner(rope)]}_spool":
                continue
        need = P.CLEARANCE if not (_is_rope(a) or _is_rope(b)) else P.ROUTE_CLEARANCE
        gap = mgr[a].min_distance_other(mgr[b])
        out.append(Gap(gap - need, gap, need, a, b))
    return sorted(out, key=lambda g: g.margin)


# --- Standing family ---------------------------------------------------------------
@dataclass(frozen=True)
class Standing:
    """One MG996R standing along the forearm on a face of the spine, shaft towards the hub."""

    name: str  # 'yaw' or 'pitch'
    centre: tuple[float, float]  # its spool's axis, (x, y)
    radius: float  # tendon pitch radius of its spool
    levels: tuple[float, float]  # z of its spool's two grooves
    bottom: float  # z of its spool's far face
    solids: dict[str, trimesh.Trimesh]


def standing_servo(name: str, face: int, end: int, z_top: float) -> Standing:
    """face: the spine face it stands on. end: which end of the body the shaft is at, along X."""
    joint = f"wrist_{name}"
    z_face = z_top - S.height  # the gear tower's end, where the horn sits
    y0, y1 = sorted((face * STANDING_D, face * (STANDING_D + S.width)))
    cx, cy = end * (S.length / 2 - S.shaft_offset), face * (STANDING_D + S.width / 2)
    z_spool = z_face - P.HORN_GAP
    solids = {
        f"{name}_body": box(-S.length / 2, S.length / 2, y0, y1, z_face, z_top),
        f"{name}_tabs": box(-S.tab_span / 2, S.tab_span / 2, y0, y1, z_top - S.tab_height - S.tab_thickness, z_top - S.tab_height),
        f"{name}_spool": cylinder(F.wrist_spool_r(joint), (cx, cy, z_spool - SPOOL_H), (cx, cy, z_spool)),
    }
    levels = tuple(z_spool - g for g in F.wrist_spool_groove_z())
    return Standing(name, (cx, cy), P.WRIST_SPOOL_PCD[joint] / 2, levels, z_spool - SPOOL_H, solids)


def standing_bay(yaw_face: int, yaw_end: int, deeper: float = 0.0) -> tuple[Standing, Standing, float]:
    """Both servos, the shafts at opposite ends so the spools pass each other, and where the shell must end.
    deeper: how much further towards the hub the palmar servo stands than its face asks."""
    tops = {1: STANDING_TOP[1], -1: STANDING_TOP[-1] - deeper}
    yaw = standing_servo("yaw", yaw_face, yaw_end, tops[yaw_face])
    pitch = standing_servo("pitch", -yaw_face, -yaw_end, tops[-yaw_face])
    return yaw, pitch, min(yaw.bottom, pitch.bottom) - P.CLEARANCE


def bearings_for(joint: str, wrap: float) -> int:
    """MF63ZZ a sheave needs to carry a rope at its servo's stall, turned through `wrap` radians, inside the
    bearing's static rating: the rope presses the sheave with 2 T sin(wrap / 2)."""
    return max(1, math.ceil(2 * STALL_N[joint] * math.sin(wrap / 2) / P.MF63ZZ_STATIC_N - 1e-9))


def sheave(name: str, centre, axis, joint: str, wrap: float) -> dict[str, trimesh.Trimesh]:
    """An idler sheave as two discs: the grooved rim, and the hub that holds its bearings side by side."""
    n = bearings_for(joint, wrap)
    hub_w = n * P.PIVOT_BEARING_W + min(n, 2) * P.BEARING_FLANGE_W
    return {f"sheave_{name}_rim": disc(centre, axis, SHEAVE_RIM_R, SHEAVE_RIM_W), f"sheave_{name}_hub": disc(centre, axis, P.WRIST_SHEAVE_HUB_D / 2, hub_w)}


def quarter_turn(name: str, servo: Standing, level: int, a: tuple[float, float], start, sense: int) -> dict[str, trimesh.Trimesh] | None:
    """A rope that comes straight from `start` at the wrist to a sheave over point a, turns a quarter turn on it
    and runs level to its spool, pulling the spool the way `sense` says. None if no such run exists."""
    z = servo.levels[level]
    run = [t for t in tangents(a, servo.centre, servo.radius) if t[2] == sense]
    if not run:
        return None
    t, u, _ = run[0]
    u3 = np.array([u[0], u[1], 0.0])
    centre = np.array([a[0], a[1], z + SHEAVE_PITCH_R]) + SHEAVE_PITCH_R * u3
    arc = [centre - SHEAVE_PITCH_R * (math.cos(w) * u3 + math.sin(w) * np.array([0, 0, 1.0])) for w in np.linspace(0, math.pi / 2, 7)]
    top = np.asarray(start, float)
    along = lambda zz: top + (arc[0] - top) * ((top[2] - zz) / (top[2] - arc[0][2]))  # noqa: E731  the straight run, at height zz
    z_bay = LAST_ROW_Z - P.SPOOL_FLANGE_D / 2
    out = sheave(name, centre, (-u[1], u[0], 0.0), f"wrist_{servo.name}", math.pi / 2)
    out[f"lean_{name}"] = tube([along(W.BASE_Z0 - P.WRIST_BASE_T), along(z_bay)])  # beside the MG90S rows, from under the wrist base
    out[f"rope_{name}"] = tube([along(z_bay), *arc, np.array([t[0], t[1], z])])
    return out


@dataclass(frozen=True)
class Result:
    margin: float  # the worst gap's
    growth: float  # how much longer the forearm's shells become
    what: dict
    worst: tuple[Gap, ...]


POST_TURNS = (0.0, 25.0, -25.0)  # the hub's posts where they are, and turned either way clear of the spine's edge
YAW_POINTS = [(P.WRIST_YAW_EYELET_X, 0.0)] + [(x, y) for x in (26.5, 27.5, 28.5, 29.5) for y in (-13.0, -15.0, -17.0, -18.5, -20.0)]  # straight down the spine's edge, or leaning into the palmar edge strip


def standing_stage_a() -> list[Result]:
    """Servos and spools alone, for each face and shaft end and each turn of the hub's posts."""
    out = []
    for face, end, turn in itertools.product((1, -1), (1, -1), POST_TURNS):
        yaw, pitch, z_end = standing_bay(face, end)
        gaps = measure({**yaw.solids, **pitch.solids}, {}, z_end, turn)
        out.append(Result(gaps[0].margin, F.Z_END - z_end, dict(yaw_face=face, yaw_end=end, post_turn=turn), tuple(gaps[:3])))
    return sorted(out, key=lambda r: -r.margin)


def standing_stage_b(deeper: tuple[float, ...] = (0.0, 3.5, 7.0, 10.5)) -> list[Result]:
    """Stage A plus the two yaw ropes and their sheaves. For each discrete choice each rope takes the point,
    of YAW_POINTS, that suits it best alone; the pair is then measured together."""
    out = []
    for face, end, deep, turn in itertools.product((1, -1), (1, -1), deeper, POST_TURNS[1:]):
        yaw, pitch, z_end = standing_bay(face, end, deep)
        base = {**yaw.solids, **pitch.solids}
        for sense, levels in itertools.product((1, -1), ((0, 1), (1, 0))):
            pair, points = {}, {}
            for rope, sx, sn, level in (("Y+", 1, sense, levels[0]), ("Y-", -1, -sense, levels[1])):
                best = None
                for x, y in YAW_POINTS:
                    solids = quarter_turn(rope, yaw, level, (sx * x, y), EYELET[rope], sn)
                    if solids is None:
                        continue
                    margin = measure({**base, **solids}, {rope: "yaw"}, z_end, turn)[0].margin
                    if best is None or margin > best[0]:
                        best = (margin, solids, (sx * x, y))
                if best is None:
                    break
                pair.update(best[1])
                points[rope] = best[2]
            else:
                gaps = measure({**base, **pair}, {"Y+": "yaw", "Y-": "yaw"}, z_end, turn)
                what = dict(yaw_face=face, yaw_end=end, deeper=deep, post_turn=turn, sense=sense, levels=levels, points=points)
                out.append(Result(gaps[0].margin, F.Z_END - z_end, what, tuple(gaps[:3])))
    return sorted(out, key=lambda r: (-r.margin, r.growth))


# --- Lying family ------------------------------------------------------------------
def yaw_lean(face: int, points: list[tuple[float, float]] | None = None, z_end: float | None = None) -> tuple[float, float, tuple[float, float], str]:
    """The yaw ropes leaning straight from their eyelets into the edge strips of one face, beside the MG90S rows,
    to mirrored end points: (best clearance to everything but the spine, the same with the spine as it is, the
    +X rope's end point, what is nearest), each figure the worse of the two ropes. The spine's notch can be cut
    to suit, which is why it is taken out of the first figure."""
    z_end = LAST_ROW_Z - P.SPOOL_FLANGE_D / 2 - 1.5 if z_end is None else z_end
    points = points or [(x, y) for x in (28.0, 28.5, 29.0, 29.5, 30.0) for y in (16.0, 16.5, 17.0, 17.5, 18.0, 19.0, 19.5)]
    best = (-math.inf, -math.inf, (0.0, 0.0), "")
    for x, y in points:
        if math.hypot(x, y) > R_IN - P.ROUTE_CLEARANCE - ROPE:
            continue
        worst = (math.inf, math.inf, "")
        for rope, sx in (("Y+", 1), ("Y-", -1)):  # the two sides differ: the throat and the liners are not mirrored
            eye, end = np.array(EYELET[rope]), np.array([sx * x, face * y, z_end])
            d = (end - eye) / np.linalg.norm(end - eye)
            run = tube([eye + d * ((W.BASE_Z0 - P.WRIST_BASE_T) / d[2]), end])
            gap, other = field(spine=False).min_distance_single(run, return_name=True)
            if gap < worst[0]:
                worst = (gap, min(field().min_distance_single(run), worst[1]), other)
            else:
                worst = (worst[0], min(field().min_distance_single(run), worst[1]), worst[2])
        if worst[0] > best[0]:
            best = (worst[0], worst[1], (x, face * y), worst[2])
    return best


def lying_yaw_servo(flip: int, z: float) -> tuple[dict[str, trimesh.Trimesh], tuple[float, float]]:
    """The yaw MG996R hung from the palmar face, the present mount mirrored in the spine's plane, with its
    spool; and its spool's axis as (x, z)."""
    body = cq_mesh(F.wrist_servo_envelope(flip, z))
    body.vertices[:, 1] *= -1
    body.faces = body.faces[:, ::-1]
    ax, ay, _ = F.wrist_spool_axis(flip, z)
    spool = cylinder(F.wrist_spool_r("wrist_yaw"), (ax, -ay - SPOOL_H, z), (ax, -ay, z))
    return {"yaw_body": body, "yaw_spool": spool}, (ax, z)


LYING_GROOVE_Y = tuple(-(F.wrist_spool_axis(1, 0.0)[1] + g) for g in F.wrist_spool_groove_z())  # the mirrored spool's groove planes


def lean_and_turn(name: str, corner, centre: tuple[float, float], sense: int) -> tuple[dict[str, trimesh.Trimesh], float] | None:
    """A yaw rope that leans straight from its eyelet to a sheave and runs on, in the plane of its groove, to
    the spool at `centre`. corner: where the two straight runs would meet, in the groove's plane. The sheave
    lies in the plane of the two runs, so the rope leaves neither groove's plane. Returns the solids and the
    wrap in radians, or None if no such run exists."""
    eye, q = np.array(EYELET[name]), np.asarray(corner, float)
    d1 = (q - eye) / np.linalg.norm(q - eye)
    run = [t for t in tangents((q[0], q[2]), centre, P.WRIST_SPOOL_PCD["wrist_yaw"] / 2) if t[2] == sense]
    if not run:
        return None
    t2, u2, _ = run[0]
    t, d2 = np.array([t2[0], q[1], t2[1]]), np.array([u2[0], 0.0, u2[1]])
    wrap = math.acos(float(np.clip(d1 @ d2, -1.0, 1.0)))
    if not 1e-3 < wrap < math.radians(150.0):
        return None
    inward = (d2 - d1) / np.linalg.norm(d2 - d1)
    centre3 = q + SHEAVE_PITCH_R / math.cos(wrap / 2) * inward
    on, off = q - SHEAVE_PITCH_R * math.tan(wrap / 2) * d1, q + SHEAVE_PITCH_R * math.tan(wrap / 2) * d2
    if (t - off) @ d2 < P.ROUTE_CLEARANCE:  # the sheave would sit on the spool
        return None
    out = sheave(name, centre3, np.cross(d1, d2), "wrist_yaw", wrap)
    out[f"lean_{name}"] = tube([eye + d1 * ((W.BASE_Z0 - P.WRIST_BASE_T) / d1[2]), on])
    out[f"rope_{name}"] = tube([off, t])
    return out, wrap


def lying_stage_b(lower: tuple[float, ...] = (0.0, 5.0, 10.0, 15.0, 20.0)) -> list[Result]:
    """The yaw pair on a palmar-hung yaw servo, with the pitch servo and its spool as built. Each rope takes the
    corner point that suits it best; the result is the worse of the pair."""
    (_, pitch_flip, pitch_z), (_, _, yaw_z) = F.wrist_servos()
    scene = forearm_scene()
    pitch = {"pitch_body": cq_mesh(F.wrist_servo_envelope(pitch_flip, pitch_z)), "pitch_spool": scene[WRIST_SPOOLS[0]]}
    out = []
    for down, flip in itertools.product(lower, (1, -1)):
        yaw, centre = lying_yaw_servo(flip, yaw_z - down)
        z_end = F.Z_END - down
        best: dict[tuple[str, int], tuple] = {}
        for (rope, sx), sense in itertools.product((("Y+", 1), ("Y-", -1)), (1, -1)):
            found = (-math.inf, None, None)
            for gy, x in itertools.product(LYING_GROOVE_Y, (22.0, 24.0, 26.0)):
                if math.hypot(x, gy) > R_IN - P.ROUTE_CLEARANCE - ROPE:
                    continue
                for z in np.arange(LAST_ROW_Z - P.SPOOL_FLANGE_D / 2 - 1.5, centre[1] + 2.0, -4.0):
                    made = lean_and_turn(rope, (sx * x, gy, z), centre, sense)
                    if made is None:
                        continue
                    gaps = measure({**pitch, **yaw, **made[0]}, {rope: "yaw"}, z_end)
                    if gaps[0].margin > found[0]:
                        found = (gaps[0].margin, gaps[0], dict(corner=(sx * x, round(gy, 2), float(z)), wrap_deg=round(math.degrees(made[1]), 1), bearings=bearings_for("wrist_yaw", made[1])))
            best[rope, sense] = found
        for sense in (1, -1):
            a, b = best["Y+", sense], best["Y-", -sense]
            if a[1] is None or b[1] is None:
                continue
            what = dict(lower=down, shaft_side=flip, sense=sense, **{"Y+": a[2], "Y-": b[2]})
            out.append(Result(min(a[0], b[0]), down, what, tuple(sorted((a[1], b[1]), key=lambda g: g.margin))))
    return sorted(out, key=lambda r: (-r.margin, r.growth))


# --- Option (A): pushrods on the two horns ------------------------------------------
# Each MG996R, where it is built, turns a crank on its stock horn. A rod with a rod end at each end joins the
# crank's ball to a ball on the hand, so the two rods carry pitch and yaw between them (a 2-RSS linkage). A
# candidate is ten numbers: each crank's radius, each hand ball's place (across the axis from its servo's shaft,
# dorsal, distal) and each crank's angle at home. Nothing is drawn for it: the figures below decide first.
ROD_R = P.PUSHROD_D / 2
STALL_NM = L.stall_nm(P.MG996R_STALL_KGCM)
# The plane the cranks' balls turn in: a plate on the horn as thick as a wrist spool's base, and half a ball above it.
CRANK_PLANE_Y = F.wrist_spool_axis(1, 0.0)[1] + P.MG996R_HORN_T + P.HORN_CLEAR + P.WRIST_SPOOL_WEB + P.ROD_END_BALL_W / 2
HEAD_REACH = R_IN - P.CLEARANCE - P.ROD_END_HEAD_D / 2  # how far from the axis a rod end's centre may be, inside the shells
ROD_REACH = R_IN - P.ROUTE_CLEARANCE - ROD_R  # and a rod's centreline
SERVO_SWING = P.SERVO_RANGE_DEG / 2 - P.WRIST_SERVO_END_MARGIN_DEG  # what L2 lets a wrist servo turn each way
PUSHROD_BOUNDS = ((8.0, 30.0), (8.0, 30.0), (2.0, 45.0), (5.0, 45.0), (-25.0, 30.0), (2.0, 45.0), (5.0, 45.0), (-25.0, 30.0), (-45.0, 45.0), (-45.0, 45.0))


@lru_cache(maxsize=None)
def wrist_need() -> tuple[float, float]:
    """(pitch, yaw) holding torque the load model asks of the wrist, N*m: the hand and the payload, gravity square to the lever."""
    return tuple(float(L.wrist_load(j).need_nm) for j in P.WRIST_SERVO_JOINTS)


def _pose_grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    j16, j17 = P.JOINT_BY_NAME["wrist_pitch"], P.JOINT_BY_NAME["wrist_yaw"]
    pitch, yaw = np.meshgrid(np.linspace(j16.lo, j16.hi, n), np.linspace(j17.lo, j17.hi, n), indexing="ij")
    return np.radians(pitch.ravel()), np.radians(yaw.ravel())


def pushrod_poses(x, n: int = 13) -> dict[str, np.ndarray]:
    """A candidate's linkage solved at n x n poses of pitch and yaw. Arrays are (poses, rods) unless said. 'short'
    is how far, as a fraction of the crank, a rod falls short of reaching at the worst pose (0: it reaches at
    every pose). The hand turns as cad.wrist.pose_hand turns it."""
    r, ball, home = np.asarray(x[:2], float), (x[2:5], x[5:8]), np.radians(x[8:10])
    th, ps = _pose_grid(n)
    ct, st, cp, sp = np.cos(th), np.sin(th), np.cos(ps), np.sin(ps)
    yaw_axis = np.stack([np.zeros_like(th), ct, st], axis=1)  # the ring's Y axis, turned by the pitch
    out = {k: [] for k in ("angle", "row", "mu_crank", "mu_hand", "tilt_hand", "tilt_crank", "crank_ball", "hand_ball")}
    short = 0.0
    for i, (_, flip, z) in enumerate(F.wrist_servos()):
        sg = -flip  # the crank reaches across the forearm's axis
        c = np.array([F.wrist_spool_axis(flip, z)[0], CRANK_PLANE_Y, z])
        a, b, d = ball[i]
        p0 = np.array([sg * a, b, d])
        length = np.linalg.norm(p0 - (c + r[i] * np.array([sg * math.cos(home[i]), 0.0, math.sin(home[i])])))
        hx, hy, hz = p0[0] * cp + p0[2] * sp, np.full_like(th, p0[1]), -p0[0] * sp + p0[2] * cp  # yaw about Y
        pw = np.stack([hx, hy * ct - hz * st, hy * st + hz * ct], axis=1)  # then pitch about X
        dv = pw - c
        k = ((dv * dv).sum(axis=1) + r[i] ** 2 - length**2) / (2 * r[i])
        ax, bz = sg * dv[:, 0], dv[:, 2]
        h = np.hypot(ax, bz)
        short = max(short, float((np.abs(k) - h).max() / r[i]))
        base, swing = np.arctan2(bz, ax), np.arccos(np.clip(k / np.maximum(h, 1e-9), -1.0, 1.0))
        both = np.stack([base + swing, base - swing])
        both = (both - home[i] + math.pi) % (2 * math.pi) - math.pi + home[i]
        al = np.where(np.abs(both[0] - home[i]) < np.abs(both[1] - home[i]), both[0], both[1])
        s = c + r[i] * np.stack([sg * np.cos(al), np.zeros_like(al), np.sin(al)], axis=1)
        u = (pw - s) / length
        t = np.stack([-sg * np.sin(al), np.zeros_like(al), np.cos(al)], axis=1)  # the way the crank's ball moves
        den = r[i] * (u * t).sum(axis=1)
        vp = np.cross(np.array([1.0, 0.0, 0.0]), pw)  # the way the hand's ball moves per radian of pitch, and of yaw
        vy = np.cross(yaw_axis, pw)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["row"].append(np.stack([(u * vp).sum(axis=1) / den, (u * vy).sum(axis=1) / den], axis=1))
        stud = np.stack([cp, sp * st, -sp * ct], axis=1)  # the hand ball's stud lies along the hand's X axis
        out["angle"].append(np.degrees(al - home[i]))
        out["mu_crank"].append(np.degrees(np.arcsin(np.clip(np.abs((u * t).sum(axis=1)), 0, 1))))
        out["mu_hand"].append(np.degrees(np.arcsin(np.clip(np.linalg.norm(np.cross(u, pw / np.linalg.norm(pw, axis=1)[:, None]), axis=1), 0, 1))))
        out["tilt_hand"].append(np.degrees(np.arcsin(np.clip(np.abs((u * stud).sum(axis=1)), 0, 1))))
        out["tilt_crank"].append(np.degrees(np.arcsin(np.clip(np.abs(u[:, 1]), 0, 1))))
        out["crank_ball"].append(s)
        out["hand_ball"].append(pw)
    return {**{k: np.stack(v, axis=1) for k, v in out.items()}, "short": max(short, 0.0)}


@dataclass(frozen=True)
class PushrodFigures:
    """A pushrod candidate's worst figures over the wrist's whole range."""

    sf_direction: float  # continuous safety factor with gravity in the worst direction across the forearm
    sf_pitch: float  # the same with the load on one axis only, as tools/loads.py checks a wrist joint
    sf_yaw: float
    mu_crank: float  # smallest transmission angle at a crank, degrees
    mu_hand: float  # and at a hand ball: between the rod and the line from the gimbal's centre
    travel: float  # the most a servo turns from its centre, degrees
    tilt_hand: float  # the most a rod leans out of the plane square to its hand ball's stud, degrees
    tilt_crank: float
    reach: float  # how far past HEAD_REACH or ROD_REACH the linkage comes, mm (negative: inside)
    rod_n: float  # the largest rod force at servo stall
    length: float  # the longer rod, ball centre to ball centre

    @property
    def sf_stall(self) -> float:
        return self.sf_direction / L.continuous_fraction()


def pushrod_figures(x, n: int = 13) -> PushrodFigures | None:
    k = pushrod_poses(x, n)
    if k["short"] > 0.0:
        return None
    jac = k["row"]  # (poses, rods, 2): servo degrees per degree of pitch and of yaw
    det = jac[:, 0, 0] * jac[:, 1, 1] - jac[:, 0, 1] * jac[:, 1, 0]
    if not np.isfinite(jac).all() or (np.abs(det) < 1e-9).any():
        return None
    inv_t = np.stack([np.stack([jac[:, 1, 1], -jac[:, 1, 0]], axis=1), np.stack([-jac[:, 0, 1], jac[:, 0, 0]], axis=1)], axis=1) / det[:, None, None]
    need = np.array(wrist_need())
    cont = STALL_NM * L.continuous_fraction()
    per_axis = np.abs(inv_t * need).max(axis=1)  # (poses, 2): the busier servo's torque for each axis's load alone
    # The forearm level and rolled to any angle: the two axes' loads go as the cosine and the sine of the roll.
    any_way = np.linalg.norm(inv_t * need, axis=2).max(axis=1)
    lean = [np.hypot(b[..., 0], b[..., 1]).max() for b in (k["crank_ball"], k["hand_ball"])]
    z0 = W.BASE_Z0  # where a rod passes the wrist base: it must be inside the shells from there down
    at_base = k["hand_ball"] + (k["crank_ball"] - k["hand_ball"]) * ((z0 - k["hand_ball"][..., 2]) / (k["crank_ball"][..., 2] - k["hand_ball"][..., 2]))[..., None]
    reach = max(lean[0] - HEAD_REACH, np.hypot(at_base[..., 0], at_base[..., 1]).max() - ROD_REACH)
    force = STALL_NM * 1000.0 / (np.asarray(x[:2]) * np.sin(np.radians(k["mu_crank"]))).min()
    length = float(np.linalg.norm(k["hand_ball"] - k["crank_ball"], axis=2).max())
    return PushrodFigures(
        float(cont / any_way.max()), float(cont / per_axis[:, 0].max()), float(cont / per_axis[:, 1].max()),
        float(k["mu_crank"].min()), float(k["mu_hand"].min()), float(np.abs(k["angle"]).max()),
        float(k["tilt_hand"].max()), float(k["tilt_crank"].max()), float(reach), float(force), length,
    )  # fmt: skip


def _pushrod_cost(x, limit: float, by: str) -> float:
    f = pushrod_figures(x, 7)
    if f is None:
        return 10.0 + pushrod_poses(x, 7)["short"]
    short = max(0.0, limit - f.mu_crank) + max(0.0, limit - f.mu_hand) + max(0.0, f.travel - SERVO_SWING) + max(0.0, f.reach)
    return short - (f.sf_direction if by == "direction" else min(f.sf_pitch, f.sf_yaw))


def pushrod_search(limit: float, by: str = "direction", maxiter: int = 800, popsize: int = 40, seed: int = 22) -> tuple[tuple[float, ...], PushrodFigures]:
    """The best pushrod candidate a seeded differential evolution finds with every transmission angle at least
    `limit`, the servos inside L2's travel and the linkage inside the shells: (its ten numbers, its figures).
    by: 'direction' ranks by the safety factor with gravity in the worst direction, 'axis' by the worse of the
    two one-axis factors. A search, not a proof; a short run finds less than a long one."""
    from scipy.optimize import differential_evolution

    res = differential_evolution(_pushrod_cost, PUSHROD_BOUNDS, args=(limit, by), seed=seed, maxiter=maxiter, popsize=popsize, tol=1e-8, polish=False)
    return tuple(float(v) for v in res.x), pushrod_figures(res.x)


# The best candidates found, typed here like the coupler's pivots: (transmission limit, ranked by) -> ten numbers.
# Each is the best of four seeds of pushrod_search at its default length, polished with a simplex and rounded.
# tests/test_wrist_gate.py holds decisions M22 to their figures and checks a short search finds nothing better.
PUSHROD_BEST = {
    (P.TRANSMISSION_ANGLE_MIN_DEG, "direction"): (20.71, 21.97, 32.93, 5.0, -0.01, 2.1, 22.86, 1.46, -10.42, 2.3),
    (P.TRANSMISSION_ANGLE_MIN_DEG, "axis"): (23.4, 23.27, 19.11, 17.31, 2.38, 18.89, 17.25, 2.24, -2.03, -1.67),
    (P.TRANSMISSION_ANGLE_FLOOR_DEG, "direction"): (23.5, 18.61, 2.01, 27.9, -1.0, 34.46, 5.0, -2.95, 0.38, -10.74),
    (P.TRANSMISSION_ANGLE_FLOOR_DEG, "axis"): (23.25, 23.16, 19.19, 20.51, 1.25, 19.0, 20.46, 1.13, -3.36, -2.96),
}


def pushrod_best(limit: float, by: str = "direction") -> PushrodFigures:
    return pushrod_figures(PUSHROD_BEST[limit, by])


def lone_crank_bound(limit: float) -> float:
    """The most continuous safety factor one servo can give an axis it drives alone through a crank and a long
    rod: the crank may swing 90 - limit degrees each way, so over the pitch range its ratio averages that over
    the range's half, and it must be no less than its average somewhere."""
    j = P.JOINT_BY_NAME["wrist_pitch"]
    return (90.0 - limit) / ((j.hi - j.lo) / 2) * STALL_NM * L.continuous_fraction() / wrist_need()[0]


def pushrod_clearance(x, n: int = 3) -> Gap:
    """The worst gap of a candidate's two rods in the forearm as it is built, over n x n poses: each rod as a
    tube from the wrist base down to its crank, against the field and the shells. The wrist base, the gimbal and
    the two wrist servos are left out: they would be redrawn."""
    k = pushrod_poses(x, n)
    worst = None
    for pose in range(k["hand_ball"].shape[0]):
        for rod in range(2):
            top, bottom = k["hand_ball"][pose, rod], k["crank_ball"][pose, rod]
            start = top + (bottom - top) * ((W.BASE_Z0 - top[2]) / (bottom[2] - top[2])) if top[2] > W.BASE_Z0 else top
            run = tube([start, bottom], ROD_R)
            gap, other = field().min_distance_single(run, return_name=True)
            gap = max(gap, 0.0)  # 0: the rod hits it
            for g in (Gap(gap - P.ROUTE_CLEARANCE, gap, P.ROUTE_CLEARANCE, f"rod {rod}", other), Gap(R_IN - reach(run) - P.ROUTE_CLEARANCE, R_IN - reach(run), P.ROUTE_CLEARANCE, f"rod {rod}", "shell wall")):
                if worst is None or g.margin < worst.margin:
                    worst = g
    return worst


def rod_euler_n(length: float) -> float:
    """Euler's buckling load of the rod, pinned at both ends, N."""
    return math.pi**2 * P.STEEL_E_MPA * (math.pi * P.PUSHROD_D**4 / 64) / length**2


def pushrod_gate(limit: float) -> dict[str, bool]:
    """Option (A) at one transmission-angle limit: each rule of the gate, met or not, by the candidate that does
    best with gravity in the worst direction. The search weighs every rule but the last four, so those are that
    candidate's own figures, not the best a pushrod drive could show."""
    x, f = PUSHROD_BEST[limit, "direction"], pushrod_best(limit)
    return {
        "transmission": min(f.mu_crank, f.mu_hand) >= limit - 1e-6,
        "travel": f.travel <= SERVO_SWING + 1e-6,
        "inside the shells": f.reach <= 1e-6,
        "safety factor, continuous": f.sf_direction >= 1.0,
        "safety factor, stall": f.sf_stall >= 1.0,
        "rod end tilt": f.tilt_hand <= P.ROD_END_TILT_DEG and f.tilt_crank <= P.ROD_END_TILT_DEG,
        "rod end load": f.rod_n <= P.ROD_END_TENSILE_N[1],
        "rod buckling": f.rod_n <= rod_euler_n(f.length),
        "clearance": pushrod_clearance(x).margin >= 0.0,
    }


# --- Options (B) and (C): the yaw servo along the forearm, sheaves on forks ------------
# The candidate is cad/wrist_bay.py's: real solids, not stand-ins. The pitch servo stays as built; the yaw servo
# lies along the forearm below it; the palmar pitch rope crosses the spine on two sheaves and each yaw rope turns
# on one. Every sheave stands in a fork that is bolted to the spine, and the spine is drawn with every cut.
BAY_TOP = LAST_ROW_Z - P.MG90S.width / 2 - P.CLEARANCE - 1.0  # below the last row's cutouts: the spine is redrawn from here down
MOUNTED = frozenset({("pitch_body", "spine_plate"), ("yaw_body", "spine_plate"), ("spine_plate", "hub")})  # a servo's tabs lie on the spine, and the spine stands on the hub


@lru_cache(maxsize=None)
def _spine_above() -> object:
    """The spine as built, from the wrist down to the bay."""
    from cad.palm import _box

    return F.forearm_spine().intersect(_box(-F.F_REACH, F.F_REACH, -F.F_REACH, F.F_REACH, BAY_TOP, F.Z_TOP + 10.0))


def bay_spine() -> tuple[object, object]:
    """The candidate's spine in two pieces: (as built from the wrist down to the bay, a plain plate from there to
    where the shells would end with the pitch servo's cutout and holes as built), each less everything
    cad.wrist_bay.spine_cuts() takes out."""
    import cadquery as cq
    from cad import wrist_bay as B
    from cad.palm import _box

    w, c = P.MG996R, P.CLEARANCE
    flip, pz = B.pitch_servo()
    xc = -flip * P.WRIST_SERVO_X
    plate = _box(-F.R_OUT, F.R_OUT, -F.T2, F.T2, B.z_end(), BAY_TOP)
    plate = plate.cut(_box(xc - w.length / 2 - c, xc + w.length / 2 + c, -F.T2 - 1.0, F.T2 + 1.0, pz - w.width / 2 - c, pz + w.width / 2 + c))
    holes = [(xc + d * w.hole_spacing / 2, pz + e * P.MG996R_HOLE_PITCH_W / 2) for d in (1, -1) for e in (1, -1)]
    plate = plate.cut(cq.Workplane("XZ").pushPoints(holes).circle(P.M3_CLEAR / 2).extrude(F.T2 + 1.0, both=True))
    cuts = B.spine_cuts()
    return _spine_above().cut(cuts), plate.cut(cuts)


def bay_scene() -> tuple[dict[str, trimesh.Trimesh], dict[str, str], float]:
    """Every solid of the candidate bay, named for measure(): (solids, rope -> the servo whose spool it winds on,
    where the shells end). 'spine_plate' is the spine in the bay; the spine above it is bay_gaps()'s."""
    from cad import wrist_bay as B

    flip, pz = B.pitch_servo()
    out = {
        "pitch_body": cq_mesh(F.wrist_servo_envelope(flip, pz)),
        "pitch_spool": forearm_scene()[WRIST_SPOOLS[0]],
        "yaw_body": cq_mesh(B.yaw_servo_envelope()),
        "yaw_spool": cq_mesh(B.yaw_spool_envelope()),
        "spine_plate": cq_mesh(bay_spine()[1]),
        "spine_fork_palmar": cq_mesh(B.cross_fork(0)),
        "spine_fork_dorsal": cq_mesh(B.cross_fork(1)),
        "spine_bracket_radial": cq_mesh(B.yaw_bracket(1)),
        "spine_bracket_ulnar": cq_mesh(B.yaw_bracket(-1)),
    }
    for at in B.sheaves():
        out[f"sheave_{at.rope}_{at.name[-1]}"] = cq_mesh(B.place_sheave(B.sheave(at.bearings), at))
    # What holds the brackets: each fork bolt's head on the dorsal foot and its nut on the palmar one, and the
    # heads of the yaw brackets' screws on the spine's dorsal face.
    pad = F.T2 + P.WRIST_FORK_PAD_T
    for k, (x, z) in enumerate(B.cross_bolts()):
        out[f"spine_bolt_head{k}"] = cylinder(P.M3_HEAD_D / 2, (x, pad, z), (x, pad + P.M3_HEAD_H, z))
        out[f"spine_bolt_nut{k}"] = cylinder(P.M3_NUT_AF / math.sqrt(3), (x, -pad - P.M3_NUT_T, z), (x, -pad, z))
    for sx in (1, -1):
        for k, q in enumerate(B.yaw_bracket_screws(sx)):
            out[f"spine_screw_head{'r' if sx > 0 else 'u'}{k}"] = cylinder(P.M3_HEAD_D / 2, (q[0], F.T2, q[2]), (q[0], F.T2 + P.M3_HEAD_H, q[2]))
    z0 = W.BASE_Z0 - P.WRIST_BASE_T
    for name, r in B.ropes().items():
        (a, b), pts = r.runs()[0], r.points()
        d = (b - a) / np.linalg.norm(b - a)
        out[f"lean_{name}"] = tube([a + d * ((z0 - a[2]) / d[2]), b])  # from under the wrist base to its first sheave, or its spool
        if r.turns:
            out[f"rope_{name}"] = tube(pts[1:])
    return out, {name: {"wrist_pitch": "pitch", "wrist_yaw": "yaw"}[r.joint] for name, r in B.ropes().items()}, B.z_end()


def bay_gaps() -> list[Gap]:
    """Every gap of the candidate bay, worst first. The spine is the candidate's own, so the as-built one is left
    out of the field. A servo is not held clear of the spine its tabs lie on. The spine above the bay stands as
    built among the MG90S rows, so of it only the wrist ropes' gaps are taken: each must pass its recut corner."""
    solids, spool_of, z_end = bay_scene()
    out = [g for g in measure(solids, spool_of, z_end, spine=False) if (g.a, g.b) not in MOUNTED and (g.b, g.a) not in MOUNTED]
    above = CollisionManager()
    above.add_object("spine above the bay", cq_mesh(bay_spine()[0]))
    for name, mesh in solids.items():
        if _is_rope(name):
            gap = above.min_distance_single(mesh)
            out.append(Gap(gap - P.ROUTE_CLEARANCE, gap, P.ROUTE_CLEARANCE, name, "spine above the bay"))
    return sorted(out, key=lambda g: g.margin)


def bay_sheave_rules() -> dict[str, bool]:
    """The rules M22 set for a rope on a sheave, held on the candidate's real wraps and runs."""
    from cad import wrist_bay as B

    ropes, sheaves = B.ropes(), B.sheaves()
    fleet = max(max(r.fleet_start_deg, r.fleet_end_deg) for r in ropes.values())
    per_rope = {name: len(r.turns) for name, r in ropes.items()}
    return {
        "root at least 16 ropes": P.WRIST_SHEAVE_ROOT_D >= P.ROPE_7X7_SHEAVE_RATIO_FLOOR * P.WRIST_TENDON_WIRE_DIAMETER - 1e-9,
        "bearings inside their static rating": all(s.bearings * P.MF63ZZ_STATIC_N >= B.sheave_load(B.JOINT_OF[s.rope], s.turn.wrap) for s in sheaves),
        "fleet angle": fleet <= P.FLEET_ANGLE_MAX_DEG["grooved"],
        "safety factor with friction": all(min(with_sheaves(B.JOINT_OF[name], n)) >= 1.0 for name, n in per_rope.items() if n),
        "liner holes leave the base its wall": all(B.pitch_hole_wall(n) >= P.NOZZLE for n in ("P+", "P-")),
    }


def shell_pieces() -> dict[str, tuple[float, float]]:
    """(z of its hub end, z of its wrist end) of each length a shell is printed in, laps included."""
    from cad import wrist_bay as B

    out = {}
    for side, word, split in zip((1, -1), ("dorsal", "palmar"), P.FOREARM_SHELL_SPLIT_Z):
        out[f"{word}, wrist end"] = (split - P.FOREARM_SHELL_LAP / 2, F.Z_TOP)
        out[f"{word}, hub end"] = (B.z_end(), split + P.FOREARM_SHELL_LAP / 2)
    return out


def shell_joint_rules() -> dict[str, bool]:
    """Option (C)'s own rules: each printed length fits the bed the way a shell is printed, each joint lies in the
    wall between two spool windows, each length is clamped by two rows of ears, no ear sits on a joint, and the
    spine fits the bed standing on its edge, turned on the bed's diagonal if it has to be. The hub's posts and
    their screws are at the diagonals and the ears at the spine's edges, so neither meets a joint or the other."""
    bed = min(P.PRINT_BED[:2])
    pieces, half_ear = shell_pieces(), P.SHELL_EAR_LEN / 2
    in_bridge = True
    for side, split in zip((1, -1), P.FOREARM_SHELL_SPLIT_Z):
        rows = sorted((w for w in F.shell_windows(side)[: P.SERVO_TIERS]), key=lambda w: -w[1])  # the MG90S rows' windows, from the wrist
        lap = (split - P.FOREARM_SHELL_LAP / 2, split + P.FOREARM_SHELL_LAP / 2)
        in_bridge &= any(below[2] + P.NOZZLE <= lap[0] and lap[1] <= above[1] - P.NOZZLE for above, below in zip(rows, rows[1:]))
    lap = P.FOREARM_SHELL_LAP
    whole = {name: (z0 + (lap if "wrist" in name else 0.0), z1 - (0.0 if "wrist" in name else lap)) for name, (z0, z1) in pieces.items()}  # each length less its lap
    ears = {name: [z for z in P.SHEAVE_BAY_EAR_Z if z0 <= z - half_ear and z + half_ear <= z1] for name, (z0, z1) in whole.items()}
    spine = spine_bed()
    return {
        "each length fits the bed": all(z1 - z0 <= bed for z0, z1 in pieces.values()),
        "each joint between two windows": in_bridge,
        "two rows of ears on each length": all(len(v) >= 2 for v in ears.values()),
        "no ear on a joint": all(abs(z - split) >= half_ear + P.FOREARM_SHELL_LAP / 2 for z in P.SHEAVE_BAY_EAR_Z for split in P.FOREARM_SHELL_SPLIT_Z),
        "spine fits the bed": spine[2] <= bed and spine[3] <= P.PRINT_BED[2],
    }


@lru_cache(maxsize=None)
def spine_bed() -> tuple[float, float, float, float]:
    """The candidate's spine on the bed, standing on its long edge: (its length, its thickness over the combs, the
    side of the square it needs when turned 45 degrees, its height)."""
    from cad import wrist_bay as B

    bb = _spine_above().val().BoundingBox()
    length = F.Z_TOP + P.WRIST_BASE_T - B.z_end()
    width = 2 * (F.R_OUT + P.SHELL_EAR_REACH)
    return length, bb.ylen, (length + bb.ylen) / math.sqrt(2), width


def option_b() -> dict[str, bool]:
    """Option (B): the candidate with its shells in one piece."""
    from cad import wrist_bay as B

    gaps = bay_gaps()
    return {"clearances": gaps[0].margin >= -1e-6, **bay_sheave_rules(), "shells fit the bed in one piece": B.shell_length() <= min(P.PRINT_BED[:2])}


def option_c() -> dict[str, bool]:
    """Option (C): the same candidate with each shell printed in two lengths."""
    gaps = bay_gaps()
    return {"clearances": gaps[0].margin >= -1e-6, **bay_sheave_rules(), **shell_joint_rules()}


# --- What no layout changes --------------------------------------------------------
def pair_spans() -> dict[str, tuple[float, float]]:
    """joint -> (how far apart its two ropes leave the wrist base, its spool's pitch diameter). One straight
    run each, on opposite sides of one spool, needs the two to be equal."""
    (px, py), _ = W.pitch_anchor_xy()
    return {"wrist_pitch": (2 * py, P.WRIST_SPOOL_PCD["wrist_pitch"]), "wrist_yaw": (2 * P.WRIST_YAW_EYELET_X, P.WRIST_SPOOL_PCD["wrist_yaw"])}


STARTS = {  # where each rope leaves the wrist on a straight run: its sector's tangent point or its eyelet
    "P+": ("wrist_pitch", (P.WRIST_PITCH_ANCHOR_X, W.SECTOR_R, 0.0)),
    "P-": ("wrist_pitch", (P.WRIST_PITCH_ANCHOR_X, -W.SECTOR_R, 0.0)),
    "Y+": ("wrist_yaw", EYELET["Y+"]),
    "Y-": ("wrist_yaw", EYELET["Y-"]),
}
STRAIGHT_X = tuple(np.arange(-14.0, 14.1, 2.0))  # where a spool's axis may be put across the forearm
STRAIGHT_Z = tuple(LAST_ROW_Z - d for d in np.arange(20.0, 80.1, 10.0))  # and along it: from where the pitch spool is, 60 mm on


@dataclass(frozen=True)
class Straight:
    clear: float  # the rope's gap to everything but the spine, mm (0: it hits something)
    with_spine: float  # the same with the spine as it is
    off_plane: float  # degrees between the rope and its groove's plane
    where: dict


def straight_runs(xs=STRAIGHT_X, zs=STRAIGHT_Z) -> tuple[dict[str, Straight], dict[str, Straight]]:
    """Option (b): one straight run for each rope, from the wrist to a spool lying as built (axis across the
    spine) on either face, with the spool's axis moved over the bay and beyond. No servo, spool or sheave is
    drawn: only the rope is measured, against the forearm's field, so this is the most a layout could give.
    Returns (rope -> its best run anywhere, joint -> the best pair: both ropes on one spool, one in each groove,
    pulling opposite ways, scored by the worse of the two)."""
    planes = F.wrist_spool_axis(1, 0.0)[1]
    z0 = W.BASE_Z0 - P.WRIST_BASE_T
    single: dict[str, Straight] = {}
    pairs: dict[str, Straight] = {}
    for face, cx, cz in itertools.product((1, -1), xs, zs):
        runs: dict[tuple[str, int, int], Straight] = {}
        for rope, (joint, start) in STARTS.items():
            s = np.asarray(start, float)
            for groove, gz in enumerate(F.wrist_spool_groove_z()):
                gy = face * (planes + gz)
                for t, _, sense in tangents((s[0], s[2]), (cx, cz), P.WRIST_SPOOL_PCD[joint] / 2):
                    end = np.array([t[0], gy, t[1]])
                    d = (end - s) / np.linalg.norm(end - s)
                    if d[2] >= 0:
                        continue
                    run = tube([s + d * ((z0 - s[2]) / d[2]), end])
                    wall = R_IN - reach(run) - P.ROUTE_CLEARANCE
                    clear = max(min(field(spine=False).min_distance_single(run), wall + P.ROUTE_CLEARANCE), 0.0)  # 0: it hits something
                    off = math.degrees(math.atan2(abs(gy - s[1]), math.hypot(end[0] - s[0], end[2] - s[2])))
                    one = Straight(clear, max(min(field().min_distance_single(run), clear), 0.0), off, dict(rope=rope, face=face, axis=(float(cx), float(cz)), groove=groove, sense=sense))
                    runs[rope, groove, sense] = one
                    if rope not in single or one.clear > single[rope].clear:
                        single[rope] = one
        for joint in P.WRIST_SERVO_JOINTS:
            a, b = (r for r, (j, _) in STARTS.items() if j == joint)
            for groove, sense in itertools.product((0, 1), (1, -1)):
                if (a, groove, sense) not in runs or (b, 1 - groove, -sense) not in runs:
                    continue
                ra, rb = runs[a, groove, sense], runs[b, 1 - groove, -sense]
                worse = min((ra, rb), key=lambda r: r.clear)
                both = Straight(worse.clear, min(ra.with_spine, rb.with_spine), max(ra.off_plane, rb.off_plane), dict(face=face, axis=(float(cx), float(cz)), **{a: (groove, sense), b: (1 - groove, -sense)}))
                if joint not in pairs or both.clear > pairs[joint].clear:
                    pairs[joint] = both
    return single, pairs


def edge_gap() -> tuple[float, float]:
    """(the room between the end of an MG90S tab and the shell, where a rope beside the spine's face would
    run; the room that rope needs): why a yaw rope cannot run beside the rows parallel to the forearm."""
    tab_end = P.SERVO_COLUMN_X + P.MG90S.tab_span / 2
    y = P.SPINE_THICKNESS / 2 + P.ROUTE_CLEARANCE + ROPE  # the rope's centre, clear of the spine's face
    return math.sqrt(R_IN**2 - y**2) - tab_end, 2 * (P.ROUTE_CLEARANCE + ROPE)


def with_sheaves(joint: str, n: int) -> tuple[float, float]:
    """(stall, continuous) safety factor of a wrist joint with n sheaves in each rope, each taking the larger
    of the two friction figures read."""
    w = L.wrist_load(joint)
    keep = (1.0 - max(P.SHEAVE_FRICTION)) ** n
    return w.sf_stall * keep, w.sf_cont * keep


def bearing_static_factor(joint: str, wrap: float) -> float:
    """Static rating of the bearings a sheave gets over the load on them at servo stall."""
    return bearings_for(joint, wrap) * P.MF63ZZ_STATIC_N / (2 * STALL_N[joint] * math.sin(wrap / 2))


def report() -> str:
    lines = ["Wrist ropes: what a fix has to pass (decisions M22)", ""]
    for joint, (apart, spool) in pair_spans().items():
        lines.append(f"{joint}: its two ropes leave the wrist {apart:.1f} mm apart, and its spool is {spool:.1f} mm across")
    have, need = edge_gap()
    lines.append(f"beside the rows, between an MG90S tab's end and the shell: {have:.2f} mm, a rope needs {need:.2f} mm")
    for face, word in ((-1, "palmar"), (1, "dorsal")):
        free, as_is, point, other = yaw_lean(face)
        lines.append(f"a yaw rope leaning into the {word} edge strip, to ({point[0]:.1f}, {point[1]:.1f}): {free:.2f} mm from {other}; {as_is:.2f} mm with the spine's notch as it is")
    single, pairs = straight_runs()
    lines.append("one straight run each, to a spool lying on either face with its axis anywhere in or past the bay (only the rope is drawn):")
    for rope, r in single.items():
        lines.append(f"    {rope} alone: {r.clear:.2f} mm ({r.with_spine:.2f} with the spine as it is), {r.off_plane:.1f} deg out of its groove's plane, {r.where}")
    for joint, r in pairs.items():
        lines.append(f"    {joint} pair on one spool: {r.clear:.2f} mm ({r.with_spine:.2f} with the spine as it is), {r.off_plane:.1f} deg out of plane, {r.where}")
    lines.append("")
    a = standing_stage_a()
    lines.append(f"standing, stage A (servos and spools): best margin {a[0].margin:+.2f} mm at +{a[0].growth:.2f} mm, {a[0].what}")
    lines.append(f"    with the hub's posts where they are: {max(r.margin for r in a if r.what['post_turn'] == 0.0):+.2f} mm")
    b = standing_stage_b()
    lines.append(f"standing, stage B (+ the yaw ropes and sheaves): best margin {b[0].margin:+.2f} mm at +{b[0].growth:.2f} mm, {b[0].what}")
    for g in b[0].worst:
        lines.append(f"    {g.a} to {g.b}: {g.gap:.2f} mm, needs {g.need:.1f}")
    for deep in sorted({r.what["deeper"] for r in b}):
        lines.append(f"    palmar servo {deep:.1f} mm deeper: best {max(r.margin for r in b if r.what['deeper'] == deep):+.2f} mm")
    lying = lying_stage_b()
    lines.append(f"lying, stage B (leaning yaw ropes, one sheave each): best margin {lying[0].margin:+.2f} mm at +{lying[0].growth:.0f} mm, {lying[0].what}")
    for g in lying[0].worst:
        lines.append(f"    {g.a} to {g.b}: {g.gap:.2f} mm, needs {g.need:.1f}")
    for down in sorted({r.growth for r in lying}):
        lines.append(f"    yaw servo {down:.0f} mm nearer the hub: best {max(r.margin for r in lying if r.growth == down):+.2f} mm")
    lines.append("")
    lines.append(f"option (A), pushrods on the two horns ({P.ROD_END_PART} rod ends, {P.PUSHROD_D:.0f} mm rods): the load model asks {wrist_need()[0]:.3f} N*m of pitch and {wrist_need()[1]:.3f} of yaw; a servo gives {STALL_NM:.3f} N*m at stall")
    for limit, word in ((P.TRANSMISSION_ANGLE_MIN_DEG, "the source's limit"), (P.TRANSMISSION_ANGLE_FLOOR_DEG, "the brief's floor")):
        lines.append(f"    transmission angle at least {limit:.0f} deg ({word}): one servo alone on pitch gives at most {lone_crank_bound(limit):.2f} continuous")
        for by in ("direction", "axis"):
            f = pushrod_best(limit, by)
            lines.append(
                f"        best for {'the worst load direction' if by == 'direction' else 'one axis at a time'}: continuous {f.sf_direction:.2f} any direction, {f.sf_pitch:.2f} pitch alone, {f.sf_yaw:.2f} yaw alone; "
                f"stall {f.sf_stall:.2f}; transmission {f.mu_crank:.1f} deg at a crank, {f.mu_hand:.1f} at the hand; servo travel {f.travel:.1f} deg; rod end tilt {f.tilt_hand:.1f} deg at the hand, {f.tilt_crank:.1f} at a crank; rod {f.rod_n:.0f} N at stall"
            )
        gate, f, gap = pushrod_gate(limit), pushrod_best(limit), pushrod_clearance(PUSHROD_BEST[limit, "direction"])
        lines.append("        gate: " + ", ".join(f"{k}: {'met' if v else 'NOT met'}" for k, v in gate.items()))
        lines.append(f"        its rods in the forearm as built: {gap.gap:.2f} mm from {gap.b} (needs {gap.need:.1f}); Euler load {rod_euler_n(f.length):.0f} N over {f.length:.1f} mm; rod end {P.ROD_END_TENSILE_N[1]:.0f} N long-term, tilt {P.ROD_END_TILT_DEG:.0f} deg")
    from cad import wrist_bay as B

    gaps = bay_gaps()
    lines.append("")
    lines.append(f"options (B) and (C), the yaw servo along the forearm and sheaves on forks (cad/wrist_bay.py): {len(gaps)} gaps, shells {B.shell_length():.1f} mm")
    for g in gaps[:6]:
        lines.append(f"    {g.a} to {g.b}: {g.gap:.2f} mm, needs {g.need:.1f} ({g.margin:+.2f})")
    for at in B.sheaves():
        lines.append(f"    sheave {at.name}: wrap {math.degrees(at.turn.wrap):.1f} deg, {at.bearings} MF63ZZ, {B.sheave_load(B.JOINT_OF[at.rope], at.turn.wrap):.0f} N at stall")
    for name, r in B.ropes().items():
        lines.append(f"    rope {name}: {r.fleet_start_deg:.1f} deg out of plane where it leaves the wrist, {r.fleet_end_deg:.1f} at its spool")
    for word, gate in (("(B)", option_b()), ("(C)", option_c())):
        lines.append(f"    option {word}: " + ", ".join(f"{k}: {'met' if v else 'NOT met'}" for k, v in gate.items()))
    lines.append("    shell lengths: " + ", ".join(f"{k} {z1 - z0:.1f} mm" for k, (z0, z1) in shell_pieces().items()) + f"; spine {spine_bed()[0]:.1f} mm, {spine_bed()[2]:.1f} mm square on the diagonal")
    lines.append("")
    for joint in P.WRIST_SERVO_JOINTS:
        row = ", ".join(f"{n} sheave{'s' if n > 1 else ''}: {with_sheaves(joint, n)[0]:.2f} / {with_sheaves(joint, n)[1]:.2f}" for n in (1, 2))
        lines.append(f"{joint} safety factor, stall / continuous, at {max(P.SHEAVE_FRICTION):.0%} a sheave: {row}")
        lines.append(f"    a quarter turn presses its sheave with {2 * STALL_N[joint] * math.sin(math.pi / 4):.0f} N: {bearings_for(joint, math.pi / 2)} MF63ZZ, static factor {bearing_static_factor(joint, math.pi / 2):.2f}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
