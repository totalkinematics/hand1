"""hand1 wrist ropes: the gate the wrist bay passed, held on the forearm as it is built (decisions M22).

Usage: uv run python tools/wrist_gate.py

The four wrist ropes (J16 pitch, J17 yaw) run from the wrist base to two MG996R at the far end of the forearm,
past eight rows of finger servos. This tool measures every gap of the wrist bay against its rule:

- a rope to anything it does not run in: ROUTE_CLEARANCE;
- a part to a part: CLEARANCE;
- anything to the shells: the same two figures, measured to the shells' inner radius.

The bay is cad/wrist_bay.py's, with cad/forearm.py's spine: the pitch servo across the forearm, the yaw servo
along it, four sheaves on forks, and each shell in two lengths. The scene has both servos and spools, the spine
with every cut, the four brackets, the four sheaves, every bolt head and nut and all four ropes. The rules M22
set for a rope on a sheave (bearing load, fleet angle, friction) and for a shell in two lengths (bed, joint,
ears) are held here too. That was option (C); option (B) is the same bay with each shell in one piece.

Option (A), a drive with no ropes, is recorded here as well: a crank on each horn where L2 had the two servos
and a pushrod to the hand, solved as a linkage and held to its own rules (transmission angle, servo travel,
safety factor, rod ends). It failed.

The two sheave layouts M22 tried first (servos lying as L2 had them, and standing) and its sweep of straight
runs were measured on the forearm as it stood before this bay, by this file at commit c4d3e72.

Every dimension comes from cad/parameters.py. tests/test_wrist_gate.py holds decisions M22 to what this prints.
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
SHEAVE_RIM_R = P.WRIST_SHEAVE_ROOT_D / 2 + ROPE + P.WRIST_SHEAVE_FLANGE
LAST_ROW_Z = min(z for *_, z in F.slots())  # the MG90S row nearest the hub: on the palmar face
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


# --- The forearm as it is built ----------------------------------------------------
@lru_cache(maxsize=None)
def forearm_scene() -> dict[str, trimesh.Trimesh]:
    """Everything that turns with J18 at home, in the forearm's frame: the printed parts, every MG90S and the
    pitch servo as their envelopes, and the 30 liners with their ropes' bare runs."""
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
    out["mg90s_tab_screw_heads"] = cq_mesh(F.mg90s_tab_screw_heads())
    for name, flip, z in F.wrist_servos():
        out[f"mg996r_{name}"] = cq_mesh(F.wrist_servo_envelope(flip, z))
    for r in routes.routes():
        out[f"liner {r.name}"] = tube(r.liner[r.forearm_from :], routes.LINER_R)
        out[f"rope {r.name}"] = tube(r.bares[-1], routes.ROPE_R)
    return out


WRIST_SPOOLS = tuple(f"spool_{P.JOINT_BY_NAME[n].code}" for n in P.WRIST_SERVO_JOINTS)
REDRAWN = ("mg996r_", "wrist_base", "roll_hub", "forearm_shell", "wrist_fork", "wrist_yaw_bracket", "wrist_sheave", *WRIST_SPOOLS)  # what the bay's own scene brings, or is measured another way


@lru_cache(maxsize=None)
def field(spine: bool = True) -> CollisionManager:
    """The forearm less the wrist bay: the wrist servos and their spools, the sheaves and their brackets, the
    hub, and the spine below the last row of MG90S. The shells are left out and measured as a radius; the wrist
    base is left out because each rope has its own hole in it. Without `spine`, the spine is left out too."""
    mgr = CollisionManager()
    for name, mesh in forearm_scene().items():
        if name.startswith(REDRAWN) or (name == "forearm_spine" and not spine):
            continue
        if name == "forearm_spine":
            _, _, pz = F.wrist_servos()[0]
            cutoff = max(LAST_ROW_Z - P.SPOOL_FLANGE_D / 2 - P.WRIST_GATE_STANDOFF, pz + S.width / 2 + P.WRIST_GATE_STANDOFF)
            keep = (mesh.vertices[mesh.faces][:, :, 2] > cutoff).all(axis=1)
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


def _rope_id(name: str) -> str:
    return name.split("_")[1]


# Explicit mating-pair allowlist (audit 2026-12-07, HAND1-CAD-BOM-GUIDE-1 / CROSS-01):
# Only genuinely mating solids may touch. Never group all spine_* or servo_* solids under
# one owner, which would hide bolt-head, nut, bracket, and fork collisions.
MATING_PAIRS = frozenset({
    ("spine_plate", "spine_fork_palmar"),
    ("spine_plate", "spine_fork_dorsal"),
    ("spine_plate", "spine_bracket_radial"),
    ("spine_plate", "spine_bracket_ulnar"),
    ("pitch_body", "pitch_spool"),
    ("yaw_body", "yaw_spool"),
})


def _mating(a: str, b: str, spool_of: dict[str, str]) -> bool:
    """True only when (a, b) is an intended mating contact (same rope, rope on its own
    sheave/spool, bracket foot on spine, or fastener head/nut on the part it clamps)."""
    if (a, b) in MATING_PAIRS or (b, a) in MATING_PAIRS:
        return True
    if _is_rope(a) and _is_rope(b):
        return _rope_id(a) == _rope_id(b)
    if {_is_rope(a), _is_rope(b)} == {True, False}:
        rope, part = (a, b) if _is_rope(a) else (b, a)
        rid = _rope_id(rope)
        return part.startswith(f"sheave_{rid}_") or part == f"{spool_of[rid]}_spool"
    for x, y in ((a, b), (b, a)):
        if x.startswith("spine_bolt_head") and y == "spine_fork_dorsal":
            return True
        if x.startswith("spine_bolt_nut") and y == "spine_fork_palmar":
            return True
        if x.startswith("spine_screw_head") and y == "spine_plate":
            return True
        if x.startswith("pitch_head") and y == "pitch_body":
            return True
        if x.startswith("yaw_head") and y == "yaw_body":
            return True
    return False


def measure(moving: dict[str, trimesh.Trimesh], spool_of: dict[str, str], z_end: float, turn: float = 0.0, spine: bool = True) -> list[Gap]:
    """Every gap of a candidate bay, worst first. moving: its solids. spool_of: rope -> the servo whose spool
    it winds on. Only explicitly mating pairs are skipped (rope on its own sheave/spool, bracket on spine,
    fastener on the face it clamps); every other pair including fastener-to-fastener is checked.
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
        if _mating(a, b, spool_of):
            continue
        need = P.CLEARANCE if not (_is_rope(a) or _is_rope(b)) else P.ROUTE_CLEARANCE
        gap = mgr[a].min_distance_other(mgr[b])
        out.append(Gap(gap - need, gap, need, a, b))
    return sorted(out, key=lambda g: g.margin)


# --- Option (A): pushrods on the two horns ------------------------------------------
# Each MG996R, where L2 had it, turns a crank on its stock horn. A rod with a rod end at each end joins the
# crank's ball to a ball on the hand, so the two rods carry pitch and yaw between them (a 2-RSS linkage). A
# candidate is ten numbers: each crank's radius, each hand ball's place (across the axis from its servo's shaft,
# dorsal, distal) and each crank's angle at home. Nothing is drawn for it: the figures below decide first.
ROD_R = P.PUSHROD_D / 2
# Where L2 had the two wrist MG996R, both across the forearm: (the side of the axis its shaft is on, its body's z).
L2_SERVOS = tuple((flip, F.wrist_servos()[0][2] - k * P.WRIST_SERVO_PITCH) for k, flip in enumerate((1, -1)))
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
    for i, (flip, z) in enumerate(L2_SERVOS):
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
# The bay is cad/wrist_bay.py's: real solids, not stand-ins. The pitch servo stays as built; the yaw servo
# lies along the forearm below it; the palmar pitch rope crosses the spine on two sheaves and each yaw rope turns
# on one. Every sheave stands in a fork that is bolted to the spine, and the spine is drawn with every cut.
BAY_TOP = LAST_ROW_Z - P.MG90S.width / 2 - P.CLEARANCE - 1.0  # below the last row's cutouts: the spine is redrawn from here down
MOUNTED = frozenset({("pitch_body", "spine_plate"), ("yaw_body", "spine_plate"), ("spine_plate", "hub")})  # a servo's tabs lie on the spine, and the spine stands on the hub


@lru_cache(maxsize=None)
def bay_spine() -> tuple[object, object]:
    """The spine in two pieces: (from the wrist down to the bay, the bay)."""
    from cad.palm import _box

    spine, far = F.forearm_spine(), F.F_REACH
    return spine.intersect(_box(-far, far, -far, far, BAY_TOP, F.Z_TOP + 10.0)), spine.intersect(_box(-far, far, -far, far, F.Z_END - 1.0, BAY_TOP))


def bay_scene() -> tuple[dict[str, trimesh.Trimesh], dict[str, str], float]:
    """Every solid of the wrist bay, named for measure(): (solids, rope -> the servo whose spool it winds on,
    where the shells end). 'spine_plate' is the spine in the bay; the spine above it is bay_gaps()'s."""
    from cad import wrist_bay as B

    flip, pz = B.pitch_servo()
    out = {
        "pitch_body": cq_mesh(F.wrist_servo_envelope(flip, pz)),
        "pitch_spool": forearm_scene()[WRIST_SPOOLS[0]],
        "yaw_body": cq_mesh(B.yaw_servo_envelope()),
        "yaw_spool": forearm_scene()[WRIST_SPOOLS[1]],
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
    # And what holds the two servos: four M3 heads on each one's tabs and four nuts on the spine's palmar face.
    sv = P.MG996R
    xc = -flip * P.WRIST_SERVO_X
    holes = {"pitch": [(xc + d * sv.hole_spacing / 2, pz + e * P.MG996R_HOLE_PITCH_W / 2) for d in (1, -1) for e in (1, -1)], "yaw": B.yaw_servo().holes}
    for servo, points in holes.items():
        for k, (x, z) in enumerate(points):
            out[f"{servo}_head{k}"] = cylinder(P.M3_HEAD_D / 2, (x, F.T2 + sv.tab_thickness, z), (x, F.T2 + sv.tab_thickness + P.M3_HEAD_H, z))
            out[f"{servo}_nut{k}"] = cylinder(P.M3_NUT_AF / math.sqrt(3), (x, -F.T2 - P.M3_NUT_T, z), (x, -F.T2, z))
    z0 = W.BASE_Z0 - P.WRIST_BASE_T
    for name, r in B.ropes().items():
        (a, b), pts = r.runs()[0], r.points()
        d = (b - a) / np.linalg.norm(b - a)
        out[f"lean_{name}"] = tube([a + d * ((z0 - a[2]) / d[2]), b])  # from under the wrist base to its first sheave, or its spool
        if r.turns:
            out[f"rope_{name}"] = tube(pts[1:])
    return out, {name: {"wrist_pitch": "pitch", "wrist_yaw": "yaw"}[r.joint] for name, r in B.ropes().items()}, B.z_end()


def bay_gaps() -> list[Gap]:
    """Every gap of the wrist bay, worst first. The spine is in the scene in two pieces, so it is left out of the
    field. A servo is not held clear of the spine its tabs lie on. Every sheave is also checked at both ends of
    its actual axial play inside its cheeks against the forearm shell wall and all non-own solids. The spine above
    the bay stands among the MG90S rows, so of it only the wrist ropes' gaps are taken: each yaw rope must pass
    its recut corner."""
    from cad import wrist_bay as B

    solids, spool_of, z_end = bay_scene()

    def mounted(a: str, b: str) -> bool:
        """What is bolted or stood together: a servo on the spine, the spine on the hub, a servo's nut on the spine's face."""
        return (a, b) in MOUNTED or (b, a) in MOUNTED or ("spine_plate" in (a, b) and (a + b).replace("spine_plate", "").startswith(("pitch_nut", "yaw_nut")))

    out = [g for g in measure(solids, spool_of, z_end, spine=False) if not mounted(g.a, g.b)]
    # Check every sheave at both ends of its physical axial play (audit 2026-12-07, HAND1-CAD-BOM-GUIDE-2).
    own_carrier = {"P-1": "spine_fork_palmar", "P-2": "spine_fork_dorsal", "Y+": "spine_bracket_radial", "Y-": "spine_bracket_ulnar"}
    mgrs = {}
    for k, m in solids.items():
        cm = CollisionManager()
        cm.add_object(k, m)
        mgrs[k] = cm
    for at in B.sheaves():
        sname = f"sheave_{at.rope}_{at.name[-1]}"
        play_out, play_in = at.axial_play
        for tag, shift in (("out", -play_out), ("in", play_in)):
            shifted = solids[sname].copy()
            shifted.apply_translation(at.turn.axis * shift)
            label = f"{sname}({tag})"
            wall_gap = R_IN - reach(shifted)
            out.append(Gap(wall_gap - P.CLEARANCE, wall_gap, P.CLEARANCE, label, "shell wall"))
            scm = CollisionManager()
            scm.add_object(label, shifted)
            for other, ocm in mgrs.items():
                if other in (sname, own_carrier[at.name]) or (_is_rope(other) and _rope_id(other) == at.rope):
                    continue
                need = P.ROUTE_CLEARANCE if _is_rope(other) else P.CLEARANCE
                gap = scm.min_distance_other(ocm)
                out.append(Gap(gap - need, gap, need, label, other))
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
    out = {}
    for word, split in zip(("dorsal", "palmar"), P.FOREARM_SHELL_SPLIT_Z):
        out[f"{word}, wrist end"] = (split - P.FOREARM_SHELL_LAP / 2, F.Z_TOP)
        out[f"{word}, hub end"] = (F.Z_END, split + P.FOREARM_SHELL_LAP / 2)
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
    ears = {name: [z for z in P.SHELL_EAR_Z if z0 <= z - half_ear and z + half_ear <= z1] for name, (z0, z1) in whole.items()}
    spine = spine_bed()
    return {
        "each length fits the bed": all(z1 - z0 <= bed for z0, z1 in pieces.values()),
        "each joint between two windows": in_bridge,
        "two rows of ears on each length": all(len(v) >= 2 for v in ears.values()),
        "no ear on a joint": all(abs(z - split) >= half_ear + P.FOREARM_SHELL_LAP / 2 for z in P.SHELL_EAR_Z for split in P.FOREARM_SHELL_SPLIT_Z),
        "spine fits the bed": spine[2] <= bed and spine[3] <= P.PRINT_BED[2],
    }


@lru_cache(maxsize=None)
def spine_bed() -> tuple[float, float, float, float]:
    """The spine on the bed, standing on its long edge: (its length, its thickness over the combs, the side of
    the square it needs when turned 45 degrees, its height)."""
    bb = F.forearm_spine().val().BoundingBox()
    return bb.zlen, bb.ylen, (bb.zlen + bb.ylen) / math.sqrt(2), bb.xlen


def option_b() -> dict[str, bool]:
    """Option (B): the bay with its shells in one piece."""
    from cad import wrist_bay as B

    gaps = bay_gaps()
    return {"clearances": gaps[0].margin >= -1e-6, **bay_sheave_rules(), "shells fit the bed in one piece": B.shell_length() <= min(P.PRINT_BED[:2])}


def option_c() -> dict[str, bool]:
    """Option (C): the same bay with each shell printed in two lengths, as built."""
    gaps = bay_gaps()
    return {"clearances": gaps[0].margin >= -1e-6, **bay_sheave_rules(), **shell_joint_rules()}


# --- Sheave friction ----------------------------------------------------------------
def with_sheaves(joint: str, n: int) -> tuple[float, float]:
    """(stall, continuous) safety factor of a wrist joint with n sheaves in a rope, each taking the larger of the
    two friction figures read."""
    w = L.wrist_load(joint, sheaves=n)
    return float(w.sf_stall), float(w.sf_cont)


def report() -> str:
    from cad import wrist_bay as B

    gaps = bay_gaps()
    lines = ["Wrist bay: every gap against its rule (decisions M22)", ""]
    lines.append(f"{len(gaps)} gaps; shells {B.shell_length():.1f} mm long; the smallest margins over their rules:")
    for g in gaps[:8]:
        lines.append(f"    {g.a} to {g.b}: {g.gap:.2f} mm, needs {g.need:.1f} ({g.margin:+.2f})")
    for at in B.sheaves():
        lines.append(f"sheave {at.name}: wrap {math.degrees(at.turn.wrap):.1f} deg, {at.bearings} MF63ZZ, {B.sheave_load(B.JOINT_OF[at.rope], at.turn.wrap):.0f} N at stall")
    for name, r in B.ropes().items():
        lines.append(f"rope {name}: {r.fleet_start_deg:.1f} deg out of plane where it leaves the wrist, {r.fleet_end_deg:.1f} at its spool")
    for joint in P.WRIST_SERVO_JOINTS:
        n = max(len(r.turns) for r in B.ropes().values() if r.joint == joint)
        lines.append(f"{joint} safety factor, stall / continuous, with {n} sheave{'s' if n > 1 else ''} at {max(P.SHEAVE_FRICTION):.0%} each: {with_sheaves(joint, n)[0]:.2f} / {with_sheaves(joint, n)[1]:.2f}")
    for word, gate in (("(B), shells in one piece", option_b()), ("(C), each shell in two lengths", option_c())):
        lines.append(f"option {word}: " + ", ".join(f"{k}: {'met' if v else 'NOT met'}" for k, v in gate.items()))
    lines.append("shell lengths: " + ", ".join(f"{k} {z1 - z0:.1f} mm" for k, (z0, z1) in shell_pieces().items()) + f"; spine {spine_bed()[0]:.1f} mm, {spine_bed()[2]:.1f} mm square on the bed's diagonal")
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
        lines.append("        gate: " + ", ".join(f"{k}: {'met' if v else 'NOT met'}" for k, v in pushrod_gate(limit).items()))
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
