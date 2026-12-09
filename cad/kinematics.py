"""hand1 forward kinematics: joint angles to a 4x4 pose for every link and STL.

One source of truth for where each printed part sits, shared by the app's simulated
hand and the clash test (docs/decisions.md D5). It uses the same placement functions as
the CAD (cad/palm.py, cad/thumb.py, cad/forearm.py), so a CAD change moves the
kinematics with it. The math is numpy only.

Chain (hand frame, docs/decisions.md M1, M11-M14):
  base (fixed) -> forearm (J18 roll about Z) -> ring (J16 pitch about X)
  -> hand (J17 yaw about Y) -> palm, cover, hand mount, thumb base
  hand -> knuckle (MCP abduction about Y at abd_point, plus the resting fan)
       -> proximal (MCP flex about X) -> intermediate (PIP) -> distal (DIP from the coupler link)
       proximal -> coupler link (pivot A on the proximal's ear; cad/coupler.py gives its angle)
  hand -> thumb rotor (J13 about the turret axis, Rz(-J13)) and pinion (1.5 x J13)
       -> metacarpal (CMC angle = YOKE - SPLAY_MIN - J14) -> proximal (J15)
       -> distal (IP from its coupler link, 70/80 J15 to within COUPLER_MAX_ERROR_DEG)
Angles are in degrees. Positive flexion curls towards -Y (palmar).
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal

import numpy as np

from cad import parameters as P
from cad import wrist_bay
from cad.coupler import linkage
from cad.fingers import PHALANX_NAMES
from cad.forearm import servo_spool_clock_deg, servo_spool_parity, shell_pieces_names, slots, spool_axis, wrist_servos, wrist_spool_axis
from cad.palm import abd_point
from cad.thumb import HUB_TOP, PINION_PHASE_DEG, pinion_origin, rotor_origin, yoke_dims


def joint_names() -> tuple[str, ...]:
    """Joint names in live cad.parameters.JOINTS order."""
    return tuple(j.name for j in P.JOINTS)


def home_pose() -> dict[str, float]:
    """Home pose from live cad.parameters.JOINTS."""
    return {j.name: j.home for j in P.JOINTS}


def __getattr__(name: str) -> object:
    """Live PEP 562 views of HOME and JOINT_NAMES over cad.parameters.JOINTS (no frozen snapshots)."""
    if name == "JOINT_NAMES":
        return joint_names()
    if name == "HOME":
        return home_pose()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


MG90S_JOINTS = tuple(j for j in P.JOINTS if j.servo == "MG90S")
THUMB_NAMES = ("metacarpal", "proximal", "distal")


# --- Transforms --------------------------------------------------------------------
def rot(axis: str, deg: float) -> np.ndarray:
    """Right-handed rotation about the X, Y or Z axis (same sense as CadQuery's rotate)."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    m = np.eye(4)
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
    return m


def trans(x: float, y: float, z: float) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def point(m: np.ndarray, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    return (m @ np.array([x, y, z, 1.0]))[:3]


# cad.thumb.place_yoke as a matrix: Rz(-90), then Ry(THUMB_YOKE_DEG), then up to the hub top.
PLACE_YOKE = trans(0.0, 0.0, HUB_TOP) @ rot("y", P.THUMB_YOKE_DEG) @ rot("z", -90.0)


# --- Links and part instances ------------------------------------------------------
LINK_PARENT: dict[str, str | None] = {"base": None, "forearm": "base", "ring": "forearm", "hand": "ring"}
for _f in P.FINGER_NAMES:
    LINK_PARENT[f"{_f}_knuckle"] = "hand"
    LINK_PARENT[f"{_f}_proximal"] = f"{_f}_knuckle"
    LINK_PARENT[f"{_f}_intermediate"] = f"{_f}_proximal"
    LINK_PARENT[f"{_f}_distal"] = f"{_f}_intermediate"
    LINK_PARENT[f"{_f}_coupler"] = f"{_f}_proximal"
LINK_PARENT.update(
    {
        "thumb_pinion": "hand",
        "thumb_rotor": "hand",
        "thumb_metacarpal": "thumb_rotor",
        "thumb_proximal": "thumb_metacarpal",
        "thumb_distal": "thumb_proximal",
        "thumb_coupler": "thumb_metacarpal",
    }
)


@dataclass(frozen=True)
class Instance:
    name: str  # unique instance name
    link: str  # rigid body it belongs to (a key of LINK_PARENT)
    stl: str  # file under stl/
    local: np.ndarray = field(default_factory=lambda: np.eye(4), compare=False, repr=False)


def _instances() -> tuple[Instance, ...]:
    out: list[Instance] = [Instance("roll_base", "base", "forearm/roll_base.stl"), Instance("roll_coil_floor", "base", "forearm/roll_coil_floor.stl")]
    for n in (*shell_pieces_names(), "forearm_spine", "roll_hub"):
        out.append(Instance(n, "forearm", f"forearm/{n}.stl"))
    out.append(Instance("wrist_base", "forearm", "wrist/wrist_base.stl"))
    for j, (_, side, col, z) in zip(MG90S_JOINTS, slots()):  # 15 of 16 slots; the last is spare
        local = trans(*spool_axis(side, col, z)) @ rot("x", -90.0 * side) @ rot("z", servo_spool_clock_deg(side, col))
        out.append(Instance(f"spool_{j.code}", "forearm", f"forearm/servo_spool_{servo_spool_parity(side, col)}.stl", local))
    for name, flip, z in wrist_servos():
        local = trans(*wrist_spool_axis(flip, z)) @ rot("x", -90.0)
        out.append(Instance(f"spool_{P.JOINT_BY_NAME[name].code}", "forearm", f"forearm/{name}_spool.stl", local))
    # The yaw spool stands on the palmar face, and the four sheaves run in their forks and brackets (decisions M22).
    local = trans(*(float(v) for v in wrist_bay.yaw_spool()[0])) @ rot("x", 90.0)
    out.append(Instance(f"spool_{P.JOINT_BY_NAME['wrist_yaw'].code}", "forearm", "forearm/wrist_yaw_spool.stl", local))
    for n in ("wrist_fork_palmar", "wrist_fork_dorsal", "wrist_yaw_bracket_radial", "wrist_yaw_bracket_ulnar"):
        out.append(Instance(n, "forearm", f"forearm/{n}.stl"))
    for at in wrist_bay.sheaves():
        out.append(Instance(f"wrist_sheave_{wrist_bay.SHEAVE_PLACE[at.name]}", "forearm", f"forearm/{wrist_bay.sheave_part(at.bearings)}.stl", wrist_bay.sheave_frame(at)))
    out.append(Instance("wrist_ring", "ring", "wrist/wrist_ring.stl"))
    for n, group in (("palm", "palm"), ("palm_cover", "palm"), ("wrist_hand_mount", "wrist"), ("thumb_base", "thumb")):
        out.append(Instance(n, "hand", f"{group}/{n}.stl"))
    for f in P.FINGER_NAMES:
        out.append(Instance(f"knuckle_{f}", f"{f}_knuckle", f"{f}/knuckle_{f}.stl"))
        out += [Instance(f"{f}_{n}", f"{f}_{n}", f"{f}/{f}_{n}.stl") for n in (*PHALANX_NAMES, "coupler")]
        out.append(Instance(f"{f}_pad", f"{f}_distal", f"{f}/{f}_pad.stl"))
    for n in ("pinion", "rotor", *THUMB_NAMES, "coupler"):
        out.append(Instance(f"thumb_{n}", f"thumb_{n}", f"thumb/thumb_{n}.stl"))
    out.append(Instance("thumb_pad", "thumb_distal", "thumb/thumb_pad.stl"))
    return tuple(out)


INSTANCES = _instances()


# --- Joint values ------------------------------------------------------------------
def _preview(v: object, limit: int = 48) -> str:
    try:
        text = repr(v)
    except ValueError:
        return f"<{type(v).__name__}>"
    return text if len(text) <= limit else text[: limit - 3] + "..."


def real_degrees(name: str, v: object) -> float:
    """Convert a single angle/scalar to a finite float, rejecting bools, non-reals, and overflows."""
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (numbers.Real, Decimal)):
        raise ValueError(f"{name} must be a finite number, got {_preview(v)}")
    try:
        num = float(v)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {_preview(v)}") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be a finite number, got {_preview(v)}")
    return num


def resolve(q: Mapping[str, float] | None = None, *, strict: bool = True) -> dict[str, float]:
    """Full joint dict: home values overridden by q. With strict, a value outside the
    joint's limits raises ValueError instead of being clamped silently."""
    joints = P.JOINTS
    out = {j.name: j.home for j in joints}
    if q is not None:
        if not isinstance(q, Mapping):
            raise ValueError(f"pose must be a mapping, got {type(q).__name__}")
        unknown = set(q) - set(out)
        if unknown:
            raise ValueError(f"unknown joints: {sorted(_preview(k) for k in unknown)}")
        for k, v in q.items():
            out[k] = real_degrees(k, v)
    for j in joints:
        v = out[j.name]
        if not math.isfinite(v):
            raise ValueError(f"{j.name} is not finite: {v}")
        if strict and not (j.lo - 1e-9 <= v <= j.hi + 1e-9):
            raise ValueError(f"{j.name}={v} outside [{j.lo}, {j.hi}]")
    return out


def clamp(q: Mapping[str, float]) -> dict[str, float]:
    """Joint dict with every value clamped to its limits."""
    a = resolve(q, strict=False)
    return {j.name: min(max(a[j.name], j.lo), j.hi) for j in P.JOINTS}


# --- Forward kinematics ------------------------------------------------------------
def link_transforms(q: Mapping[str, float] | None = None, *, strict: bool = True) -> dict[str, np.ndarray]:
    a = resolve(q, strict=strict)
    T: dict[str, np.ndarray] = {"base": np.eye(4)}
    T["forearm"] = rot("z", a["forearm_roll"])
    T["ring"] = T["forearm"] @ rot("x", a["wrist_pitch"])
    T["hand"] = T["ring"] @ rot("y", a["wrist_yaw"])
    for f in P.FINGER_NAMES:
        L = P.FINGER_LENGTHS[f]
        k = (
            T["hand"]
            @ trans(*abd_point(f))
            @ rot("y", P.FINGER_FAN_DEG[f] + a[f"{f}_mcp_abd"])
            @ trans(0.0, 0.0, P.KNUCKLE_ABD_TO_FLEX)
        )
        pip = a[f"{f}_pip_flex"]
        T[f"{f}_knuckle"] = k
        T[f"{f}_proximal"] = k @ rot("x", a[f"{f}_mcp_flex"])
        T[f"{f}_intermediate"] = T[f"{f}_proximal"] @ trans(0.0, 0.0, L[0]) @ rot("x", pip)
        _couple(T, f, f"{f}_proximal", f"{f}_intermediate", pip)
    j13 = a["thumb_cmc_rot"]
    T["thumb_rotor"] = T["hand"] @ trans(*rotor_origin()) @ rot("z", -j13)
    T["thumb_pinion"] = T["hand"] @ trans(*pinion_origin()) @ rot("z", PINION_PHASE_DEG + P.THUMB_GEAR_RATIO * j13)
    cmc = P.THUMB_YOKE_DEG - P.THUMB_SPLAY_MIN_DEG - a["thumb_cmc_abd"]
    T["thumb_metacarpal"] = T["thumb_rotor"] @ PLACE_YOKE @ trans(0.0, 0.0, yoke_dims()[3]) @ rot("x", cmc)
    L = P.THUMB_LENGTHS
    j15 = a["thumb_mcp_flex"]
    T["thumb_proximal"] = T["thumb_metacarpal"] @ trans(0.0, 0.0, L[0]) @ rot("x", j15)
    _couple(T, "thumb", "thumb_metacarpal", "thumb_proximal", j15)
    return T


def _couple(T: dict[str, np.ndarray], chain: str, first: str, middle: str, deg: float) -> None:
    """Pose a chain's distal phalanx and coupler link from its driving joint angle. The closed
    4-bar of cad/coupler.py gives the coupled joint, not the nominal ratio, so the link's far
    eye stays on its dowel in the distal phalanx."""
    k = linkage(chain)
    L = P.FINGER_LENGTHS[chain]
    deg = min(max(deg, 0.0), k.hi)  # the joint limits; an unclamped call must still pose the hand
    T[f"{chain}_distal"] = T[middle] @ trans(0.0, 0.0, L[1]) @ rot("x", k.dip(deg))
    T[f"{chain}_coupler"] = T[first] @ trans(0.0, k.a0[0], L[0] + k.a0[1]) @ rot("x", k.link_angle(deg))


def instance_transforms(q: Mapping[str, float] | None = None, *, strict: bool = True) -> dict[str, np.ndarray]:
    T = link_transforms(q, strict=strict)
    return {i.name: T[i.link] @ i.local for i in INSTANCES}


def skeleton(q: Mapping[str, float] | None = None, *, strict: bool = True) -> dict[str, np.ndarray]:
    """Joint centres per chain, proximal to distal, as (n, 3) arrays in the hand frame.
    Fingers: abduction pivot, MCP, PIP, DIP, tip. Thumb: hub top, CMC, MCP, IP, tip.
    Arm: forearm end, wrist-base face, gimbal centre, palm centre."""
    T = link_transforms(q, strict=strict)
    out: dict[str, np.ndarray] = {}
    for f in P.FINGER_NAMES:
        L = P.FINGER_LENGTHS[f]
        k = T[f"{f}_knuckle"]
        out[f] = np.array(
            [
                point(k, z=-P.KNUCKLE_ABD_TO_FLEX),
                point(k),
                point(T[f"{f}_proximal"], z=L[0]),
                point(T[f"{f}_intermediate"], z=L[1]),
                point(T[f"{f}_distal"], z=L[2]),
            ]
        )
    out["thumb"] = np.array(
        [
            point(T["thumb_rotor"], z=HUB_TOP),
            point(T["thumb_metacarpal"]),
            point(T["thumb_proximal"]),
            point(T["thumb_distal"]),
            point(T["thumb_distal"], z=P.THUMB_LENGTHS[2]),
        ]
    )
    out["arm"] = np.array(
        [
            point(T["forearm"], z=P.FOREARM_END_Z),
            point(T["forearm"], z=P.FOREARM_START_Z),
            point(T["ring"]),
            point(T["hand"], z=P.WRIST_TO_PALM + P.PALM_LENGTH / 2),
        ]
    )
    return out


def fingertips(q: Mapping[str, float] | None = None, *, strict: bool = True) -> dict[str, np.ndarray]:
    return {k: v[-1] for k, v in skeleton(q, strict=strict).items() if k != "arm"}


# --- Pairwise multi-joint self-collision guard (Audit 2026-12-07, OPUS-R1-1/R2-1, NEON-6/R2-4) ---
_FINGER_INDEX = {f: i for i, f in enumerate(P.FINGER_NAMES)}


def _make_zone_pairs() -> tuple[tuple[str, str, str], ...]:
    """(zone_name, link_a, link_b) covering every non-adjacent rigid-link pair across the four
    documented multi-joint self-collision zones."""
    pairs: list[tuple[str, str, str]] = []
    # Zone 1: pinky curl into palm
    for pl in ("pinky_distal", "pinky_intermediate", "pinky_coupler"):
        pairs.append(("pinky_palm", "hand", pl))

    def _flinks(f: str) -> tuple[str, ...]:
        return tuple(f"{f}_{s}" for s in ("knuckle", "proximal", "intermediate", "distal", "coupler"))

    # Zone 2: adjacent fingers (knuckles, phalanges, couplers)
    for f1, f2 in zip(P.FINGER_NAMES, P.FINGER_NAMES[1:]):
        for l1 in _flinks(f1):
            for l2 in _flinks(f2):
                pairs.append(("finger_adjacent", l1, l2))
    # Zone 3: opposed thumb into palm & index knuckle
    for tl in ("thumb_distal", "thumb_proximal", "thumb_coupler"):
        pairs.append(("thumb_palm", "hand", tl))
        pairs.append(("thumb_palm", "index_knuckle", tl))
    # Zone 4: thumb <-> finger opposition collisions
    for tl in ("thumb_metacarpal", "thumb_proximal", "thumb_distal", "thumb_coupler"):
        for f in P.FINGER_NAMES:
            for fl in _flinks(f):
                if fl == "index_knuckle" and tl in ("thumb_distal", "thumb_proximal", "thumb_coupler"):
                    continue
                pairs.append(("thumb_finger", tl, fl))
    return tuple(pairs)


_ZONE_PAIRS = _make_zone_pairs()
_INSTANCE_LINK: dict[str, str] = {i.name: i.link for i in INSTANCES}
_ZONE_LINK_PAIRS: dict[frozenset[str], str] = {frozenset((la, lb)): z for z, la, lb in _ZONE_PAIRS}


def _triple(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Vector triple product (a x b) x c = b*(a.c) - a*(b.c)."""
    return b * float(a @ c) - a * float(b @ c)


def _gjk_intersect(
    va: np.ndarray,
    ra: np.ndarray,
    ta: np.ndarray,
    ca_w: np.ndarray,
    vb: np.ndarray,
    rb: np.ndarray,
    tb: np.ndarray,
    cb_w: np.ndarray,
) -> bool:
    """Exact 3D GJK intersection test between two convex polytopes in local link frames."""

    def support(d: np.ndarray) -> np.ndarray:
        ia = int(np.argmax(va @ (d @ ra)))
        ib = int(np.argmax(vb @ ((-d) @ rb)))
        return (ra @ va[ia] + ta) - (rb @ vb[ib] + tb)

    d = cb_w - ca_w
    if float(d @ d) < 1e-12:
        d = np.array([1.0, 0.0, 0.0])
    s0 = support(d)
    if float(s0 @ d) < 0.0:
        return False
    s = [s0]
    d = -s0
    for _ in range(32):
        if float(d @ d) < 1e-18:
            return True
        a = support(d)
        if float(a @ d) < 0.0:
            return False
        s.append(a)
        n = len(s)
        ao = -a
        if n == 2:
            b = s[0]
            ab = b - a
            if float(ab @ ao) > 0.0:
                d = _triple(ab, ao, ab)
            else:
                s = [a]
                d = ao
        elif n == 3:
            c, b = s[0], s[1]
            ab, ac = b - a, c - a
            abc = np.cross(ab, ac)
            if float(np.cross(abc, ac) @ ao) > 0.0:
                if float(ac @ ao) > 0.0:
                    s = [c, a]
                    d = _triple(ac, ao, ac)
                elif float(ab @ ao) > 0.0:
                    s = [b, a]
                    d = _triple(ab, ao, ab)
                else:
                    s = [a]
                    d = ao
            elif float(np.cross(ab, abc) @ ao) > 0.0:
                if float(ab @ ao) > 0.0:
                    s = [b, a]
                    d = _triple(ab, ao, ab)
                else:
                    s = [a]
                    d = ao
            else:
                if float(abc @ ao) > 0.0:
                    d = abc
                else:
                    s = [b, c, a]
                    d = -abc
        else:
            d0, c, b = s[0], s[1], s[2]
            ab, ac, ad = b - a, c - a, d0 - a
            abc = np.cross(ab, ac)
            acd = np.cross(ac, ad)
            adb = np.cross(ad, ab)
            if float(abc @ ao) > 0.0:
                s = [c, b, a]
                d = abc
            elif float(acd @ ao) > 0.0:
                s = [d0, c, a]
                d = acd
            elif float(adb @ ao) > 0.0:
                s = [b, d0, a]
                d = adb
            else:
                return True
    return True


def self_collision_zones(q: Mapping[str, float] | None = None, *, strict: bool = True) -> tuple[str, ...]:
    """Return any coupled multi-joint self-collision zone(s) entered by pose q (empty tuple means
    guaranteed collision-free across the 161 documented link pairs in _ZONE_PAIRS on the real STL
    meshes; all other link pairs are covered by the seeded full-box FCL sweep in tests/test_clash.py):

    Evaluates exact 3D GJK intersection on precomputed 26-direction outer convex polytopes
    (cad/_collision_hulls.py) wrapped strictly around every hand, finger, and thumb STL mesh
    (zero runtime dependencies beyond numpy, mathematically zero false negatives against FCL on
    _ZONE_PAIRS, 100% acceptance of all built-in app presets, >92% acceptance of FCL-clear poses):

    - 'pinky_palm': pinky full curl into palm (onset 98.38 deg PIP at MCP 90, 88.35 deg MCP at PIP 100).
    - 'finger_adjacent': adjacent finger knuckle convergence or deeply-curled tip crossover.
    - 'thumb_palm': opposed thumb (onset 9.82 deg rot at abd 0, MCP 80; rot >= 9 deg, abd < 18 deg,
      MCP > 56 deg) colliding with palm or knuckle_index.
    - 'thumb_finger': thumb colliding with any finger link across opposition and abduction up to 60 deg.
    """
    from cad import _collision_hulls as _ch

    a = resolve(q, strict=strict)
    T = link_transforms(a, strict=strict)
    hulls = _ch.load_hulls()
    sc = {}
    for link, (_, lctr, lrad) in hulls.items():
        M = T[link]
        R, t = M[:3, :3], M[:3, 3]
        sc[link] = (R @ lctr + t, lrad, R, t)
    wparts: dict[str, list[tuple[np.ndarray, np.ndarray, float]]] = {}

    def _get_parts(link: str) -> list[tuple[np.ndarray, np.ndarray, float]]:
        parts = wparts.get(link)
        if parts is None:
            _, _, R, t = sc[link]
            parts = [(v, R @ c + t, r) for v, c, r in hulls[link][0]]
            wparts[link] = parts
        return parts

    hit_zones: set[str] = set()
    for z, la, lb in _ZONE_PAIRS:
        if z in hit_zones:
            continue
        ca, ra, Ra, ta = sc[la]
        cb, rb, Rb, tb = sc[lb]
        dv = ca - cb
        if float(dv @ dv) > (ra + rb) ** 2:
            continue
        pa, pb = _get_parts(la), _get_parts(lb)
        collided = False
        for va, c1, r1 in pa:
            for vb, c2, r2 in pb:
                dd = c1 - c2
                if float(dd @ dd) > (r1 + r2) ** 2:
                    continue
                if _gjk_intersect(va, Ra, ta, c1, vb, Rb, tb, c2):
                    collided = True
                    break
            if collided:
                break
        if collided:
            hit_zones.add(z)
    return tuple(sorted(hit_zones))


def self_collision_free(q: Mapping[str, float] | None = None, *, strict: bool = True) -> bool:
    """True when pose q is guaranteed collision-free across _ZONE_PAIRS by the outer-polytope GJK guard."""
    return not self_collision_zones(q, strict=strict)


def pair_in_documented_zones(a: str, b: str, q: Mapping[str, float]) -> bool:
    """True when FCL contact pair (a, b) at pose q belongs to one of the four documented multi-joint
    self-collision zones (used by tests/test_clash.py's seeded full-joint-box exhaustiveness check).

    Classifies strictly by exact instance->link membership in _ZONE_PAIRS rather than part-name
    substrings so out-of-zone parts ('forearm_shell_palmar_*', 'wrist_ring', 'thumb_rotor',
    'thumb_pinion', etc.) are never misclassified as documented zones (OPUS-R14-1)."""
    la = _INSTANCE_LINK.get(a)
    lb = _INSTANCE_LINK.get(b)
    if la is None or lb is None:
        return False
    zone = _ZONE_LINK_PAIRS.get(frozenset((la, lb)))
    if zone is None:
        return False
    q_full = resolve(q, strict=False)
    if zone == "pinky_palm":
        if "palm" not in (a, b):
            return False
        return q_full["pinky_mcp_flex"] > 88.0 and q_full["pinky_pip_flex"] > 98.0
    if zone == "finger_adjacent":
        fa = la.split("_", 1)[0]
        fb = lb.split("_", 1)[0]
        lo, hi = sorted((fa, fb), key=lambda f: _FINGER_INDEX[f])
        if _FINGER_INDEX[hi] - _FINGER_INDEX[lo] != 1:
            return False
        lim = 20.0 if (lo, hi) == ("ring", "pinky") else 15.0
        conv = (q_full[f"{hi}_mcp_abd"] - q_full[f"{lo}_mcp_abd"]) > lim
        both_curled = (
            (q_full[f"{lo}_mcp_flex"] + q_full[f"{lo}_pip_flex"] > 90.0)
            and (q_full[f"{hi}_mcp_flex"] + q_full[f"{hi}_pip_flex"] > 90.0)
        )
        div_curl = both_curled and (q_full[f"{lo}_mcp_abd"] - q_full[f"{hi}_mcp_abd"] > 0.0)
        fan_curl = both_curled and q_full[f"{lo}_mcp_flex"] >= 80.0 and q_full[f"{hi}_mcp_flex"] >= 80.0 and (lo, hi) != ("ring", "pinky")
        return conv or div_curl or fan_curl
    if zone == "thumb_palm":
        if not ({"palm", "knuckle_index"} & {a, b}):
            return False
        return q_full["thumb_cmc_rot"] >= 9.0 and q_full["thumb_cmc_abd"] < 18.0 and q_full["thumb_mcp_flex"] > 56.0
    if zone == "thumb_finger":
        other = lb if la.startswith("thumb_") else la
        return other.split("_", 1)[0] in ("index", "middle")
    return False
