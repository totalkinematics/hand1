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
from cad.forearm import shell_pieces_names, slots, spool_axis, wrist_servos, wrist_spool_axis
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
        local = trans(*spool_axis(side, col, z)) @ rot("x", -90.0 * side)
        out.append(Instance(f"spool_{j.code}", "forearm", "forearm/servo_spool.stl", local))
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
