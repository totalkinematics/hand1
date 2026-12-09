"""Stick-figure view of the simulated hand1 for the app.

`frame()` is pure: it projects the forward-kinematics skeleton (cad/kinematics.py) to 2D
canvas line segments, so it can be tested without a display. `draw()` paints those
segments on a Tk canvas.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from cad import kinematics as K
from cad import parameters as P


def _rz(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rx(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


# Rotation applied to hand-frame points. Screen x is the rotated x, screen up the rotated z.
VIEWS = {
    "iso": _rx(-20.0) @ _rz(-35.0),
    "front": np.eye(3),  # looking at the palm
    "side": _rz(90.0),  # looking from the thumb side
}
COLORS = {
    "index": "#e4572e",
    "middle": "#f3a712",
    "ring": "#29335c",
    "pinky": "#669bbc",
    "thumb": "#4c9a2a",
    "palm": "#9a9a9a",
    "arm": "#6b6b6b",
}


def _extent() -> tuple[float, float, float, float]:
    """Drawing extent in mm: x0, x1, z0, z1. Covers the forearm end up to the fingertips."""
    return (-200.0, 200.0, P.FOREARM_END_Z - 20.0, 250.0)


def segments3d(q: Mapping[str, float] | None = None) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """3D line segments (start, end, chain) of the skeleton at pose q."""
    sk = K.skeleton(q, strict=False)
    segs: list[tuple[np.ndarray, np.ndarray, str]] = []
    for chain in (*P.FINGER_NAMES, "thumb", "arm"):
        pts = sk[chain]
        segs += [(pts[i], pts[i + 1], chain) for i in range(len(pts) - 1)]
    gimbal = sk["arm"][2]
    for f in P.FINGER_NAMES:
        segs.append((gimbal, sk[f][0], "palm"))
    segs.append((gimbal, sk["thumb"][0], "palm"))
    knuckles = [sk[f][1] for f in P.FINGER_NAMES]
    segs += [(a, b, "palm") for a, b in zip(knuckles, knuckles[1:])]
    return segs


def frame(
    q: Mapping[str, float] | None = None, view: str = "iso", width: int = 420, height: int = 640
) -> list[tuple[float, float, float, float, str]]:
    """Canvas segments (x1, y1, x2, y2, chain) for pose q, with y pointing down."""
    R = VIEWS[view]
    x0, x1, z0, z1 = _extent()
    s = 0.95 * min(width / (x1 - x0), height / (z1 - z0))
    cx, cy, mx, mz = width / 2, height / 2, (x0 + x1) / 2, (z0 + z1) / 2
    out = []
    for a, b, chain in segments3d(q):
        pa, pb = R @ a, R @ b
        out.append((cx + s * (pa[0] - mx), cy - s * (pa[2] - mz), cx + s * (pb[0] - mx), cy - s * (pb[2] - mz), chain))
    return out


def draw(canvas, q: Mapping[str, float] | None = None, view: str = "iso") -> None:
    width, height = canvas.winfo_width(), canvas.winfo_height()
    if width < 50 or height < 50:  # not mapped yet: use the requested size
        width, height = int(canvas["width"]), int(canvas["height"])
    canvas.delete("hand")
    for x1, y1, x2, y2, chain in frame(q, view, width, height):
        w = 2 if chain in ("palm", "arm") else 5
        canvas.create_line(x1, y1, x2, y2, fill=COLORS[chain], width=w, capstyle="round", tags="hand")
