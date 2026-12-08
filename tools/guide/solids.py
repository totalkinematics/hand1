"""Bought hardware as solids, for the guide's pictures: every size comes from
cad/parameters.py, the BOM's part names or the CAD's own envelope functions."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import trimesh

from cad import forearm as F
from cad import parameters as P
from tools.guide import data as D


def _join(*meshes: trimesh.Trimesh) -> trimesh.Trimesh:
    return trimesh.util.concatenate(list(meshes))


def _cyl(d: float, length: float, z0: float = 0.0, sections: int = 40) -> trimesh.Trimesh:
    """Cylinder on Z from z0 to z0 + length."""
    m = trimesh.creation.cylinder(radius=d / 2, height=length, sections=sections)
    m.apply_translation((0, 0, z0 + length / 2))
    return m


def _tube(d_in: float, d_out: float, length: float, z0: float = 0.0) -> trimesh.Trimesh:
    m = trimesh.creation.annulus(r_min=d_in / 2, r_max=d_out / 2, height=length, sections=40)
    m.apply_translation((0, 0, z0 + length / 2))
    return m


def from_cq(wp) -> trimesh.Trimesh:
    verts, tris = wp.val().tessellate(0.05)
    return trimesh.Trimesh([(v.x, v.y, v.z) for v in verts], tris)


@lru_cache(maxsize=None)
def bearing() -> trimesh.Trimesh:
    """MF63ZZ on Z: the body from 0 to its width, the flange at the far end."""
    w, fw = P.PIVOT_BEARING_W, P.BEARING_FLANGE_W
    return _join(_tube(P.PIVOT_BEARING_ID, P.PIVOT_BEARING_OD, w), _tube(P.PIVOT_BEARING_OD, P.BEARING_FLANGE_OD, fw, w - fw))


@lru_cache(maxsize=None)
def dowel(d: float, length: float) -> trimesh.Trimesh:
    """Dowel pin on Z, centred on the origin."""
    return _cyl(d, length, -length / 2, sections=24)


INSERT = {
    "m3": (D.bom_number(r"([\d.]+) mm OD", r"insert M3 "), D.bom_number(r"x ([\d.]+) mm", r"insert M3 "), 3.0),
    "m2": (D.bom_number(r"([\d.]+) mm OD", r"insert M2 "), D.bom_number(r"x ([\d.]+) mm", r"insert M2 "), 2.0),
}


@lru_cache(maxsize=None)
def insert(size: str) -> trimesh.Trimesh:
    """Heat-set insert on Z: the open end at 0, the body going towards -Z."""
    od, length, thread = INSERT[size]
    return _tube(thread, od, length, -length)


@lru_cache(maxsize=None)
def screw(thread: float, length: float) -> trimesh.Trimesh:
    """Socket-head screw on Z: the underside of the head at 0, the shank towards -Z."""
    hd, hh = D.ISO_HEAD[thread]
    return _join(_cyl(thread, length, -length, sections=24), _cyl(hd, hh, 0.0, sections=32))


@lru_cache(maxsize=None)
def nut() -> trimesh.Trimesh:
    """M3 hex nut on Z, from 0 to its thickness."""
    return _cyl(P.M3_NUT_AF / np.cos(np.pi / 6), P.M3_NUT_T, sections=6)


@lru_cache(maxsize=None)
def washer() -> trimesh.Trimesh:
    """One No. 0 Type 316 stainless flat backing washer (McMaster 90107A001; stacked 2-deep per wrist seat), on Z from 0 to WRIST_WASHER_EACH_T."""
    return _tube(P.WRIST_WASHER_ID, P.WRIST_WASHER_OD, P.WRIST_WASHER_EACH_T)


@lru_cache(maxsize=None)
def mg90s(side: int, col: int, z: float) -> trimesh.Trimesh:
    return from_cq(F.mg90s_envelope(side, col, z))


@lru_cache(maxsize=None)
def wrist_servo(flip: int, z: float) -> trimesh.Trimesh:
    return from_cq(F.wrist_servo_envelope(flip, z))


@lru_cache(maxsize=None)
def yaw_servo() -> trimesh.Trimesh:
    """The yaw MG996R lying along the forearm (cad/wrist_bay.py)."""
    from cad import wrist_bay

    return from_cq(wrist_bay.yaw_servo_envelope())


@lru_cache(maxsize=None)
def roll_servo() -> trimesh.Trimesh:
    return from_cq(F.mg996r_envelope())


@lru_cache(maxsize=None)
def psu() -> trimesh.Trimesh:
    return from_cq(F.psu_envelope())


def _box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=(x1 - x0, y1 - y0, z1 - z0))
    m.apply_translation(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    return m


PCB_T = 1.6  # a bare board's thickness, for the shopping list's pictures only


@lru_cache(maxsize=None)
def pca9685() -> trimesh.Trimesh:
    """A PCA9685 board lying flat: it sits on the bench board beside the roll base (decisions E10)."""
    return _box(0.0, P.PCA9685_SIZE[0], 0.0, P.PCA9685_SIZE[1], 0.0, PCB_T)


@lru_cache(maxsize=None)
def pico() -> trimesh.Trimesh:
    return _box(0.0, P.PICO_SIZE[0], 0.0, P.PICO_SIZE[1], 0.0, PCB_T)
