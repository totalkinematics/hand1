"""Line-art renderer for the build guide: posed meshes in, one SVG out.

Orthographic projection. A numpy z-buffer finds what is visible. The picture is then two
layers in one SVG: a flat-shaded fill (a small indexed PNG, one tone per face direction)
and vector outlines on top. An outline is drawn only where a mesh edge is a silhouette
(one neighbour faces the camera, the other does not) or a crease sharper than
CREASE_DEG, and only along the stretch of it the z-buffer says is visible. Nothing is
drawn by hand: every line is a mesh edge of an STL or of a hardware solid built from
cad/parameters.py.
"""

from __future__ import annotations

import base64
import math
import struct
import weakref
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
CREASE_DEG = 28.0  # STL facets on a curved face differ by under 12 degrees, so they stay smooth
DEPTH_EPS = 0.05  # mm an edge may sit behind the z-buffer and still count as visible
TONES = 4
LIGHT = np.array([-0.45, 0.55, 0.70])  # camera space: from the upper left, towards the viewer
LIGHT = LIGHT / np.linalg.norm(LIGHT)
# Fill tones, lightest to darkest, per class of part.
PALETTE = {
    "old": ("#F4F4F2", "#E2E2DE", "#CBCBC6", "#B1B1AB"),  # the assembly so far
    "new": ("#FFC39A", "#F99A55", "#EE7421", "#C8560F"),  # the parts this step adds
    "metal": ("#EDEFF1", "#D3D7DB", "#B4BAC0", "#959CA4"),  # bought hardware already fitted
    "ghost": ("#FBFBFA", "#F4F4F2", "#ECECE9", "#E3E3DF"),  # context only
}
CLASSES = tuple(PALETTE)
INK = "#141414"


@lru_cache(maxsize=None)
def stl(rel: str) -> trimesh.Trimesh:
    return trimesh.load(ROOT / "stl" / rel, force="mesh")


@dataclass(frozen=True, eq=False)
class Item:
    mesh: trimesh.Trimesh
    T: np.ndarray  # 4x4 pose in the scene
    cls: str = "old"


def view_matrix(az: float, el: float, roll: float = 0.0, up: str = "z") -> np.ndarray:
    """Rows are the camera's right, up and towards-the-viewer axes. `az` turns the viewer
    about the up axis from +X towards the next axis, `el` lifts it above the horizon."""
    a, e = math.radians(az), math.radians(el)
    if up == "z":
        back = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        world_up = np.array([0.0, 0.0, 1.0])
    else:  # y up
        back = np.array([math.cos(e) * math.sin(a), math.sin(e), math.cos(e) * math.cos(a)])
        world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(world_up, back)
    right /= np.linalg.norm(right)
    upv = np.cross(back, right)
    r = math.radians(roll)
    right, upv = math.cos(r) * right + math.sin(r) * upv, -math.sin(r) * right + math.cos(r) * upv
    return np.array([right, upv, back])


# --- z-buffer ----------------------------------------------------------------------
def _raster(xy: np.ndarray, z: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Depth and triangle-index buffers for front-facing triangles. xy is (n, 3, 2) in
    pixels, z is (n, 3) with larger values nearer the viewer."""
    zbuf = np.full(h * w, -np.inf, dtype=np.float64)
    ibuf = np.full(h * w, -1, dtype=np.int64)
    x0 = np.floor(xy[:, :, 0].min(axis=1)).astype(np.int64)
    y0 = np.floor(xy[:, :, 1].min(axis=1)).astype(np.int64)
    bw = np.ceil(xy[:, :, 0].max(axis=1)).astype(np.int64) - x0 + 1
    bh = np.ceil(xy[:, :, 1].max(axis=1)).astype(np.int64) - y0 + 1
    kw = np.maximum(1, np.ceil(np.log2(bw)).astype(np.int64))
    kh = np.maximum(1, np.ceil(np.log2(bh)).astype(np.int64))
    a, b, c = xy[:, 0], xy[:, 1], xy[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    for key in sorted(set(zip(kw.tolist(), kh.tolist()))):
        sel = np.flatnonzero((kw == key[0]) & (kh == key[1]))
        gw, gh = 1 << key[0], 1 << key[1]
        step = max(1, 3_000_000 // (gw * gh))
        ox, oy = np.meshgrid(np.arange(gw), np.arange(gh))
        ox, oy = ox.ravel(), oy.ravel()
        for s in range(0, len(sel), step):
            t = sel[s : s + step]
            px = x0[t, None] + ox[None, :]
            py = y0[t, None] + oy[None, :]
            cx, cy = px + 0.5, py + 0.5
            ax_, ay_ = a[t, 0, None], a[t, 1, None]
            bx_, by_ = b[t, 0, None], b[t, 1, None]
            cx_, cy_ = c[t, 0, None], c[t, 1, None]
            w0 = (bx_ - cx) * (cy_ - cy) - (by_ - cy) * (cx_ - cx)
            w1 = (cx_ - cx) * (ay_ - cy) - (cy_ - cy) * (ax_ - cx)
            w2 = area[t, None] - w0 - w1
            ok = (w0 >= 0) & (w1 >= 0) & (w2 >= 0) & (px >= 0) & (px < w) & (py >= 0) & (py < h)
            if not ok.any():
                continue
            zz = (w0 * z[t, 0, None] + w1 * z[t, 1, None] + w2 * z[t, 2, None]) / area[t, None]
            pix = (py * w + px)[ok]
            zz = zz[ok]
            tri = np.broadcast_to(t[:, None], ok.shape)[ok]
            keep = zz > zbuf[pix]
            pix, zz, tri = pix[keep], zz[keep], tri[keep]
            order = np.argsort(zz, kind="stable")  # the nearest fragment is written last and stays
            zbuf[pix[order]] = zz[order]
            ibuf[pix[order]] = tri[order]
    return zbuf.reshape(h, w), ibuf.reshape(h, w)


# --- PNG ---------------------------------------------------------------------------
def _png(index: np.ndarray, colours: list[str]) -> bytes:
    """Indexed PNG; palette entry 0 is transparent."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    h, w = index.shape
    raw = np.zeros((h, w + 1), dtype=np.uint8)
    raw[:, 1:] = index
    plte = b"\0\0\0" + b"".join(bytes.fromhex(c[1:]) for c in colours)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 3, 0, 0, 0))
        + chunk(b"PLTE", plte)
        + chunk(b"tRNS", b"\0")
        + chunk(b"IDAT", zlib.compress(raw.tobytes(), 9))
        + chunk(b"IEND", b"")
    )


# --- Edges -------------------------------------------------------------------------
_ADJ: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _edges_of(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(vertex pairs, face pairs, is-crease) for every edge shared by two faces."""
    cached = _ADJ.get(mesh)
    if cached is None:
        crease = mesh.face_adjacency_angles > math.radians(CREASE_DEG)
        cached = (mesh.face_adjacency_edges, mesh.face_adjacency, crease)
        _ADJ[mesh] = cached
    return cached


def _chain(segs: np.ndarray) -> list[np.ndarray]:
    """Join segments (n, 2, 2) that share an end point into polylines."""
    if not len(segs):
        return []
    keys = np.round(segs * 8).astype(np.int64)
    ends: dict[tuple[int, int], list[int]] = {}
    for i, (p, q) in enumerate(keys.tolist()):
        ends.setdefault(tuple(p), []).append(i)
        ends.setdefault(tuple(q), []).append(i)
    used = np.zeros(len(segs), dtype=bool)
    out = []
    for i in range(len(segs)):
        if used[i]:
            continue
        used[i] = True
        line = [segs[i, 0], segs[i, 1]]
        tips = [tuple(keys[i, 0].tolist()), tuple(keys[i, 1].tolist())]
        for side in (1, 0):
            while True:
                nxt = [j for j in ends[tips[side]] if not used[j]]
                if len(nxt) != 1:  # stop at a branch, so the result does not depend on a choice
                    break
                j = nxt[0]
                used[j] = True
                kp, kq = tuple(keys[j, 0].tolist()), tuple(keys[j, 1].tolist())
                far, tip = (segs[j, 1], kq) if kp == tips[side] else (segs[j, 0], kp)
                line.append(far) if side else line.insert(0, far)
                tips[side] = tip
        out.append(np.array(line))
    return out


def _thin(line: np.ndarray, tol: float = 0.35) -> np.ndarray:
    """Drop points that leave the line within `tol` pixels of where it was (Douglas-Peucker)."""
    if len(line) < 3:
        return line
    keep = np.zeros(len(line), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(line) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        p, q = line[i], line[j]
        d = q - p
        n = math.hypot(*d)
        mid = line[i + 1 : j]
        dist = np.abs(d[0] * (mid[:, 1] - p[1]) - d[1] * (mid[:, 0] - p[0])) / n if n > 1e-9 else np.hypot(*(mid - p).T)
        k = int(np.argmax(dist))
        if dist[k] > tol:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return line[keep]


def _path(lines: list[np.ndarray]) -> str:
    parts = []
    for line in lines:
        line = _thin(line)
        pts = [f"{x:.1f} {y:.1f}".replace(".0 ", " ").removesuffix(".0") for x, y in line.tolist()]
        parts.append("M" + "L".join(pts))
    return "".join(parts)


# --- Render ------------------------------------------------------------------------
@dataclass
class Render:
    svg_body: str  # fill image and outline paths, in pixel units
    width: float  # pixels
    height: float
    scale: float  # pixels per model millimetre
    view: np.ndarray
    origin: np.ndarray  # model-space camera coordinates of pixel (0, 0)

    def project(self, p) -> tuple[float, float]:
        c = self.view @ np.asarray(p, dtype=float)
        return (float((c[0] - self.origin[0]) * self.scale), float((self.origin[1] - c[1]) * self.scale))


DPMM = 10.0  # pixels per millimetre of paper, for every picture


def frame(items: list[Item], view: np.ndarray, fit: tuple[float, float], max_scale: float, pad: tuple[float, float, float, float], points=None):
    """Camera-space vertices, the pixel origin, pixels per model millimetre and the pixel
    size of a picture that fits `fit` (paper mm) with `pad` (left, top, right, bottom, paper
    mm) left free. `points` are model-space points the picture must also contain."""
    cams = [trimesh.transform_points(item.mesh.vertices, item.T) @ view.T for item in items]
    allv = np.vstack([c[:, :2] for c in cams] + ([np.asarray(points, dtype=float) @ view.T[:, :2]] if points is not None and len(points) else []))
    lo, hi = allv.min(axis=0), allv.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    scale = min(max_scale, (fit[0] - pad[0] - pad[2]) / span[0], (fit[1] - pad[1] - pad[3]) / span[1])
    s = scale * DPMM
    w = int(math.ceil(span[0] * s + (pad[0] + pad[2]) * DPMM))
    h = int(math.ceil(span[1] * s + (pad[1] + pad[3]) * DPMM))
    origin = np.array([lo[0] - pad[0] * DPMM / s, hi[1] + pad[1] * DPMM / s])
    return cams, origin, s, w, h


def render(items: list[Item], view: np.ndarray, fit: tuple[float, float], max_scale: float = 2.0, pad=(1.0, 1.0, 1.0, 1.0), points=None) -> Render:
    """Render the items into a picture no larger than `fit` millimetres of paper."""
    cams, origin, s, w, h = frame(items, view, fit, max_scale, pad, points)

    def to_px(c: np.ndarray) -> np.ndarray:
        return np.stack([(c[:, 0] - origin[0]) * s, (origin[1] - c[:, 1]) * s], axis=1)

    tri_xy, tri_z, tri_tone, tri_cls = [], [], [], []
    front_of: list[np.ndarray] = []
    for item, cam in zip(items, cams):
        f = item.mesh.faces
        p = to_px(cam)
        t = p[f]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        front = area < -1e-9  # y points down in pixels, so a counter-clockwise face has negative area
        front_of.append(front)
        n = np.cross(cam[f[:, 1]] - cam[f[:, 0]], cam[f[:, 2]] - cam[f[:, 0]])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        lit = np.clip(n @ LIGHT, 0.0, 1.0)
        tone = np.minimum(((1.0 - lit) * TONES).astype(np.int64), TONES - 1)
        keep = np.flatnonzero(front)
        tri_xy.append(t[keep][:, ::-1])  # flip the winding so the raster's areas are positive
        tri_z.append(cam[f[keep]][:, ::-1, 2])
        tri_tone.append(tone[keep])
        tri_cls.append(np.full(len(keep), CLASSES.index(item.cls)))
    xy, z = np.vstack(tri_xy), np.vstack(tri_z)
    zbuf, ibuf = _raster(xy, z, w, h)
    colour = np.concatenate(tri_cls) * TONES + np.concatenate(tri_tone) + 1
    index = np.where(ibuf >= 0, colour[np.maximum(ibuf, 0)], 0).astype(np.uint8)
    colours = [c for cls in CLASSES for c in PALETTE[cls]]
    png = base64.b64encode(_png(index, colours)).decode()

    zfar = ndimage.minimum_filter(zbuf, size=3, mode="nearest")
    sil, crease = [], []
    for item, cam, front in zip(items, cams, front_of):
        edges, pairs, is_crease = _edges_of(item.mesh)
        f0, f1 = front[pairs[:, 0]], front[pairs[:, 1]]
        is_sil = f0 != f1
        want = is_sil | (is_crease & (f0 | f1))
        e = edges[want]
        kind = is_sil[want]
        if not len(e):
            continue
        p0, p1 = cam[e[:, 0]], cam[e[:, 1]]
        q0, q1 = to_px(p0), to_px(p1)
        n = np.maximum(2, np.ceil(np.hypot(*(q1 - q0).T)).astype(np.int64) + 1)
        for count in np.unique(n):
            m = n == count
            tt = np.linspace(0.0, 1.0, int(count))[None, :]
            sx = q0[m, 0, None] + (q1[m, 0, None] - q0[m, 0, None]) * tt
            sy = q0[m, 1, None] + (q1[m, 1, None] - q0[m, 1, None]) * tt
            sz = p0[m, 2, None] + (p1[m, 2, None] - p0[m, 2, None]) * tt
            ix = np.clip(sx.astype(np.int64), 0, w - 1)
            iy = np.clip(sy.astype(np.int64), 0, h - 1)
            vis = sz >= zfar[iy, ix] - DEPTH_EPS
            # visible runs: from the first visible sample of a run to its last
            padv = np.zeros((vis.shape[0], vis.shape[1] + 2), dtype=bool)
            padv[:, 1:-1] = vis
            start = np.argwhere(padv[:, 1:-1] & ~padv[:, :-2])
            stop = np.argwhere(padv[:, 1:-1] & ~padv[:, 2:])
            if not len(start):
                continue
            seg = np.stack(
                [
                    np.stack([sx[start[:, 0], start[:, 1]], sy[start[:, 0], start[:, 1]]], axis=1),
                    np.stack([sx[stop[:, 0], stop[:, 1]], sy[stop[:, 0], stop[:, 1]]], axis=1),
                ],
                axis=1,
            )
            long_enough = np.hypot(*(seg[:, 1] - seg[:, 0]).T) > 0.3
            k = kind[m][start[:, 0]]
            sil.append(seg[long_enough & k])
            crease.append(seg[long_enough & ~k])
    body = [f'<image width="{w}" height="{h}" href="data:image/png;base64,{png}"/>']
    for segs, cls in ((crease, "c"), (sil, "s")):
        if segs:
            body.append(f'<path d="{_path(_chain(np.vstack(segs)))}" class="{cls}"/>')
    return Render("".join(body), w, h, s, view, origin)


STYLE = (
    f"path{{fill:none;stroke:{INK};stroke-linecap:round;stroke-linejoin:round}}"
    f".c{{stroke-width:{0.10 * DPMM:.2f}}}.s{{stroke-width:{0.24 * DPMM:.2f}}}"  # crease and silhouette, paper mm
)


def svg(r: Render, overlay: str = "", key: str = "") -> str:
    """A complete SVG file. `overlay` is extra SVG in the render's pixel units."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {r.width} {r.height}" data-key="{key}">'
        f"<style>{STYLE}</style>{r.svg_body}{overlay}</svg>\n"
    )
