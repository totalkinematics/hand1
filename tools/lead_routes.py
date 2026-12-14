"""Write cad/leads.json: a route for each forearm servo lead, both supply wires and the band (decisions E12).

Each cable is planned on a 1 mm grid through the free space of `cad.leads.grids()`, keeping its own distance from
fixed parts and its edge's distance from moving ones, then straightened to a few waypoints. A straight run is kept
only where `cad.leads.margins` passes it on the exact CAD; elsewhere the planned path's own points stay.

Run: uv run python -m tools.lead_routes
"""

from __future__ import annotations

import json

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra

from cad import leads as LD
from cad import parameters as P

G = 1.0  # planning grid, mm
APPROACH = 3.0  # a lead comes straight down this far onto its plug; a supply wire slides this far under the board
RISE = 3.0  # a supply wire or the band rises this far straight out of its hole in the hub
SLACK = 0.25  # extra distance the planner keeps, for the grid's coarseness
CROWD = 0.5  # extra cost per mm through a cell an earlier cable already lies in, so leads spread out where there is room


def _pool(edt: np.ndarray, f: int) -> np.ndarray:
    s = [n // f * f for n in edt.shape]
    e = edt[: s[0], : s[1], : s[2]]
    return e.reshape(s[0] // f, f, s[1] // f, f, s[2] // f, f).min(axis=(1, 3, 5))


class Planner:
    def __init__(self) -> None:
        fixed, moving, lo = LD.grids()
        f = int(round(G / LD.VOXEL))
        self.fixed = _pool(ndimage.distance_transform_edt(~fixed) * LD.VOXEL, f)
        self.moving = _pool(ndimage.distance_transform_edt(~moving) * LD.VOXEL, f)
        self.lo = lo
        self.used = np.zeros(self.fixed.shape)
        self.graphs: dict[tuple[float, float], tuple] = {}

    def graph(self, radius: float, edge: float):
        key = (radius, edge)
        if key not in self.graphs:
            ok = (self.fixed >= radius + SLACK) & (self.moving >= edge + P.LEAD_MOVING_GAP + SLACK)
            ids = -np.ones(ok.shape, int)
            ids[ok] = np.arange(ok.sum())
            w = 1.0 + (2.0 / np.minimum(self.fixed - radius + 0.5, 5.0)) ** 2  # stay off walls where there is room
            rows, cols, vals = [], [], []
            for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                a = tuple(slice(0, n - k) for n, k in zip(ok.shape, d))
                b = tuple(slice(k, None) for k in d)
                m = ok[a] & ok[b]
                ia, ib = ids[a][m], ids[b][m]
                ww = G * 0.5 * (w[a][m] + w[b][m])
                rows += [ia, ib]
                cols += [ib, ia]
                vals += [ww, ww]
            idx = np.argwhere(ok)
            coords = self.lo + G * (idx + 0.5)
            self.graphs[key] = (np.concatenate(rows), np.concatenate(cols), np.concatenate(vals), idx, coords)
        return self.graphs[key]

    def mark(self, pts: np.ndarray, width: float) -> None:
        """Count the cells a finished cable lies in, for the cables planned after it."""
        hit = np.zeros(self.used.shape, bool)
        for p, q in zip(pts[:-1], pts[1:]):
            n = max(2, int(np.ceil(np.linalg.norm(q - p) / (G / 2))) + 1)
            for s in np.linspace(p, q, n):
                c = np.floor((s - self.lo) / G).astype(int)
                r = int(np.ceil(width / 2 / G))
                lo_, hi_ = np.maximum(c - r, 0), np.minimum(c + r + 1, self.used.shape)
                if np.any(hi_ <= lo_):
                    continue
                sub = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo_, hi_)], indexing="ij"), -1)
                near = np.linalg.norm(self.lo + G * (sub + 0.5) - s, axis=-1) <= width / 2
                hit[lo_[0] : hi_[0], lo_[1] : hi_[1], lo_[2] : hi_[2]] |= near
        self.used += hit

    def path(self, a: np.ndarray, b: np.ndarray, radius: float, edge: float) -> np.ndarray:
        rows, cols, vals, idx, coords = self.graph(radius, edge)
        crowd = CROWD * G * self.used[tuple(idx.T)]
        n = len(coords)
        mat = sparse.csr_matrix((vals + 0.5 * (crowd[rows] + crowd[cols]), (rows, cols)), shape=(n, n))
        ka = int(np.argmin(np.linalg.norm(coords - a, axis=1)))
        kb = int(np.argmin(np.linalg.norm(coords - b, axis=1)))
        dist, pred = dijkstra(mat, indices=ka, return_predecessors=True)
        if not np.isfinite(dist[kb]):
            raise RuntimeError(f"no path from {a.round(1)} to {b.round(1)}")
        out, k = [kb], kb
        while k != ka:
            k = int(pred[k])
            out.append(k)
        return coords[out[::-1]]


def _rdp(pts: np.ndarray, eps: float) -> list[int]:
    """Indices of the points Ramer-Douglas-Peucker keeps."""
    if len(pts) < 3:
        return list(range(len(pts)))
    a, b = pts[0], pts[-1]
    ab = b - a
    n = np.linalg.norm(ab)
    d = np.linalg.norm(np.cross(pts - a, ab), axis=1) / n if n > 0 else np.linalg.norm(pts - a, axis=1)
    i = int(np.argmax(d))
    if d[i] <= eps:
        return [0, len(pts) - 1]
    left = _rdp(pts[: i + 1], eps)
    return left[:-1] + [i + k for k in _rdp(pts[i:], eps)]


def straighten(name: str, dense: np.ndarray, fixed_ends: int = 0, fixed: tuple[int, ...] = ()) -> np.ndarray:
    """Few waypoints along a dense path, every straight run between them passing cad.leads.margins."""
    assert np.linalg.norm(np.diff(dense, axis=0), axis=1).min() > 1e-6, name
    keep = sorted(set(_rdp(dense, 1.0)) | set(range(fixed_ends)) | set(range(len(dense) - fixed_ends, len(dense))) | set(fixed))
    radius, edge, area = LD.cable_size(name)
    while True:
        cable = LD.Cable(name, dense[keep], radius, edge, area)
        bad = sorted({i for m, i, _ in LD.margins(cable) if m < 0})
        if not bad:
            return dense[keep]
        added = False
        for i in bad:
            lo, hi = keep[i], keep[i + 1]
            if hi - lo < 2:
                continue
            seg = dense[lo : hi + 1]
            ab = seg[-1] - seg[0]
            d = np.linalg.norm(np.cross(seg - seg[0], ab), axis=1) / max(np.linalg.norm(ab), 1e-9)
            keep.append(lo + max(1, min(int(np.argmax(d)), len(seg) - 2)))
            added = True
        if not added:
            raise RuntimeError(f"{name}: segments {bad} fail on the planned path itself: {LD.margins(cable)}")
        keep = sorted(set(keep))


SPLICE = {"+V": "splice +V", "ground": "splice ground"}


def dedupe(pts: np.ndarray) -> np.ndarray:
    """Drop a point that repeats the one before it, as a planned path's first node can repeat its start."""
    keep = np.concatenate([[True], np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-6])
    return pts[keep]


def best_splice(dense: np.ndarray, branch_end: np.ndarray, name: str) -> int:
    """The point of a supply wire's planned path to splice its branch on: within 25 mm of where the branch ends on
    the radial board, where the splice keeps the most room."""
    near = [i for i in range(2, len(dense) - 2) if np.linalg.norm(dense[i] - branch_end) < 25.0]
    best, room = -1, -np.inf
    for i in near:
        cable = LD.Cable(name, LD.splice_at(dense, i), *LD.cable_size(name))
        m = min(m for m, _, _ in LD.margins(cable))
        if m > room:
            best, room = i, m
    if room < 0:
        raise RuntimeError(f"{name}: no room for the splice near {branch_end.round(1)}: {room:.2f}")
    return best


def main() -> None:
    planner = Planner()
    out: dict[str, list] = {}
    splices: dict[str, list[float]] = {}
    up, along = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
    for name, (a, b) in LD.ends({"+V": np.zeros(3), "ground": np.zeros(3)}).items():  # branches: from the splices found
        radius, edge, _ = LD.cable_size(name)
        if name in LD.SUPPLY:  # up out of the hub and in under the ulnar board's hub end, spliced on the way
            rise, pre = a + RISE * up, b - APPROACH * up
            dense = np.vstack([a, rise, planner.path(rise, pre, radius, edge), pre, b])
            pol = "+V" if name.endswith("+V") else "ground"
            k = best_splice(dense, LD._wire_ends("radial")[pol], SPLICE[pol])
            pts = straighten(name, dense, fixed_ends=2, fixed=(k,))
            splices[pol] = [round(float(v), 2) for v in dense[k]]
            pts[np.argmin(np.linalg.norm(pts - dense[k], axis=1))] = splices[pol]
        elif name in LD.BRANCH:  # from its splice in under the radial board's hub end
            a, b = LD.branch_ends({k: np.array(v) for k, v in splices.items()})[name]
            pre = b - APPROACH * up
            pts = straighten(name, dedupe(np.vstack([a, planner.path(a, pre, radius, edge), pre, b])), fixed_ends=2)
        elif name in LD.BANDS:  # up out of the hub's slot to its board's outboard edge
            rise = a + RISE * up
            pts = straighten(name, np.vstack([a, rise, planner.path(rise, b, radius, edge), b]), fixed_ends=2)
        else:  # a lead: from its servo straight down onto its plug
            pre = b + APPROACH * along
            pts = straighten(name, np.vstack([a, planner.path(a, pre, radius, edge), pre, b]), fixed_ends=2)
        planner.mark(pts, 2 * edge)
        out[name] = [[round(float(v), 2) for v in p] for p in pts]
        cable = LD.Cable(name, np.array(out[name]), *LD.cable_size(name))
        print(f"{name:14s} {len(pts):3d} points {cable.length():6.1f} mm, margin {min(m for m, _, _ in LD.margins(cable)):.2f} mm")
    LD.ROUTES_FILE.write_text(json.dumps({"generator": "tools/lead_routes.py", "routes": out, "splices": splices}, indent=1) + "\n")


if __name__ == "__main__":
    main()
