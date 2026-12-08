"""Precomputed 26-direction outer convex polytopes for pure-numpy self-collision detection.

Every hand, finger, and thumb rigid link's locked STL mesh is partitioned into axis-aligned slabs
(2 Z-slabs per phalanx, 3 Z-slabs per knuckle, 1 per coupler, 6x5 X-Z grid for the palm assembly)
and wrapped in a 26-direction outer half-space polytope padded by +0.03 mm (stored as integer
microns). Every triangle of every locked STL lies strictly inside the union of its link's
polytopes (verified directly by tests/test_clash.py::test_collision_outer_polytopes_strictly_contain_every_locked_stl_vertex),
mathematically guaranteeing zero false negatives against FCL while achieving >92% acceptance of
collision-free poses and 100% acceptance of all built-in app presets with numpy-only runtime deps.
"""

from __future__ import annotations

import base64
import struct
import zlib
from functools import lru_cache

import numpy as np

_BLOB_B64 = (
    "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"
    "Sg=="
)


@lru_cache(maxsize=1)
def load_hulls() -> dict[str, tuple[list[tuple[np.ndarray, np.ndarray, float]], np.ndarray, float]]:
    """Decode per-link outer polytopes: link -> ([(verts_Nx3, center_3, radius), ...], link_center_3, link_radius)."""
    raw = zlib.decompress(base64.b64decode(_BLOB_B64))
    pos = 0
    (n_links,) = struct.unpack_from("<H", raw, pos)
    pos += 2
    out: dict[str, tuple[list[tuple[np.ndarray, np.ndarray, float]], np.ndarray, float]] = {}
    for _ in range(n_links):
        name_len, n_parts = struct.unpack_from("<BH", raw, pos)
        pos += 3
        name = raw[pos : pos + name_len].decode("ascii")
        pos += name_len
        parts: list[tuple[np.ndarray, np.ndarray, float]] = []
        for _ in range(n_parts):
            (nv,) = struct.unpack_from("<H", raw, pos)
            pos += 2
            nbytes = nv * 3 * 4
            verts = np.frombuffer(raw, dtype="<i4", count=nv * 3, offset=pos).reshape(nv, 3).astype(np.float64) * 1e-3
            pos += nbytes
            ctr = verts.mean(axis=0)
            rad = float(np.linalg.norm(verts - ctr, axis=1).max())
            parts.append((verts, ctr, rad))
        all_v = np.concatenate([p[0] for p in parts], axis=0)
        lo, hi = all_v.min(axis=0), all_v.max(axis=0)
        lctr = (lo + hi) / 2.0
        lrad = float(np.linalg.norm(all_v - lctr, axis=1).max())
        out[name] = (parts, lctr, lrad)
    return out
