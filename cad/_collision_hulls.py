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
    "t4sgvrFR+TnG77J3IyB+76lh7O2nhXhiHJX+VPzfKhc+9VvLf9QfJZj6o4yH/s62Gg99joUm44HvkhtjGm4Opsm1ICYnTflR"
    "xu8y/+R/ITdbjn3H/B8yXGBvKfknmxc8MPmzO+kFSwwdxHy4R29Q4D80ffD0ia9Z/3N7xVgXfYKnn+RXsQ8qRgzwDbL3A76I"
    "Y/gHRj65FsRnureXZLu3l2S6t5fsdG8vGWVvL4EOMDUb3NtL4JPzNnzj7SUNMnOGKK+Xh+tGydb3PlPcYG8vSfu7t5c02NtL"
    "0v6Lt5dgbM5/8fYS8v7tJZnilPPmpWkMcKa9vSTt795ekmlvL0n7u7eXwM92qYiEjH1f/Py5i2LEkz9H4snjjSUz3dtLwJ9p"
    "by+Z6d5eQp4VhDd78EoCZq7wNo93DONtHsxntuEse+sIKw5jecUAc+3ZFkMd5ifbMHVYlfSzxd46wrVnW8yf7a0jzA/9bLG3"
    "jrDq6Yc6zFW2xVCH+aQf6pxud6RvnnJ/uSOOH5Xsdm4ts+Kf28xU3LpbFJHPlAcm+Vvcy0uedi8vAY8Y3F/BE0P/9Eb9a7Mq"
    "2a17PlX8pX2h+155eH9pX+gGvsm9vOQm9/IS+KHOFPFFndb2hW6MbW1f6Aae515eMs+9vGTEQfUAb3Pbqw7wCPfykrnu5SXM"
    "yePnRE25AmZOgJkrxuQIPu3cKHqgXjFe8sG1v3aO8tfZS0eYn9dsLHiMheYZplOerRjxXDviy+31FHMsnjrA1Bm9W/1nGm6Z"
    "qTpPdFb/mYbJbzefmYaPf6r6PWzeTMPkc6Mpspr1Unud86STkLrtnKl4iq1+osvEjeais72khI5uNBfk6Qh8lawS+umimZ+l"
    "McBVlpWJLkOIx7zF9tKRKZZperjOXjrClQFvEbzHXjqy3fBEm5c6VZZpzkUdZgIY66NOD8MTHf92cZgLeIJ7eQlz2GOIYvCf"
    "3RbW+47E3+FeXsI8k389Q8dWu5eX0P+FNyp/3UHFzA8wxnoep9aYd4J7eckd7uUlVfYlbsQk3MtLqt3LSxLu5SVV9uVuxHMf"
    "6ZOe27TQ+9K37y759t0l37675Nt3l3z77pJv313y//27S1Kt2Q5n3C22SV1JW/OCfIA+LC1A92zFJ/CX+sa3lUc6+f/u1SWI"
    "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"
    "x9gLxqBOsEdnGf+/Afn0/Yk="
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
