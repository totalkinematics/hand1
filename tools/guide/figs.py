"""A figure of the guide: posed parts, a view, and marks (arrows, labels, tendon routes)
given as points in the model, so they stay registered with the picture."""

from __future__ import annotations

import hashlib
import html
import math
import re
import weakref
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from tools.guide import render as R

IMG_DIR = R.ROOT / "docs" / "guide" / "img"
ACCENT, ACCENT_DARK = R.PALETTE["new"][2], R.PALETTE["new"][3]
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
PX = R.DPMM  # one millimetre of paper


@lru_cache(maxsize=None)
def _code_hash() -> str:
    here = Path(__file__).parent
    return hashlib.sha256((here / "render.py").read_bytes() + (here / "figs.py").read_bytes()).hexdigest()


_MESH_HASH: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _mesh_hash(mesh) -> str:
    cached = _MESH_HASH.get(mesh)
    if cached is None:
        v = np.ascontiguousarray(mesh.vertices)
        f = np.ascontiguousarray(mesh.faces)
        h = hashlib.sha256(f"{v.shape}:{v.dtype}:{f.shape}:{f.dtype}:".encode() + v.tobytes() + f.tobytes())
        cached = h.hexdigest()
        _MESH_HASH[mesh] = cached
    return cached


def _r(x) -> str:
    return np.array2string(np.round(np.asarray(x, dtype=float), 6), separator=",", threshold=10_000)


@dataclass
class Fig:
    name: str
    items: list[R.Item]
    view: np.ndarray
    fit: tuple[float, float]  # the largest it may be on paper, mm
    marks: list[tuple] = field(default_factory=list)
    max_scale: float = 2.0  # paper mm per model mm
    pad: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)  # left, top, right, bottom, paper mm
    caption: str = ""  # set under the picture by the page, not drawn into it
    _padded: tuple | None = field(default=None, repr=False)

    @property
    def file(self) -> str:
        return f"img/{self.name}.svg"

    def _points(self) -> np.ndarray:
        pts = []
        for m in self.marks:
            for v in m[1:]:
                if isinstance(v, np.ndarray) and v.shape[-1] == 3:
                    pts.append(v.reshape(-1, 3))
        return np.vstack(pts) if pts else np.zeros((0, 3))

    def key(self) -> str:
        """Hash of everything the picture depends on: meshes, poses, view, marks and the renderer."""
        h = hashlib.sha256(_code_hash().encode())
        for it in self.items:
            h.update(f"{_mesh_hash(it.mesh)}{_r(it.T)}{it.cls}".encode())
        marks = [[_r(v) if isinstance(v, np.ndarray) else repr(v) for v in m] for m in self.marks]
        h.update(f"{_r(self.view)}{self.fit}{self.max_scale}{self.pad}{marks}".encode())
        return h.hexdigest()[:20]

    def _pad(self) -> tuple[float, float, float, float]:
        """`pad`, grown so every label's text stays inside the picture."""
        if self._padded is None:
            pad = np.array(self.pad, dtype=float)
            for _ in range(3):  # the labels move as the padding changes the scale, so settle it
                _, origin, s, w, h = R.frame(self.items, self.view, self.fit, self.max_scale, tuple(pad), self._points())
                need = np.zeros(4)
                for m in self.marks:
                    if m[0] not in ("label", "tag"):
                        continue
                    c = self.view @ m[1]
                    x, y = (c[0] - origin[0]) * s / PX + m[3], (origin[1] - c[1]) * s / PX + m[4]
                    lines = m[2].split("\n")
                    tw = max(len(ln) for ln in lines) * 1.45 + 1.5
                    if m[0] == "tag":
                        x0, x1, y0, y1 = x - tw / 2, x + tw / 2, y - 2.0, y + 2.0
                    else:
                        x0, x1 = (x, x + tw) if m[3] >= 0 else (x - tw, x)
                        y0, y1 = y - 2.0, y + 3.0 * len(lines)
                    need = np.maximum(need, [0.5 - x0, 0.5 - y0, x1 + 0.5 - w / PX, y1 + 0.5 - h / PX])
                if need.max() <= 0.05:
                    break
                pad = pad + np.ceil(np.maximum(need, 0.0))
                if pad[0] + pad[2] > 0.6 * self.fit[0] or pad[1] + pad[3] > 0.6 * self.fit[1]:
                    raise ValueError(f"{self.name}: its labels need {tuple(pad)} mm of margin in a {self.fit} mm box")
            self._padded = tuple(float(v) for v in pad)
        return self._padded

    def size_mm(self) -> tuple[float, float]:
        _, _, _, w, h = R.frame(self.items, self.view, self.fit, self.max_scale, self._pad(), self._points())
        return w / PX, h / PX

    def svg(self) -> str:
        r = R.render(self.items, self.view, self.fit, self.max_scale, self._pad(), self._points())
        return R.svg(r, _overlay(r, self.marks), self.key())

    def write(self) -> bool:
        """Write the SVG unless the file on disk already has this figure's key."""
        path = R.ROOT / "docs" / "guide" / self.file
        if path.exists() and KEY.search(path.read_text()[:300]).group(1) == self.key():
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.svg())
        return True


KEY = re.compile(r'data-key="([0-9a-f]*)"')


# --- Marks -------------------------------------------------------------------------
def p3(x, y=None, z=None) -> np.ndarray:
    return np.array(x if y is None else (x, y, z), dtype=float)


def arrow(a, b) -> tuple:
    """Accent arrow from model point a to model point b."""
    return ("arrow", p3(a), p3(b))


def label(p, text: str, dx: float, dy: float) -> tuple:
    """Text with a leader from model point p; the text sits (dx, dy) paper mm away."""
    return ("label", p3(p), text, dx, dy)


def tag(p, text: str, dx: float = 0.0, dy: float = 0.0) -> tuple:
    """Boxed text centred on model point p."""
    return ("tag", p3(p), text, dx, dy)


def route(pts, style: str = "a") -> tuple:
    """A line through model points: 'a' accent, 'b' accent dashed, 'k' thin ink."""
    return ("route", np.asarray(pts, dtype=float), style)


def side_label(p, text: str, side: str, dy: float = 0.0) -> tuple:
    """Bold text in the picture's left ('l') or right ('r') margin, with a leader to model point p."""
    return ("side", p3(p), text, side, dy)


def _fmt(v: float) -> str:
    return f"{v:.1f}"


def _text(x: float, y: float, text: str, size: float = 2.5, anchor: str = "start", weight: int = 500, halo: bool = True) -> str:
    """Ink text; with `halo`, on a white outline so it reads where it crosses the drawing."""
    edge = f' stroke="#fff" stroke-width="{_fmt(0.9 * PX)}" stroke-linejoin="round" paint-order="stroke"' if halo else ""
    return (
        f'<text x="{_fmt(x)}" y="{_fmt(y)}" font-family="{FONT}" font-size="{_fmt(size * PX)}" font-weight="{weight}" '
        f'style="font-variant-ligatures:none;font-feature-settings:\'liga\' 0,\'clig\' 0" '
        f'text-anchor="{anchor}" fill="{R.INK}"{edge}>{html.escape(text)}</text>'
    )


def _overlay(r: R.Render, marks: list[tuple]) -> str:
    out = []
    for m in marks:
        kind = m[0]
        if kind == "arrow":
            (x0, y0), (x1, y1) = r.project(m[1]), r.project(m[2])
            ang = math.atan2(y1 - y0, x1 - x0)
            head, half = 2.6 * PX, 0.95 * PX
            bx, by = x1 - head * math.cos(ang), y1 - head * math.sin(ang)
            nx, ny = -math.sin(ang) * half, math.cos(ang) * half
            shaft = f"M{_fmt(x0)} {_fmt(y0)}L{_fmt(bx)} {_fmt(by)}"
            tip = f"M{_fmt(x1)} {_fmt(y1)}L{_fmt(bx + nx)} {_fmt(by + ny)}L{_fmt(bx - nx)} {_fmt(by - ny)}Z"
            out.append(  # ink on a white halo, so it reads over grey and accent parts alike
                f'<path d="{shaft}" style="stroke:#fff;stroke-width:{_fmt(1.1 * PX)}"/>'
                f'<path d="{tip}" style="fill:#fff;stroke:#fff;stroke-width:{_fmt(0.7 * PX)}"/>'
                f'<path d="{shaft}" style="stroke-width:{_fmt(0.5 * PX)}"/><path d="{tip}" style="fill:{R.INK};stroke:none"/>'
            )
        elif kind == "label":
            _, p, text, dx, dy = m
            x, y = r.project(p)
            tx, ty = x + dx * PX, y + dy * PX
            out.append(
                f'<path d="M{_fmt(x)} {_fmt(y)}L{_fmt(tx)} {_fmt(ty)}" style="stroke-width:{_fmt(0.12 * PX)}"/>'
                f'<circle cx="{_fmt(x)}" cy="{_fmt(y)}" r="{_fmt(0.35 * PX)}" fill="{R.INK}"/>'
            )
            gap = 0.8 * PX * (1 if dx >= 0 else -1)
            for k, line in enumerate(text.split("\n")):
                out.append(_text(tx + gap, ty + (0.9 + 3.0 * k) * PX, line, anchor="start" if dx >= 0 else "end"))
        elif kind == "tag":
            _, p, text, dx, dy = m
            x, y = r.project(p)
            x, y = x + dx * PX, y + dy * PX
            w, h = (1.55 * len(text) + 1.6) * PX, 3.4 * PX
            out.append(
                f'<rect x="{_fmt(x - w / 2)}" y="{_fmt(y - h / 2)}" width="{_fmt(w)}" height="{_fmt(h)}" rx="{_fmt(0.6 * PX)}" '
                f'fill="#fff" stroke="{R.INK}" stroke-width="{_fmt(0.12 * PX)}"/>'
                + _text(x, y + 0.88 * PX, text, size=2.4, anchor="middle", weight=700, halo=False)
            )
        elif kind == "route":
            _, pts, style = m
            d = "M" + "L".join(f"{_fmt(x)} {_fmt(y)}" for x, y in (r.project(p) for p in pts))
            css = {
                "a": f"stroke:{ACCENT_DARK};stroke-width:{_fmt(0.5 * PX)}",
                "b": f"stroke:{ACCENT_DARK};stroke-width:{_fmt(0.5 * PX)};stroke-dasharray:{_fmt(1.5 * PX)} {_fmt(1.1 * PX)}",
                "k": f"stroke-width:{_fmt(0.14 * PX)};stroke-dasharray:{_fmt(1.2 * PX)} {_fmt(0.8 * PX)}",
            }[style]
            out.append(f'<path d="{d}" style="{css}"/>')
        elif kind == "side":
            _, p, text, side, dy = m
            x, y = r.project(p)
            tx, ty = (1.0 * PX, y + dy * PX) if side == "l" else (r.width - 1.0 * PX, y + dy * PX)
            w = (1.45 * len(text) + 1.5) * PX
            ex = tx + w if side == "l" else tx - w
            out.append(
                f'<path d="M{_fmt(x)} {_fmt(y)}L{_fmt(ex)} {_fmt(ty)}" style="stroke-width:{_fmt(0.12 * PX)}"/>'
                f'<circle cx="{_fmt(x)}" cy="{_fmt(y)}" r="{_fmt(0.35 * PX)}" fill="{R.INK}"/>'
                + _text(tx, ty + 0.9 * PX, text, size=2.7, anchor="start" if side == "l" else "end", weight=700)
            )
        else:
            raise ValueError(kind)
    return "".join(out)
