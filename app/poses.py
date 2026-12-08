"""Gesture presets and saved user poses for the hand1 app.

Presets ship in app/presets/gestures.json and are read-only. User poses are saved to
app/poses/user_poses.json, which git ignores. A pose is a mapping of joint name to
degrees. Joints left out go home. Every pose is checked against the joint limits when it
is loaded or saved, so a bad file cannot send the hand outside its range.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path

from cad import kinematics as K
from cad import parameters as P

APP_DIR = Path(__file__).resolve().parent
PRESETS_FILE = APP_DIR / "presets" / "gestures.json"
USER_POSES_FILE = APP_DIR / "poses" / "user_poses.json"


def full_pose(pose: Mapping[str, float]) -> dict[str, float]:
    """All joints in live cad.parameters.JOINTS: home values overridden by `pose`.
    Raises ValueError on a non-mapping, an unknown joint, a non-numeric/non-finite angle,
    or an angle outside the limits."""
    if not isinstance(pose, Mapping):
        raise ValueError(f"expected a mapping of joint angles, got {type(pose).__name__}")
    return K.resolve(pose, strict=True)


def _validate_pose_name(name: object, *, strip: bool = False, prefix: str = "", suffix: str = "") -> str:
    if not isinstance(name, str):
        raise ValueError(f"{prefix}pose name must be a string, got {type(name).__name__}{suffix}")
    clean = name.strip() if strip else name
    if not clean or clean != clean.strip():
        raise ValueError(f"{prefix}pose name is empty or has leading/trailing whitespace: {K._preview(name)}{suffix}")
    if not clean.isprintable() or any(ord(c) < 0x20 or ord(c) == 0x7F for c in clean):
        raise ValueError(f"{prefix}pose name contains control or non-printable characters: {K._preview(name)}{suffix}")
    return clean


def load_presets(path: Path | None = None) -> dict[str, dict[str, float]]:
    path = PRESETS_FILE if path is None else Path(path)
    if path.is_dir():
        raise ValueError(f"{path}: expected a JSON file, got directory")
    try:
        data = json.loads(path.read_text())
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:
        raise ValueError(f"{path}: not valid JSON ({exc})") from exc
    if not isinstance(data, dict) or not data:
        raise ValueError(f"{path}: expected a non-empty object of named poses")
    out = {}
    for name, pose in data.items():
        clean = _validate_pose_name(name, strip=False, prefix=f"{path}: preset ")
        if not isinstance(pose, dict):
            raise ValueError(f"{path}: preset {clean!r}: expected an object of joint angles")
        try:
            out[clean] = full_pose(pose)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{path}: preset {clean!r}: {exc}") from exc
    return out


def interpolate(a: Mapping[str, float], b: Mapping[str, float], t: float) -> dict[str, float]:
    """Joint-space blend from a (t = 0) to b (t = 1)."""
    t = K.real_degrees("interpolation factor", t)
    t = min(max(t, 0.0), 1.0)
    qa, qb = full_pose(a), full_pose(b)
    return {n: qa[n] + (qb[n] - qa[n]) * t for n in K.joint_names()}


class PoseStore:
    """Named user poses in one JSON file."""

    def __init__(self, path: Path = USER_POSES_FILE) -> None:
        self.path = Path(path)
        self.poses: dict[str, dict[str, float]] = {}
        if self.path.exists():
            if self.path.is_dir():
                raise ValueError(f"{self.path}: expected a JSON file, got directory; fix or delete it")
            try:
                raw = json.loads(self.path.read_text())
            except (ValueError, UnicodeDecodeError, RecursionError) as exc:
                raise ValueError(f"{self.path}: not valid JSON ({exc}); fix or delete the file") from exc
            if not isinstance(raw, dict):
                raise ValueError(f"{self.path}: expected an object of named poses; fix or delete the file")
            for k, v in raw.items():
                key = _validate_pose_name(k, strip=False, prefix=f"{self.path}: ", suffix="; fix or delete the file")
                if not isinstance(v, dict):  # null, [] or 0 loaded as the open pose (hand1-code-5 F3)
                    raise ValueError(f"{self.path}: pose {key!r}: expected an object of joint angles; fix or delete it")
                try:
                    self.poses[key] = full_pose(v)
                except (ValueError, TypeError, AttributeError) as exc:
                    raise ValueError(f"{self.path}: pose {key!r}: {exc}; fix or delete it") from exc

    def names(self) -> list[str]:
        return sorted(self.poses)

    def get(self, name: str) -> dict[str, float]:
        return dict(self.poses[name])

    def save(self, name: str, pose: Mapping[str, float]) -> None:
        clean = _validate_pose_name(name, strip=True)
        q = full_pose(pose)
        limits = {j.name: (j.lo, j.hi) for j in P.JOINTS}
        rounded = {
            k: min(max(round(v, 2), limits[k][0]), limits[k][1])
            for k, v in q.items()
        }
        updated = dict(self.poses)
        updated[clean] = rounded
        self._write(updated)
        self.poses = updated

    def delete(self, name: str) -> None:
        if name not in self.poses:
            raise KeyError(name)
        updated = dict(self.poses)
        del updated[name]
        self._write(updated)
        self.poses = updated

    def _write(self, data: Mapping[str, dict[str, float]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
        tmp: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp = Path(fh.name)
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            if tmp is not None:
                with suppress(OSError):
                    tmp.unlink(missing_ok=True)
            raise
