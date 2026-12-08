"""Gesture presets and saved user poses for the hand1 app.

Presets ship in app/presets/gestures.json and are read-only. User poses are saved to
app/poses/user_poses.json, which git ignores. A pose is a mapping of joint name to
degrees. Joints left out go home. Every pose is checked against the joint limits when it
is loaded or saved, so a bad file cannot send the hand outside its range.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from cad import kinematics as K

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


def load_presets(path: Path | None = None) -> dict[str, dict[str, float]]:
    path = PRESETS_FILE if path is None else Path(path)
    try:
        data = json.loads(path.read_text())
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:
        raise ValueError(f"{path}: not valid JSON ({exc})") from exc
    if not isinstance(data, dict) or not data:
        raise ValueError(f"{path}: expected a non-empty object of named poses")
    out = {}
    for name, pose in data.items():
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ValueError(f"{path}: preset name is empty or has leading/trailing whitespace: {name!r}")
        if not isinstance(pose, dict):
            raise ValueError(f"{path}: preset {name!r}: expected an object of joint angles")
        try:
            out[name] = full_pose(pose)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{path}: preset {name!r}: {exc}") from exc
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
            try:
                raw = json.loads(self.path.read_text())
            except (ValueError, UnicodeDecodeError, RecursionError) as exc:
                raise ValueError(f"{self.path}: not valid JSON ({exc}); fix or delete the file") from exc
            if not isinstance(raw, dict):
                raise ValueError(f"{self.path}: expected an object of named poses; fix or delete the file")
            for k, v in raw.items():
                key = str(k)
                if not key.strip() or key != key.strip():
                    raise ValueError(f"{self.path}: pose name is empty or has leading/trailing whitespace: {k!r}; fix or delete the file")
                if not isinstance(v, dict):  # null, [] or 0 loaded as the open pose (hand1-code-5 F3)
                    raise ValueError(f"{self.path}: pose {k!r}: expected an object of joint angles; fix or delete it")
                try:
                    self.poses[key] = full_pose(v)
                except (ValueError, TypeError, AttributeError) as exc:
                    raise ValueError(f"{self.path}: pose {k!r}: {exc}; fix or delete it") from exc

    def names(self) -> list[str]:
        return sorted(self.poses)

    def get(self, name: str) -> dict[str, float]:
        return dict(self.poses[name])

    def save(self, name: str, pose: Mapping[str, float]) -> None:
        name = name.strip()
        if not name:
            raise ValueError("pose name is empty")
        q = full_pose(pose)
        updated = dict(self.poses)
        updated[name] = {k: round(v, 2) for k, v in q.items()}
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
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        tmp.replace(self.path)
