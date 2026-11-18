"""Acceptance check 7.6 (docs/spec.md, decisions D6, A1, A2): the app runs against the
simulated hand.

Covers the headless test mode, a replay that compares the simulated hand with the
compiled firmware core, the heartbeat and timeout behaviour, hand-tracking retargeting,
clash-free presets, saved poses, the visualizer and a hidden-window GUI smoke test.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

from app import teleop, visualizer
from app.client import HandClient, ManualClock, SimLink
from app.poses import PoseStore, load_presets
from app.sim import SimulatedHand
from cad import kinematics as K
from cad import parameters as P

ROOT = Path(__file__).resolve().parents[1]
FW = ROOT / "firmware"
N = len(P.JOINTS)


# --- Test mode ---------------------------------------------------------------------
def test_main_test_mode_passes():
    r = subprocess.run(
        [sys.executable, str(ROOT / "app" / "main.py"), "--test-mode", "--frames", "20"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    report = json.loads(r.stdout)
    assert report["ok"] and report["drops"] == 0
    assert all(report["checks"].values()), report["checks"]


# --- Simulated hand == firmware -------------------------------------------------------
def _script(seed: int = 3) -> list[tuple[str, int, str]]:
    rng = np.random.default_rng(seed)
    out: list[tuple[str, int, str]] = []
    t = 0

    def tick(n: int = 3) -> None:
        nonlocal t
        for _ in range(n):
            t += P.CONTROL_PERIOD_MS
            out.append(("T", t, ""))

    fixed = [
        "V", "Q", "S J01 5", "E", "S J01 40", "S j02 45.5", "s index_pip_flex 100", "S J19 1",
        "S J02 abc", "S J02 0x10", "S J02 nan", "S J02 inf", "S J02 1e3", "S J02 +.5", "S J02 5.",
        "X1", "", "   ", "P " + " ".join(["10"] * N), "P," + ",".join(["0"] * (N - 1)) + ",999",
        "P 1 2 3", "P " + " ".join(["1"] * (N + 2)), "L", "C ?", "C J02 1.5", "C J02 25", "C J02 -20",
        "C S", "C R", "H", "bogus", "H" * (P.LINE_MAX_LEN + 5), "Q",
    ]
    for cmd in fixed:
        out.append(("C", t, cmd))
        tick()
    for k in range(300):
        r = rng.random()
        j = int(rng.integers(0, N))
        if r < 0.35:
            cmd = f"S J{j + 1:02d} {rng.uniform(-120, 120):.2f}"
        elif r < 0.5:
            cmd = "P " + " ".join(f"{v:.2f}" for v in rng.uniform(-120, 120, N))
        elif r < 0.6:
            cmd = f"C {P.JOINTS[j].name} {rng.uniform(-25, 25):.2f}"
        elif r < 0.8:
            cmd = "Q"
        elif r < 0.9:
            cmd = "H"
        else:
            cmd = "E"
        out.append(("C", t, cmd))
        tick(int(rng.integers(1, 8)))
        if k % 60 == 59:  # long silence: the timeout must fire in both
            tick(40)
            out.append(("C", t, "Q"))
    return out


def _same(a: str, b: str) -> bool:
    ta, tb = a.split(), b.split()
    if len(ta) != len(tb):
        return False
    for x, y in zip(ta, tb):
        if x == y:
            continue
        try:
            fx, fy = float(x), float(y)
        except ValueError:
            return False
        if abs(fx - fy) > 0.011:  # float (firmware) vs double (Python) rounding
            return False
    return True


def test_simulated_hand_matches_firmware_core(tmp_path: Path):
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("no host C++ compiler")
    exe = tmp_path / "replay"
    build = subprocess.run(
        [cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(FW), str(FW / "src" / "controller.cpp"),
         str(FW / "src" / "kinematics.cpp"), str(ROOT / "tests" / "firmware_replay.cpp"), "-o", str(exe)],
        capture_output=True, text=True, timeout=300,
    )
    assert build.returncode == 0, build.stderr
    script = _script()
    text = "".join(f"T {t}\n" if k == "T" else f"C {t} {c}\n" for k, t, c in script)
    run = subprocess.run([str(exe)], input=text, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0
    fw = run.stdout.splitlines()
    sim = SimulatedHand()
    sim.begin(0)
    py = []
    for kind, t, cmd in script:
        if kind == "T":
            sim.tick(t)
        else:
            ok, reply = sim.handle(cmd, t)
            py.append(f"{int(ok)} {reply}")
    assert len(fw) == len(py) > 300
    bad = [(i, f, p) for i, (f, p) in enumerate(zip(fw, py)) if not _same(f, p)]
    assert not bad, bad[:5]
    assert any(line.startswith("1 Q 0 timeout") for line in py), "script never exercised the timeout"


def test_heartbeats_keep_hand_enabled_and_silence_stops_it():
    clock = ManualClock()
    link = SimLink(clock=clock)
    hc = HandClient(link)
    hc.enable()
    for _ in range(40):  # 2 s of heartbeats every 50 ms
        clock.advance(50)
        hc.heartbeat()
    assert hc.query().enabled
    clock.advance(P.COMMAND_TIMEOUT_MS + 20)
    st = hc.query()
    assert not st.enabled and st.reason == "timeout"
    assert not link.sim.oe and not link.sim.pulses


# --- Hand tracking -------------------------------------------------------------------
def _rotation(rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


@pytest.mark.parametrize("seed", range(5))
def test_retarget_recovers_pose_from_landmarks(seed: int):
    rng = np.random.default_rng(100 + seed)
    truth = {}
    for j in P.JOINTS:
        if j.name in teleop.ARM_JOINTS:
            continue
        hi = min(j.hi, 70.0) if j.name.endswith("_mcp_flex") else j.hi
        truth[j.name] = float(rng.uniform(j.lo, hi))
    lm = teleop.landmarks_from_pose(truth, scale=0.004, rotation=_rotation(rng), offset=rng.normal(size=3))
    base = {"wrist_pitch": 10.0, "wrist_yaw": -5.0, "forearm_roll": 30.0}
    q = teleop.retarget(lm, base=base)
    for n, v in truth.items():
        assert q[n] == pytest.approx(v, abs=0.05), n
    for n, v in base.items():
        assert q[n] == v  # decisions A2: not observable, kept from the base pose


def test_retarget_noisy_landmarks_stay_finite_and_in_limits():
    rng = np.random.default_rng(7)
    for _ in range(10):
        lm = teleop.landmarks_from_pose(scale=0.005) + rng.normal(scale=0.0005, size=(21, 3))
        q = teleop.retarget(lm)
        assert len(q) == N
        assert all(math.isfinite(v) for v in q.values())
        assert all(j.lo <= q[j.name] <= j.hi for j in P.JOINTS)


@pytest.mark.parametrize("bad", [np.zeros((20, 3)), np.full((21, 3), np.nan), np.zeros((21, 3))])
def test_retarget_rejects_bad_frames(bad):
    with pytest.raises(ValueError):
        teleop.retarget(bad)


# --- Presets, poses, visualizer, GUI ----------------------------------------------------
def test_presets_are_clash_free_on_the_real_meshes():
    meshes = {s: trimesh.load(ROOT / "stl" / s, force="mesh") for s in {i.stl for i in K.INSTANCES}}
    link = {i.name: i.link for i in K.INSTANCES}
    mgr = trimesh.collision.CollisionManager()
    for i in K.INSTANCES:
        mgr.add_object(i.name, meshes[i.stl])
    presets = load_presets()
    assert {"open", "fist", "point", "pinch"} <= set(presets)
    for name, q in presets.items():
        for n, m in K.instance_transforms(q).items():
            mgr.set_transform(n, m)
        _, names = mgr.in_collision_internal(return_names=True)
        pairs = sorted({tuple(sorted(p)) for p in names if link[p[0]] != link[p[1]]})
        assert not pairs, f"{name}: {pairs}"


def test_pose_store_round_trip_and_limits(tmp_path: Path):
    path = tmp_path / "poses.json"
    store = PoseStore(path)
    store.save("grab", load_presets()["fist"])
    again = PoseStore(path)
    assert again.names() == ["grab"]
    assert again.get("grab")["index_mcp_flex"] == 85.0
    with pytest.raises(ValueError):
        again.save("bad", {"index_mcp_flex": 120.0})
    with pytest.raises(ValueError):
        again.save("bad", {"no_such_joint": 1.0})
    again.delete("grab")
    assert PoseStore(path).names() == []


@pytest.mark.parametrize("view", list(visualizer.VIEWS))
def test_visualizer_frames_fit_the_canvas(view: str):
    for q in load_presets().values():
        segs = visualizer.frame(q, view, 420, 640)
        assert segs and all(math.isfinite(c) for s in segs for c in s[:4])
        assert all(0 <= s[0] <= 420 and 0 <= s[2] <= 420 and 0 <= s[1] <= 640 and 0 <= s[3] <= 640 for s in segs)


def test_gui_builds_and_drives_the_simulated_hand(tmp_path: Path):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")
    from app.main import App

    root.withdraw()
    root.title("hand1 - simulated hand")
    link = SimLink()
    hc = HandClient(link)
    app = App(root, hc, link, store=PoseStore(tmp_path / "p.json"))
    app.apply(app.presets["point"])
    app.enable()
    for _ in range(5):
        root.update()
        app.tick()
    assert root.title().startswith("hand1")
    assert len(app.vars) == N
    assert app.canvas.find_withtag("hand")
    assert link.sim.enabled and link.sim.goal[K.JOINT_NAMES.index("middle_mcp_flex")] == 85.0
    assert hc.drops == 0
    app.close()
