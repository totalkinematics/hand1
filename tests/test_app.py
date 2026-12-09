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
from app.client import HandClient, HandError, LinkError, ManualClock, SerialLink, SimLink, hold_until_enter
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
        "V", "V 42", "v Ab9z0", "V " + "A" * 64, "V " + "A" * 65, "v " + "09Az" * 16, "v " + "09Az" * 16 + "x",
        "V -1", "V 1 2", "Q", "S J01 5", "E", "S J01 40", "S j02 45.5", "s index_pip_flex 100", "S J19 1",
        "S J02 abc", "S J02 0x10", "S J02 nan", "S J02 inf", "S J02 1e3", "S J02 +.5", "S J02 5.",
        "S J01 15.0000001", "S J02 90.000001", "S J01 999999.99", "S J01 -999999.99",
        "S J01 999999.96875", "S J01 999999.96874999999999",
        "S J02 -1e-45", "S J02 -1e-46", "S J02 1e-400", "S J01 1e39", "S J01 1e400",
        "X1", "", "   ", "P " + " ".join(["10"] * N), "P," + ",".join(["0"] * (N - 1)) + ",999",
        "P 15.0000001 " + " ".join(["0"] * (N - 1)), "P 999999.99 " + " ".join(["0"] * (N - 1)),
        "P 1 2 3", "P " + " ".join(["1"] * (N + 2)), "L", "C ?", "C J02 1.5", "C J02 25", "C J02 -20",
        "C J02 20.0000001", "C J02 -20.0000001", "C J02 20.000001", "C J02 999999.99", "C J02 -999999.99",
        "C S", "C R", "H", "bogus", "H" * (P.LINE_MAX_LEN + 5),
        "\x00", "S" * 300 + "\x00", "\x00" + "S" * 300, "S" * P.LINE_MAX_LEN + "\x00",
        "Q",
    ]
    for cmd in fixed:
        out.append(("C", t, cmd))
        tick()
        out.append(("O", t, ""))
    # The servo rail and the boards (H1E-05, H1E-12): a dip of two periods is ridden out and one of three stops the
    # hand; the rail's return does not re-enable it; E is refused with no rail, and while board B does not answer.
    # Review 2026-12-02, C16: a board that dips (answers, lost its setup) or stops answering while on stops the hand
    # with reason board; a redundant E that finds one gone, or the rail low, stops it too.
    rail = [("C", "E"), ("C", "P " + " ".join(["20"] * N)), ("R", "4.49"), ("T", 2), ("R", "5.5"), ("C", "Q"),
            ("R", "0"), ("T", 3), ("C", "Q"), ("R", "5.5"), ("C", "Q"), ("R", "4.2"), ("C", "E"), ("R", "5.5"),
            ("B", "1 0"), ("C", "E"), ("C", "Q"), ("B", "1 1"), ("C", "P " + " ".join(["-5"] * N)), ("C", "E"),
            ("B", "0 2"), ("T", 1), ("C", "Q"), ("C", "P " + " ".join(["5"] * N)), ("C", "E"), ("T", 2),
            ("B", "1 0"), ("T", 1), ("C", "Q"), ("B", "1 1"), ("C", "P " + " ".join(["-5"] * N)), ("C", "E"),
            ("B", "0 0"), ("C", "E"), ("C", "Q"), ("B", "0 1"), ("C", "P " + " ".join(["0"] * N)), ("C", "E"),
            ("R", "4.0"), ("C", "E"), ("C", "Q"), ("R", "5.5"), ("C", "P " + " ".join(["10"] * N)), ("C", "E"),
            ("C", "X"), ("C", "E"), ("C", "S J02 30"), ("C", "E"), ("C", "Q"), ("C", "P " + " ".join(["15"] * N)),
            ("C", "E"), ("T", 2), ("R", "nan"), ("C", "E"), ("R", "5.5"), ("C", "P " + " ".join(["0"] * N)), ("C", "E"),
            # OPUS-R20-2: NaN rail while enabled stays on for RAIL_LOW_PERIODS - 1 ticks (Q 1 none), then stops (Q 0 rail)
            ("R", "nan"), ("T", P.RAIL_LOW_PERIODS - 1), ("C", "Q"), ("C", "Q"), ("R", "5.5"),
            ("C", "P " + " ".join(["0"] * N)), ("C", "E")]  # fmt: skip
    for kind, arg in rail:
        if kind == "T":
            tick(arg)
        elif kind == "C":
            out.append(("C", t, arg))
            tick()
        else:
            out.append((kind, t, arg))
        out.append(("O", t, ""))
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
        out.append(("O", t, ""))
        if k % 60 == 59:  # long silence: the timeout must fire in both
            tick(40)
            out.append(("C", t, "Q"))
            out.append(("O", t, ""))
    return out


def _same(a: str, b: str) -> bool:
    """Exact bit-for-bit firmware <-> simulator reply and pulse parity (0 us / 0.00 diff, NEON-R7-1, CARBON-R7-3)."""
    return a == b


def _build_replay(tmp_path: Path, fw: Path = FW) -> Path:
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("no host C++ compiler")
    exe = tmp_path / f"replay_{fw.parent.name}"
    build = subprocess.run(
        [cxx, "-std=c++17", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-I", str(fw),
         str(fw / "src" / "controller.cpp"), str(fw / "src" / "kinematics.cpp"),
         str(ROOT / "tests" / "firmware_replay.cpp"), "-o", str(exe)],
        capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert build.returncode == 0, build.stderr
    return exe


def _replayed(exe: Path, script) -> list[str]:
    """One line per command and per 'O' of a script, from the compiled firmware core."""
    text = "".join(f"T {t}\n" if k == "T" else "O\n" if k == "O" else f"{k} {c}\n" if k in "RB" else f"C {t} {c}\n" for k, t, c in script)
    run = subprocess.run([str(exe)], input=text, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0
    return run.stdout.splitlines()


def _simulated(script) -> list[str]:
    """The same lines from app/sim.py."""
    sim = SimulatedHand()
    sim.begin(0)
    py = []
    for kind, t, cmd in script:
        if kind == "T":
            sim.tick(t)
        elif kind == "O":
            py.append("O " + " ".join(str(sim.pulses.get((j.board, j.channel), 0)) for j in P.JOINTS))
        elif kind == "R":
            sim.rail_v = float(cmd)
        elif kind == "B":
            board, state = cmd.split()
            sim.boards_answer[int(board)] = state != "0"
            sim.boards_reset[int(board)] = state == "2"
        else:
            ok, reply = sim.handle(cmd, t)
            if reply is not None:
                py.append(f"{int(ok)} {reply}")
    return py


def test_simulated_hand_matches_firmware_core(tmp_path: Path):
    """The same script through the compiled firmware core and through app/sim.py: every reply agrees, and so
    does the pulse on every joint's output, which is where a joint's sign shows (decisions E9)."""
    script = _script()
    fw = _replayed(_build_replay(tmp_path), script)
    py = _simulated(script)
    assert len(fw) == len(py) > 600
    bad = [(i, f, p) for i, (f, p) in enumerate(zip(fw, py)) if not _same(f, p)]
    assert not bad, bad[:5]
    assert any(line.startswith("1 Q 0 timeout") for line in py), "script never exercised the timeout"
    for said in ("1 Q 1 none", "1 Q 0 rail", "0 ERR no servo power: rail 4.20 V, needs 4.50 V", "0 ERR board B not answering",
                 "1 Q 0 board", "0 ERR board A not answering", "0 ERR no servo power: rail 4.00 V, needs 4.50 V",
                 "0 ERR send P first: after a stop E needs a new pose", "0 ERR no servo power: rail nan V, needs 4.50 V",
                 "0 ERR empty command", "0 ERR bad byte in line", "0 ERR line too long"):
        assert any(line.startswith(said) for line in py), f"script never showed {said!r}"
    pulses = [[int(v) for v in line.split()[1:]] for line in py if line.startswith("O")]
    assert len(pulses) > 300 and all(len(row) == N for row in pulses)
    live = [row for row in pulses if any(row)]
    assert len(live) > 100 and any(not any(row) for row in pulses), "the script must show outputs both live and off"
    for k, j in enumerate(P.JOINTS):  # each joint's pulse was seen on both sides of the centre, so a missing sign cannot hide
        assert min(row[k] for row in live) < 1500 < max(row[k] for row in live), j.code


def test_simulated_hand_float32_parsing_and_clamping_matches_firmware(tmp_path: Path):
    """OPUS-R4-2 & OPUS-R5-1: app/sim.py and host firmware builds must match RP2040 Pico semantics
    (correctly rounded double via strtod, subnormal-magnitude flush < 1e-30 to 0, then float32
    narrowing, (-1e6, 1e6) range check, and float32 clamp/trim comparisons)."""
    zeros_tail = " ".join(["0"] * (N - 1))
    cases = [
        # All 7 OPUS-R4-2 reproduced divergences
        ("S J01 15.0000001", "1 OK S J01 15.00"),
        ("S J02 90.000001", "1 OK S J02 90.00"),
        ("S J01 999999.99", "0 ERR bad angle"),
        ("S J01 -999999.99", "0 ERR bad angle"),
        ("C J02 20.0000001", "1 OK C J02 20.00"),
        ("C J02 999999.99", "0 ERR bad trim"),
        (f"P 15.0000001 {zeros_tail}", "1 OK P clamped=0"),
        # OPUS-R5-1 RP2040 (float)strtod + subnormal flush cases (all 5 double-rounding traps + subnormals)
        ("S J01 14.99", "1 OK S J01 14.99"),
        ("S J01 999999.96875", "0 ERR bad angle"),
        ("S J01 999999.96874999999999", "0 ERR bad angle"),
        ("S J01 -999999.96875", "0 ERR bad angle"),
        ("S J01 -999999.96874999999999", "0 ERR bad angle"),
        ("S J01 15.000000476837158203125", "1 OK S J01 15.00"),
        ("S J01 15.0000004768371582031251", "1 OK S J01 15.00"),
        ("S J02 90.0000038146972656250001", "1 OK S J02 90.00"),
        ("C J02 20.0000009536743164062501", "1 OK C J02 20.00"),
        ("S J02 -1e-30", "1 OK S J02 0.00 clamped"),
        ("S J02 -1e-31", "1 OK S J02 0.00"),
        ("S J02 -1e-45", "1 OK S J02 0.00"),
        ("S J02 -1e-46", "1 OK S J02 0.00"),
        ("S J02 1e-400", "1 OK S J02 0.00"),
        ("S J02 -1e-400", "1 OK S J02 0.00"),
        ("S J01 1e39", "0 ERR bad angle"),
        ("S J01 1e400", "0 ERR bad angle"),
        ("C J02 -20.0000001", "1 OK C J02 -20.00"),
        ("C J02 20.000001", "0 ERR trim outside +/-20.00"),
        ("C J02 -999999.99", "0 ERR bad trim"),
        (f"P 999999.99 {zeros_tail}", "0 ERR bad angle for J01"),
    ]
    script = [("C", 0, cmd) for cmd, _ in cases]
    fw = _replayed(_build_replay(tmp_path), script)
    py = _simulated(script)
    assert len(fw) == len(py) == len(cases)
    for (cmd, want), f, p in zip(cases, fw, py):
        assert f == want, f"firmware reply for {cmd!r}: got {f!r}, expected {want!r}"
        assert p == f, f"sim vs firmware divergence for {cmd!r}: sim={p!r}, fw={f!r}"

    # HandClient.set_joint(name, 999999.99) must raise HandError on SimLink just as firmware returns ERR bad angle.
    hc = HandClient(SimLink(clock=ManualClock()))
    with pytest.raises(HandError, match="ERR bad angle"):
        hc.set_joint("index_mcp_abd", 999999.99)


def test_simulated_hand_ascii_only_parsing_matches_firmware(tmp_path: Path):
    """NEON-R5-2: app/sim.py regexes and command/subcommand uppercasing must be strictly ASCII-only
    so non-ASCII digits and Unicode case-foldings ('ſ' -> 'S') are rejected identically to firmware C++."""
    cases = [
        ("\u017f J01 5", "0 ERR unknown command"),                  # 'ſ' (2-byte UTF-8) != 'S'
        ("C \u017f", "0 ERR unknown command or wrong arguments"),   # 'C ſ' must NOT trigger C S save
        ("S J\u0661 5", "0 ERR unknown joint"),                     # Arabic-Indic digit 1
        ("S J01 \u0665", "0 ERR bad angle"),                        # Arabic-Indic digit 5
        ("S J\u0660\u0661 5", "0 ERR unknown joint"),               # Arabic-Indic digits 01
        ("S J01 \u0663", "0 ERR bad angle"),                        # Arabic-Indic digit 3
        ("C J02 \u0661", "0 ERR bad trim"),                         # Arabic-Indic digit 1 trim
        ("V \u0661", "0 ERR unknown command or wrong arguments"),   # non-ASCII sync tag
        ("V \u017f", "0 ERR unknown command or wrong arguments"),   # non-ASCII sync tag
        ("\u00e9", "0 ERR unknown command"),                        # single non-ASCII char cmd
        ("S J01\u00a05", "0 ERR unknown command or wrong arguments"),  # NBSP is not a separator
    ]
    script = [("C", 0, cmd) for cmd, _ in cases]
    fw = _replayed(_build_replay(tmp_path), script)
    py = _simulated(script)
    assert len(fw) == len(py) == len(cases)
    for (cmd, want), f, p in zip(cases, fw, py):
        assert f == want, f"firmware reply for {cmd!r}: got {f!r}, expected {want!r}"
        assert p == f, f"sim vs firmware divergence for {cmd!r}: sim={p!r}, fw={f!r}"
    # Confirm 'C ſ' never mutates saved_trims in SimulatedHand
    sim = SimulatedHand()
    sim.begin(0)
    assert sim.handle("C \u017f", 0) == (False, "ERR unknown command or wrong arguments")
    assert sim.saved_trims is None


def test_simulated_hand_float32_slew_and_pulses_match_firmware_exactly(tmp_path: Path):
    """OPUS-R6-1 & CARBON-R6-1: SimulatedHand tick()/approach()/servo_deg()/pulse_us() must use
    IEEE-754 float32 arithmetic matching controller.cpp and kinematics.cpp so pulses match 0 us
    across full-range sweeps with pending trims and boundary static points."""
    exe = _build_replay(tmp_path)

    # 1. Carbon static 1 us boundary (C J01 5.4 + P 1.95 ...) + Carbon J02 25.2 sweep with pending trim
    # 2. Opus full +-45 deg J16 (wrist_pitch) sweep in both directions with pending trim
    # 3. Every single joint swept from lo -> hi -> lo with a pending trim
    script: list[tuple[str, int, str]] = [("C", 0, "E")]
    t = 0

    def step(n: int = 1) -> None:
        nonlocal t
        for _ in range(n):
            t += P.CONTROL_PERIOD_MS
            script.append(("T", t, ""))
            script.append(("O", 0, ""))
            if t % 200 == 0:
                script.append(("C", t, "H"))

    # Case 1: static boundary
    script += [("C", t, "C J01 5.4"), ("C", t, f"P 1.95 {' '.join(['0'] * (N - 1))}")]
    step(20)
    # Case 2: J02 25.2 deg with pending trim
    script += [("C", t, "C J02 10"), ("C", t, "S J02 25.2")]
    step(15)
    # Case 3: J16 +-45 deg both directions with pending trim
    script += [("C", t, "S J16 -45"), ("C", t, "C J16 12")]
    step(20)
    script += [("C", t, "S J16 45"), ("C", t, "C J16 -12")]
    step(35)
    script += [("C", t, "S J16 -45"), ("C", t, "C J16 12")]
    step(35)
    # Case 4: every joint lo -> hi with pending trim
    for j in P.JOINTS:
        script += [("C", t, f"S {j.code} {j.lo}"), ("C", t, f"C {j.code} 8.5")]
        step(15)
        script += [("C", t, f"S {j.code} {j.hi}"), ("C", t, f"C {j.code} -8.5")]
        step(35)

    fw = _replayed(exe, script)
    py = _simulated(script)
    assert py == fw, next(
        (f"first diff at idx {i}: sim={p!r} != fw={f!r}" for i, (p, f) in enumerate(zip(py, fw, strict=True)) if p != f),
        "length mismatch",
    )


def test_simulated_hand_uint32_wraparound_matches_firmware(tmp_path: Path):
    """CARBON-R9-2: SimulatedHand must use modular uint32_t timestamp arithmetic matching
    controller.cpp so the 300 ms command timeout, slew dt_ms, and Q 'since' field work identically
    across RP2040 millis() wraparound (4294967286 -> 10 -> 500)."""
    exe = _build_replay(tmp_path)
    t0 = 4294967286  # 2**32 - 10
    zeros = " ".join(["0"] * N)
    script = [
        ("T", t0, ""),
        ("C", t0, f"P {zeros}"),
        ("C", t0, "E"),
        ("C", t0, "S J02 90"),
        ("T", 10, ""),
        ("C", 10, "Q"),
        ("O", 10, ""),
        ("T", 500, ""),
        ("C", 500, "Q"),
        ("O", 500, ""),
        # Also verify handle()-side timeout across wraparound before tick() arrives
        ("T", 0xFFFFFFFC, ""),
        ("C", 0xFFFFFFFC, f"P {zeros}"),
        ("C", 0xFFFFFFFC, "E"),
        ("C", 0xFFFFFFFC, "S J02 45"),
        ("T", 0, ""),
        ("C", 0, "Q"),
        ("C", 305, "H"),
        ("C", 305, "Q"),
        ("O", 305, ""),
    ]
    fw = _replayed(exe, script)
    py = _simulated(script)
    assert py == fw, next(
        (f"first diff at idx {i}: sim={p!r} != fw={f!r}" for i, (p, f) in enumerate(zip(py, fw, strict=True)) if p != f),
        "length mismatch",
    )
    assert any(line.startswith("1 Q 1 none 20 0.00 7.20 ") for line in py), py
    assert any(line.startswith("1 Q 0 timeout 510 0.00 7.20 ") for line in py), py
    assert any(line == "O " + " ".join(["0"] * N) for line in py), py

    # SimLink + HandClient across wraparound: query() must parse non-negative since_ms and observe timeout.
    clock = ManualClock(t0)
    link = SimLink(clock=clock)
    hc = HandClient(link)
    hc.enable()
    hc.set_joint("index_mcp_flex", 90.0)
    clock.advance(20)  # wraps uint32_t to 10
    st1 = hc.query()
    assert st1.enabled and st1.reason == "none" and st1.since_ms == 20
    assert st1.targets["index_mcp_flex"] == pytest.approx(7.2, abs=0.01)
    clock.advance(490)  # 510 ms since last cmd -> timeout
    st2 = hc.query()
    assert not st2.enabled and st2.reason == "timeout" and st2.since_ms == 510 and not link.sim.pulses


def test_empty_line_silent_in_replay_sim_and_links_matching_firmware_ino(tmp_path: Path):
    """OPUS-R5-2: firmware.ino ignores empty lines (LineReader::NONE -> no reply) while replying
    'ERR empty command' to whitespace-only lines (LineReader::LINE). firmware_replay.cpp,
    SimulatedHand, SimLink, and SerialLink must agree 100%, and HandClient.request('') raises ValueError."""
    script = [("C", 0, ""), ("C", 0, "   "), ("C", 0, "V")]
    want = ["0 ERR empty command", f"1 V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION}"]
    fw = _replayed(_build_replay(tmp_path), script)
    py = _simulated(script)
    assert fw == want, f"firmware_replay mismatch on empty/spaces lines: {fw!r}"
    assert py == want, f"SimulatedHand mismatch on empty/spaces lines: {py!r}"

    sim = SimulatedHand()
    sim.begin(0)
    assert sim.handle("", 0) == (False, None)
    assert sim.handle("   ", 0) == (False, "ERR empty command")

    sim_link = SimLink(clock=ManualClock())
    with pytest.raises(LinkError, match="no reply"):
        sim_link.request("")
    assert sim_link.request("   ") == "ERR empty command"

    # SerialLink over an exact firmware LineReader behaves identically to SimLink on "" and "   "
    class ExactBlankPort:
        def __init__(self) -> None:
            self.sim = SimulatedHand()
            self.sim.begin(0)
            self.rx: list[bytes] = []
            self.timeout = 0.05

        def reset_input_buffer(self) -> None:
            self.rx.clear()

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            for raw_line in data.splitlines():
                _, rep = self.sim.handle(raw_line.decode("ascii"), 0)
                if rep is not None:
                    self.rx.append((rep + "\r\n").encode("ascii"))
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            return self.rx.pop(0) if self.rx else b""

    ser_link = _make_serial_link(ExactBlankPort())
    with pytest.raises(LinkError, match="no reply"):
        ser_link.request("")
    assert ser_link.request("   ") == "ERR empty command"

    # HandClient.request("") rejects empty lines up front on both SimLink and SerialLink without counting a drop
    for link in (sim_link, ser_link):
        hc = HandClient(link)
        with pytest.raises(ValueError, match="not a single ASCII command line"):
            hc.request("")
        assert hc.drops == 0
        assert hc.request("   ") == "ERR empty command"


def test_firmware_for_servos_that_turn_the_other_way_only_mirrors_their_pulses(tmp_path: Path, monkeypatch):
    """Build the firmware core from a config.h generated for MG90S that turn the other way for a longer pulse.
    Every reply is the same, byte for byte: the targets, the slew limit and the open-loop estimate do not see
    a sign. Each MG90S joint's pulse mirrors about the centre and no MG996R joint's moves. The simulator, which
    reads the same constant, agrees with that firmware too, and the host unit tests pass on it."""
    import importlib.util

    script = _script()
    normal = _replayed(_build_replay(tmp_path), script)
    spec = importlib.util.spec_from_file_location("hand1_gen_config", FW / "gen_config.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    monkeypatch.setitem(P.SERVO_PULSE_TURN, "MG90S", -P.SERVO_PULSE_TURN["MG90S"])
    other = tmp_path / "other" / "firmware"
    shutil.copytree(FW / "src", other / "src")
    (other / "config.h").write_text(gen.render())
    assert (other / "config.h").read_text() != (FW / "config.h").read_text()
    flipped = _replayed(_build_replay(tmp_path, other), script)
    assert len(flipped) == len(normal)
    mirrored = 0
    for a, b in zip(normal, flipped):
        if not a.startswith("O"):
            assert a == b, "a reply changed with a sign: it reached the targets, the slew limit or the estimate"
            continue
        for j, x, y in zip(P.JOINTS, map(int, a.split()[1:]), map(int, b.split()[1:])):
            if j.servo == "MG90S" and x:
                assert abs(x + y - 3000) <= 1, f"{j.code}: {x} and {y} do not mirror about 1500"
                mirrored += x != y
            else:
                assert x == y, j.code
    assert mirrored > 1000
    py = _simulated(script)  # under the same constant
    bad = [(i, f, p) for i, (f, p) in enumerate(zip(flipped, py)) if not _same(f, p)]
    assert not bad, bad[:5]
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    exe = tmp_path / "host_other"
    build = subprocess.run(
        [cxx, "-std=c++17", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-I", str(other),
         str(other / "src" / "controller.cpp"), str(other / "src" / "kinematics.cpp"),
         str(ROOT / "tests" / "firmware_host_test.cpp"), "-o", str(exe)],
        capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0 and " 0 failures" in run.stdout, run.stdout


def test_enable_goes_to_the_pose_sent_while_stopped_and_a_lost_rail_stops_the_hand():
    """H1E-05: the simulated hand, like the firmware, takes a pose sent while it is stopped with its usual reply and goes
    straight to it on E. A rail lost for three control periods stops it with reason rail, and E is refused until the
    rail is back. Review 2026-12-02, C17: after any stop, E is refused until a new pose has been sent."""
    clock = ManualClock()
    link = SimLink(clock=clock)
    hc = HandClient(link)
    fist = load_presets()["fist"]
    hc.set_pose(fist)
    hc.enable()
    hc.stop()
    with pytest.raises(HandError, match="send P first"):
        hc.enable()  # E alone would drive every servo back into the fist, unslewed
    assert not link.sim.enabled and not link.sim.oe
    assert hc.set_pose(K.HOME) == 0  # accepted while stopped: OK P clamped=0
    hc.enable()
    assert link.sim.target == link.sim.goal == [K.HOME[n] for n in K.JOINT_NAMES]
    link.sim.rail_v = 0.0
    clock.advance(3 * P.CONTROL_PERIOD_MS)
    st = hc.query()
    assert not st.enabled and st.reason == "rail" and not link.sim.oe
    with pytest.raises(HandError, match="no servo power"):
        hc.enable()
    link.sim.rail_v = P.SERVO_BUS_V
    with pytest.raises(HandError, match="send P first"):
        hc.enable()
    hc.set_pose(K.HOME)
    hc.enable()
    assert hc.query().enabled


class _LatePort:
    """A serial port whose reply to the first command arrives just after the client has given up on it."""

    def __init__(self) -> None:
        self.inbox: list[bytes] = []
        self.pending: list[bytes] = []
        self.late = True
        self.timeout = 0.05

    def write(self, data: bytes) -> None:
        for raw_ln in data.splitlines():
            if b"\x00" in raw_ln:
                self.pending.append(b"ERR bad byte in line\r\n")
            elif raw_ln.startswith(b"V "):
                seq = raw_ln.split(b" ", 1)[1]
                self.pending.append(f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} ".encode("ascii") + seq + b"\r\n")
            elif raw_ln:
                self.pending.append(b"OK " + raw_ln.strip() + b"\r\n")

    def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
        if self.late:  # the timeout passes, then the reply turns up
            self.late = False
            self.inbox.extend(self.pending)
            self.pending.clear()
            return b""
        if self.pending:
            self.inbox.extend(self.pending)
            self.pending.clear()
        return self.inbox.pop(0) if self.inbox else b""

    def reset_input_buffer(self) -> None:
        self.inbox.clear()

    def reset_output_buffer(self) -> None:
        pass


def _make_serial_link(port: object) -> SerialLink:
    import contextlib
    import unittest.mock as mock

    import serial

    reset_cm = (
        mock.patch.object(port, "reset_input_buffer", lambda: None)
        if hasattr(port, "reset_input_buffer")
        else contextlib.nullcontext()
    )
    with mock.patch.object(serial, "Serial", lambda *_a, **_kw: port), mock.patch("time.sleep"), reset_cm:
        link = SerialLink("/dev/null", timeout_s=0.05)
    link._dirty_tx = False
    link._sync_seq = 0
    return link


def test_a_late_reply_does_not_answer_the_next_command():
    """H1E-13: after a command times out, its reply must not be read as the reply to every command after it."""
    link = _make_serial_link(_LatePort())
    with pytest.raises(LinkError):
        link.request("H")
    assert [link.request(c) for c in ("E", "X", "H")] == ["OK E", "OK X", "OK H"]


def test_a_reply_cut_short_by_the_timeout_is_a_comm_drop():
    class Cut(_LatePort):
        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            return b"Q 1 no"

    link = _make_serial_link(Cut())
    with pytest.raises(LinkError):
        link.request("Q")
    assert link._dirty_tx is True


def test_in_flight_late_err_after_read_timeout_cannot_fake_enable_refusal(monkeypatch):
    """OPUS-R11-1: a late ERR reply still in flight after a read timeout must arm V-tag resync
    so it can never answer a subsequent E as an explicit refusal (skipping X in hold_until_enter)."""

    class InFlightFifoPort:
        """FIFO port where a command's reply arrives only AFTER the next write (past reset_input_buffer)."""

        def __init__(self) -> None:
            self.sim = SimulatedHand()
            self.sim.begin(0)
            self.sim.handle("P " + " ".join(f"{j.home:.2f}" for j in P.JOINTS), 0)
            self.timeout = 0.05
            self.writes: list[bytes] = []
            self.rx_ready: list[bytes] = []
            self.in_flight: list[bytes] = []
            self.delay_first = True

        def reset_input_buffer(self) -> None:
            self.rx_ready.clear()

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            for raw_ln in data.splitlines():
                _, rep = self.sim.handle(raw_ln.decode("ascii"), 0)
                if rep is not None:
                    self.in_flight.append((rep + "\r\n").encode("ascii"))
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            if self.delay_first:
                self.delay_first = False
                return b""  # read timeout while 'ERR unknown joint\r\n' is still in flight
            if self.rx_ready:
                return self.rx_ready.pop(0)
            if self.in_flight:
                return self.in_flight.pop(0)
            return b""

    port = InFlightFifoPort()
    link = _make_serial_link(port)
    hc = HandClient(link)

    with pytest.raises(LinkError):
        hc.request("S J99 1")
    assert link._dirty_tx is True, "read timeout must arm _dirty_tx for V-tag resync"
    assert port.in_flight == [b"ERR unknown joint\r\n"]

    monkeypatch.setattr("builtins.input", lambda _prompt: "")
    hold_until_enter(hc, "measure")
    assert port.writes[1].startswith(b"\x00\nV 1\n"), f"expected V-tag resync before E, got {port.writes}"
    assert port.writes[2] == b"E\n"
    assert port.sim.enabled and port.sim.oe
    assert port.in_flight == []


def test_hold_until_enter_keeps_the_hand_enabled_until_enter(monkeypatch):
    """H1E-09: calibration's measure and crimp steps hold the hand enabled for as long as the builder takes, here three
    command timeouts, then let it time out once Enter is pressed."""
    import time

    link = SimLink()  # the real clock: the heartbeat thread has to beat the firmware's timeout
    hc = HandClient(link)
    hc.set_pose(load_presets()["point"])
    monkeypatch.setattr("builtins.input", lambda _prompt: time.sleep(3 * P.COMMAND_TIMEOUT_MS / 1000))
    hold_until_enter(hc, "measure, then press Enter")
    st = hc.query()
    assert st.enabled and st.reason == "none"
    time.sleep(2 * P.COMMAND_TIMEOUT_MS / 1000)
    assert hc.query().reason == "timeout"


def test_hold_until_enter_says_when_the_heartbeat_failed(monkeypatch, capsys):
    import time

    class Dropping(HandClient):
        def heartbeat(self) -> None:
            raise LinkError("no reply to 'H'")

    hc = Dropping(SimLink())
    monkeypatch.setattr("builtins.input", lambda _prompt: time.sleep(0.2))
    with pytest.raises(LinkError):
        hold_until_enter(hc, "measure")
    assert "the joint is limp" in capsys.readouterr().out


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
    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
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
    try:
        app.apply(app.presets["point"])
        app.enable()  # sends the sliders, then E: the hand goes straight there (H1E-05)
        assert link.sim.enabled and link.sim.target == link.sim.goal
        assert "Enable moved the hand at full servo speed to the slider pose" in app.status.get()
        assert "Estimate, not measured" in str(app.estimate_label.cget("text"))
        for _ in range(5):
            root.update()
            app.tick()
        assert root.title().startswith("hand1")
        assert len(app.vars) == N
        assert app.canvas.find_withtag("hand")
        assert link.sim.enabled and link.sim.goal[K.JOINT_NAMES.index("middle_mcp_flex")] == 85.0
        assert hc.drops == 0
        # CH-1: after a stop the sliders are back at the open pose, so the next Enable opens the hand, never re-grasps
        app.stop()
        assert app.pose == K.HOME and "open pose" in app.status.get()
        app.tick()
        app.enable()
        assert link.sim.enabled and link.sim.goal[K.JOINT_NAMES.index("middle_mcp_flex")] == K.HOME["middle_mcp_flex"]
        # the same when the hand stops itself: the app sees enabled go false in a status query
        app.apply(app.presets["fist"])
        app.was_enabled, app.last_query = True, 0
        hc.stop()
        app.tick()
        assert app.pose == K.HOME and "open pose" in app.status.get()
    finally:
        app.close()
        del root


# --- Review 2026-12-02, C18: the app's stop paths ----------------------------------------------
def _gui(tmp_path: Path, link):
    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")
    from app.main import App

    root.withdraw()
    hc = HandClient(link)
    return root, hc, App(root, hc, link, store=PoseStore(tmp_path / "p.json"))


class _RecordingLink(SimLink):
    """A simulated link that records every command line and can drop chosen commands as comm failures."""

    def __init__(self, clock) -> None:
        super().__init__(clock=clock)
        self.sent: list[str] = []
        self.drop: set[str] = set()

    def request(self, line: str) -> str:
        self.sent.append(line)
        if line.split()[0] in self.drop:
            raise LinkError(f"no reply to {line!r}")
        return super().request(line)


def test_tracked_pose_waits_for_enable_and_a_stop_drops_it(tmp_path: Path):
    """C18: a webcam frame from before a stop must not put the grasp back on the sliders, or Enable would drive the hand
    into it at full speed. Tracking moves the sliders only while the outputs are on."""
    _root, _hc, app = _gui(tmp_path, SimLink(clock=ManualClock()))
    fist = K.clamp(load_presets()["fist"])
    app.teleop_pose = dict(fist)  # a frame arrives before Enable: the sliders stay put
    app.tick()
    assert app.pose == K.HOME
    app.enable()
    app.teleop_pose = dict(fist)
    app.tick()
    assert app.pose == fist  # outputs on: tracking drives the sliders
    app.teleop_pose = dict(fist)  # a frame queued just before STOP
    app.stop()
    app.tick()
    assert app.pose == K.HOME and app.teleop_pose is None
    app.close()


def test_a_stop_reported_before_the_first_status_query_still_opens_the_sliders(tmp_path: Path):
    """C18: Enable marks the outputs on at once. A rail or timeout stop inside the first 200 ms used to leave the sliders
    on the grasp, so the next Enable went straight back into it."""
    _root, hc, app = _gui(tmp_path, SimLink(clock=ManualClock()))
    app.apply(app.presets["fist"])
    app.enable()
    assert app.was_enabled
    hc.stop()  # the hand stops itself before the app's first query
    app.last_query = 0
    app.tick()
    assert app.pose == K.HOME and "open pose" in app.status.get()
    app.close()


def test_a_stop_that_did_not_get_through_sends_nothing_that_keeps_the_hand_on(tmp_path: Path):
    """C18: if X is lost, the app retries X and sends no P and no H, so the firmware's 300 ms timeout turns the outputs
    off; before, the next tick sent P (the open pose) and then H every 50 ms and kept a jammed hand powered."""
    clock = ManualClock()
    link = _RecordingLink(clock)
    _root, _hc, app = _gui(tmp_path, link)
    app.apply(app.presets["fist"])
    app.enable()
    link.drop.add("X")
    app.stop()
    assert app.stop_pending and "STOP not confirmed" in app.status.get()
    start = len(link.sent)
    for _ in range(4):  # 200 ms of ticks
        clock.advance(50)
        app.tick()
    after = [ln.split()[0] for ln in link.sent[start:]]
    assert "X" in after and not {"P", "H", "E"} & set(after), after
    assert link.sim.enabled  # the X never arrived
    for _ in range(3):  # past the timeout: the firmware stops itself, and the next query sees it
        clock.advance(50)
        app.last_query = 0
        app.tick()
    assert not link.sim.enabled and link.sim.reason == "timeout" and not app.stop_pending
    link.drop.clear()
    app.tick()
    assert link.sim.goal == [K.HOME[n] for n in K.JOINT_NAMES]  # the open pose goes out once the stop is settled
    app.close()


def test_a_stop_retried_through_stays_a_stop_and_enable_waits_for_it(tmp_path: Path):
    """Neon re-check 2026-12-02, hand1-code-3 F1-F4. A query while X was lost marked the outputs on, and the X that then
    got through left them marked on: the next tick put a tracked grasp back on the sliders and sent it. Enable sent P
    and E while a STOP was still unconfirmed, and P feeds the hand's timeout. A failed query replaced the STOP warning.
    And a P that did not get through is sent again."""
    clock = ManualClock()
    link = _RecordingLink(clock)
    _root, _hc, app = _gui(tmp_path, link)
    fist = K.clamp(app.presets["fist"])
    app.enable()
    link.drop.add("X")
    app.stop()
    assert app.stop_pending
    app.enable()  # refused while the stop is unconfirmed: nothing sent
    assert "STOP not confirmed" in app.status.get() and link.sim.enabled and app.stop_pending
    start = len(link.sent)
    assert link.sent[start - 1].split()[0] == "X"
    link.drop.add("Q")
    clock.advance(50)
    app.last_query = 0
    app.tick()
    assert "STOP not confirmed" in app.status.get()  # the failed query did not replace it
    link.drop.discard("Q")
    clock.advance(50)
    app.last_query = 0
    app.tick()  # Q: still on
    assert link.sim.enabled and "STOP not confirmed" in app.status.get() and not app.was_enabled
    link.drop.clear()
    app.teleop_pose = dict(fist)
    clock.advance(50)
    app.tick()  # X gets through
    assert not app.stop_pending and not link.sim.enabled
    app.teleop_pose = dict(fist)
    clock.advance(50)
    app.tick()
    assert app.pose == K.HOME and link.sim.goal == [K.HOME[n] for n in K.JOINT_NAMES]
    # a P that is lost stays dirty and goes again on the next tick
    app.enable()
    link.drop.add("P")
    app.apply(fist)
    clock.advance(50)
    app.tick()
    assert app.dirty
    link.drop.clear()
    clock.advance(50)
    app.tick()
    assert not app.dirty and link.sim.goal == [fist[n] for n in K.JOINT_NAMES]
    app.close()


def test_a_lost_enable_counts_as_on_and_a_lost_command_skips_the_query(tmp_path: Path):
    """Neon re-check 2026-12-02, hand1-code-6 F3, for hand1-code-3 F2 and hand1-code-5 F1. An E whose reply is lost may
    have reached the hand, so the app counts the outputs on and the next query that finds them off opens the sliders.
    A tick whose P or H was lost sends no Q, so two lost replies in a row cannot hold the next command past the hand's
    timeout."""
    clock = ManualClock()
    link = _RecordingLink(clock)
    _root, _hc, app = _gui(tmp_path, link)
    fist = K.clamp(app.presets["fist"])
    app.apply(fist)
    link.drop.add("E")
    app.enable()
    assert app.was_enabled and not link.sim.enabled
    link.drop.clear()
    clock.advance(50)
    app.last_query = 0
    app.tick()  # Q finds the outputs off: the stop opens the sliders
    assert app.pose == K.HOME and not app.was_enabled
    app.enable()
    clock.advance(50)
    app.tick()
    assert link.sim.enabled and not app.dirty
    for lost in ("H", "P"):
        link.drop = {lost}
        if lost == "P":
            app.apply(fist)
        start = len(link.sent)
        clock.advance(50)
        app.last_query = 0
        app.tick()
        after = [ln.split()[0] for ln in link.sent[start:]]
        assert lost in after and "Q" not in after, (lost, after)
    app.close()

def test_ctrl_c_out_of_the_window_sends_the_stop(monkeypatch):
    """Neon re-check 2026-12-02, hand1-code-5 F2: only the window's close button sent X; Ctrl-C in the terminal closed
    the port with the outputs on until the hand's timeout."""
    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")
    probe.destroy()
    del probe

    import app.main as M

    hc = HandClient(SimLink(clock=ManualClock()))
    hc.set_pose(K.HOME)
    hc.enable()

    def interrupt(self, n=0):
        raise KeyboardInterrupt

    monkeypatch.setattr(tk.Tk, "mainloop", interrupt)
    with pytest.raises(KeyboardInterrupt):
        M.run_gui(hc, hc.link, "test")
    st = hc.query()
    assert not st.enabled and st.reason == "host"


def test_a_failed_tick_is_rescheduled(tmp_path: Path):
    """C18: an error inside one tick must not end the heartbeat, the status queries or the STOP retries."""
    root, _hc, app = _gui(tmp_path, SimLink(clock=ManualClock()))
    try:
        root.tk.call("after", "cancel", *root.tk.splitlist(root.tk.call("after", "info")))

        def boom() -> None:
            raise RuntimeError("bad frame")

        app.step = boom
        with pytest.raises(RuntimeError):
            app.tick()
        assert root.tk.splitlist(root.tk.call("after", "info")), "tick did not reschedule itself"
    finally:
        app.close()
        del root


def test_serial_and_parse_errors_are_link_and_hand_errors():
    """C18: a pulled cable raises serial.SerialException (an OSError) and a garbled reply used to raise IndexError or
    ValueError; both now reach the app as LinkError or HandError, which it shows instead of dying."""

    class Gone(_LatePort):
        def write(self, data: bytes) -> None:
            raise OSError("device disconnected")

    link = _make_serial_link(Gone())
    with pytest.raises(LinkError, match="disconnected"):
        link.request("H")

    class Replies:
        def __init__(self, reply: str) -> None:
            self.reply = reply

        def request(self, line: str) -> str:
            return self.reply

    with pytest.raises(HandError):
        HandClient(Replies("OK H")).set_pose(K.HOME)  # a late heartbeat reply answering P
    with pytest.raises(HandError):
        HandClient(Replies("OK P clamped=x")).set_pose(K.HOME)
    with pytest.raises(HandError):
        HandClient(Replies("OK X")).enable()  # the reply to another command
    q = "Q 1 none 1x" + " 0.00" * N + " |" + " 0.00" * N
    with pytest.raises(HandError):
        HandClient(Replies(q)).query()
    with pytest.raises(HandError):
        HandClient(Replies("L J01 index_mcp_abd -15.00 15.0x 0.00")).limits()


def test_hold_until_enter_reports_any_heartbeat_failure(monkeypatch, capsys):
    """C18: a heartbeat that fails with an error other than LinkError or HandError used to end the thread silently, and
    a joint measured limp was taken for one held."""
    import time

    class Broken(HandClient):
        def heartbeat(self) -> None:
            raise OSError("port closed")

    hc = Broken(SimLink())
    monkeypatch.setattr("builtins.input", lambda _prompt: time.sleep(0.2))
    with pytest.raises(OSError):
        hold_until_enter(hc, "measure")
    assert "the joint is limp" in capsys.readouterr().out


# --- Review 2026-12-02, M18: the serial link and hand tracking ----------------------------------
def test_serial_waits_fit_inside_the_firmware_timeout(monkeypatch):
    """M18: a lost reply used to hold the Tk thread 0.5 s, past the 300 ms timeout, and a write had no limit at all.
    Now a tick that loses its command skips its status query, so two lost replies still fit inside the timeout, and only C S, which erases
    flash, waits longer."""
    import serial

    from app.client import SAVE_TIMEOUT_S

    made = {}

    class Port(_LatePort):
        def __init__(self, port, baud, **kw) -> None:
            super().__init__()
            self.late = False
            self.timeout = kw["timeout"]
            self.waits: list[float] = []
            made.update(kw)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            self.waits.append(self.timeout)
            return super().read_until(expected, size)

    monkeypatch.setattr(serial, "Serial", Port)
    monkeypatch.setattr("time.sleep", lambda s: None)
    link = SerialLink("/dev/null")
    assert made["write_timeout"] is not None and made["write_timeout"] <= made["timeout"]
    # a tick's wait, a lost command, the next tick's wait and its command, with room to spare (hand1-code-5 F1)
    from app.main import HEARTBEAT_MS
    assert 2 * HEARTBEAT_MS + 2 * made["timeout"] * 1000 <= 2 * P.COMMAND_TIMEOUT_MS / 3
    hc = HandClient(link)
    hc.heartbeat()
    hc.save_trims()
    hc.heartbeat()
    # First request runs startup \x00 + V 1 resync (2 bounded reads <= timeout) before H, C S, H (NEON-R15-1 / OPUS-1).
    assert len(link.ser.waits) == 5
    assert link.ser.waits[0] == made["timeout"]
    assert 0.0 < link.ser.waits[1] <= made["timeout"]
    assert link.ser.waits[2:] == [made["timeout"], SAVE_TIMEOUT_S, made["timeout"]]


def test_a_command_with_a_line_end_in_it_is_refused():
    """M18: a name or line holding a line end used to go out as two commands and leave every later reply one behind."""
    link = _RecordingLink(ManualClock())
    hc = HandClient(link)
    for bad in ("index_mcp_flex\nX", "J02\rE", "J02 é"):
        with pytest.raises(ValueError):
            hc.set_joint(bad, 10.0)
    assert link.sent == []


def test_hand_tracking_uses_metric_landmarks_and_takes_either_hand():
    """M18: the image landmarks are fractions of the frame's width and height; the world landmarks are metres. MediaPipe
    names hands as if the frame were mirrored: on a webcam its "Left" is the operator's right hand, and its "Right" (the
    left hand) is mirrored into a right hand."""
    from types import SimpleNamespace as NS

    rng = np.random.default_rng(11)
    truth = {"index_mcp_flex": 40.0, "middle_pip_flex": 60.0, "ring_mcp_abd": -8.0, "thumb_cmc_rot": 50.0, "thumb_mcp_flex": 30.0}
    world = teleop.landmarks_from_pose(truth, scale=0.001, rotation=_rotation(rng))  # metres
    image = np.c_[world[:, 0] * 2.0 + 0.5, world[:, 1] * 3.5 + 0.5, world[:, 2]]  # stretched, as on a 16:9 frame

    def result(points, label):
        hand = lambda pts: NS(landmark=[NS(x=float(a), y=float(b), z=float(c)) for a, b, c in pts])  # noqa: E731
        return NS(multi_hand_landmarks=[hand(image)], multi_hand_world_landmarks=[hand(points)],
                  multi_handedness=[NS(classification=[NS(label=label)])])  # fmt: skip

    right = teleop.hand_from_result(result(world, "Left"))
    assert np.allclose(right, world)
    left = teleop.hand_from_result(result(world * [-1.0, 1.0, 1.0], "Right"))
    assert np.allclose(left, world)
    for pts in (right, left):
        q = teleop.retarget(pts)
        for n, v in truth.items():
            assert q[n] == pytest.approx(v, abs=0.05), n
    assert teleop.hand_from_result(NS(multi_hand_world_landmarks=None, multi_handedness=None)) is None


def test_an_abduction_the_camera_cannot_see_keeps_the_sliders_value():
    """M18: past about 78 degrees of MCP flex a finger's abduction cannot be read from the landmarks. It used to snap to
    0, a sideways jump of up to 20 degrees as the finger closed; it now keeps the base pose's value."""
    truth = {"index_mcp_flex": 85.0, "index_mcp_abd": 10.0, "middle_mcp_flex": 30.0, "middle_mcp_abd": 5.0}
    lm = teleop.landmarks_from_pose(truth, scale=0.004)
    q = teleop.retarget(lm, base={"index_mcp_abd": 10.0, "middle_mcp_abd": -7.0})
    assert q["index_mcp_abd"] == 10.0  # unobservable: the base pose's value
    assert q["middle_mcp_abd"] == pytest.approx(5.0, abs=0.05)  # observable: the camera wins


def test_the_stop_note_goes_once_the_operator_picks_another_pose(tmp_path: Path):
    """hand1 minor: "the stop put the sliders back at the open pose" stayed on the status line after a slider move or a
    preset had moved them off it."""
    from app.main import STOP_NOTE

    _root, _hc, app = _gui(tmp_path, SimLink(clock=ManualClock()))
    app.enable()
    app.stop()
    assert app.note == STOP_NOTE and app.pose == K.HOME
    app.on_slider("index_mcp_flex", 30.0)
    assert app.note != STOP_NOTE
    app.stop()
    assert app.note == STOP_NOTE
    app.apply(app.presets["fist"])
    assert app.note != STOP_NOTE
    app.close()


def test_save_pose_keeps_the_pose_from_when_save_was_pressed_and_ignores_a_blank_name(tmp_path: Path):
    """hand1 minors: a blank name raised out of the Tk callback, and a pose saved while sliders moved during
    the name prompt was the pose at OK, not the one on screen when Save was pressed."""
    _root, _hc, app = _gui(tmp_path, SimLink(clock=ManualClock()))
    fist = K.clamp(app.presets["fist"])
    app.apply(fist)

    app.save_pose()
    app.pose = dict(K.HOME)  # pose mutates while the inline save prompt is open
    app._save_var.set("  grip  ")
    app.commit_save_pose()
    assert app.store.get("grip") == {k: round(v, 2) for k, v in fist.items()}
    app.save_pose()
    app._save_var.set("   ")
    app.commit_save_pose()  # nothing saved, nothing raised
    assert app.store.names() == ["grip"]
    app.close()


@pytest.mark.parametrize("text", ["[1, 2]", '{"wave": 5}', '{"wave": [1, 2]}', '{"wave": {"index_mcp_flex": 1',
                                  '{"wave": null}', '{"wave": []}', '{"wave": 0}', b'{"wave": "\xff"}'])
def test_pose_store_refuses_a_file_that_is_not_named_poses(tmp_path: Path, text: str):
    """hand1 minor: a user_poses.json holding a list, or a pose that is not an object, failed with an AttributeError
    that named neither the file nor the pose, and a file cut short with a JSON error that did not name the file."""
    path = tmp_path / "user_poses.json"
    path.write_bytes(text) if isinstance(text, bytes) else path.write_text(text)
    with pytest.raises(ValueError, match="fix or delete"):
        PoseStore(path)


def test_sim_link_skips_an_idle_gap_at_once_and_still_ticks_every_period_when_on():
    """hand1 minor: after the laptop slept, the simulated link ran every 10 ms tick of the gap in a loop; with the
    outputs off a tick only moves the tick clock, so the gap is skipped in one."""

    class Counting(SimulatedHand):
        ticks = 0

        def tick(self, now_ms: int) -> None:
            self.ticks += 1
            super().tick(now_ms)

    clock = ManualClock()
    sim = Counting()
    hc = HandClient(SimLink(sim, clock))
    clock.advance(10**7)  # 2.8 hours off
    hc.query()
    assert sim.ticks == 1 and sim.last_tick == 10**7
    hc.set_pose(K.HOME)
    hc.enable()
    clock.advance(10 * P.CONTROL_PERIOD_MS + 5)
    assert hc.query().enabled
    assert sim.ticks == 11 and sim.last_tick == 10**7 + 10 * P.CONTROL_PERIOD_MS


def test_hold_until_enter_turns_the_outputs_off_at_once_on_ctrl_c(monkeypatch):
    """hand1 minor: Ctrl-C at a hold left the outputs on until the firmware's timeout; now it sends X."""
    hc = HandClient(SimLink())
    hc.set_pose(K.HOME)

    def interrupt(_prompt):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", interrupt)
    with pytest.raises(KeyboardInterrupt):
        hold_until_enter(hc, "measure")
    st = hc.query()
    assert not st.enabled and st.reason == "host"


@pytest.mark.parametrize("fail", ["limits", "window"])
def test_main_frees_the_serial_port_when_the_limits_or_the_window_fail(monkeypatch, fail: str):
    """hand1 minor: a limit mismatch raised out of main() with the serial port still open."""
    import app.main as M

    links = []

    class FakeSerial:
        def __init__(self, port: str) -> None:
            self.closed = False
            links.append(self)

        def close(self) -> None:
            self.closed = True

    def boom(*_args, **_kw):
        raise HandError(fail)

    monkeypatch.setattr(M, "SerialLink", FakeSerial)
    if fail == "limits":
        monkeypatch.setattr(M.HandClient, "check_limits", boom)
    else:
        monkeypatch.setattr(M.HandClient, "check_limits", lambda self: None)
        monkeypatch.setattr(M, "run_gui", boom)
    with pytest.raises(HandError):
        M.main(["--port", "/dev/null"])
    assert links and links[0].closed
