"""Acceptance check 7.4 (docs/spec.md, decisions D4): the firmware compiles, and the
safety rules E1-E5 hold.

The device build uses arduino-cli with the rp2040:rp2040 core for the Raspberry Pi Pico
and must produce a .uf2. The protocol, joint limits, slew limit, command timeout and
calibration bounds live in hardware-free C++ (firmware/src/controller.cpp,
kinematics.cpp), which is compiled and run here with the host C++ compiler. A check whose
tool is missing is skipped with the reason, never passed.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from cad import parameters as P

ROOT = Path(__file__).resolve().parents[1]
FW = ROOT / "firmware"
FQBN = "rp2040:rp2040:rpipico"


def config_rows(text: str) -> list[tuple[str, ...]]:
    """The joint rows of a config.h: code, name, lo, hi, home, ratio, sign, speed, board, channel, coupled, cross, cross_from."""
    return re.findall(
        r'\{"(J\d\d)", "(\w+)", (-?[\d.]+)f, (-?[\d.]+)f, (-?[\d.]+)f, ([\d.]+)f, ([+-]1), ([\d.]+)f, (\d), (\d+), (\d), (-?[\d.]+)f, (-?\d+)\}',
        text,
    )


def gen_config():
    """firmware/gen_config.py as a module: it reads the same cad.parameters the tests do."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("hand1_gen_config", FW / "gen_config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_config_h_is_generated_from_parameters():
    r = subprocess.run(
        [sys.executable, str(FW / "gen_config.py"), "--check"], cwd=ROOT, capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize(
    ("fault", "pattern"),
    [
        ("shared output", "already"),
        ("crosses itself", "names itself"),
        ("duplicate name", "duplicate joint names"),
        ("duplicate code", "duplicate joint codes"),
    ],
)
def test_the_generator_refuses_a_joint_table_that_cannot_be_right(monkeypatch, fault, pattern):
    """Review 2026-12-02, minors; OPUS-R10-1: two joints on one PCA9685 output, a joint whose cross term names itself,
    or duplicate joint names/codes stop the generator instead of reaching the firmware."""
    import dataclasses

    joints = list(P.JOINTS)
    if fault == "shared output":
        joints[16] = dataclasses.replace(joints[16], board=joints[17].board, channel=joints[17].channel)
    elif fault == "crosses itself":
        joints[2] = dataclasses.replace(joints[2], cross_from=joints[2].name)
    elif fault == "duplicate name":
        joints[3] = dataclasses.replace(joints[3], name=joints[1].name)
    else:
        joints[3] = dataclasses.replace(joints[3], code=joints[1].code)
    monkeypatch.setattr(P, "JOINTS", joints)
    monkeypatch.setattr(P, "JOINT_BY_NAME", {j.name: j for j in joints})
    with pytest.raises(ValueError, match=pattern):
        gen_config().render()


def test_config_h_joint_table_matches_parameters():
    """Decisions E4: the firmware's limits are the same as the CAD's and the app's."""
    text = (FW / "config.h").read_text()
    rows = config_rows(text)
    assert len(rows) == len(P.JOINTS) == 18
    for row, j in zip(rows, P.JOINTS):
        code, name, lo, hi, home, ratio, sign, speed, board, ch, _, cross, cross_from = row
        assert (code, name) == (j.code, j.name)
        assert (float(lo), float(hi), float(home), float(ratio)) == (j.lo, j.hi, j.home, j.ratio)
        assert float(ratio) > 0 and sign in ("+1", "-1"), f"{j.code}: the ratio is a magnitude and the direction is the sign's (decisions E9)"
        assert int(sign) == j.sign == j.turn * P.SERVO_PULSE_TURN[j.servo], f"{j.code}: the sign (decisions E9)"
        assert float(speed) == P.SERVO_SPEED_DEG_PER_S[j.servo], f"{j.code}: the {j.servo} speed (decisions E8)"
        assert (int(board), int(ch)) == (j.board, j.channel)
        assert float(cross) == j.cross and int(cross_from) == ([k.name for k in P.JOINTS].index(j.cross_from) if j.cross_from else -1), f"{j.code}: the cross term (decisions L5)"
    from app import sim

    assert [int(row[12]) for row in rows] == [sim._cross_from(P.JOINTS, k) for k in range(len(P.JOINTS))]
    assert f"#define COMMAND_TIMEOUT_MS {P.COMMAND_TIMEOUT_MS}" in text
    assert f"#define RAIL_SENSE_PIN {P.RAIL_SENSE_PIN}" in text, "the servo rail sense (decisions E11)"
    assert f"#define RAIL_DIVIDER {float(P.RAIL_DIVIDER)!r}f" in text and f"#define RAIL_MIN_V {float(P.RAIL_MIN_V)!r}f" in text
    assert f"#define RAIL_LOW_PERIODS {P.RAIL_LOW_PERIODS}" in text
    assert '#define HAND1_NAME "hand1"' in text
    assert "SERVO_SPEED_DEG_PER_S" not in text, "one speed for every servo is the MG90S figure (decisions E8)"


def test_servo_speed_is_each_models_page_figure_at_the_bus_voltage():
    """Decisions E8: TowerPro gives seconds per 60 degrees at 4.8 V and 6.0 V. The speed in
    degrees per second is interpolated to the servo bus, per model."""
    assert set(P.SERVO_SPEED_DEG_PER_S) == {j.servo for j in P.JOINTS} == set(P.SERVO_S_PER_60DEG)
    for model, ((v0, t0), (v1, t1)) in P.SERVO_S_PER_60DEG.items():
        assert v0 <= P.SERVO_BUS_V <= v1, model
        w = 60.0 / t0 + (P.SERVO_BUS_V - v0) / (v1 - v0) * (60.0 / t1 - 60.0 / t0)
        assert P.SERVO_SPEED_DEG_PER_S[model] == pytest.approx(w, abs=0.05), model
        assert 60.0 / t0 <= P.SERVO_SPEED_DEG_PER_S[model] <= 60.0 / t1, model
    assert P.SERVO_S_PER_60DEG["MG90S"] == ((4.8, 0.10), (6.0, 0.08))  # the page figures themselves
    assert P.SERVO_S_PER_60DEG["MG996R"] == ((4.8, 0.19), (6.0, 0.15))
    assert P.SERVO_SPEED_DEG_PER_S == {"MG90S": 687.5, "MG996R": 364.9}


def test_simulated_estimate_uses_each_servos_speed():
    """app/sim.py mirrors the firmware: a wrist joint's estimate moves at the MG996R's speed
    over its ratio, which is slower than the slew limit, so it lags the target."""
    from app.sim import SimulatedHand

    hand = SimulatedHand()
    hand.begin(0)
    assert hand.handle("E", 0)[0] and hand.handle("S J17 25", 0)[0] and hand.handle("S J02 90", 0)[0]
    for t in range(10, 101, 10):
        hand.handle("H", t)
        hand.tick(t)
    yaw, mcp = P.JOINT_BY_NAME["wrist_yaw"], P.JOINT_BY_NAME["index_mcp_flex"]
    assert hand.target[16] == 25.0 and hand.target[1] == pytest.approx(36.0)
    assert hand.estimate[16] == pytest.approx(P.SERVO_SPEED_DEG_PER_S["MG996R"] / yaw.ratio * 0.1, abs=0.01)
    assert hand.estimate[16] == pytest.approx(11.41, abs=0.01)
    assert P.SERVO_SPEED_DEG_PER_S["MG90S"] / mcp.ratio > P.SLEW_DEG_PER_S  # a finger servo keeps up
    assert hand.estimate[1] == pytest.approx(hand.target[1])


# --- The sign of each joint (decisions E9) -------------------------------------------------
def test_config_h_gives_every_joint_its_sign_after_its_ratio():
    """config.h is the generator's output, byte for byte, and its sign column is Joint.sign: the horn turn the
    CAD gives (tests/test_turns.py) against the turn the servo model makes for a longer pulse."""
    text = (FW / "config.h").read_text()
    assert text == gen_config().render()
    fields = text.split("struct JointConfig {")[1].split("};")[0]
    assert "float ratio;  // servo degrees per joint degree, always positive" in fields
    assert "int8_t sign;  // +1: a rising joint angle lengthens the pulse, -1: shortens it (decisions E9)" in fields
    assert fields.index("float ratio;") < fields.index("int8_t sign;") < fields.index("float speed;")
    signs = {row[0]: int(row[6]) for row in config_rows(text)}
    assert signs == {j.code: j.sign for j in P.JOINTS} and set(signs.values()) == {1, -1}
    assert P.SERVO_PULSE_TURN == {"MG90S": 1, "MG996R": 1}, "the reference the signs are generated with until the bench test says otherwise"
    assert [c for c, s in signs.items() if s < 0] == ["J01", "J02", "J03", "J04", "J06", "J11", "J15", "J16", "J17"]


@pytest.mark.parametrize("model", ["MG90S", "MG996R"])
def test_a_servo_model_that_turns_the_other_way_flips_exactly_its_joints(monkeypatch, model):
    """The bench test measures which way each servo model turns for a longer pulse. If a model turns clockwise,
    one entry of SERVO_PULSE_TURN changes: the generator then flips the sign of every joint on that model and
    of no other, and changes nothing else in config.h."""
    gen = gen_config()
    before = gen.render()
    monkeypatch.setitem(P.SERVO_PULSE_TURN, model, -P.SERVO_PULSE_TURN[model])
    after = gen.render()
    flipped = 0
    for a, b, j in zip(config_rows(before), config_rows(after), P.JOINTS):
        assert a[:6] == b[:6] and a[7:] == b[7:], j.code
        assert int(b[6]) == (-int(a[6]) if j.servo == model else int(a[6])) == j.sign, j.code
        flipped += j.servo == model
    assert flipped == sum(j.servo == model for j in P.JOINTS) > 0
    rest = lambda text: re.sub(r", [+-]1, ", ", s, ", text)  # noqa: E731
    assert rest(before) == rest(after)


def _held_at(hand, pose: dict[str, float], t0: int, ms: int) -> int:
    """Send a pose to a simulated hand and tick it for `ms`, with heartbeats. Returns the time."""
    assert hand.handle("P " + " ".join(f"{pose[j.name]:.2f}" for j in P.JOINTS), t0)[0]
    for t in range(t0 + P.CONTROL_PERIOD_MS, t0 + ms + 1, P.CONTROL_PERIOD_MS):
        hand.tick(t)
        if t % 100 == 0:
            assert hand.handle("H", t)[0]
    return t0 + ms


def _one(k: int, deg: float) -> list[float]:
    """Every joint at its mid-range, where no cross term acts (decisions L5), but joint k at deg."""
    q = [(j.lo + j.hi) / 2 for j in P.JOINTS]
    q[k] = deg
    return q


def test_simulator_puts_plus_ten_degrees_on_each_joints_side_of_the_centre():
    """app/sim.py mirrors the firmware: from mid-range, +10 degrees at a joint moves its pulse ratio x 10 servo
    degrees to the side its sign names, -10 the same distance to the other side, and a +5 trim the way +10
    degrees went. With every joint +10 at once, a PIP's and J15's pulse also carries the cross term (decisions L5)."""
    from app import sim

    span = (P.SERVO_PULSE_MAX_US - P.SERVO_PULSE_MIN_US) / P.SERVO_RANGE_DEG  # microseconds per servo degree
    for k, j in enumerate(P.JOINTS):
        mid = (j.lo + j.hi) / 2
        assert sim.pulse_us(sim.servo_deg(k, _one(k, mid), 0.0)) == 1500, j.code
        assert sim.servo_deg(k, _one(k, mid + 10), 0.0) == pytest.approx(90 + j.sign * j.ratio * 10), j.code
        assert sim.servo_deg(k, _one(k, mid - 10), 0.0) == pytest.approx(90 - j.sign * j.ratio * 10), j.code
        up, down = sim.pulse_us(sim.servo_deg(k, _one(k, mid + 10), 0.0)), sim.pulse_us(sim.servo_deg(k, _one(k, mid - 10), 0.0))
        assert (up > 1500 > down) if j.sign > 0 else (up < 1500 < down), f"{j.code}: +10 degrees is on the wrong side"
        assert up == pytest.approx(1500 + j.sign * j.ratio * 10 * span, abs=0.51) and up + down == pytest.approx(3000, abs=1)
        assert sim.servo_deg(k, _one(k, mid), 5.0) == pytest.approx(90 + j.sign * 5), f"{j.code}: a trim goes the way the joint rises"
        assert sim.servo_deg(k, _one(k, mid + 10), 5.0) == pytest.approx(90 + j.sign * (j.ratio * 10 + 5)), j.code
        assert sim.servo_deg(k, _one(k, j.lo), 0.0) + sim.servo_deg(k, _one(k, j.hi), 0.0) == pytest.approx(P.SERVO_RANGE_DEG), j.code
    hand = sim.SimulatedHand()
    hand.begin(0)
    assert hand.handle("E", 0)[0]
    mid = {j.name: (j.lo + j.hi) / 2 for j in P.JOINTS}
    t = _held_at(hand, mid, 0, 2000)
    assert all(hand.pulses[(j.board, j.channel)] == 1500 for j in P.JOINTS)
    t = _held_at(hand, {n: a + 10 for n, a in mid.items()}, t, 1000)
    for k, j in enumerate(P.JOINTS):
        us = hand.pulses[(j.board, j.channel)]
        assert (us > 1500) == (j.sign * (j.ratio + j.cross) > 0) and us == sim.pulse_us(90 + j.sign * (j.ratio + j.cross) * 10), j.code
        assert hand.handle(f"C {j.code} 5", t)[0]
        assert hand.pulses[(j.board, j.channel)] == us, f"{j.code}: a trim set while on is slewed in, never jumped (review 2026-12-02, M16)"
        t = _held_at(hand, {n: a + 10 for n, a in mid.items()}, t, 100)  # 5 servo deg at TRIM_SLEW_DEG_PER_S
        trimmed = hand.pulses[(j.board, j.channel)]
        assert (trimmed > us) == (j.sign > 0) and trimmed == sim.pulse_us(90 + j.sign * ((j.ratio + j.cross) * 10 + 5)), j.code


def test_simulator_adds_the_cross_term_from_the_joint_before():
    """Review 2026-12-01, H1M-1 (decisions L5): app/sim.py mirrors the firmware. A PIP's pair, and J15's, crosses the flex
    joint before it, so that joint's angle from mid-range moves the servo by cross x the offset, on the joint's sign's
    side, and the joint's own map is unchanged. Over the joint box with the largest trims it stays inside the pulse range."""
    from app import sim

    names = [j.name for j in P.JOINTS]
    crossed = {j.name: j.cross_from for j in P.JOINTS if j.cross_from}
    assert crossed == {**{f"{f}_pip_flex": f"{f}_mcp_flex" for f in P.FINGER_NAMES}, "thumb_mcp_flex": "thumb_cmc_abd"}
    assert all(j.cross == 0.0 for j in P.JOINTS if not j.cross_from)
    for name, before in crossed.items():
        k, x = names.index(name), names.index(before)
        j, f = P.JOINTS[k], P.JOINTS[x]
        q = _one(k, (j.lo + j.hi) / 2)
        for b in (f.lo, f.hi, f.hi + 50):  # past a limit, clamped like the joint's own angle
            q[x] = b
            moved = sim.servo_deg(k, q, 0.0) - 90
            assert moved == pytest.approx(j.sign * j.cross * (min(b, f.hi) - (f.lo + f.hi) / 2)), name
        for a in (j.lo, j.hi):
            for b in (f.lo, f.hi):
                for trim in (-P.CAL_TRIM_LIMIT_DEG, P.CAL_TRIM_LIMIT_DEG):
                    q[k], q[x] = a, b
                    assert P.SERVO_PULSE_MIN_US < sim.pulse_us(sim.servo_deg(k, q, trim)) < P.SERVO_PULSE_MAX_US, (name, a, b, trim)


def test_simulated_slew_and_estimate_do_not_see_the_sign(monkeypatch):
    """The slew limit and the open-loop estimate work in joint space on magnitudes (decisions E5, E8, E9). One
    10 ms tick after +10 degrees is asked of every joint, each target has risen 3.6 degrees and each estimate
    by its servo's speed over its ratio where that is less, whichever sign the joint has. Turn every servo
    model the other way and the targets and estimates are the same numbers; only the pulses change sides."""
    from app import sim

    def run() -> tuple[list[float], list[float], list[int], list[tuple[float, float]]]:
        hand = sim.SimulatedHand()
        hand.begin(0)
        assert hand.handle("E", 0)[0]
        mid = {j.name: (j.lo + j.hi) / 2 for j in P.JOINTS}
        t = _held_at(hand, mid, 0, 2000)
        assert hand.handle("P " + " ".join(f"{a + 10:.2f}" for a in mid.values()), t)[0]
        hand.tick(t + P.CONTROL_PERIOD_MS)
        first = [(hand.target[k] - mid[j.name], hand.estimate[k] - mid[j.name]) for k, j in enumerate(P.JOINTS)]
        _held_at(hand, {n: a + 10 for n, a in mid.items()}, t + P.CONTROL_PERIOD_MS, 490)
        return list(hand.target), list(hand.estimate), [hand.pulses[(j.board, j.channel)] for j in P.JOINTS], first

    target, estimate, pulses, first = run()
    dt = P.CONTROL_PERIOD_MS / 1000
    assert {j.sign for j in P.JOINTS} == {1, -1}
    for (rise, seen), j in zip(first, P.JOINTS):
        assert rise == pytest.approx(P.SLEW_DEG_PER_S * dt), j.code
        assert seen == pytest.approx(min(P.SLEW_DEG_PER_S * dt, P.SERVO_SPEED_DEG_PER_S[j.servo] * dt / j.ratio)), f"{j.code}: the estimate's step"
    for model in P.SERVO_PULSE_TURN:
        monkeypatch.setitem(P.SERVO_PULSE_TURN, model, -P.SERVO_PULSE_TURN[model])
    target2, estimate2, pulses2, first2 = run()
    assert (target2, estimate2, first2) == (target, estimate, first), "a sign reached the slew limit or the estimate"
    assert all(abs(a + b - 3000) <= 1 and a != b for a, b in zip(pulses, pulses2)), "every pulse mirrors about the centre"


def test_firmware_core_host_unit_tests(tmp_path: Path):
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("no host C++ compiler")
    exe = tmp_path / "firmware_host_test"
    build = subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(FW),
            str(FW / "src" / "controller.cpp"),
            str(FW / "src" / "kinematics.cpp"),
            str(ROOT / "tests" / "firmware_host_test.cpp"),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout
    assert " 0 failures" in run.stdout


def test_firmware_compiles_for_pico(tmp_path: Path):
    cli = shutil.which("arduino-cli")
    if not cli:
        pytest.skip("arduino-cli not installed (see README: Firmware)")
    cores = subprocess.run([cli, "core", "list"], capture_output=True, text=True, timeout=120).stdout
    if "rp2040:rp2040" not in cores:
        pytest.skip("arduino-cli rp2040:rp2040 core not installed (see README: Firmware)")
    out = tmp_path / "out"
    r = subprocess.run(
        [cli, "compile", "-b", FQBN, "--warnings", "all", "--output-dir", str(out), str(FW)],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    ours = [ln for ln in (r.stdout + r.stderr).splitlines() if "warning" in ln and str(FW) in ln]
    assert not ours, "\n".join(ours)
    uf2 = out / "firmware.ino.uf2"
    assert uf2.exists() and uf2.stat().st_size > 10_000
