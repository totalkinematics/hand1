"""Regression tests for the 2026-12-07 hand1 firmware and control app audit (hand1-firmware-app-1..13)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from app.sim import SimulatedHand
from cad import parameters as P

ROOT = Path(__file__).resolve().parents[1]
FW = ROOT / "firmware"


def _compile_and_run_cpp(tmp_path: Path, name: str, source: str, extra_srcs: list[Path] | None = None) -> str:
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("no host C++ compiler")
    src = tmp_path / f"{name}.cpp"
    exe = tmp_path / name
    src.write_text(source)
    cmd = [
        cxx,
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        str(FW),
        *(str(p) for p in (extra_srcs or [])),
        str(src),
        "-o",
        str(exe),
    ]
    build = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
    return run.stdout


# --- hand1-firmware-app-1 & hand1-firmware-app-7: non-blocking TX and tick-before-command ---
def test_firmware_ino_uses_non_blocking_tx_and_ticks_before_commands():
    """hand1-firmware-app-1 & -7: firmware.ino must never call blocking Serial.println() in loop()
    and must run controller.tick() before reader.pump()."""
    ino = (FW / "firmware.ino").read_text()
    loop_body = ino.split("void loop()", 1)[1]
    assert "Serial.println(" not in loop_body, "blocking Serial.println() can stall RP2040 TinyUSB CDC for 1.0 s"
    assert "controller.tick(" in loop_body and "reader.pump(" in loop_body
    assert loop_body.index("controller.tick(") < loop_body.index("reader.pump("), (
        "controller.tick() must run before reader.pump() so a buffered command cannot suppress a timeout stop"
    )


def test_firmware_non_blocking_tx_never_stalls_safety_timers(tmp_path: Path):
    """hand1-firmware-app-1: ReplyTx drains multi-chunk replies (like 650-byte L) cleanly when the host
    reads, drops stalled replies without blocking when availableForWrite() == 0 or write() returns 0,
    keeps board/rail/timeout stops on schedule, and executes X immediately during a TX stall."""
    cpp = r"""
#include <cstdio>
#include <cstring>
#include <string>

#include "src/controller.h"
#include "src/serial_tx.hpp"

struct FakeOut : hand1::Output {
  bool oe = false;
  float rail = 5.5f;
  bool answers[NUM_BOARDS] = {true, true};
  bool set_up[NUM_BOARDS] = {true, true};
  bool set_pulse(uint8_t b, uint8_t, uint16_t) override { return answers[b]; }
  void all_off() override { oe = false; }
  void enable_outputs() override { oe = true; }
  bool save_calibration(const hand1::Calibration &) override { return true; }
  bool board_setup(uint8_t b) override {
    if (answers[b]) set_up[b] = true;
    return answers[b];
  }
  bool board_check(uint8_t b) override { return answers[b] && set_up[b]; }
  float rail_volts() override { return rail; }
};

struct MockSerial {
  std::string rx;
  size_t rx_pos = 0;
  std::string tx;
  int avail_write = 256;
  bool connected = true;  // simulates TinyUSB !tud_cdc_connected() returning 0 from write()
  int write_calls = 0;

  int available() const { return rx_pos < rx.size() ? 1 : 0; }
  int read() { return rx_pos < rx.size() ? (unsigned char)rx[rx_pos++] : -1; }
  int availableForWrite() const { return avail_write; }
  size_t write(const uint8_t *buf, size_t n) {
    ++write_calls;
    if (!connected) return 0;
    if ((int)n > avail_write) {
      std::printf("FAIL: write(%zu) exceeded availableForWrite(%d)!\n", n, avail_write);
      return 0;
    }
    tx.append(reinterpret_cast<const char *>(buf), n);
    avail_write -= (int)n;
    return n;
  }
};

static int failures = 0;
#define CHECK(c) do { if (!(c)) { ++failures; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

int main() {
  // 1) 650-byte L reply drains intact across 64-byte USB chunks without ever exceeding availableForWrite.
  {
    FakeOut out;
    hand1::Controller ctl(out);
    hand1::ReplyTx tx;
    MockSerial ser;
    char reply[REPLY_MAX_LEN];
    ctl.begin(nullptr, 0);
    CHECK(ctl.handle("L", 0, reply, sizeof reply));
    const size_t expected_len = std::strlen(reply);
    CHECK(expected_len > 500);
    ser.avail_write = 64;
    tx.send_line(reply, 0);
    uint32_t now = 0;
    int passes = 0;
    while (tx.pending() && passes < 50) {
      tx.pump(ser, now);
      now += 1;
      ser.avail_write = 64;  // host drains one 64-byte USB frame
      ++passes;
    }
    CHECK(!tx.pending());
    CHECK(tx.dropped() == 0);
    CHECK(ser.tx == std::string(reply) + "\r\n");
  }

  // 2) Host stops draining (availableForWrite == 0): ReplyTx drops after TX_STALL_TIMEOUT_MS,
  //    never blocks, and board (10 ms) / rail (30 ms) / timeout (300 ms) still fire on schedule.
  {
    FakeOut out;
    hand1::Controller ctl(out);
    hand1::LineReader rd;
    hand1::ReplyTx tx;
    MockSerial ser;
    char reply[REPLY_MAX_LEN];
    ctl.begin(nullptr, 0);
    CHECK(ctl.handle("E", 0, reply, sizeof reply) && ctl.enabled());
    CHECK(ctl.handle("L", 0, reply, sizeof reply));
    ser.avail_write = 100;  // accept only first 100 bytes of 650-byte L, then stall forever
    tx.send_line(reply, 0);
    tx.pump(ser, 0);
    CHECK(tx.pending() && ser.tx.size() == 100 && ser.avail_write == 0);

    uint32_t last_tick = 0;
    for (uint32_t now = 1; now <= 320; ++now) {
      if (now - last_tick >= CONTROL_PERIOD_MS) {
        last_tick = now;
        ctl.tick(now);
      }
      tx.pump(ser, now);
      if (now == 30) CHECK(!tx.pending() && tx.dropped() == 1);  // dropped after stall timeout
      if (now == 300) CHECK(ctl.enabled());
      if (now == 310) CHECK(!ctl.enabled() && std::strcmp(ctl.stop_reason(), "timeout") == 0);
    }
    // Host resumes reading and sends V: separator terminates truncated L before V reply.
    ser.avail_write = 256;
    CHECK(ctl.handle("V", 320, reply, sizeof reply));
    tx.send_line(reply, 320);
    tx.pump(ser, 320);
    CHECK(!tx.pending());
    const std::string tail = "\r\n" + std::string(reply) + "\r\n";
    CHECK(ser.tx.size() >= tail.size() && ser.tx.substr(ser.tx.size() - tail.size()) == tail);
  }

  // 3) Emergency X received while previous L reply is stalled stops outputs immediately (0 ms delay).
  {
    FakeOut out;
    hand1::Controller ctl(out);
    hand1::LineReader rd;
    hand1::ReplyTx tx;
    MockSerial ser;
    char reply[REPLY_MAX_LEN];
    ctl.begin(nullptr, 0);
    CHECK(ctl.handle("E", 0, reply, sizeof reply) && ctl.enabled());
    CHECK(ctl.handle("L", 0, reply, sizeof reply));
    ser.avail_write = 64;
    tx.send_line(reply, 0);
    tx.pump(ser, 0);
    CHECK(tx.pending() && ser.avail_write == 0);

    ser.rx = "X\n";
    CHECK(rd.pump(ser, LINE_MAX_LEN + 2) == hand1::LineReader::LINE);
    CHECK(ctl.handle(rd.line(), 1, reply, sizeof reply));
    CHECK(!ctl.enabled() && !out.oe && std::strcmp(ctl.stop_reason(), "host") == 0);
    tx.send_line(reply, 1);
    ser.avail_write = 256;
    tx.pump(ser, 1);
    CHECK(!tx.pending());
    CHECK(ser.tx.find("\r\nOK X\r\n") != std::string::npos);
  }

  // 4) Board fault (10 ms) and rail loss (30 ms) both stop on schedule during a TX stall.
  {
    FakeOut out;
    hand1::Controller ctl(out);
    hand1::ReplyTx tx;
    MockSerial ser;
    char reply[REPLY_MAX_LEN];
    ctl.begin(nullptr, 0);
    CHECK(ctl.handle("E", 0, reply, sizeof reply) && ctl.enabled());
    CHECK(ctl.handle("L", 0, reply, sizeof reply));
    ser.avail_write = 0;  // totally stalled TX
    tx.send_line(reply, 0);
    tx.pump(ser, 0);
    out.set_up[1] = false;  // board B dipped
    ctl.tick(10);
    tx.pump(ser, 10);
    CHECK(!ctl.enabled() && !out.oe && std::strcmp(ctl.stop_reason(), "board") == 0);

    out.set_up[1] = true;
    CHECK(ctl.handle("P 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0", 10, reply, sizeof reply));
    CHECK(ctl.handle("E", 10, reply, sizeof reply) && ctl.enabled());
    tx.send_line("Q 1 none 0", 10);
    out.rail = 0.0f;
    for (uint32_t t = 20; t <= 40; t += 10) {
      ctl.tick(t);
      tx.pump(ser, t);
    }
    CHECK(!ctl.enabled() && !out.oe && std::strcmp(ctl.stop_reason(), "rail") == 0);
  }

  // 5) Disconnected host (availableForWrite > 0, write returns 0): does not spin, drops after timeout.
  {
    hand1::ReplyTx tx;
    MockSerial ser;
    ser.connected = false;
    ser.avail_write = 256;
    tx.send_line("OK H", 10);
    tx.pump(ser, 10);
    CHECK(tx.pending() && ser.write_calls == 1);
    tx.pump(ser, 10 + hand1::ReplyTx::STALL_TIMEOUT_MS);
    CHECK(!tx.pending() && tx.dropped() == 1);
  }

  std::printf("done failures=%d\n", failures);
  return failures ? 1 : 0;
}
"""
    out = _compile_and_run_cpp(
        tmp_path,
        "test_non_blocking_tx",
        cpp,
        [FW / "src" / "controller.cpp", FW / "src" / "kinematics.cpp"],
    )
    assert "failures=0" in out


def test_stale_command_past_timeout_cannot_suppress_timeout_stop(tmp_path: Path):
    """hand1-firmware-app-7: when enabled and now_ms - last_cmd_ms > COMMAND_TIMEOUT_MS,
    a late H/S/P/E arriving before the next tick must not refresh last_cmd_ms and keep outputs live."""
    # Check Python SimulatedHand
    sim = SimulatedHand()
    sim.begin(0)
    assert sim.handle("E", 0)[0] and sim.enabled
    # Stall past COMMAND_TIMEOUT_MS without calling tick(); late H arrives at 310 ms
    ok, reply = sim.handle("H", P.COMMAND_TIMEOUT_MS + 10)
    assert ok and reply == "OK H"
    assert not sim.enabled and not sim.oe and sim.reason == "timeout"

    # Also check late E after timeout is refused (need_pose set by timeout stop)
    sim2 = SimulatedHand()
    sim2.begin(0)
    assert sim2.handle("E", 0)[0] and sim2.enabled
    ok2, reply2 = sim2.handle("E", P.COMMAND_TIMEOUT_MS + 10)
    assert not ok2 and "send P first" in reply2
    assert not sim2.enabled and not sim2.oe and sim2.reason == "timeout"

    # Check C++ Controller identically
    cpp = r"""
#include <cstdio>
#include <cstring>

#include "src/controller.h"

struct FakeOut : hand1::Output {
  bool oe = false;
  bool set_pulse(uint8_t, uint8_t, uint16_t) override { return true; }
  void all_off() override { oe = false; }
  void enable_outputs() override { oe = true; }
  bool save_calibration(const hand1::Calibration &) override { return true; }
  bool board_setup(uint8_t) override { return true; }
  bool board_check(uint8_t) override { return true; }
  float rail_volts() override { return 5.5f; }
};

static int failures = 0;
#define CHECK(c) do { if (!(c)) { ++failures; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

int main() {
  char r[REPLY_MAX_LEN];
  {
    FakeOut out;
    hand1::Controller c(out);
    c.begin(nullptr, 0);
    CHECK(c.handle("E", 0, r, sizeof r) && c.enabled());
    // Late H past COMMAND_TIMEOUT_MS before tick()
    CHECK(c.handle("H", COMMAND_TIMEOUT_MS + 10, r, sizeof r));
    CHECK(!c.enabled() && !out.oe && std::strcmp(c.stop_reason(), "timeout") == 0);
    c.tick(COMMAND_TIMEOUT_MS + 10);
    CHECK(!c.enabled() && !out.oe);
  }
  {
    FakeOut out;
    hand1::Controller c(out);
    c.begin(nullptr, 0);
    CHECK(c.handle("E", 0, r, sizeof r) && c.enabled());
    // Late E past COMMAND_TIMEOUT_MS must trip timeout and refuse re-enable without P
    CHECK(!c.handle("E", COMMAND_TIMEOUT_MS + 10, r, sizeof r));
    CHECK(std::strstr(r, "send P first") != nullptr);
    CHECK(!c.enabled() && !out.oe && std::strcmp(c.stop_reason(), "timeout") == 0);
  }
  {
    FakeOut out;
    hand1::Controller c(out);
    c.begin(nullptr, 0);
    CHECK(c.handle("E", 0, r, sizeof r) && c.enabled());
    // Exactly at COMMAND_TIMEOUT_MS is still within timeout (matching tick()'s > check)
    CHECK(c.handle("H", COMMAND_TIMEOUT_MS, r, sizeof r) && c.enabled());
  }
  std::printf("done failures=%d\n", failures);
  return failures ? 1 : 0;
}
"""
    out = _compile_and_run_cpp(
        tmp_path,
        "test_timeout_before_cmd",
        cpp,
        [FW / "src" / "controller.cpp", FW / "src" / "kinematics.cpp"],
    )
    assert "failures=0" in out


# --- hand1-firmware-app-8: failed E during write_all() must not mutate target_ or trim_now_ ---
def test_failed_enable_write_all_does_not_mutate_target_or_trim_now(tmp_path: Path):
    """hand1-firmware-app-8: when board_setup passes on both boards but set_pulse fails on board B
    during E from off, neither firmware nor SimulatedHand may mutate target_ or trim_now_."""
    # Python SimulatedHand: override _write_all fail path by failing board B after setup passes
    class FailWriteB(SimulatedHand):
        def _write_all(self, q=None, trims=None):
            # Simulate board B failing mid-write after board_setup passed
            self.boards_answer[1] = False
            return super()._write_all(q, trims) if q is not None else super()._write_all()

    sim = FailWriteB()
    sim.begin(0)
    assert sim.handle("S J02 90", 0)[0]
    assert sim.handle("C J02 5", 0)[0]
    assert sim.target[1] == 0.0 and sim.trim_now[1] == 0.0
    ok, reply = sim.handle("E", 0)
    assert not ok and reply == "ERR board B not answering"
    assert not sim.enabled and not sim.oe and not sim.pulses
    assert sim.target[1] == 0.0, f"target mutated on failed E: {sim.target[1]}"
    assert sim.trim_now[1] == 0.0, f"trim_now mutated on failed E: {sim.trim_now[1]}"

    # C++ Controller
    cpp = r"""
#include <cstdio>
#include <cstring>

#include "src/controller.h"

struct FailWriteB : hand1::Output {
  bool oe = false;
  int offs = 0;
  bool set_pulse(uint8_t b, uint8_t, uint16_t) override { return b != 1; }  // board B NACKs set_pulse
  void all_off() override { ++offs; oe = false; }
  void enable_outputs() override { oe = true; }
  bool save_calibration(const hand1::Calibration &) override { return true; }
  bool board_setup(uint8_t) override { return true; }  // setup passes on both boards
  bool board_check(uint8_t) override { return true; }
  float rail_volts() override { return 5.5f; }
};

static int failures = 0;
#define CHECK(c) do { if (!(c)) { ++failures; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

int main() {
  FailWriteB out;
  hand1::Controller c(out);
  char r[REPLY_MAX_LEN];
  c.begin(nullptr, 0);
  CHECK(c.handle("S J02 90", 0, r, sizeof r));
  CHECK(c.handle("C J02 5", 0, r, sizeof r));
  CHECK(c.target(1) == 0.0f && c.trim_now(1) == 0.0f);
  CHECK(!c.handle("E", 0, r, sizeof r));
  CHECK(std::strcmp(r, "ERR board B not answering") == 0);
  CHECK(!c.enabled() && !out.oe && out.offs >= 2);
  CHECK(c.target(1) == 0.0f);
  CHECK(c.trim_now(1) == 0.0f);
  std::printf("done failures=%d\n", failures);
  return failures ? 1 : 0;
}
"""
    out = _compile_and_run_cpp(
        tmp_path,
        "test_failed_enable_write_all",
        cpp,
        [FW / "src" / "controller.cpp", FW / "src" / "kinematics.cpp"],
    )
    assert "failures=0" in out


# --- hand1-firmware-app-10 (firmware/sim) & hand1-firmware-app-11 (PCA9685 phase stagger) ---
def test_pca9685_extclk_check_and_channel_phase_stagger(tmp_path: Path):
    """hand1-firmware-app-10 & -11: still_set_up() rejects MODE1_EXTCLK (0x40), and channels 0..15
    have staggered LEDn_ON ticks with exact pulse width and no wraparound at 50 Hz."""
    cpp = r"""
#include <cstdio>

#include "src/pca9685_regs.h"

static int failures = 0;
#define CHECK(c) do { if (!(c)) { ++failures; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

int main() {
  using namespace hand1::pca;
  const uint8_t p50 = prescale_for(50);
  CHECK(MODE1_EXTCLK == 0x40);
  CHECK(!still_set_up(MODE1_AI | MODE1_EXTCLK, p50, p50));
  CHECK(still_set_up(MODE1_AI, p50, p50));

  uint16_t prev_on = 0;
  for (uint8_t ch = 0; ch < 16; ++ch) {
    const uint16_t on = channel_on_tick(ch);
    if (ch > 0) CHECK(on > prev_on && on - prev_on == CHANNEL_PHASE_STEP);
    prev_on = on;
    const uint16_t pulses[] = {500, 1500, 2500};
    for (uint16_t us : pulses) {
      const uint16_t ticks = ticks_for(us, p50);
      const uint16_t off = channel_off_tick(ch, ticks);
      CHECK(on < 4096 && off < 4096);
      CHECK(off > on && off - on == ticks);  // exact width, no wraparound at 50 Hz
    }
    // Wraparound modulo 4096 still preserves exact width for extreme pulse_ticks
    const uint16_t off_wrap = channel_off_tick(ch, 4000);
    CHECK(((off_wrap + 4096 - on) & 0x0FFF) == 4000);
  }
  std::printf("done failures=%d\n", failures);
  return failures ? 1 : 0;
}
"""
    out = _compile_and_run_cpp(tmp_path, "test_pca9685_audit", cpp)
    assert "failures=0" in out
    pca_cpp = (FW / "src" / "pca9685.cpp").read_text()
    assert "channel_on_tick(" in pca_cpp and "channel_off_tick(" in pca_cpp


def test_firmware_header_comment_parse_joint_whitespace_and_sim_backward_tick(tmp_path: Path):
    """hand1-firmware-app-10: controller.h documents TRIM_SLEW_DEG_PER_S, C++ parse_joint rejects
    leading vertical-tab/form-feed whitespace matching app/sim.py, and SimulatedHand.tick() clamps
    backward timestamps to dt_ms = 0."""
    hdr = (FW / "src" / "controller.h").read_text()
    c_block = hdr.split("C <joint> <trim>", 1)[1].split("V                   ", 1)[0]
    assert "TRIM_SLEW_DEG_PER_S" in c_block and "SLEW_DEG_PER_S" not in c_block.replace("TRIM_SLEW_DEG_PER_S", "")

    # Backward tick in SimulatedHand must not move target/estimate away from goal
    sim = SimulatedHand()
    sim.begin(100)
    assert sim.handle("E", 100)[0]
    assert sim.handle("S J02 50", 100)[0]
    sim.tick(110)
    t_after = sim.target[1]
    e_after = sim.estimate[1]
    assert t_after > 0.0 and e_after > 0.0
    sim.tick(50)  # backward timestamp: dt_ms must clamp to 0, not negative
    assert sim.target[1] == t_after and sim.estimate[1] == e_after

    # parse_joint rejects \v / \f leading whitespace in both C++ and Python
    for bad in ("S J\v1 10", "S \f1 10"):
        assert not sim.handle(bad, 110)[0]

    cpp = r"""
#include <cstdio>

#include "src/controller.h"

struct FakeOut : hand1::Output {
  bool set_pulse(uint8_t, uint8_t, uint16_t) override { return true; }
  void all_off() override {}
  void enable_outputs() override {}
  bool save_calibration(const hand1::Calibration &) override { return true; }
  bool board_setup(uint8_t) override { return true; }
  bool board_check(uint8_t) override { return true; }
  float rail_volts() override { return 5.5f; }
};

static int failures = 0;
#define CHECK(c) do { if (!(c)) { ++failures; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

int main() {
  FakeOut out;
  hand1::Controller c(out);
  char r[REPLY_MAX_LEN];
  c.begin(nullptr, 0);
  CHECK(!c.handle("S J\v1 10", 0, r, sizeof r));
  CHECK(!c.handle("S \f1 10", 0, r, sizeof r));
  CHECK(c.handle("S J01 5", 0, r, sizeof r));
  CHECK(c.handle("S 1 5", 0, r, sizeof r));
  std::printf("done failures=%d\n", failures);
  return failures ? 1 : 0;
}
"""
    out = _compile_and_run_cpp(
        tmp_path,
        "test_parse_joint_ws",
        cpp,
        [FW / "src" / "controller.cpp", FW / "src" / "kinematics.cpp"],
    )
    assert "failures=0" in out


# --- hand1-firmware-app-2: teleop _finger_angles() high-flexion gimbal-lock fix ---
def _unclamped_landmarks(q: dict[str, float], scale: float = 0.001) -> "np.ndarray":
    import numpy as np

    from app import teleop
    from cad import kinematics as K

    a = dict(K.HOME)
    a.update(q)
    for n in teleop.ARM_JOINTS:
        a[n] = 0.0
    sk = K.skeleton(a, strict=False)
    pts = np.zeros((21, 3))
    pts[list(teleop.THUMB_IDS)] = sk["thumb"][1:5]
    for f, ids in teleop.FINGER_IDS.items():
        pts[list(ids)] = sk[f][1:5]
    return scale * pts


def test_teleop_tight_fist_past_90_deg_does_not_flip_pip_or_abduction():
    """hand1-firmware-app-2: curling fingers past 90 deg MCP flex must not flip the flexion axis
    or snap PIP from 95 deg to 0 deg, nor corrupt abduction at MCP=105 deg."""
    from app import teleop

    base = {"index_mcp_abd": 6.0, "middle_mcp_abd": -3.0, "ring_mcp_abd": 4.0, "pinky_mcp_abd": -8.0}
    for mcp_deg in (85.0, 92.0, 105.0):
        truth = {
            **base,
            **{f"{f}_mcp_flex": mcp_deg for f in P.FINGER_NAMES},
            **{f"{f}_pip_flex": 95.0 for f in P.FINGER_NAMES},
        }
        lm = _unclamped_landmarks(truth, scale=0.001)
        q = teleop.retarget(lm, base=base)
        for f in P.FINGER_NAMES:
            assert q[f"{f}_mcp_flex"] == pytest.approx(min(mcp_deg, 90.0), abs=0.1), (mcp_deg, f)
            assert q[f"{f}_pip_flex"] == pytest.approx(95.0, abs=0.2), (mcp_deg, f)
            assert q[f"{f}_mcp_abd"] == pytest.approx(base[f"{f}_mcp_abd"], abs=1e-6), (mcp_deg, f)


def test_teleop_noisy_fist_never_snaps_pip_open():
    """hand1-firmware-app-2: at the fist preset (MCP=85, PIP=95) with 3 mm MediaPipe noise,
    0/400 finger readings should snap PIP below 20 deg (was 68/400 = 17%)."""
    import numpy as np

    from app import teleop
    from app.poses import load_presets

    fist = load_presets()["fist"]
    clean = teleop.landmarks_from_pose(fist, scale=0.001)  # metres (1 mm = 0.001)
    rng = np.random.default_rng(42)
    pip_errors = []
    snaps = 0
    for _ in range(100):
        noisy = clean + rng.normal(scale=0.003, size=clean.shape)
        q = teleop.retarget(noisy, base=fist)
        for f in P.FINGER_NAMES:
            pip = q[f"{f}_pip_flex"]
            if pip < 20.0:
                snaps += 1
            pip_errors.append(abs(pip - 95.0))
    assert snaps == 0, f"PIP snapped open (<20 deg) {snaps}/400 times"
    assert float(np.percentile(pip_errors, 90)) < 25.0


# --- hand1-firmware-app-12: direct thumb FK parity/speed and TeleopFilter ---
def test_teleop_direct_thumb_fk_matches_skeleton_and_runs_fast(monkeypatch):
    """hand1-firmware-app-12: _thumb_bone_dirs matches cad.kinematics.skeleton to machine precision,
    _fit_thumb() never calls K.skeleton(), and retarget() stays fast."""
    import time

    import numpy as np

    from app import teleop
    from cad import kinematics as K

    rng = np.random.default_rng(123)
    for _ in range(30):
        j13 = float(rng.uniform(0.0, 90.0))
        j14 = float(rng.uniform(0.0, 60.0))
        j15 = float(rng.uniform(0.0, 80.0))
        fast = teleop._thumb_bone_dirs(j13, j14, j15)
        sk = K.skeleton({"thumb_cmc_rot": j13, "thumb_cmc_abd": j14, "thumb_mcp_flex": j15}, strict=False)["thumb"]
        ref = [teleop._unit(sk[i + 1] - sk[i]) for i in (1, 2, 3)]
        for a, b in zip(fast, ref):
            assert np.allclose(a, b, atol=1e-12)

    # Benchmark 20 retarget frames, proving K.skeleton is never called during retarget()
    lms = [
        teleop.landmarks_from_pose(
            {
                "index_mcp_flex": float(rng.uniform(0, 85)),
                "index_pip_flex": float(rng.uniform(0, 95)),
                "thumb_cmc_rot": float(rng.uniform(0, 90)),
                "thumb_cmc_abd": float(rng.uniform(0, 60)),
                "thumb_mcp_flex": float(rng.uniform(0, 80)),
            },
            scale=0.001,
        )
        for _ in range(20)
    ]
    monkeypatch.setattr(K, "skeleton", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("retarget called K.skeleton")))
    teleop.retarget(lms[0])  # warm up
    t0 = time.perf_counter()
    for lm in lms:
        teleop.retarget(lm)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / len(lms)
    assert avg_ms < 10.0, f"retarget() too slow: {avg_ms:.2f} ms/frame"


def test_teleop_filter_smooths_jitter_and_rejects_single_frame_flip():
    """hand1-firmware-app-12: TeleopFilter attenuates jitter, rejects single-frame handedness-flip
    glitches, tracks genuine multi-frame transitions, and resets cleanly."""
    import numpy as np

    from app import teleop
    from app.poses import load_presets
    from cad import kinematics as K

    fist = load_presets()["fist"]
    open_pose = dict(K.HOME)
    filt = teleop.TeleopFilter(alpha=0.4, outlier_deg=45.0)

    # First frame initializes directly
    q0 = filt.update(fist)
    assert q0["index_pip_flex"] == pytest.approx(95.0)

    # Single-frame handedness glitch (fist -> open -> fist): completely rejected
    q_glitch = filt.update(open_pose)
    assert q_glitch["index_pip_flex"] == pytest.approx(95.0)
    assert q_glitch["middle_mcp_flex"] == pytest.approx(85.0)
    q_back = filt.update(fist)
    assert q_back["index_pip_flex"] == pytest.approx(95.0)

    # Genuine transition (multiple consecutive open frames): confirmed and converges smoothly
    for _ in range(15):
        q = filt.update(open_pose)
    assert q["index_pip_flex"] < 5.0 and q["middle_mcp_flex"] < 5.0

    # Jitter smoothing: output std < input std
    filt.reset()
    rng = np.random.default_rng(7)
    raw_vals, filt_vals = [], []
    for _ in range(80):
        noise = float(rng.normal(0.0, 4.0))
        raw = dict(K.HOME, index_mcp_flex=min(max(45.0 + noise, 0.0), 90.0))
        raw_vals.append(raw["index_mcp_flex"])
        filt_vals.append(filt.update(raw)["index_mcp_flex"])
    assert float(np.std(filt_vals[10:])) < 0.75 * float(np.std(raw_vals[10:]))

    # Reset clears state so next frame starts clean
    filt.reset()
    assert filt.update(fist)["index_pip_flex"] == pytest.approx(95.0)


# --- hand1-firmware-app-3, -4, -10 (poses/App.close), -12 (App filter wiring) ---
def _make_gui(tmp_path: Path, link, **kw):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")
    from app.client import HandClient
    from app.main import App
    from app.poses import PoseStore

    root.withdraw()
    hc = HandClient(link)
    app = App(root, hc, link, store=PoseStore(tmp_path / "p.json"), **kw)
    return root, hc, app


def test_gui_errors_persist_across_status_queries(tmp_path: Path):
    """hand1-firmware-app-3: 200 ms Q polling must not wipe ERR board B not answering (Meter Check #10),
    ERR no servo power, or pose-save errors."""
    from types import SimpleNamespace

    from app.client import ManualClock, SimLink

    clock = ManualClock()
    link = SimLink(clock=clock)
    root, hc, app = _make_gui(tmp_path, link)
    try:
        # 1) Meter Check #10: board B unplugged -> Enable -> ERR board B not answering survives Q ticks
        link.sim.boards_answer[1] = False
        app.enable()
        assert "ERR board B not answering" in app.status.get()
        for _ in range(3):
            clock.advance(250)
            app.last_query = 0
            app.step()
        assert "ERR board B not answering" in app.status.get()

        # Reconnecting board B and enabling succeeds and clears the error
        link.sim.boards_answer[1] = True
        app.enable()
        assert "ERR board B not answering" not in app.status.get()
        assert link.sim.enabled

        # 2) Rail low -> Enable -> ERR no servo power survives Q ticks
        app.stop()
        link.sim.rail_v = 0.0
        app.enable()
        assert "ERR no servo power" in app.status.get()
        clock.advance(250)
        app.last_query = 0
        app.step()
        assert "ERR no servo power" in app.status.get()
        link.sim.rail_v = P.SERVO_BUS_V

        # 3) Save pose error survives Q ticks
        app.simpledialog = SimpleNamespace(askstring=lambda *_a, **_k: "bad_pose")
        app.pose["index_mcp_flex"] = 999.0  # invalid angle
        app.save_pose()
        assert "pose not saved" in app.status.get()
        app.pose["index_mcp_flex"] = 0.0
        clock.advance(250)
        app.last_query = 0
        app.step()
        assert "pose not saved" in app.status.get()
    finally:
        app.close()


def test_gui_camera_preserves_wrist_sliders_and_clears_stale_pre_enable_frames(tmp_path: Path, monkeypatch):
    """hand1-firmware-app-4: tracked hand poses must never overwrite wrist/roll slider drags,
    enable() must discard pre-enable and in-flight frames, and camera_loop() must not call
    root.after() off the main thread."""
    import threading

    from app import teleop
    from app.client import ManualClock, SimLink
    from app.poses import load_presets
    from cad import kinematics as K

    clock = ManualClock()
    link = SimLink(clock=clock)
    root, hc, app = _make_gui(tmp_path, link)
    try:
        fist = K.clamp(load_presets()["fist"])

        # 1) Stale pre-enable frame sitting in teleop_pose is cleared by enable()
        app.teleop_pose = dict(fist)
        app.enable()
        app.step()
        assert app.pose == K.HOME, "stale pre-enable teleop_pose was applied on Enable"

        # 2) Wrist/roll slider drags are never overwritten by tracked hand poses
        app.on_slider("wrist_pitch", -8.0)
        app.on_slider("wrist_yaw", 15.0)
        app.on_slider("forearm_roll", 45.0)
        app.teleop_pose = dict(fist)  # has wrist_pitch=0, wrist_yaw=0, forearm_roll=0
        app.step()
        assert app.pose["index_mcp_flex"] == 85.0
        assert app.pose["wrist_pitch"] == -8.0
        assert app.pose["wrist_yaw"] == 15.0
        assert app.pose["forearm_roll"] == 45.0

        # 3) In-flight retarget() started before enable()/stop() is discarded after generation bump
        started = threading.Event()
        release_retarget = threading.Event()
        lm = teleop.landmarks_from_pose(fist, scale=0.001)

        def fake_camera(_cam, stop=None):
            yield lm

        real_retarget = teleop.retarget

        def slow_retarget(pts, base=None):
            started.set()
            release_retarget.wait(timeout=2.0)
            return real_retarget(pts, base=base)

        monkeypatch.setattr(teleop, "camera_landmarks", fake_camera)
        monkeypatch.setattr(teleop, "retarget", slow_retarget)

        app.stop()
        t = threading.Thread(target=app.camera_loop, args=(0,))
        t.start()
        assert started.wait(timeout=2.0)
        app.enable()  # bumps generation while slow_retarget is in flight
        release_retarget.set()
        t.join(timeout=2.0)
        assert not t.is_alive()
        app.step()
        assert app.pose == K.HOME, "in-flight pre-enable frame leaked past enable()"

        # 4) camera_loop() RuntimeError never calls root.after() from worker thread, and persists across Q ticks
        main_tid = threading.get_ident()
        bad_after_calls: list[int] = []
        orig_after = root.after

        def guarded_after(*args, **kwargs):
            if threading.get_ident() != main_tid:
                bad_after_calls.append(threading.get_ident())
            return orig_after(*args, **kwargs)

        monkeypatch.setattr(root, "after", guarded_after)

        def failing_camera(_cam, stop=None):
            raise RuntimeError("camera 0 did not open")
            yield  # pragma: no cover

        monkeypatch.setattr(teleop, "camera_landmarks", failing_camera)
        t2 = threading.Thread(target=app.camera_loop, args=(0,))
        t2.start()
        t2.join(timeout=2.0)
        assert not bad_after_calls, "camera_loop called root.after() off the main thread"
        clock.advance(250)
        app.last_query = 0
        app.step()
        assert "camera: camera 0 did not open" in app.status.get()
        clock.advance(250)
        app.last_query = 0
        app.step()
        assert "camera: camera 0 did not open" in app.status.get()
    finally:
        app.close()


def test_camera_landmarks_releases_capture_on_stop_event_with_no_hand(monkeypatch):
    """hand1-firmware-app-4: camera_landmarks(stop=event) must exit and call cap.release()
    promptly even when no hand is ever detected."""
    import sys
    import threading
    from types import SimpleNamespace

    from app import teleop

    released = threading.Event()
    frames_read = threading.Event()

    class FakeCap:
        def __init__(self, _cam):
            self.opened = True

        def isOpened(self):
            return self.opened

        def read(self):
            frames_read.set()
            return True, "frame"

        def release(self):
            self.opened = False
            released.set()

    class FakeHands:
        def __init__(self, **_kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

        def process(self, _img):
            return SimpleNamespace(multi_hand_world_landmarks=None, multi_handedness=None)

    fake_cv2 = SimpleNamespace(VideoCapture=FakeCap, COLOR_BGR2RGB=1, cvtColor=lambda f, _c: f)
    fake_mp = SimpleNamespace(solutions=SimpleNamespace(hands=SimpleNamespace(Hands=FakeHands)))
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)

    stop = threading.Event()
    err: list[Exception] = []

    def worker():
        try:
            for _ in teleop.camera_landmarks(0, stop=stop):
                pass
        except Exception as exc:  # noqa: BLE001
            err.append(exc)

    th = threading.Thread(target=worker)
    th.start()
    assert frames_read.wait(timeout=2.0)
    stop.set()
    th.join(timeout=2.0)
    assert not th.is_alive(), "camera_landmarks hung when no hand was visible"
    assert not err, err
    assert released.is_set(), "VideoCapture.release() was not called"


def test_poses_interpolate_nan_posestore_write_rollback_and_app_close_after_destroy(tmp_path: Path, monkeypatch):
    """hand1-firmware-app-10: poses.interpolate rejects NaN/inf, PoseStore does not mutate memory
    on write failure, App handles PoseStore OSError/KeyError, and App.close() still closes the link
    if root is already destroyed and hc.stop() raises LinkError."""
    from types import SimpleNamespace

    from app import poses
    from app.client import LinkError, ManualClock, SimLink

    # 1) interpolate rejects NaN and inf
    fist = poses.load_presets()["fist"]
    for bad_t in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            poses.interpolate({}, fist, bad_t)

    # 2) PoseStore write failure rolls back / does not mutate in-memory poses
    store = poses.PoseStore(tmp_path / "poses.json")
    store.save("ok", fist)
    monkeypatch.setattr(store, "_write", lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        store.save("second", fist)
    assert store.names() == ["ok"]
    with pytest.raises(OSError):
        store.delete("ok")
    assert store.names() == ["ok"]

    # 3) App.save_pose() / delete_pose() catch OSError cleanly without crashing
    clock = ManualClock()

    class ClosingLink(SimLink):
        def __init__(self) -> None:
            super().__init__(clock=clock)
            self.closed = False
            self.fail_x = False

        def request(self, line: str, timeout_s: float | None = None) -> str:
            if self.fail_x and line == "X":
                raise LinkError("cable pulled")
            return super().request(line, timeout_s)

        def close(self) -> None:
            self.closed = True

    link = ClosingLink()
    root, hc, app = _make_gui(tmp_path, link)
    app.store.save("saved", fist)
    app.refresh_list()
    monkeypatch.setattr(app.store, "_write", lambda *_a, **_k: (_ for _ in ()).throw(OSError("read-only fs")))
    app.simpledialog = SimpleNamespace(askstring=lambda *_a, **_k: "new_pose")
    app.save_pose()
    assert "pose not saved" in app.status.get()
    app.listbox.selection_set(0)
    app.delete_pose()
    assert "pose not deleted" in app.status.get()

    # 4) App.close() when root is already destroyed and hc.stop() fails still closes link cleanly
    link.fail_x = True
    root.destroy()
    app.close()  # must not raise TclError
    assert link.closed


# --- hand1-firmware-app-5: presets stay inside C21 yaw-rope eyelet contact envelope ---
def test_presets_stay_inside_c21_yaw_rope_contact_envelope():
    """hand1-firmware-app-5: every preset must keep wrist pitch strictly below both yaw ropes'
    eyelet lug contact angles (cad.wrist.yaw_rope_contact_deg) and inside docs/assembly.md:198."""
    from app.poses import load_presets
    from cad import wrist

    presets = load_presets()
    assert "wrist_wave" in presets
    wave = presets["wrist_wave"]
    assert wave["wrist_pitch"] != 0.0 and wave["wrist_yaw"] != 0.0 and wave["forearm_roll"] != 0.0
    for name, q in presets.items():
        pitch = abs(q["wrist_pitch"])
        yaw = q["wrist_yaw"]
        if pitch == 0.0:
            continue
        limit = min(wrist.yaw_rope_contact_deg(yaw), wrist.yaw_rope_contact_deg(-yaw))
        assert pitch < limit, f"{name}: |wrist_pitch|={pitch} >= C21 yaw-rope contact {limit:.2f} at yaw={yaw}"
        assert (abs(yaw) <= 5.0 and pitch <= 25.0) or pitch <= 8.0, (
            f"{name}: violates docs/assembly.md:198 safe hold box (pitch={q['wrist_pitch']}, yaw={yaw})"
        )


# --- hand1-firmware-app-6: exact reply checks and NUL-byte rejection ---
def test_hand_client_exact_replies_and_nul_byte_rejection():
    """hand1-firmware-app-6: save_trims()/reset_trims()/enable()/stop()/heartbeat() validate exact
    replies, and both HandClient.request() and SimulatedHand.handle() reject NUL bytes."""
    from app.client import HandClient, HandError

    class FixedReply:
        def __init__(self, reply: str) -> None:
            self.reply = reply

        def request(self, _line: str, _timeout_s: float | None = None) -> str:
            return self.reply

    # save_trims / reset_trims must reject wrong OK C replies
    for bad in ("OK C J02 1.50", "OK C R", "OK C S extra"):
        with pytest.raises(HandError):
            HandClient(FixedReply(bad)).save_trims()
    HandClient(FixedReply("OK C S")).save_trims()

    for bad in ("OK C J02 1.50", "OK C S", "OK C R extra"):
        with pytest.raises(HandError):
            HandClient(FixedReply(bad)).reset_trims()
    HandClient(FixedReply("OK C R")).reset_trims()

    # set_trim must reject OK C S / OK C R
    for bad in ("OK C S", "OK C R"):
        with pytest.raises(HandError):
            HandClient(FixedReply(bad)).set_trim("J02", 1.5)
    HandClient(FixedReply("OK C J02 1.50")).set_trim("J02", 1.5)

    # Parameterless E / X / H require exact match
    with pytest.raises(HandError):
        HandClient(FixedReply("OK E extra")).enable()
    with pytest.raises(HandError):
        HandClient(FixedReply("OK X extra")).stop()
    with pytest.raises(HandError):
        HandClient(FixedReply("OK H extra")).heartbeat()

    # HandClient.request() rejects NUL bytes
    hc = HandClient(FixedReply("OK H"))
    for bad in ("H\x00X", "\x00", "S J02 10\x00"):
        with pytest.raises(ValueError):
            hc.request(bad)

    # SimulatedHand.handle() mirrors firmware LineReader BAD_BYTE on NUL
    sim = SimulatedHand()
    sim.begin(0)
    ok, reply = sim.handle("X\x00H", 0)
    assert not ok and reply == "ERR bad byte in line"


# --- hand1-firmware-app-9 & -12 (SerialLink write-timeout recovery, reconnect, hold_until_enter) ---
def test_serial_link_recovers_from_partial_write_timeout_before_emergency_stop():
    """hand1-firmware-app-9: after a partial write timeout leaves truncated bytes in the Pico's
    LineReader buffer, the very next request('X') flushes the partial line and succeeds with 'OK X'."""
    from app.client import LinkError, SerialLink

    class PartialLinePort:
        """Simulates a Pico LineReader + Controller attached to a serial port whose first write
        leaves a truncated command without newline and raises OSError."""

        def __init__(self, truncate_on_first: bool = True) -> None:
            self.sim = SimulatedHand()
            self.sim.begin(0)
            self.sim.handle("E", 0)
            self.line_buf = bytearray()
            self.rx_lines: list[bytes] = []
            self.timeout = 0.05
            self.truncate_on_first = truncate_on_first
            self.out_resets = 0

        def reset_input_buffer(self) -> None:
            self.rx_lines.clear()

        def reset_output_buffer(self) -> None:
            self.out_resets += 1

        def _feed_pico(self, data: bytes) -> None:
            for b in data:
                if b in (10, 13):
                    if self.line_buf:
                        _, rep = self.sim.handle(self.line_buf.decode("ascii"), 10)
                        self.rx_lines.append((rep + "\r\n").encode("ascii"))
                        self.line_buf.clear()
                else:
                    self.line_buf.append(b)

        def write(self, data: bytes) -> int:
            if self.truncate_on_first:
                self.truncate_on_first = False
                if len(data) > 6:
                    self._feed_pico(data[:10])  # partial line without \n left in Pico LineReader
                raise OSError("write timeout")
            self._feed_pico(data)
            return len(data)

        def readline(self) -> bytes:
            return self.rx_lines.pop(0) if self.rx_lines else b""

    # Subcase A: partial bytes left in Pico LineReader
    link = SerialLink.__new__(SerialLink)
    link.timeout_s = 0.05
    link.ser = PartialLinePort(truncate_on_first=True)
    with pytest.raises(LinkError):
        link.request("P " + " ".join(["10.00"] * len(P.JOINTS)))
    assert link.ser.out_resets == 1
    assert link.request("X") == "OK X"
    assert not link.ser.sim.enabled and link.ser.sim.reason == "host"

    # Subcase B: write() failed before any byte reached Pico (empty LineReader)
    link2 = SerialLink.__new__(SerialLink)
    link2.timeout_s = 0.05
    port2 = PartialLinePort(truncate_on_first=False)
    # Fail on a short command so 0 bytes hit _feed_pico
    orig_write = port2.write
    first = [True]

    def fail_zero(data: bytes) -> int:
        if first[0]:
            first[0] = False
            raise OSError("write timeout")
        return orig_write(data)

    port2.write = fail_zero
    link2.ser = port2
    with pytest.raises(LinkError):
        link2.request("H")
    assert link2.request("X") == "OK X"
    assert not port2.sim.enabled


def test_serial_link_reconnect_reopens_without_auto_enabling(monkeypatch):
    """hand1-firmware-app-12: SerialLink.reconnect() closes the old port, reopens with the same
    parameters, clears dirty TX state, and never sends E."""
    import serial

    from app.client import SerialLink

    opened: list[object] = []

    class FakeSer:
        def __init__(self, port, baud, **kw) -> None:
            self.port, self.baud, self.kw = port, baud, kw
            self.closed = False
            self.writes: list[bytes] = []
            self.timeout = kw["timeout"]
            opened.append(self)

        def reset_input_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            return len(data)

        def readline(self) -> bytes:
            return b"OK H\r\n"

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(serial, "Serial", FakeSer)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    link = SerialLink("/dev/null", baud=115200, timeout_s=0.05)
    link._dirty_tx = True
    link.reconnect()
    assert len(opened) == 2
    assert opened[0].closed and not opened[1].closed
    assert not link._dirty_tx
    assert opened[1].writes == []  # never auto-enables outputs


def test_hold_until_enter_tolerates_single_drop_and_stops_or_warns_honestly(monkeypatch, capsys):
    """hand1-firmware-app-9: hold_until_enter() tolerates one transient LinkError heartbeat,
    sends hc.stop() on persistent failure, and warns to wait 300 ms when stop cannot be confirmed."""
    import time

    from app.client import HandClient, LinkError, SimLink, hold_until_enter

    # 1) Single transient LinkError does not abort the hold
    class FlakyOnce(HandClient):
        def __init__(self, link) -> None:
            super().__init__(link)
            self.calls = 0

        def heartbeat(self) -> None:
            self.calls += 1
            if self.calls == 1:
                raise LinkError("one transient drop")
            super().heartbeat()

    hc1 = FlakyOnce(SimLink())
    monkeypatch.setattr("builtins.input", lambda _p: time.sleep(0.18))
    hold_until_enter(hc1, "measure")
    assert hc1.calls >= 2 and hc1.query().enabled

    # 2) Persistent LinkError on heartbeat with working stop() actually stops outputs immediately
    class DropHeartbeat(HandClient):
        def heartbeat(self) -> None:
            raise LinkError("no reply to 'H'")

    link2 = SimLink()
    hc2 = DropHeartbeat(link2)
    monkeypatch.setattr("builtins.input", lambda _p: time.sleep(0.2))
    with pytest.raises(LinkError):
        hold_until_enter(hc2, "measure")
    out2 = capsys.readouterr().out
    assert not link2.sim.enabled and link2.sim.reason == "host"
    assert "the joint is limp" in out2 and "X confirmed" in out2

    # 3) Dead link (both heartbeat and stop fail): warns to wait COMMAND_TIMEOUT_MS, never claims already off
    class DeadLink(HandClient):
        def heartbeat(self) -> None:
            raise LinkError("cable pulled")

        def stop(self) -> None:
            raise LinkError("cable pulled")

    hc3 = DeadLink(SimLink())
    monkeypatch.setattr("builtins.input", lambda _p: time.sleep(0.2))
    with pytest.raises(LinkError):
        hold_until_enter(hc3, "measure")
    out3 = capsys.readouterr().out
    assert str(P.COMMAND_TIMEOUT_MS) in out3
    assert "stop not confirmed" in out3.lower()
    assert "the outputs are off" not in out3.lower()


def test_gui_camera_loop_filters_single_frame_glitch_end_to_end(tmp_path: Path, monkeypatch):
    """hand1-firmware-app-12 & -13: App.camera_loop() routes frames through TeleopFilter so a
    single-frame handedness glitch does not snap live sliders open."""
    import threading

    from app import teleop
    from app.client import ManualClock, SimLink
    from app.poses import load_presets
    from cad import kinematics as K

    clock = ManualClock()
    link = SimLink(clock=clock)
    root, hc, app = _make_gui(tmp_path, link)
    try:
        fist = load_presets()["fist"]
        lm_fist = teleop.landmarks_from_pose(fist, scale=0.001)
        lm_open = teleop.landmarks_from_pose(K.HOME, scale=0.001)

        step_ev = threading.Event()
        frames = [lm_fist, lm_open, lm_fist]

        def scripted_camera(_cam, stop=None):
            for lm in frames:
                yield lm
                step_ev.wait(timeout=2.0)
                step_ev.clear()

        monkeypatch.setattr(teleop, "camera_landmarks", scripted_camera)
        app.enable()

        # Run camera_loop in a worker thread, stepping the GUI after each frame
        delivered = threading.Event()
        orig_update = app.teleop_filter.update

        def track_update(pose):
            res = orig_update(pose)
            delivered.set()
            return res

        monkeypatch.setattr(app.teleop_filter, "update", track_update)

        t = threading.Thread(target=app.camera_loop, args=(0,))
        t.start()
        for idx in range(len(frames)):
            assert delivered.wait(timeout=2.0), f"frame {idx} never reached TeleopFilter"
            delivered.clear()
            app.step()
            # Every step (including after the single open-hand glitch frame) must stay in fist!
            assert app.pose["index_pip_flex"] == pytest.approx(95.0, abs=0.5), f"frame {idx}: {app.pose['index_pip_flex']}"
            step_ev.set()
        t.join(timeout=2.0)
        assert not t.is_alive()
    finally:
        app.close()





