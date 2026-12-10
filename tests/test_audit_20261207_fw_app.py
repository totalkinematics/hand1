"""Regression tests for the 2026-12-07 hand1 firmware and control app audit (hand1-firmware-app-1..13)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from app.sim import SimulatedHand
from cad import parameters as P

if TYPE_CHECKING:
    import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FW = ROOT / "firmware"


def _make_serial_link(
    ser: object,
    *,
    timeout_s: float = 0.05,
    dirty_tx: bool = False,
    sync_seq: int = 0,
    port_name: str | None = "/dev/null",
):
    import contextlib
    import unittest.mock as mock

    import serial

    from app.client import SerialLink

    reset_cm = (
        mock.patch.object(ser, "reset_input_buffer", lambda: None)
        if hasattr(ser, "reset_input_buffer")
        else contextlib.nullcontext()
    )
    with mock.patch.object(serial, "Serial", lambda *_a, **_kw: ser), mock.patch("time.sleep"), reset_cm:
        link = SerialLink(port_name or "/dev/null", timeout_s=timeout_s)
    link._dirty_tx = dirty_tx
    link._sync_seq = sync_seq
    link._port_name = port_name
    return link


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
        "-ffp-contract=off",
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


def _tk_subprocess_preamble(*, pin_sigint: bool = False) -> str:
    """Shared preamble for isolated Tk subprocess harnesses: adds ROOT to sys.path, enables
    the macOS background-only Tk hook (preventing visible windows / focus theft on macOS),
    and when *pin_sigint* is True installs signal.default_int_handler so real-SIGINT tests
    stay hermetic even when pytest itself inherits SIG_IGN (OPUS-R29-3, OPUS-R30-3)."""
    lines = [
        "import sys",
        f"sys.path.insert(0, {str(ROOT)!r})",
        "from tests.conftest import install_macos_background_tk",
        "install_macos_background_tk()",
    ]
    if pin_sigint:
        lines.insert(0, "import signal")
        lines.insert(2, "signal.signal(signal.SIGINT, signal.default_int_handler)")
    return "\n".join(lines) + "\n"


# --- hand1-firmware-app-1 & hand1-firmware-app-7: non-blocking TX and tick-before-command ---
def test_firmware_ino_uses_non_blocking_tx_and_ticks_before_commands():
    """hand1-firmware-app-1, -7 & NEON-3: firmware.ino must never call blocking Serial.println() in loop(),
    must run controller.tick() before reader.pump(), and must sample millis() AFTER controller.handle()
    before stamping ReplyTx (so a 45-400 ms C S flash erase or slow I2C fault never burns the TX stall window)."""
    ino = (FW / "firmware.ino").read_text()
    loop_body = ino.split("void loop()", 1)[1]
    assert "Serial.println(" not in loop_body, "blocking Serial.println() can stall RP2040 TinyUSB CDC for 1.0 s"
    assert "controller.tick(" in loop_body and "reader.pump(" in loop_body
    assert loop_body.index("controller.tick(") < loop_body.index("reader.pump("), (
        "controller.tick() must run before reader.pump() so a buffered command cannot suppress a timeout stop"
    )
    line_case = loop_body.split("LineReader::LINE:", 1)[1].split("break;", 1)[0]
    assert (
        "hand1::serve_line(controller, reply_tx, Serial, reader.line(), reply_buf, sizeof reply_buf, millis);"
        in line_case
    ), "firmware.ino must delegate LineReader::LINE to hand1::serve_line(..., millis) so post-handle tx_now and blocked_ms are host-tested"
    bad_byte_case = loop_body.split("LineReader::BAD_BYTE:", 1)[1].split("break;", 1)[0]
    assert 'reply_tx.send_line("ERR bad byte in line",' in bad_byte_case
    too_long_case = loop_body.split("LineReader::TOO_LONG:", 1)[1].split("break;", 1)[0]
    assert 'reply_tx.send_line("ERR line too long",' in too_long_case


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
      if (now == 30) CHECK(tx.pending() && tx.dropped() == 0);  // 30 ms pause stays alive (< STALL_TIMEOUT_MS)
      if (now == hand1::ReplyTx::STALL_TIMEOUT_MS + 5) CHECK(!tx.pending() && tx.dropped() == 1);  // dropped after stall timeout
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
    for (int p = 0; p < 10 && tx.pending(); ++p) {
      ser.avail_write = 256;
      tx.pump(ser, 1 + (uint32_t)p);
    }
    CHECK(!tx.pending() && tx.dropped() == 0);  // healthy pipelined L + OK X both complete intact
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
      const ChannelCounts c = channel_counts(ch, ticks);
      CHECK(c.on == on && c.on < 4096 && c.off < 4096);
      CHECK(c.off > c.on && c.off - c.on == ticks);  // exact width, no wraparound at 50 Hz
    }
    // Wraparound modulo 4096 still preserves exact width for extreme pulse_ticks
    const ChannelCounts c_wrap = channel_counts(ch, 4000);
    CHECK(c_wrap.on == on && ((c_wrap.off + 4096 - c_wrap.on) & 0x0FFF) == 4000);
  }
  std::printf("done failures=%d\n", failures);
  return failures ? 1 : 0;
}
"""
    out = _compile_and_run_cpp(tmp_path, "test_pca9685_audit", cpp)
    assert "failures=0" in out
    pca_cpp = (FW / "src" / "pca9685.cpp").read_text()
    assert "channel_counts(" in pca_cpp


def test_firmware_header_comment_parse_joint_whitespace_and_u32_wraparound_tick(tmp_path: Path):
    """hand1-firmware-app-10 & NEON-R11-1: controller.h documents TRIM_SLEW_DEG_PER_S, C++
    parse_joint rejects leading vertical-tab/form-feed whitespace matching app/sim.py, and
    SimulatedHand.tick() matches C++ Controller::tick()'s modular uint32_t wraparound contract
    (dt_ms = min((now - last) & 0xFFFFFFFF, 100)) identically across timeout wraparound and
    true 32-bit millis() rollover."""
    hdr = (FW / "src" / "controller.h").read_text()
    c_block = hdr.split("C <joint> <trim>", 1)[1].split("V                   ", 1)[0]
    assert "TRIM_SLEW_DEG_PER_S" in c_block and "SLEW_DEG_PER_S" not in c_block.replace("TRIM_SLEW_DEG_PER_S", "")

    # Case A: tick(50) after begin/E/S at 100 and tick(110): unsigned (50 - 100) & 0xFFFFFFFF > 300 ms
    # trips timeout stop before slewing, leaving target/estimate unchanged.
    sim = SimulatedHand()
    sim.begin(100)
    assert sim.handle("E", 100)[0]
    assert sim.handle("S J02 50", 100)[0]
    sim.tick(110)
    t_after = sim.target[1]
    e_after = sim.estimate[1]
    assert t_after > 0.0 and e_after > 0.0
    sim.tick(50)
    assert not sim.enabled and sim.reason == "timeout"
    assert sim.target[1] == t_after and sim.estimate[1] == e_after
    q_case_a = sim.handle("Q", 50)[1]

    # Case B: true uint32_t millis() rollover (0xFFFFFFF0 -> 0xFFFFFFFA -> 0x00000004 -> 0x000000CC):
    # 10 ms step across 0xFFFFFFFF->0 slews normally, and a 200 ms step clamps dt_ms to 100 ms while
    # remaining inside the 300 ms command timeout.
    sim_w = SimulatedHand()
    sim_w.begin(0xFFFFFFF0)
    assert sim_w.handle("E", 0xFFFFFFF0)[0]
    assert sim_w.handle("S J02 50", 0xFFFFFFF0)[0]
    sim_w.tick(0xFFFFFFFA)  # dt = 10 ms
    t_pre = sim_w.target[1]
    sim_w.tick(0x00000004)  # dt = 10 ms across u32 rollover
    assert sim_w.enabled and sim_w.reason == "none"
    assert sim_w.target[1] > t_pre
    q_wrap_10 = sim_w.handle("Q", 0x00000004)[1]
    sim_w.tick(0x000000CC)  # dt = 200 ms (clamped to 100 ms), since_cmd = 220 ms <= 300 ms
    assert sim_w.enabled and sim_w.reason == "none"
    q_wrap_clamp = sim_w.handle("Q", 0x000000CC)[1]

    # parse_joint rejects \v / \f leading whitespace in both C++ and Python
    for bad in ("S J\v1 10", "S \f1 10"):
        assert not sim.handle(bad, 110)[0]

    cpp = r"""
#include <cstdio>
#include <cstdint>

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
  char r[REPLY_MAX_LEN];

  hand1::Controller c(out);
  c.begin(nullptr, 0);
  CHECK(!c.handle("S J\v1 10", 0, r, sizeof r));
  CHECK(!c.handle("S \f1 10", 0, r, sizeof r));
  CHECK(c.handle("S J01 5", 0, r, sizeof r));
  CHECK(c.handle("S 1 5", 0, r, sizeof r));

  // Case A parity with SimulatedHand
  hand1::Controller ca(out);
  ca.begin(nullptr, 100);
  CHECK(ca.handle("E", 100, r, sizeof r));
  CHECK(ca.handle("S J02 50", 100, r, sizeof r));
  ca.tick(110);
  ca.tick(50);
  CHECK(ca.handle("Q", 50, r, sizeof r));
  std::printf("CASE_A %s\n", r);

  // Case B parity across uint32_t rollover
  hand1::Controller cb(out);
  cb.begin(nullptr, 0xFFFFFFF0u);
  CHECK(cb.handle("E", 0xFFFFFFF0u, r, sizeof r));
  CHECK(cb.handle("S J02 50", 0xFFFFFFF0u, r, sizeof r));
  cb.tick(0xFFFFFFFAu);
  cb.tick(0x00000004u);
  CHECK(cb.handle("Q", 0x00000004u, r, sizeof r));
  std::printf("WRAP_10 %s\n", r);
  cb.tick(0x000000CCu);
  CHECK(cb.handle("Q", 0x000000CCu, r, sizeof r));
  std::printf("WRAP_CLAMP %s\n", r);

  std::printf("done failures=%d\n", failures);
  return failures ? 1 : 0;
}
"""
    out = _compile_and_run_cpp(
        tmp_path,
        "test_parse_joint_ws_and_u32_wrap",
        cpp,
        [FW / "src" / "controller.cpp", FW / "src" / "kinematics.cpp"],
    )
    assert "failures=0" in out
    cpp_lines = dict(line.split(" ", 1) for line in out.splitlines() if line.startswith(("CASE_A ", "WRAP_10 ", "WRAP_CLAMP ")))
    assert cpp_lines["CASE_A"] == q_case_a
    assert cpp_lines["WRAP_10"] == q_wrap_10
    assert cpp_lines["WRAP_CLAMP"] == q_wrap_clamp


# --- hand1-firmware-app-2: teleop _finger_angles() high-flexion gimbal-lock fix ---
def _unclamped_landmarks(q: dict[str, float], scale: float = 0.001) -> np.ndarray:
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
    t0 = time.process_time()
    for lm in lms:
        teleop.retarget(lm)
    avg_cpu_ms = (time.process_time() - t0) * 1000.0 / len(lms)
    assert avg_cpu_ms <= 40.0, f"retarget() CPU time too slow: {avg_cpu_ms:.2f} ms/frame"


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
    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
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
    from app.client import ManualClock, SimLink

    clock = ManualClock()
    link = SimLink(clock=clock)
    _root, _hc, app = _make_gui(tmp_path, link)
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
        app.pose["index_mcp_flex"] = 999.0  # invalid angle
        app.save_pose()
        app._save_var.set("bad_pose")
        app.commit_save_pose()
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
    root, _hc, app = _make_gui(tmp_path, link)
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
            release_retarget.wait(timeout=10.0)
            return real_retarget(pts, base=base)

        monkeypatch.setattr(teleop, "camera_landmarks", fake_camera)
        monkeypatch.setattr(teleop, "retarget", slow_retarget)

        app.stop()
        t = threading.Thread(target=app.camera_loop, args=(0,))
        t.start()
        assert started.wait(timeout=10.0)
        app.enable()  # bumps generation while slow_retarget is in flight
        release_retarget.set()
        t.join(timeout=10.0)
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
        t2.join(timeout=10.0)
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
    assert frames_read.wait(timeout=10.0)
    stop.set()
    th.join(timeout=10.0)
    assert not th.is_alive(), "camera_landmarks hung when no hand was visible"
    assert not err, err
    assert released.is_set(), "VideoCapture.release() was not called"


def test_poses_interpolate_nan_posestore_write_rollback_and_app_close_after_destroy(tmp_path: Path, monkeypatch):
    """hand1-firmware-app-10: poses.interpolate rejects NaN/inf, PoseStore does not mutate memory
    on write failure, App handles PoseStore OSError/KeyError, and App.close() still closes the link
    if root is already destroyed and hc.stop() raises LinkError."""
    from app import poses
    from app.client import LinkError, ManualClock, SimLink

    # 1) interpolate rejects NaN and inf
    fist = poses.load_presets()["fist"]
    for bad_t in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            poses.interpolate({}, fist, bad_t)

    # 2) PoseStore write failure rolls back / does not mutate in-memory poses; non-finite save fails
    #    before touching disk, and _write() requires an explicit mapping (OPUS-R4-4).
    pose_path = tmp_path / "poses.json"
    store = poses.PoseStore(pose_path)
    store.save("ok", fist)
    before_bytes = pose_path.read_bytes()
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            store.save("bad", {"index_mcp_flex": bad_val})
    assert pose_path.read_bytes() == before_bytes
    assert store.names() == ["ok"]
    with pytest.raises(TypeError):
        store._write()  # type: ignore[call-arg]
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
    root, _hc, app = _make_gui(tmp_path, link)
    app.store.save("saved", fist)
    app.refresh_list()
    monkeypatch.setattr(app.store, "_write", lambda *_a, **_k: (_ for _ in ()).throw(OSError("read-only fs")))
    app.save_pose()
    app._save_var.set("new_pose")
    app.commit_save_pose()
    assert "pose not saved" in app.status.get()
    app.listbox.selection_set(0)
    app.delete_pose()
    assert "pose not deleted" in app.status.get()

    # 4) App.close() when root is already destroyed and hc.stop() fails still closes link cleanly
    link.fail_x = True
    root.destroy()
    app.close()  # must not raise TclError
    del root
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


# --- hand1-firmware-app-9 & -12 (SerialLink write-timeout recovery, hold_until_enter) ---
def test_serial_link_recovers_from_partial_write_timeout_before_emergency_stop():
    """hand1-firmware-app-9: after a partial write timeout leaves truncated bytes in the Pico's
    LineReader buffer, the very next request('X') flushes the partial line and succeeds with 'OK X'."""
    from app.client import LinkError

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

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            return self.rx_lines.pop(0) if self.rx_lines else b""

    # Subcase A: partial bytes left in Pico LineReader
    link = _make_serial_link(PartialLinePort(truncate_on_first=True), timeout_s=0.05, dirty_tx=False)
    with pytest.raises(LinkError):
        link.request("P " + " ".join(["10.00"] * len(P.JOINTS)))
    assert link.ser.out_resets == 1
    assert link.request("X") == "OK X"
    assert not link.ser.sim.enabled and link.ser.sim.reason == "host"

    # Subcase B: write() failed before any byte reached Pico (empty LineReader)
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
    link2 = _make_serial_link(port2, timeout_s=0.05, dirty_tx=False)
    with pytest.raises(LinkError):
        link2.request("H")
    assert link2.request("X") == "OK X"
    assert not port2.sim.enabled


def test_serial_link_termios_error_on_unplug_raises_link_error():
    """OPUS Not Covered: POSIX termios.error on buffer flush after cable pull converts to LinkError
    and marks _dirty_tx = True instead of escaping uncaught."""
    import termios

    from app.client import LinkError

    class UnpluggedPort:
        timeout = 0.05

        def reset_input_buffer(self) -> None:
            raise termios.error(5, "Input/output error")

        def reset_output_buffer(self) -> None:
            raise termios.error(5, "Input/output error")

        def write(self, data: bytes) -> int:
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            return b""

    link = _make_serial_link(UnpluggedPort(), timeout_s=0.05, dirty_tx=False)
    with pytest.raises(LinkError):
        link.request("H")
    assert link._dirty_tx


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
    _root, _hc, app = _make_gui(tmp_path, link)
    try:
        fist = load_presets()["fist"]
        lm_fist = teleop.landmarks_from_pose(fist, scale=0.001)
        lm_open = teleop.landmarks_from_pose(K.HOME, scale=0.001)

        step_ev = threading.Event()
        frames = [lm_fist, lm_open, lm_fist]

        def scripted_camera(_cam, stop=None):
            for lm in frames:
                yield lm
                step_ev.wait(timeout=10.0)
                step_ev.clear()

        monkeypatch.setattr(teleop, "camera_landmarks", scripted_camera)
        app.apply(fist)  # start live at fist so frame 0 confirms fist and frame 1 is a single-frame open glitch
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
            assert delivered.wait(timeout=10.0), f"frame {idx} never reached TeleopFilter"
            delivered.clear()
            app.step()
            # Every step (including after the single open-hand glitch frame) must stay in fist!
            assert app.pose["index_pip_flex"] == pytest.approx(95.0, abs=0.5), f"frame {idx}: {app.pose['index_pip_flex']}"
            step_ev.set()
        t.join(timeout=10.0)
        assert not t.is_alive()
    finally:
        app.close()


# --- Council Round 2 fixes (NEON-1..6, CARBON-R1-1..4) ---
def test_reply_tx_ring_queues_pipelined_replies_and_handles_slow_cs_flash_erase(tmp_path: Path):
    """NEON-2, CARBON-R1-1 & NEON-3: ReplyTx uses a bounded multi-reply FIFO ring (>= 2 full replies)
    with STALL_TIMEOUT_MS >= 60 ms so pipelined L/V and Q/Q/H never truncate on a healthy 256-byte
    TinyUSB FIFO, brief 30 ms host pauses never drop L, overflow drops whole oldest lines while keeping
    framing intact, recovery CRLF drains opportunistically when TX space opens, and a 60 ms C S flash
    erase or 25 ms I2C fault never burns the TX stall deadline before sending OK C S / ERR board."""
    cpp = r"""
#include <cstdio>
#include <cstring>
#include <string>

#include "src/controller.h"
#include "src/serial_tx.hpp"

struct SlowClockOut : hand1::Output {
  uint32_t *clock_ms = nullptr;
  uint32_t save_delay_ms = 0;
  uint32_t setup_delay_ms = 0;
  bool answers[NUM_BOARDS] = {true, true};
  bool set_pulse(uint8_t b, uint8_t, uint16_t) override { return answers[b]; }
  void all_off() override {}
  void enable_outputs() override {}
  bool save_calibration(const hand1::Calibration &) override {
    if (clock_ms) *clock_ms += save_delay_ms;
    return true;
  }
  bool board_setup(uint8_t b) override {
    if (!answers[b] && clock_ms) *clock_ms += setup_delay_ms;
    return answers[b];
  }
  bool board_check(uint8_t b) override { return answers[b]; }
  float rail_volts() override { return 5.5f; }
};

struct UsbFifo {
  static const int FIFO_CAP = 256;  // rp2040 CFG_TUD_CDC_TX_BUFSIZE
  std::string rx;
  size_t rx_pos = 0;
  std::string tx;
  int fifo_used = 0;

  int available() const { return rx_pos < rx.size() ? 1 : 0; }
  int read() { return rx_pos < rx.size() ? (unsigned char)rx[rx_pos++] : -1; }
  int availableForWrite() const { return FIFO_CAP - fifo_used; }
  size_t write(const uint8_t *buf, size_t n) {
    if ((int)n > availableForWrite()) return 0;
    tx.append(reinterpret_cast<const char *>(buf), n);
    fifo_used += (int)n;
    return n;
  }
  void host_drain(int bytes) {
    fifo_used = bytes >= fifo_used ? 0 : fifo_used - bytes;
  }
};

static int failures = 0;
#define CHECK(c) do { if (!(c)) { ++failures; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

int main() {
  static_assert(hand1::ReplyTx::CAPACITY >= 2 * (REPLY_MAX_LEN + 2), "must hold >= 2 full replies");
  static_assert(hand1::ReplyTx::STALL_TIMEOUT_MS >= 60, "must exceed 50 ms SerialLink timeout");

  // 1) Pipelined "L\nV\n" over 256-byte TinyUSB FIFO draining 64 B/ms: zero drops, both complete.
  {
    SlowClockOut out;
    hand1::Controller ctl(out);
    hand1::LineReader rd;
    hand1::ReplyTx tx;
    UsbFifo ser;
    char reply[REPLY_MAX_LEN];
    ctl.begin(nullptr, 0);
    ser.rx = "L\nV\n";
    uint32_t now = 0;
    for (int pass = 0; pass < 30; ++pass) {
      tx.pump(ser, now);
      if (rd.pump(ser, LINE_MAX_LEN + 2) == hand1::LineReader::LINE) {
        ctl.handle(rd.line(), now, reply, sizeof reply);
        tx.send_line(reply, now);
        tx.pump(ser, now);
      }
      ser.host_drain(64);
      now += 1;
    }
    CHECK(!tx.pending() && tx.dropped() == 0);
    CHECK(ser.tx.find("J18 forearm_roll -90.00 90.00 0.00\r\nV hand1 " HAND1_VERSION "\r\n") != std::string::npos);
  }

  // 2) Pipelined "Q\nQ\nH\n" over 256-byte FIFO draining 64 B/ms: zero drops, all 3 intact.
  {
    SlowClockOut out;
    hand1::Controller ctl(out);
    hand1::LineReader rd;
    hand1::ReplyTx tx;
    UsbFifo ser;
    char reply[REPLY_MAX_LEN];
    ctl.begin(nullptr, 0);
    ser.rx = "Q\nQ\nH\n";
    uint32_t now = 0;
    for (int pass = 0; pass < 20; ++pass) {
      tx.pump(ser, now);
      if (rd.pump(ser, LINE_MAX_LEN + 2) == hand1::LineReader::LINE) {
        ctl.handle(rd.line(), now, reply, sizeof reply);
        tx.send_line(reply, now);
        tx.pump(ser, now);
      }
      ser.host_drain(64);
      now += 1;
    }
    CHECK(!tx.pending() && tx.dropped() == 0);
    size_t lines = 0;
    for (size_t i = 0; i + 1 < ser.tx.size(); ++i) {
      if (ser.tx[i] == '\r' && ser.tx[i + 1] == '\n') ++lines;
    }
    CHECK(lines == 3);
    CHECK(ser.tx.size() >= 6 && ser.tx.substr(ser.tx.size() - 6) == "OK H\r\n");
  }

  // 3) Two maximal REPLY_MAX_LEN replies queued back-to-back fit with zero drops.
  {
    hand1::ReplyTx tx;
    UsbFifo ser;
    std::string big1(REPLY_MAX_LEN, 'A');
    std::string big2(REPLY_MAX_LEN, 'B');
    tx.send_line(big1.c_str(), 0);
    tx.send_line(big2.c_str(), 0);
    CHECK(tx.dropped() == 0);
    uint32_t now = 0;
    while (tx.pending() && now < 200) {
      tx.pump(ser, now);
      ser.host_drain(64);
      ++now;
    }
    CHECK(!tx.pending() && tx.dropped() == 0);
    CHECK(ser.tx == big1 + "\r\n" + big2 + "\r\n");
  }

  // 4) Brief 30 ms host OS/GC pause between write and read does NOT drop L (< STALL_TIMEOUT_MS).
  {
    SlowClockOut out;
    hand1::Controller ctl(out);
    hand1::ReplyTx tx;
    UsbFifo ser;
    char reply[REPLY_MAX_LEN];
    ctl.begin(nullptr, 0);
    ctl.handle("L", 0, reply, sizeof reply);
    tx.send_line(reply, 0);
    tx.pump(ser, 0);  // fills 256-byte TinyUSB FIFO
    CHECK(tx.pending() && ser.availableForWrite() == 0);
    for (uint32_t t = 1; t <= 30; ++t) tx.pump(ser, t);
    CHECK(tx.pending() && tx.dropped() == 0);
    for (uint32_t t = 31; t <= 60; ++t) {
      ser.host_drain(64);
      tx.pump(ser, t);
    }
    CHECK(!tx.pending() && tx.dropped() == 0);
    CHECK(ser.tx == std::string(reply) + "\r\n");
  }

  // 5) Ring overflow while mid-line: drops oldest line(s), preserves newest OK X, poisons and terminates
  //    partial line even across 1-byte partial separator writes ('\0', '\r', then '\n') (CARBON-R9-1).
  {
    hand1::ReplyTx tx;
    UsbFifo ser;
    std::string chunk(1000, 'L');
    tx.send_line(chunk.c_str(), 0);
    ser.fifo_used = UsbFifo::FIFO_CAP - 50;  // accept only 50 bytes -> mid-line
    tx.pump(ser, 0);
    CHECK(ser.tx.size() == 50 && tx.pending());
    // Fill past CAPACITY (4096) with more large lines then OK X
    for (int i = 0; i < 6; ++i) tx.send_line(chunk.c_str(), 1);
    tx.send_line("OK X", 1);
    CHECK(tx.dropped() >= 2);
    // Re-open with just 1 byte free so separator splits into '\0', '\r', then '\n'
    ser.fifo_used = UsbFifo::FIFO_CAP - 1;
    tx.pump(ser, 2);
    CHECK(ser.tx.size() == 51 && ser.tx.back() == '\0');
    ser.fifo_used = UsbFifo::FIFO_CAP - 1;
    tx.pump(ser, 3);
    CHECK(ser.tx.size() == 52 && ser.tx.back() == '\r');
    ser.fifo_used = UsbFifo::FIFO_CAP - 1;
    tx.pump(ser, 4);
    CHECK(ser.tx.size() == 53 && ser.tx.substr(50, 3) == std::string("\0\r\n", 3));
    // Drain the rest cleanly
    for (uint32_t t = 5; t < 200 && tx.pending(); ++t) {
      ser.host_drain(64);
      tx.pump(ser, t);
    }
    CHECK(!tx.pending());
    CHECK(ser.tx.size() >= 8 && ser.tx.substr(ser.tx.size() - 8) == "\r\nOK X\r\n");
  }

  // 6) Opportunistic recovery NUL+CRLF drain: after a stall drop, once TX opens BEFORE any next command,
  //    pump() immediately drains "\0\r\n" so the next reply starts cleanly with no stray leading line.
  {
    hand1::ReplyTx tx;
    UsbFifo ser;
    std::string line(400, 'Q');
    tx.send_line(line.c_str(), 0);
    ser.fifo_used = UsbFifo::FIFO_CAP - 40;
    tx.pump(ser, 0);
    CHECK(ser.tx.size() == 40 && tx.pending());
    tx.pump(ser, hand1::ReplyTx::STALL_TIMEOUT_MS);  // stall drops remainder
    CHECK(!tx.pending() && tx.dropped() == 1);
    // TX opens BEFORE next command arrives
    ser.host_drain(256);
    tx.pump(ser, hand1::ReplyTx::STALL_TIMEOUT_MS + 1);
    CHECK(ser.tx.size() == 43 && ser.tx.substr(40, 3) == std::string("\0\r\n", 3));
    // Now next reply starts cleanly with no extra leading terminator
    ser.tx.clear();
    tx.send_line("V hand1 0.1.0", hand1::ReplyTx::STALL_TIMEOUT_MS + 2);
    tx.pump(ser, hand1::ReplyTx::STALL_TIMEOUT_MS + 2);
    CHECK(ser.tx == "V hand1 0.1.0\r\n");
  }

  // 7) NEON-3: 60 ms C S flash erase (and 25 ms I2C fault) with post-handle tx_now never drops
  //    OK C S or ERR board at 0 ms actual TX wait, even when availableForWrite == 0 at return,
  //    and even across uint32_t wraparound or with an earlier reply still draining.
  {
    uint32_t clock_ms = 0xFFFFFFE0U;
    SlowClockOut out;
    out.clock_ms = &clock_ms;
    out.save_delay_ms = 75;  // > STALL_TIMEOUT_MS, crosses 0xFFFFFFFF -> 0 wraparound
    hand1::Controller ctl(out);
    hand1::ReplyTx tx;
    UsbFifo ser;
    char reply[REPLY_MAX_LEN];
    ctl.begin(nullptr, clock_ms);
    const uint32_t cmd_now = clock_ms;
    CHECK(ctl.handle("C S", cmd_now, reply, sizeof reply));
    CHECK(std::strcmp(reply, "OK C S") == 0);
    const uint32_t tx_now = clock_ms;
    ser.fifo_used = UsbFifo::FIFO_CAP;  // USB briefly unavailable right as interrupts re-enable
    tx.send_line(reply, tx_now, tx_now - cmd_now);
    tx.pump(ser, tx_now);
    CHECK(tx.pending() && tx.dropped() == 0);  // NOT dropped at 0 ms wait!
    ser.host_drain(256);
    tx.pump(ser, tx_now + 1);
    CHECK(!tx.pending() && tx.dropped() == 0 && ser.tx == "OK C S\r\n");
  }
  {
    // Pipelined reply still pending when C S blocks for 75 ms: blocked_ms prevents instant drop.
    uint32_t clock_ms = 1000;
    SlowClockOut out;
    out.clock_ms = &clock_ms;
    out.save_delay_ms = 75;
    hand1::Controller ctl(out);
    hand1::ReplyTx tx;
    UsbFifo ser;
    char reply[REPLY_MAX_LEN];
    ctl.begin(nullptr, clock_ms);
    tx.send_line("OK H", clock_ms);
    ser.fifo_used = UsbFifo::FIFO_CAP;  // 0 bytes free
    tx.pump(ser, clock_ms);
    clock_ms += 10;  // 10 ms elapsed before C S starts
    const uint32_t cmd_now = clock_ms;
    CHECK(ctl.handle("C S", cmd_now, reply, sizeof reply));
    const uint32_t tx_now = clock_ms;
    tx.send_line(reply, tx_now, tx_now - cmd_now);
    tx.pump(ser, tx_now);
    CHECK(tx.pending() && tx.dropped() == 0);
    ser.host_drain(256);
    tx.pump(ser, tx_now + 1);
    CHECK(!tx.pending() && tx.dropped() == 0 && ser.tx == "OK H\r\nOK C S\r\n");
  }

  std::printf("done failures=%d\n", failures);
  return failures ? 1 : 0;
}
"""
    out = _compile_and_run_cpp(
        tmp_path,
        "test_reply_tx_ring_r2",
        cpp,
        [FW / "src" / "controller.cpp", FW / "src" / "kinematics.cpp"],
    )
    assert "failures=0" in out


def test_serial_link_flush_dirty_tx_poisons_partial_prefixes_without_executing():
    """NEON-1, CARBON-R1-2 & OPUS-1: SerialLink._flush_dirty_tx() must send b'\\x00\\n' (never
    bare b'\\n') so truncated valid command prefixes ('E', 'C S', 'S J02 9', and every cut offset
    of an 18-joint 'P') left in LineReader are unconditionally poisoned without executing."""
    from app.client import LinkError, SerialLink

    class ExactLineReaderPort:
        """Exact mirror of firmware LineReader::feed() + SimulatedHand over USB CDC."""

        def __init__(self, *, start_enabled: bool = False) -> None:
            self.sim = SimulatedHand()
            self.sim.begin(0)
            if start_enabled:
                self.sim.handle("E", 0)
            self.buf = bytearray()
            self.bad_byte = False
            self.too_long = False
            self.rx_lines: list[bytes] = []
            self.executed: list[str] = []
            self.oe_ever_true = self.sim.oe
            self.timeout = 0.05
            self.writes: list[bytes] = []
            self.fail_prefix_len: int | None = None

        def reset_input_buffer(self) -> None:
            self.rx_lines.clear()

        def reset_output_buffer(self) -> None:
            pass

        def close(self) -> None:
            pass

        def feed_pico(self, data: bytes) -> None:
            for b in data:
                if b in (10, 13):
                    if self.too_long:
                        rep = "ERR line too long"
                    elif self.bad_byte:
                        rep = "ERR bad byte in line"
                    elif self.buf:
                        line = self.buf.decode("ascii", "replace")
                        self.executed.append(line)
                        _, rep = self.sim.handle(line, 10)
                        if self.sim.oe:
                            self.oe_ever_true = True
                    else:
                        rep = None
                    self.buf.clear()
                    self.bad_byte = False
                    self.too_long = False
                    if rep is not None:
                        self.rx_lines.append((rep + "\r\n").encode("ascii"))
                elif b == 0:
                    self.bad_byte = True
                elif len(self.buf) < P.LINE_MAX_LEN:
                    self.buf.append(b)
                else:
                    self.too_long = True

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            if self.fail_prefix_len is not None:
                n = self.fail_prefix_len
                self.fail_prefix_len = None
                if n > 0:
                    self.feed_pico(data[:n])
                raise OSError("write timeout")
            self.feed_pico(data)
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            return self.rx_lines.pop(0) if self.rx_lines else b""

    def make_link(port: ExactLineReaderPort) -> SerialLink:
        link = _make_serial_link(port, timeout_s=0.05, dirty_tx=False)
        return link

    # 1) Truncated 'E' (1 byte sent) followed by read-only 'Q' or emergency 'X': E must NEVER execute!
    for follow_cmd in ("Q", "X"):
        port = ExactLineReaderPort(start_enabled=False)
        port.fail_prefix_len = 1  # leaves b"E" in LineReader
        link = make_link(port)
        with pytest.raises(LinkError):
            link.request("E")
        reply = link.request(follow_cmd)
        assert not port.oe_ever_true, f"truncated E energized outputs during {follow_cmd!r}!"
        assert not port.sim.enabled
        assert port.executed == ["V 1", follow_cmd], f"unexpected executed commands: {port.executed}"
        assert reply.startswith("Q 0 boot") if follow_cmd == "Q" else reply == "OK X"

    # 2) Truncated 'C S' (3 bytes sent) followed by 'X': flash save must NEVER execute!
    port_cs = ExactLineReaderPort(start_enabled=False)
    port_cs.fail_prefix_len = 3  # leaves b"C S" in LineReader
    link_cs = make_link(port_cs)
    with pytest.raises(LinkError):
        link_cs.request("C S")
    assert link_cs.request("X") == "OK X"
    assert port_cs.sim.saved_trims is None
    assert port_cs.executed == ["V 1", "X"]

    # 3) Truncated 'S J02 90.00' cut at 'S J02 9' followed by 'Q': goal[J02] must stay 0.0!
    port_s = ExactLineReaderPort(start_enabled=False)
    port_s.fail_prefix_len = len(b"S J02 9")
    link_s = make_link(port_s)
    with pytest.raises(LinkError):
        link_s.request("S J02 90.00")
    assert link_s.request("Q").startswith("Q 0 boot")
    assert port_s.sim.goal[1] == 0.0
    assert port_s.executed == ["V 1", "Q"]

    # 4) Truncated 18-token 'P 0.00 ... -90.00' cut at '-9' followed by 'H': J18 goal must stay 0.0!
    port_p = ExactLineReaderPort(start_enabled=True)
    p_cmd = "P " + " ".join(["0.00"] * (len(P.JOINTS) - 1) + ["-90.00"])
    port_p.fail_prefix_len = len(p_cmd) - 4  # cuts '-90.00' to '-9'
    link_p = make_link(port_p)
    with pytest.raises(LinkError):
        link_p.request(p_cmd)
    assert link_p.request("H") == "OK H"
    assert port_p.sim.goal[-1] == 0.0
    assert port_p.executed == ["V 1", "H"]

    # 5) 0 bytes reached Pico before write timeout: b'\x00\nV 1\n' still yields immediate sync reply (no timeout stall).
    port_zero = ExactLineReaderPort(start_enabled=True)
    port_zero.fail_prefix_len = 0
    link_zero = make_link(port_zero)
    with pytest.raises(LinkError):
        link_zero.request("H")
    assert link_zero.request("X") == "OK X"
    assert b"\x00\nV 1\n" in port_zero.writes
    assert not port_zero.sim.enabled

    # 6) Exhaustive cut-offset sweep across a full 18-joint P command (OPUS-1):
    # no cut point 1..len(p_cmd) may mutate any goal or execute a truncated P.
    for cut in range(1, len(p_cmd)):
        port_k = ExactLineReaderPort(start_enabled=True)
        port_k.fail_prefix_len = cut
        link_k = make_link(port_k)
        with pytest.raises(LinkError):
            link_k.request(p_cmd)
        assert link_k.request("H") == "OK H"
        assert all(g == 0.0 for g in port_k.sim.goal), f"goal mutated at cut offset {cut}: {port_k.sim.goal}"
        assert port_k.executed == ["V 1", "H"], f"truncated P executed at cut offset {cut}: {port_k.executed}"


def test_serial_link_skips_recovery_blank_lines_and_limits_validates_all_joints():
    """NEON-2 & CARBON-R1-1: SerialLink.request() and _flush_dirty_tx() skip complete blank
    CR/LF recovery lines from ReplyTx within the request deadline without stranding the real reply,
    never hang on endless blank lines, and HandClient.limits() rejects truncated/mismatched L replies."""
    from app.client import HandClient, HandError, LinkError

    class FramedPort:
        def __init__(self, responses: list[list[bytes]]) -> None:
            self.responses = list(responses)
            self.inbox: list[bytes] = []
            self.timeout = 0.05
            self.writes: list[bytes] = []

        def reset_input_buffer(self) -> None:
            self.inbox.clear()

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            if self.responses:
                self.inbox.extend(self.responses.pop(0))
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            return self.inbox.pop(0) if self.inbox else b""

    # 1) Leading b"\r\n" and b"\n" recovery separators before OK X / OK E / L succeed on first attempt.
    port = FramedPort([
        [b"\r\n", b"OK X\r\n"],
        [b"\n", b"OK E\r\n"],
    ])
    link = _make_serial_link(port, timeout_s=0.05, dirty_tx=False)
    assert link.request("X") == "OK X"
    assert port.inbox == []
    assert link.request("E") == "OK E"
    assert port.inbox == []

    # 2) _flush_dirty_tx() skips leading b"\r\n" lines before poison ERR and sync reply so OK X is not displaced.
    port2 = FramedPort([
        [b"\r\n", b"ERR bad byte in line\r\n", b"\r\n", f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} 1\r\n".encode("ascii")],
        [b"OK X\r\n"],
    ])
    link2 = _make_serial_link(port2, timeout_s=0.05, dirty_tx=True)
    assert link2.request("X") == "OK X"
    assert port2.writes == [b"\x00\nV 1\n", b"X\n"]
    assert port2.inbox == []

    # 3) Endless blank lines do not spin forever: stops cleanly and raises LinkError.
    class EndlessBlankPort(FramedPort):
        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            return b"\r\n"

    link3 = _make_serial_link(EndlessBlankPort([]), timeout_s=0.02, dirty_tx=False)
    with pytest.raises(LinkError):
        link3.request("X")

    # 4) HandClient.limits() rejects truncated (< 18-row), duplicate, or wrong-joint L replies.
    class FixedReply:
        def __init__(self, reply: str) -> None:
            self.reply = reply

        def request(self, _line: str, _timeout_s: float | None = None) -> str:
            return self.reply

    truncated = "L J01 index_mcp_abd -15.00 15.00 0.00; J02 index_mcp_flex 0.00 90.00 0.00"
    with pytest.raises(HandError):
        HandClient(FixedReply(truncated)).limits()

    dup = "L" + ";".join([" J01 index_mcp_abd -15.00 15.00 0.00"] * len(P.JOINTS))
    with pytest.raises(HandError):
        HandClient(FixedReply(dup)).limits()

    wrong_name = "L" + ";".join(
        [
            f" {j.code} {'wrong_joint' if i == 0 else j.name} {j.lo:.2f} {j.hi:.2f} {j.home:.2f}"
            for i, j in enumerate(P.JOINTS)
        ]
    )
    with pytest.raises(HandError):
        HandClient(FixedReply(wrong_name)).limits()


def test_hold_until_enter_detects_rail_board_and_fast_enter_stops(monkeypatch, capsys):
    """NEON-4 & OPUS-2(a): hold_until_enter() must detect rail, board, and timeout stops during
    calibration holds (both immediately during the hold via periodic Q checks—verified BEFORE
    input() returns so reverting beat()'s query fails—and before returning on a fast Enter press),
    alert immediately, and raise HandError so a limp joint is never mistaken for one held."""
    import time

    from app.client import HandClient, HandError, SimLink, hold_until_enter

    def wait_for_alert(needle: str, timeout_s: float = 0.5) -> str:
        seen = ""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            seen += capsys.readouterr().out
            if needle in seen:
                return seen
            time.sleep(0.01)
        seen += capsys.readouterr().out
        return seen

    # 1) Rail loss mid-hold -> printed immediately BEFORE input() returns (pins M2)
    link1 = SimLink()
    hc1 = HandClient(link1)
    seen1 = ""

    def drop_rail_mid_hold(_prompt: str) -> str:
        nonlocal seen1
        time.sleep(0.06)
        link1.sim.rail_v = 0.0
        seen1 = wait_for_alert("hand stopped (rail)")
        return ""

    capsys.readouterr()
    monkeypatch.setattr("builtins.input", drop_rail_mid_hold)
    with pytest.raises(HandError, match="rail"):
        hold_until_enter(hc1, "measure")
    assert "hand stopped (rail)" in seen1 and "the joint is limp" in seen1, (
        f"rail stop was not printed during the hold before Enter: {seen1!r}"
    )

    # 2) Board dip mid-hold -> printed immediately BEFORE input() returns (pins M2)
    link2 = SimLink()
    hc2 = HandClient(link2)
    seen2 = ""

    def dip_board_mid_hold(_prompt: str) -> str:
        nonlocal seen2
        time.sleep(0.06)
        link2.sim.boards_reset[1] = True
        seen2 = wait_for_alert("hand stopped (board)")
        return ""

    capsys.readouterr()
    monkeypatch.setattr("builtins.input", dip_board_mid_hold)
    with pytest.raises(HandError, match="board"):
        hold_until_enter(hc2, "measure")
    assert "hand stopped (board)" in seen2 and "the joint is limp" in seen2, (
        f"board stop was not printed during the hold before Enter: {seen2!r}"
    )

    # 3) Stop occurs just before a fast Enter press (before the first periodic Q inside beat(); pins M3 & OPUS-R40-3)
    from app.client import ManualClock

    for stop_kind in ("rail", "board"):
        clk3 = ManualClock()
        link3 = SimLink(clock=clk3)
        cmds3: list[str] = []
        orig_req3 = link3.request

        def _rec_req3(line: str, timeout_s: float | None = None, _orig=orig_req3, _log=cmds3) -> str:
            _log.append(line)
            return _orig(line, timeout_s)

        link3.request = _rec_req3  # type: ignore[method-assign]
        hc3 = HandClient(link3)

        def _fast_enter(_prompt: str, _lk=link3, _clk=clk3, _kind=stop_kind) -> str:
            if _kind == "rail":
                _lk.sim.rail_v = 0.0
                _clk.advance(40)  # rail stop trips after 3 control periods (30 ms)
            else:
                _lk.sim.boards_reset[1] = True
                _clk.advance(20)  # board stop trips on next control period (10 ms)
            return ""  # returns immediately before beat()'s first 50 ms wait -> hits main-thread query path

        capsys.readouterr()
        monkeypatch.setattr("builtins.input", _fast_enter)
        with pytest.raises(HandError, match=stop_kind):
            hold_until_enter(hc3, "measure")
        out3 = capsys.readouterr().out
        assert f"hand stopped ({stop_kind})" in out3 and "the joint is limp" in out3
        assert "X" not in cmds3, f"OPUS-R40-3: unexpected extra X sent after confirmed {stop_kind} stop: {cmds3}"
        assert hc3.query().reason == stop_kind, f"OPUS-R40-3: latched {stop_kind!r} reason overwritten"

    # 4) Timeout stop mid-hold -> printed immediately BEFORE input() returns (pins M2)
    link4 = SimLink()
    hc4 = HandClient(link4)
    seen4 = ""

    def force_timeout_mid_hold(_prompt: str) -> str:
        nonlocal seen4
        time.sleep(0.06)
        link4.sim.last_cmd -= P.COMMAND_TIMEOUT_MS + 50  # simulates host pause > 300 ms
        seen4 = wait_for_alert("hand stopped (timeout)")
        return ""

    capsys.readouterr()
    monkeypatch.setattr("builtins.input", force_timeout_mid_hold)
    with pytest.raises(HandError, match="timeout"):
        hold_until_enter(hc4, "measure")
    assert "hand stopped (timeout)" in seen4 and "the joint is limp" in seen4, (
        f"timeout stop was not printed during the hold before Enter: {seen4!r}"
    )


def test_teleop_filter_tracks_fast_ramps_and_steps_without_staircase_stalls():
    """NEON-5 & CARBON-R1-3: TeleopFilter compares jumps against last accepted raw input (not lagging EMA),
    so smooth 25-35 deg/frame ramps and confirmed step transitions converge strictly monotonically at any
    alpha with zero Frame-3 or alternating-frame staircase freezes, while still rejecting single-frame glitches."""
    from app import teleop
    from app.poses import load_presets
    from cad import kinematics as K

    # 1) Smooth fast ramps (25 deg/frame and 30 deg/frame): zero stalled frames
    for step_deg in (25.0, 30.0):
        filt = teleop.TeleopFilter(alpha=0.4, outlier_deg=45.0, confirm_frames=2)
        seq = [0.0, step_deg, 2 * step_deg, min(3 * step_deg, 95.0), 95.0, 95.0]
        outs = [filt.update(dict(K.HOME, index_pip_flex=v))["index_pip_flex"] for v in seq]
        for i in range(1, len(outs)):
            assert outs[i] > outs[i - 1], f"step={step_deg} stalled at frame {i}: {outs}"

    # 2) Instant step transitions (fist->open and open->fist) at alpha=0.4 and alpha=0.25:
    #    Frame 1 holds (outlier gate), Frame 2 confirms, then EVERY subsequent frame moves monotonically.
    fist = load_presets()["fist"]
    open_pose = dict(K.HOME)
    for alpha in (0.4, 0.25):
        # fist (95) -> open (0)
        filt = teleop.TeleopFilter(alpha=alpha, outlier_deg=45.0, confirm_frames=2)
        assert filt.update(fist)["index_pip_flex"] == pytest.approx(95.0)
        assert filt.update(open_pose)["index_pip_flex"] == pytest.approx(95.0)  # frame 1 held
        traj = [filt.update(open_pose)["index_pip_flex"] for _ in range(6)]
        assert traj[0] == pytest.approx(95.0 * (1.0 - alpha))
        for i in range(1, len(traj)):
            assert traj[i] < traj[i - 1], f"alpha={alpha} fist->open staircase stall at {i}: {traj}"

        # open (0) -> fist (95)
        filt2 = teleop.TeleopFilter(alpha=alpha, outlier_deg=45.0, confirm_frames=2)
        assert filt2.update(open_pose)["index_pip_flex"] == pytest.approx(0.0)
        assert filt2.update(fist)["index_pip_flex"] == pytest.approx(0.0)  # frame 1 held
        traj2 = [filt2.update(fist)["index_pip_flex"] for _ in range(6)]
        assert traj2[0] == pytest.approx(95.0 * alpha)
        for i in range(1, len(traj2)):
            assert traj2[i] > traj2[i - 1], f"alpha={alpha} open->fist staircase stall at {i}: {traj2}"

    # 3) Single-frame glitch mid-ramp is still rejected without stalling the ramp
    filt3 = teleop.TeleopFilter(alpha=0.4, outlier_deg=45.0, confirm_frames=2)
    o0 = filt3.update(dict(K.HOME, index_pip_flex=0.0))["index_pip_flex"]
    o1 = filt3.update(dict(K.HOME, index_pip_flex=30.0))["index_pip_flex"]
    o_glitch = filt3.update(dict(K.HOME, index_pip_flex=95.0))["index_pip_flex"]
    o2 = filt3.update(dict(K.HOME, index_pip_flex=60.0))["index_pip_flex"]
    assert o0 == pytest.approx(0.0) and o1 == pytest.approx(12.0)
    assert o_glitch == pytest.approx(o1)  # single-frame jump of +65 deg rejected
    assert o2 > o1  # ramp resumes immediately on 60 deg (30 deg from last_raw=30)


def test_gui_apply_and_hand_slider_reset_teleop_filter_without_affecting_wrist_sliders(tmp_path: Path):
    """NEON-5: App.apply() and hand-joint App.on_slider() reset teleop_filter and clear queued
    teleop_pose so picking a preset (e.g., 'open') never jumps back to stale pre-preset fist state
    on the next camera frame, while wrist/roll slider drags leave teleop_filter intact."""
    from app.client import ManualClock, SimLink
    from app.poses import load_presets
    from cad import kinematics as K

    clock = ManualClock()
    link = SimLink(clock=clock)
    _root, _hc, app = _make_gui(tmp_path, link)
    try:
        fist = load_presets()["fist"]
        # Seed teleop_filter at fist (95 deg)
        app.apply(fist)
        assert app.teleop_filter.update(fist)["index_pip_flex"] == pytest.approx(95.0)
        app.teleop_pose = dict(fist)

        # Operator clicks 'open' preset -> clears stale teleop_pose and resets teleop_filter
        app.apply(K.HOME)
        assert app.teleop_pose is None
        out_after_preset = app.teleop_filter.update(K.HOME)
        assert out_after_preset["index_pip_flex"] == pytest.approx(0.0), (
            f"stale pre-preset fist leaked after apply(HOME): {out_after_preset['index_pip_flex']}"
        )

        # Seed again at fist, then drag a hand slider -> resets teleop_filter
        app.teleop_filter.update(fist)
        app.teleop_filter.update(fist)
        app.teleop_filter.reset()
        assert app.teleop_filter.update(fist)["index_pip_flex"] == pytest.approx(95.0)
        app.on_slider("index_pip_flex", 0.0)
        assert app.teleop_pose is None
        assert app.teleop_filter.update(K.HOME)["index_pip_flex"] == pytest.approx(0.0)

        # Dragging a wrist/roll slider must NOT reset teleop_filter
        app.teleop_filter.reset()
        assert app.teleop_filter.update(fist)["index_pip_flex"] == pytest.approx(95.0)
        app.on_slider("wrist_pitch", -8.0)
        # Single-frame open glitch is STILL rejected because wrist drag did not reset filter
        assert app.teleop_filter.update(K.HOME)["index_pip_flex"] == pytest.approx(95.0)
    finally:
        app.close()


def test_gui_enable_link_error_camera_exceptions_and_close_link_oserror(tmp_path: Path, monkeypatch):
    """NEON-6: App.enable() clears teleop queue even on LinkError, App.camera_loop() catches
    non-RuntimeError exceptions (cv2.error, AttributeError) cleanly into status, and App.close()
    still stops/joins the camera thread and destroys root if link.close() raises OSError."""
    import threading

    from app import teleop
    from app.client import LinkError, ManualClock, SimLink
    from app.poses import load_presets
    from cad import kinematics as K

    # 1) App.enable() LinkError path still clears mid-enable camera frame
    clock = ManualClock()
    fist = K.clamp(load_presets()["fist"])

    class EnableDropLink(SimLink):
        def __init__(self) -> None:
            super().__init__(clock=clock)
            self.on_enable = None

        def request(self, line: str, timeout_s: float | None = None) -> str:
            if line == "E" and self.on_enable is not None:
                self.on_enable()
                raise LinkError("reply to E lost")
            return super().request(line, timeout_s)

    link1 = EnableDropLink()
    _root1, _hc1, app1 = _make_gui(tmp_path, link1)
    try:
        link1.on_enable = lambda: setattr(app1, "teleop_pose", dict(fist))
        app1.enable()
        assert app1.was_enabled
        assert app1.teleop_pose is None, "mid-enable camera frame survived enable() LinkError"
        app1.step()
        assert app1.pose == K.HOME, f"mid-enable frame applied after enable() LinkError: {app1.pose['index_mcp_flex']}"
    finally:
        link1.on_enable = None
        app1.close()
        del _root1

    # 2) App.camera_loop() catches non-RuntimeError exceptions (AttributeError, custom cv2-like error)
    class FakeCv2Error(Exception):
        pass

    clock2 = ManualClock()
    link2 = SimLink(clock=clock2)
    _root2, _hc2, app2 = _make_gui(tmp_path, link2)
    try:
        for exc_obj, expected in (
            (
                AttributeError("module 'mediapipe' has no attribute 'solutions'"),
                "camera: AttributeError: module 'mediapipe' has no attribute 'solutions'",
            ),
            (FakeCv2Error("OpenCV(4.x) grab failed"), "camera: FakeCv2Error: OpenCV(4.x) grab failed"),
            (RuntimeError(), "camera: RuntimeError"),
            (FakeCv2Error(), "camera: FakeCv2Error"),
            (RuntimeError("   "), "camera: RuntimeError"),
            (FakeCv2Error(" \n"), "camera: FakeCv2Error"),
        ):
            uncaught: list[BaseException] = []

            def failing_camera(_cam, stop=None, _exc=exc_obj):
                raise _exc
                yield  # pragma: no cover

            monkeypatch.setattr(teleop, "camera_landmarks", failing_camera)

            def run_loop(_uncaught=uncaught):
                try:
                    app2.camera_loop(0)
                except BaseException as exc:  # noqa: BLE001
                    _uncaught.append(exc)

            th = threading.Thread(target=run_loop)
            th.start()
            th.join(timeout=10.0)
            assert not uncaught, f"camera_loop let exception escape: {uncaught}"
            clock2.advance(250)
            app2.last_query = 0
            app2.step()
            assert app2.camera_error == expected, app2.camera_error
            assert app2.status.get().endswith(expected), app2.status.get()
    finally:
        app2.close()
        del _root2

    # 3) App.close() still joins camera thread and destroys root when link.close() raises OSError
    clock3 = ManualClock()

    class BadCloseLink(SimLink):
        def close(self) -> None:
            raise OSError("usb gone")

    link3 = BadCloseLink(clock=clock3)
    root3, _hc3, app3 = _make_gui(tmp_path, link3)
    destroyed = {"flag": False}
    orig_destroy = root3.destroy

    def tracked_destroy():
        destroyed["flag"] = True
        orig_destroy()

    root3.destroy = tracked_destroy
    cam_stopped = threading.Event()

    def dummy_cam():
        app3._camera_stop.wait(timeout=10.0)
        cam_stopped.set()

    cam_thread = threading.Thread(target=dummy_cam, daemon=True)
    app3._camera_thread = cam_thread
    cam_thread.start()

    try:
        app3.close()  # must NOT raise OSError
    finally:
        root3.__dict__.pop("destroy", None)
        orig_destroy = None
        del root3
    assert cam_stopped.is_set() and not cam_thread.is_alive(), "camera thread was not stopped and joined"
    assert destroyed["flag"], "root.destroy() was skipped after link.close() OSError"


def test_pca9685_channel_counts_never_programs_equal_on_off(tmp_path: Path):
    """CARBON-R1-4 & OPUS-5: PCA9685 datasheet §7.3.3 forbids LEDn_ON == LEDn_OFF with FULL_BIT == 0.
    channel_counts() is the single register-count source of truth across all 16 channels x 0..65535
    pulse_ticks: ticks == 0 -> full OFF (on=0, off=FULL_BIT), ticks >= 4096 -> full ON (on=FULL_BIT,
    off=0), 1..4095 -> phase-staggered non-equal counts, and Pca9685::set_pulse_us() emits full OFF
    over I2C for us = 0..2 and staggered non-equal counts for all other duties."""
    # Provide minimal host stubs for Arduino.h and Wire.h so we compile and verify the real pca9685.cpp!
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    (stubs / "Arduino.h").write_text("#pragma once\n#include <stdint.h>\ninline void delay(uint32_t) {}\n")
    (stubs / "Wire.h").write_text(
        r"""#pragma once
#include <stddef.h>
#include <stdint.h>
#include <vector>

class TwoWire {
 public:
  uint8_t last_addr = 0;
  std::vector<uint8_t> last_tx;
  uint8_t reg_mode1 = 0x20;
  uint8_t reg_mode2 = 0x04;
  uint8_t reg_prescale = 121;
  uint8_t pending_reg = 0;

  void beginTransmission(uint8_t addr) {
    last_addr = addr;
    last_tx.clear();
  }
  size_t write(uint8_t b) {
    last_tx.push_back(b);
    return 1;
  }
  uint8_t endTransmission(bool = true) {
    if (last_tx.size() == 1) pending_reg = last_tx[0];
    return 0;
  }
  size_t requestFrom(uint8_t, size_t n) { return n; }
  int read() { return pending_reg == 0x00 ? reg_mode1 : pending_reg == 0x01 ? reg_mode2 : reg_prescale; }
};
"""
    )

    cpp = r"""
#include <cstdio>

#include "src/pca9685.h"
#include "src/pca9685_regs.h"

static int failures = 0;
#define CHECK(c) do { if (!(c)) { ++failures; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

int main() {
  using namespace hand1::pca;
  const uint8_t p50 = prescale_for(50);

  // 1) Exhaustive register-rule checks across all 16 channels and all 65,536 uint16_t pulse_ticks.
  for (uint8_t ch = 0; ch < 16; ++ch) {
    const uint16_t on = channel_on_tick(ch);
    for (uint32_t pt = 0; pt <= 65535; ++pt) {
      const ChannelCounts c = channel_counts(ch, (uint16_t)pt);
      if (pt == 0) {
        CHECK(c.on == 0 && c.off == FULL_BIT);
      } else if (pt >= 4096) {
        CHECK(c.on == FULL_BIT && c.off == 0);
      } else {
        CHECK((c.on & FULL_BIT) == 0 && (c.off & FULL_BIT) == 0);
        CHECK(c.on == on && c.on != c.off);
        CHECK(((c.off + 4096U - c.on) & 0x0FFFU) == pt);
      }
    }
  }

  // 2) Real Pca9685::set_pulse_us() I2C wire-byte verification for us = 0, 1, 2, 500, 1500, 2500, 20000, 65535.
  TwoWire wire;
  hand1::Pca9685 pca(wire, 0x40);
  CHECK(pca.begin(50));
  for (uint8_t ch = 0; ch < 16; ++ch) {
    for (uint16_t us : {uint16_t(0), uint16_t(1), uint16_t(2)}) {
      CHECK(ticks_for(us, p50) == 0);
      CHECK(pca.set_pulse_us(ch, us));
      CHECK(wire.last_tx.size() == 5);
      const uint16_t reg_on = (uint16_t)(wire.last_tx[1] | ((uint16_t)wire.last_tx[2] << 8));
      const uint16_t reg_off = (uint16_t)(wire.last_tx[3] | ((uint16_t)wire.last_tx[4] << 8));
      CHECK(reg_on == 0 && reg_off == FULL_BIT);
    }
    for (uint16_t us : {uint16_t(3), uint16_t(500), uint16_t(1500), uint16_t(2500), uint16_t(20000), uint16_t(65535)}) {
      CHECK(pca.set_pulse_us(ch, us));
      CHECK(wire.last_tx.size() == 5);
      const uint16_t reg_on = (uint16_t)(wire.last_tx[1] | ((uint16_t)wire.last_tx[2] << 8));
      const uint16_t reg_off = (uint16_t)(wire.last_tx[3] | ((uint16_t)wire.last_tx[4] << 8));
      const bool has_full = ((reg_on | reg_off) & FULL_BIT) != 0;
      CHECK(has_full || reg_on != reg_off);
      if (us == 1500) {
        const ChannelCounts want = channel_counts(ch, ticks_for(1500, p50));
        CHECK(reg_on == want.on && reg_off == want.off);
      }
    }
  }

  std::printf("done failures=%d\n", failures);
  return failures ? 1 : 0;
}
"""
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("no host C++ compiler")
    src = tmp_path / "test_pca9685_r2.cpp"
    exe = tmp_path / "test_pca9685_r2"
    src.write_text(cpp)
    build = subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(stubs),
            "-I",
            str(FW),
            str(FW / "src" / "pca9685.cpp"),
            str(src),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "failures=0" in run.stdout


# --- Council Round 3 fixes (NEON-R2-1..2, CARBON-R2-1..2, OPUS-1..5) ---
def test_serial_link_dirty_flush_validates_poison_err_drains_stale_and_bounds_stall():
    """NEON-R2-1, CARBON-R2-1 & OPUS-3: _flush_dirty_tx() must (a) fail within ~1x timeout_s without
    sending the caller's command and keep _dirty_tx=True on a silent or truncated port, (b) drain late
    stale replies arriving ahead of the poison's ERR ('ERR bad byte in line' or 'ERR line too long')
    without letting the ERR displace the next command, and (c) absorb any late owed poison ERR after
    a timed-out flush retry without swallowing legitimate ERRs once resynchronized."""
    import time

    from app.client import HandClient, LinkError, SerialLink

    def make_link(port: object, *, timeout_s: float = 0.04, dirty: bool = True) -> SerialLink:
        link = _make_serial_link(port, timeout_s=timeout_s, dirty_tx=dirty)
        return link

    # (a) Silent port during dirty flush: <= 1x timeout_s, X never sent, _dirty_tx stays True.
    class SilentPort:
        def __init__(self) -> None:
            self.timeout = 0.04
            self.writes: list[bytes] = []
            self.readline_calls = 0
            self.out_resets = 0

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            self.out_resets += 1

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            self.readline_calls += 1
            time.sleep(self.timeout)
            return b""

    silent = SilentPort()
    link_s = make_link(silent, timeout_s=0.04, dirty=True)
    hc_s = HandClient(link_s)
    t0 = time.monotonic()
    with pytest.raises(LinkError):
        hc_s.stop()
    elapsed = time.monotonic() - t0
    assert silent.writes == [b"\x00\nV 1\n"], f"caller command leaked during stalled flush: {silent.writes}"
    assert silent.readline_calls == 1, f"blocked for {silent.readline_calls} read timeouts instead of 1"
    assert elapsed < 0.5, f"stalled flush blocked {elapsed * 1000:.1f} ms (expected single 40 ms timeout)"
    assert link_s._dirty_tx is True
    assert silent.out_resets >= 1
    assert hc_s.drops == 1

    # Truncated non-LF chunk during dirty flush also fails safe without clearing _dirty_tx or sending X.
    class TruncatedFlushPort(SilentPort):
        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            self.readline_calls += 1
            return b"ERR bad"

    trunc = TruncatedFlushPort()
    link_t = make_link(trunc, timeout_s=0.04, dirty=True)
    with pytest.raises(LinkError):
        link_t.request("X")
    assert trunc.writes == [b"\x00\nV 1\n"]
    assert link_t._dirty_tx is True
    assert trunc.out_resets >= 1

    # (b) Late stale reply arriving ahead of the poison ERR and sync tag (in-flight from ReplyTx, so
    #     reset_input_buffer() cannot mask a missing or single-line drain — defeats OPUS M9).
    class InFlightStalePort:
        def __init__(self, poison_reply: bytes) -> None:
            self.timeout = 0.05
            self.poison_reply = poison_reply
            self.writes: list[bytes] = []
            self.rx_ready: list[bytes] = []
            self.in_flight: list[bytes] = []  # arrives on the wire as readline() reads

        def reset_input_buffer(self) -> None:
            self.rx_ready.clear()

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            if data.startswith(b"\x00\nV "):
                seq = data.split(b"V ", 1)[1].strip()
                # Stale OK H drains from ReplyTx first, followed by poison's ERR and sync reply in flight.
                self.in_flight.extend(
                    [b"OK H\r\n", self.poison_reply, f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} ".encode("ascii") + seq + b"\r\n"]
                )
            elif data == b"E\n":
                self.in_flight.append(b"OK E\r\n")
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            if self.rx_ready:
                return self.rx_ready.pop(0)
            if self.in_flight:
                return self.in_flight.pop(0)
            return b""

    for poison_err in (b"ERR bad byte in line\r\n", b"ERR line too long\r\n"):
        port_stale = InFlightStalePort(poison_err)
        link_stale = make_link(port_stale, timeout_s=0.05, dirty=True)
        hc_stale = HandClient(link_stale)
        hc_stale.enable()  # must drain stale OK H, poison ERR, and V ... 1, then read OK E cleanly
        assert port_stale.writes == [b"\x00\nV 1\n", b"E\n"]
        assert not link_stale._dirty_tx
        assert port_stale.in_flight == []

    # (c) Timed-out flush #1 followed by flush #2 draining late ERR #1 + stale V ... 1 + ERR #2 until
    #     exact V ... 2 arrives, then sending X and getting OK X (CARBON-R2-1, OPUS-3, NEON-R5-1).
    class DelayedPoisonRecoveryPort:
        def __init__(self) -> None:
            self.timeout = 0.04
            self.writes: list[bytes] = []
            self.in_flight: list[bytes] = []
            self.poison_writes = 0

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            if data.startswith(b"\x00\nV "):
                self.poison_writes += 1
                if self.poison_writes == 1:
                    # Pico stalled past 40 ms on first flush; replies for #1 have not arrived yet.
                    pass
                else:
                    # Pico unstalls: replies for flush #1 arrive ahead of flush #2's replies.
                    self.in_flight.extend(
                        [
                            b"ERR bad byte in line\r\n",
                            f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} 1\r\n".encode("ascii"),
                            b"ERR bad byte in line\r\n",
                            f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} 2\r\n".encode("ascii"),
                        ]
                    )
            elif data == b"X\n":
                self.in_flight.append(b"OK X\r\n")
            elif data == b"H\n":
                self.in_flight.append(b"ERR bad byte in line\r\n")
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            return self.in_flight.pop(0) if self.in_flight else b""

    rec_port = DelayedPoisonRecoveryPort()
    rec_link = make_link(rec_port, timeout_s=0.04, dirty=True)
    rec_hc = HandClient(rec_link)
    with pytest.raises(LinkError):
        rec_hc.stop()  # tick 1: stalled flush, X not sent
    assert rec_port.writes == [b"\x00\nV 1\n"]
    assert rec_link._dirty_tx is True
    rec_hc.stop()  # tick 2: drains ERR #1, V ... 1, ERR #2, matches V ... 2, then gets OK X
    assert rec_port.writes == [b"\x00\nV 1\n", b"\x00\nV 2\n", b"X\n"]
    assert rec_link._dirty_tx is False
    # Once synchronized on V ... 2, a later genuine ERR is never swallowed.
    assert rec_link.request("H") == "ERR bad byte in line"

    # (d) Endless stale non-matching replies during flush terminate cleanly with LinkError.
    class EndlessStalePort(SilentPort):
        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            self.readline_calls += 1
            return b"OK H\r\n"

    endless = EndlessStalePort()
    link_e = make_link(endless, timeout_s=0.02, dirty=True)
    with pytest.raises(LinkError):
        link_e.request("X")
    assert endless.writes == [b"\x00\nV 1\n"]
    assert link_e._dirty_tx is True


def test_owed_poison_errs_reset_on_real_reply():
    """OPUS-R3-2(a), OPUS-3 & NEON-R5-1: After a timed-out flush whose late replies were discarded by
    reset_input_buffer(), resyncing on 'V <seq>' leaves zero stale state so a subsequent genuine
    firmware 'ERR line too long' raises HandError instead of being swallowed as a LinkError comm drop."""
    from app.client import HandClient, HandError, LinkError

    class ResetDiscardsLateErrPort:
        def __init__(self) -> None:
            self.timeout = 0.04
            self.writes: list[bytes] = []
            self.rx_buf: list[bytes] = []
            self.poison_writes = 0

        def reset_input_buffer(self) -> None:
            self.rx_buf.clear()

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            if data.startswith(b"\x00\nV "):
                self.poison_writes += 1
                seq = data.split(b"V ", 1)[1].strip()
                if self.poison_writes >= 2:
                    # Flush #1's late replies were cleared by reset_input_buffer(); flush #2 gets its own replies.
                    self.rx_buf.extend(
                        [
                            b"ERR bad byte in line\r\n",
                            f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} ".encode("ascii") + seq + b"\r\n",
                        ]
                    )
            elif data == b"X\n":
                self.rx_buf.append(b"OK X\r\n")
            elif data.startswith(b"S "):
                self.rx_buf.append(b"ERR line too long\r\n")
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            return self.rx_buf.pop(0) if self.rx_buf else b""

    port = ResetDiscardsLateErrPort()
    link = _make_serial_link(port, timeout_s=0.04, dirty_tx=True)
    hc = HandClient(link)

    with pytest.raises(LinkError):
        hc.stop()
    assert link._dirty_tx is True

    hc.stop()
    assert link._dirty_tx is False

    with pytest.raises(HandError, match="line too long"):
        hc.set_joint("index_pip_flex", 1e300)


def test_dirty_flush_drain_obeys_one_timeout():
    """OPUS-R3-2(b), NEON-R2-1 & CARBON-R2-1: _flush_dirty_tx() must bound draining a stream of
    trickling stale non-matching lines to ~1x timeout_s rather than 10x or 64 * timeout_s."""
    import time

    from app.client import HandClient, LinkError

    class TricklingStalePort:
        def __init__(self, timeout_s: float) -> None:
            self.timeout = timeout_s
            self.writes: list[bytes] = []
            self.readline_calls = 0

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            self.readline_calls += 1
            time.sleep(min(0.03, max(0.0, self.timeout)))
            return b"OK H\r\n"

    port = TricklingStalePort(0.04)
    link = _make_serial_link(port, timeout_s=0.04, dirty_tx=True)
    hc = HandClient(link)

    t0 = time.monotonic()
    with pytest.raises(LinkError):
        hc.stop()
    elapsed = time.monotonic() - t0
    assert port.writes == [b"\x00\nV 1\n"]
    assert link._dirty_tx is True
    assert port.readline_calls <= 4, f"dirty flush drained {port.readline_calls} stale reads"
    assert elapsed < 0.5, f"dirty flush drain took {elapsed * 1000:.1f} ms (expected bounded ~1x 40 ms timeout)"


def test_serial_link_normal_request_never_writes_ser_timeout():
    """NEON-R2-2 & CARBON-R2-1: _readline_nonempty() must not assign self.ser.timeout on normal
    requests (avoiding pyserial._reconfigure_port / tcgetattr syscalls on every 20 Hz command),
    must still adjust and restore timeout for SAVE_TIMEOUT_S and blank-line recovery, and must
    suppress _SERIAL_ERRORS during finally timeout restoration."""
    import termios

    from app.client import SAVE_TIMEOUT_S, LinkError

    class CountingTimeoutPort:
        def __init__(self, replies: list[bytes], *, fail_restore: bool = False) -> None:
            self._timeout = 0.05
            self.timeout_writes: list[float] = []
            self.replies = list(replies)
            self.fail_restore = fail_restore

        @property
        def timeout(self) -> float:
            return self._timeout

        @timeout.setter
        def timeout(self, value: float) -> None:
            self.timeout_writes.append(value)
            if self.fail_restore and value == 0.05:
                raise termios.error(5, "Input/output error")
            self._timeout = value

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            return self.replies.pop(0) if self.replies else b""

    # 1) Normal request with timeout_s=None and zero blank lines -> 0 timeout writes!
    p1 = CountingTimeoutPort([b"OK H\r\n"])
    link1 = _make_serial_link(p1, timeout_s=0.05, dirty_tx=False)
    assert link1.request("H") == "OK H"
    assert p1.timeout_writes == [], f"normal request wrote ser.timeout: {p1.timeout_writes}"

    # 2) Explicit SAVE_TIMEOUT_S writes new timeout and restores 0.05 in finally.
    p2 = CountingTimeoutPort([b"OK C S\r\n"])
    link2 = _make_serial_link(p2, timeout_s=0.05, dirty_tx=False)
    assert link2.request("C S", timeout_s=SAVE_TIMEOUT_S) == "OK C S"
    assert p2.timeout_writes == [SAVE_TIMEOUT_S, 0.05]
    assert p2.timeout == 0.05

    # 3) Blank-line skip adjusts remaining timeout and restores 0.05 in finally.
    p3 = CountingTimeoutPort([b"\r\n", b"OK X\r\n"])
    link3 = _make_serial_link(p3, timeout_s=0.05, dirty_tx=False)
    assert link3.request("X") == "OK X"
    assert len(p3.timeout_writes) == 2 and p3.timeout == 0.05

    # 4) termios.error during finally timeout restore after a disconnect does not mask primary LinkError.
    class DisconnectReadPort(CountingTimeoutPort):
        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            raise termios.error(5, "device unplugged")

    p4 = DisconnectReadPort([], fail_restore=True)
    link4 = _make_serial_link(p4, timeout_s=0.05, dirty_tx=False)
    with pytest.raises(LinkError, match="device unplugged"):
        link4.request("C S", timeout_s=SAVE_TIMEOUT_S)
    assert link4._dirty_tx is True


def test_hold_until_enter_fails_safe_when_query_returns_non_status(monkeypatch, capsys):
    """OPUS-1: hold_until_enter() must never fail open when query() returns None or any
    non-Status object—both mid-hold (beat thread) and post-Enter (fast Enter) must send X
    to stop outputs and raise HandError."""
    import time

    from app.client import HandClient, HandError, SimLink, hold_until_enter

    for bad_val in (None, object()):
        # 1) Fast Enter (hits post-Enter query check)
        class BadQueryFast(HandClient):
            def query(self, _val=bad_val):
                return _val

        link_fast = SimLink()
        hc_fast = BadQueryFast(link_fast)
        monkeypatch.setattr("builtins.input", lambda _p: "")
        with pytest.raises(HandError):
            hold_until_enter(hc_fast, "measure")
        assert not link_fast.sim.enabled and link_fast.sim.reason == "host", (
            f"post-Enter non-Status {bad_val!r} failed open without sending X"
        )

        # 2) Mid-hold (hits periodic beat() query check)
        class BadQueryBeat(HandClient):
            def query(self, _val=bad_val):
                return _val

        link_beat = SimLink()
        hc_beat = BadQueryBeat(link_beat)
        monkeypatch.setattr("builtins.input", lambda _p: time.sleep(0.18))
        capsys.readouterr()
        with pytest.raises(HandError):
            hold_until_enter(hc_beat, "measure")
        out = capsys.readouterr().out
        assert not link_beat.sim.enabled and link_beat.sim.reason == "host", (
            f"mid-hold non-Status {bad_val!r} failed open without sending X"
        )
        assert "the joint is limp" in out


def test_firmware_serve_line_credits_400ms_cs_behind_queued_l(tmp_path: Path):
    """OPUS-2(b), NEON-3 & OPUS-R3-1: hand1::serve_line() (called directly by firmware/firmware.ino)
    samples cmd_now before handle() and tx_now after handle() and credits (tx_now - cmd_now) to
    ReplyTx, so a 400 ms C S flash erase behind a half-sent queued L reply with
    availableForWrite()==0 drops zero replies even on the next loop() pass before the host drains
    the FIFO, delivering both L and OK C S intact (defeats single-clock cmd_now revert, pre-handle
    tx_now, and missing blocked_ms credit)."""
    cpp = r"""
#include <cstdio>
#include <cstring>
#include <string>

#include "src/controller.h"
#include "src/serial_tx.hpp"

struct SlowFlashOut : hand1::Output {
  uint32_t *clock_ms = nullptr;
  uint32_t save_delay_ms = 0;
  bool set_pulse(uint8_t, uint8_t, uint16_t) override { return true; }
  void all_off() override {}
  void enable_outputs() override {}
  bool save_calibration(const hand1::Calibration &) override {
    if (clock_ms) *clock_ms += save_delay_ms;
    return true;
  }
  bool board_setup(uint8_t) override { return true; }
  bool board_check(uint8_t) override { return true; }
  float rail_volts() override { return 5.5f; }
};

struct UsbFifo {
  static const int FIFO_CAP = 256;
  std::string tx;
  int fifo_used = 0;
  int availableForWrite() const { return FIFO_CAP - fifo_used; }
  size_t write(const uint8_t *buf, size_t n) {
    if ((int)n > availableForWrite()) return 0;
    tx.append(reinterpret_cast<const char *>(buf), n);
    fifo_used += (int)n;
    return n;
  }
  void host_drain(int bytes) { fifo_used = bytes >= fifo_used ? 0 : fifo_used - bytes; }
};

static int failures = 0;
#define CHECK(c) do { if (!(c)) { ++failures; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

int main() {
  // 1) 400 ms C S flash erase behind a queued 650-byte L with availableForWrite() == 0
  //    (defeats single-clock cmd_now revert, pre-handle tx_now, and missing blocked_ms credit).
  {
    uint32_t clock_ms = 1000;
    auto clock = [&]() -> uint32_t { return clock_ms; };
    SlowFlashOut out;
    out.clock_ms = &clock_ms;
    out.save_delay_ms = 400;
    hand1::Controller ctl(out);
    hand1::ReplyTx tx;
    UsbFifo ser;
    char reply[REPLY_MAX_LEN];
    ctl.begin(nullptr, clock_ms);

    // Compute exact expected L reply first.
    char want_l[REPLY_MAX_LEN];
    CHECK(ctl.handle("L", clock_ms, want_l, sizeof want_l));
    const std::string expected = std::string(want_l) + "\r\nOK C S\r\n";

    // Queue L via serve_line: fills 256-byte TinyUSB FIFO, leaving remainder queued with avail == 0.
    hand1::serve_line(ctl, tx, ser, "L", reply, sizeof reply, clock);
    CHECK(tx.pending() && tx.dropped() == 0 && ser.availableForWrite() == 0);

    // 10 ms pass, then C S runs and blocks for 400 ms while L is still queued and FIFO is full.
    clock_ms += 10;
    hand1::serve_line(ctl, tx, ser, "C S", reply, sizeof reply, clock);
    CHECK(std::strcmp(reply, "OK C S") == 0);
    CHECK(tx.pending() && tx.dropped() == 0);

    // Next loop() pass before the host drains the FIFO: a single pre-handle cmd_now sample leaves
    // last_progress_ms_ 411 ms stale (>= 60 ms) and drops both the queued L remainder and OK C S.
    tx.pump(ser, clock_ms + 1);
    CHECK(tx.pending() && tx.dropped() == 0);

    // Host drains FIFO: both L and OK C S must arrive byte-for-byte intact with 0 drops.
    ++clock_ms;
    for (int i = 0; i < 40 && tx.pending(); ++i) {
      ser.host_drain(64);
      ++clock_ms;
      tx.pump(ser, clock_ms);
    }
    CHECK(!tx.pending() && tx.dropped() == 0);
    CHECK(ser.tx == expected);
  }

  // 2) Standalone 400 ms C S across uint32_t millis() wraparound with availableForWrite() == 0
  //    at return (defeats single-clock cmd_now revert and pre-handle tx_now when ring was empty).
  {
    uint32_t clock_ms = 0xFFFFFF00U;
    auto clock = [&]() -> uint32_t { return clock_ms; };
    SlowFlashOut out;
    out.clock_ms = &clock_ms;
    out.save_delay_ms = 400;
    hand1::Controller ctl(out);
    hand1::ReplyTx tx;
    UsbFifo ser;
    char reply[REPLY_MAX_LEN];
    ctl.begin(nullptr, clock_ms);

    ser.fifo_used = UsbFifo::FIFO_CAP;  // 0 bytes free when C S completes
    hand1::serve_line(ctl, tx, ser, "C S", reply, sizeof reply, clock);
    CHECK(tx.pending() && tx.dropped() == 0);
    tx.pump(ser, clock_ms + 1);  // next loop() pass: the host has not drained the FIFO yet
    CHECK(tx.pending() && tx.dropped() == 0);
    ser.host_drain(256);
    tx.pump(ser, clock_ms + 2);
    CHECK(!tx.pending() && tx.dropped() == 0 && ser.tx == "OK C S\r\n");
  }

  std::printf("done failures=%d\n", failures);
  return failures ? 1 : 0;
}
"""
    out = _compile_and_run_cpp(
        tmp_path,
        "test_serve_line_400ms",
        cpp,
        [FW / "src" / "controller.cpp", FW / "src" / "kinematics.cpp"],
    )
    assert "failures=0" in out


def test_teleop_filter_seeded_reset_rejects_first_frame_glitch_and_accepts_confirmed_move(
    tmp_path: Path, monkeypatch
):
    """OPUS-4: TeleopFilter.reset(seed=...) seeded with _hand_base at Enable/STOP/apply/slider
    resets must reject a single-frame glitch on the very first frame after reset (without rejecting
    the following genuine frame), while accepting two consecutive genuine frames."""
    import threading

    from app import teleop
    from app.client import ManualClock, SimLink
    from app.poses import load_presets
    from cad import kinematics as K

    fist = load_presets()["fist"]
    open_pose = dict(K.HOME)

    # 1) Direct TeleopFilter.reset(seed=K.HOME): first-frame fist glitch rejected, open frames stay at 0
    filt = teleop.TeleopFilter(alpha=0.4, outlier_deg=45.0, confirm_frames=2)
    filt.reset(seed=open_pose)
    seq_glitch = [fist, open_pose, open_pose, open_pose, open_pose]
    outs = [filt.update(p)["index_pip_flex"] for p in seq_glitch]
    assert all(v == pytest.approx(0.0) for v in outs), f"first-frame glitch leaked after seeded reset: {outs}"

    # Two consecutive genuine fist frames after seeded reset: frame 1 held, frame 2 confirmed, frame 3 converges
    filt.reset(seed=open_pose)
    o1 = filt.update(fist)["index_pip_flex"]
    o2 = filt.update(fist)["index_pip_flex"]
    o3 = filt.update(fist)["index_pip_flex"]
    assert o1 == pytest.approx(0.0)
    assert o2 == pytest.approx(95.0 * 0.4)
    assert o3 > o2

    # Unseeded reset() still accepts first frame directly when no seed is supplied
    filt.reset()
    assert filt.update(fist)["index_pip_flex"] == pytest.approx(95.0)

    # 2) End-to-end App.camera_loop() after apply(K.HOME) / enable() / on_slider() / stop()
    clock = ManualClock()
    link = SimLink(clock=clock)
    _root, _hc, app = _make_gui(tmp_path, link)
    try:
        lm_fist = teleop.landmarks_from_pose(fist, scale=0.001)
        lm_open = teleop.landmarks_from_pose(open_pose, scale=0.001)

        def run_camera_sequence(frames: list) -> list[dict[str, float]]:
            step_ev = threading.Event()
            delivered = threading.Event()
            published: list[dict[str, float]] = []

            def scripted(_cam, stop=None):
                for lm in frames:
                    yield lm
                    step_ev.wait(timeout=10.0)
                    step_ev.clear()

            orig_update = app.teleop_filter.update

            def track_update(pose):
                res = orig_update(pose)
                delivered.set()
                return res

            monkeypatch.setattr(teleop, "camera_landmarks", scripted)
            monkeypatch.setattr(app.teleop_filter, "update", track_update)
            th = threading.Thread(target=app.camera_loop, args=(0,))
            th.start()
            try:
                for idx in range(len(frames)):
                    assert delivered.wait(timeout=10.0), f"frame {idx} never reached filter"
                    delivered.clear()
                    # Wait briefly until camera_loop stores _teleop_pose under _teleop_lock
                    for _ in range(50):
                        pose = app.teleop_pose
                        if pose is not None:
                            break
                        threading.Event().wait(0.002)
                    assert pose is not None
                    published.append(pose)
                    app.step()
                    step_ev.set()
            finally:
                th.join(timeout=10.0)
                monkeypatch.setattr(app.teleop_filter, "update", orig_update)
            assert not th.is_alive()
            return published

        # (a) After apply(K.HOME) + enable(): single fist glitch then open frames -> never moves toward fist
        app.apply(open_pose)
        app.enable()
        pubs = run_camera_sequence([lm_fist, lm_open, lm_open])
        for idx, p in enumerate(pubs):
            assert p["index_pip_flex"] == pytest.approx(0.0, abs=0.5), (
                f"frame {idx} published glitch toward fist after apply(HOME): {p['index_pip_flex']}"
            )
        assert app.pose["index_pip_flex"] == pytest.approx(0.0, abs=0.5)

        # (b) Two consecutive fist frames after apply(K.HOME) -> accepted on frame 2
        app.apply(open_pose)
        pubs2 = run_camera_sequence([lm_fist, lm_fist])
        assert pubs2[0]["index_pip_flex"] == pytest.approx(0.0, abs=0.5)
        assert pubs2[1]["index_pip_flex"] == pytest.approx(95.0 * 0.4, abs=1.0)
        assert app.pose["index_pip_flex"] == pytest.approx(95.0 * 0.4, abs=1.0)

        # (c) After hand-joint slider reset and after stop()+enable(), first-frame glitch is rejected
        app.apply(open_pose)
        app.on_slider("index_pip_flex", 0.0)
        assert app.teleop_filter.update(fist)["index_pip_flex"] == pytest.approx(0.0)
        app.stop()
        app.enable()
        assert app.teleop_filter.update(fist)["index_pip_flex"] == pytest.approx(0.0)
        assert app.teleop_filter.update(fist)["index_pip_flex"] == pytest.approx(95.0 * 0.4)
    finally:
        app.close()


def test_app_construction_seeds_teleop_filter_with_live_hand_base(tmp_path: Path):
    """OPUS-R3-2(c) & OPUS-4: App.__init__() must seed teleop_filter from _hand_base immediately
    so a frame-1 glitch arriving right after construction (before any preset, slider, or Enable
    click) is rejected while a confirmed second frame still tracks."""
    from app import teleop
    from app.client import ManualClock, SimLink
    from cad import kinematics as K

    link = SimLink(clock=ManualClock())
    _root, _hc, app = _make_gui(tmp_path, link)
    try:
        glitch = K.clamp({**K.home_pose(), **{n: K.home_pose()[n] + 60.0 for n in teleop.hand_joints()}})
        out1 = app.teleop_filter.update(glitch)
        for n in teleop.hand_joints():
            assert out1[n] == pytest.approx(K.home_pose()[n]), (
                f"first-frame glitch leaked on {n} right after App(): {out1[n]} != {K.home_pose()[n]}"
            )
        out2 = app.teleop_filter.update(glitch)
        assert out2["index_pip_flex"] > K.HOME["index_pip_flex"]
    finally:
        app.close()


def test_readline_nonempty_restores_timeout_if_setter_raises_after_mutating():
    """CARBON-R3-2: pyserial's timeout setter stores _timeout BEFORE calling _reconfigure_port();
    if setting timeout_s=1.0 raises SerialException/OSError inside _reconfigure_port(),
    _readline_nonempty() must still restore ser.timeout back to 0.05 in finally."""
    from app.client import LinkError

    class FailingTimeoutPort:
        def __init__(self):
            self._timeout = 0.05
            self.writes: list[bytes] = []

        @property
        def timeout(self):
            return self._timeout

        @timeout.setter
        def timeout(self, value):
            self._timeout = value
            if value == 1.0:
                raise OSError("reconfigure port failed")

        def reset_input_buffer(self):
            pass

        def reset_output_buffer(self):
            pass

        def write(self, data: bytes):
            self.writes.append(data)
            return len(data)

        def read_until(self, expected=b"\n", size=None):
            return b"OK C S\r\n"

        def close(self):
            pass

    port = FailingTimeoutPort()
    link = _make_serial_link(port, timeout_s=0.05, dirty_tx=False)
    with pytest.raises(LinkError):
        link.request("C S", timeout_s=1.0)
    assert port.timeout == pytest.approx(0.05), f"ser.timeout stuck at {port.timeout} after setter error"


# --- Council Round 5 fixes (CARBON-R4-1..4) ---
def test_camera_mid_session_disconnect_raises_surfaces_error_and_stops_hand(tmp_path: Path, monkeypatch):
    """CARBON-R4-1: Mid-session OpenCV VideoCapture.read() -> (False, None) or isOpened() -> False
    while stop is unset must raise RuntimeError in teleop.camera_landmarks() (while still calling
    cap.release()), surface camera_error through App.camera_loop(), and immediately stop and
    de-energize the hand instead of leaving H heartbeats holding the last grasp."""
    import sys
    import threading
    from types import SimpleNamespace

    from app import teleop
    from app.client import LinkError, ManualClock, SimLink
    from app.poses import load_presets
    from cad import kinematics as K

    fist = load_presets()["fist"]
    lm_fist = teleop.landmarks_from_pose(fist, scale=0.001)

    def _mp_result(pts):
        hand = SimpleNamespace(landmark=[SimpleNamespace(x=float(a), y=float(b), z=float(c)) for a, b, c in pts])
        return SimpleNamespace(
            multi_hand_world_landmarks=[hand],
            multi_handedness=[SimpleNamespace(classification=[SimpleNamespace(label="Left")])],
        )

    class FakeHands:
        def __init__(self, **_kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

        def process(self, frame):
            return _mp_result(lm_fist) if frame == "hand" else SimpleNamespace(
                multi_hand_world_landmarks=None, multi_handedness=None
            )

    fake_mp = SimpleNamespace(solutions=SimpleNamespace(hands=SimpleNamespace(Hands=FakeHands)))
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)

    # 1a) Direct camera_landmarks(): 1 valid frame then (False, None) with stop unset -> raises RuntimeError & releases
    caps_1a: list = []

    class UnplugReadCap:
        def __init__(self, _cam):
            self.opened = True
            self.released = False
            self.reads = 0
            caps_1a.append(self)

        def isOpened(self):
            return self.opened

        def read(self):
            self.reads += 1
            if self.reads == 1:
                return True, "hand"
            return False, None

        def release(self):
            self.opened = False
            self.released = True

    monkeypatch.setitem(
        sys.modules, "cv2", SimpleNamespace(VideoCapture=UnplugReadCap, COLOR_BGR2RGB=1, cvtColor=lambda f, _c: f)
    )
    stop_unset = threading.Event()
    got_1a = []
    with pytest.raises(RuntimeError, match="camera 0"):
        for pts in teleop.camera_landmarks(0, stop=stop_unset):
            got_1a.append(pts)
    assert len(got_1a) == 1
    assert caps_1a and caps_1a[0].released, "cap.release() was not called after mid-session read failure"

    # 1b) Direct camera_landmarks(): isOpened() drops to False mid-session with stop unset -> raises RuntimeError & releases
    caps_1b: list = []

    class UnplugOpenedCap(UnplugReadCap):
        def __init__(self, _cam):
            super().__init__(_cam)
            caps_1b.append(self)

        def isOpened(self):
            return self.opened and self.reads < 1

    monkeypatch.setitem(
        sys.modules, "cv2", SimpleNamespace(VideoCapture=UnplugOpenedCap, COLOR_BGR2RGB=1, cvtColor=lambda f, _c: f)
    )
    got_1b = []
    with pytest.raises(RuntimeError, match="camera 0"):
        for pts in teleop.camera_landmarks(0, stop=threading.Event()):
            got_1b.append(pts)
    assert len(got_1b) == 1
    assert caps_1b and caps_1b[0].released, "cap.release() was not called after isOpened() turned False"

    # 1c) Stop event set during cap.read() returning (False, None) -> clean exit without raising RuntimeError
    stop_during_read = threading.Event()
    caps_1c: list = []

    class StopInterruptedCap:
        def __init__(self, _cam):
            self.released = False
            caps_1c.append(self)

        def isOpened(self):
            return not self.released

        def read(self):
            stop_during_read.set()
            return False, None

        def release(self):
            self.released = True

    monkeypatch.setitem(
        sys.modules, "cv2", SimpleNamespace(VideoCapture=StopInterruptedCap, COLOR_BGR2RGB=1, cvtColor=lambda f, _c: f)
    )
    assert list(teleop.camera_landmarks(0, stop=stop_during_read)) == []
    assert caps_1c and caps_1c[0].released

    # 2) End-to-end App(..., camera=0): real _camera_thread tracks a live grasp -> mid-session webcam
    #    disconnect -> camera_error surfaced, cap released, and hand stopped/de-energized.
    caps_e2e: list = []
    enable_done = threading.Event()
    allow_unplug = threading.Event()

    class MidSessionUnplugCap:
        def __init__(self, _cam):
            self.released = False
            self.live_reads = 0
            caps_e2e.append(self)

        def isOpened(self):
            return not self.released

        def read(self):
            if not enable_done.wait(timeout=10.0):
                return False, None
            self.live_reads += 1
            if self.live_reads <= 2:
                return True, "hand"
            allow_unplug.wait(timeout=10.0)
            return False, None

        def release(self):
            self.released = True

    monkeypatch.setitem(
        sys.modules, "cv2", SimpleNamespace(VideoCapture=MidSessionUnplugCap, COLOR_BGR2RGB=1, cvtColor=lambda f, _c: f)
    )
    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)

    from app.client import HandClient
    from app.main import App
    from app.poses import PoseStore

    clock = ManualClock()
    link = SimLink(clock=clock)
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")
    root.withdraw()
    hc = HandClient(link)
    app = App(root, hc, link, camera=0, store=PoseStore(tmp_path / "poses_r5_cam.json"))
    try:
        assert app._camera_thread is not None
        app.enable()
        assert link.sim.enabled and link.sim.oe
        enable_done.set()
        # Wait until _camera_thread publishes the confirmed fist pose (frame 2 clears confirm_frames=2)
        for _ in range(200):
            tp = app.teleop_pose
            if tp is not None and tp["index_pip_flex"] > 0.0:
                break
            threading.Event().wait(0.01)
        app.step()
        assert app.pose["index_pip_flex"] > 0.0, "expected tracked grasp before webcam disconnect"
        assert link.sim.enabled and link.sim.oe

        # Unplug webcam mid-grasp
        allow_unplug.set()
        app._camera_thread.join(timeout=10.0)
        assert not app._camera_thread.is_alive(), "camera thread did not exit on disconnect"
        assert caps_e2e and caps_e2e[0].released, "VideoCapture.release() was not called on disconnect"

        clock.advance(250)
        app.last_query = 0
        app.step()
        assert app.camera_error.startswith("camera: camera 0"), repr(app.camera_error)
        assert not link.sim.enabled and not link.sim.oe and not link.sim.pulses, (
            f"hand stayed energized after camera disconnect: enabled={link.sim.enabled}, oe={link.sim.oe}"
        )
        assert link.sim.reason == "host"
        assert not app.was_enabled
        assert app.pose == K.HOME
        assert "outputs off (host)" in app.status.get()
        assert app.status.get().endswith(app.camera_error), app.status.get()

        # Subsequent 50 ms ticks must keep the hand off and preserve camera_error in status
        for _ in range(5):
            clock.advance(50)
            app.step()
        assert not link.sim.enabled and not link.sim.oe
        assert app.camera_error in app.status.get()
    finally:
        enable_done.set()
        allow_unplug.set()
        app.close()

    # 3) Simultaneous USB hub disconnect (camera unplug + X fails with LinkError): sends only X, no H/P,
    #    preserves camera_error in STOP warning, and firmware 300 ms timeout still de-energizes the hand.
    class DropXLink(SimLink):
        def __init__(self, clock):
            super().__init__(clock=clock)
            self.sent: list[str] = []
            self.drop_x = False

        def request(self, line: str, timeout_s: float | None = None) -> str:
            self.sent.append(line)
            if self.drop_x and line == "X":
                raise LinkError("usb hub lost")
            return super().request(line, timeout_s)

    caps_hub: list = []

    class ImmediateUnplugCap:
        def __init__(self, _cam):
            self.released = False
            caps_hub.append(self)

        def isOpened(self):
            return not self.released

        def read(self):
            return False, None

        def release(self):
            self.released = True

    monkeypatch.setitem(
        sys.modules, "cv2", SimpleNamespace(VideoCapture=ImmediateUnplugCap, COLOR_BGR2RGB=1, cvtColor=lambda f, _c: f)
    )
    clock_h = ManualClock()
    link_h = DropXLink(clock_h)
    _root_h, _hc_h, app_h = _make_gui(tmp_path, link_h)
    try:
        app_h.apply(fist)
        app_h.enable()
        link_h.drop_x = True
        app_h.camera_loop(0)
        start = len(link_h.sent)
        app_h.step()
        assert app_h.stop_pending
        assert app_h.camera_error in app_h.status.get()
        assert "STOP not confirmed" in app_h.status.get()
        for _ in range(10):  # advance until firmware 300 ms command timeout turns outputs off
            if not app_h.stop_pending:
                break
            clock_h.advance(50)
            app_h.last_query = 0
            app_h.step()
        cmds = [ln.split()[0] for ln in link_h.sent[start:]]
        assert "X" in cmds and not {"H", "P", "E"} & set(cmds), cmds
        assert not app_h.stop_pending
        assert not link_h.sim.enabled and link_h.sim.reason == "timeout"
        assert app_h.camera_error in app_h.status.get()
    finally:
        app_h.close()


def test_stale_owed_poison_errs_does_not_swallow_immediate_err_line_too_long():
    """CARBON-R4-2 & NEON-R5-1: After a timed-out dirty-TX flush whose late replies were discarded by
    reset_input_buffer() or remained in flight, resyncing on 'V <seq>' drains all prior poison/sync
    replies so a genuine 'ERR line too long' on the immediate recovery request always raises HandError
    with drops == 1 (never LinkError with drops == 2)."""
    from app.client import HandClient, HandError, LinkError

    # (a) Flush #1 times out, its late replies arrive in OS RX buffer and are discarded by Flush #2's
    #     reset_input_buffer(); immediate recovery command exceeds LINE_MAX_LEN -> HandError, drops == 1.
    class ImmediateOversizeRecoveryPort:
        def __init__(self) -> None:
            self.timeout = 0.04
            self.writes: list[bytes] = []
            self.rx_buf: list[bytes] = []
            self.poison_writes = 0

        def reset_input_buffer(self) -> None:
            self.rx_buf.clear()

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            if data.startswith(b"\x00\nV "):
                self.poison_writes += 1
                seq = data.split(b"V ", 1)[1].strip()
                if self.poison_writes >= 2:
                    self.rx_buf.extend(
                        [
                            b"ERR bad byte in line\r\n",
                            f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} ".encode("ascii") + seq + b"\r\n",
                        ]
                    )
            elif len(data.rstrip(b"\r\n")) > 256:
                self.rx_buf.append(b"ERR line too long\r\n")
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            return self.rx_buf.pop(0) if self.rx_buf else b""

    p1 = ImmediateOversizeRecoveryPort()
    link1 = _make_serial_link(p1, timeout_s=0.04, dirty_tx=True)
    hc1 = HandClient(link1)

    with pytest.raises(LinkError):
        hc1.stop()
    assert link1._dirty_tx is True
    assert hc1.drops == 1

    # Flush #1's late replies land in OS RX buffer before the next call clears it
    p1.rx_buf.extend([b"ERR bad byte in line\r\n", f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} 1\r\n".encode("ascii")])
    with pytest.raises(HandError, match="line too long"):
        hc1.set_joint("index_pip_flex", 1e300)
    assert hc1.drops == 1, f"genuine ERR line too long was swallowed as a drop: drops={hc1.drops}"
    assert p1.poison_writes == 2 and p1.writes[-1].startswith(b"S index_pip_flex ")
    # Under CARBON-R12-1 / NEON-R12-2, any non-refusal HandError (including ERR line too long) re-arms resync.
    assert link1._dirty_tx is True

    # (b) Flush #1 terminated a >256-byte partial line (so reply(P_1) == 'ERR line too long'), timed out;
    #     Flush #2 drains reply(P_1), stale V ... 1, and reply(P_2) until V ... 2 arrives, leaving
    #     only the immediate recovery command's own genuine 'ERR line too long'.
    class LateBadByteThenTooLongPort:
        def __init__(self) -> None:
            self.timeout = 0.04
            self.writes: list[bytes] = []
            self.in_flight: list[bytes] = []
            self.poison_writes = 0

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            if data.startswith(b"\x00\nV "):
                self.poison_writes += 1
                if self.poison_writes == 2:
                    self.in_flight.extend(
                        [
                            b"ERR line too long\r\n",
                            f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} 1\r\n".encode("ascii"),
                            b"ERR bad byte in line\r\n",
                            f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} 2\r\n".encode("ascii"),
                        ]
                    )
            elif len(data.rstrip(b"\r\n")) > 256:
                self.in_flight.append(b"ERR line too long\r\n")
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            return self.in_flight.pop(0) if self.in_flight else b""

    p2 = LateBadByteThenTooLongPort()
    link2 = _make_serial_link(p2, timeout_s=0.04, dirty_tx=True)
    hc2 = HandClient(link2)

    with pytest.raises(LinkError):
        hc2.stop()
    assert hc2.drops == 1

    with pytest.raises(HandError, match="line too long"):
        hc2.set_joint("index_pip_flex", 1e300)
    assert hc2.drops == 1
    assert p2.in_flight == []


def test_serial_link_init_closes_port_and_wraps_errors_on_post_open_failure(monkeypatch):
    """CARBON-R4-3: SerialLink.__init__() must close self.ser and convert OSError /
    serial.SerialException / termios.error to LinkError if post-open sleep or
    reset_input_buffer() fails, and close self.ser before re-raising KeyboardInterrupt
    or other BaseException (even if close() itself raises a serial error)."""
    import termios

    import serial

    import app.main as M
    from app.client import LinkError, SerialLink

    for exc_obj in (
        termios.error(6, "Device not configured"),
        serial.SerialException("usb disconnected"),
        OSError("EIO"),
    ):
        for close_fails in (False, True):
            closed: list[bool] = []

            class FailingResetPort:
                def __init__(self, *_a, **_kw):
                    self.is_open = True

                def reset_input_buffer(self, _exc=exc_obj):
                    raise _exc

                def close(self, _closed=closed, _close_fails=close_fails):
                    _closed.append(True)
                    self.is_open = False
                    if _close_fails:
                        raise OSError("already gone")

            monkeypatch.setattr(serial, "Serial", FailingResetPort)
            monkeypatch.setattr("time.sleep", lambda _s: None)
            with pytest.raises(LinkError, match="/dev/cu.usbmodem1") as ei:
                SerialLink("/dev/cu.usbmodem1")
            assert ei.value.__cause__ is exc_obj
            assert closed == [True], f"port leaked on {type(exc_obj).__name__} (close_fails={close_fails})"

    # KeyboardInterrupt during time.sleep(0.1): closes port (suppressing close error) and propagates
    for close_fails in (False, True):
        closed_kb: list[bool] = []

        class OpenPort:
            def __init__(self, *_a, **_kw):
                self.is_open = True

            def reset_input_buffer(self):
                raise AssertionError("should not reach reset_input_buffer after sleep interrupt")

            def close(self, _closed_kb=closed_kb, _close_fails=close_fails):
                _closed_kb.append(True)
                self.is_open = False
                if _close_fails:
                    raise termios.error(6, "Device not configured")

        def interrupt_sleep(_s):
            raise KeyboardInterrupt

        monkeypatch.setattr(serial, "Serial", OpenPort)
        monkeypatch.setattr("time.sleep", interrupt_sleep)
        with pytest.raises(KeyboardInterrupt):
            SerialLink("/dev/cu.usbmodem1")
        assert closed_kb == [True], f"port leaked on KeyboardInterrupt (close_fails={close_fails})"

    # End-to-end through app.main.main(["--port", ...]): closes port and surfaces LinkError
    main_closed: list[bool] = []

    class MainFailResetPort:
        def __init__(self, *_a, **_kw):
            pass

        def reset_input_buffer(self):
            raise termios.error(6, "Device not configured")

        def close(self):
            main_closed.append(True)

    monkeypatch.setattr(serial, "Serial", MainFailResetPort)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    with pytest.raises(LinkError, match="/dev/cu.usbmodem1"):
        M.main(["--port", "/dev/cu.usbmodem1"])
    assert main_closed == [True]


def test_hold_until_enter_ctrl_c_propagates_when_stop_raises_oserror(monkeypatch):
    """CARBON-R4-4: hold_until_enter()'s !answered cleanup must catch (HandError, LinkError, OSError)
    so an OSError from hc.stop() never masks the user's KeyboardInterrupt (or EOFError)."""
    from app.client import HandClient, SimLink, hold_until_enter

    for input_exc in (KeyboardInterrupt, EOFError):
        stop_calls: list[bool] = []

        class BrokenStop(HandClient):
            def stop(self, _stop_calls=stop_calls) -> None:
                _stop_calls.append(True)
                raise OSError("port closed")

        hc = BrokenStop(SimLink())
        monkeypatch.setattr("builtins.input", lambda _p, _e=input_exc: (_ for _ in ()).throw(_e()))
        with pytest.raises(input_exc):
            hold_until_enter(hc, "measure")
        assert stop_calls == [True], f"stop() was not attempted during {input_exc.__name__} cleanup"


def test_poison_write_raising_after_delivering_bytes_still_counts_owed_err():
    """OPUS-R4-1 & NEON-R5-1: pyserial Serial.write() can hand b'\\x00\\nV <seq>\\n' to the OS via
    os.write() and then raise SerialTimeoutException('Write timeout'). The next _flush_dirty_tx()
    sends a higher sync tag 'V <seq+1>' and drains all earlier poison/sync replies until exact
    'V ... <seq+1>' arrives, whether flush #1 reached the Pico or was dropped."""
    import serial

    from app.client import HandClient, HandError, LinkError, SerialLink

    class PostWriteRaiseLineReaderPort:
        """Exact firmware LineReader + SimulatedHand port whose replies stay in flight across
        reset_input_buffer() and whose first flush write can raise SerialTimeoutException after
        (or before) delivering bytes to the Pico."""

        def __init__(self, *, deliver_on_poison_raise: bool) -> None:
            self.sim = SimulatedHand()
            self.sim.begin(0)
            self.sim.handle("E", 0)
            self.buf = bytearray()
            self.bad_byte = False
            self.too_long = False
            self.rx_ready: list[bytes] = []
            self.in_flight: list[bytes] = []
            self.timeout = 0.05
            self.writes: list[bytes] = []
            self.fail_prefix_len: int | None = None
            self.fail_first_poison = True
            self.deliver_on_poison_raise = deliver_on_poison_raise

        def reset_input_buffer(self) -> None:
            self.rx_ready.clear()

        def reset_output_buffer(self) -> None:
            pass

        def feed_pico(self, data: bytes) -> None:
            for b in data:
                if b in (10, 13):
                    if self.too_long:
                        rep = "ERR line too long"
                    elif self.bad_byte:
                        rep = "ERR bad byte in line"
                    elif self.buf:
                        line = self.buf.decode("ascii", "replace")
                        _, rep = self.sim.handle(line, 10)
                    else:
                        rep = None
                    self.buf.clear()
                    self.bad_byte = False
                    self.too_long = False
                    if rep is not None:
                        self.in_flight.append((rep + "\r\n").encode("ascii"))
                elif b == 0:
                    self.bad_byte = True
                elif len(self.buf) < P.LINE_MAX_LEN:
                    self.buf.append(b)
                else:
                    self.too_long = True

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            if self.fail_prefix_len is not None:
                n = self.fail_prefix_len
                self.fail_prefix_len = None
                if n > 0:
                    self.feed_pico(data[:n])
                raise serial.SerialTimeoutException("Write timeout")
            if data.startswith(b"\x00\n") and self.fail_first_poison:
                self.fail_first_poison = False
                if self.deliver_on_poison_raise:
                    self.feed_pico(data)
                raise serial.SerialTimeoutException("Write timeout")
            self.feed_pico(data)
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            if self.rx_ready:
                return self.rx_ready.pop(0)
            if self.in_flight:
                return self.in_flight.pop(0)
            return b""

    def make_link(port: PostWriteRaiseLineReaderPort) -> SerialLink:
        link = _make_serial_link(port, timeout_s=0.05, dirty_tx=False)
        return link

    # (a) Core OPUS-R4-1 reproduction: partial P fails -> flush #1 delivers b"\x00\nV 1\n" to Pico
    #     and then raises SerialTimeoutException -> next hc.stop() resyncs on V 2 and sees OK X.
    p1 = PostWriteRaiseLineReaderPort(deliver_on_poison_raise=True)
    p1.fail_prefix_len = 5  # leaves partial P in Pico LineReader
    link1 = make_link(p1)
    hc1 = HandClient(link1)

    with pytest.raises(LinkError):
        hc1.set_pose({"index_mcp_flex": 30.0})
    assert link1._dirty_tx is True

    with pytest.raises(LinkError):
        hc1.heartbeat()  # triggers flush #1, which reaches Pico then raises Write timeout
    assert link1._dirty_tx is True

    hc1.stop()
    assert link1._dirty_tx is False
    assert not p1.sim.enabled and p1.sim.reason == "host"
    assert p1.in_flight == [], f"real reply left in flight: {p1.in_flight}"
    assert hc1.query().reason == "host"

    # (b) >256-byte partial line + post-write raise on flush #1 (interaction with CARBON-R4-2):
    #     flush #2 drains ERR line too long, V ... 1, ERR bad byte in line, and stops on V ... 2.
    p2 = PostWriteRaiseLineReaderPort(deliver_on_poison_raise=True)
    p2.fail_prefix_len = P.LINE_MAX_LEN + 10
    link2 = make_link(p2)
    hc2 = HandClient(link2)

    with pytest.raises(LinkError):
        hc2.request("S " + "0" * (P.LINE_MAX_LEN + 20))
    with pytest.raises(LinkError):
        hc2.heartbeat()

    hc2.stop()
    assert link2._dirty_tx is False
    assert p2.in_flight == []

    # (c) Flush #1 truly never reached the Pico before raising: flush #2 resyncs on V 2 cleanly,
    #     and subsequent genuine ERR raises HandError.
    p3 = PostWriteRaiseLineReaderPort(deliver_on_poison_raise=False)
    p3.fail_prefix_len = 5
    link3 = make_link(p3)
    hc3 = HandClient(link3)

    with pytest.raises(LinkError):
        hc3.set_pose({"index_mcp_flex": 30.0})
    with pytest.raises(LinkError):
        hc3.heartbeat()

    hc3.stop()
    assert link3._dirty_tx is False
    assert p3.in_flight == []
    with pytest.raises(HandError, match="line too long"):
        hc3.set_joint("index_pip_flex", 1e300)


# --- Council Round 6 fixes (NEON-R5-1..2, OPUS-R5-1..2) ---
def test_dirty_tx_sync_tag_prevents_early_return_and_desync_under_stacked_timeouts():
    """NEON-R5-1: SerialLink._flush_dirty_tx() must use a monotonic read-only 'V <seq>' sync tag
    (dropping fragile _owed_poison_errs counting) so:
    (a) multiple stacked post-write timeouts + late poison ERRs + stale Q replies NEVER cause early
        return, failed hc.stop(), stale enabled=True on hc.query(), or stream desync;
    (b) an overlong (>256 B) partial write while a prior poison ERR is in flight does not leak
        'ERR line too long' into the next command;
    (c) a genuine 'ERR line too long' on the immediate recovery request still raises HandError;
    (d) bare 'V' remains 100% backwards-compatible and 'V <seq>' is read-only."""
    import serial

    from app.client import HandClient, HandError, LinkError, SerialLink

    assert not hasattr(SerialLink, "_owed_poison_errs"), "_owed_poison_errs counter should be removed"

    class StackedTimeoutLineReaderPort:
        """Exact firmware LineReader + SimulatedHand port that reproduces pyserial's real
        os.write()-before-SerialTimeoutException behavior across arbitrary stacked failures."""

        def __init__(self) -> None:
            self.sim = SimulatedHand()
            self.sim.begin(0)
            self.sim.handle("E", 0)
            self.buf = bytearray()
            self.bad_byte = False
            self.too_long = False
            self.rx_ready: list[bytes] = []
            self.in_flight: list[bytes] = []
            self.timeout = 0.05
            self.writes: list[bytes] = []
            self.actions: list[tuple[str, int]] = []  # ("partial", n) | ("post_raise", 0) | ("drop_raise", 0) | ("ok", 0)

        def reset_input_buffer(self) -> None:
            self.rx_ready.clear()

        def reset_output_buffer(self) -> None:
            pass

        def feed_pico(self, data: bytes) -> None:
            for b in data:
                if b in (10, 13):
                    if self.too_long:
                        rep = "ERR line too long"
                    elif self.bad_byte:
                        rep = "ERR bad byte in line"
                    elif self.buf:
                        line = self.buf.decode("ascii", "replace")
                        _, rep = self.sim.handle(line, 10)
                    else:
                        rep = None
                    self.buf.clear()
                    self.bad_byte = False
                    self.too_long = False
                    if rep is not None:
                        self.in_flight.append((rep + "\r\n").encode("ascii"))
                elif b == 0:
                    self.bad_byte = True
                elif len(self.buf) < P.LINE_MAX_LEN:
                    self.buf.append(b)
                else:
                    self.too_long = True

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            kind, arg = self.actions.pop(0) if self.actions else ("ok", 0)
            if kind == "partial":
                if arg > 0:
                    self.feed_pico(data[:arg])
                raise serial.SerialTimeoutException("Write timeout")
            if kind == "post_raise":
                self.feed_pico(data)
                raise serial.SerialTimeoutException("Write timeout")
            if kind == "drop_raise":
                raise serial.SerialTimeoutException("Write timeout")
            self.feed_pico(data)
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            if self.rx_ready:
                return self.rx_ready.pop(0)
            if self.in_flight:
                return self.in_flight.pop(0)
            return b""

    def make_link(port: StackedTimeoutLineReaderPort) -> SerialLink:
        link = _make_serial_link(port, timeout_s=0.05, dirty_tx=False, sync_seq=0)
        return link

    # (a1) Exact 8-step NEON-R5-1 repro ending with hc.stop() + hc.query() + hc.heartbeat() + hc.version()
    p1 = StackedTimeoutLineReaderPort()
    p1.actions = [
        ("partial", 5),     # Call 1: set_pose partial write -> dirty
        ("post_raise", 0),  # Call 2: heartbeat -> flush #1 delivered then raises Write timeout
        ("ok", 0),          # Call 3a: query -> flush #2 succeeds
        ("post_raise", 0),  # Call 3b: query -> Q\n delivered then raises Write timeout (stale Q 1 in flight!)
        ("ok", 0),          # Call 4a: stop -> flush #3 must drain stale Q 1 and stop only on V ... 3
        ("ok", 0),          # Call 4b: stop -> X\n
    ]
    link1 = make_link(p1)
    hc1 = HandClient(link1)

    with pytest.raises(LinkError):
        hc1.set_pose({"index_mcp_flex": 30.0})
    with pytest.raises(LinkError):
        hc1.heartbeat()
    with pytest.raises(LinkError):
        hc1.query()

    # Call 4: hc.stop() MUST succeed on the first attempt with zero desync!
    hc1.stop()
    assert link1._dirty_tx is False
    assert not p1.sim.enabled and p1.sim.reason == "host"
    assert p1.in_flight == [], f"replies left in flight after stop(): {p1.in_flight}"

    # Call 5-7: subsequent query, heartbeat, and bare V are 100% synchronized and backwards-compatible
    st1 = hc1.query()
    assert not st1.enabled and st1.reason == "host"
    hc1.heartbeat()
    assert hc1.version() == f"{P.FIRMWARE_NAME} {P.FIRMWARE_VERSION}"
    assert p1.in_flight == []

    # (a2) Safety-critical variant: Call 4 is hc.query() after a real rail drop (hand is stopped/limp).
    #      Must see enabled=False (reason='rail'), NEVER the stale 'Q 1 none ...' from Call 3!
    p2 = StackedTimeoutLineReaderPort()
    p2.actions = [
        ("partial", 5),     # Call 1: set_pose partial write
        ("post_raise", 0),  # Call 2: flush #1 delivered then raises
        ("ok", 0),          # Call 3a: flush #2 succeeds
        ("post_raise", 0),  # Call 3b: Q\n delivered while still enabled -> queues stale 'Q 1 none ...'
    ]
    link2 = make_link(p2)
    hc2 = HandClient(link2)
    with pytest.raises(LinkError):
        hc2.set_pose({"index_mcp_flex": 30.0})
    with pytest.raises(LinkError):
        hc2.heartbeat()
    with pytest.raises(LinkError):
        hc2.query()
    # Now rail drops and stops the hand before Call 4
    p2.sim.rail_v = 0.0
    for step_ms in (10, 20, 30):
        p2.sim.tick(step_ms)
    assert not p2.sim.enabled and p2.sim.reason == "rail"
    st2 = hc2.query()
    assert not st2.enabled and st2.reason == "rail", f"got stale query status: {st2}"
    assert p2.in_flight == []

    # (b) NEON-R5-1 Scenario B: overlong (>256 B) partial write while a prior poison ERR is in flight
    p3 = StackedTimeoutLineReaderPort()
    p3.actions = [
        ("partial", 5),                      # Call 1: partial P
        ("post_raise", 0),                   # Call 2: flush #1 delivered then raises
        ("ok", 0),                           # Call 3a: flush #2
        ("partial", P.LINE_MAX_LEN + 10),    # Call 3b: overlong partial line left in LineReader
    ]
    link3 = make_link(p3)
    hc3 = HandClient(link3)
    with pytest.raises(LinkError):
        hc3.set_pose({"index_mcp_flex": 30.0})
    with pytest.raises(LinkError):
        hc3.heartbeat()
    with pytest.raises(LinkError):
        hc3.request("S " + "0" * (P.LINE_MAX_LEN + 20))
    # Call 4: flush #3 poisons the overlong partial (-> ERR line too long) and syncs on V ... 3; H gets OK H!
    hc3.heartbeat()
    assert link3._dirty_tx is False
    assert p3.in_flight == []

    # (c) Genuine 'ERR line too long' on the immediate recovery request still raises HandError (not swallowed)
    p4 = StackedTimeoutLineReaderPort()
    p4.actions = [
        ("partial", 5),     # Call 1: partial write
        ("post_raise", 0),  # Call 2: flush #1 delivered then raises
    ]
    link4 = make_link(p4)
    hc4 = HandClient(link4)
    with pytest.raises(LinkError):
        hc4.set_pose({"index_mcp_flex": 30.0})
    with pytest.raises(LinkError):
        hc4.heartbeat()
    drops_before = hc4.drops
    with pytest.raises(HandError, match="line too long"):
        hc4.set_joint("index_pip_flex", 1e300)
    assert hc4.drops == drops_before, f"genuine ERR line too long counted as comm drop: {hc4.drops}"
    assert p4.in_flight == []

    # (d) Partial flush write (cut mid-'V 1') still recovers on the next flush with seq=2
    p5 = StackedTimeoutLineReaderPort()
    p5.actions = [
        ("partial", 5),  # Call 1: partial P
        ("partial", 4),  # Call 2: flush #1 delivers b"\x00\nV " (no newline) then raises
    ]
    link5 = make_link(p5)
    hc5 = HandClient(link5)
    with pytest.raises(LinkError):
        hc5.set_pose({"index_mcp_flex": 30.0})
    with pytest.raises(LinkError):
        hc5.heartbeat()
    hc5.stop()
    assert not p5.sim.enabled and p5.sim.reason == "host"
    assert p5.in_flight == []

    # (e) V <seq> is read-only and never refreshes the 300 ms command timeout in SimulatedHand
    sim_ro = SimulatedHand()
    sim_ro.begin(0)
    assert sim_ro.handle("E", 0) == (True, "OK E")
    assert sim_ro.handle("V", 100) == (True, f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION}")
    assert sim_ro.handle("V 99", 250) == (True, f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} 99")
    assert sim_ro.handle("V -1", 260) == (False, "ERR unknown command or wrong arguments")
    assert sim_ro.handle("V 1 2", 260) == (False, "ERR unknown command or wrong arguments")
    sim_ro.tick(P.COMMAND_TIMEOUT_MS + 10)
    assert not sim_ro.enabled and sim_ro.reason == "timeout"


def test_carbon_r5_2_post_timeout_framing_errors_match_firmware_replay(tmp_path: Path) -> None:
    """CARBON-R5-2: LineReader rejects TOO_LONG and BAD_BYTE before Controller::handle(), so a
    post-timeout framing error leaves outputs unchanged until tick()/valid line, matching firmware.ino."""
    from tests.test_app import _build_replay, _replayed, _simulated

    exe = _build_replay(tmp_path)
    t_over = P.COMMAND_TIMEOUT_MS + 50
    for bad in ("S" * (P.LINE_MAX_LEN + 10), "\x00"):
        script = [("C", 0, "E"), ("C", t_over, bad), ("O", 0, ""), ("T", t_over, ""), ("O", 0, "")]
        assert _simulated(script) == _replayed(exe, script), f"mismatch for {bad!r}"


def test_carbon_r5_3_serial_link_init_wraps_serial_open_errors_as_link_error(monkeypatch) -> None:
    """CARBON-R5-3: SerialLink.__init__ must convert serial.Serial() open failures (SerialException,
    termios.error, OSError) into LinkError instead of leaking raw pyserial/termios exceptions."""
    import termios

    import serial

    from app.client import LinkError, SerialLink

    for exc in (serial.SerialException("port busy"), termios.error(5, "Input/output error"), OSError("no device")):
        def _fail(*_args, _exc=exc, **_kwargs):
            raise _exc

        monkeypatch.setattr(serial, "Serial", _fail)
        with pytest.raises(LinkError, match="/dev/ttyFAKE"):
            SerialLink("/dev/ttyFAKE", baud=115200, timeout_s=0.1)


def test_r7_sim_float32_overflow_rail_monkeypatch_and_zero_fma_parity(tmp_path: Path, monkeypatch) -> None:
    """NEON-R7-1, NEON-R7-3, CARBON-R7-1, CARBON-R7-3, CARBON-R7-4:
    1. _f32 saturates >FLT_MAX to +-inf like C float (no OverflowError on 1e39 / 1e300).
    2. rail_v comparisons use float32 (R 4.4999999 rounds to 4.50f and enables like firmware).
    3. Monkeypatching P.SERVO_PULSE_MIN_US / P.SLEW_DEG_PER_S takes effect live (no import-time freeze).
    4. Host replay built with -ffp-contract=off matches app/sim.py bit-for-bit on FMA-sensitive inputs."""
    from app import sim as sim_mod
    from cad import parameters as P
    from tests.test_app import _build_replay, _replayed, _simulated

    # 1. Float32 overflow saturates like C float without raising OverflowError.
    assert sim_mod.clamp_joint(0, 1e39) == sim_mod._f32(P.JOINTS[0].hi)
    assert sim_mod.clamp_joint(0, -1e300) == sim_mod._f32(P.JOINTS[0].lo)
    assert sim_mod.pulse_us(1e39) == P.SERVO_PULSE_MAX_US
    assert sim_mod.pulse_us(-1e300) == P.SERVO_PULSE_MIN_US
    assert sim_mod.approach(0.0, 1e39, 10.0) == 10.0
    assert sim_mod.servo_deg(0, [1e39] * len(P.JOINTS), 0.0) <= P.SERVO_RANGE_DEG

    # 2. Float32 rail_v parity on 4.4999999 vs 4.50f threshold.
    exe = _build_replay(tmp_path)
    rail_script = [("R", 0, "4.4999999"), ("C", 0, "E"), ("T", 10, ""), ("C", 10, "Q")]
    assert _simulated(rail_script) == _replayed(exe, rail_script)

    # 3. Exact 0-us parity on FMA-sensitive commands (J01=-1.75; C J13 17.82 + S J13 34.47; J18=-44.95500564575195).
    fma_script = [
        ("C", 0, "E"),
        ("C", 10, "S J01 -1.75"),
        ("C", 20, "C J13 17.82"),
        ("C", 30, "S J13 34.47"),
        ("C", 40, "S J18 -44.95500564575195"),
        ("T", 100, ""),
        ("T", 200, ""),
        ("C", 200, "H"),
        ("T", 300, ""),
        ("T", 400, ""),
        ("O", 400, ""),
        ("C", 410, "Q"),
    ]
    sim_out = _simulated(fma_script)
    assert sim_out == _replayed(exe, fma_script)
    o_line = next(line for line in sim_out if line.startswith("O "))
    assert int(o_line.split()[-1]) == 1001, f"expected RP2040 1001 us on J18=-44.95500564575195, got {o_line}"

    # 4. Live monkeypatching of cad.parameters constants (no import-time frozen caches).
    with monkeypatch.context() as mp:
        mp.setattr(P, "SERVO_PULSE_MIN_US", 600)
        assert sim_mod.pulse_us(0.0) == 600
        mp.setattr(P, "SLEW_DEG_PER_S", 100.0)
        s = sim_mod.SimulatedHand()
        s.begin(0)
        s.handle("E", 0)
        s.handle("S J02 90", 0)
        s.tick(10)
        assert abs(s.target[1] - (P.JOINTS[1].home + 1.0)) < 1e-4

        # OPUS-R8-1: monkeypatching P.JOINTS itself (e.g. lowering J02 hi from 90 to 80) takes effect live.
        from dataclasses import replace

        patched_joints = list(P.JOINTS)
        patched_joints[1] = replace(patched_joints[1], hi=80.0)
        mp.setattr(P, "JOINTS", tuple(patched_joints))
        assert sim_mod.clamp_joint(1, 85.0) == 80.0
        s2 = sim_mod.SimulatedHand()
        s2.begin(0)
        ok, reply_s = s2.handle("S J02 85", 0)
        assert ok and reply_s == "OK S J02 80.00 clamped", reply_s
        ok_l, reply_l = s2.handle("L", 0)
        assert ok_l and "J02 index_mcp_flex 0.00 80.00 0.00" in reply_l, reply_l


def test_opus_r8_2_ruff_config_checks_firmware_app_files_from_any_cwd(tmp_path: Path) -> None:
    """OPUS-R8-2, OPUS-R9-1 & CARBON-R9-3: ruff must be pinned in pyproject.toml dev deps and
    uv.lock, documented in README.md, check tests/test_docs.py, and lint the firmware/app Python
    files identically from repo root, /tmp, and checkouts under ancestor directories named
    tools/cad/bom — never silently linting 0 files."""
    import importlib.util
    import sys
    import tomllib

    # OPUS-R9-1: ruff must be declared in [dependency-groups] dev, locked in uv.lock, and documented in README.md.
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    dev_deps = pyproject.get("dependency-groups", {}).get("dev", [])
    assert any(dep.startswith("ruff") for dep in dev_deps), f"ruff missing from [dependency-groups].dev: {dev_deps}"
    assert 'name = "ruff"' in (ROOT / "uv.lock").read_text(), "ruff missing from uv.lock"
    assert "ruff check" in (ROOT / "README.md").read_text(), "ruff check command missing from README.md"

    if importlib.util.find_spec("ruff") is not None:
        ruff_cmd = [sys.executable, "-m", "ruff"]
    else:
        exe = shutil.which("ruff")
        if not exe:
            pytest.skip("ruff not installed (run uv sync)")
        ruff_cmd = [exe]

    expected_basenames = {
        "client.py",
        "kinematics.py",
        "main.py",
        "poses.py",
        "sim.py",
        "teleop.py",
        "visualizer.py",
        "gen_config.py",
        "test_app.py",
        "test_audit_20261207_fw_app.py",
        "test_docs.py",
        "test_firmware.py",
        "test_name_case.py",
    }

    for cwd, extra in [
        (str(ROOT), []),
        ("/tmp", [str(ROOT)]),
        ("/tmp", ["--config", str(ROOT / "pyproject.toml"), str(ROOT)]),
    ]:
        files_res = subprocess.run(
            [*ruff_cmd, "check", "--no-cache", "--show-files", *extra],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert files_res.returncode == 0, files_res.stderr
        checked = [line.strip() for line in files_res.stdout.splitlines() if line.strip().endswith(".py")]
        basenames = {Path(p).name for p in checked}
        assert expected_basenames <= basenames, (cwd, extra, sorted(expected_basenames - basenames), checked)

        lint_res = subprocess.run(
            [*ruff_cmd, "check", "--no-cache", *extra],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert lint_res.returncode == 0, (cwd, extra, lint_res.stdout + lint_res.stderr)

    # CARBON-R9-3: a checkout residing under ancestor segments named tools/cad/bom must still lint app/sim.py & test_docs.py.
    nested = tmp_path / "tools" / "cad" / "bom" / "hand1"
    (nested / "app").mkdir(parents=True)
    (nested / "tests").mkdir(parents=True)
    shutil.copy(ROOT / "pyproject.toml", nested / "pyproject.toml")
    shutil.copy(ROOT / "app" / "sim.py", nested / "app" / "sim.py")
    shutil.copy(ROOT / "tests" / "test_docs.py", nested / "tests" / "test_docs.py")
    for cwd in ("/tmp", str(tmp_path / "tools"), str(nested)):
        nested_files = subprocess.run(
            [*ruff_cmd, "check", "--no-cache", "--config", str(nested / "pyproject.toml"), "--show-files", str(nested)],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert nested_files.returncode == 0, nested_files.stderr
        nested_names = {Path(line.strip()).name for line in nested_files.stdout.splitlines() if line.strip().endswith(".py")}
        assert {"sim.py", "test_docs.py"} <= nested_names, (cwd, nested_names, nested_files.stdout + nested_files.stderr)


def test_carbon_r9_1_reply_tx_midline_poison_and_client_validation(tmp_path: Path) -> None:
    """CARBON-R9-1: ReplyTx must poison mid-line stall/overflow cutoffs with NUL+CRLF (\\x00\\r\\n),
    SerialLink must reject NUL-poisoned partial lines with HandError while skipping bare recovery
    separators ahead of the next real reply, HandClient must strictly validate set_joint/set_trim/
    version/set_pose tokens and joint codes even without NUL, and docs/wiring.md must match."""
    from app.client import HandClient, HandError

    # 1) Compile real C++ ReplyTx and capture actual wire bytes for mid-line stalls at tricky cutoffs.
    cpp = r"""
#include <cstdio>
#include <cstring>
#include <string>
#include "src/serial_tx.hpp"

struct BoundedSink {
  int allow = 0;
  std::string wire;
  int availableForWrite() const { return allow; }
  size_t write(const uint8_t *buf, size_t n) {
    int take = allow < (int)n ? allow : (int)n;
    if (take <= 0) return 0;
    wire.append(reinterpret_cast<const char *>(buf), (size_t)take);
    allow -= take;
    return (size_t)take;
  }
};

static void emit_case(const char *tag, const char *reply, int cut_bytes, int step_drain) {
  hand1::ReplyTx tx;
  BoundedSink sink;
  tx.send_line(reply, 0);
  sink.allow = cut_bytes;
  tx.pump(sink, 0);
  // Stall past STALL_TIMEOUT_MS -> drops remainder and latches NUL+CR+LF poison terminator.
  tx.pump(sink, hand1::ReplyTx::STALL_TIMEOUT_MS);
  // Drain recovery terminator (either 1 byte at a time or all at once) then deliver OK X.
  tx.send_line("OK X", hand1::ReplyTx::STALL_TIMEOUT_MS + 1);
  for (uint32_t t = hand1::ReplyTx::STALL_TIMEOUT_MS + 1; tx.pending() || sink.wire.find("OK X\r\n") == std::string::npos; ++t) {
    sink.allow = step_drain;
    tx.pump(sink, t);
    if (t > hand1::ReplyTx::STALL_TIMEOUT_MS + 200) break;
  }
  std::printf("CASE %s ", tag);
  for (unsigned char c : sink.wire) std::printf("%02x", c);
  std::printf("\n");
}

int main() {
  emit_case("s_short", "OK S J02 45.00", 6, 64);          // "OK S J"
  emit_case("s_valid_prefix", "OK S J02 45.00", 10, 1);   // "OK S J02 4" (1-byte drain!)
  emit_case("s_before_lf", "OK S J02 45.00", 15, 64);     // "OK S J02 45.00\r" (cut before \n!)
  emit_case("c_dash", "OK C J02 -2.00", 10, 64);          // "OK C J02 -"
  emit_case("c_valid_prefix", "OK C J02 -2.00", 11, 64);  // "OK C J02 -2"
  emit_case("v_short", "V hand1 0.1.0", 3, 64);           // "V h"
  emit_case("v_valid_prefix", "V hand1 0.1.0", 10, 64);   // "V hand1 0."
  return 0;
}
"""
    out = _compile_and_run_cpp(tmp_path, "test_carbon_r9_1_reply_tx", cpp)
    wires: dict[str, bytes] = {}
    for line in out.splitlines():
        if line.startswith("CASE "):
            _, tag, hex_bytes = line.split()
            wires[tag] = bytes.fromhex(hex_bytes)

    assert wires["s_short"] == b"OK S J\x00\r\nOK X\r\n", wires["s_short"]
    assert wires["s_valid_prefix"] == b"OK S J02 4\x00\r\nOK X\r\n", wires["s_valid_prefix"]
    assert wires["s_before_lf"] == b"OK S J02 45.00\r\x00\r\nOK X\r\n", wires["s_before_lf"]
    assert wires["c_dash"] == b"OK C J02 -\x00\r\nOK X\r\n", wires["c_dash"]
    assert wires["c_valid_prefix"] == b"OK C J02 -2\x00\r\nOK X\r\n", wires["c_valid_prefix"]
    assert wires["v_short"] == b"V h\x00\r\nOK X\r\n", wires["v_short"]
    assert wires["v_valid_prefix"] == b"V hand1 0.\x00\r\nOK X\r\n", wires["v_valid_prefix"]

    # 2) Feed the real C++ ReplyTx wire lines through SerialLink + HandClient.
    class WirePort:
        def __init__(self, frames: list[bytes], *, reply_sync: bool = False) -> None:
            self.frames = list(frames)
            self.reply_sync = reply_sync
            self.timeout = 0.05

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            if self.reply_sync and data.startswith(b"\x00\nV "):
                seq = data.split(b"V ", 1)[1].strip()
                # Insert the Pico's poison ERR + sync tag ahead of the next command's wire reply.
                self.frames[:0] = [
                    b"ERR bad byte in line\r\n",
                    f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} ".encode("ascii") + seq + b"\r\n",
                ]
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            return self.frames.pop(0) if self.frames else b""

    def make_serial_client(wire: bytes) -> HandClient:
        # Split into \n-terminated lines just like pyserial.readline()
        lines = [part + b"\n" for part in wire.split(b"\n")[:-1]]
        link = _make_serial_link(WirePort(lines, reply_sync=True), timeout_s=0.05, dirty_tx=False, sync_seq=0)
        return HandClient(link)

    for tag in ("s_short", "s_valid_prefix", "s_before_lf"):
        hc = make_serial_client(wires[tag])
        with pytest.raises(HandError):
            hc.set_joint("index_mcp_flex", 45.0)
        # The following OK X line on the wire must still arrive cleanly!
        hc.stop()

    for tag in ("c_dash", "c_valid_prefix"):
        hc = make_serial_client(wires[tag])
        with pytest.raises(HandError):
            hc.set_trim("index_mcp_flex", -2.0)
        hc.stop()

    for tag in ("v_short", "v_valid_prefix"):
        hc = make_serial_client(wires[tag])
        with pytest.raises(HandError):
            hc.version()
        hc.stop()

    # Flushed-prefix case: partial prefix was already discarded by reset_input_buffer(), so bare
    # b"\x00\r\n" arrives ahead of b"OK X\r\n" -> SerialLink skips bare recovery terminator cleanly.
    hc_flushed = make_serial_client(b"\x00\r\nOK X\r\n")
    hc_flushed.stop()

    # Dirty-TX flush must NOT accept a NUL-poisoned sync reply b"V hand1 0.1.0 1\x00\r\n".
    dirty_link = _make_serial_link(WirePort([b"V hand1 0.1.0 1\x00\r\n", b"V hand1 0.1.0 1\r\n", b"OK X\r\n"]), timeout_s=0.05, dirty_tx=True, sync_seq=0)
    assert dirty_link.request("X") == "OK X"
    assert not dirty_link._dirty_tx

    # 3) Strict HandClient reply validation even on raw unpoisoned truncated or wrong-joint lines.
    class StubLink:
        def __init__(self, r: str) -> None:
            self.r = r

        def request(self, _line: str, _timeout_s: float | None = None) -> str:
            return self.r

    for bad_s in (
        "OK S J",
        "OK S J02",
        "OK S J02 -",
        "OK S J02 4",
        "OK S J02 45.",
        "OK S J02 45.0",
        "OK S J02 nan",
        "OK S J02 inf",
        "OK S J02 45.00 clamp",
        "OK S J02 45.00 clamped extra",
        "OK S J01 0.00",
        "OK S J02 4\x00",
    ):
        with pytest.raises(HandError, match="."):
            HandClient(StubLink(bad_s)).set_joint("index_mcp_flex", 45.0)

    for ident in ("index_mcp_flex", "J02", "j02", "2"):
        assert HandClient(StubLink("OK S J02 45.00")).set_joint(ident, 45.0) == "OK S J02 45.00"
        assert HandClient(StubLink("OK S J02 90.00 clamped")).set_joint(ident, 95.0) == "OK S J02 90.00 clamped"

    for bad_c in (
        "OK C J",
        "OK C J02",
        "OK C J02 -",
        "OK C J02 -2",
        "OK C J02 -2.",
        "OK C J02 -2.0",
        "OK C J02 nan",
        "OK C J02 inf",
        "OK C J02 1.50 extra",
        "OK C J01 1.50",
        "OK C S",
        "OK C R",
        "OK C J02 -2\x00",
    ):
        with pytest.raises(HandError):
            HandClient(StubLink(bad_c)).set_trim("index_mcp_flex", -2.0)

    for ident in ("index_mcp_flex", "J02", "j02", "2"):
        HandClient(StubLink("OK C J02 -2.00")).set_trim(ident, -2.0)

    for bad_v in ("V ", "V h", "V hand1", "V hand1 0.1.0 1", "V hand1 0.\x00"):
        with pytest.raises(HandError):
            HandClient(StubLink(bad_v)).version()
    assert HandClient(StubLink("V hand1 0.1.0")).version() == "hand1 0.1.0"

    for bad_p in ("OK P clamped=-1", "OK P clamped=999", "OK P clamped=1 extra", "OK P clamped=1\x00"):
        with pytest.raises(HandError):
            HandClient(StubLink(bad_p)).set_pose({})

    # 4) docs/wiring.md section 5 must accurately describe mid-line recovery framing (not claim it only arrives as an empty line).
    wiring_s5 = (ROOT / "docs" / "wiring.md").read_text().split("## 5. Serial protocol", 1)[1]
    assert "a bare CR/LF separator is sent once TX space reopens, arriving as an empty line" not in wiring_s5
    assert "NUL" in wiring_s5 and "truncated" in wiring_s5 and "empty line" in wiring_s5


def test_opus_r9_3_limits_and_check_limits_enforce_order_and_code(monkeypatch) -> None:
    """OPUS-R9-3: HandClient.limits() and check_limits() must enforce exact positional row order
    AND exact joint code (P.JOINTS[i].code, P.JOINTS[i].name) because P, Q, and C ? are positional."""
    from app.client import HandClient, HandError, ManualClock, SimLink

    class FixedReply:
        def __init__(self, reply: str) -> None:
            self.reply = reply

        def request(self, _line: str, _timeout_s: float | None = None) -> str:
            return self.reply

    # (a) Swapped rows (J02 and J03 swapped, keeping each row's own code/name/limits)
    swapped_joints = list(P.JOINTS)
    swapped_joints[1], swapped_joints[2] = swapped_joints[2], swapped_joints[1]
    swapped_reply = "L" + ";".join(
        f" {j.code} {j.name} {j.lo:.2f} {j.hi:.2f} {j.home:.2f}" for j in swapped_joints
    )
    with pytest.raises(HandError):
        HandClient(FixedReply(swapped_reply)).limits()
    with pytest.raises(HandError):
        HandClient(FixedReply(swapped_reply)).check_limits()

    # (b) Wrong code column at row 1 (J05 instead of J02)
    wrong_code_reply = "L" + ";".join(
        f" {'J05' if i == 1 else j.code} {j.name} {j.lo:.2f} {j.hi:.2f} {j.home:.2f}"
        for i, j in enumerate(P.JOINTS)
    )
    with pytest.raises(HandError):
        HandClient(FixedReply(wrong_code_reply)).limits()
    with pytest.raises(HandError):
        HandClient(FixedReply(wrong_code_reply)).check_limits()

    # (c) End-to-end stale-firmware simulation: firmware built from swapped P.JOINTS must fail host check_limits()
    with monkeypatch.context() as mp:
        mp.setattr(P, "JOINTS", tuple(swapped_joints))
        stale_link = SimLink(clock=ManualClock())
        stale_l_reply = stale_link.request("L")
    # Host runs with real P.JOINTS and rejects the stale firmware's swapped L table.
    with pytest.raises(HandError):
        HandClient(FixedReply(stale_l_reply)).check_limits()


def test_opus_r9_2_cross_from_dangling_keyerror_and_reordered_replay_parity(tmp_path: Path, monkeypatch) -> None:
    """OPUS-R9-2: app/sim.py:_cross_from must raise KeyError on a dangling cross_from name
    (matching gen_config._validate), and a live-reordered P.JOINTS with a modified cross term
    must match a compiled C++ replay built from gen_config.render() bit-for-bit."""
    from dataclasses import replace

    from app import sim as sim_mod
    from firmware import gen_config
    from tests.test_app import _build_replay, _replayed, _simulated

    # (a) Dangling cross_from must raise KeyError in both sim and gen_config (never silently return -1)
    with monkeypatch.context() as mp:
        bad_joints = list(P.JOINTS)
        bad_joints[2] = replace(bad_joints[2], cross_from="index_mcp_flexx")
        mp.setattr(P, "JOINTS", tuple(bad_joints))
        with pytest.raises(KeyError):
            sim_mod._cross_from(P.JOINTS, 2)
        with pytest.raises(KeyError):
            sim_mod.servo_deg(2, [0.0] * len(P.JOINTS), 0.0)
        with pytest.raises(ValueError, match="unknown joint"):
            gen_config.render()

    # (b) Patch index_pip_flex cross -> 0.5 and move it ahead of index_mcp_flex (with matching
    # positional codes J02/J03), render config.h into a tmp_path copy of firmware/, compile C++
    # replay, and assert 0-us parity.
    fw_copy = tmp_path / "fw_reordered" / "firmware"
    shutil.copytree(FW, fw_copy)
    with monkeypatch.context() as mp:
        reordered = list(P.JOINTS)
        pip = replace(reordered[2], cross=0.5, code="J02")
        mcp = replace(reordered[1], code="J03")
        reordered[1], reordered[2] = pip, mcp
        mp.setattr(P, "JOINTS", tuple(reordered))

        (fw_copy / "config.h").write_text(gen_config.render())
        exe = _build_replay(tmp_path, fw=fw_copy)
        script = [
            ("C", 0, "E"),
            ("C", 10, "S J02 60"),
            ("C", 20, "S J03 40"),
            ("T", 100, ""),
            ("T", 200, ""),
            ("C", 200, "H"),
            ("T", 300, ""),
            ("O", 300, ""),
            ("C", 300, "Q"),
            ("C", 310, "S index_mcp_flex 85"),
            ("C", 320, "S index_pip_flex 25"),
            ("T", 420, ""),
            ("T", 520, ""),
            ("C", 520, "H"),
            ("T", 620, ""),
            ("O", 620, ""),
        ]
        sim_out = _simulated(script)
        fw_out = _replayed(exe, script)
        assert sim_out == fw_out

        # Kill any partial revert to an import-time frozen CROSS_FROM list (where index 1 had -1, no cross term):
        q = [0.0] * len(P.JOINTS)
        q[1] = 25.0  # index_pip_flex at index 1
        q[2] = 85.0  # index_mcp_flex at index 2 (40 deg above mid 45)
        live_us = sim_mod.pulse_us(sim_mod.servo_deg(1, q, 0.0))
        no_cross_q = list(q)
        no_cross_q[2] = 45.0  # mid-range => 0 cross contribution
        frozen_no_cross_us = sim_mod.pulse_us(sim_mod.servo_deg(1, no_cross_q, 0.0))
        assert live_us != frozen_no_cross_us, "cross term had no effect on reordered index_pip_flex"


def test_carbon_r9_4_no_import_time_parameter_caches_in_client_main_visualizer(monkeypatch) -> None:
    """CARBON-R9-4: app/client.py, app/main.py, and app/visualizer.py must read cad.parameters
    dynamically (no frozen _V_NAME, NAMES, baud default, _floats default n, TITLE, or EXTENT)."""
    import serial

    from app import main as main_mod
    from app import visualizer
    from app.client import HandClient, ManualClock, SerialLink, SimLink

    # Capture default visualizer projection before patching FOREARM_END_Z.
    default_frame = visualizer.frame()

    with monkeypatch.context() as mp:
        # 1. FIRMWARE_NAME: SerialLink._flush_dirty_tx and app.main.main()
        mp.setattr(P, "FIRMWARE_NAME", "hand2")
        assert not hasattr(main_mod, "TITLE")
        seen_titles: list[str] = []
        mp.setattr(main_mod, "run_gui", lambda _hc, _link, title, _cam=None: (seen_titles.append(title), 0)[1])
        assert main_mod.main(["--sim"]) == 0
        assert seen_titles == ["hand2 - simulated hand"]

        class SyncPort:
            def __init__(self) -> None:
                self.inbox = [b"V hand1 0.1.0 1\r\n", b"V hand2 0.1.0 1\r\n", b"OK H\r\n"]
                self.timeout = 0.05

            def reset_input_buffer(self) -> None:
                pass

            def reset_output_buffer(self) -> None:
                pass

            def write(self, data: bytes) -> int:
                return len(data)

            def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
                return self.inbox.pop(0) if self.inbox else b""

        link = _make_serial_link(SyncPort(), timeout_s=0.05, dirty_tx=True, sync_seq=0)
        assert link.request("H") == "OK H"
        assert not link._dirty_tx

        # 2. SERIAL_BAUD default in SerialLink.__init__
        mp.setattr(P, "SERIAL_BAUD", 230400)
        seen_baud: list[int] = []

        class FakeSer:
            def __init__(self, _port, baud, **_kw) -> None:
                seen_baud.append(baud)

            def reset_input_buffer(self) -> None:
                pass

            def close(self) -> None:
                pass

        mp.setattr(serial, "Serial", FakeSer)
        mp.setattr("time.sleep", lambda _s: None)
        slink = SerialLink("/dev/null")
        slink.close()
        assert seen_baud == [230400]

        # 3. P.JOINTS subset: HandClient.limits/check_limits/set_pose/query/trims/set_joint/set_trim
        with monkeypatch.context() as mp_sub:
            mp_sub.setattr(P, "JOINTS", P.JOINTS[:2])
            hc = HandClient(SimLink(clock=ManualClock()))
            lim = hc.limits()
            assert list(lim) == [P.JOINTS[0].name, P.JOINTS[1].name]
            hc.check_limits()
            assert hc.set_pose({"index_mcp_flex": 45.0}) == 0
            st = hc.query()
            assert list(st.targets) == [P.JOINTS[0].name, P.JOINTS[1].name]
            assert list(hc.trims()) == [P.JOINTS[0].name, P.JOINTS[1].name]
            assert hc.set_joint("index_mcp_flex", 30.0) == "OK S J02 30.00"
            hc.set_trim("index_mcp_flex", 1.5)

        # 4. FOREARM_END_Z in visualizer.frame() (with full 18-joint table restored for strict FK)
        mp.setattr(P, "FOREARM_END_Z", -400.0)
        shifted_frame = visualizer.frame()
        assert shifted_frame != default_frame


def test_carbon_r10_1_enable_and_hold_fail_safe_on_poisoned_or_garbled_e_reply(tmp_path: Path) -> None:
    """CARBON-R10-1: A non-refusal HandError on 'E' (e.g. ReplyTx NUL-poisoned 'OK\\x00\\r\\n' or
    garbled reply after the Pico already energized all 18 servos) must be treated fail-safe just
    like LinkError in both App.enable() (arming webcam-disconnect auto-stop and fault slider
    release) and hold_until_enter() (sending X immediately before re-raising), while explicit
    firmware 'ERR ...' refusals keep was_enabled=False and do not send spurious X."""
    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")
    root.withdraw()

    from app.client import HandClient, HandError, LinkError, SerialLink, SimulatedHand, hold_until_enter
    from app.main import App
    from app.poses import PoseStore
    from cad import kinematics as K

    class PoisonPort:
        def __init__(self, *, mode: str = "nul") -> None:
            self.sim = SimulatedHand()
            self.sim.begin(0)
            self.now_ms = 0
            self.timeout = 0.05
            self.mode = mode
            self.armed = True
            self.rx: list[bytes] = []
            self.commands: list[str] = []

        def reset_input_buffer(self) -> None:
            self.rx.clear()

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            for ln in data.decode("ascii").splitlines():
                self.commands.append(ln)
                ok, rep = self.sim.handle(ln, self.now_ms)
                if rep is not None:
                    if ln == "E" and ok and self.armed:
                        self.armed = False
                        if self.mode == "nul":
                            self.rx.append(b"OK\x00\r\n")
                        elif self.mode == "garbled":
                            self.rx.append(b"OK H\r\n")
                        elif self.mode == "timeout":
                            pass  # empty readline -> LinkError after Pico already enabled
                    else:
                        self.rx.append((rep + "\r\n").encode("ascii"))
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            return self.rx.pop(0) if self.rx else b""

        def close(self) -> None:
            pass

    def make_serial_link(port: PoisonPort) -> SerialLink:
        link = _make_serial_link(port, timeout_s=0.05, dirty_tx=False, sync_seq=0)
        return link

    # Case A: Webcam disconnect after NUL-poisoned "OK E" must auto-stop outputs and release sliders.
    p_a = PoisonPort(mode="nul")
    link_a = make_serial_link(p_a)
    app_a = App(root, HandClient(link_a), link_a, store=PoseStore(tmp_path / "a.json"))
    try:
        app_a.apply(K.clamp(app_a.presets["fist"]))
        app_a.enable()
        assert p_a.sim.enabled and p_a.sim.oe
        assert app_a.was_enabled, "NUL-poisoned 'OK E' must count outputs as on"
        app_a._camera_error = "camera: camera 0 disconnected"
        for _ in range(5):
            p_a.now_ms += 50
            p_a.sim.tick(p_a.now_ms)
            app_a.step()
        assert not p_a.sim.enabled and not p_a.sim.oe and p_a.sim.reason == "host"
        assert not app_a.stop_pending
        assert app_a.pose["index_mcp_flex"] == 0.0
    finally:
        app_a.close()
        del root

    # Case B: Board fault 10 ms after NUL-poisoned "OK E" must release sliders back to HOME.
    root_b = tk.Tk()
    root_b.withdraw()
    p_b = PoisonPort(mode="nul")
    link_b = make_serial_link(p_b)
    app_b = App(root_b, HandClient(link_b), link_b, store=PoseStore(tmp_path / "b.json"))
    try:
        app_b.apply(K.clamp(app_b.presets["fist"]))
        app_b.enable()
        assert app_b.was_enabled
        p_b.sim.boards_reset[1] = True
        p_b.now_ms += 10
        p_b.sim.tick(p_b.now_ms)
        assert not p_b.sim.enabled and p_b.sim.reason == "board"
        app_b.last_query = 0
        app_b.step()
        assert app_b.pose["index_mcp_flex"] == 0.0
        assert "open pose" in app_b.status.get()
        assert not app_b.was_enabled
    finally:
        app_b.close()
        del root_b

    # Case C: Garbled non-ERR reply ("OK H") to "E" also counts outputs as on.
    root_c = tk.Tk()
    root_c.withdraw()
    p_c = PoisonPort(mode="garbled")
    link_c = make_serial_link(p_c)
    app_c = App(root_c, HandClient(link_c), link_c, store=PoseStore(tmp_path / "c.json"))
    try:
        app_c.apply(K.clamp(app_c.presets["fist"]))
        app_c.enable()
        assert app_c.was_enabled
    finally:
        app_c.close()
        del root_c

    # Case D: Explicit firmware refusal ("ERR no servo power") keeps was_enabled=False and does not reset sliders.
    root_d = tk.Tk()
    root_d.withdraw()
    p_d = PoisonPort(mode="nul")
    p_d.sim.rail_v = 4.0
    link_d = make_serial_link(p_d)
    app_d = App(root_d, HandClient(link_d), link_d, store=PoseStore(tmp_path / "d.json"))
    try:
        app_d.apply(K.clamp(app_d.presets["fist"]))
        app_d.enable()
        assert not p_d.sim.enabled
        assert not app_d.was_enabled, "explicit ERR refusal must leave was_enabled=False"
        app_d.last_query = 0
        app_d.step()
        assert app_d.pose["index_mcp_flex"] == 85.0
    finally:
        app_d.close()
        del root_d

    # Case E: hold_until_enter() sends X immediately when enable() fails without an explicit ERR refusal.
    for mode, exc_type in (("nul", HandError), ("garbled", HandError), ("timeout", LinkError)):
        p_e = PoisonPort(mode=mode)
        hc_e = HandClient(make_serial_link(p_e))
        hc_e.set_pose(K.home_pose())
        with pytest.raises(exc_type):
            hold_until_enter(hc_e, "measure")
        assert not p_e.sim.enabled and not p_e.sim.oe and p_e.sim.reason == "host", (mode, p_e.sim.reason)
        assert "X" in p_e.commands

    # Explicit firmware ERR refusal in hold_until_enter() raises HandError(refused=True) without sending X.
    p_ref = PoisonPort(mode="nul")
    p_ref.sim.rail_v = 4.0
    hc_ref = HandClient(make_serial_link(p_ref))
    hc_ref.set_pose(K.home_pose())
    with pytest.raises(HandError) as exc_info:
        hold_until_enter(hc_ref, "measure")
    assert exc_info.value.refused is True
    assert "X" not in p_ref.commands
    assert p_ref.sim.reason == "boot"


def test_carbon_r10_2_strict_fixed2_ascii_reason_and_semver_validation(monkeypatch) -> None:
    """CARBON-R10-2: HandClient and SerialLink must enforce _FIXED2 in _floats() (with required n),
    reject non-ASCII / control bytes instead of silently decoding to U+FFFD, validate Status.reason
    and enabled/reason pairing in query(), and enforce strict V <name> <x.y.z> semver in version()
    and _flush_dirty_tx()."""
    import dataclasses
    import inspect

    from app.client import HandClient, HandError, LinkError, SerialLink, _floats

    # _floats must not have a dead default None on n (OPUS-R10-2).
    assert inspect.signature(_floats).parameters["n"].default is inspect.Parameter.empty

    class StubLink:
        def __init__(self, reply: str) -> None:
            self.reply = reply

        def request(self, _line: str, _timeout_s: float | None = None) -> str:
            return self.reply

    class RawPort:
        def __init__(self, frames: list[bytes]) -> None:
            self.frames = list(frames)
            self.timeout = 0.05

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            return self.frames.pop(0) if self.frames else b""

    def make_serial_link(frames: list[bytes], *, dirty: bool = False) -> SerialLink:
        link = _make_serial_link(RawPort(frames), timeout_s=0.05, dirty_tx=dirty, sync_seq=0)
        return link

    # 1. SerialLink.request() and HandClient.request() reject non-ASCII / control bytes (no silent U+FFFD).
    for bad_raw in (
        b"V hand1 0.1.0\xff\r\n",
        b"OK H\x80\r\n",
        b"OK E\x07\r\n",
        b"OK E\x0b\r\n",
        b"OK\tE\r\n",
        b"OK E\r\r\n",
        b"\xfe\r\n",
        b"OK\x7f\r\n",
    ):
        with pytest.raises(HandError) as exc_info:
            make_serial_link([bad_raw]).request("H")
        assert exc_info.value.refused is False

    for bad_str in ("V hand1 \ufffd", "OK H\x07", "OK H\x7f", "OK H\xe9"):
        with pytest.raises(HandError) as exc_info:
            HandClient(StubLink(bad_str)).request("H")
        assert exc_info.value.refused is False

    # 2. _FIXED2 enforced across query(), trims(), limits(), check_limits().
    n = len(P.JOINTS)
    z = ["0.00"] * n
    z_str = " ".join(z)
    for bad_num in ("-4", "0", "15.0", "15.", "+1.00", "1e1", "1.000", "nan", "inf"):
        bad_est = " ".join(["0.00"] * (n - 1) + [bad_num])
        with pytest.raises(HandError):
            HandClient(StubLink(f"Q 1 none 0 {z_str} | {bad_est}")).query()
        bad_tgt = " ".join(["0.00"] * (n - 1) + [bad_num])
        with pytest.raises(HandError):
            HandClient(StubLink(f"Q 1 none 0 {bad_tgt} | {z_str}")).query()
        bad_trims = "C " + " ".join(["0.00"] * (n - 1) + [bad_num])
        with pytest.raises(HandError):
            HandClient(StubLink(bad_trims)).trims()
        rows = [f" {j.code} {j.name} {j.lo:.2f} {j.hi:.2f} {j.home:.2f}" for j in P.JOINTS]
        rows[-1] = f" {P.JOINTS[-1].code} {P.JOINTS[-1].name} {P.JOINTS[-1].lo:.2f} {P.JOINTS[-1].hi:.2f} {bad_num}"
        with pytest.raises(HandError):
            HandClient(StubLink("L" + ";".join(rows))).limits()

    # 3. query() validates Status.reason vocabulary and enabled/reason consistency.
    for bad_en, bad_reason in (
        ("1", "bogus"),
        ("1", "bogus\ufffd"),
        ("1", "boot"),
        ("1", "host"),
        ("1", "timeout"),
        ("1", "rail"),
        ("1", "board"),
        ("0", "none"),
        ("0", "bogus"),
    ):
        with pytest.raises(HandError):
            HandClient(StubLink(f"Q {bad_en} {bad_reason} 0 {z_str} | {z_str}")).query()

    assert HandClient(StubLink(f"Q 1 none 0 {z_str} | {z_str}")).query().reason == "none"
    for valid_reason in ("boot", "host", "timeout", "rail", "board"):
        st = HandClient(StubLink(f"Q 0 {valid_reason} 0 {z_str} | {z_str}")).query()
        assert not st.enabled and st.reason == valid_reason

    # 4. version() enforces strict V <ident> <x.y.z> semver (rejecting truncated "V hand1 0.", "V hand1 0.1").
    for bad_v in (
        "V hand1 0.",
        "V hand1 0.1",
        "V hand1 0.1.",
        "V hand1 0.1.0a",
        "V hand1 v0.1.0",
        "V hand1 \ufffd",
        "V !bad 0.1.0",
        "V hand1 0.1.0.4",
    ):
        with pytest.raises(HandError):
            HandClient(StubLink(bad_v)).version()
    assert HandClient(StubLink("V hand1 0.1.0")).version() == "hand1 0.1.0"
    assert HandClient(StubLink("V hand2 1.23.45")).version() == "hand2 1.23.45"

    # 5. _flush_dirty_tx() ignores malformed/non-ASCII/extra-CR sync replies and waits for a valid semver V reply
    #    (CARBON-R10-2, NEON-R11-2).
    dirty_link = make_serial_link(
        [
            b"V hand1 0. 1\r\n",
            b"V hand1 \xff 1\r\n",
            b"V hand1 0.1.0 1\r\r\n",
            b"V hand1 0.1.0 1\x07\r\n",
            b"V hand1 0.1.0 1\x7f\r\n",
            b"V hand1 0.1.0 1\r\n",
            b"OK H\r\n",
        ],
        dirty=True,
    )
    assert dirty_link.request("H") == "OK H"
    assert not dirty_link._dirty_tx

    # Standalone proof that b"V hand1 0.1.0 1\r\r\n" alone cannot clear _dirty_tx (NEON-R11-2).
    cr_cr_lf_link = make_serial_link([b"V hand1 0.1.0 1\r\r\n", b"OK H\r\n"], dirty=True)
    with pytest.raises(LinkError):
        cr_cr_lf_link.request("H")
    assert cr_cr_lf_link._dirty_tx is True

    # 6. limits() rejects duplicate joint codes even if P.JOINTS itself has a duplicate code.
    dup_joints = list(P.JOINTS)
    dup_joints[3] = dataclasses.replace(dup_joints[3], code=dup_joints[1].code)
    dup_reply = "L" + ";".join(f" {j.code} {j.name} {j.lo:.2f} {j.hi:.2f} {j.home:.2f}" for j in dup_joints)
    with monkeypatch.context() as mp:
        mp.setattr(P, "JOINTS", tuple(dup_joints))
        with pytest.raises(HandError, match="duplicate joint code"):
            HandClient(StubLink(dup_reply)).limits()

    # 7. Every unmatched/corrupted reply in SerialLink.request() arms _dirty_tx = True (OPUS-R11-1).
    for frames, exc_type in (
        ([], LinkError),                     # read timeout (no bytes)
        ([b"OK H"], LinkError),              # partial read cut short without \n
        ([b"OK\x00\r\n"], HandError),        # NUL-poisoned ReplyTx mid-line abort
        ([b"OK \xff\r\n"], HandError),       # non-ASCII reply
        ([b"OK H\x07\r\n"], HandError),      # ASCII control byte in reply
        ([b"   \r\n"], LinkError),           # whitespace-only empty reply
    ):
        bad_link = make_serial_link(frames, dirty=False)
        with pytest.raises(exc_type):
            bad_link.request("H")
        assert bad_link._dirty_tx is True, f"_dirty_tx not set for {frames!r}"


def test_carbon_r10_3_opus_r10_2_live_joints_no_frozen_home_clamp_or_shims(tmp_path: Path, monkeypatch) -> None:
    """CARBON-R10-3 & OPUS-R10-2: cad.kinematics, app.client, app.poses, app.teleop, and app.main
    must share one live clamp/home source over P.JOINTS with no duplicated _clamp_pose, no TITLE
    shim, and full GUI/PoseStore/teleop/client consistency under patched home/limits and subsetted
    P.JOINTS."""
    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")
    root.withdraw()

    from dataclasses import replace

    from app import client as client_mod
    from app import main as main_mod
    from app import poses as poses_mod
    from app import teleop
    from app.client import HandClient, ManualClock, SimLink
    from app.main import App
    from app.poses import PoseStore
    from cad import kinematics as K

    # No dead shims or duplicated clamp logic.
    assert not hasattr(main_mod, "TITLE") and "__getattr__" not in vars(main_mod)
    assert not hasattr(client_mod, "_clamp_pose")

    orig = P.JOINTS
    # 1. Patch index_mcp_flex home=15.0 and hi=88.0 (within preset values so all presets load).
    patched = list(orig)
    patched[1] = replace(patched[1], home=15.0, hi=88.0)
    with monkeypatch.context() as mp:
        mp.setattr(P, "JOINTS", tuple(patched))
        n = "index_mcp_flex"

        # Single source of truth across kinematics, poses, PoseStore, teleop, client, and App.
        assert K.home_pose()[n] == 15.0
        assert K.resolve({})[n] == 15.0
        assert K.clamp({})[n] == 15.0
        assert K.clamp({n: 89.5})[n] == 88.0
        assert poses_mod.full_pose({})[n] == 15.0
        assert poses_mod.interpolate({}, {}, 0.5)[n] == 15.0

        store = PoseStore(tmp_path / "live.json")
        store.save("home_live", {})
        assert store.get("home_live")[n] == 15.0
        with pytest.raises(ValueError):
            store.save("too_high", {n: 89.5})

        filt = teleop.TeleopFilter()
        assert filt.update({})[n] == 15.0
        assert filt.update({n: 89.5})[n] <= 88.0

        link = SimLink(clock=ManualClock())
        hc = HandClient(link)
        assert hc.set_pose({}) == 0 and link.sim.goal[1] == 15.0
        assert hc.set_pose({n: 89.5}) == 0 and link.sim.goal[1] == 88.0

        app = App(root, hc, link, store=store)
        try:
            assert app.vars[n].get() == 15.0
            assert app.pose[n] == 15.0
            assert app.shown[n] == 15.0
            assert app._hand_base[n] == 15.0
            app.apply({n: 89.5})
            assert app.pose[n] == 88.0 and app.vars[n].get() == 88.0
            app.enable()
            assert link.sim.enabled and link.sim.goal[1] == 88.0
            app.release()
            assert app.pose[n] == 15.0 and app.vars[n].get() == 15.0
        finally:
            app.close()
            del root

    # 2. Subsetted P.JOINTS[:2] (exact Carbon probe): App, PoseStore, teleop, client, enable() stay 100% in sync
    #    using matching 2-joint presets (production preset loading and FK remain strict, OPUS-R11-2).
    import json

    from app import visualizer as vis_mod

    two_presets = tmp_path / "two_presets.json"
    two_presets.write_text(json.dumps({"open": {}, "flex": {orig[1].name: 35.0}}))
    root2 = tk.Tk()
    root2.withdraw()
    with monkeypatch.context() as mp:
        mp.setattr(P, "JOINTS", orig[:2])
        mp.setattr(poses_mod, "PRESETS_FILE", two_presets)
        mp.setattr(vis_mod, "draw", lambda *_a, **_k: None)
        want_names = (orig[0].name, orig[1].name)
        assert K.joint_names() == want_names
        assert teleop.hand_joints() == want_names
        assert list(K.clamp({})) == list(want_names)
        assert list(poses_mod.full_pose({})) == list(want_names)
        assert poses_mod.interpolate({}, {orig[1].name: 40.0}, 0.5)[orig[1].name] == pytest.approx(20.0)

        store2 = PoseStore(tmp_path / "sub.json")
        store2.save("two", {orig[1].name: 25.0})
        assert list(store2.get("two")) == list(want_names)

        filt2 = teleop.TeleopFilter()
        filt2.reset(K.home_pose())
        assert list(filt2.update({orig[1].name: 10.0})) == list(want_names)

        link2 = SimLink(clock=ManualClock())
        app2 = App(root2, HandClient(link2), link2, store=store2)
        try:
            assert list(app2.vars) == list(want_names)
            assert list(app2.pose) == list(want_names)
            app2.apply({orig[1].name: 40.0})
            app2.enable()
            assert link2.sim.enabled and link2.sim.goal[1] == 40.0
            app2.step()
            app2.release()
            assert app2.pose[orig[1].name] == orig[1].home
        finally:
            app2.close()
            del root2


def test_opus_r11_2_3_4_strict_presets_fk_type_validation_and_live_kinematics_attrs(
    tmp_path: Path, monkeypatch
) -> None:
    """OPUS-R11-2, OPUS-R11-3 & OPUS-R11-4:
    1) App must load presets strictly (never silently dropping a preset with a typo'd joint);
    2) load_presets() must reject non-object presets (null/0/[]/""/list) with ValueError naming the preset;
    3) K.resolve() must reject non-mapping poses and bool/str angles while accepting real numbers (int/float/numpy);
    4) K.link_transforms() must raise KeyError on missing joints instead of silently defaulting to 0.0;
    5) cad.kinematics must keep zero frozen HOME/JOINT_NAMES module globals, serving them live via PEP 562."""
    import json
    from dataclasses import replace

    import numpy as np

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")
    root.withdraw()

    from app import main as main_mod
    from app import poses as poses_mod
    from app.client import HandClient, ManualClock, SimLink
    from app.main import App
    from app.poses import PoseStore, full_pose, load_presets
    from cad import kinematics as K

    try:
        # 1. App rejects a preset file with a typo'd joint key (no silent fallback dropping 'fist').
        assert not hasattr(main_mod, "_presets_for_joints")
        bad_presets = json.loads(poses_mod.PRESETS_FILE.read_text())
        bad_presets["fist"] = {**bad_presets["fist"], "index_mcp_flx": 85.0}
        bad_file = tmp_path / "typo_gestures.json"
        bad_file.write_text(json.dumps(bad_presets))
        with monkeypatch.context() as mp:
            mp.setattr(poses_mod, "PRESETS_FILE", bad_file)
            link = SimLink(clock=ManualClock())
            with pytest.raises(ValueError, match="fist"):
                App(root, HandClient(link), link, store=PoseStore(tmp_path / "user.json"))

        # 2. load_presets() rejects non-object preset values (null, 0, [], "", ["index_mcp_flex"]).
        for bad_entry in (None, 0, [], "", ["index_mcp_flex"], True):
            p = tmp_path / "bad_entry.json"
            p.write_text(json.dumps({"open": {}, "broken": bad_entry}))
            with pytest.raises(ValueError, match="broken"):
                load_presets(p)

        # 3. K.resolve() / full_pose() / load_presets() reject non-mapping inputs and bool/str angles,
        #    while accepting Python and NumPy real numeric types.
        for non_map in (0, [], "", ["index_mcp_flex"]):
            with pytest.raises(ValueError):
                K.resolve(non_map)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                full_pose(non_map)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            full_pose(None)  # type: ignore[arg-type]

        for bad_angle in ("45", True, False, np.bool_(True), None, [10.0], 1 + 0j):
            with pytest.raises(ValueError):
                K.resolve({"index_mcp_flex": bad_angle})  # type: ignore[dict-item]
            with pytest.raises(ValueError):
                K.clamp({"index_mcp_flex": bad_angle})  # type: ignore[dict-item]
        for bad_t in ("0.5", True, False, np.bool_(True), None):
            with pytest.raises(ValueError):
                poses_mod.interpolate({}, {}, bad_t)  # type: ignore[arg-type]

        p_bad_type = tmp_path / "bad_type.json"
        p_bad_type.write_text(json.dumps({"str_angle": {"index_mcp_flex": "45"}}))
        with pytest.raises(ValueError, match="str_angle"):
            load_presets(p_bad_type)
        p_bool = tmp_path / "bool_angle.json"
        p_bool.write_text(json.dumps({"bool_angle": {"index_mcp_flex": True}}))
        with pytest.raises(ValueError, match="bool_angle"):
            load_presets(p_bool)

        for good_angle in (15, 15.5, np.int32(15), np.int64(15), np.float32(15.5), np.float64(15.5)):
            assert K.resolve({"index_mcp_flex": good_angle})["index_mcp_flex"] == pytest.approx(float(good_angle))

        # 4. K.link_transforms() raises KeyError when required joints are missing from P.JOINTS.
        orig = P.JOINTS
        with monkeypatch.context() as mp:
            mp.setattr(P, "JOINTS", orig[:2])
            with pytest.raises(KeyError):
                K.link_transforms()

        # 5. PEP 562 live K.HOME / K.JOINT_NAMES: zero frozen globals, always match live P.JOINTS, fresh dict copy.
        assert "HOME" not in vars(K) and "JOINT_NAMES" not in vars(K)
        h1 = K.HOME
        h1["index_mcp_flex"] = 999.0
        assert K.HOME["index_mcp_flex"] == orig[1].home
        with pytest.raises(AttributeError):
            _ = K.NO_SUCH_KINEMATICS_ATTR

        patched = list(orig)
        patched[1] = replace(patched[1], home=12.5)
        with monkeypatch.context() as mp:
            mp.setattr(P, "JOINTS", tuple(patched))
            assert K.HOME["index_mcp_flex"] == 12.5
            assert K.HOME == K.home_pose()
            assert K.JOINT_NAMES == K.joint_names()
        with monkeypatch.context() as mp:
            mp.setattr(P, "JOINTS", orig[:2])
            assert K.JOINT_NAMES == (orig[0].name, orig[1].name)
            assert K.HOME == {orig[0].name: orig[0].home, orig[1].name: orig[1].home}
    finally:
        root.destroy()
        del root


def test_neon_r11_3_fit_thumb_starts_respect_narrowed_live_j13_bounds(monkeypatch) -> None:
    """NEON-R11-3: app/teleop.py:_fit_thumb() must compute J13 initial guesses inside live
    P.JOINTS bounds instead of hardcoded THUMB_STARTS=(15, 45, 75), so narrowing J13 bounds
    never raises ValueError: Initial guess is outside of provided bounds."""
    from dataclasses import replace

    from app import teleop

    orig = P.JOINTS
    j13_idx = next(i for i, j in enumerate(orig) if j.name == "thumb_cmc_rot")

    for lo, hi, target in (
        (0.0, 60.0, 30.0),
        (20.0, 90.0, 55.0),
        (30.0, 40.0, 35.0),
        (0.0, 10.0, 5.0),
    ):
        patched = list(orig)
        patched[j13_idx] = replace(patched[j13_idx], lo=lo, hi=hi, home=lo)
        with monkeypatch.context() as mp:
            mp.setattr(P, "JOINTS", tuple(patched))
            lm = teleop.landmarks_from_pose({"thumb_cmc_rot": target}, scale=0.004)
            q = teleop.retarget(lm)
            assert lo <= q["thumb_cmc_rot"] <= hi
            assert q["thumb_cmc_rot"] == pytest.approx(target, abs=0.05)


def test_carbon_r11_1_3_4_enable_refusal_set_joint_trim_validation_and_landmarks_arm_bounds(monkeypatch) -> None:
    """CARBON-R11-1, CARBON-R11-3, CARBON-R11-4:
    1) HandClient.enable() marks only complete E refusal replies as refused=True; bare 'ERR',
       truncated rail errors, or unrelated 'ERR bad angle' have refused=False so hold_until_enter()
       sends X immediately.
    2) HandClient.set_joint() and set_trim() reject unknown/whitespace/comma-tainted names and
       non-finite/bool degrees BEFORE transmitting anything over the link.
    3) teleop.landmarks_from_pose() clamps ARM_JOINTS inside live P.JOINTS bounds instead of
       crashing when 0.0 falls outside an arm joint's [lo, hi]."""
    from dataclasses import replace

    import numpy as np

    from app import teleop
    from app.client import HandClient, HandError, hold_until_enter

    class _SpyLink:
        def __init__(self, reply: str) -> None:
            self.reply = reply
            self.sent: list[str] = []

        def request(self, line: str, timeout_s: float | None = None) -> str:
            self.sent.append(line)
            return "OK X" if line == "X" else self.reply

    # 1a. Complete firmware E refusals -> refused=True (hold_until_enter does not need X).
    for refusal in (
        "ERR send P first: after a stop E needs a new pose",
        "ERR board A not answering",
        "ERR no servo power: rail 4.10 V, needs 5.50 V",
        "ERR no servo power: rail nan V, needs 5.50 V",
    ):
        link = _SpyLink(refusal)
        with pytest.raises(HandError) as exc_info:
            HandClient(link).enable()
        assert exc_info.value.refused is True, refusal

    # 1b. Bare 'ERR', truncated rail ERR, or stale 'ERR bad angle' -> refused=False -> hold_until_enter sends X.
    for ambiguous in ("ERR", "ERR no servo power: rail 4.", "ERR bad angle"):
        link = _SpyLink(ambiguous)
        with pytest.raises(HandError) as exc_info:
            hold_until_enter(HandClient(link), "test")
        assert exc_info.value.refused is False, ambiguous
        assert link.sent == ["E", "X"], (ambiguous, link.sent)

    # 2. Pre-send validation on set_joint() and set_trim(): ValueError and 0 wire bytes sent.
    spy = _SpyLink("OK S J02 45.00")
    hc = HandClient(spy)
    for bad_name in ("J02,", " J02 ", "J99", "", 123):
        with pytest.raises(ValueError):
            hc.set_joint(bad_name, 10.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            hc.set_trim(bad_name, 1.0)  # type: ignore[arg-type]
    for bad_deg in (float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError):
            hc.set_joint("J02", bad_deg)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            hc.set_trim("J02", bad_deg)  # type: ignore[arg-type]
    assert spy.sent == []

    # 3. landmarks_from_pose() handles arm joint limits excluding 0.0 cleanly.
    orig = P.JOINTS
    wp_idx = next(i for i, j in enumerate(orig) if j.name == "wrist_pitch")
    patched = list(orig)
    patched[wp_idx] = replace(patched[wp_idx], lo=5.0, hi=45.0, home=10.0)
    with monkeypatch.context() as mp:
        mp.setattr(P, "JOINTS", tuple(patched))
        lm = teleop.landmarks_from_pose()
        assert lm.shape == (21, 3) and np.all(np.isfinite(lm))


# --- Round 13 fixes (NEON-R12-1..3 & CARBON-R12-1..4) --------------------------------------
def test_carbon_r12_2_usb_cdc_disconnect_resets_line_reader_and_drops_pending_tx(tmp_path: Path) -> None:
    """CARBON-R12-2: firmware.ino must track USB CDC connection state via hand1::poll_serial_session()
    after controller.tick() and before reply_tx.pump()/reader.pump(), resetting LineReader, draining
    stale RX bytes, and dropping dead-session ReplyTx lines on disconnect while preserving byte 0
    on reconnect and keeping the 300 ms command timeout running while disconnected."""
    ino = (FW / "firmware.ino").read_text()
    loop_body = ino.split("void loop()", 1)[1]
    assert "static bool serial_connected = false;" in ino
    assert "hand1::poll_serial_session(Serial, reader, reply_tx, serial_connected, SERIAL_BYTES_PER_PASS)" in loop_body
    assert loop_body.index("controller.tick(") < loop_body.index("hand1::poll_serial_session(")
    assert loop_body.index("hand1::poll_serial_session(") < loop_body.index("reply_tx.pump(")
    assert loop_body.index("reply_tx.pump(") < loop_body.index("reader.pump(")

    cpp = r"""
#include <cstdio>
#include <cstring>
#include <string>

#include "src/controller.h"
#include "src/serial_tx.hpp"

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

struct MockSerial {
  bool connected = false;
  std::string rx;
  size_t pos = 0;
  std::string tx;
  explicit operator bool() const { return connected; }
  int available() const { return pos < rx.size() ? (int)(rx.size() - pos) : 0; }
  int read() { return pos < rx.size() ? (unsigned char)rx[pos++] : -1; }
  int availableForWrite() const { return connected ? 256 : 0; }
  size_t write(const uint8_t *buf, size_t n) {
    if (!connected) return 0;
    tx.append(reinterpret_cast<const char *>(buf), n);
    return n;
  }
  void feed_rx(const std::string &s) {
    if (pos == rx.size()) {
      rx.clear();
      pos = 0;
    }
    rx += s;
  }
};

int main() {
  FakeOut out;
  hand1::Controller ctl(out);
  hand1::LineReader rd;
  hand1::ReplyTx tx;
  MockSerial ser;
  bool serial_connected = false;
  uint32_t last_tick_ms = 0;
  uint32_t now = 0;
  char reply[REPLY_MAX_LEN];
  ctl.begin(nullptr, now);

  auto loop_once = [&]() {
    if (now - last_tick_ms >= CONTROL_PERIOD_MS) {
      last_tick_ms = now;
      ctl.tick(now);
    }
    if (!hand1::poll_serial_session(ser, rd, tx, serial_connected, LINE_MAX_LEN + 2)) return;
    tx.pump(ser, now);
    if (rd.pump(ser, LINE_MAX_LEN + 2) == hand1::LineReader::LINE) {
      hand1::serve_line(ctl, tx, ser, rd.line(), reply, sizeof reply, [&]() { return now; });
    }
  };

  // 1. Partial "V " before disconnect must never turn next session's "X\n" into "V X".
  ser.connected = true;
  ser.feed_rx("E\n");
  loop_once();
  if (!ctl.enabled() || !out.oe || ser.tx != "OK E\r\n") return 1;
  ser.tx.clear();

  ser.feed_rx("V ");
  loop_once();
  ser.connected = false;
  now += 10;
  loop_once();

  ser.connected = true;
  ser.feed_rx("X\n");
  now += 10;
  loop_once();
  if (ctl.enabled() || out.oe || std::strcmp(ctl.stop_reason(), "host") != 0 || ser.tx != "OK X\r\n") return 2;

  // 2. Staying disconnected while enabled still runs controller.tick() and fires the 300 ms timeout.
  ser.tx.clear();
  std::string pose = "P";
  for (int j = 0; j < NUM_JOINTS; ++j) pose += " 0.00";
  pose += "\n";
  ser.feed_rx(pose);
  loop_once();
  ser.tx.clear();
  ser.feed_rx("E\n");
  loop_once();
  if (!ctl.enabled() || !out.oe) return 3;

  ser.connected = false;
  for (int i = 0; i < 35; ++i) {
    now += CONTROL_PERIOD_MS;
    loop_once();
  }
  if (ctl.enabled() || out.oe || std::strcmp(ctl.stop_reason(), "timeout") != 0) return 4;
  std::printf("OK\n");
  return 0;
}
"""
    out = _compile_and_run_cpp(
        tmp_path,
        "test_carbon_r12_2",
        cpp,
        extra_srcs=[FW / "src" / "controller.cpp", FW / "src" / "kinematics.cpp"],
    )
    assert out.strip() == "OK"


def test_neon_r12_1_base_exception_arms_dirty_tx_and_stops_hand_on_ctrl_c(monkeypatch) -> None:
    """NEON-R12-1 & CARBON-R12-4:
    1) KeyboardInterrupt (BaseException) during SerialLink.request() write, readline, or dirty-TX flush
       must leave _dirty_tx=True and clear output buffer so immediate finally: hc.stop() poisons any
       partial line in the Pico's LineReader, drains any in-flight reply, and stops outputs cleanly.
    2) hold_until_enter() must catch BaseException around its post-Enter hc.query() so Ctrl-C right
       after Enter immediately calls hc.stop() and turns outputs off before re-raising."""
    from app.client import HandClient, ManualClock, SerialLink, SimLink, hold_until_enter
    from cad import kinematics as K

    class PicoLinePort:
        """Simulates RP2040 LineReader + SimulatedHand with injectable KeyboardInterrupt hooks."""

        def __init__(self) -> None:
            self.sim = SimulatedHand()
            self.sim.begin(0)
            self.timeout = 0.05
            self.line_buf = bytearray()
            self.rx_ready: list[bytes] = []
            self.in_flight: list[bytes] = []
            self.writes: list[bytes] = []
            self.out_resets = 0
            self.interrupt_write_after: int | None = None
            self.interrupt_next_readline = False

        def reset_input_buffer(self) -> None:
            self.rx_ready.clear()

        def reset_output_buffer(self) -> None:
            self.out_resets += 1

        def _feed_bytes(self, chunk: bytes) -> None:
            for b in chunk:
                if b in (10, 13):
                    if self.line_buf:
                        raw = bytes(self.line_buf)
                        self.line_buf.clear()
                        if b"\x00" in raw:
                            rep = "ERR bad byte in line"
                        else:
                            _, rep = self.sim.handle(raw.decode("ascii"), 0)
                        if rep is not None:
                            self.in_flight.append((rep + "\r\n").encode("ascii"))
                else:
                    self.line_buf.append(b)

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            if self.interrupt_write_after is not None:
                n = self.interrupt_write_after
                self.interrupt_write_after = None
                self._feed_bytes(data[:n])
                raise KeyboardInterrupt("Ctrl-C mid-write")
            self._feed_bytes(data)
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            if self.interrupt_next_readline:
                self.interrupt_next_readline = False
                raise KeyboardInterrupt("Ctrl-C mid-read")
            if self.rx_ready:
                return self.rx_ready.pop(0)
            if self.in_flight:
                return self.in_flight.pop(0)
            return b""

    def make_link(port: PicoLinePort) -> SerialLink:
        link = _make_serial_link(port, timeout_s=0.05, dirty_tx=False, sync_seq=0)
        return link

    # (a) Ctrl-C mid-write leaves "P 0.00 " in Pico LineReader; immediate hc.stop() must poison+resync and stop outputs.
    p_w = PicoLinePort()
    link_w = make_link(p_w)
    hc_w = HandClient(link_w)
    hc_w.enable()
    assert p_w.sim.enabled and p_w.sim.oe
    p_w.interrupt_write_after = 7
    with pytest.raises(KeyboardInterrupt):
        hc_w.set_pose(K.home_pose())
    assert link_w._dirty_tx is True
    assert p_w.out_resets == 1
    assert bytes(p_w.line_buf) == b"P 0.00 "
    hc_w.stop()
    assert not p_w.sim.enabled and not p_w.sim.oe and p_w.sim.reason == "host"
    assert link_w._dirty_tx is False
    assert any(w.startswith(b"\x00\nV 1\n") for w in p_w.writes)

    # (b) Ctrl-C mid-read leaves "OK H\r\n" in flight; immediate hc.stop() must drain via V-tag and confirm OK X.
    p_r = PicoLinePort()
    link_r = make_link(p_r)
    hc_r = HandClient(link_r)
    hc_r.enable()
    p_r.interrupt_next_readline = True
    with pytest.raises(KeyboardInterrupt):
        hc_r.heartbeat()
    assert link_r._dirty_tx is True
    assert p_r.in_flight == [b"OK H\r\n"]
    hc_r.stop()
    assert not p_r.sim.enabled and not p_r.sim.oe and p_r.sim.reason == "host"
    assert p_r.in_flight == []
    assert link_r._dirty_tx is False

    # (c) Ctrl-C mid-dirty-TX flush keeps _dirty_tx=True so next hc.stop() resyncs cleanly.
    p_f = PicoLinePort()
    link_f = make_link(p_f)
    hc_f = HandClient(link_f)
    hc_f.enable()
    link_f._dirty_tx = True
    p_f.interrupt_next_readline = True
    with pytest.raises(KeyboardInterrupt):
        hc_f.heartbeat()
    assert link_f._dirty_tx is True
    hc_f.stop()
    assert not p_f.sim.enabled and not p_f.sim.oe and p_f.sim.reason == "host"
    assert link_f._dirty_tx is False

    # (d) Ctrl-C during post-Enter hc.query() inside hold_until_enter() stops outputs on both SimLink and SerialLink.
    monkeypatch.setattr("builtins.input", lambda _prompt: "")

    sim_link = SimLink(clock=ManualClock())

    class InterruptQueryClient(HandClient):
        def query(self):
            raise KeyboardInterrupt("Ctrl-C in post-Enter query")

    hc_sim = InterruptQueryClient(sim_link)
    with pytest.raises(KeyboardInterrupt):
        hold_until_enter(hc_sim, "measure")
    assert not sim_link.sim.enabled and not sim_link.sim.oe and sim_link.sim.reason == "host"

    # End-to-end SerialLink case: KeyboardInterrupt hits inside readline() of post-Enter hc.query() while Q reply is in flight.
    p_q = PicoLinePort()
    link_q = make_link(p_q)
    hc_q = HandClient(link_q)
    orig_write = p_q.write

    def write_arm_interrupt_on_q(data: bytes) -> int:
        if data == b"Q\n":
            p_q.interrupt_next_readline = True
        return orig_write(data)

    p_q.write = write_arm_interrupt_on_q  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt):
        hold_until_enter(hc_q, "measure")
    assert not p_q.sim.enabled and not p_q.sim.oe and p_q.sim.reason == "host"
    assert p_q.in_flight == []
    assert link_q._dirty_tx is False


def test_carbon_r12_4_test_mode_rejects_non_positive_frames() -> None:
    """CARBON-R12-4: run_test_mode() and CLI --frames must reject frames <= 0 (and bool/non-int)
    instead of skipping the loop and reporting ok=True."""
    import sys

    from app import main as M

    for bad_frames in (0, -1, -5, False, True, 1.5):
        with pytest.raises(ValueError, match="frames"):
            M.run_test_mode(seed=0, frames=bad_frames)  # type: ignore[arg-type]

    for cli_frames in ("0", "-5"):
        with pytest.raises(SystemExit) as exc_info:
            M.main(["--test-mode", "--frames", cli_frames])
        assert exc_info.value.code != 0

        proc = subprocess.run(
            [sys.executable, str(ROOT / "app" / "main.py"), "--test-mode", "--frames", cli_frames],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode != 0, (cli_frames, proc.stdout, proc.stderr)
        assert "frames" in (proc.stdout + proc.stderr).lower()


def test_carbon_r12_1_neon_r12_2_protocol_mismatch_arms_resync_and_refused_only_on_enable() -> None:
    """CARBON-R12-1 & NEON-R12-2:
    1) Any non-refusal HandError in HandClient (wrong verb, shifted reply, bad Q/L/S/C/V/P format,
       or _floats failure) must call link.mark_dirty() so SerialLink runs V-tag resync on the very
       next command (especially immediate recovery hc.stop() inside hold_until_enter()).
    2) refused=True must be set ONLY when command verb is 'E' and the reply matches _ENABLE_REFUSAL_RE;
       non-E commands (X, H, Q, V, L, C, S, P) must NEVER set refused=True even if a shifted reply
       contains an enable-refusal ERR string, and must arm resync."""
    from app.client import HandClient, HandError, SerialLink, SimLink, hold_until_enter
    from cad import kinematics as K

    class InFlightFifoPort:
        def __init__(self, preloaded: list[bytes]) -> None:
            self.sim = SimulatedHand()
            self.sim.begin(0)
            self.timeout = 0.05
            self.rx_ready: list[bytes] = []
            self.in_flight: list[bytes] = list(preloaded)
            self.writes: list[bytes] = []

        def reset_input_buffer(self) -> None:
            self.rx_ready.clear()

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            for raw_ln in data.splitlines():
                if b"\x00" in raw_ln:
                    rep = "ERR bad byte in line"
                else:
                    _, rep = self.sim.handle(raw_ln.decode("ascii"), 0)
                if rep is not None:
                    self.in_flight.append((rep + "\r\n").encode("ascii"))
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            if self.rx_ready:
                return self.rx_ready.pop(0)
            if self.in_flight:
                return self.in_flight.pop(0)
            return b""

    class OneReplyPort:
        def __init__(self, reply_line: str) -> None:
            self.reply_bytes = (reply_line + "\r\n").encode("ascii")
            self.timeout = 0.05

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            return self.reply_bytes

    def make_serial_link(port: object) -> SerialLink:
        link = _make_serial_link(port, timeout_s=0.05, dirty_tx=False, sync_seq=0)
        return link

    # 1. FIFO shifted clean replies ("OK H" / "OK C S") answering E while "OK E" is in flight:
    #    hold_until_enter() recovery hc.stop() MUST resync via V-tag, drain "OK E", confirm "OK X",
    #    and leave the link synchronized for subsequent commands.
    for stale in (b"OK H\r\n", b"OK C S\r\n"):
        port = InFlightFifoPort([stale])
        link = make_serial_link(port)
        hc = HandClient(link)
        with pytest.raises(HandError) as exc_info:
            hold_until_enter(hc, "measure")
        assert exc_info.value.refused is False
        assert not port.sim.enabled and not port.sim.oe and port.sim.reason == "host"
        assert port.in_flight == []
        assert link._dirty_tx is False
        assert any(w.startswith(b"\x00\nV 1\n") for w in port.writes), (stale, port.writes)
        assert port.writes[-1] == b"X\n"
        # Next command stays completely synchronized.
        hc.heartbeat()
        assert port.in_flight == []

    # 2. Every HandClient reply-validation failure (including _floats failures) arms SerialLink._dirty_tx = True.
    n = len(P.JOINTS)
    z_str = " ".join(["0.00"] * n)
    mismatch_calls = [
        ("OK C S", lambda c: c.version()),
        ("V hand1 0.", lambda c: c.version()),
        ("OK H", lambda c: c.limits()),
        ("L J01 index_mcp_abd bad", lambda c: c.limits()),
        (
            "L"
            + ";".join(
                f" {j.code} {j.name} {j.lo:.2f} {j.hi:.2f} {'bad' if i == n - 1 else f'{j.home:.2f}'}"
                for i, j in enumerate(P.JOINTS)
            ),
            lambda c: c.limits(),
        ),
        (
            "L"
            + ";".join(
                f" {j.code} {j.name} {j.lo + (5.0 if i == 0 else 0.0):.2f} {j.hi:.2f} {j.home:.2f}"
                for i, j in enumerate(P.JOINTS)
            ),
            lambda c: c.check_limits(),
        ),
        ("OK H", lambda c: c.enable()),
        ("Q 0 boot 0 " + z_str + " | " + z_str, lambda c: c.stop()),
        ("V hand1 0.1.0", lambda c: c.heartbeat()),
        ("OK H", lambda c: c.query()),
        ("Q 1 bogus 0 " + z_str + " | " + z_str, lambda c: c.query()),
        ("Q 1 none 0 " + " ".join(["0.00"] * (n - 1) + ["0.0"]) + " | " + z_str, lambda c: c.query()),
        ("OK H", lambda c: c.set_joint("J02", 10.0)),
        ("OK S J03 10.00", lambda c: c.set_joint("J02", 10.0)),
        ("OK S J02 10.0", lambda c: c.set_joint("J02", 10.0)),
        ("OK H", lambda c: c.set_pose(K.home_pose())),
        ("OK P clamped=999", lambda c: c.set_pose(K.home_pose())),
        ("OK H", lambda c: c.trims()),
        ("C " + " ".join(["0.00"] * (n - 1) + ["0.0"]), lambda c: c.trims()),
        ("OK H", lambda c: c.set_trim("J02", 1.0)),
        ("OK C J03 1.00", lambda c: c.set_trim("J02", 1.0)),
        ("OK C J02 1.0", lambda c: c.set_trim("J02", 1.0)),
        ("OK H", lambda c: c.save_trims()),
        ("OK H", lambda c: c.reset_trims()),
    ]
    for bad_reply, fn in mismatch_calls:
        link = make_serial_link(OneReplyPort(bad_reply))
        hc = HandClient(link)
        with pytest.raises(HandError) as exc_info:
            fn(hc)
        assert exc_info.value.refused is False, bad_reply
        assert link._dirty_tx is True, f"mark_dirty() not called for reply {bad_reply!r}"

    # 3. refused=True is strictly scoped to 'E' matching _ENABLE_REFUSAL_RE; non-E commands NEVER set refused=True
    #    even when a shifted enable-refusal ERR arrives, and MUST arm _dirty_tx.
    shifted_errs = (
        "ERR send P first: after a stop E needs a new pose",
        "ERR board A not answering",
        "ERR no servo power: rail 4.00 V, needs 4.50 V",
        "ERR line too long",
        "ERR bad byte in line",
        "ERR stop first: C S writes flash",
    )
    non_enable_calls = [
        lambda c: c.stop(),
        lambda c: c.heartbeat(),
        lambda c: c.query(),
        lambda c: c.version(),
        lambda c: c.limits(),
        lambda c: c.trims(),
        lambda c: c.reset_trims(),
        lambda c: c.save_trims(),
        lambda c: c.set_joint("J02", 10.0),
        lambda c: c.set_pose(K.home_pose()),
        lambda c: c.set_trim("J02", 1.0),
    ]
    for err in shifted_errs:
        for fn in non_enable_calls:
            link = make_serial_link(OneReplyPort(err))
            with pytest.raises(HandError) as exc_info:
                fn(HandClient(link))
            assert exc_info.value.refused is False, err
            assert link._dirty_tx is True, err

    # Complete firmware E refusals keep refused=True and do NOT dirty the link.
    for e_refusal in (
        "ERR send P first: after a stop E needs a new pose",
        "ERR board B not answering",
        "ERR no servo power: rail 4.10 V, needs 4.50 V",
    ):
        link = make_serial_link(OneReplyPort(e_refusal))
        with pytest.raises(HandError) as exc_info:
            HandClient(link).enable()
        assert exc_info.value.refused is True, e_refusal
        assert link._dirty_tx is False, e_refusal

    # Non-refusal ERR to E (truncated/framing/unrelated) -> refused=False AND arms _dirty_tx.
    for bad_e in ("ERR line too long", "ERR bad byte in line", "ERR bad angle", "ERR no servo power: rail 4."):
        link = make_serial_link(OneReplyPort(bad_e))
        with pytest.raises(HandError) as exc_info:
            HandClient(link).enable()
        assert exc_info.value.refused is False, bad_e
        assert link._dirty_tx is True, bad_e

    # 4. SimLink.mark_dirty() is a clean no-op, and custom links without mark_dirty() still work.
    SimLink().mark_dirty()

    class BareLink:
        def request(self, _line: str) -> str:
            return "OK H"

    with pytest.raises(HandError) as exc_info:
        HandClient(BareLink()).enable()
    assert exc_info.value.refused is False


def test_carbon_r12_3_serial_link_ascii_validation_and_ok_whitespace_guard() -> None:
    """CARBON-R12-3:
    1) SerialLink.request() must reject non-str, CR/LF/NUL/control/non-ASCII inputs with ValueError
       BEFORE touching serial buffers or transmitting a single byte (blocking 'H\\nE' injection),
       while preserving SerialLink.request('') -> LinkError and SerialLink.request('   ') -> 'ERR empty command'.
    2) HandClient.request() must reject non-str and control characters cleanly with ValueError.
    3) HandClient._ok() must reject empty/whitespace-only commands cleanly with ValueError BEFORE
       transmitting, instead of crashing with IndexError on line.split()[0]."""
    from app.client import HandClient, LinkError

    class SpyPort:
        def __init__(self) -> None:
            self.sim = SimulatedHand()
            self.sim.begin(0)
            self.timeout = 0.05
            self.writes: list[bytes] = []
            self.in_resets = 0
            self.out_resets = 0
            self.rx: list[bytes] = []

        def reset_input_buffer(self) -> None:
            self.in_resets += 1
            self.rx.clear()

        def reset_output_buffer(self) -> None:
            self.out_resets += 1

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            for raw_ln in data.splitlines():
                _, rep = self.sim.handle(raw_ln.decode("ascii"), 0)
                if rep is not None:
                    self.rx.append((rep + "\r\n").encode("ascii"))
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            return self.rx.pop(0) if self.rx else b""

    port = SpyPort()
    link = _make_serial_link(port, timeout_s=0.05, dirty_tx=False, sync_seq=0)

    # 1. Invalid inputs to SerialLink.request() raise ValueError with ZERO serial touches.
    for bad in ("H\nE", "H\rE", "H\x00X", "\x00", "H\x07", "H\x1b", "H\x7f", "H\tE", "H\xe9", b"H", None, 123):
        with pytest.raises(ValueError, match="not a single ASCII command line"):
            link.request(bad)  # type: ignore[arg-type]
    assert port.writes == []
    assert port.in_resets == 0
    assert port.out_resets == 0
    assert not port.sim.enabled
    assert link._dirty_tx is False

    # Preserved OPUS-R5-2 contracts on SerialLink: "" -> LinkError, "   " -> "ERR empty command".
    with pytest.raises(LinkError, match="no reply"):
        link.request("")
    assert link.request("   ") == "ERR empty command"

    # 2. HandClient.request() rejects non-str and control chars without counting a drop or touching wire.
    port2 = SpyPort()
    link2 = _make_serial_link(port2, timeout_s=0.05, dirty_tx=False, sync_seq=0)
    hc = HandClient(link2)
    for bad in ("", "H\nE", "H\rE", "H\x00X", "H\x07", "H\x7f", "H\tE", "H\xe9", b"H", None, 123):
        with pytest.raises(ValueError, match="not a single ASCII command line"):
            hc.request(bad)  # type: ignore[arg-type]
    assert hc.drops == 0 and port2.writes == []

    # 3. HandClient._ok() rejects empty and whitespace-only commands with ValueError (never IndexError)
    #    and sends zero bytes on the wire.
    for blank in ("", "   ", "\t", "  ", None, 42):
        with pytest.raises(ValueError):
            hc._ok(blank)  # type: ignore[arg-type]
    assert port2.writes == []
    assert hc.drops == 0


def test_neon_r12_3_set_joint_and_set_trim_accept_numpy_real_scalars_and_reject_bool() -> None:
    """NEON-R12-3: HandClient.set_joint() and set_trim() must accept numbers.Real scalars
    (int, float, np.int32, np.int64, np.float32, np.float64, Fraction) and coerce to finite float,
    while rejecting bool, np.bool_, str, complex, None, NaN, inf, and overflow before touching wire."""
    from fractions import Fraction

    import numpy as np

    from app.client import HandClient, ManualClock, SimLink

    class SpySimLink(SimLink):
        def __init__(self) -> None:
            super().__init__(clock=ManualClock())
            self.sent: list[str] = []

        def request(self, line: str, timeout_s: float | None = None) -> str:
            self.sent.append(line)
            return super().request(line, timeout_s)

    link = SpySimLink()
    hc = HandClient(link)

    for good in (15, 15.5, np.int32(15), np.int64(15), np.float32(15.5), np.float64(15.5), Fraction(31, 2)):
        rep = hc.set_joint("J02", good)  # type: ignore[arg-type]
        assert rep == f"OK S J02 {float(good):.2f}"
        hc.set_trim("J02", good)  # type: ignore[arg-type]
        assert link.sim.trims[1] == pytest.approx(float(good), abs=1e-4)

    before = len(link.sent)
    for bad in (
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        "15.0",
        1 + 0j,
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
        np.float32("nan"),
        np.float32("inf"),
        np.float64("-inf"),
        10**400,
    ):
        with pytest.raises(ValueError, match="angle must be a finite number"):
            hc.set_joint("J02", bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="trim must be a finite number"):
            hc.set_trim("J02", bad)  # type: ignore[arg-type]
    assert len(link.sent) == before, "invalid scalars must be rejected before transmitting"


def test_opus_r12_1_2_shared_real_degrees_handles_overflow_and_decimal(tmp_path, monkeypatch):
    """OPUS-R12-1 & OPUS-R12-2: K.real_degrees converts int/float/numpy/Fraction/Decimal cleanly
    across K.resolve, poses.load_presets/PoseStore/interpolate, run_test_mode, and HandClient
    set_joint/set_trim, raising ValueError (never OverflowError) on 309+-digit ints/Fractions
    and keeping file paths on 401-digit and 5000-digit JSON integer failures."""
    from decimal import Decimal
    from fractions import Fraction

    import numpy as np
    import pytest

    from app import main as app_main
    from app import poses
    from app.client import HandClient, ManualClock, SimLink
    from cad import kinematics as K

    # Shared helper accepts Decimal alongside numpy and Fraction.
    assert K.resolve({"index_mcp_flex": Decimal("12.5")})["index_mcp_flex"] == 12.5
    assert K.resolve({"index_mcp_flex": Fraction(25, 2)})["index_mcp_flex"] == 12.5
    assert K.resolve({"index_mcp_flex": np.float32(12.5)})["index_mcp_flex"] == 12.5
    assert poses.interpolate({}, {"index_mcp_flex": 20.0}, Decimal("0.5"))["index_mcp_flex"] == 10.0

    # Huge integers/Fractions/Decimals raise ValueError, never OverflowError.
    for bad in (10**400, Fraction(10**400, 1), Decimal("1e400"), Decimal("NaN"), Decimal("sNaN"), Decimal("Infinity")):
        with pytest.raises(ValueError, match="must be a finite number"):
            K.resolve({"index_mcp_flex": bad})  # type: ignore[dict-item]
        with pytest.raises(ValueError, match="must be a finite number"):
            poses.interpolate({}, {}, bad)  # type: ignore[arg-type]

    # HandClient set_joint/set_trim accept Decimal and reject huge/NaN Fraction & Decimal pre-send.
    class SpySimLink(SimLink):
        def __init__(self) -> None:
            super().__init__(clock=ManualClock())
            self.sent: list[str] = []

        def request(self, line: str, timeout_s: float | None = None) -> str:
            self.sent.append(line)
            return super().request(line, timeout_s)

    link = SpySimLink()
    hc = HandClient(link)
    assert hc.set_joint("J02", Decimal("10.25")) == "OK S J02 10.25"  # type: ignore[arg-type]
    hc.set_trim("J02", Decimal("3.5"))  # type: ignore[arg-type]
    assert link.sim.trims[1] == pytest.approx(3.5, abs=1e-4)
    before = len(link.sent)
    for bad in (10**400, Fraction(10**400, 1), Decimal("1e400"), Decimal("NaN"), Decimal("sNaN")):
        with pytest.raises(ValueError, match="angle must be a finite number"):
            hc.set_joint("J02", bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="trim must be a finite number"):
            hc.set_trim("J02", bad)  # type: ignore[arg-type]
    assert len(link.sent) == before

    # 401-digit and 5000-digit JSON ints produce path-tagged ValueError in load_presets & PoseStore.
    p401 = tmp_path / "p401.json"
    p401.write_text('{"fist": {"index_mcp_flex": ' + ("1" + "0" * 400) + "}}")
    with pytest.raises(ValueError, match=r"p401\.json.*fist.*must be a finite number"):
        poses.load_presets(p401)
    with pytest.raises(ValueError, match=r"p401\.json.*fist.*must be a finite number"):
        poses.PoseStore(p401)

    p5000 = tmp_path / "p5000.json"
    p5000.write_text('{"fist": {"index_mcp_flex": ' + ("1" + "0" * 4999) + "}}")
    with pytest.raises(ValueError, match=r"p5000\.json"):
        poses.load_presets(p5000)
    with pytest.raises(ValueError, match=r"p5000\.json"):
        poses.PoseStore(p5000)

    # run_test_mode reports ok=False cleanly on an overflowing preset (no OverflowError traceback).
    monkeypatch.setattr(poses, "PRESETS_FILE", p401)
    report = app_main.run_test_mode(frames=2)
    assert report["ok"] is False and "p401.json" in report["error"], report


def test_r13_neon_and_carbon_guards_huge_repr_simlink_parse_joint_run_gui_teleop_and_seed(monkeypatch):
    """NEON-R13-1..3 & CARBON-R13-1..4:
    (1) K.real_degrees never crashes with int_max_str_digits on 10**5000 / Fraction / list and bounds Decimal repr.
    (2) SimLink.request validates single-line ASCII before calling poll().
    (3) parse_joint returns -1 (no ValueError) on >4300-digit joint strings.
    (4) run_gui destroys root and calls hc.stop() when App(...) construction raises.
    (5) teleop.to_hand_frame clamps start via K.clamp() and run_test_mode/CLI reject bad seeds."""
    import sys
    import types
    from decimal import Decimal
    from fractions import Fraction

    import pytest

    from app import main as app_main
    from app import poses, sim, teleop
    from app.client import HandClient, ManualClock, SimLink
    from cad import kinematics as K

    # (1) NEON-R13-1 / CARBON-R13-1: 5000-digit int/Fraction/list & 5000-char Decimal stay bounded ValueError.
    huge_int = 10**5000
    for bad in (huge_int, Fraction(huge_int, 1), [huge_int], Decimal("9" * 5000)):
        with pytest.raises(ValueError, match="index_mcp_flex must be a finite number") as ei:
            K.resolve({"index_mcp_flex": bad})  # type: ignore[dict-item]
        assert len(str(ei.value)) < 120, len(str(ei.value))
    with pytest.raises(ValueError, match="interpolation factor must be a finite number") as ei2:
        poses.interpolate({}, {}, huge_int)  # type: ignore[arg-type]
    assert len(str(ei2.value)) < 120

    # (2) NEON-R13-2 / CARBON-R13-2: SimLink.request validates single-line ASCII before poll().
    clock = ManualClock()
    link = SimLink(clock=clock)
    clock.advance(500)
    last_before = link._last
    for bad_line in ("H\n", "E\n", "H\r", "S\nJ02\n45", "H\x00", "H\u00e9", 123, None, [huge_int]):
        with pytest.raises(ValueError, match="not a single ASCII command line"):
            link.request(bad_line)  # type: ignore[arg-type]
    assert link._last == last_before, "SimLink.request must not advance poll() on invalid command lines"
    assert not link.sim.enabled

    # (3) NEON-R13-3: parse_joint returns -1 on >4300-digit integer strings instead of leaking ValueError.
    long_digits = "9" * 5000
    assert sim.parse_joint(long_digits) == -1
    assert sim.parse_joint("J" + long_digits) == -1
    hc = HandClient(link)
    with pytest.raises(ValueError, match="unknown joint"):
        hc.set_joint("J" + long_digits, 10.0)

    # (4) CARBON-R13-3: run_gui stops the hand and destroys root if App() fails during startup.
    events: list[str] = []

    class FakeRoot:
        def title(self, _t: str) -> None:
            pass

        def protocol(self, *_a) -> None:
            pass

        def mainloop(self) -> None:
            events.append("mainloop")

        def destroy(self) -> None:
            events.append("destroy")

    class FakeHc:
        def stop(self) -> None:
            events.append("stop")

    fake_tk = types.ModuleType("tkinter")
    fake_tk.Tk = FakeRoot  # type: ignore[attr-defined]
    fake_tk.simpledialog = types.ModuleType("tkinter.simpledialog")  # type: ignore[attr-defined]
    fake_tk.ttk = types.ModuleType("tkinter.ttk")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tkinter", fake_tk)

    def boom(*_a, **_kw):
        raise ValueError("corrupt user_poses.json")

    monkeypatch.setattr(app_main, "App", boom)
    with pytest.raises(ValueError, match="corrupt user_poses.json"):
        app_main.run_gui(FakeHc(), None, "hand1")  # type: ignore[arg-type]
    assert events == ["stop", "destroy"], events

    # (5) CARBON-R13-4: teleop.to_hand_frame clamps out-of-range start via K.clamp() and rejects non-finite start.
    lm = teleop.landmarks_from_pose(K.clamp({"index_mcp_flex": 85.0}))
    _, abd_clamped = teleop.to_hand_frame(lm, {"index_mcp_abd": 999.0})
    idx_abd = [j for j in K.P.JOINTS if j.name == "index_mcp_abd"][0]
    assert idx_abd.lo <= abd_clamped["index_mcp_abd"] <= idx_abd.hi, abd_clamped
    with pytest.raises(ValueError, match="must be a finite number"):
        teleop.to_hand_frame(lm, {"index_mcp_abd": float("nan")})

    for bad_seed in (True, False, -1, 1.5, "0"):
        with pytest.raises(ValueError, match="seed must be an integer >= 0"):
            app_main.run_test_mode(seed=bad_seed, frames=1)  # type: ignore[arg-type]
    with pytest.raises(SystemExit) as se:
        app_main.main(["--test-mode", "--frames", "1", "--seed", "-1"])
    assert se.value.code != 0


def test_opus_r13_3_pose_loaders_catch_recursion_error_with_path(tmp_path):
    """OPUS-R13-3: Deeply nested JSON files raise path-tagged ValueError instead of bare RecursionError."""
    import pytest

    from app import poses

    nested = tmp_path / "nested.json"
    nested.write_text("[" * 100_000 + "]" * 100_000)
    with pytest.raises(ValueError, match=r"nested\.json"):
        poses.load_presets(nested)
    with pytest.raises(ValueError, match=r"nested\.json"):
        poses.PoseStore(nested)


def test_carbon_r14_1_2_3_4_guards_unknown_keys_teleop_filter_blank_poses_and_gen_config(tmp_path, monkeypatch):
    """CARBON-R14-1..4:
    (1) K.resolve handles mixed-type & >4300-digit unknown keys without TypeError/int_max_str_digits,
        and set_joint/set_trim/run_test_mode bound repr via K._preview.
    (2) TeleopFilter.__init__ rejects bool/float/inf confirm_frames and bool/non-finite scalars.
    (3) load_presets and PoseStore reject blank/whitespace pose names with path-tagged ValueError.
    (4) gen_config._validate raises descriptive ValueError on unknown cross_from or cross==0 with cross_from."""
    from dataclasses import replace

    import pytest

    from app import main as app_main
    from app import poses, teleop
    from app.client import HandClient, ManualClock, SimLink
    from cad import kinematics as K
    from cad import parameters as P
    from firmware import gen_config

    # (1) CARBON-R14-1
    huge = 10**5000
    with pytest.raises(ValueError, match="unknown joints") as ei:
        K.resolve({1: 0.0, "bogus": 0.0, huge: 0.0})  # type: ignore[dict-item]
    assert len(str(ei.value)) < 160
    hc = HandClient(SimLink(clock=ManualClock()))
    with pytest.raises(ValueError, match="unknown joint") as ej:
        hc.set_joint(huge, 0.0)  # type: ignore[arg-type]
    assert len(str(ej.value)) < 120
    with pytest.raises(ValueError, match="unknown joint") as et:
        hc.set_trim(huge, 0.0)  # type: ignore[arg-type]
    assert len(str(et.value)) < 120
    with pytest.raises(ValueError, match="frames must be an integer >= 1") as ef:
        app_main.run_test_mode(frames=-huge)
    assert len(str(ef.value)) < 120
    with pytest.raises(ValueError, match="seed must be an integer >= 0") as es:
        app_main.run_test_mode(seed=-huge, frames=1)
    assert len(str(es.value)) < 120

    # (2) CARBON-R14-2
    for bad_cf in (True, False, 1.9, float("inf"), 0, -2, "2"):
        with pytest.raises(ValueError, match="confirm_frames must be an integer >= 1"):
            teleop.TeleopFilter(confirm_frames=bad_cf)  # type: ignore[arg-type]
    for bad_alpha in (True, False, 0.0, -0.5, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="alpha"):
            teleop.TeleopFilter(alpha=bad_alpha)  # type: ignore[arg-type]
    for bad_out in (True, False, 0.0, -10.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="outlier_deg"):
            teleop.TeleopFilter(outlier_deg=bad_out)  # type: ignore[arg-type]

    # (3) CARBON-R14-3
    for bad_name in ("", "   ", " fist "):
        pfile = tmp_path / f"blank_{len(bad_name)}_{bad_name.strip() or 'ws'}.json"
        pfile.write_text('{"' + bad_name + '": {}}')
        with pytest.raises(ValueError, match="name is empty"):
            poses.load_presets(pfile)
        with pytest.raises(ValueError, match="name is empty"):
            poses.PoseStore(pfile)

    # (4) CARBON-R14-4
    bad_unknown = list(P.JOINTS)
    bad_unknown[0] = replace(bad_unknown[0], cross_from="nonexistent_joint", cross=0.1)
    monkeypatch.setattr(P, "JOINTS", tuple(bad_unknown))
    with pytest.raises(ValueError, match="unknown joint"):
        gen_config._validate()

    bad_zero = list(P.JOINTS)
    bad_zero[0] = replace(bad_zero[0], cross_from=bad_zero[1].name, cross=0.0)
    monkeypatch.setattr(P, "JOINTS", tuple(bad_zero))
    with pytest.raises(ValueError, match="requires a non-zero cross ratio"):
        gen_config._validate()


def test_r16_startup_resync_teleop_overflow_gen_config_isfinite_and_docs(monkeypatch) -> None:
    """NEON-R15-1..3 & OPUS-1..3:
    1. SerialLink.__init__ arms _dirty_tx=True so the first request writes \\x00\\nV 1\\n and drains
       any stale TinyUSB CDC TX FIFO reply (e.g. stale OK E) before issuing the actual command.
    2. teleop._unit(), similarity(), to_hand_frame(), and retarget() raise ValueError (never
       LinAlgError or silent [0,0,0]) on overflowing finite landmarks.
    3. firmware/gen_config._validate() and _f() reject NaN/inf cross ratios and joint bounds.
    4. docs/assembly.md:69 has the correct 52 Hz -> 3.85% short sign and docs/calibration.md:113
       documents J18 full-180 deg trim saturation.
    """
    from dataclasses import replace

    import numpy as np
    import serial

    from app import client, teleop
    from cad import parameters as P
    from firmware import gen_config

    # 1. NEON-R15-1 / OPUS-1: Startup V <seq> resync drains stale post-open TinyUSB FIFO reply.
    class StaleFifoPort:
        def __init__(self, *args, **kwargs) -> None:
            self.writes: list[bytes] = []
            self.resets = 0
            self.timeout = kwargs.get("timeout", 0.05)
            self._queue: list[bytes] = []
            self._stale_injected = False

        def reset_input_buffer(self) -> None:
            self.resets += 1

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            if not self._stale_injected:
                # Stale OK E from previous session arrives AFTER init reset_input_buffer().
                self._stale_injected = True
                self._queue.append(b"OK E\r\n")
            for raw_line in data.split(b"\n")[:-1]:
                if raw_line == b"\x00":
                    self._queue.append(b"ERR bad byte in line\r\n")
                elif raw_line.startswith(b"V "):
                    seq = raw_line.decode().strip().split()[1]
                    self._queue.append(f"V hand1 0.1.0 {seq}\r\n".encode())
                elif raw_line == b"E":
                    self._queue.append(b"ERR send P first: after a stop E needs a new pose\r\n")
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            return self._queue.pop(0) if self._queue else b""

        def close(self) -> None:
            pass

    monkeypatch.setattr(serial, "Serial", StaleFifoPort)
    monkeypatch.setattr(client.time, "sleep", lambda _s: None)
    lk = client.SerialLink("/dev/cu.usbmodem_fake")
    assert lk._dirty_tx is True
    assert lk.ser.resets == 1
    hc = client.HandClient(lk)
    with pytest.raises(client.HandError, match="ERR send P first"):
        hc.enable()
    assert lk._sync_seq > 1
    assert lk.ser.writes[:2] == [f"\x00\nV {lk._sync_seq}\n".encode("ascii"), b"E\n"], lk.ser.writes

    # 2. NEON-R15-2: Overflowing finite landmarks raise ValueError (never LinAlgError or bogus angle).
    lm = teleop.landmarks_from_pose({"index_mcp_flex": 45.0, "index_pip_flex": 80.0}, scale=0.004)
    for bad_lm in (lm * 1e307, lm + 1e308):
        with pytest.raises(ValueError):
            teleop.retarget(bad_lm)
    with pytest.raises(ValueError):
        teleop._unit(np.array([1e200, 1e200, 1e200]))
    lm_tip = lm.copy()
    lm_tip[8] = np.array([1e200, 1e200, 1e200])
    with pytest.raises(ValueError):
        teleop.retarget(lm_tip)

    # 3. NEON-R15-3: gen_config rejects NaN/inf cross ratios and bounds before emitting config.h.
    with pytest.raises(ValueError, match="non-finite"):
        gen_config._f(float("nan"))
    with pytest.raises(ValueError, match="non-finite"):
        gen_config._f(float("inf"))
    for mut in (
        lambda js: (js[2], replace(js[2], cross=float("nan"))),
        lambda js: (js[2], replace(js[2], cross=float("inf"))),
        lambda js: (js[0], replace(js[0], lo=float("inf"), hi=float("inf"), home=float("inf"))),
    ):
        bad_joints = list(P.JOINTS)
        orig_j, repl_j = mut(bad_joints)
        bad_joints[bad_joints.index(orig_j)] = repl_j
        with monkeypatch.context() as mp:
            mp.setattr(P, "JOINTS", tuple(bad_joints))
            with pytest.raises(ValueError, match="finite"):
                gen_config.render()

    # 4. OPUS-2 & OPUS-3: Assembly PCA9685 52 Hz direction and calibration J18 trim note.
    asm = (ROOT / "docs" / "assembly.md").read_text()
    assert "52 Hz means the clock runs 4% fast" in asm and "short" in asm.split("52 Hz", 1)[1][:120]
    assert "52 Hz means every pulse is 4% long" not in asm
    cal = (ROOT / "docs" / "calibration.md").read_text()
    assert "J18 (`forearm_roll`) uses the full 180°" in cal and "500–2500 µs" in cal


def test_r16_carbon_r15_1_to_4_gen_config_teleop_close_cli_and_poses(tmp_path: Path, monkeypatch) -> None:
    """CARBON-R15-1..4:
    1. gen_config rejects bool/float board/channel/turn and unknown servo with ValueError (not KeyError).
    2. teleop.to_hand_frame coerces list inputs and rejects wrong shapes with ValueError (not TypeError/IndexError).
    3. SerialLink.close() and app.main teardown catch termios.error / LinkError; CLI --seed/--camera bound reprs & reject -1.
    4. poses.py rejects non-str & control-char pose names, rejects directory paths with ValueError, and clamps round(v, 2).
    """
    import subprocess
    import sys
    import termios
    from dataclasses import replace

    import numpy as np

    from app import main as app_main
    from app import poses, sim, teleop
    from cad import parameters as P
    from firmware import gen_config

    # 1. CARBON-R15-1
    for bad_j in (
        replace(P.JOINTS[-1], board=True),  # type: ignore[arg-type]
        replace(P.JOINTS[-1], channel=1.5),  # type: ignore[arg-type]
        replace(P.JOINTS[0], servo="MG995"),
        replace(P.JOINTS[0], code="J01;bad"),
    ):
        joints = list(P.JOINTS)
        joints[0] = bad_j if bad_j.code != P.JOINTS[-1].code else joints[0]
        if bad_j.code == P.JOINTS[-1].code:
            joints[-1] = bad_j
        with monkeypatch.context() as mp:
            mp.setattr(P, "JOINTS", tuple(joints))
            with pytest.raises(ValueError):
                gen_config.render()

    # 2. CARBON-R15-2
    lm = teleop.landmarks_from_pose({})
    pts, _ = teleop.to_hand_frame(lm.tolist())
    assert pts.shape == (21, 3)
    with pytest.raises(ValueError):
        teleop.to_hand_frame(np.zeros((5, 3)))
    with pytest.raises(ValueError):
        teleop.to_hand_frame("not-landmarks")

    # 3. CARBON-R15-3
    class BadCloseLink:
        def request(self, line: str, timeout_s: float | None = None) -> str:
            return sim.SimulatedHand().handle("L", 0)[1] if line == "L" else "OK X"

        def close(self) -> None:
            raise termios.error(6, "Device not configured")

    with monkeypatch.context() as mp:
        mp.setattr(app_main, "SimLink", lambda: BadCloseLink())
        mp.setattr(app_main, "run_gui", lambda *_a, **_kw: 0)
        assert app_main.main(["--sim"]) == 0

    r_huge = subprocess.run(
        [sys.executable, str(ROOT / "app" / "main.py"), "--test-mode", "--seed", "9" * 5000],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert r_huge.returncode != 0 and len(r_huge.stderr) < 500, r_huge.stderr
    r_neg_cam = subprocess.run(
        [sys.executable, str(ROOT / "app" / "main.py"), "--camera", "-1"],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert r_neg_cam.returncode != 0

    # 4. CARBON-R15-4
    ps = poses.PoseStore(tmp_path / "user.json")
    with pytest.raises(ValueError, match="string"):
        ps.save(123, {})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="control"):
        ps.save("pose\n2", {})
    with pytest.raises(ValueError, match="directory"):
        poses.load_presets(tmp_path)
    # Rounding near non-centi-degree joint bound stays reloadable.
    j0_tight = replace(P.JOINTS[0], hi=15.126)
    with monkeypatch.context() as mp:
        mp.setattr(P, "JOINTS", (j0_tight, *P.JOINTS[1:]))
        ps.save("edge", {j0_tight.name: 15.126})
        reloaded = poses.PoseStore(tmp_path / "user.json")
        assert reloaded.get("edge")[j0_tight.name] <= 15.126


def test_r17_neon_r16_1_and_carbon_r16_3_gen_config_strict_validation(monkeypatch) -> None:
    """NEON-R16-1 & CARBON-R16-3: gen_config strictly validates SERVO_PULSE_TURN, j.sign,
    ASCII joint identifiers (no backslash/comma/non-ASCII/numeric shadowing), SERVO_RANGE_DEG > 0,
    PCA9685_ADDRESSES uniqueness/bounds, and all scalar firmware config constants."""
    from dataclasses import replace

    from cad import parameters as P
    from firmware import gen_config

    # 1. SERVO_PULSE_TURN and j.sign must be strict ints in (+1, -1)
    for bad_turn in (1.0, -1.0, True, False, 2, 0, "1"):
        with monkeypatch.context() as mp:
            mp.setitem(P.SERVO_PULSE_TURN, "MG90S", bad_turn)
            with pytest.raises(ValueError):
                gen_config._validate()
            with pytest.raises(ValueError):
                gen_config.render()

    class FloatSignJoint:
        def __init__(self, base):
            self._base = base

        def __getattr__(self, item):
            return getattr(self._base, item)

        @property
        def sign(self):
            return 1.0

    with monkeypatch.context() as mp:
        mp.setattr(P, "JOINTS", (FloatSignJoint(P.JOINTS[0]), *P.JOINTS[1:]))
        with pytest.raises(ValueError):
            gen_config._validate()

    # 2. Strict ASCII identifier allowlist (rejects \, comma, non-ASCII, numeric/J<n> shadowing)
    for bad_code in ("J01\\", "J01,x", "J01é", "J01;bad", "18", "", "J01 2"):
        with monkeypatch.context() as mp:
            mp.setattr(P, "JOINTS", (replace(P.JOINTS[0], code=bad_code), *P.JOINTS[1:]))
            with pytest.raises(ValueError):
                gen_config.render()
    for bad_name in ("index,é", "index\\mcp", "18", "+1", "-1", "J01", "j18", "index mcp", ""):
        with monkeypatch.context() as mp:
            mp.setattr(P, "JOINTS", (replace(P.JOINTS[0], name=bad_name), *P.JOINTS[1:]))
            with pytest.raises(ValueError):
                gen_config.render()

    # 3. SERVO_RANGE_DEG > 0 always checked (even with empty JOINTS), and empty JOINTS rejected
    for bad_range in (0.0, -10.0, True, "180", float("nan"), float("inf")):
        with monkeypatch.context() as mp:
            mp.setattr(P, "JOINTS", ())
            mp.setattr(P, "SERVO_RANGE_DEG", bad_range)
            with pytest.raises(ValueError):
                gen_config.render()
    with monkeypatch.context() as mp:
        mp.setattr(P, "JOINTS", ())
        with pytest.raises(ValueError):
            gen_config.render()

    # Non-numeric string on joint float raises ValueError (not TypeError)
    with monkeypatch.context() as mp:
        mp.setattr(P, "JOINTS", (replace(P.JOINTS[0], lo="bad"), *P.JOINTS[1:]))  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            gen_config.render()

    # 4. PCA9685_ADDRESSES: 2 unique strict 7-bit non-reserved I2C addresses (0x08..0x77)
    for bad_addrs in ((0x40, 0x40), (0x40,), (0x40, 0x41, 0x42), (0x00, 0x41), (0x40, 0x78), (True, 0x41), (0x40, 65.0)):
        with monkeypatch.context() as mp:
            mp.setattr(P, "PCA9685_ADDRESSES", bad_addrs)
            with pytest.raises(ValueError):
                gen_config.render()

    # 5. Scalar pulse, timing, safety, pin, and identity constants
    bad_scalars = [
        ("SERVO_PULSE_MIN_US", 3000),
        ("SERVO_PULSE_MIN_US", 2500),
        ("SERVO_PULSE_MIN_US", 0),
        ("SERVO_PULSE_MIN_US", True),
        ("SERVO_PULSE_MAX_US", 25000),
        ("PWM_FREQUENCY_HZ", 0),
        ("PWM_FREQUENCY_HZ", True),
        ("CONTROL_PERIOD_MS", 0),
        ("COMMAND_TIMEOUT_MS", -1),
        ("WATCHDOG_MS", 0),
        ("RAIL_LOW_PERIODS", 0),
        ("RAIL_LOW_PERIODS", 256),
        ("LINE_MAX_LEN", 0),
        ("REPLY_MAX_LEN", 0),
        ("I2C_HZ", 0),
        ("SERIAL_BAUD", 0),
        ("I2C_SDA_PIN", -1),
        ("I2C_SDA_PIN", P.I2C_SCL_PIN),
        ("SLEW_DEG_PER_S", 0.0),
        ("TRIM_SLEW_DEG_PER_S", -5.0),
        ("RAIL_DIVIDER", 0.0),
        ("RAIL_MIN_V", -1.0),
        ("CAL_TRIM_LIMIT_DEG", -0.5),
        ("PIP_DIP_RATIO", 0.0),
        ("THUMB_IP_RATIO", float("nan")),
        ("FIRMWARE_NAME", 'hand1"bad'),
        ("FIRMWARE_NAME", "hand 1"),
        ("FIRMWARE_VERSION", "0.1"),
        ("FIRMWARE_VERSION", "0.1.0-bad"),
    ]
    for attr, bad_val in bad_scalars:
        with monkeypatch.context() as mp:
            mp.setattr(P, attr, bad_val)
            with pytest.raises(ValueError, match="."):
                gen_config.render()


def test_r17_neon_r16_2_and_carbon_r16_4_teleop_and_poses_hardening(tmp_path: Path, monkeypatch) -> None:
    """NEON-R16-2 & CARBON-R16-4:
    1. teleop.similarity coerces list inputs and validates (N, 3) finite shapes (N >= 3) without warnings.
    2. _finger_angles / _fit_thumb bone subtractions never raise FloatingPointError under np.errstate(over='raise').
    3. retarget() rejects falsy non-mapping base (e.g. base=[]), hand_from_result() handles empty lists,
       and camera_landmarks() eagerly rejects bool/negative camera indices.
    4. PoseStore._write() never overwrites .tmp targets in place and cleans up temp files on failure;
       _validate_pose_name() rejects non-printable Unicode separators (NEL, LS, PS, ZWSP)."""
    import os
    import warnings
    from types import SimpleNamespace as NS

    import numpy as np

    from app import poses, teleop

    # 1. NEON-R16-2: similarity coercion & shape validation without RuntimeWarning
    tri = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s, R, t = teleop.similarity(tri, tri)
        assert s == pytest.approx(1.0)
        assert np.allclose(R, np.eye(3))
        assert np.allclose(t, np.zeros(3))
        for bad_src, bad_dst in (
            (np.zeros((0, 3)), np.zeros((0, 3))),
            (np.ones((1, 3)), np.ones((1, 3))),
            (np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])),
            (np.ones((5, 2)), np.ones((5, 2))),
            (np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])),
            (np.ones((3, 3)), np.ones((4, 3))),
            ("not-points", tri),
            ([[10**400, 0, 0], [1, 0, 0], [0, 1, 0]], tri),
        ):
            with pytest.raises(ValueError):
                teleop.similarity(bad_src, bad_dst)

    # 2. CARBON-R16-4: overflow in bone subtractions raises ValueError even with over='raise'
    lm_thumb = teleop.landmarks_from_pose({}, scale=0.5)
    lm_thumb[1], lm_thumb[2] = [5e307, 0.0, 0.0], [-5e307, 0.0, 0.0]
    lm_finger = teleop.landmarks_from_pose({}, scale=0.5)
    lm_finger[6], lm_finger[7] = [5e307, 0.0, 0.0], [-5e307, 0.0, 0.0]
    with warnings.catch_warnings(), np.errstate(over="raise", invalid="raise"):
        warnings.simplefilter("error")
        with pytest.raises(ValueError):
            teleop.retarget(lm_thumb)
        with pytest.raises(ValueError):
            teleop.retarget(lm_finger)

    # 3. CARBON-R16-4: falsy non-mapping base, empty MediaPipe lists, invalid camera index
    lm_ok = teleop.landmarks_from_pose({}, scale=0.004)
    for bad_base in ([], "", 0, False, ()):
        with pytest.raises(ValueError, match="mapping"):
            teleop.retarget(lm_ok, base=bad_base)  # type: ignore[arg-type]

    assert (
        teleop.hand_from_result(
            NS(multi_hand_world_landmarks=[NS(landmark=[])], multi_handedness=[NS(classification=[NS(label="Right")])])
        )
        is None
    )
    partial_hand = NS(landmark=[NS(x=float(i), y=0.0, z=0.0) for i in range(5)])
    assert teleop.hand_from_result(NS(multi_hand_world_landmarks=[partial_hand], multi_handedness=[])) is None
    full_hand = NS(landmark=[NS(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in lm_ok])
    pts_empty_cls = teleop.hand_from_result(
        NS(multi_hand_world_landmarks=[full_hand], multi_handedness=[NS(classification=[])])
    )
    assert pts_empty_cls is not None and pts_empty_cls.shape == (21, 3)

    for bad_cam in (True, False, -1, 1.5, "0"):
        with pytest.raises(ValueError, match="camera"):
            teleop.camera_landmarks(bad_cam)  # type: ignore[arg-type]

    # 4. CARBON-R16-4: PoseStore._write atomic on .tmp path & non-printable Unicode pose names
    tmp_store_path = tmp_path / "poses.tmp"
    ps = poses.PoseStore(tmp_store_path)
    ps.save("initial", {"index_mcp_flex": 10.0})
    original_bytes = tmp_store_path.read_text()

    seen_replace: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def fail_replace(src, dst):
        seen_replace.append((Path(src), Path(dst)))
        raise OSError("simulated replace failure")

    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", fail_replace)
        with pytest.raises(OSError, match="simulated replace failure"):
            ps.save("second", {"index_mcp_flex": 25.0})
    assert len(seen_replace) == 1
    assert seen_replace[0][0] != seen_replace[0][1]
    assert seen_replace[0][1] == tmp_store_path
    assert tmp_store_path.read_text() == original_bytes
    assert sorted(p.name for p in tmp_path.iterdir()) == ["poses.tmp"]
    assert real_replace is os.replace

    ps_u = poses.PoseStore(tmp_path / "unicode.json")
    for bad_name in ("a\x85b", "a\u2028b", "a\u2029b", "a\u200bb"):
        with pytest.raises(ValueError, match="control"):
            ps_u.save(bad_name, {})
        bad_file = tmp_path / f"bad_{ord(bad_name[1]):x}.json"
        bad_file.write_text('{"' + bad_name + '": {}}')
        with pytest.raises(ValueError, match="control"):
            poses.load_presets(bad_file)
        with pytest.raises(ValueError, match="control"):
            poses.PoseStore(bad_file)
    ps_u.save("open hand", {})
    assert ps_u.names() == ["open hand"]


def test_r17_carbon_r16_1_empty_port_fails_without_sim_fallback(monkeypatch) -> None:
    """CARBON-R16-1: app/main.py --port '' or whitespace/control-char port exits with code 2
    instead of falling back to SimLink."""
    import subprocess
    import sys

    from app import main as app_main

    launched: list[str] = []
    monkeypatch.setattr(app_main, "SimLink", lambda: (_ for _ in ()).throw(AssertionError("SimLink must not run")))
    monkeypatch.setattr(app_main, "SerialLink", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("SerialLink must not run")))
    monkeypatch.setattr(app_main, "run_gui", lambda *_a, **_kw: (launched.append("gui"), 0)[1])

    for bad_port in ("", "   ", "\t", "/dev/tty\n0", "/dev/tty\x00"):
        with pytest.raises(SystemExit) as ei:
            app_main.main(["--port", bad_port])
        assert ei.value.code == 2
    assert launched == []

    r = subprocess.run(
        [sys.executable, str(ROOT / "app" / "main.py"), "--port", ""],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert r.returncode == 2
    assert "port" in r.stderr.lower()


def test_r17_carbon_r16_2_serial_errors_and_termios_cleanup(monkeypatch, capsys) -> None:
    """CARBON-R16-2: SerialLink catches non-OSError serial.SerialException consistently across
    request/_flush_dirty_tx/_readline_nonempty/close, and hold_until_enter + App.close catch
    termios.error in hc.stop() cleanup paths."""
    import builtins
    import sys
    import termios
    import types

    from app import client
    from app import main as app_main

    # 1. Non-OSError serial.SerialException is wrapped into LinkError everywhere in SerialLink
    fake_serial = types.ModuleType("serial")

    class CustomSerialException(Exception):
        pass

    class FakeSer:
        def __init__(self, *a, **kw):
            self._timeout = 0.05
            self.mode = "write_fail"

        @property
        def timeout(self):
            return self._timeout

        @timeout.setter
        def timeout(self, value):
            if self.mode == "timeout_restore_fail" and value == 0.05:
                raise CustomSerialException("timeout restore boom")
            self._timeout = value

        def reset_input_buffer(self):
            pass

        def reset_output_buffer(self):
            raise CustomSerialException("reset_out boom")

        def write(self, data):
            if self.mode == "write_fail":
                raise CustomSerialException("write boom")
            return len(data)

        def read_until(self, expected=b"\n", size=None):
            if self.mode == "timeout_restore_fail":
                return b"V hand1 0.1.0 1\r\n"
            raise CustomSerialException("read boom")

        def close(self):
            raise CustomSerialException("close boom")

    fake_serial.SerialException = CustomSerialException  # type: ignore[attr-defined]
    fake_serial.Serial = FakeSer  # type: ignore[attr-defined]
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "serial", fake_serial)
        mp.setattr(client.time, "sleep", lambda _s: None)
        lk = client.SerialLink("/dev/fake")
        with pytest.raises(client.LinkError, match="write boom"):
            lk.request("V")
        lk.ser.mode = "read_fail"
        with pytest.raises(client.LinkError, match="read boom"):
            lk.request("V")
        lk.ser.mode = "timeout_restore_fail"
        # _readline_nonempty timeout restore swallows CustomSerialException cleanly
        assert lk._readline_nonempty(timeout_s=0.01) == b"V hand1 0.1.0 1\r\n"
        with pytest.raises(client.LinkError, match="close boom"):
            lk.close()

    # 2. hold_until_enter catches termios.error on hc.stop() across Ctrl-C, enable failure,
    #    beat() heartbeat failure, and post-Enter query() failure
    class TermiosStopLink:
        def __init__(self, fail_on: str):
            self.fail_on = fail_on

        def request(self, line: str, timeout_s: float | None = None) -> str:
            if line == "X":
                raise termios.error(6, "Device not configured")
            if line == "E":
                if self.fail_on == "enable":
                    raise client.LinkError("enable lost")
                return "OK E"
            if line == "H":
                if self.fail_on == "beat":
                    raise client.LinkError("hb lost")
                return "OK H"
            if line == "Q":
                if self.fail_on == "query":
                    raise client.LinkError("query lost")
                return "Q 1 none 0 " + " ".join(["0.00"] * 18) + " | " + " ".join(["0.00"] * 18)
            return "OK"

    # 2a. Ctrl-C preserves KeyboardInterrupt instead of masking it with termios.error
    with monkeypatch.context() as mp:
        mp.setattr(builtins, "input", lambda _p: (_ for _ in ()).throw(KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):
            client.hold_until_enter(client.HandClient(TermiosStopLink("ctrl_c")), "hold")

    # 2b. enable() failure preserves LinkError
    with pytest.raises(client.LinkError, match="enable lost"):
        client.hold_until_enter(client.HandClient(TermiosStopLink("enable")), "hold")

    # 2c. beat() failure prints stop-not-confirmed warning and surfaces heartbeat LinkError
    with monkeypatch.context() as mp:
        def wait_for_beat(_p):
            import time as _t

            _t.sleep(0.18)
            return ""

        mp.setattr(builtins, "input", wait_for_beat)
        with pytest.raises(client.LinkError, match="hb lost"):
            client.hold_until_enter(client.HandClient(TermiosStopLink("beat")), "hold")
        out = capsys.readouterr().out
        assert "stop not confirmed" in out

    # 2d. post-Enter query() failure preserves LinkError
    with monkeypatch.context() as mp:
        mp.setattr(builtins, "input", lambda _p: "")
        with pytest.raises(client.LinkError, match="query lost"):
            client.hold_until_enter(client.HandClient(TermiosStopLink("query")), "hold")

    # 3. App.close() catches termios.error on self.hc.stop() and still closes link & destroys root
    closed: list[str] = []
    fake_root = types.SimpleNamespace(destroy=lambda: closed.append("root"))
    fake_hc = types.SimpleNamespace(stop=lambda: (_ for _ in ()).throw(termios.error(6, "Device not configured")))
    fake_link = types.SimpleNamespace(close=lambda: closed.append("link"))
    with monkeypatch.context() as mp:
        mp.setattr(app_main, "_import_tk", lambda: (None, None))
        mp.setattr(app_main.App, "_init_ui", lambda self, r, *_a: setattr(self, "root", r))
        app = app_main.App(fake_root, fake_hc, fake_link)
    app.close()
    assert closed == ["link", "root"]


def test_r18_opus_r17_1_2_neon_r17_2_gen_config_bounds_and_positional_codes(monkeypatch) -> None:
    """OPUS-R17-1, OPUS-R17-2 & NEON-R17-2: gen_config enforces 1-based positional j.code (J01..Jnn),
    uint8_t RAIL_LOW_PERIODS (1..255), ReplyTx static_assert REPLY_MAX_LEN (<= 2044), RP2040 ADC
    RAIL_SENSE_PIN (26..29), uint32_t timing/bus bounds, and binary32 float range (<= 3.4e38,
    positive non-underflowing divisors >= 1e-30)."""
    from dataclasses import replace

    from cad import parameters as P
    from firmware import gen_config

    # Shipped table renders cleanly.
    assert "static const JointConfig JOINTS[NUM_JOINTS]" in gen_config.render()

    # 1. OPUS-R17-1 / NEON-R17-2: positional j.code == J{i+1:02d}
    swapped = list(P.JOINTS)
    swapped[1], swapped[2] = swapped[2], swapped[1]
    with monkeypatch.context() as mp:
        mp.setattr(P, "JOINTS", tuple(swapped))
        with pytest.raises(ValueError, match="J02"):
            gen_config.render()

    with monkeypatch.context() as mp:
        mp.setattr(P, "JOINTS", (replace(P.JOINTS[0], code="IDX"), *P.JOINTS[1:]))
        with pytest.raises(ValueError, match="J01"):
            gen_config.render()

    with monkeypatch.context() as mp:
        mp.setattr(P, "JOINTS", (P.JOINTS[0], replace(P.JOINTS[1], code=P.JOINTS[0].name), *P.JOINTS[2:]))
        with pytest.raises(ValueError, match="J02"):
            gen_config.render()

    # 2. OPUS-R17-2 / NEON-R17-2: RAIL_LOW_PERIODS fits uint8_t low_rail_ (1..255)
    with monkeypatch.context() as mp:
        mp.setattr(P, "RAIL_LOW_PERIODS", 255)
        gen_config._validate()
    for bad_rlp in (256, 300, 1000):
        with monkeypatch.context() as mp:
            mp.setattr(P, "RAIL_LOW_PERIODS", bad_rlp)
            with pytest.raises(ValueError, match="RAIL_LOW_PERIODS"):
                gen_config.render()

    # 3. NEON-R17-2: REPLY_MAX_LEN <= 2044 (ReplyTx::CAPACITY = 4096 static_assert)
    with monkeypatch.context() as mp:
        mp.setattr(P, "REPLY_MAX_LEN", 2044)
        gen_config._validate()
    for bad_rml in (2045, 4096):
        with monkeypatch.context() as mp:
            mp.setattr(P, "REPLY_MAX_LEN", bad_rml)
            with pytest.raises(ValueError, match="REPLY_MAX_LEN"):
                gen_config.render()

    # 4. NEON-R17-2: RAIL_SENSE_PIN must be an RP2040 ADC GPIO (26..29)
    for ok_adc_pin in (26, 27, 28, 29):
        with monkeypatch.context() as mp:
            mp.setattr(P, "RAIL_SENSE_PIN", ok_adc_pin)
            gen_config._validate()
    for bad_adc_pin in (0, 7, 25, 30):
        with monkeypatch.context() as mp:
            mp.setattr(P, "RAIL_SENSE_PIN", bad_adc_pin)
            with pytest.raises(ValueError, match="RAIL_SENSE_PIN"):
                gen_config.render()

    # 5. NEON-R17-2: uint32_t upper bounds on timing/bus constants
    for attr in ("COMMAND_TIMEOUT_MS", "WATCHDOG_MS", "CONTROL_PERIOD_MS", "I2C_HZ", "SERIAL_BAUD"):
        with monkeypatch.context() as mp:
            mp.setattr(P, attr, 0x1_0000_0000)
            with pytest.raises(ValueError, match=attr):
                gen_config.render()

    # 6. NEON-R17-2: binary32 float range (<= 3.4e38) and normal positive floor (>= 1e-30)
    assert gen_config._f(0.0) == "0.0f"
    assert gen_config._f(3.4e38).endswith("f")
    assert gen_config._f(1e-30).endswith("f")
    for bad_f in (1e40, -1e40, 3.5e38, -3.5e38, 1e-50, -1e-50, 1e-31, -1e-31):
        with pytest.raises(ValueError):
            gen_config._f(bad_f)

    for attr, bad_val in (
        ("SLEW_DEG_PER_S", 1e40),
        ("SLEW_DEG_PER_S", 1e-50),
        ("TRIM_SLEW_DEG_PER_S", 1e40),
        ("TRIM_SLEW_DEG_PER_S", 1e-31),
        ("CAL_TRIM_LIMIT_DEG", 1e40),
        ("CAL_TRIM_LIMIT_DEG", 1e-50),
        ("SERVO_RANGE_DEG", 1e40),
        ("SERVO_RANGE_DEG", 1e-50),
        ("SERVO_RANGE_DEG", 1e-31),
        ("RAIL_DIVIDER", 1e40),
        ("RAIL_DIVIDER", 1e-50),
        ("RAIL_MIN_V", 1e40),
        ("RAIL_MIN_V", 1e-50),
        ("PIP_DIP_RATIO", 1e40),
        ("PIP_DIP_RATIO", 1e-50),
        ("THUMB_IP_RATIO", 1e40),
        ("THUMB_IP_RATIO", 1e-50),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(P, attr, bad_val)
            with pytest.raises(ValueError):
                gen_config.render()

    for bad_joint in (
        replace(P.JOINTS[0], ratio=1e-50),
        replace(P.JOINTS[0], ratio=1e-31),
        replace(P.JOINTS[0], ratio=1e40),
        replace(P.JOINTS[0], lo=-1e40),
        replace(P.JOINTS[0], hi=1e40),
        replace(P.JOINTS[2], cross=1e-50),
    ):
        joints = list(P.JOINTS)
        idx = 2 if bad_joint.code == "J03" else 0
        joints[idx] = bad_joint
        with monkeypatch.context() as mp:
            mp.setattr(P, "JOINTS", tuple(joints))
            with pytest.raises(ValueError):
                gen_config.render()

    for bad_spd in (1e-50, 1e40):
        with monkeypatch.context() as mp:
            mp.setitem(P.SERVO_SPEED_DEG_PER_S, "MG90S", bad_spd)
            with pytest.raises(ValueError):
                gen_config.render()


def test_r18_neon_r17_1_serial_link_fresh_sync_token_rejects_stale_v1(monkeypatch) -> None:
    """NEON-R17-1: SerialLink must initialize _sync_seq to a fresh non-repeating starting token
    instead of 0 ('V 1') so a stale 'V hand1 0.1.0 1' or prior-session V reply surviving in
    TinyUSB's TX FIFO can never false-match Session 2's startup resync."""
    import serial

    from app import client

    stale_fifo: list[bytes] = []

    class ReconnectFifoPort:
        def __init__(self, *args, **kwargs) -> None:
            self.writes: list[bytes] = []
            self.timeout = kwargs.get("timeout", 0.05)
            self._queue: list[bytes] = []
            self._injected = False

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.writes.append(data)
            if not self._injected:
                self._injected = True
                # Simulate stale TinyUSB TX FIFO bytes arriving right after open's reset_input_buffer()
                self._queue.extend(stale_fifo)
                stale_fifo.clear()
            for raw_line in data.split(b"\n")[:-1]:
                if raw_line == b"\x00":
                    self._queue.append(b"ERR bad byte in line\r\n")
                elif raw_line.startswith(b"V "):
                    tag = raw_line.decode("ascii").strip().split()[1]
                    self._queue.append(f"V hand1 0.1.0 {tag}\r\n".encode("ascii"))
                elif raw_line == b"H":
                    self._queue.append(b"OK H\r\n")
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            return self._queue.pop(0) if self._queue else b""

        def close(self) -> None:
            pass

    monkeypatch.setattr(serial, "Serial", ReconnectFifoPort)
    monkeypatch.setattr(client.time, "sleep", lambda _s: None)

    # Session 1 runs startup resync cleanly and leaves both a legacy "V hand1 0.1.0 1" and its own
    # Session 1 V reply behind in TinyUSB's TX FIFO on disconnect.
    lk1 = client.SerialLink("/dev/cu.usbmodem_fake")
    assert lk1._sync_seq > 1
    hc1 = client.HandClient(lk1)
    hc1.heartbeat()
    s1_tag = lk1._sync_seq
    lk1.close()

    stale_fifo[:] = [
        b"V hand1 0.1.0 1\r\n",
        f"V hand1 0.1.0 {s1_tag}\r\n".encode("ascii"),
    ]

    # Session 2 reconnects: must pick a fresh starting token != 0 and != s1_tag, drain both stale
    # V replies without false-matching, and complete heartbeat() with an empty queue.
    lk2 = client.SerialLink("/dev/cu.usbmodem_fake")
    assert lk2._sync_seq > 1 and lk2._sync_seq != s1_tag
    hc2 = client.HandClient(lk2)
    hc2.heartbeat()
    assert lk2._sync_seq != 1 and lk2._sync_seq != s1_tag
    assert lk2.ser._queue == []
    assert lk2.ser.writes[0] == f"\x00\nV {lk2._sync_seq}\n".encode("ascii")
    assert lk2.ser.writes[1] == b"H\n"
    lk2.close()


def test_r18_neon_r17_3_huge_digit_reply_raises_hand_error_and_arms_resync() -> None:
    """NEON-R17-3: >4300-digit integer tokens in HandClient.set_pose() and query() (and >uint32
    since_ms in query()) must arm link resync and raise HandError instead of leaking ValueError."""
    from app.client import HandClient, HandError
    from cad import kinematics as K
    from cad import parameters as P

    class ReplyStub:
        def __init__(self, reply: str) -> None:
            self.reply = reply
            self.dirty_calls = 0

        def mark_dirty(self) -> None:
            self.dirty_calls += 1

        def request(self, _line: str, _timeout_s: float | None = None) -> str:
            return self.reply

    n = len(P.JOINTS)
    zeros = " ".join(["0.00"] * n)

    for huge in ("9" * 5000, "0" * 5000):
        stub_p = ReplyStub(f"OK P clamped={huge}")
        with pytest.raises(HandError):
            HandClient(stub_p).set_pose(K.home_pose())
        assert stub_p.dirty_calls == 1

        stub_q = ReplyStub(f"Q 1 none {huge} {zeros} | {zeros}")
        with pytest.raises(HandError):
            HandClient(stub_q).query()
        assert stub_q.dirty_calls == 1

    stub_q_overflow = ReplyStub(f"Q 1 none 4294967296 {zeros} | {zeros}")
    with pytest.raises(HandError):
        HandClient(stub_q_overflow).query()
    assert stub_q_overflow.dirty_calls == 1


def test_r18_hardening_firmware_ino_pca9685_close_idempotent_and_pyproject(tmp_path: Path, monkeypatch) -> None:
    """R18 deep-audit hardening:
    1. firmware.ino primes ADC in setup() and passes fresh millis() to reply_tx.pump() after tick().
    2. Pca9685::verify() verifies REG_MODE2 (mode2 & 0x1F) == MODE2_OUTDRV and Pca9685::all_off()
       uses single-byte write8() on REG_ALL_LED_ON_H (0xFB) and REG_ALL_LED_OFF_H (0xFD) without
       relying on MODE1.AI == 1.
    3. SerialLink.close() is strictly idempotent even after OSError(EIO), dropping self.ser so a
       reused kernel FD can never be closed twice.
    4. pyproject.toml contains no literal '/tmp' path in comments."""
    import errno

    import serial

    from app import client

    # 1. firmware.ino: ADC prime in setup() and fresh millis() to reply_tx.pump() in loop()
    ino = (FW / "firmware.ino").read_text()
    setup_body = ino.split("void setup()", 1)[1].split("void loop()", 1)[0]
    assert "analogReadResolution(12);" in setup_body
    assert "(void)analogRead(RAIL_SENSE_PIN);" in setup_body
    assert setup_body.index("analogReadResolution(12);") < setup_body.index("(void)analogRead(RAIL_SENSE_PIN);")
    assert setup_body.index("(void)analogRead(RAIL_SENSE_PIN);") < setup_body.index("controller.begin(")

    loop_body = ino.split("void loop()", 1)[1]
    assert "reply_tx.pump(Serial, millis());" in loop_body
    assert "reply_tx.pump(Serial, now);" not in loop_body
    assert loop_body.index("controller.tick(now)") < loop_body.index("reply_tx.pump(Serial, millis());")

    # 2. Pca9685::verify() REG_MODE2 check + Pca9685::all_off() AI-independent single-byte write8
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    (stubs / "Arduino.h").write_text("#pragma once\n#include <stdint.h>\ninline void delay(uint32_t) {}\n")
    (stubs / "Wire.h").write_text(
        r"""#pragma once
#include <stddef.h>
#include <stdint.h>
#include <vector>

class TwoWire {
 public:
  uint8_t regs[256] = {};
  uint8_t pending_reg = 0;
  int fail_on_tx = -1;
  std::vector<std::vector<uint8_t>> tx_log;
  std::vector<uint8_t> cur_tx;

  TwoWire() {
    regs[0x00] = 0x11;  // POR: SLEEP=1, AI=0
    regs[0x01] = 0x04;  // POR: OUTDRV=1
    regs[0xFE] = 0x1E;  // POR: 200 Hz
  }

  void beginTransmission(uint8_t) { cur_tx.clear(); }
  size_t write(uint8_t b) {
    cur_tx.push_back(b);
    return 1;
  }
  uint8_t endTransmission(bool = true) {
    const int idx = (int)tx_log.size();
    tx_log.push_back(cur_tx);
    if (fail_on_tx >= 0 && idx == fail_on_tx) return 2;
    if (cur_tx.size() == 1) {
      pending_reg = cur_tx[0];
    } else if (cur_tx.size() >= 2) {
      const bool ai = (regs[0x00] & 0x20) != 0;
      uint8_t r = cur_tx[0];
      for (size_t i = 1; i < cur_tx.size(); ++i) {
        regs[r] = cur_tx[i];
        if (ai) r = (uint8_t)(r + 1);
      }
    }
    return 0;
  }
  size_t requestFrom(uint8_t, size_t n) { return n; }
  int read() { return regs[pending_reg]; }
};
"""
    )
    cpp = r"""
#include <cstdio>
#include <vector>

#include "src/pca9685.h"
#include "src/pca9685_regs.h"

static int failures = 0;
#define CHECK(c) do { if (!(c)) { ++failures; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

int main() {
  TwoWire wire;
  hand1::Pca9685 pca(wire, 0x40);
  CHECK(pca.begin(50));
  CHECK(pca.verify());

  // MODE2 verification: reserved upper bits ignored, lower 5 bits must equal MODE2_OUTDRV (0x04).
  wire.regs[hand1::pca::REG_MODE2] = 0xE4;  // reserved high bits + OUTDRV
  CHECK(pca.verify());
  for (uint8_t bad_m2 : {uint8_t(0x00), uint8_t(0x14), uint8_t(0x0C), uint8_t(0x05), uint8_t(0x06), uint8_t(0x07)}) {
    wire.regs[hand1::pca::REG_MODE2] = bad_m2;
    CHECK(!pca.verify());
  }
  wire.regs[hand1::pca::REG_MODE2] = hand1::pca::MODE2_OUTDRV;
  CHECK(pca.verify());

  // all_off() must work even when MODE1.AI == 0 (e.g. after brown-out / reset), using two single-byte write8s,
  // writing ALL_LED_OFF_H (0xFD = 0x10) BEFORE ALL_LED_ON_H (0xFB = 0x00) per PCA9685 §7.3.3 Full-OFF precedence.
  wire.regs[hand1::pca::REG_MODE1] = 0x11;  // AI == 0
  wire.regs[0xFB] = 0x10;                   // stale ALL_LED_ON_H full-on
  wire.regs[0xFD] = 0x00;                   // stale ALL_LED_OFF_H clear
  wire.tx_log.clear();
  CHECK(pca.all_off());
  CHECK(wire.regs[0xFB] == 0x00);
  CHECK(wire.regs[0xFD] == 0x10);
  CHECK(wire.tx_log.size() == 2);
  CHECK(wire.tx_log[0] == std::vector<uint8_t>({0xFD, 0x10}));
  CHECK(wire.tx_log[1] == std::vector<uint8_t>({0xFB, 0x00}));

  // Partial failure: if the 2nd write (0xFB) NACKs, ALL_LED_OFF_H (0xFD = 0x10) is already latched (Full-OFF wins).
  wire.regs[0xFB] = 0x10;
  wire.regs[0xFD] = 0x00;
  wire.tx_log.clear();
  wire.fail_on_tx = 1;
  CHECK(!pca.all_off());
  CHECK(wire.regs[0xFD] == 0x10);
  CHECK(wire.regs[0xFB] == 0x10);
  wire.fail_on_tx = -1;

  std::printf("done failures=%d\n", failures);
  return failures ? 1 : 0;
}
"""
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    assert cxx, "host C++ compiler required"
    src = tmp_path / "test_pca9685_r18.cpp"
    exe = tmp_path / "test_pca9685_r18"
    src.write_text(cpp)
    build = subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
            "-I",
            str(stubs),
            "-I",
            str(FW),
            str(FW / "src" / "pca9685.cpp"),
            str(src),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "failures=0" in run.stdout

    # 3. SerialLink.close() strictly idempotent after OSError(EIO) and normal close
    for fail_eio in (True, False):
        close_calls = 0

        class CloseSpyPort:
            def __init__(self, *_a, **_kw) -> None:
                self.timeout = 0.05

            def reset_input_buffer(self) -> None:
                pass

            def close(self, _fail_eio: bool = fail_eio) -> None:
                nonlocal close_calls
                close_calls += 1
                if _fail_eio:
                    raise OSError(errno.EIO, "Input/output error")

        with monkeypatch.context() as mp:
            mp.setattr(serial, "Serial", CloseSpyPort)
            mp.setattr(client.time, "sleep", lambda _s: None)
            lk = client.SerialLink("/dev/cu.usbmodem_fake")
            if fail_eio:
                with pytest.raises(client.LinkError, match="close failed"):
                    lk.close()
            else:
                lk.close()
            assert close_calls == 1
            assert lk._closed is True
            assert lk.ser is None
            # Second close() is a strict no-op (never re-closes a reused kernel FD)
            lk.close()
            assert close_calls == 1
            # Post-close request() raises LinkError (never AttributeError on None)
            with pytest.raises(client.LinkError, match="closed"):
                lk.request("H")

    # 4. pyproject.toml has no literal '/tmp' path in comments, and pca9685_regs.h has no dead REG_ALL_LED_ON_L
    pyproject_text = (ROOT / "pyproject.toml").read_text()
    assert "/tmp" not in pyproject_text
    assert "REG_ALL_LED_ON_L" not in (FW / "src" / "pca9685_regs.h").read_text()


def test_r18_carbon_r17_1_teleop_rejects_collinear_and_duplicate_palm() -> None:
    """CARBON-R17-1: teleop.similarity() and retarget() must reject collinear, duplicate-point,
    near-collinear, or rank-1 covariance palm landmarks with ValueError instead of fabricating
    an arbitrary nullspace 3D rotation."""
    import numpy as np

    from app import teleop

    tri = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

    # Duplicate point leaving only 2 distinct positions (rank 1)
    with pytest.raises(ValueError, match="collinear|degenerate"):
        teleop.similarity([[0, 0, 0], [0, 0, 0], [1, 0, 0]], tri)

    # Strictly collinear 3 points (src and dst)
    with pytest.raises(ValueError, match="collinear|degenerate"):
        teleop.similarity([[0, 0, 0], [1, 0, 0], [2, 0, 0]], tri)
    with pytest.raises(ValueError, match="collinear|degenerate"):
        teleop.similarity(tri, [[0, 0, 0], [1, 0, 0], [2, 0, 0]])

    # Nearly collinear src (singular value ratio << 1e-6)
    with pytest.raises(ValueError, match="collinear|degenerate"):
        teleop.similarity([[0, 0, 0], [1, 0, 0], [2, 1e-8, 0]], tri)

    # Rank-2 src and rank-2 dst whose cross-covariance collapses to rank 1
    with pytest.raises(ValueError, match="collinear|degenerate"):
        teleop.similarity(
            [[-1, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0]],
            [[-1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0]],
        )

    # Near-collinear perpendicular src and dst (cov looks well-conditioned, but src/dst are rank ~1)
    with pytest.raises(ValueError, match="collinear|degenerate"):
        teleop.similarity(
            [[-1, 0, 0], [1, 0, 0], [0, 1e-8, 0], [0, -1e-8, 0]],
            [[-1e-8, 0, 0], [1e-8, 0, 0], [0, 1, 0], [0, -1, 0]],
        )

    # retarget() with collinear 5-point PALM_IDS raises ValueError
    lm_collinear = teleop.landmarks_from_pose({}, scale=0.004)
    for k, pid in enumerate(teleop.PALM_IDS):
        lm_collinear[pid] = [float(k) * 0.02, 0.0, 0.0]
    with pytest.raises(ValueError, match="collinear|degenerate"):
        teleop.retarget(lm_collinear)

    # retarget() with duplicate PALM_IDS collapsing to 2 points raises ValueError
    lm_dup = teleop.landmarks_from_pose({}, scale=0.004)
    for pid in teleop.PALM_IDS[1:]:
        lm_dup[pid] = lm_dup[teleop.PALM_IDS[1]]
    with pytest.raises(ValueError, match="collinear|degenerate"):
        teleop.retarget(lm_dup)

    # Valid palms across wide scales and valid small triangles continue to succeed cleanly
    for scale in (1e-4, 0.004, 1e4):
        lm_ok = teleop.landmarks_from_pose({"index_mcp_flex": 35.0, "thumb_cmc_rot": 40.0}, scale=scale)
        q = teleop.retarget(lm_ok)
        assert q["index_mcp_flex"] == pytest.approx(35.0, abs=0.05)
        assert q["thumb_cmc_rot"] == pytest.approx(40.0, abs=0.05)
    tri_small = np.asarray(tri) * 1e-5
    s, R, t = teleop.similarity(tri_small, tri_small)
    assert s == pytest.approx(1.0)
    assert np.allclose(R, np.eye(3))
    assert np.allclose(t, np.zeros(3))


def test_r18_carbon_r17_2_cli_test_mode_exclusivity_and_camera_bounds(monkeypatch) -> None:
    """CARBON-R17-2: app/main.py must reject --port or --camera combined with --test-mode with
    exit code 2, reject explicit --frames/--seed without --test-mode, and bound --camera and
    teleop.camera_landmarks() to 0 <= idx <= 2**31 - 1."""
    import sys

    from app import main as app_main
    from app import teleop

    monkeypatch.setattr(app_main, "SimLink", lambda: (_ for _ in ()).throw(AssertionError("SimLink must not run")))
    monkeypatch.setattr(app_main, "SerialLink", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("SerialLink must not run")))
    monkeypatch.setattr(app_main, "run_test_mode", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("run_test_mode must not run")))
    monkeypatch.setattr(app_main, "run_gui", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("run_gui must not run")))

    for bad_argv in (
        ["--port", "/dev/ttyFake", "--test-mode"],
        ["--camera", "0", "--test-mode"],
        ["--port", "/dev/ttyFake", "--camera", "0", "--test-mode"],
        ["--frames", "5"],
        ["--seed", "1"],
        ["--sim", "--frames", "5"],
        ["--camera", str(2**31)],
        ["--camera", str(2**100)],
    ):
        with pytest.raises(SystemExit) as ei:
            app_main.main(bad_argv)
        assert ei.value.code == 2, bad_argv

    # Upper boundary 2**31 - 1 is accepted by CLI
    seen_cam: list[int | None] = []

    class DummyLink:
        def request(self, line: str, timeout_s: float | None = None) -> str:
            return SimulatedHand().handle("L", 0)[1] if line == "L" else "OK X"

        def close(self) -> None:
            pass

    monkeypatch.setattr(app_main, "SimLink", lambda: DummyLink())
    monkeypatch.setattr(app_main, "run_gui", lambda _hc, _lk, _t, cam: (seen_cam.append(cam), 0)[1])
    assert app_main.main(["--camera", str(2**31 - 1)]) == 0
    assert seen_cam == [2**31 - 1]

    # teleop.camera_landmarks() eagerly rejects camera > 2**31 - 1
    for bad_cam in (2**31, 2**100):
        with pytest.raises(ValueError, match="camera"):
            teleop.camera_landmarks(bad_cam)

    # Subprocess verification for real CLI invocation
    for bad_argv in (
        ["--port", "/dev/nonexistent_pico_9999", "--test-mode", "--frames", "1"],
        ["--camera", "0", "--test-mode"],
        ["--camera", "2147483648"],
    ):
        r = subprocess.run(
            [sys.executable, str(ROOT / "app" / "main.py"), *bad_argv],
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert r.returncode == 2, (bad_argv, r.returncode, r.stdout, r.stderr)


def test_r18_carbon_r17_3_serial_link_eager_arg_validation(monkeypatch) -> None:
    """CARBON-R17-3: SerialLink.__init__() eagerly validates port, baud, and timeout_s BEFORE
    opening the serial port, and request() validates timeout_s BEFORE writing bytes to the wire."""
    import os
    import select

    import serial

    from app import client

    # 1. Mock serial spy: ZERO serial.Serial() calls for invalid port, baud, or timeout_s
    open_calls: list[tuple] = []

    def fail_open(*args, **kwargs):
        open_calls.append((args, kwargs))
        raise AssertionError("serial.Serial must not be called for invalid arguments")

    with monkeypatch.context() as mp:
        mp.setattr(serial, "Serial", fail_open)
        for bad_port in ("", "   ", "\t", "/dev/tty\n0", "/dev/tty\x00", "/dev/tty\u2028", 123, None):
            with pytest.raises(ValueError, match="port"):
                client.SerialLink(bad_port)  # type: ignore[arg-type]
        for bad_baud in (0, -1, True, False, 115200.0, "115200", 2**32):
            with pytest.raises(ValueError, match="baud"):
                client.SerialLink("/dev/cu.usbmodem_fake", baud=bad_baud)  # type: ignore[arg-type]
        for bad_timeout in (None, True, False, 0.0, -0.05, float("nan"), float("inf"), float("-inf"), 3600.1, "0.05"):
            with pytest.raises(ValueError, match="timeout_s"):
                client.SerialLink("/dev/cu.usbmodem_fake", timeout_s=bad_timeout)  # type: ignore[arg-type]
    assert open_calls == []

    # 2. Real POSIX PTY: invalid __init__ args raise ValueError, and invalid request(timeout_s=...)
    #    raises ValueError with zero wire writes to the PTY.
    master_fd, slave_fd = os.openpty()
    try:
        tty_name = os.ttyname(slave_fd)
        for kw in (
            {"baud": 0},
            {"baud": True},
            {"timeout_s": None},
            {"timeout_s": float("inf")},
            {"timeout_s": float("nan")},
            {"timeout_s": True},
            {"timeout_s": 0.0},
        ):
            with pytest.raises(ValueError):
                client.SerialLink(tty_name, **kw)  # type: ignore[arg-type]

        with monkeypatch.context() as mp:
            mp.setattr(client.time, "sleep", lambda _s: None)
            lk = client.SerialLink(tty_name, timeout_s=0.05)
        try:
            for bad_timeout in (-1.0, 0.0, float("inf"), float("nan"), True, 3600.1, "0.1"):
                with pytest.raises(ValueError, match="timeout_s"):
                    lk.request("V", timeout_s=bad_timeout)  # type: ignore[arg-type]
            # Confirm zero bytes were written to the wire
            readable, _, _ = select.select([master_fd], [], [], 0.02)
            assert readable == [], f"unexpected wire write: {os.read(master_fd, 256)!r}"
        finally:
            lk.close()
    finally:
        os.close(master_fd)
        os.close(slave_fd)

    # 3. SimLink and HandClient also reject invalid timeout_s eagerly without counting drops
    sim_link = client.SimLink(clock=client.ManualClock())
    hc = client.HandClient(sim_link)
    for bad_timeout in (-1.0, 0.0, float("inf"), float("nan"), True):
        with pytest.raises(ValueError, match="timeout_s"):
            sim_link.request("V", timeout_s=bad_timeout)
        with pytest.raises(ValueError, match="timeout_s"):
            hc.request("V", timeout_s=bad_timeout)
    assert hc.drops == 0


def test_r18_carbon_r17_4_gen_config_sign_i2c0_bounds_and_parse_float(monkeypatch) -> None:
    """CARBON-R17-4: firmware/gen_config.py must enforce j.sign == j.turn * pulse_turn, valid
    RP2040 I2C0 SDA/SCL pin mux assignments, LINE_MAX_LEN and REPLY_MAX_LEN lower bounds, and
    firmware parse_float / Writer::fixed2 numeric ranges."""
    from dataclasses import replace

    from cad import parameters as P
    from firmware import gen_config

    # 1. j.sign == j.turn * SERVO_PULSE_TURN[j.servo]
    class WrongSignJoint:
        def __init__(self, base):
            self._base = base

        def __getattr__(self, item):
            return getattr(self._base, item)

        @property
        def sign(self):
            return -self._base.sign

    with monkeypatch.context() as mp:
        mp.setattr(P, "JOINTS", (WrongSignJoint(P.JOINTS[0]), *P.JOINTS[1:]))
        with pytest.raises(ValueError, match="sign"):
            gen_config.render()

    # 2. RP2040 I2C0 pin mux constraints (SDA in {0,4,8,12,16,20,24,28}, SCL in {1,5,9,13,17,21,25,29})
    for ok_sda in (0, 4, 8, 12, 16, 20, 24, 28):
        with monkeypatch.context() as mp:
            mp.setattr(P, "I2C_SDA_PIN", ok_sda)
            gen_config._validate()
    for bad_sda in (1, 2, 3, 7, 10, 14, 18, 22, 26, 29):
        with monkeypatch.context() as mp:
            mp.setattr(P, "I2C_SDA_PIN", bad_sda)
            with pytest.raises(ValueError, match="I2C_SDA_PIN"):
                gen_config.render()

    for ok_scl in (1, 5, 9, 13, 17, 21, 25, 29):
        with monkeypatch.context() as mp:
            mp.setattr(P, "I2C_SCL_PIN", ok_scl)
            gen_config._validate()
    for bad_scl in (0, 2, 3, 4, 7, 8, 11, 15, 27, 28):
        with monkeypatch.context() as mp:
            mp.setattr(P, "I2C_SCL_PIN", bad_scl)
            with pytest.raises(ValueError, match="I2C_SCL_PIN"):
                gen_config.render()

    # 3. LINE_MAX_LEN lower bound (>= worst-case P command for all joints)
    for bad_line in (1, 20, 100, 217):
        with monkeypatch.context() as mp:
            mp.setattr(P, "LINE_MAX_LEN", bad_line)
            with pytest.raises(ValueError, match="LINE_MAX_LEN"):
                gen_config.render()
    with monkeypatch.context() as mp:
        mp.setattr(P, "LINE_MAX_LEN", 218)
        gen_config._validate()

    # 4. REPLY_MAX_LEN lower bound (>= longest L / Q reply + 1 NUL byte; shipped L is 650 B -> needs >= 651)
    for bad_reply in (1, 50, 280, 650):
        with monkeypatch.context() as mp:
            mp.setattr(P, "REPLY_MAX_LEN", bad_reply)
            with pytest.raises(ValueError, match="REPLY_MAX_LEN"):
                gen_config.render()
    with monkeypatch.context() as mp:
        mp.setattr(P, "REPLY_MAX_LEN", 651)
        gen_config._validate()

    # 5. parse_float (-1e6, 1e6) / Writer::fixed2 range on joint bounds, CAL_TRIM_LIMIT_DEG, RAIL_MIN_V
    for bad_trim in (1.0e6, 999999.96875, 2.0e7):
        with monkeypatch.context() as mp:
            mp.setattr(P, "CAL_TRIM_LIMIT_DEG", bad_trim)
            with pytest.raises(ValueError, match="CAL_TRIM_LIMIT_DEG"):
                gen_config.render()
    for bad_j in (
        replace(P.JOINTS[0], lo=-1.0e6, hi=15.0, home=0.0, ratio=1e-5),
        replace(P.JOINTS[0], lo=-15.0, hi=1.0e6, home=0.0, ratio=1e-5),
        replace(P.JOINTS[0], lo=-15.0, hi=999999.96875, home=0.0, ratio=1e-5),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(P, "JOINTS", (bad_j, *P.JOINTS[1:]))
            with pytest.raises(ValueError, match="J01"):
                gen_config.render()
    with monkeypatch.context() as mp:
        mp.setattr(P, "RAIL_MIN_V", 2.0e7)
        with pytest.raises(ValueError, match="RAIL_MIN_V"):
            gen_config.render()


def test_r19_carbon_r18_1_app_enable_releases_after_unpolled_or_enable_time_stop(tmp_path: Path) -> None:
    """CARBON-R18-1: App.enable() must check hardware enabled state when was_enabled=True before sending P,
    and must call self.release() when E receives a stop-inducing refusal while was_enabled=True, so an
    unpolled (<200 ms) rail/board/timeout fault or Enable-time rail/board stop can never clear need_pose_
    with P <grasp> and snap all 18 servos unslewed back into the stopped grasp."""
    from app.client import ManualClock, SimLink
    from app.main import STOP_NOTE
    from app.poses import load_presets
    from cad import kinematics as K

    class SpySimLink(SimLink):
        def __init__(self, clock: ManualClock) -> None:
            super().__init__(clock=clock)
            self.sent: list[str] = []

        def request(self, line: str, timeout_s: float | None = None) -> str:
            self.sent.append(line.split()[0] if line.split() else "")
            return super().request(line, timeout_s)

    clock = ManualClock()
    link = SpySimLink(clock=clock)
    _root, _hc, app = _make_gui(tmp_path, link)
    fist = K.clamp(load_presets()["fist"])
    home = K.home_pose()
    home_vec = [home[n] for n in K.joint_names()]
    try:
        # Scenario 1a: unpolled 30 ms rail dip stops firmware and recovers before 200 ms QUERY_MS; Enable opens to home
        app.apply(fist)
        app.enable()
        assert link.sim.enabled and app.was_enabled and link.sim.target[1] == 85.0
        link.sim.rail_v = 0.0
        clock.advance(30)
        link.poll()
        assert not link.sim.enabled and link.sim.reason == "rail"
        link.sim.rail_v = 5.5
        app.enable()
        assert link.sim.enabled and app.was_enabled
        assert app.pose == home
        assert link.sim.target == home_vec

        # Scenario 1b: unpolled 10 ms board fault stops firmware and recovers before QUERY_MS; Enable opens to home
        app.stop()
        app.apply(fist)
        app.enable()
        assert link.sim.enabled and link.sim.target[1] == 85.0
        link.sim.boards_reset[1] = True
        clock.advance(10)
        link.poll()
        assert not link.sim.enabled and link.sim.reason == "board"
        link.sim.boards_reset[1] = False
        app.enable()
        assert link.sim.enabled and app.was_enabled
        assert app.pose == home
        assert link.sim.target == home_vec

        # Scenario 1c: unpolled command timeout stops firmware before QUERY_MS; Enable opens to home
        app.stop()
        app.apply(fist)
        app.enable()
        assert link.sim.enabled and link.sim.target[1] == 85.0
        clock.advance(P.COMMAND_TIMEOUT_MS + 2 * P.CONTROL_PERIOD_MS)
        link.poll()
        assert not link.sim.enabled and link.sim.reason == "timeout"
        app.enable()
        assert link.sim.enabled and app.was_enabled
        assert app.pose == home
        assert link.sim.target == home_vec

        # Scenario 2a: while enabled in fist, rail drops and Enable is clicked before tick() trips rail stop ->
        # firmware stops with reason="rail" and refuses E; app immediately releases sliders to home & was_enabled=False
        app.stop()
        app.apply(fist)
        app.enable()
        assert link.sim.enabled and app.was_enabled and link.sim.target[1] == 85.0
        link.sim.rail_v = 0.0
        app.enable()
        assert not link.sim.enabled and link.sim.reason == "rail"
        assert not app.was_enabled
        assert app.pose == home
        assert app.note == STOP_NOTE
        link.sim.rail_v = 5.5
        app.enable()
        assert link.sim.enabled and link.sim.target == home_vec

        # Scenario 2b: while enabled in fist, board B stops answering and Enable is clicked -> refuses E & releases
        app.stop()
        app.apply(fist)
        app.enable()
        link.sim.boards_answer[1] = False
        app.enable()
        assert not link.sim.enabled and link.sim.reason == "board"
        assert not app.was_enabled
        assert app.pose == home
        link.sim.boards_answer[1] = True
        app.enable()
        assert link.sim.enabled and link.sim.target == home_vec

        # Scenario 3: redundant Enable while genuinely still enabled leaves sliders untouched;
        # Enable from was_enabled=False sends NO extra Q and preserves sliders on refusal (Meter Check #10)
        app.stop()
        app.apply(fist)
        link.sent.clear()
        link.sim.rail_v = 0.0
        app.enable()
        assert "Q" not in link.sent
        assert not app.was_enabled and app.pose["index_mcp_flex"] == 85.0
        link.sim.rail_v = 5.5
        link.sent.clear()
        app.enable()
        assert "Q" not in link.sent
        assert link.sim.enabled and link.sim.target[1] == 85.0
        app.enable()  # redundant Enable while genuinely on: sliders stay at fist
        assert link.sim.enabled and app.pose["index_mcp_flex"] == 85.0
    finally:
        app.close()


def test_r19_neon_r18_1_carbon_r18_3_gen_config_fixed2_f32_and_reply_bounds(tmp_path: Path, monkeypatch) -> None:
    """NEON-R18-1 & CARBON-R18-3: gen_config._fixed2_str() must match firmware Writer::fixed2() binary32
    rounding bit-for-bit, and min_reply_len must account for -19999998.00 rail voltages, OK S clamped,
    and ERR trim outside +/- so REPLY_MAX_LEN never silently truncates L/Q/E replies."""
    from dataclasses import replace

    from app import client, sim
    from cad import parameters as P
    from firmware import gen_config

    carry_vals = (
        -0.0,
        0.0,
        -0.005,
        0.005,
        9.995,
        -9.995,
        9.994999885559082,
        99.9949951171875,
        -99.9949951171875,
        999.995,
        -999.995,
        99999.995,
        -99999.995,
        -15000000.0,
        -19999998.0,
    )
    for v in carry_vals:
        assert gen_config._fixed2_str(v) == sim.fixed2(v), (v, gen_config._fixed2_str(v), sim.fixed2(v))

    # 1. Half-cent carry boundary: 18 joints with lo=-0.005, hi=9.995, home=-0.005 -> actual L len = 668 -> needs >= 669
    boundary_joints = tuple(replace(j, lo=-0.005, hi=9.995, home=-0.005, ratio=1.0, cross=0.0, cross_from="") for j in P.JOINTS)
    with monkeypatch.context() as mp:
        mp.setattr(P, "JOINTS", boundary_joints)
        mp.setattr(P, "REPLY_MAX_LEN", 668)
        with pytest.raises(ValueError, match="REPLY_MAX_LEN"):
            gen_config.render()
        mp.setattr(P, "REPLY_MAX_LEN", 669)
        cfg_boundary = gen_config.render()

    # 2. 1-joint config with negative rail voltage -15000000.00 (E refusal is 53 chars, V <64-char> is 78 chars -> needs >= 79; CARBON-R19-2)
    one_joint = (replace(P.JOINTS[0], name="a", lo=0.0, hi=1.0, home=0.0, ratio=1.0, cross=0.0, cross_from=""),)
    with monkeypatch.context() as mp:
        mp.setattr(P, "JOINTS", one_joint)
        mp.setattr(P, "REPLY_MAX_LEN", 78)
        with pytest.raises(ValueError, match="REPLY_MAX_LEN"):
            gen_config.render()
        mp.setattr(P, "REPLY_MAX_LEN", 79)
        cfg_one = gen_config.render()

    # 3. Compile both generated config.h files with real C++ Controller and assert zero truncation
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    assert cxx, "host C++ compiler required"
    for tag, cfg_text, check_code in (
        (
            "boundary",
            cfg_boundary,
            r"""
            char small_buf[REPLY_MAX_LEN], big_buf[2048];
            CHECK(c.handle("L", 0, small_buf, sizeof small_buf));
            CHECK(c.handle("L", 0, big_buf, sizeof big_buf));
            CHECK(std::strcmp(small_buf, big_buf) == 0);
            CHECK(std::strlen(small_buf) == 668);
            """,
        ),
        (
            "neg_rail",
            cfg_one,
            r"""
            out.rail = -15000000.0f;
            char small_buf[REPLY_MAX_LEN], big_buf[256];
            CHECK(!c.handle("E", 0, small_buf, sizeof small_buf));
            CHECK(!c.handle("E", 0, big_buf, sizeof big_buf));
            CHECK(std::strcmp(small_buf, big_buf) == 0);
            CHECK(std::strcmp(small_buf, "ERR no servo power: rail -15000000.00 V, needs 4.50 V") == 0);
            """,
        ),
    ):
        case_dir = tmp_path / tag
        case_dir.mkdir()
        shutil.copytree(FW / "src", case_dir / "src")
        (case_dir / "config.h").write_text(cfg_text)
        driver = case_dir / "driver.cpp"
        exe = case_dir / "driver"
        driver.write_text(
            r"""
#include <cstdio>
#include <cstring>
#include "src/controller.h"

struct FakeOut : hand1::Output {
  float rail = 5.5f;
  bool set_pulse(uint8_t, uint8_t, uint16_t) override { return true; }
  void all_off() override {}
  void enable_outputs() override {}
  bool save_calibration(const hand1::Calibration &) override { return true; }
  bool board_setup(uint8_t) override { return true; }
  bool board_check(uint8_t) override { return true; }
  float rail_volts() override { return rail; }
};

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { ++failures; std::printf("FAIL %d: %s\n", __LINE__, #cond); } } while (0)

int main() {
  FakeOut out;
  hand1::Controller c(out);
  c.begin(nullptr, 0);
"""
            + check_code
            + r"""
  return failures ? 1 : 0;
}
"""
        )
        build = subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(case_dir),
                str(case_dir / "src" / "controller.cpp"),
                str(case_dir / "src" / "kinematics.cpp"),
                str(driver),
                "-o",
                str(exe),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert build.returncode == 0, build.stderr
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        assert run.returncode == 0, run.stdout + run.stderr

    assert client._ENABLE_REFUSAL_RE.fullmatch("ERR no servo power: rail -15000000.00 V, needs 4.50 V")


def test_r19_neon_r18_3_carbon_r18_2_gen_config_rp2040_and_pca9685_bounds(monkeypatch) -> None:
    """NEON-R18-3 & CARBON-R18-2: gen_config must enforce RP2040 hardware watchdog ceiling (1..8388 ms),
    RP2040 stack-safe LINE_MAX_LEN (<= 2048), PCA9685 hardware prescale range (24..1526 Hz), and
    quantized PCA9685 period (4096 * (prescale + 1) / 25 us) & unclamped ticks_for (< 4095) bounds."""
    from cad import parameters as P
    from firmware import gen_config

    # 1. WATCHDOG_MS: 1..8388 (RP2040 0x00FFFFFF // 2000)
    for ok_wdt in (1, 1000, 8388):
        with monkeypatch.context() as mp:
            mp.setattr(P, "WATCHDOG_MS", ok_wdt)
            gen_config._validate()
    for bad_wdt in (0, 8389, 10000, 2147484, 0xFFFFFFFF):
        with monkeypatch.context() as mp:
            mp.setattr(P, "WATCHDOG_MS", bad_wdt)
            with pytest.raises(ValueError, match="WATCHDOG_MS"):
                gen_config.render()

    # 2. LINE_MAX_LEN: <= 2048 (safe for RP2040 8 KB scratch stack)
    with monkeypatch.context() as mp:
        mp.setattr(P, "LINE_MAX_LEN", 2048)
        gen_config._validate()
    for bad_line in (2049, 8192, 16384, 65535):
        with monkeypatch.context() as mp:
            mp.setattr(P, "LINE_MAX_LEN", bad_line)
            with pytest.raises(ValueError, match="LINE_MAX_LEN"):
                gen_config.render()

    # 3. PWM_FREQUENCY_HZ: 24..1526 Hz (PCA9685 PRE_SCALE 255..3)
    for bad_hz in (1, 23, 1527, 2000, 65535):
        with monkeypatch.context() as mp:
            mp.setattr(P, "PWM_FREQUENCY_HZ", bad_hz)
            mp.setattr(P, "SERVO_PULSE_MIN_US", 10)
            mp.setattr(P, "SERVO_PULSE_MAX_US", 100)
            with pytest.raises(ValueError, match="PWM_FREQUENCY_HZ"):
                gen_config.render()

    for ok_hz, pmin, pmax in ((24, 500, 2500), (50, 500, 2500), (1526, 100, 655)):
        with monkeypatch.context() as mp:
            mp.setattr(P, "PWM_FREQUENCY_HZ", ok_hz)
            mp.setattr(P, "SERVO_PULSE_MIN_US", pmin)
            mp.setattr(P, "SERVO_PULSE_MAX_US", pmax)
            gen_config._validate()

    # 4. Quantized PCA9685 period and ticks_for < 4095 at 50 Hz (prescale=121, period=19988.48 us) and 1526 Hz (period=655.36 us)
    with monkeypatch.context() as mp:
        mp.setattr(P, "PWM_FREQUENCY_HZ", 50)
        mp.setattr(P, "SERVO_PULSE_MAX_US", 19981)
        gen_config._validate()
    for bad_pmax in (19985, 19986, 19988, 19989, 19995, 19999):
        with monkeypatch.context() as mp:
            mp.setattr(P, "PWM_FREQUENCY_HZ", 50)
            mp.setattr(P, "SERVO_PULSE_MAX_US", bad_pmax)
            with pytest.raises(ValueError, match="SERVO_PULSE_MAX_US"):
                gen_config.render()

    with monkeypatch.context() as mp:
        mp.setattr(P, "PWM_FREQUENCY_HZ", 1526)
        mp.setattr(P, "SERVO_PULSE_MIN_US", 100)
        mp.setattr(P, "SERVO_PULSE_MAX_US", 656)
        with pytest.raises(ValueError, match="SERVO_PULSE_MAX_US"):
            gen_config.render()


def test_r19_neon_r18_2_and_5_serial_link_baud_cap_and_timeout_sync(monkeypatch) -> None:
    """NEON-R18-2 & NEON-R18-5:
    1. _validate_baud() caps baud at 0x7FFFFFFF (C signed 32-bit int max) so macOS pyserial never
       opens the port and raises uncaught OverflowError for 0x80000000..0xFFFFFFFF.
    2. _readline_nonempty() and _flush_dirty_tx() apply self.timeout_s whenever budget != prev even
       when timeout_s=None, while still doing zero timeout writes when prev == self.timeout_s."""
    import os

    import serial

    from app import client

    # 1. NEON-R18-2: spy + real POSIX PTY
    open_calls: list[tuple] = []
    with monkeypatch.context() as mp:
        mp.setattr(serial, "Serial", lambda *a, **kw: open_calls.append((a, kw)))
        assert client._validate_baud(0x7FFFFFFF) == 0x7FFFFFFF
        for bad_baud in (0x80000000, 0xFFFFFFFF, 1 << 40):
            with pytest.raises(ValueError, match="baud"):
                client.SerialLink("/dev/cu.usbmodem_fake", baud=bad_baud)
    assert open_calls == []

    master_fd, slave_fd = os.openpty()
    try:
        tty_name = os.ttyname(slave_fd)
        for bad_baud in (0x80000000, 0xFFFFFFFF):
            with pytest.raises(ValueError, match="baud"):
                client.SerialLink(tty_name, baud=bad_baud)
    finally:
        os.close(master_fd)
        os.close(slave_fd)

    # 2. NEON-R18-5: ser.timeout synced when prev != self.timeout_s even when timeout_s=None
    class DriftTimeoutPort:
        def __init__(self, init_timeout: float | None, replies: list[bytes]) -> None:
            self._timeout = init_timeout
            self.timeout_writes: list[float | None] = []
            self.seen_on_read: list[float | None] = []
            self.replies = list(replies)

        @property
        def timeout(self) -> float | None:
            return self._timeout

        @timeout.setter
        def timeout(self, value: float | None) -> None:
            self.timeout_writes.append(value)
            self._timeout = value

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            self.seen_on_read.append(self._timeout)
            return self.replies.pop(0) if self.replies else b""

    # 2a. _readline_nonempty syncs drifted ser.timeout=None to self.timeout_s=0.05 and restores None in finally
    p_read = DriftTimeoutPort(None, [b"OK H\r\n"])
    lk_read = _make_serial_link(p_read, timeout_s=0.05, dirty_tx=False)
    assert lk_read.request("H") == "OK H"
    assert p_read.seen_on_read == [0.05]
    assert p_read.timeout_writes == [0.05, None]
    assert p_read.timeout is None

    # 2b. _flush_dirty_tx syncs drifted ser.timeout=None to self.timeout_s=0.05 and restores None in finally
    p_flush = DriftTimeoutPort(None, [b"V hand1 0.1.0 100\r\n", b"OK H\r\n"])
    lk_flush = _make_serial_link(p_flush, timeout_s=0.05, dirty_tx=True, sync_seq=99)
    assert lk_flush.request("H") == "OK H"
    assert p_flush.seen_on_read == [0.05, 0.05]
    assert p_flush.timeout_writes == [0.05, None, 0.05, None]

    # 2c. Hot path (prev == self.timeout_s) still performs zero timeout writes
    p_hot = DriftTimeoutPort(0.05, [b"OK H\r\n"])
    lk_hot = _make_serial_link(p_hot, timeout_s=0.05, dirty_tx=False)
    assert lk_hot.request("H") == "OK H"
    assert p_hot.timeout_writes == []


def test_r19_deep_h1fw_m7_run_gui_sigint_sends_stop_and_closes_port(tmp_path: Path) -> None:
    """DEEP-H1FW-M7: run_gui() must restore signal.default_int_handler right after tk.Tk() and
    override root.report_callback_exception so a real SIGINT (or KeyboardInterrupt inside a Tk
    callback) leaves mainloop cleanly, sends X, and closes the serial link on macOS Tk 9."""
    import os
    import signal
    import sys
    import time

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    prev_probe_sigint = signal.getsignal(signal.SIGINT)
    try:
        probe_root = tk.Tk()
        probe_root.withdraw()
        probe_root.update()
        probe_root.destroy()
        del probe_root
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")
    finally:
        if prev_probe_sigint == signal.SIG_IGN:
            # Preserve inherited SIG_IGN across macOS Tk 9 TkpInit so the harness below genuinely
            # tests SIG_IGN hermeticity even when run in isolation (OPUS-R30-3).
            signal.signal(signal.SIGINT, signal.SIG_IGN)

    # 1. Real subprocess SIGINT test during live run_gui() mainloop
    marker = tmp_path / "sigint_markers.txt"
    ready = tmp_path / "ready.txt"
    harness = tmp_path / "run_gui_sigint_harness.py"
    harness.write_text(
        _tk_subprocess_preamble(pin_sigint=True)
        + f"""
from pathlib import Path

from app.client import HandClient, ManualClock, SimLink
from app import main as app_main
from cad import kinematics as K

marker = Path({str(marker)!r})
ready = Path({str(ready)!r})

class TrackedLink(SimLink):
    def request(self, line, timeout_s=None):
        res = super().request(line, timeout_s)
        if line == "X":
            with marker.open("a") as f:
                f.write("STOP_SENT\\n")
        return res

    def close(self):
        with marker.open("a") as f:
            f.write("LINK_CLOSED\\n")
        super().close()

link = TrackedLink(clock=ManualClock())
hc = HandClient(link)
hc.set_pose(K.home_pose())
hc.enable()

orig_tick = app_main.App.tick
signaled = False
def wrapped_tick(self):
    global signaled
    orig_tick(self)
    if not signaled:
        signaled = True
        ready.write_text("READY")

app_main.App.tick = wrapped_tick
try:
    app_main.run_gui(hc, link, "sigint-test")
except KeyboardInterrupt:
    with marker.open("a") as f:
        f.write("KEYBOARD_INTERRUPT\\n")
finally:
    with marker.open("a") as f:
        f.write(f"FINAL_ENABLED={{link.sim.enabled}},REASON={{link.sim.reason}}\\n")
"""
    )
    with subprocess.Popen(
        [sys.executable, str(harness)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            deadline = time.monotonic() + 45.0
            while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            assert ready.exists(), f"harness did not reach first tick: rc={proc.poll()}"
            os.kill(proc.pid, signal.SIGINT)
            out, err = proc.communicate(timeout=30)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    lines = marker.read_text().splitlines() if marker.exists() else []
    assert "STOP_SENT" in lines, (proc.returncode, lines, out, err)
    assert "LINK_CLOSED" in lines, (proc.returncode, lines, out, err)
    assert "KEYBOARD_INTERRUPT" in lines, (proc.returncode, lines, out, err)
    assert "FINAL_ENABLED=False,REASON=host" in lines, (proc.returncode, lines, out, err)

    # 2. KeyboardInterrupt inside a Tk callback (tick()) quits mainloop via report_callback_exception,
    #    runs App.close() (sending X and closing link), and raises KeyboardInterrupt out of run_gui().
    import app.main as app_main
    from app.client import HandClient, ManualClock, SimLink
    from cad import kinematics as K

    events: list[str] = []

    class CallbackTrackedLink(SimLink):
        def request(self, line, timeout_s=None):
            res = super().request(line, timeout_s)
            if line == "X":
                events.append("stop")
            return res

        def close(self):
            events.append("close")
            super().close()

    link2 = CallbackTrackedLink(clock=ManualClock())
    hc2 = HandClient(link2)
    hc2.set_pose(K.home_pose())
    hc2.enable()

    orig_step = app_main.App.step
    orig_tk = tk.Tk
    fired = False
    watchdog_fired = False

    class _WatchdogTk(orig_tk):
        def mainloop(self, n: int = 0) -> None:
            def _on_timeout() -> None:
                nonlocal watchdog_fired
                watchdog_fired = True
                self.quit()

            self.after(2000, _on_timeout)
            return super().mainloop(n)

    def kb_step(self):
        nonlocal fired
        if not fired:
            fired = True
            raise KeyboardInterrupt
        orig_step(self)

    app_main.App.step = kb_step
    tk.Tk = _WatchdogTk
    try:
        with pytest.raises(KeyboardInterrupt):
            app_main.run_gui(hc2, link2, "cb-sigint-test")
    finally:
        app_main.App.step = orig_step
        tk.Tk = orig_tk

    assert not watchdog_fired, "run_gui() mainloop did not quit promptly on callback KeyboardInterrupt (r.quit() missing?)"
    assert "stop" in events and "close" in events
    assert not link2.sim.enabled and link2.sim.reason == "host"


def test_r19_opus_r18_1_noisy_collinear_palm_rejected_and_valid_palms_pass() -> None:
    """OPUS-R18-1: _PALM_RANK_RATIO = 0.02 rejects collinear palms perturbed by realistic sensor
    noise (5 um..1 mm) while accepting valid non-collinear hand poses."""
    import numpy as np

    from app import teleop

    assert teleop._PALM_RANK_RATIO >= 0.02
    rng = np.random.default_rng(42)
    base_lm = teleop.landmarks_from_pose()
    palm_src = base_lm[list(teleop.PALM_IDS)]

    # Collinear destination palm with 5 um..0.5 mm isotropic noise must be rejected
    line_t = np.linspace(-0.08, 0.08, len(teleop.PALM_IDS))[:, None]
    line_pts = line_t * np.array([[1.0, 0.0, 0.0]])
    for noise_m in (5e-6, 5e-5, 5e-4):
        noisy_dst = line_pts + rng.normal(0.0, noise_m, size=line_pts.shape)
        with pytest.raises(ValueError, match="collinear|degenerate"):
            teleop.similarity(palm_src, noisy_dst)

    # Valid randomly posed and slightly noisy palms must still pass
    for _ in range(50):
        q = {
            j.name: float(rng.uniform(j.lo, j.hi))
            for j in P.JOINTS
            if j.name not in teleop.ARM_JOINTS
        }
        lm = teleop.landmarks_from_pose(q) + rng.normal(0.0, 5e-4, size=(21, 3))
        s, R, _t = teleop.similarity(palm_src, lm[list(teleop.PALM_IDS)])
        assert np.isfinite(s) and s > 0.0 and np.all(np.isfinite(R))


def test_r19_opus_r18_2_gen_config_i2c_hz_hardware_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """OPUS-R18-2: gen_config must enforce 10 kHz <= I2C_HZ <= 1 MHz (RP2040 SCL divisor floor
    and PCA9685 Fast-mode Plus ceiling)."""
    import firmware.gen_config as gc

    for bad in (0, 1, 1144, 9999, 1_000_001, 4_000_000):
        monkeypatch.setattr(P, "I2C_HZ", bad)
        with pytest.raises(ValueError, match="I2C_HZ"):
            gc._validate()

    for ok in (10_000, 100_000, 400_000, 1_000_000):
        monkeypatch.setattr(P, "I2C_HZ", ok)
        gc._validate()


def test_r20_neon_r19_1_app_enable_q_to_e_toctou_cannot_snap_stopped_grasp(tmp_path: Path) -> None:
    """NEON-R19-1: When App.was_enabled is True and Q reports enabled, App.enable() must send E
    before any P so a timeout, rail, or board stop occurring between Q and E leaves firmware
    need_pose_ intact, gets atomically refused by E, and releases sliders back to home instead of
    clearing need_pose_ with stale P <grasp> and snapping servos unslewed into the old grasp."""
    from app.client import ManualClock, SimLink
    from app.main import STOP_NOTE
    from app.poses import load_presets
    from cad import kinematics as K

    class RaceSimLink(SimLink):
        def __init__(self, clock: ManualClock) -> None:
            super().__init__(clock=clock)
            self.sent: list[str] = []
            self.after_q = None

        def request(self, line: str, timeout_s: float | None = None) -> str:
            cmd = line.split()[0] if line.split() else ""
            self.sent.append(cmd)
            reply = super().request(line, timeout_s)
            if cmd == "Q" and self.after_q is not None:
                hook = self.after_q
                self.after_q = None
                hook()
            return reply

    fist = K.clamp(load_presets()["fist"])
    home = K.home_pose()
    home_vec = [home[n] for n in K.joint_names()]

    # 1. Timeout expires across Q -> E RTT (Neon Probe 1A)
    clock = ManualClock()
    link = RaceSimLink(clock=clock)
    _root, _hc, app = _make_gui(tmp_path / "timeout", link)
    try:
        app.enable()  # enabled at home (t=0, target=0.0)
        app.apply(fist)  # sliders moved to fist while enabled, not yet sent
        assert link.sim.enabled and link.sim.target[1] == 0.0
        clock.advance(P.COMMAND_TIMEOUT_MS - 5)  # 295 ms since E (still enabled when Q lands, target still 0.0)
        link.sent.clear()
        link.after_q = lambda: clock.advance(6)  # 301 ms (> 300 ms timeout) when next command lands
        app.enable()
        assert link.sent == ["Q", "E"], f"expected E immediately after Q, got {link.sent}"
        assert not link.sim.enabled and link.sim.reason == "timeout"
        assert not app.was_enabled
        assert app.pose == home
        assert app.note == STOP_NOTE
        assert link.sim.target[1] == 0.0, f"servos snapped unslewed to {link.sim.target[1]}"
        # Next Enable cleanly sends P <home> then E and opens to home
        link.sent.clear()
        app.enable()
        assert link.sent == ["P", "E"]
        assert link.sim.enabled and link.sim.target == home_vec
    finally:
        app.close()

    # 2. Transient rail stop fires and recovers between Q and E (Neon Probe 1B)
    clock2 = ManualClock()
    link2 = RaceSimLink(clock=clock2)
    _root2, _hc2, app2 = _make_gui(tmp_path / "rail", link2)
    try:
        app2.enable()
        app2.apply(fist)
        app2.hc.set_pose(fist)
        clock2.advance(20)
        link2.poll()
        assert link2.sim.enabled and link2.sim.target[1] < 15.0

        def trip_rail_and_recover() -> None:
            link2.sim.rail_v = 0.0
            clock2.advance(P.CONTROL_PERIOD_MS * P.RAIL_LOW_PERIODS)
            link2.poll()
            assert not link2.sim.enabled and link2.sim.reason == "rail"
            link2.sim.rail_v = 5.5

        link2.sent.clear()
        link2.after_q = trip_rail_and_recover
        app2.enable()
        assert link2.sent == ["Q", "E"], f"expected E immediately after Q, got {link2.sent}"
        assert not link2.sim.enabled and link2.sim.reason == "rail"
        assert not app2.was_enabled
        assert app2.pose == home
        assert app2.note == STOP_NOTE
        assert link2.sim.target[1] < 15.0, f"servos snapped unslewed to {link2.sim.target[1]}"
    finally:
        app2.close()

    # 3. Transient board fault fires and recovers between Q and E
    clock3 = ManualClock()
    link3 = RaceSimLink(clock=clock3)
    _root3, _hc3, app3 = _make_gui(tmp_path / "board", link3)
    try:
        app3.enable()
        app3.apply(fist)
        app3.hc.set_pose(fist)
        clock3.advance(20)
        link3.poll()
        assert link3.sim.enabled and link3.sim.target[1] < 15.0

        def trip_board_and_recover() -> None:
            link3.sim.boards_reset[1] = True
            clock3.advance(P.CONTROL_PERIOD_MS)
            link3.poll()
            assert not link3.sim.enabled and link3.sim.reason == "board"
            link3.sim.boards_reset[1] = False

        link3.sent.clear()
        link3.after_q = trip_board_and_recover
        app3.enable()
        assert link3.sent == ["Q", "E"], f"expected E immediately after Q, got {link3.sent}"
        assert not link3.sim.enabled and link3.sim.reason == "board"
        assert not app3.was_enabled
        assert app3.pose == home
        assert app3.note == STOP_NOTE
        assert link3.sim.target[1] < 15.0, f"servos snapped unslewed to {link3.sim.target[1]}"

        # 4. Genuine redundant Enable while still enabled: sends Q -> E (and P only after E if dirty)
        app3.enable()  # re-enables cleanly at home
        assert link3.sim.enabled and not app3.dirty
        link3.sent.clear()
        app3.enable()  # clean sliders -> no redundant P
        assert link3.sent == ["Q", "E"]
        assert link3.sim.enabled and not app3.dirty

        app3.apply(fist)  # sliders dirty while enabled
        assert app3.dirty
        link3.sent.clear()
        app3.enable()  # E succeeds first, then P updates goal and clears dirty
        assert link3.sent == ["Q", "E", "P"]
        assert link3.sim.enabled and not app3.dirty
        assert link3.sim.goal[1] == 85.0
        assert link3.sim.target[1] == 0.0  # slews smoothly from home instead of snapping
    finally:
        app3.close()


def test_r20_neon_r19_3_opus_r19_1_gen_config_min_pulse_ticks_and_baud_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NEON-R19-3 & OPUS-R19-1:
    1. gen_config._MAX_BAUD and app.client._MAX_BAUD must agree (0x7FFFFFFF), accepting 0x7FFFFFFF
       and rejecting 0x80000000 / 0xFFFFFFFF from gen_config.render().
    2. gen_config must enforce 1 <= min_pulse_ticks < max_pulse_ticks < 4095 so SERVO_PULSE_MIN_US
       cannot round down to 0 ticks (PCA9685 Full-OFF) or collapse [min, max] to a single tick."""
    from app import client
    from firmware import gen_config

    # 1. SERIAL_BAUD parity with app/client.py:_MAX_BAUD
    assert gen_config._MAX_BAUD == client._MAX_BAUD == 0x7FFFFFFF
    with monkeypatch.context() as mp:
        mp.setattr(P, "SERIAL_BAUD", 0x7FFFFFFF)
        rendered = gen_config.render()
        assert f"#define SERIAL_BAUD {0x7FFFFFFF}" in rendered
    for bad_baud in (0x80000000, 0xFFFFFFFF, 0x1_0000_0000):
        with monkeypatch.context() as mp:
            mp.setattr(P, "SERIAL_BAUD", bad_baud)
            with pytest.raises(ValueError, match="SERIAL_BAUD"):
                gen_config.render()

    # 2. PCA9685 lower pulse-tick bound (>= 1) and resolution bound (min_ticks < max_ticks)
    for bad_hz, bad_min, bad_max in (
        (50, 2, 2500),   # prescale=121 -> ticks_for(2) == 0 (Full-OFF)
        (50, 3, 5),      # prescale=121 -> ticks_for(3) == ticks_for(5) == 1 (zero resolution)
        (24, 5, 2500),   # prescale=253 -> ticks_for(5) == 0 (Full-OFF)
        (24, 10, 11),    # prescale=253 -> ticks_for(10) == ticks_for(11) == 1 (zero resolution)
    ):
        with monkeypatch.context() as mp:
            mp.setattr(P, "PWM_FREQUENCY_HZ", bad_hz)
            mp.setattr(P, "SERVO_PULSE_MIN_US", bad_min)
            mp.setattr(P, "SERVO_PULSE_MAX_US", bad_max)
            with pytest.raises(ValueError, match="SERVO_PULSE_MIN_US"):
                gen_config.render()

    for ok_hz, ok_min, ok_max in (
        (50, 3, 2500),   # min_ticks=1, max_ticks=512
        (24, 6, 2500),   # min_ticks=1, max_ticks=246
        (24, 10, 16),    # min_ticks=1, max_ticks=2
    ):
        with monkeypatch.context() as mp:
            mp.setattr(P, "PWM_FREQUENCY_HZ", ok_hz)
            mp.setattr(P, "SERVO_PULSE_MIN_US", ok_min)
            mp.setattr(P, "SERVO_PULSE_MAX_US", ok_max)
            gen_config._validate()


def test_r20_neon_r19_4_run_gui_restores_sigint_and_check_limits_epsilon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NEON-R19-4:
    1. run_gui() must save and restore the caller's SIGINT handler in finally (on both normal exit
       and KeyboardInterrupt), and preserve SIG_IGN instead of overwriting it.
    2. HandClient.check_limits() must tolerate binary64 rounding error on half-cent limits like
       0.015 and 0.125 (<= 0.005 + 1e-9) while still rejecting real limit mismatches."""
    import signal
    import sys
    import types
    from dataclasses import replace

    from app import main as app_main
    from app.client import HandClient, HandError, ManualClock, SimLink

    # 1. run_gui() SIGINT save/restore (custom handler on normal & KeyboardInterrupt exit, plus SIG_IGN)
    observed_in_mainloop: list[object] = []

    class FakeRoot:
        def __init__(self, raise_kb: bool = False) -> None:
            self._raise_kb = raise_kb
            # Simulate macOS Tk 9 TkpInit overwriting SIGINT with a non-Python handler
            signal.signal(signal.SIGINT, signal.SIG_DFL)

        def title(self, _t: str) -> None:
            pass

        def protocol(self, _name: str, _fn) -> None:
            pass

        def mainloop(self) -> None:
            observed_in_mainloop.append(signal.getsignal(signal.SIGINT))
            if self._raise_kb:
                raise KeyboardInterrupt

        def destroy(self) -> None:
            pass

    class FakeApp:
        def __init__(self, _root, _hc, _link, _camera) -> None:
            self._root_destroyed = False
            self._owned_widgets: list[object] = []

        def __enter__(self):
            return self

        def __exit__(self, *_a) -> None:
            self.close()

        def close(self) -> None:
            pass

    class FakeHc:
        def stop(self) -> None:
            pass

    def custom_handler(_signum, _frame) -> None:
        pass

    orig_sigint = signal.getsignal(signal.SIGINT)
    try:
        for raise_kb in (False, True):
            observed_in_mainloop.clear()
            fake_tk = types.ModuleType("tkinter")
            fake_tk.Tk = lambda _rk=raise_kb: FakeRoot(_rk)  # type: ignore[attr-defined]
            fake_tk.simpledialog = types.ModuleType("tkinter.simpledialog")  # type: ignore[attr-defined]
            fake_tk.ttk = types.ModuleType("tkinter.ttk")  # type: ignore[attr-defined]
            with monkeypatch.context() as mp:
                mp.setitem(sys.modules, "tkinter", fake_tk)
                mp.setattr(app_main, "App", FakeApp)
                signal.signal(signal.SIGINT, custom_handler)
                if raise_kb:
                    with pytest.raises(KeyboardInterrupt):
                        app_main.run_gui(FakeHc(), None, "sigint-restore")  # type: ignore[arg-type]
                else:
                    assert app_main.run_gui(FakeHc(), None, "sigint-restore") == 0  # type: ignore[arg-type]
                assert len(observed_in_mainloop) == 1 and getattr(observed_in_mainloop[0], "_hand1_gui_sig", False)
                assert signal.getsignal(signal.SIGINT) is custom_handler

        # SIG_IGN stays ignored during and after run_gui()
        observed_in_mainloop.clear()
        fake_tk_ign = types.ModuleType("tkinter")
        fake_tk_ign.Tk = lambda: FakeRoot(False)  # type: ignore[attr-defined]
        fake_tk_ign.simpledialog = types.ModuleType("tkinter.simpledialog")  # type: ignore[attr-defined]
        fake_tk_ign.ttk = types.ModuleType("tkinter.ttk")  # type: ignore[attr-defined]
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "tkinter", fake_tk_ign)
            mp.setattr(app_main, "App", FakeApp)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            assert app_main.run_gui(FakeHc(), None, "sigint-ign") == 0  # type: ignore[arg-type]
            assert observed_in_mainloop == [signal.SIG_IGN]
            assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    finally:
        if orig_sigint is not None:
            signal.signal(signal.SIGINT, orig_sigint)

    # 2. HandClient.check_limits() float epsilon on half-cent limits (0.015, 0.125, -0.015, 10.005)
    half_cent_joints = list(P.JOINTS)
    half_cent_joints[0] = replace(half_cent_joints[0], lo=-0.015, hi=0.125, home=0.015)
    half_cent_joints[1] = replace(half_cent_joints[1], lo=-10.005, hi=10.005, home=0.0)
    with monkeypatch.context() as mp:
        mp.setattr(P, "JOINTS", tuple(half_cent_joints))
        hc = HandClient(SimLink(clock=ManualClock()))
        hc.check_limits()  # must NOT false-mismatch due to binary64 0.005000000000000001 > 0.005

        # Genuine 0.006 deg mismatch must still be rejected (hand reports "0.02" vs param 0.014)
        l_reply = hc.request("L")

        class _StaticReply:
            def request(self, _line: str, _timeout_s: float | None = None) -> str:
                return l_reply

        bad_joints = list(half_cent_joints)
        bad_joints[0] = replace(bad_joints[0], home=0.014)  # |0.02 - 0.014| = 0.006 > 0.005 + 1e-9
        mp.setattr(P, "JOINTS", tuple(bad_joints))
        with pytest.raises(HandError, match=bad_joints[0].name):
            HandClient(_StaticReply()).check_limits()


def test_r20_carbon_r19_1_run_gui_sigint_with_save_prompt_and_closes_link_on_init_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CARBON-R19-1 / OPUS-R34-1 / OPUS-R36-1:
    1. Real SIGINT (and in-process KeyboardInterrupt) while the non-modal inline save_pose()
       prompt is open with energized outputs must immediately exit mainloop, send X, close the
       link, clear the inline prompt, and raise KeyboardInterrupt cleanly within bounded time.
    2. When App(...) raises during __init__ (app is None), run_gui()'s finally must call
       link.close() in addition to hc.stop() and root.destroy()."""
    import os
    import signal
    import sys
    import time
    import types

    from app import main as app_main
    from app.client import HandError, LinkError

    # 1. Unit test: App.__init__ raises -> hc.stop(), link.close(), and root.destroy() all run
    class FakeRoot:
        def __init__(self, log: list[str]) -> None:
            self._log = log

        def title(self, _t: str) -> None:
            pass

        def protocol(self, *_a) -> None:
            pass

        def mainloop(self) -> None:
            self._log.append("mainloop")

        def destroy(self) -> None:
            self._log.append("destroy")

    class FakeHc:
        def __init__(self, log: list[str], err: BaseException | None) -> None:
            self._log = log
            self._err = err

        def stop(self) -> None:
            self._log.append("stop")
            if self._err is not None:
                raise self._err

    class FakeLink:
        def __init__(self, log: list[str], err: BaseException | None) -> None:
            self._log = log
            self._err = err

        def close(self) -> None:
            self._log.append("close")
            if self._err is not None:
                raise self._err

    def boom(*_a, **_kw):
        raise ValueError("corrupt user_poses.json")

    for stop_err, close_err in (
        (None, None),
        (HandError("stop failed"), None),
        (None, LinkError("close failed")),
    ):
        events: list[str] = []
        fake_tk = types.ModuleType("tkinter")
        fake_tk.Tk = lambda _log=events: FakeRoot(_log)  # type: ignore[attr-defined]
        fake_tk.ttk = types.ModuleType("tkinter.ttk")  # type: ignore[attr-defined]

        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "tkinter", fake_tk)
            mp.setattr(app_main, "App", boom)
            with pytest.raises(ValueError, match="corrupt user_poses.json"):
                app_main.run_gui(FakeHc(events, stop_err), FakeLink(events, close_err), "init-fail")  # type: ignore[arg-type]
        assert events == ["stop", "close", "destroy"], (stop_err, close_err, events)

    # 2. Live Tk subprocess SIGINT while inline save_pose() prompt is open on energized outputs
    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    prev_probe_sigint = signal.getsignal(signal.SIGINT)
    try:
        probe_root = tk.Tk()
        probe_root.withdraw()
        probe_root.update()
        probe_root.destroy()
        del probe_root
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")
    finally:
        if prev_probe_sigint == signal.SIG_IGN:
            # Preserve inherited SIG_IGN across macOS Tk 9 TkpInit so the harness below genuinely
            # tests SIG_IGN hermeticity even when run in isolation (OPUS-R30-3).
            signal.signal(signal.SIGINT, signal.SIG_IGN)

    marker = tmp_path / "save_prompt_sigint_markers.txt"
    ready = tmp_path / "save_prompt_ready.txt"
    harness = tmp_path / "run_gui_save_prompt_sigint_harness.py"
    harness.write_text(
        _tk_subprocess_preamble(pin_sigint=True)
        + f"""
from pathlib import Path
import time

from app.client import HandClient, ManualClock, SimLink
from app import main as app_main
from cad import kinematics as K

marker = Path({str(marker)!r})
ready = Path({str(ready)!r})

class TrackedLink(SimLink):
    def request(self, line, timeout_s=None):
        res = super().request(line, timeout_s)
        if line == "X":
            with marker.open("a") as f:
                f.write("STOP_SENT\\n")
        return res

    def close(self):
        with marker.open("a") as f:
            f.write("LINK_CLOSED\\n")
        super().close()

link = TrackedLink(clock=ManualClock())
hc = HandClient(link)
hc.set_pose(K.home_pose())
hc.enable()

captured_app = []
orig_init = app_main.App.__init__

def track_init(self, *args, **kwargs):
    orig_init(self, *args, **kwargs)
    captured_app.append(self)
    def _open_inline_prompt():
        self.enable()
        self.save_pose()
        assert self._pending_save_pose is not None
        assert self._save_prompt is not None and self._save_prompt.winfo_manager() == "pack"
        ready.write_text("READY")
    self.root.after(10, _open_inline_prompt)

app_main.App.__init__ = track_init
try:
    app_main.run_gui(hc, link, "save-prompt-sigint-test")
except KeyboardInterrupt:
    with marker.open("a") as f:
        f.write(f"TEARDOWN_DONE_AT={{time.monotonic():.6f}}\\n")
        f.write("KEYBOARD_INTERRUPT\\n")
finally:
    prompt_gone = bool(
        captured_app
        and captured_app[0]._pending_save_pose is None
        and captured_app[0]._save_prompt is None
    )
    with marker.open("a") as f:
        f.write(f"PROMPT_GONE={{prompt_gone}}\\n")
        f.write(f"FINAL_ENABLED={{link.sim.enabled}},REASON={{link.sim.reason}}\\n")
"""
    )
    with subprocess.Popen(
        [sys.executable, str(harness)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            deadline = time.monotonic() + 45.0
            while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            assert ready.exists(), f"harness did not open inline save_pose prompt: rc={proc.poll()}"
            t_sigint = time.monotonic()
            os.kill(proc.pid, signal.SIGINT)
            try:
                out, err = proc.communicate(timeout=15.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                out, err = proc.communicate(timeout=5)
                pytest.fail(
                    f"run_gui() wedged on SIGINT with inline save_pose() prompt open: "
                    f"markers={marker.read_text().splitlines() if marker.exists() else []}, "
                    f"stdout={out!r}, stderr={err!r}"
                )
            elapsed = time.monotonic() - t_sigint
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    lines = marker.read_text().splitlines() if marker.exists() else []
    td_lines = [ln for ln in lines if ln.startswith("TEARDOWN_DONE_AT=")]
    assert td_lines, (lines, out, err)
    teardown_elapsed = float(td_lines[0].split("=", 1)[1]) - t_sigint
    assert teardown_elapsed < 5.0, f"SIGINT in-process teardown took {teardown_elapsed:.2f}s (expected < 5.0s)"
    assert elapsed < 10.0, f"SIGINT process exit took {elapsed:.2f}s (expected < 10.0s)"
    assert proc.returncode == 0, (proc.returncode, lines, out, err)
    assert "STOP_SENT" in lines, (lines, out, err)
    assert "LINK_CLOSED" in lines, (lines, out, err)
    assert "KEYBOARD_INTERRUPT" in lines, (lines, out, err)
    assert "PROMPT_GONE=True" in lines, (lines, out, err)
    assert "FINAL_ENABLED=False,REASON=host" in lines, (lines, out, err)
    assert "Traceback" not in err and "TclError" not in err, err

    # 3. In-process KeyboardInterrupt inside App.step() while inline save_pose() prompt is open
    from app.client import HandClient, ManualClock, SimLink
    from cad import kinematics as K

    cb_events: list[str] = []

    class PromptCbLink(SimLink):
        def request(self, line: str, timeout_s: float | None = None) -> str:
            res = super().request(line, timeout_s)
            if line == "X":
                cb_events.append("stop")
            return res

        def close(self) -> None:
            cb_events.append("close")
            super().close()

    link3 = PromptCbLink(clock=ManualClock())
    hc3 = HandClient(link3)
    hc3.set_pose(K.home_pose())
    hc3.enable()

    orig_step = app_main.App.step
    prompt_opened = False
    prompt_ticks = 0
    captured_app3: list[app_main.App] = []

    def kb_prompt_step(self) -> None:
        nonlocal prompt_opened, prompt_ticks
        orig_step(self)
        if not prompt_opened:
            prompt_opened = True
            captured_app3.append(self)
            self.enable()
            self.save_pose()
            assert self._pending_save_pose is not None
        else:
            prompt_ticks += 1
            if prompt_ticks == 2:
                raise KeyboardInterrupt

    watchdog3_fired = False
    orig_tk3 = tk.Tk

    class _WatchdogPromptTk(orig_tk3):
        def mainloop(self, n: int = 0) -> None:
            def _on_timeout() -> None:
                nonlocal watchdog3_fired
                watchdog3_fired = True
                self.quit()

            self.after(2500, _on_timeout)
            return super().mainloop(n)

    with monkeypatch.context() as mp:
        mp.setattr(app_main.App, "step", kb_prompt_step)
        mp.setattr(tk, "Tk", _WatchdogPromptTk)
        with pytest.raises(KeyboardInterrupt):
            app_main.run_gui(hc3, link3, "save-prompt-cb-sigint-test")

    assert not watchdog3_fired, "run_gui() mainloop wedged on callback KeyboardInterrupt with save prompt open"
    assert cb_events == ["stop", "close"], cb_events
    assert not link3.sim.enabled and link3.sim.reason == "host"
    assert captured_app3 and captured_app3[0]._pending_save_pose is None and captured_app3[0]._save_prompt is None


def test_r21_opus_r20_1_save_pose_closing_and_tclerror_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """OPUS-R20-1 / NEON-R26-1: pin all branches of non-modal App.save_pose() / commit_save_pose()
    closing and TclError teardown guards:
    - closing already True before save_pose() or becoming True before commit_save_pose() -> returns cleanly without saving;
    - widget raising tk.TclError while closing is True (or flips True during teardown) -> caught without saving;
    - widget raising tk.TclError while closing is False -> re-raised without saving;
    - normal non-closing save -> persists pose and refreshes list."""
    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)

    from app import main as app_main
    from app.poses import PoseStore
    from cad import kinematics as K

    refreshes = 0

    class _FakeVar:
        def __init__(self, value: str = "") -> None:
            self.value = value

        def set(self, val: str) -> None:
            self.value = val

        def get(self) -> str:
            return self.value

    class _FakePrompt:
        def __init__(self) -> None:
            self.packed = False

        def pack(self, **_kw) -> None:
            self.packed = True

        def pack_forget(self) -> None:
            self.packed = False

    class _FakeEntry:
        def __init__(self) -> None:
            self.focused = False

        def focus_set(self) -> None:
            self.focused = True

    def _make_app(tag: str) -> app_main.App:
        nonlocal refreshes
        refreshes = 0
        store = PoseStore(tmp_path / f"poses_{tag}.json")

        def _fake_init_ui(self, root, _tk, _ttk, _vis, _cam, _store) -> None:
            self.root = root
            self.pose = K.home_pose()
            self.store = store
            self.note = ""
            self.action_error = ""
            self.tick_error = ""
            self.camera_error = ""
            self.status = _FakeVar()
            self._save_var = _FakeVar()
            self._save_prompt = _FakePrompt()
            self._save_entry = _FakeEntry()
            self._hand_base = {n: self.pose[n] for n in app_main.teleop.hand_joints()}
            self.teleop_filter.reset(self._hand_base)

        with monkeypatch.context() as mp:
            mp.setattr(app_main.App, "_init_ui", _fake_init_ui)
            app = app_main.App(object(), None, None, store=store)  # type: ignore[arg-type]

        def _refresh() -> None:
            nonlocal refreshes
            refreshes += 1

        app.refresh_list = _refresh  # type: ignore[method-assign]
        return app

    # 1a. self.closing already True when save_pose() is called -> must NOT open prompt, save, or refresh
    app = _make_app("closing_before")
    app.closing = True
    app.save_pose()
    assert app._pending_save_pose is None
    assert not app._save_prompt.packed
    app.save_pose("already_closing")
    assert app.store.names() == []
    assert refreshes == 0

    # 1b. self.closing becomes True while inline save prompt is open before commit -> must NOT save
    app = _make_app("closing_during")
    app.save_pose()
    app._save_var.set("late")
    app.closing = True
    app.commit_save_pose()
    assert app._pending_save_pose is None
    assert app.store.names() == []
    assert refreshes == 0

    # 2a. widget raises tk.TclError during commit while self.closing is already True -> caught cleanly
    app = _make_app("tclerror_closing_true")
    app.save_pose()
    app.closing = True

    def _get_tcl_err() -> str:
        raise tk.TclError("bad window path name")

    app._save_var.get = _get_tcl_err  # type: ignore[method-assign]
    app.commit_save_pose()
    assert app.store.names() == []
    assert refreshes == 0

    # 2b. widget flips self.closing = True (teardown race) and raises tk.TclError -> caught cleanly
    app = _make_app("tclerror_teardown_race")

    def _focus_teardown_tcl_err() -> None:
        app.closing = True
        raise tk.TclError("application has been destroyed")

    app._save_entry.focus_set = _focus_teardown_tcl_err  # type: ignore[method-assign]
    app.save_pose()
    assert app._pending_save_pose is None
    assert app.store.names() == []
    assert refreshes == 0

    # 2c. commit widget flips self.closing = True (teardown race) and raises tk.TclError -> caught cleanly
    app = _make_app("tclerror_commit_teardown_race")
    app.save_pose()

    def _get_teardown_tcl_err() -> str:
        app.closing = True
        raise tk.TclError("application has been destroyed")

    app._save_var.get = _get_teardown_tcl_err  # type: ignore[method-assign]
    app.commit_save_pose()
    assert app._pending_save_pose is None
    assert app.store.names() == []
    assert refreshes == 0

    # 3. widget raises tk.TclError while self.closing is False -> MUST re-raise, nothing saved
    app = _make_app("tclerror_closing_false")
    app.closing = False

    def _focus_tcl_err() -> None:
        raise tk.TclError("bad window path name")

    app._save_entry.focus_set = _focus_tcl_err  # type: ignore[method-assign]
    with pytest.raises(tk.TclError, match="bad window path name"):
        app.save_pose()
    assert app._pending_save_pose is None
    assert app.store.names() == []
    assert refreshes == 0

    # 4. Positive control: non-closing save persists and refreshes list once
    app = _make_app("normal_save")
    app.closing = False
    app.save_pose()
    app._save_var.set("ok_pose")
    app.commit_save_pose()
    assert app.store.names() == ["ok_pose"]
    assert refreshes == 1


def test_r21_opus_r20_2_nan_rail_stops_enabled_hand_in_sim() -> None:
    """OPUS-R20-2: while the hand is enabled, a NaN rail reading counts as low for RAIL_LOW_PERIODS
    control periods and stops SimulatedHand with reason 'rail' and all outputs off (app/sim.py:235-238)."""
    hand = SimulatedHand()
    hand.begin(0)
    t = 0
    assert hand.handle("E", t) == (True, "OK E")
    assert hand.enabled and hand.oe and len(hand.pulses) == len(P.JOINTS)

    # A NaN dip shorter than RAIL_LOW_PERIODS is ridden out and resets once rail recovers
    hand.rail_v = float("nan")
    for i in range(P.RAIL_LOW_PERIODS - 1):
        t += P.CONTROL_PERIOD_MS
        hand.tick(t)
        assert hand.enabled and hand.oe and hand.low_rail == i + 1
        assert len(hand.pulses) == len(P.JOINTS)
    hand.rail_v = P.SERVO_BUS_V
    t += P.CONTROL_PERIOD_MS
    hand.tick(t)
    assert hand.enabled and hand.oe and hand.low_rail == 0

    # Refresh command timer so timeout cannot mask the rail stop
    assert hand.handle("H", t) == (True, "OK H")

    # Sustained NaN for RAIL_LOW_PERIODS ticks stops the enabled hand with reason 'rail'
    hand.rail_v = float("nan")
    for i in range(P.RAIL_LOW_PERIODS - 1):
        t += P.CONTROL_PERIOD_MS
        hand.tick(t)
        assert hand.enabled and hand.oe and hand.low_rail == i + 1
        assert len(hand.pulses) == len(P.JOINTS)
        ok, reply = hand.handle("Q", t)
        assert ok and reply is not None and reply.startswith("Q 1 none "), reply

    t += P.CONTROL_PERIOD_MS
    hand.tick(t)
    assert not hand.enabled and hand.reason == "rail" and not hand.oe
    assert hand.pulses == {}
    ok, reply = hand.handle("Q", t)
    assert ok and reply is not None and reply.startswith("Q 0 rail "), reply

    # Restoring rail voltage does not auto-re-enable; E still requires a fresh P
    hand.rail_v = P.SERVO_BUS_V
    t += P.CONTROL_PERIOD_MS
    hand.tick(t)
    assert not hand.enabled and hand.reason == "rail" and not hand.oe and hand.pulses == {}
    assert hand.handle("E", t) == (False, "ERR send P first: after a stop E needs a new pose")


def test_r20_carbon_r19_2_v_sync_tag_64_char_cap_parity_and_gen_config_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CARBON-R19-2: V <seq> sync tag must be capped to 1..64 ASCII alphanumeric characters
    in both controller.cpp and app/sim.py, documented in docs/wiring.md, and reflected in
    gen_config.py min_line_len (V + 64 chars = 66) and v_reply_len (+ 64 chars) so validated
    configs never silently truncate C++ replies or break SerialLink dirty-TX resync."""
    from dataclasses import replace

    from app import sim
    from cad import parameters as P
    from firmware import gen_config

    assert sim.SYNC_TAG_MAX_LEN == 64
    assert gen_config._SYNC_TAG_MAX_LEN == 64

    # 1. SimulatedHand 1..64 char boundary & read-only timeout behavior
    hand = sim.SimulatedHand()
    hand.begin(0)
    assert hand.handle("E", 0) == (True, "OK E")
    tag64 = "Ab09" * 16
    tag65 = tag64 + "Z"
    assert len(tag64) == 64 and len(tag65) == 65
    assert hand.handle("V a", 10) == (True, f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} a")
    assert hand.handle(f"V {tag64}", 10) == (True, f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} {tag64}")
    assert hand.handle(f"V {tag65}", 10) == (False, "ERR unknown command or wrong arguments")
    assert hand.handle("V " + "B" * 200, 10) == (False, "ERR unknown command or wrong arguments")
    # V <seq> must remain read-only (does not feed COMMAND_TIMEOUT_MS)
    hand.handle(f"V {tag64}", 250)
    hand.tick(P.COMMAND_TIMEOUT_MS + 10)
    assert not hand.enabled and hand.reason == "timeout"

    # 2. gen_config lower bounds on 1-joint config:
    #    min_line_len >= 2 + 64 = 66; v_reply_len = len("V hand1 0.1.0") + 1 + 64 = 78 -> min_reply_len >= 79
    one_joint = (replace(P.JOINTS[0], name="a", lo=0.0, hi=1.0, home=0.0, ratio=1.0, cross=0.0, cross_from=""),)
    with monkeypatch.context() as mp:
        mp.setattr(P, "JOINTS", one_joint)
        mp.setattr(P, "REPLY_MAX_LEN", 79)
        for bad_line in (15, 22, 65):
            mp.setattr(P, "LINE_MAX_LEN", bad_line)
            with pytest.raises(ValueError, match="LINE_MAX_LEN"):
                gen_config.render()
        mp.setattr(P, "LINE_MAX_LEN", 66)
        mp.setattr(P, "REPLY_MAX_LEN", 78)
        with pytest.raises(ValueError, match="REPLY_MAX_LEN"):
            gen_config.render()
        mp.setattr(P, "REPLY_MAX_LEN", 79)
        cfg_one_min = gen_config.render()

    # Config B from Carbon's probe: 18 joints, LINE_MAX_LEN=2048, REPLY_MAX_LEN=1536
    with monkeypatch.context() as mp:
        mp.setattr(P, "LINE_MAX_LEN", 2048)
        mp.setattr(P, "REPLY_MAX_LEN", 1536)
        cfg_max_line = gen_config.render()

    # 3. Compile both generated config.h files with host C++ and assert exact parity & zero truncation
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    assert cxx, "host C++ compiler required"
    for tag, cfg_text, check_code in (
        (
            "one_joint_min",
            cfg_one_min,
            r"""
            static_assert(hand1::SYNC_TAG_MAX_LEN == 64, "64-char sync tag cap");
            static_assert(LINE_MAX_LEN == 66, "min_line_len for V + 64");
            static_assert(REPLY_MAX_LEN == 79, "min_reply_len for V + 64 + NUL");
            std::string tag64(64, 'A');
            std::string cmd64 = "V " + tag64;
            std::string want64 = std::string("V " HAND1_NAME " " HAND1_VERSION " ") + tag64;
            char small_buf[REPLY_MAX_LEN], big_buf[2048];
            CHECK(c.handle(cmd64.c_str(), 0, small_buf, sizeof small_buf));
            CHECK(c.handle(cmd64.c_str(), 0, big_buf, sizeof big_buf));
            CHECK(std::strcmp(small_buf, big_buf) == 0);
            CHECK(std::strcmp(small_buf, want64.c_str()) == 0);
            CHECK(std::strlen(small_buf) == 78);
            // 16-byte SerialLink session-10 resync command fits inside LINE_MAX_LEN=66
            CHECK(c.handle("V 10995116290105", 0, small_buf, sizeof small_buf));
            CHECK(std::strcmp(small_buf, "V " HAND1_NAME " " HAND1_VERSION " 10995116290105") == 0);
            """,
        ),
        (
            "max_line_2048",
            cfg_max_line,
            r"""
            std::string tag64(64, 'B');
            std::string tag65(65, 'B');
            std::string tag1600(1600, 'B');
            std::string want64 = std::string("V " HAND1_NAME " " HAND1_VERSION " ") + tag64;
            char small_buf[REPLY_MAX_LEN], big_buf[4096];
            CHECK(c.handle(("V " + tag64).c_str(), 0, small_buf, sizeof small_buf));
            CHECK(std::strcmp(small_buf, want64.c_str()) == 0);
            CHECK(!c.handle(("V " + tag65).c_str(), 0, small_buf, sizeof small_buf));
            CHECK(std::strcmp(small_buf, "ERR unknown command or wrong arguments") == 0);
            CHECK(!c.handle(("V " + tag1600).c_str(), 0, small_buf, sizeof small_buf));
            CHECK(!c.handle(("V " + tag1600).c_str(), 0, big_buf, sizeof big_buf));
            CHECK(std::strcmp(small_buf, big_buf) == 0);
            CHECK(std::strcmp(small_buf, "ERR unknown command or wrong arguments") == 0);
            """,
        ),
    ):
        case_dir = tmp_path / tag
        case_dir.mkdir()
        shutil.copytree(FW / "src", case_dir / "src")
        (case_dir / "config.h").write_text(cfg_text)
        driver = case_dir / "driver.cpp"
        exe = case_dir / "driver"
        driver.write_text(
            r"""
#include <cstdio>
#include <cstring>
#include <string>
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
#define CHECK(cond) do { if (!(cond)) { ++failures; std::printf("FAIL %d: %s\n", __LINE__, #cond); } } while (0)

int main() {
  FakeOut out;
  hand1::Controller c(out);
  c.begin(nullptr, 0);
"""
            + check_code
            + r"""
  return failures ? 1 : 0;
}
"""
        )
        build = subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(case_dir),
                str(case_dir / "src" / "controller.cpp"),
                str(case_dir / "src" / "kinematics.cpp"),
                str(driver),
                "-o",
                str(exe),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert build.returncode == 0, build.stderr
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        assert run.returncode == 0, run.stdout + run.stderr

    # 4. SimulatedHand matches Config B (LINE_MAX_LEN=2048) on 1600-char tag
    with monkeypatch.context() as mp:
        mp.setattr(P, "LINE_MAX_LEN", 2048)
        sh = sim.SimulatedHand()
        sh.begin(0)
        assert sh.handle("V " + "B" * 1600, 0) == (False, "ERR unknown command or wrong arguments")

    # 5. SerialLink dirty-TX resync succeeds on gen_config-validated 1-joint LINE_MAX_LEN=66 at session 10
    with monkeypatch.context() as mp:
        mp.setattr(P, "JOINTS", one_joint)
        mp.setattr(P, "LINE_MAX_LEN", 66)
        mp.setattr(P, "REPLY_MAX_LEN", 79)
        gen_config._validate()
        sim_one = sim.SimulatedHand()
        sim_one.begin(0)

        class _SimPort:
            timeout = 0.05

            def __init__(self) -> None:
                self._rx = bytearray()

            def reset_input_buffer(self) -> None:
                self._rx.clear()

            def reset_output_buffer(self) -> None:
                pass

            def write(self, data: bytes) -> int:
                for raw_line in data.split(b"\n")[:-1]:
                    _ok, reply = sim_one.handle(raw_line.decode("latin1"), 0)
                    if reply is not None:
                        self._rx.extend((reply + "\r\n").encode("ascii"))
                return len(data)

            def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
                nl = self._rx.find(b"\n")
                if nl < 0:
                    return b""
                out = bytes(self._rx[: nl + 1])
                del self._rx[: nl + 1]
                return out

        lk = _make_serial_link(_SimPort(), timeout_s=0.05, dirty_tx=True, sync_seq=(10 << 40) | 12345)
        assert lk.request("H") == "OK H"

    # 6. docs/wiring.md documents the 1-64 char cap on V <seq>
    wiring_v = [ln for ln in (ROOT / "docs" / "wiring.md").read_text().splitlines() if ln.startswith("| `V` |")]
    assert len(wiring_v) == 1
    assert "1–64" in wiring_v[0] or "1-64" in wiring_v[0], wiring_v[0]


def test_r22_opus_r21_1_cli_startup_errors_and_sync_timeout_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """OPUS-R21-1: CLI startup link/hand errors must exit with code 1 and a clean single-line
    error message (zero Python traceback) naming the port and an actionable hint, while direct
    calls to app.main.main() preserve their LinkError/HandError raising contract."""
    import os
    import runpy
    import sys

    import serial

    from app import client
    from app import main as app_main

    # 1. Subprocess (python -m app.main) on nonexistent port: exit 1, 1-line stderr, no traceback
    bad_port = "/dev/nonexistent-hand1-port"
    res_missing = subprocess.run(
        [sys.executable, "-m", "app.main", "--port", bad_port],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert res_missing.returncode == 1, (res_missing.returncode, res_missing.stderr)
    assert "Traceback" not in res_missing.stderr, res_missing.stderr
    missing_lines = [ln for ln in res_missing.stderr.splitlines() if ln.strip()]
    assert len(missing_lines) == 1, res_missing.stderr
    assert missing_lines[0].startswith(f"{P.FIRMWARE_NAME}: error:"), missing_lines[0]
    assert bad_port in missing_lines[0], missing_lines[0]

    # 2. Subprocess (python app/main.py) on silent PTY slave (wrong device / unflashed Pico):
    #    exit 1, 1-line stderr, no traceback, names slave port + firmware + actionable hint, no jargon
    if hasattr(os, "openpty"):
        master_fd, slave_fd = os.openpty()
        try:
            slave_path = os.ttyname(slave_fd)
            res_silent = subprocess.run(
                [sys.executable, str(ROOT / "app" / "main.py"), "--port", slave_path],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=90,
            )
        finally:
            os.close(master_fd)
            os.close(slave_fd)
        assert res_silent.returncode == 1, (res_silent.returncode, res_silent.stderr)
        assert "Traceback" not in res_silent.stderr, res_silent.stderr
        silent_lines = [ln for ln in res_silent.stderr.splitlines() if ln.strip()]
        assert len(silent_lines) == 1, res_silent.stderr
        assert silent_lines[0].startswith(f"{P.FIRMWARE_NAME}: error:"), silent_lines[0]
        assert slave_path in silent_lines[0], silent_lines[0]
        assert P.FIRMWARE_NAME in silent_lines[0], silent_lines[0]
        assert "no reply" in silent_lines[0].lower(), silent_lines[0]
        assert "dirty-TX" not in silent_lines[0], silent_lines[0]
        assert "pico" in silent_lines[0].lower() and "flashed" in silent_lines[0].lower(), silent_lines[0]

    # 3. In-process __main__ via runpy on check_limits() HandError: exit 1, 1-line stderr, port closed
    closed: list[bool] = []

    class _MismatchLink:
        def __init__(self, _port: str) -> None:
            pass

        def close(self) -> None:
            closed.append(True)

    mismatch_msg = "index_mcp_abd: hand reports (0.0, 15.0, 0.0), parameters say (-15.0, 15.0, 0.0)"
    with monkeypatch.context() as mp:
        mp.setattr(client, "SerialLink", _MismatchLink)
        mp.setattr(
            client.HandClient,
            "check_limits",
            lambda _self: (_ for _ in ()).throw(client.HandError(mismatch_msg)),
        )
        mp.setattr(sys, "argv", ["app/main.py", "--port", "/dev/cu.usbmodem_mismatch"])
        capsys.readouterr()
        with pytest.raises(SystemExit) as ei:
            runpy.run_path(str(ROOT / "app" / "main.py"), run_name="__main__")
    assert ei.value.code == 1
    assert closed == [True]
    err_mismatch = capsys.readouterr().err
    assert "Traceback" not in err_mismatch, err_mismatch
    mismatch_lines = [ln for ln in err_mismatch.splitlines() if ln.strip()]
    assert len(mismatch_lines) == 1, err_mismatch
    assert mismatch_lines[0] == f"{P.FIRMWARE_NAME}: error: {mismatch_msg}"

    # 4. SerialLink._flush_dirty_tx message details: stored port, ser.port fallback, no-port fallback, dynamic FIRMWARE_NAME
    class _SilentSer:
        def __init__(self, port: str | None = None, *_a, timeout: float = 0.05, **_kw) -> None:
            if port is not None:
                self.port = port
            self.timeout = timeout

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            return b""

        def close(self) -> None:
            pass

    with monkeypatch.context() as mp:
        mp.setattr(serial, "Serial", _SilentSer)
        mp.setattr("time.sleep", lambda _s: None)
        lk = client.SerialLink("/dev/cu.usbmodem_silent", timeout_s=0.05)
        try:
            with pytest.raises(client.LinkError) as ei_link:
                lk.request("L")
        finally:
            lk.close()
    msg_open = str(ei_link.value)
    assert "/dev/cu.usbmodem_silent" in msg_open
    assert P.FIRMWARE_NAME in msg_open
    assert "0.05 s" in msg_open
    assert "no reply" in msg_open.lower()
    assert "dirty-TX" not in msg_open

    # Bare port mock (no _port_name, no ser.port): clean message without "None"
    lk_bare = _make_serial_link(_SilentSer(port=None), timeout_s=0.05, dirty_tx=True, sync_seq=0, port_name=None)
    with pytest.raises(client.LinkError) as ei_bare:
        lk_bare.request("H")
    msg_bare = str(ei_bare.value)
    assert "None" not in msg_bare
    assert P.FIRMWARE_NAME in msg_bare
    assert "no reply" in msg_bare.lower()

    # ser.port fallback + dynamic P.FIRMWARE_NAME
    with monkeypatch.context() as mp:
        mp.setattr(P, "FIRMWARE_NAME", "hand2")
        lk_ser_port = _make_serial_link(
            _SilentSer(port="/dev/cu.usbmodem_alt"), timeout_s=0.05, dirty_tx=True, sync_seq=0, port_name=None
        )
        with pytest.raises(client.LinkError) as ei_alt:
            lk_ser_port.request("H")
    msg_alt = str(ei_alt.value)
    assert "/dev/cu.usbmodem_alt" in msg_alt
    assert "hand2" in msg_alt

    # 5. Direct programmatic call to app.main.main() still raises LinkError unchanged
    with pytest.raises(client.LinkError, match=bad_port):
        app_main.main(["--port", bad_port])


def test_r23_opus_r22_1_cli_startup_pose_and_tk_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """OPUS-R22-1: PoseStore load OSError must raise a path-tagged ValueError with a 'fix or delete'
    hint (preserving FileNotFoundError -> empty dict), and app/main.py __main__ must format startup
    pose/display/OS/runtime errors as a single 'hand1: error: ...' stderr line with rc=1 and zero
    Python traceback while direct calls to app.main.main() keep raising."""
    import os
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)

    from app import main as app_main
    from app import poses

    # 1. PoseStore unit contract: missing file & broken symlink -> empty dict; corrupt/dir/OSError -> PoseFileError(ValueError)
    assert issubclass(poses.PoseFileError, ValueError)
    assert poses.PoseStore(tmp_path / "does_not_exist" / "user_poses.json").names() == []
    broken_link = tmp_path / "broken_poses.json"
    broken_link.symlink_to(tmp_path / "nonexistent_target.json")
    assert poses.PoseStore(broken_link).names() == []

    missing_presets = tmp_path / "missing_presets.json"
    with pytest.raises(poses.PoseFileError) as ei_missing_presets:
        poses.load_presets(missing_presets)
    assert str(missing_presets) in str(ei_missing_presets.value)

    corrupt_unit = tmp_path / "unit_corrupt.json"
    corrupt_unit.write_text('{"wave": [1, ')
    with pytest.raises(poses.PoseFileError, match="fix or delete") as ei_corrupt:
        poses.PoseStore(corrupt_unit)
    assert str(corrupt_unit) in str(ei_corrupt.value)

    dir_unit = tmp_path / "unit_dir_poses.json"
    dir_unit.mkdir()
    with pytest.raises(poses.PoseFileError, match="fix or delete") as ei_dir:
        poses.PoseStore(dir_unit)
    assert str(dir_unit) in str(ei_dir.value)
    assert "directory" in str(ei_dir.value)

    # Synthetic OSError on read_text works even when running as root
    fake_unreadable = tmp_path / "unit_io_err.json"
    fake_unreadable.write_text("{}")
    with monkeypatch.context() as mp:
        orig_read_text = Path.read_text

        def _fail_read_text(self: Path, *args, **kwargs) -> str:
            if self == fake_unreadable:
                raise PermissionError(13, "Permission denied", str(self))
            return orig_read_text(self, *args, **kwargs)

        mp.setattr(Path, "read_text", _fail_read_text)
        with pytest.raises(poses.PoseFileError, match="fix or delete") as ei_io:
            poses.PoseStore(fake_unreadable)
    assert str(fake_unreadable) in str(ei_io.value)

    can_test_chmod = hasattr(os, "geteuid") and os.geteuid() != 0
    if can_test_chmod:
        chmod_unit = tmp_path / "unit_chmod000.json"
        chmod_unit.write_text("{}")
        chmod_unit.chmod(0o000)
        try:
            with pytest.raises(poses.PoseFileError, match="fix or delete") as ei_perm:
                poses.PoseStore(chmod_unit)
            assert str(chmod_unit) in str(ei_perm.value)
        finally:
            chmod_unit.chmod(0o600)

        locked_parent = tmp_path / "locked_parent"
        locked_parent.mkdir()
        locked_child = locked_parent / "user_poses.json"
        locked_child.write_text("{}")
        locked_parent.chmod(0o000)
        try:
            with pytest.raises(poses.PoseFileError, match="fix or delete") as ei_parent:
                poses.PoseStore(locked_child)
            assert str(locked_child) in str(ei_parent.value)
        finally:
            locked_parent.chmod(0o700)

    # Detect whether real Tk display is available on this host; use real tk.Tk() when available
    # so pose-file subprocess tests hit the real run_gui -> tk.Tk() -> App() -> PoseStore() path.
    has_display = False
    try:
        probe_root = tk.Tk()
        probe_root.destroy()
        del probe_root
        has_display = True
    except tk.TclError:
        has_display = False

    def _run_cli_subprocess(setup_code: str, *extra_args: str) -> subprocess.CompletedProcess[str]:
        wrapper = (
            "import runpy, sys\n"
            "root, main_path = sys.argv[1], sys.argv[2]\n"
            "sys.path.insert(0, root)\n"
            f"{setup_code}\n"
            "sys.argv = [main_path, *sys.argv[3:]]\n"
            "runpy.run_path(main_path, run_name='__main__')\n"
        )
        return subprocess.run(
            [sys.executable, "-c", wrapper, str(ROOT), str(ROOT / "app" / "main.py"), *extra_args],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=90,
        )

    def _assert_single_cli_error(res: subprocess.CompletedProcess[str]) -> str:
        assert res.returncode == 1, (res.returncode, res.stdout, res.stderr)
        assert "Traceback" not in res.stderr, res.stderr
        lines = [ln for ln in res.stderr.splitlines() if ln.strip()]
        assert len(lines) == 1, res.stderr
        assert lines[0].startswith(f"{P.FIRMWARE_NAME}: error:"), lines[0]
        return lines[0]

    fake_tk_fallback = (
        "from tests.conftest import install_macos_background_tk\n"
        "install_macos_background_tk()\n"
        if has_display
        else (
            "import types\n"
            "class _StubRoot:\n"
            "    def title(self, _t): pass\n"
            "    def protocol(self, *_a): pass\n"
            "    def mainloop(self): pass\n"
            "    def destroy(self): pass\n"
            "import tkinter as _tk\n"
            "_tk.Tk = _StubRoot\n"
        )
    )

    # 2a. Subprocess case 1: corrupt user_poses.json
    corrupt_path = tmp_path / "sub_corrupt" / "user_poses.json"
    corrupt_path.parent.mkdir(parents=True)
    corrupt_path.write_text('{"bad": [1, ')
    res_corrupt = _run_cli_subprocess(
        f"{fake_tk_fallback}"
        "from pathlib import Path\n"
        "import app.poses as _poses\n"
        f"_poses.PoseStore.__init__.__defaults__ = (Path({str(corrupt_path)!r}),)\n"
    )
    line_corrupt = _assert_single_cli_error(res_corrupt)
    assert str(corrupt_path) in line_corrupt, line_corrupt
    assert "fix or delete" in line_corrupt, line_corrupt

    # 2b. Subprocess case 2: unreadable chmod 000 user_poses.json
    if can_test_chmod:
        unreadable_path = tmp_path / "sub_chmod000" / "user_poses.json"
        unreadable_path.parent.mkdir(parents=True)
        unreadable_path.write_text("{}")
        unreadable_path.chmod(0o000)
        try:
            res_unreadable = _run_cli_subprocess(
                f"{fake_tk_fallback}"
                "from pathlib import Path\n"
                "import app.poses as _poses\n"
                f"_poses.PoseStore.__init__.__defaults__ = (Path({str(unreadable_path)!r}),)\n"
            )
        finally:
            unreadable_path.chmod(0o600)
        line_unreadable = _assert_single_cli_error(res_unreadable)
        assert str(unreadable_path) in line_unreadable, line_unreadable
        assert "fix or delete" in line_unreadable, line_unreadable

    # 2c. Subprocess case 3: directory at user_poses.json path
    dir_path = tmp_path / "sub_dir" / "user_poses.json"
    dir_path.mkdir(parents=True)
    res_dir = _run_cli_subprocess(
        f"{fake_tk_fallback}"
        "from pathlib import Path\n"
        "import app.poses as _poses\n"
        f"_poses.PoseStore.__init__.__defaults__ = (Path({str(dir_path)!r}),)\n"
    )
    line_dir = _assert_single_cli_error(res_dir)
    assert str(dir_path) in line_dir, line_dir
    assert "directory" in line_dir, line_dir
    assert "fix or delete" in line_dir, line_dir

    # 2d. Subprocess case 4: tk.TclError from tk.Tk() (both single-line and multi-line TclError)
    res_tk = _run_cli_subprocess(
        "import tkinter as _tk\n"
        "def _no_display(*_a, **_kw):\n"
        "    raise _tk.TclError('no display name and no $DISPLAY environment variable')\n"
        "_tk.Tk = _no_display\n"
    )
    line_tk = _assert_single_cli_error(res_tk)
    assert "no display name" in line_tk, line_tk
    assert "--test-mode" in line_tk, line_tk

    res_tk_multi = _run_cli_subprocess(
        "import tkinter as _tk\n"
        "def _no_display_multi(*_a, **_kw):\n"
        "    raise _tk.TclError('couldn\\'t connect to display :0\\ncheck $DISPLAY')\n"
        "_tk.Tk = _no_display_multi\n"
    )
    line_tk_multi = _assert_single_cli_error(res_tk_multi)
    assert "couldn't connect to display :0" in line_tk_multi, line_tk_multi
    assert "--test-mode" in line_tk_multi, line_tk_multi

    # 3. Subprocess __main__ still catches OSError/RuntimeError cleanly even when tkinter is unavailable
    res_no_tk = _run_cli_subprocess(
        "sys.modules['tkinter'] = None\n"
        "sys.modules['_tkinter'] = None\n"
        "import app.poses as _poses\n"
        "def _boom(*_a, **_kw):\n"
        "    raise RuntimeError('startup boom without tk')\n"
        "_poses.load_presets = _boom\n",
        "--test-mode",
        "--frames",
        "1",
    )
    line_no_tk = _assert_single_cli_error(res_no_tk)
    assert "startup boom without tk" in line_no_tk, line_no_tk

    # 4. Direct programmatic calls to app.main.main() still raise (never sys.exit)
    with monkeypatch.context() as mp:
        mp.setattr(tk, "Tk", lambda *_a, **_kw: (_ for _ in ()).throw(tk.TclError("no display")))
        with pytest.raises(tk.TclError, match="no display"):
            app_main.main([])

    with monkeypatch.context() as mp:
        if not has_display:
            class _DirectStubRoot:
                def title(self, _t: str) -> None:
                    pass

                def protocol(self, *_a) -> None:
                    pass

                def mainloop(self) -> None:
                    pass

                def destroy(self) -> None:
                    pass

            mp.setattr(tk, "Tk", _DirectStubRoot)
        mp.setattr(poses.PoseStore.__init__, "__defaults__", (corrupt_path,))
        with pytest.raises(ValueError, match="fix or delete"):
            app_main.main([])


def test_r24_opus_r23_1_cli_no_tkinter_gui_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """OPUS-R23-1: on a Python without tkinter/_tkinter, launching the GUI path via __main__ must print a single
    'hand1: error: ...' stderr line mentioning --test-mode with rc=1 and zero traceback, while direct main([])
    calls raise RuntimeError with the same hint."""
    import sys

    from app import main as app_main

    for blocked in ("_tkinter", "tkinter"):
        wrapper = (
            "import runpy, sys\n"
            "root, main_path, mod = sys.argv[1], sys.argv[2], sys.argv[3]\n"
            "sys.path.insert(0, root)\n"
            "sys.modules[mod] = None\n"
            "sys.argv = [main_path]\n"
            "runpy.run_path(main_path, run_name='__main__')\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", wrapper, str(ROOT), str(ROOT / "app" / "main.py"), blocked],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert res.returncode == 1, (blocked, res.returncode, res.stdout, res.stderr)
        assert "Traceback" not in res.stderr, (blocked, res.stderr)
        lines = [ln for ln in res.stderr.splitlines() if ln.strip()]
        assert len(lines) == 1, (blocked, res.stderr)
        assert lines[0].startswith(f"{P.FIRMWARE_NAME}: error:"), lines[0]
        assert "--test-mode" in lines[0], lines[0]

        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, blocked, None)
            if blocked == "_tkinter":
                mp.delitem(sys.modules, "tkinter", raising=False)
            with pytest.raises(RuntimeError, match="--test-mode"):
                app_main.main([])


def test_r24_neon_r23_1_and_3_simlink_single_clock_read_and_test_mode_presets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NEON-R23-1 & NEON-R23-3: SimLink.request() must sample clock() once across poll() and handle() so
    synthetic ticks never land behind sim.last_cmd and underflow uint32 timeout math; run_test_mode() must
    load presets once and return ok=False with an error instead of uncaught KeyError when 'fist' is absent."""
    from app import main as app_main
    from app.client import HandClient, SimLink
    from cad import kinematics as K

    # 1. Deterministic stepping-clock probe (NEON-R23-1): clock advances across the 10 ms tick boundary
    # between successive reads. With a single clock read in request(), poll(now) catches up to now before
    # handle(line, now) stamps last_cmd, so the next poll() never ticks behind last_cmd.
    for seq in ([0, 9, 11, 20, 20, 20, 20], [0, 11, 20, 20, 20]):
        times = iter(seq)
        link = SimLink(clock=lambda it=times: next(it))
        hc = HandClient(link)
        hc.enable()
        assert link.sim.enabled and link.sim.reason == "none"
        hc.heartbeat()
        assert link.sim.enabled and link.sim.reason == "none" and link.sim.oe

    # App.step()-style pattern: poll -> request -> poll across boundary
    times2 = iter([0, 9, 11, 60, 60])
    link2 = SimLink(clock=lambda: next(times2))
    hc2 = HandClient(link2)
    link2.poll()
    hc2.enable()
    link2.poll()
    assert link2.sim.enabled and link2.sim.reason == "none" and link2.sim.oe

    # 2. run_test_mode() loads presets once and reports missing 'fist' cleanly in report["error"] (NEON-R23-3).
    calls = 0
    orig_load = app_main.load_presets

    def _counting_load():
        nonlocal calls
        calls += 1
        return orig_load()

    monkeypatch.setattr(app_main, "load_presets", _counting_load)
    ok_report = app_main.run_test_mode(frames=1, seed=0)
    assert ok_report["ok"] is True
    assert calls == 1, f"expected single load_presets() call, got {calls}"

    monkeypatch.setattr(app_main, "load_presets", lambda: {"open": dict(K.HOME)})
    bad_report = app_main.run_test_mode(frames=1, seed=0)
    assert bad_report["ok"] is False
    assert "fist" in bad_report.get("error", "")


def test_r24_carbon_r23_1_zero_tk_cycles_timer_cancel_and_off_thread_safety(tmp_path: Path) -> None:
    """CARBON-R23-1, NEON-R24-1/2, CARBON-R24-1, OPUS-R24-1: App.close(), App.__init__(),
    App.save_pose(), and run_gui() must cancel after() timers, clear all App->Tk and exception
    traceback frame references on the creator thread, and break closure cycles so zero
    Tk/Misc/Variable/TkappObject objects survive normal or exceptional exits and off-thread
    traceback drops / GC / slow camera teardown never trigger Tcl_Panic SIGTRAP."""
    import gc
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    _tkinter = pytest.importorskip("_tkinter", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    from app import main as app_main
    from app import poses as poses_mod
    from app.client import HandClient, ManualClock, SimLink
    from app.poses import PoseStore
    from cad import kinematics as K

    # Note: _tkinter.TkappType is not GC-tracked (gc.is_tracked(root.tk) is False), so _live_tk_count()
    # tracks GC-visible Tk widgets/variables while _assert_tb_has_no_tk() and the subprocess off-thread
    # traceback-drop tests below directly prove TkappObject drops to refcount 0 on the creator thread.
    def _live_tk_count() -> int:
        return sum(1 for o in gc.get_objects() if isinstance(o, (tk.Misc, tk.Variable)))

    def _assert_tb_has_no_tkapp(exc: BaseException) -> None:
        """Assert that no live _tkinter.TkappType (or Variable/widget still attached to a
        TkappType) is reachable from *exc*'s traceback chain."""
        seen: set[int] = set()
        queue: list[object] = [exc]
        while queue:
            obj = queue.pop()
            oid = id(obj)
            if oid in seen:
                continue
            seen.add(oid)
            assert not isinstance(obj, _tkinter.TkappType), "traceback retained live TkappObject"
            if isinstance(obj, tk.Variable):
                assert getattr(obj, "_tk", None) is None, f"retained live Variable._tk on {type(obj).__name__}"
            if isinstance(obj, tk.Misc):
                assert not app_main._is_live_tkapp(getattr(obj, "tk", None)), f"retained live Misc.tk on {type(obj).__name__}"
            if isinstance(obj, app_main.App):
                assert obj.root is None and obj.vars == {}, "retained App with live Tk refs"
            if isinstance(obj, type):
                continue
            for ref in gc.get_referents(obj):
                if not isinstance(ref, type):
                    queue.append(ref)

    gc.collect()
    assert _live_tk_count() == 0

    was_gc_enabled = gc.isenabled()
    gc.disable()
    try:
        # (a1) App.close() breaks all App -> Tkapp/widget/variable references deterministically with gc disabled
        def _app_session() -> app_main.App:
            r = tk.Tk()
            r.withdraw()
            lk = SimLink(clock=ManualClock())
            app = app_main.App(r, HandClient(lk), lk, store=PoseStore(tmp_path / "p_cycle.json"))
            app.apply(app.presets["fist"])
            app.enable()
            app.tick()
            app.close()
            return app

        closed_app = _app_session()
        assert _live_tk_count() == 0, "App.close() left Tk objects alive without cyclic GC"
        assert closed_app.root is None
        assert closed_app.vars == {}
        assert closed_app.view is None
        assert closed_app.status is None
        assert closed_app.canvas is None
        assert closed_app.listbox is None
        assert closed_app.estimate_label is None
        # Post-close method calls remain safely guarded
        closed_app.tick()
        closed_app.apply(K.home_pose())
        closed_app.redraw()
        closed_app.refresh_list()
        assert closed_app.selected() is None
        closed_app.save_pose()
        del closed_app

        # (a2) run_gui() normal exit, KeyboardInterrupt exits, App.__init__ failures (before & after widgets),
        # and non-closing App.save_pose() TclError all leave 0 Tk/TkappType references even while caught exc stays live
        orig_tk = tk.Tk

        class _AutoQuitTk(orig_tk):
            def mainloop(self, n: int = 0) -> None:
                self.withdraw()
                self.after(20, self.quit)
                return super().mainloop(n)

        class _InterruptTk(orig_tk):
            def mainloop(self, n: int = 0) -> None:
                self.withdraw()
                raise KeyboardInterrupt

        cb_watchdog_fired = [False]

        class _CallbackInterruptTk(orig_tk):
            def mainloop(self, n: int = 0) -> None:
                self.withdraw()
                def _on_timeout() -> None:
                    cb_watchdog_fired[0] = True
                    self.quit()

                self.after(20, lambda: self.report_callback_exception(KeyboardInterrupt, KeyboardInterrupt(), None))
                self.after(2000, _on_timeout)
                return super().mainloop(n)

        def _run_gui_normal() -> None:
            tk.Tk = _AutoQuitTk
            try:
                lk = SimLink(clock=ManualClock())
                assert app_main.run_gui(HandClient(lk), lk, "hand1-cycle") == 0
            finally:
                tk.Tk = orig_tk

        _run_gui_normal()
        assert _live_tk_count() == 0, "run_gui() normal exit leaked Tk objects into cyclic GC"

        def _run_gui_interrupt(tk_cls) -> BaseException:
            tk.Tk = tk_cls
            try:
                lk = SimLink(clock=ManualClock())
                try:
                    app_main.run_gui(HandClient(lk), lk, "hand1-kb")
                except KeyboardInterrupt as exc:
                    return exc
            finally:
                tk.Tk = orig_tk
            raise AssertionError("expected KeyboardInterrupt")

        for tk_cls in (_InterruptTk, _CallbackInterruptTk):
            caught_kb = _run_gui_interrupt(tk_cls)
            _assert_tb_has_no_tkapp(caught_kb)
            assert _live_tk_count() == 0, f"{tk_cls.__name__} KeyboardInterrupt leaked Tk objects"
            del caught_kb
        assert not cb_watchdog_fired[0], "_CallbackInterruptTk mainloop wedged (r.quit() missing?)"

        corrupt_poses = tmp_path / "corrupt_init_poses.json"
        corrupt_poses.write_text("{bad")
        orig_defaults = poses_mod.PoseStore.__init__.__defaults__

        def _run_gui_init_fail_before_widgets() -> BaseException:
            poses_mod.PoseStore.__init__.__defaults__ = (corrupt_poses,)
            try:
                lk = SimLink(clock=ManualClock())
                try:
                    app_main.run_gui(HandClient(lk), lk, "hand1-init-fail")
                except poses_mod.PoseFileError as exc:
                    return exc
            finally:
                poses_mod.PoseStore.__init__.__defaults__ = orig_defaults
            raise AssertionError("expected PoseFileError")

        caught_early = _run_gui_init_fail_before_widgets()
        _assert_tb_has_no_tkapp(caught_early)
        assert _live_tk_count() == 0, "run_gui() pre-widget App.__init__ failure leaked Tk objects"
        del caught_early

        orig_redraw = app_main.App.redraw

        def _run_gui_init_fail_after_widgets() -> BaseException:
            def _boom_redraw(_self) -> None:
                raise RuntimeError("redraw boom")

            app_main.App.redraw = _boom_redraw  # type: ignore[method-assign]
            try:
                lk = SimLink(clock=ManualClock())
                try:
                    app_main.run_gui(HandClient(lk), lk, "hand1-init-post-widget-fail")
                except RuntimeError as exc:
                    return exc
            finally:
                app_main.App.redraw = orig_redraw  # type: ignore[method-assign]
            raise AssertionError("expected RuntimeError")

        caught_late = _run_gui_init_fail_after_widgets()
        _assert_tb_has_no_tkapp(caught_late)
        assert _live_tk_count() == 0, "run_gui() post-widget App.__init__ failure leaked Tk objects"
        del caught_late

        class _BadStore:
            def names(self) -> list[str]:
                raise RuntimeError("bad store names")

        def _direct_app_init_fail_after_widgets() -> BaseException:
            r = tk.Tk()
            r.withdraw()
            lk = SimLink(clock=ManualClock())
            try:
                app_main.App(r, HandClient(lk), lk, store=_BadStore())  # type: ignore[arg-type]
            except RuntimeError as exc:
                return exc
            finally:
                r.destroy()
                r = None
            raise AssertionError("expected RuntimeError")

        caught_direct = _direct_app_init_fail_after_widgets()
        _assert_tb_has_no_tkapp(caught_direct)
        assert _live_tk_count() == 0, "direct App() post-widget failure leaked Tk objects"
        del caught_direct

        def _save_pose_tclerror() -> BaseException:
            r = tk.Tk()
            r.withdraw()
            lk = SimLink(clock=ManualClock())
            app = app_main.App(r, HandClient(lk), lk, store=PoseStore(tmp_path / "p_dlg.json"))
            try:
                app._save_entry.focus_set = lambda: (_ for _ in ()).throw(tk.TclError("dialog boom"))  # type: ignore[method-assign]
                try:
                    app.save_pose()
                except tk.TclError as exc:
                    return exc
            finally:
                app.close()
                app = None
                r = None
            raise AssertionError("expected TclError")

        caught_dlg = _save_pose_tclerror()
        _assert_tb_has_no_tkapp(caught_dlg)
        del caught_dlg
        assert _live_tk_count() == 0, "save_pose() non-closing TclError leaked Tk objects"
    finally:
        if was_gc_enabled:
            gc.enable()

    def _run_sub(code: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                f"{_tk_subprocess_preamble(pin_sigint=True)}{code}",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=90,
        )

    # (b) Carbon Reproducer A: background-thread gc.collect() right after run_gui() exits 0
    res_a = _run_sub(
        """
import gc, threading, tkinter as tk
from app.client import HandClient, SimLink
from app.main import run_gui

gc.disable()
orig_tk = tk.Tk
class AutoQuitTk(orig_tk):
    def mainloop(self, n=0):
        self.withdraw()
        self.after(20, self.quit)
        return super().mainloop(n)

def session():
    tk.Tk = AutoQuitTk
    try:
        link = SimLink()
        run_gui(HandClient(link), link, "hand1")
    finally:
        tk.Tk = orig_tk

session()
assert sum(1 for o in gc.get_objects() if isinstance(o, (orig_tk, tk.Misc, tk.Variable))) == 0
t = threading.Thread(target=gc.collect)
t.start()
t.join()
"""
    )
    assert res_a.returncode == 0, (res_a.returncode, res_a.stdout, res_a.stderr)
    assert "Tcl_AsyncDelete" not in res_a.stderr, res_a.stderr

    # (c) Carbon Reproducer B: slow camera_landmarks (0.65 s > 0.5 s join timeout) exits 0 without Tcl_Panic
    res_b = _run_sub(
        """
import gc, time, tkinter as tk
from app import teleop
from app.client import HandClient, SimLink
from app.main import App

gc.disable()
def slow_cam(idx, stop=None):
    while stop is not None and not stop.is_set():
        time.sleep(0.02)
    time.sleep(0.65)
    return
    yield

teleop.camera_landmarks = slow_cam
def go():
    r = tk.Tk()
    r.withdraw()
    l = SimLink()
    a = App(r, HandClient(l), l, camera=0)
    time.sleep(0.05)
    a.close()

go()
assert sum(1 for o in gc.get_objects() if isinstance(o, (tk.Tk, tk.Misc, tk.Variable))) == 0
time.sleep(0.30)
"""
    )
    assert res_b.returncode == 0, (res_b.returncode, res_b.stdout, res_b.stderr)
    assert "Tcl_AsyncDelete" not in res_b.stderr, res_b.stderr

    # (d) Carbon Reproducer C: zero 'invalid command name "...tick"' stderr across window reopen
    res_c = _run_sub(
        """
import tkinter as tk
from app.client import HandClient, ManualClock, SimLink
from app.main import App

r1 = tk.Tk()
r1.withdraw()
l1 = SimLink(clock=ManualClock())
a1 = App(r1, HandClient(l1), l1)
a1.tick()
a1.tick()
a1.close()
del r1, a1
r2 = tk.Tk()
r2.withdraw()
r2.after(120, r2.quit)
r2.mainloop()
r2.destroy()
"""
    )
    assert res_c.returncode == 0, (res_c.returncode, res_c.stdout, res_c.stderr)
    assert res_c.stderr.strip() == "", res_c.stderr

    # (e) R25 (NEON-R24-1/2, CARBON-R24-1, OPUS-R24-1): off-thread traceback drop & GC across ALL
    # propagating exception paths must exit 0 with zero SIGTRAP / Tcl_AsyncDelete
    off_thread_cases = {
        "real_sigint_slow_cam_natural_gc": """
import os, signal, time
from app import teleop
from app.client import HandClient, SimLink
from app.main import run_gui

def slow_cam(idx, stop=None):
    time.sleep(0.08)
    os.kill(os.getpid(), signal.SIGINT)
    while stop is not None and not stop.is_set():
        time.sleep(0.01)
    time.sleep(0.65)
    class _Node:
        pass
    for _ in range(5000):
        a, b = _Node(), _Node()
        a.x, b.x = b, a
    return
    yield

teleop.camera_landmarks = slow_cam
def session():
    link = SimLink()
    try:
        run_gui(HandClient(link), link, "hand1", camera=0)
    except KeyboardInterrupt as exc:
        recorded = exc
        return recorded
    raise AssertionError("expected KeyboardInterrupt")

box = [session()]
assert box[0] is not None
time.sleep(0.35)
""",
        "mainloop_and_callback_kbint_off_thread_drop": """
import gc, threading, tkinter as tk
from app.client import HandClient, ManualClock, SimLink
from app.main import run_gui

gc.disable()
orig_tk = tk.Tk
class DirectKbTk(orig_tk):
    def mainloop(self, n=0):
        self.withdraw()
        raise KeyboardInterrupt

class CallbackKbTk(orig_tk):
    def mainloop(self, n=0):
        self.withdraw()
        self.after(20, lambda: self.report_callback_exception(KeyboardInterrupt, KeyboardInterrupt(), None))
        return super().mainloop(n)

def run_case(tk_cls):
    tk.Tk = tk_cls
    try:
        link = SimLink(clock=ManualClock())
        try:
            run_gui(HandClient(link), link, "hand1")
        except KeyboardInterrupt as exc:
            caught = exc
            return caught
    finally:
        tk.Tk = orig_tk
    raise AssertionError("expected KeyboardInterrupt")

box = [run_case(DirectKbTk), run_case(CallbackKbTk)]
assert sum(1 for o in gc.get_objects() if isinstance(o, (orig_tk, tk.Misc, tk.Variable))) == 0
def drop_off_thread():
    box.clear()
    gc.collect()
t = threading.Thread(target=drop_off_thread)
t.start()
t.join()
""",
        "init_fail_before_widgets_off_thread_drop": f"""
import gc, threading, tkinter as tk
from pathlib import Path
from app import poses
from app.client import HandClient, ManualClock, SimLink
from app.main import run_gui

gc.disable()
bad = Path({str(corrupt_poses)!r})
poses.PoseStore.__init__.__defaults__ = (bad,)
def session():
    link = SimLink(clock=ManualClock())
    try:
        run_gui(HandClient(link), link, "hand1")
    except poses.PoseFileError as exc:
        caught = exc
        return caught
    raise AssertionError("expected PoseFileError")

box = [session()]
def drop_off_thread():
    box.clear()
    gc.collect()
t = threading.Thread(target=drop_off_thread)
t.start()
t.join()
assert sum(1 for o in gc.get_objects() if isinstance(o, (tk.Tk, tk.Misc, tk.Variable))) == 0
""",
        "init_fail_after_widgets_run_gui_and_direct_off_thread_drop": """
import gc, threading, tkinter as tk
from app.client import HandClient, ManualClock, SimLink
from app.main import App, run_gui

gc.disable()
orig_redraw = App.redraw
def boom_redraw(self):
    raise RuntimeError("redraw boom")
App.redraw = boom_redraw

def session_run_gui():
    link = SimLink(clock=ManualClock())
    try:
        run_gui(HandClient(link), link, "hand1")
    except RuntimeError as exc:
        caught = exc
        return caught
    raise AssertionError("expected RuntimeError")

exc1 = session_run_gui()
App.redraw = orig_redraw

class BadStore:
    def names(self):
        raise RuntimeError("store boom")

def session_direct_app():
    r = tk.Tk()
    r.withdraw()
    link = SimLink(clock=ManualClock())
    try:
        App(r, HandClient(link), link, store=BadStore())
    except RuntimeError as exc:
        caught = exc
        return caught
    finally:
        r.destroy()
        r = None
    raise AssertionError("expected RuntimeError")

box = [exc1, session_direct_app()]
del exc1
assert sum(1 for o in gc.get_objects() if isinstance(o, (tk.Tk, tk.Misc, tk.Variable))) == 0
def drop_off_thread():
    box.clear()
    gc.collect()
t = threading.Thread(target=drop_off_thread)
t.start()
t.join()
""",
        "save_pose_non_closing_tclerror_off_thread_drop": f"""
import gc, threading, tkinter as tk
from pathlib import Path
from app.client import HandClient, ManualClock, SimLink
from app.main import App
from app.poses import PoseStore

gc.disable()

def session():
    r = tk.Tk()
    r.withdraw()
    link = SimLink(clock=ManualClock())
    app = App(r, HandClient(link), link, store=PoseStore(Path({str(tmp_path / "sub_dlg.json")!r})))
    try:
        app._save_entry.focus_set = lambda: (_ for _ in ()).throw(tk.TclError("dialog boom"))
        try:
            app.save_pose()
        except tk.TclError as exc:
            caught = exc
            return caught
    finally:
        app.close()
        r = None
    raise AssertionError("expected TclError")

box = [session()]
def drop_off_thread():
    box.clear()
    gc.collect()
t = threading.Thread(target=drop_off_thread)
t.start()
t.join()
assert sum(1 for o in gc.get_objects() if isinstance(o, (tk.Tk, tk.Misc, tk.Variable))) == 0
""",
    }
    for label, script in off_thread_cases.items():
        res = _run_sub(script)
        assert res.returncode == 0, (label, res.returncode, res.stdout, res.stderr)
        assert "Tcl_AsyncDelete" not in res.stderr, (label, res.stderr)


def test_r24_carbon_r23_2_tk_variables_bound_to_explicit_master_root(tmp_path: Path) -> None:
    """CARBON-R23-2: App.__init__ must bind all StringVar and DoubleVar instances to master=root
    so multi-root sessions update root's own Scale sliders and status Label (including STOP reset)
    and tk.NoDefaultRoot() succeeds without RuntimeError."""
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    from tkinter import ttk

    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    from app.client import HandClient, ManualClock, SimLink
    from app.main import ENABLE_NOTE, STOP_NOTE, App
    from app.poses import PoseStore

    # (a) Multi-root session: another Tk root is already the default root; App(root, ...) must bind every var to root
    other_root = tk.Tk()
    other_root.withdraw()
    root = tk.Tk()
    root.withdraw()
    link = SimLink(clock=ManualClock())
    app = App(root, HandClient(link), link, store=PoseStore(tmp_path / "multi_root.json"))
    try:
        assert app.status is not None and app.view is not None
        assert app.status._root is root and app.status._tk is root.tk
        assert app.status._tk is not other_root.tk
        assert app.view._root is root and app.view._tk is root.tk
        assert len(app.vars) == len(P.JOINTS)
        for jname, var in app.vars.items():
            assert var._root is root and var._tk is root.tk, f"{jname} bound to wrong Tk root"

        scales = [w for f in root.winfo_children() for w in f.winfo_children() if isinstance(w, tk.Scale)]
        assert len(scales) == len(P.JOINTS)
        idx_pos = [j.name for j in P.JOINTS].index("index_mcp_flex")
        status_labels = [
            w
            for f in root.winfo_children()
            for w in f.winfo_children()
            if isinstance(w, ttk.Label) and str(w.cget("textvariable")) == str(app.status)
        ]
        assert len(status_labels) == 1
        status_var_name = str(status_labels[0].cget("textvariable"))

        fist = app.presets["fist"]
        app.apply(fist)
        root.update_idletasks()
        assert scales[idx_pos].get() == pytest.approx(fist["index_mcp_flex"])

        app.enable()
        root.update_idletasks()
        live_status = str(root.tk.globalgetvar(status_var_name))
        assert "outputs on" in live_status and ENABLE_NOTE in live_status

        app.stop()
        root.update_idletasks()
        assert scales[idx_pos].get() == pytest.approx(P.JOINTS[idx_pos].home)
        stopped_status = str(root.tk.globalgetvar(status_var_name))
        assert "stopped: outputs off" in stopped_status and STOP_NOTE in stopped_status
    finally:
        app.close()
        del root
        other_root.destroy()
        del other_root

    # (b) tk.NoDefaultRoot() in an isolated subprocess (keeps global tkinter._support_default_root untouched)
    no_default_code = (
        _tk_subprocess_preamble()
        + f"""
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from app.client import HandClient, ManualClock, SimLink
from app.main import STOP_NOTE, App
from app.poses import PoseStore
from cad import parameters as P

tk.NoDefaultRoot()
root = tk.Tk()
root.withdraw()
link = SimLink(clock=ManualClock())
app = App(root, HandClient(link), link, store=PoseStore(Path({str(tmp_path / "no_default.json")!r})))
try:
    assert app.status._root is root and app.status._tk is root.tk
    assert app.view._root is root and app.view._tk is root.tk
    assert all(v._root is root and v._tk is root.tk for v in app.vars.values())
    scales = [w for f in root.winfo_children() for w in f.winfo_children() if isinstance(w, tk.Scale)]
    idx_pos = [j.name for j in P.JOINTS].index("index_mcp_flex")
    app.apply(app.presets["fist"])
    root.update_idletasks()
    assert scales[idx_pos].get() == app.presets["fist"]["index_mcp_flex"]
    app.stop()
    root.update_idletasks()
    assert scales[idx_pos].get() == P.JOINTS[idx_pos].home
    assert STOP_NOTE in app.status.get()
finally:
    app.close()
"""
    )
    res_nd = subprocess.run(
        [sys.executable, "-B", "-c", no_default_code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert res_nd.returncode == 0, (res_nd.returncode, res_nd.stdout, res_nd.stderr)
    assert res_nd.stderr.strip() == "", res_nd.stderr


def test_r24_carbon_r23_3_import_errors_for_tk_dylib_and_pyserial(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """CARBON-R23-3, CARBON-R24-2: run_gui() must handle non-ModuleNotFoundError Tk ImportError
    (e.g. missing libtk8.6.so) with a single CLI error mentioning --test-mode, SerialLink.__init__
    must wrap missing pyserial ImportError into LinkError so --port exits cleanly with rc=1 and
    zero traceback, and pytest.importorskip(..., exc_type=ImportError) must skip Tk tests cleanly
    when _tkinter raises plain ImportError."""
    import builtins
    import os
    import sys

    from app import main as app_main
    from app.client import LinkError, SerialLink

    # 1. Tk ImportError("libtk8.6.so: cannot open shared object file") via CLI subprocess & programmatic call
    tk_wrapper = (
        "import builtins, runpy, sys\n"
        "root, main_path = sys.argv[1], sys.argv[2]\n"
        "sys.path.insert(0, root)\n"
        "real_imp = builtins.__import__\n"
        "def fail_tk(name, *a, **kw):\n"
        "    if name in ('tkinter', '_tkinter') or name.startswith('tkinter.'):\n"
        "        raise ImportError('libtk8.6.so: cannot open shared object file')\n"
        "    return real_imp(name, *a, **kw)\n"
        "builtins.__import__ = fail_tk\n"
        "sys.argv = [main_path, '--sim']\n"
        "runpy.run_path(main_path, run_name='__main__')\n"
    )
    res_tk = subprocess.run(
        [sys.executable, "-B", "-c", tk_wrapper, str(ROOT), str(ROOT / "app" / "main.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert res_tk.returncode == 1, (res_tk.returncode, res_tk.stdout, res_tk.stderr)
    assert "Traceback" not in res_tk.stderr, res_tk.stderr
    tk_lines = [ln for ln in res_tk.stderr.splitlines() if ln.strip()]
    assert len(tk_lines) == 1, res_tk.stderr
    assert tk_lines[0].startswith(f"{P.FIRMWARE_NAME}: error:"), tk_lines[0]
    assert "libtk8.6.so" in tk_lines[0] and "--test-mode" in tk_lines[0], tk_lines[0]

    orig_import = builtins.__import__

    def _fail_tk_import(name: str, *args, **kwargs):
        if name in ("tkinter", "_tkinter") or name.startswith("tkinter."):
            raise ImportError("libtk8.6.so: cannot open shared object file")
        return orig_import(name, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.delitem(sys.modules, "tkinter", raising=False)
        mp.setattr(builtins, "__import__", _fail_tk_import)
        with pytest.raises(RuntimeError, match="libtk8.6.so.*--test-mode"):
            app_main.main([])

    # 2. Missing pyserial (ModuleNotFoundError & ImportError) -> LinkError + clean CLI exit rc=1
    for exc_code in ("sys.modules['serial'] = None",):
        ser_wrapper = (
            "import runpy, sys\n"
            "root, main_path = sys.argv[1], sys.argv[2]\n"
            "sys.path.insert(0, root)\n"
            f"{exc_code}\n"
            "sys.argv = [main_path, '--port', '/dev/null']\n"
            "runpy.run_path(main_path, run_name='__main__')\n"
        )
        res_ser = subprocess.run(
            [sys.executable, "-B", "-c", ser_wrapper, str(ROOT), str(ROOT / "app" / "main.py")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert res_ser.returncode == 1, (res_ser.returncode, res_ser.stdout, res_ser.stderr)
        assert "Traceback" not in res_ser.stderr, res_ser.stderr
        ser_lines = [ln for ln in res_ser.stderr.splitlines() if ln.strip()]
        assert len(ser_lines) == 1, res_ser.stderr
        assert ser_lines[0] == f"{P.FIRMWARE_NAME}: error: serial port support needs pyserial (uv sync)", ser_lines[0]

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "serial", None)
        with pytest.raises(LinkError, match=r"serial port support needs pyserial \(uv sync\)"):
            SerialLink("/dev/null")
        with pytest.raises(LinkError, match=r"serial port support needs pyserial \(uv sync\)"):
            app_main.main(["--port", "/dev/null"])

    def _fail_serial_import(name: str, *args, **kwargs):
        if name == "serial" or name.startswith("serial."):
            raise ImportError("cannot load pyserial backend")
        return orig_import(name, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.delitem(sys.modules, "serial", raising=False)
        mp.setattr(builtins, "__import__", _fail_serial_import)
        with pytest.raises(LinkError, match=r"serial port support needs pyserial \(uv sync\)"):
            SerialLink("/dev/null")

    # 3. CARBON-R24-2: pytest skips Tk tests cleanly (rc=0, 0 failures) when _tkinter raises plain ImportError
    site_dir = tmp_path / "notk_importerror_site"
    site_dir.mkdir()
    (site_dir / "sitecustomize.py").write_text(
        "import builtins\n"
        "_real_import = builtins.__import__\n"
        "def _fail_tk(name, *a, **kw):\n"
        "    if name == '_tkinter':\n"
        "        raise ImportError('libtk8.6.so: cannot open shared object file')\n"
        "    return _real_import(name, *a, **kw)\n"
        "builtins.__import__ = _fail_tk\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{site_dir}{os.pathsep}{ROOT}"
    res_pytest = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-W",
            "error",
            "-q",
            "tests/test_app.py",
            "tests/test_audit_20261207_fw_app.py",
            "-k",
            "test_gui_builds_and_drives_the_simulated_hand"
            " or test_ctrl_c_out_of_the_window_sends_the_stop"
            " or test_r24_carbon_r23_1"
            " or test_r24_carbon_r23_2",
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_pytest.returncode == 0, (res_pytest.returncode, res_pytest.stdout, res_pytest.stderr)
    assert "4 skipped" in res_pytest.stdout, (res_pytest.stdout, res_pytest.stderr)
    assert "failed" not in res_pytest.stdout.lower(), (res_pytest.stdout, res_pytest.stderr)


def test_r26_callback_exceptions_do_not_pin_tk_in_sys_last_and_survive_off_thread_gc() -> None:
    """NEON-R25-1, CARBON-R25-1, OPUS-R25-1: Non-KeyboardInterrupt Tk callback exceptions in
    run_gui() must print to sys.stderr WITHOUT calling orig_report / writing sys.last_*, must
    leave 0 live Tk/TkappObject refs after run_gui() exits (with gc.disable()), and must exit 0
    with zero Tcl_AsyncDelete SIGTRAP when a worker thread overwrites/clears sys.last_* and runs
    gc.collect(). Also verifies _run_gui_body's finally scrubs any Tk refs injected into sys.last_*
    while preserving unrelated pre-existing sys.last_*."""
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    def _run_sub(code: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                f"{_tk_subprocess_preamble(pin_sigint=True)}{code}",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=90,
        )

    cases = {
        "step_runtime_error_callback": """
import gc, sys, threading, tkinter as tk
from app.client import HandClient, ManualClock, SimLink
from app import main as app_main

gc.disable()
orig_tk = tk.Tk
orig_step = app_main.App.step
calls = 0

def flaky_step(self):
    global calls
    calls += 1
    if calls == 1:
        raise RuntimeError("transient step boom")
    if calls == 2:
        self.root.quit()
    return orig_step(self)

class HiddenTk(orig_tk):
    def mainloop(self, n=0):
        self.withdraw()
        return super().mainloop(n)

def session():
    tk.Tk = HiddenTk
    app_main.App.step = flaky_step
    try:
        link = SimLink(clock=ManualClock())
        assert app_main.run_gui(HandClient(link), link, "hand1-cb-step") == 0
    finally:
        tk.Tk = orig_tk
        app_main.App.step = orig_step

session()
assert calls >= 2, calls
assert not hasattr(sys, "last_traceback"), getattr(sys, "last_traceback", None)
assert not hasattr(sys, "last_exc"), getattr(sys, "last_exc", None)
assert not hasattr(sys, "last_value"), getattr(sys, "last_value", None)
live = [type(o).__name__ for o in gc.get_objects() if isinstance(o, (orig_tk, tk.Misc, tk.Variable))]
assert live == [], f"leaked Tk objects: {live}"

def worker():
    for attr in ("last_type", "last_value", "last_traceback", "last_exc"):
        if hasattr(sys, attr):
            delattr(sys, attr)
    gc.collect()

t = threading.Thread(target=worker)
t.start()
t.join()
""",
        "save_pose_tclerror_callback_in_mainloop": """
import gc, sys, threading, tkinter as tk
from tkinter import ttk
from app.client import HandClient, ManualClock, SimLink
from app import main as app_main

gc.disable()
orig_tk = tk.Tk
orig_focus = ttk.Entry.focus_set

def boom_focus(self_entry):
    raise tk.TclError("save dialog boom")

class SaveClickTk(orig_tk):
    def mainloop(self, n=0):
        self.withdraw()
        def _click_save():
            for f in self.winfo_children():
                for w in f.winfo_children():
                    for sub in (w, *w.winfo_children()):
                        if isinstance(sub, ttk.Button) and str(sub.cget("text")) == "Save":
                            sub.invoke()
                            return
        self.after(20, _click_save)
        self.after(60, self.quit)
        return super().mainloop(n)

def session():
    tk.Tk = SaveClickTk
    ttk.Entry.focus_set = boom_focus
    try:
        link = SimLink(clock=ManualClock())
        assert app_main.run_gui(HandClient(link), link, "hand1-cb-save") == 0
    finally:
        tk.Tk = orig_tk
        ttk.Entry.focus_set = orig_focus

session()
assert not hasattr(sys, "last_traceback"), getattr(sys, "last_traceback", None)
assert not hasattr(sys, "last_exc"), getattr(sys, "last_exc", None)
live = [type(o).__name__ for o in gc.get_objects() if isinstance(o, (orig_tk, tk.Misc, tk.Variable))]
assert live == [], f"leaked Tk objects: {live}"

def worker():
    sys.last_exc = sys.last_value = ValueError("other")
    sys.last_traceback = None
    gc.collect()

t = threading.Thread(target=worker)
t.start()
t.join()
""",
        "finally_scrubs_injected_sys_last_and_preserves_unrelated": """
import gc, sys, threading, tkinter as tk
from app.client import HandClient, ManualClock, SimLink
from app import main as app_main

gc.disable()
orig_tk = tk.Tk

# 1. Pre-existing unrelated sys.last_exc must survive run_gui() untouched
sentinel = ValueError("unrelated prior error")
sys.last_exc = sentinel
sys.last_value = sentinel
sys.last_type = ValueError
sys.last_traceback = None

class AutoQuitTk(orig_tk):
    def mainloop(self, n=0):
        self.withdraw()
        self.after(20, self.quit)
        return super().mainloop(n)

def session_clean():
    tk.Tk = AutoQuitTk
    try:
        link = SimLink(clock=ManualClock())
        assert app_main.run_gui(HandClient(link), link, "hand1-unrelated") == 0
    finally:
        tk.Tk = orig_tk

session_clean()
assert sys.last_exc is sentinel
assert sum(1 for o in gc.get_objects() if isinstance(o, (orig_tk, tk.Misc, tk.Variable))) == 0

# 2. If callback/user code explicitly invokes tk.Tk.report_callback_exception (writing sys.last_*),
#    _run_gui_body's finally must scrub it so 0 live Tk objects remain on exit
class InjectLastTk(orig_tk):
    def mainloop(self, n=0):
        self.withdraw()
        def _inject():
            try:
                raise RuntimeError("injected sys.last error")
            except RuntimeError:
                orig_tk.report_callback_exception(self, *sys.exc_info())
        self.after(15, _inject)
        self.after(40, self.quit)
        return super().mainloop(n)

def session_injected():
    tk.Tk = InjectLastTk
    try:
        link = SimLink(clock=ManualClock())
        assert app_main.run_gui(HandClient(link), link, "hand1-injected") == 0
    finally:
        tk.Tk = orig_tk

session_injected()
live = [type(o).__name__ for o in gc.get_objects() if isinstance(o, (orig_tk, tk.Misc, tk.Variable))]
assert live == [], f"leaked Tk objects via sys.last_*: {live}"

def worker():
    for attr in ("last_type", "last_value", "last_traceback", "last_exc"):
        if hasattr(sys, attr):
            delattr(sys, attr)
    gc.collect()

t = threading.Thread(target=worker)
t.start()
t.join()
""",
    }
    expected_stderr = {
        "step_runtime_error_callback": ("Exception in Tkinter callback", "RuntimeError: transient step boom"),
        "save_pose_tclerror_callback_in_mainloop": ("Exception in Tkinter callback", "TclError: save dialog boom"),
        "finally_scrubs_injected_sys_last_and_preserves_unrelated": ("RuntimeError: injected sys.last error",),
    }
    for label, script in cases.items():
        res = _run_sub(script)
        assert res.returncode == 0, (label, res.returncode, res.stdout, res.stderr)
        assert "Tcl_AsyncDelete" not in res.stderr, (label, res.stderr)
        for needle in expected_stderr[label]:
            assert needle in res.stderr, (label, needle, res.stderr)


def test_r26_escaping_systemexit_and_app_context_manager_survive_off_thread_gc(
    tmp_path: Path,
) -> None:
    """NEON-R25-2, CARBON-R25-3, OPUS-R34-2: Escaping SystemExit (direct & chained) from
    root.after(), ExceptionGroup from App.__init__, and exceptions from App methods managed
    by App's context manager must preserve real inner tracebacks, retain zero live TkappObject
    or Variable references after teardown, and exit 0 with zero Tcl_AsyncDelete when dropped
    and GC'd on a worker thread."""
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    def _run_sub(code: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                f"{_tk_subprocess_preamble(pin_sigint=True)}{code}",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=90,
        )

    cases = {
        "systemexit_direct_and_chained_from_after_tick": """
import gc, threading, traceback, tkinter as tk, _tkinter
from app.client import HandClient, ManualClock, SimLink
from app import main as app_main

gc.disable()
orig_tk = tk.Tk
orig_step = app_main.App.step

class HiddenTk(orig_tk):
    def mainloop(self, n=0):
        self.withdraw()
        return super().mainloop(n)

def run_step_exc(step_fn, expected_cls):
    tk.Tk = HiddenTk
    app_main.App.step = step_fn
    try:
        link = SimLink(clock=ManualClock())
        try:
            app_main.run_gui(HandClient(link), link, "hand1-sysexit")
        except expected_cls as exc:
            return exc
    finally:
        tk.Tk = orig_tk
        app_main.App.step = orig_step
    raise AssertionError(f"expected {expected_cls.__name__}")

def direct_exit(self):
    raise SystemExit(7)

def chained_exit(self):
    try:
        raise RuntimeError("inner tick failure")
    except RuntimeError as inner:
        raise SystemExit(9) from inner

e1 = run_step_exc(direct_exit, SystemExit)
e2 = run_step_exc(chained_exit, SystemExit)

orig_redraw = app_main.App.redraw
def boom_redraw(self):
    raise ExceptionGroup("redraw group", [RuntimeError("sub redraw")])
app_main.App.redraw = boom_redraw
try:
    link = SimLink(clock=ManualClock())
    try:
        app_main.run_gui(HandClient(link), link, "hand1-eg")
    except ExceptionGroup as eg:
        e3 = eg
    else:
        raise AssertionError("expected ExceptionGroup")
finally:
    app_main.App.redraw = orig_redraw

box = [e1, e2, e3]
del e1, e2, e3
gc.collect()
assert "direct_exit" in "".join(traceback.format_exception(box[0]))
assert box[1].__cause__ is not None and "chained_exit" in "".join(traceback.format_exception(box[1]))
assert "boom_redraw" in "".join(traceback.format_exception(box[2]))
assert not hasattr(box[0], "__notes__") and not hasattr(box[2], "__notes__")

# Zero TkappObject or live Variable reachable while exceptions are still held
def _assert_no_tkapp(roots):
    seen = set()
    q = list(roots)
    while q:
        obj = q.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        assert not isinstance(obj, _tkinter.TkappType), "retained live TkappObject"
        if isinstance(obj, type):
            continue
        for ref in gc.get_referents(obj):
            if not isinstance(ref, type):
                q.append(ref)

_assert_no_tkapp(box)
assert [o for o in gc.get_objects() if isinstance(o, tk.Variable)] == []

def drop_off_thread():
    box.clear()
    gc.collect()

t = threading.Thread(target=drop_off_thread)
t.start()
t.join()
assert [o for o in gc.get_objects() if isinstance(o, (orig_tk, tk.Misc, tk.Variable, app_main.App))] == []
""",
        "app_context_manager_methods_survive_off_thread_gc": f"""
import gc, threading, traceback, tkinter as tk, _tkinter
from pathlib import Path
from app.client import HandClient, ManualClock, SimLink
from app import main as app_main
from app.poses import PoseStore

gc.disable()
pfile = Path({str(tmp_path / "direct_methods.json")!r})

def run_method_case(name):
    r = tk.Tk()
    r.withdraw()
    link = SimLink(clock=ManualClock())
    with app_main.App(r, HandClient(link), link, store=PoseStore(pfile)) as app:
        if name == "tick":
            app.step = _raise_rt
        elif name in ("apply", "_apply_hand", "release"):
            app.vars["index_mcp_flex"] = _BoomVar()
        elif name == "_set_status":
            app.status = _BoomVar()
        elif name == "redraw":
            app.view = _BoomVar()
        elif name in ("refresh_list", "selected"):
            app.listbox = _BoomListbox()
        elif name == "save_pose":
            app._save_entry = _BoomEntry()
        try:
            if name == "tick":
                app.tick()
            elif name == "apply":
                app.apply(app.presets["fist"])
            elif name == "_apply_hand":
                app._apply_hand(app.presets["fist"])
            elif name == "_set_status":
                app._set_status("hello")
            elif name == "redraw":
                app.redraw()
            elif name == "refresh_list":
                app.refresh_list()
            elif name == "selected":
                app.selected()
            elif name == "save_pose":
                app.save_pose()
            elif name == "release":
                app.release()
        except BaseException as exc:
            return exc
    raise AssertionError(f"expected exception from {{name}}")

def _raise_rt(*_a, **_kw):
    raise RuntimeError("method boom")

class _BoomVar:
    def set(self, _v):
        raise tk.TclError("var boom")
    def get(self):
        raise tk.TclError("var get boom")

class _BoomListbox:
    def delete(self, *_a):
        raise tk.TclError("listbox boom")
    def curselection(self):
        raise tk.TclError("curselection boom")

class _BoomEntry:
    def focus_set(self):
        raise tk.TclError("save_pose boom")

method_names = (
    "tick",
    "apply",
    "_apply_hand",
    "_set_status",
    "redraw",
    "refresh_list",
    "selected",
    "save_pose",
    "release",
)
box = [run_method_case(name) for name in method_names]
gc.collect()
for name, exc in zip(method_names, box, strict=True):
    assert name in "".join(traceback.format_tb(exc.__traceback__)), (name, traceback.format_tb(exc.__traceback__))
del name, exc
assert [o for o in gc.get_objects() if isinstance(o, tk.Variable)] == []

def drop_off_thread():
    box.clear()
    gc.collect()

t = threading.Thread(target=drop_off_thread)
t.start()
t.join()
assert [o for o in gc.get_objects() if isinstance(o, (tk.Tk, tk.Misc, tk.Variable, app_main.App))] == []
""",
    }
    for label, script in cases.items():
        res = _run_sub(script)
        assert res.returncode == 0, (label, res.returncode, res.stdout, res.stderr)
        assert "Tcl_AsyncDelete" not in res.stderr, (label, res.stderr)


def test_r26_save_pose_exception_releases_grab_and_keeps_stop_button_clickable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """CARBON-R25-2 / NEON-R26-1: Any non-closing exception escaping App.save_pose() must leave
    grab_current() == None, no orphan Toplevels, clean prompt/teleop state (_pending_save_pose
    is None), and keep the GUI STOP button immediately clickable while servos are energized."""
    import gc

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    from tkinter import ttk

    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    from app.client import HandClient, ManualClock, SimLink
    from app.main import App
    from app.poses import PoseStore

    def _find_stop_button(root) -> ttk.Button:
        matches = [
            w
            for f in root.winfo_children()
            for w in f.winfo_children()
            if isinstance(w, ttk.Button) and str(w.cget("text")) == "STOP"
        ]
        assert len(matches) == 1, f"expected 1 STOP button, found {len(matches)}"
        return matches[0]

    for mode, exc_cls in (
        ("pack_tclerror", tk.TclError),
        ("focus_runtimeerror", RuntimeError),
        ("focus_tclerror", tk.TclError),
    ):
        r = tk.Tk()
        r.withdraw()
        preexisting = tk.Toplevel(r)
        preexisting.withdraw()
        link = SimLink(clock=ManualClock())
        app = App(r, HandClient(link), link, store=PoseStore(tmp_path / f"p_{mode}.json"))
        try:
            with monkeypatch.context() as mp:
                def _boom(*_a, cls=exc_cls, label=mode, **_kw):
                    raise cls(f"{label} boom")

                if mode == "pack_tclerror":
                    mp.setattr(app._save_prompt, "pack", _boom)
                else:
                    mp.setattr(app._save_entry, "focus_set", _boom)

                app.enable()
                assert link.sim.enabled is True
                with pytest.raises(exc_cls, match="boom"):
                    app.save_pose()

                assert r.grab_current() is None, f"{mode}: modal grab leaked: {r.grab_current()!r}"
                assert app._pending_save_pose is None, f"{mode}: pending save state leaked"
                toplevels = [w for w in r.winfo_children() if isinstance(w, tk.Toplevel)]
                assert toplevels == [preexisting], f"{mode}: orphan Toplevel(s) leaked: {[str(w) for w in toplevels]}"

                # Verify clicking the real GUI STOP button via Tk pointer events actually disarms the hand
                stop_btn = _find_stop_button(r)
                r.update_idletasks()
                stop_btn.event_generate("<Enter>", when="tail")
                stop_btn.event_generate("<ButtonPress-1>", x=5, y=5, when="tail")
                stop_btn.event_generate("<ButtonRelease-1>", x=5, y=5, when="tail")
                r.update()
                assert link.sim.enabled is False, f"{mode}: STOP button click was swallowed while servos energized"
                assert app.was_enabled is False
        finally:
            preexisting.destroy()
            del preexisting
            app.close()
            del app, r
            gc.collect()


def test_r26_partial_tk_install_wraps_ttk_and_simpledialog_import_error_without_creating_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NEON-R25-3 / NEON-R26-1: A partial Tk installation where tkinter imports but tkinter.ttk
    raises ImportError must fail cleanly inside _run_gui_body BEFORE creating tk.Tk(), format
    a single CLI error line mentioning --test-mode with rc=1 and zero traceback, and also wrap
    cleanly if App.__init__ is invoked directly. Because save_pose() is non-modal inline ttk,
    tkinter.simpledialog is not required at runtime."""
    import builtins
    import sys
    import types

    from app import main as app_main
    from app.client import HandClient, ManualClock, SimLink

    for missing_submod in ("tkinter.ttk",):
        # 1. Subprocess CLI test using a sentinel tkinter module whose Tk() fails the test if ever called
        cli_script = f"""
import builtins, runpy, sys, types
root, main_path = sys.argv[1], sys.argv[2]
sys.path.insert(0, root)
fake_tk = types.ModuleType("tkinter")
fake_tk.__path__ = []
def _forbid_tk(*_a, **_kw):
    raise AssertionError("tk.Tk() must not be instantiated when {missing_submod} import fails")
fake_tk.Tk = _forbid_tk
sys.modules["tkinter"] = fake_tk
sys.modules.pop("tkinter.ttk", None)
real_imp = builtins.__import__
def _fail_sub(name, globals=None, locals=None, fromlist=(), level=0):
    if name == {missing_submod!r} or (
        name == "tkinter" and fromlist and {missing_submod.split(".")[1]!r} in fromlist
    ):
        raise ImportError("cannot import {missing_submod}")
    return real_imp(name, globals, locals, fromlist, level)
builtins.__import__ = _fail_sub
sys.argv = [main_path, "--sim"]
runpy.run_path(main_path, run_name="__main__")
"""
        res = subprocess.run(
            [sys.executable, "-B", "-c", cli_script, str(ROOT), str(ROOT / "app" / "main.py")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert res.returncode == 1, (missing_submod, res.returncode, res.stdout, res.stderr)
        assert "Traceback" not in res.stderr, (missing_submod, res.stderr)
        assert "AssertionError" not in res.stderr, (missing_submod, res.stderr)
        lines = [ln for ln in res.stderr.splitlines() if ln.strip()]
        assert len(lines) == 1, (missing_submod, res.stderr)
        assert lines[0].startswith(f"{P.FIRMWARE_NAME}: error:"), (missing_submod, lines[0])
        assert f"cannot import {missing_submod}" in lines[0] and "--test-mode" in lines[0], (missing_submod, lines[0])

        # 2. Programmatic run_gui() and direct App() calls must also raise RuntimeError (not raw ImportError)
        #    and must never call tk.Tk()
        tk_called = False
        fake_tk = types.ModuleType("tkinter")
        fake_tk.__path__ = []  # type: ignore[attr-defined]

        def _forbid_tk(*_a, **_kw):
            nonlocal tk_called
            tk_called = True
            raise AssertionError("tk.Tk() must not be instantiated")

        fake_tk.Tk = _forbid_tk  # type: ignore[attr-defined]
        orig_import = builtins.__import__
        sub_attr = missing_submod.split(".")[1]

        def _fail_sub_inproc(
            name,
            globals=None,
            locals=None,
            fromlist=(),
            level=0,
            target=missing_submod,
            attr=sub_attr,
            real_imp=orig_import,
        ):
            if name == target or (name == "tkinter" and fromlist and attr in fromlist):
                raise ImportError(f"cannot import {target}")
            return real_imp(name, globals, locals, fromlist, level)

        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "tkinter", fake_tk)
            mp.delitem(sys.modules, "tkinter.ttk", raising=False)
            mp.setattr(builtins, "__import__", _fail_sub_inproc)
            link = SimLink(clock=ManualClock())
            with pytest.raises(RuntimeError, match=rf"cannot import {missing_submod}.*--test-mode"):
                app_main.run_gui(HandClient(link), link, "hand1-partial-tk")
            assert not tk_called
            with pytest.raises(RuntimeError, match=rf"cannot import {missing_submod}.*--test-mode"):
                app_main.App(object(), HandClient(link), link)

    # 3. Also test against real tkinter when available (blocking only tkinter.ttk via builtins.__import__)
    try:
        import tkinter  # noqa: F401
    except ImportError:
        return
    real_cli_script = """
import builtins, runpy, sys
root, main_path = sys.argv[1], sys.argv[2]
sys.path.insert(0, root)
import tkinter as _tk
orig_tk_init = _tk.Tk.__init__
def _forbid_init(self, *a, **kw):
    raise AssertionError("real tk.Tk.__init__ must not be called when ttk import fails")
_tk.Tk.__init__ = _forbid_init
real_imp = builtins.__import__
def _fail_ttk(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "tkinter.ttk" or (name == "tkinter" and fromlist and "ttk" in fromlist):
        raise ImportError("cannot import ttk")
    return real_imp(name, globals, locals, fromlist, level)
builtins.__import__ = _fail_ttk
sys.argv = [main_path, "--sim"]
runpy.run_path(main_path, run_name="__main__")
"""
    res_real = subprocess.run(
        [sys.executable, "-B", "-c", real_cli_script, str(ROOT), str(ROOT / "app" / "main.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert res_real.returncode == 1, (res_real.returncode, res_real.stdout, res_real.stderr)
    assert "Traceback" not in res_real.stderr, res_real.stderr
    assert "AssertionError" not in res_real.stderr, res_real.stderr
    real_lines = [ln for ln in res_real.stderr.splitlines() if ln.strip()]
    assert len(real_lines) == 1, res_real.stderr
    assert real_lines[0].startswith(f"{P.FIRMWARE_NAME}: error:"), real_lines[0]
    assert "cannot import ttk" in real_lines[0] and "--test-mode" in real_lines[0], real_lines[0]


# --- Round 27 regression tests (NEON-R26-1/2/3, OPUS-R26-2/3) --------------------------------


def test_r27_save_pose_nonmodal_keeps_stop_clickable_and_pauses_teleop(tmp_path: Path) -> None:
    """NEON-R26-1 / OPUS-R26-3: App.save_pose() must use a non-modal inline prompt with zero
    grab_set() / Toplevel lock, pause live teleop tracking while the prompt is open so no P
    commands drive energized servos while typing a pose name, keep the GUI STOP button
    immediately clickable (sending X and disabling link.sim.enabled), and save the pose
    snapshotted when Save was clicked when confirmed."""
    import gc

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    from tkinter import ttk

    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    from app.client import HandClient, ManualClock, SimLink
    from app.main import App
    from app.poses import PoseStore

    class RecordingSimLink(SimLink):
        def __init__(self, clock: ManualClock) -> None:
            super().__init__(clock=clock)
            self.cmds: list[str] = []

        def request(self, line: str, timeout_s: float | None = None) -> str:
            self.cmds.append(line.split()[0])
            return super().request(line, timeout_s)

    def _find_button(root, label: str) -> ttk.Button:
        stack = list(root.winfo_children())
        matches: list[ttk.Button] = []
        while stack:
            w = stack.pop()
            if isinstance(w, ttk.Button) and str(w.cget("text")) == label:
                matches.append(w)
            stack.extend(w.winfo_children())
        assert len(matches) == 1, f"expected 1 {label!r} button, found {len(matches)}"
        return matches[0]

    # Part A: Open Save while energized & live teleop ticks -> no grab, no Toplevel, teleop paused (no P),
    #         and clicking real GUI STOP immediately sends X and disables outputs.
    def _run_part_a() -> None:
        r = tk.Tk()
        r.withdraw()
        clock = ManualClock()
        link = RecordingSimLink(clock)
        app = App(r, HandClient(link), link, store=PoseStore(tmp_path / "r27_stop.json"))
        observed: dict[str, object] = {}
        try:
            app.enable()
            initial = dict(app.pose)
            initial["index_mcp_flex"] = 40.0
            app.apply(initial)
            app.step()
            assert link.sim.enabled is True
            assert link.sim.goal[1] == pytest.approx(40.0, abs=0.05)
            link.cmds.clear()

            stop_btn = _find_button(r, "STOP")
            save_btn = _find_button(r, "Save")

            def open_save() -> None:
                save_btn.invoke()
                r.after(35, feed_teleop)

            def feed_teleop() -> None:
                observed["grab_during_save"] = r.grab_current()
                observed["toplevels_during_save"] = [w for w in r.winfo_children() if isinstance(w, tk.Toplevel)]
                app.teleop_pose = dict(app.presets["fist"])
                clock.advance(50)
                r.after(85, check_paused_and_click_stop)

            def check_paused_and_click_stop() -> None:
                observed["cmds_while_open"] = list(link.cmds)
                observed["goal_while_open"] = link.sim.goal[1]
                r.update_idletasks()
                stop_btn.event_generate("<Enter>", when="tail")
                stop_btn.event_generate("<ButtonPress-1>", x=5, y=5, when="tail")
                stop_btn.event_generate("<ButtonRelease-1>", x=5, y=5, when="tail")
                r.after_idle(finish)

            def finish() -> None:
                observed["enabled_after_stop"] = link.sim.enabled
                observed["was_enabled_after_stop"] = app.was_enabled
                observed["cmds_after_stop"] = list(link.cmds)
                g = r.grab_current()
                if g is not None and hasattr(g, "cancel"):
                    g.cancel()
                r.quit()

            r.after(10, open_save)
            r.mainloop()

            assert observed["grab_during_save"] is None, f"Save prompt held modal grab: {observed['grab_during_save']!r}"
            assert observed["toplevels_during_save"] == [], (
                f"Save prompt created modal Toplevel: {observed['toplevels_during_save']!r}"
            )
            assert "P" not in observed["cmds_while_open"], f"Teleop sent P while Save prompt was open: {observed}"
            assert observed["goal_while_open"] == pytest.approx(40.0, abs=0.05), observed
            assert "X" in observed["cmds_after_stop"], observed
            assert observed["enabled_after_stop"] is False, observed
            assert observed["was_enabled_after_stop"] is False, observed
        finally:
            app.close()

    _run_part_a()
    gc.collect()

    # Part B: Typing a name saves snapshotted pose, refreshes listbox, closes prompt, and resumes teleop;
    #         Escape / Cancel discards without saving and resumes teleop.
    r2 = tk.Tk()
    r2.withdraw()
    clock2 = ManualClock()
    link2 = RecordingSimLink(clock2)
    app2 = App(r2, HandClient(link2), link2, store=PoseStore(tmp_path / "r27_save.json"))
    try:
        app2.enable()
        snap = dict(app2.pose)
        snap["index_mcp_flex"] = 45.0
        app2.apply(snap)
        app2.step()

        app2.save_pose()
        assert r2.grab_current() is None
        assert app2._pending_save_pose is not None
        assert app2._save_entry is not None and app2._save_var is not None

        # Mutate sliders and push teleop while prompt is open: saved pose must keep 45.0 snapshot
        app2.on_slider("index_mcp_flex", 10.0)
        app2.teleop_pose = dict(app2.presets["fist"])
        app2.step()
        assert app2.pose["index_mcp_flex"] == pytest.approx(10.0, abs=0.05)

        # Clicking Save again while prompt is open must preserve typed text & original snapshot
        app2._save_var.set("  my_grip  ")
        app2.save_pose()
        assert app2._save_var.get() == "  my_grip  "

        # Confirm via Return key binding on the inline Entry
        app2._on_save_return()
        assert app2._pending_save_pose is None
        assert app2.store.names() == ["my_grip"]
        assert list(app2.listbox.get(0, "end")) == ["my_grip"]
        assert app2.store.get("my_grip")["index_mcp_flex"] == pytest.approx(45.0, abs=0.02)

        # Teleop must resume cleanly once Save prompt closes
        app2.teleop_pose = dict(app2.presets["fist"])
        app2.step()
        assert app2.pose["index_mcp_flex"] == pytest.approx(app2.presets["fist"]["index_mcp_flex"], abs=0.02)

        # Escape / Cancel must close prompt without saving and resume teleop
        app2.save_pose()
        app2._save_var.set("should_not_save")
        app2._on_save_escape()
        assert app2._pending_save_pose is None
        assert app2.store.names() == ["my_grip"]
    finally:
        app2.close()
        del app2, r2
        gc.collect()


def test_r27_callback_traceback_preserves_app_and_helper_frames_without_pinning_tk() -> None:
    """OPUS-R26-2 / OPUS-R34-2: GUI callback errors and direct App method errors must preserve
    real app/main.py and nested helper frames (poll_helper, tick, step, direct_helper) directly
    in __traceback__ without __notes__ frame stripping, while pinning zero live TkappObject
    instances and surviving off-thread GC cleanly."""
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble() + """
import gc, sys, threading, traceback, tkinter as tk, _tkinter
from app.client import HandClient, ManualClock, SimLink
from app import main as app_main

gc.disable()
orig_tk = tk.Tk

def poll_helper():
    raise RuntimeError("boom from poll_helper")

class FailingPollLink(SimLink):
    def __init__(self):
        super().__init__(clock=ManualClock())
        self.calls = 0

    def poll(self, now_ms=None):
        if now_ms is None:
            self.calls += 1
            if self.calls == 1:
                return poll_helper()
        return super().poll(now_ms)

class ProbeTk(orig_tk):
    def mainloop(self, n=0):
        self.withdraw()
        self.after(140, self.quit)
        return super().mainloop(n)

def session():
    tk.Tk = ProbeTk
    try:
        link = FailingPollLink()
        assert app_main.run_gui(HandClient(link), link, "r27-tb-probe") == 0
        assert link.calls >= 2, link.calls
    finally:
        tk.Tk = orig_tk

session()
live = [type(o).__name__ for o in gc.get_objects() if isinstance(o, (orig_tk, tk.Misc, tk.Variable, app_main.App))]
assert live == [], f"leaked Tk/App objects: {live}"

# Direct App method error under context manager preserves real inner frames (pdb-compatible)
# without pinning any Tk/TkappObject after teardown
def direct_helper(now_ms=None):
    if now_ms is None:
        raise ValueError("direct helper failure")

def run_direct():
    r = orig_tk()
    r.withdraw()
    link = SimLink(clock=ManualClock())
    with app_main.App(r, HandClient(link), link) as app:
        app.link.poll = direct_helper
        try:
            app.step()
        except ValueError as exc:
            return exc
    raise AssertionError("expected ValueError")

direct_exc = run_direct()
tb_only = "".join(traceback.format_tb(direct_exc.__traceback__))
assert "app/main.py" in tb_only and "direct_helper" in tb_only and "in step" in tb_only, tb_only
assert not hasattr(direct_exc, "__notes__")
gc.collect()
def _assert_no_tkapp(roots):
    seen = set()
    q = list(roots)
    while q:
        obj = q.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        assert not isinstance(obj, _tkinter.TkappType), "retained live TkappObject"
        if isinstance(obj, type):
            continue
        for ref in gc.get_referents(obj):
            if not isinstance(ref, type):
                q.append(ref)

box = [direct_exc]
del direct_exc
_assert_no_tkapp(box)

def worker():
    box.clear()
    gc.collect()

t = threading.Thread(target=worker)
t.start()
t.join()
live_tk = [type(o).__name__ for o in gc.get_objects() if isinstance(o, (orig_tk, tk.Misc, tk.Variable, app_main.App))]
assert live_tk == [], f"leaked Tk/App objects after worker drop: {live_tk}"
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr, res.stderr
    assert "Exception in Tkinter callback" in res.stderr, res.stderr
    assert "RuntimeError: boom from poll_helper" in res.stderr, res.stderr
    assert "poll_helper" in res.stderr, res.stderr
    assert "app/main.py" in res.stderr, res.stderr
    assert "in step" in res.stderr and "in tick" in res.stderr, res.stderr


def test_r27_app_methods_preserve_inner_frames_o1_speed_and_survive_off_thread_gc(tmp_path: Path) -> None:
    """OPUS-R34-2: App methods must NOT be wrapped in @_clear_app_exc exception-surgery
    decorators, must preserve real inner frames without __notes__ stripping, must run in O(1)
    regardless of sys.last_exc chain depth, and must survive off-thread GC cleanly when
    managed by App's context manager or root.destroy()."""
    import sys

    from app import main as app_main

    for removed in (
        "_clear_app_exc",
        "_enter_app_exc_guard",
        "_restore_app_exc_guard",
        "_GUI_PROTECTED",
        "_GuiEntrySnapshot",
        "_record_detached_tb_note",
        "_DETACHED_TB_HEADER",
        "_restore_snapshot_state",
        "_restore_protected_links",
    ):
        assert not hasattr(app_main, removed), f"obsolete exception-surgery symbol still present: {removed}"

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble() + f"""
import gc, sys, threading, time, traceback, tkinter as tk, _tkinter
from pathlib import Path
from app.client import HandClient, ManualClock, SimLink
from app import main as app_main
from app.poses import PoseStore

gc.disable()
pfile = Path({str(tmp_path / "r27_methods.json")!r})

class _BoomEq:
    def __eq__(self, _other):
        raise RuntimeError("note eq boom")

def run_case(kind):
    r = tk.Tk()
    r.withdraw()
    link = SimLink(clock=ManualClock())
    with app_main.App(r, HandClient(link), link, store=PoseStore(pfile)) as app:
        try:
            if kind == "teleop_pose_set":
                app.teleop_pose = 123
            elif kind == "teleop_pose_get":
                app._teleop_lock = None
                _ = app.teleop_pose
            elif kind == "_clear_teleop":
                app.teleop_filter = None
                app._clear_teleop()
            elif kind == "_compose_status":
                app._compose_status(123)
            elif kind == "clear_stop_note":
                app.note = _BoomEq()
                app.clear_stop_note()
            elif kind == "commit_save_pose":
                app.save_pose()
                app._save_var = type("V", (), {{"get": lambda _s: (_ for _ in ()).throw(tk.TclError("commit boom"))}})()
                app.commit_save_pose()
            elif kind == "cancel_save_pose":
                app.save_pose()
                app._save_prompt = type("F", (), {{"pack_forget": lambda _s: (_ for _ in ()).throw(tk.TclError("cancel boom"))}})()
                app.cancel_save_pose()
        except BaseException as exc:
            return exc
    raise AssertionError(f"expected exception for {{kind}}")

# Deep sys.last_exc chain must add zero overhead to App methods
cur = RuntimeError("0")
for i in range(1, 400):
    nxt = RuntimeError(str(i))
    nxt.__context__ = cur
    cur = nxt
sys.last_exc = cur

r_perf = tk.Tk()
r_perf.withdraw()
lk_perf = SimLink(clock=ManualClock())
with app_main.App(r_perf, HandClient(lk_perf), lk_perf, store=PoseStore(pfile)) as app_perf:
    t0 = time.perf_counter()
    for _ in range(1000):
        app_perf.clear_stop_note()
    us_per_call = (time.perf_counter() - t0) * 1e6 / 1000
    assert us_per_call < 25.0, f"unexpected per-call overhead with deep sys.last_exc: {{us_per_call:.2f}} us"
del r_perf, lk_perf, app_perf

kinds = (
    "teleop_pose_set",
    "teleop_pose_get",
    "_clear_teleop",
    "_compose_status",
    "clear_stop_note",
    "commit_save_pose",
    "cancel_save_pose",
)
box = [run_case(k) for k in kinds]
gc.collect()
for k, exc in zip(kinds, box, strict=True):
    assert not hasattr(exc, "__notes__"), k
    assert "app/main.py" in "".join(traceback.format_tb(exc.__traceback__)), k
del k, exc

def _assert_no_tkapp(roots):
    seen = set()
    q = list(roots)
    while q:
        obj = q.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        assert not isinstance(obj, _tkinter.TkappType), "retained live TkappObject"
        if isinstance(obj, type):
            continue
        for ref in gc.get_referents(obj):
            if not isinstance(ref, type):
                q.append(ref)

_assert_no_tkapp(box)

def worker():
    box.clear()
    for a in ("last_exc", "last_value", "last_traceback", "last_type"):
        if hasattr(sys, a):
            delattr(sys, a)
    gc.collect()

t = threading.Thread(target=worker)
t.start()
t.join()
live_tk = [
    type(o).__name__
    for o in gc.get_objects()
    if isinstance(o, (tk.Tk, tk.Misc, tk.Variable, app_main.App))
]
assert live_tk == [], f"leaked Tk/App objects after worker drop: {{live_tk}}"
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr, res.stderr


def test_r27_session_sys_last_clears_indirect_refs_and_preserves_preexisting() -> None:
    """NEON-R26-3, OPUS-R31-3: run_gui()'s O(1) identity-snapshot teardown must clear
    session-created sys.last_* entries (including bound methods, C builtin methods,
    functools.partial, exc.__dict__, slotted wrappers, nested containers, closures, and cycles)
    on the Tk thread while leaving pre-existing sys.last_* entries (even with tracebacks from
    a module holding Tk globals) completely untouched."""
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble() + """
import functools, gc, sys, threading, tkinter as tk
from app.client import HandClient, ManualClock, SimLink
from app import main as app_main

gc.disable()
orig_tk = tk.Tk

class SlottedBox:
    __slots__ = ("ref",)
    def __init__(self, ref):
        self.ref = ref

def make_thread_exc(local_obj):
    box = []
    def tfn():
        held = local_obj
        try:
            raise RuntimeError("thread exc holding indirect Tk ref")
        except RuntimeError as exc:
            box.append(exc)
            _ = held
    t = threading.Thread(target=tfn)
    t.start()
    t.join()
    return box[0]

# 1. All indirect reference shapes in sys.last_* during run_gui() must be scrubbed on Tk thread
#    and survive off-thread GC without Tcl_AsyncDelete.
def run_indirect_case(kind):
    captured = {}
    orig_app_init = app_main.App.__init__

    def capture_app_init(self, *args, **kwargs):
        orig_app_init(self, *args, **kwargs)
        captured["app"] = self

    class InjectTk(orig_tk):
        def mainloop(self, n=0):
            self.withdraw()
            def _inject():
                app = captured["app"]
                if kind == "frame_bound_method_root_quit":
                    exc = make_thread_exc(self.quit)
                elif kind == "args_bound_method_app_tick":
                    exc = RuntimeError(app.tick)
                elif kind == "args_c_bound_method_tk_eval":
                    exc = RuntimeError(self.tk.eval)
                elif kind == "args_partial_app_tick":
                    exc = RuntimeError(functools.partial(app.tick))
                elif kind == "exc_dict_ref_root":
                    exc = RuntimeError("custom attr")
                    exc.ref = self
                elif kind == "nested_slotted_dict_key_and_cycle":
                    cyc = []
                    cyc.append(cyc)
                    cyc.append({SlottedBox(self): [1]})
                    exc = RuntimeError(cyc)
                elif kind == "closure_cell":
                    fn = lambda _a=app: _a  # noqa: E731
                    def outer(target):
                        return lambda: target
                    exc = RuntimeError(outer(app), fn)
                else:
                    raise AssertionError(kind)
                sys.last_exc = sys.last_value = exc
                sys.last_type = type(exc)
                sys.last_traceback = exc.__traceback__
                captured.clear()
            self.after(10, _inject)
            self.after(30, self.quit)
            return super().mainloop(n)

    tk.Tk = InjectTk
    app_main.App.__init__ = capture_app_init
    try:
        link = SimLink(clock=ManualClock())
        assert app_main.run_gui(HandClient(link), link, f"r27-{kind}") == 0
    finally:
        tk.Tk = orig_tk
        app_main.App.__init__ = orig_app_init
        captured.clear()

    assert not hasattr(sys, "last_exc"), f"{kind}: sys.last_exc was not scrubbed"
    assert not hasattr(sys, "last_value"), f"{kind}: sys.last_value was not scrubbed"
    live = [
        type(o).__name__
        for o in gc.get_objects()
        if isinstance(o, (orig_tk, tk.Misc, tk.Variable, app_main.App))
    ]
    assert live == [], f"{kind}: leaked Tk/App objects: {live}"

for kind in (
    "frame_bound_method_root_quit",
    "args_bound_method_app_tick",
    "args_c_bound_method_tk_eval",
    "args_partial_app_tick",
    "exc_dict_ref_root",
    "nested_slotted_dict_key_and_cycle",
    "closure_cell",
):
    run_indirect_case(kind)

# 2. Unrelated sys.last_exc WITH a real traceback from this module (whose module globals
#    temporarily reference a live Tk root) must NOT be falsely scrubbed!
def make_unrelated_exc():
    try:
        raise ValueError("unrelated prior error with tb")
    except ValueError as exc:
        return exc

sentinel = make_unrelated_exc()
sentinel_tb = sentinel.__traceback__
sys.last_exc = sys.last_value = sentinel
sys.last_type = ValueError
sys.last_traceback = sentinel_tb

GLOBAL_TK_REF = None
class PreserveUnrelatedTk(orig_tk):
    def mainloop(self, n=0):
        global GLOBAL_TK_REF
        GLOBAL_TK_REF = self
        self.withdraw()
        self.after(20, self.quit)
        return super().mainloop(n)

tk.Tk = PreserveUnrelatedTk
try:
    link = SimLink(clock=ManualClock())
    assert app_main.run_gui(HandClient(link), link, "r27-preserve") == 0
finally:
    tk.Tk = orig_tk
    GLOBAL_TK_REF = None

assert sys.last_exc is sentinel, "unrelated sys.last_exc with traceback was falsely scrubbed"
assert sys.last_traceback is sentinel_tb, "unrelated sys.last_traceback was falsely scrubbed"
live_after = [
    type(o).__name__
    for o in gc.get_objects()
    if isinstance(o, (orig_tk, tk.Misc, tk.Variable, app_main.App))
]
assert live_after == [], f"leaked Tk/App objects: {live_after}"

def worker():
    for attr in ("last_type", "last_value", "last_traceback", "last_exc"):
        if hasattr(sys, attr):
            delattr(sys, attr)
    gc.collect()

t = threading.Thread(target=worker)
t.start()
t.join()
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr, res.stderr


def test_r27_callback_exception_suppresses_closed_stderr() -> None:
    """CARBON-R26-2: _report_callback_exception must suppress (OSError, ValueError) when sys.stderr
    is closed or broken-pipe so recoverable Tk callback errors never abort root.mainloop()."""
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")

    script = _tk_subprocess_preamble() + """
import io, sys, tkinter as tk
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink

orig_tk = tk.Tk
closed_err = io.StringIO()
closed_err.close()

class ClosedStderrTk(orig_tk):
    def mainloop(self, n=0):
        self.withdraw()
        def _boom():
            raise RuntimeError("recoverable callback error with closed stderr")
        def _after_boom():
            self._survived = True
            self.quit()
        self.after(10, _boom)
        self.after(40, _after_boom)
        return super().mainloop(n)

tk.Tk = ClosedStderrTk
orig_stderr = sys.stderr
sys.stderr = closed_err
try:
    link = SimLink(clock=ManualClock())
    rc = app_main.run_gui(HandClient(link), link, "r27-closed-stderr")
finally:
    sys.stderr = orig_stderr
    tk.Tk = orig_tk

assert rc == 0, rc
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr, res.stderr


def test_r28_session_sys_last_zero_descriptors_and_sigint_restored() -> None:
    """NEON-R27-1, CARBON-R27-1, OPUS-R27-1, OPUS-R31-3: run_gui() teardown must never invoke
    user descriptors (__class__, __self__, __getattr__, args, exceptions, metaclass
    __getattribute__, or custom f_locals.values()) on pre-existing sys.last_* objects, must
    clear session-created hostile sys.last_* entries on the Tk thread, and must always restore
    the caller's SIGINT handler even if _clear_session_sys_last is interrupted."""
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble() + """
import gc, signal, sys, threading, types, tkinter as tk
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink

orig_tk = tk.Tk
calls = []

class TrapObj:
    @property
    def __class__(self):
        calls.append("TrapObj.__class__")
        raise RuntimeError("lazy proxy evaluated outside context")

    @property
    def __self__(self):
        calls.append("TrapObj.__self__")
        raise SystemExit(42)

class TrapGetattr:
    def __getattr__(self, name):
        calls.append(f"TrapGetattr.__getattr__({name!r})")
        raise AttributeError(name)

class CountingArgsExc(RuntimeError):
    @property
    def args(self):
        calls.append("CountingArgsExc.args")
        return ("counted",)

class BoomExceptionsExc(RuntimeError):
    @property
    def exceptions(self):
        calls.append("BoomExceptionsExc.exceptions")
        raise RuntimeError("unrelated .exceptions getter ran")

class BoomSelfBaseExc:
    @property
    def __self__(self):
        calls.append("BoomSelfBaseExc.__self__")
        raise SystemExit(42)

class TrapMeta(type):
    def __getattribute__(cls, name):
        calls.append(f"TrapMeta.__getattribute__({name!r})")
        return super().__getattribute__(name)

    @property
    def __flags__(cls):
        calls.append("TrapMeta.__flags__")
        raise RuntimeError("TrapMeta.__flags__ ran")

class TrapMetaExc(RuntimeError, metaclass=TrapMeta):
    pass

class TrapLocalsMap(dict):
    def values(self):
        calls.append("TrapLocalsMap.values")
        raise RuntimeError("f_locals.values() ran")

class RecMeta(type):
    def __hash__(cls):
        calls.append(("RecMeta.__hash__", cls.__name__))
        return super().__hash__()

    def __eq__(cls, other):
        calls.append(("RecMeta.__eq__", cls.__name__, getattr(other, "__name__", repr(other))))
        return super().__eq__(other)

class RecObj(metaclass=RecMeta):
    pass

class EvilMeta(type):
    def __hash__(cls):
        return hash(int)

    def __eq__(cls, other):
        return other is int

class EvilObj(metaclass=EvilMeta):
    def __init__(self, ref):
        self.ref = ref

class SelfMeta(type):
    def __eq__(cls, other):
        return other is types.MethodType

class PropSelfObj(metaclass=SelfMeta):
    @property
    def __self__(self):
        calls.append("PropSelfObj.__self__")
        raise RuntimeError("PropSelfObj.__self__ ran")

class DictSpoofMeta(type):
    def __hash__(cls):
        return hash(dict)

    def __eq__(cls, other):
        return other is dict

class DictSpoofObj(metaclass=DictSpoofMeta):
    def __bool__(self):
        calls.append("DictSpoofObj.__bool__")
        return False

    def __len__(self):
        calls.append("DictSpoofObj.__len__")
        return 0

class UnhashMeta(type):
    def __eq__(cls, other):
        return False

class UnhashObj(metaclass=UnhashMeta):
    pass

def make_unhash_with_tb():
    def inner():
        raise RuntimeError(UnhashObj())
    try:
        inner()
    except RuntimeError as exc:
        return exc

def make_custom_locals_exc():
    tm = TrapLocalsMap(a=1)
    try:
        exec("raise ValueError('custom locals')", {}, tm)
    except ValueError as exc:
        return exc

class QuickTk(orig_tk):
    def mainloop(self, n=0):
        self.withdraw()
        self.after(10, self.quit)
        return super().mainloop(n)

custom_sigint = lambda s, f: None  # noqa: E731
signal.signal(signal.SIGINT, custom_sigint)

trap_cases = [
    ValueError(TrapObj()),
    ValueError(TrapGetattr()),
    CountingArgsExc("prior"),
    BoomExceptionsExc("prior"),
    ValueError(BoomSelfBaseExc()),
    TrapMetaExc("prior"),
    make_custom_locals_exc(),
    RuntimeError(RecObj()),
    RuntimeError(PropSelfObj()),
    RuntimeError(DictSpoofObj()),
    make_unhash_with_tb(),
]

# 1. End-to-end run_gui() with each trap pre-set in sys.last_* must return 0, preserve
#    sys.last_* (including traceback), invoke zero user descriptors/metaclasses, and restore SIGINT.
tk.Tk = QuickTk
try:
    for case in trap_cases:
        calls.clear()
        orig_tb = BaseException.__traceback__.__get__(case)
        sys.last_exc = sys.last_value = case
        sys.last_type = type(case)
        sys.last_traceback = orig_tb
        link = SimLink(clock=ManualClock())
        rc = app_main.run_gui(HandClient(link), link, "r28-trap")
        assert rc == 0, rc
        assert calls == [], f"run_gui invoked user descriptors/metaclasses on {type(case).__name__}: {calls}"
        assert sys.last_exc is case, f"unrelated {type(case).__name__} was falsely scrubbed"
        assert sys.last_traceback is orig_tb, f"unrelated {type(case).__name__} traceback was lost"
        assert signal.getsignal(signal.SIGINT) is custom_sigint, "SIGINT handler not restored"

    for attr in ("last_exc", "last_value", "last_traceback", "last_type"):
        if hasattr(sys, attr):
            delattr(sys, attr)

    # 2. OPUS-R28-1 e2e: EvilMeta holding root injected during mainloop must be cleared
    #    so worker-thread release + gc.collect() exits 0 with zero Tcl_AsyncDelete.
    class EvilInjectTk(orig_tk):
        def mainloop(self, n=0):
            self.withdraw()
            def _inj():
                exc = RuntimeError(EvilObj(self))
                sys.last_exc = sys.last_value = exc
                sys.last_type = type(exc)
                sys.last_traceback = None
            self.after(10, _inj)
            self.after(25, self.quit)
            return super().mainloop(n)

    tk.Tk = EvilInjectTk
    link = SimLink(clock=ManualClock())
    assert app_main.run_gui(HandClient(link), link, "r29-evil-meta") == 0
    for attr in ("last_exc", "last_value", "last_traceback", "last_type"):
        assert not hasattr(sys, attr), f"EvilMeta sys.{attr} was not cleared"
    def _evil_worker():
        for attr in ("last_exc", "last_value", "last_traceback", "last_type"):
            if hasattr(sys, attr):
                delattr(sys, attr)
        gc.collect()
    th = threading.Thread(target=_evil_worker)
    th.start()
    th.join()
    tk.Tk = QuickTk

    # 3. Even if _restore_sys_last is interrupted by KeyboardInterrupt, SIGINT is restored
    #    and local Tk/App refs are still collected on the GUI thread.
    orig_restore = app_main._restore_sys_last
    restore_calls = [0]
    def interrupted_restore(pre_last):
        restore_calls[0] += 1
        if restore_calls[0] == 1:
            raise KeyboardInterrupt("simulated second SIGINT during sys.last_* cleanup")
        return orig_restore(pre_last)
    app_main._restore_sys_last = interrupted_restore
    try:
        link = SimLink(clock=ManualClock())
        raised = False
        try:
            app_main.run_gui(HandClient(link), link, "r28-sigint-interrupt")
        except KeyboardInterrupt:
            raised = True
        assert raised, "KeyboardInterrupt from interrupted teardown did not propagate"
        assert signal.getsignal(signal.SIGINT) is custom_sigint, "SIGINT not restored on teardown interrupt"
        live_int = [
            type(o).__name__
            for o in gc.get_objects()
            if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
        ]
        assert live_int == [], f"leaked Tk/App objects on interrupted teardown: {live_int}"
    finally:
        app_main._restore_sys_last = orig_restore
finally:
    tk.Tk = orig_tk
    for attr in ("last_exc", "last_value", "last_traceback", "last_type"):
        if hasattr(sys, attr):
            delattr(sys, attr)
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr, res.stderr


def test_r28_session_sys_last_clears_deep_refs_and_preserves_preexisting() -> None:
    """NEON-R27-3, CARBON-R27-2, OPUS-R27-2, OPUS-R31-3: run_gui()'s O(1) identity-snapshot
    teardown must clear session-created sys.last_* entries regardless of nesting depth, width,
    or container shape (deep tb_next/f_back >= 50, deep containers/attribute/__context__ chains,
    wide 60k containers, direct TkappType, C bound methods, PEP 688 memoryviews, heap classes,
    sys.last_type alone, function annotations/PEP 695 type params, tk.Image, int subclasses)
    while preserving pre-existing huge containers, heap exception subclasses, tk.TclError,
    released memoryviews, and deep unrelated tracebacks untouched."""
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble() + """
import gc, sys, threading, tkinter as tk
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink

gc.disable()
orig_tk = tk.Tk

class ChainNode:
    def __init__(self, nxt):
        self.next = nxt

class CustomBuf:
    def __init__(self, obj):
        self.obj = obj

    def __buffer__(self, flags):
        return memoryview(b"hand1")

class EvilInt(int):
    pass

def make_deep_tb_next(target, depth=50):
    def rec(n):
        if n == 0:
            held_inner = target
            _ = held_inner
            raise RuntimeError("deep tb_next")
        return rec(n - 1)
    try:
        rec(depth)
    except RuntimeError as exc:
        return exc

def make_deep_f_back(target, depth=50):
    held_outer = target
    def inner(n):
        if n == 0:
            raise RuntimeError("deep f_back")
        return inner(n - 1)
    try:
        inner(depth)
    except RuntimeError as exc:
        _ = held_outer
        return exc

def make_nested_list(target, depth=50):
    cur = target
    for _ in range(depth):
        cur = [cur]
    return RuntimeError(cur)

def make_node_chain(target, depth=50):
    cur = target
    for _ in range(depth):
        cur = ChainNode(cur)
    return RuntimeError(cur)

def make_context_chain(target, depth=50):
    cur = RuntimeError(target)
    for i in range(depth):
        nxt = RuntimeError(f"ctx-{i}")
        nxt.__context__ = cur
        cur = nxt
    return cur

def make_pep695_closure(target):
    def f[T: target]():
        return None
    return f

def run_e2e_scrub_case(kind):
    class InjectTk(orig_tk):
        def mainloop(self, n=0):
            self.withdraw()
            def _inject():
                set_type_only = False
                if kind == "direct_tkapp_after_gc":
                    exc = RuntimeError(self.tk)
                    gc.collect()
                elif kind == "c_bound_method_eval":
                    exc = RuntimeError(self.tk.eval)
                elif kind == "c_bound_method_repr":
                    exc = RuntimeError(self.tk.__repr__)
                elif kind == "pep688_memoryview":
                    exc = RuntimeError(memoryview(CustomBuf(self)))
                elif kind == "heap_class_exc":
                    class WidgetErr(RuntimeError):
                        widget = self
                    exc = WidgetErr("heap class ref")
                elif kind == "last_type_only":
                    class TypeOnlyErr(RuntimeError):
                        widget = self
                    sys.last_type = TypeOnlyErr
                    for a in ("last_exc", "last_value", "last_traceback"):
                        if hasattr(sys, a):
                            delattr(sys, a)
                    set_type_only = True
                elif kind == "fn_annotations":
                    def annotated(x):
                        return x
                    annotated.__annotations__ = {"r": self}
                    exc = RuntimeError(annotated)
                elif kind == "fn_type_params":
                    exc = RuntimeError(make_pep695_closure(self))
                elif kind == "tk_image":
                    exc = RuntimeError(tk.PhotoImage(master=self))
                elif kind == "evil_int_subclass":
                    ei = EvilInt(7)
                    ei.ref = self
                    exc = RuntimeError(ei)
                elif kind == "deep_tb_next_50":
                    exc = make_deep_tb_next(self, 50)
                elif kind == "deep_f_back_50":
                    exc = make_deep_f_back(self, 50)
                elif kind == "nested_list_50":
                    exc = make_nested_list(self, 50)
                elif kind == "node_chain_50":
                    exc = make_node_chain(self, 50)
                elif kind == "context_chain_50":
                    exc = make_context_chain(self, 50)
                elif kind == "shadowed_chain_first":
                    shared = [self]
                    chain = shared
                    for _ in range(29):
                        chain = [chain]
                    exc = RuntimeError((chain, shared))
                elif kind == "wide_sibling_starvation":
                    exc = RuntimeError([{} for _ in range(55_000)], [self])
                elif kind == "wide_60k_tail":
                    exc = RuntimeError([{} for _ in range(60_000)] + [self])
                elif kind == "wide_60k_nested_tail":
                    exc = RuntimeError([[1] for _ in range(60_000)] + [[self]])
                else:
                    raise AssertionError(kind)

                if not set_type_only:
                    sys.last_exc = sys.last_value = exc
                    sys.last_type = type(exc)
                    sys.last_traceback = exc.__traceback__
            self.after(10, _inject)
            self.after(30, self.quit)
            return super().mainloop(n)

    tk.Tk = InjectTk
    try:
        link = SimLink(clock=ManualClock())
        assert app_main.run_gui(HandClient(link), link, f"r28-{kind}") == 0
    finally:
        tk.Tk = orig_tk

    for attr in ("last_exc", "last_value", "last_traceback", "last_type"):
        assert not hasattr(sys, attr), f"{kind}: sys.{attr} was not scrubbed"
    live = [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]
    assert live == [], f"{kind}: leaked Tk/App objects: {live}"

for kind in (
    "direct_tkapp_after_gc",
    "c_bound_method_eval",
    "c_bound_method_repr",
    "pep688_memoryview",
    "heap_class_exc",
    "last_type_only",
    "fn_annotations",
    "fn_type_params",
    "tk_image",
    "evil_int_subclass",
    "deep_tb_next_50",
    "deep_f_back_50",
    "nested_list_50",
    "node_chain_50",
    "context_chain_50",
    "shadowed_chain_first",
    "wide_sibling_starvation",
    "wide_60k_tail",
    "wide_60k_nested_tail",
):
    run_e2e_scrub_case(kind)

gc.collect()

# Preservation controls: unrelated huge containers, heap Exception subclass, tk.TclError,
# released/bytes memoryviews, and 50-frame unrelated traceback must remain untouched even when
# module global GLOBAL_TK_REF temporarily references the live Tk root.
GLOBAL_TK_REF = None

class UnrelatedHeapExc(ValueError):
    def read_global(self):
        return GLOBAL_TK_REF

def make_unrelated_50_tb():
    def rec(n):
        if n == 0:
            raise UnrelatedHeapExc("unrelated 50-frame error")
        return rec(n - 1)
    try:
        rec(50)
    except UnrelatedHeapExc as exc:
        return exc

released_mv = memoryview(bytearray(b"abc"))
released_mv.release()

class PreserveUnrelatedTk(orig_tk):
    def mainloop(self, n=0):
        global GLOBAL_TK_REF
        GLOBAL_TK_REF = self
        self.withdraw()
        self.after(15, self.quit)
        return super().mainloop(n)

preserve_cases = [
    RuntimeError([{} for _ in range(60_000)]),
    RuntimeError([{"k": i} for i in range(60_000)]),
    make_unrelated_50_tb(),
    tk.TclError("unrelated tcl error"),
    RuntimeError(memoryview(b"abc"), released_mv),
]

for sentinel in preserve_cases:
    sys.last_exc = sys.last_value = sentinel
    sys.last_type = type(sentinel)
    sys.last_traceback = sentinel.__traceback__
    tk.Tk = PreserveUnrelatedTk
    try:
        link = SimLink(clock=ManualClock())
        assert app_main.run_gui(HandClient(link), link, "r28-preserve") == 0
    finally:
        tk.Tk = orig_tk
        GLOBAL_TK_REF = None
    assert sys.last_exc is sentinel, f"unrelated {type(sentinel).__name__} was falsely scrubbed"
    assert sys.last_type is type(sentinel)
    live_after = [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]
    assert live_after == [], f"leaked Tk/App objects after preserve: {live_after}"

def worker():
    for attr in ("last_type", "last_value", "last_traceback", "last_exc"):
        if hasattr(sys, attr):
            delattr(sys, attr)
    gc.collect()

t = threading.Thread(target=worker)
t.start()
t.join()
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr, res.stderr


def test_r28_hostile_exceptions_escaping_run_gui_trigger_zero_hooks_and_survive_off_thread_gc() -> None:
    """NEON-R27-2, CARBON-R27-3, OPUS-R34-2: Hostile exceptions (raising properties on
    __notes__, add_note, __traceback__, __cause__, __context__, exceptions) and exceptions
    with non-list __notes__ or nested ExceptionGroups escaping run_gui() must trigger zero
    user properties, preserve their real type/attributes/tracebacks, pin zero TkappObject
    instances, and survive off-thread GC cleanly."""
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble() + """
import gc, sys, threading, tkinter as tk, _tkinter
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink

gc.disable()
orig_tk = tk.Tk
hostile_calls = []

class HostileExc(RuntimeError):
    @property
    def __notes__(self):
        hostile_calls.append("__notes__")
        raise SystemExit(91)

    @property
    def add_note(self):
        hostile_calls.append("add_note")
        raise SystemExit(92)

    @property
    def __traceback__(self):
        hostile_calls.append("__traceback__")
        raise SystemExit(93)

    @property
    def __cause__(self):
        hostile_calls.append("__cause__")
        raise SystemExit(94)

    @property
    def __context__(self):
        hostile_calls.append("__context__")
        raise SystemExit(95)

    @property
    def exceptions(self):
        hostile_calls.append("exceptions")
        raise SystemExit(96)

def trigger_run_gui(make_exc):
    class BombTk(orig_tk):
        def title(self, s=None):
            raise make_exc()
    tk.Tk = BombTk
    try:
        link = SimLink(clock=ManualClock())
        try:
            app_main.run_gui(HandClient(link), link, "r28-hostile")
            raise AssertionError("run_gui() did not raise")
        except BaseException as got:
            return got
    finally:
        tk.Tk = orig_tk
        gc.collect()

def assert_no_live_tkapp(roots, label):
    seen = set()
    q = list(roots)
    while q:
        obj = q.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        assert not isinstance(obj, _tkinter.TkappType), f"{label}: retained live TkappObject"
        if isinstance(obj, type):
            continue
        for ref in gc.get_referents(obj):
            if not isinstance(ref, type):
                q.append(ref)

def make_kb():
    e = KeyboardInterrupt("ctrl-c")
    e.__notes__ = ("immutable tuple note",)
    return e

def make_rt():
    e = RuntimeError("bad notes")
    e.__notes__ = ()
    return e

def make_se():
    e = SystemExit(7)
    e.__notes__ = 123
    return e

def make_eg():
    child = ValueError("child")
    child.__notes__ = ("child tuple",)
    eg = ExceptionGroup("grp", [child])
    eg.__notes__ = ("grp tuple",)
    return eg

kept = []
got_kb = trigger_run_gui(make_kb)
assert type(got_kb) is KeyboardInterrupt and got_kb.__notes__ == ("immutable tuple note",)
kept.append(got_kb)

got_rt = trigger_run_gui(make_rt)
assert type(got_rt) is RuntimeError and got_rt.__notes__ == ()
kept.append(got_rt)

got_se = trigger_run_gui(make_se)
assert type(got_se) is SystemExit and got_se.code == 7 and got_se.__notes__ == 123
kept.append(got_se)

hostile_calls.clear()
got_hostile = trigger_run_gui(lambda: HostileExc("hostile"))
assert type(got_hostile) is HostileExc
assert hostile_calls == [], f"HostileExc properties triggered: {hostile_calls}"
kept.append(got_hostile)

got_eg = trigger_run_gui(make_eg)
assert type(got_eg) is ExceptionGroup and got_eg.__notes__ == ("grp tuple",)
kept.append(got_eg)

assert_no_live_tkapp(kept, "hostile_kept")

def worker():
    kept.clear()
    gc.collect()

t = threading.Thread(target=worker)
t.start()
t.join()
assert [o for o in gc.get_objects() if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))] == []
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr, res.stderr


def test_r30_real_sigint_harness_is_hermetic_under_inherited_sig_ign(tmp_path: Path) -> None:
    """OPUS-R29-3 & OPUS-R30-3: Prove the real-SIGINT subprocess harness test passes when child
    pytest inherits SIG_IGN (using a single timeout constant with outer >= inner + margin)."""
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    sigign_inner_timeout_s = 120
    sigign_outer_timeout_s = sigign_inner_timeout_s + 30
    launcher = tmp_path / "sigign_pytest_launcher.py"
    launcher.write_text(
        f"""
import signal, subprocess, sys
signal.signal(signal.SIGINT, signal.SIG_IGN)
res = subprocess.run(
    [
        sys.executable,
        "-B",
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "-W",
        "error",
        "tests/test_audit_20261207_fw_app.py::test_r19_deep_h1fw_m7_run_gui_sigint_sends_stop_and_closes_port",
    ],
    cwd={str(ROOT)!r},
    capture_output=True,
    text=True,
    timeout={sigign_inner_timeout_s},
)
if res.returncode != 0:
    sys.stderr.write(res.stdout + res.stderr)
sys.exit(res.returncode)
"""
    )
    sigign_res = subprocess.run(
        [sys.executable, "-B", str(launcher)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=sigign_outer_timeout_s,
    )
    assert sigign_res.returncode == 0, (sigign_res.returncode, sigign_res.stdout, sigign_res.stderr)


def test_r32_identity_snapshot_teardown_opaque_pins_preservation_and_zero_monkeypatch() -> None:
    """OPUS-R31-1..4, CARBON-R31-1..2, NEON-R31-1..3:
    1. Obsolete CPython/NumPy heap-forensics internals are deleted and process-global
       _tkinter.create is never monkeypatched before, during, or after run_gui(); worker-thread
       tk.Tcl() and macOS background Tk hook (tk.Tcl() before tk.Tk(), withdrawn Tk/Toplevel)
       remain intact.
    2. Session-created sys.last_* pinning root/tkapp/StringVar through opaque non-GC C objects
       (zlib.decompressobj(zdict=...) & .copy(), buffered np.nditer with arr[0]=None, and
       PyCapsule) is unconditionally cleared on the GUI thread in O(1), leaving 0 live Tk/App
       objects and exiting 0 with zero Tcl_AsyncDelete on subsequent worker-thread GC.
    3. Pre-existing sys.last_* (bz2.BZ2Compressor(), plain RuntimeError with traceback,
       zlib.compressobj(), np.zeros(2).flags, _array_converter([123]), and cq.Vector when
       installed) is preserved untouched across run_gui() even alongside live tk.Tk(), live
       tk.Tcl() + register()/StringVar.trace_add(), coexisting App, live TkttType timers,
       caller-local destroyed tk.Tk(), escaping RuntimeError("boom", self.tk) /
       RuntimeError("boom", self), and GLOBAL_TUP / GLOBAL_DICT holding Tk refs.
    4. OPUS-R31-4 (K2): _clear_exc_frames, _record_detached_tb_note, and @_clear_app_exc
       execute zero user __eq__/__hash__ hooks on EvilKey2(str) hash-colliding with "__notes__"."""
    import sys

    pytest.importorskip("numpy")
    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import bz2, ctypes, gc, sys, threading, zlib, numpy as np, tkinter as tk, _tkinter
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink

try:
    import cadquery as cq
    _CQ_VEC = cq.Vector(1, 2, 3)
except Exception:
    _CQ_VEC = None

# 0. Verify obsolete heap-forensics subsystem symbols are completely removed.
for removed in (
    "_read_ptr_at",
    "_read_pyobj_at",
    "_scan_tk_ref",
    "_has_unaccounted_opaque_tk_pin",
    "_obj_has_tk_ref",
    "_scrub_sys_last_tk",
    "_TK_SCAN_KNOWN_NON_GC_TYPES",
):
    assert not hasattr(app_main, removed), f"obsolete forensics symbol still present: {removed}"

# 1. Verify macOS background-only Tk hook supports tk.Tcl() before first tk.Tk(), and
#    starts Tk / Toplevel windows withdrawn on darwin.
t_pre = tk.Tcl()
assert t_pre.eval("expr {6 * 7}") == "42"
del t_pre
r_bg = tk.Tk()
try:
    if sys.platform == "darwin":
        assert r_bg.state() == "withdrawn", r_bg.state()
        dlg_bg = tk.Toplevel(r_bg)
        assert dlg_bg.state() == "withdrawn", dlg_bg.state()
        dlg_bg.destroy()
        del dlg_bg
finally:
    r_bg.destroy()
    del r_bg

gc.disable()
orig_tk = tk.Tk

def live_tk_names():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

# 2. Process-global _tkinter.create is NEVER monkeypatched before, during, or after run_gui(),
#    and a worker thread creating & collecting its own tk.Tcl() during run_gui() succeeds cleanly.
orig_create = _tkinter.create
create_checks = []
worker_errs = []
orig_app_init = app_main.App.__init__

def checked_app_init(self, *args, **kwargs):
    create_checks.append(("app_init", _tkinter.create is orig_create))
    return orig_app_init(self, *args, **kwargs)

class CreateCheckTk(orig_tk):
    def __init__(self, *args, **kwargs):
        create_checks.append(("tk_init_before", _tkinter.create is orig_create))
        super().__init__(*args, **kwargs)
        create_checks.append(("tk_init_after", _tkinter.create is orig_create))

    def mainloop(self, n=0):
        create_checks.append(("mainloop_entry", _tkinter.create is orig_create))
        def _inside():
            create_checks.append(("mainloop_cb", _tkinter.create is orig_create))
            def _worker_tcl():
                try:
                    t_w = tk.Tcl()
                    assert t_w.eval("expr {1 + 1}") == "2"
                    del t_w
                    gc.collect()
                except BaseException as exc:
                    worker_errs.append(exc)
            th = threading.Thread(target=_worker_tcl)
            th.start()
            th.join()
            self.quit()
        self.after(10, _inside)
        return super().mainloop(n)

tk.Tk = CreateCheckTk
app_main.App.__init__ = checked_app_init
try:
    link = SimLink(clock=ManualClock())
    assert app_main.run_gui(HandClient(link), link, "r32-no-monkeypatch") == 0
finally:
    tk.Tk = orig_tk
    app_main.App.__init__ = orig_app_init

assert _tkinter.create is orig_create
assert create_checks and all(ok for _, ok in create_checks), create_checks
assert worker_errs == [], worker_errs
assert live_tk_names() == [], live_tk_names()

# 3. Opaque non-GC pins set in sys.last_* DURING run_gui() are unconditionally cleared on the
#    GUI thread in O(1): zlib.decompressobj(zdict=...) & .copy(), buffered np.nditer with
#    arr[0]=None, and PyCapsule holding root / self.tk / StringVar(self).
PyCapsule_New = ctypes.pythonapi.PyCapsule_New
PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
PyCapsule_New.restype = ctypes.py_object
PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
PyCapsule_GetPointer.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
PyCapsule_GetPointer.restype = ctypes.c_void_p
Py_IncRef = ctypes.pythonapi.Py_IncRef
Py_IncRef.argtypes = [ctypes.py_object]
Py_DecRef = ctypes.pythonapi.Py_DecRef
Py_DecRef.argtypes = [ctypes.c_void_p]

@ctypes.PYFUNCTYPE(None, ctypes.c_void_p)
def _CAP_DTOR(cap_ptr):
    ptr = PyCapsule_GetPointer(cap_ptr, None)
    if ptr:
        Py_DecRef(ptr)

def make_pycapsule(obj):
    Py_IncRef(obj)
    return PyCapsule_New(id(obj), None, ctypes.cast(_CAP_DTOR, ctypes.c_void_p))

class Buf(bytearray):
    pass

class BytesSub(bytes):
    pass

def run_opaque_pin_case(kind):
    class InjectOpaqueTk(orig_tk):
        def mainloop(self, n=0):
            def _inject():
                if kind == "zlib_zdict_root":
                    b = Buf(b"abc")
                    b.pin = self
                    holder = zlib.decompressobj(zdict=b)
                elif kind == "zlib_zdict_copy_root":
                    b = Buf(b"abc")
                    b.pin = self
                    holder = zlib.decompressobj(zdict=b).copy()
                elif kind == "zlib_zdict_tkapp":
                    b = Buf(b"abc")
                    b.pin = self.tk
                    holder = zlib.decompressobj(zdict=b)
                elif kind == "zlib_zdict_bytessub":
                    b = BytesSub(b"abc")
                    b.pin = self
                    holder = zlib.decompressobj(zdict=b)
                elif kind == "zlib_zdict_memoryview":
                    b = Buf(b"abc")
                    b.pin = self.tk
                    holder = zlib.decompressobj(zdict=memoryview(b))
                elif kind == "zlib_zdict_np_metadata":
                    arr = np.zeros(4, dtype=np.dtype(np.uint8, metadata={"w": self}))
                    holder = zlib.decompressobj(zdict=arr)
                elif kind == "nditer_buffered_root":
                    arr = np.empty(4, dtype=object)
                    arr[0] = self
                    holder = np.nditer(
                        arr[::2],
                        flags=["buffered", "refs_ok"],
                        op_flags=[["readonly", "contig", "aligned"]],
                        buffersize=2,
                    )
                    arr[0] = None
                    del arr
                elif kind == "nditer_buffered_tkapp":
                    arr = np.empty(4, dtype=object)
                    arr[0] = self.tk
                    holder = np.nditer(
                        arr[::2],
                        flags=["buffered", "refs_ok"],
                        op_flags=[["readonly", "contig", "aligned"]],
                        buffersize=2,
                    )
                    arr[0] = None
                    del arr
                elif kind == "pycapsule_root":
                    holder = make_pycapsule(self)
                elif kind == "pycapsule_tkapp":
                    holder = make_pycapsule(self.tk)
                elif kind == "pycapsule_stringvar":
                    holder = make_pycapsule(tk.StringVar(master=self, value="pinned"))
                else:
                    raise AssertionError(kind)
                exc = RuntimeError(holder)
                sys.last_exc = sys.last_value = exc
                sys.last_type = RuntimeError
                sys.last_traceback = None
            self.after(10, _inject)
            self.after(25, self.quit)
            return super().mainloop(n)

    tk.Tk = InjectOpaqueTk
    try:
        link = SimLink(clock=ManualClock())
        assert app_main.run_gui(HandClient(link), link, f"r32-{kind}") == 0
    finally:
        tk.Tk = orig_tk

    for attr in ("last_exc", "last_value", "last_traceback", "last_type"):
        assert not hasattr(sys, attr), f"{kind}: sys.{attr} was not cleared"
    assert live_tk_names() == [], f"{kind}: leaked Tk/App objects: {live_tk_names()}"

for kind in (
    "zlib_zdict_root",
    "zlib_zdict_copy_root",
    "zlib_zdict_tkapp",
    "zlib_zdict_bytessub",
    "zlib_zdict_memoryview",
    "zlib_zdict_np_metadata",
    "nditer_buffered_root",
    "nditer_buffered_tkapp",
    "pycapsule_root",
    "pycapsule_tkapp",
    "pycapsule_stringvar",
):
    run_opaque_pin_case(kind)

# 4. Pre-existing sys.last_* is preserved untouched across ALL R31 false-positive scenarios!
def make_plain_with_tb():
    try:
        raise RuntimeError("pre-existing plain error")
    except RuntimeError as exc:
        return exc

def build_preexisting_payloads(full=False):
    items = [
        ("bz2", RuntimeError(bz2.BZ2Compressor())),
        ("plain_tb", make_plain_with_tb()),
    ]
    if full:
        items.extend(
            [
                ("zlib_comp", RuntimeError(zlib.compressobj())),
                ("np_flags", RuntimeError(np.zeros(2).flags)),
                ("ac_123", RuntimeError(np._core._multiarray_umath._array_converter([123]))),
            ]
        )
    if _CQ_VEC is not None:
        items.append(("cq_vec", RuntimeError(_CQ_VEC)))
    return items

class QuickTk(orig_tk):
    def mainloop(self, n=0):
        self.after(10, self.quit)
        return super().mainloop(n)

def assert_preserved_across_run(label, tk_cls=QuickTk, *, expect_exc=None, full=False):
    for pl_name, exc in build_preexisting_payloads(full=full):
        orig_tb = BaseException.__traceback__.__get__(exc)
        sys.last_exc = sys.last_value = exc
        sys.last_type = type(exc)
        sys.last_traceback = orig_tb
        tk.Tk = tk_cls
        caught = None
        try:
            link = SimLink(clock=ManualClock())
            rc = app_main.run_gui(HandClient(link), link, f"r32-pres-{label}-{pl_name}")
            if expect_exc is None:
                assert rc == 0, rc
        except RuntimeError as e:
            caught = e
        finally:
            tk.Tk = orig_tk
        if expect_exc is not None:
            assert caught is not None and caught.args[0] == expect_exc, (label, caught)
            del caught
        assert sys.last_exc is exc, f"{label}/{pl_name}: sys.last_exc clobbered"
        assert sys.last_value is exc, f"{label}/{pl_name}: sys.last_value clobbered"
        assert sys.last_type is type(exc), f"{label}/{pl_name}: sys.last_type clobbered"
        assert sys.last_traceback is orig_tb, f"{label}/{pl_name}: sys.last_traceback clobbered"

# 4a. Live global & local tk.Tk() with Button/Scale/StringVar trace
GLOBAL_LIVE_ROOT = orig_tk()
GLOBAL_LIVE_BTN = tk.Button(GLOBAL_LIVE_ROOT, command=lambda: None)
GLOBAL_LIVE_SCALE = tk.Scale(GLOBAL_LIVE_ROOT, command=lambda _v: None)
GLOBAL_LIVE_SV = tk.StringVar(master=GLOBAL_LIVE_ROOT, value="v")
GLOBAL_LIVE_TRACE = GLOBAL_LIVE_SV.trace_add("write", lambda *_a: None)
try:
    def _with_local_live_tk():
        local_root = orig_tk()
        local_btn = tk.Button(local_root, command=lambda: None)
        try:
            assert_preserved_across_run("live_tk", full=True)
        finally:
            local_root.destroy()
            del local_btn, local_root
    _with_local_live_tk()
finally:
    GLOBAL_LIVE_SV.trace_remove("write", GLOBAL_LIVE_TRACE)
    GLOBAL_LIVE_ROOT.destroy()
    del GLOBAL_LIVE_BTN, GLOBAL_LIVE_SCALE, GLOBAL_LIVE_SV, GLOBAL_LIVE_ROOT
gc.collect()

# 4b. Live tk.Tcl() + register()/createcommand() AND live tk.Tcl() + StringVar.trace_add()
G_TCL = tk.Tcl()
G_TCL_REG = G_TCL.register(lambda: "ok")
G_TCL.createcommand("r32_cmd", lambda: 1)
G_TCL_SV = tk.StringVar(master=G_TCL, value="tcl")
G_TCL_TR = G_TCL_SV.trace_add("write", lambda *_a: None)
try:
    def _with_local_tcl():
        local_tcl = tk.Tcl()
        assert_preserved_across_run("live_tcl")
        del local_tcl
    _with_local_tcl()
finally:
    G_TCL_SV.trace_remove("write", G_TCL_TR)
    G_TCL.deletecommand(G_TCL_REG)
    G_TCL.tk.deletecommand("r32_cmd")
    del G_TCL_SV, G_TCL_REG, G_TCL
gc.collect()

# 4c. Coexisting live App(other_root, ...)
r_ap = orig_tk()
lk_ap = SimLink(clock=ManualClock())
other_app = app_main.App(r_ap, HandClient(lk_ap), lk_ap)
try:
    assert_preserved_across_run("coexisting_app")
finally:
    other_app.close()
    del other_app, r_ap, lk_ap
gc.collect()

# 4d. Live _tkinter.TkttType timer
r_tt = orig_tk()
tt = r_tt.tk.createtimerhandler(60000, lambda: None)
try:
    assert_preserved_across_run("live_tktt")
finally:
    tt.deletetimerhandler()
    r_tt.destroy()
    del tt, r_tt
gc.collect()

# 4e. Caller local holding destroyed tk.Tk() (both pre-existing and captured from session)
def _check_caller_local_destroyed_tk():
    old_root = orig_tk()
    old_root.destroy()
    held = []
    class KeepLocalTk(orig_tk):
        def mainloop(self, n=0):
            held.append(self)
            self.after(10, self.quit)
            return super().mainloop(n)
    try:
        assert_preserved_across_run("caller_local_destroyed", tk_cls=KeepLocalTk)
    finally:
        held.clear()
        del old_root
_check_caller_local_destroyed_tk()
gc.collect()

# 4f. Escaping RuntimeError("boom", self.tk) and RuntimeError("boom", self)
class BombTitleTkapp(orig_tk):
    def title(self, string=None):
        raise RuntimeError("boom", self.tk)

class BombTitleRoot(orig_tk):
    def title(self, string=None):
        raise RuntimeError("boom", self)

assert_preserved_across_run("escaping_tkapp", tk_cls=BombTitleTkapp, expect_exc="boom", full=True)
assert_preserved_across_run("escaping_root", tk_cls=BombTitleRoot, expect_exc="boom")
gc.collect()

# 4g. GLOBAL_TUP = ("tag", tk_ref) and GLOBAL_DICT = {"k": tk_ref} (untracked after gc.collect())
GLOBAL_TUP = None
GLOBAL_DICT = None
class GlobalUntrackedTk(orig_tk):
    def mainloop(self, n=0):
        global GLOBAL_TUP, GLOBAL_DICT
        GLOBAL_TUP = ("tag", self.tk)
        GLOBAL_DICT = {"k": self.tk, "r": self}
        gc.collect()
        self.after(10, self.quit)
        return super().mainloop(n)

try:
    assert_preserved_across_run("global_tup_dict", tk_cls=GlobalUntrackedTk)
finally:
    GLOBAL_TUP = None
    GLOBAL_DICT = None
gc.collect()

# 4h. Partial update during run_gui(): all four sys.last_* attributes are atomically
#     restored to their exact entry snapshot (OPUS-R32-1, NEON-R32-2) while session
#     exceptions/tracebacks are cleared and finalized on the GUI thread.
sentinel_pre = ValueError("pre-existing sentinel")
sys.last_exc = sentinel_pre
sys.last_value = sentinel_pre
sys.last_type = ValueError
sys.last_traceback = None

class PartialUpdateTk(orig_tk):
    def mainloop(self, n=0):
        def _inj():
            e = RuntimeError(self)
            sys.last_value = e
            sys.last_type = RuntimeError
            sys.last_traceback = e.__traceback__
        self.after(10, _inj)
        self.after(25, self.quit)
        return super().mainloop(n)

tk.Tk = PartialUpdateTk
try:
    link = SimLink(clock=ManualClock())
    assert app_main.run_gui(HandClient(link), link, "r32-partial-update") == 0
finally:
    tk.Tk = orig_tk
assert sys.last_exc is sentinel_pre
assert sys.last_value is sentinel_pre
assert sys.last_type is ValueError
assert sys.last_traceback is None
assert live_tk_names() == [], live_tk_names()

# 5. OPUS-R31-4 (K2): Zero user __eq__/__hash__ hooks in _clear_exc_locals and run_gui()
#    on EvilKey2(str) colliding with "__notes__".
k2_calls = []
k2_armed = False

class EvilKey2(str):
    def __hash__(self):
        if k2_armed:
            k2_calls.append("EvilKey2.__hash__")
        return hash("__notes__")

    def __eq__(self, other):
        if k2_armed:
            k2_calls.append(("EvilKey2.__eq__", other))
        return False

try:
    raise RuntimeError("k2-absent")
except RuntimeError as e_k2:
    e_k2.__dict__[EvilKey2("collide_absent")] = 1
    k2_calls.clear()
    k2_armed = True
    try:
        app_main._clear_exc_locals(e_k2)
    finally:
        k2_armed = False
    assert k2_calls == [], f"OPUS-R31-4 K2 absent hook leaked: {k2_calls}"
    assert BaseException.__traceback__.__get__(e_k2) is not None

class BombK2Tk(orig_tk):
    def title(self, s=None):
        global k2_armed
        err = RuntimeError("k2-run-gui")
        err.__dict__[EvilKey2("collide_gui")] = 1
        k2_calls.clear()
        k2_armed = True
        raise err

k2_calls.clear()
k2_armed = False
caught_k2 = None
tk.Tk = BombK2Tk
try:
    try:
        link = SimLink(clock=ManualClock())
        app_main.run_gui(HandClient(link), link, "r32-k2")
    except RuntimeError as got:
        caught_k2 = got
finally:
    k2_armed = False
    tk.Tk = orig_tk
assert caught_k2 is not None
assert k2_calls == [], f"OPUS-R31-4 K2 run_gui hook leaked: {k2_calls}"
gc.collect()
assert live_tk_names() == [], live_tk_names()

# Final worker-thread GC drop -> must exit 0 with zero Tcl_AsyncDelete!
def worker():
    for attr in ("last_type", "last_value", "last_traceback", "last_exc"):
        if hasattr(sys, attr):
            delattr(sys, attr)
    gc.collect()

th = threading.Thread(target=worker)
th.start()
th.join()
del caught_k2
gc.collect()
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr, res.stderr


def test_r32_concurrent_evilstr_ndarray_mutation_during_teardown_pythonmalloc_debug() -> None:
    """OPUS-R31-2 & OPUS-R31-3: Under PYTHONMALLOC=debug with a tight switch interval, a
    background thread concurrently mutating an EvilStr-keyed structured ndarray in sys.last_*
    during run_gui() teardown (both pre-existing and session-injected) must exit 0 with zero
    segfault/bus error, zero EvilStr hooks, and zero Tcl_AsyncDelete."""
    import os
    import sys

    pytest.importorskip("numpy")
    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, sys, threading, numpy as np, tkinter as tk
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink

sys.setswitchinterval(1e-6)
orig_tk = tk.Tk
main_ident = threading.get_ident()

evil_main_calls = []
evil_armed = False

class EvilStr(str):
    def __hash__(self):
        if evil_armed and threading.get_ident() == main_ident:
            evil_main_calls.append("hash")
        return super().__hash__()

    def __eq__(self, other):
        if evil_armed and threading.get_ident() == main_ident:
            evil_main_calls.append("eq")
        return super().__eq__(other)

class Victim:
    pass

dt = np.dtype([(EvilStr("x"), object)])
arr = np.empty(1, dtype=dt)
arr[0] = (Victim(),)

stop = threading.Event()
iters = [0]

def mutator():
    while not stop.is_set():
        arr[0] = (Victim(),)
        iters[0] += 1

class QuickTk(orig_tk):
    def mainloop(self, n=0):
        self.after(5, self.quit)
        return super().mainloop(n)

class InjectArrTk(orig_tk):
    def mainloop(self, n=0):
        def _inj():
            exc = RuntimeError(arr, arr[0])
            sys.last_exc = sys.last_value = exc
            sys.last_type = RuntimeError
            sys.last_traceback = None
        self.after(2, _inj)
        self.after(8, self.quit)
        return super().mainloop(n)

th = threading.Thread(target=mutator)
th.start()
try:
    evil_armed = True
    # 1. Pre-existing EvilStr structured ndarray in sys.last_exc during concurrent mutation
    pre_exc = RuntimeError(arr)
    sys.last_exc = sys.last_value = pre_exc
    sys.last_type = RuntimeError
    sys.last_traceback = None
    tk.Tk = QuickTk
    for i in range(5):
        link = SimLink(clock=ManualClock())
        assert app_main.run_gui(HandClient(link), link, f"r32-uaf-pre-{i}") == 0
        assert sys.last_exc is pre_exc

    for attr in ("last_exc", "last_value", "last_traceback", "last_type"):
        if hasattr(sys, attr):
            delattr(sys, attr)

    # 2. Session-injected EvilStr structured ndarray + void scalar during concurrent mutation
    tk.Tk = InjectArrTk
    for i in range(5):
        link = SimLink(clock=ManualClock())
        assert app_main.run_gui(HandClient(link), link, f"r32-uaf-inj-{i}") == 0
        assert not hasattr(sys, "last_exc")
finally:
    evil_armed = False
    tk.Tk = orig_tk
    stop.set()
    th.join()

assert iters[0] > 0, iters
assert evil_main_calls == [], f"EvilStr hooks ran on GUI thread during teardown: {evil_main_calls}"
live = [
    type(o).__name__
    for o in gc.get_objects()
    if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
]
assert live == [], f"leaked Tk/App objects: {live}"

def worker():
    for attr in ("last_type", "last_value", "last_traceback", "last_exc"):
        if hasattr(sys, attr):
            delattr(sys, attr)
    gc.collect()

w = threading.Thread(target=worker)
w.start()
w.join()
"""
    env = dict(os.environ)
    env["PYTHONMALLOC"] = "debug"
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr, res.stderr


def test_r33_atomic_sys_last_restore_and_caller_exception_preservation() -> None:
    """OPUS-R32-1, NEON-R32-2, CARBON-R32-1:
    1. Atomic 4-attribute sys.last_* restoration across same-class second-root stock
       report_callback_exception overwrite (traceback.print_last() works after run_gui()),
       same-class None-traceback overwrite, and mid-session deletion.
    2. Pre-existing caller exceptions and tracebacks (sys.last_* and active sys.exc_info()[1])
       remain intact (tracebacks, frame locals, zero user hooks) across recoverable Tk
       callbacks, App.step(), escaping run_gui() errors, _import_tk() failures, cross-slot
       sys.last_* aliasing, explicit __cause__ chaining, ExceptionGroup([pre_exc, session_exc]),
       EvilKey2/TrapExc, and nested run_gui() calls, with zero Tcl_AsyncDelete on worker GC."""
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, io, sys, threading, traceback, tkinter as tk
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink

gc.disable()
orig_tk = tk.Tk
ATTRS = ("last_exc", "last_value", "last_traceback", "last_type")

def live_tk_names():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

def clear_sys_last():
    for a in ATTRS:
        if hasattr(sys, a):
            delattr(sys, a)

def run_with_tk(tk_cls, title):
    tk.Tk = tk_cls
    try:
        lk = SimLink(clock=ManualClock())
        return app_main.run_gui(HandClient(lk), lk, title)
    finally:
        tk.Tk = orig_tk

def raise_caller_pre(msg="caller's pre-existing error"):
    marker = {"caller_frame_alive": True, "msg": msg}
    _ = marker
    raise RuntimeError(msg)

def capture_caller_pre(msg="caller's pre-existing error"):
    try:
        raise_caller_pre(msg)
    except RuntimeError as e:
        return e

# ==============================================================================
# 1. OPUS-R32-1 & NEON-R32-2: Atomic 4-attribute sys.last_* restoration
# ==============================================================================

# 1a. Opus Probe A: pre-existing RuntimeError overwritten by a second root's stock
#     Tk.report_callback_exception raising a SAME-CLASS RuntimeError.
clear_sys_last()
e0 = capture_caller_pre("caller's pre-existing error")
tb0 = e0.__traceback__
sys.last_exc = sys.last_value = e0
sys.last_type = RuntimeError
sys.last_traceback = tb0

class SecondRootSameClassTk(orig_tk):
    def mainloop(self, n=0):
        def _spawn():
            other = orig_tk()
            def bad():
                raise RuntimeError("callback error on a second Tk root")
            other.after(0, bad)
            other.update()
            other.destroy()
            self.quit()
        self.after(10, _spawn)
        return super().mainloop(n)

assert run_with_tk(SecondRootSameClassTk, "r33-opus-probeA") == 0
assert sys.last_exc is e0
assert sys.last_value is e0
assert sys.last_type is RuntimeError
assert sys.last_traceback is tb0
assert e0.__traceback__ is tb0
assert tb0.tb_next is not None and tb0.tb_next.tb_frame.f_locals["marker"]["caller_frame_alive"] is True
buf = io.StringIO()
traceback.print_last(file=buf)
assert "caller's pre-existing error" in buf.getvalue(), buf.getvalue()
assert live_tk_names() == [], live_tk_names()

# 1b. Neon Probe A2: same-type overwrite with None traceback never leaves torn triple.
clear_sys_last()
e_old = RuntimeError("old")
sys.last_exc = sys.last_value = e_old
sys.last_type = RuntimeError
sys.last_traceback = None

class SameTypeNoneTbTk(orig_tk):
    def mainloop(self, n=0):
        def _cb():
            e_sess = RuntimeError(self)
            sys.last_exc = sys.last_value = e_sess
            sys.last_type = RuntimeError
            sys.last_traceback = None
        self.after(10, _cb)
        self.after(20, self.quit)
        return super().mainloop(n)

assert run_with_tk(SameTypeNoneTbTk, "r33-neon-probeA2") == 0
assert sys.last_exc is e_old
assert sys.last_value is e_old
assert sys.last_type is RuntimeError
assert sys.last_traceback is None
assert live_tk_names() == [], live_tk_names()

# 1c. Mid-session deletion of pre-existing sys.last_* is atomically restored.
class DeleteSysLastTk(orig_tk):
    def mainloop(self, n=0):
        def _cb():
            clear_sys_last()
        self.after(10, _cb)
        self.after(20, self.quit)
        return super().mainloop(n)

assert run_with_tk(DeleteSysLastTk, "r33-delete-restore") == 0
assert sys.last_exc is e_old
assert sys.last_value is e_old
assert sys.last_type is RuntimeError
assert sys.last_traceback is None
assert live_tk_names() == [], live_tk_names()

# ==============================================================================
# 2. CARBON-R32-1: Caller exception & traceback preservation across run_gui()
# ==============================================================================

# 2a. Caller invokes run_gui() inside `except` block; recoverable Tk callback raises ValueError.
clear_sys_last()
try:
    raise_caller_pre("carbon-case1")
except RuntimeError as pre1:
    tb1 = pre1.__traceback__
    sys.last_exc = sys.last_value = pre1
    sys.last_type = RuntimeError
    sys.last_traceback = tb1
    class CbRaiseTk(orig_tk):
        def mainloop(self, n=0):
            def _cb():
                raise ValueError("transient cb error")
            self.after(5, _cb)
            self.after(15, self.quit)
            return super().mainloop(n)
    assert run_with_tk(CbRaiseTk, "r33-carbon-1") == 0
    assert sys.last_exc is pre1 and sys.last_traceback is tb1
    assert pre1.__traceback__ is tb1
    assert not hasattr(pre1, "__notes__")
    assert tb1.tb_next is not None and tb1.tb_next.tb_frame.f_locals["marker"]["msg"] == "carbon-case1"
    assert live_tk_names() == [], live_tk_names()

# 2b. Active `except` block WITHOUT sys.last_* set + App.step() raising inside run_gui().
clear_sys_last()
orig_step = app_main.App.step
step_raised = [0]
try:
    raise_caller_pre("carbon-app-step")
except RuntimeError as pre_step:
    tb_step = pre_step.__traceback__
    def failing_step(self):
        step_raised[0] += 1
        if step_raised[0] == 1:
            raise ValueError("transient step error")
        return orig_step(self)
    class WaitTickTk(orig_tk):
        def mainloop(self, n=0):
            self.after(120, self.quit)
            return super().mainloop(n)
    app_main.App.step = failing_step
    try:
        assert run_with_tk(WaitTickTk, "r33-carbon-step") == 0
    finally:
        app_main.App.step = orig_step
    assert step_raised[0] >= 1
    assert pre_step.__traceback__ is tb_step
    assert not hasattr(pre_step, "__notes__")
    assert tb_step.tb_next is not None and tb_step.tb_next.tb_frame.f_locals["marker"]["msg"] == "carbon-app-step"
    assert live_tk_names() == [], live_tk_names()

# 2c. Caller invokes run_gui() inside `except` block; escaping RuntimeError from root.title().
clear_sys_last()
try:
    raise_caller_pre("carbon-case2")
except RuntimeError as pre2:
    tb2 = pre2.__traceback__
    sys.last_exc = sys.last_value = pre2
    sys.last_type = RuntimeError
    sys.last_traceback = tb2
    class BombTitleTk(orig_tk):
        def title(self, string=None):
            raise RuntimeError("boom", self.tk)
    caught_2 = None
    try:
        run_with_tk(BombTitleTk, "r33-carbon-2")
    except RuntimeError as e_esc:
        caught_2 = e_esc
    assert caught_2 is not None and caught_2.args[0] == "boom"
    assert caught_2.__context__ is pre2
    assert "title" in "".join(traceback.format_tb(caught_2.__traceback__))
    assert sys.last_exc is pre2 and sys.last_traceback is tb2
    assert pre2.__traceback__ is tb2
    assert not hasattr(pre2, "__notes__")
    assert tb2.tb_next is not None and tb2.tb_next.tb_frame.f_locals["marker"]["msg"] == "carbon-case2"
    del caught_2
    gc.collect()
    assert live_tk_names() == [], live_tk_names()

# 2d. Active `except` block when _import_tk() fails BEFORE tk.Tk().
clear_sys_last()
orig_import_tk = app_main._import_tk
try:
    raise_caller_pre("carbon-import-tk")
except RuntimeError as pre_imp:
    tb_imp = pre_imp.__traceback__
    def bad_import_tk():
        raise RuntimeError("GUI/Tk unavailable (simulated)")
    app_main._import_tk = bad_import_tk
    try:
        lk = SimLink(clock=ManualClock())
        caught_imp = None
        try:
            app_main.run_gui(HandClient(lk), lk, "r33-carbon-import-tk")
        except RuntimeError as e_imp:
            caught_imp = e_imp
    finally:
        app_main._import_tk = orig_import_tk
    assert caught_imp is not None and caught_imp.__context__ is pre_imp
    assert pre_imp.__traceback__ is tb_imp
    assert not hasattr(pre_imp, "__notes__")
    assert tb_imp.tb_next is not None and tb_imp.tb_next.tb_frame.f_locals["marker"]["msg"] == "carbon-import-tk"
    del caught_imp

# 2e. Cross-slot sys.last_value -> sys.last_exc aliasing.
clear_sys_last()
pre3 = capture_caller_pre("carbon-case3")
tb3 = pre3.__traceback__
sys.last_type, sys.last_value, sys.last_traceback = RuntimeError, pre3, tb3

class CrossSlotAliasTk(orig_tk):
    def mainloop(self, n=0):
        self.after(5, lambda: setattr(sys, "last_exc", sys.last_value))
        self.after(15, self.quit)
        return super().mainloop(n)

assert run_with_tk(CrossSlotAliasTk, "r33-carbon-3") == 0
assert not hasattr(sys, "last_exc")
assert sys.last_value is pre3 and sys.last_type is RuntimeError and sys.last_traceback is tb3
assert pre3.__traceback__ is tb3
assert tb3.tb_next is not None and tb3.tb_next.tb_frame.f_locals["marker"]["msg"] == "carbon-case3"
assert live_tk_names() == [], live_tk_names()

# 2f. `raise SessionError() from pre_last_exc` stored in sys.last_value.
clear_sys_last()
pre4 = capture_caller_pre("carbon-case4")
tb4 = pre4.__traceback__
sys.last_exc = sys.last_value = pre4
sys.last_type = RuntimeError
sys.last_traceback = tb4

class ChainFromPreTk(orig_tk):
    def mainloop(self, n=0):
        def _chain():
            try:
                raise ValueError("session err", self.tk) from sys.last_exc
            except ValueError as e2:
                sys.last_value = e2
        self.after(5, _chain)
        self.after(15, self.quit)
        return super().mainloop(n)

assert run_with_tk(ChainFromPreTk, "r33-carbon-4") == 0
assert sys.last_exc is pre4 and sys.last_value is pre4 and sys.last_type is RuntimeError and sys.last_traceback is tb4
assert pre4.__traceback__ is tb4
assert tb4.tb_next is not None and tb4.tb_next.tb_frame.f_locals["marker"]["msg"] == "carbon-case4"
assert live_tk_names() == [], live_tk_names()

# 2g. ExceptionGroup("g", [pre_last_exc, session_exc]) both in sys.last_exc AND escaping run_gui().
clear_sys_last()
pre5 = capture_caller_pre("carbon-case5-eg")
tb5 = pre5.__traceback__
sys.last_exc = sys.last_value = pre5
sys.last_type = RuntimeError
sys.last_traceback = tb5

class GroupSysLastTk(orig_tk):
    def mainloop(self, n=0):
        def _grp():
            _pin = self
            try:
                raise ValueError("sess-sub", _pin)
            except ValueError as s_sub:
                eg = ExceptionGroup("g", [pre5, s_sub])
                sys.last_exc = sys.last_value = eg
                sys.last_type = ExceptionGroup
                sys.last_traceback = eg.__traceback__
        self.after(5, _grp)
        self.after(15, self.quit)
        return super().mainloop(n)

assert run_with_tk(GroupSysLastTk, "r33-carbon-5a") == 0
assert sys.last_exc is pre5 and sys.last_value is pre5 and sys.last_traceback is tb5
assert pre5.__traceback__ is tb5 and not hasattr(pre5, "__notes__")
assert tb5.tb_next is not None and tb5.tb_next.tb_frame.f_locals["marker"]["msg"] == "carbon-case5-eg"
assert live_tk_names() == [], live_tk_names()

class GroupEscapingTk(orig_tk):
    def title(self, string=None):
        _pin = self
        try:
            raise ValueError("sess-esc-sub")
        except ValueError as s_sub:
            _ = _pin
            raise ExceptionGroup("esc-g", [pre5, s_sub])

caught_eg = None
try:
    run_with_tk(GroupEscapingTk, "r33-carbon-5b")
except ExceptionGroup as eg_out:
    caught_eg = eg_out
assert caught_eg is not None
assert caught_eg.exceptions[0] is pre5
assert pre5.__traceback__ is tb5 and not hasattr(pre5, "__notes__")
assert tb5.tb_next is not None and tb5.tb_next.tb_frame.f_locals["marker"]["msg"] == "carbon-case5-eg"
del caught_eg
gc.collect()
assert live_tk_names() == [], live_tk_names()

# 2h. EvilKey2(str) colliding with "__notes__" AND TrapExc as active pre-existing exception -> zero user hooks.
clear_sys_last()
ek_calls = []
ek_armed = False
trap_hooks = []
trap_armed = False

class TrapMeta(type):
    def __instancecheck__(cls, inst):
        if trap_armed:
            trap_hooks.append("meta.__instancecheck__")
        return super().__instancecheck__(inst)
    def __subclasscheck__(cls, sub):
        if trap_armed:
            trap_hooks.append("meta.__subclasscheck__")
        return super().__subclasscheck__(sub)

class TrapExc(RuntimeError, metaclass=TrapMeta):
    def __getattribute__(self, name):
        if trap_armed:
            trap_hooks.append(("__getattribute__", name))
        return super().__getattribute__(name)
    def __setattr__(self, name, val):
        if trap_armed:
            trap_hooks.append(("__setattr__", name))
        return super().__setattr__(name, val)
    def __eq__(self, other):
        if trap_armed:
            trap_hooks.append("__eq__")
        return super().__eq__(other)
    def __hash__(self):
        if trap_armed:
            trap_hooks.append("__hash__")
        return super().__hash__()

class EvilKey2(str):
    def __hash__(self):
        if ek_armed:
            ek_calls.append("hash")
        return hash("__notes__")
    def __eq__(self, other):
        if ek_armed:
            ek_calls.append("eq")
        return False

def raise_evil_pre():
    keep = "evil_keep"
    _ = keep
    err = TrapExc("evil-pre")
    err.__dict__[EvilKey2("collide")] = 1
    raise err

try:
    raise_evil_pre()
except TrapExc as pre_ev:
    tb_ev = BaseException.__traceback__.__get__(pre_ev)
    sys.last_exc = pre_ev
    class BombEvilTk(orig_tk):
        def title(self, string=None):
            raise ValueError("esc-under-evil", self.tk)
    class ChainEvilTk(orig_tk):
        def mainloop(self, n=0):
            def _cb():
                e_s = ValueError("chain-under-evil", self)
                BaseException.__cause__.__set__(e_s, pre_ev)
                sys.last_exc = sys.last_value = e_s
            self.after(5, _cb)
            self.after(15, self.quit)
            return super().mainloop(n)
    ek_calls.clear()
    trap_hooks.clear()
    ek_armed = True
    trap_armed = True
    caught_ev = None
    try:
        try:
            run_with_tk(BombEvilTk, "r33-carbon-evil-esc")
        except ValueError as e_out:
            caught_ev = e_out
        assert run_with_tk(ChainEvilTk, "r33-carbon-evil-chain") == 0
    finally:
        ek_armed = False
        trap_armed = False
    assert caught_ev is not None and caught_ev.__context__ is pre_ev
    assert ek_calls == [], ek_calls
    assert trap_hooks == [], trap_hooks
    assert sys.last_exc is pre_ev
    assert BaseException.__traceback__.__get__(pre_ev) is tb_ev
    assert tb_ev.tb_next is not None and tb_ev.tb_next.tb_frame.f_locals["keep"] == "evil_keep"
    del caught_ev
    gc.collect()
    assert live_tk_names() == [], live_tk_names()

# 2i. Nested run_gui() inside active `except` block composes cleanly.
clear_sys_last()
try:
    raise_caller_pre("carbon-nested")
except RuntimeError as pre_nest:
    tb_nest = pre_nest.__traceback__
    sys.last_exc = sys.last_value = pre_nest
    sys.last_type = RuntimeError
    sys.last_traceback = tb_nest
    class InnerTk(orig_tk):
        def mainloop(self, n=0):
            def _inner_cb():
                raise ValueError("inner-cb")
            self.after(5, _inner_cb)
            self.after(15, self.quit)
            return super().mainloop(n)
    class OuterTk(orig_tk):
        def mainloop(self, n=0):
            def _outer_cb():
                try:
                    run_with_tk(InnerTk, "r33-nested-inner")
                finally:
                    self.after(10, self.quit)
                raise KeyError("outer-cb")
            self.after(5, _outer_cb)
            return super().mainloop(n)
    assert run_with_tk(OuterTk, "r33-nested-outer") == 0
    assert sys.last_exc is pre_nest and sys.last_traceback is tb_nest
    assert pre_nest.__traceback__ is tb_nest and not hasattr(pre_nest, "__notes__")
    assert tb_nest.tb_next is not None and tb_nest.tb_next.tb_frame.f_locals["marker"]["msg"] == "carbon-nested"
    assert live_tk_names() == [], live_tk_names()

# Final worker-thread GC drop -> must exit 0 with zero Tcl_AsyncDelete!
def worker():
    clear_sys_last()
    gc.collect()

th = threading.Thread(target=worker)
th.start()
th.join()
gc.collect()
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr, res.stderr


def test_r35_ownership_boundary_teardown_resilience_and_round34_council_regressions() -> None:
    """OPUS-R34-1/2, NEON-R34-1/2/3, CARBON-R34-1/2, NEON-R33-2:
    1. NEON-R34-1 & CARBON-R34-1: Caught-exception normal returns (Carbon P1C, Neon Probe A,
       Carbon P2A / Neon Probe B) and different-exception escapes (Neon Probe C3, Carbon P2B
       with App context manager) leave 0 live Tk/TkappObject instances and exit 0 with zero
       Tcl_AsyncDelete on worker-thread GC.
    2. NEON-R34-2: BaseException (KeyboardInterrupt) inside App._cancel_tick() during run_gui()
       App.close() teardown (Probe D2), during WM_DELETE_WINDOW app.close() (Probe D3), and
       during App.__init__ failure cleanup (Probe E) still destroys root, clears _default_root,
       cancels Tcl timers, runs _clear_tk_refs(), and survives worker-thread GC.
    3. NEON-R33-2: BaseException interrupting root.destroy() in run_gui()'s fallback _teardown()
       (both single retry and persistent KiCycleDestroyTk) cleans up root and survives worker GC.
    4. CARBON-R34-2: _import_tk() ImportError and KeyboardInterrupt inside run_gui() still send
       hc.stop(), close link, and restore sys.last_*.
    5. OPUS-R34-1 & OPUS-R34-2 & NEON-R34-3: Dead modal Toplevel unwind code and thread-local
       _GUI_PROTECTED are deleted; direct App calls preserve active caller exc_info / sys.last_*
       and full inner tracebacks; fresh-thread run_gui() interrupt raises no AttributeError;
       running run_gui() on a worker thread, retaining an escaped exception on the main thread,
       and running gc.collect() on a third thread exits 0 with printable traceback."""
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    # Static check for OPUS-R34-1 (no modal Toplevel unwind code left in app/main.py)
    import ast

    main_src = (ROOT / "app" / "main.py").read_text()
    for dead in ("_hand1_unwind_toplevels", "_hand1_bgerror", "_unwind_toplevels", "simpledialog"):
        assert dead not in main_src, f"dead modal symbol still in app/main.py: {dead}"
    tree = ast.parse(main_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in ("Toplevel", "wait_window", "grab_set", "askstring"), node.attr
        elif isinstance(node, ast.Name):
            assert node.id not in ("Toplevel", "simpledialog"), node.id

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import builtins, gc, signal, sys, threading, traceback, unittest.mock as mock, tkinter as tk
from app import main as app_main
from app.client import HandClient, LinkError, ManualClock, SimLink
from cad import kinematics as K

gc.disable()
orig_tk = tk.Tk
ATTRS = ("last_exc", "last_value", "last_traceback", "last_type")

def live_tk_only():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image))
    ]

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

def clear_sys_last():
    for a in ATTRS:
        if hasattr(sys, a):
            delattr(sys, a)

def run_with_tk(tk_cls, title):
    tk.Tk = tk_cls
    try:
        lk = SimLink(clock=ManualClock())
        return app_main.run_gui(HandClient(lk), lk, title)
    finally:
        tk.Tk = orig_tk

# ==============================================================================
# 1. NEON-R34-1 & CARBON-R34-1: Caught-exception & different-exception worker GC
# ==============================================================================

# 1a. Carbon P1C: direct App, sys.last_exc caught in app.step(), r.destroy() without app.close()
clear_sys_last()
try:
    raise LinkError("p1c-outer")
except LinkError as e:
    sys.last_exc = sys.last_value = e
    sys.last_type, sys.last_traceback = LinkError, e.__traceback__
    del e
r = orig_tk()
lk = SimLink(clock=ManualClock())
lk.request = mock.Mock(side_effect=sys.last_exc)
a = app_main.App(r, HandClient(lk), lk)
a.step()
r.destroy()
del a, r, lk
gc.collect()
assert live_tk_only() == [], live_tk_only()
def _w_p1c():
    sys.last_exc.__traceback__ = None
    gc.collect()
t = threading.Thread(target=_w_p1c); t.start(); t.join()

# 1b. Neon Probe A: direct App, active sys.exc_info() LinkError caught in app.send_stop(), r.destroy()
clear_sys_last()
try:
    raise LinkError("probe-a-active")
except LinkError as active_e:
    r = orig_tk()
    lk = SimLink(clock=ManualClock())
    lk.request = mock.Mock(side_effect=active_e)
    a = app_main.App(r, HandClient(lk), lk)
    a.send_stop()
    r.destroy()
    del a, r, lk
    gc.collect()
    assert live_tk_only() == [], live_tk_only()
    box_a = [active_e]
def _w_pa():
    box_a.clear()
    gc.collect()
t = threading.Thread(target=_w_pa); t.start(); t.join()

# 1c. Carbon P2A / Neon Probe B: in-run_gui temp App catches sys.last_exc, destroys TempTk mid-session
clear_sys_last()
try:
    raise LinkError("p2a-pre")
except LinkError as e:
    sys.last_exc = sys.last_value = e
    sys.last_type, sys.last_traceback = LinkError, e.__traceback__
    del e

class TempTk(orig_tk):
    pass

class OuterP2ATk(orig_tk):
    def mainloop(self, n=0):
        def _cb():
            other = TempTk()
            lk_t = SimLink(clock=ManualClock())
            lk_t.request = mock.Mock(side_effect=sys.last_exc)
            ta = app_main.App(other, HandClient(lk_t), lk_t)
            ta.step()
            other.destroy()
            del ta, other, lk_t
            gc.collect()
            def _w():
                sys.last_exc.__traceback__ = None
                gc.collect()
            th = threading.Thread(target=_w); th.start(); th.join()
            self.quit()
        self.after(10, _cb)
        return super().mainloop(n)

assert run_with_tk(OuterP2ATk, "r35-p2a") == 0
assert live_tk_and_app() == [], live_tk_and_app()

# 1d. Neon Probe C3: in-run_gui temp App.enable() catches pre_exc then escapes with different RuntimeError
clear_sys_last()
try:
    raise LinkError("probe-c3-pre")
except LinkError as e:
    sys.last_exc = sys.last_value = e
    sys.last_type, sys.last_traceback = LinkError, e.__traceback__
    del e

class OuterC3Tk(orig_tk):
    def mainloop(self, n=0):
        def _cb():
            other = TempTk()
            lk_t = SimLink(clock=ManualClock())
            lk_t.request = mock.Mock(side_effect=sys.last_exc)
            ta = app_main.App(other, HandClient(lk_t), lk_t)
            ta._set_status = lambda _t: (_ for _ in ()).throw(RuntimeError("diff-exc"))
            try:
                ta.enable()
            except RuntimeError:
                pass
            other.destroy()
            del ta, other, lk_t
            gc.collect()
            def _w():
                sys.last_exc.__traceback__ = None
                gc.collect()
            th = threading.Thread(target=_w); th.start(); th.join()
            self.quit()
        self.after(10, _cb)
        return super().mainloop(n)

assert run_with_tk(OuterC3Tk, "r35-c3") == 0
assert live_tk_and_app() == [], live_tk_and_app()

# 1e. Carbon P2B with App context manager: user closure pins TempTk, raises sys.last_exc, masks with ValueError
clear_sys_last()
try:
    raise RuntimeError("p2b-pre")
except RuntimeError as e:
    sys.last_exc = sys.last_value = e
    sys.last_type, sys.last_traceback = RuntimeError, e.__traceback__
    del e

class OuterP2BTk(orig_tk):
    def mainloop(self, n=0):
        def _cb():
            other = TempTk()
            lk_t = SimLink(clock=ManualClock())
            with app_main.App(other, HandClient(lk_t), lk_t) as ta:
                def _inner():
                    pin = other
                    _ = pin
                    raise sys.last_exc
                def _fn():
                    try:
                        _inner()
                    except RuntimeError:
                        raise ValueError("masks-pre-exc")
                try:
                    ta.call(_fn)
                except ValueError:
                    pass
            del ta, other, lk_t
            gc.collect()
            def _w():
                sys.last_exc.__traceback__ = None
                gc.collect()
            th = threading.Thread(target=_w); th.start(); th.join()
            self.quit()
        self.after(10, _cb)
        return super().mainloop(n)

assert run_with_tk(OuterP2BTk, "r35-p2b") == 0
assert live_tk_and_app() == [], live_tk_and_app()

# ==============================================================================
# 2. NEON-R34-2: BaseException inside _cancel_tick() during App.close() & App.__init__()
# ==============================================================================

# 2a. Probe D2: KeyboardInterrupt in after_cancel during run_gui() teardown App.close()
clear_sys_last()
class KiCancelTk(orig_tk):
    def after_cancel(self, id):
        raise KeyboardInterrupt("ki in after_cancel")
    def mainloop(self, n=0):
        self.after(10, self.quit)
        return super().mainloop(n)

caught_d2 = False
try:
    run_with_tk(KiCancelTk, "r35-d2")
except KeyboardInterrupt:
    caught_d2 = True
assert caught_d2 is True
gc.collect()
assert getattr(tk, "_default_root", None) is None
assert live_tk_and_app() == [], f"Probe D2 leaked: {live_tk_and_app()}"

# 2b. Probe D3: Single KeyboardInterrupt in after_cancel during WM_DELETE_WINDOW app.close()
clear_sys_last()
ki_once = [0]
class KiCancelOnceTk(orig_tk):
    def after_cancel(self, id):
        if ki_once[0] == 0:
            ki_once[0] += 1
            raise KeyboardInterrupt("ki during WM_DELETE_WINDOW")
        return super().after_cancel(id)
    def mainloop(self, n=0):
        self.after(10, lambda: self.tk.call(self.protocol("WM_DELETE_WINDOW")))
        return super().mainloop(n)

caught_d3 = False
try:
    run_with_tk(KiCancelOnceTk, "r35-d3")
except KeyboardInterrupt:
    caught_d3 = True
assert caught_d3 is True and ki_once[0] == 1
gc.collect()
assert getattr(tk, "_default_root", None) is None
assert live_tk_and_app() == [], f"Probe D3 leaked: {live_tk_and_app()}"

# 2c. Probe E: KeyboardInterrupt in after_cancel during App.__init__ failure cleanup still runs _clear_tk_refs()
clear_sys_last()
class KiInitCancelTk(orig_tk):
    def after_cancel(self, id):
        raise KeyboardInterrupt("ki in init cancel")

r_e = KiInitCancelTk()
lk_e = SimLink(clock=ManualClock())
app_box_e = []
orig_init_ui = app_main.App._init_ui
def fail_after_timer(self, *args, **kwargs):
    app_box_e.append(self)
    orig_init_ui(self, *args, **kwargs)
    raise RuntimeError("init boom after timer")

app_main.App._init_ui = fail_after_timer
caught_e = False
try:
    try:
        app_main.App(r_e, HandClient(lk_e), lk_e)
    except KeyboardInterrupt:
        caught_e = True
finally:
    app_main.App._init_ui = orig_init_ui
    app_main._destroy_tk_root(r_e)
    del r_e, lk_e
assert caught_e is True and len(app_box_e) == 1
assert app_box_e[0].root is None and app_box_e[0].vars == {} and app_box_e[0].canvas is None
app_box_e.clear()
gc.collect()
assert live_tk_and_app() == [], f"Probe E leaked: {live_tk_and_app()}"

# ==============================================================================
# 3. NEON-R33-2: Fallback _teardown() root.destroy() interrupted by BaseException
# ==============================================================================
clear_sys_last()
orig_refresh = app_main.App.refresh_list
custom_sig = lambda signum, frame: None
prev_sig = signal.signal(signal.SIGINT, custom_sig)

def fail_refresh(self):
    raise RuntimeError("mid-init failure after Tk widgets created")

destroy_calls = [0]
class KiOnceDestroyTk(orig_tk):
    def destroy(self):
        destroy_calls[0] += 1
        if destroy_calls[0] == 1:
            raise KeyboardInterrupt("simulated second SIGINT inside fallback root.destroy()")
        return super().destroy()

app_main.App.refresh_list = fail_refresh
ki_2a = False
try:
    try:
        run_with_tk(KiOnceDestroyTk, "r35-neon-2a")
    except KeyboardInterrupt:
        ki_2a = True
finally:
    app_main.App.refresh_list = orig_refresh
    cur_sig = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, prev_sig)
assert ki_2a is True and destroy_calls[0] == 2 and cur_sig is custom_sig
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

prev_sig_2b = signal.signal(signal.SIGINT, custom_sig)
class KiCycleDestroyTk(orig_tk):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._cycle_child = tk.Frame(self)

    def destroy(self):
        keep_child = next(iter(self.children.values()), None)
        for _name, child in list(self.children.items()):
            if child is not keep_child:
                child.destroy()
            else:
                for sub in list(child.children.values()):
                    sub.destroy()
        try:
            self.tk.call("destroy", self._w)
        except Exception:
            pass
        raise KeyboardInterrupt("persistent KI leaving root.children <-> child.master cycle and stale _default_root")

app_main.App.refresh_list = fail_refresh
ki_2b = False
try:
    try:
        run_with_tk(KiCycleDestroyTk, "r35-neon-2b")
    except KeyboardInterrupt:
        ki_2b = True
finally:
    app_main.App.refresh_list = orig_refresh
    cur_sig_2b = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, prev_sig_2b)
assert ki_2b is True and cur_sig_2b is custom_sig
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# ==============================================================================
# 4. CARBON-R34-2: _import_tk() ImportError and KeyboardInterrupt run full teardown
# ==============================================================================
class TrackingSimLink(SimLink):
    def __init__(self):
        super().__init__(clock=ManualClock())
        self.closed = False
    def close(self):
        self.closed = True

orig_import = builtins.__import__
for mode, expected_exc in (("importerror", RuntimeError), ("sigint", KeyboardInterrupt)):
    clear_sys_last()
    sentinel_last = KeyError("keep-me")
    sys.last_exc = sys.last_value = sentinel_last
    sys.last_type = KeyError
    sys.last_traceback = None
    lk_imp = TrackingSimLink()
    hc_imp = HandClient(lk_imp)
    hc_imp.set_pose(K.home_pose())
    hc_imp.enable()
    assert lk_imp.sim.enabled is True

    def _bad_import(name, *a, _mode=mode, **kw):
        if name == "tkinter.ttk" or (name == "tkinter" and len(a) >= 3 and a[2] and "ttk" in a[2]):
            sys.last_value = ValueError("polluted-during-import")
            if _mode == "importerror":
                raise ImportError("cannot import name ttk")
            raise KeyboardInterrupt("early sigint during _import_tk")
        return orig_import(name, *a, **kw)

    builtins.__import__ = _bad_import
    caught_imp = None
    try:
        try:
            app_main.run_gui(hc_imp, lk_imp, f"r35-import-{mode}")
        except expected_exc as exc:
            caught_imp = exc
    finally:
        builtins.__import__ = orig_import
    assert caught_imp is not None, mode
    assert lk_imp.sim.enabled is False, (mode, lk_imp.sim.enabled)
    assert lk_imp.closed is True, (mode, lk_imp.closed)
    assert sys.last_value is sentinel_last and sys.last_exc is sentinel_last, mode

# ==============================================================================
# 5. NEON-R34-3 & OPUS-R34-2: Fresh-thread interrupt + direct App except preservation
# ==============================================================================
# 5a. Fresh thread interrupted before _run_gui_body raises KeyboardInterrupt (never AttributeError)
fresh_errs = []
orig_imp_tk = app_main._import_tk
def ki_import_tk():
    raise KeyboardInterrupt("fresh-thread ki")
app_main._import_tk = ki_import_tk
def _fresh_worker():
    lk_f = TrackingSimLink()
    try:
        app_main.run_gui(HandClient(lk_f), lk_f, "fresh-thread")
    except BaseException as exc:
        fresh_errs.append((type(exc).__name__, lk_f.closed))
try:
    th_f = threading.Thread(target=_fresh_worker)
    th_f.start()
    th_f.join()
finally:
    app_main._import_tk = orig_imp_tk
assert fresh_errs == [("KeyboardInterrupt", True)], fresh_errs

# 5b. Direct App calls inside active except block never mutate caller_exc
clear_sys_last()
def raise_caller(tag):
    secret = {"tag": tag}
    _ = secret
    raise KeyError(tag)

try:
    raise_caller("direct-preserve")
except KeyError as caller_exc:
    orig_tb = caller_exc.__traceback__
    r_d = orig_tk()
    lk_d = SimLink(clock=ManualClock())
    with app_main.App(r_d, HandClient(lk_d), lk_d) as app_d:
        try:
            app_d.apply({"not_a_joint": 1.0})
        except ValueError as e_app:
            assert e_app.__context__ is caller_exc
            assert "apply" in "".join(traceback.format_tb(e_app.__traceback__))
            assert not hasattr(e_app, "__notes__")
    assert caller_exc.__traceback__ is orig_tb and not hasattr(caller_exc, "__notes__")
    assert orig_tb.tb_next.tb_frame.f_locals["secret"]["tag"] == "direct-preserve"
    del app_d, r_d, lk_d
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 5c. Opus behavioral test: keep escaped exception from run_gui() alive, drop & gc on another thread
clear_sys_last()
orig_step = app_main.App.step
def step_boom(self):
    raise SystemExit(11)
class EscapeTk(orig_tk):
    def mainloop(self, n=0):
        self.withdraw()
        return super().mainloop(n)
tk.Tk = EscapeTk
app_main.App.step = step_boom
escaped_box = []
try:
    lk_o = SimLink(clock=ManualClock())
    try:
        app_main.run_gui(HandClient(lk_o), lk_o, "opus-behavior")
    except SystemExit as exc:
        escaped_box.append(exc)
finally:
    tk.Tk = orig_tk
    app_main.App.step = orig_step
assert len(escaped_box) == 1
fmt_o = "".join(traceback.format_exception(escaped_box[0]))
assert "step_boom" in fmt_o and "in tick" in fmt_o, fmt_o

def final_worker():
    clear_sys_last()
    escaped_box.clear()
    gc.collect()

th_end = threading.Thread(target=final_worker)
th_end.start()
th_end.join()
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr, res.stderr


def test_r36_ast_hygiene_no_dunder_new_doubles_and_no_dead_coupled() -> None:
    """OPUS-R35-3 & NEON-R35-1 Probe F4:
    1. AST guard: zero getattr(self, ...) / hasattr(self, ...) in app/*.py, zero App.__new__ /
       SerialLink.__new__ in tests/test_*.py, zero _MAX_CAMERA_INDEX duplication in app/main.py,
       zero trailing blank lines across app/, firmware/, tests/.
    2. Dead firmware coupled_deg / JointConfig.coupled removed while keeping PIP_DIP_RATIO and
       THUMB_IP_RATIO macros in firmware/config.h.
    3. NEON-R35-1 unit Probe F4: _clear_exc_locals() clears newly-prepended session frames and
       newly-attached session __context__ on a re-raised pre-existing exception while preserving
       the pre-existing caller's original traceback frame locals."""
    import ast
    import sys

    from app import main as app_main

    # 1a. AST guard over app/*.py
    for py_path in sorted((ROOT / "app").glob("*.py")):
        src = py_path.read_text()
        assert src.endswith("\n") and not src.endswith("\n\n"), f"trailing blank lines in {py_path.name}"
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in ("getattr", "hasattr")
                and node.args
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "self"
            ):
                raise AssertionError(f"{py_path.name}:{node.lineno}: forbidden {node.func.id}(self, ...)")

    main_src = (ROOT / "app" / "main.py").read_text()
    assert "_MAX_CAMERA_INDEX =" not in main_src
    assert "hasattr(root," not in main_src
    assert "_validate_port(" in main_src

    # 1b. Zero App.__new__ / SerialLink.__new__ in tests/test_*.py and zero trailing blank lines
    for py_path in sorted((ROOT / "firmware").glob("*.py")) + sorted((ROOT / "tests").glob("test_*.py")):
        src = py_path.read_text()
        assert src.endswith("\n") and not src.endswith("\n\n"), f"trailing blank lines in {py_path.name}"
        if py_path.parent.name == "tests":
            tree = ast.parse(src, filename=str(py_path))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Attribute)
                    and node.attr == "__new__"
                    and (
                        (isinstance(node.value, ast.Name) and node.value.id in ("App", "SerialLink"))
                        or (isinstance(node.value, ast.Attribute) and node.value.attr in ("App", "SerialLink"))
                    )
                ):
                    raise AssertionError(f"{py_path.name}:{node.lineno}: forbidden __new__ test double")

    # 2. Dead firmware coupled_deg / JointConfig.coupled removed; ratio macros preserved
    cfg_h = (FW / "config.h").read_text()
    assert "#define PIP_DIP_RATIO 0.7f" in cfg_h
    assert "#define THUMB_IP_RATIO 0.875f" in cfg_h
    for rel in ("config.h", "gen_config.py", "src/kinematics.h", "src/kinematics.cpp"):
        txt = (FW / rel).read_text()
        assert "coupled_deg" not in txt, rel
        assert "uint8_t coupled" not in txt, rel
        assert ".coupled" not in txt, rel

    # 3. NEON-R35-1 Probe F4: re-raising a pre-existing exception in a session frame / except block
    def _raise_caller():
        caller_secret = {"keep": "f4"}
        _ = caller_secret
        raise KeyError("pre-existing-f4")

    try:
        _raise_caller()
    except KeyError as pre_exc:
        orig_tb = pre_exc.__traceback__
        pre_last = {"last_exc": pre_exc, "last_value": pre_exc, "last_traceback": orig_tb, "last_type": KeyError}
        stop_ids, stop_refs = app_main._snapshot_caller_exc_ids(pre_last)
        try:
            def _inner_with_secret(exc):
                tok = object()
                _ = tok
                try:
                    ctx_tok = object()
                    _ = ctx_tok
                    raise ValueError("session-ctx")
                except ValueError:
                    raise exc

            try:
                _inner_with_secret(pre_exc)
            except KeyError as caught:
                app_main._clear_exc_locals(caught, stop_ids)
                # Newly-prepended _inner_with_secret frame local must be cleared
                tb = caught.__traceback__
                session_frames = {}
                while tb is not None:
                    session_frames[tb.tb_frame.f_code.co_name] = dict(tb.tb_frame.f_locals)
                    tb = tb.tb_next
                assert session_frames["_inner_with_secret"] == {}, session_frames
                # Caller's original _raise_caller frame local must be preserved
                assert session_frames["_raise_caller"]["caller_secret"] == {"keep": "f4"}
                # Newly-attached session __context__ frame local must be cleared
                ctx = caught.__context__
                assert isinstance(ctx, ValueError)
                assert ctx.__traceback__.tb_frame.f_locals == {}
        finally:
            stop_refs.clear()
            for attr in ("last_exc", "last_value", "last_traceback", "last_type"):
                if hasattr(sys, attr):
                    delattr(sys, attr)


def test_r36_opus_r35_2_serial_link_bounded_read_until_pty_and_fake(monkeypatch: pytest.MonkeyPatch) -> None:
    """OPUS-R35-2 / OPUS-R36-1 / CARBON-R36-2: SerialLink._readline_nonempty() and
    _flush_dirty_tx() must use bounded ser.read_until(b'\\n', P.REPLY_MAX_LEN + 5) so:
    1. Trickling, CR-only, or flooding wrong-port devices raise LinkError within bounded
       wall time (with load-resilient deadlines and explicit peer-ready handshakes).
    2. Maximal ReplyTx \\0\\r\\n-poisoned replies (1539 B and 1540 B) and overlong corrupt
       lines (> P.REPLY_MAX_LEN payload or >= P.REPLY_MAX_LEN + 5 without \\n) classify as
       HandError (drops == 0, immediate beat-1 stop in hold_until_enter), not LinkError.
    3. _flush_dirty_tx() drains > 2000 non-\\n pre-sync garbage bytes followed by a valid
       V <seq> reply without breaking prematurely on chunk-cap hits, while refusing a spoofed
       V <seq> embedded at the tail of an overlong line without a preceding \\n."""
    import builtins
    import os
    import select
    import threading
    import time

    from app.client import HandClient, HandError, LinkError, SerialLink, _reply_read_cap, hold_until_enter

    assert _reply_read_cap() == P.REPLY_MAX_LEN + 5

    # Part A: deterministic fake checking exact read_until(b"\n", P.REPLY_MAX_LEN + 5) arguments
    seen_calls: list[tuple[bytes, int | None]] = []

    class _ArgCheckPort:
        def __init__(self) -> None:
            self.timeout = 0.05
            self.replies = [f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} 1\r\n".encode("ascii"), b"OK H\r\n"]

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            seen_calls.append((expected, size))
            return self.replies.pop(0) if self.replies else b""

    lk_fake = _make_serial_link(_ArgCheckPort(), timeout_s=0.05, dirty_tx=True, sync_seq=0)
    assert lk_fake.request("H") == "OK H"
    assert seen_calls == [(b"\n", P.REPLY_MAX_LEN + 5), (b"\n", P.REPLY_MAX_LEN + 5)]

    # Part A2: CARBON-R36-2 deterministic fake-port tests (exact max valid, 1539/1540 poison,
    # overlong corrupt lines, >2000 B pre-sync garbage drain, spoofed overlong V tail, beat-1 stop)
    class _StreamPort:
        def __init__(self, stream: bytes) -> None:
            self.timeout = 0.05
            self.buf = bytearray(stream)
            self.written: list[bytes] = []

        def reset_input_buffer(self) -> None:
            pass

        def reset_output_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.written.append(data)
            return len(data)

        def read_until(self, expected: bytes = b"\n", size: int | None = None) -> bytes:
            if not self.buf:
                return b""
            limit = len(self.buf) if size is None else min(size, len(self.buf))
            idx = self.buf.find(expected, 0, limit)
            take = idx + len(expected) if idx != -1 else limit
            out = bytes(self.buf[:take])
            del self.buf[:take]
            return out

    # Exact max valid reply (1536 payload + \r\n = 1538 B) succeeds cleanly
    lk_max = _make_serial_link(_StreamPort(b"A" * P.REPLY_MAX_LEN + b"\r\n"), timeout_s=0.05, dirty_tx=False)
    hc_max = HandClient(lk_max)
    assert hc_max.request("L") == "A" * P.REPLY_MAX_LEN
    assert hc_max.drops == 0 and lk_max._dirty_tx is False

    # Maximal ReplyTx \0\r\n-poisoned replies (1539 B from firmware.ino and 1540 B from send_line)
    for payload_len in (P.REPLY_MAX_LEN - 1, P.REPLY_MAX_LEN):
        wire = b"A" * payload_len + b"\r\x00\r\n"
        assert len(wire) in (P.REPLY_MAX_LEN + 3, P.REPLY_MAX_LEN + 4)
        lk_p = _make_serial_link(_StreamPort(wire), timeout_s=0.05, dirty_tx=False)
        hc_p = HandClient(lk_p)
        with pytest.raises(HandError, match="truncated reply"):
            hc_p.request("L")
        assert hc_p.drops == 0, f"poisoned {len(wire)} B frame must not count as LinkError comm drop"
        assert lk_p._dirty_tx is True

    # Overlong un-poisoned corrupt replies (with and without \n) -> HandError, drops == 0
    for bad_wire in (
        b"A" * (P.REPLY_MAX_LEN + 1) + b"\r\n",  # 1539 B, no NUL
        b"A" * (P.REPLY_MAX_LEN + 3) + b"\r\n",  # 1541 B, no NUL
        b"A" * (P.REPLY_MAX_LEN + 5),  # 1541 B, no \n (hit read_cap sentinel)
        b"A" * (P.REPLY_MAX_LEN + 500),  # 2036 B, no \n
    ):
        lk_ov = _make_serial_link(_StreamPort(bad_wire), timeout_s=0.05, dirty_tx=False)
        hc_ov = HandClient(lk_ov)
        with pytest.raises(HandError, match="overlong reply"):
            hc_ov.request("L")
        assert hc_ov.drops == 0, len(bad_wire)
        assert lk_ov._dirty_tx is True

    # CARBON-R37-6 (SG-1b kill): non-\n timeout-cut lines up to read_cap - 1 (1540 B) stay LinkError (drops == 1)
    for timeout_wire in (
        b"A" * P.REPLY_MAX_LEN,  # 1536 B, no \n
        b"A" * (P.REPLY_MAX_LEN + 1) + b"\r",  # 1538 B, no \n
        b"A" * (P.REPLY_MAX_LEN + 4),  # 1540 B (read_cap - 1), no \n
    ):
        lk_to = _make_serial_link(_StreamPort(timeout_wire), timeout_s=0.05, dirty_tx=False)
        hc_to = HandClient(lk_to)
        with pytest.raises(LinkError, match="no reply"):
            hc_to.request("L")
        assert hc_to.drops == 1, len(timeout_wire)
        assert lk_to._dirty_tx is True

    # NEON-R37-3: exact documented recovery separators skip cleanly; multi-NUL / 1540-NUL corruption raises HandError
    for sep in (b"\n", b"\r\n", b"\x00\n", b"\x00\r\n", b"\r\x00\r\n"):
        lk_sep = _make_serial_link(_StreamPort(sep + b"OK H\r\n"), timeout_s=0.05, dirty_tx=False)
        hc_sep = HandClient(lk_sep)
        assert hc_sep.request("H") == "OK H", sep
        assert hc_sep.drops == 0 and lk_sep._dirty_tx is False

    for bad_nul in (
        b"\x00\x00\r\n",
        b"\x00\x00\r\nOK H\r\n",
        b"\x00" * (P.REPLY_MAX_LEN + 4) + b"\n",
        b"\x00" * (P.REPLY_MAX_LEN + 4) + b"\nOK H\r\n",
    ):
        lk_nul = _make_serial_link(_StreamPort(bad_nul), timeout_s=0.05, dirty_tx=False)
        hc_nul = HandClient(lk_nul)
        with pytest.raises(HandError, match="truncated reply"):
            hc_nul.request("H")
        assert hc_nul.drops == 0, len(bad_nul)
        assert lk_nul._dirty_tx is True

    # _flush_dirty_tx drains >2000 non-\n pre-sync garbage bytes followed by valid V <seq>
    v_ok = f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} 1\r\n".encode("ascii")
    lk_pre = _make_serial_link(
        _StreamPort(b"G" * 2500 + b"\r\n" + v_ok + b"OK H\r\n"),
        timeout_s=0.2,
        dirty_tx=True,
        sync_seq=0,
    )
    hc_pre = HandClient(lk_pre)
    hc_pre.heartbeat()
    assert hc_pre.drops == 0 and lk_pre._dirty_tx is False

    # _flush_dirty_tx rejects spoofed V <seq> at tail of an overlong line (no \n before V)
    lk_spoof = _make_serial_link(
        _StreamPort(b"X" * (P.REPLY_MAX_LEN + 5) + v_ok),
        timeout_s=0.05,
        dirty_tx=True,
        sync_seq=0,
    )
    with pytest.raises(LinkError, match="no reply to 'V"):
        lk_spoof.request("H")
    assert lk_spoof._dirty_tx is True

    # hold_until_enter stops immediately on beat 1 (no 1-beat LinkError swallow) on 1540 B poison
    class _Beat1PoisonPort(_StreamPort):
        def __init__(self) -> None:
            super().__init__(b"")
            self.cmds: list[str] = []

        def write(self, data: bytes) -> int:
            super().write(data)
            for raw_ln in data.splitlines():
                if b"\x00" in raw_ln:
                    self.buf.extend(b"ERR bad byte in line\r\n")
                elif raw_ln.startswith(b"V "):
                    seq = raw_ln.split(b" ", 1)[1]
                    self.buf.extend(f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} ".encode("ascii") + seq + b"\r\n")
                elif raw_ln == b"E":
                    self.cmds.append("E")
                    self.buf.extend(b"OK E\r\n")
                elif raw_ln == b"H":
                    self.cmds.append("H")
                    self.buf.extend(b"A" * P.REPLY_MAX_LEN + b"\r\x00\r\n")
                elif raw_ln == b"X":
                    self.cmds.append("X")
                    self.buf.extend(b"OK X\r\n")
            return len(data)

    bp = _Beat1PoisonPort()
    lk_bp = _make_serial_link(bp, timeout_s=0.05, dirty_tx=False, sync_seq=0)
    hc_bp = HandClient(lk_bp)
    with monkeypatch.context() as mp:
        def _wait_for_stop(_prompt: str) -> str:
            deadline_w = time.monotonic() + 2.0
            while "X" not in bp.cmds and time.monotonic() < deadline_w:
                time.sleep(0.01)
            return ""

        mp.setattr(builtins, "input", _wait_for_stop)
        with pytest.raises(HandError, match="truncated reply"):
            hold_until_enter(hc_bp, "hold")
    assert bp.cmds == ["E", "H", "X"], bp.cmds
    assert hc_bp.drops == 0

    # Part B: real POSIX PTY + real pyserial 3.5 + unmodified SerialLink
    if not hasattr(os, "openpty"):
        pytest.skip("os.openpty unavailable on this platform")

    def _run_pty_scenario(mode: str, *, timeout_s: float) -> tuple[float, Exception | None, bool, int]:
        master_fd, slave_fd = os.openpty()
        slave_name = os.ttyname(slave_fd)
        peer_ready = threading.Event()
        stop = threading.Event()

        def _peer() -> None:
            try:
                peer_ready.set()
                if mode == "trickle_sync":
                    for _ in range(150):  # 6.0 s trickle (40 ms < 100 ms timeout) without \n
                        if stop.wait(0.04):
                            return
                        os.write(master_fd, b"x")
                elif mode == "cr_only":
                    for _ in range(150):  # 6.0 s CR-only stream without \n
                        if stop.wait(0.04):
                            return
                        os.write(master_fd, b"T=21.5C\r")
                elif mode == "flood_no_nl":
                    if select.select([master_fd], [], [], 5.0)[0]:
                        os.read(master_fd, 4096)
                    os.write(master_fd, b"X" * (P.REPLY_MAX_LEN + 256))
                    for _ in range(150):
                        if stop.wait(0.04):
                            return
                        os.write(master_fd, b"X")
                else:
                    buf = b""
                    h_count = 0
                    deadline = time.monotonic() + 10.0
                    while not stop.is_set() and time.monotonic() < deadline:
                        r, _, _ = select.select([master_fd], [], [], 0.05)
                        if not r:
                            continue
                        chunk = os.read(master_fd, 4096)
                        if not chunk:
                            return
                        buf += chunk
                        while b"\n" in buf:
                            line, buf = buf.split(b"\n", 1)
                            if b"\x00" in line:
                                os.write(master_fd, b"ERR bad byte in line\r\n")
                            elif line.startswith(b"V "):
                                seq = line.split(b" ", 1)[1]
                                if mode == "pre_sync_garbage":
                                    os.write(master_fd, b"G" * 2500 + b"\r\n")
                                rep = f"V {P.FIRMWARE_NAME} {P.FIRMWARE_VERSION} ".encode("ascii") + seq + b"\r\n"
                                os.write(master_fd, rep)
                            elif line == b"H":
                                h_count += 1
                                if mode == "trickle_reply" and h_count >= 2:
                                    for _ in range(150):  # 6.0 s trickle without \n
                                        if stop.wait(0.04):
                                            return
                                        os.write(master_fd, b"x")
                                    return
                                os.write(master_fd, b"OK H\r\n")
                            elif line == b"L":
                                if mode == "poison_1539":
                                    os.write(master_fd, b"A" * (P.REPLY_MAX_LEN - 1) + b"\r\x00\r\n")
                                elif mode == "poison_1540":
                                    os.write(master_fd, b"A" * P.REPLY_MAX_LEN + b"\r\x00\r\n")
                                elif mode == "overlong_no_nl":
                                    os.write(master_fd, b"A" * (P.REPLY_MAX_LEN + 256))
            except OSError:
                pass

        th = threading.Thread(target=_peer, daemon=True)
        th.start()
        assert peer_ready.wait(2.0), f"{mode}: PTY peer thread did not start"
        link = None
        err: Exception | None = None
        dirty = True
        drops = 0
        try:
            if mode == "trickle_reply":
                # Sync deterministically under generous budget, then test bounded read timeout
                link = SerialLink(slave_name, timeout_s=2.0)
                hc = HandClient(link)
                hc.heartbeat()
                t0 = time.monotonic()
                try:
                    link.request("H", timeout_s=timeout_s)
                except Exception as exc:  # noqa: BLE001
                    err = exc
                dt = time.monotonic() - t0
            else:
                link = SerialLink(slave_name, timeout_s=timeout_s)
                hc = HandClient(link)
                t0 = time.monotonic()
                try:
                    if mode in ("poison_1539", "poison_1540", "overlong_no_nl"):
                        hc.request("L")
                    else:
                        hc.heartbeat()
                except Exception as exc:  # noqa: BLE001
                    err = exc
                dt = time.monotonic() - t0
            dirty = link._dirty_tx
            drops = hc.drops
            return dt, err, dirty, drops
        finally:
            stop.set()
            if link is not None:
                try:
                    link.close()
                except Exception:  # noqa: BLE001, S110
                    pass
            th.join(timeout=2.0)
            for fd in (master_fd, slave_fd):
                try:
                    os.close(fd)
                except OSError:
                    pass

    dt_norm, err_norm, dirty_norm, drops_norm = _run_pty_scenario("normal", timeout_s=2.0)
    assert err_norm is None and dirty_norm is False and drops_norm == 0, (dt_norm, err_norm, dirty_norm, drops_norm)

    dt_pre, err_pre, dirty_pre, drops_pre = _run_pty_scenario("pre_sync_garbage", timeout_s=2.0)
    assert err_pre is None and dirty_pre is False and drops_pre == 0, (dt_pre, err_pre, dirty_pre, drops_pre)

    for mode in ("poison_1539", "poison_1540", "overlong_no_nl"):
        dt_p, err_p, dirty_p, drops_p = _run_pty_scenario(mode, timeout_s=2.0)
        assert isinstance(err_p, HandError), (mode, dt_p, err_p)
        assert drops_p == 0, (mode, drops_p)
        assert dirty_p is True, (mode, dirty_p)

    for mode in ("trickle_sync", "cr_only", "trickle_reply", "flood_no_nl"):
        dt, err, dirty, _drops = _run_pty_scenario(mode, timeout_s=0.1)
        assert isinstance(err, LinkError), (mode, dt, err)
        assert dt < 3.0, f"{mode}: exceeded bounded timeout ({dt:.3f} s)"
        assert dirty is True, f"{mode}: _dirty_tx must remain armed after timeout"


def test_r36_tk_destroy_interrupt_purge_and_m01_kill() -> None:
    """NEON-R35-2, CARBON-R35-2, OPUS-R35-1 & Mutant M01 kill:
    1. Neon Probe B2: KeyboardInterrupt in tk.Misc.destroy right after tk.call('destroy', '.')
       clears Tcl commands, tkinter._default_root, and lets subsequent tk.StringVar() succeed.
    2. Neon Probe F3: double KeyboardInterrupt in root.destroy() leaves _default_root=None and
       0 live Tk/App objects.
    3. Carbon Probe 3C: real tk.Tk + App with tk.Scale.destroy raising KeyboardInterrupt across
       both attempts leaves _default_root=None and 0 live widgets/App/Tk (no C-level Tcl cycle).
    4. Opus 3 sys.settrace interrupt points (V1: Misc.destroy(self), V2: deletecommand loop,
       A3: _collect_tk_widgets append loop) tested BOTH through app.close() and run_gui() WM
       close, verifying 0 remaining Tcl commands, _default_root is None, app.root is None
       (killing M01), and 0 live Tk/App objects after gc.collect()."""
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, inspect, sys, threading, tkinter as tk
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink

gc.disable()
orig_tk = tk.Tk

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

def run_with_tk(tk_cls, title):
    tk.Tk = tk_cls
    try:
        lk = SimLink(clock=ManualClock())
        return app_main.run_gui(HandClient(lk), lk, title)
    finally:
        tk.Tk = orig_tk

# 1. Neon Probe B2: KI in Misc.destroy right after tk.call('destroy', '.')
orig_misc_destroy = tk.Misc.destroy
b2_fired = [0]
def _ki_on_root_misc_destroy(self):
    if isinstance(self, orig_tk) and b2_fired[0] == 0:
        b2_fired[0] += 1
        raise KeyboardInterrupt("SIGINT arrived right after tk.call('destroy', '.')")
    return orig_misc_destroy(self)

class QuitTk(orig_tk):
    def mainloop(self, n=0):
        self.after(10, self.quit)
        return super().mainloop(n)

tk.Misc.destroy = _ki_on_root_misc_destroy
caught_b2 = False
try:
    try:
        run_with_tk(QuitTk, "r36-b2")
    except KeyboardInterrupt:
        caught_b2 = True
finally:
    tk.Misc.destroy = orig_misc_destroy
assert caught_b2 is True and b2_fired[0] == 1
assert getattr(tk, "_default_root", None) is None, getattr(tk, "_default_root", None)
gc.collect()
assert live_tk_and_app() == [], f"Probe B2 leaked: {live_tk_and_app()}"
# Subsequent default-root tkinter call must succeed cleanly (no poisoned _default_root)
r_after = orig_tk()
sv_after = tk.StringVar(value="ok")
assert sv_after.get() == "ok"
app_main._detach_tk_var(sv_after)
app_main._destroy_tk_root(r_after)
del r_after, sv_after
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 2. Neon Probe F3: double KI in PersistentKiTk.destroy()
class PersistentKiTk(orig_tk):
    def destroy(self):
        raise KeyboardInterrupt("persistent KI in root.destroy()")
    def mainloop(self, n=0):
        self.after(10, self.quit)
        return super().mainloop(n)

caught_f3 = False
try:
    run_with_tk(PersistentKiTk, "r36-f3")
except KeyboardInterrupt:
    caught_f3 = True
assert caught_f3 is True
assert getattr(tk, "_default_root", None) is None
gc.collect()
assert live_tk_and_app() == [], f"Probe F3 leaked: {live_tk_and_app()}"

# 2b. Direct _destroy_tk_root on PersistentKiTk verifies Tcl window '.' is actually destroyed (OPUS-R36-3)
r_win = PersistentKiTk()
tkapp_win = r_win.tk
assert tkapp_win.getboolean(tkapp_win.call("winfo", "exists", ".")) is True
caught_win = False
try:
    app_main._destroy_tk_root(r_win)
except KeyboardInterrupt:
    caught_win = True
assert caught_win is True
try:
    win_exists = tkapp_win.getboolean(tkapp_win.call("winfo", "exists", "."))
except tk.TclError:
    win_exists = False
assert win_exists is False, "Tcl window '.' was not destroyed"
assert not app_main._is_live_tkapp(r_win.tk) and getattr(tk, "_default_root", None) is None
del r_win, tkapp_win
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 2c. Direct unit test of _detach_tk_widgets: deletes all Tcl commands on root & children (OPUS-R36-3)
r_det = orig_tk()
btn_det = tk.Button(r_det, text="det", command=lambda: None)
btn_det.configure(command=lambda w=btn_det: None)
r_det.bind("<Configure>", lambda _e: None, add="+")
tkapp_det = r_det.tk
recorded_cmds = set(r_det._tclCommands or ()) | set(btn_det._tclCommands or ())
assert len(recorded_cmds) >= 3, recorded_cmds
app_main._detach_tk_widgets([r_det])
remaining_det = set(tkapp_det.splitlist(tkapp_det.call("info", "commands"))) & recorded_cmds
assert remaining_det == set(), remaining_det
assert r_det._tclCommands is None and btn_det._tclCommands is None
assert not app_main._is_live_tkapp(r_det.tk) and not app_main._is_live_tkapp(btn_det.tk) and getattr(tk, "_default_root", None) is None
del r_det, btn_det, tkapp_det
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 3. Carbon Probe 3C: real tk.Tk + full App, tk.Scale.destroy raises KI across BOTH attempts
orig_scale_destroy = tk.Scale.destroy
scale_ki_hits = [0]
def _scale_ki_destroy(self):
    scale_ki_hits[0] += 1
    raise KeyboardInterrupt("KI inside tk.Scale.destroy")

tk.Scale.destroy = _scale_ki_destroy
caught_3c = False
try:
    try:
        run_with_tk(QuitTk, "r36-3c")
    except KeyboardInterrupt:
        caught_3c = True
finally:
    tk.Scale.destroy = orig_scale_destroy
assert caught_3c is True and scale_ki_hits[0] >= 2, (caught_3c, scale_ki_hits)
assert getattr(tk, "_default_root", None) is None
gc.collect()
assert live_tk_and_app() == [], f"Probe 3C leaked C cycle: {live_tk_and_app()}"

# 4. Opus 3 sys.settrace interrupt points (V1, V2, A3) x (direct app.close() AND run_gui WM close)
def _find_line(fn, needle):
    src_lines, start = inspect.getsourcelines(fn)
    for idx, ln in enumerate(src_lines):
        if needle in ln:
            return fn.__code__, start + idx
    raise AssertionError(f"could not find {needle!r} in {fn}")

v1_code, v1_line = _find_line(tk.Tk.destroy, "Misc.destroy(self)")
v2_code, v2_line = _find_line(tk.Misc.destroy, "self.tk.deletecommand(name)")
a3_code, a3_line = _find_line(app_main._collect_tk_widgets, "widgets.append(w)")

for variant, code_obj, target_line, trigger_hit in (
    ("V1", v1_code, v1_line, 1),
    ("V2", v2_code, v2_line, 2),
    ("A3", a3_code, a3_line, 1),
):
    for path_mode in ("direct_close", "run_gui_wm_close"):
        hits = [0]
        injected = [0]
        target_root_box = []
        target_app_box = []
        pre_cmds_box = []
        tkapp_box = []

        def _make_tracer(c_obj=code_obj, t_line=target_line, t_hit=trigger_hit, var=variant):
            def _trace(frame, event, arg):
                if event == "call":
                    if frame.f_code is c_obj:
                        return _trace
                    return None
                if event == "line" and frame.f_code is c_obj and frame.f_lineno == t_line:
                    if var == "V2" and target_root_box and frame.f_locals.get("self") is not target_root_box[0]:
                        return _trace
                    hits[0] += 1
                    if hits[0] == t_hit and injected[0] == 0:
                        injected[0] += 1
                        sys.settrace(None)
                        raise KeyboardInterrupt(f"injected {var} at line {t_line}")
                return _trace
            return _trace

        if path_mode == "direct_close":
            r_t = orig_tk()
            lk_t = SimLink(clock=ManualClock())
            app_t = app_main.App(r_t, HandClient(lk_t), lk_t)
            target_root_box.append(r_t)
            target_app_box.append(app_t)
            pre_cmds_box.append(set(r_t._tclCommands or ()))
            tkapp_box.append(r_t.tk)
            caught_op = False
            sys.settrace(_make_tracer())
            try:
                app_t.close()
            except KeyboardInterrupt:
                caught_op = True
            finally:
                sys.settrace(None)
            assert caught_op is True and injected[0] == 1, (variant, path_mode, caught_op, injected)
        else:
            orig_app_init = app_main.App.__init__
            def _capture_init(self, *a, **kw):
                orig_app_init(self, *a, **kw)
                target_app_box.append(self)

            class WmCloseTraceTk(orig_tk):
                def mainloop(self, n=0):
                    target_root_box.append(self)
                    pre_cmds_box.append(set(self._tclCommands or ()))
                    tkapp_box.append(self.tk)
                    def _trigger_wm():
                        wm_cmd = self.protocol("WM_DELETE_WINDOW")
                        sys.settrace(_make_tracer())
                        try:
                            self.tk.call(wm_cmd)
                        finally:
                            sys.settrace(None)
                    self.after(10, _trigger_wm)
                    return super().mainloop(n)

            app_main.App.__init__ = _capture_init
            caught_op = False
            try:
                try:
                    run_with_tk(WmCloseTraceTk, f"r36-{variant}-wm")
                except KeyboardInterrupt:
                    caught_op = True
            finally:
                sys.settrace(None)
                app_main.App.__init__ = orig_app_init
            assert caught_op is True and injected[0] == 1, (variant, path_mode, caught_op, injected)

        # Verify ALL 4 Opus invariants + Mutant M01 kill (app.root is None)
        tkapp_ref = tkapp_box.pop()
        pre_cmds = pre_cmds_box.pop()
        assert len(pre_cmds) >= 3, (variant, path_mode, pre_cmds)
        remaining_cmds = set(tkapp_ref.splitlist(tkapp_ref.call("info", "commands"))) & pre_cmds
        assert remaining_cmds == set(), (variant, path_mode, remaining_cmds)
        assert getattr(tk, "_default_root", None) is None, (variant, path_mode)
        assert target_app_box[0].root is None, (variant, path_mode, "M01 regression: _clear_tk_refs skipped")
        assert target_app_box[0]._owned_root is None, (variant, path_mode, "M01 regression: close() finally skipped")
        assert not app_main._is_live_tkapp(target_root_box[0].tk), (variant, path_mode)
        del tkapp_ref
        target_root_box.clear()
        target_app_box.clear()
        if path_mode == "direct_close":
            del r_t, lk_t, app_t
        gc.collect()
        assert live_tk_and_app() == [], (variant, path_mode, live_tk_and_app())

# 5. Direct app.close() with KI inside _cancel_tick() (no run_gui fallback): proves nested finally in App.close() (M01)
class DirectKiCancelTk(orig_tk):
    def after_cancel(self, id):
        raise KeyboardInterrupt("KI inside direct app.close() _cancel_tick")

r_m01 = DirectKiCancelTk()
lk_m01 = SimLink(clock=ManualClock())
app_m01 = app_main.App(r_m01, HandClient(lk_m01), lk_m01)
caught_m01 = False
try:
    app_m01.close()
except KeyboardInterrupt:
    caught_m01 = True
assert caught_m01 is True
assert app_m01.root is None and app_m01._owned_root is None and app_m01._root_destroyed is True
assert not app_main._is_live_tkapp(r_m01.tk) and getattr(tk, "_default_root", None) is None
del r_m01, lk_m01, app_m01
gc.collect()
assert live_tk_and_app() == [], f"M01 direct close leaked: {live_tk_and_app()}"

def _final_worker():
    gc.collect()

th = threading.Thread(target=_final_worker)
th.start()
th.join()
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr, res.stderr


def test_r36_tk_ownership_clear_exc_camera_and_m09_m10_m12_kills() -> None:
    """NEON-R35-1/3/4, CARBON-R35-1/3/4 & Mutants M09/M10/M12 kills:
    1. NEON-R35-1 Probes A1 & A2: re-raising pre-existing sys.last_exc inside run_gui()
       (directly or inside a session except block attaching __context__) clears newly-prepended
       session frames / __context__ holding TkappObject bound C methods while preserving caller
       original traceback locals, surviving worker-thread GC.
    2. NEON-R35-3 & CARBON-R35-1/4 Probes C1-fn, C2, C3, F2, 2A, 2B, 3A, 3B: pre-destroyed roots
       and child widgets detach .tk on GUI thread, App.__exit__ clears bound C methods in escaping
       tkinter frames, r.destroy() stops _camera_thread and releases capture without App.close(),
       App.close() still stops hc and closes link after r.destroy(), and escaping root drops
       report_callback_exception closure (killing M10).
    3. NEON-R35-4 & CARBON-R35-3 Probes E, F1b, 1, 3D: App._init_ui registers DoubleVar before
       tk.Scale, and App.__init__ failure cleanup preserves caller stop_ids frames while clearing
       chained __cause__ TkappObject refs.
    4. Mutants M09 & M12 kills: outer _clear_exc_locals clears fallback _teardown exception frames
       and outer _restore_sys_last recovers when inner _restore_sys_last is interrupted."""
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, sys, threading, time, traceback, tkinter as tk, _tkinter
import numpy as np
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink
from cad import kinematics as K

gc.disable()
orig_tk = tk.Tk
ATTRS = ("last_exc", "last_value", "last_traceback", "last_type")

def assert_no_tkapp_reachable(*roots, label=""):
    seen = set()
    q = [x for x in roots if x is not None]
    while q:
        o = q.pop()
        oid = id(o)
        if oid in seen:
            continue
        seen.add(oid)
        assert not isinstance(o, _tkinter.TkappType), f"{label}: retained live TkappObject"
        if isinstance(o, tk.Variable):
            assert getattr(o, "_tk", None) is None, f"{label}: retained Variable._tk on {type(o).__name__}"
        if isinstance(o, tk.Misc):
            assert not app_main._is_live_tkapp(getattr(o, "tk", None)), f"{label}: retained Misc.tk on {type(o).__name__}"
        if isinstance(o, type):
            continue
        for ref in gc.get_referents(o):
            if not isinstance(ref, type):
                q.append(ref)

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

def clear_sys_last():
    for a in ATTRS:
        if hasattr(sys, a):
            delattr(sys, a)

def worker_drop(box=None, *, clear_last=False):
    def _w():
        if clear_last:
            clear_sys_last()
        if box is not None:
            box.clear()
        gc.collect()
    th = threading.Thread(target=_w)
    th.start()
    th.join()

class TrackingSimLink(SimLink):
    def __init__(self):
        super().__init__(clock=ManualClock())
        self.closed = False
    def close(self):
        self.closed = True

def run_with_tk(tk_cls, title, *, enable_first=False):
    tk.Tk = tk_cls
    lk = TrackingSimLink()
    hc = HandClient(lk)
    if enable_first:
        hc.set_pose(K.home_pose())
        hc.enable()
    try:
        return app_main.run_gui(hc, lk, title), lk
    finally:
        tk.Tk = orig_tk

# ==============================================================================
# 1. NEON-R35-1 Probes A1 & A2: re-raised pre_exc + session __context__
# ==============================================================================
def make_pre_exc(tag):
    caller_secret = {"keep": tag}
    _ = caller_secret
    raise RuntimeError(tag)

for mode in ("A1", "A2"):
    clear_sys_last()
    try:
        make_pre_exc(mode)
    except RuntimeError as e:
        sys.last_exc = sys.last_value = e
        sys.last_type, sys.last_traceback = RuntimeError, e.__traceback__
        orig_tb = e.__traceback__
        del e

    class ReraiseTk(orig_tk):
        def mainloop(self, n=0, _mode=mode):
            if _mode == "A1":
                bound = self.tk.splitlist
                _ = bound
                raise sys.last_exc
            try:
                bound_int = self.tk.getint
                _ = bound_int
                raise ValueError("session-inner")
            except ValueError:
                raise sys.last_exc

    caught_a = []
    tk.Tk = ReraiseTk
    try:
        lk_a = TrackingSimLink()
        try:
            app_main.run_gui(HandClient(lk_a), lk_a, f"r36-{mode}")
        except RuntimeError as exc:
            caught_a.append(exc)
    finally:
        tk.Tk = orig_tk
    assert len(caught_a) == 1
    assert orig_tb.tb_next.tb_frame.f_locals["caller_secret"] == {"keep": mode}
    del orig_tb, lk_a
    gc.collect()
    assert_no_tkapp_reachable(caught_a, *(getattr(sys, a, None) for a in ATTRS), label=f"r36-{mode}")
    worker_drop(caught_a, clear_last=True)
    gc.collect()
    assert live_tk_and_app() == [], (mode, live_tk_and_app())

# ==============================================================================
# 2. NEON-R35-3 & CARBON-R35-1/4: Probes C1-fn, C2, C3/2B (+M10), F2, 2A, 3A, 3B
# ==============================================================================
# 2a. Neon Probe C1-fn: with App(...) -> r.destroy() -> raise RuntimeError inside a function
clear_sys_last()
c1_state = {}
def _probe_c1_fn():
    r = orig_tk()
    lk = TrackingSimLink()
    hc = HandClient(lk)
    hc.set_pose(K.home_pose())
    hc.enable()
    c1_state["lk"] = lk
    with app_main.App(r, hc, lk) as app:
        c = app.canvas
        c1_state["r"] = r
        c1_state["c"] = c
        r.destroy()
        raise RuntimeError("boom after r.destroy")

caught_c1 = []
try:
    _probe_c1_fn()
except RuntimeError as exc:
    caught_c1.append(exc)
assert len(caught_c1) == 1
assert c1_state["lk"].sim.enabled is False and c1_state["lk"].closed is True
assert not app_main._is_live_tkapp(c1_state["r"].tk) and not app_main._is_live_tkapp(c1_state["c"].tk)
c1_state.clear()
gc.collect()
assert_no_tkapp_reachable(caught_c1, *(getattr(sys, a, None) for a in ATTRS), label="c1")
worker_drop(caught_c1)
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 2b. Neon Probe C2: pre-destroyed child widget before App.__exit__
clear_sys_last()
caught_c2 = []
def _probe_c2():
    r = orig_tk()
    lk = TrackingSimLink()
    with app_main.App(r, HandClient(lk), lk) as app:
        app._status_label.destroy()
        app.save_pose()

try:
    _probe_c2()
except tk.TclError as exc:
    caught_c2.append(exc)
assert len(caught_c2) == 1
gc.collect()
assert_no_tkapp_reachable(caught_c2, *(getattr(sys, a, None) for a in ATTRS), label="c2")
worker_drop(caught_c2)
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 2c. Neon Probe C3 & Carbon Probe 2B (+ Mutant M10 kill): self.destroy() in run_gui() + SystemExit((1, self))
clear_sys_last()
class DestroyThenEscapeTk(orig_tk):
    def mainloop(self, n=0):
        self.destroy()
        raise SystemExit((1, self))

caught_2b = []
tk.Tk = DestroyThenEscapeTk
lk_2b = TrackingSimLink()
hc_2b = HandClient(lk_2b)
hc_2b.set_pose(K.home_pose())
hc_2b.enable()
try:
    try:
        app_main.run_gui(hc_2b, lk_2b, "r36-2b")
    except SystemExit as exc:
        caught_2b.append(exc)
finally:
    tk.Tk = orig_tk
assert len(caught_2b) == 1
escaped_root = caught_2b[0].code[1]
assert lk_2b.sim.enabled is False and lk_2b.closed is True
assert not app_main._is_live_tkapp(escaped_root.tk)
assert "report_callback_exception" not in escaped_root.__dict__, "M10 regression: closure leaked on escaped root"
del escaped_root, lk_2b, hc_2b
gc.collect()
assert_no_tkapp_reachable(caught_2b, *(getattr(sys, a, None) for a in ATTRS), label="2b")
worker_drop(caught_2b)
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 2d. Neon Probe F2: bound C method (self.tk.splitlist) in escaping tkinter frame inside with App(...)
clear_sys_last()
caught_f2 = []
def _probe_f2():
    r = orig_tk()
    lk = TrackingSimLink()
    with app_main.App(r, HandClient(lk), lk) as app:
        app.listbox.tk.call("destroy", app.listbox._w)
        app.listbox.keys()

try:
    _probe_f2()
except tk.TclError as exc:
    caught_f2.append(exc)
assert len(caught_f2) == 1
assert "keys" in "".join(traceback.format_exception(caught_f2[0]))
gc.collect()
assert_no_tkapp_reachable(caught_f2, *(getattr(sys, a, None) for a in ATTRS), label="f2")
worker_drop(caught_f2)
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 2e. Carbon Probe 2A (standalone App + redraw error + r.destroy) & Probe 3A (with App + redraw error + r.destroy)
for use_cm in (False, True):
    clear_sys_last()
    caught_rd = []
    r_rd = orig_tk()
    lk_rd = TrackingSimLink()
    if use_cm:
        with app_main.App(r_rd, HandClient(lk_rd), lk_rd) as app_rd:
            app_rd.view.set("bad_view")
            try:
                app_rd.redraw()
            except KeyError as exc:
                caught_rd.append(exc)
            r_rd.destroy()
    else:
        app_rd = app_main.App(r_rd, HandClient(lk_rd), lk_rd)
        app_rd.view.set("bad_view")
        try:
            app_rd.redraw()
        except KeyError as exc:
            caught_rd.append(exc)
        r_rd.destroy()
    assert len(caught_rd) == 1
    del app_rd, r_rd, lk_rd
    gc.collect()
    assert_no_tkapp_reachable(caught_rd, *(getattr(sys, a, None) for a in ATTRS), label=f"rd-{use_cm}")
    worker_drop(caught_rd)
    gc.collect()
    assert live_tk_and_app() == [], (use_cm, live_tk_and_app())

# 2f. Carbon Probe 3B (CARBON-R35-4): r.destroy() without app.close() stops _camera_thread & releases capture
clear_sys_last()
cam_started = threading.Event()
cam_released = [False]
orig_cam_lm = app_main.teleop.camera_landmarks
def _fake_camera_landmarks(camera=0, stop=None):
    cam_started.set()
    try:
        while stop is not None and not stop.is_set():
            stop.wait(0.01)
            if stop.is_set():
                break
            yield np.zeros((21, 3), dtype=float)
    finally:
        time.sleep(0.1)  # simulate real cv2.VideoCapture.release() / MediaPipe close latency (OPUS-R36-2)
        cam_released[0] = True

app_main.teleop.camera_landmarks = _fake_camera_landmarks
try:
    r_cam = orig_tk()
    lk_cam = TrackingSimLink()
    app_cam = app_main.App(r_cam, HandClient(lk_cam), lk_cam, camera=0)
    assert cam_started.wait(2.0), "camera thread did not start"
    cam_th = app_cam._camera_thread
    assert cam_th is not None and cam_th.is_alive()
    r_cam.destroy()
    assert cam_th.is_alive() is False, "CARBON-R35-4: camera thread leaked after r.destroy()"
    assert cam_released[0] is True, "CARBON-R35-4: capture not released after r.destroy()"
    assert app_cam.closing is True
    del app_cam, r_cam, lk_cam, cam_th
finally:
    app_main.teleop.camera_landmarks = orig_cam_lm
gc.collect()
assert live_tk_and_app() == [], f"Probe 3B leaked: {live_tk_and_app()}"

# ==============================================================================
# 3. NEON-R35-4 & CARBON-R35-3: Probes E, Carbon 1, F1b, Carbon 3D
# ==============================================================================
# 3a. Neon Probe E: direct App() inside active except block preserves caller frame locals
clear_sys_last()
class _ReraiseStore:
    def __init__(self, exc):
        self._exc = exc
    def names(self):
        raise self._exc

try:
    make_pre_exc("probe-e-direct")
except RuntimeError as caller_e:
    orig_tb_e = caller_e.__traceback__
    r_pe = orig_tk()
    lk_pe = TrackingSimLink()
    try:
        try:
            app_main.App(r_pe, HandClient(lk_pe), lk_pe, store=_ReraiseStore(caller_e))
        except RuntimeError as caught_pe:
            assert caught_pe is caller_e
    finally:
        app_main._destroy_tk_root(r_pe)
        del r_pe, lk_pe
    assert orig_tb_e.tb_next.tb_frame.f_locals["caller_secret"] == {"keep": "probe-e-direct"}
del orig_tb_e
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 3b. Carbon Probe 1: run_gui() with pre-existing sys.last_exc re-raised inside App.__init__
clear_sys_last()
try:
    make_pre_exc("carbon-probe-1")
except RuntimeError as e:
    sys.last_exc = sys.last_value = e
    sys.last_type, sys.last_traceback = RuntimeError, e.__traceback__
    orig_tb_c1 = e.__traceback__
    del e

orig_refresh = app_main.App.refresh_list
def _reraise_last_exc(self):
    raise sys.last_exc

app_main.App.refresh_list = _reraise_last_exc
caught_cp1 = []
try:
    lk_cp1 = TrackingSimLink()
    try:
        app_main.run_gui(HandClient(lk_cp1), lk_cp1, "r36-carbon-p1")
    except RuntimeError as exc:
        caught_cp1.append(exc)
finally:
    app_main.App.refresh_list = orig_refresh
assert len(caught_cp1) == 1
assert orig_tb_c1.tb_next.tb_frame.f_locals["caller_secret"] == {"keep": "carbon-probe-1"}
del orig_tb_c1, lk_cp1
gc.collect()
assert_no_tkapp_reachable(caught_cp1, *(getattr(sys, a, None) for a in ATTRS), label="cp1")
worker_drop(caught_cp1, clear_last=True)
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 3c. Neon Probe F1b: direct App() chained __cause__ holding root.tk.splitlist
clear_sys_last()
class _ChainedCauseStore:
    def __init__(self, r):
        self._r = r
    def names(self):
        try:
            bound = self._r.tk.splitlist
            _ = bound
            raise ValueError("inner-with-tk-method")
        except ValueError as inner:
            raise RuntimeError("outer-init-fail") from inner

caught_f1b = []
r_f1b = orig_tk()
lk_f1b = TrackingSimLink()
try:
    try:
        app_main.App(r_f1b, HandClient(lk_f1b), lk_f1b, store=_ChainedCauseStore(r_f1b))
    except RuntimeError as exc:
        caught_f1b.append(exc)
finally:
    app_main._destroy_tk_root(r_f1b)
    del r_f1b, lk_f1b
assert len(caught_f1b) == 1 and isinstance(caught_f1b[0].__cause__, ValueError)
gc.collect()
assert_no_tkapp_reachable(caught_f1b, *(getattr(sys, a, None) for a in ATTRS), label="f1b")
worker_drop(caught_f1b)
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 3d. Carbon Probe 3D: tk.Scale fails mid-App._init_ui carrying DoubleVar in exception
for via_run_gui in (True, False):
    clear_sys_last()
    orig_scale = tk.Scale
    scale_calls = [0]
    def _boom_scale(*a, **kw):
        scale_calls[0] += 1
        if scale_calls[0] == 3:
            raise RuntimeError("scale-boom", kw.get("variable"), a[0] if a else None)
        return orig_scale(*a, **kw)

    caught_3d = []
    tk.Scale = _boom_scale
    try:
        if via_run_gui:
            lk_3d = TrackingSimLink()
            try:
                app_main.run_gui(HandClient(lk_3d), lk_3d, "r36-3d-rungui")
            except RuntimeError as exc:
                caught_3d.append(exc)
            del lk_3d
        else:
            r_3d = orig_tk()
            lk_3d = TrackingSimLink()
            try:
                app_main.App(r_3d, HandClient(lk_3d), lk_3d)
            except RuntimeError as exc:
                caught_3d.append(exc)
            r_3d.destroy()
            del r_3d, lk_3d
    finally:
        tk.Scale = orig_scale
    assert len(caught_3d) == 1
    leaked_var = caught_3d[0].args[1]
    assert leaked_var._tk is None, (via_run_gui, "DoubleVar._tk was not detached")
    del leaked_var
    gc.collect()
    assert_no_tkapp_reachable(caught_3d, *(getattr(sys, a, None) for a in ATTRS), label=f"3d-{via_run_gui}")
    worker_drop(caught_3d)
    gc.collect()
    assert live_tk_and_app() == [], (via_run_gui, live_tk_and_app())

# ==============================================================================
# 4. Mutant M09 & M12 kill tests (OPUS-R35-3)
# ==============================================================================
# 4a. M09 kill: exception raised inside fallback _teardown() (in _run_gui_body finally, bypassing inner clear)
clear_sys_last()
class TeardownBoundTk(orig_tk):
    def destroy(self):
        bound_split = self.tk.splitlist
        _ = bound_split
        raise KeyboardInterrupt("teardown-m09-boom")

app_main.App.refresh_list = lambda self: (_ for _ in ()).throw(RuntimeError("force fallback teardown"))
caught_m09 = []
tk.Tk = TeardownBoundTk
try:
    lk_m09 = TrackingSimLink()
    try:
        app_main.run_gui(HandClient(lk_m09), lk_m09, "r36-m09")
    except KeyboardInterrupt as exc:
        caught_m09.append(exc)
finally:
    tk.Tk = orig_tk
    app_main.App.refresh_list = orig_refresh
assert len(caught_m09) == 1
tb_m09 = caught_m09[0].__traceback__
destroy_locals = None
while tb_m09 is not None:
    if tb_m09.tb_frame.f_code.co_name == "destroy":
        destroy_locals = dict(tb_m09.tb_frame.f_locals)
    tb_m09 = tb_m09.tb_next
assert destroy_locals == {}, f"M09 regression: fallback _teardown frame locals not cleared: {destroy_locals}"
del lk_m09
gc.collect()
assert_no_tkapp_reachable(caught_m09, *(getattr(sys, a, None) for a in ATTRS), label="m09")
worker_drop(caught_m09)
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 4b. M12 kill: inner _restore_sys_last interrupted by KeyboardInterrupt; outer _restore_sys_last still restores
clear_sys_last()
sentinel_m12 = KeyError("keep-m12")
sys.last_exc = sys.last_value = sentinel_m12
sys.last_type = KeyError
sys.last_traceback = None
orig_restore = app_main._restore_sys_last
restore_calls = [0]
def _flaky_restore(pre):
    restore_calls[0] += 1
    if restore_calls[0] == 1:
        raise KeyboardInterrupt("interrupted inner _restore_sys_last")
    return orig_restore(pre)

class PolluteQuitTk(orig_tk):
    def mainloop(self, n=0):
        sys.last_exc = sys.last_value = ValueError("session-pollute-m12")
        self.after(10, self.quit)
        return super().mainloop(n)

app_main._restore_sys_last = _flaky_restore
tk.Tk = PolluteQuitTk
caught_m12 = False
try:
    lk_m12 = TrackingSimLink()
    try:
        app_main.run_gui(HandClient(lk_m12), lk_m12, "r36-m12")
    except KeyboardInterrupt:
        caught_m12 = True
finally:
    tk.Tk = orig_tk
    app_main._restore_sys_last = orig_restore
assert caught_m12 is True and restore_calls[0] == 2, (caught_m12, restore_calls)
assert sys.last_value is sentinel_m12 and sys.last_exc is sentinel_m12, "M12 regression: outer _restore_sys_last skipped"
clear_sys_last()
del lk_m12
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr, res.stderr


def test_r37_tk_teardown_escaping_exc_caller_root_vars_and_raw_destroy() -> None:
    """NEON-R36-1, NEON-R36-2, CARBON-R36-1, NEON-R36-3 & OPUS-R36-3:
    1. NEON-R36-1 Probes 2A, 2B (with App + direct app.close inside _destroy_tcl_window and
       _delete_tcl_commands), 2E, and 5: escaping teardown BaseException frames and local
       root_tk/tkapp refs are scrubbed so worker-thread GC never hits Tcl_AsyncDelete (rc=-5).
    2. NEON-R36-2 + CARBON-R36-1: failed App.__init__ on caller-owned root preserves pre-existing
       caller widgets and caller <Destroy> bindings, unbinds App's own <Destroy> command, leaves
       0 leaked PY_VAR* globals, and lets failed App collect while root stays alive; traced
       App Variables (write/unset) collect Tk and App cleanly with 0 leaks.
    3. NEON-R36-3 Probes 3B & 3C: raw Tcl 'destroy .' followed by App.close() or run_gui()
       traverses and detaches unowned child widgets in root.children before clearing children,
       so weakrefs to child Button and Tk are dead with 0 leaked Tk/App objects."""
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, inspect, sys, threading, weakref, tkinter as tk, _tkinter
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink

gc.disable()
orig_tk = tk.Tk

def assert_no_tkapp_reachable(*roots, label=""):
    seen = set()
    q = [x for x in roots if x is not None]
    while q:
        o = q.pop()
        oid = id(o)
        if oid in seen:
            continue
        seen.add(oid)
        assert not isinstance(o, _tkinter.TkappType), f"{label}: retained live TkappObject"
        if isinstance(o, tk.Variable):
            assert getattr(o, "_tk", None) is None, f"{label}: retained Variable._tk on {type(o).__name__}"
        if isinstance(o, tk.Misc):
            assert not app_main._is_live_tkapp(getattr(o, "tk", None)), f"{label}: retained Misc.tk on {type(o).__name__}"
        if isinstance(o, type):
            continue
        for ref in gc.get_referents(o):
            if not isinstance(ref, type):
                q.append(ref)

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

def worker_gc(box):
    def _w():
        box.clear()
        gc.collect()
    th = threading.Thread(target=_w)
    th.start()
    th.join()

def _find_line(fn, needle):
    src_lines, start = inspect.getsourcelines(fn)
    for idx, ln in enumerate(src_lines):
        if needle in ln:
            return fn.__code__, start + idx
    raise AssertionError(f"could not find {needle!r} in {fn}")

ATTRS = ("last_exc", "last_value", "last_traceback", "last_type")

# Non-vacuous sanity check: assert_no_tkapp_reachable detects a live TkappObject bound method
_r_san = orig_tk()
_san_bound = _r_san.tk.splitlist
try:
    assert_no_tkapp_reachable(_san_bound, label="sanity")
    raise AssertionError("assert_no_tkapp_reachable failed to detect live TkappObject")
except AssertionError as _san_err:
    assert "retained live TkappObject" in str(_san_err), _san_err
del _san_bound
_r_san.destroy()
del _r_san
gc.collect()

# ==============================================================================
# 1. NEON-R36-1: Probes 2A, 2B (with App + direct close), 2E, and 5 + worker GC
# ==============================================================================
class CloseBoomTk(orig_tk):
    def destroy(self):
        bound_split = self.tk.splitlist
        _ = bound_split
        raise KeyboardInterrupt("boom inside close/destroy")

# Probe 2A: with App(CloseBoomTk(), ...) normal body -> close() raises KeyboardInterrupt
caught_2a = []
r_2a = CloseBoomTk()
lk_2a = SimLink(clock=ManualClock())
try:
    with app_main.App(r_2a, HandClient(lk_2a), lk_2a):
        pass
except KeyboardInterrupt as exc:
    caught_2a.append(exc)
assert len(caught_2a) == 1
del r_2a, lk_2a
gc.collect()
assert_no_tkapp_reachable(caught_2a, *(getattr(sys, a, None) for a in ATTRS), label="Probe 2A")
worker_gc(caught_2a)
assert live_tk_and_app() == [], f"Probe 2A leaked objects: {live_tk_and_app()}"

# Probe 2E: with App(CloseBoomTk(), ...) body raises KeyError (inner frame holding bound getint) AND close() raises KeyboardInterrupt
def _body_2e(app):
    bound_getint = app.root.tk.getint
    _ = bound_getint
    raise KeyError("body-boom-2e")

caught_2e = []
r_2e = CloseBoomTk()
lk_2e = SimLink(clock=ManualClock())
try:
    with app_main.App(r_2e, HandClient(lk_2e), lk_2e) as app_2e:
        _body_2e(app_2e)
except KeyboardInterrupt as exc:
    caught_2e.append(exc)
assert len(caught_2e) == 1 and isinstance(caught_2e[0].__context__, KeyError)
del r_2e, lk_2e, app_2e
gc.collect()
assert_no_tkapp_reachable(caught_2e, *(getattr(sys, a, None) for a in ATTRS), label="Probe 2E")
worker_gc(caught_2e)
assert live_tk_and_app() == [], f"Probe 2E leaked objects: {live_tk_and_app()}"

# Probe 2B: FailOnceDestroyTk (raises TclError) + settrace KI inside _destroy_tcl_window AND _delete_tcl_commands
# Tested under BOTH with App(...) AND direct app.close() (pinning helper finally local clears!)
class FailOnceDestroyTk(orig_tk):
    def destroy(self):
        raise tk.TclError("already gone")

dtw_code, dtw_line = _find_line(app_main._destroy_tcl_window, "if root_tk is not None:")
dtc_code, dtc_line = _find_line(app_main._delete_tcl_commands, "tkapp.deletecommand(name)")

for helper_name, h_code, h_line in (
    ("destroy_tcl_window", dtw_code, dtw_line),
    ("delete_tcl_commands", dtc_code, dtc_line),
):
    for use_cm in (True, False):
        fired = [0]
        def _trace(frame, event, arg, _c=h_code, _ln=h_line, _name=helper_name):
            if event == "call":
                return _trace if frame.f_code is _c else None
            if event == "line" and frame.f_code is _c and frame.f_lineno == _ln and fired[0] == 0:
                if _name == "delete_tcl_commands" and (
                    frame.f_back is None
                    or frame.f_back.f_back is None
                    or frame.f_back.f_back.f_code is not app_main._destroy_tk_root.__code__
                ):
                    return _trace
                fired[0] += 1
                sys.settrace(None)
                raise KeyboardInterrupt(f"injected in {_name}")
            return _trace

        caught_2b = []
        destroy_events_2b = []
        r_2b = FailOnceDestroyTk()
        child_2b = tk.Frame(r_2b, name="child_2b")
        r_2b.bind("<Destroy>", lambda e, _ev=destroy_events_2b: _ev.append(str(e.widget)), add="+")
        probe_tkapp_2b = r_2b.tk
        lk_2b = SimLink(clock=ManualClock())
        if use_cm:
            try:
                with app_main.App(r_2b, HandClient(lk_2b), lk_2b):
                    sys.settrace(_trace)
            except KeyboardInterrupt as exc:
                caught_2b.append(exc)
            finally:
                sys.settrace(None)
        else:
            app_2b = app_main.App(r_2b, HandClient(lk_2b), lk_2b)
            try:
                sys.settrace(_trace)
                app_2b.close()
            except KeyboardInterrupt as exc:
                caught_2b.append(exc)
            finally:
                sys.settrace(None)
            del app_2b
        assert fired[0] == 1 and len(caught_2b) == 1, (helper_name, use_cm, fired, caught_2b)
        assert not app_main._is_live_tkapp(r_2b.tk) and getattr(tk, "_default_root", None) is None, (helper_name, use_cm)
        try:
            still_exists_2b = probe_tkapp_2b.getboolean(probe_tkapp_2b.call("winfo", "exists", "."))
        except tk.TclError:
            still_exists_2b = False
        assert still_exists_2b is False, (helper_name, use_cm, "Tcl window '.' survived _destroy_tcl_window retry")
        assert ".child_2b" in destroy_events_2b and "." in destroy_events_2b, (helper_name, use_cm, destroy_events_2b)
        del probe_tkapp_2b, child_2b, r_2b, lk_2b
        gc.collect()
        assert_no_tkapp_reachable(caught_2b, *(getattr(sys, a, None) for a in ATTRS), label=f"Probe 2B {helper_name} {use_cm}")
        worker_gc(caught_2b)
        assert live_tk_and_app() == [], (helper_name, use_cm, live_tk_and_app())

# Probe 5: direct App(KiAfterCancelTk(), ...) where _init_ui fails after root.after() and after_cancel raises KI
class KiAfterCancelTk(orig_tk):
    def after_cancel(self, id):
        bound_call = self.tk.call
        _ = bound_call
        raise KeyboardInterrupt("KI inside after_cancel during App.__init__ cleanup")

orig_thread = app_main.threading.Thread
class _BoomStartThread(orig_thread):
    def start(self):
        raise RuntimeError("boom after root.after()")

caught_p5 = []
r_p5 = KiAfterCancelTk()
lk_p5 = SimLink(clock=ManualClock())
app_main.threading.Thread = _BoomStartThread
try:
    try:
        app_main.App(r_p5, HandClient(lk_p5), lk_p5, camera=0)
    except KeyboardInterrupt as exc:
        caught_p5.append(exc)
finally:
    app_main.threading.Thread = orig_thread
assert len(caught_p5) == 1
app_main._destroy_tk_root(r_p5)
del r_p5, lk_p5
gc.collect()
assert_no_tkapp_reachable(caught_p5, *(getattr(sys, a, None) for a in ATTRS), label="Probe 5")
worker_gc(caught_p5)
assert live_tk_and_app() == [], f"Probe 5 leaked objects: {live_tk_and_app()}"

# ==============================================================================
# 2. NEON-R36-2 + CARBON-R36-1: Caller-owned root isolation & traced Variable
# ==============================================================================
class _FailStore:
    def names(self):
        raise RuntimeError("fail in refresh_list")

r_own = orig_tk()
caller_destroy_fired = []
r_own.bind("<Destroy>", lambda e: caller_destroy_fired.append(True) if e.widget is r_own else None, add="+")
caller_btn = tk.Button(r_own, text="keep-me")
caller_btn.grid(row=9, column=0)
caller_var = tk.StringVar(master=r_own, value="keep-var")
base_cmds = set(r_own._tclCommands or ())
base_py_vars = {str(x) for x in r_own.tk.splitlist(r_own.tk.call("info", "globals", "PY_VAR*"))}
base_col1_w = r_own.grid_columnconfigure(1)["weight"]
base_row0_w = r_own.grid_rowconfigure(0)["weight"]
assert caller_var._name in base_py_vars, base_py_vars

# 2a. Failure AFTER widget build (in refresh_list) x3 iterations
failed_refs = []
orig_init_ui = app_main.App._init_ui
def _capture_ref_init_ui(self, *a, **kw):
    failed_refs.append(weakref.ref(self))
    return orig_init_ui(self, *a, **kw)

app_main.App._init_ui = _capture_ref_init_ui
try:
    for _ in range(3):
        lk_f = SimLink(clock=ManualClock())
        caught_fail = False
        try:
            app_main.App(r_own, HandClient(lk_f), lk_f, store=_FailStore())
        except RuntimeError:
            caught_fail = True
        assert caught_fail is True
        del lk_f
finally:
    app_main.App._init_ui = orig_init_ui

# 2b. Failure MID widget build (in tk.Scale #3) on the same caller-owned root
orig_scale = tk.Scale
scale_hits = [0]
def _boom_scale_own(*a, **kw):
    scale_hits[0] += 1
    if scale_hits[0] == 3:
        raise RuntimeError("mid-build scale boom")
    return orig_scale(*a, **kw)

tk.Scale = _boom_scale_own
app_main.App._init_ui = _capture_ref_init_ui
try:
    lk_f2 = SimLink(clock=ManualClock())
    caught_mid = False
    try:
        app_main.App(r_own, HandClient(lk_f2), lk_f2)
    except RuntimeError:
        caught_mid = True
    assert caught_mid is True
    del lk_f2
finally:
    tk.Scale = orig_scale
    app_main.App._init_ui = orig_init_ui

gc.collect()
assert all(ref() is None for ref in failed_refs), [ref() for ref in failed_refs]
assert sum(1 for o in gc.get_objects() if isinstance(o, app_main.App)) == 0
assert caller_btn.tk is r_own.tk and caller_btn.master is r_own
assert caller_btn.cget("text") == "keep-me"
assert caller_var.get() == "keep-var"
assert set(r_own._tclCommands or ()) == base_cmds, (set(r_own._tclCommands or ()), base_cmds)
assert "_on_root_destroy" not in r_own.bind("<Destroy>")
assert r_own.grid_columnconfigure(1)["weight"] == base_col1_w
assert r_own.grid_rowconfigure(0)["weight"] == base_row0_w
leaked_py_vars = {str(x) for x in r_own.tk.splitlist(r_own.tk.call("info", "globals", "PY_VAR*"))} - base_py_vars
assert leaked_py_vars == set(), leaked_py_vars
# Caller root.destroy() must still succeed cleanly and invoke caller's own <Destroy> binding
app_main._detach_tk_var(caller_var)
r_own.destroy()
assert caller_destroy_fired == [True], caller_destroy_fired
del r_own, caller_btn, caller_var
gc.collect()
assert live_tk_and_app() == [], f"Caller-root cleanup leaked: {live_tk_and_app()}"

# 2c. CARBON-R36-1: App Variables with trace_add("write"/"unset") collect cleanly under with App & run_gui
unset_called = []
r_tr = orig_tk()
lk_tr = SimLink(clock=ManualClock())
w_r_tr = weakref.ref(r_tr)
with app_main.App(r_tr, HandClient(lk_tr), lk_tr) as app_tr:
    w_app_tr = weakref.ref(app_tr)
    app_tr.status.trace_add("write", lambda *_a, a=app_tr: None)
    app_tr.vars["index_mcp_flex"].trace_add("write", lambda *_a, a=app_tr: None)
    app_tr.view.trace_add("unset", lambda *_a: unset_called.append(True))
del app_tr, r_tr, lk_tr
gc.collect()
assert unset_called == [], unset_called
assert w_r_tr() is None and w_app_tr() is None
assert live_tk_and_app() == [], f"Traced with-App leaked: {live_tk_and_app()}"

# Also verify traced Variable under run_gui()
class TraceQuitTk(orig_tk):
    def mainloop(self, n=0):
        self.after(10, self.quit)
        return super().mainloop(n)

orig_init_ui2 = app_main.App._init_ui
def _add_trace_init_ui(self, *a, **kw):
    orig_init_ui2(self, *a, **kw)
    self.status.trace_add("write", lambda *_a, a=self: None)

tk.Tk = TraceQuitTk
app_main.App._init_ui = _add_trace_init_ui
try:
    lk_rg = SimLink(clock=ManualClock())
    assert app_main.run_gui(HandClient(lk_rg), lk_rg, "r37-trace") == 0
    del lk_rg
finally:
    tk.Tk = orig_tk
    app_main.App._init_ui = orig_init_ui2
gc.collect()
assert live_tk_and_app() == [], f"Traced run_gui leaked: {live_tk_and_app()}"

# ==============================================================================
# 3. NEON-R36-3: Raw Tcl 'destroy .' child widget traversal & detachment
# ==============================================================================
# Probe 3B: standalone App + unowned child Button closing over itself + raw Tcl 'destroy .' + app.close()
r_3b = orig_tk()
lk_3b = SimLink(clock=ManualClock())
app_3b = app_main.App(r_3b, HandClient(lk_3b), lk_3b)
extra_3b = tk.Button(r_3b, text="extra")
extra_3b.configure(command=lambda w=extra_3b: None)
w_extra_3b = weakref.ref(extra_3b)
w_tk_3b = weakref.ref(r_3b)
r_3b.tk.call("destroy", ".")
app_3b.close()
del extra_3b, app_3b, r_3b, lk_3b
gc.collect()
assert w_extra_3b() is None and w_tk_3b() is None, (w_extra_3b(), w_tk_3b())
assert live_tk_and_app() == [], f"NEON-R36-3 Probe 3B leaked: {live_tk_and_app()}"

# Probe 3C: run_gui() with ExtraWidgetDestroyTk adding child Button + raw Tcl 'destroy .'
w_extra_3c_box = []
w_tk_3c_box = []
class ExtraWidgetDestroyTk(orig_tk):
    def mainloop(self, n=0):
        extra = tk.Button(self, text="extra-3c")
        extra.configure(command=lambda w=extra: None)
        w_extra_3c_box.append(weakref.ref(extra))
        w_tk_3c_box.append(weakref.ref(self))
        self.tk.call("destroy", ".")
        return 0

tk.Tk = ExtraWidgetDestroyTk
try:
    lk_3c = SimLink(clock=ManualClock())
    assert app_main.run_gui(HandClient(lk_3c), lk_3c, "r37-3c") == 0
    del lk_3c
finally:
    tk.Tk = orig_tk
gc.collect()
assert w_extra_3c_box[0]() is None and w_tk_3c_box[0]() is None, (w_extra_3c_box[0](), w_tk_3c_box[0]())
assert live_tk_and_app() == [], f"NEON-R36-3 Probe 3C leaked: {live_tk_and_app()}"
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr, res.stderr


def test_r38_tk_interrupt_resilient_teardown_and_boundaries() -> None:
    """NEON-R37-1/2/4/5 & CARBON-R37-1/2/3/4:
    1. Interrupt-resilient _detach_tk_var, _delete_tcl_commands, _destroy_tcl_window,
       _destroy_owned_widgets, and App._clear_tk_refs complete full detachment on single-retry
       without silently swallowing KeyboardInterrupt/SystemExit, initialize TkappObject locals
       inside try:, and leave 0 leaked PY_VAR* globals or TkappObject refs under worker-thread
       and slow _camera_thread GC (Probes A2, A3, single-var KI, pre-try KI).
    2. Direct App.close() scrubs escaping teardown BaseException frames (CloseBoomTk Probe B
       and _clear_tk_refs KI) while preserving caller exceptions.
    3. with App(...) installs a safe report_callback_exception (saving & restoring any prior
       handler), preserves sys.last_*, propagates <Destroy> KeyboardInterrupt, scrubs callback
       frames, and runs gc.collect() on the GUI thread.
    4. Normal run_gui() and direct app.close() re-raise KeyboardInterrupt injected at
       tkapp.globalunsetvar(name) inside _detach_tk_var.
    5. Standalone App raw Tcl 'destroy .' leaves 0 Tk/Frame/App C-level cycles (weakref +
       live_tk_and_app), sibling <Destroy> bindings stay intact on normal r.destroy(), and
       mid-ttk.Frame KI leaves 0 orphaned children on caller-owned roots."""
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, inspect, sys, threading, time, weakref, tkinter as tk, _tkinter
from tkinter import ttk
import numpy as np
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink

gc.disable()
orig_tk = tk.Tk
ATTRS = ("last_exc", "last_value", "last_traceback", "last_type")

def clear_sys_last():
    for a in ATTRS:
        if hasattr(sys, a):
            delattr(sys, a)

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

def assert_no_tkapp_reachable(*roots, label=""):
    seen = set()
    q = [x for x in roots if x is not None]
    while q:
        o = q.pop()
        oid = id(o)
        if oid in seen:
            continue
        seen.add(oid)
        assert not isinstance(o, _tkinter.TkappType), f"{label}: retained live TkappObject"
        if isinstance(o, tk.Variable):
            assert getattr(o, "_tk", None) is None, f"{label}: retained Variable._tk on {type(o).__name__}"
        if isinstance(o, tk.Misc):
            assert not app_main._is_live_tkapp(getattr(o, "tk", None)), f"{label}: retained Misc.tk on {type(o).__name__}"
        if isinstance(o, type):
            continue
        for ref in gc.get_referents(o):
            if not isinstance(ref, type):
                q.append(ref)

def worker_gc(box=None, *, clear_last=False):
    def _w():
        if clear_last:
            clear_sys_last()
        if box is not None:
            box.clear()
        gc.collect()
    th = threading.Thread(target=_w)
    th.start()
    th.join()

def _find_line(fn, needle):
    src_lines, start = inspect.getsourcelines(fn)
    for idx, ln in enumerate(src_lines):
        if needle in ln:
            return fn.__code__, start + idx
    raise AssertionError(f"could not find {needle!r} in {fn}")

def _make_once_tracer(target_code, target_line, msg):
    fired = [0]
    def _trace(frame, event, arg):
        if event == "call":
            return _trace if frame.f_code is target_code else None
        if event == "line" and frame.f_code is target_code and frame.f_lineno == target_line and fired[0] == 0:
            fired[0] += 1
            sys.settrace(None)
            raise KeyboardInterrupt(msg)
        return _trace
    return fired, _trace

# ==============================================================================
# 1. NEON-R37-1 + CARBON-R37-2/3: Single-var _detach_tk_var KI & pre-try KI
# ==============================================================================
for needle in ("if pending is None:", "tkapp.deletecommand(name)"):
    clear_sys_last()
    r_sv = orig_tk()
    sv = tk.StringVar(master=r_sv, value="x")
    unset_fired = []
    cb_w = sv.trace_add("write", lambda *_a: None)
    cb_u = sv.trace_add("unset", lambda *_a: unset_fired.append(True))
    vname = sv._name
    dtc_code, dtc_ln = _find_line(app_main._delete_tcl_commands, needle)
    fired, tr = _make_once_tracer(dtc_code, dtc_ln, f"KI in _delete_tcl_commands ({needle})")
    caught_sv = []
    try:
        sys.settrace(tr)
        app_main._detach_tk_var(sv)
    except KeyboardInterrupt as exc:
        caught_sv.append(exc)
    finally:
        sys.settrace(None)
    assert fired == [1] and len(caught_sv) == 1, (needle, fired, caught_sv)
    assert unset_fired == [], unset_fired
    assert sv._tk is None and sv._tclCommands is None
    assert not r_sv.tk.getboolean(r_sv.tk.call("info", "exists", vname)), f"PY_VAR {vname} leaked"
    assert not r_sv.tk.call("info", "commands", cb_w), f"trace cmd {cb_w} leaked"
    assert not r_sv.tk.call("info", "commands", cb_u), f"trace cmd {cb_u} leaked"
    r_sv.destroy()
    del r_sv, sv
    gc.collect()
    assert_no_tkapp_reachable(caught_sv, label=f"single-var-{needle}")
    worker_gc(caught_sv)
    assert live_tk_and_app() == [], live_tk_and_app()

# Pre-try KI on direct _detach_tk_var(v): tkapp must be None before try: (kills moving lookup above try:)
clear_sys_last()
r_ptv = orig_tk()
sv_ptv = tk.StringVar(master=r_ptv, value="ptv")
dtv_code, dtv_try_ln = _find_line(app_main._detach_tk_var, "try:")
fired, tr = _make_once_tracer(dtv_code, dtv_try_ln, "KI at _detach_tk_var try:")
caught_ptv = []
try:
    sys.settrace(tr)
    app_main._detach_tk_var(sv_ptv)
except KeyboardInterrupt as exc:
    caught_ptv.append(exc)
finally:
    sys.settrace(None)
assert fired == [1] and len(caught_ptv) == 1
app_main._detach_tk_var(sv_ptv)
r_ptv.destroy()
del r_ptv, sv_ptv
gc.collect()
assert_no_tkapp_reachable(caught_ptv, label="pre-try-detach-tk-var")
worker_gc(caught_ptv)
assert live_tk_and_app() == [], live_tk_and_app()

# ==============================================================================
# 2. CARBON-R37-2/3: Pre-try root_tk KI & destroy-call KI on direct _destroy_tk_root
# ==============================================================================
class FailOnceDestroyTk(orig_tk):
    def destroy(self):
        raise tk.TclError("already gone")

dtw_code, dtw_try_ln = _find_line(app_main._destroy_tcl_window, "try:")
dtw_code2, dtw_call_ln = _find_line(app_main._destroy_tcl_window, 'root_tk.call("destroy", w_path)')
for lbl, target_ln in (("pre-try", dtw_try_ln), ("destroy-call", dtw_call_ln)):
    clear_sys_last()
    r_dtw = FailOnceDestroyTk()
    child_dtw = tk.Frame(r_dtw, name="child_dtw")
    destroy_events_dtw = []
    r_dtw.bind("<Destroy>", lambda e, _ev=destroy_events_dtw: _ev.append(str(e.widget)), add="+")
    probe_tkapp_dtw = r_dtw.tk
    fired, tr = _make_once_tracer(dtw_code, target_ln, f"KI in _destroy_tcl_window ({lbl})")
    caught_dtw = []
    try:
        sys.settrace(tr)
        app_main._destroy_tk_root(r_dtw)
    except KeyboardInterrupt as exc:
        caught_dtw.append(exc)
    finally:
        sys.settrace(None)
    assert fired == [1] and len(caught_dtw) == 1, (lbl, fired, caught_dtw)
    assert not app_main._is_live_tkapp(r_dtw.tk) and getattr(tk, "_default_root", None) is None
    try:
        still_exists_dtw = probe_tkapp_dtw.getboolean(probe_tkapp_dtw.call("winfo", "exists", "."))
    except tk.TclError:
        still_exists_dtw = False
    assert still_exists_dtw is False, (lbl, "Tcl window '.' survived _destroy_tcl_window retry")
    assert ".child_dtw" in destroy_events_dtw and "." in destroy_events_dtw, (lbl, destroy_events_dtw)
    del probe_tkapp_dtw, child_dtw, r_dtw
    gc.collect()
    assert_no_tkapp_reachable(caught_dtw, label=f"dtw-{lbl}")
    worker_gc(caught_dtw)
    assert live_tk_and_app() == [], (lbl, live_tk_and_app())

# ==============================================================================
# 3. NEON-R37-1 Probe A2 & CARBON-R37-2: KI in _clear_tk_refs during App.__init__ failure
# ==============================================================================
class _FailStore:
    def names(self):
        raise RuntimeError("fail in refresh_list")

ctr_code, ctr_loop_ln = _find_line(app_main.App._clear_tk_refs, "while pending_vars:")
ctr_code2, ctr_snap_ln = _find_line(app_main.App._clear_tk_refs, "pending_vars.extend(")
for lbl, t_code, t_ln in (
    ("A2-clear-loop", ctr_code, ctr_loop_ln),
    ("A2-clear-snap", ctr_code2, ctr_snap_ln),
    ("A2-detach-var", dtv_code, dtv_try_ln),
):
    clear_sys_last()
    r_a2 = orig_tk()
    base_vars = {str(x) for x in r_a2.tk.splitlist(r_a2.tk.call("info", "globals", "PY_VAR*"))}
    lk_a2 = SimLink(clock=ManualClock())
    fired, tr = _make_once_tracer(t_code, t_ln, f"KI during App.__init__ cleanup ({lbl})")
    caught_a2 = []
    try:
        sys.settrace(tr)
        app_main.App(r_a2, HandClient(lk_a2), lk_a2, store=_FailStore())
    except KeyboardInterrupt as exc:
        caught_a2.append(exc)
    finally:
        sys.settrace(None)
    assert fired == [1] and len(caught_a2) == 1, (lbl, fired, caught_a2)
    leaked_vars = {str(x) for x in r_a2.tk.splitlist(r_a2.tk.call("info", "globals", "PY_VAR*"))} - base_vars
    assert leaked_vars == set(), (lbl, leaked_vars)
    r_a2.destroy()
    del r_a2, lk_a2
    gc.collect()
    assert_no_tkapp_reachable(caught_a2, label=lbl)
    worker_gc(caught_a2)
    assert live_tk_and_app() == [], (lbl, live_tk_and_app())

# CARBON-R37-2: tk.Scale #3 carries DoubleVar in RuntimeError.args + KI in _clear_tk_refs
clear_sys_last()
orig_scale = tk.Scale
scale_hits = [0]
def _boom_scale3(*a, **kw):
    scale_hits[0] += 1
    if scale_hits[0] == 3:
        raise RuntimeError("scale-boom-r38", kw.get("variable"))
    return orig_scale(*a, **kw)

r_sc = orig_tk()
base_sc_vars = {str(x) for x in r_sc.tk.splitlist(r_sc.tk.call("info", "globals", "PY_VAR*"))}
lk_sc = SimLink(clock=ManualClock())
fired, tr = _make_once_tracer(ctr_code, ctr_loop_ln, "KI in _clear_tk_refs after Scale #3 boom")
caught_sc = []
tk.Scale = _boom_scale3
try:
    sys.settrace(tr)
    app_main.App(r_sc, HandClient(lk_sc), lk_sc)
except KeyboardInterrupt as exc:
    caught_sc.append(exc)
finally:
    sys.settrace(None)
    tk.Scale = orig_scale
assert fired == [1] and len(caught_sc) == 1
assert isinstance(caught_sc[0].__context__, RuntimeError)
assert caught_sc[0].__context__.args[1]._tk is None, "DoubleVar._tk leaked into __context__.args"
leaked_sc = {str(x) for x in r_sc.tk.splitlist(r_sc.tk.call("info", "globals", "PY_VAR*"))} - base_sc_vars
assert leaked_sc == set(), leaked_sc
r_sc.destroy()
del r_sc, lk_sc
gc.collect()
assert_no_tkapp_reachable(caught_sc, label="carbon-r37-2-scale3")
worker_gc(caught_sc)
assert live_tk_and_app() == [], live_tk_and_app()

# ==============================================================================
# 4. NEON-R37-1 Probe A3: Slow _camera_thread outliving join(0.5) + KI in r.destroy()
# ==============================================================================
clear_sys_last()
cam_started = threading.Event()
cam_release = threading.Event()
orig_cam_lm = app_main.teleop.camera_landmarks
def _slow_cam(camera=0, stop=None):
    cam_started.set()
    cam_release.wait(5.0)
    if False:
        yield np.zeros((21, 3), dtype=float)

app_main.teleop.camera_landmarks = _slow_cam
try:
    r_a3 = orig_tk()
    lk_a3 = SimLink(clock=ManualClock())
    app_a3 = app_main.App(r_a3, HandClient(lk_a3), lk_a3, camera=0)
    assert cam_started.wait(2.0)
    cam_th = app_a3._camera_thread
    fired, tr = _make_once_tracer(ctr_code, ctr_loop_ln, "KI inside r.destroy -> _clear_tk_refs")
    try:
        sys.settrace(tr)
        r_a3.destroy()
    finally:
        sys.settrace(None)
    assert fired == [1]
    assert app_a3.root is None and app_a3.vars == {} and app_a3.view is None and app_a3.status is None
    assert cam_th.is_alive(), "camera thread should still be alive outliving join(0.5)"
    # Clear any sys.last_* written by unmodified tk.Tk.report_callback_exception on creator thread
    clear_sys_last()
    del app_a3, r_a3, lk_a3
    gc.collect()
    cam_release.set()
    cam_th.join(timeout=5.0)
    assert not cam_th.is_alive()
    del cam_th
finally:
    cam_release.set()
    app_main.teleop.camera_landmarks = orig_cam_lm
gc.collect()
assert live_tk_and_app() == [], f"Probe A3 leaked: {live_tk_and_app()}"

# ==============================================================================
# 5. NEON-R37-2 & CARBON-R37-2: Direct app.close() CloseBoomTk & _clear_tk_refs KI
# ==============================================================================
class CloseBoomTk(orig_tk):
    def destroy(self):
        bound_split = self.tk.splitlist
        _ = bound_split
        raise KeyboardInterrupt("boom inside direct app.close()")

clear_sys_last()
r_b = CloseBoomTk()
lk_b = SimLink(clock=ManualClock())
app_b = app_main.App(r_b, HandClient(lk_b), lk_b)
caught_b = []
try:
    app_b.close()
except KeyboardInterrupt as exc:
    caught_b.append(exc)
assert len(caught_b) == 1
assert app_b.root is None and app_b._owned_root is None and not app_main._is_live_tkapp(r_b.tk)
assert "report_callback_exception" not in r_b.__dict__
del app_b, r_b, lk_b
gc.collect()
assert_no_tkapp_reachable(caught_b, *(getattr(sys, a, None) for a in ATTRS), label="Probe B direct close")
worker_gc(caught_b)
assert live_tk_and_app() == [], live_tk_and_app()

# Direct app.close() with FailOnceDestroyTk + KI inside _clear_tk_refs
clear_sys_last()
r_c2 = FailOnceDestroyTk()
lk_c2 = SimLink(clock=ManualClock())
app_c2 = app_main.App(r_c2, HandClient(lk_c2), lk_c2)
fired, tr = _make_once_tracer(ctr_code, ctr_loop_ln, "KI inside direct app.close -> _clear_tk_refs")
caught_c2 = []
try:
    sys.settrace(tr)
    app_c2.close()
except KeyboardInterrupt as exc:
    caught_c2.append(exc)
finally:
    sys.settrace(None)
assert fired == [1] and len(caught_c2) == 1
assert app_c2.root is None and app_c2._owned_root is None and app_c2.vars == {}
del app_c2, r_c2, lk_c2
gc.collect()
assert_no_tkapp_reachable(caught_c2, *(getattr(sys, a, None) for a in ATTRS), label="direct close clear_tk_refs KI")
worker_gc(caught_c2)
assert live_tk_and_app() == [], live_tk_and_app()

# ==============================================================================
# 6. CARBON-R37-1: with App(...) safe report_callback_exception & sys.last_* preservation
# ==============================================================================
# 6a. <Destroy> KI at _detach_tk_var try: -> propagates KeyboardInterrupt, sys.last_* untouched, worker GC safe
clear_sys_last()
r_cm1 = orig_tk()
lk_cm1 = SimLink(clock=ManualClock())
fired, tr = _make_once_tracer(dtv_code, dtv_try_ln, "KI at _detach_tk_var try: in with App")
caught_cm1 = []
try:
    with app_main.App(r_cm1, HandClient(lk_cm1), lk_cm1):
        sys.settrace(tr)
except KeyboardInterrupt as exc:
    caught_cm1.append(exc)
finally:
    sys.settrace(None)
assert fired == [1] and len(caught_cm1) == 1, (fired, caught_cm1)
assert not hasattr(sys, "last_exc") and not hasattr(sys, "last_traceback")
assert "report_callback_exception" not in r_cm1.__dict__
del r_cm1, lk_cm1
gc.collect()
assert_no_tkapp_reachable(caught_cm1, *(getattr(sys, a, None) for a in ATTRS), label="with-App Destroy KI")
worker_gc(caught_cm1, clear_last=True)
assert live_tk_and_app() == [], live_tk_and_app()

# 6b. Callback exception holding bound TkappObject method inside with App(...)
clear_sys_last()
r_cm2 = orig_tk()
lk_cm2 = SimLink(clock=ManualClock())
with app_main.App(r_cm2, HandClient(lk_cm2), lk_cm2):
    def _bad_cb():
        bound = r_cm2.tk.splitlist
        _ = bound
        raise ValueError("callback boom with bound tkapp")
    r_cm2.after(1, _bad_cb)
    r_cm2.update()
assert not hasattr(sys, "last_exc") and not hasattr(sys, "last_traceback")
assert "report_callback_exception" not in r_cm2.__dict__
del r_cm2, lk_cm2, _bad_cb
gc.collect()
worker_gc(clear_last=True)
assert live_tk_and_app() == [], live_tk_and_app()

# 6c. Built-in App callback preserves caller pre-existing sys.last_* and leaks 0 Tk/App/Canvas
clear_sys_last()
caller_last = RuntimeError("caller-pre-existing-last-exc")
sys.last_exc = sys.last_value = caller_last
sys.last_type = RuntimeError
sys.last_traceback = None
r_cm3 = orig_tk()
lk_cm3 = SimLink(clock=ManualClock())
with app_main.App(r_cm3, HandClient(lk_cm3), lk_cm3) as app_cm3:
    app_cm3.view.set("invalid_view")
    r_cm3.after(1, app_cm3.redraw)
    r_cm3.update()
assert sys.last_exc is caller_last and sys.last_value is caller_last
del app_cm3, r_cm3, lk_cm3
gc.collect()
assert live_tk_and_app() == [], f"CARBON-R37-1 Case 3 leaked: {live_tk_and_app()}"
clear_sys_last()

# 6d. Prior custom root.report_callback_exception is saved and restored identically
r_cm4 = orig_tk()
lk_cm4 = SimLink(clock=ManualClock())
def _custom_rce(exc, val, tb):
    pass
r_cm4.report_callback_exception = _custom_rce
with app_main.App(r_cm4, HandClient(lk_cm4), lk_cm4):
    assert r_cm4.report_callback_exception is not _custom_rce
assert r_cm4.report_callback_exception is _custom_rce
del r_cm4.report_callback_exception, r_cm4, lk_cm4, _custom_rce
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# ==============================================================================
# 7. CARBON-R37-3: Normal run_gui() & direct app.close() re-raise KI in _detach_tk_var
# ==============================================================================
dtv_code_u, dtv_unset_ln = _find_line(app_main._detach_tk_var, "tkapp.globalunsetvar(name)")

# 7a. Normal run_gui() WM_DELETE_WINDOW close re-raises KeyboardInterrupt
clear_sys_last()
fired_rg, tr_rg = _make_once_tracer(dtv_code_u, dtv_unset_ln, "KI at globalunsetvar in run_gui")
class WmCloseKiTk(orig_tk):
    def mainloop(self, n=0):
        def _close_wm():
            sys.settrace(tr_rg)
            wm_cmd = self.tk.call("wm", "protocol", ".", "WM_DELETE_WINDOW")
            self.tk.call(wm_cmd)
        self.after(10, _close_wm)
        return super().mainloop(n)

caught_rg = []
tk.Tk = WmCloseKiTk
try:
    lk_rg = SimLink(clock=ManualClock())
    try:
        app_main.run_gui(HandClient(lk_rg), lk_rg, "r38-carbon-3")
    except KeyboardInterrupt as exc:
        caught_rg.append(exc)
    finally:
        sys.settrace(None)
    del lk_rg
finally:
    tk.Tk = orig_tk
assert fired_rg == [1] and len(caught_rg) == 1, (fired_rg, caught_rg)
assert_no_tkapp_reachable(caught_rg, *(getattr(sys, a, None) for a in ATTRS), label="run_gui globalunsetvar KI")
worker_gc(caught_rg)
assert live_tk_and_app() == [], live_tk_and_app()

# 7b. Direct app.close() re-raises KeyboardInterrupt injected at globalunsetvar
clear_sys_last()
r_dc = orig_tk()
lk_dc = SimLink(clock=ManualClock())
app_dc = app_main.App(r_dc, HandClient(lk_dc), lk_dc)
fired_dc, tr_dc = _make_once_tracer(dtv_code_u, dtv_unset_ln, "KI at globalunsetvar in direct close")
caught_dc = []
try:
    sys.settrace(tr_dc)
    app_dc.close()
except KeyboardInterrupt as exc:
    caught_dc.append(exc)
finally:
    sys.settrace(None)
assert fired_dc == [1] and len(caught_dc) == 1, (fired_dc, caught_dc)
assert not hasattr(sys, "last_exc") and not hasattr(sys, "last_traceback")
del app_dc, r_dc, lk_dc
gc.collect()
assert_no_tkapp_reachable(caught_dc, *(getattr(sys, a, None) for a in ATTRS), label="direct close globalunsetvar KI")
worker_gc(caught_dc)
assert live_tk_and_app() == [], live_tk_and_app()

# ==============================================================================
# 8. CARBON-R37-4 & NEON-R37-5: Raw Tcl 'destroy .' & caller-root half-registered child
# ==============================================================================
# 8a. Standalone App + raw Tcl 'destroy .' (no app.close) leaves 0 Tk/Frame/App leaks
clear_sys_last()
r_raw = orig_tk()
lk_raw = SimLink(clock=ManualClock())
app_raw = app_main.App(r_raw, HandClient(lk_raw), lk_raw)
w_r_raw = weakref.ref(r_raw)
w_app_raw = weakref.ref(app_raw)
w_frames_raw = [weakref.ref(f) for f in app_raw._owned_frames]
assert len(w_frames_raw) == 3
r_raw.tk.call("destroy", ".")
del app_raw, r_raw, lk_raw
gc.collect()
assert w_r_raw() is None, f"Tk leaked after raw destroy .: {w_r_raw()}"
assert w_app_raw() is None, f"App leaked after raw destroy .: {w_app_raw()}"
assert all(wf() is None for wf in w_frames_raw), [wf() for wf in w_frames_raw]
assert getattr(tk, "_default_root", None) is None
assert live_tk_and_app() == [], f"Raw destroy . leaked: {live_tk_and_app()}"

# 8b. Normal r.destroy() preserves sibling <Destroy> bindings registered BEFORE and AFTER App
r_sib = orig_tk()
lk_sib = SimLink(clock=ManualClock())
sib_order = []
r_sib.bind("<Destroy>", lambda e: sib_order.append("before") if e.widget is r_sib else None, add="+")
app_sib = app_main.App(r_sib, HandClient(lk_sib), lk_sib)
r_sib.bind("<Destroy>", lambda e: sib_order.append("after") if e.widget is r_sib else None, add="+")
r_sib.destroy()
assert sib_order == ["before", "after"], sib_order
del app_sib, r_sib, lk_sib
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 8c. NEON-R37-5: KI right before self._owned_frames.append(left) leaves 0 orphaned caller children
r_e2 = orig_tk()
keep_e2 = tk.Button(r_e2, text="keep-e2")
keep_e2.grid(row=9, column=0)
base_e2_children = set(r_e2.children)
base_e2_vars = {str(x) for x in r_e2.tk.splitlist(r_e2.tk.call("info", "globals", "PY_VAR*"))}
init_code, append_left_ln = _find_line(app_main.App._init_ui, "self._owned_frames.append(left)")
fired_e2, tr_e2 = _make_once_tracer(init_code, append_left_ln, "KI before _owned_frames.append(left)")
caught_e2 = []
lk_e2 = SimLink(clock=ManualClock())
try:
    sys.settrace(tr_e2)
    app_main.App(r_e2, HandClient(lk_e2), lk_e2)
except KeyboardInterrupt as exc:
    caught_e2.append(exc)
finally:
    sys.settrace(None)
assert fired_e2 == [1] and len(caught_e2) == 1
assert set(r_e2.children) == base_e2_children, set(r_e2.children) - base_e2_children
assert {str(x) for x in r_e2.tk.splitlist(r_e2.tk.call("info", "globals", "PY_VAR*"))} == base_e2_vars
assert keep_e2.cget("text") == "keep-e2"
r_e2.destroy()
del r_e2, keep_e2, lk_e2
gc.collect()
assert_no_tkapp_reachable(caught_e2, label="NEON-R37-5")
worker_gc(caught_e2)
assert live_tk_and_app() == [], live_tk_and_app()

# 8d. CARBON-R37-4 #2: KI inside ttk.Frame BaseWidget.__init__ after _setup (half-registered !frame2)
r_hr = orig_tk()
keep_hr = tk.Button(r_hr, text="keep-hr")
keep_hr.grid(row=9, column=0)
base_hr_children = set(r_hr.children)
orig_frame_init = ttk.Frame.__init__
frame_calls = [0]
def _half_reg_frame_init(self, master=None, **kw):
    frame_calls[0] += 1
    if master is r_hr and frame_calls[0] == 2:
        tk.BaseWidget._setup(self, master, {})
        raise KeyboardInterrupt("KI after BaseWidget._setup before tk.call")
    return orig_frame_init(self, master=master, **kw)

ttk.Frame.__init__ = _half_reg_frame_init
caught_hr = []
lk_hr = SimLink(clock=ManualClock())
try:
    app_main.App(r_hr, HandClient(lk_hr), lk_hr)
except KeyboardInterrupt as exc:
    caught_hr.append(exc)
finally:
    ttk.Frame.__init__ = orig_frame_init
assert len(caught_hr) == 1
assert set(r_hr.children) == base_hr_children, set(r_hr.children) - base_hr_children
assert keep_hr.cget("text") == "keep-hr"
r_hr.destroy()
del r_hr, keep_hr, lk_hr
gc.collect()
assert_no_tkapp_reachable(caught_hr, label="CARBON-R37-4 half-registered")
worker_gc(caught_hr)
assert live_tk_and_app() == [], live_tk_and_app()

# 8e. CARBON-R37-3 + single-retry in _destroy_owned_widgets: KI at w.destroy() retries remaining frames & re-raises KI
r_dow = orig_tk()
keep_dow = tk.Button(r_dow, text="keep-dow")
keep_dow.grid(row=9, column=0)
base_dow_children = set(r_dow.children)
dow_code, dow_destroy_ln = _find_line(app_main.App._destroy_owned_widgets, "w.destroy()")
fired_dow, tr_dow = _make_once_tracer(dow_code, dow_destroy_ln, "KI at w.destroy() in _destroy_owned_widgets")
caught_dow = []
lk_dow = SimLink(clock=ManualClock())
try:
    sys.settrace(tr_dow)
    app_main.App(r_dow, HandClient(lk_dow), lk_dow, store=_FailStore())
except KeyboardInterrupt as exc:
    caught_dow.append(exc)
finally:
    sys.settrace(None)
assert fired_dow == [1] and len(caught_dow) == 1, (fired_dow, caught_dow)
assert set(r_dow.children) == base_dow_children, set(r_dow.children) - base_dow_children
assert set(r_dow.tk.splitlist(r_dow.tk.call("winfo", "children", "."))) == {keep_dow._w}
r_dow.destroy()
del r_dow, keep_dow, lk_dow
gc.collect()
assert_no_tkapp_reachable(caught_dow, label="_destroy_owned_widgets KI")
worker_gc(caught_dow)
assert live_tk_and_app() == [], live_tk_and_app()
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr, res.stderr


def test_r38_camera_thread_start_failure_cli_and_grid_weights(tmp_path: Path) -> None:
    """OPUS-R37-1, CARBON-R37-5 & OPUS-R37-2:
    1. A real threading.Thread subclass whose start() raises RuntimeError("can't start new thread")
       or KeyboardInterrupt must re-raise that exact exception object (identity) without being
       masked by RuntimeError("cannot join thread before it is started").
    2. Failed App.__init__ on a caller-owned root (in redraw() or camera thread start) must
       restore caller root column 1 and row 0 grid weights identically (both default 0 and custom).
    3. End-to-end CLI `app/main.py --sim --camera 0` under a camera-thread-start failure hook
       prints the real cause (`can't start new thread`) for RuntimeError and propagates
       KeyboardInterrupt instead of masking either as `cannot join thread before it is started`."""
    import os
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    # Part 1 & 2: API identity re-raise + caller-root grid weight restore (0/0 and custom 3/7)
    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, threading, tkinter as tk
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink

gc.disable()
orig_thread = app_main.threading.Thread
orig_redraw = app_main.App.redraw

for init_col1, init_row0 in ((0, 0), (3, 7)):
    r = tk.Tk()
    if init_col1:
        r.columnconfigure(1, weight=init_col1)
    if init_row0:
        r.rowconfigure(0, weight=init_row0)
    assert r.grid_columnconfigure(1)["weight"] == init_col1
    assert r.grid_rowconfigure(0)["weight"] == init_row0

    # 1a. Real Thread subclass start() raises RuntimeError("can't start new thread")
    os_err = RuntimeError("can't start new thread")
    class _NoStartOsErrThread(orig_thread):
        def start(self):
            raise os_err

    app_main.threading.Thread = _NoStartOsErrThread
    try:
        lk = SimLink(clock=ManualClock())
        caught = None
        try:
            app_main.App(r, HandClient(lk), lk, camera=0)
        except BaseException as exc:
            caught = exc
        assert caught is os_err, f"expected exact os_err, got {caught!r}"
        del lk
    finally:
        app_main.threading.Thread = orig_thread
    assert r.grid_columnconfigure(1)["weight"] == init_col1
    assert r.grid_rowconfigure(0)["weight"] == init_row0

    # 1b. Real Thread subclass start() raises KeyboardInterrupt
    ki_err = KeyboardInterrupt("ctrl-c in thread start")
    class _NoStartKiThread(orig_thread):
        def start(self):
            raise ki_err

    app_main.threading.Thread = _NoStartKiThread
    try:
        lk2 = SimLink(clock=ManualClock())
        caught_ki = None
        try:
            app_main.App(r, HandClient(lk2), lk2, camera=0)
        except BaseException as exc:
            caught_ki = exc
        assert caught_ki is ki_err, f"expected exact ki_err, got {caught_ki!r}"
        del lk2
    finally:
        app_main.threading.Thread = orig_thread
    assert r.grid_columnconfigure(1)["weight"] == init_col1
    assert r.grid_rowconfigure(0)["weight"] == init_row0

    # 1c. NEON-R38-4 M9c: Thread.start() launches thread then raises KI -> App.__init__ cleanup joins it
    post_ki = KeyboardInterrupt("ctrl-c right after OS thread launch")
    cam_started = threading.Event()
    cam_exited = threading.Event()
    orig_cam_lm = app_main.teleop.camera_landmarks
    def _post_ki_cam(camera=0, stop=None):
        cam_started.set()
        if stop is not None:
            stop.wait(5.0)
        import time as _time
        _time.sleep(0.08)
        cam_exited.set()
        if False:
            yield None

    spawned_cam = []
    class _PostStartKiThread(orig_thread):
        def start(self):
            super().start()
            spawned_cam.append(self)
            assert cam_started.wait(2.0)
            raise post_ki

    app_main.teleop.camera_landmarks = _post_ki_cam
    app_main.threading.Thread = _PostStartKiThread
    try:
        lk_m9c = SimLink(clock=ManualClock())
        caught_m9c = None
        try:
            app_main.App(r, HandClient(lk_m9c), lk_m9c, camera=0)
        except BaseException as exc:
            caught_m9c = exc
        assert caught_m9c is post_ki, f"expected exact post_ki, got {caught_m9c!r}"
        assert spawned_cam and not spawned_cam[0].is_alive(), "post-start KI camera thread was not joined"
        assert cam_exited.is_set(), "camera_loop stop event was not observed"
        del lk_m9c
    finally:
        app_main.threading.Thread = orig_thread
        app_main.teleop.camera_landmarks = orig_cam_lm
    assert r.grid_columnconfigure(1)["weight"] == init_col1
    assert r.grid_rowconfigure(0)["weight"] == init_row0

    # 2. Failed redraw() after columnconfigure/rowconfigure restores grid weights identically
    redraw_err = RuntimeError("redraw failed")
    app_main.App.redraw = lambda self: (_ for _ in ()).throw(redraw_err)
    try:
        lk3 = SimLink(clock=ManualClock())
        caught_rd = None
        try:
            app_main.App(r, HandClient(lk3), lk3)
        except BaseException as exc:
            caught_rd = exc
        assert caught_rd is redraw_err, f"expected exact redraw_err, got {caught_rd!r}"
        del lk3
    finally:
        app_main.App.redraw = orig_redraw
    assert r.grid_columnconfigure(1)["weight"] == init_col1
    assert r.grid_rowconfigure(0)["weight"] == init_row0

    r.destroy()
    del r
gc.collect()
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr, res.stderr

    # Part 3: End-to-end CLI check via temporary sitecustomize.py (using background-Tk hook)
    hook_dir = tmp_path / "camhook"
    hook_dir.mkdir()
    (hook_dir / "sitecustomize.py").write_text(
        "import os, sys, threading\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from tests.conftest import install_macos_background_tk\n"
        "install_macos_background_tk()\n"
        "_orig_start = threading.Thread.start\n"
        "def _hook_start(self):\n"
        "    tgt = getattr(self, '_target', None)\n"
        "    if getattr(tgt, '__name__', None) == 'camera_loop':\n"
        "        mode = os.environ.get('HAND1_R38_CAMHOOK', '')\n"
        "        if mode == 'oserr':\n"
        "            raise RuntimeError(\"can't start new thread\")\n"
        "        if mode == 'ki':\n"
        "            raise KeyboardInterrupt('ctrl-c during camera start')\n"
        "    return _orig_start(self)\n"
        "threading.Thread.start = _hook_start\n"
    )

    base_env = dict(os.environ)
    existing_pp = base_env.get("PYTHONPATH", "")
    base_env["PYTHONPATH"] = f"{hook_dir}{os.pathsep}{existing_pp}" if existing_pp else str(hook_dir)

    env_oserr = dict(base_env, HAND1_R38_CAMHOOK="oserr")
    res_oserr = subprocess.run(
        [sys.executable, "-B", "app/main.py", "--sim", "--camera", "0"],
        cwd=str(ROOT),
        env=env_oserr,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_oserr.returncode == 1, (res_oserr.returncode, res_oserr.stdout, res_oserr.stderr)
    oserr_lines = [ln for ln in res_oserr.stderr.splitlines() if ln.strip()]
    assert len(oserr_lines) == 1, oserr_lines
    assert "can't start new thread" in oserr_lines[0], oserr_lines
    assert "cannot join thread before it is started" not in res_oserr.stderr, res_oserr.stderr

    env_ki = dict(base_env, HAND1_R38_CAMHOOK="ki")
    res_ki = subprocess.run(
        [sys.executable, "-B", "app/main.py", "--sim", "--camera", "0"],
        cwd=str(ROOT),
        env=env_ki,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_ki.returncode != 0, (res_ki.returncode, res_ki.stdout, res_ki.stderr)
    assert "cannot join thread before it is started" not in res_ki.stderr, res_ki.stderr
    assert "KeyboardInterrupt" in res_ki.stderr, res_ki.stderr



# ==============================================================================
# Round 39 regression tests (NEON-R38-1..4, CARBON-R38-1..4, OPUS-R38-1..6)
# ==============================================================================


def test_r39_hold_until_enter_thread_start_and_interrupt_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    """NEON-R38-1: hold_until_enter() wraps hc.enable() and heartbeat thread creation/start
    strictly inside try/finally so pre-start RuntimeError, post-start KeyboardInterrupt,
    post-enable/pre-start KeyboardInterrupt, and join-time interrupts ALWAYS signal and join
    any live heartbeat thread (zero leaked H threads) and immediately call hc.stop(), while
    preserving the HandError(refused=True) skip on explicit E refusal."""
    import builtins
    import inspect
    import sys
    import threading
    import time

    from app import client as app_client
    from app.client import HandClient, HandError, ManualClock, SimLink, hold_until_enter
    from cad import kinematics as K

    # 1. Pre-start Thread.start() RuntimeError("can't start new thread"): exact error, hc.stop() sent
    orig_thread = app_client.threading.Thread
    os_err = RuntimeError("can't start new thread")

    class _PreStartFailThread(orig_thread):
        def start(self) -> None:
            raise os_err

    lk1 = SimLink(clock=ManualClock())
    hc1 = HandClient(lk1)
    hc1.set_pose(K.home_pose())
    with monkeypatch.context() as mp:
        mp.setattr(app_client.threading, "Thread", _PreStartFailThread)
        with pytest.raises(RuntimeError) as exc_info:
            hold_until_enter(hc1, "hold> ")
    assert exc_info.value is os_err
    assert lk1.sim.enabled is False and lk1.sim.oe is False and lk1.sim.reason == "host"

    # 2. Post-start Thread.start() launches thread then raises KeyboardInterrupt: thread joined, zero leaked H, hc.stop() sent
    post_ki = KeyboardInterrupt("KI right after start()")
    spawned: list[threading.Thread] = []
    hb_after_return = [0]
    done_returning = [False]

    class _TrackingSimLink(SimLink):
        def request(self, line: str, timeout_s: float | None = None) -> str:
            if done_returning[0] and line == "H":
                hb_after_return[0] += 1
            return super().request(line, timeout_s)

    class _PostStartKiThread(orig_thread):
        def start(self) -> None:
            super().start()
            spawned.append(self)
            raise post_ki

    lk2 = _TrackingSimLink(clock=ManualClock())
    hc2 = HandClient(lk2)
    hc2.set_pose(K.home_pose())
    with monkeypatch.context() as mp:
        mp.setattr(app_client.threading, "Thread", _PostStartKiThread)
        with pytest.raises(KeyboardInterrupt) as exc_info2:
            hold_until_enter(hc2, "hold> ")
    done_returning[0] = True
    assert exc_info2.value is post_ki
    assert spawned and not spawned[0].is_alive(), "heartbeat thread leaked after post-start KI"
    assert lk2.sim.enabled is False and lk2.sim.oe is False and lk2.sim.reason == "host"
    time.sleep(0.12)
    assert hb_after_return[0] == 0, f"leaked heartbeat sent {hb_after_return[0]} H frames after return"

    # 3. KI right after hc.enable() before thread creation (settrace on threading.Thread line)
    hue_code = hold_until_enter.__code__
    hue_src, hue_start = inspect.getsourcelines(hold_until_enter)
    th_create_ln = next(hue_start + i for i, ln in enumerate(hue_src) if "threading.Thread(target=beat" in ln)
    fired_pre = [0]

    def _tr_pre(frame, event, arg):
        if event == "call":
            return _tr_pre if frame.f_code is hue_code else None
        if event == "line" and frame.f_code is hue_code and frame.f_lineno == th_create_ln and fired_pre[0] == 0:
            fired_pre[0] += 1
            sys.settrace(None)
            raise KeyboardInterrupt("KI after hc.enable() before Thread()")
        return _tr_pre

    lk3 = SimLink(clock=ManualClock())
    hc3 = HandClient(lk3)
    hc3.set_pose(K.home_pose())
    sys.settrace(_tr_pre)
    try:
        with pytest.raises(KeyboardInterrupt):
            hold_until_enter(hc3, "hold> ")
    finally:
        sys.settrace(None)
    assert fired_pre == [1]
    assert lk3.sim.enabled is False and lk3.sim.oe is False and lk3.sim.reason == "host"

    # 4. KI during thread.join() in finally still sends hc.stop() via inner finally
    lk4 = SimLink(clock=ManualClock())
    hc4 = HandClient(lk4)
    hc4.set_pose(K.home_pose())
    join_ki_fired = [0]

    class _KiJoinThread(orig_thread):
        def join(self, timeout: float | None = None) -> None:
            if join_ki_fired[0] == 0:
                join_ki_fired[0] += 1
                super().join(timeout=timeout)
                raise KeyboardInterrupt("second KI in join()")
            super().join(timeout=timeout)

    with monkeypatch.context() as mp:
        mp.setattr(app_client.threading, "Thread", _KiJoinThread)
        mp.setattr(builtins, "input", lambda _p="": (_ for _ in ()).throw(KeyboardInterrupt("Ctrl-C in input")))
        with pytest.raises(KeyboardInterrupt):
            hold_until_enter(hc4, "hold> ")
    assert join_ki_fired == [1]
    assert lk4.sim.enabled is False and lk4.sim.oe is False and lk4.sim.reason == "host"

    # 5. Explicit E refusal (HandError.refused=True) does NOT send spurious hc.stop()
    stop_calls = [0]

    class _RefuseEnableLink(SimLink):
        def request(self, line: str, timeout_s: float | None = None) -> str:
            if line == "X":
                stop_calls[0] += 1
            return super().request(line, timeout_s)

    lk5 = _RefuseEnableLink(clock=ManualClock())
    hc5 = HandClient(lk5)
    # After a stop without a fresh set_pose(), firmware explicitly refuses E (ERR E pose required)
    hc5.stop()
    stop_calls[0] = 0
    with pytest.raises(HandError) as exc_info5:
        hold_until_enter(hc5, "hold> ")
    assert exc_info5.value.refused is True
    assert stop_calls == [0], f"explicit E refusal must not send X, got {stop_calls}"


def test_r39_run_gui_sigterm_sighup_and_tk_init_interrupt(tmp_path: Path) -> None:
    """OPUS-R38-2 & CARBON-R38-2:
    1. Real external SIGTERM and SIGHUP sent to a live run_gui() mainloop trigger clean
       Python teardown (hc.stop(), link.close(), Tk destruction, exit 128+sig, zero
       'Fatal Python error') instead of Tk 9 aborting the process.
    2. Inherited SIG_IGN on SIGTERM/SIGHUP is preserved during run_gui(), and prior custom
       handlers on SIGINT/SIGTERM/SIGHUP are restored identically in finally.
    3. Interrupting or failing inside Tk._loadtk() or Tk.readprofile() (after _tkinter.create()
       but before tk.Tk() returns) destroys '.', clears tkinter._default_root, stops hardware,
       closes link, restores signals, and leaves 0 leaked Tk/TkappObject refs under worker GC."""
    import os
    import signal
    import subprocess
    import sys
    import time

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    # Part 1: Real external SIGTERM and SIGHUP sent to live run_gui() mainloop
    for sig_name in ("SIGTERM", "SIGHUP"):
        sig_num = getattr(signal, sig_name, None)
        if sig_num is None:
            continue
        ready = tmp_path / f"ready_{sig_name}.txt"
        marker = tmp_path / f"marker_{sig_name}.txt"
        harness = tmp_path / f"harness_{sig_name}.py"
        harness.write_text(
            _tk_subprocess_preamble(pin_sigint=True)
            + f"""
import signal
from pathlib import Path
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink
from cad import kinematics as K

signal.signal(signal.{sig_name}, signal.SIG_DFL)
ready = Path({str(ready)!r})
marker = Path({str(marker)!r})

class TrackLink(SimLink):
    def request(self, line, timeout_s=None):
        res = super().request(line, timeout_s)
        if line == "X":
            with marker.open("a") as f:
                f.write("STOP_SENT\\n")
        return res

    def close(self):
        with marker.open("a") as f:
            f.write("LINK_CLOSED\\n")
        super().close()

link = TrackLink(clock=ManualClock())
hc = HandClient(link)
hc.set_pose(K.home_pose())
hc.enable()

orig_step = app_main.App.step
def _step(self):
    orig_step(self)
    if not ready.exists():
        ready.write_text("ready\\n")

app_main.App.step = _step
code = None
try:
    app_main.run_gui(hc, link, "r39-{sig_name}")
except SystemExit as exc:
    code = exc.code
finally:
    with marker.open("a") as f:
        f.write(f"EXIT_CODE={{code}}\\n")
        f.write(f"ENABLED={{link.sim.enabled}},REASON={{link.sim.reason}}\\n")
        f.write(f"RESTORED={{signal.getsignal(signal.{sig_name}) == signal.SIG_DFL}}\\n")
"""
        )
        with subprocess.Popen(
            [sys.executable, "-B", str(harness)],
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as proc:
            try:
                deadline = time.monotonic() + 30.0
                while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.05)
                assert ready.exists(), f"{sig_name} harness did not reach first tick: rc={proc.poll()}"
                os.kill(proc.pid, sig_num)
                out, err = proc.communicate(timeout=15.0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
        lines = marker.read_text().splitlines() if marker.exists() else []
        assert proc.returncode == 0, (sig_name, proc.returncode, lines, out, err)
        assert "Fatal Python error" not in err, (sig_name, err)
        assert "STOP_SENT" in lines, (sig_name, lines, err)
        assert "LINK_CLOSED" in lines, (sig_name, lines, err)
        assert f"EXIT_CODE={128 + int(sig_num)}" in lines, (sig_name, lines, err)
        assert "ENABLED=False,REASON=host" in lines, (sig_name, lines, err)
        assert "RESTORED=True" in lines, (sig_name, lines, err)

    # Part 2: SIG_IGN preservation, custom handler restoration, and CARBON-R38-2 Tk._loadtk / Tk.readprofile KI
    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, inspect, os, signal, sys, threading, tkinter as tk, _tkinter
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink

gc.disable()
# Warm up macOS background activation policy before injecting mid-Tk.__init__ interrupts
_warm = tk.Tk()
_warm.destroy()
del _warm
gc.collect()

orig_tk = tk.Tk

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

def assert_no_tkapp_reachable(*roots, label=""):
    seen = set()
    q = [x for x in roots if x is not None]
    while q:
        o = q.pop()
        oid = id(o)
        if oid in seen:
            continue
        seen.add(oid)
        assert not isinstance(o, _tkinter.TkappType), f"{label}: retained live TkappObject"
        if isinstance(o, tk.Variable):
            assert getattr(o, "_tk", None) is None, f"{label}: retained Variable._tk"
        if isinstance(o, tk.Misc):
            assert not app_main._is_live_tkapp(getattr(o, "tk", None)), f"{label}: retained Misc.tk"
        if isinstance(o, type):
            continue
        for ref in gc.get_referents(o):
            if not isinstance(ref, type):
                q.append(ref)

def worker_gc(box):
    def _w():
        box.clear()
        gc.collect()
    th = threading.Thread(target=_w)
    th.start()
    th.join()

# 2a. Inherited SIG_IGN on SIGHUP/SIGTERM is preserved during and after run_gui()
if hasattr(signal, "SIGHUP") and hasattr(signal, "SIGTERM"):
    observed = {}
    class _CheckSigTk(orig_tk):
        def mainloop(self, n=0):
            observed["hup_in"] = signal.getsignal(signal.SIGHUP)
            observed["term_in"] = signal.getsignal(signal.SIGTERM)
            # Deliver SIGHUP while ignored: must NOT terminate or abort!
            os.kill(os.getpid(), signal.SIGHUP)
            self.after(20, self.quit)
            return super().mainloop(n)

    prev_hup = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    prev_term = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    tk.Tk = _CheckSigTk
    try:
        lk_ign = SimLink(clock=ManualClock())
        assert app_main.run_gui(HandClient(lk_ign), lk_ign, "r39-sig-ign") == 0
        del lk_ign
    finally:
        tk.Tk = orig_tk
        after_hup = signal.getsignal(signal.SIGHUP)
        after_term = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGHUP, prev_hup)
        signal.signal(signal.SIGTERM, prev_term)
    assert observed["hup_in"] == signal.SIG_IGN and after_hup == signal.SIG_IGN, (observed, after_hup)
    assert observed["term_in"] == signal.SIG_IGN and after_term == signal.SIG_IGN, (observed, after_term)
    gc.collect()
    assert live_tk_and_app() == [], live_tk_and_app()

# 2b. CARBON-R38-2: KI inside Tk._loadtk() and Tk.readprofile() (and TclError from readprofile)
for label, fn, needle in (
    ("loadtk-protocol", orig_tk._loadtk, "self.protocol"),
    ("readprofile-import", orig_tk.readprofile, "import os"),
):
    code = fn.__code__
    src_lines, start_ln = inspect.getsourcelines(fn)
    target_ln = next(start_ln + i for i, ln in enumerate(src_lines) if needle in ln)
    fired = [0]
    def _tr(frame, event, arg, _c=code, _ln=target_ln):
        if event == "call":
            return _tr if frame.f_code is _c else None
        if event == "line" and frame.f_code is _c and frame.f_lineno == _ln and fired[0] == 0:
            fired[0] += 1
            sys.settrace(None)
            raise KeyboardInterrupt(f"KI in {label}")
        return _tr

    events = []
    class _TrackTkInitLink(SimLink):
        def request(self, line, timeout_s=None):
            res = super().request(line, timeout_s)
            if line == "X":
                events.append("stop")
            return res
        def close(self):
            events.append("close")
            super().close()

    lk_ti = _TrackTkInitLink(clock=ManualClock())
    caught_ti = []
    sys.settrace(_tr)
    try:
        app_main.run_gui(HandClient(lk_ti), lk_ti, f"r39-{label}")
    except KeyboardInterrupt as exc:
        caught_ti.append(exc)
    finally:
        sys.settrace(None)
    assert fired == [1] and len(caught_ti) == 1, (label, fired, caught_ti)
    assert "stop" in events and "close" in events, (label, events)
    assert getattr(tk, "_default_root", None) is None, (label, getattr(tk, "_default_root", None))
    del lk_ti
    gc.collect()
    assert_no_tkapp_reachable(caught_ti, label=label)
    worker_gc(caught_ti)
    assert live_tk_and_app() == [], (label, live_tk_and_app())
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr and "Fatal Python error" not in res.stderr, res.stderr

    # Part 3 (CARBON-R39-3): Mid-Tk.__init__ failure (readprofile boom) re-asserts SIGHUP
    # (both SIG_IGN and SIG_DFL) BEFORE _teardown() so SIGHUP during hc.stop() never aborts in C.
    for mode_name, sig_expr in (("SIG_IGN", "signal.SIG_IGN"), ("SIG_DFL", "signal.SIG_DFL")):
        if not hasattr(signal, "SIGHUP"):
            continue
        script_r3 = _tk_subprocess_preamble(pin_sigint=True) + f"""
import os, signal, tkinter as tk
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink
from cad import kinematics as K

signal.signal(signal.SIGHUP, {sig_expr})
orig_rp = tk.Tk.readprofile
tk.Tk.readprofile = lambda self, *a, **kw: (_ for _ in ()).throw(RuntimeError("readprofile boom"))
events = []
class _SigOnStopLink(SimLink):
    def request(self, line, timeout_s=None):
        if line == "X":
            events.append("stop_start")
            os.kill(os.getpid(), signal.SIGHUP)
            events.append("stop_after_sighup")
        return super().request(line, timeout_s)
    def close(self):
        events.append("link_closed")
        super().close()

lk = _SigOnStopLink(clock=ManualClock())
hc = HandClient(lk)
hc.set_pose(K.home_pose())
hc.enable()
caught = None
try:
    app_main.run_gui(hc, lk, "r40-mid-tkinit-{mode_name}")
except RuntimeError as exc:
    caught = exc
finally:
    tk.Tk.readprofile = orig_rp
assert caught is not None and "readprofile boom" in str(caught), caught
assert events == ["stop_start", "stop_after_sighup", "link_closed"], events
assert lk.sim.enabled is False and lk.sim.reason == "host"
assert signal.getsignal(signal.SIGHUP) == {sig_expr}, signal.getsignal(signal.SIGHUP)
print("SURVIVED_CLEANLY")
"""
        res_r3 = subprocess.run(
            [sys.executable, "-B", "-c", script_r3],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res_r3.returncode == 0, (mode_name, res_r3.returncode, res_r3.stdout, res_r3.stderr)
        assert "SURVIVED_CLEANLY" in res_r3.stdout, (mode_name, res_r3.stdout, res_r3.stderr)
        assert "Fatal Python error" not in res_r3.stderr, (mode_name, res_r3.stderr)


def test_r39_tk_var_init_after_close_sysexit_and_shared_cb_state() -> None:
    """CARBON-R38-1, OPUS-R38-1, CARBON-R38-4 & OPUS-R38-4:
    1. CARBON-R38-1: Injecting KeyboardInterrupt at EVERY executable line of tk.Variable.__init__
       under both App(r, ...) and run_gui(...) triggers 0 unraisable Variable.__del__ errors,
       0 leaked PY_VAR* globals, 0 reachable TkappObject refs, and rc=0 under worker-thread GC.
    2. OPUS-R38-1: Caller <Destroy> handler raising SystemExit(73) propagates out of both
       app.close() and with App(...) (including when another Tk root is open in the same
       process) and never poisons a subsequent unrelated Tk().mainloop().
    3. CARBON-R38-4: Explicit app.close() inside with App(...) immediately raises KeyboardInterrupt
       triggered inside <Destroy> (e.g. _detach_tk_var) before subsequent body code runs.
    4. OPUS-R38-4: Calling app.close() from root.after() or root.after_idle() (both standalone
       and inside with App(...)) prints 0 stderr lines, never sets sys.last_*, stops hardware,
       and leaves App/Tk 100% collectable under worker-thread GC."""
    import subprocess
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, inspect, io, sys, threading, weakref, tkinter as tk, _tkinter
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink
from cad import kinematics as K

gc.disable()
orig_tk = tk.Tk
ATTRS = ("last_exc", "last_value", "last_traceback", "last_type")

def clear_sys_last():
    for a in ATTRS:
        if hasattr(sys, a):
            delattr(sys, a)

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

def assert_no_tkapp_reachable(*roots, label=""):
    seen = set()
    q = [x for x in roots if x is not None]
    while q:
        o = q.pop()
        oid = id(o)
        if oid in seen:
            continue
        seen.add(oid)
        assert not isinstance(o, _tkinter.TkappType), f"{label}: retained live TkappObject"
        if isinstance(o, tk.Variable):
            assert getattr(o, "_tk", None) is None, f"{label}: retained Variable._tk on {type(o).__name__}"
        if isinstance(o, tk.Misc):
            assert not app_main._is_live_tkapp(getattr(o, "tk", None)), f"{label}: retained Misc.tk on {type(o).__name__}"
        if isinstance(o, type):
            continue
        for ref in gc.get_referents(o):
            if not isinstance(ref, type):
                q.append(ref)

def worker_gc(box=None):
    def _w():
        if box is not None:
            box.clear()
        gc.collect()
    th = threading.Thread(target=_w)
    th.start()
    th.join()

# Known-positive self-test for assert_no_tkapp_reachable
_rs = orig_tk()
_sb = _rs.tk.splitlist
try:
    assert_no_tkapp_reachable(_sb, label="self-test")
    raise AssertionError("assert_no_tkapp_reachable failed known-positive self-test")
except AssertionError as _e:
    assert "retained live TkappObject" in str(_e)
del _sb
_rs.destroy()
del _rs
gc.collect()

# ==============================================================================
# 1. CARBON-R38-1: Every executable line of tk.Variable.__init__ under App() & run_gui()
# ==============================================================================
var_code = tk.Variable.__init__.__code__
exec_var_lines = set()
def _rec_var(frame, event, arg):
    if event == "call":
        return _rec_var if frame.f_code is var_code else None
    if event == "line":
        exec_var_lines.add(frame.f_lineno)
    return _rec_var

_rv = orig_tk()
sys.settrace(_rec_var)
_sv_probe = tk.StringVar(master=_rv, value="probe")
sys.settrace(None)
app_main._detach_tk_var(_sv_probe)
_rv.destroy()
del _sv_probe, _rv
gc.collect()
assert len(exec_var_lines) >= 6, exec_var_lines

unraisables = []
orig_unraisablehook = sys.unraisablehook
sys.unraisablehook = lambda u: unraisables.append(u)
try:
    for ln in sorted(exec_var_lines):
        for via_run_gui in (False, True):
            unraisables.clear()
            fired = [0]
            def _tr_v(frame, event, arg, _ln=ln):
                if event == "call":
                    return _tr_v if frame.f_code is var_code else None
                if event == "line" and frame.f_code is var_code and frame.f_lineno == _ln and fired[0] == 0:
                    fired[0] += 1
                    sys.settrace(None)
                    raise KeyboardInterrupt(f"KI at Variable.__init__:{_ln}")
                return _tr_v

            caught_v = []
            lk_v = SimLink(clock=ManualClock())
            if via_run_gui:
                sys.settrace(_tr_v)
                try:
                    app_main.run_gui(HandClient(lk_v), lk_v, f"r39-var-{ln}")
                except KeyboardInterrupt as exc:
                    caught_v.append(exc)
                finally:
                    sys.settrace(None)
            else:
                r_v = orig_tk()
                base_pv = {str(x) for x in r_v.tk.splitlist(r_v.tk.call("info", "globals", "PY_VAR*"))}
                sys.settrace(_tr_v)
                try:
                    app_main.App(r_v, HandClient(lk_v), lk_v)
                except KeyboardInterrupt as exc:
                    caught_v.append(exc)
                finally:
                    sys.settrace(None)
                leaked_pv = {str(x) for x in r_v.tk.splitlist(r_v.tk.call("info", "globals", "PY_VAR*"))} - base_pv
                assert leaked_pv == set(), (ln, leaked_pv)
                r_v.destroy()
                del r_v
            del lk_v
            gc.collect()
            assert fired == [1] and len(caught_v) == 1, (ln, via_run_gui, fired, caught_v)
            assert unraisables == [], (ln, via_run_gui, [repr(u.exc_value) for u in unraisables])
            assert_no_tkapp_reachable(caught_v, label=f"var-init-{ln}-{via_run_gui}")
            worker_gc(caught_v)
            assert live_tk_and_app() == [], (ln, via_run_gui, live_tk_and_app())
finally:
    sys.unraisablehook = orig_unraisablehook

# ==============================================================================
# 2. OPUS-R38-1 & NEON-R40-3: Real caller <Destroy> SystemExit(73) (both before
#    and after App creation) AND App._on_root_destroy SystemExit(73) propagate
#    cleanly out of app.close() and with App(...) (with or without another Tk
#    root open) with 0 leaked Tk/Frame/App and never poison subsequent mainloops
# ==============================================================================
import os, signal
for bind_order in ("before", "after"):
    for use_cm in (False, True):
        for with_other_root in (False, True):
            clear_sys_last()
            other_r = orig_tk() if with_other_root else None
            r_se = orig_tk()
            lk_se = SimLink(clock=ManualClock())
            hc_se = HandClient(lk_se)
            hc_se.set_pose(K.home_pose())
            hc_se.enable()
            se_fired = [0]
            def _raise_se(e, _r=r_se, _f=se_fired):
                if e.widget is _r and _f[0] == 0:
                    _f[0] += 1
                    raise SystemExit(73)
            if bind_order == "before":
                r_se.bind("<Destroy>", _raise_se, add="+")
            app_se = app_main.App(r_se, hc_se, lk_se)
            if bind_order == "after":
                r_se.bind("<Destroy>", _raise_se, add="+")
            caught_se = []
            try:
                if use_cm:
                    with app_se:
                        pass
                else:
                    app_se.close()
            except SystemExit as exc:
                caught_se.append(exc)
            del app_se
            assert se_fired == [1] and len(caught_se) == 1 and caught_se[0].code == 73, (
                bind_order, use_cm, with_other_root, se_fired, caught_se,
            )
            assert lk_se.sim.enabled is False, (bind_order, use_cm, with_other_root)
            assert not app_main._is_live_tkapp(r_se.tk), (bind_order, use_cm, with_other_root)
            del r_se, lk_se, hc_se, _raise_se
            # Next unrelated mainloop must NOT receive stale SystemExit(73)
            r_next = orig_tk()
            r_next.after(20, r_next.quit)
            r_next.mainloop()
            r_next.destroy()
            del r_next
            if other_r is not None:
                other_r.destroy()
                del other_r
            gc.collect()
            assert_no_tkapp_reachable(
                caught_se,
                *(getattr(sys, a, None) for a in ATTRS),
                label=f"caller-sysexit-{bind_order}-{use_cm}-{with_other_root}",
            )
            worker_gc(caught_se)
            assert live_tk_and_app() == [], (bind_order, use_cm, with_other_root, live_tk_and_app())

# 2a. App._on_root_destroy SystemExit(73) also propagates cleanly via cb_state["destroy_exc"]
for use_cm in (False, True):
    clear_sys_last()
    r_se = orig_tk()
    lk_se = SimLink(clock=ManualClock())
    hc_se = HandClient(lk_se)
    hc_se.set_pose(K.home_pose())
    hc_se.enable()
    orig_ctr = app_main.App._clear_tk_refs
    se_fired = [0]
    def _se_in_destroy(self, *a, _orig=orig_ctr, _f=se_fired, **kw):
        _orig(self, *a, **kw)
        if _f[0] == 0:
            _f[0] += 1
            raise SystemExit(73)
    app_main.App._clear_tk_refs = _se_in_destroy
    caught_se = []
    app_se = None
    try:
        try:
            if use_cm:
                with app_main.App(r_se, hc_se, lk_se):
                    pass
            else:
                app_se = app_main.App(r_se, hc_se, lk_se)
                app_se.close()
        except SystemExit as exc:
            caught_se.append(exc)
    finally:
        app_main.App._clear_tk_refs = orig_ctr
    del app_se
    assert se_fired == [1] and len(caught_se) == 1 and caught_se[0].code == 73, (use_cm, caught_se)
    assert lk_se.sim.enabled is False and not app_main._is_live_tkapp(r_se.tk)
    del r_se, lk_se, hc_se, _se_in_destroy
    gc.collect()
    assert_no_tkapp_reachable(caught_se, *(getattr(sys, a, None) for a in ATTRS), label=f"app-sysexit-{use_cm}")
    worker_gc(caught_se)
    assert live_tk_and_app() == [], (use_cm, live_tk_and_app())

# 2b. Real SIGTERM arriving inside <Destroy> during close()/with App is deferred, never parked
#     in _tkinter errorInCmd, completes full teardown, and raises SystemExit(128+SIGTERM)
if hasattr(signal, "SIGTERM"):
    prev_term_2b = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        for use_cm in (False, True):
            for with_other_root in (False, True):
                clear_sys_last()
                other_r = orig_tk() if with_other_root else None
                r_tm = orig_tk()
                lk_tm = SimLink(clock=ManualClock())
                hc_tm = HandClient(lk_tm)
                hc_tm.set_pose(K.home_pose())
                hc_tm.enable()
                sent_tm = [0]
                def _sig_on_destroy(e, _r=r_tm, _s=sent_tm):
                    if e.widget is _r and _s[0] == 0:
                        _s[0] += 1
                        os.kill(os.getpid(), signal.SIGTERM)
                r_tm.bind("<Destroy>", _sig_on_destroy, add="+")
                caught_tm = []
                app_tm = None
                try:
                    if use_cm:
                        with app_main.App(r_tm, hc_tm, lk_tm):
                            pass
                    else:
                        app_tm = app_main.App(r_tm, hc_tm, lk_tm)
                        app_tm.close()
                except SystemExit as exc:
                    caught_tm.append(exc)
                del app_tm
                assert sent_tm == [1] and len(caught_tm) == 1 and caught_tm[0].code == 128 + int(signal.SIGTERM), (
                    use_cm, with_other_root, sent_tm, caught_tm,
                )
                assert lk_tm.sim.enabled is False and not app_main._is_live_tkapp(r_tm.tk)
                assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
                del r_tm, lk_tm, hc_tm, _sig_on_destroy
                r_next = orig_tk()
                r_next.after(20, r_next.quit)
                r_next.mainloop()
                r_next.destroy()
                del r_next
                if other_r is not None:
                    other_r.destroy()
                    del other_r
                gc.collect()
                assert_no_tkapp_reachable(caught_tm, *(getattr(sys, a, None) for a in ATTRS), label=f"sigterm-destroy-{use_cm}")
                worker_gc(caught_tm)
                assert live_tk_and_app() == [], (use_cm, with_other_root, live_tk_and_app())
    finally:
        signal.signal(signal.SIGTERM, prev_term_2b)

# ==============================================================================
# 3. CARBON-R38-4: Explicit app.close() inside with App(...) immediately raises KI
# ==============================================================================
clear_sys_last()
dtv_code = app_main._detach_tk_var.__code__
dtv_src, dtv_start = inspect.getsourcelines(app_main._detach_tk_var)
unset_ln = next(dtv_start + i for i, ln in enumerate(dtv_src) if "tkapp.globalunsetvar(name)" in ln)
fired_c4 = [0]
def _tr_c4(frame, event, arg):
    if event == "call":
        return _tr_c4 if frame.f_code is dtv_code else None
    if event == "line" and frame.f_code is dtv_code and frame.f_lineno == unset_ln and fired_c4[0] == 0:
        fired_c4[0] += 1
        sys.settrace(None)
        raise KeyboardInterrupt("KI in app.close() inside with App")
    return _tr_c4

r_c4 = orig_tk()
lk_c4 = SimLink(clock=ManualClock())
post_close_ran = False
caught_c4 = []
try:
    with app_main.App(r_c4, HandClient(lk_c4), lk_c4) as app_c4:
        sys.settrace(_tr_c4)
        try:
            app_c4.close()
        finally:
            sys.settrace(None)
        post_close_ran = True
        raise RuntimeError("post-close error must not mask KI")
except BaseException as exc:
    caught_c4.append(exc)
assert fired_c4 == [1] and post_close_ran is False, (fired_c4, post_close_ran, caught_c4)
assert len(caught_c4) == 1 and isinstance(caught_c4[0], KeyboardInterrupt), caught_c4
del r_c4, lk_c4, app_c4
gc.collect()
assert_no_tkapp_reachable(caught_c4, *(getattr(sys, a, None) for a in ATTRS), label="carbon-r38-4")
worker_gc(caught_c4)
assert live_tk_and_app() == [], live_tk_and_app()

# ==============================================================================
# 4. OPUS-R38-4: app.close() from root.after() and root.after_idle()
# ==============================================================================
for sched_mode in ("after", "after_idle"):
    for use_cm in (False, True):
        clear_sys_last()
        buf = io.StringIO()
        old_err = sys.stderr
        sys.stderr = buf
        try:
            r_ac = orig_tk()
            lk_ac = SimLink(clock=ManualClock())
            closed_ac = [False]
            orig_close_ac = lk_ac.close
            def _mark_close(_c=closed_ac, _o=orig_close_ac):
                _c[0] = True
                _o()
            lk_ac.close = _mark_close
            hc_ac = HandClient(lk_ac)
            hc_ac.set_pose(K.home_pose())
            hc_ac.enable()
            if use_cm:
                with app_main.App(r_ac, hc_ac, lk_ac) as app_ac:
                    w_app = weakref.ref(app_ac)
                    w_r = weakref.ref(r_ac)
                    if sched_mode == "after":
                        r_ac.after(20, app_ac.close)
                    else:
                        r_ac.after_idle(app_ac.close)
                    r_ac.mainloop()
            else:
                app_ac = app_main.App(r_ac, hc_ac, lk_ac)
                w_app = weakref.ref(app_ac)
                w_r = weakref.ref(r_ac)
                if sched_mode == "after":
                    r_ac.after(20, app_ac.close)
                else:
                    r_ac.after_idle(app_ac.close)
                r_ac.mainloop()
            assert lk_ac.sim.enabled is False and closed_ac[0] is True, (sched_mode, use_cm)
            del app_ac, r_ac, lk_ac, hc_ac, _mark_close, orig_close_ac
        finally:
            sys.stderr = old_err
        gc.collect()
        assert buf.getvalue() == "", (sched_mode, use_cm, buf.getvalue())
        assert not hasattr(sys, "last_type") and not hasattr(sys, "last_traceback"), (sched_mode, use_cm)
        assert w_app() is None and w_r() is None, (sched_mode, use_cm, w_app(), w_r())
        worker_gc()
        assert live_tk_and_app() == [], (sched_mode, use_cm, live_tk_and_app())
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr, res.stderr


def test_r39_interrupt_resilient_teardown_latches_and_cleanup() -> None:
    """NEON-R38-2, NEON-R38-3, NEON-R38-4, CARBON-R38-3, OPUS-R38-3 & OPUS-R38-5:
    1. NEON-R38-2: Pre-try (try:-line) KeyboardInterrupt in _destroy_tk_root, _detach_tk_widgets,
       and _delete_tcl_commands completes teardown/detachment cleanly with 0 reachable TkappObject
       refs and rc=0 under worker-thread GC.
    2. NEON-R38-3: Single KeyboardInterrupt inside (or at try: of) App._unbind_root_destroy(),
       App._cancel_tick(), and App._restore_grid_weights() during failed App.__init__ still
       restores caller root bindings, cancels timers, restores custom grid weights (3/7),
       and collects the failed App.
    3. NEON-R38-4 & CARBON-R38-3: _cleanup_destroyed_root() deletes overridden WM_DELETE_WINDOW
       and <Escape> key bindings on raw Tcl 'destroy .' (both normal and single-KI interrupted),
       and App.__enter__ restores safe RCE if interrupted before _enter_stack.append().
    4. OPUS-R38-3 & OPUS-R38-5: Real call-boundary injections (destroy_entry, rce_factory,
       owned_iter) plus full line-by-line single-KI sweep over App.close() and
       App._stop_hardware_and_link() (API close+retry AND run_gui fallback) guarantee
       hc.stop() sent, link closed, root destroyed, caller <Destroy> invoked, _default_root
       cleared, 0 TkappObject refs, and live_tk_and_app() == []."""
    import subprocess
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, inspect, sys, threading, weakref, tkinter as tk, _tkinter
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink
from cad import kinematics as K

gc.disable()
orig_tk = tk.Tk
ATTRS = ("last_exc", "last_value", "last_traceback", "last_type")

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

def assert_no_tkapp_reachable(*roots, label=""):
    seen = set()
    q = [x for x in roots if x is not None]
    while q:
        o = q.pop()
        oid = id(o)
        if oid in seen:
            continue
        seen.add(oid)
        assert not isinstance(o, _tkinter.TkappType), f"{label}: retained live TkappObject"
        if isinstance(o, tk.Variable):
            assert getattr(o, "_tk", None) is None, f"{label}: retained Variable._tk on {type(o).__name__}"
        if isinstance(o, tk.Misc):
            assert not app_main._is_live_tkapp(getattr(o, "tk", None)), f"{label}: retained Misc.tk on {type(o).__name__}"
        if isinstance(o, type):
            continue
        for ref in gc.get_referents(o):
            if not isinstance(ref, type):
                q.append(ref)

def worker_gc(box=None):
    def _w():
        if box is not None:
            box.clear()
        gc.collect()
    th = threading.Thread(target=_w)
    th.start()
    th.join()

def _find_line(fn, needle):
    src_lines, start = inspect.getsourcelines(fn)
    for idx, ln in enumerate(src_lines):
        if needle in ln:
            return fn.__code__, start + idx
    raise AssertionError(f"could not find {needle!r} in {fn}")

def _make_once_tracer(target_code, target_line, msg):
    fired = [0]
    def _trace(frame, event, arg):
        if event == "call":
            return _trace if frame.f_code is target_code else None
        if event == "line" and frame.f_code is target_code and frame.f_lineno == target_line and fired[0] == 0:
            fired[0] += 1
            sys.settrace(None)
            raise KeyboardInterrupt(msg)
        return _trace
    return fired, _trace

# ==============================================================================
# 1. NEON-R38-2: Pre-try KI in _destroy_tk_root, _detach_tk_widgets, _delete_tcl_commands
# ==============================================================================
for lbl, fn, mode in (
    ("dtr-with", app_main._destroy_tk_root, "with"),
    ("dtr-direct", app_main._destroy_tk_root, "direct"),
    ("dtw-direct", app_main._detach_tk_widgets, "direct"),
    ("dtw-raw", app_main._detach_tk_widgets, "raw_dtr"),
    ("dtc-var", app_main._delete_tcl_commands, "var"),
    ("dtc-raw", app_main._delete_tcl_commands, "raw_dtr"),
):
    code, ln = _find_line(fn, "try:")
    fired, tr = _make_once_tracer(code, ln, f"pre-try KI in {lbl}")
    caught = []
    if mode in ("with", "direct"):
        r = orig_tk()
        lk = SimLink(clock=ManualClock())
        if mode == "with":
            try:
                with app_main.App(r, HandClient(lk), lk):
                    sys.settrace(tr)
            except KeyboardInterrupt as exc:
                caught.append(exc)
            finally:
                sys.settrace(None)
        else:
            a = app_main.App(r, HandClient(lk), lk)
            try:
                sys.settrace(tr)
                a.close()
            except KeyboardInterrupt as exc:
                caught.append(exc)
            finally:
                sys.settrace(None)
            del a
        assert fired == [1] and len(caught) == 1, (lbl, fired, caught)
        assert not app_main._is_live_tkapp(r.tk) and getattr(tk, "_default_root", None) is None, lbl
        del r, lk
    elif mode == "raw_dtr":
        r = orig_tk()
        try:
            sys.settrace(tr)
            app_main._destroy_tk_root(r)
        except KeyboardInterrupt as exc:
            caught.append(exc)
        finally:
            sys.settrace(None)
        assert fired == [1] and len(caught) == 1, (lbl, fired, caught)
        assert not app_main._is_live_tkapp(r.tk) and getattr(tk, "_default_root", None) is None, lbl
        del r
    else:
        r = orig_tk()
        sv = tk.StringVar(master=r, value="x")
        sv.trace_add("write", lambda *_a: None)
        try:
            sys.settrace(tr)
            app_main._detach_tk_var(sv)
        except KeyboardInterrupt as exc:
            caught.append(exc)
        finally:
            sys.settrace(None)
        assert fired == [1] and len(caught) == 1 and sv._tk is None, (lbl, fired, caught)
        r.destroy()
        del r, sv
    gc.collect()
    assert_no_tkapp_reachable(caught, *(getattr(sys, a, None) for a in ATTRS), label=lbl)
    worker_gc(caught)
    assert live_tk_and_app() == [], (lbl, live_tk_and_app())

# ==============================================================================
# 2. NEON-R38-3: Single-retry in _unbind_root_destroy, _cancel_tick, _restore_grid_weights
# ==============================================================================
class _FailStore:
    def names(self):
        raise RuntimeError("fail in refresh_list")

orig_thread = app_main.threading.Thread
class _FailCamThread(orig_thread):
    def start(self):
        raise RuntimeError("cam start boom")

for lbl, fn, needle, use_cam in (
    ("unbind-call", app_main.App._unbind_root_destroy, "root.unbind(", False),
    ("unbind-try", app_main.App._unbind_root_destroy, "try:", False),
    ("cancel-call", app_main.App._cancel_tick, "root.after_cancel(", True),
    ("cancel-try", app_main.App._cancel_tick, "try:", True),
    ("grid-col1", app_main.App._restore_grid_weights, "root.columnconfigure(1", False),
    ("grid-row0", app_main.App._restore_grid_weights, "root.rowconfigure(0", False),
    ("grid-try", app_main.App._restore_grid_weights, "try:", False),
):
    r_n3 = orig_tk()
    r_n3.columnconfigure(1, weight=3)
    r_n3.rowconfigure(0, weight=7)
    base_cmds = set(r_n3._tclCommands or ())
    code, ln = _find_line(fn, needle)
    fired, tr = _make_once_tracer(code, ln, f"KI in {lbl}")
    lk_n3 = SimLink(clock=ManualClock())
    caught_n3 = []
    if use_cam:
        app_main.threading.Thread = _FailCamThread
    try:
        sys.settrace(tr)
        try:
            app_main.App(
                r_n3,
                HandClient(lk_n3),
                lk_n3,
                camera=0 if use_cam else None,
                store=None if use_cam else _FailStore(),
            )
        except KeyboardInterrupt as exc:
            caught_n3.append(exc)
    finally:
        sys.settrace(None)
        app_main.threading.Thread = orig_thread
    assert fired == [1] and len(caught_n3) == 1, (lbl, fired, caught_n3)
    assert set(r_n3._tclCommands or ()) == base_cmds, (lbl, set(r_n3._tclCommands or ()) - base_cmds)
    assert r_n3.tk.splitlist(r_n3.tk.call("after", "info")) == (), (lbl, r_n3.tk.call("after", "info"))
    assert r_n3.grid_columnconfigure(1)["weight"] == 3, (lbl, r_n3.grid_columnconfigure(1))
    assert r_n3.grid_rowconfigure(0)["weight"] == 7, (lbl, r_n3.grid_rowconfigure(0))
    del lk_n3
    # Verify App.__init__ cleared its root local and releasing caught_n3 collects App while r_n3 stays alive
    assert caught_n3[0].__traceback__.tb_next.tb_frame.f_locals.get("root") is None, lbl
    caught_n3.clear()
    gc.collect()
    assert [o for o in gc.get_objects() if isinstance(o, app_main.App)] == [], lbl
    r_n3.destroy()
    del r_n3
    gc.collect()
    assert live_tk_and_app() == [], (lbl, live_tk_and_app())

# 2b. Direct unit checks on _unbind_root_destroy, _cancel_tick, and _restore_grid_weights own 2-attempt retry
for u_lbl, method_name, needle in (
    ("direct-unbind", "_unbind_root_destroy", "root.unbind("),
    ("direct-cancel", "_cancel_tick", "root.after_cancel("),
    ("direct-grid", "_restore_grid_weights", "root.columnconfigure(1"),
):
    r_u = orig_tk()
    r_u.columnconfigure(1, weight=3)
    r_u.rowconfigure(0, weight=7)
    lk_u = SimLink(clock=ManualClock())
    app_u = app_main.App(r_u, HandClient(lk_u), lk_u)
    fn_u = getattr(app_main.App, method_name)
    u_code, u_ln = _find_line(fn_u, needle)
    u_fired, u_tr = _make_once_tracer(u_code, u_ln, f"KI in {u_lbl}")
    u_caught = []
    sys.settrace(u_tr)
    try:
        getattr(app_u, method_name)()
    except KeyboardInterrupt as exc:
        u_caught.append(exc)
    finally:
        sys.settrace(None)
    assert u_fired == [1] and len(u_caught) == 1, (u_lbl, u_fired, u_caught)
    if method_name == "_unbind_root_destroy":
        assert "_on_root_destroy" not in r_u.bind("<Destroy>") and app_u._destroy_bind_id is None
    elif method_name == "_cancel_tick":
        assert r_u.tk.splitlist(r_u.tk.call("after", "info")) == () and app_u._tick_after_id is None
    else:
        assert r_u.grid_columnconfigure(1)["weight"] == 3 and r_u.grid_rowconfigure(0)["weight"] == 7
        assert app_u._saved_grid_weights is None
    app_u.close()
    del app_u, r_u, lk_u
    gc.collect()
    assert_no_tkapp_reachable(u_caught, label=u_lbl)
    worker_gc(u_caught)
    assert live_tk_and_app() == [], (u_lbl, live_tk_and_app())

# ==============================================================================
# 3. NEON-R38-4 & CARBON-R38-3: _cleanup_destroyed_root & App.__enter__ KI
# ==============================================================================
# 3a. WM_DELETE_WINDOW override + <Escape> key binding + raw Tcl 'destroy .'
r_c3 = orig_tk()
lk_c3 = SimLink(clock=ManualClock())
app_c3 = app_main.App(r_c3, HandClient(lk_c3), lk_c3)
r_c3.protocol("WM_DELETE_WINDOW", app_c3.close)
r_c3.bind("<Escape>", lambda _e: app_c3.stop())
w_r_c3, w_app_c3 = weakref.ref(r_c3), weakref.ref(app_c3)
r_c3.tk.call("destroy", ".")
del app_c3, r_c3, lk_c3
gc.collect()
assert w_r_c3() is None and w_app_c3() is None, (w_r_c3(), w_app_c3())
assert getattr(tk, "_default_root", None) is None
assert live_tk_and_app() == [], live_tk_and_app()

# 3b. Single KI inside _cleanup_destroyed_root during raw Tcl 'destroy .'
cdr_code, cdr_ln = _find_line(app_main._cleanup_destroyed_root, 'root_tk.call("bind", w_path, "<Destroy>")')
fired_cdr, tr_cdr = _make_once_tracer(cdr_code, cdr_ln, "KI inside _cleanup_destroyed_root")
r_c3b = orig_tk()
lk_c3b = SimLink(clock=ManualClock())
app_c3b = app_main.App(r_c3b, HandClient(lk_c3b), lk_c3b)
r_c3b.protocol("WM_DELETE_WINDOW", app_c3b.close)
r_c3b.bind("<Escape>", lambda _e: app_c3b.stop())
w_r_c3b, w_app_c3b = weakref.ref(r_c3b), weakref.ref(app_c3b)
sys.settrace(tr_cdr)
try:
    r_c3b.tk.call("destroy", ".")
finally:
    sys.settrace(None)
assert fired_cdr == [1]
# Clear any sys.last_* written by unmodified Tk report_callback_exception on raw destroy
for _a in ATTRS:
    if hasattr(sys, _a):
        delattr(sys, _a)
del app_c3b, r_c3b, lk_c3b
gc.collect()
assert w_r_c3b() is None and w_app_c3b() is None, (w_r_c3b(), w_app_c3b())
assert getattr(tk, "_default_root", None) is None
assert live_tk_and_app() == [], live_tk_and_app()

# 3c. App.__enter__ KI right before _enter_stack.append() restores prior report_callback_exception
ent_code, ent_ln = _find_line(app_main.App.__enter__, "self._enter_stack.append(")
fired_ent, tr_ent = _make_once_tracer(ent_code, ent_ln, "KI in App.__enter__")
r_ent = orig_tk()
def _prior_rce(exc, val, tb):
    pass
r_ent.report_callback_exception = _prior_rce
lk_ent = SimLink(clock=ManualClock())
app_ent = app_main.App(r_ent, HandClient(lk_ent), lk_ent)
caught_ent = []
sys.settrace(tr_ent)
try:
    app_ent.__enter__()
except KeyboardInterrupt as exc:
    caught_ent.append(exc)
finally:
    sys.settrace(None)
assert fired_ent == [1] and len(caught_ent) == 1
assert r_ent.report_callback_exception is _prior_rce, "App.__enter__ leaked safe RCE on interrupt"
app_ent.close()
del r_ent.report_callback_exception, app_ent, r_ent, lk_ent, _prior_rce
gc.collect()
assert_no_tkapp_reachable(caught_ent, label="enter-ki")
worker_gc(caught_ent)
assert live_tk_and_app() == [], live_tk_and_app()

# ==============================================================================
# 4. OPUS-R38-3 & OPUS-R38-5: Real call-boundary KI + full close() line sweep
# ==============================================================================
# 4a. Real call-boundary injections without sys.settrace: destroy_entry, rce_factory, owned_iter
for mode in ("destroy_entry", "rce_factory", "owned_iter"):
    r_cb = orig_tk()
    r_cb.columnconfigure(1, weight=3)
    r_cb.rowconfigure(0, weight=2)
    caller_frame = tk.Frame(r_cb, name="callerframe")
    caller_dest = []
    r_cb.bind("<Destroy>", lambda e, _d=caller_dest: _d.append(str(e.widget)), add="+")
    lk_cb = SimLink(clock=ManualClock())
    closed_cb = [False]
    orig_c = lk_cb.close
    def _mc(_c=closed_cb, _o=orig_c):
        _c[0] = True
        _o()
    lk_cb.close = _mc
    hc_cb = HandClient(lk_cb)
    hc_cb.set_pose(K.home_pose())
    hc_cb.enable()
    app_cb = app_main.App(r_cb, hc_cb, lk_cb)

    hit = [0]
    caught_cb = []
    if mode == "destroy_entry":
        orig_fn = app_main._destroy_tk_root
        def _wrap_dtr(*a, **kw):
            if hit[0] == 0:
                hit[0] += 1
                raise KeyboardInterrupt("real-boundary destroy_entry")
            return orig_fn(*a, **kw)
        app_main._destroy_tk_root = _wrap_dtr
        try:
            try:
                app_cb.close()
            except KeyboardInterrupt as exc:
                caught_cb.append(exc)
        finally:
            app_main._destroy_tk_root = orig_fn
    elif mode == "rce_factory":
        orig_fn = app_main._make_safe_callback_exception_handler
        def _wrap_rce(*a, **kw):
            if hit[0] == 0:
                hit[0] += 1
                raise KeyboardInterrupt("real-boundary rce_factory")
            return orig_fn(*a, **kw)
        app_main._make_safe_callback_exception_handler = _wrap_rce
        try:
            try:
                app_cb.close()
            except KeyboardInterrupt as exc:
                caught_cb.append(exc)
        finally:
            app_main._make_safe_callback_exception_handler = orig_fn
    else:
        class _BoomList(list):
            def __iter__(self):
                if hit[0] == 0:
                    hit[0] += 1
                    raise KeyboardInterrupt("real-boundary owned_iter")
                return super().__iter__()
        app_cb._owned_widgets = _BoomList(app_cb._owned_widgets)
        try:
            app_cb.close()
        except KeyboardInterrupt as exc:
            caught_cb.append(exc)

    # Single-shot assertions BEFORE any idempotent retry (NEON-R39-2 / CARBON-R39-1)
    assert hit == [1] and len(caught_cb) == 1, (mode, hit, caught_cb)
    assert lk_cb.sim.enabled is False and closed_cb[0] is True, (mode, lk_cb.sim.enabled, closed_cb)
    assert not app_main._is_live_tkapp(r_cb.tk), (mode, "root still attached")
    assert ".callerframe" in caller_dest and "." in caller_dest, (mode, caller_dest)
    assert getattr(tk, "_default_root", None) is None, mode
    app_cb.close()  # idempotency check AFTER single-shot assertions pass
    del app_cb, caller_frame, r_cb, lk_cb, hc_cb, _mc, orig_c
    gc.collect()
    assert_no_tkapp_reachable(caught_cb, *(getattr(sys, a, None) for a in ATTRS), label=mode)
    worker_gc(caught_cb)
    assert live_tk_and_app() == [], (mode, live_tk_and_app())

# 4b. Line-by-line single-KI sweep over App.close() and App._stop_hardware_and_link() (API + run_gui)
for target_fn in (app_main.App.close, app_main.App._stop_hardware_and_link):
    src_lines, start_ln = inspect.getsourcelines(target_fn)
    code = target_fn.__code__
    exec_lines = set()
    def _rec(frame, event, arg, _c=code):
        if event == "call":
            return _rec if frame.f_code is _c else None
        if event == "line":
            exec_lines.add(frame.f_lineno)
        return _rec
    r0 = orig_tk()
    lk0 = SimLink(clock=ManualClock())
    hc0 = HandClient(lk0)
    hc0.set_pose(K.home_pose())
    hc0.enable()
    a0 = app_main.App(r0, hc0, lk0)
    sys.settrace(_rec)
    a0.close()
    sys.settrace(None)
    del a0, r0, lk0, hc0
    gc.collect()

    for ln in sorted(exec_lines):
        if src_lines[ln - start_ln].strip() == "try:":
            continue
        r_sw = orig_tk()
        caller_dest_sw = []
        r_sw.bind("<Destroy>", lambda e, _r=r_sw, _d=caller_dest_sw: _d.append(str(e.widget)) if e.widget is _r else None, add="+")
        lk_sw = SimLink(clock=ManualClock())
        closed_sw = [False]
        orig_c_sw = lk_sw.close
        def _mc_sw(_c=closed_sw, _o=orig_c_sw):
            _c[0] = True
            _o()
        lk_sw.close = _mc_sw
        hc_sw = HandClient(lk_sw)
        hc_sw.set_pose(K.home_pose())
        hc_sw.enable()
        a_sw = app_main.App(r_sw, hc_sw, lk_sw)
        fired_sw, tr_sw = _make_once_tracer(code, ln, f"KI at {target_fn.__name__}:{ln}")
        caught_sw = []
        sys.settrace(tr_sw)
        try:
            a_sw.close()
        except KeyboardInterrupt as exc:
            caught_sw.append(exc)
        finally:
            sys.settrace(None)
        # Single-shot assertions BEFORE any idempotent second close() (NEON-R39-2, CARBON-R39-1, M4a)
        assert fired_sw == [1] and len(caught_sw) == 1, (target_fn.__name__, ln, fired_sw, caught_sw)
        assert lk_sw.sim.enabled is False and closed_sw[0] is True, (target_fn.__name__, ln, src_lines[ln - start_ln].strip())
        assert not app_main._is_live_tkapp(r_sw.tk), (target_fn.__name__, ln)
        assert caller_dest_sw == ["."], (target_fn.__name__, ln, caller_dest_sw)
        assert getattr(tk, "_default_root", None) is None, (target_fn.__name__, ln)
        a_sw.close()  # idempotency check AFTER single-shot assertions pass
        del a_sw, r_sw, lk_sw, hc_sw, _mc_sw, orig_c_sw
        gc.collect()
        assert_no_tkapp_reachable(caught_sw, label=f"sweep-{target_fn.__name__}-{ln}")
        worker_gc(caught_sw)
        assert live_tk_and_app() == [], (target_fn.__name__, ln, live_tk_and_app())

# 4c. run_gui() path: KI right before hc.stop() and link.close() still stops hardware & closes link
for needle in ("self.hc.stop()", "self.link.close()"):
    sh_code, sh_ln = _find_line(app_main.App._stop_hardware_and_link, needle)
    fired_rg, tr_rg = _make_once_tracer(sh_code, sh_ln, f"KI at {needle} in run_gui")
    class _QuickQuitTk(orig_tk):
        def mainloop(self, n=0):
            self.after(10, self.quit)
            return super().mainloop(n)
        def after(self, ms, func=None, *args):
            return super().after(ms, func, *args)

    orig_exit = app_main.App.__exit__
    def _traced_exit(self, *a, _tr=tr_rg):
        sys.settrace(_tr)
        try:
            return orig_exit(self, *a)
        finally:
            sys.settrace(None)

    lk_rg = SimLink(clock=ManualClock())
    closed_rg = [False]
    orig_c_rg = lk_rg.close
    def _mc_rg(_c=closed_rg, _o=orig_c_rg):
        _c[0] = True
        _o()
    lk_rg.close = _mc_rg
    hc_rg = HandClient(lk_rg)
    hc_rg.set_pose(K.home_pose())
    hc_rg.enable()
    caught_rg = []
    tk.Tk = _QuickQuitTk
    app_main.App.__exit__ = _traced_exit
    try:
        try:
            app_main.run_gui(hc_rg, lk_rg, f"r39-rg-{needle}")
        except KeyboardInterrupt as exc:
            caught_rg.append(exc)
    finally:
        tk.Tk = orig_tk
        app_main.App.__exit__ = orig_exit
    assert fired_rg == [1] and len(caught_rg) == 1, (needle, fired_rg, caught_rg)
    assert lk_rg.sim.enabled is False and closed_rg[0] is True, (needle, lk_rg.sim.enabled, closed_rg)
    del lk_rg, hc_rg, _mc_rg, orig_c_rg
    gc.collect()
    assert_no_tkapp_reachable(caught_rg, label=f"rg-{needle}")
    worker_gc(caught_rg)
    assert live_tk_and_app() == [], (needle, live_tk_and_app())
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr, res.stderr


# ==============================================================================
# Round 40 regression tests (OPUS-R39-1/2, NEON-R39-1..5, CARBON-R39-1..6)
# ==============================================================================


def test_r40_closable_link_double_ki_signal_deferral_and_camera_retries() -> None:
    """OPUS-R39-1, NEON-R39-5 & CARBON-R39-6:
    1. ClosableSimLink (raising LinkError('serial link is closed') after close(), mirroring SerialLink)
       receiving double-KI on teardown 'X' still delivers 'OK X' BEFORE closing the link in both
       App.close() and run_gui() (sim.enabled is False immediately, requests_after_close == []).
       Persistent 3x KI or pre-closed link never falsely latches _hw_stopped = True.
    2. _DeferSignals defers real SIGINT/SIGTERM during teardown (preserving SIG_IGN, restoring prior
       handlers, delivering recorded signal only if no primary exception is escaping, invoking custom
       host handlers, and retrying interrupted signal restoration so all signals restore -> kills M15/M3).
    3. Plain Exception in hc.stop() / link.close() is invoked exactly once (no 2x-5x amplification) in
       both App.close() and run_gui(), and active camera=0 single-KI on _camera_stop.set() and
       _join_camera_thread() still stops & joins the camera thread on a single close() (kills M18/M19)."""
    import subprocess
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, os, signal, sys, threading, time, tkinter as tk
import numpy as np
from app import main as app_main
from app.client import HandClient, LinkError, ManualClock, SimLink
from cad import kinematics as K

gc.disable()
orig_tk = tk.Tk

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

# ==============================================================================
# 1. OPUS-R39-1: ClosableSimLink double-KI on 'X' in App.close() AND run_gui()
# ==============================================================================
class ClosableSimLink(SimLink):
    def __init__(self, *, ki_on_x: int = 0):
        super().__init__(clock=ManualClock())
        self._closed = False
        self.ki_left = ki_on_x
        self.arm_ki = False
        self.x_attempts = []
        self.requests_after_close = []

    def request(self, line: str, timeout_s: float | None = None) -> str:
        if self._closed:
            self.requests_after_close.append(line)
            if line == "X":
                self.x_attempts.append("closed->LinkError")
            raise LinkError("serial link is closed")
        if line == "X" and self.arm_ki and self.ki_left > 0:
            self.ki_left -= 1
            self.x_attempts.append("KI-before-write")
            raise KeyboardInterrupt("double KI on X")
        res = super().request(line, timeout_s)
        if line == "X":
            self.x_attempts.append(f"delivered:{res}")
        return res

    def close(self) -> None:
        self._closed = True
        super().close()

# 1a. API App.close() with double-KI on 'X'
r1 = orig_tk()
lk1 = ClosableSimLink(ki_on_x=2)
hc1 = HandClient(lk1)
hc1.set_pose(K.home_pose())
hc1.enable()
app1 = app_main.App(r1, hc1, lk1)
lk1.arm_ki = True
caught1 = []
try:
    app1.close()
except KeyboardInterrupt as exc:
    caught1.append(exc)
assert len(caught1) == 1
assert lk1.x_attempts == ["KI-before-write", "KI-before-write", "delivered:OK X"], lk1.x_attempts
assert lk1.requests_after_close == [], lk1.requests_after_close
assert lk1.sim.enabled is False and lk1.sim.oe is False and lk1.sim.reason == "host"
assert app1._hw_stopped is True and app1._link_closed is True
assert not app_main._is_live_tkapp(r1.tk)
del app1, r1, lk1, hc1, caught1
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 1b. run_gui() with double-KI on 'X'
lk2 = ClosableSimLink(ki_on_x=2)
hc2 = HandClient(lk2)
hc2.set_pose(K.home_pose())
hc2.enable()
class _QuitAndArmTk(orig_tk):
    def mainloop(self, n=0):
        def _arm_and_quit():
            lk2.arm_ki = True
            self.quit()
        self.after(10, _arm_and_quit)
        return super().mainloop(n)
tk.Tk = _QuitAndArmTk
caught2 = []
try:
    try:
        app_main.run_gui(hc2, lk2, "r40-closable-double-ki")
    except KeyboardInterrupt as exc:
        caught2.append(exc)
finally:
    tk.Tk = orig_tk
assert len(caught2) == 1
assert lk2.x_attempts == ["KI-before-write", "KI-before-write", "delivered:OK X"], lk2.x_attempts
assert lk2.requests_after_close == [], lk2.requests_after_close
assert lk2.sim.enabled is False and lk2.sim.oe is False and lk2.sim.reason == "host"
del lk2, hc2, caught2
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 1c. Persistent 3x KI on 'X': link still closes, _hw_stopped stays False (never falsely latched),
#     and a 2nd close() sends 0 requests after close and keeps _hw_stopped False
r3 = orig_tk()
lk3 = ClosableSimLink(ki_on_x=5)
hc3 = HandClient(lk3)
hc3.set_pose(K.home_pose())
hc3.enable()
app3 = app_main.App(r3, hc3, lk3)
lk3.arm_ki = True
caught3 = []
try:
    app3.close()
except KeyboardInterrupt as exc:
    caught3.append(exc)
assert len(caught3) == 1
assert lk3._closed is True and app3._link_closed is True
assert app3._hw_stopped is False, "must not latch _hw_stopped True without delivering OK X"
assert lk3.requests_after_close == [], lk3.requests_after_close
app3.close()
assert app3._hw_stopped is False and lk3.requests_after_close == []
del app3, r3, lk3, hc3, caught3
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 1d. Pre-closed ClosableSimLink: _hw_stopped stays False (never latched from 'serial link is closed'),
#     and LinkError in hc.stop() + RuntimeError in link.close() still calls hc.stop() only once
r4 = orig_tk()
lk4 = ClosableSimLink()
hc4 = HandClient(lk4)
hc4.set_pose(K.home_pose())
hc4.enable()
app4 = app_main.App(r4, hc4, lk4)
lk4.close()
app4.close()
assert app4._hw_stopped is False and app4._link_closed is True and lk4.requests_after_close == ["X"]
del app4, r4, lk4, hc4
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

r4b = orig_tk()
lk4b = ClosableSimLink()
hc4b = HandClient(lk4b)
hc4b.set_pose(K.home_pose())
hc4b.enable()
lk4b.close()
lk4b_close_calls = [0]
def _boom_close_4b():
    lk4b_close_calls[0] += 1
    raise RuntimeError("close failed after closed-link LinkError")
lk4b.close = _boom_close_4b
app4b = app_main.App(r4b, hc4b, lk4b)
caught4b = []
try:
    app4b.close()
except RuntimeError as exc:
    caught4b.append(exc)
assert len(caught4b) == 1 and lk4b_close_calls == [1], (caught4b, lk4b_close_calls)
assert app4b._hw_stopped is False and lk4b.requests_after_close == ["X"], lk4b.requests_after_close
del app4b, r4b, lk4b, hc4b, caught4b, _boom_close_4b
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# ==============================================================================
# 2. _DeferSignals real-signal deferral, custom handler, SIG_IGN, & M15/M3 kill
# ==============================================================================
# 2a. Real SIGINT arriving mid-hc.stop() inside App.close() is deferred until full teardown finishes
r_s1 = orig_tk()
events_s1 = []
class _SigIntStopLink(SimLink):
    def request(self, line, timeout_s=None):
        if line == "X":
            events_s1.append("x_start")
            os.kill(os.getpid(), signal.SIGINT)
            events_s1.append("x_after_kill")
        return super().request(line, timeout_s)
    def close(self):
        events_s1.append("link_close")
        super().close()

lk_s1 = _SigIntStopLink(clock=ManualClock())
hc_s1 = HandClient(lk_s1)
hc_s1.set_pose(K.home_pose())
hc_s1.enable()
app_s1 = app_main.App(r_s1, hc_s1, lk_s1)
caught_s1 = []
try:
    app_s1.close()
except KeyboardInterrupt as exc:
    caught_s1.append(exc)
assert len(caught_s1) == 1
assert events_s1 == ["x_start", "x_after_kill", "link_close"], events_s1
assert lk_s1.sim.enabled is False and not app_main._is_live_tkapp(r_s1.tk)
assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
del app_s1, r_s1, lk_s1, hc_s1, caught_s1
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 2b. Primary exception escaping with App(...) AND run_gui() is NOT masked by a signal arriving during teardown
r_s2 = orig_tk()
lk_s2 = _SigIntStopLink(clock=ManualClock())
hc_s2 = HandClient(lk_s2)
hc_s2.set_pose(K.home_pose())
hc_s2.enable()
events_s1.clear()
caught_s2 = []
try:
    with app_main.App(r_s2, hc_s2, lk_s2):
        raise ValueError("primary body boom")
except BaseException as exc:
    caught_s2.append(exc)
assert len(caught_s2) == 1 and isinstance(caught_s2[0], ValueError), caught_s2
assert events_s1 == ["x_start", "x_after_kill", "link_close"], events_s1
assert lk_s2.sim.enabled is False and not app_main._is_live_tkapp(r_s2.tk)
del r_s2, lk_s2, hc_s2, caught_s2
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 2b-ii. run_gui() escaping_box primary exception suppresses _DeferSignals delivery in _run_gui_body finally (kills M04)
orig_ref = app_main.App.refresh_list
app_main.App.refresh_list = lambda self: (_ for _ in ()).throw(ValueError("primary run_gui boom"))
lk_s2r = _SigIntStopLink(clock=ManualClock())
hc_s2r = HandClient(lk_s2r)
hc_s2r.set_pose(K.home_pose())
hc_s2r.enable()
events_s1.clear()
caught_s2r = []
try:
    try:
        app_main.run_gui(hc_s2r, lk_s2r, "r40-defer-suppress")
    except BaseException as exc:
        caught_s2r.append(exc)
finally:
    app_main.App.refresh_list = orig_ref
assert len(caught_s2r) == 1 and isinstance(caught_s2r[0], ValueError), caught_s2r
assert events_s1 == ["x_start", "x_after_kill", "link_close"], events_s1
assert lk_s2r.sim.enabled is False
del lk_s2r, hc_s2r, caught_s2r
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 2b-iii. Inherited SIG_IGN is preserved untouched inside _DeferSignals on normal App.close() (kills M02)
if hasattr(signal, "SIGHUP"):
    prev_hup_ign = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        hup_obs = []
        class _HupIgnLink(SimLink):
            def request(self, line, timeout_s=None):
                if line == "X":
                    hup_obs.append(signal.getsignal(signal.SIGHUP))
                    os.kill(os.getpid(), signal.SIGHUP)
                return super().request(line, timeout_s)
        r_hi = orig_tk()
        lk_hi = _HupIgnLink(clock=ManualClock())
        hc_hi = HandClient(lk_hi)
        hc_hi.set_pose(K.home_pose())
        hc_hi.enable()
        app_hi = app_main.App(r_hi, hc_hi, lk_hi)
        app_hi.close()  # must return normally, NOT raise SystemExit(129)!
        assert hup_obs == [signal.SIG_IGN], hup_obs
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
        assert lk_hi.sim.enabled is False and not app_main._is_live_tkapp(r_hi.tk)
        del app_hi, r_hi, lk_hi, hc_hi
    finally:
        signal.signal(signal.SIGHUP, prev_hup_ign)
    gc.collect()
    assert live_tk_and_app() == [], live_tk_and_app()

# 2b-iv. Re-entrant _DeferSignals: inner context must not reinstall handlers or drop a deferred signal
#        when inner exits with a caught exception (kills M02_defer_reentrant)
reent_caught = []
try:
    with app_main._DeferSignals():
        outer_h = signal.getsignal(signal.SIGINT)
        try:
            with app_main._DeferSignals():
                assert signal.getsignal(signal.SIGINT) is outer_h
                os.kill(os.getpid(), signal.SIGINT)
                raise ValueError("inner caught")
        except ValueError:
            pass
        assert signal.getsignal(signal.SIGINT) is outer_h
except KeyboardInterrupt as exc:
    reent_caught.append(exc)
assert len(reent_caught) == 1, reent_caught
assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
del reent_caught, outer_h

# 2c. Prior custom host handler is called at boundary on standalone close() when signal arrives
custom_calls = []
def _custom_int(signum, frame):
    custom_calls.append(signum)
prev_i = signal.signal(signal.SIGINT, _custom_int)
try:
    r_s3 = orig_tk()
    lk_s3 = _SigIntStopLink(clock=ManualClock())
    hc_s3 = HandClient(lk_s3)
    hc_s3.set_pose(K.home_pose())
    hc_s3.enable()
    events_s1.clear()
    app_s3 = app_main.App(r_s3, hc_s3, lk_s3)
    app_s3.close()
    assert custom_calls == [int(signal.SIGINT)], custom_calls
    assert signal.getsignal(signal.SIGINT) is _custom_int
    assert lk_s3.sim.enabled is False and not app_main._is_live_tkapp(r_s3.tk)
    del app_s3, r_s3, lk_s3, hc_s3
finally:
    signal.signal(signal.SIGINT, prev_i)
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 2d. M15/M3 kill: single KI interrupting signal.signal() restoration during run_gui() finally
#     still restores ALL saved signals (SIGINT, SIGTERM, SIGHUP) and propagates KI!
orig_sig_fn = app_main.signal.signal
custom_h = lambda s, f: None
prev_saved = {}
for sname in ("SIGINT", "SIGTERM", "SIGHUP"):
    snum = getattr(signal, sname, None)
    if snum is not None:
        prev_saved[snum] = orig_sig_fn(snum, custom_h)
try:
    restore_ki_fired = [0]
    in_mainloop = [False]
    class _QuickTkM15(orig_tk):
        def mainloop(self, n=0):
            in_mainloop[0] = True
            self.after(10, self.quit)
            return super().mainloop(n)

    def _flaky_sig(sig_num, handler):
        # Fire ONLY on SIGINT->custom_h which runs exclusively in _run_gui_body's final _DeferSignals restore!
        if in_mainloop[0] and sig_num == signal.SIGINT and handler is custom_h and restore_ki_fired[0] == 0:
            restore_ki_fired[0] += 1
            raise KeyboardInterrupt("KI during signal restore")
        return orig_sig_fn(sig_num, handler)

    tk.Tk = _QuickTkM15
    app_main.signal.signal = _flaky_sig
    caught_m15 = []
    try:
        lk_m15 = SimLink(clock=ManualClock())
        try:
            app_main.run_gui(HandClient(lk_m15), lk_m15, "r40-m15")
        except KeyboardInterrupt as exc:
            caught_m15.append(exc)
    finally:
        tk.Tk = orig_tk
        app_main.signal.signal = orig_sig_fn
    assert restore_ki_fired == [1] and len(caught_m15) == 1, (restore_ki_fired, caught_m15)
    for snum in prev_saved:
        assert signal.getsignal(snum) is custom_h, (snum, signal.getsignal(snum))
    del lk_m15, caught_m15
finally:
    for snum, ph in prev_saved.items():
        orig_sig_fn(snum, ph)
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# ==============================================================================
# 3. NEON-R39-5 plain Exception non-amplification & M18/M19 camera retry kills
# ==============================================================================
# 3a. Plain RuntimeError in hc.stop() and/or link.close(): called EXACTLY once in close() AND run_gui()
for fail_target in ("stop", "close", "both"):
    for via_rg in (False, True):
        counts = {"stop": 0, "close": 0}
        lk_p = SimLink(clock=ManualClock())
        orig_lc = lk_p.close
        def _c(_c=counts, _o=orig_lc, _ft=fail_target):
            _c["close"] += 1
            if _ft in ("close", "both"):
                raise RuntimeError("plain close boom")
            _o()
        lk_p.close = _c
        hc_p = HandClient(lk_p)
        orig_hs = hc_p.stop
        def _s(_c=counts, _o=orig_hs, _ft=fail_target):
            _c["stop"] += 1
            if _ft in ("stop", "both"):
                raise RuntimeError("plain stop boom")
            _o()
        hc_p.stop = _s
        caught_p = []
        if via_rg:
            class _QuickTkP(orig_tk):
                def mainloop(self, n=0):
                    self.after(10, self.quit)
                    return super().mainloop(n)
            tk.Tk = _QuickTkP
            try:
                try:
                    app_main.run_gui(hc_p, lk_p, f"r40-plain-{fail_target}")
                except RuntimeError as exc:
                    caught_p.append(exc)
            finally:
                tk.Tk = orig_tk
        else:
            r_p = orig_tk()
            app_p = app_main.App(r_p, hc_p, lk_p)
            try:
                app_p.close()
            except RuntimeError as exc:
                caught_p.append(exc)
            del app_p, r_p
        assert len(caught_p) == 1, (fail_target, via_rg, caught_p)
        if fail_target in ("stop", "both"):
            assert counts["stop"] == 1, (fail_target, via_rg, counts)
        if fail_target in ("close", "both"):
            assert counts["close"] == 1, (fail_target, via_rg, counts)
        del lk_p, hc_p, caught_p
        gc.collect()
        assert live_tk_and_app() == [], (fail_target, via_rg, live_tk_and_app())

# 3b. M18/M19 kill: active camera=0 thread + single KI on _camera_stop.set() and _join_camera_thread()
#     on a SINGLE close() verifies stop BEFORE hc.stop() AND join BEFORE root.destroy()!
for cam_ki_target in ("set", "join"):
    cam_started = threading.Event()
    orig_cam_lm = app_main.teleop.camera_landmarks
    def _cam_lm(camera=0, stop=None, _cs=cam_started):
        _cs.set()
        while stop is not None and not stop.is_set():
            stop.wait(0.01)
            if stop.is_set():
                break
            yield np.zeros((21, 3), dtype=float)
    app_main.teleop.camera_landmarks = _cam_lm
    try:
        r_cam = orig_tk()
        stop_set_at_x = []
        class _ObsStopLink(ClosableSimLink):
            def request(self, line: str, timeout_s: float | None = None) -> str:
                if line == "X":
                    stop_set_at_x.append(app_cam._camera_stop.is_set())
                return super().request(line, timeout_s)
        lk_cam = _ObsStopLink()
        hc_cam = HandClient(lk_cam)
        hc_cam.set_pose(K.home_pose())
        hc_cam.enable()
        app_cam = app_main.App(r_cam, hc_cam, lk_cam, camera=0)
        assert cam_started.wait(2.0)
        cam_th = app_cam._camera_thread
        assert cam_th is not None and cam_th.is_alive()
        ki_hits = [0]
        if cam_ki_target == "set":
            orig_set = app_cam._camera_stop.set
            def _flaky_set(_h=ki_hits, _o=orig_set):
                if _h[0] == 0:
                    _h[0] += 1
                    raise KeyboardInterrupt("KI on _camera_stop.set")
                return _o()
            app_cam._camera_stop.set = _flaky_set
        else:
            orig_join = app_cam._join_camera_thread
            def _flaky_join(_h=ki_hits, _o=orig_join):
                if _h[0] == 0:
                    _h[0] += 1
                    raise KeyboardInterrupt("KI on _join_camera_thread")
                return _o()
            app_cam._join_camera_thread = _flaky_join
        caught_cam = []
        try:
            app_cam._stop_hardware_and_link()
        except KeyboardInterrupt as exc:
            caught_cam.append(exc)
        assert ki_hits == [1] and len(caught_cam) == 1, (cam_ki_target, ki_hits, caught_cam)
        assert stop_set_at_x == [True], (cam_ki_target, stop_set_at_x)
        assert app_cam._camera_stop.is_set(), cam_ki_target
        assert not cam_th.is_alive(), f"M18/M19 regression: camera thread still alive after {cam_ki_target} KI"
        assert lk_cam.sim.enabled is False and lk_cam._closed is True, cam_ki_target
        app_cam.close()
        assert not app_main._is_live_tkapp(r_cam.tk), cam_ki_target
        if cam_ki_target == "set":
            del orig_set, _flaky_set
        else:
            del orig_join, _flaky_join
        del app_cam, r_cam, lk_cam, hc_cam, cam_th, caught_cam
    finally:
        app_main.teleop.camera_landmarks = orig_cam_lm
    gc.collect()
    assert live_tk_and_app() == [], (cam_ki_target, live_tk_and_app())
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr and "Fatal Python error" not in res.stderr, res.stderr


def test_r40_sibling_root_quit_and_wm_delete_no_hang() -> None:
    """NEON-R39-1, OPUS-R39-2 & NEON-R40-3:
    1. _drain_tk_pending_exc is strictly gated by _in_tk_event_loop() so mainloop(0x7FFFFFFF)
       drains parked caller <Destroy> SystemExit outside mainloop() while NEVER running inside
       any active mainloop() or Tk callback.
    2. With a sibling host root A and App on root B, BOTH `A.after(50, lambda: (A.quit(), app.close()))`
       AND two independent same-tick timers (`A.after(50, A.quit)` + `A.after(50, app.close)`) exit
       A.mainloop() cleanly well inside a 5 s watchdog (rc=0, never rc=3 hang).
    3. Closing child App B without calling A.quit() leaves host A.mainloop() running normally.
    4. With a sibling Tk root open, run_gui() WM_DELETE_WINDOW (plain and after self.quit()) and
       r.after(10, app.close) with <Destroy> KeyboardInterrupt (both caller <Destroy> and App
       _on_root_destroy) exit mainloop() immediately without hanging."""
    import subprocess
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    main_src = (ROOT / "app" / "main.py").read_text(encoding="utf-8")
    assert "def _in_tk_event_loop" in main_src
    assert "if _in_tk_event_loop():" in main_src

    for mode in (
        "quit_then_close",
        "same_tick_timers",
        "host_stays_running",
        "run_gui_wm_delete_sibling",
        "run_gui_quit_then_wm_sibling",
        "destroy_ki_caller_sibling",
        "destroy_ki_app_sibling",
    ):
        script = _tk_subprocess_preamble(pin_sigint=True) + f"""
import gc, os, threading, tkinter as tk
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink

# Hard 5 s watchdog so a mainloop hang exits rc=3 deterministically
def _watchdog():
    os._exit(3)
timer = threading.Timer(5.0, _watchdog)
timer.daemon = True
timer.start()

mode = {mode!r}
orig_tk = tk.Tk
try:
    if mode in ("quit_then_close", "same_tick_timers", "host_stays_running"):
        A = orig_tk()
        B = orig_tk()
        lk = SimLink(clock=ManualClock())
        app = app_main.App(B, HandClient(lk), lk)
        events = []
        if mode == "quit_then_close":
            A.after(50, lambda: (A.quit(), app.close(), events.append("done")))
        elif mode == "same_tick_timers":
            A.after(50, lambda: (events.append("quit"), A.quit()))
            A.after(50, lambda: (events.append("close"), app.close()))
        else:
            A.after(20, app.close)
            A.after(80, lambda: (events.append("A_still_alive"), A.quit()))
        A.mainloop()
        if mode == "host_stays_running":
            assert events == ["A_still_alive"], events
        elif mode == "quit_then_close":
            assert events == ["done"], events
        else:
            assert "quit" in events and "close" in events, events
        A.destroy()
        del A, B, app, lk
    elif mode in ("run_gui_wm_delete_sibling", "run_gui_quit_then_wm_sibling"):
        S = orig_tk()
        class _WmTk(orig_tk):
            def mainloop(self, n=0):
                def _go():
                    if mode == "run_gui_quit_then_wm_sibling":
                        self.quit()
                    wm_cmd = self.protocol("WM_DELETE_WINDOW")
                    self.tk.call(wm_cmd)
                self.after(20, _go)
                return super().mainloop(n)
        tk.Tk = _WmTk
        try:
            lk = SimLink(clock=ManualClock())
            assert app_main.run_gui(HandClient(lk), lk, f"r40-{{mode}}") == 0
        finally:
            tk.Tk = orig_tk
        S.destroy()
        del S, lk
    else:
        S = orig_tk()
        r = orig_tk()
        lk = SimLink(clock=ManualClock())
        if mode == "destroy_ki_caller_sibling":
            def _caller_ki(e, _r=r):
                if e.widget is _r:
                    raise KeyboardInterrupt("caller destroy KI")
            r.bind("<Destroy>", _caller_ki, add="+")
            caught = []
            try:
                with app_main.App(r, HandClient(lk), lk) as app:
                    r.after(20, app.close)
                    r.mainloop()
            except KeyboardInterrupt as exc:
                caught.append(exc)
            assert len(caught) == 1, caught
        else:
            orig_ctr = app_main.App._clear_tk_refs
            fired = [0]
            def _ki_ctr(self, *a, _o=orig_ctr, _f=fired, **kw):
                _o(self, *a, **kw)
                if _f[0] == 0:
                    _f[0] += 1
                    raise KeyboardInterrupt("app destroy KI")
            app_main.App._clear_tk_refs = _ki_ctr
            caught = []
            try:
                try:
                    with app_main.App(r, HandClient(lk), lk) as app:
                        r.after(20, app.close)
                        r.mainloop()
                except KeyboardInterrupt as exc:
                    caught.append(exc)
            finally:
                app_main.App._clear_tk_refs = orig_ctr
            assert fired == [1] and len(caught) == 1, (fired, caught)
        S.destroy()
        del S, r, lk
finally:
    timer.cancel()
gc.collect()
"""
        res = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 0, (mode, res.returncode, res.stdout, res.stderr)
        assert "Tcl_AsyncDelete" not in res.stderr, (mode, res.stderr)


def test_r40_line1_pre_try_sweeps_and_post_raw_destroy() -> None:
    """NEON-R39-2, CARBON-R39-1, NEON-R39-3 & CARBON-R39-4:
    1. AST enforces zero executable statements before try: in all 18 lifecycle/teardown functions.
    2. Single-shot KI at first executable lines of App.close() inside `with App(...)`, every executed
       line of App.__exit__(), first lines of run_gui()/_run_gui_body(), App._destroy_owned_widgets(),
       App._clear_tk_refs(), App._on_root_destroy(), and App.__init__() still complete full hardware
       stop, link close, RCE restore, widget/root cleanup, and avoid pinning `root` in App.__init__.
    3. Post-raw-destroy ('destroy .') full line-by-line single-KI sweep over App.close() always
       detaches root.tk, clears _owned_root, stops hardware, closes link, and stays worker-GC safe;
       and double-KI failing detachment preserves _owned_root so a subsequent close() still detaches."""
    import ast
    import subprocess
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    # 1. AST zero pre-try enforcement on all lifecycle/teardown functions + _run_gui_body finally
    tree = ast.parse((ROOT / "app" / "main.py").read_text(encoding="utf-8"))
    targets = {
        "_is_root_destroy_in_progress", "_quit_tk_root",
        "_DeferSignals.__enter__", "_DeferSignals._cleanup",
        "_ensure_defer", "_release_defer",
        "_detach_tk_var", "_delete_tcl_commands", "_destroy_tcl_window", "_detach_tk_widgets",
        "_drain_tk_pending_exc", "_destroy_tk_root", "_cleanup_destroyed_root", "_install_safe_rce",
        "App.__init__", "App._cleanup_failed_init", "App._finish_failed_enter",
        "App.__enter__", "App.__exit__", "App._finish_exit",
        "App._on_root_destroy", "App._cancel_tick",
        "App._unbind_root_destroy", "App._restore_grid_weights", "App._destroy_owned_widgets",
        "App._clear_tk_refs", "App._stop_hardware_and_link", "App.close", "App._finish_close",
        "_stop_hw_and_close_link", "_finish_run_gui", "run_gui", "_run_gui_body",
    }
    found: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in targets:
            found[node.name] = node
        elif isinstance(node, ast.ClassDef) and node.name in ("App", "_DeferSignals"):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and f"{node.name}.{item.name}" in targets:
                    found[f"{node.name}.{item.name}"] = item
    assert set(found) == targets, targets - set(found)
    for name, node in found.items():
        body = node.body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            body = body[1:]
        assert body and isinstance(body[0], ast.Try), f"{name} has pre-try statements: {type(body[0]).__name__}"
    rgb_try = found["_run_gui_body"].body[0]
    assert isinstance(rgb_try, ast.Try) and rgb_try.finalbody and isinstance(rgb_try.finalbody[0], ast.Try), (
        "_run_gui_body finally: must begin with guarded try: (zero unprotected pre-deferral statements)"
    )

    # 2 & 3. Subprocess single-shot sweeps + post-raw-destroy sweep
    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, inspect, sys, threading, tkinter as tk, _tkinter
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink
from cad import kinematics as K

gc.disable()
orig_tk = tk.Tk

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

def assert_no_tkapp_reachable(*roots, label=""):
    seen = set()
    q = [x for x in roots if x is not None]
    while q:
        o = q.pop()
        oid = id(o)
        if oid in seen:
            continue
        seen.add(oid)
        assert not isinstance(o, _tkinter.TkappType), f"{label}: retained live TkappObject"
        if isinstance(o, tk.Variable):
            assert getattr(o, "_tk", None) is None, f"{label}: retained Variable._tk"
        if isinstance(o, tk.Misc):
            assert not app_main._is_live_tkapp(getattr(o, "tk", None)), f"{label}: retained Misc.tk"
        if isinstance(o, type):
            continue
        for ref in gc.get_referents(o):
            if not isinstance(ref, type):
                q.append(ref)

def worker_gc(box=None):
    def _w():
        if box is not None:
            box.clear()
        gc.collect()
    th = threading.Thread(target=_w)
    th.start()
    th.join()

def first_exec_line(fn):
    src, start = inspect.getsourcelines(fn)
    in_try = False
    for idx, raw in enumerate(src):
        st = raw.strip()
        if st == "try:":
            in_try = True
            continue
        if in_try and st and not st.startswith("#"):
            return fn.__code__, start + idx
    raise AssertionError(f"no executable line after try: in {fn}")

def make_once(code, ln, msg):
    fired = [0]
    def _tr(frame, ev, arg):
        if ev == "call":
            return _tr if frame.f_code is code else None
        if ev == "line" and frame.f_code is code and frame.f_lineno == ln and fired[0] == 0:
            fired[0] += 1
            sys.settrace(None)
            raise KeyboardInterrupt(msg)
        return _tr
    return fired, _tr

# 2a. App.close() first executable line inside `with App(...)` (single-shot)
c_code, c_ln = first_exec_line(app_main.App.close)
fired, tr = make_once(c_code, c_ln, "KI at App.close line 1")
r = orig_tk()
def _caller_rce(e, v, tb): pass
r.report_callback_exception = _caller_rce
lk = SimLink(clock=ManualClock())
closed = [False]
orig_c = lk.close
lk.close = lambda: (closed.__setitem__(0, True), orig_c())
hc = HandClient(lk); hc.set_pose(K.home_pose()); hc.enable()
caught = []
try:
    with app_main.App(r, hc, lk):
        sys.settrace(tr)
except KeyboardInterrupt as exc:
    caught.append(exc)
finally:
    sys.settrace(None)
assert fired == [1] and len(caught) == 1
assert lk.sim.enabled is False and closed[0] is True
assert r.report_callback_exception is _caller_rce
assert not app_main._is_live_tkapp(r.tk)
del r.report_callback_exception, r, lk, hc, _caller_rce
gc.collect()
assert_no_tkapp_reachable(caught, label="close-line1-with")
worker_gc(caught)
assert live_tk_and_app() == [], live_tk_and_app()

# 2b. App.__exit__() full executed-line single-KI sweep (single-shot)
ex_code = app_main.App.__exit__.__code__
ex_src, ex_start = inspect.getsourcelines(app_main.App.__exit__)
ex_lines = set()
def _rec_ex(fr, ev, arg):
    if ev == "call": return _rec_ex if fr.f_code is ex_code else None
    if ev == "line": ex_lines.add(fr.f_lineno)
    return _rec_ex
r0 = orig_tk(); lk0 = SimLink(clock=ManualClock())
with app_main.App(r0, HandClient(lk0), lk0):
    sys.settrace(_rec_ex)
sys.settrace(None)
del r0, lk0; gc.collect()

for ln in sorted(ex_lines):
    if ex_src[ln - ex_start].strip() == "try:":
        continue
    r_e = orig_tk()
    def _crce(e, v, tb): pass
    r_e.report_callback_exception = _crce
    lk_e = SimLink(clock=ManualClock())
    closed_e = [False]
    orig_ce = lk_e.close
    lk_e.close = lambda _c=closed_e, _o=orig_ce: (_c.__setitem__(0, True), _o())
    hc_e = HandClient(lk_e); hc_e.set_pose(K.home_pose()); hc_e.enable()
    f_e, tr_e = make_once(ex_code, ln, f"KI in App.__exit__:{ln}")
    c_e = []
    try:
        with app_main.App(r_e, hc_e, lk_e):
            sys.settrace(tr_e)
    except KeyboardInterrupt as exc:
        c_e.append(exc)
    finally:
        sys.settrace(None)
    assert f_e == [1] and len(c_e) == 1, (ln, f_e, c_e)
    assert lk_e.sim.enabled is False and closed_e[0] is True, (ln, ex_src[ln - ex_start].strip())
    assert r_e.report_callback_exception is _crce, (ln, "RCE leaked")
    assert not app_main._is_live_tkapp(r_e.tk), ln
    del r_e.report_callback_exception, r_e, lk_e, hc_e, _crce
    gc.collect()
    assert_no_tkapp_reachable(c_e, label=f"exit-{ln}")
    worker_gc(c_e)
    assert live_tk_and_app() == [], (ln, live_tk_and_app())

# 2c. run_gui() & _run_gui_body() line-1 KI still stops hardware and closes link
for fn in (app_main.run_gui, app_main._run_gui_body):
    fc, fl = first_exec_line(fn)
    f_r, tr_r = make_once(fc, fl, f"KI line1 in {fn.__name__}")
    lk_r = SimLink(clock=ManualClock())
    closed_r = [False]
    orig_cr = lk_r.close
    lk_r.close = lambda _c=closed_r, _o=orig_cr: (_c.__setitem__(0, True), _o())
    hc_r = HandClient(lk_r); hc_r.set_pose(K.home_pose()); hc_r.enable()
    c_r = []
    sys.settrace(tr_r)
    try:
        app_main.run_gui(hc_r, lk_r, f"r40-{fn.__name__}-l1")
    except KeyboardInterrupt as exc:
        c_r.append(exc)
    finally:
        sys.settrace(None)
    assert f_r == [1] and len(c_r) == 1, (fn.__name__, f_r, c_r)
    assert lk_r.sim.enabled is False and closed_r[0] is True, (fn.__name__, lk_r.sim.enabled, closed_r)
    del lk_r, hc_r, c_r
    gc.collect()
    assert live_tk_and_app() == [], live_tk_and_app()

# 2d. App._destroy_owned_widgets() line-1 KI leaves 0 leaked child frames in caller root
class _FailStore:
    def names(self): raise RuntimeError("fail refresh")
dow_c, dow_l = first_exec_line(app_main.App._destroy_owned_widgets)
f_d, tr_d = make_once(dow_c, dow_l, "KI line1 in _destroy_owned_widgets")
r_d = orig_tk(); lk_d = SimLink(clock=ManualClock()); c_d = []
sys.settrace(tr_d)
try:
    app_main.App(r_d, HandClient(lk_d), lk_d, store=_FailStore())
except KeyboardInterrupt as exc:
    c_d.append(exc)
finally:
    sys.settrace(None)
assert f_d == [1] and len(c_d) == 1
assert r_d.tk.splitlist(r_d.tk.call("winfo", "children", ".")) == ()
r_d.destroy(); del r_d, lk_d; gc.collect()
assert_no_tkapp_reachable(c_d, label="dow-line1")
worker_gc(c_d)
assert live_tk_and_app() == [], live_tk_and_app()

# 2e. App._clear_tk_refs() line-1 KI detaches vars, PY_VAR* globals, and owned widgets on single call
ctr_c, ctr_l = first_exec_line(app_main.App._clear_tk_refs)
# 2e-i: Direct call on live App detaches Variable._tk and owned widget .tk
f_ct, tr_ct = make_once(ctr_c, ctr_l, "KI line1 in _clear_tk_refs")
r_ct = orig_tk()
lk_ct = SimLink(clock=ManualClock())
app_ct = app_main.App(r_ct, HandClient(lk_ct), lk_ct)
view_ref, canvas_ref = app_ct.view, app_ct.canvas
c_ct = []
sys.settrace(tr_ct)
try:
    app_ct._clear_tk_refs()
except KeyboardInterrupt as exc:
    c_ct.append(exc)
finally:
    sys.settrace(None)
assert f_ct == [1] and len(c_ct) == 1
assert app_ct.root is None and len(app_ct._owned_vars) == 0 and len(app_ct._owned_widgets) == 0
assert view_ref._tk is None, "Variable._tk was not detached on _clear_tk_refs line-1 KI"
assert not app_main._is_live_tkapp(canvas_ref.tk), "owned widget tk not detached on _clear_tk_refs line-1 KI"
r_ct.destroy(); del view_ref, canvas_ref, app_ct, r_ct, lk_ct; gc.collect()
assert_no_tkapp_reachable(c_ct, label="ctr-line1")
worker_gc(c_ct)
assert live_tk_and_app() == [], live_tk_and_app()

# 2e-ii: Failed App.__init__ with line-1 KI in _clear_tk_refs unsets all PY_VAR* globals cleanly
f_ct2, tr_ct2 = make_once(ctr_c, ctr_l, "KI line1 in _clear_tk_refs init")
r_ct2 = orig_tk()
base_pv_ct2 = {str(x) for x in r_ct2.tk.splitlist(r_ct2.tk.call("info", "globals", "PY_VAR*"))}
lk_ct2 = SimLink(clock=ManualClock())
c_ct2 = []
sys.settrace(tr_ct2)
try:
    app_main.App(r_ct2, HandClient(lk_ct2), lk_ct2, store=_FailStore())
except KeyboardInterrupt as exc:
    c_ct2.append(exc)
finally:
    sys.settrace(None)
assert f_ct2 == [1] and len(c_ct2) == 1
leaked_pv_ct2 = {str(x) for x in r_ct2.tk.splitlist(r_ct2.tk.call("info", "globals", "PY_VAR*"))} - base_pv_ct2
assert leaked_pv_ct2 == set(), f"PY_VAR* globals leaked: {leaked_pv_ct2}"
r_ct2.destroy(); del r_ct2, lk_ct2; gc.collect()
assert_no_tkapp_reachable(c_ct2, label="ctr-line1-init")
worker_gc(c_ct2)
assert live_tk_and_app() == [], live_tk_and_app()

# 2f. App._on_root_destroy() line-1 KI during raw 'destroy .' still cleans up App & root
ord_c, ord_l = first_exec_line(app_main.App._on_root_destroy)
f_od, tr_od = make_once(ord_c, ord_l, "KI line1 in _on_root_destroy")
r_od = orig_tk(); lk_od = SimLink(clock=ManualClock())
app_od = app_main.App(r_od, HandClient(lk_od), lk_od)
sys.settrace(tr_od)
try:
    r_od.tk.call("destroy", ".")
finally:
    sys.settrace(None)
for _a in ("last_exc", "last_value", "last_traceback", "last_type"):
    if hasattr(sys, _a): delattr(sys, _a)
assert f_od == [1] and app_od._root_destroyed is True and app_od.root is None
del app_od, r_od, lk_od; gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 2g. App.__init__() line-1 and _camera_stop-line KI never pins `root` in escaping traceback frame
init_src, init_start = inspect.getsourcelines(app_main.App.__init__)
cam_ln = next(init_start + i for i, l in enumerate(init_src) if "self._camera_stop = threading.Event()" in l)
init_c, init_l1 = first_exec_line(app_main.App.__init__)
for target_ln in (init_l1, cam_ln):
    f_in, tr_in = make_once(init_c, target_ln, f"KI in App.__init__:{target_ln}")
    r_in = orig_tk(); lk_in = SimLink(clock=ManualClock()); c_in = []
    sys.settrace(tr_in)
    try:
        app_main.App(r_in, HandClient(lk_in), lk_in)
    except KeyboardInterrupt as exc:
        c_in.append(exc)
    finally:
        sys.settrace(None)
    assert f_in == [1] and len(c_in) == 1
    tb = c_in[0].__traceback__
    while tb is not None:
        if tb.tb_frame.f_code is init_c:
            assert tb.tb_frame.f_locals.get("root") is None, f"root pinned at line {target_ln}"
        tb = tb.tb_next
    r_in.destroy(); del r_in, lk_in; gc.collect()
    assert_no_tkapp_reachable(c_in, label=f"init-{target_ln}")
    worker_gc(c_in)
    assert live_tk_and_app() == [], (target_ln, live_tk_and_app())

# ==============================================================================
# 3. NEON-R39-3 & CARBON-R39-4: Post-raw-'destroy .' full App.close() sweep
# ==============================================================================
close_code = app_main.App.close.__code__
close_src, close_start = inspect.getsourcelines(app_main.App.close)
raw_exec = set()
def _rec_raw(fr, ev, arg):
    if ev == "call": return _rec_raw if fr.f_code is close_code else None
    if ev == "line": raw_exec.add(fr.f_lineno)
    return _rec_raw
r0 = orig_tk(); lk0 = SimLink(clock=ManualClock())
a0 = app_main.App(r0, HandClient(lk0), lk0)
r0.tk.call("destroy", ".")
sys.settrace(_rec_raw)
a0.close()
sys.settrace(None)
del a0, r0, lk0; gc.collect()

for ln in sorted(raw_exec):
    if close_src[ln - close_start].strip() == "try:":
        continue
    r_rd = orig_tk(); lk_rd = SimLink(clock=ManualClock())
    closed_rd = [False]
    orig_crd = lk_rd.close
    lk_rd.close = lambda _c=closed_rd, _o=orig_crd: (_c.__setitem__(0, True), _o())
    hc_rd = HandClient(lk_rd); hc_rd.set_pose(K.home_pose()); hc_rd.enable()
    a_rd = app_main.App(r_rd, hc_rd, lk_rd)
    r_rd.tk.call("destroy", ".")
    assert a_rd._root_destroyed is True and app_main._is_live_tkapp(r_rd.tk)
    f_rd, tr_rd = make_once(close_code, ln, f"post-raw KI at close:{ln}")
    c_rd = []
    sys.settrace(tr_rd)
    try:
        a_rd.close()
    except KeyboardInterrupt as exc:
        c_rd.append(exc)
    finally:
        sys.settrace(None)
    assert f_rd == [1] and len(c_rd) == 1, (ln, f_rd, c_rd)
    assert lk_rd.sim.enabled is False and closed_rd[0] is True, ln
    assert not app_main._is_live_tkapp(r_rd.tk), f"live TkappObject leaked after post-raw close KI at line {ln}"
    assert a_rd._owned_root is None, ln
    del a_rd, r_rd, lk_rd, hc_rd
    gc.collect()
    assert_no_tkapp_reachable(c_rd, label=f"post-raw-{ln}")
    worker_gc(c_rd)
    assert live_tk_and_app() == [], (ln, live_tk_and_app())

# 3b. If detachment fails twice after raw destroy ., _owned_root stays intact so next close() recovers!
r_rec = orig_tk(); lk_rec = SimLink(clock=ManualClock())
a_rec = app_main.App(r_rec, HandClient(lk_rec), lk_rec)
r_rec.tk.call("destroy", ".")
orig_dtw = app_main._detach_tk_widgets
dtw_fails = [0]
def _fail_twice_dtw(widgets):
    if dtw_fails[0] < 2:
        dtw_fails[0] += 1
        raise KeyboardInterrupt("persistent detach KI")
    return orig_dtw(widgets)
app_main._detach_tk_widgets = _fail_twice_dtw
try:
    try:
        a_rec.close()
    except KeyboardInterrupt:
        pass
    assert app_main._is_live_tkapp(r_rec.tk)
    assert a_rec._owned_root is not None, "_owned_root wiped while root.tk is still live"
finally:
    app_main._detach_tk_widgets = orig_dtw
a_rec.close()
assert not app_main._is_live_tkapp(r_rec.tk) and a_rec._owned_root is None
del a_rec, r_rec, lk_rec; gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr, res.stderr


def test_r40_hold_until_enter_line_sweep_beat_stop_and_limbo_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """NEON-R39-4, CARBON-R39-2 & CARBON-R39-5:
    1. Full line-by-line single-KI sweep over EVERY executed post-enable line of hold_until_enter()
       (including finally/_stop_thread, `if failed:`, `st = hc.query()`, `if not st.enabled:`)
       always turns outputs off immediately (sim.enabled is False) with 0 leaked threads; plus KI
       during hc.stop() in hold_until_enter()'s except handler still delivers OK X on retry.
    2. When beat() catches an error (e.g. corrupted reply HandError while outputs stay enabled) and
       beat()'s single hc.stop() hits a transient LinkError, hold_until_enter() sends a final main-thread
       hc.stop() before raising failed[0] (sim.enabled is False).
    3. teleop._camera_landmarks_iter() returns immediately without importing cv2 when stop is pre-set,
       and Thread.start() interrupts during CPython's threading._limbo window still wait for _started
       and join the spawned OS thread in BOTH hold_until_enter() and App(..., camera=0)."""
    import builtins
    import inspect
    import subprocess
    import sys
    import threading
    import time

    from app import client as app_client
    from app import teleop
    from app.client import HandClient, HandError, LinkError, ManualClock, SimLink, hold_until_enter
    from cad import kinematics as K

    # 1a. Line-by-line single-KI sweep over hold_until_enter() post-enable lines
    hue_code = hold_until_enter.__code__
    hue_src, hue_start = inspect.getsourcelines(hold_until_enter)
    enable_ln = next(hue_start + i for i, ln_txt in enumerate(hue_src) if "hc.enable()" in ln_txt)
    exec_lines: set[int] = set()

    def _rec(frame, event, arg):
        if event == "call":
            return _rec if frame.f_code is hue_code else None
        if event == "line":
            exec_lines.add(frame.f_lineno)
        return _rec

    lk0 = SimLink(clock=ManualClock())
    hc0 = HandClient(lk0)
    hc0.set_pose(K.home_pose())
    with monkeypatch.context() as mp:
        mp.setattr(builtins, "input", lambda _p="": "")
        sys.settrace(_rec)
        try:
            hold_until_enter(hc0, "hold> ")
        finally:
            sys.settrace(None)

    post_enable_lines = sorted(ln for ln in exec_lines if ln > enable_ln)
    assert any("if failed:" in hue_src[ln - hue_start] for ln in post_enable_lines)
    assert any("if not st.enabled:" in hue_src[ln - hue_start] for ln in post_enable_lines)

    for ln in post_enable_lines:
        if hue_src[ln - hue_start].strip() in ("try:", "finally:"):
            continue
        fired = [0]

        def _tr(frame, event, arg, _ln=ln, _f=fired):
            if event == "call":
                return _tr if frame.f_code is hue_code else None
            if event == "line" and frame.f_code is hue_code and frame.f_lineno == _ln and _f[0] == 0:
                _f[0] += 1
                sys.settrace(None)
                raise KeyboardInterrupt(f"KI at hold_until_enter:{_ln}")
            return _tr

        lk = SimLink(clock=ManualClock())
        hc = HandClient(lk)
        hc.set_pose(K.home_pose())
        threads_before = set(threading.enumerate())
        with monkeypatch.context() as mp:
            mp.setattr(builtins, "input", lambda _p="": "")
            sys.settrace(_tr)
            try:
                with pytest.raises(KeyboardInterrupt):
                    hold_until_enter(hc, "hold> ")
            finally:
                sys.settrace(None)
        assert fired == [1], (ln, hue_src[ln - hue_start].strip())
        assert lk.sim.enabled is False and lk.sim.oe is False and lk.sim.reason == "host", (
            ln, hue_src[ln - hue_start].strip(), lk.sim.enabled, lk.sim.reason,
        )
        assert set(threading.enumerate()) <= threads_before, (ln, set(threading.enumerate()) - threads_before)

    # 1b. KI during hc.stop() inside hold_until_enter() except handler retries once and stops outputs
    stop_ki = [0]

    class _KiOnceStopLink(SimLink):
        def request(self, line: str, timeout_s: float | None = None) -> str:
            if line == "X" and stop_ki[0] == 0:
                stop_ki[0] += 1
                raise KeyboardInterrupt("second KI on X in hold_until_enter")
            return super().request(line, timeout_s)

    lk_sk = _KiOnceStopLink(clock=ManualClock())
    hc_sk = HandClient(lk_sk)
    hc_sk.set_pose(K.home_pose())
    with monkeypatch.context() as mp:
        mp.setattr(builtins, "input", lambda _p="": (_ for _ in ()).throw(KeyboardInterrupt("ctrl-c")))
        with pytest.raises(KeyboardInterrupt):
            hold_until_enter(hc_sk, "hold> ")
    assert stop_ki == [1]
    assert lk_sk.sim.enabled is False and lk_sk.sim.oe is False and lk_sk.sim.reason == "host"

    # 2. CARBON-R39-2: beat() catches HandError while outputs stay live, and beat()'s single hc.stop()
    #    hits a transient LinkError -> main thread sends final hc.stop() before raising failed[0]
    beat_failed_ev = threading.Event()
    x_calls = [0]

    class _BeatHandErrThenTransientStopLink(SimLink):
        def request(self, line: str, timeout_s: float | None = None) -> str:
            if line == "H":
                beat_failed_ev.set()
                return "ERR corrupted reply"
            if line == "X":
                x_calls[0] += 1
                if x_calls[0] == 1:
                    raise LinkError("transient stop drop in beat()")
            return super().request(line, timeout_s)

    lk_b = _BeatHandErrThenTransientStopLink(clock=ManualClock())
    hc_b = HandClient(lk_b)
    hc_b.set_pose(K.home_pose())
    with monkeypatch.context() as mp:
        def _wait_beat(_p=""):
            assert beat_failed_ev.wait(2.0)
            time.sleep(0.05)
            return ""
        mp.setattr(builtins, "input", _wait_beat)
        with pytest.raises(HandError):
            hold_until_enter(hc_b, "hold> ")
    assert x_calls[0] == 2, x_calls
    assert lk_b.sim.enabled is False and lk_b.sim.oe is False and lk_b.sim.reason == "host"

    # 3a. CARBON-R39-5: _camera_landmarks_iter returns immediately when stop is pre-set (no cv2 import)
    pre_stop = threading.Event()
    pre_stop.set()
    orig_import = builtins.__import__
    cv2_imported = [False]

    def _guard_cv2(name, *a, **kw):
        if name == "cv2":
            cv2_imported[0] = True
            raise AssertionError("cv2 must not be imported when stop is pre-set")
        return orig_import(name, *a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(builtins, "__import__", _guard_cv2)
        assert list(teleop._camera_landmarks_iter(0, pre_stop)) == []
    assert cv2_imported == [False]

    # 3b. CARBON-R39-5: Thread.start() KI during threading._limbo window in hold_until_enter()
    orig_thread = app_client.threading.Thread
    limbo_spawned: list[threading.Thread] = []

    class _LimboKiThread(orig_thread):
        def start(self) -> None:
            limbo = getattr(threading, "_limbo", None)
            if isinstance(limbo, dict):
                limbo[self] = self
            limbo_spawned.append(self)

            def _delayed_launch():
                time.sleep(0.03)
                if isinstance(limbo, dict):
                    limbo.pop(self, None)
                orig_thread.start(self)

            launcher = orig_thread(target=_delayed_launch, daemon=True)
            launcher.start()
            raise KeyboardInterrupt("KI during _started.wait() while thread in _limbo")

    lk_lm = SimLink(clock=ManualClock())
    hc_lm = HandClient(lk_lm)
    hc_lm.set_pose(K.home_pose())
    with monkeypatch.context() as mp:
        mp.setattr(app_client.threading, "Thread", _LimboKiThread)
        with pytest.raises(KeyboardInterrupt):
            hold_until_enter(hc_lm, "hold> ")
    assert limbo_spawned and not limbo_spawned[0].is_alive(), "limbo heartbeat thread leaked"
    assert limbo_spawned[0] not in getattr(threading, "_limbo", {})
    assert lk_lm.sim.enabled is False and lk_lm.sim.oe is False

    # 3c. CARBON-R39-5: Thread.start() KI during threading._limbo window in App(..., camera=0)
    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script_limbo = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, threading, time, tkinter as tk
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink

orig_thread = app_main.threading.Thread
orig_cam = app_main.teleop.camera_landmarks
cam_called = [False]
spawned = []

def _fail_if_cam_opened(camera=0, stop=None):
    cam_called[0] = True
    if False:
        yield None

class _LimboCamThread(orig_thread):
    def start(self) -> None:
        limbo = getattr(threading, "_limbo", None)
        if isinstance(limbo, dict):
            limbo[self] = self
        spawned.append(self)
        def _delayed():
            time.sleep(0.03)
            if isinstance(limbo, dict):
                limbo.pop(self, None)
            orig_thread.start(self)
        orig_thread(target=_delayed, daemon=True).start()
        raise KeyboardInterrupt("KI during camera thread _limbo window")

app_main.teleop.camera_landmarks = _fail_if_cam_opened
app_main.threading.Thread = _LimboCamThread
r = tk.Tk()
lk = SimLink(clock=ManualClock())
caught = []
try:
    try:
        app_main.App(r, HandClient(lk), lk, camera=0)
    except KeyboardInterrupt as exc:
        caught.append(exc)
finally:
    app_main.threading.Thread = orig_thread
    app_main.teleop.camera_landmarks = orig_cam
assert len(caught) == 1
assert spawned and not spawned[0].is_alive(), "limbo camera thread not joined"
assert spawned[0] not in getattr(threading, "_limbo", {})
assert cam_called == [False], "camera_landmarks opened after App.__init__ interrupted in _limbo"
r.destroy()
del r, lk, spawned
gc.collect()
"""
    res_lm = subprocess.run(
        [sys.executable, "-B", "-c", script_limbo],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_lm.returncode == 0, (res_lm.returncode, res_lm.stdout, res_lm.stderr)
    assert "Tcl_AsyncDelete" not in res_lm.stderr, res_lm.stderr


def test_r41_defer_signals_atomic_stack_restore_window_and_sigalrm() -> None:
    """NEON-R40-2, CARBON-R40-3, OPUS-R40-1 & OPUS-R40-2(a):
    1. Full executed-line single-KI sweeps over _DeferSignals.__enter__ and _DeferSignals._cleanup
       never leak _DEFER_STACK or leave _record hijacking OS signals and always apply restore_handlers.
    2. Nested _DeferSignals(restore_handlers=...) propagates restore_handlers to the outermost deferrer,
       partial restore dicts still restore remaining saved signals, and SIG_IGN in restore_handlers is a no-op.
    3. OPUS-R40-1: real SIGINT/SIGTERM arriving mid-restore loop in _DeferSignals._cleanup is snapshotted
       AFTER the restore loop and delivered cleanly across _DeferSignals, App.close(), and run_gui().
    4. CARBON-R40-3 Probe D: real SIGINT during _run_gui_body() finally dispatches the caller's restored
       custom SIGINT handler (target_map = restore) rather than default_int_handler.
    5. OPUS-R40-2(a): full executed-line single-KI sweeps over App._finish_close() and App._finish_exit()
       plus real SIGALRM HostTimeout during error-path gc.collect() always leave _DEFER_STACK == []
       and all OS signal handlers intact."""
    import subprocess
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, inspect, os, signal, sys, tkinter as tk
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink
from cad import kinematics as K

gc.disable()
orig_tk = tk.Tk
for _sname in ("SIGTERM", "SIGHUP"):
    if hasattr(signal, _sname):
        signal.signal(getattr(signal, _sname), signal.SIG_DFL)

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

def record_lines(fn, trigger):
    code = fn.__code__
    src, start = inspect.getsourcelines(fn)
    lines = set()
    def _rec(fr, ev, arg):
        if ev == "call":
            return _rec if fr.f_code is code else None
        if ev == "line":
            lines.add(fr.f_lineno)
        return _rec
    sys.settrace(_rec)
    try:
        trigger()
    finally:
        sys.settrace(None)
    return code, src, start, sorted(
        ln for ln in lines if src[ln - start].strip() not in ("try:", "finally:", "else:")
    )

def make_once(code, ln, msg="KI"):
    fired = [0]
    def _tr(fr, ev, arg):
        if ev == "call":
            return _tr if fr.f_code is code else None
        if ev == "line" and fr.f_code is code and fr.f_lineno == ln and fired[0] == 0:
            fired[0] += 1
            sys.settrace(None)
            raise KeyboardInterrupt(msg)
        return _tr
    return fired, _tr

# 1. Full executed-line single-KI sweeps over _DeferSignals.__enter__ and _cleanup
orig_sigs = {s: signal.getsignal(s) for s in app_main._TERM_SIGNALS}
custom_r = {s: (lambda a, b: None) for s in app_main._TERM_SIGNALS}
for fn in (app_main._DeferSignals.__enter__, app_main._DeferSignals._cleanup):
    def _run_d():
        with app_main._DeferSignals(restore_handlers=custom_r):
            pass
        for s, h in orig_sigs.items():
            signal.signal(s, h)
    code, src, start, lines = record_lines(fn, _run_d)
    assert len(lines) >= 8, (fn.__name__, lines)
    for ln in lines:
        for s, h in orig_sigs.items():
            signal.signal(s, h)
        fired, tr = make_once(code, ln, f"KI at {fn.__name__}:{ln}")
        sys.settrace(tr)
        try:
            with app_main._DeferSignals(restore_handlers=custom_r):
                pass
        except KeyboardInterrupt:
            pass
        finally:
            sys.settrace(None)
        assert fired == [1], (fn.__name__, ln, src[ln - start].strip())
        assert app_main._DEFER_STACK == [], (fn.__name__, ln, app_main._DEFER_STACK)
        for s, ch in custom_r.items():
            assert signal.getsignal(s) is ch, (fn.__name__, ln, src[ln - start].strip(), s, signal.getsignal(s))
        for s, h in orig_sigs.items():
            signal.signal(s, h)

# 2. Nested _DeferSignals(restore_handlers=...) propagation + partial dict + SIG_IGN no-op delivery
custom_nested = lambda s, f: None
with app_main._DeferSignals():
    with app_main._DeferSignals(restore_handlers={signal.SIGTERM: custom_nested}):
        pass
assert app_main._DEFER_STACK == []
assert signal.getsignal(signal.SIGTERM) is custom_nested
assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
signal.signal(signal.SIGTERM, signal.SIG_DFL)

# SIG_IGN in restore_handlers: signal arriving during deferral is a no-op once SIG_IGN is restored
with app_main._DeferSignals(restore_handlers={signal.SIGTERM: signal.SIG_IGN}):
    os.kill(os.getpid(), signal.SIGTERM)
assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
assert app_main._DEFER_STACK == []
signal.signal(signal.SIGTERM, signal.SIG_DFL)

# 3. OPUS-R40-1: real SIGINT/SIGTERM arriving mid-restore loop in _DeferSignals, App.close(), and run_gui()
orig_sig = app_main.signal.signal
first_restore_sig = app_main._TERM_SIGNALS[-1]  # popped first by _cleanup's while pending_items loop

for case_name, target_sig, expect_exc in (
    ("defer_int", signal.SIGINT, KeyboardInterrupt),
    ("defer_term", signal.SIGTERM, SystemExit),
    ("close_int", signal.SIGINT, KeyboardInterrupt),
    ("gui_term", signal.SIGTERM, SystemExit),
):
    inj = [0]
    in_gui_finally = [False]
    def _wrap_sig(s, h, _ts=target_sig, _inj=inj, _cn=case_name, _igf=in_gui_finally):
        if (
            _inj[0] == 0
            and s == first_restore_sig
            and h is not None
            and getattr(h, "__name__", "") != "_record"
            and (_cn != "gui_term" or _igf[0])
        ):
            _inj[0] += 1
            os.kill(os.getpid(), _ts)
        return orig_sig(s, h)

    caught = []
    if case_name.startswith("defer_"):
        app_main.signal.signal = _wrap_sig
        try:
            try:
                with app_main._DeferSignals():
                    pass
            except BaseException as exc:
                caught.append(exc)
        finally:
            app_main.signal.signal = orig_sig
    elif case_name == "close_int":
        r_c = orig_tk()
        lk_c = SimLink(clock=ManualClock())
        a_c = app_main.App(r_c, HandClient(lk_c), lk_c)
        app_main.signal.signal = _wrap_sig
        try:
            try:
                a_c.close()
            except BaseException as exc:
                caught.append(exc)
        finally:
            app_main.signal.signal = orig_sig
        del a_c, r_c, lk_c
    else:
        class _QuitGuiTk(orig_tk):
            def mainloop(self, n=0):
                def _q():
                    in_gui_finally[0] = True
                    self.quit()
                self.after(10, _q)
                return super().mainloop(n)
        tk.Tk = _QuitGuiTk
        app_main.signal.signal = _wrap_sig
        lk_g = SimLink(clock=ManualClock())
        try:
            try:
                app_main.run_gui(HandClient(lk_g), lk_g, "r41-opus-1")
            except BaseException as exc:
                caught.append(exc)
        finally:
            tk.Tk = orig_tk
            app_main.signal.signal = orig_sig
        del lk_g
    assert inj == [1], (case_name, inj)
    assert len(caught) == 1 and isinstance(caught[0], expect_exc), (case_name, caught)
    if expect_exc is SystemExit:
        assert caught[0].code == 128 + int(target_sig), (case_name, caught[0].code)
    assert app_main._DEFER_STACK == [], (case_name, app_main._DEFER_STACK)
    del caught
    gc.collect()
    assert live_tk_and_app() == [], (case_name, live_tk_and_app())

# 4. CARBON-R40-3 Probe D: real SIGINT during _run_gui_body() finally invokes caller's custom SIGINT handler
d_calls = []
def _host_int(s, f):
    d_calls.append(s)
prev_i = signal.signal(signal.SIGINT, _host_int)
try:
    class _QuitProbeDTk(orig_tk):
        def mainloop(self, n=0):
            self.after(10, self.quit)
            return super().mainloop(n)
    orig_close = app_main.App.close
    close_calls = [0]
    def _close_send_int(self):
        close_calls[0] += 1
        if close_calls[0] == 2:  # 2nd call runs inside _finish_run_gui (_run_gui_body finally)
            os.kill(os.getpid(), signal.SIGINT)
        return orig_close(self)
    tk.Tk = _QuitProbeDTk
    app_main.App.close = _close_send_int
    try:
        lk_d = SimLink(clock=ManualClock())
        rc_d = app_main.run_gui(HandClient(lk_d), lk_d, "r41-probe-d")
        assert rc_d == 0 and close_calls[0] == 2, (rc_d, close_calls)
        assert d_calls == [int(signal.SIGINT)], d_calls
        assert signal.getsignal(signal.SIGINT) is _host_int
    finally:
        tk.Tk = orig_tk
        app_main.App.close = orig_close
    del lk_d
    gc.collect()
    assert live_tk_and_app() == []
finally:
    signal.signal(signal.SIGINT, prev_i)

# 5a. OPUS-R40-2(a): full executed-line single-KI sweeps over App._finish_close and App._finish_exit
for target_fn, use_with in ((app_main.App._finish_close, False), (app_main.App._finish_exit, True)):
    def _rec_fin():
        r0 = orig_tk()
        lk0 = SimLink(clock=ManualClock())
        if use_with:
            with app_main.App(r0, HandClient(lk0), lk0):
                pass
        else:
            app_main.App(r0, HandClient(lk0), lk0).close()
    code, src, start, lines = record_lines(target_fn, _rec_fin)
    gc.collect()
    for ln in lines:
        r_f = orig_tk()
        lk_f = SimLink(clock=ManualClock())
        hc_f = HandClient(lk_f)
        hc_f.set_pose(K.home_pose())
        hc_f.enable()
        fired, tr = make_once(code, ln, f"KI at {target_fn.__name__}:{ln}")
        app_f = None
        try:
            if use_with:
                with app_main.App(r_f, hc_f, lk_f):
                    sys.settrace(tr)
            else:
                app_f = app_main.App(r_f, hc_f, lk_f)
                sys.settrace(tr)
                app_f.close()
        except KeyboardInterrupt:
            pass
        finally:
            sys.settrace(None)
        assert fired == [1], (target_fn.__name__, ln, src[ln - start].strip())
        assert lk_f.sim.enabled is False and not app_main._is_live_tkapp(r_f.tk), (target_fn.__name__, ln)
        assert app_main._DEFER_STACK == [], (target_fn.__name__, ln, app_main._DEFER_STACK)
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler, (target_fn.__name__, ln)
        del app_f, r_f, lk_f, hc_f
        gc.collect()
        assert live_tk_and_app() == [], (target_fn.__name__, ln, live_tk_and_app())

# 5b. OPUS-R40-2(a): real SIGALRM HostTimeout during gc.collect() tail in _finish_close and _finish_exit
if hasattr(signal, "SIGALRM"):
    class _HostTimeout(BaseException):
        pass
    orig_gc_collect = app_main.gc.collect
    prev_alrm = signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(_HostTimeout("SIGALRM")))
    try:
        for use_cm in (False, True):
            r_a = orig_tk()
            lk_a = SimLink(clock=ManualClock())
            hc_a = HandClient(lk_a)
            hc_a.set_pose(K.home_pose())
            hc_a.enable()
            fired_a = [0]
            def _gc_fire_alrm(*a, _o=orig_gc_collect, _f=fired_a):
                if _f[0] == 0:
                    _f[0] += 1
                    os.kill(os.getpid(), signal.SIGALRM)
                return _o(*a)
            app_main.gc.collect = _gc_fire_alrm
            caught_a = []
            app_a = None
            try:
                try:
                    if use_cm:
                        with app_main.App(r_a, hc_a, lk_a):
                            raise ValueError("trigger error-path gc.collect")
                    else:
                        app_a = app_main.App(r_a, hc_a, lk_a)
                        hc_a.stop = lambda: (_ for _ in ()).throw(RuntimeError("trigger close gc.collect"))
                        app_a.close()
                except _HostTimeout as exc:
                    caught_a.append(exc)
            finally:
                app_main.gc.collect = orig_gc_collect
            assert fired_a == [1] and len(caught_a) == 1, (use_cm, fired_a, caught_a)
            assert app_main._DEFER_STACK == [], (use_cm, app_main._DEFER_STACK)
            assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
            del app_a, r_a, lk_a, hc_a, caught_a
            gc.collect()
            assert live_tk_and_app() == [], (use_cm, live_tk_and_app())
    finally:
        signal.signal(signal.SIGALRM, prev_alrm)
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr and "Fatal Python error" not in res.stderr, res.stderr


def test_r41_run_gui_enter_rce_and_destroy_reentrancy() -> None:
    """NEON-R40-1, CARBON-R40-1, OPUS-R40-2(b), CARBON-R40-2, NEON-R40-4 & CARBON-R40-4:
    1. Full executed-line single-KI sweeps over run_gui() (including _run_gui_body handoff),
       _run_gui_body()'s finally block, and _finish_run_gui() (both pre-App failure and post-App paths)
       always stop hardware, close link, destroy Tk root, restore OS signals, and leave _DEFER_STACK == [].
    2. CARBON-R40-1 Probe F: ClosableSimLink(ki_on_x=2) on failed root.title() and failed App.__init__()
       completes 3-attempt hc.stop() BEFORE closing link (requests_after_close == [], sim.enabled is False).
    3. CARBON-R40-2: Full executed-line single-KI sweep over App.__enter__() with camera=0,
       tk.NoDefaultRoot(), assert_no_tkapp_reachable, and worker_gc stops hardware, closes link, joins
       camera thread, restores caller RCE, destroys root, and retains 0 Tk/App objects.
    4. NEON-R40-4: _install_safe_rce() return-line KI restores caller RCE, and bound-method prev_rce on
       a Tk subclass escaping App.close() retains 0 Tk/App objects while exception is still held.
    5. CARBON-R40-4: Caller <Destroy> calling app.close() followed by a second <Destroy> handler (in both
       after_app and before_app bind orders) executes events == ['close', 'second'] with 0 leaked Tk/App."""
    import subprocess
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, inspect, os, signal, sys, threading, tkinter as tk, _tkinter
import numpy as np
from app import main as app_main
from app.client import HandClient, LinkError, ManualClock, SimLink
from cad import kinematics as K

gc.disable()
orig_tk = tk.Tk
for _sname in ("SIGTERM", "SIGHUP"):
    if hasattr(signal, _sname):
        signal.signal(getattr(signal, _sname), signal.SIG_DFL)

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

def assert_no_tkapp_reachable(*roots, label=""):
    seen = set()
    q = [x for x in roots if x is not None]
    while q:
        o = q.pop()
        oid = id(o)
        if oid in seen:
            continue
        seen.add(oid)
        assert not isinstance(o, _tkinter.TkappType), f"{label}: retained live TkappObject"
        if isinstance(o, tk.Variable):
            assert getattr(o, "_tk", None) is None, f"{label}: retained Variable._tk"
        if isinstance(o, tk.Misc):
            assert not app_main._is_live_tkapp(getattr(o, "tk", None)), f"{label}: retained Misc.tk"
        if isinstance(o, type):
            continue
        for ref in gc.get_referents(o):
            if not isinstance(ref, type):
                q.append(ref)

def worker_gc(box=None):
    def _w():
        if box is not None:
            box.clear()
        gc.collect()
    th = threading.Thread(target=_w)
    th.start()
    th.join()

def record_lines(fn, trigger):
    code = fn.__code__
    src, start = inspect.getsourcelines(fn)
    lines = set()
    def _rec(fr, ev, arg):
        if ev == "call":
            return _rec if fr.f_code is code else None
        if ev == "line":
            lines.add(fr.f_lineno)
        return _rec
    sys.settrace(_rec)
    try:
        trigger()
    finally:
        sys.settrace(None)
    return code, src, start, sorted(
        ln for ln in lines if src[ln - start].strip() not in ("try:", "finally:", "else:")
    )

def make_once(code, ln, msg="KI"):
    fired = [0]
    def _tr(fr, ev, arg):
        if ev == "call":
            return _tr if fr.f_code is code else None
        if ev == "line" and fr.f_code is code and fr.f_lineno == ln and fired[0] == 0:
            fired[0] += 1
            sys.settrace(None)
            raise KeyboardInterrupt(msg)
        return _tr
    return fired, _tr

# 1a. Full executed-line single-KI sweep over run_gui() (including _run_gui_body handoff line!)
class _FastQuitTk(orig_tk):
    def mainloop(self, n=0):
        self.after(5, self.quit)
        return super().mainloop(n)

tk.Tk = _FastQuitTk
try:
    def _rec_rg():
        lk0 = SimLink(clock=ManualClock())
        app_main.run_gui(HandClient(lk0), lk0, "r41-rec-rg")
    code, src, start, lines = record_lines(app_main.run_gui, _rec_rg)
    assert any("_run_gui_body(" in src[ln - start] for ln in lines), lines
    gc.collect()
    for ln in lines:
        lk = SimLink(clock=ManualClock())
        closed = [False]
        oc = lk.close
        lk.close = lambda _c=closed, _o=oc: (_c.__setitem__(0, True), _o())
        hc = HandClient(lk)
        hc.set_pose(K.home_pose())
        hc.enable()
        fired, tr = make_once(code, ln, f"KI run_gui:{ln}")
        sys.settrace(tr)
        try:
            app_main.run_gui(hc, lk, f"r41-rg-{ln}")
        except KeyboardInterrupt:
            pass
        finally:
            sys.settrace(None)
        assert fired == [1], (ln, src[ln - start].strip())
        assert lk.sim.enabled is False and closed[0] is True, (ln, src[ln - start].strip(), lk.sim.enabled, closed)
        assert app_main._DEFER_STACK == []
        del lk, hc
        gc.collect()
        assert live_tk_and_app() == [], (ln, live_tk_and_app())
finally:
    tk.Tk = orig_tk

# 1b. Full executed-line single-KI sweeps over _run_gui_body() finally AND _finish_run_gui()
#     on BOTH pre-App failure (root.title raises) AND post-App normal exit
class _FailTitleTk(orig_tk):
    def title(self, *a):
        raise RuntimeError("title boom")

custom_term = lambda s, f: None
prev_term = signal.signal(signal.SIGTERM, custom_term)
try:
    for mode_name, tk_cls in (("pre_app", _FailTitleTk), ("post_app", _FastQuitTk)):
        tk.Tk = tk_cls
        try:
            rgb_src, rgb_start = inspect.getsourcelines(app_main._run_gui_body)
            fin_start = next(rgb_start + i for i, l in enumerate(rgb_src) if l.strip().startswith("finally:"))
            def _rec_m():
                lk0 = SimLink(clock=ManualClock())
                try:
                    app_main.run_gui(HandClient(lk0), lk0, f"rec-{mode_name}")
                except RuntimeError:
                    pass
            # Sweep _run_gui_body finally lines + every line of _finish_run_gui
            for target_fn, min_ln in ((app_main._run_gui_body, fin_start), (app_main._finish_run_gui, 0)):
                code, src, start, lines = record_lines(target_fn, _rec_m)
                lines = [ln for ln in lines if ln >= min_ln]
                assert lines, (mode_name, target_fn.__name__)
                gc.collect()
                for ln in lines:
                    lk = SimLink(clock=ManualClock())
                    closed = [False]
                    oc = lk.close
                    lk.close = lambda _c=closed, _o=oc: (_c.__setitem__(0, True), _o())
                    hc = HandClient(lk)
                    hc.set_pose(K.home_pose())
                    hc.enable()
                    fired, tr = make_once(code, ln, f"KI {target_fn.__name__}:{ln}")
                    sys.settrace(tr)
                    try:
                        app_main.run_gui(hc, lk, f"r41-{mode_name}-{ln}")
                    except (KeyboardInterrupt, RuntimeError):
                        pass
                    finally:
                        sys.settrace(None)
                    assert fired == [1], (mode_name, target_fn.__name__, ln, src[ln - start].strip())
                    assert lk.sim.enabled is False and closed[0] is True, (
                        mode_name, target_fn.__name__, ln, src[ln - start].strip(), lk.sim.enabled, closed,
                    )
                    assert signal.getsignal(signal.SIGTERM) is custom_term, (
                        mode_name, target_fn.__name__, ln, signal.getsignal(signal.SIGTERM),
                    )
                    assert app_main._DEFER_STACK == []
                    del lk, hc
                    gc.collect()
                    assert live_tk_and_app() == [], (mode_name, target_fn.__name__, ln, live_tk_and_app())
        finally:
            tk.Tk = orig_tk
finally:
    signal.signal(signal.SIGTERM, prev_term)

# 1c. OPUS-R40-2(b) real-signal pre-App probe: real SIGTERM arriving right as _run_gui_body finally
#     invokes _finish_run_gui (after mid-Tk.__init__ failure) still stops hardware, closes link,
#     destroys root, restores prior signals, and propagates SystemExit(143)
orig_frg = app_main._finish_run_gui
sigterm_fired = [0]
def _frg_send_term(*a, **kw):
    if sigterm_fired[0] == 0:
        sigterm_fired[0] += 1
        os.kill(os.getpid(), signal.SIGTERM)
    return orig_frg(*a, **kw)
tk.Tk = _FailTitleTk
app_main._finish_run_gui = _frg_send_term
lk_st = SimLink(clock=ManualClock())
closed_st = [False]
oc_st = lk_st.close
lk_st.close = lambda: (closed_st.__setitem__(0, True), oc_st())
hc_st = HandClient(lk_st)
hc_st.set_pose(K.home_pose())
hc_st.enable()
caught_st = []
try:
    try:
        app_main.run_gui(hc_st, lk_st, "r41-opus-2b-real-sigterm")
    except BaseException as exc:
        caught_st.append(exc)
finally:
    tk.Tk = orig_tk
    app_main._finish_run_gui = orig_frg
assert sigterm_fired == [1] and len(caught_st) == 1 and isinstance(caught_st[0], SystemExit) and caught_st[0].code == 143, (
    sigterm_fired, caught_st,
)
assert lk_st.sim.enabled is False and closed_st[0] is True
assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
assert app_main._DEFER_STACK == []
del lk_st, hc_st, caught_st
gc.collect()
assert live_tk_and_app() == [], live_tk_and_app()

# 2. CARBON-R40-1 Probe F: ClosableSimLink(ki_on_x=2) on failed root.title() AND failed App.__init__()
class _ClosableSimLink(SimLink):
    def __init__(self, ki_on_x=2):
        super().__init__(clock=ManualClock())
        self._closed = False
        self.ki_left = ki_on_x
        self.x_attempts = []
        self.requests_after_close = []

    def request(self, line, timeout_s=None):
        if self._closed:
            self.requests_after_close.append(line)
            raise LinkError("serial link is closed")
        if line == "X" and self.ki_left > 0:
            self.ki_left -= 1
            self.x_attempts.append("KI-before-write")
            raise KeyboardInterrupt("double KI on pre-App X")
        res = super().request(line, timeout_s)
        if line == "X":
            self.x_attempts.append(f"delivered:{res}")
        return res

    def close(self):
        self._closed = True
        super().close()

for fail_site in ("title", "app_init"):
    orig_refresh = app_main.App.refresh_list
    if fail_site == "title":
        tk.Tk = _FailTitleTk
    else:
        app_main.App.refresh_list = lambda self: (_ for _ in ()).throw(RuntimeError("app_init boom"))
    try:
        lk_f = _ClosableSimLink(ki_on_x=2)
        hc_f = HandClient(lk_f)
        hc_f.set_pose(K.home_pose())
        hc_f.enable()
        caught_f = []
        try:
            app_main.run_gui(hc_f, lk_f, f"r41-probe-f-{fail_site}")
        except RuntimeError as exc:
            caught_f.append(exc)
        assert len(caught_f) == 1, (fail_site, caught_f)
        assert lk_f.x_attempts == ["KI-before-write", "KI-before-write", "delivered:OK X"], (fail_site, lk_f.x_attempts)
        assert lk_f.requests_after_close == [], (fail_site, lk_f.requests_after_close)
        assert lk_f.sim.enabled is False and lk_f._closed is True, fail_site
    finally:
        tk.Tk = orig_tk
        app_main.App.refresh_list = orig_refresh
    del lk_f, hc_f, caught_f
    gc.collect()
    assert live_tk_and_app() == [], (fail_site, live_tk_and_app())

# 3. CARBON-R40-2: Full executed-line single-KI sweep over App.__enter__() with camera=0 & NoDefaultRoot()
tk.NoDefaultRoot()
orig_cam = app_main.teleop.camera_landmarks
app_main.teleop.camera_landmarks = lambda camera=0, stop=None: (
    np.zeros((21, 3), dtype=float) for _ in iter(lambda: stop.wait(0.01) or stop.is_set(), True)
)
try:
    def _rec_ent():
        r0 = orig_tk()
        lk0 = SimLink(clock=ManualClock())
        with app_main.App(r0, HandClient(lk0), lk0, camera=0):
            pass
    code, src, start, lines = record_lines(app_main.App.__enter__, _rec_ent)
    assert len(lines) >= 10, lines
    gc.collect()
    for ln in lines:
        r_e = orig_tk()
        def _crce(e, v, tb):
            pass
        r_e.report_callback_exception = _crce
        lk_e = SimLink(clock=ManualClock())
        closed_e = [False]
        oc_e = lk_e.close
        lk_e.close = lambda _c=closed_e, _o=oc_e: (_c.__setitem__(0, True), _o())
        hc_e = HandClient(lk_e)
        hc_e.set_pose(K.home_pose())
        hc_e.enable()
        threads_before = set(threading.enumerate())
        fired, tr = make_once(code, ln, f"KI App.__enter__:{ln}")
        caught_e = []
        sys.settrace(tr)
        try:
            with app_main.App(r_e, hc_e, lk_e, camera=0):
                pass
        except KeyboardInterrupt as exc:
            caught_e.append(exc)
        finally:
            sys.settrace(None)
        assert fired == [1] and len(caught_e) == 1, (ln, src[ln - start].strip())
        assert lk_e.sim.enabled is False and closed_e[0] is True, (ln, src[ln - start].strip())
        assert r_e.report_callback_exception is _crce, (ln, src[ln - start].strip())
        assert not app_main._is_live_tkapp(r_e.tk), (ln, src[ln - start].strip())
        assert set(threading.enumerate()) <= threads_before, (ln, set(threading.enumerate()) - threads_before)
        assert app_main._DEFER_STACK == []
        del r_e.report_callback_exception, r_e, lk_e, hc_e, _crce
        gc.collect()
        assert_no_tkapp_reachable(caught_e, label=f"enter-{ln}")
        worker_gc(caught_e)
        assert live_tk_and_app() == [], (ln, live_tk_and_app())
finally:
    app_main.teleop.camera_landmarks = orig_cam

# 4. NEON-R40-4: _install_safe_rce return-line KI (App.close, App.__enter__, standalone) + bound-method prev_rce
rce_code = app_main._install_safe_rce.__code__
rce_src, rce_start = inspect.getsourcelines(app_main._install_safe_rce)
ret_ln = next(rce_start + i for i, l in enumerate(rce_src) if "return True, root_ref, existing, cb_state" in l)
for rce_mode in ("close", "enter", "standalone"):
    r_r = orig_tk()
    def _orig_rce(e, v, tb):
        pass
    r_r.report_callback_exception = _orig_rce
    lk_r = SimLink(clock=ManualClock())
    fired, tr = make_once(rce_code, ret_ln, f"KI _install_safe_rce return ({rce_mode})")
    if rce_mode == "standalone":
        sys.settrace(tr)
        try:
            app_main._install_safe_rce(r_r, frozenset())
        except KeyboardInterrupt:
            pass
        finally:
            sys.settrace(None)
        assert fired == [1] and r_r.report_callback_exception is _orig_rce, rce_mode
        r_r.destroy()
    elif rce_mode == "close":
        a_r = app_main.App(r_r, HandClient(lk_r), lk_r)
        sys.settrace(tr)
        try:
            a_r.close()
        except KeyboardInterrupt:
            pass
        finally:
            sys.settrace(None)
        assert fired == [1] and r_r.report_callback_exception is _orig_rce, rce_mode
        del a_r
    else:
        a_r = app_main.App(r_r, HandClient(lk_r), lk_r)
        sys.settrace(tr)
        try:
            with a_r:
                pass
        except KeyboardInterrupt:
            pass
        finally:
            sys.settrace(None)
        assert fired == [1] and r_r.report_callback_exception is _orig_rce, rce_mode
        del a_r
    del r_r.report_callback_exception, r_r, lk_r, _orig_rce
    gc.collect()
    assert live_tk_and_app() == [], (rce_mode, live_tk_and_app())

class _BoundRceTk(orig_tk):
    def custom_rce(self, e, v, tb):
        pass

r_b = _BoundRceTk()
r_b.report_callback_exception = r_b.custom_rce
lk_b = SimLink(clock=ManualClock())
hc_b = HandClient(lk_b)
hc_b.stop = lambda: (_ for _ in ()).throw(RuntimeError("escape close"))
a_b = app_main.App(r_b, hc_b, lk_b)
caught_b = []
try:
    a_b.close()
except RuntimeError as exc:
    caught_b.append(exc)
assert len(caught_b) == 1
assert r_b.report_callback_exception == r_b.custom_rce
del r_b.report_callback_exception, a_b, r_b, lk_b, hc_b
gc.collect()
# Even while caught_b is STILL held, 0 Tk/App objects are retained via App.close()'s traceback frame!
assert_no_tkapp_reachable(caught_b, label="bound-prev-rce")
assert live_tk_and_app() == [], live_tk_and_app()
worker_gc(caught_b)

# 5. CARBON-R40-4: caller <Destroy> calling app.close() + second <Destroy> handler (both bind orders)
for order in ("after_app", "before_app"):
    r_d = orig_tk()
    lk_d = SimLink(clock=ManualClock())
    hc_d = HandClient(lk_d)
    hc_d.set_pose(K.home_pose())
    hc_d.enable()
    events = []
    app_box = []
    if order == "before_app":
        r_d.bind(
            "<Destroy>",
            lambda ev, _r=r_d, _ev=events, _ab=app_box: (_ev.append("close"), _ab[0].close()) if ev.widget is _r else None,
            add="+",
        )
    app_d = app_main.App(r_d, hc_d, lk_d)
    app_box.append(app_d)
    if order == "after_app":
        r_d.bind(
            "<Destroy>",
            lambda ev, _r=r_d, _ev=events, _a=app_d: (_ev.append("close"), _a.close()) if ev.widget is _r else None,
            add="+",
        )
    r_d.bind("<Destroy>", lambda ev, _r=r_d, _ev=events: _ev.append("second") if ev.widget is _r else None, add="+")
    r_d.destroy()
    assert events == ["close", "second"], (order, events)
    assert lk_d.sim.enabled is False, order
    del app_d, app_box, r_d, lk_d, hc_d
    gc.collect()
    assert live_tk_and_app() == [], (order, live_tk_and_app())
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr and "Fatal Python error" not in res.stderr, res.stderr


# ==============================================================================
# Round 42 regression tests (OPUS-R41-1..3, NEON-R41-1..6, CARBON-R41-1..4)
# ==============================================================================


def test_r42_uninterruptible_signals_nested_defer_and_double_ki() -> None:
    """OPUS-R41-2, OPUS-R41-3, NEON-R41-2, NEON-R41-6, CARBON-R41-2, CARBON-R41-3 & CARBON-R41-4:
    1. OPUS-R41-2: Faithful PY_START/C_RETURN double-signal injection across _finish_run_gui()
       raises 0 exceptions inside teardown and always stops hardware, closes link, destroys Tk,
       restores all OS signal handlers, and delivers KeyboardInterrupt/SystemExit cleanly.
    2. CARBON-R41-3: Nested run_gui() inside an active _DeferSignals block never hijacks outer
       SIGINT/SIGTERM/SIGHUP handlers with a dead _record closure.
    3. NEON-R41-2: Double-interrupt during _DeferSignals._cleanup() still restores all signals
       before clearing _saved/_restore, and set_restore() merges rather than overwriting.
    4. OPUS-R41-3: C_RETURN non-deferred alarm at st.get('defer') in _finish_exit, _finish_close
       (standalone and inside with app:), and _release_defer never leaks _DEFER_STACK or hijacks
       subsequent run_gui() signal restoration.
    5. NEON-R41-6: Line-1 KI on App.close()/App.__exit__() and pre-body_done SIGALRM retry stay
       signal-deferred, and single-KI on link.close() in App._stop_hardware_and_link() retries once.
    6. CARBON-R41-2: PEP 669 sys.monitoring double-KI across App.close(), App.__enter__(camera=0),
       failed App.__init__(), and pre-App run_gui() leaves 0 energized servos, 0 leaked threads,
       0 leaked PY_VAR* globals, 0 leaked _default_root, 0 hijacked signals, and 0 retained Tk/App.
    7. CARBON-R41-4: Pre-App _HostTimeout(BaseException) in hc.stop() propagates out of run_gui(),
       and persistent SystemExit(2) in link.close() sends X once and caps link.close() at 2 tries."""
    import subprocess
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, inspect, os, signal, sys, threading, tkinter as tk, _tkinter
import numpy as np
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink
from cad import kinematics as K

gc.disable()
orig_tk = tk.Tk
for _sname in ("SIGTERM", "SIGHUP"):
    if hasattr(signal, _sname):
        signal.signal(getattr(signal, _sname), signal.SIG_DFL)

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

class _FastQuitTk(orig_tk):
    def mainloop(self, n=0):
        self.after(5, self.quit)
        return super().mainloop(n)

class _FailTitleTk(orig_tk):
    def title(self, *a):
        raise RuntimeError("title boom")

# 1. OPUS-R41-2: Faithful PY_START/C_RETURN double-signal sweep across _finish_run_gui
TOOL = sys.monitoring.PROFILER_ID
sys.monitoring.use_tool_id(TOOL, "r42_sig")
try:
    frg_code = app_main._finish_run_gui.__code__
    ev_log = []
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.PY_START, lambda c, o: ev_log.append(o) if c is frg_code else None)
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.C_RETURN, lambda c, o, cb, a0: ev_log.append(o) if c is frg_code else None)
    sys.monitoring.set_local_events(TOOL, frg_code, sys.monitoring.events.PY_START | sys.monitoring.events.CALL)
    tk.Tk = _FastQuitTk
    try:
        lk0 = SimLink(clock=ManualClock())
        app_main.run_gui(HandClient(lk0), lk0, "r42-rec")
    finally:
        sys.monitoring.set_local_events(TOOL, frg_code, 0)
        tk.Tk = orig_tk
    del lk0
    gc.collect()
    n_ev = len(ev_log)
    assert n_ev >= 10, n_ev

    raised_in_td = []
    for sig_num, expect_exc in ((signal.SIGINT, KeyboardInterrupt), (signal.SIGTERM, SystemExit)):
        for k in range(1, min(10, n_ev)):
            idx = [0]
            injected = [0]
            def _fire(code, _sig=sig_num, _k=k, _idx=idx, _inj=injected):
                if code is frg_code:
                    cur = _idx[0]
                    _idx[0] += 1
                    if cur in (0, _k):
                        _inj[0] += 1
                        h = signal.getsignal(_sig)
                        if callable(h):
                            try:
                                h(_sig, None)
                            except BaseException as exc:
                                raised_in_td.append((_sig, _k, cur, exc))
                                raise
            sys.monitoring.register_callback(TOOL, sys.monitoring.events.PY_START, lambda c, o, _f=_fire: _f(c))
            sys.monitoring.register_callback(TOOL, sys.monitoring.events.C_RETURN, lambda c, o, cb, a0, _f=_fire: _f(c))
            sys.monitoring.set_local_events(TOOL, frg_code, sys.monitoring.events.PY_START | sys.monitoring.events.CALL)
            tk.Tk = _FastQuitTk
            lk = SimLink(clock=ManualClock())
            hc = HandClient(lk)
            hc.set_pose(K.home_pose())
            hc.enable()
            caught = []
            try:
                app_main.run_gui(hc, lk, f"r42-opus2-{sig_num}-{k}")
            except BaseException as exc:
                caught.append(exc)
            finally:
                sys.monitoring.set_local_events(TOOL, frg_code, 0)
                tk.Tk = orig_tk
            assert injected == [2], (sig_num, k, injected)
            assert len(caught) == 1 and isinstance(caught[0], expect_exc), (sig_num, k, caught)
            assert lk.sim.enabled is False
            assert app_main._DEFER_STACK == []
            assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
            assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
            if hasattr(signal, "SIGHUP"):
                assert signal.getsignal(signal.SIGHUP) == signal.SIG_DFL
            del lk, hc, caught
            gc.collect()
            assert live_tk_and_app() == [], (sig_num, k, live_tk_and_app())
    assert raised_in_td == [], raised_in_td

    # 2. CARBON-R41-3: nested run_gui() inside active _DeferSignals never hijacks outer handlers
    tk.Tk = _FastQuitTk
    try:
        with app_main._DeferSignals():
            lk_nd = SimLink(clock=ManualClock())
            assert app_main.run_gui(HandClient(lk_nd), lk_nd, "r42-nested-defer") == 0
    finally:
        tk.Tk = orig_tk
    assert app_main._DEFER_STACK == []
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    if hasattr(signal, "SIGHUP"):
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_DFL
    got_ki = False
    try:
        os.kill(os.getpid(), signal.SIGINT)
    except KeyboardInterrupt:
        got_ki = True
    assert got_ki, "CARBON-R41-3: SIGINT swallowed after nested run_gui in _DeferSignals"
    del lk_nd
    gc.collect()
    assert live_tk_and_app() == []

    # 3. NEON-R41-2: double-interrupt during _DeferSignals._cleanup + set_restore merge
    orig_sig = app_main.signal.signal
    fails = [0]
    def _fail_twice(s, h):
        if getattr(h, "__name__", "") != "_record" and fails[0] < 2:
            fails[0] += 1
            raise KeyboardInterrupt(f"restore_interrupt_{fails[0]}")
        return orig_sig(s, h)
    app_main.signal.signal = _fail_twice
    caught_d = []
    try:
        try:
            with app_main._DeferSignals():
                pass
        except KeyboardInterrupt as exc:
            caught_d.append(exc)
    finally:
        app_main.signal.signal = orig_sig
    assert len(caught_d) == 1 and "restore_interrupt_1" in str(caught_d[0])
    assert app_main._DEFER_STACK == []
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    if hasattr(signal, "SIGHUP"):
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_DFL
    h1 = lambda s, f: None
    h2 = lambda s, f: None
    with app_main._DeferSignals(restore_handlers={signal.SIGINT: h1}) as d_m:
        d_m.set_restore({signal.SIGTERM: h2})
    assert signal.getsignal(signal.SIGINT) is h1 and signal.getsignal(signal.SIGTERM) is h2
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)

    # 4. OPUS-R41-3: C_RETURN non-deferred alarm at st.get("defer") + follow-up run_gui()
    for mode in ("exit", "close", "with_close", "release_defer"):
        target_fn = (
            app_main._release_defer
            if mode == "release_defer"
            else (app_main.App._finish_exit if mode == "exit" else app_main.App._finish_close)
        )
        needle = 'st.get("defer")' if mode == "release_defer" else 'defer = st.get("defer")'
        t_code = target_fn.__code__
        t_src, t_s = inspect.getsourcelines(target_fn)
        t_ln = next(t_s + i for i, l in enumerate(t_src) if needle in l)
        fired = [0]
        def _c_ret(code, off, callable_obj, arg0, _tc=t_code, _tl=t_ln, _f=fired):
            if code is _tc and getattr(callable_obj, "__name__", None) == "get":
                fr = sys._getframe(1)
                if fr.f_lineno == _tl and _f[0] == 0:
                    _f[0] += 1
                    raise RuntimeError("alarm_at_get_defer")
        sys.monitoring.register_callback(TOOL, sys.monitoring.events.C_RETURN, _c_ret)
        sys.monitoring.set_local_events(TOOL, t_code, sys.monitoring.events.CALL)
        r_o = orig_tk()
        lk_o = SimLink(clock=ManualClock())
        caught_o = []
        a_o = None
        try:
            if mode == "exit":
                with app_main.App(r_o, HandClient(lk_o), lk_o):
                    pass
            elif mode == "close":
                app_main.App(r_o, HandClient(lk_o), lk_o).close()
            elif mode == "with_close":
                with app_main.App(r_o, HandClient(lk_o), lk_o) as a_o:
                    a_o.close()
            else:
                d_r = app_main._DeferSignals()
                st_r = {"defer": d_r}
                d_r.__enter__()
                try:
                    app_main._release_defer(None, st_r)
                except RuntimeError as exc:
                    caught_o.append(exc)
                    assert st_r.get("defer") is d_r
                    app_main._release_defer(None, st_r)
                r_o.destroy()
        except RuntimeError as exc:
            caught_o.append(exc)
        finally:
            sys.monitoring.set_local_events(TOOL, t_code, 0)
        assert fired == [1] and len(caught_o) == 1, (mode, fired, caught_o)
        assert app_main._DEFER_STACK == [], (mode, app_main._DEFER_STACK)
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
        tk.Tk = _FastQuitTk
        try:
            lk_fu = SimLink(clock=ManualClock())
            assert app_main.run_gui(HandClient(lk_fu), lk_fu, f"r42-fu-{mode}") == 0
        finally:
            tk.Tk = orig_tk
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
        assert app_main._DEFER_STACK == []
        del a_o, r_o, lk_o, lk_fu, caught_o
        gc.collect()
        assert live_tk_and_app() == [], (mode, live_tk_and_app())

    # 5. NEON-R41-6: line-1 KI deferral, pre-body_done SIGALRM retry deferral, and link.close() retry
    r_lc = orig_tk()
    lk_lc = SimLink(clock=ManualClock())
    lc_cnt = [0]
    lc_ok = [False]
    orig_lc = lk_lc.close
    def _flaky_lc():
        lc_cnt[0] += 1
        if lc_cnt[0] == 1:
            raise KeyboardInterrupt("KI on 1st link.close")
        lc_ok[0] = True
        orig_lc()
    lk_lc.close = _flaky_lc
    hc_lc = HandClient(lk_lc)
    hc_lc.set_pose(K.home_pose())
    hc_lc.enable()
    app_lc = app_main.App(r_lc, hc_lc, lk_lc)
    caught_lc = []
    try:
        app_lc.close()
    except KeyboardInterrupt as exc:
        caught_lc.append(exc)
    assert len(caught_lc) == 1 and lc_cnt == [2] and lc_ok[0] is True and app_lc._link_closed is True
    del app_lc, r_lc, lk_lc, hc_lc, caught_lc
    gc.collect()
    assert live_tk_and_app() == []

    for use_exit in (False, True):
        fn_t = app_main.App.__exit__ if use_exit else app_main.App.close
        fc_t = fn_t.__code__
        fs_t, fstart_t = inspect.getsourcelines(fn_t)
        fln_t = next(fstart_t + i for i, l in enumerate(fs_t) if "s: dict" in l)
        defer_obs = []
        orig_shl = app_main.App._stop_hardware_and_link
        def _obs_shl(self, *a, _o=orig_shl, _do=defer_obs, **kw):
            _do.append((len(app_main._DEFER_STACK), signal.getsignal(signal.SIGINT) is signal.default_int_handler))
            return _o(self, *a, **kw)
        fired_l1 = [0]
        def _cb_l1(code, ln, _fc=fc_t, _fln=fln_t, _f=fired_l1):
            if code is _fc and ln == _fln and _f[0] == 0:
                _f[0] += 1
                raise KeyboardInterrupt("line1 KI")
        sys.monitoring.register_callback(TOOL, sys.monitoring.events.LINE, _cb_l1)
        sys.monitoring.set_local_events(TOOL, fc_t, sys.monitoring.events.LINE)
        r_l1 = orig_tk()
        lk_l1 = SimLink(clock=ManualClock())
        app_l1 = app_main.App(r_l1, HandClient(lk_l1), lk_l1)
        app_main.App._stop_hardware_and_link = _obs_shl
        try:
            if use_exit:
                with app_l1:
                    pass
            else:
                app_l1.close()
        except KeyboardInterrupt:
            pass
        finally:
            sys.monitoring.set_local_events(TOOL, fc_t, 0)
            app_main.App._stop_hardware_and_link = orig_shl
        assert fired_l1 == [1] and len(defer_obs) == 1 and defer_obs[0][0] >= 1 and defer_obs[0][1] is False, (
            use_exit, fired_l1, defer_obs,
        )
        assert app_main._DEFER_STACK == []
        del app_l1, r_l1, lk_l1
        gc.collect()
        assert live_tk_and_app() == []

    if hasattr(signal, "SIGALRM"):
        class _AlrmExc(BaseException):
            pass
        prev_alrm = signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(_AlrmExc("alrm")))
        defer_states = []
        calls_8c = [0]
        orig_shl2 = app_main.App._stop_hardware_and_link
        def _shl_8c(self, *a, **kw):
            calls_8c[0] += 1
            defer_states.append((calls_8c[0], len(app_main._DEFER_STACK), signal.getsignal(signal.SIGINT) is signal.default_int_handler))
            if calls_8c[0] == 1:
                os.kill(os.getpid(), signal.SIGALRM)
            return orig_shl2(self, *a, **kw)
        app_main.App._stop_hardware_and_link = _shl_8c
        r_8c = orig_tk()
        lk_8c = SimLink(clock=ManualClock())
        app_8c = app_main.App(r_8c, HandClient(lk_8c), lk_8c)
        caught_8c = []
        try:
            try:
                app_8c.close()
            except _AlrmExc as exc:
                caught_8c.append(exc)
        finally:
            app_main.App._stop_hardware_and_link = orig_shl2
            signal.signal(signal.SIGALRM, prev_alrm)
        assert len(caught_8c) == 1 and defer_states == [(1, 1, False), (2, 1, False)], (caught_8c, defer_states)
        assert app_main._DEFER_STACK == []
        del app_8c, r_8c, lk_8c, caught_8c
        gc.collect()
        assert live_tk_and_app() == []

    # 6. CARBON-R41-2: PEP 669 double-KI across B2 (close), B3 (__enter__), B4 (__init__), E2 (run_gui)
    c_code = app_main.App.close.__code__
    c_src, c_s = inspect.getsourcelines(app_main.App.close)
    c_ln = next(c_s + i for i, l in enumerate(c_src) if "s: dict" in l)
    fc_code = app_main.App._finish_close.__code__
    fc_src, fc_s = inspect.getsourcelines(app_main.App._finish_close)
    fc_ln = next(fc_s + i for i, l in enumerate(fc_src) if "defer: object" in l)
    fired = [0]
    def _cb_b2(code, ln):
        if code is c_code and ln == c_ln and fired[0] == 0:
            fired[0] += 1
            raise KeyboardInterrupt("B2 #1")
        if code is fc_code and ln == fc_ln and fired[0] == 1:
            fired[0] += 1
            raise KeyboardInterrupt("B2 #2")
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.LINE, _cb_b2)
    sys.monitoring.set_local_events(TOOL, c_code, sys.monitoring.events.LINE)
    sys.monitoring.set_local_events(TOOL, fc_code, sys.monitoring.events.LINE)
    r_b2 = orig_tk()
    lk_b2 = SimLink(clock=ManualClock())
    closed_b2 = [False]
    lk_b2.close = lambda: closed_b2.__setitem__(0, True)
    hc_b2 = HandClient(lk_b2)
    hc_b2.set_pose(K.home_pose())
    hc_b2.enable()
    app_b2 = app_main.App(r_b2, hc_b2, lk_b2)
    caught_b2 = []
    try:
        app_b2.close()
    except KeyboardInterrupt as exc:
        caught_b2.append(exc)
    finally:
        sys.monitoring.set_local_events(TOOL, c_code, 0)
        sys.monitoring.set_local_events(TOOL, fc_code, 0)
    assert fired == [2] and lk_b2.sim.enabled is False and closed_b2[0] is True and not app_main._is_live_tkapp(r_b2.tk)
    del app_b2, r_b2, lk_b2, hc_b2
    gc.collect()
    assert live_tk_and_app() == [], ("B2 retained:", live_tk_and_app())
    del caught_b2

    e_code = app_main.App.__enter__.__code__
    e_src, e_s = inspect.getsourcelines(app_main.App.__enter__)
    e_ln = next(e_s + i for i, l in enumerate(e_src) if "return self" in l)
    ffe_code = app_main.App._finish_failed_enter.__code__
    ffe_src, ffe_s = inspect.getsourcelines(app_main.App._finish_failed_enter)
    ffe_ln = next(ffe_s + i for i, l in enumerate(ffe_src) if "defer: object" in l)
    fired = [0]
    def _cb_b3(code, ln):
        if code is e_code and ln == e_ln and fired[0] == 0:
            fired[0] += 1
            raise KeyboardInterrupt("B3 #1")
        if code is ffe_code and ln == ffe_ln and fired[0] == 1:
            fired[0] += 1
            raise KeyboardInterrupt("B3 #2")
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.LINE, _cb_b3)
    sys.monitoring.set_local_events(TOOL, e_code, sys.monitoring.events.LINE)
    sys.monitoring.set_local_events(TOOL, ffe_code, sys.monitoring.events.LINE)
    orig_cam = app_main.teleop.camera_landmarks
    app_main.teleop.camera_landmarks = lambda camera=0, stop=None: (
        np.zeros((21, 3), dtype=float) for _ in iter(lambda: stop.wait(0.01) or stop.is_set(), True)
    )
    th_before = set(threading.enumerate())
    r_b3 = orig_tk()
    orig_rce = lambda e, v, tb: None
    r_b3.report_callback_exception = orig_rce
    lk_b3 = SimLink(clock=ManualClock())
    hc_b3 = HandClient(lk_b3)
    hc_b3.set_pose(K.home_pose())
    hc_b3.enable()
    caught_b3 = []
    try:
        with app_main.App(r_b3, hc_b3, lk_b3, camera=0):
            pass
    except KeyboardInterrupt as exc:
        caught_b3.append(exc)
    finally:
        sys.monitoring.set_local_events(TOOL, e_code, 0)
        sys.monitoring.set_local_events(TOOL, ffe_code, 0)
        app_main.teleop.camera_landmarks = orig_cam
    assert fired == [2] and lk_b3.sim.enabled is False and r_b3.report_callback_exception is orig_rce
    assert set(threading.enumerate()) <= th_before
    del r_b3.report_callback_exception, r_b3, lk_b3, hc_b3
    gc.collect()
    assert live_tk_and_app() == [], ("B3 retained:", live_tk_and_app())
    del caught_b3

    class _FailStore:
        def names(self):
            raise RuntimeError("fail refresh")
    in_code = app_main.App.__init__.__code__
    in_src, in_s = inspect.getsourcelines(app_main.App.__init__)
    in_ln = next(in_s + i for i, l in enumerate(in_src) if 's["init_exc"] = exc' in l)
    fired = [0]
    def _cb_b4(code, ln):
        if code is in_code and ln == in_ln and fired[0] == 0:
            fired[0] += 1
            raise KeyboardInterrupt("B4 KI")
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.LINE, _cb_b4)
    sys.monitoring.set_local_events(TOOL, in_code, sys.monitoring.events.LINE)
    r_b4 = orig_tk()
    base_pv = set(r_b4.tk.splitlist(r_b4.tk.call("info", "globals", "PY_VAR*")))
    base_tags = r_b4.bindtags()
    lk_b4 = SimLink(clock=ManualClock())
    caught_b4 = []
    try:
        app_main.App(r_b4, HandClient(lk_b4), lk_b4, store=_FailStore())
    except KeyboardInterrupt as exc:
        caught_b4.append(exc)
    finally:
        sys.monitoring.set_local_events(TOOL, in_code, 0)
    assert fired == [1]
    assert r_b4.tk.splitlist(r_b4.tk.call("winfo", "children", ".")) == ()
    assert set(r_b4.tk.splitlist(r_b4.tk.call("info", "globals", "PY_VAR*"))) - base_pv == set()
    assert r_b4.bindtags() == base_tags
    r_b4.destroy()
    del r_b4, lk_b4
    gc.collect()
    assert live_tk_and_app() == [], ("B4 retained:", live_tk_and_app())
    del caught_b4

    frg_src, frg_s = inspect.getsourcelines(app_main._finish_run_gui)
    frg_ln = next(frg_s + i for i, l in enumerate(frg_src) if "defer: _DeferSignals" in l)
    fired = [0]
    def _cb_e2(code, ln):
        if code is frg_code and ln == frg_ln and fired[0] < 2:
            fired[0] += 1
            raise KeyboardInterrupt(f"E2 #{fired[0]}")
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.LINE, _cb_e2)
    sys.monitoring.set_local_events(TOOL, frg_code, sys.monitoring.events.LINE)
    tk.Tk = _FailTitleTk
    lk_e2 = SimLink(clock=ManualClock())
    hc_e2 = HandClient(lk_e2)
    hc_e2.set_pose(K.home_pose())
    hc_e2.enable()
    caught_e2 = []
    try:
        app_main.run_gui(hc_e2, lk_e2, "r42-e2")
    except KeyboardInterrupt as exc:
        caught_e2.append(exc)
    finally:
        sys.monitoring.set_local_events(TOOL, frg_code, 0)
        tk.Tk = orig_tk
    assert fired == [2] and lk_e2.sim.enabled is False
    assert getattr(tk, "_default_root", None) is None
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    if hasattr(signal, "SIGHUP"):
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_DFL
    assert app_main._DEFER_STACK == []
    del lk_e2, hc_e2
    gc.collect()
    assert live_tk_and_app() == [], ("E2 retained:", live_tk_and_app())
    del caught_e2
finally:
    sys.monitoring.free_tool_id(TOOL)

# 7. CARBON-R41-4: Probes C1 (_HostTimeout in pre-App hc.stop) & E4 (SystemExit(2) in link.close)
class _HostTimeout(BaseException):
    pass
tk.Tk = _FailTitleTk
lk_c1 = SimLink(clock=ManualClock())
hc_c1 = HandClient(lk_c1)
c1_calls = [0]
hc_c1.stop = lambda: (c1_calls.__setitem__(0, c1_calls[0] + 1), (_ for _ in ()).throw(_HostTimeout("SIGALRM")))
caught_c1 = []
try:
    app_main.run_gui(hc_c1, lk_c1, "r42-c1")
except BaseException as exc:
    caught_c1.append(exc)
finally:
    tk.Tk = orig_tk
assert len(caught_c1) == 1 and isinstance(caught_c1[0], _HostTimeout) and c1_calls == [3], (caught_c1, c1_calls)
del lk_c1, hc_c1, caught_c1
gc.collect()
assert live_tk_and_app() == []

tk.Tk = _FastQuitTk
lk_e4 = SimLink(clock=ManualClock())
x_cnt = [0]
c_cnt = [0]
orig_req = lk_e4.request
def _req_e4(line, timeout_s=None):
    if line == "X":
        x_cnt[0] += 1
    return orig_req(line, timeout_s)
lk_e4.request = _req_e4
lk_e4.close = lambda: (c_cnt.__setitem__(0, c_cnt[0] + 1), (_ for _ in ()).throw(SystemExit(2)))
caught_e4 = []
try:
    app_main.run_gui(HandClient(lk_e4), lk_e4, "r42-e4")
except BaseException as exc:
    caught_e4.append(exc)
finally:
    tk.Tk = orig_tk
assert len(caught_e4) == 1 and isinstance(caught_e4[0], SystemExit) and caught_e4[0].code == 2
assert x_cnt == [1] and c_cnt == [2], (x_cnt, c_cnt)
del lk_e4, caught_e4
gc.collect()
assert live_tk_and_app() == []
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr and "Fatal Python error" not in res.stderr, res.stderr


def test_r42_nested_with_app_destroy_bindtag_update_drain_and_preloop_sweeps() -> None:
    """NEON-R41-1, OPUS-R41-1, CARBON-R41-1, NEON-R41-3, NEON-R41-4 & NEON-R41-5:
    1. NEON-R41-1 & OPUS-R41-1: Nested same-instance `with app: with app:` preserves the outer
       _enter_stack entry, safe report_callback_exception, caller sys.last_*, and pre-existing
       caller exception-frame locals; plus a non-deferred C_RETURN alarm mid-_finish_exit still
       retries and scrubs body exception-frame locals.
    2. CARBON-R41-1 & NEON-R41-3(a): Calling app.close() inside <Destroy> (in BOTH before_app and
       after_app bind orders, with a second <Destroy> handler) runs events == ['close', 'second'],
       detaches root.tk cleanly after r.destroy() (worker-thread GC safe, 0 Tcl_AsyncDelete), and
       deletes all Tcl commands on raw Tcl `destroy .` (0 immortal ['Tk', 'App'] C cycles).
    3. NEON-R41-3(b): Full executed-line SystemExit(77) sweep over App._on_root_destroy() (including
       line 1) stores destroy_exc in cb_state and leaves follow-up Tk.mainloop() unpoisoned.
    4. NEON-R41-4: Full executed-line single-KI sweeps over _detach_tk_widgets() and
       _delete_tcl_commands() (including all pre-loop setup lines) detach root.tk and delete cmds.
    5. NEON-R41-5: root.update() callback running app.close() with caller <Destroy> SystemExit(55)
       drains errorInCmd cleanly so a follow-up Tk.mainloop() runs unpoisoned, while root.update()
       nested inside an outer A.mainloop() still reports _in_tk_event_loop() is True."""
    import subprocess
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, inspect, sys, threading, time, weakref, tkinter as tk
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink

gc.disable()
orig_tk = tk.Tk

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

def worker_gc(box=None):
    def _w():
        if box is not None:
            box.clear()
        gc.collect()
    th = threading.Thread(target=_w)
    th.start()
    th.join()

def record_lines(fn, trigger):
    code = fn.__code__
    src, start = inspect.getsourcelines(fn)
    lines = set()
    def _rec(fr, ev, arg):
        if ev == "call":
            return _rec if fr.f_code is code else None
        if ev == "line":
            lines.add(fr.f_lineno)
        return _rec
    sys.settrace(_rec)
    try:
        trigger()
    finally:
        sys.settrace(None)
    return code, src, start, sorted(
        ln for ln in lines if src[ln - start].strip() not in ("try:", "finally:", "else:")
    )

def make_once(code, ln, exc_cls, exc_arg):
    fired = [0]
    def _tr(fr, ev, arg):
        if ev == "call":
            return _tr if fr.f_code is code else None
        if ev == "line" and fr.f_code is code and fr.f_lineno == ln and fired[0] == 0:
            fired[0] += 1
            sys.settrace(None)
            raise exc_cls(exc_arg)
        return _tr
    return fired, _tr

# 1a. NEON-R41-1 & OPUS-R41-1: nested same-instance `with app: with app:`
r1 = orig_tk()
orig_rce = lambda e, v, tb: None
r1.report_callback_exception = orig_rce
sentinel = RuntimeError("caller_sentinel")
sys.last_value = sentinel
lk1 = SimLink(clock=ManualClock())
app1 = app_main.App(r1, HandClient(lk1), lk1)
caller_locals = []
body_locals = []
def _caller_helper():
    big_caller_local = "keep_me"
    raise ValueError("caller_exc")
def _body_helper():
    big_body_local = "scrub_me"
    raise RuntimeError("outer_body_err")
try:
    try:
        _caller_helper()
    except ValueError as ve:
        caller_ve = ve
        with app1:
            assert len(app1._enter_stack) == 1
            assert getattr(r1.report_callback_exception, "_hand1_safe_rce", False)
            with app1:
                assert len(app1._enter_stack) == 2
            assert len(app1._enter_stack) == 1
            assert getattr(r1.report_callback_exception, "_hand1_safe_rce", False)
            sys.last_value = RuntimeError("clobbered_in_outer")
            _body_helper()
except RuntimeError as re_exc:
    tb_c = caller_ve.__traceback__
    while tb_c.tb_next is not None:
        tb_c = tb_c.tb_next
    caller_locals.append(list(tb_c.tb_frame.f_locals.keys()))
    tb_b = re_exc.__traceback__
    while tb_b.tb_next is not None:
        tb_b = tb_b.tb_next
    body_locals.append(list(tb_b.tb_frame.f_locals.keys()))
assert caller_locals == [["big_caller_local"]], caller_locals
assert body_locals == [[]], body_locals
assert sys.last_value is sentinel
assert r1.report_callback_exception is orig_rce
assert app1._enter_stack == []
del sys.last_value, r1.report_callback_exception, app1, r1, lk1, caller_ve, tb_c, tb_b
gc.collect()
assert live_tk_and_app() == []

# 1b. OPUS-R41-1 Probe B: C_RETURN alarm mid-_finish_exit after entry pop still retries and scrubs body locals
TOOL = sys.monitoring.PROFILER_ID
sys.monitoring.use_tool_id(TOOL, "r42_probeb")
try:
    fe_code = app_main.App._finish_exit.__code__
    fe_src, fe_s = inspect.getsourcelines(app_main.App._finish_exit)
    fe_ln = next(fe_s + i for i, l in enumerate(fe_src) if 'deliver = not st.get("had_exc")' in l)
    fired_b = [0]
    def _c_ret_b(code, off, callable_obj, arg0):
        if code is fe_code and getattr(callable_obj, "__name__", None) == "get":
            if sys._getframe(1).f_lineno == fe_ln and fired_b[0] == 0:
                fired_b[0] += 1
                raise RuntimeError("alarm_mid_finish_exit")
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.C_RETURN, _c_ret_b)
    sys.monitoring.set_local_events(TOOL, fe_code, sys.monitoring.events.CALL)
    r_pb = orig_tk()
    lk_pb = SimLink(clock=ManualClock())
    body_exc_box = []
    def _body_pb():
        big_pb_local = "must_scrub"
        err = ValueError("body_pb")
        body_exc_box.append(err)
        raise err
    try:
        with app_main.App(r_pb, HandClient(lk_pb), lk_pb):
            _body_pb()
    except RuntimeError:
        pass
    finally:
        sys.monitoring.set_local_events(TOOL, fe_code, 0)
    assert fired_b == [1]
    tb_pb = body_exc_box[0].__traceback__
    while tb_pb.tb_next is not None:
        tb_pb = tb_pb.tb_next
    assert list(tb_pb.tb_frame.f_locals.keys()) == [], list(tb_pb.tb_frame.f_locals.keys())
    assert app_main._DEFER_STACK == []
    del body_exc_box, tb_pb, r_pb, lk_pb
    gc.collect()
    assert live_tk_and_app() == []
finally:
    sys.monitoring.free_tool_id(TOOL)

# 2. CARBON-R41-1 & NEON-R41-3(a): <Destroy> calling app.close() in BOTH bind orders (r.destroy + raw destroy .)
for order in ("after_app", "before_app"):
    def _case_a2b():
        r = orig_tk()
        r._self_cycle = r
        lk = SimLink(clock=ManualClock())
        app_box = []
        ev_log = []
        if order == "before_app":
            r.bind("<Destroy>", lambda ev, _r=r, _ab=app_box, _el=ev_log: (_el.append("close"), _ab[0].close()) if ev.widget is _r else None, add="+")
        app = app_main.App(r, HandClient(lk), lk)
        app_box.append(app)
        if order == "after_app":
            r.bind("<Destroy>", lambda ev, _r=r, _a=app, _el=ev_log: (_el.append("close"), _a.close()) if ev.widget is _r else None, add="+")
        r.bind("<Destroy>", lambda ev, _r=r, _el=ev_log: _el.append("second") if ev.widget is _r else None, add="+")
        r.destroy()
        assert ev_log == ["close", "second"], (order, ev_log)
        assert not app_main._is_live_tkapp(r.tk), (order, "r.tk stayed live after r.destroy()")
    _case_a2b()
    worker_gc()
    assert live_tk_and_app() == [], (order, "A2b", live_tk_and_app())

    def _case_a1b():
        r = orig_tk()
        lk = SimLink(clock=ManualClock())
        app_box = []
        ev_log = []
        if order == "before_app":
            r.bind("<Destroy>", lambda ev, _r=r, _ab=app_box, _el=ev_log: (_el.append("close"), _ab[0].close()) if ev.widget is _r else None, add="+")
        app = app_main.App(r, HandClient(lk), lk)
        app_box.append(app)
        if order == "after_app":
            r.bind("<Destroy>", lambda ev, _r=r, _a=app, _el=ev_log: (_el.append("close"), _a.close()) if ev.widget is _r else None, add="+")
        r.bind("<Destroy>", lambda ev, _r=r, _el=ev_log: _el.append("second") if ev.widget is _r else None, add="+")
        r.tk.call("destroy", ".")
        assert ev_log == ["close", "second"], (order, ev_log)
        assert not app_main._is_live_tkapp(r.tk), (order, "r.tk stayed live after raw destroy .")
    _case_a1b()
    gc.collect()
    assert live_tk_and_app() == [], (order, "A1b", live_tk_and_app())

# 3. NEON-R41-3(b): Full executed-line SystemExit(77) sweep over App._on_root_destroy()
def _rec_ord():
    r0 = orig_tk()
    lk0 = SimLink(clock=ManualClock())
    app0 = app_main.App(r0, HandClient(lk0), lk0)
    r0.destroy()
    del app0, r0, lk0
ord_code, ord_src, ord_s, ord_lines = record_lines(app_main.App._on_root_destroy, _rec_ord)
ord_except_ln = next(ord_s + i for i, l in enumerate(ord_src) if l.strip().startswith("except BaseException"))
ord_lines = [ln for ln in ord_lines if ln < ord_except_ln]
assert len(ord_lines) >= 10, ord_lines
gc.collect()
for ln in ord_lines:
    r_od = orig_tk()
    lk_od = SimLink(clock=ManualClock())
    app_od = app_main.App(r_od, HandClient(lk_od), lk_od)
    cb_st = {"interrupted": False, "had_exc": False, "destroy_exc": None}
    r_od.report_callback_exception = app_main._make_safe_callback_exception_handler(weakref.ref(r_od), frozenset(), cb_st)
    fired_od, tr_od = make_once(ord_code, ln, SystemExit, 77)
    sys.settrace(tr_od)
    try:
        r_od.destroy()
    finally:
        sys.settrace(None)
    assert fired_od == [1], (ln, ord_src[ln - ord_s].strip())
    assert app_od._root_destroyed is True and app_od.closing is True and app_od.root is None, ln
    assert isinstance(cb_st["destroy_exc"], SystemExit) and cb_st["destroy_exc"].code == 77, (ln, cb_st)
    r_chk = orig_tk()
    r_chk.after(5, r_chk.quit)
    r_chk.mainloop()
    r_chk.destroy()
    del r_od.report_callback_exception, app_od, r_od, r_chk, lk_od, cb_st, tr_od
    gc.collect()
    assert live_tk_and_app() == [], (ln, live_tk_and_app())

# 4. NEON-R41-4: Full executed-line single-KI sweeps over _detach_tk_widgets & _delete_tcl_commands
def _rec_dtw():
    r0 = orig_tk()
    app_main._destroy_tk_root(r0)
dtw_code, dtw_src, dtw_s, dtw_lines = record_lines(app_main._detach_tk_widgets, _rec_dtw)
assert len(dtw_lines) >= 15, dtw_lines
gc.collect()
for ln in dtw_lines:
    r_w = orig_tk()
    fired_w, tr_w = make_once(dtw_code, ln, KeyboardInterrupt, f"dtw:{ln}")
    sys.settrace(tr_w)
    try:
        app_main._destroy_tk_root(r_w)
    except KeyboardInterrupt:
        pass
    finally:
        sys.settrace(None)
    assert fired_w == [1] and not app_main._is_live_tkapp(r_w.tk), (ln, dtw_src[ln - dtw_s].strip())
    del r_w, tr_w
    gc.collect()
    assert live_tk_and_app() == [], (ln, live_tk_and_app())

def _rec_dtc():
    r0 = orig_tk()
    c0 = r0.register(lambda: None)
    b0 = [r0.tk]
    app_main._delete_tcl_commands([c0], b0)
    b0.clear()
    if c0 in (r0._tclCommands or []):
        r0._tclCommands.remove(c0)
    r0.destroy()
dtc_code, dtc_src, dtc_s, dtc_lines = record_lines(app_main._delete_tcl_commands, _rec_dtc)
assert len(dtc_lines) >= 10, dtc_lines
gc.collect()
for ln in dtc_lines:
    r_c = orig_tk()
    cmd_c = r_c.register(lambda: None)
    box_c = [r_c.tk]
    fired_c, tr_c = make_once(dtc_code, ln, KeyboardInterrupt, f"dtc:{ln}")
    sys.settrace(tr_c)
    try:
        app_main._delete_tcl_commands([cmd_c], box_c)
    except KeyboardInterrupt:
        pass
    finally:
        sys.settrace(None)
        box_c.clear()
    assert fired_c == [1] and not r_c.tk.call("info", "commands", cmd_c), (ln, dtc_src[ln - dtc_s].strip())
    if cmd_c in (r_c._tclCommands or []):
        r_c._tclCommands.remove(cmd_c)
    r_c.destroy()
    del r_c, tr_c
    gc.collect()
    assert live_tk_and_app() == []

# 5. NEON-R41-5: root.update() callback drains errorInCmd cleanly; nested update() inside mainloop() stays True
r_u = orig_tk()
lk_u = SimLink(clock=ManualClock())
app_u = app_main.App(r_u, HandClient(lk_u), lk_u)
r_u.bind("<Destroy>", lambda ev, _r=r_u: (_ for _ in ()).throw(SystemExit(55)) if ev.widget is _r else None, add="+")
r_u.after(1, app_u.close)
time.sleep(0.02)
r_u.update()
r_u2 = orig_tk()
r_u2.after(10, r_u2.quit)
r_u2.mainloop()
r_u2.destroy()
del app_u, r_u, r_u2, lk_u
gc.collect()
assert live_tk_and_app() == []

# Nested root.update() inside outer mainloop() still reports _in_tk_event_loop() is True
r_m = orig_tk()
nested_obs = []
def _outer_cb():
    r_m.after(1, lambda: (nested_obs.append(app_main._in_tk_event_loop()), r_m.quit()))
    time.sleep(0.02)
    r_m.update()
r_m.after(5, _outer_cb)
r_m.mainloop()
r_m.destroy()
assert nested_obs == [True], nested_obs
del r_m
gc.collect()
assert live_tk_and_app() == []
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr and "Fatal Python error" not in res.stderr, res.stderr


# ==============================================================================
# Round 43 regression & mutation-pinning tests
# (NEON-R42-1..7, CARBON-R42-1..6, OPUS-R42-1..3)
# ==============================================================================


def test_r43_signal_mask_none_prev_nested_defer_and_mutation_pins() -> None:
    """NEON-R42-1, NEON-R42-4, NEON-R42-7, CARBON-R42-2, OPUS-R42-1, OPUS-R42-2 & OPUS-R42-3:
    1. NEON-R42-1, CARBON-R42-2 & M11: Tk.__init__ (TkpInit) POSIX-blocks SIGINT/SIGTERM/SIGHUP
       both standalone (including _tkinter.create hook) AND inside an active outer _DeferSignals;
       early signal before App never opens the camera.
    2. OPUS-R42-1: None previous signal handler normalizes cleanly so Session 1 never leaves a dead
       _record installed, Session 2 stops an energized hand on SIGINT/SIGTERM/SIGHUP within <1s,
       stale _hand1_defer_owner closures are treated as dead, and _DeferSignals(restore={sig: None})
       never leaves _record installed.
    3. OPUS-R42-3 mutation pins: M03 (pre-mainloop _check_early_sig), M15 (_DeferSignals.__enter__
       swap mask), M18 (has_primary session term), M13 + M05 (nested _DeferSignals + run_gui),
       NEON-R42-4 (non-outer dead _gui_signal_handler restore), M19 (first session signal wins),
       M27 (KI-only suppression), M28 (link.close() retry), and NEON-R42-7 (single link.close()).
    4. OPUS-R42-2 & M17: Concurrent non-KI/SystemExit body/App error prints to stderr and chains
       onto delivered signal exception __context__ (while clean TERM/HUP emits 0 B stderr), and
       escaping callback SystemExit(7) wins over concurrent session SIGTERM."""
    import subprocess
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, inspect, io, os, signal, sys, time, tkinter as tk, _tkinter
from contextlib import redirect_stderr
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink
from cad import kinematics as K

gc.disable()
orig_tk = tk.Tk
for _sname in ("SIGTERM", "SIGHUP"):
    if hasattr(signal, _sname):
        signal.signal(getattr(signal, _sname), signal.SIG_DFL)

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

class _FastQuitTk(orig_tk):
    def mainloop(self, n=0):
        self.after(5, self.quit)
        return super().mainloop(n)

# 1a. NEON-R42-1, CARBON-R42-2 & M11: Real SIGINT/SIGTERM/SIGHUP mid-Tk.__init__ (standalone + nested _DeferSignals)
for nested in (False, True):
    for sig_num in app_main._TERM_SIGNALS:
        expect_exc = KeyboardInterrupt if sig_num == signal.SIGINT else SystemExit
        masked_obs = []
        survived = [False]
        class _SigInTkInit(orig_tk):
            def __init__(self, *a, _sig=sig_num, _mo=masked_obs, _sv=survived, **kw):
                super().__init__(*a, **kw)
                _mo.append(_sig in signal.pthread_sigmask(signal.SIG_BLOCK, ()))
                os.kill(os.getpid(), _sig)
                _sv[0] = True
            def mainloop(self, n=0):
                self.after(5, self.quit)
                return super().mainloop(n)
        tk.Tk = _SigInTkInit
        lk = SimLink(clock=ManualClock())
        ev_order = []
        orig_req = lk.request
        orig_cls = lk.close
        def _req(line, timeout_s=None, _o=orig_req, _ev=ev_order):
            if line == "X":
                _ev.append("X")
            return _o(line, timeout_s)
        def _cls(_o=orig_cls, _ev=ev_order):
            _ev.append("CLOSE")
            return _o()
        lk.request = _req
        lk.close = _cls
        hc = HandClient(lk)
        hc.set_pose(K.home_pose())
        hc.enable()
        caught = []
        err_buf = io.StringIO()
        try:
            with redirect_stderr(err_buf):
                if nested:
                    with app_main._DeferSignals():
                        app_main.run_gui(hc, lk, f"r43-m11-n-{sig_num}")
                else:
                    app_main.run_gui(hc, lk, f"r43-m11-s-{sig_num}")
        except BaseException as exc:
            caught.append(exc)
        finally:
            tk.Tk = orig_tk
        assert masked_obs == [True], (nested, sig_num, masked_obs)
        assert survived == [True], (nested, sig_num, survived)
        assert len(caught) == 1 and isinstance(caught[0], expect_exc), (nested, sig_num, caught)
        if expect_exc is SystemExit:
            assert caught[0].code == 128 + int(sig_num), (nested, sig_num, caught[0].code)
        assert err_buf.getvalue() == "", (nested, sig_num, err_buf.getvalue())
        assert lk.sim.enabled is False, (nested, sig_num)
        assert "X" in ev_order and "CLOSE" in ev_order and ev_order.index("X") < ev_order.index("CLOSE"), ev_order
        assert signal.pthread_sigmask(signal.SIG_BLOCK, ()) == set(), (nested, sig_num)
        assert app_main._DEFER_STACK == []
        del lk, hc, caught
        gc.collect()
        assert live_tk_and_app() == [], (nested, sig_num, live_tk_and_app())

# 1b. M11 direct _tkinter.create hook (ensuring real TkpInit C handler cannot kill process)
orig_create = _tkinter.create
for sig_num in app_main._TERM_SIGNALS:
    expect_exc = KeyboardInterrupt if sig_num == signal.SIGINT else SystemExit
    fired_c = [0]
    def _wrap_create(*a, _orig=orig_create, _sig=sig_num, _fc=fired_c, **kw):
        res = _orig(*a, **kw)
        if _fc[0] == 0:
            _fc[0] = 1
            os.kill(os.getpid(), _sig)
        return res
    _tkinter.create = _wrap_create
    tk.Tk = _FastQuitTk
    lk = SimLink(clock=ManualClock())
    hc = HandClient(lk)
    hc.set_pose(K.home_pose())
    hc.enable()
    caught = []
    try:
        app_main.run_gui(hc, lk, f"r43-tkcreate-{sig_num}")
    except BaseException as exc:
        caught.append(exc)
    finally:
        _tkinter.create = orig_create
        tk.Tk = orig_tk
    assert fired_c == [1] and len(caught) == 1 and isinstance(caught[0], expect_exc), (sig_num, fired_c, caught)
    assert lk.sim.enabled is False and signal.pthread_sigmask(signal.SIG_BLOCK, ()) == set()
    del lk, hc, caught
    gc.collect()
    assert live_tk_and_app() == []

# 1c. CARBON-R42-2: Early SIGINT during Tk.__init__ must NOT construct App or open camera
cam_opened = [0]
orig_cam = app_main.teleop.camera_landmarks
app_main.teleop.camera_landmarks = lambda camera=0, stop=None: (cam_opened.__setitem__(0, cam_opened[0] + 1), iter(()))[1]
class _EarlySigTk(orig_tk):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        os.kill(os.getpid(), signal.SIGINT)
tk.Tk = _EarlySigTk
lk_ec = SimLink(clock=ManualClock())
hc_ec = HandClient(lk_ec)
hc_ec.set_pose(K.home_pose())
hc_ec.enable()
caught_ec = []
try:
    app_main.run_gui(hc_ec, lk_ec, "r43-early-no-cam", camera=0)
except KeyboardInterrupt as exc:
    caught_ec.append(exc)
finally:
    tk.Tk = orig_tk
    app_main.teleop.camera_landmarks = orig_cam
assert len(caught_ec) == 1 and cam_opened == [0] and lk_ec.sim.enabled is False, (caught_ec, cam_opened)
del lk_ec, hc_ec, caught_ec
gc.collect()
assert live_tk_and_app() == []

# 2. OPUS-R42-1: Non-Python (None) previous signal handler + 2nd energized session + stale closure + _DeferSignals(None)
orig_getsig = app_main.signal.getsignal
for sig_num in app_main._TERM_SIGNALS:
    expect_exc = KeyboardInterrupt if sig_num == signal.SIGINT else SystemExit
    # Session 1: host reports None for sig_num
    app_main.signal.getsignal = lambda s, _orig=orig_getsig, _target=sig_num: None if s == _target else _orig(s)
    tk.Tk = _FastQuitTk
    try:
        lk1 = SimLink(clock=ManualClock())
        assert app_main.run_gui(HandClient(lk1), lk1, f"r43-none-s1-{sig_num}") == 0
    finally:
        app_main.signal.getsignal = orig_getsig
        tk.Tk = orig_tk
    h_after = signal.getsignal(sig_num)
    assert getattr(h_after, "_hand1_defer_owner", None) is None, (sig_num, h_after)
    assert not getattr(h_after, "_hand1_gui_sig", False), (sig_num, h_after)
    del lk1
    gc.collect()

    # Session 2: real getsignal, energized hand, real signal 30ms into mainloop must stop hand within <1s
    safety_fired = [False]
    class _Sess2Tk(orig_tk):
        def mainloop(self, n=0, _sig=sig_num, _sf=safety_fired):
            self.after(30, lambda: signal.raise_signal(_sig))
            self.after(1500, lambda: (_sf.__setitem__(0, True), self.quit()))
            return super().mainloop(n)
    tk.Tk = _Sess2Tk
    lk2 = SimLink(clock=ManualClock())
    hc2 = HandClient(lk2)
    hc2.set_pose(K.home_pose())
    hc2.enable()
    caught2 = []
    t0 = time.monotonic()
    try:
        app_main.run_gui(hc2, lk2, f"r43-none-s2-{sig_num}")
    except BaseException as exc:
        caught2.append(exc)
    finally:
        tk.Tk = orig_tk
    elapsed = time.monotonic() - t0
    assert safety_fired == [False] and elapsed < 1.2, (sig_num, safety_fired, elapsed, caught2)
    assert len(caught2) == 1 and isinstance(caught2[0], expect_exc), (sig_num, caught2)
    if expect_exc is SystemExit:
        assert caught2[0].code == 128 + int(sig_num)
    assert lk2.sim.enabled is False
    del lk2, hc2, caught2
    gc.collect()
    assert live_tk_and_app() == []

# Stale _hand1_defer_owner closure (not in _DEFER_STACK) must be treated as dead by run_gui()
stale_got = []
def _stale_record(s, f):
    stale_got.append(s)
_stale_record._hand1_defer_owner = object()
prev_term_st = signal.signal(signal.SIGTERM, _stale_record)
safety_st = [False]
class _StaleTk(orig_tk):
    def mainloop(self, n=0):
        self.after(20, lambda: signal.raise_signal(signal.SIGTERM))
        self.after(1500, lambda: (safety_st.__setitem__(0, True), self.quit()))
        return super().mainloop(n)
tk.Tk = _StaleTk
lk_st = SimLink(clock=ManualClock())
hc_st = HandClient(lk_st)
hc_st.set_pose(K.home_pose())
hc_st.enable()
try:
    app_main.run_gui(hc_st, lk_st, "r43-stale-owner")
finally:
    tk.Tk = orig_tk
    signal.signal(signal.SIGTERM, prev_term_st)
assert safety_st == [False] and lk_st.sim.enabled is False and stale_got == [signal.SIGTERM], (safety_st, stale_got)
del lk_st, hc_st
gc.collect()
assert live_tk_and_app() == []

# Direct _DeferSignals(restore_handlers={SIGTERM: None}) must never leave _record installed
with app_main._DeferSignals(restore_handlers={signal.SIGTERM: None}):
    pass
assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL, signal.getsignal(signal.SIGTERM)

# 3a. M03: Real signal arriving at Misc.mainloop entry (after `if session_sig[0] is None:`) exits via _check_early_sig
for sig_num in app_main._TERM_SIGNALS:
    expect_exc = KeyboardInterrupt if sig_num == signal.SIGINT else SystemExit
    hung = [False]
    class _PreLoopSigTk(orig_tk):
        def mainloop(self, n=0, _sig=sig_num, _h=hung):
            os.kill(os.getpid(), _sig)
            self.after(2000, lambda: (_h.__setitem__(0, True), self.quit()))
            return super().mainloop(n)
    tk.Tk = _PreLoopSigTk
    lk_m03 = SimLink(clock=ManualClock())
    hc_m03 = HandClient(lk_m03)
    hc_m03.set_pose(K.home_pose())
    hc_m03.enable()
    caught_m03 = []
    t0 = time.monotonic()
    try:
        app_main.run_gui(hc_m03, lk_m03, f"r43-m03-{sig_num}")
    except BaseException as exc:
        caught_m03.append(exc)
    finally:
        tk.Tk = orig_tk
    elapsed = time.monotonic() - t0
    assert hung == [False] and elapsed < 1.5, (sig_num, hung, elapsed, caught_m03)
    assert len(caught_m03) == 1 and isinstance(caught_m03[0], expect_exc), (sig_num, caught_m03)
    if expect_exc is SystemExit:
        assert caught_m03[0].code == 128 + int(sig_num)
    assert lk_m03.sim.enabled is False
    del lk_m03, hc_m03, caught_m03
    gc.collect()
    assert live_tk_and_app() == []

# 3b. M15: _DeferSignals.__enter__ POSIX-blocks signals across the handler swap loop
getsig_calls = [0]
m15_masked = []
def _wrap_getsig_m15(s):
    res = orig_getsig(s)
    if s == signal.SIGINT:
        getsig_calls[0] += 1
        if getsig_calls[0] == 2:
            m15_masked.append(signal.SIGINT in signal.pthread_sigmask(signal.SIG_BLOCK, ()))
            signal.raise_signal(signal.SIGINT)
    return res
app_main.signal.getsignal = _wrap_getsig_m15
caught_m15 = []
pending_m15 = []
try:
    try:
        with app_main._DeferSignals() as d_m15:
            app_main.signal.getsignal = orig_getsig
            pending_m15.append(d_m15._pending)
    except KeyboardInterrupt as exc:
        caught_m15.append(exc)
finally:
    app_main.signal.getsignal = orig_getsig
assert m15_masked == [True], m15_masked
assert pending_m15 == [signal.SIGINT], pending_m15
assert len(caught_m15) == 1 and app_main._DEFER_STACK == []

# 3c. M18: Session SIGTERM followed by teardown SIGINT inside _finish_run_gui exits with SystemExit(143), not KI
class _TermThenIntTk(orig_tk):
    def mainloop(self, n=0):
        self.after(10, lambda: os.kill(os.getpid(), signal.SIGTERM))
        return super().mainloop(n)
tk.Tk = _TermThenIntTk
lk_m18 = SimLink(clock=ManualClock())
hc_m18 = HandClient(lk_m18)
hc_m18.set_pose(K.home_pose())
hc_m18.enable()
orig_rsl_m18 = app_main._restore_sys_last
sent_int_m18 = [False]
def _rsl_send_int(pre_last):
    res = orig_rsl_m18(pre_last)
    if not sent_int_m18[0] and app_main._DEFER_STACK:
        sent_int_m18[0] = True
        os.kill(os.getpid(), signal.SIGINT)
    return res
app_main._restore_sys_last = _rsl_send_int
caught_m18 = []
try:
    app_main.run_gui(hc_m18, lk_m18, "r43-m18")
except BaseException as exc:
    caught_m18.append(exc)
finally:
    tk.Tk = orig_tk
    app_main._restore_sys_last = orig_rsl_m18
assert sent_int_m18 == [True] and len(caught_m18) == 1
assert isinstance(caught_m18[0], SystemExit) and caught_m18[0].code == 128 + int(signal.SIGTERM), caught_m18
assert lk_m18.sim.enabled is False and app_main._DEFER_STACK == []
del lk_m18, hc_m18, caught_m18
gc.collect()
assert live_tk_and_app() == []

# 3d. M13: Nested run_gui() inside active _DeferSignals keeps outer._record live in mainloop & defers in-session SIGTERM
in_loop_obs = []
finished_m13 = [False]
class _NestedM13Tk(orig_tk):
    def mainloop(self, n=0):
        in_loop_obs.append(signal.getsignal(signal.SIGTERM))
        self.after(15, lambda: signal.raise_signal(signal.SIGTERM))
        self.after(120, lambda: (finished_m13.__setitem__(0, True), self.quit()))
        return super().mainloop(n)
tk.Tk = _NestedM13Tk
caught_m13 = []
outer_rec_m13 = None
after_h_m13 = None
outer_pend_m13 = None
try:
    try:
        with app_main._DeferSignals() as outer_m13:
            outer_rec_m13 = outer_m13._record_fn
            lk_m13 = SimLink(clock=ManualClock())
            assert app_main.run_gui(HandClient(lk_m13), lk_m13, "r43-m13") == 0
            after_h_m13 = signal.getsignal(signal.SIGTERM)
            outer_pend_m13 = outer_m13._pending
    except SystemExit as exc:
        caught_m13.append(exc)
finally:
    tk.Tk = orig_tk
assert in_loop_obs == [outer_rec_m13], (in_loop_obs, outer_rec_m13)
assert finished_m13 == [True], finished_m13
assert after_h_m13 is outer_rec_m13
assert outer_pend_m13 == signal.SIGTERM
assert len(caught_m13) == 1 and caught_m13[0].code == 128 + int(signal.SIGTERM)
del lk_m13, caught_m13
gc.collect()
assert live_tk_and_app() == []

# 3e. M05: _merge_to_outer immediately re-asserts outer._record if clobbered during nested run_gui()
class _ClobberM05Tk(orig_tk):
    def mainloop(self, n=0):
        signal.signal(signal.SIGTERM, lambda s, f: None)
        self.after(5, self.quit)
        return super().mainloop(n)
tk.Tk = _ClobberM05Tk
caught_m05 = []
after_h_m05 = None
outer_rec_m05 = None
outer_pend_m05 = None
try:
    try:
        with app_main._DeferSignals() as outer_m05:
            outer_rec_m05 = outer_m05._record_fn
            lk_m05 = SimLink(clock=ManualClock())
            assert app_main.run_gui(HandClient(lk_m05), lk_m05, "r43-m05") == 0
            after_h_m05 = signal.getsignal(signal.SIGTERM)
            signal.raise_signal(signal.SIGTERM)
            outer_pend_m05 = outer_m05._pending
    except SystemExit as exc:
        caught_m05.append(exc)
finally:
    tk.Tk = orig_tk
assert after_h_m05 is outer_rec_m05, (after_h_m05, outer_rec_m05)
assert outer_pend_m05 == signal.SIGTERM
assert len(caught_m05) == 1 and caught_m05[0].code == 128 + int(signal.SIGTERM)
del lk_m05, caught_m05
gc.collect()
assert live_tk_and_app() == []

# 3f. NEON-R42-4: _merge_to_outer immediately restores non-outer signal from dead _gui_signal_handler
custom_got = []
def _custom_int_n4(s, f):
    custom_got.append(s)
signal.signal(signal.SIGINT, signal.SIG_IGN)
tk.Tk = _FastQuitTk
try:
    with app_main._DeferSignals() as outer_n4:
        signal.signal(signal.SIGINT, _custom_int_n4)
        lk_n4 = SimLink(clock=ManualClock())
        assert app_main.run_gui(HandClient(lk_n4), lk_n4, "r43-neon4") == 0
        h_in_outer = signal.getsignal(signal.SIGINT)
        assert h_in_outer is _custom_int_n4, h_in_outer
        os.kill(os.getpid(), signal.SIGINT)
        assert custom_got == [signal.SIGINT], custom_got
        assert outer_n4._pending is None
finally:
    tk.Tk = orig_tk
    signal.signal(signal.SIGINT, signal.default_int_handler)
del lk_n4
gc.collect()
assert live_tk_and_app() == []

# 3g. M19: First session signal wins (INT->TERM => KI; TERM->INT => SystemExit(143))
for first_sig, second_sig, expect_exc in (
    (signal.SIGINT, signal.SIGTERM, KeyboardInterrupt),
    (signal.SIGTERM, signal.SIGINT, SystemExit),
):
    class _TwoSigTk(orig_tk):
        def mainloop(self, n=0, _s1=first_sig, _s2=second_sig):
            def _both():
                signal.raise_signal(_s1)
                signal.raise_signal(_s2)
            self.after(5, _both)
            return super().mainloop(n)
    tk.Tk = _TwoSigTk
    lk_m19 = SimLink(clock=ManualClock())
    caught_m19 = []
    try:
        app_main.run_gui(HandClient(lk_m19), lk_m19, f"r43-m19-{first_sig}-{second_sig}")
    except BaseException as exc:
        caught_m19.append(exc)
    finally:
        tk.Tk = orig_tk
    assert len(caught_m19) == 1 and isinstance(caught_m19[0], expect_exc), (first_sig, second_sig, caught_m19)
    del lk_m19, caught_m19
    gc.collect()
    assert live_tk_and_app() == []

# 3h. M27 (KI-only suppression), M28 (link.close() retry), & NEON-R42-7 (single link.close on pre-hw_tried KI)
lk_m27 = SimLink(clock=ManualClock())
hc_m27 = HandClient(lk_m27)
hc_m27.set_pose(K.home_pose())
hc_m27.enable()
orig_stop_27 = hc_m27.stop
s27_cnt = [0]
c27_cnt = [0]
def _stop_se_once():
    s27_cnt[0] += 1
    if s27_cnt[0] == 1:
        raise SystemExit(7)
    return orig_stop_27()
hc_m27.stop = _stop_se_once
lk_m27.close = lambda: c27_cnt.__setitem__(0, c27_cnt[0] + 1)
caught_m27 = []
try:
    app_main._stop_hw_and_close_link(hc_m27, lk_m27, suppress_recovered_ki=True)
except SystemExit as exc:
    caught_m27.append(exc)
assert len(caught_m27) == 1 and caught_m27[0].code == 7 and s27_cnt == [2] and c27_cnt == [1] and lk_m27.sim.enabled is False

# M27 complement: recovered KeyboardInterrupt IS suppressed when suppress_recovered_ki=True
lk_m27k = SimLink(clock=ManualClock())
hc_m27k = HandClient(lk_m27k)
hc_m27k.set_pose(K.home_pose())
hc_m27k.enable()
orig_stop_27k = hc_m27k.stop
s27k_cnt = [0]
def _stop_ki_once():
    s27k_cnt[0] += 1
    if s27k_cnt[0] == 1:
        raise KeyboardInterrupt("recovered_ki")
    return orig_stop_27k()
hc_m27k.stop = _stop_ki_once
app_main._stop_hw_and_close_link(hc_m27k, lk_m27k, suppress_recovered_ki=True)
assert s27k_cnt == [2] and lk_m27k.sim.enabled is False

# M28: link.close() raises KI once -> retried twice
lk_m28 = SimLink(clock=ManualClock())
hc_m28 = HandClient(lk_m28)
c28_cnt = [0]
c28_ok = [False]
def _close_ki_once():
    c28_cnt[0] += 1
    if c28_cnt[0] == 1:
        raise KeyboardInterrupt("ki_close_1")
    c28_ok[0] = True
lk_m28.close = _close_ki_once
caught_m28 = []
try:
    app_main._stop_hw_and_close_link(hc_m28, lk_m28)
except KeyboardInterrupt as exc:
    caught_m28.append(exc)
assert len(caught_m28) == 1 and c28_cnt == [2] and c28_ok == [True], (caught_m28, c28_cnt, c28_ok)

# NEON-R42-7: KI before hw_tried=True in _stop_hw_and_close_link calls link.close() exactly ONCE
shcl_code = app_main._stop_hw_and_close_link.__code__
shcl_src, shcl_s = inspect.getsourcelines(app_main._stop_hw_and_close_link)
shcl_ln = next(shcl_s + i for i, l in enumerate(shcl_src) if "for attempt in range(3):" in l)
fired_n7 = [0]
def _tr_n7(fr, ev, arg):
    if ev == "call":
        return _tr_n7 if fr.f_code is shcl_code else None
    if ev == "line" and fr.f_lineno == shcl_ln and fired_n7[0] == 0:
        fired_n7[0] = 1
        sys.settrace(None)
        raise KeyboardInterrupt("pre_hw_tried")
    return _tr_n7
lk_n7 = SimLink(clock=ManualClock())
hc_n7 = HandClient(lk_n7)
hc_n7.set_pose(K.home_pose())
hc_n7.enable()
orig_stop_n7 = hc_n7.stop
n7_stops = [0]
n7_closes = [0]
hc_n7.stop = lambda: (n7_stops.__setitem__(0, n7_stops[0] + 1), orig_stop_n7())[1]
lk_n7.close = lambda: n7_closes.__setitem__(0, n7_closes[0] + 1)
caught_n7 = []
sys.settrace(_tr_n7)
try:
    app_main._stop_hw_and_close_link(hc_n7, lk_n7)
except KeyboardInterrupt as exc:
    caught_n7.append(exc)
finally:
    sys.settrace(None)
assert fired_n7 == [1] and len(caught_n7) == 1 and n7_stops == [1] and n7_closes == [1] and lk_n7.sim.enabled is False, (
    fired_n7, n7_stops, n7_closes, lk_n7.sim.enabled,
)

# 4a. OPUS-R42-2: Concurrent session SIGTERM + App.close() ValueError prints to stderr & chains __context__
class _SigTermTk(orig_tk):
    def mainloop(self, n=0):
        self.after(5, lambda: signal.raise_signal(signal.SIGTERM))
        return super().mainloop(n)
tk.Tk = _SigTermTk
lk_o2 = SimLink(clock=ManualClock())
hc_o2 = HandClient(lk_o2)
hc_o2.set_pose(K.home_pose())
hc_o2.enable()
orig_stop_o2 = hc_o2.stop
def _stop_boom():
    orig_stop_o2()
    raise ValueError("boom from hc.stop after X")
hc_o2.stop = _stop_boom
err_o2 = io.StringIO()
caught_o2 = []
try:
    with redirect_stderr(err_o2):
        app_main.run_gui(hc_o2, lk_o2, "r43-opus2")
except BaseException as exc:
    caught_o2.append(exc)
finally:
    tk.Tk = orig_tk
assert len(caught_o2) == 1 and isinstance(caught_o2[0], SystemExit) and caught_o2[0].code == 128 + int(signal.SIGTERM), caught_o2
assert isinstance(caught_o2[0].__context__, ValueError) and "boom from hc.stop after X" in str(caught_o2[0].__context__)
assert "boom from hc.stop after X" in err_o2.getvalue(), err_o2.getvalue()
assert lk_o2.sim.enabled is False
del lk_o2, hc_o2, caught_o2
gc.collect()
assert live_tk_and_app() == []

# 4b. M17: Callback SystemExit(7) wins over concurrent session SIGTERM
class _SeAndTermTk(orig_tk):
    def mainloop(self, n=0):
        def _both():
            signal.raise_signal(signal.SIGTERM)
            raise SystemExit(7)
        self.after(5, _both)
        return super().mainloop(n)
tk.Tk = _SeAndTermTk
lk_m17 = SimLink(clock=ManualClock())
caught_m17 = []
try:
    app_main.run_gui(HandClient(lk_m17), lk_m17, "r43-m17")
except SystemExit as exc:
    caught_m17.append(exc)
finally:
    tk.Tk = orig_tk
assert len(caught_m17) == 1 and caught_m17[0].code == 7, caught_m17
del lk_m17, caught_m17
gc.collect()
assert live_tk_and_app() == []

# 4c. OPUS-R42-2 non-raising custom SIGTERM handler + concurrent App.close() ValueError still raises ValueError
custom_o2c = []
prev_t_o2c = signal.signal(signal.SIGTERM, lambda s, f: custom_o2c.append(s))
tk.Tk = _SigTermTk
lk_o2c = SimLink(clock=ManualClock())
hc_o2c = HandClient(lk_o2c)
orig_stop_o2c = hc_o2c.stop
hc_o2c.stop = lambda: (orig_stop_o2c(), (_ for _ in ()).throw(ValueError("boom_custom_handler")))
err_o2c = io.StringIO()
caught_o2c = []
try:
    with redirect_stderr(err_o2c):
        app_main.run_gui(hc_o2c, lk_o2c, "r43-opus2c")
except ValueError as exc:
    caught_o2c.append(exc)
finally:
    tk.Tk = orig_tk
    signal.signal(signal.SIGTERM, prev_t_o2c)
assert custom_o2c == [signal.SIGTERM] and len(caught_o2c) == 1 and "boom_custom_handler" in str(caught_o2c[0])
assert "boom_custom_handler" in err_o2c.getvalue()
del lk_o2c, hc_o2c, caught_o2c
gc.collect()
assert live_tk_and_app() == []
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr and "Fatal Python error" not in res.stderr, res.stderr


def test_r43_destroy_trace_errorincmd_defer_lifecycle_and_serial_close() -> None:
    """NEON-R42-2, NEON-R42-3, NEON-R42-5, NEON-R42-6, CARBON-R42-1, CARBON-R42-3, CARBON-R42-4,
    CARBON-R42-5 & CARBON-R42-6:
    1. NEON-R42-5 & CARBON-R42-1: Tcl ::destroy command-delete trace detaches root.tk and drains
       errorInCmd even after <Destroy> returns 'break' or raises SystemExit(42) (both r.destroy()
       and raw `destroy .`, zero Tcl_AsyncDelete under worker-thread GC); `with app: r.destroy()`
       with caller <Destroy> SystemExit(55) leaves follow-up Tk.mainloop() unpoisoned.
    2. CARBON-R42-3: Button.invoke() with caller <Destroy> SystemExit(55) and r.update()/Button.invoke()
       with App.close() raising SystemExit(77) never poison _tkinter's global errorInCmd slot.
    3. NEON-R42-2: _ensure_defer() replaces deactivated _DeferSignals in st['defer'] after real
       SIGINT during App.__enter__() and after a failed defer.__enter__() in App.close().
    4. NEON-R42-3 & CARBON-R42-4: Nested `with app: with app:` line-1 exit KI + mid-_finish_exit
       alarm preserves outer entry, safe RCE, and sys.last_*; primary body RuntimeError is never
       clobbered by cb_state['interrupted']; line-1 KI on _release_defer during failed App.__init__
       leaves _DEFER_STACK == [] and OS signals intact.
    5. NEON-R42-6: Line-1 KI on run_gui() and App.close() preserves caller's active sys.exc_info()
       frame locals reachable via __context__.
    6. CARBON-R42-6: Single interrupts right at return of root.bind(), _post_destroy register, and
       root.after() in App._init_ui() leave 0 leaked Tcl commands/traces/timers and 0 live Apps.
    7. CARBON-R42-5: SerialLink.close() and SerialLink.__init__() retry ser.close() on KI and only
       latch _closed=True / ser=None once ser.close() completes or raises a serial error."""
    import subprocess
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, inspect, os, signal, sys, threading, time, unittest.mock as mock, serial, tkinter as tk
from app import main as app_main
from app.client import HandClient, ManualClock, SerialLink, SimLink

gc.disable()
orig_tk = tk.Tk
for _sname in ("SIGTERM", "SIGHUP"):
    if hasattr(signal, _sname):
        signal.signal(getattr(signal, _sname), signal.SIG_DFL)

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

def worker_gc():
    th = threading.Thread(target=gc.collect)
    th.start()
    th.join()

def assert_next_mainloop_clean(label):
    r_chk = orig_tk()
    r_chk.after(5, r_chk.quit)
    r_chk.mainloop()
    r_chk.destroy()
    del r_chk

# 1a. CARBON-R42-1 & NEON-R42-5: <Destroy> calling app.close() + 'break' or SystemExit(42) (r.destroy & raw destroy .)
for kind in ("break", "sysexit"):
    for raw in (False, True):
        def _run_case(_k=kind, _raw=raw):
            r = orig_tk()
            r._self_cycle = r
            lk = SimLink(clock=ManualClock())
            app = app_main.App(r, HandClient(lk), lk)
            r.bind("<Destroy>", lambda ev, _r=r, _a=app: _a.close() if ev.widget is _r else None, add="+")
            if _k == "break":
                r.bind("<Destroy>", lambda ev, _r=r: "break" if ev.widget is _r else None, add="+")
            else:
                r.bind("<Destroy>", lambda ev, _r=r: (_ for _ in ()).throw(SystemExit(42)) if ev.widget is _r else None, add="+")
            if _raw:
                r.tk.call("destroy", ".")
            else:
                r.destroy()
            assert not app_main._is_live_tkapp(r.tk), (_k, _raw, "r.tk remained live")
            assert app._owned_root is None, (_k, _raw, app._owned_root)
        _run_case()
        worker_gc()
        assert live_tk_and_app() == [], (kind, raw, live_tk_and_app())
        assert_next_mainloop_clean(f"{kind}-{raw}")
        gc.collect()
        assert live_tk_and_app() == []

# 1b. NEON-R42-5 Probe 13: `with app: r.destroy()` with caller <Destroy> SystemExit(55) never poisons next mainloop
for call_close_in_destroy in (False, True):
    r13 = orig_tk()
    lk13 = SimLink(clock=ManualClock())
    app13 = app_main.App(r13, HandClient(lk13), lk13)
    if call_close_in_destroy:
        r13.bind("<Destroy>", lambda ev, _r=r13, _a=app13: _a.close() if ev.widget is _r else None, add="+")
    r13.bind("<Destroy>", lambda ev, _r=r13: (_ for _ in ()).throw(SystemExit(55)) if ev.widget is _r else None, add="+")
    caught13 = []
    try:
        with app13:
            r13.destroy()
    except SystemExit as exc:
        caught13.append(exc)
    assert not app_main._is_live_tkapp(r13.tk), call_close_in_destroy
    if not call_close_in_destroy:
        assert len(caught13) == 1 and caught13[0].code == 55, caught13
    del app13, r13, lk13, caught13
    worker_gc()
    assert_next_mainloop_clean(f"probe13-{call_close_in_destroy}")
    gc.collect()
    assert live_tk_and_app() == []

# 1c. Toplevel (non-'.' root) fallback trailing bindtag cleans up without disturbing master Tk
m_top = orig_tk()
t_top = tk.Toplevel(m_top)
lk_top = SimLink(clock=ManualClock())
app_top = app_main.App(t_top, HandClient(lk_top), lk_top)
app_top.close()
assert not app_main._is_live_tkapp(t_top.tk) and app_main._is_live_tkapp(m_top.tk)
m_top.destroy()
del app_top, t_top, m_top, lk_top
gc.collect()
assert live_tk_and_app() == []

# 2. CARBON-R42-3: Button.invoke() & r.update() never poison _tkinter's global errorInCmd slot
# Case A: Button.invoke() with caller <Destroy> SystemExit(55)
r_ca = orig_tk()
lk_ca = SimLink(clock=ManualClock())
a_ca = app_main.App(r_ca, HandClient(lk_ca), lk_ca)
r_ca.bind("<Destroy>", lambda ev, _r=r_ca: (_ for _ in ()).throw(SystemExit(55)) if ev.widget is _r else None, add="+")
tk.Button(r_ca, command=a_ca.close).invoke()
del a_ca, r_ca, lk_ca
assert_next_mainloop_clean("carbon3-caseA")
gc.collect()
assert live_tk_and_app() == []

# Case B: r.update() AND Button.invoke() with App.close() raising SystemExit(77)
for trigger_mode in ("update", "invoke"):
    r_cb = orig_tk()
    lk_cb = SimLink(clock=ManualClock())
    lk_cb.close = lambda: (_ for _ in ()).throw(SystemExit(77))
    a_cb = app_main.App(r_cb, HandClient(lk_cb), lk_cb)
    if trigger_mode == "update":
        r_cb.after(1, a_cb.close)
        time.sleep(0.02)
        r_cb.update()
    else:
        tk.Button(r_cb, command=a_cb.close).invoke()
    del a_cb, r_cb, lk_cb
    assert_next_mainloop_clean(f"carbon3-caseB-{trigger_mode}")
    gc.collect()
    assert live_tk_and_app() == []

# 3. NEON-R42-2: _ensure_defer() replaces deactivated _DeferSignals in _finish_failed_enter and _finish_close
# Case 3a: real SIGINT during App.__enter__()
orig_rsr = app_main._restore_safe_rce
obs_3a = []
def _spy_rsr(*a, **kw):
    obs_3a.append((len(app_main._DEFER_STACK), signal.getsignal(signal.SIGINT) is signal.default_int_handler))
    return orig_rsr(*a, **kw)
orig_isr = app_main._install_safe_rce
def _isr_kill(*a, **kw):
    res = orig_isr(*a, **kw)
    os.kill(os.getpid(), signal.SIGINT)
    return res
app_main._restore_safe_rce = _spy_rsr
app_main._install_safe_rce = _isr_kill
r_3a = orig_tk()
lk_3a = SimLink(clock=ManualClock())
caught_3a = []
try:
    with app_main.App(r_3a, HandClient(lk_3a), lk_3a):
        pass
except KeyboardInterrupt as exc:
    caught_3a.append(exc)
finally:
    app_main._restore_safe_rce = orig_rsr
    app_main._install_safe_rce = orig_isr
assert len(caught_3a) == 1 and obs_3a and all(s >= 1 and not is_def for s, is_def in obs_3a), (caught_3a, obs_3a)
assert app_main._DEFER_STACK == []
del r_3a, lk_3a, caught_3a
gc.collect()
assert live_tk_and_app() == []

# Case 3b: defer.__enter__() fails once inside App.close()
orig_de = app_main._DeferSignals.__enter__
de_fails = [0]
def _de_fail_once(self):
    if de_fails[0] == 0:
        de_fails[0] = 1
        raise RuntimeError("defer_enter_boom")
    return orig_de(self)
orig_shl = app_main.App._stop_hardware_and_link
obs_3b = []
def _spy_shl(self, *a, **kw):
    obs_3b.append((len(app_main._DEFER_STACK), signal.getsignal(signal.SIGINT) is signal.default_int_handler))
    return orig_shl(self, *a, **kw)
r_3b = orig_tk()
lk_3b = SimLink(clock=ManualClock())
app_3b = app_main.App(r_3b, HandClient(lk_3b), lk_3b)
app_main._DeferSignals.__enter__ = _de_fail_once
app_main.App._stop_hardware_and_link = _spy_shl
caught_3b = []
try:
    app_3b.close()
except RuntimeError as exc:
    caught_3b.append(exc)
finally:
    app_main._DeferSignals.__enter__ = orig_de
    app_main.App._stop_hardware_and_link = orig_shl
assert len(caught_3b) == 1 and obs_3b == [(1, False)], (caught_3b, obs_3b)
assert app_main._DEFER_STACK == []
del app_3b, r_3b, lk_3b, caught_3b
gc.collect()
assert live_tk_and_app() == []

# 4a. NEON-R42-3 & CARBON-R42-4 P5b: nested `with app: with app:` line-1 KI + mid-_finish_exit alarm keeps outer entry
TOOL = sys.monitoring.PROFILER_ID
sys.monitoring.use_tool_id(TOOL, "r43_mon")
try:
    ex_code = app_main.App.__exit__.__code__
    ex_src, ex_s = inspect.getsourcelines(app_main.App.__exit__)
    ex_l1 = next(ex_s + i for i, l in enumerate(ex_src) if "s: dict" in l)
    fe_code = app_main.App._finish_exit.__code__
    fe_src, fe_s = inspect.getsourcelines(app_main.App._finish_exit)
    fe_ln = next(fe_s + i for i, l in enumerate(fe_src) if 'deliver = not st.get("had_exc")' in l)
    fired_ex = [0]
    fired_fe = [0]
    def _on_line_p5b(code, ln):
        if code is ex_code and ln == ex_l1 and fired_ex[0] == 0:
            fired_ex[0] = 1
            raise KeyboardInterrupt("inner_exit_line1")
    def _on_cret_p5b(code, off, cb, a0):
        if code is fe_code and getattr(cb, "__name__", None) == "get":
            if sys._getframe(1).f_lineno == fe_ln and fired_fe[0] == 0:
                fired_fe[0] = 1
                raise RuntimeError("alarm_mid_finish_exit")
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.LINE, _on_line_p5b)
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.C_RETURN, _on_cret_p5b)
    sys.monitoring.set_local_events(TOOL, ex_code, sys.monitoring.events.LINE)
    sys.monitoring.set_local_events(TOOL, fe_code, sys.monitoring.events.CALL)
    r_p5b = orig_tk()
    orig_rce_5b = lambda e, v, tb: None
    r_p5b.report_callback_exception = orig_rce_5b
    sent_5b = RuntimeError("caller_sentinel_5b")
    sys.last_value = sent_5b
    lk_p5b = SimLink(clock=ManualClock())
    app_p5b = app_main.App(r_p5b, HandClient(lk_p5b), lk_p5b)
    outer_obs = {}
    try:
        with app_p5b:
            outer_entry = app_p5b._enter_stack[0]
            sys.last_value = RuntimeError("clobbered_in_outer")
            try:
                with app_p5b:
                    pass
            except RuntimeError as inner_err:
                outer_obs["inner_err"] = str(inner_err)
            outer_obs["stack_len"] = len(app_p5b._enter_stack)
            outer_obs["outer_present"] = bool(app_p5b._enter_stack and app_p5b._enter_stack[0] is outer_entry)
            outer_obs["rce_safe"] = bool(getattr(r_p5b.report_callback_exception, "_hand1_safe_rce", False))
            outer_obs["last_not_restored"] = sys.last_value is not sent_5b
    finally:
        sys.monitoring.set_local_events(TOOL, ex_code, 0)
        sys.monitoring.set_local_events(TOOL, fe_code, 0)
    assert fired_ex == [1] and fired_fe == [1], (fired_ex, fired_fe)
    assert outer_obs == {
        "inner_err": "alarm_mid_finish_exit",
        "stack_len": 1,
        "outer_present": True,
        "rce_safe": True,
        "last_not_restored": True,
    }, outer_obs
    assert sys.last_value is sent_5b and r_p5b.report_callback_exception is orig_rce_5b and app_p5b._enter_stack == []
    del sys.last_value, r_p5b.report_callback_exception, app_p5b, r_p5b, lk_p5b, outer_entry
    gc.collect()
    assert live_tk_and_app() == []

    # 4b. CARBON-R42-4 P5a: Primary body exception is NOT clobbered by prior cb_state["interrupted"]
    r_p5a = orig_tk()
    lk_p5a = SimLink(clock=ManualClock())
    caught_p5a = []
    try:
        with app_main.App(r_p5a, HandClient(lk_p5a), lk_p5a):
            r_p5a.report_callback_exception(KeyboardInterrupt, KeyboardInterrupt("cb_ki"), None)
            raise RuntimeError("primary_body_error")
    except BaseException as exc:
        caught_p5a.append(exc)
    assert len(caught_p5a) == 1 and isinstance(caught_p5a[0], RuntimeError) and "primary_body_error" in str(caught_p5a[0]), caught_p5a
    del r_p5a, lk_p5a, caught_p5a
    gc.collect()
    assert live_tk_and_app() == []

    # 4c. CARBON-R42-4 P10: Single KI at line 1 of _release_defer during failed App.__init__ never hijacks signals
    class _FailStore:
        def names(self):
            raise RuntimeError("init fail")
    rd_code = app_main._release_defer.__code__
    rd_src, rd_s = inspect.getsourcelines(app_main._release_defer)
    rd_l1 = next(rd_s + i for i, l in enumerate(rd_src) if "blocked:" in l)
    fired_p10 = [0]
    def _on_line_p10(code, ln):
        if code is rd_code and ln == rd_l1 and fired_p10[0] == 0:
            fired_p10[0] = 1
            raise KeyboardInterrupt("ki_release_defer_l1")
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.LINE, _on_line_p10)
    sys.monitoring.set_local_events(TOOL, rd_code, sys.monitoring.events.LINE)
    r_p10 = orig_tk()
    lk_p10 = SimLink(clock=ManualClock())
    try:
        app_main.App(r_p10, HandClient(lk_p10), lk_p10, store=_FailStore())
    except KeyboardInterrupt:
        pass
    finally:
        sys.monitoring.set_local_events(TOOL, rd_code, 0)
    assert fired_p10 == [1]
    assert app_main._DEFER_STACK == [], app_main._DEFER_STACK
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    assert signal.pthread_sigmask(signal.SIG_BLOCK, ()) == set()
    r_p10.destroy()
    del r_p10, lk_p10
    gc.collect()
    assert live_tk_and_app() == []

    # Direct _release_defer(d) line-1 KI also cleans up without caller retry
    d_p10b = app_main._DeferSignals(suppress_delivery=True)
    d_p10b.__enter__()
    fired_p10[0] = 0
    sys.monitoring.set_local_events(TOOL, rd_code, sys.monitoring.events.LINE)
    try:
        app_main._release_defer(d_p10b)
    except KeyboardInterrupt:
        pass
    finally:
        sys.monitoring.set_local_events(TOOL, rd_code, 0)
    assert fired_p10 == [1] and app_main._DEFER_STACK == []
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL

    # 4d. _release_defer POSIX-blocks callable-target signals (SIGINT) during release without delaying SIG_DFL SIGTERM
    rd_mask_obs = []
    d_rm = app_main._DeferSignals(suppress_delivery=True)
    d_rm.__enter__()
    orig_cln = app_main._DeferSignals._cleanup
    def _spy_cln(self, *, deliver):
        if self is d_rm:
            mask = signal.pthread_sigmask(signal.SIG_BLOCK, ())
            rd_mask_obs.append((signal.SIGINT in mask, signal.SIGTERM in mask))
        return orig_cln(self, deliver=deliver)
    app_main._DeferSignals._cleanup = _spy_cln
    st_rm = {"defer": d_rm}
    try:
        app_main._release_defer(d_rm, st_rm)
    finally:
        app_main._DeferSignals._cleanup = orig_cln
    assert rd_mask_obs == [(True, False)], rd_mask_obs
    assert st_rm == {} and app_main._DEFER_STACK == [] and signal.pthread_sigmask(signal.SIG_BLOCK, ()) == set()

    # 5. NEON-R42-6: Line-1 KI on run_gui() & App.close() never wipes caller's active sys.exc_info() locals
    for mode_n6 in ("run_gui", "app_close"):
        fn_n6 = app_main.run_gui if mode_n6 == "run_gui" else app_main.App.close
        c_n6 = fn_n6.__code__
        s_n6, st_n6 = inspect.getsourcelines(fn_n6)
        l1_n6 = next(st_n6 + i for i, l in enumerate(s_n6) if "s: dict" in l)
        fired_n6 = [0]
        def _on_line_n6(code, ln, _c=c_n6, _l=l1_n6, _f=fired_n6):
            if code is _c and ln == _l and _f[0] == 0:
                _f[0] = 1
                raise KeyboardInterrupt("line1_n6")
        sys.monitoring.register_callback(TOOL, sys.monitoring.events.LINE, _on_line_n6)
        sys.monitoring.set_local_events(TOOL, c_n6, sys.monitoring.events.LINE)
        def _raise_caller():
            secret_caller_var = "keep_caller_local"
            raise ValueError("caller_active_exc")
        saved_ve = []
        r_n6 = orig_tk() if mode_n6 == "app_close" else None
        lk_n6 = SimLink(clock=ManualClock())
        a_n6 = app_main.App(r_n6, HandClient(lk_n6), lk_n6) if r_n6 is not None else None
        try:
            try:
                _raise_caller()
            except ValueError as ve:
                saved_ve.append(ve)
                try:
                    if mode_n6 == "run_gui":
                        app_main.run_gui(HandClient(lk_n6), lk_n6, "r43-n6")
                    else:
                        a_n6.close()
                except KeyboardInterrupt:
                    pass
        finally:
            sys.monitoring.set_local_events(TOOL, c_n6, 0)
        assert fired_n6 == [1], mode_n6
        tb_v = saved_ve[0].__traceback__
        while tb_v.tb_next is not None:
            tb_v = tb_v.tb_next
        assert "secret_caller_var" in tb_v.tb_frame.f_locals, (mode_n6, list(tb_v.tb_frame.f_locals.keys()))
        del saved_ve, tb_v, a_n6, r_n6, lk_n6
        gc.collect()
        assert live_tk_and_app() == [], (mode_n6, live_tk_and_app())

    # 6. CARBON-R42-6: Single interrupts right at return of root.bind(), _post_destroy register, and root.after() in _init_ui
    iu_code = app_main.App._init_ui.__code__
    iu_src, iu_s = inspect.getsourcelines(app_main.App._init_ui)
    bind_code = tk.Misc.bind.__code__
    after_code = tk.Misc.after.__code__
    reg_code = tk.Misc._register.__code__
    for label_c6, target_code, caller_needle in (
        ("bind_return", bind_code, 'root.bind("<Destroy>"'),
        ("post_register_return", reg_code, "root._register(_post_destroy"),
        ("after_return", after_code, "root.after(HEARTBEAT_MS, self.tick)"),
    ):
        call_ln = next(iu_s + i for i, l in enumerate(iu_src) if caller_needle in l)
        fired_c6 = [0]
        def _on_pyret_c6(code, off, retval, _tc=target_code, _cln=call_ln, _f=fired_c6):
            if code is _tc and _f[0] == 0:
                fr = sys._getframe(1).f_back
                if fr is not None and fr.f_code is iu_code and fr.f_lineno == _cln:
                    _f[0] = 1
                    raise KeyboardInterrupt(f"c6_{label_c6}")
        sys.monitoring.register_callback(TOOL, sys.monitoring.events.PY_RETURN, _on_pyret_c6)
        sys.monitoring.set_local_events(TOOL, target_code, sys.monitoring.events.PY_RETURN)
        r_c6 = orig_tk()
        cmds_before = set(r_c6.tk.splitlist(r_c6.tk.call("info", "commands")))
        after_before = set(r_c6.tk.splitlist(r_c6.tk.call("after", "info")))
        traces_before = r_c6.tk.call("trace", "info", "command", "::destroy")
        lk_c6 = SimLink(clock=ManualClock())
        try:
            app_main.App(r_c6, HandClient(lk_c6), lk_c6)
        except KeyboardInterrupt:
            pass
        finally:
            sys.monitoring.set_local_events(TOOL, target_code, 0)
        gc.collect()
        cmds_after = set(r_c6.tk.splitlist(r_c6.tk.call("info", "commands")))
        after_after = set(r_c6.tk.splitlist(r_c6.tk.call("after", "info")))
        traces_after = r_c6.tk.call("trace", "info", "command", "::destroy")
        live_apps = [o for o in gc.get_objects() if isinstance(o, app_main.App)]
        assert fired_c6 == [1], label_c6
        assert cmds_after - cmds_before == set(), (label_c6, cmds_after - cmds_before)
        assert after_after - after_before == set(), (label_c6, after_after - after_before)
        assert traces_after == traces_before, (label_c6, traces_after, traces_before)
        assert live_apps == [], (label_c6, live_apps)
        r_c6.destroy()
        del r_c6, lk_c6, live_apps
        gc.collect()
        assert live_tk_and_app() == [], (label_c6, live_tk_and_app())
finally:
    sys.monitoring.free_tool_id(TOOL)

# 7. CARBON-R42-5: SerialLink.close() & SerialLink.__init__() retry ser.close() on KI without prematurely latching _closed
class _FakeOSPort:
    def __init__(self, fail_closes=1):
        self.timeout = 0.05
        self.fd_open = True
        self.close_calls = 0
        self.fail_closes = fail_closes
    def reset_input_buffer(self):
        pass
    def reset_output_buffer(self):
        pass
    def write(self, d):
        return len(d)
    def read_until(self, e=b"\\n", size=None):
        return b"OK X\\r\\n"
    def close(self):
        self.close_calls += 1
        if self.close_calls <= self.fail_closes:
            raise KeyboardInterrupt(f"KI in ser.close #{self.close_calls}")
        self.fd_open = False

# 7a: 1 KI inside ser.close() during App.close() retries and closes OS fd
p1 = _FakeOSPort(fail_closes=1)
with mock.patch.object(serial, "Serial", lambda *a, **k: p1), mock.patch("time.sleep"):
    lk_s1 = SerialLink("/dev/null", timeout_s=0.05)
lk_s1._dirty_tx = False
r_s1 = orig_tk()
a_s1 = app_main.App(r_s1, HandClient(lk_s1), lk_s1)
caught_s1 = []
try:
    a_s1.close()
except KeyboardInterrupt as exc:
    caught_s1.append(exc)
assert len(caught_s1) == 1 and p1.close_calls == 2 and p1.fd_open is False
assert lk_s1._closed is True and a_s1._link_closed is True
del a_s1, r_s1, lk_s1, caught_s1
gc.collect()
assert live_tk_and_app() == []

# 7b: 2 KIs inside SerialLink.close() leaves self.ser retryable so a subsequent close() succeeds
p2 = _FakeOSPort(fail_closes=2)
with mock.patch.object(serial, "Serial", lambda *a, **k: p2), mock.patch("time.sleep"):
    lk_s2 = SerialLink("/dev/null", timeout_s=0.05)
caught_s2 = []
try:
    lk_s2.close()
except KeyboardInterrupt as exc:
    caught_s2.append(exc)
assert len(caught_s2) == 1 and p2.close_calls == 2 and p2.fd_open is True and lk_s2._closed is False and lk_s2.ser is p2
lk_s2.close()
assert p2.close_calls == 3 and p2.fd_open is False and lk_s2._closed is True and lk_s2.ser is None

# 7c: KI during SerialLink.__init__ time.sleep(0.1) + 1 KI inside ser.close() still retries and closes OS fd
p3 = _FakeOSPort(fail_closes=1)
caught_s3 = []
with mock.patch.object(serial, "Serial", lambda *a, **k: p3), mock.patch("time.sleep", side_effect=KeyboardInterrupt("sleep_ki")):
    try:
        SerialLink("/dev/null", timeout_s=0.05)
    except KeyboardInterrupt as exc:
        caught_s3.append(exc)
assert len(caught_s3) == 1 and p3.close_calls == 2 and p3.fd_open is False
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr and "Fatal Python error" not in res.stderr, res.stderr


def test_r44_sigign_tkinit_nested_defer_and_finish_run_gui() -> None:
    """NEON-R43-1, NEON-R43-2, NEON-R43-3, NEON-R43-7 (EX01, EX06, M25), CARBON-R43-1, CARBON-R43-3,
    CARBON-R43-4 (M30), and CARBON-R43-IMP-1:
    1. NEON-R43-1 & CARBON-R43-1: SIG_IGN termination signals (SIGINT/SIGTERM/SIGHUP) are POSIX-blocked
       across Tk.__init__ (TkpInit) and restored to SIG_IGN before unblocking so macOS Tk 9 cannot
       hard-kill (rc=1) or skip hc.stop().
    2. CARBON-R43-IMP-1: None signal handler normalization is deferred until after _import_tk() succeeds,
       so a missing-Tk RuntimeError never overwrites a foreign C signal handler.
    3. NEON-R43-2 & CARBON-R43-3: Nested _DeferSignals actively defers termination signals not covered
       by an enclosing deferrer (including public-API app2.close() inside app1's <Destroy> and 3-level
       nesting), and _finish_run_gui() keeps signals deferred throughout hc.stop()/link.close()/root
       teardown without skipping teardown on signal-restore failure.
    4. NEON-R43-3: _merge_to_outer() replaces dead _gui_signal_handler even when sig_num in outer._saved
       (both normal inner cleanup and failed defer.__enter__() fallback), without clobbering outer._saved.
    5. EX06/M30, EX01, M25: Pin _merge_to_outer failed-restore fallback onto outer._restore, skipping
       root.title() on early signal, and _release_defer retry POSIX SIG_BLOCK."""
    import subprocess
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, inspect, os, signal, sys, tkinter as tk, _tkinter
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink
from cad import kinematics as K

gc.disable()
orig_tk = tk.Tk
orig_create = _tkinter.create
for _sname in ("SIGTERM", "SIGHUP"):
    if hasattr(signal, _sname):
        signal.signal(getattr(signal, _sname), signal.SIG_DFL)

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

class _FastQuitTk(orig_tk):
    def mainloop(self, n=0):
        self.after(5, self.quit)
        return super().mainloop(n)

def assert_next_mainloop_clean():
    r_chk = orig_tk()
    r_chk.after(5, r_chk.quit)
    r_chk.mainloop()
    r_chk.destroy()
    del r_chk

# 1. NEON-R43-1 & CARBON-R43-1: Inherited SIG_IGN across _tkinter.create() (TkpInit) for SIGINT/SIGTERM/SIGHUP
for sig_num in app_main._TERM_SIGNALS:
    prev_h = signal.signal(sig_num, signal.SIG_IGN)
    fired = [0]
    def _wrap_create_ign(*a, _orig=orig_create, _sig=sig_num, _f=fired, **kw):
        res = _orig(*a, **kw)
        if _f[0] == 0:
            _f[0] = 1
            os.kill(os.getpid(), _sig)
        return res
    _tkinter.create = _wrap_create_ign
    tk.Tk = _FastQuitTk
    lk = SimLink(clock=ManualClock())
    hc = HandClient(lk)
    hc.set_pose(K.home_pose())
    hc.enable()
    try:
        rc = app_main.run_gui(hc, lk, f"r44-sigign-{sig_num}")
        after_h = signal.getsignal(sig_num)
    finally:
        _tkinter.create = orig_create
        tk.Tk = orig_tk
        signal.signal(sig_num, prev_h)
    assert rc == 0 and fired == [1], (sig_num, rc, fired)
    assert after_h == signal.SIG_IGN, (sig_num, after_h)
    assert lk.sim.enabled is False, (sig_num, lk.sim.enabled)
    assert signal.pthread_sigmask(signal.SIG_BLOCK, ()) == set(), sig_num
    assert app_main._DEFER_STACK == []
    del lk, hc
    gc.collect()
    assert live_tk_and_app() == [], (sig_num, live_tk_and_app())

# 2. CARBON-R43-IMP-1: Missing Tk (_import_tk failure) must NOT overwrite foreign C (None) signal handler
orig_getsig = app_main.signal.getsignal
orig_sigfn = app_main.signal.signal
orig_import_tk = app_main._import_tk
term_set_calls = []
def _spy_sig_imp1(s, h):
    if s == signal.SIGTERM:
        term_set_calls.append(h)
    return orig_sigfn(s, h)
app_main.signal.getsignal = lambda s: None if s == signal.SIGTERM else orig_getsig(s)
app_main.signal.signal = _spy_sig_imp1
app_main._import_tk = lambda: (_ for _ in ()).throw(RuntimeError("GUI/Tk unavailable"))
lk_imp1 = SimLink(clock=ManualClock())
hc_imp1 = HandClient(lk_imp1)
hc_imp1.set_pose(K.home_pose())
hc_imp1.enable()
caught_imp1 = []
try:
    app_main.run_gui(hc_imp1, lk_imp1, "r44-imp1")
except RuntimeError as exc:
    caught_imp1.append(exc)
finally:
    app_main.signal.getsignal = orig_getsig
    app_main.signal.signal = orig_sigfn
    app_main._import_tk = orig_import_tk
assert len(caught_imp1) == 1 and "GUI/Tk unavailable" in str(caught_imp1[0]), caught_imp1
assert term_set_calls == [], term_set_calls
assert lk_imp1.sim.enabled is False and app_main._DEFER_STACK == []
del lk_imp1, hc_imp1, caught_imp1

# 3a. NEON-R43-2 Probe 1c: Nested _DeferSignals inside outer (SIGTERM was SIG_IGN, then armed to SIG_DFL)
signal.signal(signal.SIGTERM, signal.SIG_IGN)
try:
    with app_main._DeferSignals() as outer_1c:
        assert signal.SIGTERM not in outer_1c._saved
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        r_1c = orig_tk()
        lk_1c = SimLink(clock=ManualClock())
        hc_1c = HandClient(lk_1c)
        hc_1c.set_pose(K.home_pose())
        hc_1c.enable()
        app_1c = app_main.App(r_1c, hc_1c, lk_1c)
        obs_1c = []
        orig_stop_1c = hc_1c.stop
        def _stop_1c():
            obs_1c.append(signal.getsignal(signal.SIGTERM))
            os.kill(os.getpid(), signal.SIGTERM)
            return orig_stop_1c()
        hc_1c.stop = _stop_1c
        caught_1c = []
        try:
            app_1c.close()
        except SystemExit as exc:
            caught_1c.append(exc)
        assert len(obs_1c) == 1 and obs_1c[0] != signal.SIG_DFL, obs_1c
        assert lk_1c.sim.enabled is False
        assert len(caught_1c) == 1 and caught_1c[0].code == 128 + int(signal.SIGTERM), caught_1c
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
        assert app_main._DEFER_STACK == [outer_1c]
        del app_1c, r_1c, lk_1c, hc_1c, caught_1c
finally:
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
assert app_main._DEFER_STACK == []
gc.collect()
assert live_tk_and_app() == []

# 3b. CARBON-R43-3 Pub B (100% public API): app2.close() inside app1 <Destroy> after SIG_IGN -> SIG_DFL
signal.signal(signal.SIGTERM, signal.SIG_IGN)
try:
    r_p1 = orig_tk()
    lk_p1 = SimLink(clock=ManualClock())
    app_p1 = app_main.App(r_p1, HandClient(lk_p1), lk_p1)
    r_p2 = orig_tk()
    lk_p2 = SimLink(clock=ManualClock())
    hc_p2 = HandClient(lk_p2)
    hc_p2.set_pose(K.home_pose())
    hc_p2.enable()
    app_p2 = app_main.App(r_p2, hc_p2, lk_p2)
    orig_stop_p2 = hc_p2.stop
    stop_obs_p2 = []
    def _stop_p2():
        stop_obs_p2.append(signal.getsignal(signal.SIGTERM))
        os.kill(os.getpid(), signal.SIGTERM)
        return orig_stop_p2()
    hc_p2.stop = _stop_p2
    def _on_r1_destroy(ev):
        if ev.widget is r_p1:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            app_p2.close()
    r_p1.bind("<Destroy>", _on_r1_destroy, add="+")
    app_p1.close()
    assert len(stop_obs_p2) == 1 and stop_obs_p2[0] != signal.SIG_DFL, stop_obs_p2
    assert lk_p2.sim.enabled is False
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    assert app_main._DEFER_STACK == []
    del app_p1, r_p1, lk_p1, app_p2, r_p2, lk_p2, hc_p2
finally:
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
assert_next_mainloop_clean()
gc.collect()
assert live_tk_and_app() == []

# 3c. 3-level nesting: outer (SIG_IGN) -> arm SIG_DFL -> mid -> run_gui() never leaks dead mid._record onto outer
signal.signal(signal.SIGTERM, signal.SIG_IGN)
tk.Tk = _FastQuitTk
try:
    with app_main._DeferSignals() as outer_3l:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        with app_main._DeferSignals() as mid_3l:
            lk_3l = SimLink(clock=ManualClock())
            assert app_main.run_gui(HandClient(lk_3l), lk_3l, "r44-3level") == 0
            assert signal.getsignal(signal.SIGTERM) is mid_3l._record_fn
            del lk_3l
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
        assert outer_3l._restore is None
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
finally:
    tk.Tk = orig_tk
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
assert app_main._DEFER_STACK == []
gc.collect()
assert live_tk_and_app() == []

# 4a. NEON-R43-2 Probe 1d & CARBON-R43-3: nested run_gui() with App.__init__ failure keeps SIGTERM deferred in hc.stop()
signal.signal(signal.SIGTERM, signal.SIG_IGN)
orig_app_cls = app_main.App
try:
    with app_main._DeferSignals() as outer_1d:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        lk_1d = SimLink(clock=ManualClock())
        hc_1d = HandClient(lk_1d)
        hc_1d.set_pose(K.home_pose())
        hc_1d.enable()
        orig_stop_1d = hc_1d.stop
        obs_1d = []
        def _stop_1d():
            obs_1d.append(signal.getsignal(signal.SIGTERM))
            os.kill(os.getpid(), signal.SIGTERM)
            return orig_stop_1d()
        hc_1d.stop = _stop_1d
        app_main.App = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("app_init_boom_1d"))
        caught_1d = []
        try:
            app_main.run_gui(hc_1d, lk_1d, "r44-probe1d")
        except RuntimeError as exc:
            caught_1d.append(exc)
        finally:
            app_main.App = orig_app_cls
        assert len(obs_1d) == 1 and obs_1d[0] != signal.SIG_DFL, obs_1d
        assert len(caught_1d) == 1 and "app_init_boom_1d" in str(caught_1d[0]), caught_1d
        assert lk_1d.sim.enabled is False
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
        assert app_main._DEFER_STACK == [outer_1d]
        del lk_1d, hc_1d, caught_1d
finally:
    app_main.App = orig_app_cls
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
assert app_main._DEFER_STACK == []
gc.collect()
assert live_tk_and_app() == []

# 4b. NEON-R43-2 Probe 2b + EX06 / M30: signal-restore failure in _finish_run_gui NEVER skips hc.stop(), AND
# failed non-outer restore merges fallback onto outer._restore so outer restores it on exit!
custom_ex06 = lambda s, f: None
signal.signal(signal.SIGTERM, signal.SIG_IGN)
orig_rsm = app_main._restore_signal_map
tk.Tk = _FastQuitTk
try:
    with app_main._DeferSignals() as outer_2b:
        signal.signal(signal.SIGTERM, custom_ex06)
        lk_2b = SimLink(clock=ManualClock())
        hc_2b = HandClient(lk_2b)
        hc_2b.set_pose(K.home_pose())
        hc_2b.enable()
        fail_rsm = [True]
        def _rsm_fail_inner(tmap):
            if fail_rsm[0]:
                return OSError("simulated signal.signal failure"), dict(tmap)
            return orig_rsm(tmap)
        app_main._restore_signal_map = _rsm_fail_inner
        caught_2b = []
        try:
            app_main.run_gui(hc_2b, lk_2b, "r44-probe2b")
        except OSError as exc:
            caught_2b.append(exc)
        finally:
            fail_rsm[0] = False
            app_main._restore_signal_map = orig_rsm
        assert len(caught_2b) == 1 and "simulated signal.signal failure" in str(caught_2b[0]), caught_2b
        assert lk_2b.sim.enabled is False, "hc.stop() must complete even if signal restore fails"
        assert outer_2b._restore is not None and outer_2b._restore.get(signal.SIGTERM) is custom_ex06, outer_2b._restore
        del lk_2b, hc_2b, caught_2b
    assert signal.getsignal(signal.SIGTERM) is custom_ex06, signal.getsignal(signal.SIGTERM)
finally:
    app_main._restore_signal_map = orig_rsm
    tk.Tk = orig_tk
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
assert app_main._DEFER_STACK == []
gc.collect()
assert live_tk_and_app() == []

# 4c. Complement of EX06 (R44-G13): when SIGTERM IS in outer._saved, inner restore failure must NOT
# clobber outer._restore with inner's custom override; outer restores its own saved SIG_DFL on exit!
custom_g13 = lambda s, f: None
signal.signal(signal.SIGTERM, signal.SIG_DFL)
tk.Tk = _FastQuitTk
try:
    with app_main._DeferSignals() as outer_g13:
        assert signal.SIGTERM in outer_g13._saved
        signal.signal(signal.SIGTERM, custom_g13)
        lk_g13 = SimLink(clock=ManualClock())
        fail_g13 = [True]
        def _rsm_fail_g13(tmap):
            if fail_g13[0]:
                return OSError("fail_g13"), dict(tmap)
            return orig_rsm(tmap)
        app_main._restore_signal_map = _rsm_fail_g13
        caught_g13 = []
        try:
            app_main.run_gui(HandClient(lk_g13), lk_g13, "r44-g13")
        except OSError as exc:
            caught_g13.append(exc)
        finally:
            fail_g13[0] = False
            app_main._restore_signal_map = orig_rsm
        assert len(caught_g13) == 1
        assert outer_g13._restore is None, outer_g13._restore
        del lk_g13, caught_g13
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL, signal.getsignal(signal.SIGTERM)
finally:
    app_main._restore_signal_map = orig_rsm
    tk.Tk = orig_tk
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
assert app_main._DEFER_STACK == []
gc.collect()
assert live_tk_and_app() == []

# 4d. R44-G22: Nested _DeferSignals.__enter__ interrupted mid-swap unblocks POSIX sigmask cleanly in _merge_to_outer
signal.signal(signal.SIGTERM, signal.SIG_IGN)
try:
    with app_main._DeferSignals() as outer_g22:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        orig_sig_g22 = app_main.signal.signal
        fail_g22_cnt = [0]
        def _fail_swap_g22(s, h):
            if s == signal.SIGTERM and fail_g22_cnt[0] == 0:
                fail_g22_cnt[0] = 1
                raise RuntimeError("mid_swap_nested_boom")
            return orig_sig_g22(s, h)
        app_main.signal.signal = _fail_swap_g22
        caught_g22 = []
        try:
            with app_main._DeferSignals():
                pass
        except RuntimeError as exc:
            caught_g22.append(exc)
        finally:
            app_main.signal.signal = orig_sig_g22
        assert len(caught_g22) == 1
        assert signal.pthread_sigmask(signal.SIG_BLOCK, ()) == set()
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
        assert app_main._DEFER_STACK == [outer_g22]
finally:
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
assert app_main._DEFER_STACK == []

# Also verify defer.set_restore() raising in _finish_run_gui() when App.__init__ failed (hand still
# energized entering _finish_run_gui) STILL completes hc.stop(), root destroy, and signal restore!
orig_set_restore = app_main._DeferSignals.set_restore
lk_sr = SimLink(clock=ManualClock())
hc_sr = HandClient(lk_sr)
hc_sr.set_pose(K.home_pose())
hc_sr.enable()
def _sr_boom(self, h):
    raise OSError("set_restore_boom")
app_main.App = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("app_init_boom_sr"))
app_main._DeferSignals.set_restore = _sr_boom
caught_sr = []
try:
    app_main.run_gui(hc_sr, lk_sr, "r44-sr-boom")
except OSError as exc:
    caught_sr.append(exc)
finally:
    app_main.App = orig_app_cls
    app_main._DeferSignals.set_restore = orig_set_restore
assert len(caught_sr) == 1 and "set_restore_boom" in str(caught_sr[0])
assert lk_sr.sim.enabled is False and app_main._DEFER_STACK == []
assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
del lk_sr, hc_sr, caught_sr
gc.collect()
assert live_tk_and_app() == []

# 5a. NEON-R43-3 Probe 11a: Dead _gui_signal_handler replaced even when sig_num in outer._saved, without clobbering outer._saved
got_11a = []
def _custom_11a(s, f):
    got_11a.append(s)
signal.signal(signal.SIGTERM, signal.SIG_DFL)
tk.Tk = _FastQuitTk
try:
    with app_main._DeferSignals() as outer_11a:
        assert signal.SIGTERM in outer_11a._saved
        signal.signal(signal.SIGTERM, _custom_11a)
        lk_11a = SimLink(clock=ManualClock())
        assert app_main.run_gui(HandClient(lk_11a), lk_11a, "r44-11a") == 0
        h_in = signal.getsignal(signal.SIGTERM)
        assert h_in is _custom_11a and not getattr(h_in, "_hand1_gui_sig", False), h_in
        os.kill(os.getpid(), signal.SIGTERM)
        assert got_11a == [signal.SIGTERM], got_11a
        assert outer_11a._pending is None
        del lk_11a
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL, signal.getsignal(signal.SIGTERM)
finally:
    tk.Tk = orig_tk
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
assert app_main._DEFER_STACK == []
gc.collect()
assert live_tk_and_app() == []

# 5b. Failed defer.__enter__() in nested _finish_run_gui() still replaces dead _gui_signal_handler & clobbered outer._record
got_5b = []
def _custom_5b(s, f):
    got_5b.append(s)
class _ClobberIntTk(orig_tk):
    def mainloop(self, n=0):
        signal.signal(signal.SIGINT, lambda s, f: None)
        self.after(5, self.quit)
        return super().mainloop(n)
orig_de_5b = app_main._DeferSignals.__enter__
de_armed_5b = [False]
def _de_fail_finish(self):
    if de_armed_5b[0]:
        de_armed_5b[0] = False
        raise RuntimeError("finish_defer_enter_boom")
    return orig_de_5b(self)
signal.signal(signal.SIGTERM, signal.SIG_DFL)
tk.Tk = _ClobberIntTk
try:
    with app_main._DeferSignals() as outer_5b:
        signal.signal(signal.SIGTERM, _custom_5b)
        orig_frg = app_main._finish_run_gui
        def _arm_on_frg(*a, **kw):
            de_armed_5b[0] = True
            app_main._finish_run_gui = orig_frg
            return orig_frg(*a, **kw)
        app_main._finish_run_gui = _arm_on_frg
        app_main._DeferSignals.__enter__ = _de_fail_finish
        lk_5b = SimLink(clock=ManualClock())
        caught_5b = []
        try:
            app_main.run_gui(HandClient(lk_5b), lk_5b, "r44-5b")
        except RuntimeError as exc:
            caught_5b.append(exc)
        finally:
            app_main._finish_run_gui = orig_frg
            app_main._DeferSignals.__enter__ = orig_de_5b
        assert len(caught_5b) == 1 and "finish_defer_enter_boom" in str(caught_5b[0]), caught_5b
        assert signal.getsignal(signal.SIGTERM) is _custom_5b, signal.getsignal(signal.SIGTERM)
        assert signal.getsignal(signal.SIGINT) is outer_5b._record_fn, signal.getsignal(signal.SIGINT)
        os.kill(os.getpid(), signal.SIGTERM)
        assert got_5b == [signal.SIGTERM], got_5b
        del lk_5b, caught_5b
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
finally:
    app_main._DeferSignals.__enter__ = orig_de_5b
    tk.Tk = orig_tk
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.default_int_handler)
assert app_main._DEFER_STACK == []
gc.collect()
assert live_tk_and_app() == []

# 6a. EX01: Early signal during Tk.__init__ skips root.title(title)
title_calls = []
class _EarlyTitleTk(orig_tk):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        os.kill(os.getpid(), signal.SIGINT)
    def title(self, *a, **kw):
        title_calls.append(a)
        return super().title(*a, **kw)
tk.Tk = _EarlyTitleTk
lk_ex01 = SimLink(clock=ManualClock())
caught_ex01 = []
try:
    app_main.run_gui(HandClient(lk_ex01), lk_ex01, "r44-ex01")
except KeyboardInterrupt as exc:
    caught_ex01.append(exc)
finally:
    tk.Tk = orig_tk
assert len(caught_ex01) == 1 and title_calls == [], (caught_ex01, title_calls)
del lk_ex01, caught_ex01
gc.collect()
assert live_tk_and_app() == []

# 6b. M25: _release_defer except BaseException retry path POSIX-blocks callable-target signals (SIGINT)
TOOL = sys.monitoring.PROFILER_ID
sys.monitoring.use_tool_id(TOOL, "r44_m25")
try:
    rd_code = app_main._release_defer.__code__
    rd_src, rd_s = inspect.getsourcelines(app_main._release_defer)
    rd_l1 = next(rd_s + i for i, l in enumerate(rd_src) if "blocked:" in l)
    fired_m25 = [0]
    def _on_line_m25(code, ln):
        if code is rd_code and ln == rd_l1 and fired_m25[0] == 0:
            fired_m25[0] = 1
            raise KeyboardInterrupt("ki_m25_l1")
    d_m25 = app_main._DeferSignals(suppress_delivery=True)
    d_m25.__enter__()
    retry_mask_obs = []
    orig_cln_m25 = app_main._DeferSignals._cleanup
    def _spy_cln_m25(self, *, deliver):
        if self is d_m25:
            mask = signal.pthread_sigmask(signal.SIG_BLOCK, ())
            retry_mask_obs.append((signal.SIGINT in mask, signal.SIGTERM in mask))
        return orig_cln_m25(self, deliver=deliver)
    app_main._DeferSignals._cleanup = _spy_cln_m25
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.LINE, _on_line_m25)
    sys.monitoring.set_local_events(TOOL, rd_code, sys.monitoring.events.LINE)
    caught_m25 = []
    try:
        app_main._release_defer(d_m25)
    except KeyboardInterrupt as exc:
        caught_m25.append(exc)
    finally:
        sys.monitoring.set_local_events(TOOL, rd_code, 0)
        app_main._DeferSignals._cleanup = orig_cln_m25
    assert fired_m25 == [1] and len(caught_m25) == 1
    assert retry_mask_obs == [(True, False)], retry_mask_obs
    assert app_main._DEFER_STACK == [] and signal.pthread_sigmask(signal.SIG_BLOCK, ()) == set()
finally:
    sys.monitoring.free_tool_id(TOOL)
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr and "Fatal Python error" not in res.stderr, res.stderr


def test_r44_toplevel_destroy_cw_sysexit_and_serial_pins() -> None:
    """NEON-R43-4, NEON-R43-5, NEON-R43-6, NEON-R43-7 (M13, M27, EX03, EX04, EX05), CARBON-R43-2,
    and CARBON-R43-4 (M29):
    1. NEON-R43-5 & CARBON-R43-2: tk.Toplevel / non-'.' roots never crash BaseWidget.destroy() with
       AttributeError (master=_DETACHED_MASTER), and Tcl execution/command traces fire after <Destroy>
       even on 'break', SystemExit(42), parent m.destroy(), and raw `destroy .` without leaking traces,
       *_post_destroy commands, t.tk, or poisoning errorInCmd; unrelated sibling destroy stays a no-op.
    2. M27 & EX03: Single interrupt at _post_destroy registration on Toplevel and fallback non-trace
       roots leaves zero leaks; pre-App <Destroy> calling app.close() + 'break' still clears App tk refs.
    3. NEON-R43-4: App.__enter__() and App.__exit__() suppress SystemExit escaping into CallWrapper
       outside mainloop() (both Button.invoke() and root.update()) without poisoning errorInCmd, while
       preserving non-SystemExit primary exceptions.
    4. CARBON-R43-4 (M13/M29): App.close() finally: suppresses _finish_close() SystemExit inside
       CallWrapper outside mainloop() while re-raising non-SystemExit primary close_exc (RuntimeError
       or KeyboardInterrupt) rather than swallowing it via `finally: return`.
    5. NEON-R43-6, EX04, EX05: SerialLink._close_ser_best_effort() retries on pre-loop line-1 KI;
       SerialLink.close() latches _closed=True / ser=None in finally even on post-close KI, propagates
       non-serial Exception leaving ser retryable, and chains __cause__ on serial errors."""
    import subprocess
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, inspect, os, signal, sys, threading, time, unittest.mock as mock, serial, tkinter as tk
from app import main as app_main
from app.client import HandClient, LinkError, ManualClock, SerialLink, SimLink
from cad import kinematics as K

gc.disable()
orig_tk = tk.Tk
for _sname in ("SIGTERM", "SIGHUP"):
    if hasattr(signal, _sname):
        signal.signal(getattr(signal, _sname), signal.SIG_DFL)

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

def worker_gc():
    th = threading.Thread(target=gc.collect)
    th.start()
    th.join()

def assert_next_mainloop_clean():
    r_chk = orig_tk()
    r_chk.after(5, r_chk.quit)
    r_chk.mainloop()
    r_chk.destroy()
    del r_chk

# 1a & 1b. NEON-R43-5 & CARBON-R43-2: tk.Toplevel with <Destroy> calling app.close() across
# {normal, break, sysexit} x {t_destroy, raw_t, m_destroy, raw_dot}
for mode in ("t_destroy", "raw_t", "m_destroy", "raw_dot"):
    for kind in ("normal", "break", "sysexit"):
        def _run_top_case(_m=mode, _k=kind):
            m = orig_tk()
            t = tk.Toplevel(m)
            t._self_cycle = t
            t_name = t._name
            lk = SimLink(clock=ManualClock())
            app = app_main.App(t, HandClient(lk), lk)
            t.bind("<Destroy>", lambda ev, _t=t, _a=app: _a.close() if ev.widget is _t else None, add="+")
            if _k == "break":
                t.bind("<Destroy>", lambda ev, _t=t: "break" if ev.widget is _t else None, add="+")
            elif _k == "sysexit":
                t.bind("<Destroy>", lambda ev, _t=t: (_ for _ in ()).throw(SystemExit(42)) if ev.widget is _t else None, add="+")
            if _m == "t_destroy":
                t.destroy()
            elif _m == "raw_t":
                m.tk.call("destroy", t._w)
            elif _m == "m_destroy":
                m.destroy()
            else:
                m.tk.call("destroy", ".")
            assert not app_main._is_live_tkapp(t.tk), (_m, _k, "t.tk remained live")
            assert t.master is app_main._DETACHED_MASTER and not bool(t.master), (_m, _k, t.master)
            assert app._owned_root is None, (_m, _k, app._owned_root)
            if _m in ("t_destroy", "raw_t"):
                assert t_name not in m.children, (_m, _k, m.children)
                assert app_main._is_live_tkapp(m.tk), (_m, _k)
                assert m.tk.call("info", "commands", "*_post_destroy") == "", (_m, _k)
                assert m.tk.call("trace", "info", "execution", "::destroy") == "", (_m, _k)
                assert m.tk.call("trace", "info", "command", "::destroy") == "", (_m, _k)
                m.after(5, m.quit)
                m.mainloop()
                m.destroy()
            elif _m == "raw_dot":
                return m
            return None
        leftover_m = _run_top_case()
        worker_gc()
        if mode == "raw_dot":
            # Raw `destroy .` leaves caller-owned parent `m` alive (its own exit/tkerror commands),
            # while Toplevel `t`, `App`, and all owned widgets/vars must already be 100% collected.
            assert live_tk_and_app() == ["Tk"], (mode, kind, live_tk_and_app())
            tk.Misc.destroy(leftover_m)
            tk._default_root = None
            leftover_m = None
            gc.collect()
        assert live_tk_and_app() == [], (mode, kind, live_tk_and_app())
        assert_next_mainloop_clean()
        gc.collect()
        assert live_tk_and_app() == []

# 1c. Sibling destroy is a no-op + two concurrent Toplevel Apps under one Tk master
m_sib = orig_tk()
t1 = tk.Toplevel(m_sib)
t2 = tk.Toplevel(m_sib)
sib = tk.Label(m_sib, text="sib")
lk1 = SimLink(clock=ManualClock())
lk2 = SimLink(clock=ManualClock())
app1 = app_main.App(t1, HandClient(lk1), lk1)
app2 = app_main.App(t2, HandClient(lk2), lk2)
t1.bind("<Destroy>", lambda ev: (app1.close(), "break")[1] if ev.widget is t1 else None, add="+")
t2.bind("<Destroy>", lambda ev: (app2.close(), (_ for _ in ()).throw(SystemExit(42))) if ev.widget is t2 else None, add="+")
sib.destroy()
assert app1._post_destroy_cmd is not None and app2._post_destroy_cmd is not None
assert app_main._is_live_tkapp(t1.tk) and app_main._is_live_tkapp(t2.tk)
t1.destroy()
assert not app_main._is_live_tkapp(t1.tk) and app_main._is_live_tkapp(t2.tk)
assert app2._post_destroy_cmd is not None
t2.destroy()
assert not app_main._is_live_tkapp(t2.tk)
assert m_sib.tk.call("info", "commands", "*_post_destroy") == ""
assert m_sib.tk.call("trace", "info", "execution", "::destroy") == ""
assert m_sib.tk.call("trace", "info", "command", "::destroy") == ""
m_sib.after(5, m_sib.quit)
m_sib.mainloop()
m_sib.destroy()
del app1, app2, t1, t2, sib, m_sib, lk1, lk2
worker_gc()
assert live_tk_and_app() == []

# 2a. EX03: Pre-App <Destroy> calling app.close() + 'break' still clears App tk refs on both Tk and Toplevel
for use_top in (False, True):
    def _run_ex03(_ut=use_top):
        m_ex03 = orig_tk()
        r_ex03 = tk.Toplevel(m_ex03) if _ut else m_ex03
        box_ex03 = [None]
        def _pre_destroy_ex03(ev, _r=r_ex03, _b=box_ex03):
            if ev.widget is _r and _b[0] is not None:
                _b[0].close()
                return "break"
        r_ex03.bind("<Destroy>", _pre_destroy_ex03, add="+")
        lk_ex03 = SimLink(clock=ManualClock())
        app_ex03 = app_main.App(r_ex03, HandClient(lk_ex03), lk_ex03)
        box_ex03[0] = app_ex03
        r_ex03.destroy()
        assert app_ex03.root is None and app_ex03.vars == {} and app_ex03._owned_vars == [], (_ut, app_ex03.root, app_ex03.vars)
        assert app_ex03.canvas is None and app_ex03._owned_root is None
        assert not app_main._is_live_tkapp(r_ex03.tk)
        if _ut:
            m_ex03.destroy()
    _run_ex03()
    worker_gc()
    assert live_tk_and_app() == [], (use_top, live_tk_and_app())

# 2b. M27: Interrupt right at _register / bind_class return on Toplevel & fallback non-trace root leaves 0 leaks
TOOL = sys.monitoring.PROFILER_ID
sys.monitoring.use_tool_id(TOOL, "r44_mon")
try:
    iu_code = app_main.App._init_ui.__code__
    iu_src, iu_s = inspect.getsourcelines(app_main.App._init_ui)
    reg_code = tk.Misc._register.__code__
    bc_code = tk.Misc.bind_class.__code__
    reg_ln = next(iu_s + i for i, l in enumerate(iu_src) if "root._register(_post_destroy" in l)
    bc_ln = next(iu_s + i for i, l in enumerate(iu_src) if 'root.bind_class(post_tag, "<Destroy>"' in l)

    # Toplevel interrupt right after root._register(_post_destroy, ...)
    fired_top_reg = [0]
    def _on_pyret_top(code, off, retval):
        if code is reg_code and fired_top_reg[0] == 0:
            fr = sys._getframe(1).f_back
            if fr is not None and fr.f_code is iu_code and fr.f_lineno == reg_ln:
                fired_top_reg[0] = 1
                raise KeyboardInterrupt("top_reg_ki")
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.PY_RETURN, _on_pyret_top)
    sys.monitoring.set_local_events(TOOL, reg_code, sys.monitoring.events.PY_RETURN)
    m_tr = orig_tk()
    t_tr = tk.Toplevel(m_tr)
    cmds_b = set(m_tr.tk.splitlist(m_tr.tk.call("info", "commands")))
    lk_tr = SimLink(clock=ManualClock())
    try:
        app_main.App(t_tr, HandClient(lk_tr), lk_tr)
    except KeyboardInterrupt:
        pass
    finally:
        sys.monitoring.set_local_events(TOOL, reg_code, 0)
    gc.collect()
    assert fired_top_reg == [1]
    assert set(m_tr.tk.splitlist(m_tr.tk.call("info", "commands"))) - cmds_b == set()
    assert m_tr.tk.call("trace", "info", "execution", "::destroy") == ""
    assert m_tr.tk.call("trace", "info", "command", "::destroy") == ""
    m_tr.destroy()
    del t_tr, m_tr, lk_tr
    gc.collect()
    assert live_tk_and_app() == []

    # Fallback bind_class path (when ::destroy is absent in Tcl) interrupt right after bind_class returns (M27)
    fired_bc = [0]
    def _on_pyret_bc(code, off, retval):
        if code is bc_code and fired_bc[0] == 0:
            fr = sys._getframe(1).f_back
            if fr is not None and fr.f_code is iu_code and fr.f_lineno == bc_ln:
                fired_bc[0] = 1
                raise KeyboardInterrupt("bc_ki_m27")
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.PY_RETURN, _on_pyret_bc)
    sys.monitoring.set_local_events(TOOL, bc_code, sys.monitoring.events.PY_RETURN)
    m_bc = orig_tk()
    t_bc = tk.Toplevel(m_bc)
    m_bc.tk.call("rename", "::destroy", "::_hand1_tmp_destroy")
    cmds_bc_b = set(m_bc.tk.splitlist(m_bc.tk.call("info", "commands")))
    lk_bc = SimLink(clock=ManualClock())
    try:
        app_main.App(t_bc, HandClient(lk_bc), lk_bc)
    except KeyboardInterrupt:
        pass
    finally:
        sys.monitoring.set_local_events(TOOL, bc_code, 0)
        m_bc.tk.call("rename", "::_hand1_tmp_destroy", "::destroy")
    gc.collect()
    assert fired_bc == [1]
    assert set(m_bc.tk.splitlist(m_bc.tk.call("info", "commands"))) - cmds_bc_b - {"::destroy", "destroy"} == set()
    m_bc.destroy()
    del t_bc, m_bc, lk_bc
    gc.collect()
    assert live_tk_and_app() == []

    # 3. NEON-R43-4: App.__enter__() & App.__exit__() under SIGTERM inside Button.invoke() and root.update()
    for phase in ("enter", "exit"):
        for trigger in ("invoke", "update"):
            r_n4 = orig_tk()
            lk_n4 = SimLink(clock=ManualClock())
            hc_n4 = HandClient(lk_n4)
            hc_n4.set_pose(K.home_pose())
            hc_n4.enable()
            app_n4 = app_main.App(r_n4, hc_n4, lk_n4)
            orig_isr = app_main._install_safe_rce
            orig_stop_n4 = hc_n4.stop
            sig_sent = [0]
            if phase == "enter":
                def _isr_term(*a, _o=orig_isr, _ss=sig_sent, **kw):
                    res = _o(*a, **kw)
                    if _ss[0] == 0:
                        _ss[0] = 1
                        os.kill(os.getpid(), signal.SIGTERM)
                    return res
                app_main._install_safe_rce = _isr_term
            else:
                def _stop_term(_o=orig_stop_n4, _ss=sig_sent):
                    if _ss[0] == 0:
                        _ss[0] = 1
                        os.kill(os.getpid(), signal.SIGTERM)
                    return _o()
                hc_n4.stop = _stop_term
            def _cb_n4(_a=app_n4):
                with _a:
                    pass
            try:
                if trigger == "invoke":
                    tk.Button(r_n4, command=_cb_n4).invoke()
                else:
                    r_n4.after(1, _cb_n4)
                    time.sleep(0.02)
                    r_n4.update()
            finally:
                app_main._install_safe_rce = orig_isr
            assert sig_sent == [1], (phase, trigger)
            assert lk_n4.sim.enabled is False, (phase, trigger)
            assert app_n4._enter_stack == [] and app_main._DEFER_STACK == [], (phase, trigger)
            del _cb_n4, app_n4, r_n4, lk_n4, hc_n4
            assert_next_mainloop_clean()
            gc.collect()
            assert live_tk_and_app() == [], (phase, trigger, live_tk_and_app())

    # App.__enter__() & App.__exit__() preserve non-SystemExit primary exc when cleanup raises SystemExit inside invoke()
    for method_name in ("enter", "exit"):
        def _run_primary(_mn=method_name):
            r_pr = orig_tk()
            lk_pr = SimLink(clock=ManualClock())
            app_pr = app_main.App(r_pr, HandClient(lk_pr), lk_pr)
            cb_errs = []
            if _mn == "enter":
                orig_isr_p = app_main._install_safe_rce
                orig_ffe = app_main.App._finish_failed_enter
                app_main._install_safe_rce = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("enter_primary_err"))
                def _ffe_se(self, d, exc):
                    orig_ffe(self, d, exc)
                    raise SystemExit(99)
                app_main.App._finish_failed_enter = _ffe_se
                def _cb_pr():
                    try:
                        app_pr.__enter__()
                    except BaseException as e:
                        cb_errs.append(e)
                try:
                    tk.Button(r_pr, command=_cb_pr).invoke()
                finally:
                    app_main._install_safe_rce = orig_isr_p
                    app_main.App._finish_failed_enter = orig_ffe
                assert len(cb_errs) == 1 and isinstance(cb_errs[0], RuntimeError) and "enter_primary_err" in str(cb_errs[0]), cb_errs
            else:
                orig_fe = app_main.App._finish_exit
                orig_cls_pr = app_pr.close
                app_pr.close = lambda: (orig_cls_pr(), (_ for _ in ()).throw(RuntimeError("exit_primary_err")))
                def _fe_se(self, st, exc, tb):
                    orig_fe(self, st, exc, tb)
                    raise SystemExit(99)
                app_main.App._finish_exit = _fe_se
                def _cb_pr():
                    try:
                        with app_pr:
                            pass
                    except BaseException as e:
                        cb_errs.append(e)
                try:
                    tk.Button(r_pr, command=_cb_pr).invoke()
                finally:
                    app_main.App._finish_exit = orig_fe
                assert len(cb_errs) == 1 and isinstance(cb_errs[0], RuntimeError) and "exit_primary_err" in str(cb_errs[0]), cb_errs
        _run_primary()
        assert_next_mainloop_clean()
        gc.collect()
        assert live_tk_and_app() == [], (method_name, live_tk_and_app())

    # R44-G16 & R44-G17: SystemExit from both __enter__ and _finish_failed_enter, and SystemExit from __exit__ body
    def _run_se_cw_edges():
        # __enter__ exc=SystemExit(77) AND _finish_failed_enter exc2=SystemExit(99) inside invoke()
        r_e1 = orig_tk()
        lk_e1 = SimLink(clock=ManualClock())
        app_e1 = app_main.App(r_e1, HandClient(lk_e1), lk_e1)
        orig_isr_e1 = app_main._install_safe_rce
        orig_ffe_e1 = app_main.App._finish_failed_enter
        app_main._install_safe_rce = lambda *a, **kw: (_ for _ in ()).throw(SystemExit(77))
        def _ffe_e1(self, d, exc):
            orig_ffe_e1(self, d, exc)
            raise SystemExit(99)
        app_main.App._finish_failed_enter = _ffe_e1
        try:
            tk.Button(r_e1, command=app_e1.__enter__).invoke()
        finally:
            app_main._install_safe_rce = orig_isr_e1
            app_main.App._finish_failed_enter = orig_ffe_e1
        # __exit__ body (overridden app.close) raises SystemExit(88) inside invoke()
        r_e2 = orig_tk()
        lk_e2 = SimLink(clock=ManualClock())
        app_e2 = app_main.App(r_e2, HandClient(lk_e2), lk_e2)
        orig_cls_e2 = app_e2.close
        app_e2.close = lambda: (orig_cls_e2(), (_ for _ in ()).throw(SystemExit(88)))
        def _cb_e2():
            with app_e2:
                pass
        tk.Button(r_e2, command=_cb_e2).invoke()
    _run_se_cw_edges()
    assert_next_mainloop_clean()
    gc.collect()
    assert live_tk_and_app() == []

    # 4a. M13 / M29: App.close() suppresses SystemExit raised by _finish_close() inside invoke() & update()
    for trigger_m13 in ("invoke", "update"):
        r_m13 = orig_tk()
        lk_m13 = SimLink(clock=ManualClock())
        hc_m13 = HandClient(lk_m13)
        hc_m13.set_pose(K.home_pose())
        hc_m13.enable()
        orig_stop_m13 = hc_m13.stop
        m13_sent = [0]
        def _stop_m13(_o=orig_stop_m13, _s=m13_sent):
            if _s[0] == 0:
                _s[0] = 1
                os.kill(os.getpid(), signal.SIGTERM)
            return _o()
        hc_m13.stop = _stop_m13
        a_m13 = app_main.App(r_m13, hc_m13, lk_m13)
        if trigger_m13 == "invoke":
            tk.Button(r_m13, command=a_m13.close).invoke()
        else:
            r_m13.after(1, a_m13.close)
            time.sleep(0.02)
            r_m13.update()
        assert m13_sent == [1] and lk_m13.sim.enabled is False and app_main._DEFER_STACK == []
        del _stop_m13, a_m13, r_m13, lk_m13, hc_m13
        assert_next_mainloop_clean()
        gc.collect()
        assert live_tk_and_app() == []

    # 4b. CARBON-R43-4: App.close() finally: must NOT swallow non-SystemExit primary close_exc when _finish_close raises SystemExit
    for primary_cls, primary_msg in (
        (RuntimeError, "primary_link_close_bug"),
        (KeyboardInterrupt, "primary_ki_close_bug"),
    ):
        r_m29 = orig_tk()
        lk_m29 = SimLink(clock=ManualClock())
        lk_m29.close = lambda _c=primary_cls, _m=primary_msg: (_ for _ in ()).throw(_c(_m))
        a_m29 = app_main.App(r_m29, HandClient(lk_m29), lk_m29)
        orig_fc = app_main.App._finish_close
        def _fc_se(self, st):
            orig_fc(self, st)
            raise SystemExit(99)
        app_main.App._finish_close = _fc_se
        cb_errs_29 = []
        def _cb_m29():
            try:
                a_m29.close()
            except BaseException as e:
                cb_errs_29.append(e)
        try:
            tk.Button(r_m29, command=_cb_m29).invoke()
        finally:
            app_main.App._finish_close = orig_fc
        assert len(cb_errs_29) == 1 and isinstance(cb_errs_29[0], primary_cls) and primary_msg in str(cb_errs_29[0]), cb_errs_29
        del _cb_m29, a_m29, r_m29, lk_m29, cb_errs_29
        assert_next_mainloop_clean()
        gc.collect()
        assert live_tk_and_app() == []

    # 5. NEON-R43-6, EX04, EX05: SerialLink._close_ser_best_effort() & SerialLink.close()
    class _FakeOSPort:
        def __init__(self, close_exc=None):
            self.timeout = 0.05
            self.fd_open = True
            self.close_calls = 0
            self.close_exc = close_exc
        def reset_input_buffer(self):
            pass
        def reset_output_buffer(self):
            pass
        def close(self):
            self.close_calls += 1
            if self.close_exc is not None:
                exc = self.close_exc
                self.close_exc = None
                raise exc
            self.fd_open = False

    # 5a. Probe 7a: Pre-loop line-1 KI on _close_ser_best_effort() still closes OS fd
    cbe_code = SerialLink._close_ser_best_effort.__code__
    cbe_src, cbe_s = inspect.getsourcelines(SerialLink._close_ser_best_effort)
    cbe_l1 = next(cbe_s + i for i, l in enumerate(cbe_src) if "ser = self.ser" in l)
    fired_7a = [0]
    def _on_line_7a(code, ln):
        if code is cbe_code and ln == cbe_l1 and fired_7a[0] == 0:
            fired_7a[0] = 1
            raise KeyboardInterrupt("ki_7a_l1")
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.LINE, _on_line_7a)
    sys.monitoring.set_local_events(TOOL, cbe_code, sys.monitoring.events.LINE)
    p7a = _FakeOSPort()
    caught_7a = []
    with mock.patch.object(serial, "Serial", lambda *a, **k: p7a), mock.patch("time.sleep", side_effect=OSError("sleep_err")):
        try:
            SerialLink("/dev/null", timeout_s=0.05)
        except KeyboardInterrupt as exc:
            caught_7a.append(exc)
        finally:
            sys.monitoring.set_local_events(TOOL, cbe_code, 0)
    assert fired_7a == [1] and len(caught_7a) == 1 and p7a.close_calls == 1 and p7a.fd_open is False, (
        fired_7a, caught_7a, p7a.close_calls, p7a.fd_open,
    )

    # 5a2. R44-G20: KI right at `if closed:` after ser.close() succeeded inside _close_ser_best_effort()
    # still latches _closed=True and ser=None without calling ser.close() a second time
    cbe_cl_ln = next(cbe_s + i for i, l in enumerate(cbe_src) if "if closed:" in l)
    fired_g20 = [0]
    def _on_line_g20(code, ln):
        if code is cbe_code and ln == cbe_cl_ln and fired_g20[0] == 0:
            fired_g20[0] = 1
            raise KeyboardInterrupt("ki_g20_post_close")
    p_g20 = _FakeOSPort()
    with mock.patch.object(serial, "Serial", lambda *a, **k: p_g20), mock.patch("time.sleep"):
        lk_g20 = SerialLink("/dev/null", timeout_s=0.05)
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.LINE, _on_line_g20)
    sys.monitoring.set_local_events(TOOL, cbe_code, sys.monitoring.events.LINE)
    caught_g20 = []
    try:
        lk_g20._close_ser_best_effort()
    except KeyboardInterrupt as exc:
        caught_g20.append(exc)
    finally:
        sys.monitoring.set_local_events(TOOL, cbe_code, 0)
    assert fired_g20 == [1] and len(caught_g20) == 1 and p_g20.close_calls == 1 and p_g20.fd_open is False, (
        fired_g20, caught_g20, p_g20.close_calls,
    )
    assert lk_g20._closed is True and lk_g20.ser is None, (lk_g20._closed, lk_g20.ser)

    # 5b. Probe 7b: KI right at `if closed:` after ser.close() succeeded still latches _closed=True and ser=None
    sc_code = SerialLink.close.__code__
    sc_src, sc_s = inspect.getsourcelines(SerialLink.close)
    sc_cl_ln = next(sc_s + i for i, l in enumerate(sc_src) if "if closed:" in l)
    fired_7b = [0]
    def _on_line_7b(code, ln):
        if code is sc_code and ln == sc_cl_ln and fired_7b[0] == 0:
            fired_7b[0] = 1
            raise KeyboardInterrupt("ki_7b_post_close")
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.LINE, _on_line_7b)
    sys.monitoring.set_local_events(TOOL, sc_code, sys.monitoring.events.LINE)
    p7b = _FakeOSPort()
    with mock.patch.object(serial, "Serial", lambda *a, **k: p7b), mock.patch("time.sleep"):
        lk_7b = SerialLink("/dev/null", timeout_s=0.05)
    caught_7b = []
    try:
        lk_7b.close()
    except KeyboardInterrupt as exc:
        caught_7b.append(exc)
    finally:
        sys.monitoring.set_local_events(TOOL, sc_code, 0)
    assert fired_7b == [1] and len(caught_7b) == 1
    assert p7b.fd_open is False and lk_7b._closed is True and lk_7b.ser is None, (
        p7b.fd_open, lk_7b._closed, lk_7b.ser,
    )

    # 5c. EX04: Non-serial Exception in SerialLink.close() propagates without retry & leaves ser retryable
    p_ex04 = _FakeOSPort(close_exc=RuntimeError("driver_bug_ex04"))
    with mock.patch.object(serial, "Serial", lambda *a, **k: p_ex04), mock.patch("time.sleep"):
        lk_ex04 = SerialLink("/dev/null", timeout_s=0.05)
    caught_ex04 = []
    try:
        lk_ex04.close()
    except RuntimeError as exc:
        caught_ex04.append(exc)
    assert len(caught_ex04) == 1 and "driver_bug_ex04" in str(caught_ex04[0])
    assert p_ex04.close_calls == 1 and p_ex04.fd_open is True and lk_ex04._closed is False and lk_ex04.ser is p_ex04
    lk_ex04.close()
    assert p_ex04.close_calls == 2 and p_ex04.fd_open is False and lk_ex04._closed is True and lk_ex04.ser is None

    # 5d. EX05: serial_errors in SerialLink.close() chains __cause__ onto LinkError and latches _closed/ser
    orig_oserr = OSError("usb_unplugged_ex05")
    p_ex05 = _FakeOSPort(close_exc=orig_oserr)
    with mock.patch.object(serial, "Serial", lambda *a, **k: p_ex05), mock.patch("time.sleep"):
        lk_ex05 = SerialLink("/dev/null", timeout_s=0.05)
    caught_ex05 = []
    try:
        lk_ex05.close()
    except LinkError as exc:
        caught_ex05.append(exc)
    assert len(caught_ex05) == 1 and caught_ex05[0].__cause__ is orig_oserr, caught_ex05
    assert lk_ex05._closed is True and lk_ex05.ser is None
finally:
    sys.monitoring.free_tool_id(TOOL)
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)


def test_r45_defer_signals_reassert_and_noweakref_pins() -> None:
    """NEON-R44-1 (P1a/P1b/P1c), NEON-R44-8 (P8), and NEON-R44-9 (P7):
    1. _DeferSignals._merge_to_outer() never clobbers outer._saved with SIG_IGN (P1a), never
       pollutes unowned outer._restore (P1b), immediately restores inner signal changes when
       nested code sets SIG_IGN (P1c), routes 3-level nested restore overrides to the exact
       active owner holding _record, and is a no-op off the main thread.
    2. _reassert_gui_signals() continues re-asserting every remaining signal when one signal
       fails before re-raising the first exception (P8).
    3. _run_gui_body() and App._init_ui() guard weakref.ref(root) consistently for slotted
       non-weakrefable Tk doubles (P7)."""
    import subprocess
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, os, signal, threading, tkinter as tk
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink
from cad import kinematics as K

gc.disable()
orig_tk = tk.Tk
for _sname in ("SIGTERM", "SIGHUP"):
    if hasattr(signal, _sname):
        signal.signal(getattr(signal, _sname), signal.SIG_DFL)

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

class _FastQuitTk(orig_tk):
    def mainloop(self, n=0):
        self.after(5, self.quit)
        return super().mainloop(n)

# 1a. NEON-R44-1 P1a: Public API outer-saved SIG_DFL must NOT be clobbered to SIG_IGN
#     when <Destroy> sets SIGTERM=SIG_IGN and calls run_gui() inside app1.close().
signal.signal(signal.SIGTERM, signal.SIG_DFL)
tk.Tk = _FastQuitTk
try:
    r1 = orig_tk()
    lk1 = SimLink(clock=ManualClock())
    app1 = app_main.App(r1, HandClient(lk1), lk1)
    def _on_r1_destroy(ev):
        if ev.widget is r1:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            lk_in = SimLink(clock=ManualClock())
            assert app_main.run_gui(HandClient(lk_in), lk_in, "r45-p1a-inner") == 0
            assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
    r1.bind("<Destroy>", _on_r1_destroy, add="+")
    app1.close()
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL, signal.getsignal(signal.SIGTERM)
    del app1, r1, lk1
finally:
    tk.Tk = orig_tk
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
assert app_main._DEFER_STACK == []
gc.collect()
assert live_tk_and_app() == []

# 1b. NEON-R44-1 P1b: Unowned outer._restore must NOT be polluted by nested run_gui() when SIGTERM=SIG_IGN
def _my_handler_p1b(s, f):
    pass
signal.signal(signal.SIGTERM, signal.SIG_IGN)
tk.Tk = _FastQuitTk
try:
    with app_main._DeferSignals() as outer_p1b:
        assert signal.SIGTERM not in outer_p1b._saved
        lk_p1b = SimLink(clock=ManualClock())
        assert app_main.run_gui(HandClient(lk_p1b), lk_p1b, "r45-p1b") == 0
        assert outer_p1b._restore is None, outer_p1b._restore
        signal.signal(signal.SIGTERM, _my_handler_p1b)
        del lk_p1b
    assert signal.getsignal(signal.SIGTERM) is _my_handler_p1b, signal.getsignal(signal.SIGTERM)
finally:
    tk.Tk = orig_tk
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
assert app_main._DEFER_STACK == []
gc.collect()
assert live_tk_and_app() == []

# 1c. NEON-R44-1 P1c: Nested run_gui() whose mainloop sets SIGTERM=SIG_IGN must immediately restore custom_h
def _custom_p1c(s, f):
    pass
class _IgnTermTk(orig_tk):
    def mainloop(self, n=0):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        self.after(5, self.quit)
        return super().mainloop(n)
signal.signal(signal.SIGTERM, signal.SIG_IGN)
tk.Tk = _IgnTermTk
try:
    with app_main._DeferSignals() as outer_p1c:
        signal.signal(signal.SIGTERM, _custom_p1c)
        lk_p1c = SimLink(clock=ManualClock())
        assert app_main.run_gui(HandClient(lk_p1c), lk_p1c, "r45-p1c") == 0
        assert signal.getsignal(signal.SIGTERM) is _custom_p1c, signal.getsignal(signal.SIGTERM)
        assert outer_p1c._restore is None, outer_p1c._restore
        del lk_p1c
    assert signal.getsignal(signal.SIGTERM) is _custom_p1c, signal.getsignal(signal.SIGTERM)
finally:
    tk.Tk = orig_tk
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
assert app_main._DEFER_STACK == []
gc.collect()
assert live_tk_and_app() == []

# 1d. 3-level nested restore override targets exact active owner (mid) without polluting outer._restore,
#     and off-main-thread _DeferSignals never mutates main-thread outer._restore.
def _custom_3l(s, f):
    pass
signal.signal(signal.SIGTERM, signal.SIG_IGN)
try:
    with app_main._DeferSignals() as outer_3:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        with app_main._DeferSignals() as mid_3:
            assert signal.SIGTERM in mid_3._saved
            with app_main._DeferSignals(restore_handlers={signal.SIGTERM: _custom_3l}):
                pass
            assert outer_3._restore is None, outer_3._restore
            assert mid_3._restore == {signal.SIGTERM: _custom_3l}, mid_3._restore
        assert signal.getsignal(signal.SIGTERM) is _custom_3l, signal.getsignal(signal.SIGTERM)
        assert outer_3._restore is None, outer_3._restore
        def _worker_defer():
            with app_main._DeferSignals(restore_handlers={signal.SIGINT: signal.SIG_IGN, signal.SIGTERM: signal.SIG_IGN}):
                pass
        th = threading.Thread(target=_worker_defer)
        th.start()
        th.join()
        assert outer_3._restore is None, outer_3._restore
    assert signal.getsignal(signal.SIGTERM) is _custom_3l
finally:
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
assert app_main._DEFER_STACK == []

# 2. NEON-R44-8 P8: _reassert_gui_signals() continues re-asserting remaining signals after a failure
gui_h = lambda s, f: None
orig_sig = app_main.signal.signal
attempted = []
def _fail_int_only(sig_num, handler):
    attempted.append((sig_num, handler))
    if sig_num == signal.SIGINT:
        raise OSError("sigint_set_failed")
    return orig_sig(sig_num, handler)
prev_map = {signal.SIGINT: signal.default_int_handler, signal.SIGTERM: signal.SIG_DFL}
if hasattr(signal, "SIGHUP"):
    prev_map[signal.SIGHUP] = signal.SIG_IGN
app_main.signal.signal = _fail_int_only
caught_p8 = []
try:
    app_main._reassert_gui_signals(prev_map, gui_h)
except OSError as exc:
    caught_p8.append(exc)
finally:
    app_main.signal.signal = orig_sig
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.SIG_DFL)
assert len(caught_p8) == 1 and "sigint_set_failed" in str(caught_p8[0]), caught_p8
attempted_sigs = [s for s, _ in attempted]
assert signal.SIGINT in attempted_sigs and signal.SIGTERM in attempted_sigs, attempted
if hasattr(signal, "SIGHUP"):
    assert (signal.SIGHUP, signal.SIG_IGN) in attempted, attempted
assert (signal.SIGTERM, gui_h) in attempted, attempted

# 3. NEON-R44-9 P7: Slotted non-weakrefable Tk test doubles work cleanly in run_gui()
for with_rce_slot in (True, False):
    class _NoWeakrefTkWithSlot:
        __slots__ = ("report_callback_exception", "destroyed", "titles")
        def __init__(self):
            self.destroyed = False
            self.titles = []
        def title(self, t):
            self.titles.append(t)
        def protocol(self, _name, _fn):
            pass
        def mainloop(self):
            pass
        def destroy(self):
            self.destroyed = True

    class _NoWeakrefTkNoSlot:
        __slots__ = ("destroyed", "titles")
        def __init__(self):
            self.destroyed = False
            self.titles = []
        def title(self, t):
            self.titles.append(t)
        def protocol(self, _name, _fn):
            pass
        def mainloop(self):
            pass
        def destroy(self):
            self.destroyed = True

    cls_p7 = _NoWeakrefTkWithSlot if with_rce_slot else _NoWeakrefTkNoSlot
    created = []
    class _DummyApp:
        def __init__(self, r, hc, lk, cam=None):
            self.root = r
            self.hc = hc
            self.link = lk
            self._hw_stopped = False
            self._link_closed = False
            self._root_destroyed = False
        def __enter__(self):
            return self
        def __exit__(self, *a):
            self.close()
        def close(self):
            self.hc.stop()
            self._hw_stopped = True
            self.link.close()
            self._link_closed = True
            self.root.destroy()
            self._root_destroyed = True

    orig_app = app_main.App
    def _make_root(_cls=cls_p7, _c=created):
        r = _cls()
        _c.append(r)
        return r
    tk.Tk = _make_root
    app_main.App = _DummyApp
    lk_p7 = SimLink(clock=ManualClock())
    hc_p7 = HandClient(lk_p7)
    hc_p7.set_pose(K.home_pose())
    hc_p7.enable()
    try:
        rc = app_main.run_gui(hc_p7, lk_p7, "r45-p7")
    finally:
        tk.Tk = orig_tk
        app_main.App = orig_app
    assert rc == 0 and len(created) == 1 and created[0].destroyed is True
    assert lk_p7.sim.enabled is False
    if with_rce_slot:
        cb_st = {"interrupted": False, "had_exc": False, "destroy_exc": None}
        h_none = app_main._make_safe_callback_exception_handler(None, frozenset(), cb_st)
        h_none(KeyboardInterrupt, KeyboardInterrupt(), None)
        assert cb_st["interrupted"] is True

# Also verify App._init_ui() weakref.ref(root) TypeError guard directly on a slotted root double
class _SlottedInitRoot:
    __slots__ = ("children", "tk", "_w")
    def __init__(self):
        self.children = {}
        self.tk = None
        self._w = "."
    def bind(self, *_a, **_kw):
        raise RuntimeError("stop_after_owned_root")

lk_si = SimLink(clock=ManualClock())
app_si = app_main.App.__new__(app_main.App)
app_si._pre_existing_children = None
app_si.root = None
app_si._owned_root = "sentinel"
try:
    app_si._init_ui(_SlottedInitRoot(), None, None, None, None, None)
except RuntimeError as exc:
    assert "stop_after_owned_root" in str(exc)
assert app_si._owned_root is None
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr and "Fatal Python error" not in res.stderr, res.stderr


def test_r45_toplevel_rce_post_destroy_cw_enter_m14_m15_and_serial_pins() -> None:
    """NEON-R44-2 (P2a/P2b/P2c + multi-App LIFO/non-LIFO refcounting), NEON-R44-3 (P3a/P3b + child/re-entrant),
    NEON-R44-4 (P4a/P4b + raw Tcl Toplevel destroy with active camera + m.update()), NEON-R44-5 (P6),
    NEON-R44-6 (P9/P9b killing M14 & M15), and NEON-R44-7 (P5):
    1. Safe report_callback_exception targets root._root() (real tk.Tk master) for tk.Toplevel,
       propagating callback & <Destroy> KeyboardInterrupt without swallowing, avoiding sys.last_*
       mutation, and refcounting cleanly across overlapping LIFO and non-LIFO Apps on one master.
    2. _run_post_destroy() ignores nested sibling/child/re-entrant ::destroy calls while tk.Toplevel
       is mid-<Destroy>, preserving t.tk, m.children, sibling <Destroy> bindings, and errorInCmd drain.
    3. Pre-App <Destroy> returning 'break' or raising SystemExit still runs App._on_root_destroy via
       _run_post_destroy(), stopping/joining _camera_thread, cancelling tick, and detaching all Tk vars.
    4. App.__enter__() never runs the `with app:` body on a dead App when SystemExit is suppressed inside
       CallWrapper outside mainloop(), without AttributeError, sys.last_* mutation, or errorInCmd poison.
    5. Double SystemExit inside CallWrapper outside mainloop() in App.close() (M14) and App.__exit__()
       (M15) returns cleanly without escaping stale SystemExit or poisoning future mainloops.
    6. SerialLink.close() retries via _close_ser_best_effort on pre-loop line-1 KeyboardInterrupt (P6)."""
    import subprocess
    import sys

    tk = pytest.importorskip("tkinter", exc_type=ImportError)
    pytest.importorskip("tkinter.ttk", exc_type=ImportError)
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + """
import gc, inspect, io, os, signal, sys, threading, time, unittest.mock as mock, weakref, numpy as np, serial, tkinter as tk
from app import main as app_main
from app.client import HandClient, ManualClock, SerialLink, SimLink
from cad import kinematics as K

gc.disable()
orig_tk = tk.Tk
for _sname in ("SIGTERM", "SIGHUP"):
    if hasattr(signal, _sname):
        signal.signal(getattr(signal, _sname), signal.SIG_DFL)

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

def worker_gc():
    th = threading.Thread(target=gc.collect)
    th.start()
    th.join()

def assert_next_mainloop_clean():
    r_chk = orig_tk()
    r_chk.after(5, r_chk.quit)
    r_chk.mainloop()
    r_chk.destroy()
    del r_chk

# 1a. NEON-R44-2 P2a: KeyboardInterrupt inside tk.Toplevel after callback quits mainloop & raises out of with app:
def _run_p2a():
    m = orig_tk()
    t = tk.Toplevel(m)
    t._self_cycle = t
    lk = SimLink(clock=ManualClock())
    app = app_main.App(t, HandClient(lk), lk)
    caught = []
    safety = []
    def _raise_ki():
        raise KeyboardInterrupt("p2a_ki")
    def _safety_quit():
        safety.append(True)
        m.quit()
    try:
        with app:
            assert getattr(m.report_callback_exception, "_hand1_safe_rce", False)
            t.after(10, _raise_ki)
            t.after(1500, _safety_quit)
            t.mainloop()
    except KeyboardInterrupt as exc:
        caught.append(type(exc))
    assert caught == [KeyboardInterrupt] and safety == [], (caught, safety)
    assert "report_callback_exception" not in m.__dict__
    m.destroy()
_run_p2a()
worker_gc()
assert live_tk_and_app() == [], live_tk_and_app()

# 1b. NEON-R44-2 P2b: app.close() on tk.Toplevel propagates <Destroy> KeyboardInterrupt & _on_root_destroy destroy_exc
for mode_2b in ("user_destroy_ki", "ord_destroy_exc"):
    def _run_p2b(_m=mode_2b):
        m = orig_tk()
        t = tk.Toplevel(m)
        t._self_cycle = t
        lk = SimLink(clock=ManualClock())
        app = app_main.App(t, HandClient(lk), lk)
        observed_safe = []
        if _m == "user_destroy_ki":
            def _on_d(ev):
                if ev.widget is t:
                    observed_safe.append(bool(getattr(m.report_callback_exception, "_hand1_safe_rce", False)))
                    raise KeyboardInterrupt("p2b_destroy_ki")
            t.bind("<Destroy>", _on_d, add="+")
        else:
            orig_ct = app._cancel_tick
            def _boom_ct():
                orig_ct()
                if app._root_destroyed:
                    observed_safe.append(bool(getattr(m.report_callback_exception, "_hand1_safe_rce", False)))
                    raise RuntimeError("p2b_ord_destroy_err")
            app._cancel_tick = _boom_ct
        caught = []
        try:
            app.close()
        except BaseException as exc:
            caught.append((type(exc), str(exc)))
        finally:
            if _m == "ord_destroy_exc":
                app._cancel_tick = orig_ct
        if _m == "user_destroy_ki":
            assert caught == [(KeyboardInterrupt, "")], (_m, caught)
        else:
            assert caught == [(RuntimeError, "p2b_ord_destroy_err")], (_m, caught)
        assert observed_safe == [True], (_m, observed_safe)
        assert "report_callback_exception" not in m.__dict__
        m.destroy()
    _run_p2b()
    worker_gc()
    assert live_tk_and_app() == [], (mode_2b, live_tk_and_app())

# 1c. NEON-R44-2 P2c: Regular callback ValueError on tk.Toplevel does NOT mutate sys.last_* and leaks 0 objects
def _run_p2c():
    m = orig_tk()
    t = tk.Toplevel(m)
    lk = SimLink(clock=ManualClock())
    app = app_main.App(t, HandClient(lk), lk)
    sentinel = ValueError("caller_sentinel_p2c")
    sys.last_exc = sys.last_value = sentinel
    sys.last_type = ValueError
    sys.last_traceback = None
    in_with_last = []
    def _cb_boom():
        raise ValueError("regular_cb_exc_on_toplevel")
    try:
        with app:
            tk.Button(t, command=_cb_boom).invoke()
            in_with_last.append(sys.last_value)
            assert app._enter_stack[-1][6]["had_exc"] is True
        assert in_with_last == [sentinel], in_with_last
        assert sys.last_value is sentinel and sys.last_exc is sentinel
    finally:
        for _a in ("last_exc", "last_value", "last_traceback", "last_type"):
            if hasattr(sys, _a):
                delattr(sys, _a)
    m.destroy()
_run_p2c()
worker_gc()
assert live_tk_and_app() == [], live_tk_and_app()

# 1d. NEON-R44-2 Multi-App LIFO and NON-LIFO refcounting on shared tk.Tk master + idempotent double restore
def _run_multi_rce():
    # LIFO + stop_ids union
    m = orig_tk()
    orig_rce = lambda e, v, tb: None
    m.report_callback_exception = orig_rce
    t1, t2 = tk.Toplevel(m), tk.Toplevel(m)
    lk1, lk2 = SimLink(clock=ManualClock()), SimLink(clock=ManualClock())
    app1 = app_main.App(t1, HandClient(lk1), lk1)
    app2 = app_main.App(t2, HandClient(lk2), lk2)
    def _make_err():
        keep_inner = "preserve_for_app2"
        raise KeyError("caller_for_app2")
    caught_m = []
    try:
        with app1:
            assert getattr(m.report_callback_exception, "_hand1_safe_rce", False)
            try:
                _make_err()
            except KeyError as ke:
                kept_ke = ke
                with app2:
                    assert getattr(m.report_callback_exception, "_hand1_safe_rce", False)
                    def _boom_ctx():
                        raise ValueError("inner_cb") from kept_ke
                    tk.Button(t2, command=_boom_ctx).invoke()
                tb_k = kept_ke.__traceback__
                while tb_k.tb_next is not None:
                    tb_k = tb_k.tb_next
                assert "keep_inner" in tb_k.tb_frame.f_locals
                del tb_k, kept_ke
            assert getattr(m.report_callback_exception, "_hand1_safe_rce", False)
            t1.after(10, lambda: (_ for _ in ()).throw(KeyboardInterrupt("app1_ki")))
            t1.mainloop()
    except KeyboardInterrupt as exc:
        caught_m.append(type(exc))
    assert caught_m == [KeyboardInterrupt]
    assert m.report_callback_exception is orig_rce

    # Non-LIFO: app3 enters, app4 enters, app3 exits FIRST -> safe RCE stays active for app4!
    t3, t4 = tk.Toplevel(m), tk.Toplevel(m)
    t3._self_cycle = t3
    t4._self_cycle = t4
    lk3, lk4 = SimLink(clock=ManualClock()), SimLink(clock=ManualClock())
    app3 = app_main.App(t3, HandClient(lk3), lk3)
    app4 = app_main.App(t4, HandClient(lk4), lk4)
    app3.__enter__()
    tok3 = app3._enter_stack[-1][7]
    rref3 = app3._enter_stack[-1][4]
    app4.__enter__()
    cb_st_34 = app4._enter_stack[-1][6]
    app3.__exit__(None, None, None)
    w_t3 = weakref.ref(t3)
    del t3, app3, lk3
    assert w_t3() is not None, "cyclic t3 should stay uncollected until last holder releases safe RCE"
    assert getattr(m.report_callback_exception, "_hand1_safe_rce", False)
    assert app_main._restore_safe_rce(True, rref3, orig_rce, rce_token=tok3) is False
    assert getattr(m.report_callback_exception, "_hand1_safe_rce", False)
    cb_st_34["destroy_exc"] = RuntimeError("stale_nl_m17")
    cb_st_34["destroy_excs"][-1] = RuntimeError("stale_nl_m17_map")
    sentinel_nl = ValueError("nl_sentinel")
    sys.last_value = sentinel_nl
    try:
        tk.Button(t4, command=lambda: (_ for _ in ()).throw(ValueError("nl_cb"))).invoke()
        assert sys.last_value is sentinel_nl
        t4.after(10, lambda: (_ for _ in ()).throw(KeyboardInterrupt("nl_app4_ki")))
        t4.mainloop()
        caught_nl = []
        try:
            app4.__exit__(None, None, None)
        except KeyboardInterrupt as exc:
            caught_nl.append(type(exc))
        assert caught_nl == [KeyboardInterrupt]
        assert m.report_callback_exception is orig_rce
        # Pin M16 & M17 directly BEFORE worker_gc() / m.destroy():
        assert w_t3() is None, "M16: non-LIFO last-holder app4.__exit__() must collect cyclic t3 on GUI thread"
        assert cb_st_34["destroy_exc"] is None and cb_st_34["destroy_excs"] == {}, (
            "M17: non-LIFO last-holder app4.__exit__() must clear shared cb_state destroy_exc(s)", cb_st_34
        )
    finally:
        if hasattr(sys, "last_value"):
            delattr(sys, "last_value")
    del m.report_callback_exception, cb_st_34
    m.destroy()
_run_multi_rce()
worker_gc()
assert live_tk_and_app() == [], live_tk_and_app()

# 2a. NEON-R44-3 P3a: helper.destroy() BEFORE app.close() inside tk.Toplevel <Destroy> + SystemExit(42)
def _run_p3a():
    m = orig_tk()
    t = tk.Toplevel(m)
    helper = tk.Label(m, text="helper")
    lk = SimLink(clock=ManualClock())
    app = app_main.App(t, HandClient(lk), lk)
    def _d1(ev):
        if ev.widget is t:
            helper.destroy()
            app.close()
    def _d2(ev):
        if ev.widget is t:
            raise SystemExit(42)
    t.bind("<Destroy>", _d1, add="+")
    t.bind("<Destroy>", _d2, add="+")
    t.destroy()
    assert not app_main._is_live_tkapp(t.tk), t.tk
    assert app._owned_root is None, app._owned_root
    assert m.tk.call("info", "commands", "*_post_destroy") == ""
    assert m.tk.call("trace", "info", "execution", "::destroy") == ""
    assert m.tk.call("trace", "info", "command", "::destroy") == ""
    m.destroy()
_run_p3a()
assert_next_mainloop_clean()
worker_gc()
assert live_tk_and_app() == [], live_tk_and_app()

# 2b. NEON-R44-3 P3b + child destroy + re-entrant destroy inside tk.Toplevel <Destroy>
for nested_kind in ("sibling_helper", "child_widget", "reentrant_t"):
    def _run_p3b(_nk=nested_kind):
        m = orig_tk()
        t = tk.Toplevel(m)
        helper = tk.Label(m, text="helper")
        child = tk.Label(t, text="child")
        t_name = t._name
        lk = SimLink(clock=ManualClock())
        app = app_main.App(t, HandClient(lk), lk)
        obs = []
        destroy2_called = []
        re_once = [0]
        def _d1(ev):
            if ev.widget is t:
                app.close()
                live_before = app_main._is_live_tkapp(t.tk)
                if _nk == "sibling_helper":
                    helper.destroy()
                elif _nk == "child_widget":
                    child.destroy()
                elif re_once[0] == 0:
                    re_once[0] = 1
                    m.tk.call("destroy", t._w)
                obs.append((live_before, app_main._is_live_tkapp(t.tk), t_name in m.children))
        def _d2(ev):
            if ev.widget is t:
                destroy2_called.append(True)
        t.bind("<Destroy>", _d1, add="+")
        t.bind("<Destroy>", _d2, add="+")
        t.destroy()
        assert obs == [(True, True, True)], (_nk, obs)
        assert destroy2_called == [True], (_nk, destroy2_called)
        assert not app_main._is_live_tkapp(t.tk), (_nk, t.tk)
        assert app._owned_root is None
        assert m.tk.call("info", "commands", "*_post_destroy") == ""
        assert m.tk.call("trace", "info", "execution", "::destroy") == ""
        assert m.tk.call("trace", "info", "command", "::destroy") == ""
        m.destroy()
    _run_p3b()
    assert_next_mainloop_clean()
    worker_gc()
    assert live_tk_and_app() == [], (nested_kind, live_tk_and_app())

# 2c. Direct unit pin on _run_post_destroy() trace_args target matching (prefix boundary & ancestor matching)
class _TraceSpyTk:
    def __init__(self):
        self.calls = []
    def splitlist(self, s):
        return tuple(s.split())
    def call(self, *args):
        self.calls.append(args)
        if args[:2] == ("winfo", "exists"):
            return "0"
        if args and args[0] == "bind":
            raise tk.TclError("bad window path name")
        return ""
    def getboolean(self, v):
        return v not in ("0", "", False)

class _TraceSpyRoot:
    def __init__(self, w_path, spy_tk):
        self._w = w_path
        self.tk = spy_tk

spy_tk = _TraceSpyTk()
spy_top = _TraceSpyRoot(".!toplevel", spy_tk)
spy_cmd_box = ["fake_post_cmd"]
spy_detach_box = [False]
# Unrelated sibling and prefix-colliding '.!toplevel2' vs '.!toplevel' must return BEFORE touching winfo exists!
for non_match in ("destroy .!label", "destroy .!toplevel2", "destroy .!toplevel.!child", "destroy"):
    app_main._run_post_destroy(
        None, lambda: None, lambda: spy_top, None, spy_detach_box, spy_cmd_box,
        trace_target="::destroy", exec_trace=True, trace_args=(non_match, "0", "", "leave"),
    )
    assert spy_tk.calls == [] and spy_cmd_box == ["fake_post_cmd"], (non_match, spy_tk.calls, spy_cmd_box)
spy_top2 = _TraceSpyRoot(".!toplevel2", spy_tk)
app_main._run_post_destroy(
    None, lambda: None, lambda: spy_top2, None, spy_detach_box, spy_cmd_box,
    trace_target="::destroy", exec_trace=True, trace_args=("destroy .!toplevel", "0", "", "leave"),
)
assert spy_tk.calls == [] and spy_cmd_box == ["fake_post_cmd"], (spy_tk.calls, spy_cmd_box)
# Ancestor '.!toplevel' destroying child '.!toplevel.!frame' MUST match and execute post-destroy!
spy_child = _TraceSpyRoot(".!toplevel.!frame", spy_tk)
app_main._run_post_destroy(
    None, lambda: None, lambda: spy_child, None, spy_detach_box, spy_cmd_box,
    trace_target="::destroy", exec_trace=True, trace_args=("destroy .!toplevel", "0", "", "leave"),
)
assert spy_cmd_box == [None] and any(c[:2] == ("winfo", "exists") for c in spy_tk.calls), (spy_cmd_box, spy_tk.calls)
del spy_tk, spy_top, spy_top2, spy_child

# 3. NEON-R44-4 P4a/P4b: Pre-App <Destroy> returning 'break' or raising SystemExit runs full App teardown
#    (camera stopped/joined, tick cancelled, all 18 vars detached, m.update() & app.tick() clean)
orig_cam = app_main.teleop.camera_landmarks
app_main.teleop.camera_landmarks = lambda camera=0, stop=None: (
    np.zeros((21, 3), dtype=float) for _ in iter(lambda: stop.wait(0.01) or stop.is_set(), True)
)
try:
    for mode_4 in ("t_destroy_break", "t_destroy_se", "raw_t_break", "raw_t_se", "root_dot_break"):
        def _run_p4(_m=mode_4):
            m = orig_tk()
            target = m if _m == "root_dot_break" else tk.Toplevel(m)
            if _m.endswith("_break"):
                target.bind("<Destroy>", lambda ev, _r=target: "break" if ev.widget is _r else None, add="+")
            else:
                target.bind("<Destroy>", lambda ev, _r=target: (_ for _ in ()).throw(SystemExit(42)) if ev.widget is _r else None, add="+")
            lk = SimLink(clock=ManualClock())
            app = app_main.App(target, HandClient(lk), lk, camera=0)
            captured_vars = list(app.vars.values()) + [app.view, app.status, app._save_var]
            assert len(captured_vars) == 21
            th = app._camera_thread
            assert th is not None and th.is_alive()
            buf = io.StringIO()
            orig_err = sys.stderr
            sys.stderr = buf
            try:
                if _m.startswith("raw_t_"):
                    m.tk.call("destroy", target._w)
                    time.sleep(0.08)
                    m.update()
                else:
                    target.destroy()
                    if target is not m:
                        time.sleep(0.08)
                        m.update()
            finally:
                sys.stderr = orig_err
            assert app._root_destroyed is True, (_m, app._root_destroyed)
            assert app.closing is True, (_m, app.closing)
            assert app._camera_stop.is_set() is True, _m
            assert not th.is_alive(), _m
            assert app._tick_after_id is None, (_m, app._tick_after_id)
            assert app.root is None, (_m, app.root)
            assert app.vars == {} and app._owned_vars == [], _m
            assert all(not app_main._is_live_tkapp(getattr(v, "_tk", None)) for v in captured_vars), _m
            app.tick()  # must be a clean no-op, never TclError
            if _m.endswith("_break"):
                assert buf.getvalue() == "", (_m, buf.getvalue())
            if target is not m:
                assert m.tk.call("info", "commands", "*_post_destroy") == ""
                assert m.tk.call("trace", "info", "execution", "::destroy") == ""
                assert m.tk.call("trace", "info", "command", "::destroy") == ""
                if _m.endswith("_se"):
                    se_caught = []
                    try:
                        app.close()
                    except SystemExit as exc:
                        se_caught.append(exc.code)
                    assert se_caught == [42], (_m, se_caught)
                else:
                    app.close()
                m.destroy()
            else:
                app.close()
        _run_p4()
        assert_next_mainloop_clean()
        worker_gc()
        assert live_tk_and_app() == [], (mode_4, live_tk_and_app())
finally:
    app_main.teleop.camera_landmarks = orig_cam

# 4. NEON-R44-7 P5: App.__enter__() NEVER enters `with app:` body on dead App when SystemExit is suppressed
#    inside CallWrapper outside mainloop() (Button.invoke, r.update, Toplevel, double-SystemExit, _DetachedMaster)
for mode_5 in ("tk_invoke_uncaught", "tk_invoke_caught", "tk_update_uncaught", "top_invoke_on_m", "top_invoke_on_t", "double_se"):
    def _run_p5(_m=mode_5):
        m = orig_tk()
        target = tk.Toplevel(m) if _m.startswith("top_") else m
        lk = SimLink(clock=ManualClock())
        hc = HandClient(lk)
        hc.set_pose(K.home_pose())
        hc.enable()
        app = app_main.App(target, hc, lk)
        orig_isr = app_main._install_safe_rce
        orig_ffe = app_main.App._finish_failed_enter
        sent = [0]
        if _m == "double_se":
            app_main._install_safe_rce = lambda *a, **kw: (_ for _ in ()).throw(SystemExit(77))
            def _ffe_se(self, d, exc):
                orig_ffe(self, d, exc)
                raise SystemExit(99)
            app_main.App._finish_failed_enter = _ffe_se
        else:
            def _isr_term(*a, **kw):
                res = orig_isr(*a, **kw)
                if sent[0] == 0:
                    sent[0] = 1
                    os.kill(os.getpid(), signal.SIGTERM)
                return res
            app_main._install_safe_rce = _isr_term
        body_ran = []
        caught_re = []
        sentinel_5 = ValueError("p5_sentinel")
        sys.last_exc = sys.last_value = sentinel_5
        sys.last_type = ValueError
        sys.last_traceback = None
        def _cb():
            if _m == "tk_invoke_caught":
                try:
                    with app:
                        body_ran.append((app.closing, app.root is None, len(app._enter_stack)))
                except RuntimeError as e:
                    caught_re.append(str(e))
            else:
                with app:
                    body_ran.append((app.closing, app.root is None, len(app._enter_stack)))
        try:
            if _m == "tk_update_uncaught":
                m.after(1, _cb)
                time.sleep(0.02)
                m.update()
            elif _m == "top_invoke_on_m":
                tk.Button(m, command=_cb).invoke()
            else:
                tk.Button(target, command=_cb).invoke()
        finally:
            app_main._install_safe_rce = orig_isr
            app_main.App._finish_failed_enter = orig_ffe
        assert body_ran == [], (_m, body_ran)
        if _m == "tk_invoke_caught":
            assert len(caught_re) == 1 and "SystemExit" in str(caught_re[0]), caught_re
        assert lk.sim.enabled is False and app.closing is True and app.root is None and app._enter_stack == []
        assert sys.last_value is sentinel_5 and sys.last_exc is sentinel_5, (_m, sys.last_value)
        assert "report_callback_exception" not in m.__dict__, (_m, m.__dict__)
        for _a in ("last_exc", "last_value", "last_traceback", "last_type"):
            if hasattr(sys, _a):
                delattr(sys, _a)
        if target is not m:
            m.destroy()
    _run_p5()
    assert_next_mainloop_clean()
    worker_gc()
    assert live_tk_and_app() == [], (mode_5, live_tk_and_app())

# 4b. Verify _DETACHED_MASTER._root() terminates cleanly and _one_shot_rce self-removes & delegates on non-abort exc
def _run_p5_extra():
    m = orig_tk()
    t = tk.Toplevel(m)
    b = tk.Button(t)
    app_main._detach_tk_widgets([b])
    assert b.master is app_main._DETACHED_MASTER and b._root() is app_main._DETACHED_MASTER
    # Caller catches _EnterAbortError inside top_invoke_on_m, then a later regular exception on m
    # triggers _one_shot_rce self-removal and delegates cleanly to stdlib Tk.report_callback_exception.
    lk = SimLink(clock=ManualClock())
    app = app_main.App(t, HandClient(lk), lk)
    orig_isr = app_main._install_safe_rce
    sent = [0]
    def _isr_t(*a, **kw):
        res = orig_isr(*a, **kw)
        if sent[0] == 0:
            sent[0] = 1
            os.kill(os.getpid(), signal.SIGTERM)
        return res
    app_main._install_safe_rce = _isr_t
    caught_inner = []
    def _cb_catch():
        try:
            with app:
                pass
        except RuntimeError as e:
            caught_inner.append(str(e))
    try:
        tk.Button(m, command=_cb_catch).invoke()
    finally:
        app_main._install_safe_rce = orig_isr
    assert len(caught_inner) == 1 and "SystemExit" in caught_inner[0]
    # Next unrelated callback exception on m removes _one_shot_rce and delegates to stdlib Tk.report_callback_exception
    tk.Button(m, command=lambda: (_ for _ in ()).throw(ValueError("later_unrelated_err"))).invoke()
    assert "report_callback_exception" not in m.__dict__
    assert isinstance(getattr(sys, "last_value", None), ValueError) and "later_unrelated_err" in str(sys.last_value)
    for _a in ("last_exc", "last_value", "last_traceback", "last_type"):
        if hasattr(sys, _a):
            delattr(sys, _a)
    m.destroy()
_run_p5_extra()
gc.collect()
assert_next_mainloop_clean()
worker_gc()
assert live_tk_and_app() == [], live_tk_and_app()

# 5. NEON-R44-6 P9 (kills M14) & P9b (kills M15): Double SystemExit inside Button.invoke() in App.close() & App.__exit__()
def _run_p9_m14():
    r = orig_tk()
    lk = SimLink(clock=ManualClock())
    lk.close = lambda: (_ for _ in ()).throw(SystemExit(77))
    app = app_main.App(r, HandClient(lk), lk)
    orig_fc = app_main.App._finish_close
    def _fc_se(self, st):
        orig_fc(self, st)
        raise SystemExit(99)
    app_main.App._finish_close = _fc_se
    try:
        tk.Button(r, command=app.close).invoke()
    finally:
        app_main.App._finish_close = orig_fc
_run_p9_m14()
assert_next_mainloop_clean()
worker_gc()
assert live_tk_and_app() == [], live_tk_and_app()

def _run_p9b_m15():
    r = orig_tk()
    lk = SimLink(clock=ManualClock())
    app = app_main.App(r, HandClient(lk), lk)
    orig_cls = app.close
    app.close = lambda: (orig_cls(), (_ for _ in ()).throw(SystemExit(78)))
    orig_fe = app_main.App._finish_exit
    def _fe_se(self, st, exc, tb):
        orig_fe(self, st, exc, tb)
        raise SystemExit(99)
    app_main.App._finish_exit = _fe_se
    def _cb():
        with app:
            pass
    try:
        tk.Button(r, command=_cb).invoke()
    finally:
        app_main.App._finish_exit = orig_fe
_run_p9b_m15()
assert_next_mainloop_clean()
worker_gc()
assert live_tk_and_app() == [], live_tk_and_app()

# 6. NEON-R44-5 P6: SerialLink.close() pre-loop KeyboardInterrupt still closes OS fd & latches _closed/ser
class _FakeOSPortP6:
    def __init__(self):
        self.timeout = 0.05
        self.fd_open = True
        self.close_calls = 0
    def reset_input_buffer(self):
        pass
    def reset_output_buffer(self):
        pass
    def close(self):
        self.close_calls += 1
        self.fd_open = False

TOOL = sys.monitoring.PROFILER_ID
sys.monitoring.use_tool_id(TOOL, "r45_p6")
try:
    sc_code = SerialLink.close.__code__
    sc_src, sc_s = inspect.getsourcelines(SerialLink.close)
    for needle in ("if self._closed:", "ser = self.ser"):
        target_ln = next(sc_s + i for i, l in enumerate(sc_src) if needle in l)
        fired = [0]
        def _on_line_p6(code, ln, _tln=target_ln, _f=fired):
            if code is sc_code and ln == _tln and _f[0] == 0:
                _f[0] = 1
                raise KeyboardInterrupt("ki_p6_preloop")
        p6 = _FakeOSPortP6()
        with mock.patch.object(serial, "Serial", lambda *a, **k: p6), mock.patch("time.sleep"):
            lk6 = SerialLink("/dev/null", timeout_s=0.05)
        sys.monitoring.register_callback(TOOL, sys.monitoring.events.LINE, _on_line_p6)
        sys.monitoring.set_local_events(TOOL, sc_code, sys.monitoring.events.LINE)
        caught_6 = []
        try:
            lk6.close()
        except KeyboardInterrupt as exc:
            caught_6.append(exc)
        finally:
            sys.monitoring.set_local_events(TOOL, sc_code, 0)
        assert fired == [1] and len(caught_6) == 1, (needle, fired, caught_6)
        assert p6.close_calls == 1 and p6.fd_open is False and lk6._closed is True and lk6.ser is None, (
            needle, p6.close_calls, p6.fd_open, lk6._closed, lk6.ser,
        )
finally:
    sys.monitoring.free_tool_id(TOOL)
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr and "Fatal Python error" not in res.stderr, res.stderr


def test_r46_bindtags_stop_ids_one_shot_destroy_exc_and_released_rce_pins() -> None:
    """Round 46 surgical root-cause regressions & mutation pins:
    1. NEON-R45-1: _cleanup_destroyed_root() preserves <Destroy> Tcl commands across ALL
       bindtags (instance, bind_class, bind_all, custom bindtags) across r.destroy(),
       app.close(), and raw Tcl `destroy .`, with 0 bgerrors, fallback when bindtags fails,
       and post-destroy cleanup leaving 0 leaked Tk/App objects even on raw `destroy .`.
    2. NEON-R45-2: _make_safe_callback_exception_handler() respects val._hand1_stop_ids
       (both mid-enter and line-1 SystemExit aborts) so nested App.__enter__() abort under
       a shared safe RCE never wipes enclosing caller exception traceback locals.
    3. NEON-R45-3: _raise_cw_enter_abort() synchronously removes _one_shot_rce on caught
       RuntimeError, strips stale _one_shot_rce in _install_safe_rce and on subsequent
       aborts when caller retains the caught error, and never shadows tk.Tk subclass
       report_callback_exception overrides.
    4. NEON-R45-4: destroy_exc is isolated per-App so unprotected sibling Apps and
       simultaneously-entered sibling Apps never cross-contaminate destroy_exc or clobber
       each other's interrupted flag.
    5. NEON-R45-5: Non-LIFO released_rce guards (M16, M17, M18, and App._finish_close
       destroy_exc cleanup) are pinned directly BEFORE worker_gc().
    """
    import sys

    tk = pytest.importorskip("tkinter")
    try:
        probe = tk.Tk()
        probe.withdraw()
        probe.destroy()
        del probe
    except tk.TclError as exc:
        pytest.skip(f"no display for Tk: {exc}")

    script = _tk_subprocess_preamble(pin_sigint=True) + r"""
import gc, io, os, signal, sys, threading, weakref, tkinter as tk
from app import main as app_main
from app.client import HandClient, ManualClock, SimLink

gc.disable()
orig_tk = tk.Tk
for _sname in ("SIGTERM", "SIGHUP"):
    if hasattr(signal, _sname):
        signal.signal(getattr(signal, _sname), signal.SIG_DFL)

def worker_gc():
    err = []
    def _w():
        try:
            gc.collect()
        except BaseException as exc:
            err.append(exc)
    th = threading.Thread(target=_w)
    th.start()
    th.join(timeout=10.0)
    assert not th.is_alive() and not err, err

def live_tk_and_app():
    return [
        type(o).__name__
        for o in gc.get_objects()
        if issubclass(type(o), (orig_tk, tk.Misc, tk.Variable, tk.Image, app_main.App))
    ]

def assert_next_mainloop_clean():
    r = orig_tk()
    r.after(5, r.quit)
    r.mainloop()
    r.destroy()

# ------------------------------------------------------------------------------
# 1. NEON-R45-1: bind_class("Tk"), bind_all, custom bindtag across all 3 destroy
#    paths + raw destroy . zero-leak post-destroy cleanup + bindtags-error fallback
# ------------------------------------------------------------------------------
for destroy_path in ("r.destroy", "app.close", "raw_destroy"):
    def _run_r45_1(_dp=destroy_path):
        r = orig_tk()
        r.tk.call("set", "::_r46_bg_errs", "")
        r.tk.call("proc", "bgerror", "msg", "lappend ::_r46_bg_errs $msg")
        inst_fired, cls_fired, all_fired, cust_fired = [], [], [], []
        r.bind("<Destroy>", lambda e, _r=r: inst_fired.append(True) if e.widget is _r else None, add="+")
        r.bind_class("Tk", "<Destroy>", lambda e, _r=r: cls_fired.append(True) if e.widget is _r else None, add="+")
        r.bind_all("<Destroy>", lambda e, _r=r: all_fired.append(True) if e.widget is _r else None, add="+")
        r.bind_class("MyCustomTag", "<Destroy>", lambda e, _r=r: cust_fired.append(True) if e.widget is _r else None, add="+")
        r.bindtags((*r.bindtags(), "MyCustomTag"))
        lk = SimLink(clock=ManualClock())
        app = app_main.App(r, HandClient(lk), lk)
        rtk = r.tk
        if _dp == "r.destroy":
            r.destroy()
        elif _dp == "app.close":
            app.close()
        else:
            r.tk.call("destroy", ".")
        bg_errs = rtk.splitlist(rtk.call("set", "::_r46_bg_errs"))
        assert inst_fired == [True], (_dp, inst_fired)
        assert cls_fired == [True], (_dp, cls_fired)
        assert all_fired == [True], (_dp, all_fired)
        assert cust_fired == [True], (_dp, cust_fired)
        assert bg_errs == (), (_dp, bg_errs)
    _run_r45_1()
    worker_gc()
    assert live_tk_and_app() == [], (destroy_path, live_tk_and_app())

# 1b. Unit pin on _cleanup_destroyed_root() fallback when `bindtags` raises
class _FakeBindtagsFailTk:
    def __init__(self):
        self.deleted = []
    def call(self, *args):
        if args[0] == "bindtags":
            raise tk.TclError("bindtags unavailable")
        if args == ("bind", ".", "<Destroy>"):
            return "inst_cmd"
        if args == ("bind", "Tk", "<Destroy>"):
            return "cls_cmd"
        if args == ("bind", "all", "<Destroy>"):
            return "all_cmd"
        return ""
    def splitlist(self, v):
        return tuple(v)
    def deletecommand(self, name):
        self.deleted.append(name)

class _FakeRoot1b:
    def __init__(self, ftk):
        self.tk = ftk
        self._w = "."
        self._tclCommands = ["tkerror", "exit", "app_destroy", "inst_cmd", "cls_cmd", "all_cmd", "dead_proto"]

ftk = _FakeBindtagsFailTk()
froot = _FakeRoot1b(ftk)
app_main._cleanup_destroyed_root(froot, "app_destroy", None)
assert set(ftk.deleted) == {"app_destroy", "dead_proto"}, ftk.deleted
assert froot._tclCommands == ["tkerror", "exit", "inst_cmd", "cls_cmd", "all_cmd"], froot._tclCommands
del ftk, froot

# ------------------------------------------------------------------------------
# 2. NEON-R45-2: Nested App.__enter__() abort under shared safe RCE respects
#    val._hand1_stop_ids (both mid-enter and line-1 SystemExit abort)
# ------------------------------------------------------------------------------
def _make_caller_ke():
    secret_local = "MUST_SURVIVE_P1"
    raise KeyError("caller_after_app1")

for abort_kind in ("mid_enter", "line1_enter"):
    def _run_r45_2(_ak=abort_kind):
        m = orig_tk()
        t1, t2 = tk.Toplevel(m), tk.Toplevel(m)
        lk1, lk2 = SimLink(clock=ManualClock()), SimLink(clock=ManualClock())
        app1, app2 = app_main.App(t1, HandClient(lk1), lk1), app_main.App(t2, HandClient(lk2), lk2)
        orig_isr = app_main._install_safe_rce
        orig_de = app_main._DeferSignals.__enter__
        sent = [0]
        with app1:
            try:
                _make_caller_ke()
            except KeyError as ke:
                if _ak == "mid_enter":
                    def _isr_abort(*a, **kw):
                        res = orig_isr(*a, **kw)
                        if sent[0] == 0:
                            sent[0] = 1
                            os.kill(os.getpid(), signal.SIGTERM)
                        return res
                    app_main._install_safe_rce = _isr_abort
                else:
                    def _de_abort(self):
                        if sent[0] == 0:
                            sent[0] = 1
                            raise SystemExit(71)
                        return orig_de(self)
                    app_main._DeferSignals.__enter__ = _de_abort
                try:
                    tk.Button(m, command=lambda: app2.__enter__()).invoke()
                finally:
                    app_main._install_safe_rce = orig_isr
                    app_main._DeferSignals.__enter__ = orig_de
                tb = ke.__traceback__
                while tb.tb_next is not None:
                    tb = tb.tb_next
                assert tb.tb_frame.f_locals.get("secret_local") == "MUST_SURVIVE_P1", (
                    _ak, tb.tb_frame.f_locals
                )
                del tb
        assert "report_callback_exception" not in m.__dict__
        m.destroy()
    _run_r45_2()
    assert_next_mainloop_clean()
    worker_gc()
    assert live_tk_and_app() == [], (abort_kind, live_tk_and_app())

# ------------------------------------------------------------------------------
# 3. NEON-R45-3: _one_shot_rce synchronous cleanup on caught RuntimeError,
#    stale _one_shot_rce stripping in _install_safe_rce and on subsequent abort,
#    and preserving tk.Tk subclass report_callback_exception overrides
# ------------------------------------------------------------------------------
def _run_r45_3():
    orig_isr = app_main._install_safe_rce
    sent = [0]
    def _isr_term(*a, **kw):
        res = orig_isr(*a, **kw)
        if sent[0] == 0:
            sent[0] = 1
            os.kill(os.getpid(), signal.SIGTERM)
        return res

    # 3a. Caught & discarded RuntimeError removes _one_shot_rce synchronously
    m = orig_tk()
    t1, t2 = tk.Toplevel(m), tk.Toplevel(m)
    lk1, lk2 = SimLink(clock=ManualClock()), SimLink(clock=ManualClock())
    app1, app2 = app_main.App(t1, HandClient(lk1), lk1), app_main.App(t2, HandClient(lk2), lk2)
    sent[0] = 0
    app_main._install_safe_rce = _isr_term
    def _cb_discard():
        try:
            with app1:
                pass
        except RuntimeError:
            pass
    try:
        tk.Button(m, command=_cb_discard).invoke()
    finally:
        app_main._install_safe_rce = orig_isr
    assert "report_callback_exception" not in m.__dict__, m.__dict__
    with app2:
        pass
    assert "report_callback_exception" not in m.__dict__, m.__dict__

    # 3b. Retained RuntimeError object + subsequent with app4 strips stale _one_shot_rce
    t3, t4 = tk.Toplevel(m), tk.Toplevel(m)
    lk3, lk4 = SimLink(clock=ManualClock()), SimLink(clock=ManualClock())
    app3, app4 = app_main.App(t3, HandClient(lk3), lk3), app_main.App(t4, HandClient(lk4), lk4)
    sent[0] = 0
    app_main._install_safe_rce = _isr_term
    retained = []
    def _cb_retain():
        try:
            with app3:
                pass
        except RuntimeError as e:
            retained.append(e)
    try:
        tk.Button(m, command=_cb_retain).invoke()
    finally:
        app_main._install_safe_rce = orig_isr
    assert len(retained) == 1
    assert getattr(m.__dict__.get("report_callback_exception"), "_hand1_one_shot_rce", False)
    with app4:
        pass
    assert "report_callback_exception" not in m.__dict__, m.__dict__
    retained.clear()

    # 3c. Retained RuntimeError object + subsequent line-1 uncaught abort on already-closed app6 replaces stale _one_shot_rce
    t5, t6 = tk.Toplevel(m), tk.Toplevel(m)
    lk5, lk6 = SimLink(clock=ManualClock()), SimLink(clock=ManualClock())
    app5, app6 = app_main.App(t5, HandClient(lk5), lk5), app_main.App(t6, HandClient(lk6), lk6)
    app6.close()
    sent[0] = 0
    app_main._install_safe_rce = _isr_term
    retained2 = []
    def _cb_retain2():
        try:
            with app5:
                pass
        except RuntimeError as e:
            retained2.append(e)
    try:
        tk.Button(m, command=_cb_retain2).invoke()
    finally:
        app_main._install_safe_rce = orig_isr
    assert len(retained2) == 1
    assert getattr(m.__dict__.get("report_callback_exception"), "_hand1_one_shot_rce", False)
    sentinel_3c = ValueError("r46_3c_sentinel")
    sys.last_value = sys.last_exc = sentinel_3c
    sys.last_type = ValueError
    sys.last_traceback = None
    orig_de3 = app_main._DeferSignals.__enter__
    fired_3c = [0]
    def _de_line1_3c(self):
        if fired_3c[0] == 0:
            fired_3c[0] = 1
            raise SystemExit(72)
        return orig_de3(self)
    app_main._DeferSignals.__enter__ = _de_line1_3c
    try:
        tk.Button(m, command=lambda: app6.__enter__()).invoke()
    finally:
        app_main._DeferSignals.__enter__ = orig_de3
    assert fired_3c == [1]
    assert sys.last_value is sentinel_3c and sys.last_exc is sentinel_3c, sys.last_value
    assert "report_callback_exception" not in m.__dict__, m.__dict__
    for _a in ("last_exc", "last_value", "last_traceback", "last_type"):
        if hasattr(sys, _a):
            delattr(sys, _a)
    retained2.clear()
    m.destroy()

    # 3d. tk.Tk subclass report_callback_exception override is NEVER shadowed
    custom_calls = []
    class _CustomSubTk(orig_tk):
        def report_callback_exception(self, exc, val, tb):
            custom_calls.append((exc, str(val)))
    cm = _CustomSubTk()
    ct = tk.Toplevel(cm)
    clk = SimLink(clock=ManualClock())
    capp = app_main.App(ct, HandClient(clk), clk)
    sent[0] = 0
    app_main._install_safe_rce = _isr_term
    try:
        tk.Button(cm, command=lambda: capp.__enter__()).invoke()
    finally:
        app_main._install_safe_rce = orig_isr
    assert len(custom_calls) == 1 and custom_calls[0][0] is app_main._EnterAbortError, custom_calls
    assert "report_callback_exception" not in cm.__dict__, cm.__dict__
    cm.destroy()
_run_r45_3()
assert_next_mainloop_clean()
worker_gc()
assert live_tk_and_app() == [], live_tk_and_app()

# ------------------------------------------------------------------------------
# 4. NEON-R45-4: Per-App destroy_exc isolation (unprotected sibling, root-vs-
#    Toplevel unprotected, both-entered non-LIFO, interrupted preservation, and
#    per-App slot cleanup on intermediate exit)
# ------------------------------------------------------------------------------
def _run_r45_4():
    # 4a. Unprotected sibling app2 fails during with app1 -> error reported via RCE (never swallowed), app1 exits cleanly
    m = orig_tk()
    t1, t2 = tk.Toplevel(m), tk.Toplevel(m)
    lk1, lk2 = SimLink(clock=ManualClock()), SimLink(clock=ManualClock())
    app1, app2 = app_main.App(t1, HandClient(lk1), lk1), app_main.App(t2, HandClient(lk2), lk2)
    orig_ct2 = app2._cancel_tick
    app2._cancel_tick = lambda: (orig_ct2(), (_ for _ in ()).throw(RuntimeError("app2_unprotected_boom")))
    buf_4a = io.StringIO()
    orig_err = sys.stderr
    sys.stderr = buf_4a
    try:
        with app1:
            cb_st_4a = app1._enter_stack[-1][6]
            t2.destroy()
            assert cb_st_4a["destroy_excs"] == {} and cb_st_4a["destroy_exc"] is None, cb_st_4a
            assert cb_st_4a["had_exc"] is True, cb_st_4a
    finally:
        sys.stderr = orig_err
        app2._cancel_tick = orig_ct2
    assert "app2_unprotected_boom" in buf_4a.getvalue(), buf_4a.getvalue()
    app2.close()
    assert "report_callback_exception" not in m.__dict__
    m.destroy()

    # 4b. Unprotected App on master Tk (cur_root is rce_root) while Toplevel app_t holds RCE
    m = orig_tk()
    t = tk.Toplevel(m)
    lkm, lkt = SimLink(clock=ManualClock()), SimLink(clock=ManualClock())
    app_m, app_t = app_main.App(m, HandClient(lkm), lkm), app_main.App(t, HandClient(lkt), lkt)
    orig_ctm = app_m._cancel_tick
    app_m._cancel_tick = lambda: (orig_ctm(), (_ for _ in ()).throw(RuntimeError("root_unprotected_boom")))
    buf_4b = io.StringIO()
    orig_err = sys.stderr
    sys.stderr = buf_4b
    try:
        with app_t:
            cb_st_4b = app_t._enter_stack[-1][6]
            m.destroy()
            assert cb_st_4b["destroy_exc"] is None and cb_st_4b["destroy_excs"] == {}, cb_st_4b
            assert cb_st_4b["had_exc"] is True, cb_st_4b
    finally:
        sys.stderr = orig_err
        app_m._cancel_tick = orig_ctm
    assert "root_unprotected_boom" in buf_4b.getvalue(), buf_4b.getvalue()
    app_m.close()

    # 4c. Both app1 & app2 entered: t2.destroy() fails in app2._on_root_destroy,
    #     non-LIFO app1 exits cleanly without seeing app2's error, and app2 exits raising
    #     its own stashed destroy_exc without clobbering a pending KeyboardInterrupt flag
    m = orig_tk()
    t1, t2 = tk.Toplevel(m), tk.Toplevel(m)
    lk1, lk2 = SimLink(clock=ManualClock()), SimLink(clock=ManualClock())
    app1, app2 = app_main.App(t1, HandClient(lk1), lk1), app_main.App(t2, HandClient(lk2), lk2)
    orig_ct2 = app2._cancel_tick
    app2._cancel_tick = lambda: (orig_ct2(), (_ for _ in ()).throw(RuntimeError("app2_scoped_boom")))
    app1.__enter__()
    app2.__enter__()
    cb_st_4c = app1._enter_stack[-1][6]
    try:
        t2.destroy()
    finally:
        app2._cancel_tick = orig_ct2
    assert id(app2) in cb_st_4c["destroy_excs"] and id(app1) not in cb_st_4c["destroy_excs"]
    cb_st_4c["interrupted"] = True
    caught_app2 = []
    try:
        app2.__exit__(None, None, None)
    except RuntimeError as e:
        caught_app2.append(str(e))
    assert caught_app2 == ["app2_scoped_boom"], caught_app2
    assert cb_st_4c["interrupted"] is True, "RuntimeError destroy_exc on app2 must not clear app1 interrupted flag"
    caught_app1_ki = []
    try:
        app1.__exit__(None, None, None)
    except KeyboardInterrupt:
        caught_app1_ki.append(True)
    assert caught_app1_ki == [True], caught_app1_ki
    assert "report_callback_exception" not in m.__dict__
    m.destroy()

    # 4d. Intermediate holder exiting when close() fails before popping still pops its own destroy_excs slot in _finish_exit
    m = orig_tk()
    t1, t2 = tk.Toplevel(m), tk.Toplevel(m)
    lk1, lk2 = SimLink(clock=ManualClock()), SimLink(clock=ManualClock())
    app1, app2 = app_main.App(t1, HandClient(lk1), lk1), app_main.App(t2, HandClient(lk2), lk2)
    app1.__enter__()
    app2.__enter__()
    cb_st_4d = app1._enter_stack[-1][6]
    cb_st_4d["destroy_excs"][id(app1)] = RuntimeError("unconsumed_app1_exc")
    cb_st_4d["destroy_excs"][id(app2)] = RuntimeError("pending_app2_exc")
    orig_cls1 = app1.close
    app1.close = lambda: (_ for _ in ()).throw(ValueError("close_override"))
    try:
        app1.__exit__(None, None, None)
    except ValueError:
        pass
    finally:
        app1.close = orig_cls1
    assert id(app1) not in cb_st_4d["destroy_excs"] and id(app2) in cb_st_4d["destroy_excs"], cb_st_4d
    app1.close()
    caught_4d = []
    try:
        app2.__exit__(None, None, None)
    except RuntimeError as e:
        caught_4d.append(str(e))
    assert caught_4d == ["pending_app2_exc"], caught_4d
    assert cb_st_4d["destroy_excs"] == {}, cb_st_4d

    # 4e. Intermediate holder App._finish_close() pops its own destroy_excs slot without touching sibling app1
    t3, t4 = tk.Toplevel(m), tk.Toplevel(m)
    lk3, lk4 = SimLink(clock=ManualClock()), SimLink(clock=ManualClock())
    app3, app4 = app_main.App(t3, HandClient(lk3), lk3), app_main.App(t4, HandClient(lk4), lk4)
    app3.__enter__()
    cb_st_4e = app3._enter_stack[-1][6]
    cb_st_4e["destroy_excs"][id(app3)] = RuntimeError("pending_app3_exc")
    cb_st_4e["destroy_excs"][id(app4)] = RuntimeError("unconsumed_app4_exc")
    orig_ct4 = app4._cancel_tick
    app4._cancel_tick = lambda: (orig_ct4(), (_ for _ in ()).throw(ValueError("close_tick_err")))
    try:
        app4.close()
    except ValueError:
        pass
    finally:
        app4._cancel_tick = orig_ct4
    assert id(app4) not in cb_st_4e["destroy_excs"] and id(app3) in cb_st_4e["destroy_excs"], cb_st_4e
    caught_4e = []
    try:
        app3.__exit__(None, None, None)
    except RuntimeError as e:
        caught_4e.append(str(e))
    assert caught_4e == ["pending_app3_exc"], caught_4e
    assert cb_st_4e["destroy_excs"] == {}, cb_st_4e
    m.destroy()
_run_r45_4()
worker_gc()
assert live_tk_and_app() == [], live_tk_and_app()

# ------------------------------------------------------------------------------
# 5. NEON-R45-5: Non-LIFO App._finish_close() released_rce pins (M18 + destroy_exc)
#    asserted directly BEFORE worker_gc() / m.destroy()
# ------------------------------------------------------------------------------
def _run_r45_5_m18():
    m = orig_tk()
    t5, t6 = tk.Toplevel(m), tk.Toplevel(m)
    t5._self_cycle = t5
    lk5, lk6 = SimLink(clock=ManualClock()), SimLink(clock=ManualClock())
    app5, app6 = app_main.App(t5, HandClient(lk5), lk5), app_main.App(t6, HandClient(lk6), lk6)
    app5.__enter__()
    cb_st_56 = app5._enter_stack[-1][6]
    w_t5 = weakref.ref(t5)
    box5 = [app5, t5, lk5]
    del app5, t5, lk5
    pre_obs = []
    def _release_app5_during_close(ev):
        if ev.widget is t6 and box5:
            a5 = box5[0]
            box5.clear()
            a5.__exit__(None, None, None)
            del a5
            pre_obs.append(w_t5() is not None)
            cb_st_56["had_exc"] = True
            cb_st_56["destroy_exc"] = RuntimeError("stale_m18")
            cb_st_56["destroy_excs"][-2] = RuntimeError("stale_m18_map")
    t6.bind("<Destroy>", _release_app5_during_close, add="+")
    app6.close()
    assert pre_obs == [True], pre_obs
    assert w_t5() is None, "M18: non-LIFO last-holder app6.close() must collect cyclic t5 on GUI thread"
    assert cb_st_56["destroy_exc"] is None and cb_st_56["destroy_excs"] == {}, cb_st_56
    assert "report_callback_exception" not in m.__dict__
    del t6, app6, lk6, cb_st_56
    m.destroy()
_run_r45_5_m18()
worker_gc()
assert live_tk_and_app() == [], live_tk_and_app()
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr)
    assert "Tcl_AsyncDelete" not in res.stderr and "Fatal Python error" not in res.stderr, res.stderr
