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
