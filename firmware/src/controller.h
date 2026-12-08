// hand1 command protocol and safety rules (docs/decisions.md E2-E5). Hardware-free: the
// firmware passes in an Output that drives the PCA9685 boards; the host tests pass a fake.
//
// Commands, one per line (docs/wiring.md):
//   S <joint> <deg>     set one joint goal (joint: J01..J18, 1..18 or its name)
//   P <18 x deg>        set every joint goal at once (all-or-nothing)
//   H                   heartbeat
//   E                   enable outputs (required after boot, X, a timeout, a lost rail or a board fault). Every target
//                       jumps to its goal, the latest pose the host sent, so send the pose first: after any stop, E
//                       is refused until a P has arrived since it (after boot the goals are home). From off, both
//                       PCA9685 are set up again and read back, and every channel is written before OE goes low.
//                       Refused while a PCA9685 does not answer or the servo rail is below RAIL_MIN_V. While on, E
//                       only reads the boards and the rail back, and a failure stops the hand.
//   X                   stop: every output off, OE high
//   Q                   query: enabled, stop reason, ms since the last H, S, P or E, targets | estimates
//   L                   list joint limits
//   C <joint> <trim>    set a calibration trim (while on, once the joint's pose has arrived, the pulse moves to it at
//                       TRIM_SLEW_DEG_PER_S servo degrees per second); C ? lists, C R resets, C S saves to flash (refused while on)
//   V                   firmware name and version; optional 1..64-char ASCII alphanumeric sync tag (V <seq>) echoes <seq> (read-only)
// Goals are clamped to the joint limits. Targets slew towards goals at SLEW_DEG_PER_S.
// With no accepted H, S, P or E for COMMAND_TIMEOUT_MS while enabled (other commands do not count), the servo rail below RAIL_MIN_V for
// RAIL_LOW_PERIODS control periods, or a PCA9685 that does not take a write or no longer reads back as set up
// (checked every control period), every output goes off and stays off until the next E.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "../config.h"
#include "calibration.hpp"

namespace hand1 {

static constexpr size_t SYNC_TAG_MAX_LEN = 64;  // max V <seq> sync tag length (CARBON-R19-2)

class Output {
 public:
  virtual ~Output() {}
  virtual bool set_pulse(uint8_t board, uint8_t channel, uint16_t us) = 0;  // false if the board did not take it
  virtual void all_off() = 0;         // OE high, then every channel full off
  virtual void enable_outputs() = 0;  // OE low
  virtual bool save_calibration(const Calibration &c) = 0;
  virtual bool board_setup(uint8_t board) = 0;  // set up from scratch, every channel off, and read back; only with OE high
  virtual bool board_check(uint8_t board) = 0;  // read back, writing nothing: true if the board is still as set up
  virtual float rail_volts() = 0;               // the servo rail, volts
};

// Splits the serial byte stream into command lines (docs/wiring.md section 5). Hardware-free.
class LineReader {
 public:
  enum Result { NONE, LINE, TOO_LONG, BAD_BYTE };  // a line too long, or holding a NUL, is dropped whole with one ERR
  LineReader() : len_(0), too_long_(false), bad_byte_(false) { buf_[0] = '\0'; }
  void reset() {
    len_ = 0;
    too_long_ = false;
    bad_byte_ = false;
    buf_[0] = '\0';
  }
  // Discard partial line state and up to max_bytes unread RX bytes when the USB CDC host disconnects
  // (CARBON-R12-2), bounded so the control tick and watchdog stay on schedule.
  template <class Source>
  void discard(Source &src, size_t max_bytes) {
    reset();
    for (size_t n = 0; n < max_bytes && src.available() > 0; ++n) (void)src.read();
  }
  Result feed(char c);
  const char *line() const { return buf_; }  // the last LINE, without its line end
  // Read at most max_bytes from src, stopping after the first line ends, so a flood of bytes cannot hold one loop pass:
  // the control tick and the watchdog reset run between passes (review 2026-12-02, M16).
  template <class Source>
  Result pump(Source &src, size_t max_bytes) {
    for (size_t n = 0; n < max_bytes && src.available() > 0; ++n) {
      const Result r = feed((char)src.read());
      if (r != NONE) return r;
    }
    return NONE;
  }

 private:
  char buf_[LINE_MAX_LEN + 1];
  size_t len_;
  bool too_long_, bad_byte_;
};

class Controller {
 public:
  explicit Controller(Output &out);
  // Load trims (an invalid record is ignored), set every joint home, outputs off.
  void begin(const Calibration *stored, uint32_t now_ms);
  // Handle one command line; write a reply without a newline. True if it was accepted.
  bool handle(const char *line, uint32_t now_ms, char *reply, size_t cap);
  // Call every CONTROL_PERIOD_MS: timeout check, slew, estimate, PWM update.
  void tick(uint32_t now_ms);

  bool enabled() const { return enabled_; }
  const char *stop_reason() const { return reason_; }
  float goal(int j) const { return goal_[j]; }
  float target(int j) const { return target_[j]; }
  float estimate(int j) const { return est_[j]; }
  float trim(int j) const { return cal_.trim[j]; }
  float trim_now(int j) const { return trim_now_[j]; }  // the trim the pulses use this tick

 private:
  void stop(const char *reason);
  int write_all(const float *q, const float *trims);  // -1, or the board of the first write that was not taken

  Output &out_;
  Calibration cal_;
  float goal_[NUM_JOINTS];
  float target_[NUM_JOINTS];
  float est_[NUM_JOINTS];
  float trim_now_[NUM_JOINTS];  // the trims the pulses use: while on they slew to the set ones (review 2026-12-02, M16)
  bool enabled_;
  bool need_pose_;  // a stop since the last P: the goals may be the pose the hand was stopped in
  uint8_t low_rail_;  // control periods in a row with the rail below RAIL_MIN_V
  const char *reason_;
  uint32_t last_cmd_ms_;
  uint32_t last_tick_ms_;
};

}  // namespace hand1
