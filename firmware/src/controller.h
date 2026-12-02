// hand1 command protocol and safety rules (docs/decisions.md E2-E5). Hardware-free: the
// firmware passes in an Output that drives the PCA9685 boards; the host tests pass a fake.
//
// Commands, one per line (docs/wiring.md):
//   S <joint> <deg>     set one joint goal (joint: J01..J18, 1..18 or its name)
//   P <18 x deg>        set every joint goal at once (all-or-nothing)
//   H                   heartbeat
//   E                   enable outputs (required after boot, X, a timeout or a lost rail). Every target jumps to
//                       its goal, the latest pose the host sent, so send the pose first. Refused while a PCA9685
//                       does not answer or the servo rail is below RAIL_MIN_V.
//   X                   stop: every output off, OE high
//   Q                   query: enabled, stop reason, ms since last command, targets | estimates
//   L                   list joint limits
//   C <joint> <trim>    set a calibration trim; C ? lists, C R resets, C S saves to flash
//   V                   firmware name and version
// Goals are clamped to the joint limits. Targets slew towards goals at SLEW_DEG_PER_S.
// With no valid command for COMMAND_TIMEOUT_MS while enabled, or the servo rail below RAIL_MIN_V for
// RAIL_LOW_PERIODS control periods, every output goes off and stays off until the next E.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "../config.h"
#include "calibration.hpp"

namespace hand1 {

class Output {
 public:
  virtual ~Output() {}
  virtual void set_pulse(uint8_t board, uint8_t channel, uint16_t us) = 0;
  virtual void all_off() = 0;         // OE high, then every channel full off
  virtual void enable_outputs() = 0;  // OE low
  virtual bool save_calibration(const Calibration &c) = 0;
  virtual bool board_ready(uint8_t board) = 0;  // true if the board answers; one that failed is set up again first
  virtual float rail_volts() = 0;               // the servo rail, volts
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

 private:
  void stop(const char *reason);
  void write_all();

  Output &out_;
  Calibration cal_;
  float goal_[NUM_JOINTS];
  float target_[NUM_JOINTS];
  float est_[NUM_JOINTS];
  bool enabled_;
  uint8_t low_rail_;  // control periods in a row with the rail below RAIL_MIN_V
  const char *reason_;
  uint32_t last_cmd_ms_;
  uint32_t last_tick_ms_;
};

}  // namespace hand1
