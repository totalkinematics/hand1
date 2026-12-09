#include "controller.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

#include "kinematics.h"

namespace hand1 {
namespace {

// Reply builder with fixed-point float output, so it needs no printf float support.
class Writer {
 public:
  Writer(char *buf, size_t cap) : buf_(buf), cap_(cap), len_(0) {
    if (cap_) buf_[0] = '\0';
  }
  void put(const char *s) {
    while (*s) ch(*s++);
  }
  void ch(char c) {
    if (len_ + 1 < cap_) {
      buf_[len_++] = c;
      buf_[len_] = '\0';
    }
  }
  void num(unsigned long v) {
    char t[24];  // 20 digits hold a 64-bit unsigned long on the host
    int n = 0;
    do {
      t[n++] = (char)('0' + v % 10);
      v /= 10;
    } while (v && n < 24);
    while (n) ch(t[--n]);
  }
  void fixed2(float v) {
    if (!(v > -2.0e7f && v < 2.0e7f)) {  // NaN, inf or too large: converting it to long is undefined
      put("nan");
      return;
    }
    long c = (long)(v * 100.0f + (v >= 0.0f ? 0.5f : -0.5f));
    if (c < 0) {
      ch('-');
      c = -c;
    }
    num((unsigned long)(c / 100));
    ch('.');
    ch((char)('0' + (c / 10) % 10));
    ch((char)('0' + c % 10));
  }

 private:
  char *buf_;
  size_t cap_;
  size_t len_;
};

bool is_sep(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ','; }

// Split in place on spaces, tabs and commas. Returns the token count, or -1 if too many.
int split(char *s, char **tok, int max_tok) {
  int n = 0;
  while (*s) {
    while (*s && is_sep(*s)) *s++ = '\0';
    if (!*s) break;
    if (n == max_tok) return -1;
    tok[n++] = s;
    while (*s && !is_sep(*s)) ++s;
  }
  return n;
}

bool parse_float(const char *s, float *out) {
  // Plain decimals only: strtod would also take hex (0x10), "nan" and "inf".
  for (const char *p = s; *p; ++p) {
    if (!(isdigit((unsigned char)*p) || *p == '+' || *p == '-' || *p == '.' || *p == 'e' || *p == 'E')) return false;
  }
  char *end = nullptr;
  double d = strtod(s, &end);
  if (end == s || *end != '\0' || !(d > -1.0e7 && d < 1.0e7)) return false;
  // Match RP2040 semantics identically on host and Pico (OPUS-R5-1): Pico's newlib strtof is
  // (float)strtod and its ROM double-to-float flushes subnormals, so parse as double, flush tiny
  // magnitudes (< 1e-30) to 0.0, then narrow to float32.
  if (d > -1.0e-30 && d < 1.0e-30) d = 0.0;
  const float v = static_cast<float>(d);
  if (!(v > -1.0e6f && v < 1.0e6f)) return false;
  *out = v;
  return true;
}

// J01..J18, 1..18 or the joint name. Returns the index, or -1.
int parse_joint(const char *s) {
  const char *p = s;
  if (*p == 'J' || *p == 'j') ++p;
  if (*p && (isdigit((unsigned char)*p) || *p == '+' || *p == '-')) {
    char *end = nullptr;
    const long n = strtol(p, &end, 10);
    if (end != p && *end == '\0') return (n >= 1 && n <= NUM_JOINTS) ? (int)n - 1 : -1;
  }
  for (int j = 0; j < NUM_JOINTS; ++j) {
    if (strcmp(s, JOINTS[j].name) == 0) return j;
  }
  return -1;
}

bool is_word(const char *s, char c) { return toupper((unsigned char)s[0]) == c && s[1] == '\0'; }

bool is_alnum_token(const char *s, size_t max_len) {
  size_t n = 0;
  for (const char *p = s; *p; ++p) {
    if (++n > max_len) return false;
    const unsigned char c = (unsigned char)*p;
    const bool ok = (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    if (!ok) return false;
  }
  return n > 0;
}

}  // namespace

LineReader::Result LineReader::feed(char c) {
  if (c == '\n' || c == '\r') {
    const Result r = too_long_ ? TOO_LONG : bad_byte_ ? BAD_BYTE : len_ > 0 ? LINE : NONE;
    buf_[len_] = '\0';
    len_ = 0;
    too_long_ = bad_byte_ = false;
    return r;
  }
  if (c == '\0') {
    bad_byte_ = true;  // a NUL would end the line early and run the part before it
  } else if (len_ < LINE_MAX_LEN) {
    buf_[len_++] = c;
  } else {
    too_long_ = true;
  }
  return NONE;
}

Controller::Controller(Output &out) : out_(out), enabled_(false), need_pose_(false), low_rail_(0), reason_("boot"), last_cmd_ms_(0), last_tick_ms_(0) {
  cal_reset(cal_);
  for (int j = 0; j < NUM_JOINTS; ++j) {
    goal_[j] = target_[j] = est_[j] = JOINTS[j].home;
    trim_now_[j] = 0.0f;
  }
}

void Controller::begin(const Calibration *stored, uint32_t now_ms) {
  if (stored && cal_valid(*stored)) {
    cal_ = *stored;
  } else {
    cal_reset(cal_);
  }
  for (int j = 0; j < NUM_JOINTS; ++j) {
    goal_[j] = target_[j] = est_[j] = JOINTS[j].home;
    trim_now_[j] = cal_.trim[j];
  }
  last_cmd_ms_ = last_tick_ms_ = now_ms;
  enabled_ = true;  // so stop() runs its full shutdown path
  stop("boot");
  need_pose_ = false;  // the goals are home
}

void Controller::stop(const char *reason) {
  enabled_ = false;
  reason_ = reason;  // the goals stay, but the next E waits for a new P (review 2026-12-02, C17)
  need_pose_ = true;
  out_.all_off();
}

int Controller::write_all(const float *q, const float *trims) {
  for (int j = 0; j < NUM_JOINTS; ++j) {
    const JointConfig &c = JOINTS[j];
    if (!out_.set_pulse(c.board, c.channel, pulse_us(servo_deg(j, q, trims[j])))) return c.board;
  }
  return -1;
}

void Controller::tick(uint32_t now_ms) {
  uint32_t dt_ms = now_ms - last_tick_ms_;
  last_tick_ms_ = now_ms;
  if (dt_ms > 100) dt_ms = 100;  // a stalled loop must not turn into one big step
  if (!enabled_) return;
  if (now_ms - last_cmd_ms_ > COMMAND_TIMEOUT_MS) {
    stop("timeout");
    return;
  }
  if (!(out_.rail_volts() >= RAIL_MIN_V)) {
    if (++low_rail_ >= RAIL_LOW_PERIODS) {
      stop("rail");
      return;
    }
  } else {
    low_rail_ = 0;
  }
  const float dt = (float)dt_ms / 1000.0f;
  for (int j = 0; j < NUM_JOINTS; ++j) {
    // A trim slews in, in servo degrees, only on a joint whose pose has arrived, so the two slews never add
    // (Neon re-check 2026-12-02, hand1-code-4 F1).
    if (target_[j] == goal_[j]) trim_now_[j] = approach(trim_now_[j], cal_.trim[j], TRIM_SLEW_DEG_PER_S * dt);
    target_[j] = approach(target_[j], goal_[j], SLEW_DEG_PER_S * dt);
    est_[j] = approach(est_[j], target_[j], JOINTS[j].speed * dt / JOINTS[j].ratio);  // joint space: the ratio is a magnitude, the sign is not in it (E9)
  }
  // A write the board did not take, or a board that reads back reset (its supply dipped: asleep, no pulses), stops
  // the whole hand, so one board never drives on alone (review 2026-12-02, C16).
  int dead = write_all(target_, trim_now_);
  for (int b = 0; b < NUM_BOARDS && dead < 0; ++b) {
    if (!out_.board_check((uint8_t)b)) dead = b;
  }
  if (dead >= 0) stop("board");
}

bool Controller::handle(const char *line, uint32_t now_ms, char *reply, size_t cap) {
  // Enforce the command timeout before accepting any command that arrived past COMMAND_TIMEOUT_MS,
  // even before the next CONTROL_PERIOD_MS tick boundary (Audit 2026-12-07, hand1-firmware-app-7).
  if (enabled_ && now_ms - last_cmd_ms_ > COMMAND_TIMEOUT_MS) stop("timeout");
  Writer w(reply, cap);
  const size_t n = strlen(line);
  if (n > LINE_MAX_LEN) {
    w.put("ERR line too long");
    return false;
  }
  char buf[LINE_MAX_LEN + 1];
  memcpy(buf, line, n + 1);
  char *tok[NUM_JOINTS + 2];
  const int nt = split(buf, tok, NUM_JOINTS + 2);
  if (nt < 0) {
    w.put("ERR too many fields");
    return false;
  }
  if (nt == 0) {
    w.put("ERR empty command");
    return false;
  }
  if (tok[0][1] != '\0') {
    w.put("ERR unknown command");
    return false;
  }
  const char cmd = (char)toupper((unsigned char)tok[0][0]);
  const uint32_t since = now_ms - last_cmd_ms_;
  bool ok = false;

  if (cmd == 'H' && nt == 1) {
    w.put("OK H");
    ok = true;
  } else if (cmd == 'V' && (nt == 1 || (nt == 2 && is_alnum_token(tok[1], SYNC_TAG_MAX_LEN)))) {
    w.put("V " HAND1_NAME " " HAND1_VERSION);
    if (nt == 2) {
      w.ch(' ');
      w.put(tok[1]);
    }
    ok = true;
  } else if (cmd == 'E' && nt == 1) {
    // From off, each board is set up from scratch and read back; the outputs are off, so that moves nothing. While on,
    // the boards are only read back: setting one up would put it to sleep with its outputs live (review 2026-12-02, C16).
    int dead = -1;
    for (int b = 0; b < NUM_BOARDS && dead < 0; ++b) {
      if (!(enabled_ ? out_.board_check((uint8_t)b) : out_.board_setup((uint8_t)b))) dead = b;
    }
    const float rail = out_.rail_volts();
    if (dead < 0 && rail >= RAIL_MIN_V && !enabled_ && !need_pose_) {
      // The servos go straight to the latest pose the host sent, never back to the pose at the stop (H1E-05). Every
      // channel is written while OE is still high, so no output starts on an old or half-written value (review
      // 2026-12-02, C17). Commit target_ and trim_now_ only after every channel succeeds (Audit 2026-12-07,
      // hand1-firmware-app-8).
      dead = write_all(goal_, cal_.trim);
      if (dead >= 0) {
        out_.all_off();
      } else {
        for (int j = 0; j < NUM_JOINTS; ++j) {
          target_[j] = goal_[j];
          trim_now_[j] = cal_.trim[j];
        }
      }
    }
    if (dead >= 0) {
      if (enabled_) stop("board");  // a redundant E that finds a board gone stops the hand (review 2026-12-02, M16)
      w.put("ERR board ");
      w.ch((char)('A' + dead));
      w.put(" not answering");
    } else if (!(rail >= RAIL_MIN_V)) {
      if (enabled_) stop("rail");
      w.put("ERR no servo power: rail ");
      w.fixed2(rail);
      w.put(" V, needs ");
      w.fixed2(RAIL_MIN_V);
      w.put(" V");
    } else if (!enabled_ && need_pose_) {
      // The goals may be the grasp the hand was stopped in, and E moves every servo at once and unslewed: a host that
      // only re-sends E after a stop must not drive the hand back into it (review 2026-12-02, C17).
      w.put("ERR send P first: after a stop E needs a new pose");
    } else {
      if (!enabled_) out_.enable_outputs();  // already on, nothing changes and the targets keep slewing
      enabled_ = true;
      low_rail_ = 0;
      reason_ = "none";
      last_cmd_ms_ = now_ms;
      w.put("OK E");
      ok = true;
    }
  } else if (cmd == 'X' && nt == 1) {
    stop("host");
    w.put("OK X");
    ok = true;
  } else if (cmd == 'S' && nt == 3) {
    const int j = parse_joint(tok[1]);
    float v = 0.0f;
    if (j < 0) {
      w.put("ERR unknown joint");
    } else if (!parse_float(tok[2], &v)) {
      w.put("ERR bad angle");
    } else {
      const float c = clamp_joint(j, v);
      goal_[j] = c;
      w.put("OK S ");
      w.put(JOINTS[j].code);
      w.ch(' ');
      w.fixed2(c);
      if (c != v) w.put(" clamped");
      ok = true;
    }
  } else if (cmd == 'P' && nt == NUM_JOINTS + 1) {
    float v[NUM_JOINTS];
    int bad = -1;
    for (int j = 0; j < NUM_JOINTS && bad < 0; ++j) {
      if (!parse_float(tok[j + 1], &v[j])) bad = j;
    }
    if (bad >= 0) {
      w.put("ERR bad angle for ");
      w.put(JOINTS[bad].code);
    } else {
      unsigned long clamped = 0;
      for (int j = 0; j < NUM_JOINTS; ++j) {
        const float c = clamp_joint(j, v[j]);
        if (c != v[j]) ++clamped;
        goal_[j] = c;
      }
      need_pose_ = false;
      w.put("OK P clamped=");
      w.num(clamped);
      ok = true;
    }
  } else if (cmd == 'Q' && nt == 1) {
    w.put("Q ");
    w.ch(enabled_ ? '1' : '0');
    w.ch(' ');
    w.put(reason_);
    w.ch(' ');
    w.num(since);
    for (int j = 0; j < NUM_JOINTS; ++j) {
      w.ch(' ');
      w.fixed2(target_[j]);
    }
    w.put(" |");
    for (int j = 0; j < NUM_JOINTS; ++j) {
      w.ch(' ');
      w.fixed2(est_[j]);
    }
    ok = true;
  } else if (cmd == 'L' && nt == 1) {
    w.put("L");
    for (int j = 0; j < NUM_JOINTS; ++j) {
      if (j) w.ch(';');
      w.ch(' ');
      w.put(JOINTS[j].code);
      w.ch(' ');
      w.put(JOINTS[j].name);
      w.ch(' ');
      w.fixed2(JOINTS[j].lo);
      w.ch(' ');
      w.fixed2(JOINTS[j].hi);
      w.ch(' ');
      w.fixed2(JOINTS[j].home);
    }
    ok = true;
  } else if (cmd == 'C' && nt == 2 && strcmp(tok[1], "?") == 0) {
    w.put("C");
    for (int j = 0; j < NUM_JOINTS; ++j) {
      w.ch(' ');
      w.fixed2(cal_.trim[j]);
    }
    ok = true;
  } else if (cmd == 'C' && nt == 2 && is_word(tok[1], 'R')) {
    cal_reset(cal_);  // while on, tick() slews the pulses to it
    w.put("OK C R");
    ok = true;
  } else if (cmd == 'C' && nt == 2 && is_word(tok[1], 'S')) {
    if (enabled_) {
      // Writing flash stops interrupts and the other core for tens of milliseconds: not with the servos live
      // (review 2026-12-02, M16).
      w.put("ERR stop first: C S writes flash");
    } else if (out_.save_calibration(cal_)) {
      w.put("OK C S");
      ok = true;
    } else {
      w.put("ERR calibration save failed");
    }
  } else if (cmd == 'C' && nt == 3) {
    const int j = parse_joint(tok[1]);
    float v = 0.0f;
    if (j < 0) {
      w.put("ERR unknown joint");
    } else if (!parse_float(tok[2], &v)) {
      w.put("ERR bad trim");
    } else if (!cal_set(cal_, j, v)) {
      w.put("ERR trim outside +/-");
      w.fixed2(CAL_TRIM_LIMIT_DEG);
    } else {  // while on, tick() slews the pulse to it
      w.put("OK C ");
      w.put(JOINTS[j].code);
      w.ch(' ');
      w.fixed2(v);
      ok = true;
    }
  } else {
    w.put("ERR unknown command or wrong arguments");
  }
  // Only a command that drives the hand keeps it on. A query (Q, L, V, C ?), a trim or X does not, so a monitor that
  // polls Q while the stream that drives the hand has died cannot hold the outputs on (review 2026-12-02, M16).
  if (ok && (cmd == 'H' || cmd == 'S' || cmd == 'P' || cmd == 'E')) last_cmd_ms_ = now_ms;
  return ok;
}

}  // namespace hand1
