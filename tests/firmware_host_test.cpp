// Host-side unit tests for the hardware-free firmware core (decisions E2-E5).
// Built and run by tests/test_firmware.py with the Mac's C++ compiler.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#include "src/calibration.hpp"
#include "src/controller.h"
#include "src/kinematics.h"
#include "src/pca9685_regs.h"
#include "src/serial_tx.hpp"

static int failures = 0, checks = 0;
#define CHECK(cond)                                              \
  do {                                                           \
    ++checks;                                                    \
    if (!(cond)) {                                               \
      ++failures;                                                \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    }                                                            \
  } while (0)

struct Fake : hand1::Output {
  int pulses = 0, offs = 0, saves = 0;
  int pulses_at_enable = -1;  // pulses written when OE last went low
  bool oe = false;
  uint16_t last_us[NUM_BOARDS][16] = {};
  float rail = 5.5f;              // the servo rail, present
  bool answers[NUM_BOARDS] = {};  // which boards answer on I2C, set in the constructor
  bool set_up[NUM_BOARDS] = {};   // false: the board answers but lost its setup (its supply dipped)
  int setups[NUM_BOARDS] = {};    // how often the controller set each board up from scratch
  int checks[NUM_BOARDS] = {};    // how often it read each board back
  Fake() {
    for (bool &a : answers) a = true;
    for (bool &s : set_up) s = true;
  }
  bool set_pulse(uint8_t b, uint8_t ch, uint16_t us) override {
    if (!answers[b]) return false;
    ++pulses;
    last_us[b][ch] = us;
    return true;
  }
  void all_off() override {
    ++offs;
    oe = false;
  }
  void enable_outputs() override {
    oe = true;
    pulses_at_enable = pulses;
  }
  bool save_calibration(const hand1::Calibration &) override {
    ++saves;
    return true;
  }
  bool board_setup(uint8_t b) override {
    ++setups[b];
    if (answers[b]) set_up[b] = true;
    return answers[b];
  }
  bool board_check(uint8_t b) override {
    ++checks[b];
    return answers[b] && set_up[b];
  }
  float rail_volts() override { return rail; }
};

static bool near(float a, float b, float tol = 0.01f) { return std::fabs(a - b) <= tol; }
static bool same_us(uint16_t a, uint16_t b) { return a > b ? a - b <= 1 : b - a <= 1; }  // a half microsecond may round either way
static float at_mid(int j) { return 0.5f * (JOINTS[j].lo + JOINTS[j].hi); }
// Joint j's servo angle at deg with every other joint at its mid-range, where no cross term acts (decisions L5).
static float sd(int j, float deg, float trim) {
  float q[NUM_JOINTS];
  for (int k = 0; k < NUM_JOINTS; ++k) q[k] = at_mid(k);
  q[j] = deg;
  return hand1::servo_deg(j, q, trim);
}
// Joint j's servo angle with every joint at its mid-range plus d: its own ratio and its cross term both act.
static float all_up_deg(int j, float d, float trim) {
  const JointConfig &k = JOINTS[j];
  return 90.0f + (float)k.sign * ((k.ratio + k.cross) * d + trim);
}

static void test_mapping() {
  using namespace hand1;
  CHECK(clamp_joint(0, 40.0f) == 15.0f);   // J01 index abduction +/-15
  CHECK(clamp_joint(0, -40.0f) == -15.0f);
  CHECK(clamp_joint(17, NAN) == 0.0f);     // NaN goes home
  // J18 is direct, +/-90 over the servo's whole travel. Its sign says which end a rising angle goes to (E9).
  const float s18 = (float)JOINTS[17].sign, s13 = (float)JOINTS[12].sign;
  CHECK(near(sd(17, -90.0f, 0.0f), 90.0f - s18 * 90.0f));
  CHECK(near(sd(17, 90.0f, 0.0f), 90.0f + s18 * 90.0f));
  CHECK(pulse_us(sd(17, -s18 * 90.0f, 0.0f)) == SERVO_PULSE_MIN_US);
  CHECK(pulse_us(sd(17, s18 * 90.0f, 0.0f)) == SERVO_PULSE_MAX_US);
  CHECK(pulse_us(90.0f) == 1500);
  CHECK(near(sd(12, 0.0f, 0.0f), 90.0f - s13 * 67.5f));    // J13 thumb rotation, 1.5 ratio: 67.5 either side of centre
  CHECK(near(sd(12, 90.0f, 0.0f), 90.0f + s13 * 67.5f));
  CHECK(near(sd(17, 0.0f, 5.0f), 90.0f + s18 * 5.0f));     // calibration trim adds servo degrees, the way the joint rises
  CHECK(near(coupled_deg(2, 100.0f), 70.0f));       // index PIP 100 -> DIP 70
  CHECK(near(coupled_deg(14, 80.0f), 70.0f));       // thumb MCP 80 -> IP 70
  CHECK(coupled_deg(1, 90.0f) == 0.0f);             // MCP flex drives nothing
}

// Decisions E9: every joint has a sign. A rising joint angle moves the pulse to the sign's side of the centre by
// ratio x angle, the ratio stays a magnitude, and a trim goes the way the joint rises.
static void test_signs() {
  using namespace hand1;
  int plus = 0, minus = 0;
  for (int j = 0; j < NUM_JOINTS; ++j) {
    const JointConfig &c = JOINTS[j];
    const float mid = 0.5f * (c.lo + c.hi), s = (float)c.sign;
    CHECK(c.sign == 1 || c.sign == -1);
    CHECK(c.ratio > 0.0f);
    (c.sign > 0 ? plus : minus) += 1;
    CHECK(pulse_us(sd(j, mid, 0.0f)) == 1500);                          // mid-range is the centre whatever the sign
    CHECK(near(sd(j, mid + 10.0f, 0.0f), 90.0f + s * c.ratio * 10.0f)); // +10 joint degrees: ratio x 10, on the sign's side
    CHECK(near(sd(j, mid - 10.0f, 0.0f), 90.0f - s * c.ratio * 10.0f));
    CHECK(c.sign > 0 ? pulse_us(sd(j, mid + 10.0f, 0.0f)) > 1500 : pulse_us(sd(j, mid + 10.0f, 0.0f)) < 1500);
    CHECK(c.sign > 0 ? pulse_us(sd(j, mid - 10.0f, 0.0f)) < 1500 : pulse_us(sd(j, mid - 10.0f, 0.0f)) > 1500);
    CHECK(near(sd(j, mid, 5.0f), 90.0f + s * 5.0f));                    // a trim is servo degrees, the way the joint rises
    CHECK(near(sd(j, mid + 10.0f, 5.0f), 90.0f + s * (c.ratio * 10.0f + 5.0f)));
    CHECK((sd(j, mid, 5.0f) > 90.0f) == (sd(j, mid + 10.0f, 0.0f) > 90.0f));
    CHECK(sd(j, c.lo, 0.0f) >= 0.0f && sd(j, c.hi, 0.0f) <= SERVO_RANGE_DEG);
    CHECK(near(sd(j, c.lo, 0.0f) + sd(j, c.hi, 0.0f), SERVO_RANGE_DEG));   // the two limits mirror about the centre
  }
  CHECK(plus > 0 && minus > 0);  // the spools of a row mirror each other, so both signs are in the table
}

// The slew limit and the open-loop estimate work in joint space on magnitudes: a joint of either sign slews and
// is estimated the same way, and only its pulse goes to the other side of the centre (decisions E5, E8, E9).
static void test_signed_outputs_unsigned_estimate() {
  Fake f;
  hand1::Controller c(f);
  char r[REPLY_MAX_LEN];
  c.begin(nullptr, 0);
  CHECK(c.handle("E", 0, r, sizeof r));
  std::string mid = "P", up = "P";
  char num[32];
  for (int j = 0; j < NUM_JOINTS; ++j) {
    const float m = 0.5f * (JOINTS[j].lo + JOINTS[j].hi);
    std::snprintf(num, sizeof num, " %.2f", (double)m);
    mid += num;
    std::snprintf(num, sizeof num, " %.2f", (double)(m + 10.0f));
    up += num;
  }
  uint32_t t = 0;
  CHECK(c.handle(mid.c_str(), t, r, sizeof r));
  for (int i = 0; i < 200; ++i) {  // 2 s: every target and estimate at mid-range
    c.tick(t += 10);
    if (i % 10 == 0) CHECK(c.handle("H", t, r, sizeof r));
  }
  for (int j = 0; j < NUM_JOINTS; ++j) {
    const float m = 0.5f * (JOINTS[j].lo + JOINTS[j].hi);
    CHECK(near(c.target(j), m) && near(c.estimate(j), m));
    CHECK(f.last_us[JOINTS[j].board][JOINTS[j].channel] == 1500);
  }
  CHECK(c.handle(up.c_str(), t, r, sizeof r));
  c.tick(t += 10);  // one 10 ms tick: the target rises 3.6 degrees, the estimate by the servo's speed over the ratio if that is less
  for (int j = 0; j < NUM_JOINTS; ++j) {
    const JointConfig &k = JOINTS[j];
    const float m = 0.5f * (k.lo + k.hi), slew = SLEW_DEG_PER_S * 0.01f, speed = k.speed * 0.01f / k.ratio;
    CHECK(near(c.target(j) - m, slew, 0.001f));
    CHECK(near(c.estimate(j) - m, speed < slew ? speed : slew, 0.001f));       // up, by the same amount, for either sign
    const uint16_t us = f.last_us[k.board][k.channel];
    CHECK((float)k.sign * (k.ratio + k.cross) > 0.0f ? us > 1500 : us < 1500);  // the cross term rose too (L5)
    CHECK(same_us(us, hand1::pulse_us(all_up_deg(j, c.target(j) - m, 0.0f))));
  }
  for (int i = 0; i < 100; ++i) {
    c.tick(t += 10);
    if (i % 10 == 0) CHECK(c.handle("H", t, r, sizeof r));
  }
  for (int j = 0; j < NUM_JOINTS; ++j) {
    const JointConfig &k = JOINTS[j];
    const float m = 0.5f * (k.lo + k.hi);
    CHECK(near(c.target(j), m + 10.0f) && near(c.estimate(j), m + 10.0f, 0.02f));
    CHECK(same_us(f.last_us[k.board][k.channel], hand1::pulse_us(all_up_deg(j, 10.0f, 0.0f))));
  }
  // A trim of +5 servo degrees moves every pulse the way +10 joint degrees did, and moves no target or estimate. Set
  // while on, it is slewed in at TRIM_SLEW_DEG_PER_S servo degrees per second, so no horn jumps (review 2026-12-02,
  // M16; Neon re-check 2026-12-02, hand1-code-4 F1).
  uint16_t before[NUM_JOINTS];
  for (int j = 0; j < NUM_JOINTS; ++j) {
    const JointConfig &k = JOINTS[j];
    before[j] = f.last_us[k.board][k.channel];
    std::string cmd = std::string("C ") + k.code + " 5";
    CHECK(c.handle(cmd.c_str(), t, r, sizeof r) && near(c.trim(j), 5.0f));
    CHECK(f.last_us[k.board][k.channel] == before[j]);  // nothing moves until the next tick
  }
  c.tick(t += 10);
  for (int j = 0; j < NUM_JOINTS; ++j) {  // 0.6 of the 5 servo degrees in the first 10 ms
    const JointConfig &k = JOINTS[j];
    CHECK(same_us(f.last_us[k.board][k.channel], hand1::pulse_us(all_up_deg(j, 10.0f, TRIM_SLEW_DEG_PER_S * 0.01f))));
    // in joint degrees per second, a trim's slew stays inside E5 on every joint, however small its ratio
    CHECK(TRIM_SLEW_DEG_PER_S / k.ratio <= SLEW_DEG_PER_S);
  }
  for (int i = 0; i < 9; ++i) {
    CHECK(c.handle("H", t, r, sizeof r));
    c.tick(t += 10);
  }
  for (int j = 0; j < NUM_JOINTS; ++j) {
    const JointConfig &k = JOINTS[j];
    const uint16_t after = f.last_us[k.board][k.channel];
    CHECK(k.sign > 0 ? after > before[j] : after < before[j]);
    CHECK(same_us(after, hand1::pulse_us(all_up_deg(j, 10.0f, 5.0f))));
    CHECK(near(c.target(j), 0.5f * (k.lo + k.hi) + 10.0f));
  }
  // Saving to flash stops the Pico's interrupts for tens of milliseconds: refused while on.
  CHECK(!c.handle("C S", t, r, sizeof r) && std::strcmp(r, "ERR stop first: C S writes flash") == 0 && c.enabled());
  CHECK(c.handle("C R", t, r, sizeof r) && c.trim(0) == 0.0f);
  c.tick(t += 10);
  const JointConfig &k0 = JOINTS[0];
  CHECK(same_us(f.last_us[k0.board][k0.channel], hand1::pulse_us(all_up_deg(0, 10.0f, 5.0f - TRIM_SLEW_DEG_PER_S * 0.01f))));
  // A trim set while the pose moves waits for the pose to arrive, so the two slews never add (hand1-code-4 F1).
  for (int i = 0; i < 10; ++i) {
    CHECK(c.handle("H", t, r, sizeof r));
    c.tick(t += 10);
  }
  CHECK(c.trim_now(0) == 0.0f);
  std::string far = "P";
  for (int j = 0; j < NUM_JOINTS; ++j) far += " " + std::to_string(JOINTS[j].lo);
  CHECK(c.handle(far.c_str(), t, r, sizeof r));
  CHECK(c.handle((std::string("C ") + k0.code + " 5").c_str(), t, r, sizeof r));
  int moving = 0;
  while (!near(c.target(0), JOINTS[0].lo)) {
    c.tick(t += 10);
    CHECK(c.trim_now(0) == 0.0f);
    CHECK(c.handle("H", t, r, sizeof r));
    CHECK(++moving < 100);
  }
  c.tick(t += 10);
  CHECK(near(c.trim_now(0), TRIM_SLEW_DEG_PER_S * 0.01f));
}

static void test_protocol_and_safety() {
  Fake f;
  hand1::Controller c(f);
  char r[REPLY_MAX_LEN];
  c.begin(nullptr, 0);
  CHECK(!c.enabled() && f.offs == 1 && !f.oe);                     // outputs off at boot
  c.tick(10);
  CHECK(f.pulses == 0);                                            // disabled: no PWM writes
  CHECK(c.handle("V", 10, r, sizeof r) && std::strcmp(r, "V hand1 " HAND1_VERSION) == 0);
  // NEON-R5-1 & CARBON-R19-2: V accepts an optional 1..64-char ASCII alphanumeric sync tag and echoes it verbatim (read-only).
  static_assert(hand1::SYNC_TAG_MAX_LEN == 64, "V <seq> sync tag max length");
  CHECK(c.handle("V 1", 10, r, sizeof r) && std::strcmp(r, "V hand1 " HAND1_VERSION " 1") == 0);
  CHECK(c.handle("v Ab9z0", 10, r, sizeof r) && std::strcmp(r, "V hand1 " HAND1_VERSION " Ab9z0") == 0);
  const std::string tag64 = "Ab09Ab09Ab09Ab09Ab09Ab09Ab09Ab09Ab09Ab09Ab09Ab09Ab09Ab09Ab09Ab09";
  const std::string want64 = std::string("V hand1 " HAND1_VERSION " ") + tag64;
  CHECK(tag64.size() == hand1::SYNC_TAG_MAX_LEN);
  CHECK(c.handle(("V " + tag64).c_str(), 10, r, sizeof r) && std::strcmp(r, want64.c_str()) == 0);
  CHECK(!c.handle(("V " + tag64 + "Z").c_str(), 10, r, sizeof r) &&
        std::strcmp(r, "ERR unknown command or wrong arguments") == 0);
  CHECK(!c.handle(("V " + std::string(200, 'A')).c_str(), 10, r, sizeof r) &&
        std::strcmp(r, "ERR unknown command or wrong arguments") == 0);
  CHECK(!c.handle("V -1", 10, r, sizeof r) && std::strcmp(r, "ERR unknown command or wrong arguments") == 0);
  CHECK(!c.handle("V 1!", 10, r, sizeof r) && std::strcmp(r, "ERR unknown command or wrong arguments") == 0);
  CHECK(!c.handle("V 1 2", 10, r, sizeof r) && std::strcmp(r, "ERR unknown command or wrong arguments") == 0);
  CHECK(!c.handle("V \xd9\xa1", 10, r, sizeof r) && std::strcmp(r, "ERR unknown command or wrong arguments") == 0);
  CHECK(c.handle("E", 10, r, sizeof r) && c.enabled() && f.oe);
  CHECK(f.pulses == NUM_JOINTS);                                   // E writes every channel
  CHECK(f.pulses_at_enable == NUM_JOINTS);                         // all of them before OE goes low (review 2026-12-02, C17)

  // Limits (E4): out-of-range goals are clamped and reported.
  CHECK(c.handle("S J01 40", 10, r, sizeof r) && std::strstr(r, "clamped"));
  CHECK(c.goal(0) == 15.0f);
  CHECK(c.handle("S pinky_mcp_abd -99", 10, r, sizeof r) && c.goal(9) == -20.0f);
  CHECK(!c.handle("S J19 1", 10, r, sizeof r));
  CHECK(!c.handle("S J02 abc", 10, r, sizeof r));
  // OPUS-R5-1: parse_float uses strtod + subnormal flush (< 1e-30 -> 0) + float32 narrowing (matching RP2040).
  CHECK(!c.handle("S J01 999999.96874999999999", 10, r, sizeof r) && std::strcmp(r, "ERR bad angle") == 0);
  CHECK(!c.handle("S J01 -999999.96874999999999", 10, r, sizeof r) && std::strcmp(r, "ERR bad angle") == 0);
  CHECK(c.handle("S J01 15.0000004768371582031251", 10, r, sizeof r) && std::strcmp(r, "OK S J01 15.00") == 0);
  CHECK(c.handle("S J02 90.0000038146972656250001", 10, r, sizeof r) && std::strcmp(r, "OK S J02 90.00") == 0);
  CHECK(c.handle("S J02 -1e-45", 10, r, sizeof r) && std::strcmp(r, "OK S J02 0.00") == 0);
  CHECK(!c.handle("S J01 1e39", 10, r, sizeof r) && std::strcmp(r, "ERR bad angle") == 0);
  CHECK(!c.handle("S J01 1e400", 10, r, sizeof r) && std::strcmp(r, "ERR bad angle") == 0);
  CHECK(c.handle("S J02 0", 10, r, sizeof r));  // restore J02 goal to 0 for P all-or-nothing check below

  // P is all-or-nothing.
  std::string bad = "P";
  for (int j = 0; j < NUM_JOINTS - 1; ++j) bad += " 10";
  bad += " x";
  CHECK(!c.handle(bad.c_str(), 10, r, sizeof r) && c.goal(1) == 0.0f);
  CHECK(!c.handle("P 1 2 3", 10, r, sizeof r));
  std::string good = "P";
  for (int j = 0; j < NUM_JOINTS; ++j) good += j == 1 ? " 90" : " 0";
  CHECK(c.handle(good.c_str(), 10, r, sizeof r) && c.goal(1) == 90.0f && c.goal(0) == 0.0f);

  // Slew (E5): 360 deg/s, so 100 ms moves the target 36 degrees.
  uint32_t t = 10;
  for (int i = 0; i < 10; ++i) c.tick(t += 10);
  CHECK(near(c.target(1), 36.0f, 0.05f));
  CHECK(c.estimate(1) <= c.target(1) + 1e-4f);
  CHECK(near(c.estimate(1), c.target(1), 0.05f));                  // an MG90S outruns the slew limit

  // Estimate (E8): each joint moves at its own servo's no-load speed over its ratio.
  // Wrist yaw is an MG996R at 364.9 deg/s through 3.197, so 100 ms moves it 11.41 degrees.
  CHECK(JOINTS[16].speed < JOINTS[1].speed && JOINTS[17].speed == JOINTS[16].speed);
  CHECK(c.handle("S J17 25", t, r, sizeof r));
  const float yaw0 = c.estimate(16);
  for (int i = 0; i < 10; ++i) c.tick(t += 10);
  CHECK(near(c.target(16), 25.0f, 0.05f));
  CHECK(near(c.estimate(16) - yaw0, JOINTS[16].speed / JOINTS[16].ratio * 0.1f, 0.05f));
  CHECK(near(c.estimate(16) - yaw0, 11.41f, 0.05f));

  // Timeout (E3): a heartbeat refreshes the timer; an invalid command does not, and nor does a query, a trim or a
  // listing (review 2026-12-02, M16): a monitor polling Q must not keep the hand on after its driver has gone.
  CHECK(c.handle("H", t, r, sizeof r));
  const uint32_t hb = t;
  CHECK(!c.handle("bogus", hb + 200, r, sizeof r));
  CHECK(c.handle("Q", hb + 100, r, sizeof r) && std::strncmp(r, "Q 1 none 100 ", 13) == 0);
  CHECK(c.handle("Q", hb + 200, r, sizeof r) && std::strncmp(r, "Q 1 none 200 ", 13) == 0);
  CHECK(c.handle("L", hb + 250, r, sizeof r) && c.handle("V", hb + 260, r, sizeof r) &&
        c.handle("V 42", hb + 265, r, sizeof r) && std::strcmp(r, "V hand1 " HAND1_VERSION " 42") == 0 &&
        c.handle("C ?", hb + 270, r, sizeof r));
  CHECK(c.handle("C J05 0", hb + 280, r, sizeof r));
  CHECK(c.handle("C R", hb + 290, r, sizeof r));  // nor does a trim reset (Neon re-check 2026-12-02, hand1-code-2 R2-2)
  while (t < hb + COMMAND_TIMEOUT_MS) c.tick(t += 10);
  CHECK(c.enabled());
  c.tick(t += 10);
  CHECK(!c.enabled() && std::strcmp(c.stop_reason(), "timeout") == 0 && !f.oe);
  const float held = c.target(1);
  const int pulses = f.pulses;
  for (int i = 0; i < 20; ++i) c.tick(t += 10);
  CHECK(f.pulses == pulses && c.target(1) == held);                // stays off until E
  CHECK(c.goal(1) == 90.0f);                                       // a stop keeps the host's goal: the next E goes there
  CHECK(c.handle("Q", t, r, sizeof r) && std::strncmp(r, "Q 0 timeout", 11) == 0);

  // After a stop, E waits for a new pose (review 2026-12-02, C17).
  CHECK(!c.handle("E", t, r, sizeof r) && !c.enabled() && !f.oe && std::strcmp(r, "ERR send P first: after a stop E needs a new pose") == 0);
  CHECK(c.handle(good.c_str(), t, r, sizeof r) && c.handle("E", t, r, sizeof r) && c.enabled());

  // X stops at once.
  CHECK(c.handle("X", t, r, sizeof r) && !c.enabled() && std::strcmp(c.stop_reason(), "host") == 0);

  // Calibration trims are bounded and saved through the output.
  CHECK(c.handle("C J02 1.5", t, r, sizeof r) && near(c.trim(1), 1.5f));
  CHECK(!c.handle("C J02 25", t, r, sizeof r) && near(c.trim(1), 1.5f));
  CHECK(c.handle("C S", t, r, sizeof r) && f.saves == 1);
  CHECK(c.handle("C R", t, r, sizeof r) && c.trim(1) == 0.0f);

  // Overlong lines are rejected.
  std::string longline(LINE_MAX_LEN + 10, 'H');
  CHECK(!c.handle(longline.c_str(), t, r, sizeof r));
  CHECK(c.handle("L", t, r, sizeof r) && std::strstr(r, "J18 forearm_roll -90.00 90.00 0.00"));
}

static std::string pose_cmd(float (*at)(int)) {
  std::string s = "P";
  char num[32];
  for (int j = 0; j < NUM_JOINTS; ++j) {
    std::snprintf(num, sizeof num, " %.2f", (double)at(j));
    s += num;
  }
  return s;
}
static float at_hi(int j) { return JOINTS[j].hi; }

// H1E-05: E sets every target to its goal, the latest pose the host sent, so it never returns the hand to the pose
// it had when it stopped. S and P while disabled are accepted with their usual replies and set that pose. Review
// 2026-12-02, C17: after a stop, E is refused until a P has arrived since it, so the goals of the pose the hand was
// stopped in are never driven to unslewed by an E alone; an S is not enough, the other goals would still be old.
static void test_enable_goes_to_the_latest_goal() {
  Fake f;
  hand1::Controller c(f);
  char r[REPLY_MAX_LEN];
  c.begin(nullptr, 0);
  uint32_t t = 0;
  CHECK(c.handle("E", t, r, sizeof r));
  CHECK(c.handle(pose_cmd(at_hi).c_str(), t, r, sizeof r));  // close every joint
  for (int i = 0; i < 10; ++i) c.tick(t += 10);               // 100 ms: stopped part way, short of the goals
  CHECK(c.handle("X", t, r, sizeof r) && !c.enabled());
  CHECK(c.target(1) < JOINTS[1].hi);

  // A pose sent while disabled is accepted as always, and E goes straight to it.
  CHECK(c.handle(pose_cmd(at_mid).c_str(), t, r, sizeof r) && std::strcmp(r, "OK P clamped=0") == 0);
  CHECK(c.handle("S J02 10", t, r, sizeof r) && std::strcmp(r, "OK S J02 10.00") == 0);
  CHECK(!c.enabled() && !f.oe);
  CHECK(c.handle("E", t, r, sizeof r) && c.enabled());
  float want[NUM_JOINTS];
  for (int j = 0; j < NUM_JOINTS; ++j) want[j] = j == 1 ? 10.0f : at_mid(j);
  for (int j = 0; j < NUM_JOINTS; ++j) {
    CHECK(c.goal(j) == want[j] && c.target(j) == want[j]);  // at once, before any tick
    CHECK(f.last_us[JOINTS[j].board][JOINTS[j].channel] == hand1::pulse_us(hand1::servo_deg(j, want, 0.0f)));
  }

  // Stopped again part way, with no new pose: E is refused and nothing moves. An S does not count; a P does.
  CHECK(c.handle(pose_cmd(at_hi).c_str(), t, r, sizeof r));
  c.tick(t += 10);
  CHECK(c.handle("X", t, r, sizeof r));
  const float stopped_at = c.target(1);
  CHECK(stopped_at < JOINTS[1].hi);
  const int pulses = f.pulses;
  CHECK(!c.handle("E", t, r, sizeof r) && std::strcmp(r, "ERR send P first: after a stop E needs a new pose") == 0);
  CHECK(!c.enabled() && !f.oe && f.pulses == pulses && c.target(1) == stopped_at);
  CHECK(c.handle("S J02 10", t, r, sizeof r) && !c.handle("E", t, r, sizeof r) && !c.enabled());
  CHECK(c.handle(pose_cmd(at_hi).c_str(), t, r, sizeof r) && c.handle("E", t, r, sizeof r));
  for (int j = 0; j < NUM_JOINTS; ++j) CHECK(c.target(j) == JOINTS[j].hi);
  // A timeout is a stop like X.
  for (int i = 0; i < 40; ++i) c.tick(t += 10);
  CHECK(!c.enabled() && std::strcmp(c.stop_reason(), "timeout") == 0);
  CHECK(!c.handle("E", t, r, sizeof r) && std::strcmp(r, "ERR send P first: after a stop E needs a new pose") == 0);
  CHECK(c.handle(pose_cmd(at_hi).c_str(), t, r, sizeof r) && c.handle("E", t, r, sizeof r) && c.enabled());

  // Already enabled, E does not jump: a new goal is still slewed to.
  CHECK(c.handle(pose_cmd(at_mid).c_str(), t, r, sizeof r));
  CHECK(c.handle("E", t, r, sizeof r));
  CHECK(c.target(1) == JOINTS[1].hi);
  c.tick(t += 10);
  CHECK(near(c.target(1), JOINTS[1].hi - SLEW_DEG_PER_S * 0.01f, 0.001f));
}

// H1E-05 item 4: the servo rail below RAIL_MIN_V for three control periods while enabled stops the hand with reason
// rail; its return does not re-enable it; E is refused while it is low.
static void test_rail_sense() {
  Fake f;
  hand1::Controller c(f);
  char r[REPLY_MAX_LEN];
  c.begin(nullptr, 0);
  uint32_t t = 0;
  CHECK(c.handle("E", t, r, sizeof r) && c.enabled());
  f.rail = 4.4f;  // a dip of two periods is ridden out
  c.tick(t += 10);
  c.tick(t += 10);
  f.rail = 5.5f;
  c.tick(t += 10);
  CHECK(c.enabled());
  f.rail = 0.0f;  // the supply off or its plug pulled
  c.tick(t += 10);
  c.tick(t += 10);
  CHECK(c.enabled());
  c.tick(t += 10);
  CHECK(!c.enabled() && std::strcmp(c.stop_reason(), "rail") == 0 && !f.oe);
  CHECK(c.handle("Q", t, r, sizeof r) && std::strncmp(r, "Q 0 rail ", 9) == 0);
  f.rail = 5.5f;  // the rail back: still off, no pulses
  const int pulses = f.pulses;
  for (int i = 0; i < 10; ++i) c.tick(t += 10);
  CHECK(!c.enabled() && std::strcmp(c.stop_reason(), "rail") == 0 && f.pulses == pulses && !f.oe);
  f.rail = 4.4f;  // E with no servo power is refused and names it
  CHECK(!c.handle("E", t, r, sizeof r) && !c.enabled() && !f.oe);
  CHECK(std::strcmp(r, "ERR no servo power: rail 4.40 V, needs 4.50 V") == 0);
  f.rail = NAN;  // a reading that is not a number is refused and printed as such, not as whatever (long)NaN gives
  CHECK(!c.handle("E", t, r, sizeof r) && std::strcmp(r, "ERR no servo power: rail nan V, needs 4.50 V") == 0);
  f.rail = 5.5f;
  CHECK(!c.handle("E", t, r, sizeof r) && std::strcmp(r, "ERR send P first: after a stop E needs a new pose") == 0);  // the rail stop was a stop
  CHECK(c.handle(pose_cmd(at_mid).c_str(), t, r, sizeof r));
  CHECK(c.handle("E", t, r, sizeof r) && c.enabled() && f.oe);

  // OPUS-R20-2: while enabled, a NaN rail reading counts as low for RAIL_LOW_PERIODS periods and stops with reason rail.
  f.rail = NAN;  // a NaN dip shorter than RAIL_LOW_PERIODS is ridden out when rail recovers
  for (int i = 0; i < RAIL_LOW_PERIODS - 1; ++i) {
    c.tick(t += 10);
    CHECK(c.enabled() && f.oe);
  }
  f.rail = 5.5f;
  c.tick(t += 10);
  CHECK(c.enabled() && f.oe);
  CHECK(c.handle("H", t, r, sizeof r));  // keep command timeout well away from the rail stop
  f.rail = NAN;
  for (int i = 0; i < RAIL_LOW_PERIODS - 1; ++i) {
    c.tick(t += 10);
    CHECK(c.enabled() && f.oe);
  }
  c.tick(t += 10);
  CHECK(!c.enabled() && std::strcmp(c.stop_reason(), "rail") == 0 && !f.oe);
  CHECK(c.handle("Q", t, r, sizeof r) && std::strncmp(r, "Q 0 rail ", 9) == 0);
  f.rail = 5.5f;  // rail returning does not re-enable, and E still waits for P
  const int pulses_after_nan = f.pulses;
  c.tick(t += 10);
  CHECK(!c.enabled() && std::strcmp(c.stop_reason(), "rail") == 0 && !f.oe && f.pulses == pulses_after_nan);
  CHECK(!c.handle("E", t, r, sizeof r) && std::strcmp(r, "ERR send P first: after a stop E needs a new pose") == 0);
}

// H1E-12: E is refused while a PCA9685 does not answer, after asking it to set up again, so a board that comes back
// works; the outputs-off direction does not ask the boards.
static void test_board_not_answering() {
  Fake f;
  hand1::Controller c(f);
  char r[REPLY_MAX_LEN];
  c.begin(nullptr, 0);
  f.answers[1] = false;  // board B unplugged
  CHECK(!c.handle("E", 0, r, sizeof r) && std::strcmp(r, "ERR board B not answering") == 0);
  CHECK(!c.enabled() && !f.oe && f.pulses == 0 && f.setups[1] == 1);
  CHECK(c.handle("X", 0, r, sizeof r) && f.offs == 2);
  f.answers[1] = true;  // plugged back in: the next E, after a pose (the X was a stop), sets it up and goes on
  CHECK(c.handle(pose_cmd(at_mid).c_str(), 0, r, sizeof r));
  CHECK(c.handle("E", 0, r, sizeof r) && c.enabled() && f.oe && f.setups[1] == 2 && f.pulses == NUM_JOINTS);
  CHECK(c.handle("X", 0, r, sizeof r));
  f.answers[0] = false;
  CHECK(!c.handle("E", 0, r, sizeof r) && std::strcmp(r, "ERR board A not answering") == 0 && !c.enabled());
}

// Review 2026-12-02, C16 (CH-5): a PCA9685 whose supply dipped comes back asleep, still acknowledging every write. E
// from off sets both boards up from scratch every time, whatever the last write said; while on, both are read back
// every control period, and a write not taken or a board read back reset stops the whole hand with reason board. A
// redundant E reads the boards back without setting one up under live outputs, and stops the hand if one is gone.
static void test_board_fault_stops_the_hand() {
  Fake f;
  hand1::Controller c(f);
  char r[REPLY_MAX_LEN];
  c.begin(nullptr, 0);
  uint32_t t = 0;
  f.set_up[0] = false;  // board A dipped while the outputs were off: it still answers
  CHECK(c.handle("E", t, r, sizeof r) && c.enabled() && f.set_up[0] && f.setups[0] == 1 && f.setups[1] == 1);
  c.tick(t += 10);
  CHECK(c.enabled() && f.checks[0] == 1 && f.checks[1] == 1);  // read back every period
  f.set_up[1] = false;  // board B dips while the hand is on: J17 and J18 go limp
  c.tick(t += 10);
  CHECK(!c.enabled() && !f.oe && std::strcmp(c.stop_reason(), "board") == 0);
  CHECK(c.handle("Q", t, r, sizeof r) && std::strncmp(r, "Q 0 board ", 10) == 0);
  CHECK(!c.handle("E", t, r, sizeof r) && !c.enabled() && !f.oe);  // a board stop needs a new pose too (R2-2)
  CHECK(std::strstr(r, "send P first") != nullptr);  // refused for the pose, not for the board (hand1-code-6 F2)
  CHECK(c.handle(pose_cmd(at_mid).c_str(), t, r, sizeof r));
  const int setups_b = f.setups[1];
  CHECK(c.handle("E", t, r, sizeof r) && c.enabled() && f.set_up[1] && f.setups[1] == setups_b + 1);  // this E sets board B up again (hand1-hardware-6 R6-4)
  CHECK(f.pulses_at_enable == f.pulses);  // every channel written again before OE went low

  f.answers[0] = false;  // board A stops taking writes mid-motion
  c.tick(t += 10);
  CHECK(!c.enabled() && !f.oe && std::strcmp(c.stop_reason(), "board") == 0);
  f.answers[0] = true;
  CHECK(c.handle(pose_cmd(at_mid).c_str(), t, r, sizeof r) && c.handle("E", t, r, sizeof r) && c.enabled());

  const int setups = f.setups[0];
  CHECK(c.handle("E", t, r, sizeof r) && c.enabled() && f.setups[0] == setups);  // already on: read back only
  f.answers[1] = false;
  CHECK(!c.handle("E", t, r, sizeof r) && std::strcmp(r, "ERR board B not answering") == 0);
  CHECK(!c.enabled() && !f.oe && std::strcmp(c.stop_reason(), "board") == 0 && f.setups[1] == setups);
  f.answers[1] = true;
  CHECK(c.handle(pose_cmd(at_mid).c_str(), t, r, sizeof r) && c.handle("E", t, r, sizeof r) && c.enabled());
  f.rail = 4.0f;  // a redundant E that reads the rail low stops the hand too
  CHECK(!c.handle("E", t, r, sizeof r) && !c.enabled() && !f.oe && std::strcmp(c.stop_reason(), "rail") == 0);
}

// The PCA9685 register rules the driver uses (firmware/src/pca9685_regs.h).
static void test_pca9685_rules() {
  using namespace hand1::pca;
  const uint8_t p50 = prescale_for(50);
  CHECK(p50 == 121);                        // 25 MHz / (4096 x 50 Hz) = 122.07, so 121 in the register
  CHECK(prescale_for(0) == 255);            // no division by zero: the slowest clock
  CHECK(prescale_for(5000) == 3);           // held to the chip's fastest
  CHECK(still_set_up(MODE1_AI, p50, p50));
  CHECK(still_set_up(MODE1_AI | MODE1_RESTART, p50, p50));
  CHECK(!still_set_up(0x11, 0x1E, p50));    // power-on reset: asleep, auto-increment off, 200 Hz
  CHECK(!still_set_up(MODE1_AI | MODE1_SLEEP, p50, p50));
  CHECK(!still_set_up(0x00, p50, p50));     // auto-increment off: a channel write would land in one register
  CHECK(!still_set_up(MODE1_AI, 0x1E, p50));
  CHECK(ticks_for(1500, p50) == 307);       // 1500 us x 25 / 122 = 307.4
  CHECK(ticks_for(2500, p50) == 512);       // 512.3
  CHECK(ticks_for(500, p50) == 102);        // 102.46
  CHECK(ticks_for(2490, p50) == 510);       // 510.2
  CHECK(ticks_for(1001, p50) == 205);       // 205.1
  CHECK(ticks_for(1003, p50) == 206);       // 205.5 rounds up
  CHECK(ticks_for(60000, 3) == 4095);       // held to the counter
}

// Review 2026-12-01, H1M-1 (decisions L5): each PIP's pair, and J15's, runs through the phalanx before it, so the flex
// joint before it winds the pair on or off. That joint's angle from its mid-range moves the servo by cross x the offset,
// so the joint itself holds still. Over the whole joint box, with the largest trims, the servo stays inside its pulse
// range, and with both joints at the slew limit an MG90S still keeps up, so the open-loop estimate stands (E5, E8).
static void test_cross_term() {
  using namespace hand1;
  int crossed = 0;
  for (int j = 0; j < NUM_JOINTS; ++j) {
    const JointConfig &c = JOINTS[j];
    if (c.cross_from < 0) {
      CHECK(c.cross == 0.0f);
      continue;
    }
    ++crossed;
    const int x = c.cross_from;
    const JointConfig &f = JOINTS[x];
    CHECK(x == j - 1 && std::strstr(c.name, j == 14 ? "thumb_mcp_flex" : "_pip_flex"));
    CHECK(std::strstr(f.name, j == 14 ? "thumb_cmc_abd" : "_mcp_flex"));
    CHECK((c.cross > 0.0f) == (j != 14));  // J14 rises on its extensor, which pays out J15's flexor
    float q[NUM_JOINTS];
    for (int k = 0; k < NUM_JOINTS; ++k) q[k] = at_mid(k);
    const float centre = servo_deg(j, q, 0.0f);
    q[x] = f.hi;  // the joint before goes to its high limit, this one held at mid-range
    CHECK(near(servo_deg(j, q, 0.0f) - centre, (float)c.sign * c.cross * (f.hi - at_mid(x))));
    q[x] = f.lo;
    CHECK(near(servo_deg(j, q, 0.0f) - centre, (float)c.sign * c.cross * (f.lo - at_mid(x))));
    q[x] = f.hi + 50.0f;  // clamped like the joint's own angle
    CHECK(near(servo_deg(j, q, 0.0f) - centre, (float)c.sign * c.cross * (f.hi - at_mid(x))));
    for (float a : {c.lo, c.hi}) {  // the map is linear, so the box's corners bound it
      for (float b : {f.lo, f.hi}) {
        for (float t : {-CAL_TRIM_LIMIT_DEG, CAL_TRIM_LIMIT_DEG}) {
          q[j] = a;
          q[x] = b;
          const uint16_t us = pulse_us(servo_deg(j, q, t));
          CHECK(us > SERVO_PULSE_MIN_US && us < SERVO_PULSE_MAX_US);
        }
      }
    }
    CHECK((c.ratio + std::fabs(c.cross)) * SLEW_DEG_PER_S <= c.speed);
  }
  CHECK(crossed == 5);

  // On the controller: J02 from 0 to 90 with J03 held at 0 moves J03's pulse by the cross term alone.
  Fake fk;
  Controller ctl(fk);
  char r[REPLY_MAX_LEN];
  ctl.begin(nullptr, 0);
  CHECK(ctl.handle("E", 0, r, sizeof r));
  const JointConfig &pip = JOINTS[2];
  const float s0 = 90.0f + (float)pip.sign * (pip.ratio * (0.0f - 50.0f) + pip.cross * (0.0f - 45.0f));
  CHECK(same_us(fk.last_us[pip.board][pip.channel], pulse_us(s0)));
  CHECK(ctl.handle("S J02 90", 0, r, sizeof r));
  uint32_t t = 0;
  for (int i = 0; i < 26; ++i) ctl.tick(t += 10);  // 260 ms: 90 degrees at 360 deg/s
  CHECK(ctl.target(1) == 90.0f && ctl.target(2) == 0.0f && ctl.estimate(2) == 0.0f);
  CHECK(same_us(fk.last_us[pip.board][pip.channel], pulse_us(s0 + (float)pip.sign * pip.cross * 90.0f)));
}

// Review 2026-12-02, M16 and minors: the serial line reader. One pass reads at most its budget and stops after the
// first line, so a flood of bytes cannot hold the loop away from the tick and the watchdog; a NUL drops the line.
struct Stream {
  std::string data;
  size_t pos = 0, reads = 0;
  bool endless = false;  // a host that never stops sending
  int available() const { return endless || pos < data.size() ? 1 : 0; }
  int read() {
    ++reads;
    return endless ? 'A' : data[pos++];
  }
};

static void test_line_reader() {
  using R = hand1::LineReader;
  R rd;
  Stream s;
  s.data = std::string("H\nQ\r\n\nE\n");
  CHECK(rd.pump(s, 100) == R::LINE && std::strcmp(rd.line(), "H") == 0 && s.reads == 2);  // stops after one line
  CHECK(rd.pump(s, 100) == R::LINE && std::strcmp(rd.line(), "Q") == 0);
  CHECK(rd.pump(s, 100) == R::LINE && std::strcmp(rd.line(), "E") == 0);  // empty lines are skipped
  CHECK(rd.pump(s, 100) == R::NONE);
  s.data = std::string("X") + std::string(1, '\0') + "P 1 2\nH\n";
  s.pos = 0;
  CHECK(rd.pump(s, 100) == R::BAD_BYTE);  // a NUL drops the whole line, not just what follows it
  CHECK(rd.pump(s, 100) == R::LINE && std::strcmp(rd.line(), "H") == 0);
  s.data = std::string(LINE_MAX_LEN + 5, 'S') + "\nV\n";
  s.pos = 0;
  CHECK(rd.pump(s, 1000) == R::TOO_LONG);
  CHECK(rd.pump(s, 1000) == R::LINE && std::strcmp(rd.line(), "V") == 0);
  // OPUS-R4-3: dirty-TX flush sends bare "\0\n" and relies on BAD_BYTE even when len_ == 0 (kills M10).
  s.data = std::string(1, '\0') + "\nH\n";
  s.pos = 0;
  CHECK(rd.pump(s, 100) == R::BAD_BYTE);
  CHECK(rd.pump(s, 100) == R::LINE && std::strcmp(rd.line(), "H") == 0);
  // Bare "\0\r\n" emits exactly one BAD_BYTE (the trailing LF is an empty line -> NONE, not a second ERR).
  s.data = std::string(1, '\0') + "\r\nH\n";
  s.pos = 0;
  CHECK(rd.pump(s, 100) == R::BAD_BYTE);
  CHECK(rd.pump(s, 100) == R::LINE && std::strcmp(rd.line(), "H") == 0);
  // Overlong line containing a NUL (in either order) reports TOO_LONG ahead of BAD_BYTE (kills M32).
  s.data = std::string(LINE_MAX_LEN + 5, 'S') + std::string(1, '\0') + "\nQ\n";
  s.pos = 0;
  CHECK(rd.pump(s, 1000) == R::TOO_LONG);
  CHECK(rd.pump(s, 1000) == R::LINE && std::strcmp(rd.line(), "Q") == 0);
  s.data = std::string(1, '\0') + std::string(LINE_MAX_LEN + 5, 'S') + "\nV\n";
  s.pos = 0;
  CHECK(rd.pump(s, 1000) == R::TOO_LONG);
  CHECK(rd.pump(s, 1000) == R::LINE && std::strcmp(rd.line(), "V") == 0);
  // Exact LINE_MAX_LEN non-NUL bytes plus a NUL is BAD_BYTE (NUL does not increment len_).
  s.data = std::string(LINE_MAX_LEN, 'S') + std::string(1, '\0') + "\nE\n";
  s.pos = 0;
  CHECK(rd.pump(s, 1000) == R::BAD_BYTE);
  CHECK(rd.pump(s, 1000) == R::LINE && std::strcmp(rd.line(), "E") == 0);
  // End-to-end firmware.ino framing dispatch: bare "\0\n" produces "ERR bad byte in line\r\n" via ReplyTx.
  struct TxSink {
    std::string out;
    int availableForWrite() const { return 512; }
    size_t write(const uint8_t *buf, size_t n) {
      out.append(reinterpret_cast<const char *>(buf), n);
      return n;
    }
  };
  Fake fk;
  hand1::Controller ctl(fk);
  ctl.begin(nullptr, 0);
  hand1::ReplyTx tx;
  TxSink sink;
  char reply[REPLY_MAX_LEN];
  uint32_t now_ms = 10;
  auto dispatch_stream = [&](const std::string &wire) {
    s.data = wire;
    s.pos = 0;
    sink.out.clear();
    while (s.available()) {
      switch (rd.pump(s, LINE_MAX_LEN + 2)) {
        case R::LINE:
          hand1::serve_line(ctl, tx, sink, rd.line(), reply, sizeof reply, [&]() { return now_ms; });
          break;
        case R::TOO_LONG:
          tx.send_line("ERR line too long", now_ms);
          tx.pump(sink, now_ms);
          break;
        case R::BAD_BYTE:
          tx.send_line("ERR bad byte in line", now_ms);
          tx.pump(sink, now_ms);
          break;
        case R::NONE:
          break;
      }
    }
  };
  dispatch_stream(std::string(1, '\0') + "\nH\n");
  CHECK(sink.out == "ERR bad byte in line\r\nOK H\r\n");
  dispatch_stream(std::string(1, '\0') + "\r\nH\n");
  CHECK(sink.out == "ERR bad byte in line\r\nOK H\r\n");
  dispatch_stream(std::string(LINE_MAX_LEN + 5, 'S') + std::string(1, '\0') + "\nH\n");
  CHECK(sink.out == "ERR line too long\r\nOK H\r\n");
  // OPUS-R5-2: empty line produces no reply (LineReader::NONE), while spaces-only line yields ERR empty command.
  dispatch_stream("\n   \nV\n");
  CHECK(sink.out == "ERR empty command\r\nV hand1 " HAND1_VERSION "\r\n");
  Stream flood;
  flood.endless = true;
  CHECK(rd.pump(flood, LINE_MAX_LEN + 2) == R::NONE && flood.reads == LINE_MAX_LEN + 2);  // the pass ends on its budget
  // CARBON-R12-2: reset() clears partial line, too_long_, and bad_byte_ state cleanly.
  rd.reset();
  s.data = "X\n";
  s.pos = 0;
  CHECK(rd.pump(s, 100) == R::LINE && std::strcmp(rd.line(), "X") == 0);
  // Partial "V " discarded by reset() must never concatenate with the next session's "X\n".
  CHECK(rd.feed('V') == R::NONE && rd.feed(' ') == R::NONE);
  rd.reset();
  s.data = "X\n";
  s.pos = 0;
  CHECK(rd.pump(s, 100) == R::LINE && std::strcmp(rd.line(), "X") == 0);
  // Partial NUL-tainted frame cleared by reset() must not emit BAD_BYTE on next session's "X\n".
  CHECK(rd.feed('E') == R::NONE && rd.feed('\0') == R::NONE);
  rd.reset();
  s.data = "X\n";
  s.pos = 0;
  CHECK(rd.pump(s, 100) == R::LINE && std::strcmp(rd.line(), "X") == 0);
  // discard() resets parser state and drains RX bytes within its budget.
  CHECK(rd.feed('V') == R::NONE && rd.feed(' ') == R::NONE);
  Stream stale;
  stale.data = "leftover bytes";
  rd.discard(stale, LINE_MAX_LEN + 2);
  CHECK(stale.pos == stale.data.size());
  s.data = "X\n";
  s.pos = 0;
  CHECK(rd.pump(s, 100) == R::LINE && std::strcmp(rd.line(), "X") == 0);
  Stream endless_stale;
  endless_stale.endless = true;
  rd.discard(endless_stale, LINE_MAX_LEN + 2);
  CHECK(endless_stale.reads == LINE_MAX_LEN + 2);
}

// CARBON-R12-2: USB CDC disconnect/reconnect handling via poll_serial_session().
static void test_usb_cdc_disconnect_reset() {
  using R = hand1::LineReader;
  struct MockCdcSerial {
    bool connected = false;
    std::string rx;
    size_t rx_pos = 0;
    std::string tx;
    int tx_cap = 512;
    explicit operator bool() const { return connected; }
    int available() const { return rx_pos < rx.size() ? (int)(rx.size() - rx_pos) : 0; }
    int read() { return rx_pos < rx.size() ? (unsigned char)rx[rx_pos++] : -1; }
    int availableForWrite() const { return connected ? tx_cap : 0; }
    size_t write(const uint8_t *buf, size_t n) {
      if (!connected) return 0;
      const size_t take = (int)n < tx_cap ? n : (size_t)(tx_cap > 0 ? tx_cap : 0);
      tx.append(reinterpret_cast<const char *>(buf), take);
      return take;
    }
    void push_rx(const std::string &s) {
      if (rx_pos == rx.size()) {
        rx.clear();
        rx_pos = 0;
      }
      rx += s;
    }
  };

  Fake fk;
  hand1::Controller ctl(fk);
  ctl.begin(nullptr, 0);
  hand1::LineReader rd;
  hand1::ReplyTx tx;
  MockCdcSerial port;
  bool was_connected = false;
  char reply[REPLY_MAX_LEN];
  uint32_t now_ms = 10;

  auto run_pass = [&]() {
    if (!hand1::poll_serial_session(port, rd, tx, was_connected, LINE_MAX_LEN + 2)) return;
    tx.pump(port, now_ms);
    switch (rd.pump(port, LINE_MAX_LEN + 2)) {
      case R::LINE:
        hand1::serve_line(ctl, tx, port, rd.line(), reply, sizeof reply, [&]() { return now_ms; });
        break;
      case R::TOO_LONG:
        tx.send_line("ERR line too long", now_ms);
        tx.pump(port, now_ms);
        break;
      case R::BAD_BYTE:
        tx.send_line("ERR bad byte in line", now_ms);
        tx.pump(port, now_ms);
        break;
      case R::NONE:
        break;
    }
  };

  // Session 1 connects, enables outputs, then sends partial "V " (no newline) and crashes/disconnects.
  port.connected = true;
  port.push_rx("E\n");
  run_pass();
  CHECK(ctl.enabled() && fk.oe && port.tx == "OK E\r\n");
  port.tx.clear();

  port.push_rx("V ");
  run_pass();  // "V " is now buffered inside rd
  port.push_rx("stale");  // unread bytes still in USB RX FIFO as DTR drops
  port.connected = false;
  run_pass();
  CHECK(!was_connected && port.available() == 0);

  // Session 2 connects immediately and sends "X\n": first byte must NOT be lost, and "X" must stop outputs
  // (never turning into "V X").
  port.connected = true;
  port.push_rx("X\n");
  run_pass();
  CHECK(was_connected && !ctl.enabled() && !fk.oe);
  CHECK(std::strcmp(ctl.stop_reason(), "host") == 0);
  CHECK(port.tx == "OK X\r\n");

  // Session 2 queues a whole unsent reply while TX is stalled, then disconnects: fast reconnect (< 60 ms)
  // must NOT receive Session 2's stale reply.
  port.tx.clear();
  port.tx_cap = 0;  // stalled host TX
  port.push_rx("V\n");
  run_pass();
  CHECK(tx.pending());
  port.connected = false;
  now_ms += 10;  // well inside STALL_TIMEOUT_MS (60 ms)
  run_pass();
  CHECK(!tx.pending());
  port.connected = true;
  port.tx_cap = 512;
  port.push_rx("H\n");
  now_ms += 10;
  run_pass();
  CHECK(port.tx == "OK H\r\n");

  // Mid-line disconnect: first 10 bytes of "L ..." written to USB TX before disconnect; remaining bytes are
  // dropped and recovery NUL+CRLF ("\0\r\n") is emitted on reconnect ahead of the new session's reply.
  port.tx.clear();
  port.tx_cap = 10;
  port.push_rx("L\n");
  run_pass();
  CHECK(tx.pending() && port.tx.size() == 10);
  port.connected = false;
  now_ms += 10;
  run_pass();
  CHECK(!tx.pending());
  port.tx.clear();
  port.connected = true;
  port.tx_cap = 512;
  port.push_rx("H\n");
  now_ms += 10;
  run_pass();
  CHECK(port.tx == std::string("\0\r\nOK H\r\n", 9));
}

static void test_stored_calibration() {
  hand1::Calibration good;
  hand1::cal_reset(good);
  CHECK(hand1::cal_set(good, 3, 2.0f));
  CHECK(hand1::cal_valid(good));
  hand1::Calibration bad = good;
  bad.trim[3] = 50.0f;  // out of range, checksum also stale
  CHECK(!hand1::cal_valid(bad));
  CHECK(!hand1::cal_set(good, NUM_JOINTS, 1.0f));
  CHECK(!hand1::cal_set(good, 0, NAN));

  // Review 2026-12-02, minors: the checksum carries the joint table, so trims saved under other signs, ratios or
  // cross terms are ignored after a reflash. A record checksummed over the trims alone is not valid.
  hand1::Calibration old = good;
  old.checksum = hand1::fnv1a(2166136261UL, &old, offsetof(hand1::Calibration, checksum));
  CHECK(!hand1::cal_valid(old));
  JointConfig other[NUM_JOINTS];
  for (int j = 0; j < NUM_JOINTS; ++j) other[j] = JOINTS[j];
  const uint32_t mine = hand1::joint_table_hash(other, NUM_JOINTS);
  CHECK(mine == hand1::joint_table_hash(JOINTS, NUM_JOINTS));
  other[16].sign = (int8_t)-other[16].sign;  // the bench test finds the MG996R turns the other way
  CHECK(hand1::joint_table_hash(other, NUM_JOINTS) != mine);
  other[16] = JOINTS[16];
  other[2].cross *= 1.1f;  // calibration 5 changes a cross ratio
  CHECK(hand1::joint_table_hash(other, NUM_JOINTS) != mine);
  other[2] = JOINTS[2];
  other[10].ratio *= 1.05f;
  CHECK(hand1::joint_table_hash(other, NUM_JOINTS) != mine);
  other[10] = JOINTS[10];
  other[5].hi += 2.0f;  // a reflash moves a joint's middle, where its trim is zero (hand1-code-4 F2)
  CHECK(hand1::joint_table_hash(other, NUM_JOINTS) != mine);
  other[5] = JOINTS[5];
  other[7].channel = (uint8_t)(other[7].channel + 1);  // or swaps a servo's channel
  CHECK(hand1::joint_table_hash(other, NUM_JOINTS) != mine);

  Fake f;
  hand1::Controller c(f);
  c.begin(&bad, 0);
  CHECK(c.trim(3) == 0.0f);  // a corrupt record is ignored
  c.begin(&good, 0);
  CHECK(c.trim(3) == 2.0f);
}

int main() {
  test_mapping();
  test_signs();
  test_signed_outputs_unsigned_estimate();
  test_protocol_and_safety();
  test_enable_goes_to_the_latest_goal();
  test_rail_sense();
  test_board_not_answering();
  test_board_fault_stops_the_hand();
  test_pca9685_rules();
  test_cross_term();
  test_stored_calibration();
  test_line_reader();
  test_usb_cdc_disconnect_reset();
  std::printf("%d checks, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}
