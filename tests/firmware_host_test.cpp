// Host-side unit tests for the hardware-free firmware core (decisions E2-E5).
// Built and run by tests/test_firmware.py with the Mac's C++ compiler.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#include "src/calibration.hpp"
#include "src/controller.h"
#include "src/kinematics.h"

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
  bool oe = false;
  uint16_t last_us[NUM_BOARDS][16] = {};
  float rail = 5.5f;              // the servo rail, present
  bool answers[NUM_BOARDS] = {};  // which boards answer on I2C, set in the constructor
  int readies[NUM_BOARDS] = {};   // how often the controller asked each board to be ready
  Fake() {
    for (bool &a : answers) a = true;
  }
  void set_pulse(uint8_t b, uint8_t ch, uint16_t us) override {
    ++pulses;
    last_us[b][ch] = us;
  }
  void all_off() override {
    ++offs;
    oe = false;
  }
  void enable_outputs() override { oe = true; }
  bool save_calibration(const hand1::Calibration &) override {
    ++saves;
    return true;
  }
  bool board_ready(uint8_t b) override {
    ++readies[b];
    return answers[b];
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
  // A trim of +5 servo degrees moves every pulse the way +10 joint degrees did, and moves no target or estimate.
  for (int j = 0; j < NUM_JOINTS; ++j) {
    const JointConfig &k = JOINTS[j];
    const uint16_t before = f.last_us[k.board][k.channel];
    std::string cmd = std::string("C ") + k.code + " 5";
    CHECK(c.handle(cmd.c_str(), t, r, sizeof r));
    const uint16_t after = f.last_us[k.board][k.channel];
    CHECK(k.sign > 0 ? after > before : after < before);
    CHECK(same_us(after, hand1::pulse_us(all_up_deg(j, 10.0f, 5.0f))));
    CHECK(near(c.target(j), 0.5f * (k.lo + k.hi) + 10.0f));
  }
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
  CHECK(c.handle("E", 10, r, sizeof r) && c.enabled() && f.oe);
  CHECK(f.pulses == NUM_JOINTS);                                   // E writes every channel

  // Limits (E4): out-of-range goals are clamped and reported.
  CHECK(c.handle("S J01 40", 10, r, sizeof r) && std::strstr(r, "clamped"));
  CHECK(c.goal(0) == 15.0f);
  CHECK(c.handle("S pinky_mcp_abd -99", 10, r, sizeof r) && c.goal(9) == -20.0f);
  CHECK(!c.handle("S J19 1", 10, r, sizeof r));
  CHECK(!c.handle("S J02 abc", 10, r, sizeof r));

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

  // Timeout (E3): a heartbeat refreshes the timer; an invalid command does not.
  CHECK(c.handle("H", t, r, sizeof r));
  const uint32_t hb = t;
  CHECK(!c.handle("bogus", hb + 200, r, sizeof r));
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

  // X stops at once.
  CHECK(c.handle("E", t, r, sizeof r) && c.enabled());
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
// it had when it stopped. S and P while disabled are accepted with their usual replies and set that pose.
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

  // Stopped again part way, with no new pose: E goes to the goals, not to the pose at the stop.
  CHECK(c.handle(pose_cmd(at_hi).c_str(), t, r, sizeof r));
  c.tick(t += 10);
  CHECK(c.handle("X", t, r, sizeof r));
  CHECK(c.target(1) < JOINTS[1].hi);
  CHECK(c.handle("E", t, r, sizeof r));
  for (int j = 0; j < NUM_JOINTS; ++j) CHECK(c.target(j) == JOINTS[j].hi);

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
  f.rail = 5.5f;
  CHECK(c.handle("E", t, r, sizeof r) && c.enabled() && f.oe);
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
  CHECK(!c.enabled() && !f.oe && f.pulses == 0 && f.readies[1] == 1);
  CHECK(c.handle("X", 0, r, sizeof r) && f.offs == 2);
  f.answers[1] = true;  // plugged back in: the next E sets it up and goes on
  CHECK(c.handle("E", 0, r, sizeof r) && c.enabled() && f.oe && f.readies[1] == 2 && f.pulses == NUM_JOINTS);
  CHECK(c.handle("X", 0, r, sizeof r));
  f.answers[0] = false;
  CHECK(!c.handle("E", 0, r, sizeof r) && std::strcmp(r, "ERR board A not answering") == 0 && !c.enabled());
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
  test_cross_term();
  test_stored_calibration();
  std::printf("%d checks, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}
