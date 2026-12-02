// Replays a command script through the hardware-free firmware core and prints one reply
// per command. tests/test_app.py runs the same script through app/sim.py and compares.
// Script lines: "T <ms>" ticks the controller; "C <ms> <command>" handles a command; "O" prints the pulse on
// every joint's output, in joint order, in microseconds (0: off); "R <volts>" sets the servo rail; "B <board> <0|1|2>"
// says whether that PCA9685 answers (0: no, 1: yes, 2: yes, but it lost its setup).
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "src/controller.h"

struct Fake : hand1::Output {
  uint16_t us[NUM_BOARDS][16] = {};
  float rail = 5.5f;
  bool dead[NUM_BOARDS] = {};
  bool reset[NUM_BOARDS] = {};
  bool set_pulse(uint8_t b, uint8_t ch, uint16_t v) override {
    if (dead[b]) return false;
    us[b][ch] = v;
    return true;
  }
  void all_off() override { std::memset(us, 0, sizeof us); }
  void enable_outputs() override {}
  bool save_calibration(const hand1::Calibration &) override { return true; }
  bool board_setup(uint8_t b) override {
    if (!dead[b]) reset[b] = false;
    return !dead[b];
  }
  bool board_check(uint8_t b) override { return !dead[b] && !reset[b]; }
  float rail_volts() override { return rail; }
};

int main() {
  Fake f;
  hand1::Controller c(f);
  c.begin(nullptr, 0);
  static char line[4096];
  char reply[REPLY_MAX_LEN];
  while (std::fgets(line, sizeof line, stdin)) {
    size_t n = std::strlen(line);
    while (n && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = '\0';
    if (line[0] == 'O') {
      std::printf("O");
      for (int j = 0; j < NUM_JOINTS; ++j) std::printf(" %u", (unsigned)f.us[JOINTS[j].board][JOINTS[j].channel]);
      std::printf("\n");
    } else if (line[0] == 'R') {
      f.rail = std::strtof(line + 2, nullptr);
    } else if (line[0] == 'B') {
      char *end = nullptr;
      const unsigned long b = std::strtoul(line + 2, &end, 10);
      const unsigned long s = std::strtoul(end, nullptr, 10);
      if (b < NUM_BOARDS) {
        f.dead[b] = s == 0;
        f.reset[b] = s == 2;
      }
    } else if (line[0] == 'T') {
      c.tick((uint32_t)std::strtoul(line + 2, nullptr, 10));
    } else if (line[0] == 'C') {
      char *end = nullptr;
      const uint32_t t = (uint32_t)std::strtoul(line + 2, &end, 10);
      const char *cmd = (*end == ' ') ? end + 1 : end;
      const bool ok = c.handle(cmd, t, reply, sizeof reply);
      std::printf("%d %s\n", ok ? 1 : 0, reply);
    }
  }
  return 0;
}
