// Replays a command script through the hardware-free firmware core and prints one reply
// per command. tests/test_app.py runs the same script through app/sim.py and compares.
// Script lines: "T <ms>" ticks the controller; "C <ms> <command>" handles a command; "O" prints the pulse on
// every joint's output, in joint order, in microseconds (0: off).
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "src/controller.h"

struct Fake : hand1::Output {
  uint16_t us[NUM_BOARDS][16] = {};
  void set_pulse(uint8_t b, uint8_t ch, uint16_t v) override { us[b][ch] = v; }
  void all_off() override { std::memset(us, 0, sizeof us); }
  void enable_outputs() override {}
  bool save_calibration(const hand1::Calibration &) override { return true; }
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
