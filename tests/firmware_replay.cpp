// Replays a command script through the hardware-free firmware core and prints one reply
// per command. tests/test_app.py runs the same script through app/sim.py and compares.
// Script lines: "T <ms>" ticks the controller; "C <ms> <command>" handles a command; "O" prints the pulse on
// every joint's output, in joint order, in microseconds (0: off); "R <volts>" sets the servo rail; "B <board> <0|1|2>"
// says whether that PCA9685 answers (0: no, 1: yes, 2: yes, but it lost its setup).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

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
  hand1::LineReader reader;
  c.begin(nullptr, 0);
  std::string raw;
  char reply[REPLY_MAX_LEN];
  int ch = 0;
  while ((ch = std::fgetc(stdin)) != EOF) {
    raw.clear();
    while (ch != EOF && ch != '\n') {
      raw.push_back((char)ch);
      ch = std::fgetc(stdin);
    }
    if (!raw.empty() && raw.back() == '\r') raw.pop_back();
    if (raw.empty()) continue;
    if (raw[0] == 'O') {
      std::printf("O");
      for (int j = 0; j < NUM_JOINTS; ++j) std::printf(" %u", (unsigned)f.us[JOINTS[j].board][JOINTS[j].channel]);
      std::printf("\n");
    } else if (raw[0] == 'R' && raw.size() >= 2) {
      f.rail = std::strtof(raw.c_str() + 2, nullptr);
    } else if (raw[0] == 'B' && raw.size() >= 2) {
      char *end = nullptr;
      const unsigned long b = std::strtoul(raw.c_str() + 2, &end, 10);
      const unsigned long s = std::strtoul(end, nullptr, 10);
      if (b < NUM_BOARDS) {
        f.dead[b] = s == 0;
        f.reset[b] = s == 2;
      }
    } else if (raw[0] == 'T' && raw.size() >= 2) {
      c.tick((uint32_t)std::strtoul(raw.c_str() + 2, nullptr, 10));
    } else if (raw[0] == 'C' && raw.size() >= 2) {
      char *end = nullptr;
      const uint32_t t = (uint32_t)std::strtoul(raw.c_str() + 2, &end, 10);
      size_t off = (size_t)(end - raw.c_str());
      if (off < raw.size() && raw[off] == ' ') ++off;
      // Route raw bytes (including embedded NULs) through LineReader exactly as firmware.ino does (OPUS-R4-3).
      for (size_t i = off; i < raw.size(); ++i) (void)reader.feed(raw[i]);
      switch (reader.feed('\n')) {
        case hand1::LineReader::TOO_LONG:
          std::printf("0 ERR line too long\n");
          break;
        case hand1::LineReader::BAD_BYTE:
          std::printf("0 ERR bad byte in line\n");
          break;
        case hand1::LineReader::LINE: {
          const bool ok = c.handle(reader.line(), t, reply, sizeof reply);
          std::printf("%d %s\n", ok ? 1 : 0, reply);
          break;
        }
        case hand1::LineReader::NONE: {
          const bool ok = c.handle("", t, reply, sizeof reply);
          std::printf("%d %s\n", ok ? 1 : 0, reply);
          break;
        }
      }
    }
  }
  return 0;
}
