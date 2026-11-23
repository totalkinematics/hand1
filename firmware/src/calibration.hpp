// hand1 per-servo calibration trims (docs/calibration.md). Header-only, hardware-free.
// The firmware stores one Calibration record in flash (EEPROM emulation); a record with
// a bad magic, checksum or out-of-range trim is ignored and the trims start at zero.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "../config.h"

namespace hand1 {

static const uint32_t CAL_MAGIC = 0x48314341UL;  // "H1CA"

struct Calibration {
  uint32_t magic;
  float trim[NUM_JOINTS];  // servo degrees added at each joint's mapped centre; positive raises the joint's angle (decisions E9)
  uint32_t checksum;
};

inline uint32_t cal_checksum(const Calibration &c) {
  // FNV-1a over the magic and the trims.
  uint32_t h = 2166136261UL;
  const uint8_t *p = reinterpret_cast<const uint8_t *>(&c);
  const size_t n = offsetof(Calibration, checksum);
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 16777619UL;
  }
  return h;
}

inline bool cal_trim_ok(float t) { return t >= -CAL_TRIM_LIMIT_DEG && t <= CAL_TRIM_LIMIT_DEG; }

inline void cal_reset(Calibration &c) {
  c.magic = CAL_MAGIC;
  for (int j = 0; j < NUM_JOINTS; ++j) c.trim[j] = 0.0f;
  c.checksum = cal_checksum(c);
}

inline bool cal_valid(const Calibration &c) {
  if (c.magic != CAL_MAGIC || c.checksum != cal_checksum(c)) return false;
  for (int j = 0; j < NUM_JOINTS; ++j) {
    if (!cal_trim_ok(c.trim[j])) return false;
  }
  return true;
}

// Set one trim. Rejects a bad joint index and a trim outside +/-CAL_TRIM_LIMIT_DEG (or NaN).
inline bool cal_set(Calibration &c, int j, float trim) {
  if (j < 0 || j >= NUM_JOINTS || !cal_trim_ok(trim)) return false;
  c.trim[j] = trim;
  c.checksum = cal_checksum(c);
  return true;
}

}  // namespace hand1
