// hand1 per-servo calibration trims (docs/calibration.md). Header-only, hardware-free.
// The firmware stores one Calibration record in flash (EEPROM emulation); a record with
// a bad magic, checksum or out-of-range trim, or one saved under another joint table, is ignored and the trims start at zero.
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

inline uint32_t fnv1a(uint32_t h, const void *data, size_t n) {
  const uint8_t *p = static_cast<const uint8_t *>(data);
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 16777619UL;
  }
  return h;
}

// FNV-1a over each joint's sign, ratio, cross ratio, the joint it crosses, its range (the trim's zero is its middle) and
// its board and channel (Neon re-check 2026-12-02, hand1-code-4 F2). Trims saved under another table (a sign
// the bench test flipped, a ratio calibration changed) do not fit the servos any more (review 2026-12-02, minors).
inline uint32_t joint_table_hash(const JointConfig *t, int n) {
  uint32_t h = 2166136261UL;
  for (int j = 0; j < n; ++j) {
    h = fnv1a(h, &t[j].sign, sizeof t[j].sign);
    h = fnv1a(h, &t[j].ratio, sizeof t[j].ratio);
    h = fnv1a(h, &t[j].cross, sizeof t[j].cross);
    h = fnv1a(h, &t[j].cross_from, sizeof t[j].cross_from);
    h = fnv1a(h, &t[j].lo, sizeof t[j].lo);
    h = fnv1a(h, &t[j].hi, sizeof t[j].hi);
    h = fnv1a(h, &t[j].board, sizeof t[j].board);
    h = fnv1a(h, &t[j].channel, sizeof t[j].channel);
  }
  return h;
}

// FNV-1a over the magic and the trims, seeded with the joint table's hash, so a record saved under another table is
// ignored like a corrupt one after a reflash.
inline uint32_t cal_checksum(const Calibration &c) {
  return fnv1a(joint_table_hash(JOINTS, NUM_JOINTS), &c, offsetof(Calibration, checksum));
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
