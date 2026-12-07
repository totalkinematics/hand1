// PCA9685 register rules with no hardware in them, shared by the driver (pca9685.cpp) and the host tests.
#pragma once

#include <stdint.h>

namespace hand1 {
namespace pca {

const uint8_t REG_MODE1 = 0x00;
const uint8_t REG_MODE2 = 0x01;
const uint8_t REG_LED0_ON_L = 0x06;
const uint8_t REG_ALL_LED_ON_L = 0xFA;
const uint8_t REG_PRESCALE = 0xFE;
const uint8_t MODE1_RESTART = 0x80;
const uint8_t MODE1_EXTCLK = 0x40;  // sticky until power cycle: halts the internal oscillator if ever set
const uint8_t MODE1_AI = 0x20;  // register auto-increment
const uint8_t MODE1_SLEEP = 0x10;
const uint8_t MODE2_OUTDRV = 0x04;   // totem-pole outputs
const uint32_t OSC_HZ = 25000000UL;  // internal oscillator, nominal
const uint16_t FULL_BIT = 0x1000;    // bit 4 of LEDn_ON_H (full on) or LEDn_OFF_H (full off)
// Phase-stagger channels 0..15 across the 20 ms PWM frame so all 16 servos do not switch at the same tick
// (Audit 2026-12-07, hand1-firmware-app-11). 224 ticks ~= 1.09 ms per channel at 50 Hz (15 * 224 = 3360; with max
// 2500 us = 512 ticks, off = 3872 < 4096 so pulses never wrap around at 50 Hz).
const uint16_t CHANNEL_PHASE_STEP = 224;

// PRE_SCALE for a PWM frequency, rounded and held to the chip's 3..255. A frequency of 0 gives the slowest.
inline uint8_t prescale_for(uint16_t freq_hz) {
  if (freq_hz == 0) return 255;
  uint32_t p = (OSC_HZ + 2048UL * freq_hz) / (4096UL * freq_hz);
  if (p < 4) p = 4;
  if (p > 256) p = 256;
  return (uint8_t)(p - 1);
}

// A pulse in microseconds as counts of the 4096-step period at that prescale, rounded, at most 4095.
inline uint16_t ticks_for(uint16_t us, uint8_t prescale) {
  const uint32_t div = (uint32_t)prescale + 1;
  const uint32_t t = ((uint32_t)us * (OSC_HZ / 1000000UL) + div / 2) / div;
  return (uint16_t)(t > 4095 ? 4095 : t);
}

struct ChannelCounts {
  uint16_t on;
  uint16_t off;
};

inline uint16_t channel_on_tick(uint8_t channel) {
  return (uint16_t)(((uint32_t)(channel & 0x0F) * CHANNEL_PHASE_STEP) & 0x0FFFU);
}

// Per NXP PCA9685 datasheet §7.3.3 Remark 1, LEDn_ON and LEDn_OFF must never share the same count
// with FULL_BIT == 0 (Audit 2026-12-07, CARBON-R1-4): pulse_ticks == 0 returns FULL_BIT (full OFF),
// and pulse_ticks >= 4096 clamps to 4095 so off != on always holds.
inline uint16_t channel_off_tick(uint8_t channel, uint16_t pulse_ticks) {
  if (pulse_ticks == 0) return FULL_BIT;
  if (pulse_ticks >= 4096) pulse_ticks = 4095;
  return (uint16_t)(((uint32_t)channel_on_tick(channel) + pulse_ticks) & 0x0FFFU);
}

// Paired LEDn_ON / LEDn_OFF counts per PCA9685 datasheet §7.3.3 (Audit 2026-12-07, CARBON-R1-4):
// - pulse_ticks == 0    -> full OFF (on = 0, off = FULL_BIT)
// - pulse_ticks >= 4096 -> full ON  (on = FULL_BIT, off = 0)
// - 1..4095             -> phase-staggered PWM with on != off structurally guaranteed
inline ChannelCounts channel_counts(uint8_t channel, uint16_t pulse_ticks) {
  if (pulse_ticks == 0) return {0, FULL_BIT};
  if (pulse_ticks >= 4096) return {FULL_BIT, 0};
  return {channel_on_tick(channel), channel_off_tick(channel, pulse_ticks)};
}

// True if MODE1 and PRE_SCALE read back as begin() left them: awake, internal oscillator (EXTCLK clear),
// auto-increment on, at the prescale it set. A chip whose supply dipped comes back asleep with auto-increment off
// (MODE1 0x11) at PRE_SCALE 0x1E and still acknowledges every write, so only reading it back shows it: asleep or with
// EXTCLK set it makes no pulses, and without auto-increment the four bytes of a channel write all land in its first
// register (review 2026-12-02, C16; Audit 2026-12-07, hand1-firmware-app-10).
inline bool still_set_up(uint8_t mode1, uint8_t prescale, uint8_t want) {
  return (mode1 & (MODE1_EXTCLK | MODE1_SLEEP | MODE1_AI)) == MODE1_AI && prescale == want;
}

}  // namespace pca
}  // namespace hand1
