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
const uint8_t MODE1_AI = 0x20;  // register auto-increment
const uint8_t MODE1_SLEEP = 0x10;
const uint8_t MODE2_OUTDRV = 0x04;   // totem-pole outputs
const uint32_t OSC_HZ = 25000000UL;  // internal oscillator, nominal
const uint16_t FULL_BIT = 0x1000;    // bit 4 of LEDn_OFF_H: output fully off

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

// True if MODE1 and PRE_SCALE read back as begin() left them: awake, auto-increment on, at the prescale it set. A chip
// whose supply dipped comes back asleep with auto-increment off (MODE1 0x11) at PRE_SCALE 0x1E and still acknowledges
// every write, so only reading it back shows it: asleep it makes no pulses, and without auto-increment the four bytes
// of a channel write all land in its first register (review 2026-12-02, C16).
inline bool still_set_up(uint8_t mode1, uint8_t prescale, uint8_t want) {
  return (mode1 & (MODE1_SLEEP | MODE1_AI)) == MODE1_AI && prescale == want;
}

}  // namespace pca
}  // namespace hand1
