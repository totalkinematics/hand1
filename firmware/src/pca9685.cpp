#include "pca9685.h"

namespace hand1 {
namespace {

const uint8_t REG_MODE1 = 0x00;
const uint8_t REG_MODE2 = 0x01;
const uint8_t REG_LED0_ON_L = 0x06;
const uint8_t REG_ALL_LED_ON_L = 0xFA;
const uint8_t REG_PRESCALE = 0xFE;
const uint8_t MODE1_RESTART = 0x80;
const uint8_t MODE1_AI = 0x20;  // register auto-increment
const uint8_t MODE1_SLEEP = 0x10;
const uint8_t MODE2_OUTDRV = 0x04;  // totem-pole outputs
const uint32_t OSC_HZ = 25000000UL;  // internal oscillator, nominal
const uint16_t FULL_BIT = 0x1000;  // bit 4 of LEDn_OFF_H: output fully off

}  // namespace

Pca9685::Pca9685(TwoWire &wire, uint8_t address) : wire_(wire), address_(address), prescale_(121), ok_(false) {}

bool Pca9685::begin(uint16_t freq_hz) {
  uint32_t p = (OSC_HZ + 2048UL * freq_hz) / (4096UL * freq_hz);  // rounded
  if (p < 4) p = 4;
  if (p > 256) p = 256;
  prescale_ = (uint8_t)(p - 1);
  ok_ = true;  // every write clears it if the board does not answer
  if (write8(REG_MODE1, MODE1_SLEEP) && write8(REG_PRESCALE, prescale_) && write8(REG_MODE1, MODE1_AI)) {
    delay(1);  // oscillator start-up, 500 us max
    if (write8(REG_MODE1, MODE1_RESTART | MODE1_AI) && write8(REG_MODE2, MODE2_OUTDRV)) all_off();
  }
  return ok_;
}

bool Pca9685::set_pulse_us(uint8_t channel, uint16_t us) {
  if (channel > 15) return false;
  uint32_t ticks = (uint32_t)us * (OSC_HZ / 1000000UL) / ((uint32_t)prescale_ + 1);
  if (ticks > 4095) ticks = 4095;
  return write_led((uint8_t)(REG_LED0_ON_L + 4 * channel), 0, (uint16_t)ticks);
}

bool Pca9685::full_off(uint8_t channel) {
  if (channel > 15) return false;
  return write_led((uint8_t)(REG_LED0_ON_L + 4 * channel), 0, FULL_BIT);
}

bool Pca9685::all_off() { return write_led(REG_ALL_LED_ON_L, 0, FULL_BIT); }

bool Pca9685::write8(uint8_t reg, uint8_t value) {
  wire_.beginTransmission(address_);
  wire_.write(reg);
  wire_.write(value);
  if (wire_.endTransmission() == 0) return true;
  ok_ = false;
  return false;
}

bool Pca9685::write_led(uint8_t reg, uint16_t on, uint16_t off) {
  wire_.beginTransmission(address_);
  wire_.write(reg);
  wire_.write((uint8_t)(on & 0xFF));
  wire_.write((uint8_t)(on >> 8));
  wire_.write((uint8_t)(off & 0xFF));
  wire_.write((uint8_t)(off >> 8));
  if (wire_.endTransmission() == 0) return true;
  ok_ = false;
  return false;
}

}  // namespace hand1
