// Minimal driver for the NXP PCA9685 16-channel PWM controller over I2C (Arduino Wire).
#pragma once

#include <Arduino.h>
#include <Wire.h>

namespace hand1 {

class Pca9685 {
 public:
  Pca9685(TwoWire &wire, uint8_t address);
  // Set the PWM frequency, every channel full off and totem-pole outputs, then read the board back. True if every write
  // was acknowledged and verify() passes.
  bool begin(uint16_t freq_hz);
  bool set_pulse_us(uint8_t channel, uint16_t us);  // false if the board did not acknowledge the write
  bool full_off(uint8_t channel);
  bool all_off();
  // Read MODE1 and PRE_SCALE back, writing nothing. True if the board answers and is still as begin() left it.
  bool verify();

 private:
  bool write8(uint8_t reg, uint8_t value);
  bool read8(uint8_t reg, uint8_t *value);
  bool write_led(uint8_t reg, uint16_t on, uint16_t off);

  TwoWire &wire_;
  uint8_t address_;
  uint8_t prescale_;
};

}  // namespace hand1
