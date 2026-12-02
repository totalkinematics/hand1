// Minimal driver for the NXP PCA9685 16-channel PWM controller over I2C (Arduino Wire).
#pragma once

#include <Arduino.h>
#include <Wire.h>

namespace hand1 {

class Pca9685 {
 public:
  Pca9685(TwoWire &wire, uint8_t address);
  bool begin(uint16_t freq_hz);  // set the PWM frequency, totem-pole outputs, all channels off
  bool set_pulse_us(uint8_t channel, uint16_t us);
  bool full_off(uint8_t channel);
  bool all_off();
  bool ok() const { return ok_; }  // false from the first write the board did not answer until begin() succeeds

 private:
  bool write8(uint8_t reg, uint8_t value);
  bool write_led(uint8_t reg, uint16_t on, uint16_t off);

  TwoWire &wire_;
  uint8_t address_;
  uint8_t prescale_;
  bool ok_;
};

}  // namespace hand1
