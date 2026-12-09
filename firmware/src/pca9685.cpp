#include "pca9685.h"

#include "pca9685_regs.h"

namespace hand1 {

Pca9685::Pca9685(TwoWire &wire, uint8_t address) : wire_(wire), address_(address), prescale_(121) {}

bool Pca9685::begin(uint16_t freq_hz) {
  using namespace pca;
  prescale_ = prescale_for(freq_hz);
  // Asleep, with auto-increment on, the prescale is set and every channel turned full off before the oscillator
  // starts, so no channel restarts on an old value.
  if (!(write8(REG_MODE1, MODE1_SLEEP) && write8(REG_PRESCALE, prescale_) && write8(REG_MODE1, MODE1_SLEEP | MODE1_AI) &&
        all_off() && write8(REG_MODE1, MODE1_AI))) {
    return false;
  }
  delay(1);  // oscillator start-up, 500 us max
  return write8(REG_MODE1, MODE1_RESTART | MODE1_AI) && write8(REG_MODE2, MODE2_OUTDRV) && verify();
}

bool Pca9685::verify() {
  uint8_t mode1 = 0, mode2 = 0, prescale = 0;
  return read8(pca::REG_MODE1, &mode1) && read8(pca::REG_MODE2, &mode2) && read8(pca::REG_PRESCALE, &prescale) &&
         pca::still_set_up(mode1, prescale, prescale_) && (mode2 & 0x1F) == pca::MODE2_OUTDRV;
}

bool Pca9685::set_pulse_us(uint8_t channel, uint16_t us) {
  if (channel > 15) return false;
  const pca::ChannelCounts c = pca::channel_counts(channel, pca::ticks_for(us, prescale_));
  return write_led((uint8_t)(pca::REG_LED0_ON_L + 4 * channel), c.on, c.off);
}

bool Pca9685::all_off() {
  // Single-byte writes to ALL_LED_OFF_H then ALL_LED_ON_H so shutting channels off never depends on MODE1.AI == 1
  // and PCA9685 §7.3.3 Full-OFF precedence takes effect immediately on the first I2C transaction.
  return write8(pca::REG_ALL_LED_OFF_H, 0x10) && write8(pca::REG_ALL_LED_ON_H, 0x00);
}

bool Pca9685::write8(uint8_t reg, uint8_t value) {
  wire_.beginTransmission(address_);
  wire_.write(reg);
  wire_.write(value);
  return wire_.endTransmission() == 0;
}

bool Pca9685::read8(uint8_t reg, uint8_t *value) {
  wire_.beginTransmission(address_);
  wire_.write(reg);
  if (wire_.endTransmission(false) != 0 || wire_.requestFrom(address_, (size_t)1) != 1) return false;
  *value = (uint8_t)wire_.read();
  return true;
}

bool Pca9685::write_led(uint8_t reg, uint16_t on, uint16_t off) {
  wire_.beginTransmission(address_);
  wire_.write(reg);
  wire_.write((uint8_t)(on & 0xFF));
  wire_.write((uint8_t)(on >> 8));
  wire_.write((uint8_t)(off & 0xFF));
  wire_.write((uint8_t)(off >> 8));
  return wire_.endTransmission() == 0;
}

}  // namespace hand1
