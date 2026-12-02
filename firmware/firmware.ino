// hand1 firmware: Raspberry Pi Pico (RP2040) driving 18 servos through two PCA9685 boards.
// Build: arduino-cli compile -b rp2040:rp2040:rpipico firmware   (docs/decisions.md D4)
// Protocol: src/controller.h and docs/wiring.md. Safety rules: docs/decisions.md E1-E5, E11.
#include <Arduino.h>
#include <EEPROM.h>
#include <Wire.h>

#include "config.h"
#include "src/calibration.hpp"
#include "src/controller.h"
#include "src/pca9685.h"

static_assert(NUM_BOARDS == 2, "update the board list below");
static const size_t EEPROM_BYTES = 256;  // arduino-pico flash emulation minimum
static_assert(sizeof(hand1::Calibration) <= EEPROM_BYTES, "calibration record too large");

static hand1::Pca9685 boards[NUM_BOARDS] = {hand1::Pca9685(Wire, PCA_ADDRESS[0]),
                                             hand1::Pca9685(Wire, PCA_ADDRESS[1])};

class PcaOutput : public hand1::Output {
 public:
  bool set_pulse(uint8_t board, uint8_t channel, uint16_t us) override { return boards[board].set_pulse_us(channel, us); }
  void all_off() override {
    digitalWrite(OE_PIN, HIGH);  // hardware disable first: works even if I2C is stuck (E1)
    for (int b = 0; b < NUM_BOARDS; ++b) boards[b].all_off();
  }
  void enable_outputs() override { digitalWrite(OE_PIN, LOW); }
  bool save_calibration(const hand1::Calibration &c) override {
    EEPROM.put(0, c);
    return EEPROM.commit();
  }
  bool board_setup(uint8_t board) override { return boards[board].begin(PWM_FREQUENCY_HZ); }
  bool board_check(uint8_t board) override { return boards[board].verify(); }
  float rail_volts() override { return analogRead(RAIL_SENSE_PIN) * (3.3f / 4095.0f) * RAIL_DIVIDER; }  // 12-bit ADC, 3.3 V reference
};

static PcaOutput output;
static hand1::Controller controller(output);
static char line_buf[LINE_MAX_LEN + 1];
static size_t line_len = 0;
static bool line_overflow = false;
static char reply_buf[REPLY_MAX_LEN];
static uint32_t last_tick_ms = 0;
static const uint32_t I2C_TIMEOUT_MS = 10;  // a PCA9685 transfer takes about 0.2 ms at 400 kHz

void setup() {
  digitalWrite(OE_PIN, HIGH);  // level first, so the pin never drives low: outputs disabled until an explicit E
  pinMode(OE_PIN, OUTPUT);
  analogReadResolution(12);
  Serial.begin(SERIAL_BAUD);
  Wire.setSDA(I2C_SDA_PIN);
  Wire.setSCL(I2C_SCL_PIN);
  Wire.begin();
  Wire.setClock(I2C_HZ);
  // A transfer that has not finished in I2C_TIMEOUT_MS fails, so its write reads as not acknowledged and stops the
  // hand with reason board, and the bus is clocked free in case a board holds SDA low. Without this, Wire waits
  // Stream's default 1000 ms, as long as the watchdog.
  Wire.setTimeout(I2C_TIMEOUT_MS, true);
  for (int b = 0; b < NUM_BOARDS; ++b) boards[b].begin(PWM_FREQUENCY_HZ);
  EEPROM.begin(EEPROM_BYTES);
  hand1::Calibration stored;
  EEPROM.get(0, stored);
  controller.begin(&stored, millis());
  last_tick_ms = millis();
  rp2040.wdt_begin(WATCHDOG_MS);  // resets a hung loop (E3)
}

void loop() {
  rp2040.wdt_reset();
  while (Serial.available() > 0) {
    const int c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (line_overflow) {
        Serial.println("ERR line too long");
      } else if (line_len > 0) {
        line_buf[line_len] = '\0';
        controller.handle(line_buf, millis(), reply_buf, sizeof reply_buf);
        Serial.println(reply_buf);
      }
      line_len = 0;
      line_overflow = false;
    } else if (line_len < LINE_MAX_LEN) {
      line_buf[line_len++] = (char)c;
    } else {
      line_overflow = true;
    }
  }
  const uint32_t now = millis();
  if (now - last_tick_ms >= CONTROL_PERIOD_MS) {
    last_tick_ms = now;
    controller.tick(now);  // timeout check, slew, PWM update
  }
}
