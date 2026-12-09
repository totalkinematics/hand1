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
#include "src/serial_tx.hpp"

static_assert(NUM_BOARDS == 2, "update the board list below");
static const size_t EEPROM_BYTES = 256;  // arduino-pico flash emulation minimum
static_assert(sizeof(hand1::Calibration) <= EEPROM_BYTES, "calibration record too large");
static const uint32_t I2C_TIMEOUT_MS = 10;  // a PCA9685 transfer takes about 0.2 ms at 400 kHz
static const int RAIL_SAMPLES = 8;          // a few microseconds each
static const size_t SERIAL_BYTES_PER_PASS = LINE_MAX_LEN + 2;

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
  float rail_volts() override {  // 12-bit ADC, 3.3 V reference; the mean of RAIL_SAMPLES readings, so one noisy one cannot decide
    uint32_t sum = 0;
    for (int i = 0; i < RAIL_SAMPLES; ++i) sum += analogRead(RAIL_SENSE_PIN);
    return (float)sum / RAIL_SAMPLES * (3.3f / 4095.0f) * RAIL_DIVIDER;
  }
};

static PcaOutput output;
static hand1::Controller controller(output);
static hand1::LineReader reader;
static hand1::ReplyTx reply_tx;
static char reply_buf[REPLY_MAX_LEN];
static uint32_t last_tick_ms = 0;
static bool serial_connected = false;

void setup() {
  digitalWrite(OE_PIN, HIGH);  // level first, so the pin never drives low: outputs disabled until an explicit E
  pinMode(OE_PIN, OUTPUT);
  analogReadResolution(12);
  (void)analogRead(RAIL_SENSE_PIN);  // prime RP2040 ADC mux & pin before first rail_volts() check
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
  const uint32_t now = millis();
  if (now - last_tick_ms >= CONTROL_PERIOD_MS) {
    last_tick_ms = now;
    controller.tick(now);  // timeout check, slew, PWM update before reading buffered commands (hand1-firmware-app-7)
  }
  // Reset LineReader and drop unsent dead-session replies on USB CDC disconnect so partial bytes
  // from a crashed host cannot prefix the next session's first command (CARBON-R12-2).
  if (!hand1::poll_serial_session(Serial, reader, reply_tx, serial_connected, SERIAL_BYTES_PER_PASS)) return;
  reply_tx.pump(Serial, millis());  // fresh timestamp after tick() so a slow I2C tick does not shrink STALL_TIMEOUT_MS
  // At most one line per pass, so a stream of bytes cannot starve the tick above or the watchdog reset (review
  // 2026-12-02, M16).
  switch (reader.pump(Serial, SERIAL_BYTES_PER_PASS)) {
    case hand1::LineReader::LINE:
      hand1::serve_line(controller, reply_tx, Serial, reader.line(), reply_buf, sizeof reply_buf, millis);
      break;
    case hand1::LineReader::TOO_LONG: {
      const uint32_t tx_now = millis();
      reply_tx.send_line("ERR line too long", tx_now);
      reply_tx.pump(Serial, tx_now);
      break;
    }
    case hand1::LineReader::BAD_BYTE: {
      const uint32_t tx_now = millis();
      reply_tx.send_line("ERR bad byte in line", tx_now);
      reply_tx.pump(Serial, tx_now);
      break;
    }
    case hand1::LineReader::NONE:
      break;
  }
}
