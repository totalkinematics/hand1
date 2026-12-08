// Non-blocking multi-reply FIFO ring transmitter for USB CDC replies
// (Audit 2026-12-07, hand1-firmware-app-1, NEON-2, NEON-3, CARBON-R1-1).
// Hardware-free: shared by firmware/firmware.ino and the host tests.
//
// RP2040 TinyUSB CDC has a 256-byte TX FIFO and SerialUSB::write() busy-waits for 1.0 s if the
// host stops draining USB IN while DTR is asserted—bypassing the 300 ms command timeout, 30 ms
// rail stop and 10 ms board check and tripping the 1 s watchdog. ReplyTx queues complete reply
// lines in a bounded FIFO byte ring (>= 2 maximal replies), writes at most
// sink.availableForWrite() bytes per loop() pass without ever blocking, drops stalled replies
// after STALL_TIMEOUT_MS, and drains a recovery NUL+CR/LF ("\0\r\n") poison terminator as soon as
// TX space reopens so any mid-line cutoff is unambiguously rejected by the host (CARBON-R9-1).
#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "../config.h"

namespace hand1 {

class ReplyTx {
 public:
  // Exceeds SerialLink.timeout_s (50 ms) so a brief host pause never drops a healthy reply,
  // while staying well within COMMAND_TIMEOUT_MS (300 ms).
  static const uint32_t STALL_TIMEOUT_MS = 60;
  // Holds >= 2 maximal REPLY_MAX_LEN replies (2 * 1538 = 3076 B) or 6 full L replies (~652 B)
  // without truncating pipelined traffic (< 1.6% of RP2040's 264 KB SRAM).
  static const size_t CAPACITY = 4096;
  static_assert(CAPACITY >= 2 * (REPLY_MAX_LEN + 2) + 3, "ReplyTx ring must hold at least 2 full replies");

  ReplyTx() : head_(0), count_(0), last_progress_ms_(0), dropped_(0), mid_line_(false), sep_pending_(0) {}

  bool pending() const { return count_ > 0; }
  uint32_t dropped() const { return dropped_; }

  // Discard any unsent reply lines when the USB CDC host disconnects (CARBON-R12-2). If a reply was
  // already partially written to the USB TX FIFO, drop_oldest_line() latches the recovery NUL+CR/LF
  // poison terminator so a fast reconnect cannot concatenate its first reply onto that prefix.
  void drop_pending() {
    while (count_ > 0) {
      drop_oldest_line();
    }
  }

  // Queue one reply line (without trailing CR/LF) in FIFO order. If the ring does not have enough
  // space, whole oldest queued lines are dropped first so newer replies (such as OK X) are never
  // lost behind a stalled backlog; if a dropped line was already partially on the wire, a recovery
  // NUL+CR/LF ("\0\r\n") poison terminator is latched to mark and end it before the next line begins.
  //
  // `now_ms` should be sampled AFTER controller.handle() returns; `blocked_ms` is the duration
  // spent inside controller.handle() (e.g. a 45-400 ms C S flash erase or 10-20 ms I2C timeout)
  // so time spent blocking the CPU is not charged against the host TX stall deadline.
  void send_line(const char *s, uint32_t now_ms, uint32_t blocked_ms = 0) {
    size_t n = s ? strlen(s) : 0;
    if (n > REPLY_MAX_LEN) n = REPLY_MAX_LEN;
    const size_t need = n + 2;  // payload + "\r\n"

    while (CAPACITY - count_ < need) {
      drop_oldest_line();
    }
    if (count_ == 0) {
      last_progress_ms_ = now_ms;
    } else if (blocked_ms > 0) {
      const uint32_t elapsed = now_ms - last_progress_ms_;
      last_progress_ms_ = elapsed >= blocked_ms ? (uint32_t)(last_progress_ms_ + blocked_ms) : now_ms;
    }
    for (size_t i = 0; i < n; ++i) {
      const char c = s[i];
      push_byte((c == '\r' || c == '\n') ? ' ' : c);
    }
    push_byte('\r');
    push_byte('\n');
  }

  // Write at most sink.availableForWrite() bytes without blocking. Opportunistically drains any
  // pending recovery NUL+CR/LF as soon as TX space opens (even when no reply is queued). Drops queued
  // replies if no byte has been accepted for STALL_TIMEOUT_MS.
  template <class Sink>
  void pump(Sink &sink, uint32_t now_ms) {
    if (sep_pending_ == 0 && count_ == 0) return;

    int avail = sink.availableForWrite();
    bool made_progress = false;

    if (sep_pending_ > 0 && avail > 0) {
      static const uint8_t SEP[3] = {'\0', '\r', '\n'};
      const size_t offset = sizeof(SEP) - sep_pending_;
      const size_t chunk = (size_t)avail < (size_t)sep_pending_ ? (size_t)avail : (size_t)sep_pending_;
      const size_t wrote = sink.write(SEP + offset, chunk);
      if (wrote > 0) {
        sep_pending_ = (uint8_t)(sep_pending_ - wrote);
        if (sep_pending_ == 0) mid_line_ = false;
        avail = wrote < chunk ? 0 : avail - (int)wrote;
        last_progress_ms_ = now_ms;
        made_progress = true;
      } else {
        avail = 0;  // sink refused write (e.g. disconnected): do not retry this pass
      }
    }

    while (sep_pending_ == 0 && count_ > 0 && avail > 0) {
      const size_t contig = CAPACITY - head_;
      size_t chunk = count_ < contig ? count_ : contig;
      if ((size_t)avail < chunk) chunk = (size_t)avail;
      const size_t wrote = sink.write(reinterpret_cast<const uint8_t *>(buf_ + head_), chunk);
      if (wrote == 0) break;
      mid_line_ = (buf_[head_ + wrote - 1] != '\n');
      head_ = (head_ + wrote) % CAPACITY;
      count_ -= wrote;
      avail -= (int)wrote;
      last_progress_ms_ = now_ms;
      made_progress = true;
      if (wrote < chunk) break;
    }

    if (!made_progress && count_ > 0 && (uint32_t)(now_ms - last_progress_ms_) >= STALL_TIMEOUT_MS) {
      while (count_ > 0) {
        drop_oldest_line();
      }
    }
  }

 private:
  void push_byte(char c) {
    buf_[(head_ + count_) % CAPACITY] = c;
    ++count_;
  }

  void drop_oldest_line() {
    if (count_ == 0) return;
    if (mid_line_ && sep_pending_ == 0) sep_pending_ = 3;
    while (count_ > 0) {
      const char c = buf_[head_];
      head_ = (head_ + 1) % CAPACITY;
      --count_;
      if (c == '\n') break;
    }
    ++dropped_;
  }

  char buf_[CAPACITY];
  size_t head_;
  size_t count_;
  uint32_t last_progress_ms_;
  uint32_t dropped_;
  bool mid_line_;
  uint8_t sep_pending_;
};

// Execute one complete command line and queue/pump its reply using an injected millisecond clock.
// Sampling `cmd_now` before handle() and `tx_now` after handle() credits `tx_now - cmd_now` to any
// already queued reply so blocking handlers (such as a 45-400 ms C S flash erase or 10-20 ms I2C
// timeout) never burn ReplyTx::STALL_TIMEOUT_MS (NEON-3, OPUS-2).
template <class ControllerT, class Sink, class Clock>
void serve_line(ControllerT &controller,
                ReplyTx &reply_tx,
                Sink &sink,
                const char *line,
                char *reply_buf,
                size_t reply_cap,
                Clock now_ms) {
  const uint32_t cmd_now = now_ms();
  controller.handle(line, cmd_now, reply_buf, reply_cap);
  const uint32_t tx_now = now_ms();
  reply_tx.send_line(reply_buf, tx_now, tx_now - cmd_now);
  reply_tx.pump(sink, tx_now);
}

// Track RP2040 USB CDC host connection state across disconnect/reconnect edges (CARBON-R12-2).
// Opening/closing CDC at 115200 baud does not reset the RP2040, so while disconnected (!port) we
// reset LineReader, drain bounded stale RX bytes, and drop dead-session ReplyTx lines. On a fresh
// connect edge we reset LineReader without touching port RX so byte 0 of the new session is never
// lost. Returns true when connected and ready for reply_tx.pump() / reader.pump().
template <class SerialT, class ReaderT>
bool poll_serial_session(SerialT &port,
                         ReaderT &reader,
                         ReplyTx &reply_tx,
                         bool &was_connected,
                         size_t max_discard_bytes) {
  if (!static_cast<bool>(port)) {
    reader.discard(port, max_discard_bytes);
    reply_tx.drop_pending();
    was_connected = false;
    return false;
  }
  if (!was_connected) {
    reader.reset();
    was_connected = true;
  }
  return true;
}

}  // namespace hand1
