// Non-blocking line transmitter for USB CDC replies (Audit 2026-12-07, hand1-firmware-app-1).
// Hardware-free: shared by firmware/firmware.ino and the host tests.
//
// RP2040 TinyUSB CDC has a 256-byte TX FIFO and SerialUSB::write() busy-waits for 1.0 s if the
// host stops draining USB IN while DTR is asserted—bypassing the 300 ms command timeout, 30 ms
// rail stop and 10 ms board check and tripping the 1 s watchdog. ReplyTx only writes up to
// sink.availableForWrite() bytes per loop() pass and abandons any stalled remainder after
// STALL_TIMEOUT_MS without ever blocking.
#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "../config.h"

namespace hand1 {

class ReplyTx {
 public:
  static const uint32_t STALL_TIMEOUT_MS = 25;

  ReplyTx() : len_(0), pos_(0), sep_len_(0), last_progress_ms_(0), dropped_(0), needs_sep_(false) {}

  bool pending() const { return pos_ < len_; }
  uint32_t dropped() const { return dropped_; }

  // Queue one reply line (without trailing CR/LF). If an earlier reply was still unsent, it is
  // dropped so newer replies (such as OK X) are never held behind a stalled stream; if partial
  // bytes of that earlier line had already left into the USB FIFO, a leading CR/LF terminates it
  // cleanly before the new line starts.
  void send_line(const char *s, uint32_t now_ms) {
    if (pending()) {
      if (pos_ > sep_len_) needs_sep_ = true;
      ++dropped_;
    }
    pos_ = 0;
    len_ = 0;
    sep_len_ = 0;
    if (needs_sep_) {
      buf_[len_++] = '\r';
      buf_[len_++] = '\n';
      sep_len_ = 2;
    }
    size_t n = s ? strlen(s) : 0;
    if (n > REPLY_MAX_LEN) n = REPLY_MAX_LEN;
    if (n) {
      memcpy(buf_ + len_, s, n);
      len_ += n;
    }
    buf_[len_++] = '\r';
    buf_[len_++] = '\n';
    last_progress_ms_ = now_ms;
  }

  // Write at most sink.availableForWrite() bytes without blocking. Drops the unsent remainder if
  // no byte has been accepted for STALL_TIMEOUT_MS.
  template <class Sink>
  void pump(Sink &sink, uint32_t now_ms) {
    if (!pending()) return;
    const int avail = sink.availableForWrite();
    if (avail > 0) {
      const size_t rem = len_ - pos_;
      const size_t chunk = (size_t)avail < rem ? (size_t)avail : rem;
      const size_t wrote = sink.write(reinterpret_cast<const uint8_t *>(buf_ + pos_), chunk);
      if (wrote > 0) {
        pos_ += wrote;
        last_progress_ms_ = now_ms;
        if (pos_ >= sep_len_) needs_sep_ = false;
        if (pos_ >= len_) {
          pos_ = len_ = sep_len_ = 0;
        }
        return;
      }
    }
    if (now_ms - last_progress_ms_ >= STALL_TIMEOUT_MS) {
      if (pos_ > sep_len_) needs_sep_ = true;
      pos_ = len_ = sep_len_ = 0;
      ++dropped_;
    }
  }

 private:
  char buf_[REPLY_MAX_LEN + 4];  // optional leading "\r\n" + reply + trailing "\r\n"
  size_t len_;
  size_t pos_;
  size_t sep_len_;
  uint32_t last_progress_ms_;
  uint32_t dropped_;
  bool needs_sep_;
};

}  // namespace hand1
