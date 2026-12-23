#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace stl19p {

/// Fixed-capacity byte ring buffer (single-threaded parser, zero heap allocation).
template <std::size_t Capacity>
class ByteRingBuffer {
public:
  static_assert((Capacity & (Capacity - 1)) == 0, "Capacity must be a power of two");

  std::size_t size() const noexcept { return count_; }
  std::size_t free_space() const noexcept { return Capacity - count_; }
  bool empty() const noexcept { return count_ == 0; }

  void clear() noexcept {
    head_ = 0;
    tail_ = 0;
    count_ = 0;
  }

  std::size_t push(const uint8_t* data, std::size_t len) noexcept {
    const std::size_t to_write = (len <= free_space()) ? len : free_space();
    for (std::size_t i = 0; i < to_write; ++i) {
      buf_[tail_] = data[i];
      tail_ = (tail_ + 1) & kMask;
    }
    count_ += to_write;
    return to_write;
  }

  uint8_t peek(std::size_t offset) const noexcept {
    return buf_[(head_ + offset) & kMask];
  }

  bool copy_out(uint8_t* dst, std::size_t len) const noexcept {
    if (len > count_) {
      return false;
    }
    for (std::size_t i = 0; i < len; ++i) {
      dst[i] = buf_[(head_ + i) & kMask];
    }
    return true;
  }

  void drop(std::size_t len) noexcept {
    const std::size_t n = (len <= count_) ? len : count_;
    head_ = (head_ + n) & kMask;
    count_ -= n;
  }

private:
  static constexpr std::size_t kMask = Capacity - 1;
  std::array<uint8_t, Capacity> buf_{};
  std::size_t head_{0};
  std::size_t tail_{0};
  std::size_t count_{0};
};

}  // namespace stl19p
