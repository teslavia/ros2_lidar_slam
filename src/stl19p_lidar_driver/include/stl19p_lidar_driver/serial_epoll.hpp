#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace stl19p {

/// Non-blocking Linux epoll serial reader for 230400 bps 8N1 UART.
class SerialEpoll {
public:
  SerialEpoll() = default;
  ~SerialEpoll();

  SerialEpoll(const SerialEpoll&) = delete;
  SerialEpoll& operator=(const SerialEpoll&) = delete;

  bool open(const std::string& port, std::string& err_msg);
  void close() noexcept;
  bool is_open() const noexcept { return serial_fd_ >= 0 && epoll_fd_ >= 0; }

  /// Waits up to timeout_ms for readable bytes.
  /// Returns: >0 bytes read, 0 on timeout, -1 on I/O error or disconnect.
  ssize_t read_some(uint8_t* dst, std::size_t max_len, int timeout_ms);

private:
  int serial_fd_{-1};
  int epoll_fd_{-1};
};

}  // namespace stl19p
