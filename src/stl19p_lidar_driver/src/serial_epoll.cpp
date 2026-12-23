#include "stl19p_lidar_driver/serial_epoll.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/epoll.h>
#include <termios.h>
#include <unistd.h>

namespace stl19p {

SerialEpoll::~SerialEpoll() {
  close();
}

bool SerialEpoll::open(const std::string& port, std::string& err_msg) {
  close();

  serial_fd_ = ::open(port.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
  if (serial_fd_ < 0) {
    err_msg = "open(" + port + ") failed: " + std::strerror(errno);
    return false;
  }

  struct termios tty {};
  if (::tcgetattr(serial_fd_, &tty) != 0) {
    err_msg = std::string("tcgetattr failed: ") + std::strerror(errno);
    close();
    return false;
  }

  ::cfmakeraw(&tty);
  tty.c_cflag |= (CLOCAL | CREAD);
  tty.c_cflag &= ~static_cast<tcflag_t>(CSTOPB | CRTSCTS);
  tty.c_cc[VMIN] = 0;
  tty.c_cc[VTIME] = 0;

  if (::cfsetispeed(&tty, B230400) != 0 || ::cfsetospeed(&tty, B230400) != 0) {
    err_msg = std::string("cfset[io]speed(B230400) failed: ") + std::strerror(errno);
    close();
    return false;
  }

  if (::tcsetattr(serial_fd_, TCSANOW, &tty) != 0) {
    err_msg = std::string("tcsetattr failed: ") + std::strerror(errno);
    close();
    return false;
  }
  ::tcflush(serial_fd_, TCIOFLUSH);

  epoll_fd_ = ::epoll_create1(EPOLL_CLOEXEC);
  if (epoll_fd_ < 0) {
    err_msg = std::string("epoll_create1 failed: ") + std::strerror(errno);
    close();
    return false;
  }

  struct epoll_event ev {};
  ev.events = EPOLLIN | EPOLLERR | EPOLLHUP;
  ev.data.fd = serial_fd_;
  if (::epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, serial_fd_, &ev) != 0) {
    err_msg = std::string("epoll_ctl failed: ") + std::strerror(errno);
    close();
    return false;
  }

  return true;
}

void SerialEpoll::close() noexcept {
  if (epoll_fd_ >= 0) {
    ::close(epoll_fd_);
    epoll_fd_ = -1;
  }
  if (serial_fd_ >= 0) {
    ::close(serial_fd_);
    serial_fd_ = -1;
  }
}

ssize_t SerialEpoll::read_some(uint8_t* dst, std::size_t max_len, int timeout_ms) {
  if (!is_open()) {
    return -1;
  }

  struct epoll_event events[1];
  const int ready = ::epoll_wait(epoll_fd_, events, 1, timeout_ms);
  if (ready < 0) {
    if (errno == EINTR) {
      return 0;
    }
    return -1;
  }
  if (ready == 0) {
    return 0;
  }
  if (events[0].events & (EPOLLERR | EPOLLHUP)) {
    return -1;
  }

  const ssize_t n = ::read(serial_fd_, dst, max_len);
  if (n < 0) {
    if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
      return 0;
    }
    return -1;
  }
  if (n == 0) {
    // EOF on USB-UART indicates device unplug
    return -1;
  }
  return n;
}

}  // namespace stl19p
