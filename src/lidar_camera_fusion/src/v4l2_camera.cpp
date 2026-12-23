#include "lidar_camera_fusion/v4l2_camera.hpp"

#include <cerrno>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace fusion {

namespace {
int xioctl(int fd, unsigned long request, void* arg) {
  int r;
  do {
    r = ::ioctl(fd, request, arg);
  } while (r == -1 && errno == EINTR);
  return r;
}

int64_t timespec_to_ns(const struct timespec& ts) noexcept {
  return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + static_cast<int64_t>(ts.tv_nsec);
}

int64_t v4l2_timestamp_to_realtime_ns(const struct v4l2_buffer& buf, bool& is_hw_mono) noexcept {
  struct timespec ts_rt {};
  struct timespec ts_mono {};
  ::clock_gettime(CLOCK_REALTIME, &ts_rt);
  ::clock_gettime(CLOCK_MONOTONIC, &ts_mono);
  const int64_t rt_ns = timespec_to_ns(ts_rt);
  const int64_t mono_ns = timespec_to_ns(ts_mono);

  const uint32_t ts_type = buf.flags & V4L2_BUF_FLAG_TIMESTAMP_MASK;
  if (ts_type == V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC &&
      (buf.timestamp.tv_sec > 0 || buf.timestamp.tv_usec > 0)) {
    const int64_t buf_mono_ns =
        static_cast<int64_t>(buf.timestamp.tv_sec) * 1000000000LL +
        static_cast<int64_t>(buf.timestamp.tv_usec) * 1000LL;
    is_hw_mono = true;
    return buf_mono_ns + (rt_ns - mono_ns);
  }
  is_hw_mono = false;
  return rt_ns;
}
}  // namespace

std::string V4l2Camera::resolve_device(const std::string& requested) {
  if (!requested.empty() && requested != "auto") {
    return requested;
  }
  DIR* dir = ::opendir("/sys/class/video4linux");
  if (!dir) {
    return "/dev/video11";
  }
  std::string found;
  struct dirent* ent = nullptr;
  while ((ent = ::readdir(dir)) != nullptr) {
    const std::string vname(ent->d_name);
    if (vname.rfind("video", 0) != 0) {
      continue;
    }
    std::ifstream ifs("/sys/class/video4linux/" + vname + "/name");
    std::string drv_name;
    if (std::getline(ifs, drv_name)) {
      if (drv_name.find("rkisp_mainpath") != std::string::npos) {
        found = "/dev/" + vname;
        break;
      }
    }
  }
  ::closedir(dir);
  return found.empty() ? "/dev/video11" : found;
}

V4l2Camera::~V4l2Camera() {
  close();
}

bool V4l2Camera::open(const std::string& device, int width, int height, std::string& err_msg) {
  close();
  const std::string dev_path = resolve_device(device);

  fd_ = ::open(dev_path.c_str(), O_RDWR | O_NONBLOCK);
  if (fd_ < 0) {
    err_msg = "open(" + dev_path + ") failed: " + std::strerror(errno);
    return false;
  }

  struct v4l2_capability cap {};
  if (xioctl(fd_, VIDIOC_QUERYCAP, &cap) < 0) {
    err_msg = std::string("VIDIOC_QUERYCAP failed: ") + std::strerror(errno);
    close();
    return false;
  }

  const uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps : cap.capabilities;
  is_mplane_ = (caps & V4L2_CAP_VIDEO_CAPTURE_MPLANE) != 0;
  if (!is_mplane_ && !(caps & V4L2_CAP_VIDEO_CAPTURE)) {
    err_msg = "Device does not support video capture";
    close();
    return false;
  }

  const uint32_t buf_type = is_mplane_ ? V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE
                                       : V4L2_BUF_TYPE_VIDEO_CAPTURE;

  // Prefer NV12 (native RK3588 RKISP format), fall back to MJPEG / YUYV for UVC
  const uint32_t try_fmts[] = {V4L2_PIX_FMT_NV12, V4L2_PIX_FMT_MJPEG, V4L2_PIX_FMT_YUYV};
  bool fmt_ok = false;
  for (uint32_t pf : try_fmts) {
    struct v4l2_format fmt {};
    fmt.type = buf_type;
    if (is_mplane_) {
      fmt.fmt.pix_mp.width = static_cast<uint32_t>(width);
      fmt.fmt.pix_mp.height = static_cast<uint32_t>(height);
      fmt.fmt.pix_mp.pixelformat = pf;
      fmt.fmt.pix_mp.field = V4L2_FIELD_NONE;
      fmt.fmt.pix_mp.num_planes = 1;
    } else {
      fmt.fmt.pix.width = static_cast<uint32_t>(width);
      fmt.fmt.pix.height = static_cast<uint32_t>(height);
      fmt.fmt.pix.pixelformat = pf;
      fmt.fmt.pix.field = V4L2_FIELD_NONE;
    }
    if (xioctl(fd_, VIDIOC_S_FMT, &fmt) == 0) {
      if (is_mplane_) {
        width_ = static_cast<int>(fmt.fmt.pix_mp.width);
        height_ = static_cast<int>(fmt.fmt.pix_mp.height);
        pixfmt_ = fmt.fmt.pix_mp.pixelformat;
      } else {
        width_ = static_cast<int>(fmt.fmt.pix.width);
        height_ = static_cast<int>(fmt.fmt.pix.height);
        pixfmt_ = fmt.fmt.pix.pixelformat;
      }
      if (pixfmt_ == V4L2_PIX_FMT_NV12 || pixfmt_ == V4L2_PIX_FMT_MJPEG ||
          pixfmt_ == V4L2_PIX_FMT_YUYV) {
        fmt_ok = true;
        break;
      }
    }
  }
  if (!fmt_ok) {
    err_msg = "Failed to negotiate NV12/MJPEG/YUYV format";
    close();
    return false;
  }

  struct v4l2_requestbuffers req {};
  req.count = 4;
  req.type = buf_type;
  req.memory = V4L2_MEMORY_MMAP;
  if (xioctl(fd_, VIDIOC_REQBUFS, &req) < 0 || req.count < 2) {
    err_msg = std::string("VIDIOC_REQBUFS failed: ") + std::strerror(errno);
    close();
    return false;
  }

  buffers_.resize(req.count);
  for (uint32_t i = 0; i < req.count; ++i) {
    struct v4l2_buffer buf {};
    struct v4l2_plane planes[VIDEO_MAX_PLANES] {};
    buf.type = buf_type;
    buf.memory = V4L2_MEMORY_MMAP;
    buf.index = i;
    if (is_mplane_) {
      buf.m.planes = planes;
      buf.length = 1;
    }
    if (xioctl(fd_, VIDIOC_QUERYBUF, &buf) < 0) {
      err_msg = std::string("VIDIOC_QUERYBUF failed: ") + std::strerror(errno);
      close();
      return false;
    }

    const std::size_t len = is_mplane_ ? planes[0].length : buf.length;
    const off_t off = is_mplane_ ? static_cast<off_t>(planes[0].m.mem_offset)
                                 : static_cast<off_t>(buf.m.offset);
    void* ptr = ::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, off);
    if (ptr == MAP_FAILED) {
      err_msg = std::string("mmap failed: ") + std::strerror(errno);
      close();
      return false;
    }
    buffers_[i] = {ptr, len};

    if (xioctl(fd_, VIDIOC_QBUF, &buf) < 0) {
      err_msg = std::string("VIDIOC_QBUF failed: ") + std::strerror(errno);
      close();
      return false;
    }
  }

  uint32_t type = buf_type;
  if (xioctl(fd_, VIDIOC_STREAMON, &type) < 0) {
    err_msg = std::string("VIDIOC_STREAMON failed: ") + std::strerror(errno);
    close();
    return false;
  }
  streaming_ = true;
  return true;
}

void V4l2Camera::close() noexcept {
  if (fd_ >= 0 && streaming_) {
    uint32_t type = is_mplane_ ? V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE
                               : V4L2_BUF_TYPE_VIDEO_CAPTURE;
    xioctl(fd_, VIDIOC_STREAMOFF, &type);
  }
  streaming_ = false;
  for (auto& b : buffers_) {
    if (b.start != nullptr && b.start != MAP_FAILED) {
      ::munmap(b.start, b.length);
    }
  }
  buffers_.clear();
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

bool V4l2Camera::grab_bgr(cv::Mat& bgr_out, CapturedFrameMeta& meta, int timeout_ms) {
  meta = CapturedFrameMeta{};
  if (!is_open()) {
    return false;
  }

  struct pollfd pfd {};
  pfd.fd = fd_;
  pfd.events = POLLIN;
  const int pr = ::poll(&pfd, 1, timeout_ms);
  if (pr <= 0) {
    return false;
  }

  const uint32_t buf_type = is_mplane_ ? V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE
                                       : V4L2_BUF_TYPE_VIDEO_CAPTURE;
  struct v4l2_buffer latest_buf {};
  struct v4l2_plane latest_planes[VIDEO_MAX_PLANES] {};
  latest_buf.type = buf_type;
  latest_buf.memory = V4L2_MEMORY_MMAP;
  if (is_mplane_) {
    latest_buf.m.planes = latest_planes;
    latest_buf.length = 1;
  }
  if (xioctl(fd_, VIDIOC_DQBUF, &latest_buf) < 0) {
    return false;
  }

  // Drain any stale queued buffers immediately so downstream always gets the freshest frame
  for (int drain = 0; drain < 3; ++drain) {
    struct v4l2_buffer next_buf {};
    struct v4l2_plane next_planes[VIDEO_MAX_PLANES] {};
    next_buf.type = buf_type;
    next_buf.memory = V4L2_MEMORY_MMAP;
    if (is_mplane_) {
      next_buf.m.planes = next_planes;
      next_buf.length = 1;
    }
    if (xioctl(fd_, VIDIOC_DQBUF, &next_buf) < 0) {
      break;  // EAGAIN: latest_buf is truly the newest frame in kernel ring
    }
    // Re-queue the older frame and promote next_buf
    xioctl(fd_, VIDIOC_QBUF, &latest_buf);
    latest_buf = next_buf;
    if (is_mplane_) {
      std::memcpy(latest_planes, next_planes, sizeof(latest_planes));
      latest_buf.m.planes = latest_planes;
    }
    ++meta.dropped_stale;
  }

  meta.stamp_ns = v4l2_timestamp_to_realtime_ns(latest_buf, meta.hw_monotonic);

  const uint32_t idx = latest_buf.index;
  const std::size_t bytes_used = is_mplane_ ? latest_planes[0].bytesused : latest_buf.bytesused;
  const auto* raw = static_cast<const uint8_t*>(buffers_[idx].start);

  bool decoded = false;
  if (pixfmt_ == V4L2_PIX_FMT_NV12) {
    const std::size_t needed = static_cast<std::size_t>(width_ * height_ * 3 / 2);
    if (bytes_used >= needed) {
      cv::Mat yuv(height_ * 3 / 2, width_, CV_8UC1, const_cast<uint8_t*>(raw));
      cv::cvtColor(yuv, bgr_out, cv::COLOR_YUV2BGR_NV12);
      decoded = true;
    }
  } else if (pixfmt_ == V4L2_PIX_FMT_YUYV) {
    const std::size_t needed = static_cast<std::size_t>(width_ * height_ * 2);
    if (bytes_used >= needed) {
      cv::Mat yuyv(height_, width_, CV_8UC2, const_cast<uint8_t*>(raw));
      cv::cvtColor(yuyv, bgr_out, cv::COLOR_YUV2BGR_YUY2);
      decoded = true;
    }
  } else if (pixfmt_ == V4L2_PIX_FMT_MJPEG) {
    cv::Mat raw_buf(1, static_cast<int>(bytes_used), CV_8UC1, const_cast<uint8_t*>(raw));
    bgr_out = cv::imdecode(raw_buf, cv::IMREAD_COLOR);
    decoded = !bgr_out.empty();
  }

  xioctl(fd_, VIDIOC_QBUF, &latest_buf);
  return decoded;
}

}  // namespace fusion
