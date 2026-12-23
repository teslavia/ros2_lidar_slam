#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace fusion {

struct CapturedFrameMeta {
  int64_t stamp_ns{0};       // ROS SystemTime (CLOCK_REALTIME) aligned to V4L2 kernel frame timestamp
  bool hw_monotonic{false};  // true if derived from kernel V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC
  uint32_t dropped_stale{0}; // number of stale queued frames drained before returning latest
};

/// Native Linux V4L2 MMAP camera capture supporting both RK3588 RKISP
/// V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE (NV12) and standard single-plane UVC cameras.
class V4l2Camera {
public:
  V4l2Camera() = default;
  ~V4l2Camera();

  V4l2Camera(const V4l2Camera&) = delete;
  V4l2Camera& operator=(const V4l2Camera&) = delete;

  bool open(const std::string& device, int width, int height, std::string& err_msg);
  void close() noexcept;
  bool is_open() const noexcept { return fd_ >= 0 && streaming_; }

  /// Resolves "auto" by scanning /sys/class/video4linux/video*/name for "rkisp_mainpath".
  static std::string resolve_device(const std::string& requested);

  /// Grabs the latest frame into BGR cv::Mat, draining any stale buffered frames first,
  /// and populates kernel-aligned hardware capture timestamp in meta.
  bool grab_bgr(cv::Mat& bgr_out, CapturedFrameMeta& meta, int timeout_ms = 200);

  int width() const noexcept { return width_; }
  int height() const noexcept { return height_; }
  uint32_t pixel_format() const noexcept { return pixfmt_; }
  bool is_mplane() const noexcept { return is_mplane_; }

private:
  struct Buffer {
    void* start{nullptr};
    std::size_t length{0};
  };

  int fd_{-1};
  bool is_mplane_{false};
  bool streaming_{false};
  int width_{0};
  int height_{0};
  uint32_t pixfmt_{0};
  std::vector<Buffer> buffers_;
};

}  // namespace fusion
