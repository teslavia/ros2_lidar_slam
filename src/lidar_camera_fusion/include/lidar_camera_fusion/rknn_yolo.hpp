#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace fusion {

struct YoloDetection {
  int class_id{0};
  float confidence{0.0f};
  float x1{0.0f};
  float y1{0.0f};
  float x2{0.0f};
  float y2{0.0f};
};

struct YoloTiming {
  double pre_ms{0.0};   // Letterbox + BGR->RGB preprocessing
  double npu_ms{0.0};   // RK3588 NPU inputs_set + rknn_run + outputs_get
  double post_ms{0.0};  // INT8 score_sum pruned DFL decode + NMS
};

/// Real RK3588 NPU YOLOv8 detector using Rockchip librknnrt C API.
/// Features direct INT8 output decoding with 9-output score_sum O(1) grid pruning
/// (zero full-tensor CPU float conversion), plus fallback for FP16/FP32 and
/// Ultralytics single-head (1x84x8400 / 1x8400x84) .rknn layouts.
class RknnYoloDetector {
public:
  RknnYoloDetector() = default;
  ~RknnYoloDetector();

  RknnYoloDetector(const RknnYoloDetector&) = delete;
  RknnYoloDetector& operator=(const RknnYoloDetector&) = delete;

  bool init(const std::string& model_path, std::string& info_msg);
  void release() noexcept;
  bool is_ready() const noexcept { return ready_; }

  /// Runs NPU inference on BGR frame and writes detections in original pixel coordinates.
  bool detect(
      const cv::Mat& bgr,
      std::vector<YoloDetection>& out_dets,
      YoloTiming& timing,
      float conf_thresh = 0.35f,
      float nms_thresh = 0.45f);

private:
  struct Impl;
  Impl* impl_{nullptr};
  bool ready_{false};
};

}  // namespace fusion
