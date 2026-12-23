#include "lidar_camera_fusion/rknn_yolo.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>

#include <opencv2/imgproc.hpp>

#ifdef HAVE_RKNN
#include "/usr/include/rknn_api.h"
#endif

namespace fusion {

namespace {

inline int8_t qnt_f32_to_i8(float f32, int32_t zp, float scale) noexcept {
  const float dst = (f32 / scale) + static_cast<float>(zp);
  const float clamped = std::clamp(dst, -128.0f, 127.0f);
  return static_cast<int8_t>(std::lround(clamped));
}

inline float deqnt_i8_to_f32(int8_t qnt, int32_t zp, float scale) noexcept {
  return (static_cast<float>(qnt) - static_cast<float>(zp)) * scale;
}

float iou_box(const YoloDetection& a, const YoloDetection& b) noexcept {
  const float xx1 = std::max(a.x1, b.x1);
  const float yy1 = std::max(a.y1, b.y1);
  const float xx2 = std::min(a.x2, b.x2);
  const float yy2 = std::min(a.y2, b.y2);
  const float w = std::max(0.0f, xx2 - xx1);
  const float h = std::max(0.0f, yy2 - yy1);
  const float inter = w * h;
  const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
  const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
  const float denom = area_a + area_b - inter;
  return (denom > 1e-6f) ? (inter / denom) : 0.0f;
}

void class_aware_nms(
    std::vector<YoloDetection>& dets,
    float nms_thresh,
    std::vector<YoloDetection>& out) {
  out.clear();
  std::sort(
      dets.begin(), dets.end(),
      [](const YoloDetection& a, const YoloDetection& b) {
        return a.confidence > b.confidence;
      });
  std::vector<bool> suppressed(dets.size(), false);
  for (std::size_t i = 0; i < dets.size(); ++i) {
    if (suppressed[i]) {
      continue;
    }
    out.push_back(dets[i]);
    for (std::size_t j = i + 1; j < dets.size(); ++j) {
      if (suppressed[j] || dets[i].class_id != dets[j].class_id) {
        continue;
      }
      if (iou_box(dets[i], dets[j]) > nms_thresh) {
        suppressed[j] = true;
      }
    }
  }
}

inline float dfl_decode_16(const float* logits) noexcept {
  float max_v = logits[0];
  for (int i = 1; i < 16; ++i) {
    if (logits[i] > max_v) max_v = logits[i];
  }
  float exp_sum = 0.0f;
  float weighted = 0.0f;
  for (int i = 0; i < 16; ++i) {
    const float e = std::exp(logits[i] - max_v);
    exp_sum += e;
    weighted += e * static_cast<float>(i);
  }
  return (exp_sum > 1e-9f) ? (weighted / exp_sum) : 0.0f;
}

}  // namespace

#ifdef HAVE_RKNN

struct RknnYoloDetector::Impl {
  rknn_context ctx{0};
  rknn_input_output_num io_num{};
  std::vector<rknn_tensor_attr> in_attrs;
  std::vector<rknn_tensor_attr> out_attrs;
  int model_w{640};
  int model_h{640};
  int model_c{3};
  // 0 = multi-head DFL (6 or 9 outputs), 1 = single-head (1,84,8400), 2 = single-head (1,8400,84)
  int layout_mode{0};
  bool all_out_int8{false};
  cv::Mat letterbox_rgb;
};

RknnYoloDetector::~RknnYoloDetector() {
  release();
}

void RknnYoloDetector::release() noexcept {
  if (impl_) {
    if (impl_->ctx != 0) {
      rknn_destroy(impl_->ctx);
      impl_->ctx = 0;
    }
    delete impl_;
    impl_ = nullptr;
  }
  ready_ = false;
}

bool RknnYoloDetector::init(const std::string& model_path, std::string& info_msg) {
  release();

  std::ifstream ifs(model_path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    info_msg = "Cannot open RKNN model: " + model_path;
    return false;
  }
  const std::streamsize model_size = ifs.tellg();
  if (model_size <= 0) {
    info_msg = "Empty RKNN model file: " + model_path;
    return false;
  }
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> model_data(static_cast<std::size_t>(model_size));
  if (!ifs.read(reinterpret_cast<char*>(model_data.data()), model_size)) {
    info_msg = "Failed to read RKNN model bytes";
    return false;
  }

  auto* imp = new Impl();
  int ret = rknn_init(&imp->ctx, model_data.data(), static_cast<uint32_t>(model_size), 0, nullptr);
  if (ret < 0) {
    delete imp;
    info_msg = "rknn_init failed, ret=" + std::to_string(ret);
    return false;
  }

  // Enable multi-core RK3588 NPU auto scheduling
  rknn_set_core_mask(imp->ctx, RKNN_NPU_CORE_AUTO);

  ret = rknn_query(imp->ctx, RKNN_QUERY_IN_OUT_NUM, &imp->io_num, sizeof(imp->io_num));
  if (ret < 0) {
    rknn_destroy(imp->ctx);
    delete imp;
    info_msg = "rknn_query(IN_OUT_NUM) failed, ret=" + std::to_string(ret);
    return false;
  }

  imp->in_attrs.resize(imp->io_num.n_input);
  for (uint32_t i = 0; i < imp->io_num.n_input; ++i) {
    std::memset(&imp->in_attrs[i], 0, sizeof(rknn_tensor_attr));
    imp->in_attrs[i].index = i;
    rknn_query(imp->ctx, RKNN_QUERY_INPUT_ATTR, &imp->in_attrs[i], sizeof(rknn_tensor_attr));
  }

  imp->out_attrs.resize(imp->io_num.n_output);
  imp->all_out_int8 = (imp->io_num.n_output > 0);
  for (uint32_t i = 0; i < imp->io_num.n_output; ++i) {
    std::memset(&imp->out_attrs[i], 0, sizeof(rknn_tensor_attr));
    imp->out_attrs[i].index = i;
    rknn_query(imp->ctx, RKNN_QUERY_OUTPUT_ATTR, &imp->out_attrs[i], sizeof(rknn_tensor_attr));
    if (imp->out_attrs[i].type != RKNN_TENSOR_INT8) {
      imp->all_out_int8 = false;
    }
  }

  if (!imp->in_attrs.empty()) {
    const auto& in0 = imp->in_attrs[0];
    if (in0.fmt == RKNN_TENSOR_NCHW) {
      imp->model_c = static_cast<int>(in0.dims[1]);
      imp->model_h = static_cast<int>(in0.dims[2]);
      imp->model_w = static_cast<int>(in0.dims[3]);
    } else {
      imp->model_h = static_cast<int>(in0.dims[1]);
      imp->model_w = static_cast<int>(in0.dims[2]);
      imp->model_c = static_cast<int>(in0.dims[3]);
    }
  }

  if (imp->io_num.n_output == 1) {
    const auto& o0 = imp->out_attrs[0];
    imp->layout_mode = (o0.n_dims == 3 && o0.dims[1] == 84) ? 1 : 2;
  } else {
    imp->layout_mode = 0;
  }

  std::ostringstream oss;
  oss << "RKNN loaded " << model_path << " | in=" << imp->model_w << "x" << imp->model_h
      << " | outputs=" << imp->io_num.n_output << " (layout=" << imp->layout_mode
      << ", fast_int8_prune=" << ((imp->layout_mode == 0 && imp->all_out_int8) ? "ON" : "OFF") << ") [";
  for (uint32_t i = 0; i < imp->io_num.n_output; ++i) {
    if (i > 0) oss << ", ";
    oss << "(";
    for (uint32_t d = 0; d < imp->out_attrs[i].n_dims; ++d) {
      if (d > 0) oss << "x";
      oss << imp->out_attrs[i].dims[d];
    }
    oss << ")";
  }
  oss << "]";
  info_msg = oss.str();

  impl_ = imp;
  ready_ = true;
  return true;
}

bool RknnYoloDetector::detect(
    const cv::Mat& bgr,
    std::vector<YoloDetection>& out_dets,
    YoloTiming& timing,
    float conf_thresh,
    float nms_thresh) {
  out_dets.clear();
  timing = YoloTiming{};
  if (!ready_ || !impl_ || bgr.empty()) {
    return false;
  }

  const auto t_pre0 = std::chrono::steady_clock::now();
  const int mw = impl_->model_w;
  const int mh = impl_->model_h;

  // 1. Aspect-preserving letterbox BGR -> RGB
  const float scale = std::min(
      static_cast<float>(mw) / static_cast<float>(bgr.cols),
      static_cast<float>(mh) / static_cast<float>(bgr.rows));
  const int new_w = static_cast<int>(std::lround(bgr.cols * scale));
  const int new_h = static_cast<int>(std::lround(bgr.rows * scale));
  const int pad_x = (mw - new_w) / 2;
  const int pad_y = (mh - new_h) / 2;

  cv::Mat resized;
  cv::resize(bgr, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
  if (impl_->letterbox_rgb.rows != mh || impl_->letterbox_rgb.cols != mw) {
    impl_->letterbox_rgb.create(mh, mw, CV_8UC3);
  }
  impl_->letterbox_rgb.setTo(cv::Scalar(114, 114, 114));
  cv::Mat roi = impl_->letterbox_rgb(cv::Rect(pad_x, pad_y, new_w, new_h));
  cv::cvtColor(resized, roi, cv::COLOR_BGR2RGB);

  const auto t_npu0 = std::chrono::steady_clock::now();
  timing.pre_ms = std::chrono::duration<double, std::milli>(t_npu0 - t_pre0).count();

  // 2. Run NPU inference (use direct INT8 outputs without CPU float conversion when supported)
  rknn_input inputs[1];
  std::memset(inputs, 0, sizeof(inputs));
  inputs[0].index = 0;
  inputs[0].type = RKNN_TENSOR_UINT8;
  inputs[0].fmt = RKNN_TENSOR_NHWC;
  inputs[0].size = static_cast<uint32_t>(mw * mh * 3);
  inputs[0].buf = impl_->letterbox_rgb.data;

  if (rknn_inputs_set(impl_->ctx, 1, inputs) < 0) {
    return false;
  }
  if (rknn_run(impl_->ctx, nullptr) < 0) {
    return false;
  }

  const uint32_t n_out = impl_->io_num.n_output;
  const bool use_fast_int8 = (impl_->layout_mode == 0 && (n_out == 6 || n_out == 9) && impl_->all_out_int8);
  std::vector<rknn_output> outputs(n_out);
  for (uint32_t i = 0; i < n_out; ++i) {
    std::memset(&outputs[i], 0, sizeof(rknn_output));
    outputs[i].index = i;
    outputs[i].want_float = use_fast_int8 ? 0 : 1;
  }
  if (rknn_outputs_get(impl_->ctx, n_out, outputs.data(), nullptr) < 0) {
    return false;
  }

  const auto t_post0 = std::chrono::steady_clock::now();
  timing.npu_ms = std::chrono::duration<double, std::milli>(t_post0 - t_npu0).count();

  // 3. Decode YOLOv8 outputs
  std::vector<YoloDetection> raw_dets;
  raw_dets.reserve(64);

  if (use_fast_int8) {
    // Fast INT8 path: O(1) score_sum grid pruning + integer argmax + sparse DFL dequantization
    const int step = static_cast<int>(n_out / 3);
    const bool has_score_sum = (n_out == 9);

    for (int branch = 0; branch < 3; ++branch) {
      const std::size_t box_idx = static_cast<std::size_t>(branch * step);
      const std::size_t cls_idx = static_cast<std::size_t>(branch * step + 1);
      const auto& box_attr = impl_->out_attrs[box_idx];
      const auto& cls_attr = impl_->out_attrs[cls_idx];
      const int gh = static_cast<int>(box_attr.dims[2]);
      const int gw = static_cast<int>(box_attr.dims[3]);
      const int num_cls = static_cast<int>(cls_attr.dims[1]);
      const int stride = mh / gh;
      const int grid_len = gh * gw;

      const auto* box_ptr = static_cast<const int8_t*>(outputs[box_idx].buf);
      const auto* cls_ptr = static_cast<const int8_t*>(outputs[cls_idx].buf);
      const int8_t cls_qnt_thresh = qnt_f32_to_i8(conf_thresh, cls_attr.zp, cls_attr.scale);

      const int8_t* sum_ptr = nullptr;
      int8_t sum_qnt_thresh = -128;
      if (has_score_sum) {
        const std::size_t sum_idx = static_cast<std::size_t>(branch * step + 2);
        const auto& sum_attr = impl_->out_attrs[sum_idx];
        sum_ptr = static_cast<const int8_t*>(outputs[sum_idx].buf);
        sum_qnt_thresh = qnt_f32_to_i8(conf_thresh, sum_attr.zp, sum_attr.scale);
      }

      for (int y = 0; y < gh; ++y) {
        const int row_base = y * gw;
        for (int x = 0; x < gw; ++x) {
          const int loc = row_base + x;
          // O(1) grid pruning using Rockchip score_sum head
          if (sum_ptr != nullptr && sum_ptr[loc] < sum_qnt_thresh) {
            continue;
          }

          int best_cls = -1;
          int8_t best_q = cls_qnt_thresh;
          for (int c = 0; c < num_cls; ++c) {
            const int8_t q = cls_ptr[c * grid_len + loc];
            if (q >= best_q) {
              best_q = q;
              best_cls = c;
            }
          }
          if (best_cls < 0) {
            continue;
          }
          const float best_score = deqnt_i8_to_f32(best_q, cls_attr.zp, cls_attr.scale);
          if (best_score < conf_thresh) {
            continue;
          }

          float dists[4];
          for (int side = 0; side < 4; ++side) {
            float logits[16];
            for (int k = 0; k < 16; ++k) {
              const int8_t q = box_ptr[(side * 16 + k) * grid_len + loc];
              logits[k] = deqnt_i8_to_f32(q, box_attr.zp, box_attr.scale);
            }
            dists[side] = dfl_decode_16(logits);
          }

          const float bx1 = (static_cast<float>(x) + 0.5f - dists[0]) * static_cast<float>(stride);
          const float by1 = (static_cast<float>(y) + 0.5f - dists[1]) * static_cast<float>(stride);
          const float bx2 = (static_cast<float>(x) + 0.5f + dists[2]) * static_cast<float>(stride);
          const float by2 = (static_cast<float>(y) + 0.5f + dists[3]) * static_cast<float>(stride);

          YoloDetection d;
          d.class_id = best_cls;
          d.confidence = best_score;
          d.x1 = std::clamp((bx1 - static_cast<float>(pad_x)) / scale, 0.0f, static_cast<float>(bgr.cols - 1));
          d.y1 = std::clamp((by1 - static_cast<float>(pad_y)) / scale, 0.0f, static_cast<float>(bgr.rows - 1));
          d.x2 = std::clamp((bx2 - static_cast<float>(pad_x)) / scale, 0.0f, static_cast<float>(bgr.cols - 1));
          d.y2 = std::clamp((by2 - static_cast<float>(pad_y)) / scale, 0.0f, static_cast<float>(bgr.rows - 1));
          if (d.x2 > d.x1 + 4.0f && d.y2 > d.y1 + 4.0f) {
            raw_dets.push_back(d);
          }
        }
      }
    }
  } else if (impl_->layout_mode == 0 && (n_out == 6 || n_out == 9)) {
    // Float fallback for FP16/FP32 multi-head DFL models
    const int step = static_cast<int>(n_out / 3);
    const bool has_score_sum = (n_out == 9);
    for (int branch = 0; branch < 3; ++branch) {
      const std::size_t box_idx = static_cast<std::size_t>(branch * step);
      const std::size_t cls_idx = static_cast<std::size_t>(branch * step + 1);
      const auto& box_attr = impl_->out_attrs[box_idx];
      const auto& cls_attr = impl_->out_attrs[cls_idx];
      const int gh = static_cast<int>(box_attr.dims[2]);
      const int gw = static_cast<int>(box_attr.dims[3]);
      const int num_cls = static_cast<int>(cls_attr.dims[1]);
      const int stride = mh / gh;
      const int grid_len = gh * gw;

      const auto* box_ptr = static_cast<const float*>(outputs[box_idx].buf);
      const auto* cls_ptr = static_cast<const float*>(outputs[cls_idx].buf);
      const float* sum_ptr = has_score_sum
          ? static_cast<const float*>(outputs[static_cast<std::size_t>(branch * step + 2)].buf)
          : nullptr;

      for (int y = 0; y < gh; ++y) {
        for (int x = 0; x < gw; ++x) {
          const int loc = y * gw + x;
          if (sum_ptr != nullptr && sum_ptr[loc] < conf_thresh) {
            continue;
          }
          int best_cls = -1;
          float best_score = conf_thresh;
          for (int c = 0; c < num_cls; ++c) {
            const float sc = cls_ptr[c * grid_len + loc];
            if (sc > best_score) {
              best_score = sc;
              best_cls = c;
            }
          }
          if (best_cls < 0) continue;

          float dists[4];
          for (int side = 0; side < 4; ++side) {
            float logits[16];
            for (int k = 0; k < 16; ++k) {
              logits[k] = box_ptr[(side * 16 + k) * grid_len + loc];
            }
            dists[side] = dfl_decode_16(logits);
          }

          const float bx1 = (static_cast<float>(x) + 0.5f - dists[0]) * static_cast<float>(stride);
          const float by1 = (static_cast<float>(y) + 0.5f - dists[1]) * static_cast<float>(stride);
          const float bx2 = (static_cast<float>(x) + 0.5f + dists[2]) * static_cast<float>(stride);
          const float by2 = (static_cast<float>(y) + 0.5f + dists[3]) * static_cast<float>(stride);

          YoloDetection d;
          d.class_id = best_cls;
          d.confidence = best_score;
          d.x1 = std::clamp((bx1 - static_cast<float>(pad_x)) / scale, 0.0f, static_cast<float>(bgr.cols - 1));
          d.y1 = std::clamp((by1 - static_cast<float>(pad_y)) / scale, 0.0f, static_cast<float>(bgr.rows - 1));
          d.x2 = std::clamp((bx2 - static_cast<float>(pad_x)) / scale, 0.0f, static_cast<float>(bgr.cols - 1));
          d.y2 = std::clamp((by2 - static_cast<float>(pad_y)) / scale, 0.0f, static_cast<float>(bgr.rows - 1));
          if (d.x2 > d.x1 + 4.0f && d.y2 > d.y1 + 4.0f) {
            raw_dets.push_back(d);
          }
        }
      }
    }
  } else if (n_out == 1) {
    // Ultralytics single-head [1, 84, N] or [1, N, 84]
    const auto& o0 = impl_->out_attrs[0];
    const auto* ptr = static_cast<const float*>(outputs[0].buf);
    const bool ch_first = (impl_->layout_mode == 1);
    const int num_attrs = ch_first ? static_cast<int>(o0.dims[1]) : static_cast<int>(o0.dims[2]);
    const int num_boxes = ch_first ? static_cast<int>(o0.dims[2]) : static_cast<int>(o0.dims[1]);
    const int num_cls = num_attrs - 4;

    auto at = [&](int attr, int idx) -> float {
      return ch_first ? ptr[attr * num_boxes + idx] : ptr[idx * num_attrs + attr];
    };

    for (int i = 0; i < num_boxes; ++i) {
      int best_cls = -1;
      float best_score = conf_thresh;
      for (int c = 0; c < num_cls; ++c) {
        const float sc = at(4 + c, i);
        if (sc > best_score) {
          best_score = sc;
          best_cls = c;
        }
      }
      if (best_cls < 0) continue;
      const float cx = at(0, i);
      const float cy = at(1, i);
      const float w = at(2, i);
      const float h = at(3, i);

      YoloDetection d;
      d.class_id = best_cls;
      d.confidence = best_score;
      d.x1 = std::clamp((cx - 0.5f * w - static_cast<float>(pad_x)) / scale, 0.0f, static_cast<float>(bgr.cols - 1));
      d.y1 = std::clamp((cy - 0.5f * h - static_cast<float>(pad_y)) / scale, 0.0f, static_cast<float>(bgr.rows - 1));
      d.x2 = std::clamp((cx + 0.5f * w - static_cast<float>(pad_x)) / scale, 0.0f, static_cast<float>(bgr.cols - 1));
      d.y2 = std::clamp((cy + 0.5f * h - static_cast<float>(pad_y)) / scale, 0.0f, static_cast<float>(bgr.rows - 1));
      if (d.x2 > d.x1 + 4.0f && d.y2 > d.y1 + 4.0f) {
        raw_dets.push_back(d);
      }
    }
  }

  rknn_outputs_release(impl_->ctx, n_out, outputs.data());
  class_aware_nms(raw_dets, nms_thresh, out_dets);

  const auto t_post1 = std::chrono::steady_clock::now();
  timing.post_ms = std::chrono::duration<double, std::milli>(t_post1 - t_post0).count();
  return true;
}

#else

struct RknnYoloDetector::Impl {};
RknnYoloDetector::~RknnYoloDetector() { release(); }
void RknnYoloDetector::release() noexcept { ready_ = false; }
bool RknnYoloDetector::init(const std::string&, std::string& info_msg) {
  info_msg = "Built without librknnrt.so (non-RK3588 host)";
  return false;
}
bool RknnYoloDetector::detect(const cv::Mat&, std::vector<YoloDetection>& out_dets, YoloTiming& timing, float, float) {
  out_dets.clear();
  timing = YoloTiming{};
  return false;
}

#endif

}  // namespace fusion
