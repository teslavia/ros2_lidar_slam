#pragma once

#include <array>
#include <opencv2/core.hpp>

namespace fusion {

constexpr std::array<const char*, 80> kCocoLabels = {
    "person",        "bicycle",      "car",           "motorcycle",    "airplane",
    "bus",           "train",        "truck",         "boat",          "traffic light",
    "fire hydrant",  "stop sign",    "parking meter", "bench",         "bird",
    "cat",           "dog",          "horse",         "sheep",         "cow",
    "elephant",      "bear",         "zebra",         "giraffe",       "backpack",
    "umbrella",      "handbag",      "tie",           "suitcase",      "frisbee",
    "skis",          "snowboard",    "sports ball",   "kite",          "baseball bat",
    "baseball glove","skateboard",   "surfboard",     "tennis racket", "bottle",
    "wine glass",    "cup",          "fork",          "knife",         "spoon",
    "bowl",          "banana",       "apple",         "sandwich",      "orange",
    "broccoli",      "carrot",       "hot dog",       "pizza",         "donut",
    "cake",          "chair",        "couch",         "potted plant",  "bed",
    "dining table",  "toilet",       "tv",            "laptop",        "mouse",
    "remote",        "keyboard",     "cell phone",    "microwave",     "oven",
    "toaster",       "sink",         "refrigerator",  "book",          "clock",
    "vase",          "scissors",     "teddy bear",    "hair drier",    "toothbrush",
};

inline const char* coco_label(int class_id) noexcept {
  if (class_id >= 0 && class_id < static_cast<int>(kCocoLabels.size())) {
    return kCocoLabels[static_cast<std::size_t>(class_id)];
  }
  return "object";
}

inline cv::Scalar coco_color(int class_id) noexcept {
  // Deterministic high-contrast BGR palette
  const int b = (class_id * 67 + 90) % 200 + 55;
  const int g = (class_id * 131 + 140) % 200 + 55;
  const int r = (class_id * 197 + 40) % 200 + 55;
  return cv::Scalar(b, g, r);
}

}  // namespace fusion
