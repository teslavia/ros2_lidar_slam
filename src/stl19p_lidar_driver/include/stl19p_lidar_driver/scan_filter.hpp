#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace stl19p {

struct FilterConfig {
  float min_range_m{0.05f};
  float max_range_m{12.0f};
  int min_intensity{15};
  bool enable_flying_pixel_filter{true};
  float flying_pixel_jump_m{0.25f};
};

struct FilterStats {
  std::size_t valid_points{0};
  std::size_t flying_pixels_removed{0};
};

/// Removes isolated flying/veil pixels at foreground-background edges.
/// A point r[i] is dropped if BOTH adjacent valid neighbors jump by more than
/// flying_pixel_jump_m (e.g., stray mixed-return point hanging in mid-air).
inline FilterStats apply_flying_pixel_filter(
    std::vector<float>& ranges,
    std::vector<float>& intensities,
    const FilterConfig& cfg) {
  FilterStats stats{};
  const std::size_t n = ranges.size();
  if (n < 3) {
    return stats;
  }

  std::vector<bool> to_remove(n, false);
  if (cfg.enable_flying_pixel_filter) {
    for (std::size_t i = 0; i < n; ++i) {
      const float r = ranges[i];
      if (!std::isfinite(r)) {
        continue;
      }
      const float r_prev = ranges[(i + n - 1) % n];
      const float r_next = ranges[(i + 1) % n];
      const bool prev_far = !std::isfinite(r_prev) || std::fabs(r - r_prev) > cfg.flying_pixel_jump_m;
      const bool next_far = !std::isfinite(r_next) || std::fabs(r - r_next) > cfg.flying_pixel_jump_m;
      if (prev_far && next_far) {
        to_remove[i] = true;
      }
    }
  }

  for (std::size_t i = 0; i < n; ++i) {
    if (to_remove[i]) {
      ranges[i] = std::numeric_limits<float>::infinity();
      intensities[i] = 0.0f;
      ++stats.flying_pixels_removed;
    } else if (std::isfinite(ranges[i])) {
      ++stats.valid_points;
    }
  }
  return stats;
}

}  // namespace stl19p
