#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace perception {

struct Point2D {
  float x{0.0f};
  float y{0.0f};
  float r{0.0f};
  float theta{0.0f};
  float intensity{0.0f};
};

struct Cluster {
  float cx{0.0f};
  float cy{0.0f};
  float min_x{0.0f};
  float max_x{0.0f};
  float min_y{0.0f};
  float max_y{0.0f};
  float radius{0.0f};
  float mean_intensity{0.0f};
  std::size_t num_points{0};
  bool is_reflective{false};
};

struct AbdConfig {
  float lambda_deg{12.0f};          // Max incidence angle parameter (Borges & Aldon)
  float sigma_r_m{0.025f};          // DToF range noise std dev (m)
  float min_cluster_range_m{0.10f};
  float max_cluster_range_m{6.0f};
  std::size_t min_points{4};
  std::size_t max_points{180};
  float max_cluster_diameter_m{1.8f};
  float reflective_intensity_thresh{210.0f};
};

/// Adaptive Breakpoint Detection (ABD) clustering with 360-deg wrap-around merge.
/// Breakpoint threshold: D_max(r) = r * sin(dtheta) / sin(lambda - dtheta) + 3 * sigma_r
inline std::vector<Cluster> extract_abd_clusters(
    const std::vector<float>& ranges,
    const std::vector<float>& intensities,
    float angle_min,
    float angle_increment,
    const AbdConfig& cfg) {
  const std::size_t n = ranges.size();
  if (n < 3) {
    return {};
  }

  constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
  const float lambda_rad = std::max(cfg.lambda_deg * kDegToRad, std::fabs(angle_increment) + 0.05f);
  const float abd_ratio = std::sin(std::fabs(angle_increment)) /
                          std::sin(lambda_rad - std::fabs(angle_increment));

  std::vector<std::vector<Point2D>> raw_groups;
  std::vector<Point2D> cur_group;
  bool has_prev = false;
  Point2D prev_pt{};

  for (std::size_t i = 0; i < n; ++i) {
    const float r = ranges[i];
    if (!std::isfinite(r) || r < cfg.min_cluster_range_m || r > cfg.max_cluster_range_m) {
      if (!cur_group.empty()) {
        raw_groups.push_back(std::move(cur_group));
        cur_group.clear();
      }
      has_prev = false;
      continue;
    }

    const float theta = angle_min + static_cast<float>(i) * angle_increment;
    const float inten = (i < intensities.size()) ? intensities[i] : 0.0f;
    const Point2D pt{r * std::cos(theta), r * std::sin(theta), r, theta, inten};

    if (has_prev) {
      const float dx = pt.x - prev_pt.x;
      const float dy = pt.y - prev_pt.y;
      const float dist = std::hypot(dx, dy);
      const float d_max = prev_pt.r * abd_ratio + 3.0f * cfg.sigma_r_m;
      if (dist > d_max) {
        if (!cur_group.empty()) {
          raw_groups.push_back(std::move(cur_group));
          cur_group.clear();
        }
      }
    }
    cur_group.push_back(pt);
    prev_pt = pt;
    has_prev = true;
  }
  if (!cur_group.empty()) {
    raw_groups.push_back(std::move(cur_group));
  }

  // Merge first and last group across the 0/360 degree boundary if contiguous
  if (raw_groups.size() >= 2) {
    const Point2D& first_pt = raw_groups.front().front();
    const Point2D& last_pt = raw_groups.back().back();
    const float dist = std::hypot(first_pt.x - last_pt.x, first_pt.y - last_pt.y);
    const float d_max = std::min(first_pt.r, last_pt.r) * abd_ratio + 3.0f * cfg.sigma_r_m;
    if (dist <= d_max) {
      auto& front = raw_groups.front();
      auto& back = raw_groups.back();
      back.insert(back.end(), front.begin(), front.end());
      raw_groups.erase(raw_groups.begin());
    }
  }

  std::vector<Cluster> clusters;
  clusters.reserve(raw_groups.size());

  for (const auto& grp : raw_groups) {
    if (grp.size() < cfg.min_points || grp.size() > cfg.max_points) {
      continue;
    }

    Cluster c{};
    c.min_x = std::numeric_limits<float>::max();
    c.max_x = std::numeric_limits<float>::lowest();
    c.min_y = std::numeric_limits<float>::max();
    c.max_y = std::numeric_limits<float>::lowest();

    double sx = 0.0, sy = 0.0, si = 0.0;
    for (const auto& p : grp) {
      sx += p.x;
      sy += p.y;
      si += p.intensity;
      c.min_x = std::min(c.min_x, p.x);
      c.max_x = std::max(c.max_x, p.x);
      c.min_y = std::min(c.min_y, p.y);
      c.max_y = std::max(c.max_y, p.y);
    }

    const float diameter = std::hypot(c.max_x - c.min_x, c.max_y - c.min_y);
    if (diameter > cfg.max_cluster_diameter_m) {
      // Skip large static walls
      continue;
    }

    c.num_points = grp.size();
    c.cx = static_cast<float>(sx / static_cast<double>(grp.size()));
    c.cy = static_cast<float>(sy / static_cast<double>(grp.size()));
    c.radius = std::max(0.04f, 0.5f * diameter);
    c.mean_intensity = static_cast<float>(si / static_cast<double>(grp.size()));
    c.is_reflective = (c.mean_intensity >= cfg.reflective_intensity_thresh);
    clusters.push_back(c);
  }

  return clusters;
}

}  // namespace perception
