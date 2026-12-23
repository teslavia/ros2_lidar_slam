#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "lidar_perception/abd_cluster.hpp"

namespace perception {

/// Minimal self-contained 4D Constant-Velocity Kalman Filter (x, y, vx, vy)
/// with 2D position observation (x, y), zero external linear algebra dependency.
struct CvKalman4D {
  std::array<double, 4> x{0.0, 0.0, 0.0, 0.0};
  // 4x4 row-major covariance matrix P
  std::array<double, 16> P{};

  void init(double px, double py) {
    x = {px, py, 0.0, 0.0};
    P.fill(0.0);
    P[0] = 0.04;   // var(x)
    P[5] = 0.04;   // var(y)
    P[10] = 0.50;  // var(vx)
    P[15] = 0.50;  // var(vy)
  }

  void predict(double dt, double process_accel_std = 0.8) {
    // x = F * x
    x[0] += x[2] * dt;
    x[1] += x[3] * dt;

    // F * P * F^T + Q
    std::array<double, 16> F{};
    F[0] = 1.0; F[2] = dt;
    F[5] = 1.0; F[7] = dt;
    F[10] = 1.0;
    F[15] = 1.0;

    std::array<double, 16> FP{};
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) {
        double s = 0.0;
        for (int k = 0; k < 4; ++k) {
          s += F[r * 4 + k] * P[k * 4 + c];
        }
        FP[r * 4 + c] = s;
      }
    }
    std::array<double, 16> Pn{};
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) {
        double s = 0.0;
        for (int k = 0; k < 4; ++k) {
          s += FP[r * 4 + k] * F[c * 4 + k];
        }
        Pn[r * 4 + c] = s;
      }
    }

    const double q = process_accel_std * process_accel_std;
    const double dt2 = dt * dt;
    const double dt3 = dt2 * dt;
    const double dt4 = dt2 * dt2;
    Pn[0] += 0.25 * dt4 * q;
    Pn[2] += 0.5 * dt3 * q;
    Pn[8] += 0.5 * dt3 * q;
    Pn[10] += dt2 * q;

    Pn[5] += 0.25 * dt4 * q;
    Pn[7] += 0.5 * dt3 * q;
    Pn[13] += 0.5 * dt3 * q;
    Pn[15] += dt2 * q;

    P = Pn;
  }

  void update(double zx, double zy, double meas_std = 0.035) {
    const double r_var = meas_std * meas_std;
    // Innovation y = z - H*x
    const double y0 = zx - x[0];
    const double y1 = zy - x[1];

    // Innovation covariance S = H*P*H^T + R (2x2)
    const double s00 = P[0] + r_var;
    const double s01 = P[1];
    const double s10 = P[4];
    const double s11 = P[5] + r_var;
    const double det = s00 * s11 - s01 * s10;
    if (std::fabs(det) < 1e-12) {
      return;
    }
    const double inv00 = s11 / det;
    const double inv01 = -s01 / det;
    const double inv10 = -s10 / det;
    const double inv11 = s00 / det;

    // Kalman gain K = P * H^T * S^-1 (4x2)
    double K[4][2];
    for (int r = 0; r < 4; ++r) {
      K[r][0] = P[r * 4 + 0] * inv00 + P[r * 4 + 1] * inv10;
      K[r][1] = P[r * 4 + 0] * inv01 + P[r * 4 + 1] * inv11;
    }

    // x = x + K * y
    for (int r = 0; r < 4; ++r) {
      x[r] += K[r][0] * y0 + K[r][1] * y1;
    }

    // P = (I - K*H) * P
    std::array<double, 16> Pn{};
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) {
        Pn[r * 4 + c] = P[r * 4 + c] - K[r][0] * P[0 * 4 + c] - K[r][1] * P[1 * 4 + c];
      }
    }
    P = Pn;
  }
};

/// O(N^3) Hungarian algorithm (Kuhn-Munkres) for rectangular min-cost assignment.
/// Returns assignment vector of size rows: result[r] = assigned col index or -1.
inline std::vector<int> hungarian_assign(const std::vector<std::vector<double>>& cost_matrix) {
  const int rows = static_cast<int>(cost_matrix.size());
  if (rows == 0) {
    return {};
  }
  const int cols = static_cast<int>(cost_matrix[0].size());
  if (cols == 0) {
    return std::vector<int>(rows, -1);
  }

  const int n = std::max(rows, cols);
  constexpr double kPadCost = 1e6;
  std::vector<std::vector<double>> a(n + 1, std::vector<double>(n + 1, kPadCost));
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < cols; ++j) {
      a[i + 1][j + 1] = cost_matrix[i][j];
    }
  }

  std::vector<double> u(n + 1, 0.0), v(n + 1, 0.0);
  std::vector<int> p(n + 1, 0), way(n + 1, 0);

  for (int i = 1; i <= n; ++i) {
    p[0] = i;
    int j0 = 0;
    std::vector<double> minv(n + 1, std::numeric_limits<double>::infinity());
    std::vector<bool> used(n + 1, false);
    do {
      used[j0] = true;
      const int i0 = p[j0];
      double delta = std::numeric_limits<double>::infinity();
      int j1 = 0;
      for (int j = 1; j <= n; ++j) {
        if (!used[j]) {
          const double cur = a[i0][j] - u[i0] - v[j];
          if (cur < minv[j]) {
            minv[j] = cur;
            way[j] = j0;
          }
          if (minv[j] < delta) {
            delta = minv[j];
            j1 = j;
          }
        }
      }
      for (int j = 0; j <= n; ++j) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] != 0);

    do {
      const int j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 != 0);
  }

  std::vector<int> ans(rows, -1);
  for (int j = 1; j <= n; ++j) {
    if (p[j] >= 1 && p[j] <= rows && j <= cols) {
      ans[p[j] - 1] = j - 1;
    }
  }
  return ans;
}

enum class RiskLevel { SAFE = 0, CAUTION = 1, DANGER = 2 };

struct TrackedObject {
  uint32_t id{0};
  CvKalman4D kf{};
  float radius{0.1f};
  float mean_intensity{0.0f};
  bool is_reflective{false};
  int hits{1};
  int missed{0};
  bool confirmed{false};
  bool is_moving{false};
  float speed_mps{0.0f};
  float ttc_sec{std::numeric_limits<float>::infinity()};
  RiskLevel risk{RiskLevel::SAFE};
};

struct TrackerConfig {
  double gate_distance_m{0.45};
  int min_hits_to_confirm{3};
  int max_missed_frames{6};
  double moving_speed_thresh_mps{0.12};
  double robot_radius_m{0.22};
  double caution_radius_m{1.20};
  double danger_radius_m{0.50};
  double ttc_danger_sec{2.0};
  double ttc_caution_sec{4.0};
};

class MultiObjectTracker {
public:
  explicit MultiObjectTracker(const TrackerConfig& cfg = {}) : cfg_(cfg) {}

  void update(const std::vector<Cluster>& detections, double dt) {
    const double safe_dt = std::clamp(dt, 0.02, 0.30);

    // 1. Predict all existing tracks
    for (auto& trk : tracks_) {
      trk.kf.predict(safe_dt);
    }

    // 2. Build gated Euclidean cost matrix & run Hungarian assignment
    const std::size_t num_trks = tracks_.size();
    const std::size_t num_dets = detections.size();
    std::vector<bool> det_matched(num_dets, false);
    std::vector<bool> trk_matched(num_trks, false);

    if (num_trks > 0 && num_dets > 0) {
      constexpr double kBigCost = 1e4;
      std::vector<std::vector<double>> cost(num_trks, std::vector<double>(num_dets, kBigCost));
      for (std::size_t i = 0; i < num_trks; ++i) {
        for (std::size_t j = 0; j < num_dets; ++j) {
          const double d = std::hypot(
              tracks_[i].kf.x[0] - detections[j].cx,
              tracks_[i].kf.x[1] - detections[j].cy);
          if (d <= cfg_.gate_distance_m) {
            cost[i][j] = d;
          }
        }
      }

      const auto assign = hungarian_assign(cost);
      for (std::size_t i = 0; i < num_trks; ++i) {
        const int j = assign[i];
        if (j >= 0 && cost[i][static_cast<std::size_t>(j)] < kBigCost * 0.5) {
          auto& trk = tracks_[i];
          const auto& det = detections[static_cast<std::size_t>(j)];
          trk.kf.update(det.cx, det.cy);
          trk.radius = 0.7f * trk.radius + 0.3f * det.radius;
          trk.mean_intensity = 0.7f * trk.mean_intensity + 0.3f * det.mean_intensity;
          trk.is_reflective = det.is_reflective;
          trk.hits++;
          trk.missed = 0;
          if (trk.hits >= cfg_.min_hits_to_confirm) {
            trk.confirmed = true;
          }
          trk_matched[i] = true;
          det_matched[static_cast<std::size_t>(j)] = true;
        }
      }
    }

    // 3. Age unmatched tracks & prune expired
    for (std::size_t i = 0; i < num_trks; ++i) {
      if (!trk_matched[i]) {
        tracks_[i].missed++;
      }
    }
    tracks_.erase(
        std::remove_if(
            tracks_.begin(), tracks_.end(),
            [this](const TrackedObject& t) { return t.missed > cfg_.max_missed_frames; }),
        tracks_.end());

    // 4. Spawn new tentative tracks for unmatched detections
    for (std::size_t j = 0; j < num_dets; ++j) {
      if (!det_matched[j]) {
        TrackedObject t{};
        t.id = next_id_++;
        t.kf.init(detections[j].cx, detections[j].cy);
        t.radius = detections[j].radius;
        t.mean_intensity = detections[j].mean_intensity;
        t.is_reflective = detections[j].is_reflective;
        tracks_.push_back(t);
      }
    }

    // 5. Compute velocity, TTC, and safety risk level
    for (auto& t : tracks_) {
      const double px = t.kf.x[0];
      const double py = t.kf.x[1];
      const double vx = t.kf.x[2];
      const double vy = t.kf.x[3];
      const double dist = std::hypot(px, py);
      const double speed = std::hypot(vx, vy);
      t.speed_mps = static_cast<float>(speed);
      t.is_moving = (speed >= cfg_.moving_speed_thresh_mps);

      t.ttc_sec = std::numeric_limits<float>::infinity();
      if (dist > 1e-3 && t.is_moving) {
        // Radial closing speed (>0 means moving toward sensor)
        const double v_closing = -(px * vx + py * vy) / dist;
        if (v_closing > 0.08) {
          // Closest Point of Approach (CPA)
          const double t_cpa = -(px * vx + py * vy) / (speed * speed);
          const double cpa_x = px + vx * t_cpa;
          const double cpa_y = py + vy * t_cpa;
          const double d_cpa = std::hypot(cpa_x, cpa_y);
          if (d_cpa < cfg_.robot_radius_m + t.radius + 0.15) {
            const double clearance = std::max(0.0, dist - cfg_.robot_radius_m - t.radius);
            t.ttc_sec = static_cast<float>(clearance / v_closing);
          }
        }
      }

      if (dist <= cfg_.danger_radius_m || t.ttc_sec <= cfg_.ttc_danger_sec) {
        t.risk = RiskLevel::DANGER;
      } else if (dist <= cfg_.caution_radius_m || t.ttc_sec <= cfg_.ttc_caution_sec) {
        t.risk = RiskLevel::CAUTION;
      } else {
        t.risk = RiskLevel::SAFE;
      }
    }
  }

  const std::vector<TrackedObject>& tracks() const noexcept { return tracks_; }
  const TrackerConfig& config() const noexcept { return cfg_; }

private:
  TrackerConfig cfg_;
  uint32_t next_id_{1};
  std::vector<TrackedObject> tracks_;
};

}  // namespace perception
