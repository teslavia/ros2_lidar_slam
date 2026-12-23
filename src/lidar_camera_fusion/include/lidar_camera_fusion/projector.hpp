#pragma once

#include <algorithm>
#include <cmath>
#include <opencv2/core.hpp>

namespace fusion {

struct CameraIntrinsics {
  double fx{520.0};
  double fy{520.0};
  double cx{320.0};
  double cy{240.0};
  double k1{0.0};
  double k2{0.0};
  double p1{0.0};
  double p2{0.0};
};

/// Rigid extrinsic transform from LiDAR frame (X-fwd, Y-left, Z-up)
/// to Camera mounting frame before ROS->Optical axis swap.
struct LidarToCameraExtrinsics {
  double tx_m{0.0};       // LiDAR origin to camera in X (forward, m)
  double ty_m{0.0};       // Y (left, m)
  double tz_m{0.05};      // Z (up, m)
  double roll_deg{0.0};
  double pitch_deg{0.0};
  double yaw_deg{0.0};    // Horizontal alignment angle between LiDAR 0-deg and camera optical axis
};

struct ProjectedPixel {
  int u{0};
  int v{0};
  double depth_m{0.0};
};

/// Projects a 3D point in LiDAR frame (lx, ly, lz) into image pixel (u, v)
/// using full 3D Euler rotation + translation + Brown-Conrady distortion + pinhole K.
inline bool project_lidar_to_pixel(
    double lx, double ly, double lz,
    const LidarToCameraExtrinsics& ext,
    const CameraIntrinsics& intr,
    int img_w, int img_h,
    ProjectedPixel& out) {
  constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
  const double r = ext.roll_deg * kDegToRad;
  const double p = ext.pitch_deg * kDegToRad;
  const double y = ext.yaw_deg * kDegToRad;

  const double cr = std::cos(r), sr = std::sin(r);
  const double cp = std::cos(p), sp = std::sin(p);
  const double cy = std::cos(y), sy = std::sin(y);

  // R = Rz(yaw) * Ry(pitch) * Rx(roll)
  const double r00 = cy * cp;
  const double r01 = cy * sp * sr - sy * cr;
  const double r02 = cy * sp * cr + sy * sr;
  const double r10 = sy * cp;
  const double r11 = sy * sp * sr + cy * cr;
  const double r12 = sy * sp * cr - cy * sr;
  const double r20 = -sp;
  const double r21 = cp * sr;
  const double r22 = cp * cr;

  // Apply extrinsic transform in ROS FLU frame
  const double px = r00 * lx + r01 * ly + r02 * lz + ext.tx_m;
  const double py = r10 * lx + r11 * ly + r12 * lz + ext.ty_m;
  const double pz = r20 * lx + r21 * ly + r22 * lz + ext.tz_m;

  // Convert ROS FLU (X-fwd, Y-left, Z-up) -> Optical (X-right, Y-down, Z-fwd)
  const double xc = -py;
  const double yc = -pz;
  const double zc = px;
  if (zc <= 0.08) {
    return false;
  }

  const double xn = xc / zc;
  const double yn = yc / zc;
  const double r2 = xn * xn + yn * yn;
  const double r4 = r2 * r2;
  const double radial = 1.0 + intr.k1 * r2 + intr.k2 * r4;
  const double xd = xn * radial + 2.0 * intr.p1 * xn * yn + intr.p2 * (r2 + 2.0 * xn * xn);
  const double yd = yn * radial + intr.p1 * (r2 + 2.0 * yn * yn) + 2.0 * intr.p2 * xn * yn;

  const double u = intr.fx * xd + intr.cx;
  const double v = intr.fy * yd + intr.cy;
  if (u < 0.0 || u >= static_cast<double>(img_w) || v < 0.0 || v >= static_cast<double>(img_h)) {
    return false;
  }

  out.u = static_cast<int>(std::lround(u));
  out.v = static_cast<int>(std::lround(v));
  out.depth_m = zc;
  return true;
}

/// Maps depth in [min_d, max_d] to vivid BGR rainbow (near=Red -> mid=Green -> far=Blue).
inline cv::Scalar depth_to_bgr(double depth_m, double min_d = 0.15, double max_d = 2.2) {
  const double t = std::clamp((depth_m - min_d) / (max_d - min_d), 0.0, 1.0);
  double r = 0.0, g = 0.0, b = 0.0;
  if (t < 0.5) {
    const double k = t * 2.0;
    r = 1.0 - k;
    g = k;
  } else {
    const double k = (t - 0.5) * 2.0;
    g = 1.0 - k;
    b = k;
  }
  return cv::Scalar(b * 255.0, g * 255.0, r * 255.0);
}

}  // namespace fusion
