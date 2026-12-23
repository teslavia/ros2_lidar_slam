#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "geometry_msgs/msg/transform_stamped.hpp"
#include "rcl_interfaces/msg/set_parameters_result.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/compressed_image.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "tf2_ros/static_transform_broadcaster.h"
#include "visualization_msgs/msg/marker.hpp"
#include "visualization_msgs/msg/marker_array.hpp"

#include "lidar_camera_fusion/coco_labels.hpp"
#include "lidar_camera_fusion/projector.hpp"
#include "lidar_camera_fusion/rknn_yolo.hpp"
#include "lidar_camera_fusion/v4l2_camera.hpp"

namespace fusion {

namespace {

void rot_mat_to_quat(const double m[3][3], double& qx, double& qy, double& qz, double& qw) noexcept {
  const double tr = m[0][0] + m[1][1] + m[2][2];
  if (tr > 0.0) {
    const double s = std::sqrt(tr + 1.0) * 2.0;
    qw = 0.25 * s;
    qx = (m[2][1] - m[1][2]) / s;
    qy = (m[0][2] - m[2][0]) / s;
    qz = (m[1][0] - m[0][1]) / s;
  } else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
    const double s = std::sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0;
    qw = (m[2][1] - m[1][2]) / s;
    qx = 0.25 * s;
    qy = (m[0][1] + m[1][0]) / s;
    qz = (m[0][2] + m[2][0]) / s;
  } else if (m[1][1] > m[2][2]) {
    const double s = std::sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0;
    qw = (m[0][2] - m[2][0]) / s;
    qx = (m[0][1] + m[1][0]) / s;
    qy = 0.25 * s;
    qz = (m[1][2] + m[2][1]) / s;
  } else {
    const double s = std::sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0;
    qw = (m[1][0] - m[0][1]) / s;
    qx = (m[0][2] + m[2][0]) / s;
    qy = (m[1][2] + m[2][1]) / s;
    qz = 0.25 * s;
  }
  const double n = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
  if (n > 1e-12) {
    qx /= n;
    qy /= n;
    qz /= n;
    qw /= n;
  }
}

std::string extract_ttc_token(const std::string& label) {
  const auto pos = label.find("TTC=");
  if (pos == std::string::npos) {
    return "";
  }
  const auto end = label.find(' ', pos);
  return (end == std::string::npos) ? label.substr(pos) : label.substr(pos, end - pos);
}

}  // namespace

struct TimedScan {
  double stamp_sec{0.0};
  sensor_msgs::msg::LaserScan::SharedPtr msg;
};

struct ProjectedLidarSample {
  int u{0};
  int v{0};
  double depth_m{0.0};
  double lx{0.0};
  double ly{0.0};
};

struct TrackedOverlay {
  int id{0};
  double x{0.0};
  double y{0.0};
  double radius{0.15};
  double speed_mps{0.0};
  bool is_danger{false};
  std::string ttc_token;
  std::string label;
  cv::Scalar color{0, 255, 255};
};

class LidarCameraFusionNode : public rclcpp::Node {
public:
  LidarCameraFusionNode() : Node("lidar_camera_fusion_node") {
    video_device_ = declare_parameter<std::string>("video_device", "auto");
    req_width_ = declare_parameter<int>("image_width", 640);
    req_height_ = declare_parameter<int>("image_height", 480);
    jpeg_quality_ = declare_parameter<int>("jpeg_quality", 75);
    max_sync_dt_ms_ = declare_parameter<double>("max_sync_dt_ms", 150.0);

    enable_rknn_ = declare_parameter<bool>("enable_rknn", true);
    rknn_model_path_ = declare_parameter<std::string>(
        "rknn_model_path", "/opt/neuro-pipeline/models/yolov8s-640-640.rknn");
    yolo_conf_thresh_ = static_cast<float>(declare_parameter<double>("yolo_conf_thresh", 0.35));
    yolo_nms_thresh_ = static_cast<float>(declare_parameter<double>("yolo_nms_thresh", 0.45));
    show_lidar_boxes_ = declare_parameter<bool>("show_lidar_boxes", false);

    intr_.fx = declare_parameter<double>("fx", 530.0);
    intr_.fy = declare_parameter<double>("fy", 530.0);
    intr_.cx = declare_parameter<double>("cx", 320.0);
    intr_.cy = declare_parameter<double>("cy", 240.0);
    intr_.k1 = declare_parameter<double>("k1", 0.0);
    intr_.k2 = declare_parameter<double>("k2", 0.0);
    intr_.p1 = declare_parameter<double>("p1", 0.0);
    intr_.p2 = declare_parameter<double>("p2", 0.0);

    ext_.tx_m = declare_parameter<double>("ext_tx_m", 0.0);
    ext_.ty_m = declare_parameter<double>("ext_ty_m", 0.0);
    ext_.tz_m = declare_parameter<double>("ext_tz_m", 0.05);
    ext_.roll_deg = declare_parameter<double>("ext_roll_deg", 0.0);
    ext_.pitch_deg = declare_parameter<double>("ext_pitch_deg", 15.0);
    ext_.yaw_deg = declare_parameter<double>("ext_yaw_deg", 0.0);

    if (enable_rknn_) {
      std::string rknn_info;
      if (yolo_.init(rknn_model_path_, rknn_info)) {
        RCLCPP_INFO(get_logger(), "NPU Ready: %s", rknn_info.c_str());
      } else {
        RCLCPP_WARN(get_logger(), "RKNN init skipped/failed: %s", rknn_info.c_str());
      }
    }

    static_tf_broadcaster_ = std::make_shared<tf2_ros::StaticTransformBroadcaster>(this);
    publish_camera_extrinsic_tf(ext_);

    param_cb_ = add_on_set_parameters_callback(
        std::bind(&LidarCameraFusionNode::on_params_changed, this, std::placeholders::_1));

    rclcpp::SensorDataQoS qos;
    qos.keep_last(5);
    scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
        "/scan", qos,
        std::bind(&LidarCameraFusionNode::on_scan, this, std::placeholders::_1));

    marker_sub_ = create_subscription<visualization_msgs::msg::MarkerArray>(
        "/perception/markers", 10,
        std::bind(&LidarCameraFusionNode::on_markers, this, std::placeholders::_1));

    img_pub_ = create_publisher<sensor_msgs::msg::CompressedImage>(
        "/fusion/image_overlay/compressed", qos);
    info_pub_ = create_publisher<sensor_msgs::msg::CameraInfo>("/camera/camera_info", 10);
    semantic_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
        "/fusion/semantic_markers", 10);

    running_.store(true);
    capture_thread_ = std::thread(&LidarCameraFusionNode::capture_loop, this);
    infer_thread_ = std::thread(&LidarCameraFusionNode::infer_loop, this);
  }

  ~LidarCameraFusionNode() override {
    running_.store(false);
    frame_cv_.notify_all();
    if (capture_thread_.joinable()) {
      capture_thread_.join();
    }
    if (infer_thread_.joinable()) {
      infer_thread_.join();
    }
    cam_.close();
    yolo_.release();
  }

private:
  /// Broadcasts exact laser -> camera_optical_frame TF matching projector.hpp extrinsics.
  void publish_camera_extrinsic_tf(const LidarToCameraExtrinsics& ext) {
    constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
    const double r = ext.roll_deg * kDegToRad;
    const double p = ext.pitch_deg * kDegToRad;
    const double y = ext.yaw_deg * kDegToRad;

    const double cr = std::cos(r), sr = std::sin(r);
    const double cp = std::cos(p), sp = std::sin(p);
    const double cy = std::cos(y), sy = std::sin(y);

    // R_ext = Rz(yaw) * Ry(pitch) * Rx(roll)
    const double r00 = cy * cp;
    const double r01 = cy * sp * sr - sy * cr;
    const double r02 = cy * sp * cr + sy * sr;
    const double r10 = sy * cp;
    const double r11 = sy * sp * sr + cy * cr;
    const double r12 = sy * sp * cr - cy * sr;
    const double r20 = -sp;
    const double r21 = cp * sr;
    const double r22 = cp * cr;

    // R_laser_opt = R_ext^T * R_flu2opt^T
    const double m[3][3] = {
        {-r10, -r20, r00},
        {-r11, -r21, r01},
        {-r12, -r22, r02},
    };
    double qx = 0.0, qy = 0.0, qz = 0.0, qw = 1.0;
    rot_mat_to_quat(m, qx, qy, qz, qw);

    // t_laser_opt = -R_ext^T * t_ext
    const double tx = -(r00 * ext.tx_m + r10 * ext.ty_m + r20 * ext.tz_m);
    const double ty = -(r01 * ext.tx_m + r11 * ext.ty_m + r21 * ext.tz_m);
    const double tz = -(r02 * ext.tx_m + r12 * ext.ty_m + r22 * ext.tz_m);

    geometry_msgs::msg::TransformStamped tf;
    tf.header.stamp = this->get_clock()->now();
    tf.header.frame_id = "laser";
    tf.child_frame_id = "camera_optical_frame";
    tf.transform.translation.x = tx;
    tf.transform.translation.y = ty;
    tf.transform.translation.z = tz;
    tf.transform.rotation.x = qx;
    tf.transform.rotation.y = qy;
    tf.transform.rotation.z = qz;
    tf.transform.rotation.w = qw;
    static_tf_broadcaster_->sendTransform(tf);
  }

  rcl_interfaces::msg::SetParametersResult on_params_changed(
      const std::vector<rclcpp::Parameter>& params) {
    bool ext_dirty = false;
    LidarToCameraExtrinsics ext_copy;
    {
      std::lock_guard<std::mutex> lk(param_mtx_);
      for (const auto& p : params) {
        const auto& n = p.get_name();
        if (n == "ext_tx_m") { ext_.tx_m = p.as_double(); ext_dirty = true; }
        else if (n == "ext_ty_m") { ext_.ty_m = p.as_double(); ext_dirty = true; }
        else if (n == "ext_tz_m") { ext_.tz_m = p.as_double(); ext_dirty = true; }
        else if (n == "ext_roll_deg") { ext_.roll_deg = p.as_double(); ext_dirty = true; }
        else if (n == "ext_pitch_deg") { ext_.pitch_deg = p.as_double(); ext_dirty = true; }
        else if (n == "ext_yaw_deg") { ext_.yaw_deg = p.as_double(); ext_dirty = true; }
        else if (n == "fx") intr_.fx = p.as_double();
        else if (n == "fy") intr_.fy = p.as_double();
        else if (n == "cx") intr_.cx = p.as_double();
        else if (n == "cy") intr_.cy = p.as_double();
        else if (n == "yolo_conf_thresh") yolo_conf_thresh_ = static_cast<float>(p.as_double());
        else if (n == "show_lidar_boxes") show_lidar_boxes_ = p.as_bool();
      }
      ext_copy = ext_;
    }
    if (ext_dirty) {
      publish_camera_extrinsic_tf(ext_copy);
    }
    rcl_interfaces::msg::SetParametersResult res;
    res.successful = true;
    return res;
  }

  void on_scan(const sensor_msgs::msg::LaserScan::SharedPtr msg) {
    const double t = rclcpp::Time(msg->header.stamp).seconds();
    std::lock_guard<std::mutex> lk(scan_mtx_);
    scan_buf_.push_back({t, msg});
    while (scan_buf_.size() > 30) {
      scan_buf_.pop_front();
    }
  }

  void on_markers(const visualization_msgs::msg::MarkerArray::SharedPtr msg) {
    std::vector<TrackedOverlay> list;
    for (const auto& m : msg->markers) {
      if (m.ns == "tracked_objects" && m.action == visualization_msgs::msg::Marker::ADD) {
        TrackedOverlay ov;
        ov.id = m.id;
        ov.x = m.pose.position.x;
        ov.y = m.pose.position.y;
        ov.radius = 0.5 * m.scale.x;
        ov.is_danger = (m.color.r > 0.9f && m.color.g < 0.25f);
        ov.color = cv::Scalar(m.color.b * 255.0, m.color.g * 255.0, m.color.r * 255.0);
        list.push_back(ov);
      }
    }
    for (const auto& m : msg->markers) {
      if (m.ns == "velocity_vectors" && m.action == visualization_msgs::msg::Marker::ADD &&
          m.points.size() >= 2) {
        const double vx = (m.points[1].x - m.points[0].x) / 1.2;
        const double vy = (m.points[1].y - m.points[0].y) / 1.2;
        const double spd = std::hypot(vx, vy);
        for (auto& ov : list) {
          if (ov.id == m.id) {
            ov.speed_mps = spd;
            break;
          }
        }
      } else if (m.ns == "object_labels" && m.action == visualization_msgs::msg::Marker::ADD) {
        for (auto& ov : list) {
          if (ov.id == m.id) {
            ov.label = m.text;
            ov.ttc_token = extract_ttc_token(m.text);
            break;
          }
        }
      }
    }
    std::lock_guard<std::mutex> lk(marker_mtx_);
    overlays_ = std::move(list);
  }

  /// Producer thread: continuously grabs freshest V4L2 frame with kernel hardware timestamp.
  void capture_loop() {
    cv::Mat grab_buf;
    CapturedFrameMeta meta;
    while (running_.load() && rclcpp::ok()) {
      if (!cam_.is_open()) {
        std::string err;
        if (!cam_.open(video_device_, req_width_, req_height_, err)) {
          RCLCPP_WARN_THROTTLE(
              get_logger(), *get_clock(), 4000,
              "Waiting for camera %s (%s)...", video_device_.c_str(), err.c_str());
          std::this_thread::sleep_for(std::chrono::seconds(1));
          continue;
        }
        RCLCPP_INFO(
            get_logger(),
            "Opened V4L2 %s (%dx%d, mplane=%s) -> dual-thread NPU fusion pipeline ready",
            V4l2Camera::resolve_device(video_device_).c_str(),
            cam_.width(), cam_.height(), cam_.is_mplane() ? "true" : "false");
      }

      if (!cam_.grab_bgr(grab_buf, meta, 200)) {
        continue;
      }

      {
        std::lock_guard<std::mutex> lk(frame_mtx_);
        if (has_pending_frame_) {
          ++overwritten_frames_;
        }
        grab_buf.copyTo(latest_frame_);
        latest_meta_ = meta;
        has_pending_frame_ = true;
      }
      frame_cv_.notify_one();
    }
  }

  /// Consumer thread: RK3588 NPU YOLOv8s + LiDAR depth + Kalman tracker semantic fusion.
  void infer_loop() {
    cv::Mat frame;
    CapturedFrameMeta meta;
    std::vector<int> jpeg_params = {cv::IMWRITE_JPEG_QUALITY, jpeg_quality_};
    std::vector<YoloDetection> dets;
    std::vector<ProjectedLidarSample> proj_samples;

    uint64_t frame_count = 0;
    uint64_t window_frames = 0;
    auto window_t0 = std::chrono::steady_clock::now();
    double measured_fps = 0.0;
    double ema_npu_ms = 0.0;
    double ema_post_ms = 0.0;
    double ema_e2e_ms = 0.0;

    while (running_.load() && rclcpp::ok()) {
      {
        std::unique_lock<std::mutex> lk(frame_mtx_);
        frame_cv_.wait_for(lk, std::chrono::milliseconds(100), [this]() {
          return has_pending_frame_ || !running_.load();
        });
        if (!running_.load()) {
          break;
        }
        if (!has_pending_frame_) {
          continue;
        }
        std::swap(frame, latest_frame_);
        meta = latest_meta_;
        has_pending_frame_ = false;
      }

      const rclcpp::Time img_stamp(meta.stamp_ns, RCL_SYSTEM_TIME);
      const double img_t = static_cast<double>(meta.stamp_ns) * 1e-9;

      // 1. Nearest-neighbor timestamp sync with /scan ring using kernel hardware frame timestamp
      sensor_msgs::msg::LaserScan::SharedPtr synced_scan;
      double best_dt_ms = 999.0;
      {
        std::lock_guard<std::mutex> lk(scan_mtx_);
        for (const auto& s : scan_buf_) {
          const double dt_ms = std::fabs(img_t - s.stamp_sec) * 1000.0;
          if (dt_ms < best_dt_ms) {
            best_dt_ms = dt_ms;
            synced_scan = s.msg;
          }
        }
      }

      std::vector<TrackedOverlay> tracks;
      {
        std::lock_guard<std::mutex> lk(marker_mtx_);
        tracks = overlays_;
      }

      LidarToCameraExtrinsics ext;
      CameraIntrinsics intr;
      float conf_th = 0.35f;
      bool draw_lidar_boxes = false;
      {
        std::lock_guard<std::mutex> lk(param_mtx_);
        ext = ext_;
        intr = intr_;
        conf_th = yolo_conf_thresh_;
        draw_lidar_boxes = show_lidar_boxes_;
      }

      // 2. Run RK3588 NPU YOLOv8s inference (direct INT8 + score_sum O(1) pruning)
      YoloTiming yt{};
      dets.clear();
      if (yolo_.is_ready() && yolo_.detect(frame, dets, yt, conf_th, yolo_nms_thresh_)) {
        ema_npu_ms = (ema_npu_ms <= 0.0) ? yt.npu_ms : (0.85 * ema_npu_ms + 0.15 * yt.npu_ms);
        ema_post_ms = (ema_post_ms <= 0.0) ? yt.post_ms : (0.85 * ema_post_ms + 0.15 * yt.post_ms);
      }

      // 3. Project 2D LiDAR points onto image plane
      proj_samples.clear();
      double min_front_depth = 99.0;
      if (synced_scan && best_dt_ms <= max_sync_dt_ms_) {
        const auto& ranges = synced_scan->ranges;
        proj_samples.reserve(ranges.size());
        for (std::size_t i = 0; i < ranges.size(); ++i) {
          const float r = ranges[i];
          if (!std::isfinite(r) || r < 0.08f || r > 8.0f) {
            continue;
          }
          const double theta =
              static_cast<double>(synced_scan->angle_min) +
              static_cast<double>(i) * static_cast<double>(synced_scan->angle_increment);
          const double lx = r * std::cos(theta);
          const double ly = r * std::sin(theta);

          ProjectedPixel px;
          if (project_lidar_to_pixel(lx, ly, 0.0, ext, intr, frame.cols, frame.rows, px)) {
            proj_samples.push_back({px.u, px.v, px.depth_m, lx, ly});
            cv::circle(frame, cv::Point(px.u, px.v), 2, depth_to_bgr(px.depth_m), -1, cv::LINE_AA);
            if (px.depth_m < min_front_depth) {
              min_front_depth = px.depth_m;
            }
          }
        }
      }

      // 4. Cascade Fusion: YOLO Semantic Box + 25th-Percentile LiDAR Depth + CV-KF Track Association
      visualization_msgs::msg::MarkerArray sem_arr;
      visualization_msgs::msg::Marker del;
      del.header.stamp = img_stamp;
      del.header.frame_id = "laser";
      del.action = visualization_msgs::msg::Marker::DELETEALL;
      sem_arr.markers.push_back(del);

      int sem_id = 0;
      for (const auto& d : dets) {
        const float bw = d.x2 - d.x1;
        const float margin_x = bw * 0.10f;
        const float ix1 = d.x1 + margin_x;
        const float ix2 = d.x2 - margin_x;

        std::vector<const ProjectedLidarSample*> matched;
        for (const auto& sp : proj_samples) {
          if (sp.u >= ix1 && sp.u <= ix2 && sp.v >= d.y1 - 35.0f && sp.v <= d.y2 + 35.0f) {
            matched.push_back(&sp);
          }
        }

        double fused_depth = -1.0;
        double fused_lx = 0.0, fused_ly = 0.0;
        if (!matched.empty()) {
          std::sort(
              matched.begin(), matched.end(),
              [](const ProjectedLidarSample* a, const ProjectedLidarSample* b) {
                return a->depth_m < b->depth_m;
              });
          const std::size_t q25 = matched.size() / 4;
          fused_depth = matched[q25]->depth_m;
          fused_lx = matched[q25]->lx;
          fused_ly = matched[q25]->ly;
        }

        // Associate fused 2D laser position with nearest Kalman-tracked obstacle
        const TrackedOverlay* assoc_track = nullptr;
        if (fused_depth > 0.0) {
          double best_dist = 1e9;
          for (const auto& tr : tracks) {
            const double dist = std::hypot(tr.x - fused_lx, tr.y - fused_ly);
            const double gate = std::max(0.35, tr.radius + 0.20);
            if (dist < gate && dist < best_dist) {
              best_dist = dist;
              assoc_track = &tr;
            }
          }
        }

        const bool danger_alert = (assoc_track && assoc_track->is_danger) ||
                                  (fused_depth > 0.0 && fused_depth < 0.50);
        const cv::Scalar col = danger_alert ? cv::Scalar(40, 40, 255) : coco_color(d.class_id);
        const cv::Point tl(static_cast<int>(d.x1), static_cast<int>(d.y1));
        const cv::Point br(static_cast<int>(d.x2), static_cast<int>(d.y2));
        cv::rectangle(frame, tl, br, col, danger_alert ? 3 : 2, cv::LINE_AA);

        std::ostringstream lbl;
        lbl << coco_label(d.class_id) << " " << static_cast<int>(d.confidence * 100.0f) << "%";
        if (fused_depth > 0.0) {
          lbl << " | " << std::fixed << std::setprecision(2) << fused_depth << "m";
        }
        if (assoc_track != nullptr) {
          lbl << " #" << assoc_track->id;
          if (assoc_track->speed_mps >= 0.12) {
            lbl << " v=" << std::fixed << std::setprecision(2) << assoc_track->speed_mps << "m/s";
          }
          if (!assoc_track->ttc_token.empty()) {
            lbl << " " << assoc_track->ttc_token;
          }
        }
        const std::string tag = lbl.str();

        int baseline = 0;
        const cv::Size tsz = cv::getTextSize(tag, cv::FONT_HERSHEY_SIMPLEX, 0.46, 1, &baseline);
        const int ty = std::max(tsz.height + 32, tl.y);
        cv::rectangle(
            frame,
            cv::Point(tl.x, ty - tsz.height - 6),
            cv::Point(std::min(frame.cols - 1, tl.x + tsz.width + 6), ty),
            col, -1);
        cv::putText(
            frame, tag, cv::Point(tl.x + 3, ty - 4),
            cv::FONT_HERSHEY_SIMPLEX, 0.46,
            danger_alert ? cv::Scalar(255, 255, 255) : cv::Scalar(15, 15, 15),
            1, cv::LINE_AA);

        // Publish 3D semantic cylinder + text marker onto 2D SLAM map
        if (fused_depth > 0.0) {
          const double mx = assoc_track ? assoc_track->x : fused_lx;
          const double my = assoc_track ? assoc_track->y : fused_ly;
          const double rad = assoc_track ? std::max(0.08, assoc_track->radius) : 0.10;

          visualization_msgs::msg::Marker cyl;
          cyl.header.stamp = img_stamp;
          cyl.header.frame_id = "laser";
          cyl.ns = "semantic_volumes";
          cyl.id = sem_id;
          cyl.type = visualization_msgs::msg::Marker::CYLINDER;
          cyl.action = visualization_msgs::msg::Marker::ADD;
          cyl.pose.position.x = mx;
          cyl.pose.position.y = my;
          cyl.pose.position.z = 0.22;
          cyl.pose.orientation.w = 1.0;
          cyl.scale.x = rad * 2.0;
          cyl.scale.y = rad * 2.0;
          cyl.scale.z = 0.44;
          cyl.color.r = static_cast<float>(col[2] / 255.0);
          cyl.color.g = static_cast<float>(col[1] / 255.0);
          cyl.color.b = static_cast<float>(col[0] / 255.0);
          cyl.color.a = 0.45f;
          sem_arr.markers.push_back(cyl);

          visualization_msgs::msg::Marker txt;
          txt.header.stamp = img_stamp;
          txt.header.frame_id = "laser";
          txt.ns = "semantic_labels";
          txt.id = sem_id++;
          txt.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
          txt.action = visualization_msgs::msg::Marker::ADD;
          txt.pose.position.x = mx;
          txt.pose.position.y = my;
          txt.pose.position.z = 0.54;
          txt.pose.orientation.w = 1.0;
          txt.scale.z = 0.085;
          txt.color.r = static_cast<float>(col[2] / 255.0);
          txt.color.g = static_cast<float>(col[1] / 255.0);
          txt.color.b = static_cast<float>(col[0] / 255.0);
          txt.color.a = 1.0f;
          txt.text = tag;
          sem_arr.markers.push_back(txt);
        }
      }
      semantic_pub_->publish(sem_arr);

      // Optional pure-LiDAR tracker boxes when RKNN is disabled or explicitly toggled on
      if (!yolo_.is_ready() || draw_lidar_boxes) {
        for (const auto& ov : tracks) {
          ProjectedPixel cpx;
          if (!project_lidar_to_pixel(ov.x, ov.y, 0.0, ext, intr, frame.cols, frame.rows, cpx)) {
            continue;
          }
          const int hw = std::clamp(
              static_cast<int>(intr.fx * ov.radius / std::max(0.2, cpx.depth_m)), 18, 140);
          const int hh = std::clamp(static_cast<int>(hw * 1.3), 24, 160);
          cv::rectangle(
              frame,
              cv::Point(std::max(0, cpx.u - hw), std::max(0, cpx.v - hh)),
              cv::Point(std::min(frame.cols - 1, cpx.u + hw), std::min(frame.rows - 1, cpx.v + hh)),
              ov.color, 1, cv::LINE_AA);
        }
      }

      // Compute true end-to-end latency from kernel V4L2 frame timestamp to publish
      const double now_s = this->get_clock()->now().seconds();
      const double e2e_ms = std::max(0.0, (now_s - img_t) * 1000.0);
      ema_e2e_ms = (ema_e2e_ms <= 0.0) ? e2e_ms : (0.85 * ema_e2e_ms + 0.15 * e2e_ms);

      ++window_frames;
      const auto now_steady = std::chrono::steady_clock::now();
      const double win_s = std::chrono::duration<double>(now_steady - window_t0).count();
      if (win_s >= 1.0) {
        measured_fps = static_cast<double>(window_frames) / win_s;
        window_frames = 0;
        window_t0 = now_steady;
      }

      // 5. Telemetry HUD bar
      cv::rectangle(frame, cv::Point(0, 0), cv::Point(frame.cols, 28), cv::Scalar(18, 18, 18), -1);
      std::ostringstream hud;
      hud << std::fixed << std::setprecision(1);
      if (yolo_.is_ready()) {
        hud << "NPU:" << ema_npu_ms << "ms post:" << ema_post_ms << "ms"
            << " | " << measured_fps << "fps | e2e:" << ema_e2e_ms << "ms";
      } else {
        hud << "RK3588 IMX219+STL19P | " << measured_fps << "fps";
      }
      hud << " | sync:" << (synced_scan ? best_dt_ms : -1.0) << "ms"
          << (meta.hw_monotonic ? "(HW)" : "");
      cv::putText(frame, hud.str(), cv::Point(8, 19),
                  cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 255, 180), 1, cv::LINE_AA);

      // 6. Publish JPEG CompressedImage & CameraInfo
      auto out_msg = std::make_unique<sensor_msgs::msg::CompressedImage>();
      out_msg->header.stamp = img_stamp;
      out_msg->header.frame_id = "camera_optical_frame";
      out_msg->format = "jpeg";
      if (cv::imencode(".jpg", frame, out_msg->data, jpeg_params)) {
        img_pub_->publish(std::move(out_msg));
      }

      if (++frame_count % 30 == 0 && yolo_.is_ready()) {
        RCLCPP_INFO(
            get_logger(),
            "Fusion frame=%lu | %.1f FPS | NPU=%.1fms post=%.2fms e2e=%.1fms | dets=%zu lidar=%zu | sync=%.1fms%s | ovw=%lu",
            static_cast<unsigned long>(frame_count), measured_fps,
            ema_npu_ms, ema_post_ms, ema_e2e_ms,
            dets.size(), proj_samples.size(),
            synced_scan ? best_dt_ms : -1.0,
            meta.hw_monotonic ? "(HW)" : "",
            static_cast<unsigned long>(overwritten_frames_.load()));
      }

      if (frame_count % 15 == 0) {
        sensor_msgs::msg::CameraInfo ci;
        ci.header.stamp = img_stamp;
        ci.header.frame_id = "camera_optical_frame";
        ci.width = static_cast<uint32_t>(frame.cols);
        ci.height = static_cast<uint32_t>(frame.rows);
        ci.distortion_model = "plumb_bob";
        ci.d = {intr.k1, intr.k2, intr.p1, intr.p2, 0.0};
        ci.k = {intr.fx, 0.0, intr.cx, 0.0, intr.fy, intr.cy, 0.0, 0.0, 1.0};
        ci.p = {intr.fx, 0.0, intr.cx, 0.0, 0.0, intr.fy, intr.cy, 0.0, 0.0, 0.0, 1.0, 0.0};
        info_pub_->publish(ci);
      }
    }
  }

  std::string video_device_;
  int req_width_{640};
  int req_height_{480};
  int jpeg_quality_{75};
  double max_sync_dt_ms_{150.0};

  bool enable_rknn_{true};
  std::string rknn_model_path_;
  float yolo_conf_thresh_{0.35f};
  float yolo_nms_thresh_{0.45f};
  bool show_lidar_boxes_{false};
  RknnYoloDetector yolo_;

  std::mutex param_mtx_;
  CameraIntrinsics intr_{};
  LidarToCameraExtrinsics ext_{};
  OnSetParametersCallbackHandle::SharedPtr param_cb_;
  std::shared_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_broadcaster_;

  std::mutex scan_mtx_;
  std::deque<TimedScan> scan_buf_;

  std::mutex marker_mtx_;
  std::vector<TrackedOverlay> overlays_;

  V4l2Camera cam_;
  std::mutex frame_mtx_;
  std::condition_variable frame_cv_;
  cv::Mat latest_frame_;
  CapturedFrameMeta latest_meta_{};
  bool has_pending_frame_{false};
  std::atomic<uint64_t> overwritten_frames_{0};

  std::atomic<bool> running_{false};
  std::thread capture_thread_;
  std::thread infer_thread_;

  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  rclcpp::Subscription<visualization_msgs::msg::MarkerArray>::SharedPtr marker_sub_;
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr img_pub_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr info_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr semantic_pub_;
};

}  // namespace fusion

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<fusion::LidarCameraFusionNode>());
  rclcpp::shutdown();
  return 0;
}
