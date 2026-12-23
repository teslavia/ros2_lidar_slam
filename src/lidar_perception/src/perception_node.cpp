#include <cmath>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "geometry_msgs/msg/point.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "visualization_msgs/msg/marker.hpp"
#include "visualization_msgs/msg/marker_array.hpp"

#include "lidar_perception/abd_cluster.hpp"
#include "lidar_perception/kalman_tracker.hpp"

namespace perception {

namespace {
constexpr double kTwoPi = 2.0 * 3.14159265358979323846;

visualization_msgs::msg::Marker make_circle_marker(
    const std_msgs::msg::Header& header,
    int id,
    double radius,
    float r, float g, float b, float a) {
  visualization_msgs::msg::Marker m;
  m.header = header;
  m.ns = "safety_zones";
  m.id = id;
  m.type = visualization_msgs::msg::Marker::LINE_STRIP;
  m.action = visualization_msgs::msg::Marker::ADD;
  m.scale.x = 0.015;
  m.color.r = r;
  m.color.g = g;
  m.color.b = b;
  m.color.a = a;

  constexpr int kSegs = 64;
  m.points.reserve(kSegs + 1);
  for (int i = 0; i <= kSegs; ++i) {
    const double ang = kTwoPi * static_cast<double>(i) / static_cast<double>(kSegs);
    geometry_msgs::msg::Point p;
    p.x = radius * std::cos(ang);
    p.y = radius * std::sin(ang);
    p.z = 0.01;
    m.points.push_back(p);
  }
  return m;
}
}  // namespace

class LidarPerceptionNode : public rclcpp::Node {
public:
  LidarPerceptionNode() : Node("lidar_perception_node") {
    abd_cfg_.lambda_deg = static_cast<float>(declare_parameter<double>("abd_lambda_deg", 12.0));
    abd_cfg_.sigma_r_m = static_cast<float>(declare_parameter<double>("abd_sigma_r_m", 0.025));
    abd_cfg_.max_cluster_range_m =
        static_cast<float>(declare_parameter<double>("max_cluster_range_m", 5.5));
    abd_cfg_.min_points = static_cast<std::size_t>(declare_parameter<int>("min_cluster_points", 4));
    abd_cfg_.max_cluster_diameter_m =
        static_cast<float>(declare_parameter<double>("max_cluster_diameter_m", 1.5));
    abd_cfg_.reflective_intensity_thresh =
        static_cast<float>(declare_parameter<double>("reflective_intensity_thresh", 210.0));

    TrackerConfig tcfg;
    tcfg.gate_distance_m = declare_parameter<double>("gate_distance_m", 0.45);
    tcfg.min_hits_to_confirm = declare_parameter<int>("min_hits_to_confirm", 3);
    tcfg.max_missed_frames = declare_parameter<int>("max_missed_frames", 6);
    tcfg.moving_speed_thresh_mps = declare_parameter<double>("moving_speed_thresh_mps", 0.12);
    tcfg.danger_radius_m = declare_parameter<double>("danger_radius_m", 0.50);
    tcfg.caution_radius_m = declare_parameter<double>("caution_radius_m", 1.20);
    tracker_ = std::make_unique<MultiObjectTracker>(tcfg);

    rclcpp::SensorDataQoS qos;
    qos.keep_last(5);
    scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
        "/scan", qos,
        std::bind(&LidarPerceptionNode::on_scan, this, std::placeholders::_1));

    marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("/perception/markers", 10);

    RCLCPP_INFO(
        get_logger(),
        "LidarPerceptionNode ready: ABD(lambda=%.1f deg) + Hungarian CV-KF Tracker -> /perception/markers",
        abd_cfg_.lambda_deg);
  }

private:
  void on_scan(const sensor_msgs::msg::LaserScan::SharedPtr msg) {
    const rclcpp::Time stamp(msg->header.stamp);
    double dt = 0.10;
    if (has_last_stamp_) {
      dt = (stamp - last_stamp_).seconds();
    }
    last_stamp_ = stamp;
    has_last_stamp_ = true;

    const auto clusters = extract_abd_clusters(
        msg->ranges, msg->intensities, msg->angle_min, msg->angle_increment, abd_cfg_);
    tracker_->update(clusters, dt);

    publish_markers(msg->header);
  }

  void publish_markers(const std_msgs::msg::Header& header) {
    visualization_msgs::msg::MarkerArray arr;

    // Clear stale markers cleanly each frame
    visualization_msgs::msg::Marker del;
    del.header = header;
    del.action = visualization_msgs::msg::Marker::DELETEALL;
    arr.markers.push_back(del);

    // Safety concentric zones (0.5m danger red, 1.2m caution amber)
    arr.markers.push_back(make_circle_marker(header, 0, tracker_->config().danger_radius_m, 1.0f, 0.2f, 0.2f, 0.7f));
    arr.markers.push_back(make_circle_marker(header, 1, tracker_->config().caution_radius_m, 1.0f, 0.75f, 0.1f, 0.5f));

    int label_count = 0;
    for (const auto& t : tracker_->tracks()) {
      if (!t.confirmed) {
        continue;
      }

      const double dist = std::hypot(t.kf.x[0], t.kf.x[1]);
      const bool true_reflective = t.is_reflective && dist > 0.55;

      // Color coding: Reflective=Cyan, Danger=Red, Moving/Caution=Orange, Static=SkyBlue
      float cr = 0.25f, cg = 0.75f, cb = 1.0f;
      if (true_reflective) {
        cr = 0.0f; cg = 1.0f; cb = 0.9f;
      } else if (t.risk == RiskLevel::DANGER) {
        cr = 1.0f; cg = 0.15f; cb = 0.15f;
      } else if (t.is_moving || t.risk == RiskLevel::CAUTION) {
        cr = 1.0f; cg = 0.65f; cb = 0.0f;
      }

      // 1. Cylinder bounding volume
      visualization_msgs::msg::Marker cyl;
      cyl.header = header;
      cyl.ns = "tracked_objects";
      cyl.id = static_cast<int>(t.id);
      cyl.type = visualization_msgs::msg::Marker::CYLINDER;
      cyl.action = visualization_msgs::msg::Marker::ADD;
      cyl.pose.position.x = t.kf.x[0];
      cyl.pose.position.y = t.kf.x[1];
      cyl.pose.position.z = 0.15;
      cyl.pose.orientation.w = 1.0;
      cyl.scale.x = std::max(0.10f, t.radius * 2.0f);
      cyl.scale.y = std::max(0.10f, t.radius * 2.0f);
      cyl.scale.z = 0.30;
      cyl.color.r = cr;
      cyl.color.g = cg;
      cyl.color.b = cb;
      cyl.color.a = 0.55f;
      arr.markers.push_back(cyl);

      // 2. Velocity vector arrow (only when moving)
      if (t.is_moving) {
        visualization_msgs::msg::Marker arrow;
        arrow.header = header;
        arrow.ns = "velocity_vectors";
        arrow.id = static_cast<int>(t.id);
        arrow.type = visualization_msgs::msg::Marker::ARROW;
        arrow.action = visualization_msgs::msg::Marker::ADD;
        arrow.scale.x = 0.03;
        arrow.scale.y = 0.07;
        arrow.scale.z = 0.08;
        arrow.color.r = 1.0f;
        arrow.color.g = 0.9f;
        arrow.color.b = 0.1f;
        arrow.color.a = 0.95f;

        geometry_msgs::msg::Point p0, p1;
        p0.x = t.kf.x[0];
        p0.y = t.kf.x[1];
        p0.z = 0.25;
        p1.x = t.kf.x[0] + t.kf.x[2] * 1.2;
        p1.y = t.kf.x[1] + t.kf.x[3] * 1.2;
        p1.z = 0.25;
        arrow.points.push_back(p0);
        arrow.points.push_back(p1);
        arr.markers.push_back(arrow);
      }

      // 3. Compact label text (always show moving/danger/reflective; cap static clutter at 5)
      if (t.is_moving || t.risk == RiskLevel::DANGER || true_reflective || label_count < 5) {
        ++label_count;
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2) << "#" << t.id << " " << dist << "m";
        if (true_reflective) {
          oss << " [REF]";
        }
        if (t.is_moving) {
          oss << " v=" << t.speed_mps << "m/s";
        }
        if (std::isfinite(t.ttc_sec) && t.ttc_sec < 5.0f && t.ttc_sec > 0.05f) {
          oss << " TTC=" << std::setprecision(1) << t.ttc_sec << "s";
        }

        visualization_msgs::msg::Marker txt;
        txt.header = header;
        txt.ns = "object_labels";
        txt.id = static_cast<int>(t.id);
        txt.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        txt.action = visualization_msgs::msg::Marker::ADD;
        txt.pose.position.x = t.kf.x[0];
        txt.pose.position.y = t.kf.x[1];
        txt.pose.position.z = 0.36;
        txt.pose.orientation.w = 1.0;
        txt.scale.z = 0.065;
        txt.color.r = 1.0f;
        txt.color.g = 1.0f;
        txt.color.b = 1.0f;
        txt.color.a = 0.95f;
        txt.text = oss.str();
        arr.markers.push_back(txt);
      }
    }

    marker_pub_->publish(arr);
  }

  AbdConfig abd_cfg_{};
  std::unique_ptr<MultiObjectTracker> tracker_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Time last_stamp_{};
  bool has_last_stamp_{false};
};

}  // namespace perception

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<perception::LidarPerceptionNode>());
  rclcpp::shutdown();
  return 0;
}
