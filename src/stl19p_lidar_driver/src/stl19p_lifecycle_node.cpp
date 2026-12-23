#include "stl19p_lidar_driver/stl19p_lifecycle_node.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <sstream>

namespace stl19p {

namespace {
constexpr double kTwoPi = 2.0 * 3.14159265358979323846;

diagnostic_msgs::msg::KeyValue make_kv(const std::string& key, const std::string& val) {
  diagnostic_msgs::msg::KeyValue kv;
  kv.key = key;
  kv.value = val;
  return kv;
}

std::string fmt_double(double v, int prec = 2) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(prec) << v;
  return oss.str();
}
}  // namespace

Stl19pLifecycleNode::Stl19pLifecycleNode(const rclcpp::NodeOptions& options)
    : rclcpp_lifecycle::LifecycleNode("stl19p_lidar_driver", options) {}

Stl19pLifecycleNode::~Stl19pLifecycleNode() {
  running_.store(false);
  if (reader_thread_.joinable()) {
    reader_thread_.join();
  }
  serial_.close();
}

Stl19pLifecycleNode::CallbackReturn Stl19pLifecycleNode::on_configure(
    const rclcpp_lifecycle::State&) {
  const char* env_port = std::getenv("LIDAR_PORT");
  const std::string default_port = (env_port && env_port[0] != '\0') ? env_port : "/dev/lidar";

  port_ = this->declare_parameter<std::string>("port", default_port);
  frame_id_ = this->declare_parameter<std::string>("frame_id", "laser");
  num_bins_ = static_cast<std::size_t>(this->declare_parameter<int>("num_bins", 500));
  filter_cfg_.min_range_m =
      static_cast<float>(this->declare_parameter<double>("min_range_m", 0.05));
  filter_cfg_.max_range_m =
      static_cast<float>(this->declare_parameter<double>("max_range_m", 12.0));
  filter_cfg_.min_intensity = this->declare_parameter<int>("min_intensity", 15);
  filter_cfg_.enable_flying_pixel_filter =
      this->declare_parameter<bool>("enable_flying_pixel_filter", true);
  filter_cfg_.flying_pixel_jump_m =
      static_cast<float>(this->declare_parameter<double>("flying_pixel_jump_m", 0.25));

  if (num_bins_ < 60 || num_bins_ > 2000) {
    num_bins_ = 500;
  }
  reset_scan_buffers();

  rclcpp::SensorDataQoS sensor_qos;
  sensor_qos.keep_last(5);
  scan_pub_ = this->create_publisher<sensor_msgs::msg::LaserScan>("/scan", sensor_qos);
  diag_pub_ = this->create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/diagnostics", 10);

  RCLCPP_INFO(
      get_logger(),
      "Configured STL-19P C++17 Lifecycle Driver: port=%s frame=%s bins=%zu "
      "range=[%.2f, %.2f]m min_intensity=%d flying_filter=%s",
      port_.c_str(), frame_id_.c_str(), num_bins_, filter_cfg_.min_range_m,
      filter_cfg_.max_range_m, filter_cfg_.min_intensity,
      filter_cfg_.enable_flying_pixel_filter ? "ON" : "OFF");

  return CallbackReturn::SUCCESS;
}

Stl19pLifecycleNode::CallbackReturn Stl19pLifecycleNode::on_activate(
    const rclcpp_lifecycle::State&) {
  scan_pub_->on_activate();
  diag_pub_->on_activate();

  ring_.clear();
  reset_scan_buffers();
  last_angle_deg_ = -1.0;
  has_prev_scan_ = false;
  ema_scan_period_sec_ = 0.100;

  running_.store(true);
  reader_thread_ = std::thread(&Stl19pLifecycleNode::reader_loop, this);

  diag_timer_ = this->create_wall_timer(
      std::chrono::seconds(1),
      std::bind(&Stl19pLifecycleNode::publish_diagnostics, this));

  RCLCPP_INFO(get_logger(), "Activated STL-19P driver -> streaming /scan & /diagnostics");
  return CallbackReturn::SUCCESS;
}

Stl19pLifecycleNode::CallbackReturn Stl19pLifecycleNode::on_deactivate(
    const rclcpp_lifecycle::State&) {
  if (diag_timer_) {
    diag_timer_->cancel();
    diag_timer_.reset();
  }
  running_.store(false);
  if (reader_thread_.joinable()) {
    reader_thread_.join();
  }
  serial_.close();
  connected_.store(false);

  if (scan_pub_) {
    scan_pub_->on_deactivate();
  }
  if (diag_pub_) {
    diag_pub_->on_deactivate();
  }
  RCLCPP_INFO(get_logger(), "Deactivated STL-19P driver");
  return CallbackReturn::SUCCESS;
}

Stl19pLifecycleNode::CallbackReturn Stl19pLifecycleNode::on_cleanup(
    const rclcpp_lifecycle::State&) {
  scan_pub_.reset();
  diag_pub_.reset();
  return CallbackReturn::SUCCESS;
}

Stl19pLifecycleNode::CallbackReturn Stl19pLifecycleNode::on_shutdown(
    const rclcpp_lifecycle::State& prev_state) {
  on_deactivate(prev_state);
  on_cleanup(prev_state);
  return CallbackReturn::SUCCESS;
}

void Stl19pLifecycleNode::reset_scan_buffers() {
  ranges_.assign(num_bins_, std::numeric_limits<float>::infinity());
  intensities_.assign(num_bins_, 0.0f);
}

void Stl19pLifecycleNode::reader_loop() {
  uint8_t rx_buf[2048];
  int timeout_streak = 0;

  while (running_.load() && rclcpp::ok()) {
    if (!serial_.is_open()) {
      std::string err;
      if (!serial_.open(port_, err)) {
        connected_.store(false);
        RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 3000,
            "Waiting for STL-19P on %s (%s)...", port_.c_str(), err.c_str());
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        continue;
      }
      connected_.store(true);
      ring_.clear();
      timeout_streak = 0;
      RCLCPP_INFO(get_logger(), "Opened %s @ 230400 bps (epoll non-blocking)", port_.c_str());
    }

    const ssize_t n = serial_.read_some(rx_buf, sizeof(rx_buf), 100);
    if (n < 0) {
      RCLCPP_WARN(get_logger(), "Serial disconnect/error on %s, reconnecting...", port_.c_str());
      serial_.close();
      connected_.store(false);
      reconnect_count_.fetch_add(1);
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
      continue;
    }
    if (n == 0) {
      if (++timeout_streak >= 20) {
        // 2 seconds of silence -> force reconnect
        RCLCPP_WARN(get_logger(), "No data for 2s on %s, reopening port...", port_.c_str());
        serial_.close();
        connected_.store(false);
        reconnect_count_.fetch_add(1);
        timeout_streak = 0;
      }
      continue;
    }

    timeout_streak = 0;
    rx_bytes_window_.fetch_add(static_cast<uint64_t>(n));
    ring_.push(rx_buf, static_cast<std::size_t>(n));
    process_ring_buffer();
  }

  serial_.close();
  connected_.store(false);
}

void Stl19pLifecycleNode::process_ring_buffer() {
  uint8_t raw[kPacketSize];
  LidarPacket pkt{};

  while (ring_.size() >= kPacketSize) {
    if (ring_.peek(0) != kHeaderByte || ring_.peek(1) != kVerLenByte) {
      ring_.drop(1);
      continue;
    }
    ring_.copy_out(raw, kPacketSize);
    if (!parse_packet(raw, pkt)) {
      crc_errors_.fetch_add(1);
      ring_.drop(2);
      continue;
    }
    ring_.drop(kPacketSize);
    total_packets_.fetch_add(1);
    last_speed_dps_.store(pkt.speed_dps);

    const double sa = static_cast<double>(pkt.start_angle_cdeg) * 0.01;
    const double ea = static_cast<double>(pkt.end_angle_cdeg) * 0.01;
    double diff = std::fmod(ea - sa + 360.0, 360.0);
    const double step = diff / static_cast<double>(kPointsPerPacket - 1);

    // Detect 360->0 wrap in clockwise scan -> emit complete 360° LaserScan
    if (last_angle_deg_ > 270.0 && sa < 90.0) {
      publish_scan();
    }
    last_angle_deg_ = sa;

    for (std::size_t i = 0; i < kPointsPerPacket; ++i) {
      const auto& pt = pkt.points[i];
      if (pt.intensity < filter_cfg_.min_intensity) {
        continue;
      }
      const float dist_m = static_cast<float>(pt.distance_mm) * 0.001f;
      if (dist_m < filter_cfg_.min_range_m || dist_m > filter_cfg_.max_range_m) {
        continue;
      }

      const double raw_deg = std::fmod(sa + static_cast<double>(i) * step, 360.0);
      // Convert STL-19P CW angle to ROS REP-103 CCW right-handed frame
      const double ros_deg = std::fmod(360.0 - raw_deg, 360.0);
      const std::size_t bin =
          static_cast<std::size_t>(ros_deg / 360.0 * static_cast<double>(num_bins_)) % num_bins_;

      if (dist_m < ranges_[bin]) {
        ranges_[bin] = dist_m;
        intensities_[bin] = static_cast<float>(pt.intensity);
      }
    }
  }
}

void Stl19pLifecycleNode::publish_scan() {
  const auto now_steady = std::chrono::steady_clock::now();
  if (has_prev_scan_) {
    const double dt = std::chrono::duration<double>(now_steady - last_scan_steady_).count();
    if (dt > 0.07 && dt < 0.15) {
      ema_scan_period_sec_ = 0.85 * ema_scan_period_sec_ + 0.15 * dt;
    }
  }
  last_scan_steady_ = now_steady;
  has_prev_scan_ = true;

  const FilterStats fstats = apply_flying_pixel_filter(ranges_, intensities_, filter_cfg_);
  last_valid_pts_.store(static_cast<uint32_t>(fstats.valid_points));
  last_flying_removed_.store(static_cast<uint32_t>(fstats.flying_pixels_removed));

  auto msg = std::make_unique<sensor_msgs::msg::LaserScan>();
  // Guard-banded time_increment (90% of EMA period) prevents inter-scan overlap
  // in Cartographer's RangeDataCollator (eliminates "Dropped earlier points").
  const double scan_period = std::clamp(ema_scan_period_sec_, 0.08, 0.13);
  const double time_inc = (scan_period * 0.90) / static_cast<double>(num_bins_);

  msg->header.stamp = this->get_clock()->now();
  msg->header.frame_id = frame_id_;
  msg->angle_min = 0.0f;
  msg->angle_max = static_cast<float>(kTwoPi * static_cast<double>(num_bins_ - 1) /
                                      static_cast<double>(num_bins_));
  msg->angle_increment = static_cast<float>(kTwoPi / static_cast<double>(num_bins_));
  msg->scan_time = static_cast<float>(scan_period);
  msg->time_increment = static_cast<float>(time_inc);
  msg->range_min = filter_cfg_.min_range_m;
  msg->range_max = filter_cfg_.max_range_m;
  msg->ranges = ranges_;
  msg->intensities = intensities_;

  if (scan_pub_ && scan_pub_->is_activated()) {
    scan_pub_->publish(std::move(msg));
  }

  reset_scan_buffers();
  const uint64_t count = total_scans_.fetch_add(1) + 1;
  scans_window_.fetch_add(1);
  if (count % 100 == 0) {
    RCLCPP_INFO(
        get_logger(),
        "Scans=%lu | valid=%u/%zu | flying_filtered=%u | speed=%u deg/s | crc_err=%lu",
        static_cast<unsigned long>(count), last_valid_pts_.load(), num_bins_,
        last_flying_removed_.load(), last_speed_dps_.load(),
        static_cast<unsigned long>(crc_errors_.load()));
  }
}

void Stl19pLifecycleNode::publish_diagnostics() {
  if (!diag_pub_ || !diag_pub_->is_activated()) {
    return;
  }

  const uint64_t scans_1s = scans_window_.exchange(0);
  const uint64_t bytes_1s = rx_bytes_window_.exchange(0);
  const uint64_t pkts = total_packets_.load();
  const uint64_t errs = crc_errors_.load();
  const double crc_err_pct = (pkts + errs > 0) ? (100.0 * static_cast<double>(errs) / static_cast<double>(pkts + errs)) : 0.0;
  const double rpm = static_cast<double>(last_speed_dps_.load()) / 6.0;

  diagnostic_msgs::msg::DiagnosticArray arr;
  arr.header.stamp = this->get_clock()->now();

  diagnostic_msgs::msg::DiagnosticStatus st;
  st.name = "stl19p_lidar_driver: hardware";
  st.hardware_id = port_;

  if (!connected_.load()) {
    st.level = diagnostic_msgs::msg::DiagnosticStatus::ERROR;
    st.message = "Disconnected";
  } else if (scans_1s < 7 || crc_err_pct > 1.0) {
    st.level = diagnostic_msgs::msg::DiagnosticStatus::WARN;
    st.message = "Degraded scan rate or CRC errors";
  } else {
    st.level = diagnostic_msgs::msg::DiagnosticStatus::OK;
    st.message = "Streaming nominal";
  }

  st.values.push_back(make_kv("scan_hz", std::to_string(scans_1s)));
  st.values.push_back(make_kv("motor_rpm", fmt_double(rpm, 1)));
  st.values.push_back(make_kv("rx_bytes_per_sec", std::to_string(bytes_1s)));
  st.values.push_back(make_kv("valid_points", std::to_string(last_valid_pts_.load())));
  st.values.push_back(make_kv("flying_pixels_filtered", std::to_string(last_flying_removed_.load())));
  st.values.push_back(make_kv("crc_error_pct", fmt_double(crc_err_pct, 4)));
  st.values.push_back(make_kv("reconnect_count", std::to_string(reconnect_count_.load())));
  arr.status.push_back(std::move(st));

  diag_pub_->publish(arr);
}

}  // namespace stl19p
