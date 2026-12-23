#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "diagnostic_msgs/msg/diagnostic_array.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/lifecycle_node.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"

#include "stl19p_lidar_driver/ring_buffer.hpp"
#include "stl19p_lidar_driver/scan_filter.hpp"
#include "stl19p_lidar_driver/serial_epoll.hpp"
#include "stl19p_lidar_driver/stl19p_protocol.hpp"

namespace stl19p {

class Stl19pLifecycleNode : public rclcpp_lifecycle::LifecycleNode {
public:
  explicit Stl19pLifecycleNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
  ~Stl19pLifecycleNode() override;

  using CallbackReturn =
      rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;

  CallbackReturn on_configure(const rclcpp_lifecycle::State& prev_state) override;
  CallbackReturn on_activate(const rclcpp_lifecycle::State& prev_state) override;
  CallbackReturn on_deactivate(const rclcpp_lifecycle::State& prev_state) override;
  CallbackReturn on_cleanup(const rclcpp_lifecycle::State& prev_state) override;
  CallbackReturn on_shutdown(const rclcpp_lifecycle::State& prev_state) override;

private:
  void reader_loop();
  void process_ring_buffer();
  void publish_scan();
  void publish_diagnostics();
  void reset_scan_buffers();

  // Parameters
  std::string port_;
  std::string frame_id_;
  std::size_t num_bins_{500};
  FilterConfig filter_cfg_{};

  // ROS interfaces
  rclcpp_lifecycle::LifecyclePublisher<sensor_msgs::msg::LaserScan>::SharedPtr scan_pub_;
  rclcpp_lifecycle::LifecyclePublisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diag_pub_;
  rclcpp::TimerBase::SharedPtr diag_timer_;

  // Serial & parser state (owned by reader thread)
  SerialEpoll serial_;
  ByteRingBuffer<16384> ring_;
  std::vector<float> ranges_;
  std::vector<float> intensities_;
  double last_angle_deg_{-1.0};
  double ema_scan_period_sec_{0.100};
  std::chrono::steady_clock::time_point last_scan_steady_{};
  bool has_prev_scan_{false};

  // Thread lifecycle
  std::atomic<bool> running_{false};
  std::thread reader_thread_;

  // Thread-safe telemetry counters for /diagnostics
  std::atomic<bool> connected_{false};
  std::atomic<uint64_t> total_packets_{0};
  std::atomic<uint64_t> crc_errors_{0};
  std::atomic<uint64_t> total_scans_{0};
  std::atomic<uint64_t> reconnect_count_{0};
  std::atomic<uint64_t> rx_bytes_window_{0};
  std::atomic<uint64_t> scans_window_{0};
  std::atomic<uint32_t> last_speed_dps_{0};
  std::atomic<uint32_t> last_valid_pts_{0};
  std::atomic<uint32_t> last_flying_removed_{0};
};

}  // namespace stl19p
