#include <memory>

#include "lifecycle_msgs/msg/transition.hpp"
#include "rclcpp/rclcpp.hpp"

#include "stl19p_lidar_driver/stl19p_lifecycle_node.hpp"

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);

  auto node = std::make_shared<stl19p::Stl19pLifecycleNode>();
  // Auto-transition Unconfigured -> Inactive -> Active for immediate bringup
  // while still supporting runtime `ros2 lifecycle set /stl19p_lidar_driver ...`
  node->trigger_transition(lifecycle_msgs::msg::Transition::TRANSITION_CONFIGURE);
  node->trigger_transition(lifecycle_msgs::msg::Transition::TRANSITION_ACTIVATE);

  rclcpp::spin(node->get_node_base_interface());
  rclcpp::shutdown();
  return 0;
}
