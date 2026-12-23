import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    driver_share = get_package_share_directory("stl19p_lidar_driver")
    cfg_dir = os.path.join(driver_share, "config")
    driver_yaml = os.path.join(cfg_dir, "stl19p_driver.yaml")

    perc_share = get_package_share_directory("lidar_perception")
    perc_yaml = os.path.join(perc_share, "config", "perception.yaml")

    fusion_share = get_package_share_directory("lidar_camera_fusion")
    fusion_yaml = os.path.join(fusion_share, "config", "fusion.yaml")

    ws_root = os.environ.get("SLAM_WS_ROOT", os.getcwd())
    py_baseline = os.path.join(ws_root, "scripts", "stl19p_py_baseline.py")

    driver_arg = DeclareLaunchArgument(
        "driver",
        default_value="cpp",
        description="Driver backend: 'cpp' (C++17 Lifecycle) or 'py' (Python baseline)",
    )
    perc_arg = DeclareLaunchArgument(
        "enable_perception",
        default_value="true",
        description="Enable C++17 ABD clustering + Hungarian CV-KF dynamic obstacle tracker",
    )
    fusion_arg = DeclareLaunchArgument(
        "enable_fusion",
        default_value="true",
        description="Enable C++17 V4L2 IMX219 + 2D LiDAR extrinsic projection fusion",
    )

    driver_mode = LaunchConfiguration("driver")
    enable_perception = LaunchConfiguration("enable_perception")
    enable_fusion = LaunchConfiguration("enable_fusion")

    return LaunchDescription([
        driver_arg,
        perc_arg,
        fusion_arg,
        # 1a. 工业级 C++17 Lifecycle 激光雷达驱动 (/scan + /diagnostics)
        Node(
            package="stl19p_lidar_driver",
            executable="stl19p_driver_node",
            name="stl19p_lidar_driver",
            output="screen",
            parameters=[driver_yaml],
            condition=IfCondition(PythonExpression(["'", driver_mode, "' == 'cpp'"])),
        ),
        # 1b. Python 基线驱动 (仅用于性能对比压测)
        ExecuteProcess(
            cmd=[sys.executable, py_baseline],
            output="screen",
            condition=IfCondition(PythonExpression(["'", driver_mode, "' == 'py'"])),
        ),
        # 2. 静态坐标变换 base_link -> laser（laser -> camera_optical_frame 由 lidar_camera_fusion_node 按外参实时广播）
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="base_to_laser_tf",
            arguments=[
                "--x", "0", "--y", "0", "--z", "0",
                "--roll", "0", "--pitch", "0", "--yaw", "0",
                "--frame-id", "base_link", "--child-frame-id", "laser",
            ],
        ),
        # 3. Google Cartographer 2D 纯激光 SLAM
        Node(
            package="cartographer_ros",
            executable="cartographer_node",
            name="cartographer_node",
            output="screen",
            arguments=[
                "-configuration_directory", cfg_dir,
                "-configuration_basename", "cartographer_2d.lua",
            ],
        ),
        # 4. 2D 占据栅格地图 (/map, 5cm 分辨率)
        Node(
            package="cartographer_ros",
            executable="cartographer_occupancy_grid_node",
            name="occupancy_grid_node",
            arguments=["-resolution", "0.05", "-publish_period_sec", "0.5"],
        ),
        # 5. 动态障碍物聚类、卡尔曼跟踪与 TTC 碰撞预警 (/perception/markers)
        Node(
            package="lidar_perception",
            executable="lidar_perception_node",
            name="lidar_perception_node",
            output="screen",
            parameters=[perc_yaml],
            condition=IfCondition(enable_perception),
        ),
        # 6. IMX219 原生 V4L2 采集 + 2D LiDAR 视觉测距融合 (/fusion/image_overlay/compressed)
        Node(
            package="lidar_camera_fusion",
            executable="lidar_camera_fusion_node",
            name="lidar_camera_fusion_node",
            output="screen",
            parameters=[fusion_yaml],
            condition=IfCondition(enable_fusion),
        ),
        # 7. Foxglove WebSocket 桥接 (:8765)
        Node(
            package="foxglove_bridge",
            executable="foxglove_bridge",
            name="foxglove_bridge",
            output="screen",
            parameters=[{"port": 8765, "address": "0.0.0.0"}],
        ),
    ])
