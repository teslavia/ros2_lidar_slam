cmake_minimum_required(VERSION 3.16)
project(lidar_camera_fusion LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -O3)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

add_executable(lidar_camera_fusion_node
  src/v4l2_camera.cpp
  src/rknn_yolo.cpp
  src/fusion_node.cpp
)

target_include_directories(lidar_camera_fusion_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${OpenCV_INCLUDE_DIRS}
)

ament_target_dependencies(lidar_camera_fusion_node
  rclcpp
  geometry_msgs
  sensor_msgs
  tf2_ros
  visualization_msgs
)

target_link_libraries(lidar_camera_fusion_node
  ${OpenCV_LIBS}
)

# Link Rockchip RK3588 NPU runtime by absolute path (avoids Conda/system libstdc++ collision)
if(EXISTS "/usr/include/rknn_api.h" AND EXISTS "/usr/lib/librknnrt.so")
  message(STATUS "Found RK3588 RKNN runtime: /usr/lib/librknnrt.so -> enabling NPU YOLOv8")
  target_compile_definitions(lidar_camera_fusion_node PRIVATE HAVE_RKNN=1)
  target_link_libraries(lidar_camera_fusion_node /usr/lib/librknnrt.so)
else()
  message(WARNING "librknnrt.so not found -> building lidar_camera_fusion without NPU YOLO")
endif()

install(TARGETS lidar_camera_fusion_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
