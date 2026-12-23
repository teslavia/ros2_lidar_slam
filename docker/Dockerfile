FROM ros:humble-ros-base

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ninja-build \
    libopencv-dev \
    python3-colcon-common-extensions \
    ros-humble-rclcpp-lifecycle \
    ros-humble-diagnostic-msgs \
    ros-humble-visualization-msgs \
    ros-humble-cartographer-ros \
    ros-humble-foxglove-bridge \
    ros-humble-tf2-ros \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /ws
COPY src /ws/src
COPY scripts/stl19p_py_baseline.py /ws/scripts/stl19p_py_baseline.py

RUN bash -c "source /opt/ros/humble/setup.bash && \
    colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release -G Ninja"

ENV SLAM_WS_ROOT=/ws
ENV LIDAR_PORT=/dev/lidar

CMD ["bash", "-c", "source /opt/ros/humble/setup.bash && source /ws/install/setup.bash && ros2 launch stl19p_lidar_driver slam.launch.py driver:=cpp"]
