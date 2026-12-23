# ROCK 5B+ RK3588 多传感器融合 ROS 2 2D SLAM 与 NPU 语义感知平台

> **Platform**: RK3588 ROCK 5B+ (`arm64`) · **ROS 2**: Humble · **Language**: C++17 · **NPU**: RKNN v2.3.2 INT8 · **Deploy**: Pixi Native / Docker

面向嵌入式机器人与边缘视觉场景的 **全栈 C++17 ROS 2 Humble** 工程，基于 **RK3588 (ROCK 5B+, Debian 12 aarch64)**、**LDROBOT STL-19P (D500) 2D 激光雷达** 与 **IMX219 MIPI CSI 摄像头**，在单板端实现：

- 工业级低开销 2D 激光雷达驱动（`epoll` + 零堆分配环形缓冲 + `rclcpp_lifecycle` + `/diagnostics`）
- 实时 2D Cartographer 激光 SLAM 建图与闭环检测
- 动态障碍物自适应聚类、匈牙利关联、4D 卡尔曼跟踪与 CPA 碰撞时间（TTC）预警
- RK3588 NPU YOLOv8s INT8 语义检测 + 激光精确测距 + 动态轨迹级联融合 + 3D 语义标注
- **无 Docker 纯用户态 Pixi 原生部署**（零 root、零后台守护进程）与 **Docker 容器迁移部署**双方案

## 系统架构

```mermaid
flowchart LR
    subgraph Sensors["硬件传感器 (ROCK 5B+)"]
        L["STL-19P LiDAR<br/>/dev/ttyUSB0 230400bps<br/>10Hz / 5000 pts/s"]
        C["IMX219 MIPI CSI<br/>/dev/video11 rkisp_mainpath<br/>640x480 NV12 MPLANE"]
    end

    subgraph Driver["包 1: stl19p_lidar_driver (C++17 Lifecycle)"]
        D1["epoll 非阻塞串口 + 16KB 零堆 RingBuffer<br/>0x4D CRC8 + 强度门控 + 飞点滤波 + EMA 保护带"]
    end

    subgraph SLAM["Cartographer 2D SLAM"]
        S1["cartographer_node<br/>+ occupancy_grid_node (5cm)"]
    end

    subgraph Perc["包 2: lidar_perception (C++17)"]
        P1["ABD 自适应断点聚类 (360°回绕)<br/>O(N³) 匈牙利匹配 + 4D CV-KF + CPA TTC"]
    end

    subgraph Fusion["包 3: lidar_camera_fusion (C++17 双线程 + RK3588 NPU)"]
        F1["采集线程 (Producer)<br/>V4L2 MMAP + 旧帧排空<br/>内核单调硬件时间戳 (HW)"]
        F2["推理融合线程 (Consumer)<br/>RKNN YOLOv8s INT8 + score_sum 剪枝<br/>25%前景激光测距 + CV-KF 轨迹级联"]
        F1 --> F2
    end

    subgraph Viz["可视化与监控"]
        V1["foxglove_bridge (:8765)<br/>Foxglove Studio 2D/3D"]
    end

    L --> D1
    D1 -->|"/scan"| S1
    D1 -->|"/scan"| P1
    D1 -->|"/scan"| F2
    D1 -->|"/diagnostics (1Hz)"| V1
    S1 -->|"/map & TF"| V1
    P1 -->|"/perception/markers"| F2
    P1 -->|"/perception/markers"| V1
    C --> F1
    F2 -->|"/fusion/image_overlay/compressed<br/>/fusion/semantic_markers<br/>TF: laser->camera_optical_frame"| V1
```

## 硬件与运行环境

| 组件 | 实机验证配置 |
| :--- | :--- |
| 计算平台 | Radxa ROCK 5B+（RK3588，aarch64，Debian 12 Bookworm，Linux `6.1.84-9-rk2410`） |
| 2D 激光雷达 | LDROBOT STL-19P (D500)，USB-UART `/dev/ttyUSB0` @ `230400 bps`，`10 Hz` / `5000 pts/s` |
| 摄像头 | IMX219 MIPI CSI，经 RKISP `rkisp_mainpath`（`/dev/video11`）输出 `640×480` NV12 MPLANE |
| NPU 运行时与模型 | `librknnrt.so v2.3.2`（`RKNN_NPU_CORE_AUTO`），`yolov8s-640-640.rknn`（INT8，9 输出头） |
| ROS 2 工具链 | ROS 2 Humble（通过 Pixi + RoboStack 纯用户态管理，Release + Ninja 编译） |

## 核心工程特性

### 1. 工业级激光雷达驱动（`stl19p_lidar_driver`）
- **低开销确定性 I/O**：基于 Linux `epoll` 非阻塞串口读取与 **16 KB 零堆分配环形缓冲区**，避免高频扫描时的动态内存抖动；内建 USB 热拔插自动重连与 2 s 静默看门狗。
- **协议完整性与点云净化**：严格执行官方 `0x4D` 多项式 CRC8 校验；内置信号强度门控（`min_intensity`）与边缘飞点/拖尾滤波（`flying_pixel_jump_m`）。
- **SLAM 时间戳防重叠**：采用 EMA 平滑扫描周期保护带计算 `time_increment`，消除 Cartographer 高频扫描下的时间戳倒退/重叠告警。
- **可运维架构**：完整实现 `rclcpp_lifecycle::LifecycleNode` 状态机与 1 Hz `/diagnostics` 健康上报（帧率、转速、吞吐率、CRC 误码统计）。

### 2. 动态障碍物感知与预警（`lidar_perception`）
- **ABD 自适应断点聚类**：实现 Borges & Aldon 自适应断点算法，原生处理 360° 扫描首尾回绕与高反光柱体（`reflective_intensity_thresh`）识别。
- **多目标跟踪与碰撞预警**：手写 $O(N^3)$ Kuhn-Munkres 匈牙利全局最优关联 + 4D 匀速卡尔曼滤波（CV-KF）状态估计，基于最近点接近法（CPA）实时计算碰撞时间（TTC），输出 `0.50 m` 红色危险区与 `1.20 m` 琥珀预警区可视化。

### 3. RK3588 NPU 视觉-激光级联融合（`lidar_camera_fusion`）
- **采集与推理双线程解耦**：生产者线程基于 V4L2 `MMAP`（自动探测 `rkisp_mainpath`）执行非阻塞旧帧排空，并将内核 `V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC` 硬件单调时间戳换算为 ROS `SystemTime`；消费者线程专职 NPU 推理与融合，彻底消除队列积压。
- **INT8 原生解码 + `score_sum` O(1) 剪枝**：直接解析 `librknnrt.so` `want_float=0` INT8 输出张量（省去每帧 ~4.87 MB CPU 浮点反量化与拷贝开销），并利用 9 输出模型的 `score_sum` 分支对低置信度特征网格 O(1) 跳过，后处理压至 `~0.10 ms`。
- **三级级联融合与实时 TF 同步**：
  1. 3D 欧拉外参 + Brown-Conrady 畸变模型将 2D 激光点投影至图像平面；
  2. 对每个 YOLO 检测框取 **25 分位前景激光深度**，抑制背景墙面穿透造成的测距漂移；
  3. 与 `/perception/markers` 卡尔曼动态轨迹做 2D 空间关联，合并输出 `class conf% | dist | #ID v=... TTC=...`，并由节点作为唯一权威源实时广播 `laser -> camera_optical_frame` TF 及 3D 语义柱体/标签（`/fusion/semantic_markers`）。

## 实测性能数据（RK3588 ROCK 5B+）

### 1. STL-19P 激光雷达驱动对比（15 s / 149 圈实机压测）

| 指标 | Python 基线 (`termios`) | C++17 工业级驱动 (`epoll` + RingBuffer + Lifecycle) | 优化幅度 |
| :--- | :--- | :--- | :--- |
| 单核等效 CPU 占用 | `12.59%` | **`1.46%`** | **降低 88.4%（8.6×）** |
| 常驻内存（RSS） | `60.8 MB` | **`26.2 MB`** | **降低 56.9%（-34.6 MB）** |
| 扫描频率 / 转速 | `9.96 Hz` (`mean 100.44 ms`) | **`9.96 Hz` (`595.5 RPM`, `mean 100.41 ms`)** | 满速 `19,584 B/s` |
| 帧间延迟 P50 / P95 / P99 | `100.92 / 102.30 / 103.51 ms` | **`101.00 / 102.25 / 102.80 ms`** | **P99 抖动收窄 0.71 ms** |
| 串口 CRC8 误码率 | — | **`0.0000%`** | 零丢包 |

### 2. RK3588 NPU 视觉-激光融合与并发 SLAM（5,610 连续帧 / 2,800 圈实机压测）

| 指标 | 优化前（单线程 + `want_float=1` + CPU 墙钟） | 优化后（双线程 + INT8 `score_sum` 剪枝 + V4L2 硬件时间戳） |
| :--- | :--- | :--- |
| NPU 模型与运行时 | `librknnrt.so v2.3.2` / `yolov8s-640-640.rknn` | 同左（`outputs=9, layout=0, fast_int8_prune=ON`） |
| 纯 NPU 推理耗时 | `29.7–34.0 ms`（均值 `~31.5 ms`） | **`28.5–33.3 ms`**（稳态 `~29.7 ms`，单峰 `34.1 ms`） |
| INT8 后处理耗时 | 全张量 ~4.87 MB CPU 反量化拷贝 | **`0.04–0.21 ms`**（均值 `~0.10 ms`） |
| 相机-雷达同步误差 | `0.7–101.9 ms`（频繁 70–101.9 ms 尖峰） | **`0.0–53.7 ms (HW)`**（贴合 10Hz 雷达 50 ms 理论半周期上限） |
| 端到端帧率 / 延迟 | `19.4 FPS`（无端到端硬件延迟统计） | **`19.3–19.6 FPS`**（均值 `19.4 FPS`），`e2e 77.9–84.4 ms`，`ovw=1` 零积压 |
| 并发 2D SLAM 实时性 | `9.96–9.97 Hz`（800 圈 0 错帧） | **`9.96 Hz (100.00% real time)`**，**2,800 圈 `crc_err=0`**，回环 `87.5%–89.9%` |

## 目录结构

```text
ros2_lidar_slam/
├── README.md
├── .gitignore
├── pixi.toml                                   # 无 Docker 原生 ROS 2 Humble + C++17 工具链
├── docker/
│   ├── Dockerfile                              # Docker 迁移镜像（自动编译 3 个 C++17 包）
│   └── run_docker.sh                           # Docker 一键启动
├── scripts/
│   ├── run_native.sh                           # Pixi 原生一键编译 & 启动（默认 cpp，可选 py）
│   ├── stl19p_py_baseline.py                   # Python 驱动基线（用于 CPU/抖动对比压测）
│   └── benchmark_scan.py                       # /scan 频率、P50/P95/P99 抖动与 CPU/RSS 压测
└── src/
    ├── stl19p_lidar_driver/                    # 包 1：C++17 Lifecycle 激光雷达驱动 + Cartographer 启动编排
    │   ├── include/stl19p_lidar_driver/
    │   │   ├── ring_buffer.hpp                 # 零堆分配 16KB 环形缓冲区
    │   │   ├── stl19p_protocol.hpp             # 47B 帧解析 + 官方 0x4D CRC8
    │   │   ├── serial_epoll.hpp                # Linux epoll 非阻塞串口 + 热拔插检测
    │   │   ├── scan_filter.hpp                 # 强度门控 + 边缘飞点/拖尾滤波
    │   │   └── stl19p_lifecycle_node.hpp       # rclcpp_lifecycle 节点 + 1Hz /diagnostics
    │   ├── src/{main.cpp,serial_epoll.cpp,stl19p_lifecycle_node.cpp}
    │   ├── config/{stl19p_driver.yaml,cartographer_2d.lua}
    │   └── launch/slam.launch.py
    ├── lidar_perception/                       # 包 2：C++17 动态障碍物聚类、跟踪与 TTC 预警
    │   ├── include/lidar_perception/
    │   │   ├── abd_cluster.hpp                 # Borges & Aldon ABD 自适应断点聚类（含 360° 回绕与高反检测）
    │   │   └── kalman_tracker.hpp              # O(N³) 匈牙利匹配 + 4D CV-KF + CPA 碰撞时间 (TTC)
    │   ├── src/perception_node.cpp             # 发布 /perception/markers
    │   └── config/perception.yaml
    └── lidar_camera_fusion/                    # 包 3：C++17 V4L2 + RK3588 NPU YOLOv8s + 激光测距/跟踪级联融合
        ├── include/lidar_camera_fusion/
        │   ├── v4l2_camera.hpp                 # V4L2 MMAP MPLANE NV12 + 内核单调硬件时间戳 + 旧帧排空
        │   ├── rknn_yolo.hpp                   # RK3588 NPU librknnrt.so INT8 原生解码 + score_sum 剪枝
        │   ├── projector.hpp                   # 3D 欧拉外参 + Brown-Conrady 畸变 + 针孔投影
        │   └── coco_labels.hpp                 # 80 类 COCO 标签与配色
        ├── src/{v4l2_camera.cpp,rknn_yolo.cpp,fusion_node.cpp}
        └── config/fusion.yaml
```

## ROS 2 接口与坐标系

### 话题列表

| 话题 | 消息类型 | 发布节点 | 说明 |
| :--- | :--- | :--- | :--- |
| `/scan` | `sensor_msgs/msg/LaserScan` | `stl19p_lidar_driver` | 10 Hz 滤波后 2D 激光扫描（`frame_id: laser`） |
| `/diagnostics` | `diagnostic_msgs/msg/DiagnosticArray` | `stl19p_lidar_driver` | 1 Hz 驱动健康状态（RPM、频率、字节率、CRC 误码） |
| `/map` | `nav_msgs/msg/OccupancyGrid` | `occupancy_grid_node` | 5 cm 分辨率 2D 占据栅格地图 |
| `/perception/markers` | `visualization_msgs/msg/MarkerArray` | `lidar_perception_node` | 障碍物柱体、速度矢量、0.5m/1.2m 安全区、TTC 文本标签 |
| `/fusion/image_overlay/compressed` | `sensor_msgs/msg/CompressedImage` | `lidar_camera_fusion_node` | 叠加激光点、YOLO 检测框、前景深度与轨迹速度的 JPEG 融合流 |
| `/fusion/camera_info` | `sensor_msgs/msg/CameraInfo` | `lidar_camera_fusion_node` | 相机内参（供 Foxglove 3D 图像面板投影） |
| `/fusion/semantic_markers` | `visualization_msgs/msg/MarkerArray` | `lidar_camera_fusion_node` | 3D 语义柱体与类别/测距标注 |

### TF 坐标系树

```text
map ──▶ odom ──▶ base_link ──▶ laser ──▶ camera_optical_frame
 │        │           │          │
 └────────┴───────────┘          └─ 由 lidar_camera_fusion_node 按实时外参广播
   Cartographer 2D SLAM             （支持 ros2 param set 在线热更新）
```

## 快速开始

### 1. 宿主机设备权限准备（ROCK 5B+）

首次运行前确保当前用户拥有串口、摄像头与 NPU 渲染节点读写权限（重新登录后永久生效）：

```bash
sudo usermod -aG dialout,video,render $USER
```

确认 RKNN 运行时与模型就位：

```bash
ls -l /usr/lib/librknnrt.so /usr/include/rknn_api.h /opt/neuro-pipeline/models/yolov8s-640-640.rknn
```

> 如需使用其他 YOLOv8 RKNN 模型路径，修改 `src/lidar_camera_fusion/config/fusion.yaml` 中的 `rknn_model_path` 即可。

### 2. 无 Docker 原生 Pixi 一键编译与启动（推荐）

```bash
# 默认启动全栈：C++17 驱动 + Cartographer SLAM + 动态跟踪 + RK3588 NPU 视觉融合 + Foxglove (:8765)
./scripts/run_native.sh

# 仅切换 Python 基线驱动（用于性能对比）
./scripts/run_native.sh py
```

按需开关单个功能包（例如仅运行纯激光 SLAM）：

```bash
pixi run bash -c 'source install/setup.bash && ros2 launch stl19p_lidar_driver slam.launch.py driver:=cpp enable_perception:=true enable_fusion:=false'
```

### 3. 运行期在线外参标定

`lidar_camera_fusion_node` 支持在运行期通过 ROS 2 动态参数热调激光到相机的 6-DoF 外参，调整后 **图像投影与 `laser -> camera_optical_frame` TF 树即时同步更新**，无需重启节点：

```bash
pixi run bash -c 'source install/setup.bash && ros2 param set /lidar_camera_fusion_node ext_pitch_deg 15.0'
pixi run bash -c 'source install/setup.bash && ros2 param set /lidar_camera_fusion_node ext_yaw_deg 0.0'
pixi run bash -c 'source install/setup.bash && ros2 param set /lidar_camera_fusion_node ext_tz_m 0.05'
```

标定完成后将最终数值写回 `src/lidar_camera_fusion/config/fusion.yaml` 持久化。

### 4. 定量性能压测

在全栈或驱动运行期间，新开终端执行 15 秒 `/scan` 频率、P50/P95/P99 帧间抖动与 CPU/RSS 压测：

```bash
pixi run bench
```

### 5. Foxglove Studio 可视化

1. 打开 Foxglove Studio，选择 **Open connection → Foxglove WebSocket**，连接 `ws://<ROCK5B_IP>:8765`。
2. 推荐分屏布局：
   - **左侧 Image 面板**：订阅 `/fusion/image_overlay/compressed`（查看 NPU 语义框 + 前景激光深度 + 轨迹速度/TTC）。
   - **右侧 3D 面板**：勾选 `/map`、`/scan`、`/perception/markers`、`/fusion/semantic_markers` 及 `TF`。

### 6. Docker 迁移部署

如需在无 Pixi 环境的其他 arm64 主机快速迁移部署：

```bash
./docker/run_docker.sh
```

## 常见问题排查

- **找不到 `/dev/ttyUSB*` 或权限拒绝**：检查 USB-UART 连接，执行 `sudo chmod 666 /dev/ttyUSB0` 或将用户加入 `dialout` 组。
- **摄像头设备节点编号漂移**：`fusion.yaml` 默认 `video_device: "auto"`，驱动会自动遍历 `/sys/class/video4linux/video*/name` 锁定 `rkisp_mainpath`（无需硬编码 `/dev/video11`）。
- **RoboStack Cartographer 内置 `.lua` 路径异常**：`scripts/run_native.sh` 已内置绕过逻辑，会自动将 `.pixi` 环境下的默认 `.lua` 配置复制到 `install/stl19p_lidar_driver/share/stl19p_lidar_driver/config/`。
