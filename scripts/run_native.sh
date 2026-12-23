#!/usr/bin/env bash
set -euo pipefail

WS_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$WS_ROOT"

export PATH="$HOME/.pixi/bin:$PATH"
export SLAM_WS_ROOT="$WS_ROOT"

DRIVER_MODE="${1:-cpp}"
if [ "$DRIVER_MODE" != "cpp" ] && [ "$DRIVER_MODE" != "py" ]; then
    echo "用法: ./scripts/run_native.sh [cpp|py]"
    exit 1
fi

# 1. 纯用户态安装 pixi（零 root、零后台守护进程）
if ! command -v pixi >/dev/null 2>&1; then
    echo ">>> 未检测到 pixi，正在安装到 ~/.pixi/bin ..."
    curl -fsSL https://pixi.sh/install.sh | bash
    export PATH="$HOME/.pixi/bin:$PATH"
fi

# 2. 自动检测 STL-19P 串口设备
DEV=$(ls /dev/ttyUSB* 2>/dev/null | head -n 1 || true)
if [ -z "$DEV" ]; then
    echo "错误：未检测到 /dev/ttyUSB*，请确认 STL-19P 已接入 ROCK 5B+"
    exit 1
fi
echo ">>> 检测到激光雷达串口: $DEV"

# 3. 检查串口权限
if [ ! -r "$DEV" ] || [ ! -w "$DEV" ]; then
    echo ">>> 当前用户对 $DEV 无读写权限，请执行："
    echo "    sudo chmod 666 $DEV"
    echo "    # 永久生效（重新登录后）：sudo usermod -aG dialout \$USER"
    exit 1
fi

# 4. 同步 Pixi 环境
echo ">>> 同步 Pixi ROS 2 Humble + C++17 工具链..."
pixi install

# 5. 编译 C++17 驱动功能包（增量编译，极快）
echo ">>> 编译 stl19p_lidar_driver (Release + Ninja)..."
pixi run build

# 6. 绕过 RoboStack Conda 二进制前缀替换导致内置 configuration_files 含空字符的 bug
CFG_SHARE="$WS_ROOT/install/stl19p_lidar_driver/share/stl19p_lidar_driver/config"
cp -n "$WS_ROOT/.pixi/envs/default/share/cartographer/configuration_files/"*.lua "$CFG_SHARE/" 2>/dev/null || true

# 7. 启动 SLAM + Foxglove Bridge
export LIDAR_PORT="$DEV"
echo ">>> 启动 STL-19P [$DRIVER_MODE 驱动] + Cartographer 2D SLAM + Foxglove (:8765) ..."
echo ">>> Foxglove Studio 连接地址: ws://192.168.1.70:8765"
if [ "$DRIVER_MODE" = "cpp" ]; then
    exec pixi run slam
else
    exec pixi run slam-py
fi
