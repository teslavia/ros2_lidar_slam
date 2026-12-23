#!/usr/bin/env bash
set -euo pipefail

WS_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$WS_ROOT"

if ! command -v docker >/dev/null 2>&1; then
  echo "未检测到 Docker，请先安装 Docker 或改用无 Docker 原生方案 ./scripts/run_native.sh"
  exit 1
fi

LIDAR_DEV="${1:-}"
if [ -z "$LIDAR_DEV" ]; then
  LIDAR_DEV=$(ls /dev/ttyUSB* 2>/dev/null | head -n 1 || true)
fi

if [ -z "$LIDAR_DEV" ] || [ ! -e "$LIDAR_DEV" ]; then
  echo "未找到 /dev/ttyUSB* 设备！请确认 STL-19P 已接入 USB。"
  exit 1
fi

echo ">>> 使用雷达串口: $LIDAR_DEV"
docker build -f docker/Dockerfile -t rock5b-stl19p-slam .

echo ">>> 启动 Docker SLAM！Foxglove Studio 连接 ws://192.168.1.70:8765"
exec docker run --rm -it \
  --net=host \
  --device="$LIDAR_DEV:/dev/lidar" \
  rock5b-stl19p-slam
