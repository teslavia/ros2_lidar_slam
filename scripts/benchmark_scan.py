#!/usr/bin/env python3
"""
自动化压测脚本：统计 /scan 实际发布频率、帧间时间抖动 (P50/P95/P99)、有效点率，
并读取 Linux /proc 采样驱动进程的真实 CPU% 与常驻内存 RSS (MB)。
用法：在 SLAM 运行时另开终端执行 `pixi run bench`
"""
import math
import os
import statistics
import subprocess
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import LaserScan


def find_driver_pid():
    for pattern in ("stl19p_driver_node", "stl19p_py_baseline.py"):
        out = subprocess.run(
            ["pgrep", "-f", pattern], capture_output=True, text=True
        ).stdout.strip()
        if out:
            pid = int(out.splitlines()[0])
            return pid, pattern
    return None, "unknown"


def read_proc_cpu_ticks(pid: int) -> int:
    with open(f"/proc/{pid}/stat", "r") as f:
        fields = f.read().split()
    return int(fields[13]) + int(fields[14])  # utime + stime


def read_proc_rss_mb(pid: int) -> float:
    with open(f"/proc/{pid}/status", "r") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


class ScanBenchmark(Node):
    def __init__(self, duration_sec: float = 15.0):
        super().__init__("stl19p_benchmark")
        self.duration_sec = duration_sec
        self.dts_ms = []
        self.valid_ratios = []
        self.last_t = None
        self.t0 = time.monotonic()

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.create_subscription(LaserScan, "/scan", self.cb, qos)

    def cb(self, msg: LaserScan):
        now = time.monotonic()
        if self.last_t is not None:
            self.dts_ms.append((now - self.last_t) * 1000.0)
        self.last_t = now
        if msg.ranges:
            valid = sum(1 for r in msg.ranges if math.isfinite(r))
            self.valid_ratios.append(100.0 * valid / len(msg.ranges))


def main():
    duration = 15.0
    pid, proc_name = find_driver_pid()
    clk_tck = os.sysconf(os.sysconf_names["SC_CLK_TCK"])

    rclpy.init()
    node = ScanBenchmark(duration)
    print(f">>> 开始压测 {duration:.0f}s | 监控驱动进程: {proc_name} (PID={pid})")

    ticks_start = read_proc_cpu_ticks(pid) if pid else 0
    wall_start = time.monotonic()

    try:
        while rclpy.ok() and (time.monotonic() - wall_start) < duration:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass

    wall_elapsed = time.monotonic() - wall_start
    ticks_end = read_proc_cpu_ticks(pid) if pid else 0
    rss_mb = read_proc_rss_mb(pid) if pid else 0.0
    cpu_pct = (
        100.0 * ((ticks_end - ticks_start) / clk_tck) / wall_elapsed
        if pid and wall_elapsed > 0
        else 0.0
    )

    if len(node.dts_ms) < 5:
        print("错误：未收到足够 /scan 数据，请确认 SLAM 正在运行。")
    else:
        dts = sorted(node.dts_ms)
        n = len(dts)
        mean_dt = statistics.mean(dts)
        hz = 1000.0 / mean_dt
        p50 = dts[int(n * 0.50)]
        p95 = dts[min(n - 1, int(n * 0.95))]
        p99 = dts[min(n - 1, int(n * 0.99))]
        jit_std = statistics.stdev(dts)
        valid_avg = statistics.mean(node.valid_ratios)

        print("\n========== STL-19P Driver Benchmark ==========")
        print(f"Driver Process : {proc_name} (PID={pid})")
        print(f"Samples        : {n} scans ({wall_elapsed:.1f}s)")
        print(f"Scan Rate      : {hz:.2f} Hz (mean dt={mean_dt:.2f} ms, std={jit_std:.2f} ms)")
        print(f"Inter-Scan dt  : P50={p50:.2f} ms | P95={p95:.2f} ms | P99={p99:.2f} ms")
        print(f"Valid Points   : {valid_avg:.1f}%")
        print(f"Driver CPU     : {cpu_pct:.2f}% (single-core equiv)")
        print(f"Driver Memory  : {rss_mb:.1f} MB RSS")
        print("==============================================")

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
