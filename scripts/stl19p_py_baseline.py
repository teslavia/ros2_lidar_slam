#!/usr/bin/env python3
"""
LDROBOT STL-19P (D500) 轻量化 ROS 2 驱动节点 (零 pyserial 依赖，纯 termios + CRC8)
发布: /scan (sensor_msgs/msg/LaserScan, 10Hz, frame_id='laser')
"""
import math
import os
import select
import struct
import termios
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import LaserScan

CRC_TABLE = [
    0x00, 0x4D, 0x9A, 0xD7, 0x79, 0x34, 0xE3, 0xAE, 0xF2, 0xBF, 0x68, 0x25, 0x8B, 0xC6, 0x11, 0x5C,
    0xA9, 0xE4, 0x33, 0x7E, 0xD0, 0x9D, 0x4A, 0x07, 0x5B, 0x16, 0xC1, 0x8C, 0x22, 0x6F, 0xB8, 0xF5,
    0x1F, 0x52, 0x85, 0xC8, 0x66, 0x2B, 0xFC, 0xB1, 0xED, 0xA0, 0x77, 0x3A, 0x94, 0xD9, 0x0E, 0x43,
    0xB6, 0xFB, 0x2C, 0x61, 0xCF, 0x82, 0x55, 0x18, 0x44, 0x09, 0xDE, 0x93, 0x3D, 0x70, 0xA7, 0xEA,
    0x3E, 0x73, 0xA4, 0xE9, 0x47, 0x0A, 0xDD, 0x90, 0xCC, 0x81, 0x56, 0x1B, 0xB5, 0xF8, 0x2F, 0x62,
    0x97, 0xDA, 0x0D, 0x40, 0xEE, 0xA3, 0x74, 0x39, 0x65, 0x28, 0xFF, 0xB2, 0x1C, 0x51, 0x86, 0xCB,
    0x21, 0x6C, 0xBB, 0xF6, 0x58, 0x15, 0xC2, 0x8F, 0xD3, 0x9E, 0x49, 0x04, 0xAA, 0xE7, 0x30, 0x7D,
    0x88, 0xC5, 0x12, 0x5F, 0xF1, 0xBC, 0x6B, 0x26, 0x7A, 0x37, 0xE0, 0xAD, 0x03, 0x4E, 0x99, 0xD4,
    0x7C, 0x31, 0xE6, 0xAB, 0x05, 0x48, 0x9F, 0xD2, 0x8E, 0xC3, 0x14, 0x59, 0xF7, 0xBA, 0x6D, 0x20,
    0xD5, 0x98, 0x4F, 0x02, 0xAC, 0xE1, 0x36, 0x7B, 0x27, 0x6A, 0xBD, 0xF0, 0x5E, 0x13, 0xC4, 0x89,
    0x63, 0x2E, 0xF9, 0xB4, 0x1A, 0x57, 0x80, 0xCD, 0x91, 0xDC, 0x0B, 0x46, 0xE8, 0xA5, 0x72, 0x3F,
    0xCA, 0x87, 0x50, 0x1D, 0xB3, 0xFE, 0x29, 0x64, 0x38, 0x75, 0xA2, 0xEF, 0x41, 0x0C, 0xDB, 0x96,
    0x42, 0x0F, 0xD8, 0x95, 0x3B, 0x76, 0xA1, 0xEC, 0xB0, 0xFD, 0x2A, 0x67, 0xC9, 0x84, 0x53, 0x1E,
    0xEB, 0xA6, 0x71, 0x3C, 0x92, 0xDF, 0x08, 0x45, 0x19, 0x54, 0x83, 0xCE, 0x60, 0x2D, 0xFA, 0xB7,
    0x5D, 0x10, 0xC7, 0x8A, 0x24, 0x69, 0xBE, 0xF3, 0xAF, 0xE2, 0x35, 0x78, 0xD6, 0x9B, 0x4C, 0x01,
    0xF4, 0xB9, 0x6E, 0x23, 0x8D, 0xC0, 0x17, 0x5A, 0x06, 0x4B, 0x9C, 0xD1, 0x7F, 0x32, 0xE5, 0xA8,
]

NUM_BINS = 500  # 5000点/秒 ÷ 10Hz = 500 点/圈


def calc_crc8(data: bytes) -> int:
    crc = 0
    for b in data:
        crc = CRC_TABLE[(crc ^ b) & 0xFF]
    return crc


def open_serial_230400(port: str) -> int:
    fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    attrs = termios.tcgetattr(fd)
    attrs[0] = 0
    attrs[1] = 0
    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    attrs[3] = 0
    attrs[4] = termios.B230400
    attrs[5] = termios.B230400
    attrs[6][termios.VMIN] = 0
    attrs[6][termios.VTIME] = 1
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    termios.tcflush(fd, termios.TCIOFLUSH)
    return fd


class Stl19pNode(Node):
    def __init__(self):
        super().__init__("stl19p_lidar")
        default_port = os.environ.get("LIDAR_PORT", "/dev/lidar")
        self.declare_parameter("port", default_port)
        self.declare_parameter("frame_id", "laser")
        port = self.get_parameter("port").value
        self.frame_id = self.get_parameter("frame_id").value

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        self.pub = self.create_publisher(LaserScan, "/scan", qos)
        self.fd = open_serial_230400(port)
        self.get_logger().info(f"STL-19P opened on {port} @ 230400 bps -> publishing /scan")

        self.buf = bytearray()
        self.ranges = [float("inf")] * NUM_BINS
        self.intensities = [0.0] * NUM_BINS
        self.last_angle = -1.0
        self.scan_count = 0

    def publish_scan(self):
        msg = LaserScan()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        msg.angle_min = 0.0
        msg.angle_max = 2.0 * math.pi * (NUM_BINS - 1) / NUM_BINS
        msg.angle_increment = 2.0 * math.pi / NUM_BINS
        msg.scan_time = 0.1
        msg.time_increment = 0.1 / NUM_BINS
        msg.range_min = 0.05
        msg.range_max = 12.0
        msg.ranges = self.ranges
        msg.intensities = self.intensities
        self.pub.publish(msg)

        self.ranges = [float("inf")] * NUM_BINS
        self.intensities = [0.0] * NUM_BINS
        self.scan_count += 1
        if self.scan_count % 50 == 0:
            self.get_logger().info(f"Published {self.scan_count} full 360° scans")

    def spin_loop(self):
        try:
            while rclpy.ok():
                r, _, _ = select.select([self.fd], [], [], 0.05)
                if r:
                    try:
                        chunk = os.read(self.fd, 4096)
                        if chunk:
                            self.buf.extend(chunk)
                    except BlockingIOError:
                        pass

                while len(self.buf) >= 47:
                    idx = self.buf.find(b"\x54\x2c")
                    if idx < 0:
                        del self.buf[:-1]
                        break
                    if idx > 0:
                        del self.buf[:idx]
                    if len(self.buf) < 47:
                        break

                    frame = bytes(self.buf[:47])
                    if calc_crc8(frame[:46]) != frame[46]:
                        del self.buf[:2]
                        continue
                    del self.buf[:47]

                    _spd, start_ang = struct.unpack_from("<HH", frame, 2)
                    end_ang, _ts = struct.unpack_from("<HH", frame, 42)
                    sa = start_ang / 100.0
                    ea = end_ang / 100.0
                    diff = (ea - sa) % 360.0
                    step = diff / 11.0

                    # 检测顺时针过 0° 完整一圈，发布完整 LaserScan
                    if self.last_angle > 270.0 and sa < 90.0:
                        self.publish_scan()
                    self.last_angle = sa

                    for i in range(12):
                        dist_mm, conf = struct.unpack_from("<HB", frame, 6 + i * 3)
                        if dist_mm < 50 or dist_mm > 12000:
                            continue
                        raw_deg = (sa + i * step) % 360.0
                        # STL-19P 顺时针扫描 -> 转为 ROS REP-103 逆时针右手系，防止地图左右镜像
                        ros_deg = (360.0 - raw_deg) % 360.0
                        bin_idx = int(ros_deg / 360.0 * NUM_BINS) % NUM_BINS
                        dist_m = dist_mm / 1000.0
                        if dist_m < self.ranges[bin_idx]:
                            self.ranges[bin_idx] = dist_m
                            self.intensities[bin_idx] = float(conf)

                rclpy.spin_once(self, timeout_sec=0.0)
        finally:
            os.close(self.fd)


def main():
    rclpy.init()
    node = Stl19pNode()
    try:
        node.spin_loop()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
