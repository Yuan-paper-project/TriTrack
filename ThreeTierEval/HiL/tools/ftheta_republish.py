#!/usr/bin/env python3
"""Republish a CARLA pinhole camera as Alpamayo's front-wide f-theta camera, as JPEG.

Alpamayo 1.5 was trained on camera_front_wide_120fov of the PhysicalAI-AV rig:
an f-theta lens, 1920x1080, ~926 px/rad at the image centre. A CARLA pinhole
camera matched on coverage (120 deg) has only ~554 px/rad there, so everything
straight ahead looks 0.6x its size -- the road ahead reads ~1.7x farther away
than it is. CARLA has no f-theta camera, so the agent renders a wider pinhole
(`--src-fov`, default 136 deg, which covers the f-theta frame's corners at ~70
deg off-axis) and this node remaps every frame onto the real lens:

    output pixel (u, v) of OUT_W x OUT_H
      -> the same point of the real 1920x1080 frame (an anisotropic resize,
         the one the Qwen processor applies to the dataset frames anyway)
      -> ray through the f-theta model (bw_poly: pixel radius -> angle)
      -> pixel of the CARLA pinhole frame (cv2.remap, bilinear)

then JPEG-encodes it and publishes sensor_msgs/CompressedImage, in place of
`image_transport republish` (same topics, same header). The calibration is the
mean over the dataset's clips, from sensor_extrinsics / camera_intrinsics
parquet files (see the original standalone Alpamayo agent).

  python3 tools/ftheta_republish.py --in /carla/hero/CAM_FRONT/image \
      --out /carla/hero/CAM_FRONT/image/compressed --src-fov 136 --quality 90
"""
from __future__ import annotations

import argparse
import math
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image

# camera_front_wide_120fov, real sensor values.
REAL_W, REAL_H = 1920, 1080
REAL_CX, REAL_CY = 959.42, 543.00
BW_POLY = (0.0, 1.079967942e-03, 5.748485553e-09, 2.030473951e-11, -3.683228830e-16)

# What the Orin node feeds the model (alpamayo_node's GPU preprocessing size;
# the fast path's layout is built for it).
OUT_W, OUT_H = 1008, 560


def ftheta_rays(out_w: int = OUT_W, out_h: int = OUT_H) -> np.ndarray:
    """Unit rays (out_h, out_w, 3), camera optical frame (x right, y down, z
    forward), of the output pixels."""
    u = (np.arange(out_w) + 0.5) * REAL_W / out_w - 0.5
    v = (np.arange(out_h) + 0.5) * REAL_H / out_h - 0.5
    dx, dy = np.meshgrid(u - REAL_CX, v - REAL_CY)
    r = np.hypot(dx, dy)
    theta = np.polynomial.polynomial.polyval(r, BW_POLY)
    s = np.where(r > 0, np.sin(theta) / np.maximum(r, 1e-9), 0.0)
    return np.stack((dx * s, dy * s, np.cos(theta)), axis=-1)


def pinhole_maps(src_w: int, src_h: int, src_fov_deg: float,
                 out_w: int = OUT_W, out_h: int = OUT_H):
    """cv2.remap maps from the CARLA pinhole frame (src_w x src_h, horizontal
    fov src_fov_deg, principal point at the centre) onto the f-theta frame.
    Also returns the fraction of output pixels the pinhole frame covers."""
    rays = ftheta_rays(out_w, out_h)
    f = (src_w / 2.0) / math.tan(math.radians(src_fov_deg) / 2.0)
    z = rays[..., 2]
    map_x = (f * rays[..., 0] / z + src_w / 2.0 - 0.5).astype(np.float32)
    map_y = (f * rays[..., 1] / z + src_h / 2.0 - 0.5).astype(np.float32)
    inside = (z > 0) & (map_x >= 0) & (map_x <= src_w - 1) & (map_y >= 0) & (map_y <= src_h - 1)
    return map_x, map_y, float(inside.mean()), f


class FthetaRepublish(Node):

    def __init__(self, a: argparse.Namespace) -> None:
        super().__init__(a.node_name)
        self._fov = a.src_fov
        self._params = [int(cv2.IMWRITE_JPEG_QUALITY), int(a.quality)]
        self._maps = None
        self._size = None
        self._n = 0
        self._ms = 0.0
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=2)
        self._pub = self.create_publisher(CompressedImage, a.out_topic, qos)
        self.create_subscription(Image, a.in_topic, self._callback, qos)
        self.get_logger().info(f"{a.in_topic} (pinhole, {a.src_fov:g} deg) -> f-theta "
                               f"{OUT_W}x{OUT_H} JPEG q{a.quality} -> {a.out_topic}")

    def _callback(self, msg: Image) -> None:
        t0 = time.perf_counter()
        ch = {"bgra8": 4, "bgr8": 3}.get(msg.encoding)
        if ch is None:
            self.get_logger().error(f"unsupported encoding {msg.encoding}", throttle_duration_sec=10.0)
            return
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, ch)
        if self._size != (msg.width, msg.height):
            self._size = (msg.width, msg.height)
            mx, my, cover, f = pinhole_maps(msg.width, msg.height, self._fov)
            self._maps = (mx, my)
            centre = f / (OUT_W / REAL_W) / (1.0 / BW_POLY[1])
            self.get_logger().info(
                f"maps built for {msg.width}x{msg.height}: pinhole covers {cover * 100:.1f}% of the "
                f"f-theta frame; centre sampling {centre:.2f}x the real lens at {OUT_W} px")
            if cover < 0.999:
                self.get_logger().warn("the pinhole frame does not cover the f-theta frame: "
                                       "raise the camera fov / height (corners stay black)")
        out = cv2.remap(img[..., :3], *self._maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        ok, buf = cv2.imencode(".jpg", out, self._params)
        if not ok:
            return
        cmsg = CompressedImage()
        cmsg.header = msg.header
        cmsg.format = "bgr8; jpeg compressed bgr8"
        cmsg.data = buf.tobytes()
        self._pub.publish(cmsg)
        self._n += 1
        self._ms += (time.perf_counter() - t0) * 1e3
        if self._n % 200 == 0:
            self.get_logger().info(f"{self._n} frames, remap+encode {self._ms / 200:.1f} ms/frame, "
                                   f"{len(cmsg.data) / 1024:.0f} KB")
            self._ms = 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="in_topic", default="/carla/hero/CAM_FRONT/image")
    ap.add_argument("--out", dest="out_topic", default="/carla/hero/CAM_FRONT/image/compressed")
    ap.add_argument("--src-fov", type=float, default=136.0, help="the CARLA camera's horizontal fov")
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--node-name", default="ftheta_republish_cam_front")
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = FthetaRepublish(a)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
