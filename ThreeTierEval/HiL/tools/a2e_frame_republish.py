#!/usr/bin/env python3
"""Republish a CARLA camera as the alpamayo2edge student frame, as JPEG.

The training pipeline's last two steps (`a2e_common.student_frame` in the
bundle: the dataset frames were cropped/resized with INTER_AREA to 640x360 and
the cache re-encoded them at JPEG quality 92), done here, before the link:

    raw BGRA 1600x900 -> cv2.resize(640x360, INTER_AREA) -> JPEG q92 -> CompressedImage

The Orin node decodes it as is, which completes the round trip. ~30-40 KB a
frame instead of ~5.6 MB raw. Same topics and header as `image_transport
republish`.

  python3 tools/a2e_frame_republish.py --in /carla/hero/CAM_FRONT/image \
      --out /carla/hero/CAM_FRONT/image/compressed
"""
from __future__ import annotations

import argparse
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image

# a2e_common.STUDENT_HW and student_frame's jpeg_quality
OUT_W, OUT_H = 640, 360
QUALITY = 92


class A2EFrameRepublish(Node):

    def __init__(self, a: argparse.Namespace) -> None:
        super().__init__(a.node_name)
        self._params = [int(cv2.IMWRITE_JPEG_QUALITY), int(a.quality)]
        self._n = 0
        self._ms = 0.0
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=2)
        self._pub = self.create_publisher(CompressedImage, a.out_topic, qos)
        self.create_subscription(Image, a.in_topic, self._callback, qos)
        self.get_logger().info(f"{a.in_topic} -> INTER_AREA {OUT_W}x{OUT_H} JPEG q{a.quality} -> {a.out_topic}")

    def _callback(self, msg: Image) -> None:
        t0 = time.perf_counter()
        ch = {"bgra8": 4, "bgr8": 3}.get(msg.encoding)
        if ch is None:
            self.get_logger().error(f"unsupported encoding {msg.encoding}", throttle_duration_sec=10.0)
            return
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, ch)[..., :3]
        out = cv2.resize(img, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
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
            self.get_logger().info(f"{self._n} frames, resize+encode {self._ms / 200:.1f} ms/frame, "
                                   f"{len(cmsg.data) / 1024:.0f} KB")
            self._ms = 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="in_topic", default="/carla/hero/CAM_FRONT/image")
    ap.add_argument("--out", dest="out_topic", default="/carla/hero/CAM_FRONT/image/compressed")
    ap.add_argument("--quality", type=int, default=QUALITY)
    ap.add_argument("--node-name", default="a2e_republish_cam_front")
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = A2EFrameRepublish(a)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
