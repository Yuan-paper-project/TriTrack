"""CARLA leaderboard agent (ROS 2 gateway) for MindDrive running on the Orin.

The MindDrive counterpart of `baselines/orion_ros_agent.py`. Same six-camera
rig and the same topic names -- MindDrive is ORION's successor and
`MindDrive/team_code/minddrive_b2d_agent.py::sensors()` is ORION's rig, line
for line -- so the Orin side reads exactly what the ORION node read, with two
differences, both about this workstation:

  * **no rosbridge.** The Orin is a native ROS 2 node that joins this machine's
    DDS graph over ZeroTier (rmw_cyclonedds_cpp, interface and peer pinned by
    $CYCLONEDDS_URI), so it subscribes to what carla_ros_bridge publishes
    directly. `patch_ros_remote_stack` (tritrack/patches.py, gated on
    $TRITRACK_ROS_NATIVE) skips the websocket gateway the leaderboard would
    otherwise launch here; `get_ros_entrypoint` below is kept only because the
    base class requires it, and its return value is no longer used;
  * it is launched through `run_eval.sh`, so the run gets TriTrack's map
    loading, scenario discovery and results naming -- i.e. `complete_scene_3`
    and `routes/cs3_bench100.xml` instead of a stock town.

No model is loaded here: this process only publishes sensors and applies the
control the Orin sends back, so it runs under `zhiyuan_b2d` (rclpy, carla_msgs,
pexpect).

The camera rig is a 1:1 copy of `MinddriveAgent.sensors()` -- six views at
1600x900, front and sides fov 70, CAM_BACK fov 110, at those exact mounts. That
is not cosmetic: `minddrive_ros` carries the agent's LIDAR2IMG / LIDAR2CAM
matrices as hardcoded constants and the config's `ida_aug_conf` assumes H=900
W=1600. A rig that differs attaches the calibration to the wrong pixels, and
nothing in the model's output says so -- it just drives worse.

For the same reason the six ids, and the order the Orin lists them in, are
load-bearing:
  CAM_FRONT, CAM_FRONT_LEFT, CAM_FRONT_RIGHT, CAM_BACK, CAM_BACK_LEFT, CAM_BACK_RIGHT

Topics published by carla_ros_bridge (role_name = hero):
  /carla/hero/CAM_FRONT/image       sensor_msgs/Image   (RGBA, 1600x900)
  /carla/hero/CAM_FRONT_LEFT/image  ... and the other four, same shape
  /carla/hero/<cam>/camera_info     sensor_msgs/CameraInfo
  /carla/hero/imu                   sensor_msgs/Imu
  /carla/hero/gps                   sensor_msgs/NavSatFix
  /carla/hero/speed                 std_msgs/Float32
  /carla/hero/odometry              nav_msgs/Odometry
  /carla/hero/global_plan           carla_msgs/CarlaRoute      (TRANSIENT_LOCAL)
  /carla/hero/global_plan_gnss      carla_msgs/CarlaGnssRoute  (TRANSIENT_LOCAL)
  /carla/hero/status                std_msgs/Bool

Published by this agent:
  /carla/hero/episode_id            std_msgs/String            (TRANSIENT_LOCAL)

A fresh id per agent instance, i.e. per route *and repetition*, sent just before
the plan. A repetition republishes an identical plan, so without the id the
Orin node cannot tell it from a DDS redelivery and keeps the previous
repetition's temporal memory -- which every MindDrive run before 2026-10-07 did.

**Nothing subscribes to the raw camera topics across the link.** Six raw
1600x900 RGBA streams are 34.5 MB/s per Hz; the ZeroTier path to the Orin
measures ~4 MB/s. `run_minddrive_ros.sh` runs six local `image_transport
republish` nodes that produce /carla/hero/<cam>/image/compressed, and the Orin
decompresses each one locally (`image_decompress_node`). Only the JPEG crosses.

There is deliberately **no BEV camera**. The agent only spawns one under
IS_BENCH2DRIVE for its own visualisation; the model never consumes it, and at
z=50 it is only legal when $SAVE_PATH is set.

Control: the Orin runs the Bench2Drive decision-expert PID in-node, exactly as
`MinddriveAgent.run_step` does, and publishes /carla/hero/vehicle_control_cmd
(carla_msgs/CarlaEgoVehicleControl) directly. Nothing converts anything on this
machine, so there is no ackermann variant and CONTROL_MODE is always `vehicle`.
"""

import os
import uuid

from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

from leaderboard.autoagents.ros2_agent import ROS2Agent


CARLA_FPS = 20
CARLA_TICK = 1.0 / CARLA_FPS

# How often each camera is captured, in *simulated* seconds. Same reasoning and
# the same measured link budget as baselines/orion_ros_agent.py: six JPEG
# frames per capture against a ~15 Mbit/s usable DDS ceiling, and a model that
# needs seconds per inference (~2.4 s measured for the 3B in fp32 on the Orin,
# 2026-09-18) and therefore discards most of what a higher rate would deliver.
CAMERA_HZ = float(os.environ.get("TRITRACK_CAMERA_HZ", "1.5"))
CAMERA_SENSOR_TICK = 1.0 / CAMERA_HZ if CAMERA_HZ > 0 else 0.0

CAMERA_W = 1600
CAMERA_H = 900

# Copied verbatim from MinddriveAgent.sensors(): (id, x, y, z, yaw, fov).
# Roll and pitch are 0 for every view.
MINDDRIVE_CAMERAS = [
    ("CAM_FRONT",        0.80,  0.00, 1.60,    0.0,  70),
    ("CAM_FRONT_LEFT",   0.27, -0.55, 1.60,  -55.0,  70),
    ("CAM_FRONT_RIGHT",  0.27,  0.55, 1.60,   55.0,  70),
    ("CAM_BACK",        -2.00,  0.00, 1.60,  180.0, 110),
    ("CAM_BACK_LEFT",   -0.32, -0.55, 1.60, -110.0,  70),
    ("CAM_BACK_RIGHT",  -0.32,  0.55, 1.60,  110.0,  70),
]

# Only reached if TRITRACK_ROS_NATIVE is unset, i.e. someone deliberately wants
# the local websocket gateway back. 9190, not rosbridge's 9090 default: 9090
# belongs to another user of this workstation.
ROSBRIDGE_PORT = int(os.environ.get("ROSBRIDGE_PORT", "9190"))


def get_entry_point():
    return "MinddriveROSAgent"


class MinddriveROSAgent(ROS2Agent):

    def setup(self, path_to_conf_file):
        print(f"[MinddriveROSAgent] {len(MINDDRIVE_CAMERAS)} cameras at "
              f"{CAMERA_W}x{CAMERA_H}, {CAMERA_HZ:g} Hz; control from the Orin "
              f"(vehicle_control_cmd)", flush=True)
        print("[MinddriveROSAgent] waiting for the remote model on "
              "/carla/hero/vehicle_control_cmd", flush=True)

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        # Before the plan, so the node normally sees the id first; it copes
        # with either order.
        self._episode_id = uuid.uuid4().hex[:12]
        self._episode_publisher = self.ros_node.create_publisher(
            String, "/carla/hero/episode_id",
            qos_profile=QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self._episode_publisher.publish(String(data=self._episode_id))
        print(f"[MinddriveROSAgent] episode id {self._episode_id}", flush=True)
        super().set_global_plan(global_plan_gps, global_plan_world_coord)

    def sensors(self):
        sensors = [
            {
                "type":   "sensor.camera.rgb",
                "id":     cam_id,
                "x":      x, "y": y, "z": z,
                "roll":   0.0, "pitch": 0.0, "yaw": yaw,
                "width":  CAMERA_W,
                "height": CAMERA_H,
                "fov":    fov,
                # Honoured by patch 13; the leaderboard drops it otherwise.
                "sensor_tick": CAMERA_SENSOR_TICK,
            }
            for cam_id, x, y, z, yaw, fov in MINDDRIVE_CAMERAS
        ]

        # Mounts are the reference agent's (x = -1.4). The node reads the
        # carla_ros_bridge topics, which have already had the CARLA -> ROS
        # conversion applied, so nothing here needs a sign flip.
        sensors += [
            {
                "type": "sensor.other.imu",
                "id":   "imu",
                "x": -1.4, "y": 0.0, "z": 0.0,
                "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
                "sensor_tick": CARLA_TICK,
            },
            {
                "type": "sensor.other.gnss",
                "id":   "gps",
                "x": -1.4, "y": 0.0, "z": 0.0,
                "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
                "sensor_tick": 0.01,
            },
            {
                "type": "sensor.speedometer",
                "id":   "speed",
                "reading_frequency": CARLA_FPS,
            },
            {
                "type": "sensor.pseudo.odom",
                "id":   "odometry",
                "x": 0.0, "y": 0.0, "z": 0.0,
                "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
            },
        ]
        return sensors

    def get_ros_entrypoint(self):
        # Not launched under $TRITRACK_ROS_NATIVE (patch 11); the base class
        # still calls this, so it has to return a valid entry point.
        return {
            "package":     "rosbridge_server",
            "launch_file": "rosbridge_websocket_launch.xml",
            "parameters":  {"port": ROSBRIDGE_PORT},
        }
