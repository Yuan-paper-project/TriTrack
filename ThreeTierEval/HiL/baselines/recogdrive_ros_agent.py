"""CARLA leaderboard agent (ROS 2 gateway) for ReCogDrive running on the Orin.

The ReCogDrive counterpart of `baselines/minddrive_ros_agent.py`: no model is
loaded here, this process only publishes sensors through carla_ros_bridge and
applies the control the Orin sends back. Same transport (native DDS over
ZeroTier, no rosbridge -- see `patch_ros_remote_stack`), same launch path
(`run_eval.sh`, so `complete_scene_3` and `routes/cs3_bench100.xml`), same
interpreter (`zhiyuan_b2d`).

What differs is the rig. ReCogDrive plans from ONE image: its feature builder
reads NAVSIM's `cam_f0` and nothing else, and the eval runs with
`agent.cam_type='single'`. So there is a single camera, CAM_FRONT, at the
resolution and field of view of the camera the released weights were trained
on -- nuPlan's CAM_F0, 1920x1080 with fx ~1545 px, i.e. 63.7 deg horizontal.
Native resolution on purpose: InternVL tiling picks the same 4x2 grid for
1024x576, but upscales it instead of downscaling native frames. (If the size is
ever reduced, keep 16:9 -- CARLA's fov is horizontal, so 2:1 crops the vfov.)

The mount is NAVSIM's cam_f0, not the Bench2Drive CAM_FRONT: sensor2lidar
translation [1.670, -0.026, 1.523] with lidar2ego zero, i.e. 1.67 m ahead of
and 1.52 m above the rear axle at ground level. With the rear axle at x = -1.4
(the Bench2Drive convention) that is x = 0.27, z = 1.52 here; the B2D mount
(x 0.8) would sit 0.53 m too far forward and make the near field read ~12%
closer than the model's prior. The Orin node runs with
ego_reference_offset_x:=-1.4 so its ego frame is the same rear axle.

Topics published by carla_ros_bridge (role_name = hero), as for MindDrive:
  /carla/hero/CAM_FRONT/image       sensor_msgs/Image   (BGRA, 1920x1080)
  /carla/hero/imu, /gps, /speed, /odometry, /global_plan (TRANSIENT_LOCAL)

Published by this agent:
  /carla/hero/episode_id            std_msgs/String     (TRANSIENT_LOCAL)

A fresh id per route *and repetition*: a repetition republishes an identical
plan, which the Orin node's route fingerprint cannot tell from a redelivery,
so without the id the previous repetition's ego history and plan survive into
the next one.

The raw camera never crosses the link: `run_recogdrive_ros.sh` runs a local
`image_transport republish` to /carla/hero/CAM_FRONT/image/compressed and the
Orin's `image_decompress_node` turns it back into an Image.

Control: the Orin runs the Bench2Drive PID in-node on ReCogDrive's plan and
publishes /carla/hero/vehicle_control_cmd (carla_msgs/CarlaEgoVehicleControl)
directly, so CONTROL_MODE is always `vehicle`.
"""

import os
import uuid

from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

from leaderboard.autoagents.ros2_agent import ROS2Agent


CARLA_FPS = 20
CARLA_TICK = 1.0 / CARLA_FPS

# How often the camera is captured, in *simulated* seconds. One q90 1920x1080
# JPEG is a few hundred KB, so even 4 Hz is well inside the ~15 Mbit/s usable
# DDS ceiling measured for the six-camera rigs. The node infers on each new
# frame (~0.6 s per forward), so a faster camera mainly shortens how long a
# finished forward waits for the next frame.
CAMERA_HZ = float(os.environ.get("TRITRACK_CAMERA_HZ", "4"))
CAMERA_SENSOR_TICK = 1.0 / CAMERA_HZ if CAMERA_HZ > 0 else 0.0

# nuPlan CAM_F0 (NAVSIM cam_f0): 1920x1080, fx ~1545 -> 2*atan(960/1545).
CAMERA_W = 1920
CAMERA_H = 1080
CAMERA_FOV = 63.7
# NAVSIM cam_f0 relative to the vehicle centre (rear axle at x = -1.4).
CAMERA_MOUNT = (0.27, 0.00, 1.52)

# Only reached if TRITRACK_ROS_NATIVE is unset. 9190, not rosbridge's 9090
# default: 9090 belongs to another user of this workstation.
ROSBRIDGE_PORT = int(os.environ.get("ROSBRIDGE_PORT", "9190"))


def get_entry_point():
    return "RecogDriveROSAgent"


class RecogDriveROSAgent(ROS2Agent):

    def setup(self, path_to_conf_file):
        print(f"[RecogDriveROSAgent] CAM_FRONT {CAMERA_W}x{CAMERA_H} fov {CAMERA_FOV:g}, "
              f"{CAMERA_HZ:g} Hz; control from the Orin (vehicle_control_cmd)", flush=True)

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        # Before the plan, so the node normally sees the id first; it copes
        # with either order.
        self._episode_id = uuid.uuid4().hex[:12]
        self._episode_publisher = self.ros_node.create_publisher(
            String, "/carla/hero/episode_id",
            qos_profile=QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self._episode_publisher.publish(String(data=self._episode_id))
        print(f"[RecogDriveROSAgent] episode id {self._episode_id}", flush=True)
        super().set_global_plan(global_plan_gps, global_plan_world_coord)

    def sensors(self):
        x, y, z = CAMERA_MOUNT
        return [
            {
                "type":   "sensor.camera.rgb",
                "id":     "CAM_FRONT",
                "x": x, "y": y, "z": z,
                "roll":   0.0, "pitch": 0.0, "yaw": 0.0,
                "width":  CAMERA_W,
                "height": CAMERA_H,
                "fov":    CAMERA_FOV,
                # Honoured by patch 13; the leaderboard drops it otherwise.
                "sensor_tick": CAMERA_SENSOR_TICK,
            },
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

    def get_ros_entrypoint(self):
        # Not launched under $TRITRACK_ROS_NATIVE (patch 11); the base class
        # still calls this, so it has to return a valid entry point.
        return {
            "package":     "rosbridge_server",
            "launch_file": "rosbridge_websocket_launch.xml",
            "parameters":  {"port": ROSBRIDGE_PORT},
        }
