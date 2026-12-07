"""CARLA leaderboard agent (ROS 2 gateway) for Alpamayo 1.5 running on the Orin.

The Alpamayo counterpart of `baselines/recogdrive_ros_agent.py`: no model is
loaded here, this process only publishes sensors through carla_ros_bridge and
applies the control the Orin sends back. Same transport (native DDS over
ZeroTier, no rosbridge -- see `patch_ros_remote_stack`), same launch path
(`run_eval.sh`, so `complete_scene_3` and `routes/cs3_bench100.xml`), same
interpreter (`zhiyuan_b2d`).

The rig is ONE camera, Alpamayo's front-wide camera (camera index 1, "Front
camera", camera_front_wide_120fov of the PhysicalAI-AV rig). Alpamayo reads
four frames of it 0.1 s apart, so it runs at 10 Hz, not ReCogDrive's 4 Hz.

Lens: the dataset camera is an f-theta lens, 1920x1080, ~926 px/rad at the
centre. A CARLA pinhole matched on coverage (120 deg) has ~554 px/rad there:
everything ahead looks 0.6x its size, ~1.7x farther away. So by default
(TRITRACK_ALPAMAYO_FTHETA=1) the camera is a wider pinhole, 1600x896 at 136 deg
-- the f-theta frame's corners are 70 deg off-axis, which needs 134.9 deg and a
0.566 aspect -- and tools/ftheta_republish.py on this machine remaps every frame
onto the real lens model at 1008x560 (the size the Orin feeds the model) before
the JPEG encode. 1600 px keeps 0.66x of the 1008 px frame's centre detail, more
than the 0.57x the processor keeps when it downsamples to 576x320.
TRITRACK_ALPAMAYO_FTHETA=0 renders the old 1008x560, 120 deg pinhole, sent
through image_transport as is.

Mount: camera_front_wide_120fov sits 1.768 m ahead of the rig origin (the rear
axle) and 1.420 m above the ground (sensor_extrinsics.chunk_0000.parquet, see
the original standalone Alpamayo agent). With the rear axle at x = -1.4 (the
Bench2Drive convention) that would be x = 0.37, z = 1.42 -- but on the CARLA ego
that is inside the cabin: through the f-theta lens the lower third of the frame
was the dashboard (2026-10-26). So the camera sits at Bench2Drive's CAM_FRONT
mount, x = 0.80, z = 1.60, above the windshield: 0.43 m ahead of and 0.18 m
above the real rig's position. The per-car calibration angles (all under 2 deg)
are left out. The Orin node runs with ego_reference_offset_x:=-1.4, so its ego
frame is the rear axle.

Topics published by carla_ros_bridge (role_name = hero), as for ReCogDrive:
  /carla/hero/CAM_FRONT/image       sensor_msgs/Image   (BGRA, 1600x896)
  /carla/hero/imu, /gps, /speed, /odometry, /global_plan (TRANSIENT_LOCAL)

Published by this agent:
  /carla/hero/episode_id            std_msgs/String     (TRANSIENT_LOCAL)

A fresh id per route *and repetition*: the Orin node clears its ego history,
frames, plan, PID and the fast path's remembered reasoning on a new id.

The raw camera never crosses the link: `run_alpamayo_ros.sh` runs
tools/ftheta_republish.py (or, with FTHETA=0, `image_transport republish`) to
/carla/hero/CAM_FRONT/image/compressed, which the Orin node subscribes to and
decodes itself.

Control: the Orin runs the Bench2Drive PID in-node on Alpamayo's plan and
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

# How often the camera is captured, in *simulated* seconds. Alpamayo takes four
# frames 0.1 s apart, so anything under 10 Hz makes the node pick frames off
# their slots (it warns).
CAMERA_HZ = float(os.environ.get("TRITRACK_CAMERA_HZ", "10"))
CAMERA_SENSOR_TICK = 1.0 / CAMERA_HZ if CAMERA_HZ > 0 else 0.0

FTHETA = os.environ.get("TRITRACK_ALPAMAYO_FTHETA", "1") == "1"
if FTHETA:
    # Covers the f-theta frame; tools/ftheta_republish.py --src-fov must match.
    CAMERA_W, CAMERA_H, CAMERA_FOV = 1600, 896, 136.0
else:
    CAMERA_W, CAMERA_H, CAMERA_FOV = 1008, 560, 120.0
# Bench2Drive CAM_FRONT, above the windshield (see the docstring: the real rig's
# x = 0.37, z = 1.42 is inside the CARLA cabin).
CAMERA_MOUNT = (0.80, 0.00, 1.60)

# Only reached if TRITRACK_ROS_NATIVE is unset. 9190, not rosbridge's 9090
# default: 9090 belongs to another user of this workstation.
ROSBRIDGE_PORT = int(os.environ.get("ROSBRIDGE_PORT", "9190"))


def get_entry_point():
    return "AlpamayoROSAgent"


class AlpamayoROSAgent(ROS2Agent):

    def setup(self, path_to_conf_file):
        print(f"[AlpamayoROSAgent] CAM_FRONT {CAMERA_W}x{CAMERA_H} fov {CAMERA_FOV:g}"
              f"{' (pinhole, remapped to f-theta)' if FTHETA else ''}, "
              f"{CAMERA_HZ:g} Hz; control from the Orin (vehicle_control_cmd)", flush=True)

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        # Before the plan, so the node normally sees the id first; it copes
        # with either order.
        self._episode_id = uuid.uuid4().hex[:12]
        self._episode_publisher = self.ros_node.create_publisher(
            String, "/carla/hero/episode_id",
            qos_profile=QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self._episode_publisher.publish(String(data=self._episode_id))
        print(f"[AlpamayoROSAgent] episode id {self._episode_id}", flush=True)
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
