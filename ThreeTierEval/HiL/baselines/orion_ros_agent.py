"""CARLA leaderboard agent (ROS 2 gateway) for ORION running on the Orin.

The ORION counterpart of `baselines/simlingo_ros_agent.py`, and the TriTrack
replacement for the original standalone agent (which drove the Bench2Drive
`small_town_2routes.xml` runs over rosbridge). Same six-camera rig and the same
topic names -- the Orin side needs no change -- with two differences, both about
this workstation:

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

The camera rig is a 1:1 copy of `Orion/team_code/orion_b2d_agent.py::sensors()`
-- six views at 1600x900, front and sides fov 70, CAM_BACK fov 110, at those
exact mounts. That is not cosmetic: `orion_ros` carries ORION's LIDAR2IMG /
LIDAR2CAM matrices as hardcoded constants and the `ida_aug_conf` assumes
H=900 W=1600. A rig that differs attaches the calibration to the wrong pixels,
and nothing in the model's output says so -- it just drives worse.

For the same reason the six ids, and the order the Orin lists them in, are
load-bearing. ORION order is:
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

The ids of the non-camera sensors are lowercase (unlike the offline ORION
agent's IMU / GPS / SPEED) because `orion_node`'s topic defaults are
/carla/hero/{imu,gps,speed,odometry}.

**Nothing subscribes to the raw camera topics across the link.** Six raw
1600x900 RGBA streams are 34.5 MB/s per Hz; the ZeroTier path to the Orin
measures ~4 MB/s. `run_orion_ros.sh` runs six local `image_transport republish`
nodes that produce /carla/hero/<cam>/image/compressed, and the Orin decompresses
each one locally (`image_decompress_node`). Only the JPEG crosses the wire.

There is deliberately **no BEV camera**. ORION never consumes one, and at z=50
it is only legal when $SAVE_PATH is set (agent_wrapper caps the sensor mount
radius at 3 m otherwise).

Control (the --pid and --lite variants on the Orin, CONTROL_MODE=vehicle):
  the Orin publishes /carla/hero/vehicle_control_cmd (carla_msgs/CarlaEgoVehicleControl)
  directly -- it runs the Bench2Drive PID in-node, exactly as OrionAgent.run_step
  does, so nothing converts anything on this machine.

Control (the --stanley variant, CONTROL_MODE=ackermann):
  the Orin publishes /carla/hero/ackermann_cmd (ackermann_msgs/AckermannDrive)
  and a carla_ackermann_control PID node **here** converts that to
  /carla/hero/vehicle_control_cmd. run_orion_ros.sh starts that node for the
  stanley variant and stops it on exit.

Either way this agent reads /carla/hero/vehicle_control_cmd, so the variant only
decides who publishes it.
"""

import os

from leaderboard.autoagents.ros2_agent import ROS2Agent


CARLA_FPS = 20
CARLA_TICK = 1.0 / CARLA_FPS

# How often each camera is captured, in *simulated* seconds.
#
# Left unset, a sensor renders on every frame. Under the synchronous leaderboard
# that is self-limiting -- the world only advances when the agent returns a
# control -- but this pipeline runs asynchronously (patch 12: variable time step,
# so simulated seconds are wall-clock seconds) and nothing throttles it. On
# 2026-09-11 SimLingo's single camera free-ran to 56 Hz, the ZeroTier link burst
# to 414 Mbit/s and then stalled to zero, and the model never assembled a frame.
# Six 1600x900 cameras are ~16x that stream, so this matters far more here.
#
# 1.5 Hz is the default, measured rather than guessed. Six JPEG q75 frames are
# 830 KB, and the usable ceiling of this link for six RELIABLE DDS topics is
# ~15 Mbit/s -- half what a single bulk TCP stream gets (measured 2026-09-14,
# evaluation PC -> Orin):
#
#   rate    offered   delivered   captures arriving with all 6 cameras
#   1.5 Hz  10.2      10.2        99%   (120 s soak, delay drift +16 ms)
#   2 Hz    13.6      13.5        94%   (~90% of the ceiling; drift +86 ms)
#   4 Hz    27.2      14.7        12%   (collapsed: per-camera rates 1.3-3.3 Hz)
#
# The failure above the ceiling is not graceful degradation -- it drops whole
# cameras, and MultiCameraBuffer then hands the model a current front view
# alongside a stale side one. The model still runs and says nothing.
#
# Rate is the right lever to give up, not quality: ORION needs seconds per
# inference on the Orin, so `require_new_frame` plus latest-only buffers discard
# most of what a higher rate would deliver, while dropping to q50 costs real
# fidelity (see run_orion_ros.sh on the q20 re-encode).
#
# It also costs on *this* side before anything is compressed: the raw half of
# the six republishers is 6 x 5.76 MB per capture, 52 MB/s at 1.5 Hz.
CAMERA_HZ = float(os.environ.get("TRITRACK_CAMERA_HZ", "1.5"))
CAMERA_SENSOR_TICK = 1.0 / CAMERA_HZ if CAMERA_HZ > 0 else 0.0

CAMERA_W = 1600
CAMERA_H = 900

# Copied verbatim from OrionAgent.sensors(): (id, x, y, z, yaw, fov).
# Roll and pitch are 0 for every view.
ORION_CAMERAS = [
    ("CAM_FRONT",        0.80,  0.00, 1.60,    0.0,  70),
    ("CAM_FRONT_LEFT",   0.27, -0.55, 1.60,  -55.0,  70),
    ("CAM_FRONT_RIGHT",  0.27,  0.55, 1.60,   55.0,  70),
    ("CAM_BACK",        -2.00,  0.00, 1.60,  180.0, 110),
    ("CAM_BACK_LEFT",   -0.32, -0.55, 1.60, -110.0,  70),
    ("CAM_BACK_RIGHT",  -0.32,  0.55, 1.60,  110.0,  70),
]

# Orion-Lite (the Orin's --lite launch file) is the distilled student and reads
# ONE camera, on the default topic /carla/hero/rgb_0/image. Its calibration is
# still ORION's CAM_FRONT, so only the id changes -- the geometry does not.
LITE_CAMERA = ("rgb_0", 0.80, 0.00, 1.60, 0.0, 70)

# "surround" (six ORION views, the --pid and --stanley launch files) or
# "front" (one rgb_0 camera, the --lite launch file). run_orion_ros.sh sets this
# from its variant flag; the default matches the Orin's own default.
RIG = os.environ.get("TRITRACK_ORION_RIG", "surround").strip().lower()

CONTROL_MODE = os.environ.get("CONTROL_MODE", "vehicle")  # "vehicle" or "ackermann"

# Only reached if TRITRACK_ROS_NATIVE is unset, i.e. someone deliberately wants
# the local websocket gateway back. 9190, not rosbridge's 9090 default: 9090
# belongs to another user of this workstation.
ROSBRIDGE_PORT = int(os.environ.get("ROSBRIDGE_PORT", "9190"))


def get_entry_point():
    return "OrionROSAgent"


class OrionROSAgent(ROS2Agent):

    def setup(self, path_to_conf_file):
        cams = [LITE_CAMERA] if RIG == "front" else ORION_CAMERAS
        print(f"[OrionROSAgent] rig={RIG} ({len(cams)} camera"
              f"{'' if len(cams) == 1 else 's'} at {CAMERA_W}x{CAMERA_H}, "
              f"{CAMERA_HZ:g} Hz), CONTROL_MODE={CONTROL_MODE}", flush=True)
        print("[OrionROSAgent] waiting for the remote model on "
              "/carla/hero/vehicle_control_cmd", flush=True)
        if CONTROL_MODE == "ackermann":
            print("[OrionROSAgent] expecting a carla_ackermann_control node "
                  "to be running externally (role_name:=hero)", flush=True)

    def sensors(self):
        cams = [LITE_CAMERA] if RIG == "front" else ORION_CAMERAS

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
            for cam_id, x, y, z, yaw, fov in cams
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
