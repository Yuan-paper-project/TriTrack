"""CARLA leaderboard agent (ROS 2 gateway) for SimLingo running on the Orin.

The TriTrack ROS 2 agent for SimLingo; the original standalone agent drove the
Bench2Drive `small_town_2routes.xml` runs. Same sensor rig and same topics — the
Orin side needs no change — with two differences, both about this workstation:

  * **no rosbridge.** The Orin is a native ROS 2 node that joins this machine's
    DDS graph over ZeroTier (rmw_cyclonedds_cpp, interface and peer pinned by
    $CYCLONEDDS_URI), so it subscribes to what carla_ros_bridge publishes
    directly. The websocket gateway upstream launches here would carry nothing.
    `patch_ros_remote_stack` (tritrack/patches.py, gated on $TRITRACK_ROS_NATIVE)
    skips that launch; `get_ros_entrypoint` below is kept only because the base
    class requires it, and its return value is no longer used;
  * it is launched through `run_eval.sh`, so the run gets TriTrack's map
    loading, scenario discovery and results naming — i.e. `complete_scene_3`
    and `routes/cs3_bench100.xml` instead of a stock town.

The model is *not* loaded here: this process only publishes sensors and applies
the control the Orin sends back, so it runs under `zhiyuan_b2d` (rclpy,
carla_msgs, pexpect) and not under the `simlingo` env — that is the whole point
of the ROS route. For the in-process variant see baselines/simlingo_agent.py.

Sensor config matches simlingo/team_code/agent_simlingo.py + config_simlingo.GlobalConfig:
  - 1x front RGB camera (rgb_0): pos=(-1.5, 0, 2.0), rot=(0,0,0), 1024x512, fov=110,
    captured at TRITRACK_CAMERA_HZ (default 10) -- see CAMERA_SENSOR_TICK below

There is deliberately **no BEV camera**. The old Orin-side script published one,
but SimLingo never consumed it -- `agent_simlingo.sensors()` builds only
`rgb_{num_cam}` from `config.num_cameras` -- and over ZeroTier a second
512x512 RGBA stream at 20 Hz costs ~21 MB/s of link budget for nothing.
Re-add it here if a future model actually reads it.
  - sensor.other.imu  id=imu
  - sensor.other.gnss id=gps
  - sensor.speedometer id=speed  (leaderboard pseudo-sensor; ROSAgentWrapper auto-remaps to
                                  sensor.pseudo.speedometer so carla_ros_bridge publishes
                                  /carla/hero/speed as std_msgs/Float32)
  - sensor.pseudo.odom id=odometry

Topics published by carla_ros_bridge (role_name = hero):
  /carla/hero/rgb_0/image          sensor_msgs/Image      (RGBA, 1024x512)
  /carla/hero/rgb_0/camera_info    sensor_msgs/CameraInfo
  /carla/hero/imu                  sensor_msgs/Imu
  /carla/hero/gps                  sensor_msgs/NavSatFix
  /carla/hero/speed                std_msgs/Float32
  /carla/hero/odometry             nav_msgs/Odometry
  /carla/hero/global_plan          carla_msgs/CarlaRoute         (TRANSIENT_LOCAL)
  /carla/hero/global_plan_gnss     carla_msgs/CarlaGnssRoute     (TRANSIENT_LOCAL)
  /carla/hero/status               std_msgs/Bool

Control (CONTROL_MODE=vehicle, default):
  Inference machine publishes: /carla/hero/vehicle_control_cmd  carla_msgs/CarlaEgoVehicleControl

Control (CONTROL_MODE=ackermann):
  Inference machine publishes: /carla/hero/ackermann_cmd  ackermann_msgs/AckermannDrive
  carla_ackermann_control (a PID node) converts -> /carla/hero/vehicle_control_cmd
  run_simlingo_ros.sh starts that node with role_name:=hero and stops it on exit.

  The topic is ackermann_cmd, not ackermann_control: the node subscribes to
  "/carla/" + role_name + "/ackermann_cmd" (carla_ackermann_control_node.py:130).
  It republishes only while an AckermannDrive arrived within the last second
  (:358), so it is inert under CONTROL_MODE=vehicle.

Either way this agent reads /carla/hero/vehicle_control_cmd, so CONTROL_MODE
only decides who publishes it.
"""

import os

import carla

from leaderboard.autoagents.ros2_agent import ROS2Agent


CARLA_FPS = 20
CAMERA_TICK = 1.0 / CARLA_FPS

# How often the front camera is captured, in *simulated* seconds.
#
# This used to be left unset, which means "every rendered frame".  Under the
# synchronous leaderboard that was self-limiting -- the world only advanced when
# the agent returned a control, so the camera could not outrun the model.  In
# asynchronous mode nothing throttles it: on 2026-09-11 the server free-ran and
# the camera reached 56 Hz, which at 1024x512 RGBA is 112 MB/s. The ZeroTier
# link burst to 414 Mbit/s and then stalled to zero, the Orin's reliable reader
# never assembled a frame, and the model sat on "Waiting for image" for an
# entire run without inferring once.
#
# 10 Hz is deliberately below the 20 Hz the sim runs at.  SimLingo needs ~0.9 s
# per inference, so it consumes barely 1 Hz; 10 Hz costs ~168 Mbit/s, keeps the
# freshest frame under 100 ms old, and leaves the link a wide margin.  Raise it
# with TRITRACK_CAMERA_HZ if you have the bandwidth -- 20 Hz is ~335 Mbit/s,
# which is close enough to the measured ceiling to be worth testing first.
CAMERA_HZ = float(os.environ.get("TRITRACK_CAMERA_HZ", "10"))
CAMERA_SENSOR_TICK = 1.0 / CAMERA_HZ if CAMERA_HZ > 0 else 0.0

# Camera config matches SimLingo training (config_simlingo.GlobalConfig):
#   camera_pos_0 = [-1.5, 0.0, 2.0]  (1.5 m behind centre, 2 m high)
#   camera_fov_0 = 110
CAMERA_POS = [-1.5, 0.0, 2.0]
CAMERA_ROT = [0.0, 0.0, 0.0]
CAMERA_W   = 1024
CAMERA_H   = 512
CAMERA_FOV = 110

CONTROL_MODE = os.environ.get("CONTROL_MODE", "vehicle")  # "vehicle" or "ackermann"

# Kickstart, mirroring DiagnosticLingoAgent in baselines/simlingo_agent.py.
#
# **A diagnostic, not a benchmark configuration** — it overrides the physics the
# policy is scored on, so any run using it is unscoreable.
#
# It exists to separate the two explanations for a car that never leaves the
# spawn: the behaviour-cloning inertia shortcut (`speed ~ 0` in the prompt ->
# the model predicts `speed ~ 0` -> it brakes -> speed stays 0, self-sustaining)
# versus the model genuinely wanting to stop.  Hand it a non-zero speedometer
# and a moving scene; if it then sustains motion on its own after the kick
# ends, the shortcut was the blocker.
#
# The node's own stuck-recovery creep is not a substitute: it is one 0.75 s nudge
# at throttle 0.4, and on 2026-09-11 the car reached 2.79 m/s and fell straight
# back to 0.  This holds throttle for KICK_SECONDS so the model sees sustained
# motion across several inference cycles (inference is ~4 Hz, so 0.75 s is
# barely three frames).
KICK_SPEED    = float(os.environ.get("SIMLINGO_KICK_SPEED", "0") or "0")
KICK_SECONDS  = float(os.environ.get("SIMLINGO_KICK_SECONDS", "3") or "3")
KICK_THROTTLE = float(os.environ.get("SIMLINGO_KICK_THROTTLE", "0.4") or "0.4")

# Only reached if TRITRACK_ROS_NATIVE is unset, i.e. someone deliberately wants
# the local websocket gateway back. 9190, not rosbridge's 9090 default: 9090
# belongs to another user of this workstation.
ROSBRIDGE_PORT = int(os.environ.get("ROSBRIDGE_PORT", "9190"))


def get_entry_point():
    return "SimLingoROSAgent"


class SimLingoROSAgent(ROS2Agent):

    def setup(self, path_to_conf_file):
        self._kick_start = None
        self._kick_done = False
        if KICK_SPEED > 0:
            print(f"[SimLingoROSAgent] *** KICKSTART ACTIVE: {KICK_SPEED} m/s for "
                  f"{KICK_SECONDS}s — this run is a diagnostic and is NOT "
                  f"scoreable ***", flush=True)
        print(f"[SimLingoROSAgent] CONTROL_MODE={CONTROL_MODE}", flush=True)
        print("[SimLingoROSAgent] waiting for the remote model on "
              "/carla/hero/vehicle_control_cmd", flush=True)
        if CONTROL_MODE == "ackermann":
            print("[SimLingoROSAgent] expecting a carla_ackermann_control node "
                  "to be running externally (role_name:=hero)", flush=True)

    def run_step(self, input_data, timestamp):
        control = super().run_step(input_data, timestamp)
        if KICK_SPEED <= 0:
            return control

        from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

        if self._kick_start is None:
            self._kick_start = timestamp
            hero = CarlaDataProvider.get_hero_actor()
            # One impulse to break standstill; after this physics owns the
            # velocity and only the throttle floor below keeps it rolling.
            if hero is not None:
                fwd = hero.get_transform().get_forward_vector()
                hero.set_target_velocity(carla.Vector3D(
                    fwd.x * KICK_SPEED, fwd.y * KICK_SPEED, 0.0))
                print(f"[kick] impulse {KICK_SPEED} m/s, holding throttle "
                      f">= {KICK_THROTTLE} for {KICK_SECONDS} s", flush=True)

        if timestamp - self._kick_start < KICK_SECONDS:
            # Ask for throttle rather than dictating speed, so the model can
            # still slow for a corner and its steering is applied unchanged.
            return carla.VehicleControl(
                steer=control.steer,
                throttle=max(control.throttle, KICK_THROTTLE),
                brake=0.0)
        if not self._kick_done:
            self._kick_done = True
            print("[kick] released — the policy is on its own from here",
                  flush=True)
        return control

    def sensors(self):
        return [
            # Single front camera — matches SimLingo training configuration exactly
            {
                "type":   "sensor.camera.rgb",
                "id":     "rgb_0",
                "x":      CAMERA_POS[0],
                "y":      CAMERA_POS[1],
                "z":      CAMERA_POS[2],
                "roll":   CAMERA_ROT[0],
                "pitch":  CAMERA_ROT[1],
                "yaw":    CAMERA_ROT[2],
                "width":  CAMERA_W,
                "height": CAMERA_H,
                "fov":    CAMERA_FOV,
                "sensor_tick": CAMERA_SENSOR_TICK,
            },
            {
                "type": "sensor.other.imu",
                "id":   "imu",
                "x": 0.0, "y": 0.0, "z": 0.0,
                "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
                "sensor_tick": CAMERA_TICK,
            },
            {
                "type": "sensor.other.gnss",
                "id":   "gps",
                "x": 0.0, "y": 0.0, "z": 0.0,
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
