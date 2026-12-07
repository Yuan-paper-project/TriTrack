"""CARLA leaderboard agent (ROS 2 gateway) for alpamayo2edge running on the Orin.

The alpamayo2edge counterpart of `baselines/alpamayo_ros_agent.py`: no model is
loaded here, this process only publishes sensors through carla_ros_bridge and
applies the control the Orin sends back. Same transport (native DDS over
ZeroTier), same launch path (`run_eval.sh`: complete_scene_3,
routes/cs3_bench100.xml), same interpreter.

The rig is the bundle's own (`a2e_common.CAMERA_RIG`, the Bench2Drive data
collection rig its run-7 checkpoint was trained on): three 1600x900 cameras at
70 deg,
  CAM_FRONT_LEFT   x 0.27 y -0.55 z 1.60 yaw -55   -> camera_cross_left_120fov
  CAM_FRONT        x 0.80 y  0.00 z 1.60 yaw   0   -> camera_front_wide_120fov
  CAM_FRONT_RIGHT  x 0.27 y  0.55 z 1.60 yaw  55   -> camera_cross_right_120fov
plus IMU / GNSS at x = -1.4 (`a2e_common.GPS_X`), speedometer and the pseudo
odometry the Orin node builds the ego history from.

The raw cameras never cross the link: run_a2e_ros.sh runs
tools/a2e_frame_republish.py per camera, which applies the training pipeline's
resize (INTER_AREA to 640x360) and JPEG q92 encode, so the wire JPEG *is* the
training pipeline's last step (`a2e_common.student_frame`).

Routes. The model takes a near target from the DENSE route (RoutePlanner(4, 50)
over the leaderboard's ~1 m plan, the dataset's `command_near`) and a far target
from the keypoints. ROS2Agent publishes only the downsampled plan on
/carla/hero/global_plan (10 m on cs3, patch 14), so this agent also publishes
  /carla/hero/global_plan_dense   carla_msgs/CarlaRoute (TRANSIENT_LOCAL)
the full route as handed to set_global_plan, and
  /carla/hero/global_plan_50m     carla_msgs/CarlaRoute (TRANSIENT_LOCAL)
the stock leaderboard's 50 m keypoints (what the far target was trained on;
the Orin node uses /carla/hero/global_plan unless far_route_topic says
otherwise -- see run_a2e_ros.sh).
  /carla/hero/episode_id          std_msgs/String (TRANSIENT_LOCAL)
a fresh id per route and repetition: the Orin node clears its state on it.

Control: the Orin runs the bundle's PID (a2e_common.PIDController) on the plan
and publishes /carla/hero/vehicle_control_cmd directly (CONTROL_MODE vehicle).
"""

import os
import uuid

from carla_msgs.msg import CarlaRoute
from geometry_msgs.msg import Point, Pose, Quaternion
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

from leaderboard.autoagents.ros2_agent import ROS2Agent
from leaderboard.autoagents.ros_base_agent import BridgeHelper
from leaderboard.utils.route_manipulation import downsample_route


CARLA_FPS = 20
CARLA_TICK = 1.0 / CARLA_FPS

# Capture rate in *simulated* seconds. With 1 context frame the model needs only
# the newest frame at each plan; 10 Hz keeps it <= 0.1 s old (and serves 4-frame
# windows, 0.1 s apart, with context_frames:=4).
CAMERA_HZ = float(os.environ.get("TRITRACK_CAMERA_HZ", "10"))
CAMERA_SENSOR_TICK = 1.0 / CAMERA_HZ if CAMERA_HZ > 0 else 0.0

# a2e_common.IMG_W / IMG_H / CAMERA_FOV / CAMERA_RIG
CAMERA_W, CAMERA_H, CAMERA_FOV = 1600, 900, 70
CAMERA_RIG = {
    "CAM_FRONT_LEFT":  dict(x=0.27, y=-0.55, z=1.60, yaw=-55.0),
    "CAM_FRONT":       dict(x=0.80, y=0.00, z=1.60, yaw=0.0),
    "CAM_FRONT_RIGHT": dict(x=0.27, y=0.55, z=1.60, yaw=55.0),
}
GPS_X = -1.4
# TRITRACK_A2E_CAMERAS narrows the rig (run9 = front camera only); run_a2e_ros.sh
# republishes the same list.
_sel = [c for c in os.environ.get("TRITRACK_A2E_CAMERAS", ",".join(CAMERA_RIG)).split(",") if c]
CAMERA_RIG = {k: CAMERA_RIG[k] for k in _sel}

ROSBRIDGE_PORT = int(os.environ.get("ROSBRIDGE_PORT", "9190"))
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def get_entry_point():
    return "A2EROSAgent"


class A2EROSAgent(ROS2Agent):

    def setup(self, path_to_conf_file):
        print(f"[A2EROSAgent] {len(CAMERA_RIG)} cameras {CAMERA_W}x{CAMERA_H} fov {CAMERA_FOV} "
              f"({', '.join(CAMERA_RIG)}), {CAMERA_HZ:g} Hz; control from the Orin "
              f"(vehicle_control_cmd)", flush=True)

    def _route_msg(self, plan):
        msg = CarlaRoute()
        for transform, option in plan:
            msg.road_options.append(int(option))
            pose = BridgeHelper.carla2ros_pose(
                transform.location.x, transform.location.y, transform.location.z,
                transform.rotation.roll, transform.rotation.pitch, transform.rotation.yaw,
                to_quat=True)
            msg.poses.append(Pose(position=Point(**pose["position"]),
                                  orientation=Quaternion(**pose["orientation"])))
        return msg

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        # Episode id first, so the node normally sees it before the routes; it
        # copes with either order.
        if not hasattr(self, "_episode_publisher"):
            self._episode_publisher = self.ros_node.create_publisher(
                String, "/carla/hero/episode_id", qos_profile=LATCHED)
            self._dense_publisher = self.ros_node.create_publisher(
                CarlaRoute, "/carla/hero/global_plan_dense", qos_profile=LATCHED)
            self._plan50_publisher = self.ros_node.create_publisher(
                CarlaRoute, "/carla/hero/global_plan_50m", qos_profile=LATCHED)
        self._episode_id = uuid.uuid4().hex[:12]
        self._episode_publisher.publish(String(data=self._episode_id))
        dense = [(wp[0], wp[1]) for wp in global_plan_world_coord]
        self._dense_publisher.publish(self._route_msg(dense))
        # The unpatched leaderboard's keypoints: route_manipulation's own
        # function (patch 14 rebinds the name in autonomous_agent only).
        ids50 = downsample_route(global_plan_world_coord, 50)
        self._plan50_publisher.publish(self._route_msg([dense[i] for i in ids50]))
        print(f"[A2EROSAgent] episode id {self._episode_id}; dense route {len(dense)} points, "
              f"{len(ids50)} keypoints at 50 m", flush=True)
        super().set_global_plan(global_plan_gps, global_plan_world_coord)

    def sensors(self):
        cams = [{
            "type": "sensor.camera.rgb", "id": sid,
            "x": r["x"], "y": r["y"], "z": r["z"],
            "roll": 0.0, "pitch": 0.0, "yaw": r["yaw"],
            "width": CAMERA_W, "height": CAMERA_H, "fov": CAMERA_FOV,
            # Honoured by the TriTrack sensor_tick patch; the leaderboard drops it otherwise.
            "sensor_tick": CAMERA_SENSOR_TICK,
        } for sid, r in CAMERA_RIG.items()]
        return cams + [
            {"type": "sensor.other.imu", "id": "imu", "x": GPS_X, "y": 0.0, "z": 0.0,
             "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "sensor_tick": CARLA_TICK},
            {"type": "sensor.other.gnss", "id": "gps", "x": GPS_X, "y": 0.0, "z": 0.0,
             "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "sensor_tick": 0.01},
            {"type": "sensor.speedometer", "id": "speed", "reading_frequency": CARLA_FPS},
            {"type": "sensor.pseudo.odom", "id": "odometry", "x": 0.0, "y": 0.0, "z": 0.0,
             "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        ]

    def get_ros_entrypoint(self):
        # Not launched under $TRITRACK_ROS_NATIVE; the base class still calls this.
        return {
            "package":     "rosbridge_server",
            "launch_file": "rosbridge_websocket_launch.xml",
            "parameters":  {"port": ROSBRIDGE_PORT},
        }
