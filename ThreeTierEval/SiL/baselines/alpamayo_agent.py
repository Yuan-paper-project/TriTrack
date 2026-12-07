"""TriTrack adapter for NVIDIA Alpamayo 1.5 (10B), front camera (default) or its 4-camera rig.

Alpamayo 1.5 = a Cosmos-Reason2 (Qwen3-VL) 8.2B VLM that writes a
chain-of-causation reasoning trace, plus a 2.3B flow-matching action expert
that decodes a 6.4 s / 10 Hz trajectory from the VLM's KV cache. Upstream ships
no CARLA agent (it is trained on real multi-camera data only), so this file is
the closed-loop agent. Upstream code and weights are used unmodified, in bf16.

Process layout. The model needs python 3.12 / torch 2.8; CARLA 0.9.15's client
only exists for py3.7 and the leaderboard runs in the py3.10 zhiyuan_b2d env.
So this module (evaluator side) starts ``baselines/alpamayo_server.py`` under
``$ALPAMAYO_PYTHON`` once per evaluator run and sends it one request per
inference over an AF_UNIX socket. The server's docstring explains how the bf16
weights share a 24 GB card with CARLA (phase swapping, no numerics change).

Supplied here (no upstream reference exists -- these are our choices):
  1. **Sensors.** ONE camera, presented to the model as camera index 1
     ("Front camera" = front-wide-120 in training). hFOV 120 deg, pinhole
     (the real one is f-theta), 16:9; the processor resizes every frame to
     576x320 anyway, so the render resolution only affects anti-aliasing.
     Mount x=1.5, z=2.4 (roof), from aveeslab/Carlamayo's front-wide rig; the
     Bench2Drive CAM_FRONT mount (x=0.80, z=1.60) put the hood in the bottom
     ~20% of every frame. Upstream's camera-count
     notebook runs this exact 1-camera configuration.
     ALPAMAYO_CAMERAS=4 instead feeds the model's own four-camera set
     (cross-left / front-wide / cross-right / front-tele, see ``_RIGS``):
     16 images, ~3100 prompt tokens, +0.7 GiB server peak, ~1.3 s/inference.
     GNSS + IMU + speedometer give the ego state; no privileged actor state.
  2. **Temporal inputs**, as in ``load_physical_aiavdataset``: 4 frames at
     t-0.3, -0.2, -0.1, 0 s, and 16 ego poses at 10 Hz (t-1.5 .. 0 s) in the
     ego frame at t0 (x fwd, y LEFT, z up; rotations about z only). Origin is
     the GNSS at x=-1.4, i.e. ~rear axle. Padded with the oldest sample at
     route start (a standing car).
     The history is **odometry** (speedometer x compass, integrated at 20 Hz),
     not GNSS: the leaderboard GNSS jitters ~1 m per tick on a parked car,
     which at 10 Hz reads as +-10 m/s of ego motion, and the model faithfully
     extrapolated that into plans 100 m behind the car (smoke run 2026-10-11).
     Training egomotion is smooth odometry too. The plan is also tracked in
     this odometry frame. GNSS is only used, through a complementary filter
     with the same odometry, to find the car on the route for the nav text.
  3. **Navigation text** (Alpamayo 1.5's ``<|route_start|>`` conditioning), in
     upstream's demo phrasing "Turn left in 30m": from the leaderboard's dense
     route, the next junction LEFT/RIGHT RoadOption within ALPAMAYO_NAV_RANGE m
     of arc length; "in 0m" while inside the junction. Straight / lane-follow /
     lane changes get no nav text (the demo set has only turn instructions).
     ALPAMAYO_NAV=0 disables it.
  4. **Control.** The 64-pose plan is kept in world coordinates and
     re-expressed every tick. Steering: TransFuser-style PID toward an aim
     point at arc length clip(AIM_GAIN*speed + AIM_MIN, AIM_MIN, AIM_MAX) m along the
     plan. Speed: mean plan speed over the next 1 s of plan time (whole-plan
     mean while standing, because a standing diffusion plan's first poses are
     noise), capped at ALPAMAYO_SPEED_MAX_KMH (default 15). Same controller
     family as the ReCogDrive adapter.
  5. **Cadence.** Inference every ALPAMAYO_INFER_EVERY sim ticks (20 Hz);
     default 2 = every 0.1 s of game time, i.e. once per model frame, as
     Carlamayo's sync closed loop does (it ticks CARLA at 10 Hz, infers every tick).
"""

from __future__ import annotations

import atexit
import json
import math
import os
import secrets
import subprocess
import time
from collections import deque
from multiprocessing.connection import Client
from pathlib import Path

import carla
import cv2
import numpy as np

from leaderboard.autoagents import autonomous_agent
from agents.navigation.local_planner import RoadOption


def _env(name, default):
    v = os.environ.get(name, "")
    return v if v != "" else default


HERE = Path(__file__).resolve().parent
ALPAMAYO_ROOT = _env("ALPAMAYO_ROOT", "")
ALPAMAYO_CKPT = _env("ALPAMAYO_CKPT", "")
ALPAMAYO_PYTHON = _env("ALPAMAYO_PYTHON", "")

INFER_EVERY = max(1, int(_env("ALPAMAYO_INFER_EVERY", "2")))
SEED = int(_env("ALPAMAYO_SEED", "0"))
NAV = _env("ALPAMAYO_NAV", "1") != "0"
NAV_RANGE = float(_env("ALPAMAYO_NAV_RANGE", "50"))
# Steering lookahead, metres from the ego origin (rear axle):
#   aim = clip(AIM_GAIN * speed + AIM_MIN, AIM_MIN, AIM_MAX)
# Was clip(speed + 1, 3.5, 8). Route 3 (2026-10-11): the plan curved correctly
# left, but at 0.7 m/s the 3.5 m aim point (1.3 m ahead of the camera) sat on
# the plan's still-straight first metres, steer was -0.16, and the car ran
# straight onto the sidewalk into a wall. A longer floor reaches the curve.
AIM_GAIN = float(_env("ALPAMAYO_AIM_GAIN", "1.0"))
AIM_MIN = float(_env("ALPAMAYO_AIM_MIN", "6.0"))
AIM_MAX = float(_env("ALPAMAYO_AIM_MAX", "12.0"))
# Ceiling on the plan-derived target speed, km/h (0 = none). This map is a
# tight town; a lower speed also gives the controller time on bends. Caps the
# TARGET only, so the plan's shape -- and the steering -- is untouched. Can
# trade collisions for MinSpeedTest penalties (scored against traffic speed).
SPEED_MAX = float(_env("ALPAMAYO_SPEED_MAX_KMH", "15")) / 3.6
PULLAWAY_SPEED = float(_env("ALPAMAYO_PULLAWAY_SPEED", "0.5"))
BRAKE_GAIN = float(_env("ALPAMAYO_BRAKE_GAIN", "4.0"))
SERVER_WAIT_S = float(_env("ALPAMAYO_SERVER_WAIT_S", "1200"))
# Complementary-filter gain pulling the odometry-propagated route position
# toward GNSS each tick (20 Hz): ~1 s time constant, enough to cancel drift.
FUSE_GAIN = float(_env("ALPAMAYO_FUSE_GAIN", "0.05"))
# Primed ego history (opt-in; 0 = off). While the car's real speed is below
# PRIME_BELOW m/s, the model is shown a FAKE history: a straight line driven at
# PRIME_SPEED m/s, instead of the true (standing) odometry. The planner otherwise
# reads its own standstill as "keep standing" and never pulls away; same idea as
# a2e's A2E_PRIME_HISTORY. Only the model input changes -- control and the
# world-frame plan still use the real pose. Report runs with it as
# "Alpamayo + primed history", not as the model's unaided driving.
PRIME_SPEED = float(_env("ALPAMAYO_PRIME_SPEED", "0"))
PRIME_BELOW = float(_env("ALPAMAYO_PRIME_BELOW", "1.0"))

SIM_HZ = 20
FRAME_TICKS = [6, 4, 2, 0]                    # t-0.3 .. t0 at 10 Hz
HIST_TICKS = list(range(30, -1, -2))          # 16 poses, t-1.5 .. t0 at 10 Hz
PLAN_DT = 0.1                                 # 64 poses, 10 Hz
CAM_W = int(_env("ALPAMAYO_CAM_W", "1280"))
CAM_H = int(_env("ALPAMAYO_CAM_H", "720"))
CAM_FOV = 120.0
CAM_X, CAM_Z = 1.50, 2.40                     # Carlamayo front-wide mount (roof)
# ALPAMAYO_CAMERAS=front (default): front-wide only, as upstream index 1.
# ALPAMAYO_CAMERAS=4: Alpamayo 1.5's own four-camera input, canonical indices
# [0, 1, 2, 6] = cross-left, front-wide, cross-right, front-tele, rig poses from
# aveeslab/Carlamayo (_rigs.FOUR_CAMERA_RIG; CARLA frame, y right, all z=2.4).
# Sent camera-major in ascending index order, as the training loader does.
#   (sensor id, upstream camera index, x, y, yaw, hFOV)
_RIGS = {
    "front": [("CAM_FRONT", 1, CAM_X, 0.0, 0.0, CAM_FOV)],
    "4": [("CAM_CROSS_LEFT", 0, 1.0, -0.5, -60.0, 120.0),
          ("CAM_FRONT", 1, CAM_X, 0.0, 0.0, CAM_FOV),
          ("CAM_CROSS_RIGHT", 2, 1.0, 0.5, 60.0, 120.0),
          ("CAM_FRONT_TELE", 6, CAM_X, 0.0, 0.0, 30.0)],
}
CAMERAS = _RIGS[_env("ALPAMAYO_CAMERAS", "front")]
GNSS_X = -1.4                                 # ~rear axle; the ego origin
EARTH_RADIUS_EQUA = 6378137.0

VIDEO = _env("ALPAMAYO_VIDEO", "1") != "0"
VIDEO_DIR = _env("ALPAMAYO_VIDEO_DIR", "")
VIDEO_FPS = int(_env("ALPAMAYO_VIDEO_FPS", "10"))
VIDEO_W, VIDEO_H = 1280, 720                  # the front view (trajectory overlay)
# Thumbnails of the other cameras below the front view (4-camera rig only).
# ALPAMAYO_VIDEO_STRIP=0 records the front FPV + trajectory overlay alone.
STRIP_H = 240 if len(CAMERAS) > 1 and _env("ALPAMAYO_VIDEO_STRIP", "1") != "0" else 0
LOG_DIR = _env("ALPAMAYO_LOG_DIR", "")


# --------------------------------------------------------------------------- #
# Model server (one per evaluator process, shared by all routes)
# --------------------------------------------------------------------------- #
class _Server:
    def __init__(self):
        for key, val in (("ALPAMAYO_ROOT", ALPAMAYO_ROOT), ("ALPAMAYO_CKPT", ALPAMAYO_CKPT),
                         ("ALPAMAYO_PYTHON", ALPAMAYO_PYTHON)):
            if not val:
                raise RuntimeError(f"{key} is not set; set it in tritrack.env or run via "
                                   "baselines/run_alpamayo.sh.")
        if not (Path(ALPAMAYO_ROOT) / "src" / "alpamayo1_5" / "helper.py").is_file():
            raise RuntimeError(f"ALPAMAYO_ROOT={ALPAMAYO_ROOT} is not the alpamayo1.5 checkout.")
        if not (Path(ALPAMAYO_CKPT) / "model.safetensors.index.json").is_file():
            raise RuntimeError(f"ALPAMAYO_CKPT={ALPAMAYO_CKPT} has no model.safetensors.index.json.")
        # AF_UNIX paths are limited to 107 bytes, so not under the scratch dir.
        self.sock = f"/dev/shm/tritrack_alpamayo_{os.getpid()}.sock"
        for old in Path("/dev/shm").glob("tritrack_alpamayo_*.sock"):    # left by killed runs
            try:
                os.kill(int(old.stem.rsplit("_", 1)[1]), 0)
            except ProcessLookupError:
                old.unlink(missing_ok=True)
            except (ValueError, PermissionError):
                pass
        key = secrets.token_hex(16)
        env = dict(os.environ)
        env.update(
            ALPAMAYO_AUTHKEY=key, PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1",
            PYTHONPATH=str(Path(ALPAMAYO_ROOT) / "src"),
            # Freed blocks are returned as whole segments: the phase swap frees
            # and re-allocates ~4.3 GiB per inference, and without this the
            # caching allocator's slack sits on VRAM CARLA needs.
            PYTORCH_CUDA_ALLOC_CONF=_env("ALPAMAYO_ALLOC_CONF", "expandable_segments:True"),
        )
        # The evaluator's own LD_LIBRARY_PATH / PYTHONPATH are for py3.10.
        env.pop("LD_LIBRARY_PATH", None)
        cmd = [ALPAMAYO_PYTHON, str(HERE / "alpamayo_server.py"),
               "--socket", self.sock, "--ckpt", ALPAMAYO_CKPT]
        if _env("ALPAMAYO_SWAP", "1") == "0":
            cmd.append("--no-swap")
        print(f"[tritrack] starting Alpamayo server: {' '.join(cmd)}", flush=True)
        self.proc = subprocess.Popen(cmd, env=env)
        atexit.register(self.close)
        t0 = time.time()
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Alpamayo server exited with code {self.proc.returncode} "
                                   "during startup (see its log above)")
            try:
                self.conn = Client(self.sock, family="AF_UNIX", authkey=key.encode())
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.time() - t0 > SERVER_WAIT_S:
                    self.close()
                    raise RuntimeError("Alpamayo server did not come up in time")
                time.sleep(1.0)
        self.call({"cmd": "ping"})
        print(f"[tritrack] Alpamayo server ready after {time.time() - t0:.0f}s", flush=True)

    def call(self, req):
        if self.proc.poll() is not None:
            raise RuntimeError(f"Alpamayo server died (exit {self.proc.returncode})")
        self.conn.send(req)
        rep = self.conn.recv()
        if "error" in rep:
            raise RuntimeError(f"Alpamayo server: {rep['error']}")
        return rep

    def close(self):
        proc = getattr(self, "proc", None)
        if proc is None or proc.poll() is not None:
            return
        try:
            self.conn.send({"cmd": "quit"})
            proc.wait(timeout=30)
        except Exception:
            proc.kill()
        try:
            os.remove(self.sock)
        except OSError:
            pass


_SERVER = None


def _server():
    global _SERVER
    if _SERVER is None:
        _SERVER = _Server()
    return _SERVER


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
class _PID:
    def __init__(self, kp, ki, kd, n=20):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.window = deque([0.0] * n, maxlen=n)

    def step(self, error):
        self.window.append(error)
        integral = float(np.mean(self.window))
        derivative = self.window[-1] - self.window[-2]
        return self.kp * error + self.ki * integral + self.kd * derivative


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _to_local(poses, origin):
    """World (x, y, theta) right-handed -> origin-relative (x fwd, y left, dtheta)."""
    c, s = math.cos(origin[2]), math.sin(origin[2])
    d = np.asarray(poses, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    x = c * d[:, 0] + s * d[:, 1]
    y = -s * d[:, 0] + c * d[:, 1]
    return np.stack([x, y, _wrap(d[:, 2])], axis=1)


def _to_world(local_xy, origin):
    c, s = math.cos(origin[2]), math.sin(origin[2])
    x = origin[0] + c * local_xy[:, 0] - s * local_xy[:, 1]
    y = origin[1] + s * local_xy[:, 0] + c * local_xy[:, 1]
    return np.stack([x, y], axis=1)


def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


_TURNS = {RoadOption.LEFT: "left", RoadOption.RIGHT: "right"}


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #
def get_entry_point():
    return "AlpamayoTriTrackAgent"


class AlpamayoTriTrackAgent(autonomous_agent.AutonomousAgent):

    def setup(self, path_to_conf_file):
        self.track = autonomous_agent.Track.SENSORS
        # The evaluator appends "+<save_name>" to --agent-config before every route.
        self.save_name = str(path_to_conf_file).split("+")[-1] or f"route_{int(time.time())}"
        self.server = _server()
        self.initialized = False
        self.step = -1
        self.frames = {c[0]: deque(maxlen=FRAME_TICKS[0] + 1) for c in CAMERAS}
        self.hist = deque(maxlen=HIST_TICKS[0] + 1)   # odometry poses
        self.odom = None                              # (x, y, theta), odometry frame
        self.fused = None                             # (x, y) world, GNSS + odometry
        self.plan_world = None                        # (64, 2) world xy of the last plan
        self.plan_step = 0
        self.primed = False
        self._speed = 0.0
        self.nav_text = None
        self.cot = ""
        self.turn = _PID(1.25, 0.75, 0.3, 20)         # TransFuser gains
        self.speed_pid = _PID(5.0, 0.5, 1.0, 20)
        self.infer_ms = deque(maxlen=200)
        self._video = None
        self._log = None
        self._ctrl_log = None                         # per-tick controls, <stem>.ctrl.jsonl

    # ------------------------------------------------------------------ #
    def sensors(self):
        return [
            {"type": "sensor.camera.rgb", "x": x, "y": y, "z": CAM_Z,
             "roll": 0.0, "pitch": 0.0, "yaw": yaw,
             "width": CAM_W, "height": CAM_H, "fov": fov, "id": sid}
            for sid, _, x, y, yaw, fov in CAMERAS
        ] + [
            {"type": "sensor.other.imu", "x": GNSS_X, "y": 0.0, "z": 0.0,
             "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "sensor_tick": 0.05, "id": "IMU"},
            {"type": "sensor.other.gnss", "x": GNSS_X, "y": 0.0, "z": 0.0,
             "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "sensor_tick": 0.01, "id": "GPS"},
            {"type": "sensor.speedometer", "reading_frequency": 20, "id": "SPEED"},
        ]

    # ------------------------------------------------------------------ #
    def _init(self):
        # complete_scene_3's geoReference is +lat_0=0 +lon_0=0, so CARLA's GNSS
        # is a plain Mercator projection about (0, 0). Any residual constant
        # offset is fitted from the plan's own world coordinates and checked.
        dense = getattr(self, "_plan_gps_HACK", None) or self._global_plan
        g = np.array([self._gps_to_world(np.array([p["lat"], p["lon"]])) for p, _ in self._global_plan])
        w = np.array([[t.location.x, -t.location.y] for t, _ in self._global_plan_world_coord])
        self.gnss_offset = (w - g).mean(axis=0)
        resid = np.linalg.norm(w - g - self.gnss_offset, axis=1)
        print(f"[alpamayo] gnss->world offset ({self.gnss_offset[0]:.2f}, {self.gnss_offset[1]:.2f}) m, "
              f"residual max {resid.max():.3f} m", flush=True)
        if resid.max() > 1.0:
            print("[alpamayo] WARNING: GNSS conversion is not a pure offset -- geoReference changed?",
                  flush=True)
        pts, opts = [], []
        for p, opt in dense:
            xy = self._gps_to_world(np.array([p["lat"], p["lon"]])) + self.gnss_offset
            if pts and np.linalg.norm(xy - pts[-1]) < 0.05:
                continue
            pts.append(xy)
            opts.append(opt)
        self.route_xy = np.array(pts)
        self.route_opt = opts
        seg = np.linalg.norm(np.diff(self.route_xy, axis=0), axis=1)
        self.route_s = np.concatenate([[0.0], np.cumsum(seg)])
        self.route_i = 0
        n_turns = sum(1 for a, b in zip(opts, opts[1:]) if b in _TURNS and a != b)
        print(f"[alpamayo] dense route {len(pts)} pts, {self.route_s[-1]:.0f} m, {n_turns} junction turns; "
              f"nav={'on' if NAV else 'off'} infer_every={INFER_EVERY} aim=[{AIM_MIN:g},{AIM_MAX:g}] m "
              f"v_max={SPEED_MAX * 3.6:g} km/h", flush=True)
        self._open_outputs()
        self.initialized = True

    @staticmethod
    def _gps_to_world(gps):
        """GNSS -> right-handed world (x, y_left), i.e. CARLA (x, -y), for lat_ref=lon_ref=0."""
        lat, lon = gps[0], gps[1]
        x = lon * math.pi * EARTH_RADIUS_EQUA / 180.0
        y = EARTH_RADIUS_EQUA * math.log(math.tan((90.0 + lat) * math.pi / 360.0))
        return np.array([x, y])

    def _navigation(self, pos):
        """Upstream-style nav text for the next junction turn, or None."""
        xy, s = self.route_xy, self.route_s
        lo = self.route_i
        hi = min(len(xy), lo + 400)                     # progress only forward
        i = lo + int(np.argmin(np.linalg.norm(xy[lo:hi] - pos, axis=1)))
        self.route_i = i
        # Inside a turn: say it until the turn's RoadOption segment ends.
        if self.route_opt[i] in _TURNS:
            return f"Turn {_TURNS[self.route_opt[i]]} in 0m"
        for j in range(i + 1, len(xy)):
            d = s[j] - s[i]
            if d > NAV_RANGE:
                break
            if self.route_opt[j] in _TURNS:
                return f"Turn {_TURNS[self.route_opt[j]]} in {int(round(d))}m"
        return None

    # ------------------------------------------------------------------ #
    def _request(self, cur_pose):
        picked = []
        for sid, *_ in CAMERAS:                                       # camera-major
            frames = list(self.frames[sid])
            picked += [frames[max(0, len(frames) - 1 - k)] for k in FRAME_TICKS]
        stack = np.ascontiguousarray(np.stack(picked))                # (4 * n_cam, H, W, 3) RGB
        hist = list(self.hist)
        poses = np.array([hist[max(0, len(hist) - 1 - k)] for k in HIST_TICKS])
        local = _to_local(poses, cur_pose)
        self.primed = PRIME_SPEED > 0 and self._speed < PRIME_BELOW
        if self.primed:
            # x fwd, y left, heading 0: k ticks ago the car was k/20 s * v behind
            local = np.array([[-PRIME_SPEED * k / SIM_HZ, 0.0, 0.0] for k in HIST_TICKS])
        hist_xyz = [[float(x), float(y), 0.0] for x, y, _ in local]
        hist_rot = [_rot_z(float(h)) for _, _, h in local]
        return {"frames": stack.tobytes(), "n_frames": stack.shape[0], "h": stack.shape[1],
                "w": stack.shape[2], "camera_indices": [c[1] for c in CAMERAS],
                "hist_xyz": hist_xyz, "hist_rot": hist_rot, "nav": self.nav_text,
                "seed": SEED * 1_000_003 + self.step}, local

    def _control(self, plan_local, t_since, speed):
        """PID on the plan (x fwd, y left), t_since = seconds since it was made."""
        pts = np.vstack([[0.0, 0.0], plan_local])
        # Plan speed per 0.1 s step, from its own (re-expressed) poses.
        v_steps = np.linalg.norm(np.diff(pts, axis=0), axis=1) / PLAN_DT
        k0 = min(int(t_since / PLAN_DT), len(v_steps) - 1)
        v_near = float(np.mean(v_steps[k0:k0 + 10]))
        v_all = float(np.mean(v_steps[k0:]))
        if plan_local[-1, 0] <= 0:                     # plan ends behind us: stop
            v_near = v_all = 0.0
        desired = max(v_near, v_all) if speed < PULLAWAY_SPEED else v_near
        if SPEED_MAX > 0.0:
            desired = min(desired, SPEED_MAX)

        # Aim point: arc length along the part of the plan still ahead of us.
        ahead = plan_local[k0:]
        path = np.vstack([[0.0, 0.0], ahead])
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(seg)])
        aim_dist = float(np.clip(AIM_GAIN * speed + AIM_MIN, AIM_MIN, AIM_MAX))
        if arc[-1] < 1.0:                              # standing plan: hold the wheel
            aim = np.array([aim_dist, 0.0])
        elif arc[-1] <= aim_dist:
            aim = path[-1]
        else:
            i = int(np.searchsorted(arc, aim_dist))
            t = (aim_dist - arc[i - 1]) / max(seg[i - 1], 1e-6)
            aim = path[i - 1] + t * (path[i] - path[i - 1])
        angle = -math.degrees(math.atan2(aim[1], aim[0])) / 90.0        # y left -> CARLA steer right +
        steer = float(np.clip(self.turn.step(angle), -1.0, 1.0))

        if desired < 0.4:
            braking, brake = True, 1.0
        elif speed > 1.1 * desired:
            braking = True
            brake = float(np.clip((speed - desired) / BRAKE_GAIN, 0.2, 1.0))
        else:
            braking, brake = False, 0.0
        delta = float(np.clip(desired - speed, 0.0, 0.25))
        throttle = 0.0 if braking else float(np.clip(self.speed_pid.step(delta), 0.0, 0.75))
        if braking:
            self.speed_pid.step(0.0)
        return steer, throttle, brake, desired, aim

    # ------------------------------------------------------------------ #
    def run_step(self, input_data, timestamp):
        if not self.initialized:
            self._init()
        self.step += 1

        for sid, *_ in CAMERAS:
            self.frames[sid].append(cv2.cvtColor(input_data[sid][1][:, :, :3], cv2.COLOR_BGR2RGB))
        bgr = input_data["CAM_FRONT"][1][:, :, :3]
        gps = input_data["GPS"][1][:2]
        speed = float(input_data["SPEED"][1]["speed"])
        self._speed = speed
        compass = input_data["IMU"][1][-1]
        if math.isnan(compass):
            compass = 0.0
        gnss = self._gps_to_world(gps) + self.gnss_offset
        theta = _wrap(math.pi / 2 - compass)                        # right-handed, CCW from +x
        step_xy = speed / SIM_HZ * np.array([math.cos(theta), math.sin(theta)])
        if self.odom is None:
            self.odom = np.array([0.0, 0.0, theta])
            self.fused = gnss.copy()
        else:
            self.odom[:2] += step_xy
            self.odom[2] = theta
            self.fused += step_xy
            self.fused += FUSE_GAIN * (gnss - self.fused)
        cur_pose = self.odom.copy()
        self.hist.append(cur_pose)
        self._world = (float(self.fused[0]), float(self.fused[1]), theta)
        nav = self._navigation(self.fused) if NAV else None

        if self.plan_world is None or self.step % INFER_EVERY == 0:
            self.nav_text = nav
            req, hist_local = self._request(cur_pose)
            t0 = time.time()
            rep = self.server.call(req)
            self.infer_ms.append((time.time() - t0) * 1000)
            plan_local = np.asarray(rep["xyz"], dtype=np.float64)[:, :2]
            self.plan_world = _to_world(plan_local, cur_pose)
            self.plan_step = self.step
            self.cot = rep.get("cot", "")
            self._log_step(timestamp, speed, cur_pose, hist_local, plan_local, rep)
            if self.step % 200 == 0:
                print(f"[alpamayo] step {self.step} t={timestamp:.1f}s v={speed:.1f} "
                      f"nav={self.nav_text!r} infer={np.mean(self.infer_ms):.0f}ms "
                      f"plan_end=({plan_local[-1, 0]:.1f},{plan_local[-1, 1]:.1f}) cot={self.cot!r}",
                      flush=True)
        plan_local = _to_local(np.column_stack([self.plan_world, np.zeros(len(self.plan_world))]),
                               cur_pose)[:, :2]
        t_since = (self.step - self.plan_step) / SIM_HZ

        steer, throttle, brake, desired, aim = self._control(plan_local, t_since, speed)
        control = carla.VehicleControl(steer=steer, throttle=throttle, brake=brake)
        self._video_write(bgr, plan_local, aim, speed, desired, control)
        if self._ctrl_log is not None:
            self._ctrl_log.write(json.dumps({
                "step": self.step, "t": round(float(timestamp), 2), "v": round(speed, 2),
                "v_target": round(desired, 2), "steer": round(steer, 3), "throttle": round(throttle, 3),
                "brake": round(brake, 2), "aim": [round(float(aim[0]), 2), round(float(aim[1]), 2)],
                "t_plan": round(t_since, 2)}) + "\n")
        return control

    # ------------------------------------------------------------------ #
    def _open_outputs(self):
        stem = "".join(c if c.isalnum() or c in "_.-" else "_" for c in self.save_name)[:120]
        if LOG_DIR:
            Path(LOG_DIR).mkdir(parents=True, exist_ok=True)
            self._log = open(Path(LOG_DIR) / f"{stem}.jsonl", "a")
            self._ctrl_log = open(Path(LOG_DIR) / f"{stem}.ctrl.jsonl", "a")
            with open(Path(LOG_DIR) / f"{stem}.route.json", "w") as fh:
                json.dump({"route_xy": np.round(self.route_xy, 3).tolist(),
                           "route_opt": [str(o).split(".")[-1] for o in self.route_opt]}, fh)
        if VIDEO and VIDEO_DIR:
            Path(VIDEO_DIR).mkdir(parents=True, exist_ok=True)
            path = Path(VIDEO_DIR) / f"{stem}.mp4"
            try:
                self._video = subprocess.Popen(
                    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                     "-s", f"{VIDEO_W}x{VIDEO_H + STRIP_H}", "-r", str(VIDEO_FPS), "-i", "-",
                     "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(path)],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                print(f"[alpamayo] video -> {path}", flush=True)
            except Exception as exc:
                print(f"[alpamayo] video disabled ({exc})", flush=True)
                self._video = None

    def _log_step(self, ts, speed, pose, hist_local, plan_local, rep):
        if self._log is None:
            return
        rec = {"step": self.step, "t": round(float(ts), 2), "v": round(speed, 2),
               "pose": [round(float(x), 3) for x in self._world], "odom": [round(float(x), 3) for x in pose],
               "nav": self.nav_text,
               "cot": rep.get("cot", ""), "ms": round(self.infer_ms[-1], 1),
               "server_ms": round(rep.get("ms", 0.0), 1), "n_tokens": rep.get("n_tokens"),
               "peak_gib": round(rep.get("peak_gib", 0.0), 2),
               "primed": bool(self.primed), "hist": np.round(hist_local, 2).tolist(), "plan": np.round(plan_local, 2).tolist()}
        self._log.write(json.dumps(rec) + "\n")
        self._log.flush()

    def _video_write(self, bgr, plan_local, aim, speed, desired, control):
        if self._video is None or self.step % max(1, SIM_HZ // VIDEO_FPS):
            return
        try:
            frame = cv2.resize(bgr, (VIDEO_W, VIDEO_H), interpolation=cv2.INTER_AREA)
            f = (VIDEO_W / 2) / math.tan(math.radians(CAM_FOV) / 2)
            cam_fwd = CAM_X - GNSS_X                    # camera ahead of the ego origin
            # Predicted trajectory (ego-frame ground plane, re-expressed every
            # tick): a line shaded green (now) -> yellow (6.4 s), a white dot
            # per second of plan time, the controller's aim point in red.
            def proj(x, y):
                d = x - cam_fwd
                if d <= 0.5:
                    return None
                return int(VIDEO_W / 2 + f * (-y) / d), int(VIDEO_H / 2 + f * CAM_Z / d)

            n = len(plan_local)
            prev = None
            for k, (x, y) in enumerate(plan_local):
                uv = proj(x, y)
                if uv is not None and prev is not None:
                    a_ = k / max(n - 1, 1)
                    cv2.line(frame, prev, uv, (0, int(255 - 40 * a_), int(255 * a_)), 4, cv2.LINE_AA)
                if uv is not None and (k + 1) % 10 == 0:
                    cv2.circle(frame, uv, 5, (255, 255, 255), -1, cv2.LINE_AA)
                prev = uv
            uv = proj(aim[0], aim[1])
            if uv is not None:
                cv2.circle(frame, uv, 7, (0, 0, 255), -1, cv2.LINE_AA)
            cot = self.cot or ""
            wrapped, line = [], ""
            for word in cot.split():
                if len(line) + len(word) + 1 > 85:
                    wrapped.append(line)
                    line = word
                else:
                    line = f"{line} {word}".strip()
            if line:
                wrapped.append(line)
            lines = [f"v {speed:4.1f}  v* {desired:4.1f}  st {control.steer:+.2f} "
                     f"th {control.throttle:.2f} br {control.brake:.1f}  nav: {self.nav_text or '-'}" + (f"  [PRIMED hist {PRIME_SPEED:.1f} m/s]" if self.primed else "")] + wrapped[:3]
            for k, txt in enumerate(lines):
                yy = 34 + 30 * k
                cv2.putText(frame, txt, (16, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(frame, txt, (16, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
            if STRIP_H:
                # cross-left | front-tele | cross-right, as the car sees them now
                others = [c[0] for c in CAMERAS if c[0] != "CAM_FRONT"]
                order = [o for o in ("CAM_CROSS_LEFT", "CAM_FRONT_TELE", "CAM_CROSS_RIGHT") if o in others]
                tw = VIDEO_W // len(order)
                strip = np.zeros((STRIP_H, VIDEO_W, 3), np.uint8)
                for k, sid in enumerate(order):
                    th = cv2.resize(self.frames[sid][-1], (tw, STRIP_H), interpolation=cv2.INTER_AREA)
                    strip[:, k * tw:(k + 1) * tw] = cv2.cvtColor(th, cv2.COLOR_RGB2BGR)
                    cv2.putText(strip, sid[4:].lower().replace("_", "-"), (k * tw + 8, 24),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                frame = np.vstack([frame, strip])
            self._video.stdin.write(frame.tobytes())
        except Exception:
            self._close_video()

    def _close_video(self):
        proc, self._video = self._video, None
        if proc is None:
            return
        try:
            proc.stdin.close()
            proc.wait(timeout=120)
        except Exception:
            proc.kill()

    def destroy(self):
        self._close_video()
        for name in ("_log", "_ctrl_log"):
            fh = getattr(self, name)
            if fh is not None:
                fh.close()
                setattr(self, name, None)
        if self.infer_ms:
            print(f"[alpamayo] mean inference {np.mean(self.infer_ms):.0f} ms over "
                  f"{len(self.infer_ms)} recent calls", flush=True)
        # The server (and its weights) stay up for the next route.


if _env("ALPAMAYO_PRELOAD", "1") != "0":
    print("[tritrack] Alpamayo: starting model server (once per run, not per route)", flush=True)
    _server()
