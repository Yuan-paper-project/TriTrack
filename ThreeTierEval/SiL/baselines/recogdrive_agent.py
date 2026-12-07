"""TriTrack adapter for ReCogDrive (xiaomi-research/recogdrive, ICLR 2026).

ReCogDrive = an InternVL3-8B driving VLM whose last hidden states condition a
small DiT diffusion planner. Upstream ships **no CARLA agent**: the README lists
the Bench2Drive evaluation framework as unreleased, and the only published
checkpoints are the NAVSIM ones. So unlike the SimLingo / ORION / MindDrive
shims, this file *is* the closed-loop agent. What it reuses verbatim from the
checkout, and what it has to supply itself, is kept strictly apart:

From upstream, unmodified (imported from ``$RECOGDRIVE_ROOT``):
  * ``ReCogDriveAgent.forward()`` -- the prompt text, the InternVL3 dynamic
    tiling (``load_image``, max 12 tiles + thumbnail), the system message, the
    2800-token left padding, the hidden-state hand-off and the DDIM sampler;
  * ``ReCogDriveAgent.initialize()`` -- checkpoint loading.
  Precision is upstream's: VLM in bf16, planner in fp32.

Supplied here (no upstream reference exists -- these are our choices):
  1. **Sensors.** One front RGB camera. Resolution and FOV copy NAVSIM's
     ``cam_f0`` (1920x1080, ~63.7 deg hFOV, nuPlan intrinsics fx~1545) because
     that is what the checkpoint was trained on; the mount (x=0.80, z=1.60) is
     Bench2Drive's CAM_FRONT. The image is JPEG-round-tripped like NAVSIM's
     sensor blobs. GNSS + IMU + speedometer give the ego state -- no privileged
     actor state is used for driving.
  2. **NAVSIM ego status from CARLA.** NAVSIM's frame is the rear axle,
     x forward, y LEFT, heading counter-clockwise. CARLA is left-handed (y
     right, yaw clockwise), so y and heading are negated. The GNSS sensor sits
     at x=-1.4 (Bench2Drive's convention), i.e. close to the rear axle.
       - history: 4 poses at t = -1.5, -1.0, -0.5, 0 s (NAVSIM's 2 Hz,
         ``num_history_frames=4``), relative to the current pose; padded with
         the oldest pose at route start (a standing car, as in NAVSIM);
       - velocity: (speedometer, 0); acceleration: IMU (ax, -ay), EMA-smoothed
         and clipped (the spawn drop spikes it);
       - driving command: NAVSIM one-hot [left, straight, right, unknown].
         ``RECOGDRIVE_CMD_MODE=geometry``: from the full-resolution route's
         heading change / lateral offset ~4 s ahead, matching how NAVSIM
         labels its data (any bend is a turn). ``roadoption`` (the first
         bench100 run, 2026-10-05): from the leaderboard RoadOptions --
         LANEFOLLOW became "straight" even on bends, and the model drove
         straight off them.
  3. **Control.** The 8 output poses (0.5 s apart, 4 s) are tracked with a
     TransFuser-style PID: steer toward an aim point on the path at an arc
     length that grows with speed, speed toward the mean speed over the first
     second of the plan. No creep/unblock heuristics.
  4. **Inference cadence.** ``RECOGDRIVE_INFER_EVERY`` sim ticks (20 Hz). In
     between, the last plan is re-expressed in the current ego frame.

The model is built once at import (outside the evaluator's per-route watchdog)
and reused across routes. ``baselines/run_recogdrive.sh`` wires this up.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
import types
from collections import deque
from pathlib import Path

import carla
import cv2
import numpy as np
import torch
from scipy.optimize import fsolve

from leaderboard.autoagents import autonomous_agent
from agents.navigation.local_planner import RoadOption

# --------------------------------------------------------------------------- #
# Locate the checkout and import upstream without nuplan-devkit / NAVSIM data
# --------------------------------------------------------------------------- #
_root = os.environ.get("RECOGDRIVE_ROOT")
if not _root:
    raise RuntimeError("RECOGDRIVE_ROOT is not set; set it in tritrack.env or run "
                       "via baselines/run_recogdrive.sh.")
RECOGDRIVE_ROOT = Path(_root).resolve()
if not (RECOGDRIVE_ROOT / "navsim" / "agents" / "recogdrive" / "recogdrive_agent.py").is_file():
    raise RuntimeError(f"RECOGDRIVE_ROOT={RECOGDRIVE_ROOT} is not the ReCogDrive repo.")
if str(RECOGDRIVE_ROOT) not in sys.path:
    sys.path.append(str(RECOGDRIVE_ROOT))        # append: never shadow the leaderboard


class _Stub:
    """Placeholder for NAVSIM/nuPlan names used only by training and RL code."""

    def __init__(self, *args, **kwargs):
        pass


def _install_stubs():
    """Satisfy the module-level imports of the recogdrive package.

    ``recogdrive_diffusion_planner.py`` and ``recogdrive_agent.py`` import
    NAVSIM's dataloader, PDM scorer/simulator and nuPlan's TrajectorySampling
    at the top of the file. Those are used by the GRPO reward and training
    data paths only, never by inference -- except that ``GRPOConfig``'s
    default factory *calls* ``PDMScorerConfig()``, so every stub is a class.
    The real ``navsim`` and ``navsim.agents`` packages (empty __init__) stay
    real so ``navsim.agents.recogdrive`` resolves to the checkout.
    """
    stub_modules = [
        "navsim.common", "navsim.common.dataclasses", "navsim.common.dataloader",
        "navsim.evaluate", "navsim.evaluate.pdm_score",
        "navsim.planning", "navsim.planning.training",
        "navsim.planning.training.abstract_feature_target_builder",
        "navsim.planning.simulation", "navsim.planning.simulation.planner",
        "navsim.planning.simulation.planner.pdm_planner",
        "navsim.planning.simulation.planner.pdm_planner.scoring",
        "navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer",
        "navsim.planning.simulation.planner.pdm_planner.simulation",
        "navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator",
        "nuplan", "nuplan.planning", "nuplan.planning.simulation",
        "nuplan.planning.simulation.trajectory",
        "nuplan.planning.simulation.trajectory.trajectory_sampling",
    ]
    for name in stub_modules:
        if name in sys.modules:
            continue
        mod = types.ModuleType(name)
        mod.__path__ = []                                   # behave as a package
        mod.__getattr__ = lambda attr, _n=name: (           # PEP 562
            _Stub if not attr.startswith("__") else (_ for _ in ()).throw(AttributeError(attr)))
        sys.modules[name] = mod

    class AbstractAgent(torch.nn.Module):                   # real one is nn.Module + ABC
        def __init__(self, requires_scene: bool = False):
            super().__init__()
            self.requires_scene = requires_scene

    abstract = types.ModuleType("navsim.agents.abstract_agent")
    abstract.AbstractAgent = AbstractAgent
    abstract.AgentInput = _Stub
    sys.modules["navsim.agents.abstract_agent"] = abstract


_install_stubs()
from navsim.agents.recogdrive.recogdrive_agent import ReCogDriveAgent  # noqa: E402


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def _env(name, default):
    v = os.environ.get(name, "")
    return v if v != "" else default


VLM_PATH = _env("RECOGDRIVE_VLM", str(RECOGDRIVE_ROOT / "ckpts" / "ReCogDrive-VLM-8B"))
PLANNER_CKPT = _env("RECOGDRIVE_CKPT", str(RECOGDRIVE_ROOT / "ckpts" / "ReCogDrive-8B-RL"
                                            / "ReCogDrive_Diffusion_Planner_8B_RL.ckpt"))
INFER_EVERY = max(1, int(_env("RECOGDRIVE_INFER_EVERY", "2")))
CMD_LOOKAHEAD = float(_env("RECOGDRIVE_CMD_LOOKAHEAD", "20"))
# How the NAVSIM driving command is derived (see _command_geometry):
#   roadoption -- from the leaderboard RoadOptions (LANEFOLLOW -> straight).
#                 Wrong on bends: NAVSIM labels any bend as a turn.
#   geometry   -- from the route's own shape over the next ~4 s of travel.
CMD_MODE = _env("RECOGDRIVE_CMD_MODE", "roadoption").lower()
# Fitted on ReCogDrive's NAVSIM training labels (13,311 samples): "heading of
# the path 4 s ahead, +-10 deg" reproduces 90.1% of the labels; the best
# lateral-offset rule only 83.7%, and NAVSIM has no samples where the two
# disagree (S-bends). v1 (heading 15 deg OR lateral 3 m) flickered LEFT/RIGHT
# on route 1's S-bend.
CMD_TURN_DEG = float(_env("RECOGDRIVE_CMD_TURN_DEG", "10"))
# A new command must hold this many sim ticks before it is passed on. NAVSIM's
# labels come from a smooth 4 s future and do not flip several times a second.
CMD_DEBOUNCE_TICKS = int(_env("RECOGDRIVE_CMD_DEBOUNCE_TICKS", "10"))      # 0.5 s
# Lookahead = distance covered in NAVSIM's 4 s horizon at the current speed,
# floored for a standing start. A 20 m floor (first try) announced bends
# NAVSIM would not yet label as turns, and the model turned in early.
CMD_MIN_LOOKAHEAD = float(_env("RECOGDRIVE_CMD_MIN_LOOKAHEAD", "8"))
SEED = int(_env("RECOGDRIVE_SEED", "0"))
# GiB of VRAM to claim for the inference activation peak at load time, before
# CARLA exists. 0 disables it (the historical behaviour).
# Why: the weights are not what runs out. They load fine; what fails is a
# ~100 MiB allocation inside the forward pass, after CARLA has taken ~6.4 GiB
# and grown further loading the map. PyTorch's caching allocator keeps freed
# blocks in its own pool rather than handing them back to the driver, so
# allocating-then-freeing this much while the card is still empty means the
# real forward passes are served from our pool instead of racing CARLA for
# what is left. Needs the agent module to be imported BEFORE the evaluator
# launches the server -- see TRITRACK_PRELOAD_AGENT in tritrack/run_evaluation.py.
RESERVE_GIB = float(_env("RECOGDRIVE_RESERVE_GIB", "0"))
# Longitudinal target. "nearterm" tracks the plan's next-1 s speed once moving
# so the model's own deceleration reaches the pedals; "max" restores the
# pre-2026-10-09 max(v1, v4) behaviour for comparison. Below PULLAWAY_SPEED the
# whole-plan target is used either way, because a standing diffusion plan's
# first poses are noise. BRAKE_GAIN: overspeed in m/s that means full brake.
SPEED_MODE = _env("RECOGDRIVE_SPEED_MODE", "nearterm").lower()
PULLAWAY_SPEED = float(_env("RECOGDRIVE_PULLAWAY_SPEED", "0.5"))
BRAKE_GAIN = float(_env("RECOGDRIVE_BRAKE_GAIN", "4.0"))
# Steering lookahead: aim_dist = clip(AIM_GAIN*speed + 1, 3.5, AIM_MAX) metres.
# Defaults reproduce the pre-2026-10-09 behaviour (1.0, 8.0).
AIM_GAIN = float(_env("RECOGDRIVE_AIM_GAIN", "1.0"))
AIM_MAX = float(_env("RECOGDRIVE_AIM_MAX", "8.0"))
# Hard ceiling on the target speed, in km/h. 0 = no cap (the default, i.e. the
# model's own plan decides). Applied after the plan-derived target.
SPEED_MAX = float(_env("RECOGDRIVE_SPEED_MAX_KMH", "0")) / 3.6
DEBUG_POSE = _env("RECOGDRIVE_DEBUG_POSE", "0") == "1"

SIM_HZ = 20                                   # leaderboard fixed_delta_seconds = 0.05
HIST_STEPS = [30, 20, 10, 0]                  # ticks back: -1.5, -1.0, -0.5, 0 s
# NAVSIM cam_f0 geometry. The RESOLUTION is overridable, the FOV deliberately
# is not: fewer pixels only changes how finely the same view is sampled, while
# a different FOV would change the view itself.
# Why it is a knob: InternVL tiles the frame into 448 px cells, and 1920x1080
# lands on a 4x2 grid -> 8 tiles + thumbnail = 2304 image tokens, which with
# upstream's 2800-token left padding is a ~5100-token sequence. The activation
# peak of that forward pass (812 MiB in one block, measured 2026-10-09) does
# not fit a 24 GB card alongside CARLA's ~6 GiB. 1024x512 is 3 tiles / 768
# tokens -> ~3570. Keep the 16:9 aspect: CARLA's fov is HORIZONTAL, so the
# vertical FOV follows w/h, and 1024x512 (2.00) silently crops it 38.5 -> 34.5
# deg, losing road surface near the car. 1024x576 is the same token saving with
# the trained geometry intact. (SimLingo's 1024x512 is NOT a precedent: its rig
# is natively 2:1 at fov 110.)
CAM_W = int(_env("RECOGDRIVE_CAM_W", "1920"))
CAM_H = int(_env("RECOGDRIVE_CAM_H", "1080"))
CAM_FOV = 63.7
CAM_X, CAM_Z = 0.80, 1.60                     # Bench2Drive CAM_FRONT mount
GNSS_X = -1.4                                 # ~rear axle; NAVSIM's ego origin
EARTH_RADIUS_EQUA = 6378137.0

VIDEO = _env("RECOGDRIVE_VIDEO", "1") != "0"
VIDEO_DIR = _env("RECOGDRIVE_VIDEO_DIR", "")
VIDEO_FPS = int(_env("RECOGDRIVE_VIDEO_FPS", "10"))
VIDEO_W, VIDEO_H = 1280, 720
LOG_DIR = _env("RECOGDRIVE_LOG_DIR", "")


# --------------------------------------------------------------------------- #
# Build once
# --------------------------------------------------------------------------- #
_MODEL = None


def _build_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    for p, what in ((VLM_PATH + "/config.json", "VLM"), (PLANNER_CKPT, "planner checkpoint")):
        if not os.path.isfile(p):
            raise RuntimeError(f"ReCogDrive {what} not found: {p}")
    t0 = time.time()
    # torch>=2.6 loads weights_only by default; the Lightning checkpoint also
    # pickles its omegaconf hyper-parameters. Allowlist exactly those container
    # types (from torch.serialization.get_unsafe_globals_in_checkpoint) instead
    # of falling back to weights_only=False.
    import collections
    import typing
    import omegaconf
    torch.serialization.add_safe_globals([
        omegaconf.dictconfig.DictConfig, omegaconf.listconfig.ListConfig,
        omegaconf.base.Metadata, omegaconf.base.ContainerMetadata,
        omegaconf.nodes.AnyNode, typing.Any, collections.defaultdict,
        list, dict, int])
    # Upstream's 8B NAVSIM eval: dit_type small, ddim, internvl, single cam.
    # vlm_size MUST be 'large' for the 8B VLM (3584-d hidden states): with the
    # yaml default 'small', initialize()'s shape filter silently drops the
    # feature_encoder weights and the planner runs on a random projection.
    agent = ReCogDriveAgent(
        trajectory_sampling=None, vlm_path=VLM_PATH, checkpoint_path=PLANNER_CKPT,
        cam_type="single", vlm_type="internvl", dit_type="small",
        sampling_method="ddim", cache_mode=False, cache_hidden_state=False,
        grpo=False, vlm_size="large")
    agent.initialize()

    # initialize() loads with strict=False after a shape filter; verify that
    # every planner tensor really came from the checkpoint.
    sd = torch.load(PLANNER_CKPT, map_location="cpu")["state_dict"]
    ck = {(k[6:] if k.startswith("agent.") else k): v for k, v in sd.items()}
    own = agent.action_head.state_dict()
    missing = [k for k in own if "action_head." + k not in ck]
    mism = [k for k in own if "action_head." + k in ck and ck["action_head." + k].shape != own[k].shape]
    differ = [k for k in own if "action_head." + k in ck and ck["action_head." + k].shape == own[k].shape
              and not torch.equal(ck["action_head." + k].to(own[k].device, own[k].dtype), own[k])]
    # Buffers the sampler recomputes from its config (DDIM schedule) may be
    # absent from the checkpoint; learned weights may not.
    learned_missing = [k for k in missing if not k.startswith(("ddim_", "ddpm_", "eta."))]
    print(f"[tritrack] ReCogDrive planner: {len(own)} tensors, missing={len(missing)} "
          f"(learned {len(learned_missing)}), shape-mismatch={len(mism)}, not-loaded={len(differ)}",
          flush=True)
    if learned_missing or mism or differ:
        raise RuntimeError(f"planner checkpoint did not load cleanly: missing={learned_missing[:8]} "
                           f"mismatch={mism[:8]} differ={differ[:8]}")
    del sd, ck
    agent.eval()
    _MODEL = agent
    print(f"[tritrack] ReCogDrive ready in {time.time() - t0:.0f}s; "
          f"GPU mem {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
    if RESERVE_GIB > 0:
        try:
            _buf = torch.empty(int(RESERVE_GIB * 2**30), dtype=torch.uint8, device="cuda")
            del _buf        # back to OUR pool, not to the driver; no empty_cache()
            print(f"[tritrack] ReCogDrive reserved {RESERVE_GIB:.2f} GiB for activations "
                  f"(pool now {torch.cuda.memory_reserved() / 2**30:.2f} GiB)", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"[tritrack] WARNING: could not reserve {RESERVE_GIB:.2f} GiB; "
                  "continuing without a reservation", flush=True)
    return agent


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


class _RoutePlanner:
    """Bench2Drive/TransFuser route planner over the downsampled GNSS plan."""

    def __init__(self, min_distance=4.0, max_distance=50.0):
        self.route = deque()
        self.min_distance, self.max_distance = min_distance, max_distance

    def set_route(self, plan):
        self.route = deque(plan)                       # [(xy ndarray, RoadOption)]

    def run_step(self, pos):
        if len(self.route) == 1:
            return self.route[0], self.route[0]
        to_pop, farthest, cum = 0, -np.inf, 0.0
        for i in range(1, len(self.route)):
            if cum > self.max_distance:
                break
            cum += np.linalg.norm(self.route[i][0] - self.route[i - 1][0])
            d = np.linalg.norm(self.route[i][0] - pos)
            if d <= self.min_distance and d > farthest:
                farthest, to_pop = d, i
        for _ in range(to_pop):
            if len(self.route) > 2:
                self.route.popleft()
        return self.route[0], self.route[1]


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _to_local(poses, origin):
    """World (x, y, theta) right-handed -> origin-relative (x fwd, y left, dtheta)."""
    c, s = math.cos(origin[2]), math.sin(origin[2])
    d = np.asarray(poses, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    x = c * d[:, 0] + s * d[:, 1]
    y = -s * d[:, 0] + c * d[:, 1]
    return np.stack([x, y, _wrap(d[:, 2])], axis=1)


def _to_world(local, origin):
    c, s = math.cos(origin[2]), math.sin(origin[2])
    x = origin[0] + c * local[:, 0] - s * local[:, 1]
    y = origin[1] + s * local[:, 0] + c * local[:, 1]
    return np.stack([x, y, _wrap(local[:, 2] + origin[2])], axis=1)


_CMD_NAMES = ["LEFT", "STRAIGHT", "RIGHT", "UNKNOWN"]
_TURN_LEFT = (RoadOption.LEFT, RoadOption.CHANGELANELEFT)
_TURN_RIGHT = (RoadOption.RIGHT, RoadOption.CHANGELANERIGHT)


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #
def get_entry_point():
    return "ReCogDriveTriTrackAgent"


class ReCogDriveTriTrackAgent(autonomous_agent.AutonomousAgent):

    def setup(self, path_to_conf_file):
        self.track = autonomous_agent.Track.SENSORS
        # The evaluator appends "+<save_name>" (route_town_scenario_weather_time)
        # to --agent-config before every route.
        self.save_name = str(path_to_conf_file).split("+")[-1] or f"route_{int(time.time())}"
        self.model = _build_model()
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        self.initialized = False
        self.step = -1
        self.hist = deque(maxlen=HIST_STEPS[0] + 1)
        self.acc = np.zeros(2)
        self.plan_world = None                        # (8, 3) world poses of last plan
        self.last_cmd = 1
        self.turn = _PID(1.25, 0.75, 0.3, 20)         # TransFuser gains
        self.speed_pid = _PID(5.0, 0.5, 1.0, 20)
        self.meta = {}
        self.infer_ms = deque(maxlen=200)
        self._tmpdir = tempfile.mkdtemp(prefix="recogdrive_", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
        self._img_path = os.path.join(self._tmpdir, "cam_f0.jpg")
        self._video = None
        self._log = None

    # ------------------------------------------------------------------ #
    def sensors(self):
        return [
            {"type": "sensor.camera.rgb", "x": CAM_X, "y": 0.0, "z": CAM_Z,
             "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
             "width": CAM_W, "height": CAM_H, "fov": CAM_FOV, "id": "CAM_F0"},
            {"type": "sensor.other.imu", "x": GNSS_X, "y": 0.0, "z": 0.0,
             "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "sensor_tick": 0.05, "id": "IMU"},
            {"type": "sensor.other.gnss", "x": GNSS_X, "y": 0.0, "z": 0.0,
             "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "sensor_tick": 0.01, "id": "GPS"},
            {"type": "sensor.speedometer", "reading_frequency": 20, "id": "SPEED"},
        ]

    # ------------------------------------------------------------------ #
    def _init(self):
        # GNSS reference from the first plan node (same solve as Bench2Drive's
        # UniAD/VAD/MindDrive agents).
        try:
            locx = self._global_plan_world_coord[0][0].location.x
            locy = self._global_plan_world_coord[0][0].location.y
            lon, lat = self._global_plan[0][0]["lon"], self._global_plan[0][0]["lat"]
            R = EARTH_RADIUS_EQUA

            def eqs(v):
                x, y = v
                return [lon * math.cos(x * math.pi / 180) - (locx * x * 180) / (math.pi * R)
                        - math.cos(x * math.pi / 180) * y,
                        math.log(math.tan((lat + 90) * math.pi / 360)) * R * math.cos(x * math.pi / 180)
                        + locy - math.cos(x * math.pi / 180) * R * math.log(math.tan((90 + x) * math.pi / 360))]
            self.lat_ref, self.lon_ref = fsolve(eqs, [0, 0])
        except Exception as exc:                                  # pragma: no cover
            print(f"[recogdrive] lat/lon ref solve failed ({exc}); using 0,0", flush=True)
            self.lat_ref, self.lon_ref = 0.0, 0.0
        plan = [(self._gps_to_world(np.array([p["lat"], p["lon"]])), cmd) for p, cmd in self._global_plan]
        # The lat/lon-ref solve can land on a different origin than the map's
        # (2026-10-05: x off by ~64 m). Everything downstream is relative, so a
        # constant offset is harmless -- a scale error would not be. Fit the
        # offset from the plan's own world coordinates (handed to every agent)
        # and report the residual, which must be ~0.
        try:
            g = np.array([xy for xy, _ in plan])
            w = np.array([[t.location.x, -t.location.y] for t, _ in self._global_plan_world_coord])
            self.gnss_offset = (w - g).mean(axis=0)
            resid = np.linalg.norm(w - g - self.gnss_offset, axis=1)
            print(f"[recogdrive] gnss->world offset ({self.gnss_offset[0]:.2f}, {self.gnss_offset[1]:.2f}) m, "
                  f"residual max {resid.max():.3f} m over {len(g)} plan nodes", flush=True)
            if resid.max() > 1.0:
                print("[recogdrive] WARNING: GNSS conversion is not a pure offset -- scale error?", flush=True)
            plan = [(xy + self.gnss_offset, cmd) for xy, cmd in plan]
        except Exception as exc:                                  # pragma: no cover
            print(f"[recogdrive] gnss offset fit failed ({exc})", flush=True)
            self.gnss_offset = np.zeros(2)
        self.planner = _RoutePlanner(4.0, 50.0)
        self.planner.set_route(plan)
        # Full-resolution route (the leaderboard passes it to set_global_plan;
        # the base class keeps it next to the 50 m-downsampled copy).
        dense = [self._gps_to_world(np.array([g["lat"], g["lon"]])) + self.gnss_offset
                 for g, _ in getattr(self, "_plan_gps_HACK", None) or self._global_plan]
        pts = [dense[0]]
        for q in dense[1:]:
            if np.linalg.norm(q - pts[-1]) > 0.05:
                pts.append(q)
        self.route_xy = np.array(pts)
        seg = np.linalg.norm(np.diff(self.route_xy, axis=0), axis=1)
        self.route_s = np.concatenate([[0.0], np.cumsum(seg)])
        self.route_i = 0
        self._cmd_cur, self._cmd_pend, self._cmd_pend_n = 1, None, 0
        print(f"[recogdrive] command mode={CMD_MODE}; dense route {len(self.route_xy)} pts, "
              f"{self.route_s[-1]:.0f} m", flush=True)
        self._open_outputs()
        self.initialized = True

    def _gps_to_world(self, gps):
        """GNSS -> right-handed world (x, y_left) -- i.e. CARLA (x, -y)."""
        lat, lon = gps[0], gps[1]
        scale = math.cos(self.lat_ref * math.pi / 180.0)
        my = math.log(math.tan((lat + 90) * math.pi / 360.0)) * (EARTH_RADIUS_EQUA * scale)
        mx = (lon * (math.pi * EARTH_RADIUS_EQUA * scale)) / 180.0
        y_carla = scale * EARTH_RADIUS_EQUA * math.log(math.tan((90.0 + self.lat_ref) * math.pi / 360.0)) - my
        x = mx - scale * self.lon_ref * math.pi * EARTH_RADIUS_EQUA / 180.0
        return np.array([x, -y_carla])

    # ------------------------------------------------------------------ #
    def _command(self, pos, theta):
        (_, cur), (nxt_xy, nxt) = self.planner.run_step(pos)
        if cur in (RoadOption.LEFT, RoadOption.RIGHT):
            opt = cur
        elif np.linalg.norm(nxt_xy - pos) < CMD_LOOKAHEAD and (nxt in _TURN_LEFT or nxt in _TURN_RIGHT):
            opt = nxt
        else:
            opt = RoadOption.LANEFOLLOW
        idx = 0 if opt in _TURN_LEFT else 2 if opt in _TURN_RIGHT else 1
        return idx, cur, nxt

    def _command_geometry(self, pos, theta, speed):
        """NAVSIM-style command from the route's shape ahead.

        NAVSIM labels a sample by what the expert's next 4 s look like: in
        ReCogDrive's own NAVSIM training set (13k samples) GO STRAIGHT turns
        by < 10 deg in 94% of samples and > 30 deg in 0.6%, while TURN
        LEFT/RIGHT have a median of 29 deg. So: take the route point the car
        would reach in ~4 s (4*speed, CMD_MIN_LOOKAHEAD..40 m), and call it a turn if the route's
        heading there differs from the ego heading by more than
        CMD_TURN_DEG; debounced by CMD_DEBOUNCE_TICKS.
        """
        xy, s_arr = self.route_xy, self.route_s
        lo = self.route_i
        hi = min(len(xy), lo + 400)                     # progress only forward
        i = lo + int(np.argmin(np.linalg.norm(xy[lo:hi] - pos, axis=1)))
        self.route_i = i
        d = float(np.clip(4.0 * speed, CMD_MIN_LOOKAHEAD, 40.0))
        j = int(np.searchsorted(s_arr, s_arr[i] + d))
        j = min(j, len(xy) - 1)
        k0 = max(j - 1, 0) if j == len(xy) - 1 else j
        k1 = min(k0 + 1, len(xy) - 1)
        if k1 == k0:
            k0 = max(k0 - 1, 0)
        tangent = xy[k1] - xy[k0]
        dh = math.degrees(_wrap(math.atan2(tangent[1], tangent[0]) - theta))
        c, sn = math.cos(theta), math.sin(theta)
        rel = xy[j] - pos
        lat = -sn * rel[0] + c * rel[1]                  # + = left
        raw = 0 if dh > CMD_TURN_DEG else 2 if dh < -CMD_TURN_DEG else 1
        if raw == self._cmd_cur:
            self._cmd_pend, self._cmd_pend_n = None, 0
        elif raw == self._cmd_pend:
            self._cmd_pend_n += 1
            if self._cmd_pend_n >= CMD_DEBOUNCE_TICKS:
                self._cmd_cur, self._cmd_pend, self._cmd_pend_n = raw, None, 0
        else:
            self._cmd_pend, self._cmd_pend_n = raw, 1
        self._cmd_geo = (round(dh, 1), round(lat, 2), round(d, 1), raw)
        return self._cmd_cur

    def _features(self, cur_pose, cmd_idx, speed):
        hist = list(self.hist)
        picked = [hist[max(0, len(hist) - 1 - k)] for k in HIST_STEPS]
        local = _to_local(np.array(picked), cur_pose).astype(np.float32)
        cmd = np.zeros(4, dtype=np.float32)
        cmd[cmd_idx] = 1.0
        vel = np.array([speed, 0.0], dtype=np.float32)
        acc = self.acc.astype(np.float32)
        path = torch.tensor([ord(c) for c in self._img_path], dtype=torch.long)
        # Same keys, shapes and dtypes as ReCogDriveFeatureBuilder.compute_features
        # (cache_hidden_state=False), plus the batch dim compute_trajectory adds.
        return {
            "history_trajectory": torch.from_numpy(local).unsqueeze(0),
            "high_command_one_hot": torch.from_numpy(cmd).unsqueeze(0),
            "status_feature": torch.from_numpy(np.concatenate([cmd, vel, acc])).unsqueeze(0),
            "image_path_tensor": path.unsqueeze(0),
        }, local

    # ------------------------------------------------------------------ #
    def _control(self, plan_local, speed):
        """TransFuser-style PID on the rear-axle-frame plan (x fwd, y left)."""
        pts = np.vstack([[0.0, 0.0], plan_local[:, :2]])
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(seg)])
        # Target speed from the plan: v1 = mean speed over the first 1.0 s,
        # v4 = mean speed over the whole 4 s. Which one is used depends on
        # whether the car is moving -- see SPEED_MODE below. From standstill the
        # model plans a pull-away whose first poses jitter around (often
        # slightly behind) the origin -- diffusion noise -- so a 1 s-only target
        # braked forever (2026-10-05 smoke run: plan ended 7.8 m ahead, car
        # never moved). Stopping still works: it needs the whole plan, not just
        # its start, to stay put. Only forward progress counts as speed.
        wp1, wp8 = plan_local[1, :2], plan_local[-1, :2]
        v1 = float(np.linalg.norm(wp1)) if wp1[0] > 0 else 0.0
        v4 = float(np.linalg.norm(wp8)) / 4.0 if wp8[0] > 0 else 0.0
        # max(v1, v4) was the 2026-10-05 fix for "braked forever at standstill",
        # and it also made slowing down impossible: it always keeps the FASTER
        # of the two, so whenever the model plans to decelerate (v1 > v4) the
        # slow-down never reaches the pedals. Route 3 on 2026-10-09: the model
        # planned to slow on 25 of 33 moving ticks, brake fired on 0 of 638, and
        # the car accelerated to 8.2 m/s into a left bend and left the road.
        # Keep the whole-plan target only while stopped -- that is the case the
        # jitter argument actually covers -- and track the near-term speed once
        # moving, so a planned slow-down can take effect.
        if SPEED_MODE == "max" or speed < PULLAWAY_SPEED:
            desired_speed = max(v1, v4)
        else:
            desired_speed = v1
        # Pure-pursuit lookahead. The 8.0 m cap was too short for this plan
        # shape: the diffusion plan is nearly straight for its first few metres
        # and does its turning further out (route 3, 2026-10-09: plan endpoint
        # 10.5 m to the left while the point 7.3 m along was almost dead ahead),
        # so the controller sampled the straight part, steered -0.06, and ran
        # wide over a left bend it had correctly been told about. A longer
        # lookahead reaches the curved part of the plan. Too long cuts corners,
        # so this is a knob, not a new constant.
        # Governor on the plan-derived target. The model asks for speeds suited
        # to NAVSIM's open roads (11.6 m/s measured on route 3, 2026-10-09, with
        # 5 collisions); this map is a tight town. Capping the TARGET, not the
        # plan, leaves the trajectory shape -- and therefore the steering --
        # untouched. NOTE this can trade collision penalties for MinSpeedTest
        # ones, which score against surrounding traffic, not an absolute speed.
        if SPEED_MAX > 0.0:
            desired_speed = min(desired_speed, SPEED_MAX)
        aim_dist = float(np.clip(AIM_GAIN * speed + 1.0, 3.5, AIM_MAX))
        if arc[-1] < 1.0:                                              # standing plan: hold wheel
            aim = np.array([aim_dist, 0.0])
        elif arc[-1] <= aim_dist:
            aim = pts[-1]
        else:
            i = int(np.searchsorted(arc, aim_dist))
            t = (aim_dist - arc[i - 1]) / max(seg[i - 1], 1e-6)
            aim = pts[i - 1] + t * (pts[i] - pts[i - 1])
        angle = -math.degrees(math.atan2(aim[1], aim[0])) / 90.0        # y left -> CARLA steer right +
        steer = float(np.clip(self.turn.step(angle), -1.0, 1.0))

        # Proportional braking. The old all-or-nothing 1.0 was only ever reached
        # with a target biased high by max(), i.e. almost never; with a target
        # that can now fall below the current speed, slamming full brake on every
        # small overspeed would stop the car dead instead of settling it.
        if desired_speed < 0.4:
            braking, brake = True, 1.0                      # model asks for a stop
        elif speed > 1.1 * desired_speed:
            braking = True
            brake = float(np.clip((speed - desired_speed) / BRAKE_GAIN, 0.2, 1.0))
        else:
            braking, brake = False, 0.0
        delta = float(np.clip(desired_speed - speed, 0.0, 0.25))
        throttle = 0.0 if braking else float(np.clip(self.speed_pid.step(delta), 0.0, 0.75))
        if braking:
            self.speed_pid.step(0.0)
        return steer, throttle, brake, desired_speed, aim

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def run_step(self, input_data, timestamp):
        if not self.initialized:
            self._init()
        self.step += 1

        rgb = input_data["CAM_F0"][1][:, :, :3]                     # BGR
        gps = input_data["GPS"][1][:2]
        speed = float(input_data["SPEED"][1]["speed"])
        imu = input_data["IMU"][1]
        compass = imu[-1]
        if math.isnan(compass):
            compass = 0.0
        pos = self._gps_to_world(gps) + self.gnss_offset
        theta = _wrap(math.pi / 2 - compass)                        # right-handed, CCW from +x
        cur_pose = np.array([pos[0], pos[1], theta])
        self._world_pose = cur_pose      # logged, so a plan can be put back into world coords
        self.hist.append(cur_pose)
        a = np.array([imu[0], -imu[1]], dtype=np.float64)
        if np.all(np.isfinite(a)):
            self.acc = np.clip(0.9 * self.acc + 0.1 * a, -6.0, 6.0)

        cmd_idx, cur_opt, nxt_opt = self._command(pos, theta)     # keeps the planner stepping
        if CMD_MODE == "geometry":
            cmd_idx = self._command_geometry(pos, theta, speed)

        if DEBUG_POSE and self.step % 40 == 0:
            self._debug_pose(cur_pose)

        if self.plan_world is None or self.step % INFER_EVERY == 0:
            ok, buf = cv2.imencode(".jpg", rgb, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            with open(self._img_path, "wb") as fh:
                fh.write(buf.tobytes())
            feats, hist_local = self._features(cur_pose, cmd_idx, speed)
            t0 = time.time()
            out = self.model.forward(feats)
            torch.cuda.synchronize()
            self.infer_ms.append((time.time() - t0) * 1000)
            plan_local = out["pred_traj"].float().cpu().numpy()[0]     # (8, 3) x fwd, y left, heading
            self.plan_world = _to_world(plan_local.astype(np.float64), cur_pose)
            self._pending_log = (timestamp, cmd_idx, cur_opt, nxt_opt, speed, hist_local, plan_local)
            if self.step % 200 == 0:
                print(f"[recogdrive] step {self.step} t={timestamp:.1f}s cmd={_CMD_NAMES[cmd_idx]} "
                      f"v={speed:.1f} infer={np.mean(self.infer_ms):.0f}ms "
                      f"plan_end=({plan_local[-1, 0]:.1f},{plan_local[-1, 1]:.1f})", flush=True)
        plan_local = _to_local(self.plan_world, cur_pose)

        steer, throttle, brake, desired, aim = self._control(plan_local, speed)
        control = carla.VehicleControl(steer=steer, throttle=throttle, brake=brake)
        if getattr(self, "_pending_log", None) is not None:
            self._log_step(*self._pending_log, ctrl=(steer, throttle, brake, desired))
            self._pending_log = None
        self._video_write(rgb, plan_local, aim, cmd_idx, speed, desired, control)
        return control

    # ------------------------------------------------------------------ #
    def _debug_pose(self, cur_pose):
        try:
            tf = self.hero_actor.get_transform()
            # GNSS sits at x=-1.4 in the vehicle frame
            yaw = math.radians(tf.rotation.yaw)
            gx = tf.location.x + GNSS_X * math.cos(yaw)
            gy = tf.location.y + GNSS_X * math.sin(yaw)
            print(f"[recogdrive][pose] gnss=({cur_pose[0]:.2f},{cur_pose[1]:.2f},{math.degrees(cur_pose[2]):.1f}) "
                  f"truth=({gx:.2f},{-gy:.2f},{-tf.rotation.yaw:.1f})", flush=True)
        except Exception as exc:
            print(f"[recogdrive][pose] {exc}", flush=True)

    def _open_outputs(self):
        stem = "".join(c if c.isalnum() or c in "_.-" else "_" for c in self.save_name)[:120]
        if LOG_DIR:
            Path(LOG_DIR).mkdir(parents=True, exist_ok=True)
            self._log = open(Path(LOG_DIR) / f"{stem}.jsonl", "a")
        if VIDEO and VIDEO_DIR:
            Path(VIDEO_DIR).mkdir(parents=True, exist_ok=True)
            path = Path(VIDEO_DIR) / f"{stem}.mp4"
            try:
                self._video = subprocess.Popen(
                    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                     "-s", f"{VIDEO_W}x{VIDEO_H}", "-r", str(VIDEO_FPS), "-i", "-",
                     "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(path)],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                print(f"[recogdrive] video -> {path}", flush=True)
            except Exception as exc:
                print(f"[recogdrive] video disabled ({exc})", flush=True)
                self._video = None

    def _log_step(self, ts, cmd_idx, cur_opt, nxt_opt, speed, hist_local, plan_local, ctrl=None):
        if self._log is None:
            return
        rec = {"step": self.step, "t": round(float(ts), 2), "cmd": _CMD_NAMES[cmd_idx],
               "opt_cur": str(cur_opt).split(".")[-1], "opt_next": str(nxt_opt).split(".")[-1],
               "v": round(speed, 2), "acc": [round(float(x), 2) for x in self.acc],
               "hist": np.round(hist_local, 2).tolist(), "plan": np.round(plan_local, 2).tolist(),
               "ms": round(self.infer_ms[-1], 1)}
        # Ego world pose, so an offline check can transform `plan` (ego frame)
        # back into world coordinates and ask whether the PLAN itself leaves the
        # road -- which is the only way to tell a bad trajectory from a good one
        # the controller failed to track.
        if getattr(self, "_world_pose", None) is not None:
            rec["pose"] = [round(float(x), 3) for x in self._world_pose]
        if getattr(self, "_cmd_geo", None) is not None:
            rec["cmd_geo"] = list(self._cmd_geo)            # (dheading deg, lateral m, lookahead m, raw cmd)
        if ctrl is not None:
            rec.update(steer=round(ctrl[0], 3), throttle=round(ctrl[1], 3),
                       brake=round(ctrl[2], 1), v_target=round(ctrl[3], 2))
        self._log.write(json.dumps(rec) + "\n")
        self._log.flush()
        if not getattr(self, "_route_dumped", False) and getattr(self, "route_xy", None) is not None:
            self._route_dumped = True
            try:
                with open(str(self._log.name) + ".route.json", "w") as fh:
                    json.dump({"route_xy": np.round(self.route_xy, 3).tolist()}, fh)
            except Exception:
                pass

    def _video_write(self, rgb, plan_local, aim, cmd_idx, speed, desired, control):
        if self._video is None or self.step % max(1, SIM_HZ // VIDEO_FPS):
            return
        try:
            frame = cv2.resize(rgb, (VIDEO_W, VIDEO_H), interpolation=cv2.INTER_AREA)
            f = (VIDEO_W / 2) / math.tan(math.radians(CAM_FOV) / 2)
            cam_fwd = CAM_X - GNSS_X                    # camera ahead of the rear axle
            for (x, y), col in [((p[0], p[1]), (0, 255, 0)) for p in plan_local] + [((aim[0], aim[1]), (0, 0, 255))]:
                d = x - cam_fwd
                if d > 0.5:
                    u = int(VIDEO_W / 2 + f * (-y) / d)
                    v = int(VIDEO_H / 2 + f * CAM_Z / d)
                    if 0 <= u < VIDEO_W and 0 <= v < VIDEO_H:
                        cv2.circle(frame, (u, v), 6, col, -1)
            txt = (f"cmd {_CMD_NAMES[cmd_idx]}  v {speed:4.1f}  v* {desired:4.1f}  "
                   f"st {control.steer:+.2f} th {control.throttle:.2f} br {control.brake:.0f}")
            cv2.putText(frame, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
            cv2.putText(frame, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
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
        if self._log is not None:
            self._log.close()
            self._log = None
        if self.infer_ms:
            print(f"[recogdrive] mean inference {np.mean(self.infer_ms):.0f} ms over "
                  f"{len(self.infer_ms)} recent calls", flush=True)
        try:
            os.remove(self._img_path)
            os.rmdir(self._tmpdir)
        except OSError:
            pass
        # empty_cache() would hand the reservation back to the driver, where
        # CARLA is free to take it and the next route OOMs again.
        if RESERVE_GIB <= 0:
            torch.cuda.empty_cache()


if _env("RECOGDRIVE_PRELOAD", "1") != "0":
    print("[tritrack] ReCogDrive preloading model (once per run, not per route)", flush=True)
    _build_model()
