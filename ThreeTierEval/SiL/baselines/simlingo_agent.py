"""TriTrack adapter for the SimLingo VLA.

TriTrack evaluates plain in-process ``AutonomousAgent`` subclasses, and SimLingo
ships one: ``team_code/agent_simlingo.py`` -> ``LingoAgent``. It cannot be handed
to ``--agent`` directly, though, because it only imports and runs from inside its
own repository:

* it imports ``team_code.*`` and ``simlingo_training.*`` as top-level packages,
  and ``agent_simlingo`` additionally does a bare ``import scenario_logger`` —
  so the repo root *and* ``team_code/`` both have to be on ``sys.path``;
* the InternVL2 vision backbone is loaded from the **relative** path
  ``pretrained/<variant>``, so the process working directory must be the repo
  root;
* ``setup()`` reads ``$SAVE_PATH`` (string-concatenated, so it wants a trailing
  separator) and ``$ROUTES``.

This shim does all of that at import time, so nothing under
``vla_benchmarking/simlingo/`` has to be edited — the same reason TriTrack
monkey-patches Bench2Drive instead of forking it.

The repo root is **appended** to ``sys.path``, never prepended: it carries its
own ``leaderboard/`` and ``scenario_runner/`` trees, and those would shadow the
vendored Bench2Drive copies TriTrack scores with.

Point ``--agent-config`` at ``pytorch_model.pt``; the agent reads the training
config from ``<ckpt>/../../../.hydra/config.yaml`` next to it. ``baselines/
run_simlingo.sh`` wires all of this up.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import carla
import cv2
import numpy as np

_simlingo_root = os.environ.get("SIMLINGO_ROOT")
if not _simlingo_root:
    raise RuntimeError(
        "SIMLINGO_ROOT is not set. The SimLingo tree does not travel with this "
        "repo, so there is no default; set it in tritrack.env (see "
        "tritrack.env.example) or run via baselines/run_simlingo.sh.")

SIMLINGO_ROOT = Path(_simlingo_root).resolve()

if not (SIMLINGO_ROOT / "team_code" / "agent_simlingo.py").is_file():
    raise RuntimeError(
        f"SIMLINGO_ROOT={SIMLINGO_ROOT} does not look like the SimLingo repo "
        f"(no team_code/agent_simlingo.py). Set SIMLINGO_ROOT.")

for _entry in (SIMLINGO_ROOT, SIMLINGO_ROOT / "team_code"):
    if str(_entry) not in sys.path:
        sys.path.append(str(_entry))          # append — see the module docstring

# Where the agent drops visualisations / metric_info.json. It builds paths by
# string concatenation (`os.environ['SAVE_PATH'] + save_name`), hence the
# trailing separator.
_save_path = os.environ.get("SAVE_PATH") or str(
    SIMLINGO_ROOT / "eval_results" / "tritrack" / "viz") + os.sep
if not _save_path.endswith(os.sep):
    _save_path += os.sep
os.environ["SAVE_PATH"] = _save_path
Path(_save_path).mkdir(parents=True, exist_ok=True)

# Only used to name the agent's own debug directory; harmless if unset, but the
# evaluator knows the route file and the agent does not.
os.environ.setdefault("ROUTES", "")

#: First-person video with the trajectories overlaid, one mp4 per route — see
#: `_FpvVideoMixin`. Resolved here, before the chdir below, so a relative path
#: means relative to where the evaluator was started, not to $SIMLINGO_ROOT.
_FPV_VIDEO_DIR = (Path(os.environ["SIMLINGO_FPV_VIDEO"]).resolve()
                  if os.environ.get("SIMLINGO_FPV_VIDEO") else None)
#: Render every Nth tick. At the 20 Hz sim step, 2 gives a 10 fps video that
#: plays back in game time.
_FPV_EVERY = max(1, int(os.environ.get("SIMLINGO_FPV_EVERY", "2") or "2"))
_FPV_KEEP_FRAMES = os.environ.get("SIMLINGO_FPV_KEEP_FRAMES", "0") == "1"
#: Which overlay layers to draw, comma-separated, default all:
#: ref (reference route), path (pred_route), wps (pred_speed_wps),
#: targets, hud (legend + control readout), lang (commentary bar).
#: e.g. SIMLINGO_FPV_LAYERS=path -> the camera image plus the predicted path only.
_FPV_LAYERS = set((os.environ.get("SIMLINGO_FPV_LAYERS") or
                   "ref,path,wps,targets,hud,lang").replace(" ", "").split(","))
#: Also save the untouched camera frame per video frame (<frames>/raw/), so a
#: different overlay can be re-rendered later from overlay.jsonl without a rerun.
_FPV_SAVE_RAW = os.environ.get("SIMLINGO_FPV_SAVE_RAW", "0") == "1"

# `pretrained/InternVL2-1B` is resolved relative to the CWD. TriTrack resolves
# --routes/--checkpoint to absolute paths before this module is imported, so
# moving the CWD here is safe.
os.chdir(SIMLINGO_ROOT)

from team_code import agent_simlingo as _agent_simlingo  # noqa: E402
from team_code.agent_simlingo import LingoAgent  # noqa: E402,F401

# SimLingo's own per-5-step visualiser: front camera with the predicted route
# (red), predicted speed waypoints (green), target point (blue) and the model's
# language output. It is a module-level constant there, so it has to be flipped
# before setup() runs — which is here, since the evaluator imports this module
# before instantiating the agent. Off by default: it writes a 1024px PNG every
# 5 ticks. This is the only way to tell "model commanded a stop" apart from
# "model got garbage input", so reach for it whenever the ego will not drive.
if os.environ.get("SIMLINGO_DEBUG_VIZ", "0") == "1":
    _agent_simlingo.DEBUG = True
    print("[tritrack] SimLingo DEBUG viz on -> "
          f"{_save_path}<route>/debug_viz/.../images", flush=True)


#: Desired speed below which SimLingo's PID controller brakes instead of easing
#: off the throttle — ``config.brake_speed``, used once, at
#: ``team_code/agent_simlingo.py:817``::
#:
#:     brake = ((desired_speed < self.config.brake_speed) or ...)
#:
#: Upstream sets 0.4 m/s, and on ``complete_scene_3`` that threshold is most of
#: why the ego crawls. Whenever the policy predicts a speed under 0.4 m/s —
#: creeping into a junction, easing past an obstacle — the controller does not
#: creep, it stops dead, and the route then burns game time until the 200 s tick
#: cap ends it. Measured over routes 11-57 at 0.4: median ego speed 0.69 m/s,
#: 516 min-speed infractions (82% of all infraction events), and 13 of 47 routes
#: killed by the cap at a mean 47% completion.
#:
#: Lowered to 0.15 m/s so a predicted crawl is driven as a crawl.
#: ``SIMLINGO_BRAKE_SPEED=0.4`` restores upstream behaviour.
#:
#: **This changes the agent under test, not the world**, so it breaks
#: comparability harder than the patch-8/10 world defaults do: results either
#: side of it come from different agents, not from the same agent on a
#: different map. Do not pool them.
_BRAKE_SPEED = float(os.environ.get("SIMLINGO_BRAKE_SPEED", "0.15") or "0.15")

# Patched on the class rather than on an instance: LingoAgent constructs its own
# GlobalConfig() inside __init__, so there is no config object to reach for
# before the first control step. Mutating the class covers every reference to
# it, including the one agent_simlingo bound at its own import time.
from team_code.config_simlingo import GlobalConfig as _GlobalConfig  # noqa: E402

_orig_globalconfig_init = _GlobalConfig.__init__


def _globalconfig_init(self, *args, **kwargs):
    _orig_globalconfig_init(self, *args, **kwargs)
    self.brake_speed = _BRAKE_SPEED


_GlobalConfig.__init__ = _globalconfig_init
print(f"[tritrack] SimLingo brake_speed = {_BRAKE_SPEED} m/s (upstream 0.4)",
      flush=True)


#: Diagnostic kickstart: get the ego rolling without dictating how it moves.
#:
#: The first version of this wrote `set_target_velocity` every tick for N
#: steps. That is not a nudge — it pins the speed through corners, so with the
#: lateral controller at full lock the car pivots at a constant 6 m/s, a turn
#: rate no vehicle can physically hold. It manufactured dynamics rather than
#: revealing the policy's.
#:
#: Now: one impulse to break static friction, then a throttle floor with the
#: brake released for a short window. Speed and turn radius are decided by the
#: physics throughout, so the car slows in corners exactly as it normally would
#: and steering behaves.
_KICK_SPEED = float(os.environ.get("SIMLINGO_KICK_SPEED", "0") or "0")
_KICK_STEPS = int(os.environ.get("SIMLINGO_KICK_STEPS", "40") or "40")
_KICK_THROTTLE = float(os.environ.get("SIMLINGO_KICK_THROTTLE", "0.4") or "0.4")


#: In-sim route drawing. **Verified to contaminate the camera sensor on this
#: setup** (2026-08-17): CARLA debug shapes are captured by the RGB sensor, not
#: confined to the spectator viewport. A drawn route bloomed green across the
#: whole frame and the model started describing the painted scene. Left here
#: only so the failure is documented; do not enable it for any run whose output
#: you intend to interpret. Visualise the path out-of-band instead — dump it
#: with SIMLINGO_ROUTE_DUMP and plot it against the driven trajectory.
_DRAW_ROUTE = os.environ.get("SIMLINGO_DRAW_ROUTE", "0") == "1"

#: Path to write the runtime global plan to, as JSON. Pure file I/O — nothing
#: is drawn into the simulator, so the model's input is untouched.
_ROUTE_DUMP = os.environ.get("SIMLINGO_ROUTE_DUMP", "")


class _RouteVizMixin:
    """Captures the global plan for out-of-band visualisation.

    `set_global_plan` is overridden purely to grab `global_plan_world_coord`
    *before* the base class downsamples it to 50 m keypoints — the dense list
    is the actual reference path the route was scored against.
    """

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        self._dense_plan_viz = list(global_plan_world_coord)
        if _ROUTE_DUMP:
            import json
            pts = [[t.location.x, t.location.y, t.location.z]
                   for t, _ in global_plan_world_coord]
            Path(_ROUTE_DUMP).parent.mkdir(parents=True, exist_ok=True)
            with open(_ROUTE_DUMP, "w") as fh:
                json.dump({"plan": pts}, fh)
            print("[routedump] wrote %d planned points -> %s"
                  % (len(pts), _ROUTE_DUMP), flush=True)
        super().set_global_plan(global_plan_gps, global_plan_world_coord)

    def _draw_route_once(self):
        if getattr(self, "_route_drawn", False):
            return
        self._route_drawn = True
        from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
        world = CarlaDataProvider.get_world()
        plan = getattr(self, "_dense_plan_viz", None)
        if world is None or not plan:
            print("[routeviz] no world/plan available; skipping", flush=True)
            return
        pts = [carla.Location(x=t.location.x, y=t.location.y, z=t.location.z + 0.5)
               for t, _ in plan]
        for a, b in zip(pts, pts[1:]):
            world.debug.draw_line(a, b, thickness=0.18,
                                  color=carla.Color(0, 255, 0), life_time=0)
        world.debug.draw_string(pts[0] + carla.Location(z=1.5), "START",
                                color=carla.Color(0, 255, 255), life_time=0)
        world.debug.draw_point(pts[0], size=0.3,
                               color=carla.Color(0, 255, 255), life_time=0)
        world.debug.draw_string(pts[-1] + carla.Location(z=1.5), "GOAL",
                                color=carla.Color(255, 0, 255), life_time=0)
        world.debug.draw_point(pts[-1], size=0.3,
                               color=carla.Color(255, 0, 255), life_time=0)
        print("[routeviz] drew %d-point global plan, start=(%.1f, %.1f) goal=(%.1f, %.1f)"
              % (len(pts), pts[0].x, pts[0].y, pts[-1].x, pts[-1].y), flush=True)


class DiagnosticLingoAgent(_RouteVizMixin, LingoAgent):
    """LingoAgent plus route drawing, control logging, and an optional kickstart.

    With `SIMLINGO_KICK_SPEED > 0` the ego's velocity is forced for the first
    `_KICK_STEPS`.

    **A diagnostic, not a benchmark configuration** — it overrides the physics
    the policy is being scored on, so any run using it is unscoreable.

    Its one purpose is to separate the two explanations for a policy that never
    leaves the spawn point: the behaviour-cloning inertia shortcut (`speed ~ 0`
    in the prompt -> predict `speed ~ 0`, self-sustaining) versus the imagery
    being unreadable. Hand the model a non-zero speedometer and a moving scene;
    if it then predicts motion of its own accord after the kick ends, the
    imagery was never the blocker and the shortcut was.

    `set_target_velocity` writes the rigid-body velocity directly each tick, so
    it wins over the brake the policy is applying; the speedometer the agent
    reads reports the real velocity, which is the whole point.
    """

    def run_step(self, input_data, timestamp, sensors=None):
        control = super().run_step(input_data, timestamp, sensors)
        if _DRAW_ROUTE:
            self._draw_route_once()
        kicking = _KICK_SPEED > 0 and self.step <= _KICK_STEPS
        if kicking:
            from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
            hero = CarlaDataProvider.get_hero_actor()
            # One impulse only, on the first real step, to break standstill.
            # After this the velocity is never written again — physics owns it.
            if hero is not None and self.step <= 1:
                fwd = hero.get_transform().get_forward_vector()
                hero.set_target_velocity(carla.Vector3D(
                    fwd.x * _KICK_SPEED, fwd.y * _KICK_SPEED, 0.0))
            # Keep it rolling by asking for throttle, not by dictating speed:
            # the car can still slow down for a corner, and steer normally.
            control = carla.VehicleControl(
                steer=control.steer,
                throttle=max(control.throttle, _KICK_THROTTLE),
                brake=0.0)
            self.control = control
        if self.step % 10 == 0:
            speed = input_data["speed"][1]["speed"]
            yaw_rate = 0.0
            from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
            hero = CarlaDataProvider.get_hero_actor()
            if hero is not None:
                yaw_rate = hero.get_angular_velocity().z
            print("[ctrl] step=%-4d speed=%5.2f m/s | throttle=%.2f brake=%.2f "
                  "steer=%+.3f | yaw_rate=%+6.1f deg/s%s"
                  % (self.step, speed, control.throttle, control.brake,
                     control.steer, yaw_rate,
                     "  <-- forced" if kicking else ""), flush=True)
        return control


class _FpvVideoMixin:
    """Writes a first-person video per route with the trajectories overlaid.

    The frames are the model's own front camera (``rgb_0``, the full frame
    before SimLingo's bottom crop), so the video shows what the policy was
    looking at when it made each decision. Drawn on top, in the image only:

    * **reference route** (cyan) — the dense global plan the route is scored
      against, from the hero's true pose;
    * **predicted path** (red) — SimLingo's ``pred_route``, geometric waypoints;
    * **predicted speed waypoints** (green) — ``pred_speed_wps``, timed
      positions, so their spacing is the speed the model intends;
    * **target points** (blue) — the navigation targets the model was given;
    * a HUD with speed and control, and the model's language output.

    Everything happens on a copy of the frame after the model has run. Nothing
    is drawn into the simulator — that leaks into the agent's camera, see
    `_DRAW_ROUTE` — and no sensor is added, so the run is the same run it would
    be with the video off.

    Frames go to ``<dir>/.frames_<route>/`` and are encoded to
    ``<dir>/<route>.mp4`` in ``destroy()``, which the evaluator calls at the end
    of every route, failed ones included. A process killed mid-route leaves its
    frames behind; the next ``setup()`` encodes any such leftovers.
    """

    _FPV_REF_AHEAD_M = 80.0
    _FPV_LEGEND = (
        ("reference route", (255, 255, 0)),
        ("predicted path", (60, 60, 255)),
        ("predicted speed wps", (80, 255, 80)),
        ("target points", (255, 120, 0)),
    )

    def setup(self, path_to_conf_file, *args, **kwargs):
        super().setup(path_to_conf_file, *args, **kwargs)
        # The evaluator appends "+<save_name>" to the agent config once per
        # route, so the last segment is the route being driven now:
        # RouteScenario_<id>_rep<n>_<town>_<scenario>_..._<timestamp>.
        self._fpv_stem = path_to_conf_file.split("+")[-1]
        if self._fpv_stem == path_to_conf_file:
            self._fpv_stem = "route_" + time.strftime("%Y%m%d_%H%M%S")
        _FPV_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
        # Only stale ones: a parallel session writing to the same directory
        # has a live .frames_ dir of its own that must not be encoded under it.
        for leftover in sorted(_FPV_VIDEO_DIR.glob(".frames_*")):
            if time.time() - leftover.stat().st_mtime > 600:
                self._fpv_encode(leftover)
        self._fpv_frames = _FPV_VIDEO_DIR / f".frames_{self._fpv_stem}"
        self._fpv_frames.mkdir(parents=True, exist_ok=True)
        self._fpv_meta = open(self._fpv_frames / "overlay.jsonl", "a")
        self._fpv_n = 0
        self._fpv_ref_idx = 0
        self._fpv_out = None
        self._fpv_last_lang = ""
        # The model's outputs are locals of run_step, so catch them on the way
        # out of forward() instead of re-running anything.
        self._fpv_hook = self.model.register_forward_hook(self._fpv_on_forward)

        cfg = self.config
        self._fpv_w, self._fpv_h = cfg.camera_width_0, cfg.camera_height_0
        f = self._fpv_w / (2.0 * np.tan(np.radians(cfg.camera_fov_0) / 2.0))
        self._fpv_K = np.array([[f, 0, self._fpv_w / 2.0],
                                [0, f, self._fpv_h / 2.0],
                                [0, 0, 1]])
        roll, pitch, yaw = cfg.camera_rot_0
        cam = carla.Transform(carla.Location(*cfg.camera_pos_0),
                              carla.Rotation(pitch=pitch, yaw=yaw, roll=roll))
        self._fpv_ego_to_cam = np.array(cam.get_inverse_matrix())
        print(f"[fpv] recording {self._fpv_stem} every {_FPV_EVERY} ticks "
              f"-> {_FPV_VIDEO_DIR}", flush=True)

    def _fpv_on_forward(self, _module, _inputs, output):
        self._fpv_out = output

    # -- geometry -------------------------------------------------------- #

    def _fpv_project(self, pts, ego_to_frame=None):
        """(N,3) points in the ego frame (or world, given ``ego_to_frame``) ->
        (N,2) pixels plus a mask of the points in front of the camera."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        homo = np.hstack([pts, np.ones((len(pts), 1))]).T
        m = self._fpv_ego_to_cam if ego_to_frame is None else self._fpv_ego_to_cam @ ego_to_frame
        cam = (m @ homo)[:3]
        # CARLA camera axes (x fwd, y right, z up) -> OpenCV (x right, y down, z fwd)
        cv = np.stack([cam[1], -cam[2], cam[0]])
        ok = cv[2] > 0.5
        uv = (self._fpv_K @ cv)[:2] / np.where(ok, cv[2], 1.0)
        return np.clip(uv.T, -1e4, 1e4), ok

    def _fpv_polyline(self, img, pts, color, thickness, ego_to_frame=None, dots=0):
        uv, ok = self._fpv_project(pts, ego_to_frame)
        run = []
        for p, good in zip(uv, ok):
            if good:
                run.append(p)
            elif len(run) > 1:
                cv2.polylines(img, [np.int32(run)], False, color, thickness, cv2.LINE_AA)
                run = []
            else:
                run = []
        if len(run) > 1:
            cv2.polylines(img, [np.int32(run)], False, color, thickness, cv2.LINE_AA)
        if dots:
            for p, good in zip(uv, ok):
                if good:
                    cv2.circle(img, tuple(np.int32(p)), dots, color, -1, cv2.LINE_AA)

    def _fpv_reference_ahead(self, hero_tf):
        """The stretch of the dense plan from the hero's position onwards.
        Searched forward from the last match, so a route that passes the same
        spot twice does not jump to its other visit."""
        plan = getattr(self, "_dense_plan_viz", None)
        if not plan:
            return None
        loc = hero_tf.location
        lo = max(0, self._fpv_ref_idx - 5)
        hi = min(len(plan), self._fpv_ref_idx + 300)
        best = min(range(lo, hi), key=lambda i: plan[i][0].location.distance(loc))
        self._fpv_ref_idx = best
        out, dist = [], 0.0
        for i in range(best, len(plan)):
            p = plan[i][0].location
            if out:
                dist += p.distance(carla.Location(*out[-1]))
            if dist > self._FPV_REF_AHEAD_M:
                break
            out.append((p.x, p.y, p.z))
        return out

    # -- rendering -------------------------------------------------------- #

    def _fpv_render(self, frame, timestamp, speed, control):
        from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
        img = np.ascontiguousarray(frame[:, :, :3])
        layer = img.copy()
        if _FPV_SAVE_RAW:
            (self._fpv_frames / "raw").mkdir(exist_ok=True)
            cv2.imwrite(str(self._fpv_frames / "raw" / f"{self._fpv_n:06d}.jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])

        hero = CarlaDataProvider.get_hero_actor()
        hero_tf = hero.get_transform() if hero is not None else None
        ref = self._fpv_reference_ahead(hero_tf) if hero_tf is not None else None
        if ref and "ref" in _FPV_LAYERS:
            world_to_ego = np.array(hero_tf.get_inverse_matrix())
            self._fpv_polyline(layer, ref, (255, 255, 0), 6, ego_to_frame=world_to_ego)

        pred_speed_wps, pred_route, language = (self._fpv_out or (None, None, None))[:3]
        route_np = wps_np = None
        if pred_route is not None and "path" in _FPV_LAYERS:
            route_np = pred_route[0].detach().float().cpu().numpy()[:, :2]
            self._fpv_polyline(layer, np.c_[route_np, np.zeros(len(route_np))],
                               (60, 60, 255), 4, dots=4)
        if pred_speed_wps is not None and "wps" in _FPV_LAYERS:
            wps_np = pred_speed_wps[0].detach().float().cpu().numpy()[:, :2]
            uv, ok = self._fpv_project(np.c_[wps_np, np.zeros(len(wps_np))])
            for p, good in zip(uv, ok):
                if good:
                    cv2.circle(layer, tuple(np.int32(p)), 6, (80, 255, 80), -1, cv2.LINE_AA)
        tps = getattr(self, "target_points", None)
        if tps is not None and "targets" in _FPV_LAYERS:
            tps = np.asarray(tps, dtype=np.float64)[:, :2]
            uv, ok = self._fpv_project(np.c_[tps, np.zeros(len(tps))])
            for p, good in zip(uv, ok):
                if good:
                    cv2.circle(layer, tuple(np.int32(p)), 9, (255, 120, 0), 3, cv2.LINE_AA)

        img = cv2.addWeighted(layer, 0.8, img, 0.2, 0)

        # legend + HUD, top left
        if "hud" in _FPV_LAYERS:
            cv2.rectangle(img, (0, 0), (400, 28 + 22 * len(self._FPV_LEGEND)), (0, 0, 0), -1)
            hud = (f"t={timestamp:6.1f}s  v={speed:4.1f} m/s  "
                   f"thr={control.throttle:.2f} brk={control.brake:.2f} str={control.steer:+.2f}")
            cv2.putText(img, hud, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            for i, (name, color) in enumerate(self._FPV_LEGEND):
                y = 40 + 22 * i
                cv2.line(img, (10, y), (36, y), color, 4, cv2.LINE_AA)
                cv2.putText(img, name, (44, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (255, 255, 255), 1, cv2.LINE_AA)

        # language bar underneath: the commentary only changes every few
        # ticks, so hold the last one rather than flickering to blank
        if language:
            self._fpv_last_lang = str(language[0])
        lines = textwrap.wrap(f"SimLingo: {self._fpv_last_lang}", width=110)[:3] or [""]
        bar = np.zeros((14 + 22 * len(lines), img.shape[1], 3), np.uint8)
        for i, line in enumerate(lines):
            cv2.putText(bar, line, (10, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
        # fixed height, so every frame of the route has the same size
        pad = np.zeros((14 + 22 * 3 - bar.shape[0], img.shape[1], 3), np.uint8)
        if "lang" in _FPV_LAYERS:
            img = np.vstack([img, bar, pad])

        cv2.imwrite(str(self._fpv_frames / f"{self._fpv_n:06d}.jpg"), img,
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        loc = hero_tf.location if hero_tf is not None else None
        rot = hero_tf.rotation if hero_tf is not None else None
        self._fpv_meta.write(json.dumps({
            "frame": self._fpv_n, "step": self.step, "t": round(float(timestamp), 3),
            "speed": round(float(speed), 3),
            "ego": None if loc is None else [loc.x, loc.y, loc.z, rot.yaw],
            "pred_route": None if route_np is None else np.round(route_np, 3).tolist(),
            "pred_speed_wps": None if wps_np is None else np.round(wps_np, 3).tolist(),
            "language": self._fpv_last_lang,
        }) + "\n")
        self._fpv_n += 1

    def run_step(self, input_data, timestamp, sensors=None):
        frame = input_data["rgb_0"][1]
        self._fpv_out = None
        control = super().run_step(input_data, timestamp, sensors)
        # The first step only initialises and never calls the model.
        if self._fpv_out is not None and self.step % _FPV_EVERY == 0:
            try:
                self._fpv_render(frame, timestamp, input_data["speed"][1]["speed"], control)
            except Exception as exc:  # never lose a route over the video
                print(f"[fpv] frame {self._fpv_n} failed: {exc}", flush=True)
        return control

    # -- encoding --------------------------------------------------------- #

    @staticmethod
    def _fpv_encode(frame_dir):
        stem = frame_dir.name[len(".frames_"):]
        out = frame_dir.parent / f"{stem}.mp4"
        frames = sorted(frame_dir.glob("*.jpg"))
        if not frames:
            shutil.rmtree(frame_dir, ignore_errors=True)
            return
        fps = max(1, round(20 / _FPV_EVERY))
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
               "-i", str(frame_dir / "%06d.jpg"),
               # libx264 + yuv420p needs even dimensions
               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)]
        try:
            subprocess.run(cmd, check=True, timeout=900)
        except (subprocess.SubprocessError, FileNotFoundError) as exc:
            print(f"[fpv] ffmpeg failed for {stem}, frames kept in {frame_dir}: {exc}",
                  flush=True)
            return
        meta = frame_dir / "overlay.jsonl"
        if meta.exists():
            shutil.copy(meta, frame_dir.parent / f"{stem}.overlay.jsonl")
        print(f"[fpv] wrote {out} ({len(frames)} frames, "
              f"{out.stat().st_size / 1e6:.1f} MB)", flush=True)
        if not _FPV_KEEP_FRAMES:
            shutil.rmtree(frame_dir, ignore_errors=True)

    def destroy(self, results=None):
        try:
            self._fpv_hook.remove()
            self._fpv_meta.close()
            self._fpv_encode(self._fpv_frames)
        except Exception as exc:
            print(f"[fpv] could not finish the video: {exc}", flush=True)
        super().destroy(results)


class FpvLingoAgent(_FpvVideoMixin, _RouteVizMixin, LingoAgent):
    """LingoAgent plus the first-person video. Drives exactly like LingoAgent."""


class FpvDiagnosticLingoAgent(_FpvVideoMixin, DiagnosticLingoAgent):
    """DiagnosticLingoAgent plus the first-person video."""


def get_entry_point():
    """The plain agent unless a diagnostic or the video is switched on.

    Kept conditional so a real evaluation run instantiates SimLingo's own
    class with nothing wrapped around it.
    """
    diagnostic = _KICK_SPEED > 0 or _DRAW_ROUTE or _ROUTE_DUMP
    if _FPV_VIDEO_DIR is not None:
        return "FpvDiagnosticLingoAgent" if diagnostic else "FpvLingoAgent"
    if diagnostic:
        return "DiagnosticLingoAgent"
    return "LingoAgent"
