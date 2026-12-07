"""TriTrack adapter for the ORION VLA (xiaomi-mlab/Orion, ICCV 2025).

TriTrack evaluates plain in-process ``AutonomousAgent`` subclasses, and ORION
ships one: ``team_code/orion_b2d_agent.py`` -> ``OrionAgent``. As with SimLingo
it cannot be handed to ``--agent`` directly, because it only imports and runs
from inside a Bench2DriveZoo-shaped checkout:

* it imports ``Bench2DriveZoo.team_code.pid_controller`` and
  ``Bench2DriveZoo.team_code.planner`` (``orion_b2d_agent.py:21-22``) — modules
  ORION ships **in its own tree** under ``team_code/``, just under a different
  top-level name. Upstream expects the repo to be importable as
  ``Bench2DriveZoo``; this shim registers that alias rather than asking anyone
  to rename or symlink the checkout;
* the LLM weights are loaded from the **relative** path
  ``ckpts/pretrain_qformer/`` (``adzoo/orion/configs/orion_stage3_agent.py:162``
  -> ``mmcv/utils/misc.py:415``), so the process working directory must be the
  repo root;
* ``mmcv`` here is ORION's own fork, not the PyPI package.

The repo root is **appended** to ``sys.path``, never prepended: the tree has
top-level ``data/`` and ``team_code/`` directories that would otherwise shadow
same-named modules elsewhere in the process.

Point ``--agent-config`` at ``<config.py>+<checkpoint.pth>``; the evaluator
appends its own ``+<save_name>`` per route
(``leaderboard_evaluator.py:365``). ``baselines/run_orion.sh`` wires all of
this up.

Three things this shim has to get right that are not obvious from upstream:

**1. Two environment variables are load-bearing, and one of them is read by the
leaderboard, not by ORION.**

``orion_b2d_agent.py`` only adds its top-down ``bev`` camera when
``IS_BENCH2DRIVE`` is set (``sensors()``), but ``tick()`` reads
``input_data['bev']`` *unconditionally* — so with the variable unset every run
dies with ``KeyError: 'bev'`` on the first tick. (Its ``else`` branch in
``setup()`` is dead code too: it references ``now`` before assignment.)
Independently, the leaderboard gates the legal sensor radius on ``SAVE_PATH``
— ``agent_wrapper.py:24-28`` sets ``MAX_ALLOWED_RADIUS_SENSOR`` to 100 m when
it is set and 3 m otherwise, and ORION's ``bev`` camera sits at **z=50 m**, so
an unset ``SAVE_PATH`` fails sensor validation instead. That check runs at
leaderboard *import* time, which is before this module is imported, so
``SAVE_PATH`` must be exported by ``run_orion.sh`` — setting it here would be
too late. It is set here as well only so a direct ``--agent`` use fails
somewhere legible.

**2. FP16, because this box has 24 GB of VRAM.**

``orion_stage3_agent.py`` ships ``fp32_infer=True``; upstream's README asks for
">32GB" for FP32 and quotes ~17 GB for FP16 at "almost the same performance".
An RTX 4090 has 24 GB *and* has to host the CARLA server, so FP32 is not an
option here. The FP16 flag lives in a different config
(``orion_stage3_fp16.py``) which **cannot** be used instead: it is missing the
``inference_only_pipeline`` block that the closed-loop agent requires
(``orion_b2d_agent.py:81``). So the flag is flipped on the agent config at
load time instead of swapping the file. ``ORION_PRECISION=fp32`` restores
upstream.

**3. The model is loaded once per run, not once per route.**

The leaderboard builds a fresh agent per route, and ORION's ``setup()`` rebuilds
the model and reloads the checkpoint unless ``self.model`` is already set —
which for ORION means re-reading a **38 GB** checkpoint plus a 14 GB
``from_pretrained`` for every one of 100 routes. So the model is built once and
cached at module level. Upstream supports this directly: ``setup_model()``
exists for exactly this, and ``destroy()`` only does ``del self.model``, which
drops the instance attribute while the cache keeps the object alive.

The build happens at **import** time, which matters: the evaluator imports the
agent module in its ``__init__`` (``leaderboard_evaluator.py:123``), *before*
``Watchdog(args.timeout)`` guards agent setup (``:352``). Loading 52 GB inside
that watchdog would need a ``--timeout`` of many minutes, and ``--timeout``
also arms the per-tick watchdog — so a dead CARLA would then cost that long to
notice. Loading at import keeps ``--timeout`` free to stay small.

Caching a streaming model across routes has one trap, and it is handled in
``setup()`` below: see ``test_flag``.
"""

from __future__ import annotations

import json as _json
import os
import re as _re
import subprocess as _subprocess
import sys
import types
from pathlib import Path

_orion_root = os.environ.get("ORION_ROOT")
if not _orion_root:
    raise RuntimeError(
        "ORION_ROOT is not set. The ORION tree does not travel with this repo, "
        "so there is no default; set it in tritrack.env (see "
        "tritrack.env.example) or run via baselines/run_orion.sh.")

ORION_ROOT = Path(_orion_root).resolve()

if not (ORION_ROOT / "team_code" / "orion_b2d_agent.py").is_file():
    raise RuntimeError(
        f"ORION_ROOT={ORION_ROOT} does not look like the ORION repo "
        f"(no team_code/orion_b2d_agent.py). Set ORION_ROOT.")

if str(ORION_ROOT) not in sys.path:
    sys.path.append(str(ORION_ROOT))          # append — see the module docstring

# ORION imports its own PID controller and route planner under the name
# Bench2DriveZoo. Both modules are in ORION's own team_code/, so the alias is a
# package whose search path *is* the ORION root: `Bench2DriveZoo.team_code.x`
# then resolves to `<ORION_ROOT>/team_code/x.py`. Registering the alias beats
# renaming or symlinking the checkout — nothing under ORION_ROOT is touched,
# which is the same rule TriTrack applies to Bench2Drive itself.
if "Bench2DriveZoo" not in sys.modules:
    _alias = types.ModuleType("Bench2DriveZoo")
    _alias.__path__ = [str(ORION_ROOT)]       # namespace-style: no __init__.py needed
    sys.modules["Bench2DriveZoo"] = _alias

# Required by ORION's agent; see point 1 in the module docstring. Set before the
# agent module is imported, because it reads the variable at ITS import time.
os.environ.setdefault("IS_BENCH2DRIVE", "1")

# A fallback only. run_orion.sh exports this before the evaluator starts, which
# is what actually matters — the leaderboard reads it at import time, earlier
# than this module runs.
_save_path = os.environ.get("SAVE_PATH") or str(
    ORION_ROOT / "eval_results" / "tritrack" / "viz")
os.environ["SAVE_PATH"] = _save_path
Path(_save_path).mkdir(parents=True, exist_ok=True)

# `ckpts/pretrain_qformer/` is resolved relative to the CWD. TriTrack resolves
# --routes/--agent-config to absolute paths before this module is imported, so
# moving the CWD here is safe.
os.chdir(ORION_ROOT)


# --------------------------------------------------------------------------- #
# Precision
# --------------------------------------------------------------------------- #
#: ``fp16`` (default) or ``fp32``. See point 2 in the module docstring: FP32
#: does not fit in this box's 24 GB alongside CARLA. The two flags are mutually
#: exclusive upstream — ``orion.py:313`` asserts ``not fp16_infer if fp32_infer``
#: — so setting one means clearing the other.
_PRECISION = os.environ.get("ORION_PRECISION", "fp16").strip().lower()
if _PRECISION not in ("fp16", "fp32"):
    raise RuntimeError(
        f"ORION_PRECISION={_PRECISION!r} is not one of 'fp16', 'fp32'.")

from mmcv import Config as _Config  # noqa: E402

_orig_fromfile = _Config.fromfile


def _fromfile_with_precision(filename, *args, **kwargs):
    """``Config.fromfile`` that forces the configured inference precision.

    Patched on the class rather than applied to a copy of the config file: the
    agent calls ``Config.fromfile(self.config_path)`` itself
    (``orion_b2d_agent.py:71``), so there is no config object to reach for in
    between, and editing a file under $ORION_ROOT is exactly what this shim
    exists to avoid.
    """
    cfg = _orig_fromfile(filename, *args, **kwargs)
    model = cfg.get("model") if hasattr(cfg, "get") else None
    if model is not None and _PRECISION == "fp16":
        model["fp32_infer"] = False
        model["fp16_infer"] = True
        # fp16_eval stays off: it re-enables the evaluation/VQA branches
        # (orion.py:741, :935) that closed-loop driving does not use, and
        # upstream's own fp16 config leaves the close-loop path lean.
    return cfg


_Config.fromfile = staticmethod(_fromfile_with_precision)

import cv2  # noqa: E402  (only for the video downscale)
from mmcv.datasets.pipelines import Compose  # noqa: E402,F401  (import check)
from team_code import orion_b2d_agent as _orion_agent  # noqa: E402
from team_code.orion_b2d_agent import OrionAgent  # noqa: E402

# Trajectory overlay on the front-camera mp4 (image only; see b2d_plan_overlay.py).
# Loaded by path so baselines/ never goes on sys.path.
import importlib.util as _ilu  # noqa: E402
_ov_spec = _ilu.spec_from_file_location(
    "tritrack_b2d_plan_overlay", Path(__file__).resolve().parent / "b2d_plan_overlay.py")
_ov = _ilu.module_from_spec(_ov_spec)
_ov_spec.loader.exec_module(_ov)

print(f"[tritrack] ORION precision = {_PRECISION} "
      f"(upstream agent config ships fp32)", flush=True)


# --------------------------------------------------------------------------- #
# Build the model once per run, not once per route
# --------------------------------------------------------------------------- #
#: (config_path, ckpt_path) -> (model, inference_only_pipeline).
_MODEL_CACHE: dict[tuple[str, str], tuple[object, object]] = {}

_CACHE_ENABLED = os.environ.get("ORION_CACHE_MODEL", "1") != "0"


def _build_once(config_path: str, ckpt_path: str):
    """Build + load ORION's model, reusing a cached copy when there is one.

    The build goes through **upstream's own** ``setup()`` on a throwaway
    instance rather than reimplementing it here. That matters: ``setup()``
    builds the model, loads the checkpoint, moves it to CUDA and assembles
    ``inference_only_pipeline`` with a filter step
    (``orion_b2d_agent.py:71-84``), and a copy of that logic here would drift
    out of step with the checkout and change what is being evaluated without
    saying so.

    ``object.__new__`` skips ``AutonomousAgent.__init__`` — deliberate, since
    that opens a CARLA connection we do not need. ``setup()`` only ever
    *assigns* attributes, so it does not read anything ``__init__`` would have
    set.
    """
    key = (config_path, ckpt_path)
    if _CACHE_ENABLED and key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    probe = object.__new__(OrionAgent)
    # Suppress the per-route debug directory tree for the throwaway probe.
    # setup() reads the module-level constant, not the environment.
    _saved = _orion_agent.SAVE_PATH
    _orion_agent.SAVE_PATH = None
    try:
        probe.setup(f"{config_path}+{ckpt_path}+__tritrack_preload__")
    finally:
        _orion_agent.SAVE_PATH = _saved

    built = (probe.model, probe.inference_only_pipeline)
    if _CACHE_ENABLED:
        _MODEL_CACHE[key] = built
    return built


# --------------------------------------------------------------------------- #
# Front-camera video, without a second camera
# --------------------------------------------------------------------------- #
#: ORION already renders CAM_FRONT and hands it to the agent every tick, so the
#: run can be filmed by tapping that array — no extra ``sensor.camera.rgb`` in
#: the world. That matters here for two reasons, not one:
#:
#: * **VRAM.** ``tools/record_run.py`` attaches its own 1280x720 chase camera as
#:   an 8th sensor. On this box the ORION run peaks with ~1 GiB of VRAM spare
#:   (24 GB card: ~16.4 GiB model + ~6.1 GiB CARLA), and CARLA's per-camera cost
#:   here measures in the hundreds of MB, so paying twice to render the same
#:   view is what would push it over.
#: * **It never desynchronises.** record_run.py is a sidecar client sampling on
#:   its own clock; these frames are the exact arrays the policy saw, on the
#:   simulator's clock.
#:
#: Frames are piped straight into ffmpeg, so no PNGs are ever written and peak
#: disk is the finished mp4 (~15 MB/route, measured against the SimLingo runs).
_VIDEO = os.environ.get("ORION_VIDEO", "1") != "0"
_VIDEO_DIR = os.environ.get("ORION_VIDEO_DIR", "")
_VIDEO_FPS = int(os.environ.get("ORION_VIDEO_FPS", "10") or "10")
_VIDEO_W = int(os.environ.get("ORION_VIDEO_WIDTH", "1280") or "1280")
_VIDEO_H = int(os.environ.get("ORION_VIDEO_HEIGHT", "720") or "720")
_SIM_HZ = 20                      # leaderboard fixed_delta_seconds = 0.05


class TriTrackOrionAgent(_ov.B2DPlanOverlayMixin, OrionAgent):
    """``OrionAgent`` that reuses one model across every route in a run.

    Also replaces upstream's debug dump with a front-camera mp4 — see
    ``save()`` for why that swap is not optional on a 100-route run.
    """

    _OV_LABEL = "ORION"

    @staticmethod
    def _ov_unpack(args):
        # control_pid(waypoints, speed, target)
        return None, args[0], args[2]

    def save(self, tick_data):
        """Keep upstream's JSON artifacts, drop its image dump.

        ``orion_b2d_agent.py:433`` calls this whenever ``SAVE_PATH`` is set, and
        ``SAVE_PATH`` cannot simply be unset: the leaderboard keys its legal
        sensor radius off it (``agent_wrapper.py:24-28``), so clearing it fails
        ORION's z=50 m BEV camera in sensor validation instead.

        Upstream's version then writes **seven 1600x900 PNGs** (six cameras plus
        the BEV) every 10th tick. Measured on this map that is ~140 MB per 12 s
        of game time — about 2.3 GB for a 200 s route, so **~230 GB across
        cs3_bench100**, which is more free space than this box has. It also
        spends real wallclock on PNG encoding inside the control loop.

        The JSON files are kept: they are tiny, and ``metric_info.json`` is
        ORION's own per-route metric record.
        """
        frame = self.step // 10
        with open(self.save_path / 'meta' / ('%04d.json' % frame), 'w') as fh:
            _json.dump(self.pid_metadata, fh, indent=4)
        with open(self.save_path / 'metric_info.json', 'w') as fh:
            _json.dump(self.metric_info, fh, indent=4)

    def _video_open(self):
        """One ffmpeg per route, fed raw BGR on stdin."""
        self._video_proc = None
        if not (_VIDEO and _VIDEO_DIR):
            return
        out_dir = Path(_VIDEO_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = _re.sub(r"[^A-Za-z0-9_.-]", "_", str(self.save_name))[:120] or "route"
        path = out_dir / f"{stem}.mp4"
        try:
            self._video_proc = _subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error",
                 "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{_VIDEO_W}x{_VIDEO_H}", "-r", str(_VIDEO_FPS),
                 "-i", "-",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                 str(path)],
                stdin=_subprocess.PIPE,
                stdout=_subprocess.DEVNULL, stderr=_subprocess.DEVNULL)
            print(f"[tritrack] ORION front-camera video -> {path} "
                  f"({_VIDEO_W}x{_VIDEO_H} @ {_VIDEO_FPS} fps)", flush=True)
        except Exception as exc:                       # ffmpeg missing, etc.
            # Filming is never worth losing a route over.
            print(f"[tritrack] video disabled ({exc})", flush=True)
            self._video_proc = None

    def _video_write(self, input_data, control=None):
        proc = getattr(self, "_video_proc", None)
        if proc is None or proc.stdin is None:
            return
        if self.step % self._video_stride:
            return
        try:
            frame = input_data["CAM_FRONT"][1][:, :, :3]     # BGRA -> BGR
            if (frame.shape[1], frame.shape[0]) != (_VIDEO_W, _VIDEO_H):
                frame = cv2.resize(frame, (_VIDEO_W, _VIDEO_H),
                                   interpolation=cv2.INTER_AREA)
            try:
                frame = self._ov_draw(frame, control, input_data['SPEED'][1]['speed'])
            except Exception as exc:          # never lose the frame over the overlay
                print(f'[tritrack] overlay failed: {exc}', flush=True)
            proc.stdin.write(frame.tobytes())
        except Exception:
            # A broken pipe (ffmpeg died) must not take the route with it.
            try:
                proc.stdin.close()
            except Exception:
                pass
            self._video_proc = None

    def _video_close(self):
        proc = getattr(self, "_video_proc", None)
        self._video_proc = None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=120)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def run_step(self, input_data, timestamp):
        control = super().run_step(input_data, timestamp)
        self._video_write(input_data, control)
        return control

    def destroy(self):
        # Close the mp4 first: super().destroy() drops the model and is the last
        # thing the evaluator calls for this route.
        self._video_close()
        super().destroy()

    def setup(self, path_to_conf_file):
        parts = path_to_conf_file.split("+")
        if len(parts) < 2:
            raise RuntimeError(
                "--agent-config for ORION must be '<config.py>+<checkpoint.pth>' "
                f"(got {path_to_conf_file!r}). run_orion.sh builds this for you.")

        if _CACHE_ENABLED:
            model, pipeline = _build_once(parts[0], parts[1])
            # Pre-seeding these makes upstream's own guard
            # (`if not (hasattr(self,'model') and ...)`) skip the rebuild.
            self.setup_model(model, pipeline)

        super().setup(path_to_conf_file)

        # ORION is a *streaming* model: its detection and map heads carry a
        # memory queue between frames, and forward_test() only flushes it on
        # the first test forward — `if not self.test_flag: reset_memory();
        # self.test_flag = True` (orion.py:689-695). That is correct when the
        # model is thrown away per route, but with the model cached the flag is
        # still True at the start of route N+1, so route N's memory would carry
        # straight into it and silently contaminate the result. Clearing the
        # flag here re-arms that reset for the first tick of every route.
        if _CACHE_ENABLED and getattr(self, "model", None) is not None:
            self.model.test_flag = False

        # Per-route video. Opened after super().setup(), which is what assigns
        # self.save_name (the evaluator's unique per-route name).
        self._ov_arm()
        self._video_stride = max(1, round(_SIM_HZ / max(1, _VIDEO_FPS)))
        self._video_open()


# Preload now, outside the evaluator's agent-setup watchdog — see point 3 in the
# module docstring. ORION_CONFIG/ORION_CKPT are exported by run_orion.sh; when
# they are absent (someone wiring --agent by hand) the build simply falls back
# to the first setup() call, which still works but is timed by the watchdog.
_preload_cfg = os.environ.get("ORION_CONFIG")
_preload_ckpt = os.environ.get("ORION_CKPT")
if _CACHE_ENABLED and os.environ.get("ORION_PRELOAD", "1") != "0" \
        and _preload_cfg and _preload_ckpt:
    print(f"[tritrack] ORION preloading model (this reads ~52 GB and takes a "
          f"few minutes; it happens once per run, not once per route)",
          flush=True)
    _build_once(_preload_cfg, _preload_ckpt)
    print("[tritrack] ORION model ready", flush=True)


def get_entry_point():
    """The caching subclass unless it has been switched off.

    With ``ORION_CACHE_MODEL=0`` the plain upstream class is handed back with
    nothing wrapped around it, which is the configuration to use if a cached
    model is ever suspected of affecting a result.
    """
    return "TriTrackOrionAgent" if _CACHE_ENABLED else "OrionAgent"
