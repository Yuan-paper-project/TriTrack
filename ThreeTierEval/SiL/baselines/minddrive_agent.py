"""TriTrack adapter for MindDrive (xiaomi-mlab/MindDrive), ORION's successor.

MindDrive's closed-loop agent, ``team_code/minddrive_b2d_agent.py`` ->
``MinddriveAgent``, is a direct descendant of ORION's, so this shim follows
``baselines/orion_agent.py`` closely; read that file's docstring for the full
reasoning. In short:

* the agent imports ``Bench2DriveZoo.team_code.{pid_controller_de,planner}``,
  which live in MindDrive's own ``team_code/`` — registered as an alias here;
* the configs load the LLM from the **relative** path
  ``./Bench2DriveZoo/ckpts/llava-qwen2.5-3b`` (``minddrive_qwen25_3B_infer.py:164``),
  so the CWD must be the repo root and the root needs ``Bench2DriveZoo -> .``
  and ``ckpts/`` links (see tritrack.env.example);
* ``IS_BENCH2DRIVE`` and ``SAVE_PATH`` are load-bearing exactly as for ORION
  (``bev`` camera at z=50 m, leaderboard sensor-radius check);
* the model is built once per run and its streaming memory re-armed per route
  via ``test_flag`` (``mmcv/models/detectors/minddrive.py:855-860``).

Unlike ORION, MindDrive-3B runs at upstream **fp32** here: 14.6 GB of weights
measured on the RTX 4090, which leaves room for CARLA at ``-quality-level=Low``.

Point ``--agent-config`` at ``<config.py>+<checkpoint.pth>``;
``baselines/run_minddrive.sh`` wires all of this up.
"""

from __future__ import annotations

import json as _json
import os
import re as _re
import subprocess as _subprocess
import sys
import types
from pathlib import Path

_md_root = os.environ.get("MINDDRIVE_ROOT")
if not _md_root:
    raise RuntimeError(
        "MINDDRIVE_ROOT is not set. Set it in tritrack.env (see "
        "tritrack.env.example) or run via baselines/run_minddrive.sh.")

MINDDRIVE_ROOT = Path(_md_root).resolve()

if not (MINDDRIVE_ROOT / "team_code" / "minddrive_b2d_agent.py").is_file():
    raise RuntimeError(
        f"MINDDRIVE_ROOT={MINDDRIVE_ROOT} does not look like the MindDrive repo "
        f"(no team_code/minddrive_b2d_agent.py).")

if str(MINDDRIVE_ROOT) not in sys.path:
    sys.path.append(str(MINDDRIVE_ROOT))      # append, never prepend

if "Bench2DriveZoo" not in sys.modules:
    _alias = types.ModuleType("Bench2DriveZoo")
    _alias.__path__ = [str(MINDDRIVE_ROOT)]
    sys.modules["Bench2DriveZoo"] = _alias

os.environ.setdefault("IS_BENCH2DRIVE", "1")

_save_path = os.environ.get("SAVE_PATH") or str(
    MINDDRIVE_ROOT / "eval_results" / "tritrack" / "viz")
os.environ["SAVE_PATH"] = _save_path
Path(_save_path).mkdir(parents=True, exist_ok=True)

os.chdir(MINDDRIVE_ROOT)

#: ``fp32`` (default, upstream's config) or ``fp16``. fp32 + CARLA at Epic does
#: not fit 24 GB (OOM on the first forward, 2026-12-01); fp16 is ORION's
#: mechanism (orion_agent.py): flip fp32_infer -> fp16_infer at Config load,
#: which loads the LLMs in half precision and .half()s the image backbone
#: (minddrive.py:245, :304, :407). Asserted mutually exclusive at :413.
_PRECISION = os.environ.get("MINDDRIVE_PRECISION", "fp32").strip().lower()
if _PRECISION not in ("fp16", "fp32"):
    raise RuntimeError(f"MINDDRIVE_PRECISION={_PRECISION!r} is not one of 'fp16', 'fp32'.")
if _PRECISION == "fp16":
    from mmcv import Config as _Config  # noqa: E402
    _orig_fromfile = _Config.fromfile

    def _fromfile_fp16(filename, *args, **kwargs):
        cfg = _orig_fromfile(filename, *args, **kwargs)
        model = cfg.get("model") if hasattr(cfg, "get") else None
        if model is not None:
            model["fp32_infer"] = False
            model["fp16_infer"] = True
        return cfg

    _Config.fromfile = staticmethod(_fromfile_fp16)
print(f"[tritrack] MindDrive precision = {_PRECISION} (upstream config ships fp32)", flush=True)

import cv2  # noqa: E402
from team_code import minddrive_b2d_agent as _md_agent  # noqa: E402
from team_code.minddrive_b2d_agent import MinddriveAgent  # noqa: E402

# Trajectory overlay on the front-camera mp4 (image only; see b2d_plan_overlay.py).
# Loaded by path so baselines/ never goes on sys.path.
import importlib.util as _ilu  # noqa: E402
_ov_spec = _ilu.spec_from_file_location(
    "tritrack_b2d_plan_overlay", Path(__file__).resolve().parent / "b2d_plan_overlay.py")
_ov = _ilu.module_from_spec(_ov_spec)
_ov_spec.loader.exec_module(_ov)


_MODEL_CACHE: dict[tuple[str, str], tuple[object, object]] = {}
_CACHE_ENABLED = os.environ.get("MINDDRIVE_CACHE_MODEL", "1") != "0"


def _build_once(config_path: str, ckpt_path: str):
    """Build + load through upstream's own ``setup()`` on a throwaway instance.

    Same approach as ``orion_agent._build_once``: no copy of upstream's build
    logic to drift, and ``object.__new__`` skips the CARLA-connecting
    ``AutonomousAgent.__init__``.
    """
    key = (config_path, ckpt_path)
    if _CACHE_ENABLED and key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    probe = object.__new__(MinddriveAgent)
    _saved = _md_agent.SAVE_PATH
    _md_agent.SAVE_PATH = None
    try:
        probe.setup(f"{config_path}+{ckpt_path}+__tritrack_preload__")
    finally:
        _md_agent.SAVE_PATH = _saved

    built = (probe.model, probe.inference_only_pipeline)
    if _CACHE_ENABLED:
        _MODEL_CACHE[key] = built
    return built


_VIDEO = os.environ.get("MINDDRIVE_VIDEO", "1") != "0"
_VIDEO_DIR = os.environ.get("MINDDRIVE_VIDEO_DIR", "")
_VIDEO_FPS = int(os.environ.get("MINDDRIVE_VIDEO_FPS", "10") or "10")
_VIDEO_W, _VIDEO_H = 1280, 720
_SIM_HZ = 20


class TriTrackMinddriveAgent(_ov.B2DPlanOverlayMixin, MinddriveAgent):
    """``MinddriveAgent`` with one cached model, JSON-only debug output and a
    front-camera mp4 tapped from the CAM_FRONT array the policy already gets."""

    _OV_LABEL = "MindDrive"

    @staticmethod
    def _ov_unpack(args):
        # control_pid(path_waypoint, speed_waypoint, speed, target)
        return args[0], args[1], args[3]

    def save(self, tick_data, result_vis=None):
        # Upstream writes seven 1600x900 PNGs every 10th tick (~230 GB over
        # cs3_bench100, see orion_agent.save). Keep only the JSON.
        frame = self.step // 10
        with open(self.save_path / 'meta' / ('%04d.json' % frame), 'w') as fh:
            _json.dump(self.pid_metadata, fh, indent=4)
        with open(self.save_path / 'metric_info.json', 'w') as fh:
            _json.dump(self.metric_info, fh, indent=4)

    def _video_open(self):
        self._video_proc = None
        if not (_VIDEO and _VIDEO_DIR):
            return
        out_dir = Path(_VIDEO_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = _re.sub(r"[^A-Za-z0-9_.-]", "_", str(self.save_name))[:120] or "route"
        try:
            self._video_proc = _subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error",
                 "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{_VIDEO_W}x{_VIDEO_H}", "-r", str(_VIDEO_FPS), "-i", "-",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                 str(out_dir / f"{stem}.mp4")],
                stdin=_subprocess.PIPE,
                stdout=_subprocess.DEVNULL, stderr=_subprocess.DEVNULL)
        except Exception as exc:
            print(f"[tritrack] video disabled ({exc})", flush=True)
            self._video_proc = None

    def _video_write(self, input_data, control=None):
        proc = getattr(self, "_video_proc", None)
        if proc is None or proc.stdin is None or self.step % self._video_stride:
            return
        try:
            frame = input_data["CAM_FRONT"][1][:, :, :3]
            if (frame.shape[1], frame.shape[0]) != (_VIDEO_W, _VIDEO_H):
                frame = cv2.resize(frame, (_VIDEO_W, _VIDEO_H),
                                   interpolation=cv2.INTER_AREA)
            try:
                frame = self._ov_draw(frame, control, input_data['SPEED'][1]['speed'])
            except Exception as exc:          # never lose the frame over the overlay
                print(f'[tritrack] overlay failed: {exc}', flush=True)
            proc.stdin.write(frame.tobytes())
        except Exception:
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
        self._video_close()
        super().destroy()

    def setup(self, path_to_conf_file):
        parts = path_to_conf_file.split("+")
        if len(parts) < 2:
            raise RuntimeError(
                "--agent-config for MindDrive must be '<config.py>+<checkpoint.pth>' "
                f"(got {path_to_conf_file!r}). run_minddrive.sh builds this for you.")

        if _CACHE_ENABLED:
            self.setup_model(*_build_once(parts[0], parts[1]))

        super().setup(path_to_conf_file)

        # Re-arm the streaming-memory reset for this route; see orion_agent.
        if _CACHE_ENABLED and getattr(self, "model", None) is not None:
            self.model.test_flag = False

        self._ov_arm()
        self._video_stride = max(1, round(_SIM_HZ / max(1, _VIDEO_FPS)))
        self._video_open()


_preload_cfg = os.environ.get("MINDDRIVE_CONFIG")
_preload_ckpt = os.environ.get("MINDDRIVE_CKPT")
if _CACHE_ENABLED and os.environ.get("MINDDRIVE_PRELOAD", "1") != "0" \
        and _preload_cfg and _preload_ckpt:
    print("[tritrack] MindDrive preloading model (once per run)", flush=True)
    _build_once(_preload_cfg, _preload_ckpt)
    print("[tritrack] MindDrive model ready", flush=True)


def get_entry_point():
    return "TriTrackMinddriveAgent" if _CACHE_ENABLED else "MinddriveAgent"
