"""Central path / map configuration for TriTrack.

Everything is overridable through environment variables so the framework can be
moved to another machine without editing code.  The machine-specific values live
in ``tritrack.env`` (gitignored, documented by ``tritrack.env.example``); nothing
in this file is specific to one workstation.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# Machine configuration (tritrack.env)
# --------------------------------------------------------------------------- #

#: The repo itself.  Located from this file, never from the environment, because
#: tritrack.env lives inside it and has to be found before it can be read.
REPO_ROOT = Path(__file__).resolve().parent.parent

ENV_FILE = Path(os.environ.get("TRITRACK_ENV_FILE", REPO_ROOT / "tritrack.env"))


def _load_env_file(path: Path = ENV_FILE) -> None:
    """Merge ``tritrack.env`` into ``os.environ`` without overriding it.

    This is the one file that is allowed to contain paths specific to a single
    machine; it is gitignored, and tritrack.env.example documents every key.
    Reading it here (and not only in run_eval.sh) is what lets the python
    entrypoints — tools/validate_setup.py, tools/*.py, ``-m tritrack.report`` —
    work on a fresh checkout without the shell wrapper.

    Deliberately *not* a shell parser: values are taken literally, so a path
    containing spaces or ``$`` needs no quoting and cannot execute anything.
    An already-exported variable wins, so a single key can be overridden for
    one run without editing the file.
    """
    if not path.is_file():
        return
    for lineno, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        if not sep:
            print(f"[tritrack] {path}:{lineno}: ignoring line without '=': "
                  f"{raw!r}", flush=True)
            continue
        os.environ.setdefault(key.strip(), value.strip())


_load_env_file()


# --------------------------------------------------------------------------- #
# Roots
# --------------------------------------------------------------------------- #

TRITRACK_ROOT = Path(os.environ.get("TRITRACK_ROOT", REPO_ROOT))


def _resolve_carla_root() -> Path:
    """Find the CARLA install, preferring the one this repo was configured for.

    TRITRACK_CARLA_ROOT (from tritrack.env or the environment) is authoritative.
    A plain CARLA_ROOT is only *considered*, never trusted: shared workstations
    routinely export a stale one — this repo was moved off a machine whose shell
    profile pointed CARLA_ROOT at a deleted tree — and inheriting it silently
    evaluates against the wrong code, failing much later inside the evaluator's
    server launch.  A candidate counts only if CarlaUE4.sh is actually there.
    """
    preferred = os.environ.get("TRITRACK_CARLA_ROOT")
    inherited = os.environ.get("CARLA_ROOT")
    candidates = [("TRITRACK_CARLA_ROOT", preferred), ("CARLA_ROOT", inherited)]

    for source, cand in candidates:
        if not cand or not (Path(cand) / "CarlaUE4.sh").is_file():
            continue
        if source == "CARLA_ROOT":
            if preferred:
                print(f"[tritrack] TRITRACK_CARLA_ROOT={preferred!r} is not a "
                      f"CARLA install, falling back to CARLA_ROOT={cand}",
                      flush=True)
            else:
                print(f"[tritrack] no TRITRACK_CARLA_ROOT set, using inherited "
                      f"CARLA_ROOT={cand}", flush=True)
        return Path(cand)

    guess = preferred or inherited
    if guess:
        print(f"[tritrack] warning: no CarlaUE4.sh under {guess!r} — set "
              f"TRITRACK_CARLA_ROOT in {ENV_FILE}", flush=True)
        return Path(guess)

    print(f"[tritrack] warning: no CARLA install configured. Copy "
          f"tritrack.env.example to {ENV_FILE} and set TRITRACK_CARLA_ROOT.",
          flush=True)
    return Path("/nonexistent/carla-root-not-configured")


CARLA_ROOT = _resolve_carla_root()

# The vendored Bench2Drive is authoritative.  Plain LEADERBOARD_ROOT /
# SCENARIO_RUNNER_ROOT from the environment are deliberately NOT honoured: this
# box exports SCENARIO_RUNNER_ROOT=~/CC/op_carla/scenario_runner, a different
# checkout with the same layout (so a "does the path look right" test passes)
# but an older atomic_criteria.  Evaluating against it silently changes the
# criteria the scores are computed from.  Override with TRITRACK_BENCH2DRIVE.
BENCH2DRIVE_ROOT = Path(os.environ.get(
    "TRITRACK_BENCH2DRIVE", TRITRACK_ROOT / "Bench2Drive"))

LEADERBOARD_ROOT = BENCH2DRIVE_ROOT / "leaderboard"
SCENARIO_RUNNER_ROOT = BENCH2DRIVE_ROOT / "scenario_runner"

# Where *you* drop your own scenario classes.  See scenarios/README.md.
SCENARIOS_DIR = Path(os.environ.get(
    "TRITRACK_SCENARIOS", TRITRACK_ROOT / "scenarios"))

ROUTES_DIR = Path(os.environ.get("TRITRACK_ROUTES", TRITRACK_ROOT / "routes"))
RESULTS_DIR = Path(os.environ.get("TRITRACK_RESULTS", TRITRACK_ROOT / "results"))
CONFIG_DIR = TRITRACK_ROOT / "configs"

CARLA_PYTHON_API = CARLA_ROOT / "PythonAPI" / "carla"


# --------------------------------------------------------------------------- #
# Maps
# --------------------------------------------------------------------------- #

@dataclass
class MapSpec:
    """A CARLA map usable by the framework.

    Attributes
    ----------
    name:
        Short name.  This is what goes into the ``town="..."`` attribute of a
        route XML and what shows up in ``results.json``.
    ue_path:
        Full Unreal package path, e.g.
        ``/Game/complete_scene_2/Maps/complete_scene_2/complete_scene_2``.
        Custom maps imported as a package MUST be loaded by full path: a bare
        name is ambiguous whenever more than one installed map ends with it
        (which is the case here, see complete_scene_2_MAP_NOTES.md §5).
    xodr:
        Path to the cooked OpenDRIVE file.  Used for *offline* route generation
        and validation — no running simulator required.
    """

    name: str
    ue_path: str
    xodr: Path | None = None
    notes: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def xodr_text(self) -> str:
        if not self.xodr or not Path(self.xodr).is_file():
            raise FileNotFoundError(
                f"No OpenDRIVE file for map '{self.name}' (looked at {self.xodr}). "
                "Custom maps expose it under "
                "CarlaUE4/Content/<pkg>/Maps/<map>/OpenDrive/<map>.xodr")
        return Path(self.xodr).read_text()

    def offline_map(self):
        """Build a ``carla.Map`` straight from the .xodr — no server needed."""
        import carla  # imported lazily; needs CARLA_PYTHON_API on sys.path
        return carla.Map(self.name, self.xodr_text)


def _default_xodr(package: str, map_name: str) -> Path:
    return (CARLA_ROOT / "CarlaUE4" / "Content" / package / "Maps" / map_name
            / "OpenDrive" / f"{map_name}.xodr")


#: The digital twin under evaluation.  Add further entries here (or via
#: configs/maps.json) if you build more twins.
#:
#: complete_scene_3 supersedes complete_scene_2: 116 of the 125 routes in
#: routes/ target it, and every scenario placement and the traffic-light patch
#: key off its road ids.  While the default was still complete_scene_2 the
#: preflight failed every one of those routes with "town='complete_scene_3' but
#: validating against 'complete_scene_2'".
DEFAULT_MAP = "complete_scene_3"

MAPS: dict[str, MapSpec] = {
    # Registered as a built-in as well as in configs/maps.json so a fresh clone
    # resolves the default map before any user config is read.
    "complete_scene_3": MapSpec(
        name="complete_scene_3",
        ue_path="/Game/complete_scene_3/Maps/complete_scene_3/complete_scene_3",
        xodr=_default_xodr("complete_scene_3", "complete_scene_3"),
        notes=("RoadRunner digital twin. Re-export of the complete_scene_2 "
               "scene with the traffic-light pole asset restored (2026-08-17); "
               "same road network, junction/object ids shifted by 2."),
    ),
    # Superseded, kept because 9 routes in routes/ still reference it.
    "complete_scene_2": MapSpec(
        name="complete_scene_2",
        ue_path="/Game/complete_scene_2/Maps/complete_scene_2/complete_scene_2",
        xodr=_default_xodr("complete_scene_2", "complete_scene_2"),
        notes=("RoadRunner digital twin. Two maps named complete_scene_2 are "
               "installed; always load via the full /Game path."),
    ),
}


#: Placeholders usable in a configs/maps.json path.  Without these the file
#: could only hold absolute paths, which is why it used to be gitignored and had
#: to be hand-rewritten on every machine.
_PATH_VARS = {
    "CARLA_ROOT": lambda: str(CARLA_ROOT),
    "TRITRACK_ROOT": lambda: str(TRITRACK_ROOT),
}


def _expand_path(value: str) -> Path:
    """Expand ``${CARLA_ROOT}`` / ``${TRITRACK_ROOT}``, then ``~`` and $VARs."""
    for var, resolve in _PATH_VARS.items():
        value = value.replace("${" + var + "}", resolve())
    return Path(os.path.expanduser(os.path.expandvars(value)))


def _load_user_maps() -> None:
    """Merge configs/maps.json over the built-ins, if present."""
    path = CONFIG_DIR / "maps.json"
    if not path.is_file():
        return
    data = json.loads(path.read_text())
    for name, entry in data.items():
        # maps.json.example documents itself with a "_comment" key, and the
        # move instructions say to copy that file — so skip metadata keys
        # rather than dying on entry["ue_path"].
        if name.startswith("_"):
            continue
        xodr = entry.get("xodr")
        MAPS[name] = MapSpec(
            name=name,
            ue_path=entry["ue_path"],
            xodr=_expand_path(xodr) if xodr else None,
            notes=entry.get("notes", ""),
            meta=entry.get("meta", {}),
        )


_load_user_maps()


def get_map(name: str | None = None) -> MapSpec:
    name = name or os.environ.get("TRITRACK_MAP", DEFAULT_MAP)
    # Tolerate being handed a full /Game path.
    if name not in MAPS and "/" in name:
        short = name.rstrip("/").split("/")[-1]
        if short in MAPS:
            return MAPS[short]
    if name not in MAPS:
        raise KeyError(
            f"Unknown map '{name}'. Known: {sorted(MAPS)}. "
            f"Add it to tritrack/config.py or {CONFIG_DIR / 'maps.json'}.")
    return MAPS[name]


def resolve_town(town: str) -> str:
    """Route-XML ``town`` -> what to hand to ``client.load_world()``.

    Stock towns pass straight through; registered custom maps are expanded to
    their full Unreal package path.
    """
    try:
        return get_map(town).ue_path
    except KeyError:
        return town


def ensure_sys_path() -> None:
    """Put CARLA / leaderboard / scenario_runner on sys.path and in os.environ.

    The upstream code reads SCENARIO_RUNNER_ROOT from the environment at
    runtime (to discover scenario classes), so both matter.
    """
    import sys

    # Drop inherited entries that would shadow the vendored code with a
    # different checkout of the same packages.
    ours = {str(LEADERBOARD_ROOT), str(SCENARIO_RUNNER_ROOT), str(CARLA_PYTHON_API)}

    def _shadows(entry: str) -> bool:
        if not entry or entry in ours:
            return False
        base = Path(entry)
        return ((base / "srunner" / "scenarios").is_dir()
                or (base / "leaderboard" / "leaderboard_evaluator.py").is_file())

    shadowing = [p for p in sys.path if _shadows(p)]
    for p in shadowing:
        sys.path.remove(p)
        print(f"[tritrack] removed shadowing path {p!r} from sys.path", flush=True)

    for p in (CARLA_PYTHON_API, LEADERBOARD_ROOT, SCENARIO_RUNNER_ROOT):
        sp = str(p)
        if sp in sys.path:
            sys.path.remove(sp)
        sys.path.insert(0, sp)

    os.environ["CARLA_ROOT"] = str(CARLA_ROOT)
    os.environ["LEADERBOARD_ROOT"] = str(LEADERBOARD_ROOT)
    os.environ["SCENARIO_RUNNER_ROOT"] = str(SCENARIO_RUNNER_ROOT)
