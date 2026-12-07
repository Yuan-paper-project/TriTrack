#!/usr/bin/env python3
"""Collect a SimLingo-format finetuning dataset by driving PDM-Lite around a
TriTrack map.

Read ``DATA_COLLECTION.md`` first — it explains how much data to collect and
why the traffic lights get retimed.  This file is the mechanism.

What it does
------------
For every (weather, repetition) pass it runs SimLingo's PDM-Lite expert over a
route file and writes frames in exactly the layout
``simlingo_training/dataloader/dataset_base.py`` expects.  Between passes it
varies the weather, which on a 913 m map is the only cheap source of variety
you have.

Why it launches CARLA itself
----------------------------
Unlike TriTrack's evaluation path (Bench2Drive's evaluator starts its own
server, hence ``run_eval.sh``'s "do not start one yourself"), SimLingo's
``leaderboard_autopilot`` evaluator does **not** — its SLURM script starts
CarlaUE4.sh and blindly ``sleep 180``s.  So this script owns the server, and
health-checks it over the Python API instead of sleeping.

Usage
-----
    # what would run, without a simulator
    python tools/collect_simlingo_data.py --dry-run

    # tier 0 — pipeline sanity check, ~1-2k frames
    python tools/collect_simlingo_data.py --weathers ClearNoon --repetitions 1

    # tier 1 — the real target, ~30-50k frames
    python tools/collect_simlingo_data.py \
        --routes routes/cs3_collect.xml \
        --weathers ClearNoon,CloudyNoon,WetNoon,ClearSunset,HardRainNoon,ClearNight \
        --repetitions 2

    # held-out split for validation (a different route file, same dataset root)
    python tools/collect_simlingo_data.py \
        --routes routes/cs3_devtest.xml --split routes_validation \
        --weathers ClearNoon --repetitions 1

    # report on what is already on disk, collect nothing
    python tools/collect_simlingo_data.py --summarise-only
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

TRITRACK_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TRITRACK_ROOT))

# Imported at module scope (unlike the leaderboard imports further down, which
# stay lazy) purely for its side effect of reading tritrack.env, so the
# SIMLINGO_* defaults below see it.
from tritrack import config  # noqa: E402

#: No hardcoded fallbacks: neither the SimLingo tree nor its conda env travels
#: with this repo, so these must come from tritrack.env or the command line.
#: argparse marks the corresponding options required when they are None.
_simlingo_root = os.environ.get("SIMLINGO_ROOT")
DEFAULT_SIMLINGO_ROOT = Path(_simlingo_root) if _simlingo_root else None

_collect_python = (os.environ.get("TRITRACK_COLLECT_PYTHON")
                   or os.environ.get("SIMLINGO_PYTHON"))
DEFAULT_PYTHON = Path(_collect_python) if _collect_python else None

#: Ports 2000 / 2010 / 3000 / 9090 belong to other users on this workstation.
DEFAULT_CARLA_PORT = 2500
DEFAULT_TM_PORT = 2520

#: ``dataset_base.py:190`` globs ``<data_path>/data/simlingo/*/*/*/Town*``.
#: Three wildcard levels, and a leaf that starts with "Town" — neither is
#: configurable upstream, so both are baked in here.  See _save_path().
GLOB_DEPTH = 3


# --------------------------------------------------------------------------- #
# child mode — runs inside the simlingo env, one pass
# --------------------------------------------------------------------------- #

def run_child() -> int:
    """Apply the collection patches, then hand over to SimLingo's evaluator.

    Runs in a subprocess so that a CARLA/UE crash kills one pass, not the whole
    collection, and so the parent can keep using its own interpreter.
    """
    from tritrack import collect_patches

    collect_patches.apply_all(
        green_time=float(os.environ["TRITRACK_TL_GREEN"]),
        yellow_time=float(os.environ["TRITRACK_TL_YELLOW"]),
        red_time=(float(os.environ["TRITRACK_TL_RED"])
                  if os.environ.get("TRITRACK_TL_RED") else None),
    )

    from leaderboard.leaderboard_evaluator_local import main as evaluator_main

    # evaluator_main() re-parses sys.argv with its own argparse, so everything
    # left on it must be a flag *it* knows.
    try:
        evaluator_main()
    except SystemExit as exc:          # the evaluator exits explicitly
        return int(exc.code or 0)
    return 0


# --------------------------------------------------------------------------- #
# route files: weather injection
# --------------------------------------------------------------------------- #

def write_weather_variant(src: Path, dst: Path, preset: str) -> int:
    """Copy ``src`` with every route's ``<weathers>`` block set to ``preset``.

    The route generator can already cycle weathers *across* routes
    (``make_routes.py --weathers``), but for collection we want the whole route
    set under one weather per pass, so that a pass is a clean, labelled slice.
    """
    from tritrack.routegen import WEATHER_PRESETS

    if preset not in WEATHER_PRESETS:
        raise SystemExit(
            f"unknown weather preset {preset!r}; available: "
            f"{', '.join(sorted(WEATHER_PRESETS))}")

    tree = ET.parse(src)
    root = tree.getroot()
    routes = root.findall("route")
    for route in routes:
        for old in route.findall("weathers"):
            route.remove(old)
        weathers = ET.SubElement(route, "weathers")
        for percentage in (0, 100):
            attrs = {"route_percentage": str(percentage)}
            attrs.update({k: str(v) for k, v in WEATHER_PRESETS[preset].items()})
            ET.SubElement(weathers, "weather", **attrs)

    dst.parent.mkdir(parents=True, exist_ok=True)
    tree.write(dst, encoding="utf-8", xml_declaration=True)
    return len(routes)


def route_town(routes_xml: Path) -> str:
    """The ``town=`` attribute shared by every route in the file."""
    towns = {r.get("town") for r in ET.parse(routes_xml).getroot().findall("route")}
    if len(towns) != 1:
        raise SystemExit(f"{routes_xml} mixes towns {towns}; collect one map at a time")
    return towns.pop()


# --------------------------------------------------------------------------- #
# CARLA server
# --------------------------------------------------------------------------- #

def carla_is_up(port: int, timeout: float = 2.0) -> bool:
    import socket
    with socket.socket() as sock:
        sock.settimeout(timeout)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def launch_carla(carla_root: Path, port: int, extra_args: str,
                 log: Path, wait: float = 300.0) -> subprocess.Popen:
    """Start CarlaUE4.sh and block until the RPC port answers.

    Polls instead of the upstream ``sleep 180`` — on a warm page cache the
    server is up in ~20 s, and on a cold one 180 s is sometimes not enough.
    """
    cmd = [str(carla_root / "CarlaUE4.sh"),
           f"-carla-rpc-port={port}",
           f"-carla-streaming-port={port + 1}",
           "-nosound"]
    if extra_args:
        cmd += extra_args.split()

    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"[collect] launching CARLA: {' '.join(cmd)}", flush=True)
    handle = open(log, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT,
                            preexec_fn=os.setsid)

    deadline = time.time() + wait
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"CARLA exited with {proc.returncode}; see {log}")
        if carla_is_up(port):
            # The port opens slightly before the server will accept a
            # load_world, so give it a moment past the handshake.
            time.sleep(5)
            print(f"[collect] CARLA up on {port}", flush=True)
            return proc
        time.sleep(2)

    kill_carla(proc)
    raise SystemExit(f"CARLA did not open port {port} within {wait:.0f}s; see {log}")


def kill_carla(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    print("[collect] stopping CARLA", flush=True)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=30)
    except Exception:                                   # noqa: BLE001
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:                               # noqa: BLE001
            pass


# --------------------------------------------------------------------------- #
# one collection pass
# --------------------------------------------------------------------------- #

def _save_path(root: Path, split: str, weather: str) -> Path:
    """``<root>/data/simlingo/tritrack/<split>/<weather>``.

    Exactly ``GLOB_DEPTH`` levels below ``data/simlingo`` so the training
    dataloader's ``*/*/*/Town*`` glob reaches the route directories, and with
    ``<split>`` in the path because ``dataset_base.py`` splits train/val by
    testing for the substrings ``routes_training`` / ``routes_validation``
    whenever the dreamer datamodule is active.
    """
    path = root / "data" / "simlingo" / "tritrack" / split / weather
    depth = len(path.relative_to(root / "data" / "simlingo").parts)
    assert depth == GLOB_DEPTH, f"save path depth {depth} != {GLOB_DEPTH}"
    return path


def build_env(args, routes_xml: Path, save_path: Path, town_tag: str,
              repetition: int) -> dict:
    simlingo = args.simlingo_root
    leaderboard = simlingo / "leaderboard_autopilot"
    scenario_runner = simlingo / "scenario_runner_autopilot"
    conda_site = DEFAULT_PYTHON.parent.parent / "lib" / "python3.10" / "site-packages"

    # Drop inherited entries pointing at the other CARLA checkouts on this box:
    # a stray srunner/leaderboard on the path shadows the vendored one and the
    # run silently uses different criteria.  Same rule as run_eval.sh.
    inherited = [e for e in os.environ.get("PYTHONPATH", "").split(":")
                 if e and "/CC/" not in e and "op_carla" not in e]

    env = dict(os.environ)
    env.update({
        "CARLA_ROOT": str(args.carla_root),
        "LEADERBOARD_ROOT": str(leaderboard),
        "SCENARIO_RUNNER_ROOT": str(scenario_runner),
        # Order matters twice over:
        #  * leaderboard_autopilot / scenario_runner_autopilot come BEFORE the
        #    SimLingo repo root, because that root also contains plain
        #    `leaderboard/` and `scenario_runner/` packages which would
        #    otherwise shadow the autopilot ones the expert is written against;
        #  * team_code/ has to be on the path at all, because data_agent.py
        #    does a sibling import (`from autopilot import AutoPilot`) and the
        #    leaderboard's agent loader does not add the agent's own directory.
        "PYTHONPATH": ":".join([
            str(TRITRACK_ROOT), str(leaderboard), str(scenario_runner),
            str(args.carla_root / "PythonAPI" / "carla"), str(conda_site),
            str(simlingo), str(simlingo / "team_code"),
            *inherited,
        ]),

        # --- what the PDM-Lite data agent reads directly ---------------------
        # TOWN and REPETITION become the route directory name in
        # team_code/autopilot.py:131 -> "<TOWN>_Rep<REPETITION>_<route_index>".
        # TOWN therefore has to start with "Town" for the dataloader glob.
        "SAVE_PATH": str(save_path),
        "TOWN": town_tag,
        "REPETITION": str(repetition),
        "DATAGEN": "1",
        "CHALLENGE_TRACK_CODENAME": "MAP",
        "REPETITIONS": "1",
        "DEBUG_CHALLENGE": "0",
        "ROUTES": str(routes_xml),

        # --- consumed by tritrack.collect_patches in the child ---------------
        "TRITRACK_TL_GREEN": str(args.green_time),
        "TRITRACK_TL_YELLOW": str(args.yellow_time),
        "TRITRACK_TL_RED": "" if args.red_time is None else str(args.red_time),

        # SSH sessions inherit no graphics environment.
        "DISPLAY": os.environ.get("DISPLAY", ":1"),
    })
    env.pop("SDL_VIDEODRIVER", None)
    return env


def run_pass(args, weather: str, repetition: int, carla_port: int) -> bool:
    """One (weather, repetition) sweep over the whole route file."""
    root = args.out
    routes_xml = root / "routes" / f"{args.routes.stem}_{weather}.xml"
    n_routes = write_weather_variant(args.routes, routes_xml, weather)

    save_path = _save_path(root, args.split, weather)
    save_path.mkdir(parents=True, exist_ok=True)
    checkpoint = root / "results" / f"{args.split}_{weather}_Rep{repetition}.json"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    # autopilot.py mkdirs each route dir with exist_ok=False, so a rerun of the
    # same (weather, repetition) fails route-by-route rather than resuming.
    # --resume uses the evaluator's own checkpoint to skip finished routes.
    existing = sorted(save_path.glob(f"{args.town_tag}_Rep{repetition}_*"))
    if existing and not args.resume:
        print(f"[collect] SKIP {weather} Rep{repetition}: "
              f"{len(existing)} route dirs already exist "
              f"(pass --resume to continue, or use a higher --rep-start)",
              flush=True)
        return True

    cmd = [
        str(args.python), "-u", str(Path(__file__).resolve()), "--_child",
        "--port", str(carla_port),
        "--traffic-manager-port", str(args.tm_port),
        "--traffic-manager-seed", str(args.seed + repetition),
        "--routes", str(routes_xml),
        "--repetitions", "1",
        "--track", "MAP",
        "--checkpoint", str(checkpoint),
        "--agent", str(args.simlingo_root / "team_code" / "data_agent.py"),
        "--agent-config", str(routes_xml),
        "--debug", "0",
        "--resume", "1" if args.resume else "0",
        "--timeout", str(args.timeout),
    ]

    env = build_env(args, routes_xml, save_path, args.town_tag, repetition)

    print(f"\n[collect] === {weather} Rep{repetition} — {n_routes} routes -> "
          f"{save_path} ===", flush=True)
    if args.dry_run:
        print("[collect] (dry run) " + " ".join(cmd), flush=True)
        return True

    # cwd matters: the expert resolves a few of its assets relative to the
    # SimLingo repo root.
    result = subprocess.run(cmd, env=env, cwd=str(args.simlingo_root), check=False)
    if result.returncode != 0:
        print(f"[collect] pass returned {result.returncode} — continuing",
              flush=True)
    return result.returncode == 0


# --------------------------------------------------------------------------- #
# summary
# --------------------------------------------------------------------------- #

def summarise(root: Path, sample_every: int = 10) -> None:
    """Report frame counts and the stationary fraction of what is on disk.

    The stationary fraction is the number that decides whether the dataset is
    usable: SimLingo's failure on this map is that it brakes when it should
    not, so a corpus dominated by stopped frames trains in exactly the wrong
    direction.  SimLingo's own bucket mix budgets roughly 14% for
    ``start_from_stop`` + ``leading_object_traffic.traffic_light`` combined.
    """
    data_root = root / "data" / "simlingo"
    if not data_root.is_dir():
        print(f"[collect] nothing collected yet under {data_root}", flush=True)
        return

    route_dirs = sorted(data_root.glob("*/*/*/Town*"))
    print(f"\n[collect] ---- dataset summary: {root} ----", flush=True)
    print(f"[collect] route dirs matching the training glob "
          f"'*/*/*/Town*': {len(route_dirs)}", flush=True)
    if not route_dirs:
        print("[collect] WARNING: the training dataloader would find 0 routes.",
              flush=True)
        return

    total_frames = incomplete = 0
    sampled = stationary = light_stopped = 0
    for route_dir in route_dirs:
        frames = sorted((route_dir / "measurements").glob("*.json.gz"))
        total_frames += len(frames)
        if not (route_dir / "results.json.gz").is_file():
            incomplete += 1
        for frame in frames[::sample_every]:
            try:
                with gzip.open(frame, "rt", encoding="utf-8") as handle:
                    meas = json.load(handle)
            except Exception:                            # noqa: BLE001
                continue
            sampled += 1
            if float(meas.get("speed", 0.0)) < 0.1:
                stationary += 1
                if meas.get("light_hazard"):
                    light_stopped += 1

    size_gb = sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / 1e9
    print(f"[collect] frames: {total_frames}  "
          f"(~{total_frames / 4 / 60:.0f} min of sim time at 4 frames/s)",
          flush=True)
    print(f"[collect] on disk: {size_gb:.1f} GB", flush=True)
    if incomplete:
        print(f"[collect] {incomplete} route dirs have no results.json.gz — the "
              f"training dataloader drops these when filter_infractions_per_route "
              f"is on", flush=True)
    if sampled:
        print(f"[collect] stationary (speed < 0.1 m/s): "
              f"{100 * stationary / sampled:.1f}% of {sampled} sampled frames, "
              f"of which {100 * light_stopped / max(stationary, 1):.0f}% at a red "
              f"light", flush=True)
        if stationary / sampled > 0.25:
            print("[collect] WARNING: >25% stationary. Lower --green-time/"
                  "--yellow-time, or filter these frames before training — see "
                  "DATA_COLLECTION.md.", flush=True)


# --------------------------------------------------------------------------- #
# cli
# --------------------------------------------------------------------------- #

def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument("--routes", type=Path,
                        default=TRITRACK_ROOT / "routes" / "cs3_routes.xml",
                        help="route XML to drive (default: %(default)s)")
    parser.add_argument("--out", type=Path,
                        default=TRITRACK_ROOT / "datasets" / "cs3_simlingo",
                        help="dataset root (default: %(default)s)")
    parser.add_argument("--split", default="routes_training",
                        choices=["routes_training", "routes_validation"],
                        help="dataset_base.py splits train/val on this substring")
    parser.add_argument("--weathers",
                        default="ClearNoon,CloudyNoon,WetNoon,ClearSunset",
                        help="comma-separated presets, one collection pass each")
    parser.add_argument("--repetitions", type=int, default=1,
                        help="passes per weather (traffic seed varies per pass)")
    parser.add_argument("--rep-start", type=int, default=0,
                        help="first repetition index; raise it to add data to an "
                             "existing dataset without colliding with its dirs")
    parser.add_argument("--town-tag", default="Town_cs3",
                        help="route dir prefix; MUST start with 'Town' for the "
                             "training dataloader glob (default: %(default)s)")

    parser.add_argument("--green-time", type=float, default=6.0,
                        help="traffic light green, seconds (default: %(default)s)")
    parser.add_argument("--yellow-time", type=float, default=2.0,
                        help="traffic light yellow, seconds (default: %(default)s)")
    parser.add_argument("--red-time", type=float, default=None,
                        help="explicit red; normally left derived from the phase "
                             "count — see tritrack/collect_patches.py")

    parser.add_argument("--carla-root", type=Path, default=config.CARLA_ROOT,
                        help="default: TRITRACK_CARLA_ROOT (%(default)s)")
    parser.add_argument("--simlingo-root", type=Path,
                        default=DEFAULT_SIMLINGO_ROOT,
                        required=DEFAULT_SIMLINGO_ROOT is None,
                        help="default: $SIMLINGO_ROOT from tritrack.env")
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON,
                        required=DEFAULT_PYTHON is None,
                        help="interpreter for the child (the simlingo conda "
                             "env); default: $SIMLINGO_PYTHON from tritrack.env")
    parser.add_argument("--port", type=int, default=DEFAULT_CARLA_PORT,
                        help="CARLA RPC port (2000/2010/3000 are other users')")
    parser.add_argument("--tm-port", type=int, default=DEFAULT_TM_PORT)
    parser.add_argument("--seed", type=int, default=100,
                        help="base traffic-manager seed")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--carla-args", default=os.environ.get(
        "TRITRACK_CARLA_ARGS", "-RenderOffScreen -quality-level=Epic"),
        help="extra CarlaUE4.sh flags (default: %(default)s)")
    parser.add_argument("--no-launch-carla", action="store_true",
                        help="assume a server is already listening on --port")

    parser.add_argument("--resume", action="store_true",
                        help="continue a partially collected pass")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan and the commands, run nothing")
    parser.add_argument("--summarise-only", action="store_true",
                        help="report on --out and exit")

    return parser.parse_args(argv)


def preflight(args) -> None:
    problems = []
    if not args.routes.is_file():
        problems.append(f"routes file not found: {args.routes}")
    if not (args.carla_root / "CarlaUE4.sh").is_file():
        problems.append(f"no CARLA install at {args.carla_root}")
    if not (args.simlingo_root / "team_code" / "data_agent.py").is_file():
        problems.append(f"no SimLingo data_agent under {args.simlingo_root}")
    if not (args.simlingo_root / "leaderboard_autopilot").is_dir():
        problems.append(f"no leaderboard_autopilot under {args.simlingo_root}")
    if not args.python.is_file():
        problems.append(f"interpreter not found: {args.python}")
    if not args.town_tag.startswith("Town"):
        problems.append(
            f"--town-tag {args.town_tag!r} must start with 'Town': the training "
            f"dataloader globs '*/*/*/Town*' (dataset_base.py:190) and would "
            f"otherwise find zero routes")
    if shutil.disk_usage(args.out.parent if args.out.parent.exists()
                         else TRITRACK_ROOT).free < 30e9:
        problems.append("less than 30 GB free on the dataset volume")
    if problems:
        raise SystemExit("[collect] preflight failed:\n  - "
                         + "\n  - ".join(problems))
    check_child_imports(args)


#: Imported inside the child interpreter by check_child_imports().  Kept as a
#: string rather than a helper module because it has to run under the *other*
#: conda env, where TriTrack's own package layout is the only thing shared.
_IMPORT_PROBE = """
import importlib.util as iu, os, sys
import leaderboard.leaderboard_evaluator_local           # the autopilot one
import srunner.scenariomanager.carla_data_provider
from tritrack import collect_patches
lb = leaderboard.leaderboard_evaluator_local.__file__
assert 'leaderboard_autopilot' in lb, f'wrong leaderboard on the path: {lb}'
spec = iu.spec_from_file_location('data_agent', sys.argv[1])
mod = iu.module_from_spec(spec)
spec.loader.exec_module(mod)
print('probe ok:', mod.get_entry_point())
"""


def check_child_imports(args) -> None:
    """Import the whole collection stack in the child env before booting CARLA.

    PDM-Lite pulls in a long tail of packages (laspy, gym, h5py, a pinned
    webcolors) that the SimLingo *inference* env does not need, so a fresh env
    fails several minutes into a run, after the server has loaded the map.
    Two seconds here turns that into a readable error.
    """
    probe_env = build_env(args, args.routes, args.out, args.town_tag, 0)
    agent = args.simlingo_root / "team_code" / "data_agent.py"
    result = subprocess.run(
        [str(args.python), "-c", _IMPORT_PROBE, str(agent)],
        env=probe_env, cwd=str(args.simlingo_root),
        capture_output=True, text=True, check=False)
    if result.returncode != 0:
        tail = (result.stderr or result.stdout).strip().splitlines()[-6:]
        raise SystemExit(
            "[collect] the collection stack does not import under "
            f"{args.python}:\n    " + "\n    ".join(tail)
            + "\n  Most of these are plain missing packages — install them into "
              "that env and rerun.")
    print(f"[collect] child env ok ({args.python})", flush=True)


def main(argv: list[str]) -> int:
    # Child mode bypasses this file's own argparse entirely: the remaining
    # flags belong to SimLingo's evaluator, which parses sys.argv itself.
    if "--_child" in argv:
        rest = [a for a in argv if a != "--_child"]
        sys.argv = [sys.argv[0], *rest]
        return run_child()

    args = parse_args(argv)

    if args.summarise_only:
        summarise(args.out)
        return 0

    preflight(args)
    weathers = [w.strip() for w in args.weathers.split(",") if w.strip()]
    town = route_town(args.routes)
    passes = [(w, r) for w in weathers
              for r in range(args.rep_start, args.rep_start + args.repetitions)]

    print(f"[collect] map            {town}", flush=True)
    print(f"[collect] routes         {args.routes}", flush=True)
    print(f"[collect] dataset root   {args.out}", flush=True)
    print(f"[collect] split          {args.split}", flush=True)
    print(f"[collect] passes         {len(passes)} "
          f"({len(weathers)} weathers x {args.repetitions} repetitions)", flush=True)
    print(f"[collect] light timing   green={args.green_time}s "
          f"yellow={args.yellow_time}s -> 4-phase cycle "
          f"{4 * (args.green_time + args.yellow_time):.0f}s "
          f"(map default ~60s)", flush=True)

    carla = None
    try:
        if not args.no_launch_carla and not args.dry_run:
            if carla_is_up(args.port):
                raise SystemExit(
                    f"[collect] port {args.port} is already in use. Pass "
                    f"--no-launch-carla to reuse that server, or --port to move.")
            carla = launch_carla(args.carla_root, args.port, args.carla_args,
                                 args.out / "logs" / "carla.log")

        for weather, repetition in passes:
            run_pass(args, weather, repetition, args.port)
    finally:
        kill_carla(carla)

    if not args.dry_run:
        summarise(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
