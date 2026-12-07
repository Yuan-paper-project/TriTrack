"""TriTrack evaluation entrypoint.

Thin wrapper around ``leaderboard.leaderboard_evaluator.main()``: it applies the
TriTrack patches (custom-map loading + scenario discovery), fills in TriTrack
defaults, and forwards everything else untouched, so any flag the Bench2Drive
evaluator understands works here too.

    python -m tritrack.run_evaluation \
        --agent /path/to/my_vla_agent.py \
        --routes routes/cs3_devtest.xml

The evaluator starts its own CARLA server from $CARLA_ROOT, so do not launch one
yourself (use run_eval.sh, which sets DISPLAY and the library paths first).
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from tritrack import config


def _known_leaderboard_flags() -> set[str]:
    return {
        "--host", "--port", "--traffic-manager-port", "--traffic-manager-seed",
        "--debug", "--record", "--timeout", "--routes", "--routes-subset",
        "--repetitions", "--agent", "-a", "--agent-config", "--track",
        "--resume", "--checkpoint", "--debug-checkpoint", "--gpu-rank",
    }


def build_argv(args, passthrough) -> list[str]:
    argv = [
        "leaderboard_evaluator.py",
        "--routes", str(args.routes),
        "--repetitions", str(args.repetitions),
        "--track", args.track,
        "--checkpoint", str(args.checkpoint),
        "--debug-checkpoint", str(args.debug_checkpoint),
        "--agent", str(args.agent),
        "--agent-config", args.agent_config,
        "--port", str(args.port),
        "--traffic-manager-port", str(args.traffic_manager_port),
        "--gpu-rank", str(args.gpu_rank),
        "--debug", str(args.debug),
        "--timeout", str(args.timeout),
    ]
    if args.routes_subset:
        argv += ["--routes-subset", args.routes_subset]
    if args.record:
        argv += ["--record", args.record]
    if args.resume:
        argv += ["--resume", "True"]
    argv += list(passthrough)
    return argv


def main() -> int:
    parser = argparse.ArgumentParser(
        description="TriTrack: Bench2Drive-style evaluation on a custom CARLA map",
        allow_abbrev=False)
    parser.add_argument("--agent", required=True,
                        help="Path to the agent .py (AutonomousAgent subclass)")
    parser.add_argument("--agent-config", default="",
                        help="Passed verbatim to agent.setup()")
    parser.add_argument("--routes", default=None,
                        help="Route XML (default: routes/cs3_devtest.xml)")
    parser.add_argument("--routes-subset", default="",
                        help="e.g. '3' or '0-4,7'")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--track", default="SENSORS", choices=["SENSORS", "MAP"])
    parser.add_argument("--checkpoint", default=None,
                        help="results json (default: results/<run-id>.json)")
    parser.add_argument("--debug-checkpoint", default=None,
                        help="live results txt (default: alongside --checkpoint)")
    parser.add_argument("--run-id", default=None,
                        help="Name for this run; defaults to <agent>_<timestamp>")
    # NOT 2000: this workstation is shared, and another user's vEDGAR Docker
    # container polls 2000 forever with a mismatched CARLA client. It connects
    # to whatever server is listening there, calls load_world() and destroys the
    # hero actor mid-run — which surfaces as "parent actor not found", endless
    # "Invalid session: no stream available", or a libcarla segfault, i.e. it
    # looks exactly like your run crashing. 2500 is the agreed-free port.
    parser.add_argument("--port", type=int, default=2500)
    parser.add_argument("--traffic-manager-port", type=int, default=8000)
    parser.add_argument("--gpu-rank", type=int, default=0)
    parser.add_argument("--debug", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--record", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--map", default=None,
                        help="Sanity-check that every route targets this map")
    args, passthrough = parser.parse_known_args()

    unknown = [a for a in passthrough
               if a.startswith("-") and a.split("=")[0] not in _known_leaderboard_flags()]
    if unknown:
        parser.error(f"unrecognised arguments: {' '.join(unknown)}")

    config.ensure_sys_path()

    if args.routes is None:
        args.routes = config.ROUTES_DIR / "cs3_devtest.xml"
    args.routes = Path(args.routes).resolve()
    if not args.routes.is_file():
        parser.error(f"routes file not found: {args.routes}")

    run_id = args.run_id or "{}_{}".format(
        Path(args.agent).stem, datetime.now().strftime("%m%d_%H%M%S"))
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.checkpoint is None:
        args.checkpoint = config.RESULTS_DIR / f"{run_id}.json"
    if args.debug_checkpoint is None:
        args.debug_checkpoint = Path(str(args.checkpoint)).with_suffix(".live.txt")

    _assert_ports_free(args.port, parser)
    if args.map:
        _assert_routes_use_map(args.routes, args.map, parser)

    # Patch before the evaluator is imported anywhere.
    from tritrack import patches
    patches.apply_all()

    print(f"[tritrack] run id      : {run_id}", flush=True)
    print(f"[tritrack] routes      : {args.routes}", flush=True)
    print(f"[tritrack] agent       : {args.agent}", flush=True)
    print(f"[tritrack] checkpoint  : {args.checkpoint}", flush=True)
    print(f"[tritrack] CARLA_ROOT  : {os.environ['CARLA_ROOT']}", flush=True)

    # Import the agent module before the evaluator, which launches CARLA in
    # LeaderboardEvaluator.__init__ (_setup_simulation) and only imports the
    # agent afterwards. A GPU-heavy agent that preloads its weights at import
    # therefore has to fit in whatever CARLA left over, and for an 8B VLM on a
    # 24 GB card it does not. Importing first inverts that: the model (and any
    # pool it reserves) gets the empty card, CARLA takes the remainder.
    #
    # Safe to do twice: the evaluator does `importlib.import_module(<basename>)`
    # with the agent's directory on sys.path, so this primes sys.modules under
    # exactly that key and its own import is a cache hit -- NOT a second copy
    # of the weights. Off by default; the server then starts first, as before.
    if os.environ.get("TRITRACK_PRELOAD_AGENT", "") not in ("", "0"):
        import importlib
        _agent_dir = str(Path(args.agent).resolve().parent)
        _agent_mod = Path(args.agent).name.split(".")[0]
        sys.path.insert(0, _agent_dir)
        print(f"[tritrack] preloading agent module {_agent_mod!r} before CARLA starts",
              flush=True)
        importlib.import_module(_agent_mod)

    from leaderboard import leaderboard_evaluator

    sys.argv = build_argv(args, passthrough)
    try:
        leaderboard_evaluator.main()
    except SystemExit as exc:
        code = exc.code or 0
    else:
        code = 0

    print(f"\n[tritrack] results written to {args.checkpoint}", flush=True)
    print(f"[tritrack] summarise with:  python -m tritrack.report {args.checkpoint}",
          flush=True)
    return code


def _assert_ports_free(port: int, parser) -> None:
    """CARLA needs `port` (RPC), `port+1` (streaming) and `port+2` (secondary).

    The evaluator only ever looks for a free RPC port. If a previous server was
    killed hard and still holds the streaming port, the new server starts, the
    world loads, and then every sensor silently fails with "Invalid session: no
    stream available" until the route dies on "A sensor took too long to send
    their data" — a very expensive way to learn about a stale process.
    """
    import socket

    busy = []
    for offset in (0, 1, 2):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port + offset))
            except OSError:
                busy.append(port + offset)
    if busy:
        parser.error(
            f"port(s) {busy} are in use — CARLA needs {port}, {port + 1} and "
            f"{port + 2}. Kill leftover servers (pkill -9 -f CarlaUE4) or pass a "
            f"different --port.")

    # A free bind is necessary but not sufficient on this shared box: a foreign
    # *client* that polls a port leaves it bindable, then attaches to your
    # server the moment it starts. Known offenders: 2000 (vEDGAR container),
    # 2010 and 3000 (another user's long-lived CARLA servers).
    if port in (2000, 2010, 3000):
        print(f"\033[93m[tritrack] warning: port {port} is claimed by another "
              f"user's process on this workstation; runs there fail in ways "
              f"that look like CARLA crashing. Use --port 2500.\033[0m", flush=True)


def _assert_routes_use_map(routes: Path, map_name: str, parser) -> None:
    import xml.etree.ElementTree as ET
    towns = {r.attrib.get("town") for r in ET.parse(routes).iter("route")}
    wrong = {t for t in towns if (t or "").split("/")[-1] != map_name}
    if wrong:
        parser.error(f"{routes} contains routes for {sorted(wrong)}, expected '{map_name}'")


if __name__ == "__main__":
    sys.exit(main())
