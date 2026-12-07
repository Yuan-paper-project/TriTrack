#!/usr/bin/env python3
"""TriTrack preflight check — run this before burning simulator time.

Verifies, without starting CARLA:

  * the CARLA install, the map package and its OpenDRIVE are where we think
  * the Python side imports (carla, leaderboard, scenario_runner)
  * every route file parses, targets a known map, and its keypoints re-plan to
    the intended path (the leaderboard re-plans between keypoints at runtime)
  * every ``type="..."`` referenced by a route resolves to a scenario class,
    either from scenario_runner or from your TriTrack scenarios folder
  * every scenario trigger point actually sits on its route — the leaderboard
    silently drops triggers further than 2 m / 10 deg away
  * the agent file exposes get_entry_point()

    python tools/validate_setup.py
    python tools/validate_setup.py --routes routes/tritrack_routes.xml --agent path/to/agent.py
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tritrack import config  # noqa: E402

config.ensure_sys_path()

OK = "\033[92m  ok  \033[0m"
WARN = "\033[93m warn \033[0m"
FAIL = "\033[91m fail \033[0m"

_state = {"fail": 0, "warn": 0}


def report(status, message, detail=""):
    if status is FAIL:
        _state["fail"] += 1
    elif status is WARN:
        _state["warn"] += 1
    print(f"[{status}] {message}" + (f"\n           {detail}" if detail else ""))


# --------------------------------------------------------------------------- #

def check_install(map_spec) -> None:
    print("\n--- installation ---")
    carla_sh = config.CARLA_ROOT / "CarlaUE4.sh"
    report(OK if carla_sh.is_file() else FAIL,
           f"CARLA install: {config.CARLA_ROOT}",
           "" if carla_sh.is_file() else "CarlaUE4.sh not found")

    for name, path in (("leaderboard", config.LEADERBOARD_ROOT),
                       ("scenario_runner", config.SCENARIO_RUNNER_ROOT)):
        report(OK if path.is_dir() else FAIL, f"{name}: {path}")

    pkg_root = config.CARLA_ROOT / "CarlaUE4" / "Content" / map_spec.ue_path.split("/")[2]
    umap = pkg_root / "Maps" / map_spec.name / f"{map_spec.name}.umap"
    report(OK if umap.is_file() else FAIL,
           f"map package: {umap}",
           "" if umap.is_file() else "map not installed — run ImportAssets.sh")
    report(OK if Path(map_spec.xodr).is_file() else FAIL,
           f"OpenDRIVE: {map_spec.xodr}")

    # Ambiguity trap: a second map with the same basename makes a bare
    # load_world() non-deterministic (see complete_scene_2_MAP_NOTES.md §5).
    content = config.CARLA_ROOT / "CarlaUE4" / "Content"
    duplicates = [p for p in content.rglob(f"{map_spec.name}.umap")]
    if len(duplicates) > 1:
        report(WARN, f"{len(duplicates)} maps named '{map_spec.name}.umap' installed",
               "TriTrack always loads by full /Game path, so this is handled — "
               "but clean them up when convenient:\n           "
               + "\n           ".join(str(d) for d in duplicates))


#: Third-party modules the leaderboard imports at runtime -> pip name.
RUNTIME_DEPS = {
    "carla": "carla==0.9.15", "py_trees": "py_trees==0.8.3",
    "networkx": "networkx", "shapely": "shapely", "numpy": "numpy",
    "ephem": "ephem", "tabulate": "tabulate", "six": "six",
    "xmlschema": "xmlschema", "matplotlib": "matplotlib (tools only)",
}


def check_python() -> None:
    print("\n--- python environment ---")
    print(f"           interpreter: {sys.executable}")
    import importlib.util

    missing = []
    for module, pip_name in RUNTIME_DEPS.items():
        if importlib.util.find_spec(module) is None:
            missing.append((module, pip_name))
    if missing:
        report(FAIL, f"missing python packages: {', '.join(m for m, _ in missing)}",
               "install them into the interpreter above, e.g.\n           "
               f"{sys.executable} -m pip install "
               + " ".join(p.split()[0].split('==')[0] for _, p in missing))
    else:
        report(OK, "all runtime python packages present")

    try:
        import carla
        report(OK, f"carla module: {carla.__file__}")
    except Exception as exc:  # noqa: BLE001
        report(FAIL, "carla module not importable", str(exc))
        return
    try:
        import leaderboard  # noqa: F401
        import srunner  # noqa: F401
        report(OK, f"leaderboard + srunner importable "
                   f"({Path(leaderboard.__file__).parent})")
    except Exception as exc:  # noqa: BLE001
        report(FAIL, "leaderboard/srunner not importable", str(exc))
    try:
        from agents.navigation.global_route_planner import GlobalRoutePlanner  # noqa: F401
        report(OK, "GlobalRoutePlanner importable (needed for route planning)")
    except Exception as exc:  # noqa: BLE001
        report(FAIL, "agents.navigation not importable", str(exc))


def check_map(map_spec):
    print("\n--- map ---")
    from tritrack import routegen

    cmap = map_spec.offline_map()
    summary = routegen.map_summary(cmap)
    report(OK, f"'{map_spec.name}' parsed from OpenDRIVE",
           f"{len(summary['roads'])} roads, {len(summary['junctions'])} junctions "
           f"{summary['junctions']}, {summary['topology_edges']} topology edges\n"
           f"           extent x{summary['extent_x']} y{summary['extent_y']}, "
           f"mean lane width {summary['lane_width_mean']} m")
    if summary["recommended_spawn_points"] == 0:
        report(OK, "0 recommended spawn points offline (expected)",
               "An offline carla.Map built from .xodr does not generate them; the\n"
               "           live server does (54 on this map). Check with "
               "tools/probe_sim.py.")
    else:
        report(OK, f"{summary['recommended_spawn_points']} recommended spawn points")
    return cmap


def check_scenario_classes():
    print("\n--- scenario classes ---")
    from tritrack import patches

    known = {}
    try:
        import glob, importlib, inspect, os
        for f in glob.glob(f"{config.SCENARIO_RUNNER_ROOT}/srunner/scenarios/*.py"):
            mod_name = os.path.basename(f).split(".")[0]
            sys.path.insert(0, os.path.dirname(f))
            try:
                module = importlib.import_module(mod_name)
            except Exception:  # noqa: BLE001
                continue
            for cls_name, cls in inspect.getmembers(module, inspect.isclass):
                known[cls_name] = "scenario_runner"
        report(OK, f"{len(known)} classes from scenario_runner")
    except Exception as exc:  # noqa: BLE001
        report(FAIL, "could not scan scenario_runner scenarios", str(exc))

    try:
        custom = patches._import_scenario_modules(config.SCENARIOS_DIR)
    except Exception as exc:  # noqa: BLE001
        report(FAIL, f"could not scan {config.SCENARIOS_DIR}", str(exc))
        return known
    for cls_name in custom:
        known[cls_name] = "tritrack"
    if custom:
        report(OK, f"{len(custom)} class(es) from {config.SCENARIOS_DIR}",
               ", ".join(sorted(custom)))
    else:
        report(WARN, f"no scenario classes found in {config.SCENARIOS_DIR}",
               "That is expected until you add them — routes with an empty\n"
               "           <scenarios> block still run as navigation-only routes.")
    return known


def check_routes(cmap, route_files, known_classes) -> None:
    import carla
    from tritrack import routegen

    planner = routegen.get_planner(cmap)

    for path in route_files:
        print(f"\n--- routes: {path} ---")
        try:
            routes = routegen.read_routes_xml(path)
        except Exception as exc:  # noqa: BLE001
            report(FAIL, f"{path} does not parse", str(exc))
            continue
        if not routes:
            report(FAIL, f"{path} contains no <route> elements")
            continue

        for route in routes:
            label = f"route {route.id}"
            if route.town.split("/")[-1] != cmap.name:
                report(FAIL, f"{label}: town='{route.town}' but validating against "
                             f"'{cmap.name}'")
                continue
            if len(route.keypoints) < 2:
                report(FAIL, f"{label}: needs at least 2 waypoints")
                continue

            locs = [carla.Location(x=x, y=y, z=z) for x, y, z in route.keypoints]
            dense, broken = [], None
            for a, b in zip(locs, locs[1:]):
                leg = routegen.plan_route(planner, a, b)
                if not leg:
                    broken = (a, b)
                    break
                dense.extend(leg if not dense else leg[1:])
            if broken:
                report(FAIL, f"{label}: no drivable path between keypoints",
                       f"{broken[0]} -> {broken[1]}")
                continue

            length = routegen.route_length(dense)
            junctions = {w.get_junction().id for w, _ in dense if w.is_junction}
            report(OK, f"{label}: {length:.0f} m, {len(route.keypoints)} keypoints, "
                       f"{len(junctions)} junction(s), "
                       f"{len(route.scenarios)} scenario(s)")

            for spec in route.scenarios:
                if spec.type not in known_classes:
                    report(FAIL, f"{label}: scenario '{spec.name}' has unknown "
                                 f"type '{spec.type}'",
                           f"Add a class named {spec.type} in {config.SCENARIOS_DIR}")
                    continue
                x, y, z, yaw = spec.trigger_point
                trigger = carla.Location(x=x, y=y, z=z)
                best, best_d = None, 1e9
                for w, _ in dense:
                    d = math.hypot(w.transform.location.x - x,
                                   w.transform.location.y - y)
                    if d < best_d:
                        best, best_d = w, d
                dyaw = abs((yaw - best.transform.rotation.yaw + 180) % 360 - 180)
                if best_d >= 2.0 or dyaw >= 10.0:
                    report(FAIL,
                           f"{label}: trigger of '{spec.name}' is off-route "
                           f"({best_d:.2f} m, {dyaw:.1f} deg)",
                           "The leaderboard drops scenarios further than 2 m / 10 deg.\n"
                           f"           Nearest on-route pose: x={best.transform.location.x:.2f} "
                           f"y={best.transform.location.y:.2f} "
                           f"z={best.transform.location.z:.2f} "
                           f"yaw={best.transform.rotation.yaw:.2f}")
                else:
                    report(OK, f"{label}: trigger '{spec.name}' ({spec.type}) on route "
                               f"({best_d:.2f} m, {dyaw:.1f} deg)")

                # On-route is necessary but not sufficient. Scenarios do not use
                # the route's waypoint: they re-derive one with
                # CarlaDataProvider.get_map().get_waypoint(ego_location). This
                # map exports one junction connector per manoeuvre and several
                # overlap the open carriageway, so a trigger can sit dead on a
                # normal lane centre and still project onto a connector -- e.g.
                # (42.84, 4.07) is 0.00 m from road 19 lane -3 but resolves to
                # road 138 inside junction 125. Junction scenarios then bind to
                # the wrong junction and either skip with "Found no traffic
                # lights, use the non signalized version instead" or silently
                # stage themselves where the ego never drives.
                proj = cmap.get_waypoint(trigger, project_to_road=True)
                if proj is not None and proj.is_junction:
                    junction = proj.get_junction()
                    report(FAIL,
                           f"{label}: trigger '{spec.name}' projects into a junction",
                           f"It sits on the route, but get_waypoint() resolves it to "
                           f"road {proj.road_id} lane {proj.lane_id} inside junction "
                           f"{junction.id if junction else '?'} -- which is the junction "
                           f"the scenario will bind to.\n"
                           f"           Move the trigger further from the junction "
                           f"connectors; tools/place_scenarios.py now rejects such sites.")


def check_agent(agent_path: Path) -> None:
    print("\n--- agent ---")
    if not agent_path.is_file():
        report(FAIL, f"agent file not found: {agent_path}")
        return
    source = agent_path.read_text()
    report(OK if "get_entry_point" in source else FAIL,
           f"{agent_path.name} defines get_entry_point()")
    report(OK if "def sensors" in source else WARN,
           f"{agent_path.name} defines sensors()")
    report(OK if "def run_step" in source else WARN,
           f"{agent_path.name} defines run_step()")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--map", default=None)
    p.add_argument("--routes", nargs="*", default=None,
                   help="route XMLs to check (default: everything in routes/)")
    p.add_argument("--agent", default=None)
    args = p.parse_args()

    map_spec = config.get_map(args.map)
    print(f"TriTrack preflight — map '{map_spec.name}'")

    check_install(map_spec)
    check_python()
    cmap = check_map(map_spec)
    known = check_scenario_classes()

    if args.routes:
        route_files = [Path(r) for r in args.routes]
    else:
        route_files = sorted(config.ROUTES_DIR.glob("*.xml"))
    if not route_files:
        report(WARN, f"no route files in {config.ROUTES_DIR}",
               "generate some with tools/make_routes.py")
    else:
        check_routes(cmap, route_files, known)

    if args.agent:
        check_agent(Path(args.agent))

    print(f"\n{'=' * 60}")
    if _state["fail"]:
        print(f"\033[91m{_state['fail']} failure(s)\033[0m, "
              f"{_state['warn']} warning(s) — fix the failures before evaluating.")
        return 1
    print(f"\033[92mall checks passed\033[0m ({_state['warn']} warning(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
