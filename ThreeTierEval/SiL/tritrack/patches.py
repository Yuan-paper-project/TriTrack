"""Runtime patches applied to the vendored Bench2Drive leaderboard.

The upstream leaderboard makes a handful of assumptions that break on a custom
digital-twin map.  Rather than forking Bench2Drive (which would make the thesis
setup hard to re-base onto upstream), TriTrack patches them at import time:

1. ``LeaderboardEvaluator._load_and_wait_for_world`` calls
   ``client.load_world(town)`` with the raw ``town`` attribute of the route XML
   and then asserts ``get_map().name.split('/')[-1] == town``.  A packaged
   custom map has to be loaded by its full ``/Game/...`` path, which then fails
   that equality test.  -> resolve the name, compare basenames.

2. ``RouteScenario.get_all_scenario_classes`` only globs
   ``$SCENARIO_RUNNER_ROOT/srunner/scenarios/*.py``.  -> also import every
   module in ``TriTrack/scenarios/`` so your own scenarios are discoverable by
   the ``type="..."`` attribute in the route XML, without dropping files into
   the vendored scenario_runner tree.

3. ``RouteParser.parse_routes_file`` crashes on a route without a
   ``<scenarios>`` block.  -> treat a missing block as "no scenarios", which is
   exactly what you want for pure navigation routes.

4. ``LeaderboardEvaluator._load_and_run_scenario`` indexes
   ``config.scenario_configs[0]`` outside its try/except, so a route with *no*
   scenarios kills the run.  -> inject a "Navigation" placeholder that is
   dropped again before any scenario is built.

5. The ``CarlaUE4.sh`` command line is built inline with no way to pass renderer
   flags.  -> append ``$TRITRACK_CARLA_ARGS``.  The same hook narrows the
   evaluator's crash cleanup, which ``kill -9``s every process matching
   ``-graphicsadapter=<rank>`` (i.e. a parallel session's server too), to the
   server on this evaluator's own port.

6. ``GlobalRoutePlanner._build_topology`` walks each lane segment in
   ``sampling_resolution`` steps until it comes within one step of the segment's
   end, with no bound on the walk.  On a road shorter than one step the very
   first hop lands *past* the end, every subsequent hop moves further away, and
   the walk never terminates -- it wanders the whole network appending
   waypoints until the process is OOM-killed.  ``complete_scene_3`` has a
   0.53 m road (19) that does exactly this at the leaderboard's 1.0 m
   resolution.  -> stop the walk when it starts diverging from the segment end,
   and keep only the part that was still approaching it.

8. ``BackgroundBehavior`` feeds every junction from sources 40 m upstream, 6
   vehicles each.  That is Town12/Town13 spacing; ``complete_scene_3`` has 6
   junctions a median 26 m apart, so the sources overlap and the NPCs deadlock
   in the junctions the ego then has to cross.  -> density scaling, **on by
   default at the ``low`` preset** (one vehicle in front of the ego instead of
   upstream's two); ``$TRITRACK_TRAFFIC=stock`` restores upstream density.

9. ``complete_scene_3`` exports empty ``<controller>`` elements, so CARLA puts
   all 8 of junction 60's lights in one group and serves its four approaches one
   at a time -- a measured 47-48 s red against the leaderboard's 60 s
   blocked-timer.  -> optional shorter cycle, **off unless
   ``$TRITRACK_LIGHT_CYCLE`` / ``$TRITRACK_LIGHT_*`` asks for it**.

10. CARLA's traffic manager does not negotiate junction 60 -- the map's two-lane
   roundabout -- and its NPCs reach a mutual standoff that only a despawn
   breaks, failing the ego on the 60 s blocked-timer behind them.  -> cap on how
   many background vehicles may be inside a junction at once, **on by default at
   ``60:1``** (junction 60, one NPC at a time); ``$TRITRACK_JUNCTION_GATE=off``
   disables it.

11. ``complete_scene_3``'s ground ends in a void along several road-height
   edges, and an agent that leaves the road there falls out of the world.
   -> spawn a precomputed line of bushes along those edges after every world
   load, **on by default** (``$TRITRACK_EDGE_BARRIERS=off`` disables it).

Patches 1-7 touch no part of the simulated world: no traffic lights, actors or
weather are modified, so a run measures the map as built.  Patches 8, 9 and 10
do change the world -- what is spawned, how long the lights hold, and when an
NPC may enter a junction.  All three print what they applied.

**8 and 10 are on by default** (``TRITRACK_TRAFFIC=low``,
``TRITRACK_JUNCTION_GATE=60:1``): on this map both fix a failure mode of the
*simulator's* background traffic, not of the agent, and leaving them off makes
routes fail on the 60 s blocked timer behind deadlocked NPCs regardless of who
is driving.  Because they do change the world, a run under the defaults is
**not** directly comparable to published Bench2Drive numbers; for that,
``TRITRACK_TRAFFIC=stock TRITRACK_JUNCTION_GATE=off``.  Patch 9 stays off unless
asked for.

Call :func:`apply_all` before importing/instantiating the evaluator.
"""

from __future__ import annotations

import datetime
import glob
import importlib.util
import inspect
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path

from tritrack import config

_APPLIED = False
#: Populated by patch 2 — {class_name: (module_file, class)}
DISCOVERED_SCENARIOS: dict[str, tuple[str, type]] = {}


# --------------------------------------------------------------------------- #
# 1. custom map loading
# --------------------------------------------------------------------------- #

def patch_map_loading() -> None:
    from leaderboard.leaderboard_evaluator import LeaderboardEvaluator
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

    if getattr(LeaderboardEvaluator, "_tritrack_map_patch", False):
        return

    original = LeaderboardEvaluator._load_and_wait_for_world

    def _load_and_wait_for_world(self, args, town):
        resolved = config.resolve_town(town)
        if resolved != town:
            print(f"[tritrack] town '{town}' -> '{resolved}'", flush=True)
        try:
            return original(self, args, resolved)
        except Exception as exc:  # noqa: BLE001 - upstream raises bare Exception
            if "wrong map" not in str(exc):
                raise
            loaded = CarlaDataProvider.get_map().name.split("/")[-1]
            wanted = town.rstrip("/").split("/")[-1]
            if loaded != wanted:
                raise Exception(
                    f"The CARLA server uses the wrong map! Loaded '{loaded}', "
                    f"route requires '{wanted}' (resolved to '{resolved}'). "
                    "Is the map package installed under CarlaUE4/Content?") from exc
            # Same map, upstream only tripped over the /Game/... prefix.
            print(f"[tritrack] map '{loaded}' verified by basename", flush=True)

    LeaderboardEvaluator._load_and_wait_for_world = _load_and_wait_for_world
    LeaderboardEvaluator._tritrack_map_patch = True


# --------------------------------------------------------------------------- #
# 2. scenario discovery
# --------------------------------------------------------------------------- #

def _import_scenario_modules(directory: Path) -> dict[str, type]:
    """Import every ``*.py`` in *directory* and return its BasicScenario subclasses."""
    from srunner.scenarios.basic_scenario import BasicScenario

    found: dict[str, type] = {}
    if not directory.is_dir():
        return found

    for path in sorted(glob.glob(str(directory / "*.py"))):
        name = os.path.basename(path)
        if name.startswith("_"):  # __init__.py, private helpers
            continue
        mod_name = f"tritrack_scenarios_{Path(path).stem}"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = module
            spec.loader.exec_module(module)
        except Exception:  # noqa: BLE001 - never let one bad file kill the run
            print(f"\033[93m[tritrack] failed to import scenario file {path}:\033[0m",
                  flush=True)
            traceback.print_exc()
            continue

        for cls_name, cls in inspect.getmembers(module, inspect.isclass):
            if not issubclass(cls, BasicScenario) or cls is BasicScenario:
                continue
            if cls.__module__ != mod_name:  # imported, not defined here
                continue
            found[cls_name] = cls
            DISCOVERED_SCENARIOS[cls_name] = (path, cls)

    return found


def patch_scenario_discovery(extra_dirs=None) -> None:
    from leaderboard.scenarios.route_scenario import RouteScenario

    if getattr(RouteScenario, "_tritrack_scenario_patch", False):
        return

    dirs = [Path(d) for d in (extra_dirs or [config.SCENARIOS_DIR])]
    original = RouteScenario.get_all_scenario_classes

    def get_all_scenario_classes(self):
        classes = original(self)
        for directory in dirs:
            custom = _import_scenario_modules(directory)
            if custom:
                print(f"[tritrack] {len(custom)} scenario class(es) from "
                      f"{directory}: {', '.join(sorted(custom))}", flush=True)
            classes.update(custom)  # TriTrack wins on name clashes
        return classes

    RouteScenario.get_all_scenario_classes = get_all_scenario_classes
    RouteScenario._tritrack_scenario_patch = True


# --------------------------------------------------------------------------- #
# 3. routes without a <scenarios> block
# --------------------------------------------------------------------------- #

def patch_route_parser() -> None:
    from leaderboard.utils.route_parser import RouteParser
    import xml.etree.ElementTree as ET

    if getattr(RouteParser, "_tritrack_parser_patch", False):
        return

    original = RouteParser.parse_routes_file  # already a plain function

    def parse_routes_file(route_filename, routes_subset=''):
        tree = ET.parse(route_filename)
        patched = False
        for route in tree.iter("route"):
            if route.find("scenarios") is None:
                ET.SubElement(route, "scenarios")
                patched = True
        if patched:
            import tempfile
            with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as fh:
                tree.write(fh.name)
                tmp = fh.name
            try:
                return original(tmp, routes_subset)
            finally:
                os.unlink(tmp)
        return original(route_filename, routes_subset)

    RouteParser.parse_routes_file = staticmethod(parse_routes_file)
    RouteParser._tritrack_parser_patch = True


# --------------------------------------------------------------------------- #
# 5. extra CARLA server arguments
# --------------------------------------------------------------------------- #

def patch_server_args() -> None:
    """Append ``$TRITRACK_CARLA_ARGS`` to the server command line.

    The evaluator builds its ``CarlaUE4.sh`` command inline, with no way to pass
    renderer flags.  This box needs them: the server segfaults mid-route under
    camera load (UE4.26 + RTX 5080 driver — see complete_scene_2_MAP_NOTES.md
    §5), and ``-quality-level=Low -RenderOffScreen`` is the documented
    mitigation.  Popen is wrapped rather than the whole 50-line method so this
    stays a one-line behavioural change.
    """
    import subprocess

    from leaderboard import leaderboard_evaluator

    if getattr(leaderboard_evaluator, "_tritrack_server_args_patch", False):
        return

    extra = os.environ.get("TRITRACK_CARLA_ARGS", "").strip()

    original_popen = leaderboard_evaluator.subprocess.Popen
    own_port = {}

    def popen(cmd, *args, **kwargs):
        if isinstance(cmd, str) and "CarlaUE4.sh" in cmd:
            m = re.search(r"-carla-rpc-port=(\d+)", cmd)
            if m:
                own_port["port"] = m.group(1)
            if extra:
                cmd = f"{cmd} {extra}"
                print(f"[tritrack] carla server args: {extra}", flush=True)
        elif (isinstance(cmd, str) and "kill -9" in cmd and "-graphicsadapter=" in cmd
              and "port" in own_port):
            # After a crash the evaluator kill -9s every process whose command
            # line contains "-graphicsadapter=<gpu_rank>" -- which, with two
            # sessions on the same GPU, is the OTHER session's server too.
            # Narrow it to the server this evaluator started.
            cmd = (f"ps -ef | grep -- '-carla-rpc-port={own_port['port']} ' | grep -v grep"
                   " | awk '{print $2}' | xargs -r kill -9")
            print(f"[tritrack] crash cleanup limited to port {own_port['port']}", flush=True)
        return original_popen(cmd, *args, **kwargs)

    import types

    shim = types.ModuleType("subprocess_with_tritrack_args")
    shim.__dict__.update(subprocess.__dict__)
    shim.Popen = popen
    leaderboard_evaluator.subprocess = shim
    leaderboard_evaluator._tritrack_server_args_patch = True


# --------------------------------------------------------------------------- #
# 4. navigation-only routes
# --------------------------------------------------------------------------- #

#: Sentinel type for the placeholder config injected into scenario-less routes.
NAV_PLACEHOLDER_TYPE = "__tritrack_navigation__"
NAV_PLACEHOLDER_NAME = "Navigation"


def patch_navigation_only_routes() -> None:
    """Let a route run with an empty ``<scenarios>`` block.

    ``LeaderboardEvaluator._load_and_run_scenario`` names every route after
    ``config.scenario_configs[0].name`` *before* its try/except, so a route with
    no scenarios takes the whole run down with an IndexError.  Pure navigation
    routes are exactly what you want for a first pass on a new map, so instead
    of forbidding them we inject a placeholder config (named "Navigation", which
    is what then shows up in results.json) and drop it again inside
    ``RouteScenario._filter_scenarios`` so no scenario is actually built.
    """
    import carla
    from leaderboard.leaderboard_evaluator import LeaderboardEvaluator
    from leaderboard.scenarios.route_scenario import RouteScenario
    from srunner.scenarioconfigs.scenario_configuration import ScenarioConfiguration

    if getattr(LeaderboardEvaluator, "_tritrack_nav_patch", False):
        return

    original_run = LeaderboardEvaluator._load_and_run_scenario

    def _load_and_run_scenario(self, args, config):
        if not config.scenario_configs:
            placeholder = ScenarioConfiguration()
            placeholder.name = NAV_PLACEHOLDER_NAME
            placeholder.type = NAV_PLACEHOLDER_TYPE
            # Far from any route, so nothing can ever trigger it.
            placeholder.trigger_points.append(
                carla.Transform(carla.Location(x=1e6, y=1e6, z=1e6)))
            config.scenario_configs = [placeholder]
        return original_run(self, args, config)

    original_filter = RouteScenario._filter_scenarios

    def _filter_scenarios(self, scenario_configs):
        real = [c for c in scenario_configs if c.type != NAV_PLACEHOLDER_TYPE]
        return original_filter(self, real)

    LeaderboardEvaluator._load_and_run_scenario = _load_and_run_scenario
    RouteScenario._filter_scenarios = _filter_scenarios
    LeaderboardEvaluator._tritrack_nav_patch = True


# --------------------------------------------------------------------------- #
# 6. unbounded topology walk in GlobalRoutePlanner
# --------------------------------------------------------------------------- #

def patch_route_planner() -> None:
    """Bound ``GlobalRoutePlanner._build_topology``'s per-segment walk.

    Upstream walks ``wp.next(resolution)`` until it is within one resolution
    step of the segment's end waypoint.  That assumes each hop gets closer.  It
    does not when a road is shorter than one step: the first hop skips over the
    end entirely and the loop then diverges monotonically, walking the network
    forever.  Left alone this allocates until the kernel kills the process --
    it is not a hang you can wait out.

    The fix keeps upstream's shape and adds a convergence test: remember the
    closest approach, and once the walk is more than *slack* metres worse than
    that, give up and discard everything after the closest point.  *slack* has
    to clear the genuine non-monotonicity of curved segments (the worst on
    ``complete_scene_3`` rises 1.92 m above its running minimum before coming
    back), which ``max(4.0, 4 * resolution)`` does with room to spare, while
    still catching a runaway on its third step.
    """
    from agents.navigation.global_route_planner import GlobalRoutePlanner

    if getattr(GlobalRoutePlanner, "_tritrack_topology_patch", False):
        return

    import numpy as np

    def _build_topology(self):
        resolution = self._sampling_resolution
        slack = max(4.0, 4.0 * resolution)
        hard_cap = 2000                     # backstop; no real segment is this long

        self._topology = []
        for segment in self._wmap.get_topology():
            wp1, wp2 = segment[0], segment[1]
            l1, l2 = wp1.transform.location, wp2.transform.location
            x1, y1, z1, x2, y2, z2 = np.round([l1.x, l1.y, l1.z, l2.x, l2.y, l2.z], 0)
            wp1.transform.location, wp2.transform.location = l1, l2
            seg_dict = dict()
            seg_dict['entry'], seg_dict['exit'] = wp1, wp2
            seg_dict['entryxyz'], seg_dict['exitxyz'] = (x1, y1, z1), (x2, y2, z2)
            seg_dict['path'] = []
            endloc = wp2.transform.location

            if wp1.transform.location.distance(endloc) > resolution:
                next_ws = wp1.next(resolution)
                if len(next_ws) == 0:
                    # Upstream indexes [0] here unguarded.
                    self._topology.append(seg_dict)
                    continue
                w = next_ws[0]
                best = w.transform.location.distance(endloc)
                best_len = 0
                while w.transform.location.distance(endloc) > resolution:
                    seg_dict['path'].append(w)
                    distance = w.transform.location.distance(endloc)
                    if distance <= best:
                        best = distance
                        best_len = len(seg_dict['path'])
                    elif distance > best + slack:
                        del seg_dict['path'][best_len:]
                        break
                    if len(seg_dict['path']) >= hard_cap:
                        del seg_dict['path'][best_len:]
                        break
                    next_ws = w.next(resolution)
                    if len(next_ws) == 0:
                        break
                    w = next_ws[0]
            else:
                next_wps = wp1.next(resolution)
                if len(next_wps) == 0:
                    continue
                seg_dict['path'].append(next_wps[0])

            self._topology.append(seg_dict)

    GlobalRoutePlanner._build_topology = _build_topology
    GlobalRoutePlanner._tritrack_topology_patch = True


# --------------------------------------------------------------------------- #

def patch_parked_vehicles() -> None:
    """Stop ``spawn_parked_vehicles`` issuing an RPC this map can never use.

    ``RouteScenario.spawn_parked_vehicles`` runs on the ``build_scenarios_loop``
    background thread and ends in

        for response in CarlaDataProvider.get_client().apply_batch_sync(new_parked_vehicles):

    which it calls unconditionally -- even when the batch is empty.  On
    ``complete_scene_3`` it is *always* empty: the slot list comes from
    ``getattr(parked_vehicles, map_name, [])`` and
    ``leaderboard/utils/parked_vehicles.py`` only carries data for ``Town12``
    and ``Town13``, so this map gets zero slots.

    That empty batch is not harmless.  It is a synchronous RPC fired from a
    background thread while the main thread is blocked in
    ``world.tick()`` (``scenario_manager.py:168``), and both wedges captured on
    2026-09-02 froze with exactly those two stacks -- server busy-polling for a
    tick in ``FCarlaServer::RunSome``, client main thread waiting on the tick,
    ``build_scenarios_loop`` sitting in ``apply_batch_sync`` at
    ``route_scenario.py:236``.  Skipping the call removes the concurrent RPC.

    Maps that *do* ship parking data are unaffected -- the original runs
    whenever there is anything to spawn.
    """
    from leaderboard.scenarios.route_scenario import RouteScenario

    original = RouteScenario.spawn_parked_vehicles

    def spawn_parked_vehicles(self, ego_vehicle, max_scenario_distance=10):
        if not getattr(self, "available_parking_locations", None):
            return
        return original(self, ego_vehicle, max_scenario_distance)

    RouteScenario.spawn_parked_vehicles = spawn_parked_vehicles


# --------------------------------------------------------------------------- #
# 8. background-traffic density
# --------------------------------------------------------------------------- #

#: Named presets for ``$TRITRACK_TRAFFIC``.  Keys are ``BackgroundBehavior``
#: attribute names without their leading underscore.
TRAFFIC_PRESETS: dict[str, dict[str, float]] = {
    "low": {
        "road_front_vehicles": 1,
        "road_back_vehicles": 1,
        "junction_sources_dist": 20,
        "junction_sources_max_actors": 2,
        "junction_source_perc": 40,
    },
    "medium": {
        "road_front_vehicles": 2,
        "road_back_vehicles": 2,
        "junction_sources_dist": 25,
        "junction_sources_max_actors": 4,
        "junction_source_perc": 60,
    },
}

#: Applied when ``$TRITRACK_TRAFFIC`` is unset.  See the module docstring for
#: why this map defaults to a thinned background instead of upstream density.
DEFAULT_TRAFFIC_PRESET = "low"

#: Values of ``$TRITRACK_TRAFFIC`` that mean "leave upstream density alone".
_TRAFFIC_OFF = ("stock", "default", "off", "none")

#: Every knob this patch will touch, and the upstream default it replaces.
_TRAFFIC_KNOBS = ("road_front_vehicles", "road_back_vehicles", "road_spawn_dist",
                  "junction_sources_dist", "junction_spawn_dist",
                  "junction_sources_max_actors", "junction_source_perc",
                  "opposite_sources_dist", "opposite_spawn_dist")


def patch_traffic_density() -> None:
    """Scale the leaderboard's background traffic to this map's junction spacing.

    On by default at the `DEFAULT_TRAFFIC_PRESET` (``low``), which is where
    ``road_front_vehicles=1`` -- one vehicle spawned in front of the ego rather
    than upstream's two -- comes from.  ``$TRITRACK_TRAFFIC`` names another
    preset in `TRAFFIC_PRESETS`, or one of ``stock``/``default``/``off``/``none``
    to leave upstream density alone (the only setting comparable to published
    Bench2Drive numbers).  ``$TRITRACK_BA_*`` overrides individual knobs and
    wins over the preset either way.

    ``BackgroundBehavior`` places a feed source ``_junction_sources_dist`` = 40 m
    upstream of every junction entry, keeps up to
    ``_junction_sources_max_actors`` = 6 vehicles alive per source and creates
    ``_junction_source_perc`` = 80 % of them.  Those numbers are calibrated for
    Town12/Town13, where junctions stand hundreds of metres apart.
    ``complete_scene_3`` has **6 junctions with a nearest-neighbour spacing of
    20 m (median 26, max 29)**, so a source 40 m upstream of one junction sits
    past its neighbour: the sources overlap and every junction is fed by the
    others'.  Measured on 47 routes of ``cs3_bench100``, 14 of 16
    ``vehicle_blocked`` events happened *inside* a junction and none on open
    road -- the NPCs deadlock negotiating turns and the ego waits behind them.

    Two invariants are copied from upstream's own runtime handler
    (``BackgroundBehavior._change_parameters``): the road radii are derived
    values that must be recomputed via ``_get_road_radius()``, and
    ``_junction_sources_dist`` may not exceed ``_opposite_sources_dist``.
    """
    overrides: dict[str, float] = {}

    # An unset variable takes the default preset; only an explicit off-value
    # turns the patch off.  Empty-but-set ("TRITRACK_TRAFFIC=") is read as unset,
    # which is what a wrapper that exports the key unconditionally produces.
    preset = os.environ.get("TRITRACK_TRAFFIC", "").strip().lower()
    if not preset:
        preset = DEFAULT_TRAFFIC_PRESET
    if preset not in _TRAFFIC_OFF:
        if preset not in TRAFFIC_PRESETS:
            raise SystemExit(
                f"unknown TRITRACK_TRAFFIC={preset!r}; known presets: "
                f"{', '.join(TRAFFIC_PRESETS)} "
                f"(or {'/'.join(_TRAFFIC_OFF)} for upstream density)")
        overrides.update(TRAFFIC_PRESETS[preset])

    for knob in _TRAFFIC_KNOBS:                      # TRITRACK_BA_* wins over the preset
        raw = os.environ.get(f"TRITRACK_BA_{knob.upper()}")
        if raw is not None:
            overrides[knob] = float(raw)

    if not overrides:
        return

    from srunner.scenarios.background_activity import BackgroundBehavior

    if getattr(BackgroundBehavior, "_tritrack_density_patch", False):
        return

    original_init = BackgroundBehavior.__init__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        for knob, value in overrides.items():
            attr = f"_{knob}"
            if not hasattr(self, attr):
                raise AttributeError(
                    f"BackgroundBehavior has no {attr}; upstream renamed a knob")
            setattr(self, attr, type(getattr(self, attr))(value))
        # both mirrored from BackgroundBehavior._change_parameters
        self._get_road_radius()
        if self._junction_sources_dist > self._opposite_sources_dist:
            self._opposite_sources_dist = self._junction_sources_dist

    BackgroundBehavior.__init__ = __init__
    BackgroundBehavior._tritrack_density_patch = True
    summary = " ".join(f"{k}={v:g}" for k, v in sorted(overrides.items()))
    # "custom" whenever the preset contributed nothing -- i.e. density was turned
    # off and only TRITRACK_BA_* knobs remain.  Naming the off-value there would
    # print "(stock)" over a line that is not stock.
    label = preset if preset not in _TRAFFIC_OFF else "custom"
    print(f"[tritrack] traffic density ({label}): {summary}", flush=True)


# --------------------------------------------------------------------------- #
# 9. traffic-light cycle
# --------------------------------------------------------------------------- #

#: Named presets for ``$TRITRACK_LIGHT_CYCLE``: (green, yellow) in seconds.
LIGHT_CYCLE_PRESETS: dict[str, tuple[float, float]] = {
    "fast": (5.0, 2.0),
    "stock": (10.0, 3.0),
}


def patch_traffic_light_cycle() -> None:
    """Shorten junction 60's light cycle so a red does not outlast the ego.

    Off unless ``$TRITRACK_LIGHT_CYCLE`` names a preset or
    ``$TRITRACK_LIGHT_GREEN`` / ``_YELLOW`` / ``_RED`` are set.

    ``complete_scene_3`` exports **four empty ``<controller>`` elements** -- no
    ``<control>`` members at all, in the Aug-25 export, in ``complete_scene_4``
    and in the cooked package alike.  A controller is what tells CARLA which
    lights share a phase, so with none, all 8 lights of junction 60 land in one
    group and it serves its four approaches strictly one at a time instead of
    pairing opposing ones.

    Measured on the installed map (8 lights, 150 s at 1 Hz): every approach sits
    on a **47-48 s red** and gets 10 s of green per ~57 s cycle.  The leaderboard
    fails the ego after 60 s under 0.1 m/s
    (``route_scenario.py:432``, ``ActorBlockedTest(min_speed=0.1, max_time=60)``),
    so one red is survivable but a queue that needs a second cycle -- 47 + 10 +
    47 = 104 s stationary -- is a guaranteed "Agent got blocked".  That is the
    shape of the autopilot baseline: 30/100 routes blocked, 14 of 16 blocked
    events inside a junction, yet only 10 red-light infractions.

    ``fast`` (5 s green, 2 s yellow) takes the worst case from ~47 s to ~21 s and
    the two-cycle case from ~104 s to ~47 s, both inside the blocked timer.

    This changes the simulated world, so it is opt-in and prints what it did.
    The faithful fix is real 2-phase controllers in the OpenDRIVE, which would
    need no re-cook either -- lights respawn from the .xodr on every world load.
    """
    green = yellow = red = None

    preset = os.environ.get("TRITRACK_LIGHT_CYCLE", "").strip().lower()
    if preset:
        if preset not in LIGHT_CYCLE_PRESETS:
            raise SystemExit(
                f"unknown TRITRACK_LIGHT_CYCLE={preset!r}; "
                f"known presets: {', '.join(LIGHT_CYCLE_PRESETS)}")
        green, yellow = LIGHT_CYCLE_PRESETS[preset]

    for name, value in (("GREEN", green), ("YELLOW", yellow), ("RED", red)):
        raw = os.environ.get(f"TRITRACK_LIGHT_{name}")
        if raw is not None:
            value = float(raw)
        if name == "GREEN":
            green = value
        elif name == "YELLOW":
            yellow = value
        else:
            red = value

    if green is None and yellow is None and red is None:
        return

    from leaderboard.leaderboard_evaluator import LeaderboardEvaluator

    if getattr(LeaderboardEvaluator, "_tritrack_light_cycle_patch", False):
        return

    # wraps whatever _load_and_wait_for_world is by now (patch 1 replaced it),
    # so the timings are re-applied to the freshly spawned lights of every route
    original = LeaderboardEvaluator._load_and_wait_for_world

    def _load_and_wait_for_world(self, args, town):
        result = original(self, args, town)
        try:
            from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
            world = CarlaDataProvider.get_world()
            lights = list(world.get_actors().filter("traffic.traffic_light"))
            for light in lights:
                if green is not None:
                    light.set_green_time(green)
                if yellow is not None:
                    light.set_yellow_time(yellow)
                if red is not None:
                    light.set_red_time(red)
            if lights:
                print("[tritrack] traffic lights (%d): green=%s yellow=%s red=%s"
                      % (len(lights),
                         "%.1fs" % green if green is not None else "-",
                         "%.1fs" % yellow if yellow is not None else "-",
                         "%.1fs" % red if red is not None else "-"), flush=True)
        except Exception as exc:  # noqa: BLE001 - never fail a route over this
            print(f"[tritrack] could not set light timings: {exc}", flush=True)
        return result

    LeaderboardEvaluator._load_and_wait_for_world = _load_and_wait_for_world
    LeaderboardEvaluator._tritrack_light_cycle_patch = True


def patch_edge_barriers() -> None:
    """Line the map's open edges with bushes so an agent cannot drive into the void.

    ``complete_scene_3``'s ground stops short along several road-height edges
    (east edge x~97, north edge of the eastern block, the northern arm at
    x~23), and an agent that leaves the road there falls out of the world --
    MindDrive and ORION both did, logging route_dev at z of -3000 m and below --
    instead of hitting anything. The set of props is precomputed by
    ``tools/place_edge_barriers.py`` (downward ray casts; only edges at road
    height) and stored in ``maps/<map>.edge_barriers.<tag>.json``; this spawns
    it after every world load, since each route reloads the world.

    **On by default** with the ``bushes`` set (dense line of SM_Bush_M_* meshes,
    each verified to stop a car). ``$TRITRACK_EDGE_BARRIERS=off`` disables it;
    any other value names the tag (``bushes``, ``corn``, ...) or a JSON path.

    This changes the simulated world: a car that leaves the road at an open
    edge now gets a layout collision instead of a route deviation after
    falling. Runs before 2026-09-23 18:30 (all of ORION, SimLingo and the first
    MindDrive routes) were taken without it and are not directly comparable.
    """
    choice = os.environ.get("TRITRACK_EDGE_BARRIERS", "bushes").strip()
    if choice.lower() in ("", "0", "off", "none", "false"):
        print("[tritrack] edge barriers: off", flush=True)
        return

    from leaderboard.leaderboard_evaluator import LeaderboardEvaluator

    if getattr(LeaderboardEvaluator, "_tritrack_edge_barriers_patch", False):
        return

    maps_dir = config.TRITRACK_ROOT / "maps"

    def _spec_for(town: str):
        name = town.rstrip("/").split("/")[-1]
        path = Path(choice) if choice.endswith(".json") else \
            maps_dir / f"{name}.edge_barriers.{choice}.json"
        if not path.is_file():
            return None, path
        return json.loads(path.read_text()), path

    # wraps whatever _load_and_wait_for_world is by now (patches 1 and 9), so
    # the props are respawned into the fresh world of every route
    original = LeaderboardEvaluator._load_and_wait_for_world

    def _load_and_wait_for_world(self, args, town):
        result = original(self, args, town)
        try:
            spec, path = _spec_for(town)
            if spec is None:
                print(f"[tritrack] edge barriers: no set for {town} ({path.name}); "
                      "none spawned", flush=True)
                return result
            import carla
            from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
            world = CarlaDataProvider.get_world()
            client = CarlaDataProvider.get_client()
            lib = world.get_blueprint_library()
            cmds = []
            for q in spec["barriers"]:
                if "mesh" in q:
                    bp = lib.find("static.prop.mesh")
                    bp.set_attribute("mesh_path", q["mesh"])
                    bp.set_attribute("role_name", "tritrack_edge")
                else:
                    bp = lib.find(spec.get("blueprint", "static.prop.streetbarrier"))
                cmds.append(carla.command.SpawnActor(bp, carla.Transform(
                    carla.Location(q["x"], q["y"], q["z"] + 0.05),
                    carla.Rotation(yaw=q["yaw"]))))
            res = client.apply_batch_sync(cmds, False)
            ok = sum(1 for r in res if not r.error)
            if world.get_settings().synchronous_mode:
                world.tick()
            print(f"[tritrack] edge barriers: spawned {ok}/{len(cmds)} from {path.name}",
                  flush=True)
        except Exception as exc:  # noqa: BLE001 - never fail a route over this
            print(f"[tritrack] could not spawn edge barriers: {exc}", flush=True)
        return result

    LeaderboardEvaluator._load_and_wait_for_world = _load_and_wait_for_world
    LeaderboardEvaluator._tritrack_edge_barriers_patch = True


def patch_route_wallclock_budget() -> None:
    """Abandon a route that outruns a wall-clock budget, and note it for review.

    Off unless ``$TRITRACK_ROUTE_BUDGET`` gives a budget in seconds.

    The leaderboard already has two timeouts, and neither covers this case:
    ``Watchdog(self._timeout)`` fires only when the *simulator* stops answering,
    and the ``Timeout`` criterion is denominated in **game** time, which a slow
    agent never reaches -- SimLingo runs at ~0.05x realtime, so a route whose
    game-time budget is 200 s can hold the GPU for over an hour of wall clock.
    A deadlock costs the rest of the run rather than one route: on
    ``cs3_bench100`` route 0 the NPC ahead of the ego sat at a red for the whole
    route, and nothing in the stack would ever have ended it.

    ``ScenarioManager.run_scenario`` loops on ``self._running``, and clearing it
    is exactly what a normal finish does -- so the route still runs
    ``cleanup()`` and is scored and registered like any other, just incomplete.
    Nothing is killed and the run continues to the next route.

    Abandoned routes are appended to ``$TRITRACK_SKIPPED_LOG`` (default
    ``<results>/skipped_routes.jsonl``), one JSON object per line, with where
    the ego stopped and how far it got -- the list to eyeball afterwards.
    """
    raw = os.environ.get("TRITRACK_ROUTE_BUDGET", "").strip()
    if not raw:
        return
    try:
        budget = float(raw)
    except ValueError:
        raise SystemExit(f"TRITRACK_ROUTE_BUDGET must be seconds, got {raw!r}")
    if budget <= 0:
        raise SystemExit(f"TRITRACK_ROUTE_BUDGET must be > 0, got {budget}")

    # The leaderboard ships its OWN ScenarioManager and that is the one the
    # evaluator instantiates (leaderboard_evaluator.py:30). srunner's
    # same-named class is never used for a route -- patching it applies
    # cleanly, prints, and then does nothing.
    from leaderboard.scenarios.scenario_manager import ScenarioManager

    if getattr(ScenarioManager, "_tritrack_route_budget_patch", False):
        return

    log_path = Path(os.environ.get(
        "TRITRACK_SKIPPED_LOG", config.RESULTS_DIR / "skipped_routes.jsonl"))

    original_tick = ScenarioManager._tick_scenario

    # NB: the leaderboard's _tick_scenario takes no timestamp argument
    # (srunner's does) -- it reads the snapshot itself.
    def _tick_scenario(self):
        start = getattr(self, "start_system_time", None)
        if start and self._running:
            elapsed = time.time() - start
            if elapsed > budget:
                _note_abandoned_route(self, elapsed, log_path)
                # Same flag a normal finish sets: run_scenario falls out of its
                # loop, cleanup() runs, the route is scored and registered.
                self._running = False
                return
        return original_tick(self)

    ScenarioManager._tick_scenario = _tick_scenario
    ScenarioManager._tritrack_route_budget_patch = True
    print(f"[tritrack] route wall-clock budget: {budget:.0f}s "
          f"(abandoned routes -> {log_path})", flush=True)


def _note_abandoned_route(manager, elapsed: float, log_path: Path) -> None:
    """Append one JSONL record describing an abandoned route. Never raises."""
    record = {"elapsed_wallclock_s": round(elapsed, 1)}
    try:
        from srunner.scenariomanager.timer import GameTime
        record["game_time_s"] = round(GameTime.get_time(), 1)
    except Exception:  # noqa: BLE001
        pass
    try:
        record["route"] = manager.scenario_tree.name
    except Exception:  # noqa: BLE001
        pass
    try:
        ego = manager.ego_vehicles[0]
        loc = ego.get_transform().location
        vel = ego.get_velocity()
        record["ego_location"] = [round(loc.x, 2), round(loc.y, 2)]
        record["ego_speed_mps"] = round(
            math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2), 2)
        ctl = ego.get_control()
        record["ego_control"] = {"throttle": round(ctl.throttle, 2),
                                 "brake": round(ctl.brake, 2),
                                 "steer": round(ctl.steer, 2)}
    except Exception:  # noqa: BLE001
        pass
    try:
        for crit in manager.scenario.get_criteria():
            if crit.name == "RouteCompletionTest":
                record["route_completion_pct"] = getattr(
                    crit, "actual_value", None)
                break
    except Exception:  # noqa: BLE001
        pass
    record["abandoned_at"] = datetime.datetime.now().isoformat(timespec="seconds")

    print("[tritrack] route budget exceeded after %.0fs -- abandoning %s "
          "(ego at %s, %.2f m/s); noted in %s"
          % (elapsed, record.get("route", "?"),
             record.get("ego_location", "?"),
             record.get("ego_speed_mps", float("nan")), log_path), flush=True)
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except Exception as exc:  # noqa: BLE001 - never fail a run over the note
        print(f"[tritrack] could not write {log_path}: {exc}", flush=True)
# --------------------------------------------------------------------------- #
# 10. junction occupancy gate
# --------------------------------------------------------------------------- #

#: Applied when ``$TRITRACK_JUNCTION_GATE`` is unset: junction 60 (the two-lane
#: roundabout), one background vehicle inside at a time.
DEFAULT_JUNCTION_GATE = "60:1"

#: Values of ``$TRITRACK_JUNCTION_GATE`` that mean "gate nothing".
_GATE_OFF = ("off", "none", "stock", "default")


def _parse_junction_gates() -> dict[int, int]:
    """Parse ``$TRITRACK_JUNCTION_GATE`` -- ``"60:1"``, or ``"60:1,30:2"``.

    Unset takes `DEFAULT_JUNCTION_GATE`; one of `_GATE_OFF` gates nothing.
    """
    raw = os.environ.get("TRITRACK_JUNCTION_GATE", "").strip()
    if not raw:
        raw = DEFAULT_JUNCTION_GATE
    if raw.lower() in _GATE_OFF:
        return {}
    gates: dict[int, int] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise SystemExit(
                f"bad TRITRACK_JUNCTION_GATE entry {item!r}; want <junction_id>:<max_actors>")
        jid, cap = item.split(":", 1)
        try:
            gates[int(jid)] = int(cap)
        except ValueError:
            raise SystemExit(
                f"bad TRITRACK_JUNCTION_GATE entry {item!r}; both parts must be integers")
    for jid, cap in gates.items():
        if cap < 1:
            raise SystemExit(
                f"TRITRACK_JUNCTION_GATE junction {jid} cap {cap} < 1: a cap of 0 would "
                "hold every NPC at the entries forever and queue the ego behind them. "
                "Use 1 to serve the junction one vehicle at a time.")
    return gates


def patch_junction_occupancy() -> None:
    """Let at most N background vehicles occupy a junction at once.

    On by default at `DEFAULT_JUNCTION_GATE` (``"60:1"`` = junction 60, one NPC
    at a time).  ``$TRITRACK_JUNCTION_GATE`` names other junctions
    (``"60:1,30:2"``), or ``off`` to gate nothing.

    Junction 60 is the map's two-lane roundabout -- 4 approaches, 12 connecting
    roads.  ``BackgroundBehavior`` hands its NPCs paths straight through it and
    CARLA's traffic manager does not negotiate a multi-lane roundabout well:
    three vehicles reach a mutual standoff and **none moves until the background
    manager despawns one** (``background_activity.py:1083``).  The ego queues
    behind them and fails on ``ActorBlockedTest(min_speed=0.1, max_time=60)``.
    That is what makes ``cs3_bench100`` route 0 unusable, and it is not a density
    problem: it still happens with ``TRITRACK_TRAFFIC`` off (see RUNNING_EVALS.md
    "Known bad routes").

    A deadlock needs at least two vehicles negotiating at once, so serving the
    junction one at a time removes the failure mode by construction rather than
    by thinning traffic and hoping.

    **How.**  ``BackgroundBehavior`` already tracks, per junction, which actors
    are inside (``actor_dict[actor]['state'] == 'middle'``) and which are waiting
    at an entry (``'entry'``), and it already uses ``_actors_speed_perc[actor]
    = 0`` to hold an actor still -- that is exactly what upstream's own
    ``stop_non_route_entries`` does.  This patch reuses both: on every tick, for
    a gated junction that is at capacity, the entry actors get a speed of 0.

    It wraps ``_set_actors_speed``, the **last** thing the behaviour's tick does,
    so the gate overrides any speed set earlier in the same tick.  Nothing is
    restored explicitly: the hold is re-applied per tick only while the junction
    is full, so as soon as it drains, upstream's own value takes effect again.

    **The trade-off, stated plainly.**  Held NPCs sit at the junction entries,
    and the ego can end up queued behind one on its own approach.  That is a
    real risk of trading one blocked-timer failure for another.  It is bounded
    where a deadlock is not: with a cap of 1 the vehicle inside has nobody to
    deadlock *with*, so it leaves and the queue moves.  The ego itself is never
    gated -- it is driven by the agent and is not in ``_actors_speed_perc``.
    """
    gates = _parse_junction_gates()
    if not gates:
        return

    from srunner.scenarios.background_activity import (
        BackgroundBehavior, JUNCTION_ENTRY, JUNCTION_MIDDLE)

    if getattr(BackgroundBehavior, "_tritrack_junction_gate", False):
        return

    original_set_actors_speed = BackgroundBehavior._set_actors_speed

    def _set_actors_speed(self):
        for junction in getattr(self, "_active_junctions", []) or []:
            # `junction.id` is NOT the map's junction id. Upstream sets it from
            # `junction_num`, a 0-based counter over the junctions this route
            # passes through (`_get_junctions_data`), so on this 6-junction map
            # it only ever takes the values 0..5 -- a gate keyed by the
            # OpenDRIVE id (60) would match nothing and silently never fire.
            # The real ids are on the carla.Junction objects in
            # `junction.junctions`; plural because `_join_complex_junctions`
            # merges junctions closer than 2 m into one. Take the strictest cap
            # when a merged junction covers more than one gated id.
            gated = [j.id for j in getattr(junction, "junctions", []) or []
                     if getattr(j, "id", None) in gates]
            if not gated:
                continue
            cap = min(gates[jid] for jid in gated)
            actor_dict = getattr(junction, "actor_dict", None) or {}
            inside = sum(1 for state in actor_dict.values()
                         if state.get("state") == JUNCTION_MIDDLE)
            if inside < cap:
                continue
            held = 0
            for actor, state in actor_dict.items():
                if state.get("state") == JUNCTION_ENTRY:
                    self._actors_speed_perc[actor] = 0
                    held += 1
            # One line the first time the gate actually bites. Installing the
            # patch already prints, but that only proves it was wired up --
            # which is exactly how the id mismatch above stayed invisible.
            if held and not getattr(self, "_tritrack_gate_fired", False):
                self._tritrack_gate_fired = True
                print("[tritrack] junction occupancy gate engaged: junction %s "
                      "full (%d inside, cap %d), holding %d at the entries"
                      % ("/".join(str(j) for j in gated), inside, cap, held),
                      flush=True)
        original_set_actors_speed(self)

    BackgroundBehavior._set_actors_speed = _set_actors_speed
    BackgroundBehavior._tritrack_junction_gate = True
    summary = " ".join(f"junction {j}: max {c}" for j, c in sorted(gates.items()))
    print(f"[tritrack] junction occupancy gate ({summary})", flush=True)


# --------------------------------------------------------------------------- #
# 13. YieldToEmergencyVehicle: scale the emergency vehicle's speed to the map
# --------------------------------------------------------------------------- #

#: Metres per second the emergency vehicle drives faster than the ego.  Upstream
#: hardcodes 25 (= +90 km/h), a Town12 highway value.
DEFAULT_EV_SPEED_INCREMENT = 3.0


def patch_emergency_vehicle_speed() -> None:
    """Make the emergency vehicle drivable on a 30 km/h map with 20-30 m straights.

    ``YieldToEmergencyVehicle`` sets ``self._speed_increment = 25`` in its
    constructor (no route-XML parameter exists), and
    ``AdaptiveConstantVelocityAgentBehavior`` turns that into a target of
    ``ego speed + 90 km/h`` driven with ``set_target_velocity`` -- a highway
    number.  On ``complete_scene_3`` the longest straight is 28 m, so the EV
    hits the first bend at ~120 km/h, cannot steer it and parks in the edge
    bushes (probed 2026-09-23 on ``cs3_bench100`` route 17: ambulance spawned
    at (75, 35), stuck at (90, 35) 8 s later, never near the ego).

    On by default at `DEFAULT_EV_SPEED_INCREMENT` (3 m/s, i.e. ego + ~11 km/h,
    which is what an emergency vehicle can do in a 30 km/h town without leaving
    the road).  ``$TRITRACK_EV_SPEED_INCREMENT`` gives another value in m/s, or
    ``stock`` to leave upstream's 25.  Like the traffic density and junction
    gate defaults, this changes the scenario, so it prints what it applied.
    """
    raw = os.environ.get("TRITRACK_EV_SPEED_INCREMENT", "").strip().lower()
    if raw in ("stock", "default", "off", "none"):
        return
    try:
        increment = float(raw) if raw else DEFAULT_EV_SPEED_INCREMENT
    except ValueError:
        raise SystemExit(f"TRITRACK_EV_SPEED_INCREMENT must be m/s or 'stock', got {raw!r}")
    if increment <= 0:
        raise SystemExit(f"TRITRACK_EV_SPEED_INCREMENT must be > 0, got {increment}")

    from srunner.scenarios import yield_to_emergency_vehicle as module

    cls = module.YieldToEmergencyVehicle
    if getattr(cls, "_tritrack_ev_speed", None) == increment:
        return
    original_init = cls.__init__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._speed_increment = increment

    cls.__init__ = __init__
    cls._tritrack_ev_speed = increment
    print(f"[tritrack] emergency vehicle speed increment: {increment:g} m/s "
          f"(ego + {increment * 3.6:.0f} km/h; upstream 25 m/s)", flush=True)


# --------------------------------------------------------------------------- #
# 14. PedestrianCrossing: let the walkers step off earlier
# --------------------------------------------------------------------------- #

#: Seconds of time-to-arrival at which the walkers start crossing. Upstream
#: hardcodes 3.5 s (or 12 m), which puts them mid-crossing under the ego's
#: bumper; at this map's 30 km/h that is 28 m out.
DEFAULT_PED_REACTION_TIME = 7.0


def patch_pedestrian_reaction_time() -> None:
    """Start the ``PedestrianCrossing`` walkers when the ego is ~7 s away.

    The class has no route-XML parameter for it: ``_reaction_time = 3.5`` is set
    in the constructor and fed to ``InTimeToArrivalToLocation``.  7 s at 30 km/h
    is ~58 m, so the group is seen crossing at the crosswalk ahead rather than
    stepping out in front of the bumper (route 31 review, 2026-09-24; raised
    from 6 s to 7 s on the reviewer's request the same day).  The 12 m
    distance trigger stays as upstream's floor.

    On by default at `DEFAULT_PED_REACTION_TIME`; ``$TRITRACK_PED_REACTION_TIME``
    gives another value in seconds, or ``stock`` for upstream's 3.5.  Prints
    what it applied, like the other world-changing defaults.
    """
    raw = os.environ.get("TRITRACK_PED_REACTION_TIME", "").strip().lower()
    if raw in ("stock", "default", "off", "none"):
        return
    try:
        seconds = float(raw) if raw else DEFAULT_PED_REACTION_TIME
    except ValueError:
        raise SystemExit(f"TRITRACK_PED_REACTION_TIME must be seconds or 'stock', got {raw!r}")
    if seconds <= 0:
        raise SystemExit(f"TRITRACK_PED_REACTION_TIME must be > 0, got {seconds}")

    from srunner.scenarios import pedestrian_crossing as module

    cls = module.PedestrianCrossing
    if getattr(cls, "_tritrack_reaction_time", None) == seconds:
        return
    original_init = cls.__init__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._reaction_time = seconds

    cls.__init__ = __init__
    cls._tritrack_reaction_time = seconds
    print(f"[tritrack] pedestrian crossing reaction time: {seconds:g} s (upstream 3.5 s)", flush=True)


def apply_all(extra_scenario_dirs=None) -> None:
    global _APPLIED
    if _APPLIED:
        return
    config.ensure_sys_path()
    patch_map_loading()
    patch_scenario_discovery(extra_scenario_dirs)
    patch_route_parser()
    patch_navigation_only_routes()
    patch_server_args()
    patch_route_planner()
    patch_parked_vehicles()
    patch_traffic_density()
    patch_traffic_light_cycle()
    patch_edge_barriers()
    patch_route_wallclock_budget()
    patch_junction_occupancy()
    patch_emergency_vehicle_speed()
    patch_pedestrian_reaction_time()
    _APPLIED = True
    print("[tritrack] patches applied "
          f"(scenarios dir: {config.SCENARIOS_DIR})", flush=True)
