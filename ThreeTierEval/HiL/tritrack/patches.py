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

11. ``ROSBaseAgent.__init__`` launches the agent's own ROS stack locally, and
   ``ROS2Agent`` points that launch at ``rosbridge_server`` -- a websocket
   gateway for a client that cannot join the DDS graph.  When the model runs on
   another machine and joins the graph natively (``rmw_cyclonedds_cpp`` over
   ZeroTier), that gateway is dead weight and advertises a transport nothing
   uses.  -> skip the agent-side launch, **only when ``$TRITRACK_ROS_NATIVE``
   is set**; the ``carla_ros_bridge`` launch is untouched.

12. The leaderboard runs CARLA **synchronously**: the server advances one frame
   per agent step.  With the model on another machine that puts the network
   round trip inside the tick loop -- measured 0.068x real time, i.e. a day and
   a half for 100 routes.  -> run the server asynchronously, **only when
   ``$TRITRACK_ASYNC`` is set**; this changes what the scores mean (see the
   function) and is not comparable with synchronous runs.

16. ``complete_scene_3``'s ground ends in a void along several road-height
   edges, and an agent that leaves the road there falls out of the world.
   -> spawn a precomputed line of bushes along those edges after every world
   load, **on by default** (``$TRITRACK_EDGE_BARRIERS=off`` disables it).

17. ``$TRITRACK_ROUTE_BUDGET`` abandons a route after that many wall-clock
   seconds and logs it; off unless set.

18. ``YieldToEmergencyVehicle`` drives its ambulance at ego + 90 km/h, a
   highway value that parks it in the first bend here.  -> ego + 3 m/s, **on
   by default** (``$TRITRACK_EV_SPEED_INCREMENT=stock`` restores 25 m/s).

19. ``PedestrianCrossing`` walkers step off 3.5 s before the ego arrives,
   under its bumper.  -> 7 s, **on by default**
   (``$TRITRACK_PED_REACTION_TIME=stock`` restores 3.5 s).

21. Bench2Drive's ``ScenarioManager`` abandons a route as ``TickRuntime`` after
   a hard-coded 4000 ticks.  -> 8000, **on by default** (since 2026-10-08;
   ``$TRITRACK_TICK_LIMIT`` sets another count, ``stock`` restores 4000).
   Runs before that date used 4000 and are not comparable on this point.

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
    camera load (UE4.26 + RTX 5080 driver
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
    problem: it still happens with ``TRITRACK_TRAFFIC`` off (see the SiL notes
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
# 11. remote ROS 2 stack -- do not launch a local agent stack
# --------------------------------------------------------------------------- #

_ROS_NATIVE_OFF = ("", "0", "off", "no", "none", "stock", "default")


def patch_ros_remote_stack() -> None:
    """Skip the local agent-side ROS launch when the model runs on another machine.

    ``ROSBaseAgent.__init__`` starts two processes: ``carla_ros_bridge``, which
    publishes the sensor topics and must run here next to the simulator, and a
    second "agent" launch taken from the agent's ``get_ros_entrypoint()``.
    Upstream assumes the agent's own ROS stack runs on this same machine, so
    ``ROS2Agent`` points that second launch at ``rosbridge_server`` -- a
    websocket gateway for a client that cannot join the DDS graph.

    When the model runs on the Orin and joins the graph natively over ZeroTier
    (``rmw_cyclonedds_cpp`` + ``$CYCLONEDDS_URI``), that gateway is dead weight:
    ``carla_ros_bridge`` already publishes every topic on DDS and the remote
    node subscribes to them directly, so nothing ever connects to the websocket.
    It also actively misleads, advertising a ``ws://`` endpoint that is not the
    transport in use.  -> make the *agent* launcher a no-op.

    The leaderboard asserts on that launcher, so the no-op has to keep its
    contract: ``is_alive()`` is asserted **true** on every tick
    (``ros_base_agent.py:221``) and asserted **false** after ``terminate()``
    (:236).  A skipped launch owns no process and never started its log thread,
    so both answers come from a flag rather than from ``pexpect`` -- calling the
    original would raise on ``self._process is None`` and on joining a thread
    that was never started.

    Off unless ``$TRITRACK_ROS_NATIVE`` is set;
    ``baselines/run_simlingo_ros.sh`` sets it.
    """
    if os.environ.get("TRITRACK_ROS_NATIVE", "").strip().lower() in _ROS_NATIVE_OFF:
        return

    from leaderboard.autoagents.ros_base_agent import ROSLauncher

    original_run = ROSLauncher.run
    original_is_alive = ROSLauncher.is_alive
    original_terminate = ROSLauncher.terminate

    def run(self, package, launch_file, parameters={}, wait=False):
        # Only the agent stack is remote.  The bridge has to run here.
        if self.app_name != "agent":
            return original_run(self, package, launch_file, parameters, wait)
        self._tritrack_skipped = True
        print(f"[tritrack] ROS agent stack is remote -- not launching "
              f"{package}/{launch_file} locally", flush=True)

    def is_alive(self):
        if getattr(self, "_tritrack_skipped", False):
            return not getattr(self, "_tritrack_terminated", False)
        return original_is_alive(self)

    def terminate(self):
        if getattr(self, "_tritrack_skipped", False):
            self._tritrack_terminated = True
            # The logger is built in __init__ regardless of whether run() ever
            # spawned anything, so it still has a handler to release.
            if self.debug and getattr(self, "_logger", None) is not None:
                self._logger.destroy()
            return
        return original_terminate(self)

    ROSLauncher.run = run
    ROSLauncher.is_alive = is_alive
    ROSLauncher.terminate = terminate
    print("[tritrack] ROS: local agent stack disabled "
          "(model joins the DDS graph natively)", flush=True)


# ---------------------------------------------------------------------------
# 12. asynchronous CARLA -- the server does not wait for the agent
# ---------------------------------------------------------------------------
_ASYNC_OFF = ("", "0", "off", "no", "none", "sync", "synchronous")

# Reported to callers that divide by fixed_delta_seconds while the real step is
# variable.  20 Hz, matching the frame rate the leaderboard nominally runs at.
_NOMINAL_DELTA = 0.05


def patch_async_mode() -> None:
    """Run the simulator asynchronously, for a model that is not on this machine.

    The leaderboard runs CARLA synchronously: ``ScenarioManager._tick_scenario``
    calls ``world.tick()`` and the server advances exactly one frame per agent
    step (``leaderboard_evaluator.py:221``).  With the model on the Orin that
    puts the whole network round trip -- publish sensors, infer, publish control
    -- inside the tick loop, so simulated time advances only as fast as
    inference.  Measured on 2026-09-11: ratio 0.068x, i.e. a 60 s route taking
    15 minutes of wall clock, and 100 routes becoming a day and a half.

    Asynchronously the server free-runs and the agent consumes whatever frame is
    current.  That is also the honest question for a deployed VLA -- can it keep
    up with a car in real time -- rather than "could it drive if the world
    politely waited for it".

    **This changes what the scores mean.**  The leaderboard's criteria, the
    blocked timer and collision detection are all evaluated per tick, and the
    agent now sees whatever frame arrived rather than the frame after its last
    control.  Runs stop being deterministic and are no longer directly
    comparable with synchronous Bench2Drive numbers -- compare async with async.

    ``fixed_delta_seconds`` is deliberately left alone.  Async with a fixed time
    step keeps the physics step constant (unstable otherwise); it only stops the
    server waiting for a client.

    Four things have to agree, and all four are here because changing one and
    missing another is the failure that looks like a hung run:

      * ``World.apply_settings`` -- force ``synchronous_mode = False``;
      * ``World.tick`` -- becomes ``wait_for_tick``.  ``tick()`` is meaningful
        only in synchronous mode, and this covers every call site at once
        (scenario_manager, agent_wrapper's sensor warm-up, route_scenario, the
        evaluator's own cleanup) rather than four separate rebinds;
      * ``TrafficManager.set_synchronous_mode`` -- forced False.  A traffic
        manager still in synchronous mode on an async server waits for ticks
        that never come, and every background vehicle stops dead;
      * ``carla_ros_bridge`` -- launched with ``synchronous_mode: True,
        passive: True`` (``ros_base_agent.py:148``).  Passive means the bridge
        does not drive the clock, but in synchronous mode it still waits on it,
        and no sensor topic is ever published.

    Off unless ``$TRITRACK_ASYNC`` is set; ``baselines/run_simlingo_ros.sh``
    sets it, and a plain ``run_eval.sh`` stays synchronous.
    """
    if os.environ.get("TRITRACK_ASYNC", "").strip().lower() in _ASYNC_OFF:
        return

    import carla

    original_apply = carla.World.apply_settings
    original_get_settings = carla.World.get_settings
    original_tick = carla.World.tick
    original_tm_sync = carla.TrafficManager.set_synchronous_mode

    def apply_settings(self, settings, *args, **kwargs):
        if getattr(settings, "synchronous_mode", False):
            settings.synchronous_mode = False
        # Variable time step: each frame advances the simulation by however long
        # it actually took to render, so simulated time *is* wall-clock time and
        # the ratio is 1.0 by construction rather than by luck.
        #
        # With a fixed 0.05 s step and nobody waiting, the server free-runs and
        # sim time advances 0.05 s per rendered frame -- 3.6-4.1x real time on
        # this GPU (measured 2026-09-11).  There is no server-side setting that
        # paces a fixed step to the wall clock: `-benchmark -fps=N` sets the step
        # itself, which is the thing we already have.  Variable step is CARLA's
        # own answer for "most similar to real world conditions".
        settings.fixed_delta_seconds = None
        return original_apply(self, settings, *args, **kwargs)

    # The one place that divides by it.  `agent_wrapper.py:161` computes the
    # speedometer's reading_frequency as `1 / fixed_delta_seconds`, which is a
    # TypeError the moment the step is variable -- it would abort sensor setup
    # before a route ever started.  The substitution is on the *copy* the client
    # gets back, never on the server, and the wrapper above re-clears the field
    # on any settings object that is read-modify-written back.
    def get_settings(self, *args, **kwargs):
        settings = original_get_settings(self, *args, **kwargs)
        if getattr(settings, "fixed_delta_seconds", None) is None:
            settings.fixed_delta_seconds = _NOMINAL_DELTA
        return settings

    def tick(self, seconds=10.0):
        # Unconditional: apply_settings above guarantees the world is async, and
        # asking the server for its settings on every frame would add an RPC
        # round trip to a 20 Hz loop just to re-learn what we already forced.
        # Returns the frame number, because that is what tick() returns and the
        # leaderboard passes it around.
        return self.wait_for_tick(seconds).frame

    def set_synchronous_mode(self, mode=True):
        return original_tm_sync(self, False)

    carla.World.apply_settings = apply_settings
    carla.World.get_settings = get_settings
    carla.World.tick = tick
    carla.TrafficManager.set_synchronous_mode = set_synchronous_mode

    # The bridge's parameters, rewritten as it is launched.  Wrapping whatever
    # ROSLauncher.run currently is, so this composes with patch 11 rather than
    # overwriting it -- apply_all runs that one first.
    try:
        from leaderboard.autoagents.ros_base_agent import ROSLauncher
    except ImportError:
        ROSLauncher = None

    if ROSLauncher is not None:
        current_run = ROSLauncher.run

        def run(self, package=None, launch_file=None, parameters=None, **kwargs):
            if package == "carla_ros_bridge" and parameters:
                parameters = dict(parameters)
                parameters["synchronous_mode"] = False
                print("[tritrack] async: carla_ros_bridge synchronous_mode=False",
                      flush=True)
            return current_run(self, package=package, launch_file=launch_file,
                               parameters=parameters, **kwargs)

        ROSLauncher.run = run

    print("[tritrack] CARLA runs ASYNCHRONOUSLY ($TRITRACK_ASYNC) -- the server "
          "does not wait for the agent. Scores are not comparable with "
          "synchronous runs.", flush=True)

    # In-process agents (SiL): `SensorInterface.get_data(frame)` keeps only
    # samples whose frame equals the one just ticked and silently drops the
    # rest.  With the server free-running, the queue never goes empty (so the
    # Empty timeout never fires) and the exact frame is long gone: the agent
    # livelocks on its first step.  ROS agents never notice -- their only
    # leaderboard sensor is the bridge.  Accept each sensor's first sample at
    # or after the requested frame instead: the freshest data, never stale.
    # Opt-in ($TRITRACK_ASYNC_INPROC) so the ROS rig keeps its exact behaviour.
    if os.environ.get("TRITRACK_ASYNC_INPROC", "").strip().lower() in _ASYNC_OFF:
        return
    print("[tritrack] async in-process agent: sensors take the first sample "
          ">= the ticked frame", flush=True)
    from queue import Empty
    from leaderboard.envs.sensor_interface import SensorInterface, SensorReceivedNoData

    def get_data(self, frame):
        try:
            data_dict = {}
            while len(data_dict.keys()) < len(self._sensors_objects.keys()):
                if self._opendrive_tag and self._opendrive_tag not in data_dict.keys() \
                        and len(self._sensors_objects.keys()) == len(data_dict.keys()) + 1:
                    break
                sensor_data = self._data_buffers.get(True, self._queue_timeout)
                if sensor_data[1] < frame or sensor_data[0] in data_dict:
                    continue
                data_dict[sensor_data[0]] = ((sensor_data[1], sensor_data[2]))
        except Empty:
            raise SensorReceivedNoData("A sensor took too long to send their data")
        return data_dict

    SensorInterface.get_data = get_data


# ---------------------------------------------------------------------------
# 13. honour sensor_tick -- the leaderboard drops it
# ---------------------------------------------------------------------------
# Types whose CARLA blueprint has a sensor_tick attribute.  The pseudo sensors
# (speedometer, opendrive_map, pseudo.odom) never reach bp_library at all, and
# set_attribute on a blueprint without the attribute is an error, so the list is
# explicit rather than "everything".
_SENSOR_TICK_TYPES = ("sensor.camera.", "sensor.lidar.", "sensor.other.imu",
                      "sensor.other.gnss", "sensor.other.radar")


def patch_sensor_tick() -> None:
    """Pass an agent's ``sensor_tick`` through to the sensor blueprint.

    ``AgentWrapper._preprocess_sensor_spec`` builds the blueprint attributes by
    hand, type by type (``agent_wrapper.py:153``), and ``sensor_tick`` is not
    among them for *any* sensor.  An agent that asks for one is ignored and the
    sensor renders on every frame -- ``baselines/simlingo_ros_agent.py`` has
    been asking for ``sensor_tick`` on its IMU and GNSS since it was written.

    Harmless while the leaderboard is synchronous, where "every frame" is the
    20 Hz the world ticks at anyway.  It stops being harmless the moment the
    server free-runs: on 2026-09-11 the front camera reached 56 Hz, and
    1024x512 RGBA at 56 Hz is 112 MB/s -- the ZeroTier link to the Orin burst to
    414 Mbit/s, stalled to zero, and the model never received a single frame.

    Sync mode is unaffected in practice: a tick at or below the frame interval
    already means every frame, so nothing changes for a 20 Hz world.
    """
    from leaderboard.autoagents.agent_wrapper import AgentWrapper

    original = AgentWrapper._preprocess_sensor_spec

    def _preprocess_sensor_spec(self, sensor_spec):
        type_, id_, transform, attributes = original(self, sensor_spec)
        tick = sensor_spec.get("sensor_tick")
        if tick and any(type_.startswith(prefix) for prefix in _SENSOR_TICK_TYPES):
            attributes["sensor_tick"] = str(float(tick))
        return type_, id_, transform, attributes

    AgentWrapper._preprocess_sensor_spec = _preprocess_sensor_spec
    print("[tritrack] sensor_tick from the agent is honoured", flush=True)


# --------------------------------------------------------------------------- #
# 14. global-plan sampling -- 50 m is half of complete_scene_3
# --------------------------------------------------------------------------- #

#: Spacing, in metres, of the plan handed to the agent.
#:
#: `AutonomousAgent.set_global_plan` hardcodes `downsample_route(plan, 50)`.
#: That constant assumes a stock CARLA town of hundreds of metres to
#: kilometres, where it is also not the only rule: `downsample_route` emits a
#: sample at every RoadOption change, so junction entries and exits keep the
#: plan faithful and the 50 m rule only thins the long straights between them.
#:
#: complete_scene_3 is about 108 x 65 m of drivable road (measured from the
#: .xodr: x -15.05..+92.62, y -28.80..+35.94), and its bends are ordinary
#: curved road rather than tagged junctions -- so no RoadOption change fires
#: along them and the 50 m rule is the only one left.  Fifty metres is half the
#: map, and the result is a plan that has lost the route's shape.
#:
#: Measured on routes/cs3_bench100.xml route 1 (2026-09-11): the route runs
#: straight, curves right, loops and comes back west; route[0] -> route[1] of
#: the published plan spanned 48.6 m *and a 180 degree turn*, putting the
#: target point 11 m BEHIND the spawn and 117 degrees off its heading, on every
#: frame.  SimLingo cannot be given a target behind its own rear axle -- the
#: upstream planner never produces one -- and it responded with a degenerate,
#: target-insensitive trajectory that pinned the lateral PID at steer=-1.0.
#:
#: 10 m keeps the target roughly 10-20 m ahead, which is the range the upstream
#: 50 m rule produces on a stock town.  Set TRITRACK_ROUTE_SAMPLE_M=50 to get
#: the unpatched leaderboard behaviour back.
_ROUTE_SAMPLE_M_DEFAULT = 10.0


def patch_global_plan_sampling() -> None:
    """Resample the agent's global plan for a map this small.

    The name is rebound in `leaderboard.autoagents.autonomous_agent` rather
    than in `route_manipulation`: that module does `from ... import
    downsample_route` at import time, so it holds its own reference, and the
    call site passes 50 as a literal.  Patching the function itself would be
    invisible to both.

    This is the only leaderboard call site (scenario_runner has its own copy,
    used by a base class the leaderboard agents do not inherit), and nothing in
    scoring calls it -- the route is scored against the dense trajectory, not
    this plan.  It reaches every agent through `AutonomousAgent.set_global_plan`,
    so the in-process and ROS paths get the same plan.
    """
    from leaderboard.autoagents import autonomous_agent as _aa

    if getattr(_aa, "_tritrack_plan_sampling_patch", False):
        return

    raw = os.environ.get("TRITRACK_ROUTE_SAMPLE_M", "").strip()
    try:
        sample_m = float(raw) if raw else _ROUTE_SAMPLE_M_DEFAULT
    except ValueError:
        print(f"[tritrack] WARNING: TRITRACK_ROUTE_SAMPLE_M={raw!r} is not a "
              f"number; using {_ROUTE_SAMPLE_M_DEFAULT} m", flush=True)
        sample_m = _ROUTE_SAMPLE_M_DEFAULT

    if sample_m <= 0:
        print("[tritrack] global-plan sampling left at the leaderboard default "
              "(50 m)", flush=True)
        _aa._tritrack_plan_sampling_patch = True
        return

    original = _aa.downsample_route

    def downsample_route(route, sample_factor):
        # sample_factor is the caller's hardcoded 50; ours replaces it.  The
        # RoadOption rules inside are untouched, so junctions still force a
        # sample where the map does tag them.
        return original(route, sample_m)

    _aa.downsample_route = downsample_route
    _aa._tritrack_plan_sampling_patch = True
    print(f"[tritrack] global plan sampled every {sample_m:g} m "
          f"(leaderboard default is 50)", flush=True)


# ---------------------------------------------------------------------------
# 15. tolerate actors destroyed mid-tick -- an async-mode hazard
# ---------------------------------------------------------------------------

def patch_destroyed_actor_guard() -> None:
    """Stop a destroyed actor from aborting the whole evaluator.

    ``CarlaDataProvider.on_carla_tick`` refreshes cached velocity, location and
    transform for every registered actor, guarded by ``actor.is_alive``::

        for actor in CarlaDataProvider._actor_location_map:
            if actor is not None and actor.is_alive:          # passes here
                ..._map[actor] = actor.get_location()          # gone by here

    That guard is a time-of-check/time-of-use race, and **patch 12 is what makes
    it reachable**.  Synchronously the world only advances inside
    ``world.tick()``, so actors are destroyed at points the client controls and
    the window between the two lines is not a window at all.  Asynchronously the
    server free-runs: the tick callback fires from a CARLA thread while a
    scenario is removing its actors, and ``get_location()`` lands on a handle the
    server has already dropped.  libcarla throws ``std::runtime_error`` and,
    because nothing on that path catches it, the process aborts -- the whole
    evaluation dies, not the route.

    Measured on 2026-09-13: ``RouteScenario_69`` (NonSignalizedJunctionRightTurn)
    killed the run twice at the same point, ~25 s of game time in, with
    ``terminate called ... trying to operate on a destroyed actor`` and
    ``Aborted (core dumped)``.  192 runs of progress survived only because the
    leaderboard checkpoints per route.

    The fix keeps upstream's semantics -- a stale cache entry is simply left at
    its previous value for one tick, which is what would have happened had
    ``is_alive`` been read a microsecond later -- and drops the actor from the
    maps so the next tick does not retry it.

    Whether the throw is catchable from Python at all depends on which thread it
    unwinds through; if the abort persists with this applied, the exception is
    escaping before the binding translates it and the only remedy left is
    running that route synchronously.
    """
    try:
        from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    except ImportError:
        return

    original_tick = CarlaDataProvider.on_carla_tick

    def on_carla_tick():
        try:
            return original_tick()
        except RuntimeError as exc:
            if "destroyed actor" not in str(exc):
                raise
            # Rebuild each cache without the entries that no longer resolve.
            # Done here rather than inside the loop above because we do not own
            # that loop; the next tick then skips them for good.
            dropped = 0
            with CarlaDataProvider._lock:
                for name in ("_actor_velocity_map", "_actor_location_map",
                             "_actor_transform_map"):
                    cache = getattr(CarlaDataProvider, name, None)
                    if not cache:
                        continue
                    live = {}
                    for actor, value in cache.items():
                        try:
                            if actor is not None and actor.is_alive:
                                live[actor] = value
                            else:
                                dropped += 1
                        except RuntimeError:
                            dropped += 1
                    setattr(CarlaDataProvider, name, live)
            print(f"[tritrack] dropped {dropped} destroyed actor(s) from the "
                  f"CarlaDataProvider caches after a mid-tick destroy",
                  flush=True)

    CarlaDataProvider.on_carla_tick = staticmethod(on_carla_tick)
    print("[tritrack] destroyed-actor guard on CarlaDataProvider.on_carla_tick",
          flush=True)


# --------------------------------------------------------------------------- #
# 16. edge barriers -- keep the agent out of the void past the map edge
# --------------------------------------------------------------------------- #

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


# --------------------------------------------------------------------------- #
# 17. per-route wall-clock budget
# --------------------------------------------------------------------------- #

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
# 18. YieldToEmergencyVehicle: scale the emergency vehicle's speed to the map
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
# 19. PedestrianCrossing: let the walkers step off earlier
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


# --------------------------------------------------------------------------- #
# 20. RunningRedLightTest: one infraction per crossing, not per tick
# --------------------------------------------------------------------------- #

class _SameSignal:
    """Stands in for ``RunningRedLightTest._last_red_light_id``.

    The criterion only compares that attribute with ``==`` against each light's
    id, so an object equal to every id of one signal makes its guard skip the
    whole co-located group instead of the single actor that fired last.
    """

    __slots__ = ("ids",)

    def __init__(self, ids):
        self.ids = frozenset(ids)

    def __eq__(self, other):
        return other in self.ids

    def __ne__(self, other):
        return other not in self.ids

    __hash__ = None

    def __bool__(self):
        return True


def patch_red_light_duplicates() -> None:
    """Charge a red light once per crossing when one signal has several actors.

    ``RunningRedLightTest.update`` re-tests every tick whether the segment
    behind the ego's tail overlaps a red light's stop line, and its only guard
    against re-counting is ``_last_red_light_id == traffic_light.id`` -- the
    single actor that fired last.  ``complete_scene_3`` has signals made of
    several traffic-light actors at one pole: three at (11.8, 13.2) and two at
    (13.8, 3.7).  An ego that stops with its tail over such a line is charged
    by actor A, then B (not the last id), then A again, every tick: 2817 events
    on one crossing (``simlingo_ros_cs100_map0929`` route 30, 2026-09-29), and
    at 0.7x per event the run's infraction score is 0 on a clean completion.

    The actors of a group share one transform location (that is the location
    the infraction message prints), so they are grouped on it and the guard
    is made to skip the whole group -- upstream's own semantics with the
    duplicates collapsed into one light.  A signal with a single actor behaves
    exactly as before.  ``$TRITRACK_RED_LIGHT_DEDUP=stock`` leaves upstream's
    counting (scores then match stock Bench2Drive, duplicates and all).
    """
    raw = os.environ.get("TRITRACK_RED_LIGHT_DEDUP", "").strip().lower()
    if raw in ("stock", "default", "off", "none", "0"):
        return

    from srunner.scenariomanager.scenarioatomics import atomic_criteria as module

    cls = module.RunningRedLightTest
    if getattr(cls, "_tritrack_dedup", False):
        return
    original_init = cls.__init__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        by_pole = {}
        for light, _center, _waypoints in self._list_traffic_lights:
            loc = light.get_transform().location
            by_pole.setdefault((round(loc.x, 1), round(loc.y, 1)), []).append(light.id)
        self._tritrack_signal = {i: ids for ids in by_pole.values() for i in ids}

    # A property, not a wrapper around update(): update() goes on to the next
    # light in the same tick after one fires, so the group has to be in place
    # the moment the id is assigned or every actor of the pole fires once.
    def _get_last(self):
        return self.__dict__.get("_tritrack_last")

    def _set_last(self, light_id):
        if light_id is not None and not isinstance(light_id, _SameSignal):
            light_id = _SameSignal(getattr(self, "_tritrack_signal", {}).get(light_id, (light_id,)))
        self.__dict__["_tritrack_last"] = light_id

    cls.__init__ = __init__
    cls._last_red_light_id = property(_get_last, _set_last)
    cls._tritrack_dedup = True
    print("[tritrack] red-light criterion: co-located signal actors count as one light", flush=True)


# ---------------------------------------------------------------------------
# 21. ScenarioManager: configurable TickRuntime limit
# ---------------------------------------------------------------------------
#: Bench2Drive's hard-coded `tick_count > 4000` in ScenarioManager._tick_scenario.
STOCK_TICK_LIMIT = 4000
#: TriTrack's default since 2026-10-08.
DEFAULT_TICK_LIMIT = 8000


def patch_tick_limit() -> None:
    """Replace the leaderboard's 4000-tick route limit with `DEFAULT_TICK_LIMIT`,
    or ``$TRITRACK_TICK_LIMIT`` (a tick count, or ``stock`` for 4000).

    The literal sits inside ``_tick_scenario``, so the wrapper keeps the real
    count itself and hands the original a ``tick_count`` of 0 on every call
    (it then never reaches 4000).  The evaluator resets ``tick_count = 0`` at
    each route start (leaderboard_evaluator.py:412); between calls the wrapper
    parks it at -1, so a 0 seen on entry is that reset.  Nothing else reads
    ``tick_count``.  Raises the same ``TickRuntimeError``, so the route is
    scored and recorded as "Failed - TickRuntime" exactly as before, one tick
    later than stock (after the agent step rather than before it).

    Under ``$TRITRACK_ASYNC`` a tick is one evaluator loop that saw a new frame,
    not one simulated 1/20 s: 4000 ticks measured 220-277 s of game time on
    cs3 (2026-10-08).
    """
    raw = os.environ.get("TRITRACK_TICK_LIMIT", "").strip().lower()
    if raw == "stock":
        return
    try:
        limit = int(raw) if raw else DEFAULT_TICK_LIMIT
    except ValueError:
        raise SystemExit(f"TRITRACK_TICK_LIMIT must be a tick count or 'stock', got {raw!r}")
    if limit <= 0:
        raise SystemExit(f"TRITRACK_TICK_LIMIT must be > 0, got {limit}")
    if limit == STOCK_TICK_LIMIT:
        return

    from leaderboard.autoagents.agent_wrapper import TickRuntimeError
    from leaderboard.scenarios.scenario_manager import ScenarioManager

    if getattr(ScenarioManager, "_tritrack_tick_limit", None) is not None:
        return

    original_tick = ScenarioManager._tick_scenario
    parked = -1

    def _tick_scenario(self):
        if self.tick_count != parked:          # first tick of a route
            self._tritrack_ticks = 0
        self.tick_count = 0
        try:
            result = original_tick(self)
        finally:
            self._tritrack_ticks += self.tick_count
            self.tick_count = parked
        if self._tritrack_ticks > limit:
            raise TickRuntimeError(f"RuntimeError, tick_count > {limit}")
        return result

    ScenarioManager._tick_scenario = _tick_scenario
    ScenarioManager._tritrack_tick_limit = limit
    print(f"[tritrack] TickRuntime limit: {limit} ticks (stock {STOCK_TICK_LIMIT})",
          flush=True)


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
    patch_junction_occupancy()
    patch_ros_remote_stack()
    patch_async_mode()          # after patch 11: it wraps that ROSLauncher.run
    patch_sensor_tick()
    patch_global_plan_sampling()
    patch_destroyed_actor_guard()
    patch_edge_barriers()       # wraps the world load of patches 1 and 9
    patch_tick_limit()
    patch_route_wallclock_budget()
    patch_emergency_vehicle_speed()
    patch_pedestrian_reaction_time()
    _APPLIED = True
    print("[tritrack] patches applied "
          f"(scenarios dir: {config.SCENARIOS_DIR})", flush=True)
