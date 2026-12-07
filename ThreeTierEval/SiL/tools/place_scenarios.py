#!/usr/bin/env python3
"""Place Bench2Drive-style scenarios onto a TriTrack map — offline, no simulator.

Bench2Drive's 220-scenario benchmark is 44 scenario *classes* x 5 placements
each: every route carries exactly one ``<scenario>``.  The classes are already
implemented in ``Bench2Drive/scenario_runner/srunner/scenarios/``, so building an
eval set is a *placement* problem, not a authoring problem — find map locations
whose geometry satisfies each class's preconditions, plan a short route through
each one, and drop the trigger on it.

This tool does that.  For every candidate route it re-plans exactly what the
leaderboard will drive, walks the resulting waypoints, and records the two kinds
of site the stock scenarios anchor to:

* **junction events** — a junction entered by the route, tagged with the ego's
  own manoeuvre (from the planner's ``RoadOption``), which arms exist in which
  direction (via scenario_runner's own ``get_junction_topology`` /
  ``filter_junction_wp_direction``, so the check is the same code the scenario
  runs), and whether the junction is signalised or stop-controlled.
* **straight events** — a run of non-junction lane, with its usable length and
  whether an opposite-direction lane sits alongside it.

Preconditions are then evaluated per scenario class, so a class is only placed
where it will actually initialise.  Parameters are scaled to the site rather
than left at the stock defaults, which assume a Town12-sized map (``Accident``
defaults to placing its wreck 120 m ahead; the longest straight here is 36 m).

Examples
--------
    # the full 100-scenario benchmark
    python tools/place_scenarios.py --map complete_scene_3 --count 100 \
        --out routes/cs3_bench100.xml

    # what could be placed, and why the rest could not — builds nothing
    python tools/place_scenarios.py --map complete_scene_3 --survey

    # a small balanced set for iterating
    python tools/place_scenarios.py --map complete_scene_3 --count 12 \
        --out routes/cs3_bench12.xml --seed 1

Afterwards, always:

    python tools/validate_setup.py --routes routes/cs3_bench100.xml
"""

from __future__ import annotations

import argparse
import random
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tritrack import config  # noqa: E402

config.ensure_sys_path()

import carla  # noqa: E402

from tritrack import routegen  # noqa: E402
from tritrack.routegen import Route, ScenarioSpec  # noqa: E402

from srunner.tools.scenario_helper import (  # noqa: E402
    filter_junction_wp_direction,
    get_junction_topology,
)


# --------------------------------------------------------------------------- #
# Map facts that need the .xodr rather than carla.Map
#
# carla.Map exposes no signal information at all, so which junctions are
# signalised / stop-controlled is read straight out of the OpenDRIVE.  A signal
# sitting on a *connecting* road carries that road's ``junction`` attribute,
# which is how RoadRunner writes them (and how tools/fix_light_poses.py leaves
# them); a signal on a normal road has ``junction="-1"`` and is attributed to the
# junction that road leads into.
# --------------------------------------------------------------------------- #

SIGNAL_TRAFFIC_LIGHT = "1000011"
SIGNAL_STOP = "206"
SIGNAL_YIELD = "205"


def signal_junctions(xodr_path: Path) -> dict[str, set[int]]:
    """``{'light': {junction ids}, 'stop': {...}, 'yield': {...}}``."""
    root = ET.parse(xodr_path).getroot()
    out: dict[str, set[int]] = {"light": set(), "stop": set(), "yield": set()}
    wanted = {SIGNAL_TRAFFIC_LIGHT: "light", SIGNAL_STOP: "stop", SIGNAL_YIELD: "yield"}
    for road in root.iter("road"):
        junction = int(road.get("junction", "-1"))
        if junction < 0:
            continue
        for signal in road.iter("signal"):
            key = wanted.get(signal.get("type", ""))
            if key:
                out[key].add(junction)
    return out


# --------------------------------------------------------------------------- #
# Events along a route
# --------------------------------------------------------------------------- #

@dataclass
class JunctionEvent:
    """A junction the route drives into."""

    index: int                  # dense-plan index of the last waypoint before it
    junction_id: int
    entry_wp: object
    turn: str                   # 'left' | 'right' | 'straight' — the ego's manoeuvre
    run_up: float               # clear non-junction metres before the junction
    run_out: float              # clear non-junction metres after it
    dist_to_end: float          # metres of route left after leaving the junction
    arms: dict = field(default_factory=dict)   # 'left'/'right'/'opposite' -> arm count
    has_light: bool = False
    has_stop: bool = False

    @property
    def site(self):
        return (self.junction_id, self.entry_wp.road_id, self.entry_wp.lane_id, self.turn)


@dataclass
class StraightEvent:
    """A run of non-junction lane the route drives along."""

    index: int
    wp: object
    run: float                  # clear metres ahead, up to the next junction
    dist_to_end: float
    opposite_lane: bool         # an oncoming lane sits immediately to the left
    same_dir_lane: bool         # another lane in the ego's own direction

    @property
    def site(self):
        return (self.wp.road_id, self.wp.lane_id)


_TURN_OPTIONS = {
    "LEFT": "left",
    "RIGHT": "right",
    "STRAIGHT": "straight",
    "CHANGELANELEFT": "straight",
    "CHANGELANERIGHT": "straight",
}


def _step_lengths(dense) -> list[float]:
    return [0.0] + [a[0].transform.location.distance(b[0].transform.location)
                    for a, b in zip(dense, dense[1:])]


def analyse_route(dense, signals: dict[str, set[int]]):
    """Split a dense plan into junction and straight events."""
    steps = _step_lengths(dense)
    cumulative = []
    total = 0.0
    for s in steps:
        total += s
        cumulative.append(total)
    length = cumulative[-1] if cumulative else 0.0

    junction_flags = [w.is_junction for w, _ in dense]
    junction_events: list[JunctionEvent] = []
    straight_events: list[StraightEvent] = []

    # --- junction events -------------------------------------------------- #
    i = 1
    while i < len(dense):
        if junction_flags[i] and not junction_flags[i - 1]:
            entry_idx = i - 1
            exit_idx = i
            while exit_idx < len(dense) and junction_flags[exit_idx]:
                exit_idx += 1
            if exit_idx >= len(dense):
                break               # route ends inside the junction — unusable

            # The ego's own manoeuvre, straight from the planner.
            options = Counter(str(opt).split(".")[-1]
                              for _, opt in dense[i:exit_idx])
            turn = "straight"
            for opt, _ in options.most_common():
                if opt in _TURN_OPTIONS and opt != "LANEFOLLOW":
                    turn = _TURN_OPTIONS[opt]
                    break

            # Clear run before the junction, back to the previous one.
            back = entry_idx
            while back > 0 and not junction_flags[back - 1]:
                back -= 1
            run_up = cumulative[entry_idx] - cumulative[back]

            forward = exit_idx
            while forward + 1 < len(dense) and not junction_flags[forward + 1]:
                forward += 1
            run_out = cumulative[forward] - cumulative[exit_idx]

            junction = dense[i][0].get_junction()
            entry_wp = dense[entry_idx][0]
            arms = {}
            try:
                entry_wps, _ = get_junction_topology(junction)
                for direction in ("left", "right", "opposite"):
                    arms[direction] = len(
                        filter_junction_wp_direction(entry_wp, entry_wps, direction))
            except Exception:
                arms = {"left": 0, "right": 0, "opposite": 0}

            junction_events.append(JunctionEvent(
                index=entry_idx,
                junction_id=junction.id,
                entry_wp=entry_wp,
                turn=turn,
                run_up=run_up,
                run_out=run_out,
                dist_to_end=length - cumulative[exit_idx],
                arms=arms,
                has_light=junction.id in signals["light"],
                has_stop=junction.id in signals["stop"],
            ))
            i = exit_idx
        i += 1

    # --- straight events --------------------------------------------------- #
    i = 0
    while i < len(dense):
        if junction_flags[i]:
            i += 1
            continue
        start = i
        while i + 1 < len(dense) and not junction_flags[i + 1]:
            i += 1
        end = i
        run = cumulative[end] - cumulative[start]
        wp = dense[start][0]
        left = wp.get_left_lane()
        right = wp.get_right_lane()
        straight_events.append(StraightEvent(
            index=start,
            wp=wp,
            run=run,
            dist_to_end=length - cumulative[start],
            opposite_lane=(left is not None
                           and left.lane_type == carla.LaneType.Driving
                           and left.lane_id * wp.lane_id < 0),
            same_dir_lane=(right is not None
                           and right.lane_type == carla.LaneType.Driving
                           and right.lane_id * wp.lane_id > 0),
        ))
        i += 1

    return junction_events, straight_events, cumulative


# --------------------------------------------------------------------------- #
# The catalogue
#
# One entry per scenario class that can be placed on a compact urban twin.  The
# checks mirror what each class does in ``_initialize_actors``; the parameters
# are scaled to the site, because the stock defaults assume Town12/13 distances.
# --------------------------------------------------------------------------- #

#: Flow-driven scenarios walk backwards ``4 * flow_speed`` metres from the
#: junction to find a source for their traffic flow and raise if they run out of
#: road, so the stock 20 km/h (80 m) has to come down on a map whose longest
#: junction arm is 36 m.
FLOW_PARAMS = {
    "flow_speed": {"value": "8"},
    "source_dist_interval": {"from": "12", "to": "25"},
}


@dataclass
class TypeSpec:
    name: str
    kind: str                       # 'junction' | 'straight'
    check: object                   # (event) -> bool
    params: object = None           # (event) -> {tag: {attr: value}}
    lead: float = 15.0              # metres before the event to arm the trigger
    min_lead: float = 4.0

    def make_params(self, event, remaining):
        """*remaining* is the clear lane ahead of the trigger, in metres."""
        return dict(self.params(event, remaining)) if self.params else {}


def _junction(light=None, stop=None, turn=None, arm=None,
              min_run_up=8.0, min_run_out=0.0, min_to_end=20.0, t_shape=False):
    """Build a junction-event predicate.

    ``run_up`` is the real constraint: the trigger has to sit on non-junction
    lane ahead of the junction, and this map chains its intersections together
    with sub-metre connector roads (19 is 0.53 m, 10 is 0.08 m), so a great many
    approaches have no run-up at all.

    ``run_out`` deliberately defaults to *no* requirement.  Junction scenarios
    site their traffic on the junction's own arms via ``generate_target_waypoint``,
    not on the ego's exit lane, so what matters afterwards is only that the route
    keeps going — which is ``min_to_end``.  Requiring clear exit lane as well
    threw away every left turn on the map.
    """
    def check(ev: JunctionEvent) -> bool:
        if light is not None and ev.has_light != light:
            return False
        if stop is not None and ev.has_stop != stop:
            return False
        if turn is not None and ev.turn not in turn:
            return False
        if arm is not None and ev.arms.get(arm, 0) < 1:
            return False
        if t_shape and sum(1 for d in ("left", "right", "opposite")
                           if ev.arms.get(d, 0) > 0) != 2:
            return False
        return (ev.run_up >= min_run_up
                and ev.run_out >= min_run_out
                and ev.dist_to_end >= min_to_end)
    return check


def _straight(min_run=20.0, opposite=None, same_dir=None):
    """Build a straight-event predicate."""
    def check(ev: StraightEvent) -> bool:
        if opposite is not None and ev.opposite_lane != opposite:
            return False
        if same_dir is not None and ev.same_dir_lane != same_dir:
            return False
        return ev.run >= min_run and ev.dist_to_end >= min_run
    return check


def _obstacle_params(ev: StraightEvent, remaining: float, extra=None):
    """Put the obstacle inside the straight instead of at the junction mouth.

    ``_move_waypoint_forward`` stops at the next junction, so an over-long
    ``distance`` silently piles the wreck onto the intersection entry rather
    than raising — hence scaling it to the run actually left ahead of the
    trigger.
    """
    distance = max(8.0, min(remaining - 6.0, 40.0))
    params = {
        "distance": {"value": f"{distance:.0f}"},
        "direction": {"value": "right"},
        "speed": {"value": "30"},
    }
    if extra:
        params.update(extra)
    return params


def _two_ways_params(ev: StraightEvent, remaining: float):
    return _obstacle_params(ev, remaining,
                            {"frequency": {"from": "12", "to": "25"}})


def _opposite_direction_params(ev: JunctionEvent, remaining: float):
    """OppositeVehicle* needs an arm on the side it spawns its runner from."""
    direction = "right" if ev.arms.get("right", 0) else "left"
    return {"direction": {"value": direction}, **FLOW_PARAMS}


CATALOGUE: list[TypeSpec] = [
    # ---- junction, no manoeuvre requirement ------------------------------- #
    TypeSpec("VanillaSignalizedTurnEncounterRedLight", "junction",
             _junction(light=True)),
    TypeSpec("VanillaSignalizedTurnEncounterGreenLight", "junction",
             _junction(light=True)),
    TypeSpec("VanillaNonSignalizedTurn", "junction",
             _junction(light=False)),
    TypeSpec("VanillaNonSignalizedTurnEncounterStopsign", "junction",
             _junction(stop=True)),
    TypeSpec("BlockedIntersection", "junction",
             _junction(min_run_out=15.0, min_to_end=25.0)),
    TypeSpec("T_Junction", "junction",
             _junction(t_shape=True)),
    TypeSpec("EnterActorFlow", "junction",
             _junction(min_run_out=8.0), params=lambda ev, rem: dict(FLOW_PARAMS)),

    # ---- junction, ego turns left, oncoming arm needed -------------------- #
    TypeSpec("SignalizedJunctionLeftTurn", "junction",
             _junction(light=True, turn=("left",), arm="opposite"),
             params=lambda ev, rem: dict(FLOW_PARAMS)),
    TypeSpec("NonSignalizedJunctionLeftTurn", "junction",
             _junction(light=False, turn=("left",), arm="opposite"),
             params=lambda ev, rem: dict(FLOW_PARAMS)),
    TypeSpec("SignalizedJunctionLeftTurnEnterFlow", "junction",
             _junction(light=True, turn=("left",), arm="opposite"),
             params=lambda ev, rem: dict(FLOW_PARAMS)),
    TypeSpec("NonSignalizedJunctionLeftTurnEnterFlow", "junction",
             _junction(light=False, turn=("left",), arm="opposite"),
             params=lambda ev, rem: dict(FLOW_PARAMS)),

    # ---- junction, ego turns right, crossing arm needed ------------------- #
    TypeSpec("SignalizedJunctionRightTurn", "junction",
             _junction(light=True, turn=("right",), arm="left"),
             params=lambda ev, rem: dict(FLOW_PARAMS)),
    TypeSpec("NonSignalizedJunctionRightTurn", "junction",
             _junction(light=False, turn=("right",), arm="left"),
             params=lambda ev, rem: dict(FLOW_PARAMS)),

    # ---- junction, a vehicle takes priority illegally --------------------- #
    TypeSpec("OppositeVehicleRunningRedLight", "junction",
             lambda ev: (_junction(light=True)(ev)
                         and (ev.arms.get("right", 0) or ev.arms.get("left", 0))),
             params=_opposite_direction_params),
    TypeSpec("OppositeVehicleTakingPriority", "junction",
             lambda ev: (_junction(light=False)(ev)
                         and (ev.arms.get("right", 0) or ev.arms.get("left", 0))),
             params=_opposite_direction_params),

    # ---- junction, something crosses the ego's turn ----------------------- #
    TypeSpec("VehicleTurningRoute", "junction",
             _junction(turn=("left", "right"))),
    TypeSpec("VehicleTurningRoutePedestrian", "junction",
             _junction(turn=("left", "right"))),

    # ---- straight, hazards in the ego's own lane -------------------------- #
    TypeSpec("ControlLoss", "straight", _straight(min_run=22.0), lead=8.0),
    TypeSpec("HardBreakRoute", "straight", _straight(min_run=18.0), lead=8.0),
    TypeSpec("DynamicObjectCrossing", "straight", _straight(min_run=20.0),
             params=lambda ev, rem: {
                 "distance": {"value": f"{max(8.0, min(12.0, rem - 6.0)):.0f}"},
                 "direction": {"value": "right"},
                 "crossing_angle": {"value": "0"},
                 "blocker_model": {"value": "static.prop.vendingmachine"},
             }, lead=8.0),
    TypeSpec("PedestrianCrossing", "straight", _straight(min_run=20.0), lead=8.0),
    TypeSpec("YieldToEmergencyVehicle", "straight", _straight(min_run=25.0), lead=8.0),
    TypeSpec("Accident", "straight", _straight(min_run=22.0),
             params=_obstacle_params, lead=8.0),
    TypeSpec("ParkedObstacle", "straight", _straight(min_run=22.0),
             params=_obstacle_params, lead=8.0),
    TypeSpec("ConstructionObstacle", "straight", _straight(min_run=22.0),
             params=_obstacle_params, lead=8.0),
    TypeSpec("HazardAtSideLane", "straight", _straight(min_run=22.0),
             params=_obstacle_params, lead=8.0),

    # ---- straight, hazard forces an overtake into oncoming traffic -------- #
    TypeSpec("AccidentTwoWays", "straight", _straight(min_run=22.0, opposite=True),
             params=_two_ways_params, lead=8.0),
    TypeSpec("ParkedObstacleTwoWays", "straight", _straight(min_run=22.0, opposite=True),
             params=_two_ways_params, lead=8.0),
    TypeSpec("ConstructionObstacleTwoWays", "straight", _straight(min_run=22.0, opposite=True),
             params=_two_ways_params, lead=8.0),
    TypeSpec("HazardAtSideLaneTwoWays", "straight", _straight(min_run=22.0, opposite=True),
             params=_two_ways_params, lead=8.0),
    TypeSpec("VehicleOpensDoorTwoWays", "straight", _straight(min_run=22.0, opposite=True),
             params=_two_ways_params, lead=8.0),

    # ---- TriTrack additions: motorcycles ---------------------------------- #
    # Bench2Drive's stock types never spawn a motorised two-wheeler (the
    # adversaries are walkers and pedal bicycles, and background traffic is
    # filtered to base_type 'car'), so these come from scenarios/motorcycle_hazard.py.
    # They subclass HazardAtSideLane[TwoWays] and change only the blueprints and
    # speed, so their placement requirements are identical to the parent's.
    TypeSpec("MotorcycleAtSideLane", "straight", _straight(min_run=22.0),
             params=_obstacle_params, lead=8.0),
    TypeSpec("MotorcycleAtSideLaneTwoWays", "straight", _straight(min_run=22.0, opposite=True),
             params=_two_ways_params, lead=8.0),
]

#: Bench2Drive types this tool deliberately does not attempt, and why.  Reported
#: by --survey so the gap between "44 types" and what this map yields is visible
#: rather than silently absorbed.
EXCLUDED: dict[str, str] = {
    "CrossingBicycleFlow": "needs a LaneType.Biking lane; this map has none",
    "ParkingExit": "needs LaneType.Parking; this map has none",
    "ParkingCutIn": "needs LaneType.Parking; this map has none",
    "ParkingCrossingPedestrian": "needs LaneType.Parking; this map has none",
    "HighwayExit": "needs a multi-lane highway with an exit ramp",
    "HighwayCutIn": "needs a multi-lane highway with an entry ramp",
    "MergerIntoSlowTraffic": "needs a multi-lane highway",
    "MergerIntoSlowTrafficV2": "needs a multi-lane highway",
    "InterurbanActorFlow": "needs an interurban road with a dedicated turning lane",
    "InterurbanAdvancedActorFlow": "needs an interurban road with a dedicated turning lane",
    "SequentialLaneChange": "needs a second lane in the ego's direction",
    "StaticCutIn": "needs a second lane in the ego's direction",
    "InvadingTurn": "needs distance+30 m of uninterrupted lane; longest run here is 36 m",
}


# --------------------------------------------------------------------------- #
# Route pool
# --------------------------------------------------------------------------- #

@dataclass
class PoolRoute:
    route: Route
    dense: list
    junctions: list
    straights: list
    cumulative: list


def build_pool(cmap, planner, town, signals, size: int, seed: int,
               min_length: float, max_length: float, max_attempts: int,
               verbose: bool = True) -> list[PoolRoute]:
    """Sample short routes and annotate each with the sites it drives through.

    Every route is put through ``routegen.build_route`` — the same keypoint
    refinement and re-plan check the coverage generator uses — so a route only
    enters the pool if the keypoints provably reproduce the intended path.  The
    events are then read off the *re-planned* waypoints, which is what the agent
    will actually drive, so a trigger taken from them needs no snapping.
    """
    candidates = routegen.candidate_waypoints(cmap, spacing=4.0)
    if len(candidates) < 2:
        raise RuntimeError("map has too few driving waypoints to build routes")

    rng = random.Random(seed)
    pool: list[PoolRoute] = []
    tried: set = set()
    attempts = 0

    while len(pool) < size and attempts < max_attempts:
        attempts += 1
        a, b = rng.sample(candidates, 2)
        signature = (a.road_id, a.lane_id, b.road_id, b.lane_id)
        if signature in tried:
            continue
        tried.add(signature)

        plan = routegen.plan_route(planner, a.transform.location, b.transform.location)
        if len(plan) < 2:
            continue
        if not (min_length <= routegen.route_length(plan) <= max_length):
            continue

        route, _ = routegen.build_route(cmap, planner, plan, len(pool), town,
                                        min_length=min_length)
        if route is None:
            continue
        dense = routegen.replan_through(planner, route.keypoints)
        if not dense:
            continue

        junctions, straights, cumulative = analyse_route(dense, signals)
        if not junctions and not straights:
            continue
        pool.append(PoolRoute(route, dense, junctions, straights, cumulative))
        if verbose and len(pool) % 10 == 0:
            print(f"  pool: {len(pool)}/{size} routes "
                  f"({attempts} candidates examined)")

    if verbose:
        print(f"  pool: {len(pool)} routes from {attempts} candidates")
    return pool


# --------------------------------------------------------------------------- #
# Placement
# --------------------------------------------------------------------------- #

@dataclass
class Placement:
    spec: TypeSpec
    pool_index: int
    event: object
    trigger: tuple
    params: dict
    site: tuple


def _trigger_at(pool_route: PoolRoute, index: int) -> tuple:
    tf = pool_route.dense[index][0].transform
    return (round(tf.location.x, 2), round(tf.location.y, 2),
            round(tf.location.z, 2), round(tf.rotation.yaw, 2))


def _index_before(pool_route: PoolRoute, index: int, back: float) -> int:
    """Walk back *back* metres along the route from *index*."""
    target = pool_route.cumulative[index] - back
    i = index
    while i > 0 and pool_route.cumulative[i] > target:
        i -= 1
    return i


def _index_after(pool_route: PoolRoute, index: int, forward: float) -> int:
    target = pool_route.cumulative[index] + forward
    i = index
    while i + 1 < len(pool_route.cumulative) and pool_route.cumulative[i] < target:
        i += 1
    return i


def _projects_cleanly(cmap, dense_wp, trigger) -> bool:
    """Does the runtime resolve *trigger* to the same road we placed it on?

    Nothing at runtime uses the waypoint this tool picked.  Every scenario
    re-derives its own with ``CarlaDataProvider.get_map().get_waypoint(loc)``,
    and on this map RoadRunner exports one connector road per manoeuvre with
    several overlapping the open carriageway.  A trigger can therefore sit
    exactly on an ordinary lane centre and still *project* onto a junction
    connector a few centimetres away -- ``get_waypoint`` does not reliably
    return the nearest lane.

    That is not cosmetic.  ``JunctionLeftTurnEnterFlow`` and friends do

        starting_wp = get_map().get_waypoint(ego_location)
        while not starting_wp.is_junction:   # never runs if it snapped
            ...
        self._junction = starting_wp.get_junction()

    so a trigger that snaps into the wrong junction binds the whole scenario
    there.  It then asks that junction for traffic lights or an opposite entry
    lane and either raises "Found no traffic lights, use the non signalized
    version instead" -- a visible skip -- or, worse, stages the scenario at a
    junction the ego never drives through.  Checked against the 2026-09-02
    100-route set, 13 of 100 triggers snapped into a single junction this way.

    So validate the way the consumer resolves it, not the way we built it.
    """
    proj = cmap.get_waypoint(carla.Location(x=trigger[0], y=trigger[1], z=trigger[2]),
                             project_to_road=True)
    if proj is None or proj.is_junction:
        return False
    return proj.road_id == dense_wp.road_id and proj.lane_id == dense_wp.lane_id


def candidates_for(spec: TypeSpec, pool: list[PoolRoute], cmap) -> list[Placement]:
    """Every (route, site) this scenario class could legally be placed on."""
    out: list[Placement] = []
    for pi, pr in enumerate(pool):
        events = pr.junctions if spec.kind == "junction" else pr.straights
        for ev in events:
            if not spec.check(ev):
                continue
            if spec.kind == "junction":
                back = min(spec.lead, max(spec.min_lead, ev.run_up - 3.0))
                back = max(0.0, min(back, ev.run_up - 2.0))
                index = _index_before(pr, ev.index, back)
                remaining = ev.run_out
            else:
                forward = min(spec.lead, max(0.0, ev.run - 14.0))
                index = _index_after(pr, ev.index, forward)
                remaining = ev.run - (pr.cumulative[index] - pr.cumulative[ev.index])
            if pr.dense[index][0].is_junction:
                continue        # a trigger inside a junction snaps unpredictably
            trigger = _trigger_at(pr, index)
            if not _projects_cleanly(cmap, pr.dense[index][0], trigger):
                continue        # sits on open road but snaps onto a connector
            out.append(Placement(
                spec=spec, pool_index=pi, event=ev,
                trigger=trigger,
                params=spec.make_params(ev, remaining),
                site=ev.site,
            ))
    return out


def assign(pool: list[PoolRoute], count: int, seed: int, cmap,
           types: list[TypeSpec] | None = None, verbose: bool = True):
    """Fill *count* slots, balanced across classes and spread over sites.

    Scarce classes are served first — on a map this size several classes have a
    single legal site, and a naive round-robin hands their one route to a common
    class that had fifty alternatives.
    """
    rng = random.Random(seed + 1)
    types = types or CATALOGUE
    by_type = {spec.name: candidates_for(spec, pool, cmap) for spec in types}
    placeable = [spec for spec in types if by_type[spec.name]]
    unplaceable = [spec.name for spec in types if not by_type[spec.name]]

    order = sorted(placeable, key=lambda s: len(by_type[s.name]))
    site_use: Counter = Counter()
    type_site_use: dict = defaultdict(Counter)
    used_route_type: set = set()
    chosen: list[Placement] = []

    while len(chosen) < count:
        progressed = False
        for spec in order:
            if len(chosen) >= count:
                break
            options = by_type[spec.name]
            fresh = [p for p in options
                     if (spec.name, p.pool_index) not in used_route_type]
            if not fresh:
                continue
            # Prefer an unused site for this class, then a globally rarer site.
            rng.shuffle(fresh)
            pick = min(fresh, key=lambda p: (type_site_use[spec.name][p.site],
                                             site_use[p.site]))
            chosen.append(pick)
            used_route_type.add((spec.name, pick.pool_index))
            site_use[pick.site] += 1
            type_site_use[spec.name][pick.site] += 1
            progressed = True
        if not progressed:
            break

    if verbose and len(chosen) < count:
        print(f"  only {len(chosen)} of {count} slots could be filled — "
              f"raise --pool-size, or the map has run out of distinct sites")
    return chosen, by_type, unplaceable, site_use


# --------------------------------------------------------------------------- #
# Emission
# --------------------------------------------------------------------------- #

def to_routes(pool: list[PoolRoute], placements: list[Placement],
              town: str, weathers: list[str]) -> list[Route]:
    """One route per scenario, Bench2Drive style."""
    out = []
    counter: Counter = Counter()
    for i, placement in enumerate(placements):
        source = pool[placement.pool_index].route
        counter[placement.spec.name] += 1
        name = f"{placement.spec.name}_{counter[placement.spec.name]}"
        weather = weathers[i % len(weathers)]
        out.append(Route(
            id=str(i),
            town=town,
            keypoints=list(source.keypoints),
            scenarios=[ScenarioSpec(
                name=name,
                type=placement.spec.name,
                trigger_point=placement.trigger,
                parameters=placement.params,
            )],
            weathers=[(0, weather), (100, weather)],
            length=source.length,
            road_ids=list(source.road_ids),
            junction_ids=list(source.junction_ids),
        ))
    return out


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

def print_survey(by_type, unplaceable, signals, pool):
    print("\nplaceable classes (legal (route, site) combinations found):")
    for spec in CATALOGUE:
        options = by_type.get(spec.name, [])
        if not options:
            continue
        sites = len({p.site for p in options})
        print(f"  {spec.name:<42} {len(options):4d} options across {sites:2d} distinct site(s)")

    if unplaceable:
        print("\nno legal site on this map (preconditions never satisfied):")
        for name in unplaceable:
            print(f"  {name}")

    print("\nnot attempted (map lacks the required feature):")
    for name, reason in sorted(EXCLUDED.items()):
        print(f"  {name:<42} {reason}")

    print(f"\nsignalised junctions : {sorted(signals['light']) or 'none'}")
    print(f"stop-controlled      : {sorted(signals['stop']) or 'none'}")
    print(f"yield-controlled     : {sorted(signals['yield']) or 'none'}")
    print(f"route pool           : {len(pool)} routes")


def print_placement_summary(placements, site_use):
    counts = Counter(p.spec.name for p in placements)
    print(f"\nplaced {len(placements)} scenarios across {len(counts)} classes:")
    for name, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        sites = len({p.site for p in placements if p.spec.name == name})
        print(f"  {name:<42} {n:3d}  ({sites} distinct site(s))")

    reuse = Counter(site_use)
    if reuse:
        worst = reuse.most_common(1)[0]
        print(f"\nsite reuse: {len(reuse)} distinct sites, "
              f"busiest used {worst[1]}x")
        print("  These are placements, not independent samples — report "
              "per-class success over its placements, and state the reuse.")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--map", default=None, help=f"default: {config.DEFAULT_MAP}")
    p.add_argument("--out", default=None, help="output route XML")
    p.add_argument("--count", type=int, default=100, help="how many scenarios")
    p.add_argument("--survey", action="store_true",
                   help="report what could be placed and exit, writing nothing")
    p.add_argument("--pool-size", type=int, default=120,
                   help="candidate routes to draw sites from")
    p.add_argument("--min-length", type=float, default=70.0)
    p.add_argument("--max-length", type=float, default=220.0)
    p.add_argument("--max-attempts", type=int, default=6000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weathers", default="ClearNoon,ClearSunset,HardRainNoon,ClearNight",
                   help=f"cycled over the routes; available: "
                        f"{','.join(routegen.WEATHER_PRESETS)}")
    p.add_argument("--only", default=None,
                   help="comma-separated class names to restrict placement to")
    args = p.parse_args()

    weathers = [w.strip() for w in args.weathers.split(",") if w.strip()]
    unknown = [w for w in weathers if w not in routegen.WEATHER_PRESETS]
    if unknown:
        p.error(f"unknown weather preset(s): {unknown}")

    map_spec = config.get_map(args.map)
    if not map_spec.xodr or not Path(map_spec.xodr).is_file():
        p.error(f"no .xodr for map '{map_spec.name}' — checked {map_spec.xodr}")

    types = CATALOGUE
    if args.only:
        wanted = {n.strip() for n in args.only.split(",") if n.strip()}
        types = [s for s in CATALOGUE if s.name in wanted]
        missing = wanted - {s.name for s in types}
        if missing:
            p.error(f"not in the catalogue: {sorted(missing)}")

    print(f"map    : {map_spec.name}")
    print(f"xodr   : {map_spec.xodr}")
    cmap = map_spec.offline_map()
    summary = routegen.map_summary(cmap)
    print(f"roads  : {len(summary['roads'])}   junctions: {summary['junctions']}")

    signals = signal_junctions(Path(map_spec.xodr))
    print(f"signals: {len(signals['light'])} signalised junction(s), "
          f"{len(signals['stop'])} stop, {len(signals['yield'])} yield")

    planner = routegen.get_planner(cmap)
    print(f"\nbuilding a pool of up to {args.pool_size} routes "
          f"({args.min_length:.0f}-{args.max_length:.0f} m)...")
    pool = build_pool(cmap, planner, map_spec.name, signals,
                      size=args.pool_size, seed=args.seed,
                      min_length=args.min_length, max_length=args.max_length,
                      max_attempts=args.max_attempts)
    if not pool:
        print("no routes could be generated — loosen --min-length/--max-length")
        return 1

    placements, by_type, unplaceable, site_use = assign(
        pool, args.count, args.seed, cmap, types=types, verbose=not args.survey)

    if args.survey:
        print_survey(by_type, unplaceable, signals, pool)
        return 0

    print_placement_summary(placements, site_use)
    if unplaceable:
        print("\nclasses with no legal site on this map:")
        for name in unplaceable:
            print(f"  {name}")

    out = Path(args.out) if args.out else (
        config.ROUTES_DIR / f"{map_spec.name}_bench{len(placements)}.xml")
    routes = to_routes(pool, placements, map_spec.name, weathers)
    header = (f"TriTrack scenario set | map={map_spec.name} seed={args.seed} | "
              f"{len(routes)} routes, one scenario each, "
              f"{len(set(p.spec.name for p in placements))} classes, "
              f"{len(site_use)} distinct sites | "
              f"generated by tools/place_scenarios.py — parameters are scaled to "
              f"each site, not the Town12-sized stock defaults")
    routegen.write_routes_xml(routes, out, header_comment=header)
    print(f"\nwrote {len(routes)} routes -> {out}")
    print(f"\nNext: python tools/validate_setup.py --routes {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
