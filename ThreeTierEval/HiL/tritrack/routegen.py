"""Offline route generation for TriTrack.

Everything here works **without a running CARLA server**: a ``carla.Map`` can be
built straight from the cooked ``.xodr`` of the digital twin, and the same
``GlobalRoutePlanner`` the leaderboard uses at runtime is then driven on it.
That means routes can be authored, checked and version-controlled on any
machine, and the simulator is only needed when actually evaluating an agent.

A leaderboard route is a *sparse* list of keypoints; at runtime the leaderboard
re-plans between consecutive keypoints with the same planner.  We therefore emit
keypoints densely enough (at every road-option change plus every ``max_gap``
metres) that the re-planned path is identical to the one generated here — which
:func:`verify_route` asserts.
"""

from __future__ import annotations

import math
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from xml.dom import minidom

from tritrack import config

# Keypoint spacing.  The leaderboard's own downsample_route() uses 50 m for the
# global plan handed to the agent; we stay well below that so the *path* is
# pinned unambiguously through junctions.
DEFAULT_MAX_GAP = 15.0
PLANNER_RESOLUTION = 1.0


# --------------------------------------------------------------------------- #
# Weather presets (values are carla.WeatherParameters attributes)
# --------------------------------------------------------------------------- #

WEATHER_PRESETS: dict[str, dict] = {
    "ClearNoon": dict(cloudiness=5.0, precipitation=0.0, precipitation_deposits=0.0,
                      wind_intensity=10.0, sun_azimuth_angle=250.0,
                      sun_altitude_angle=70.0, fog_density=2.0, wetness=0.0),
    "CloudyNoon": dict(cloudiness=80.0, precipitation=0.0, precipitation_deposits=0.0,
                       wind_intensity=20.0, sun_azimuth_angle=250.0,
                       sun_altitude_angle=60.0, fog_density=5.0, wetness=0.0),
    "WetNoon": dict(cloudiness=40.0, precipitation=0.0, precipitation_deposits=60.0,
                    wind_intensity=20.0, sun_azimuth_angle=250.0,
                    sun_altitude_angle=65.0, fog_density=3.0, wetness=60.0),
    "HardRainNoon": dict(cloudiness=100.0, precipitation=90.0, precipitation_deposits=90.0,
                         wind_intensity=90.0, sun_azimuth_angle=250.0,
                         sun_altitude_angle=60.0, fog_density=10.0, wetness=100.0),
    "ClearSunset": dict(cloudiness=10.0, precipitation=0.0, precipitation_deposits=0.0,
                        wind_intensity=10.0, sun_azimuth_angle=250.0,
                        sun_altitude_angle=12.0, fog_density=2.0, wetness=0.0),
    "SoftRainSunset": dict(cloudiness=90.0, precipitation=30.0, precipitation_deposits=50.0,
                           wind_intensity=30.0, sun_azimuth_angle=250.0,
                           sun_altitude_angle=12.0, fog_density=8.0, wetness=60.0),
    "ClearNight": dict(cloudiness=10.0, precipitation=0.0, precipitation_deposits=0.0,
                       wind_intensity=10.0, sun_azimuth_angle=250.0,
                       sun_altitude_angle=-30.0, fog_density=3.0, wetness=0.0),
    "HardRainNight": dict(cloudiness=100.0, precipitation=90.0, precipitation_deposits=100.0,
                          wind_intensity=100.0, sun_azimuth_angle=250.0,
                          sun_altitude_angle=-30.0, fog_density=15.0, wetness=100.0),
}


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #

@dataclass
class ScenarioSpec:
    """One ``<scenario>`` entry inside a route."""

    name: str                       # unique label, e.g. "PedestrianCrossing_1"
    type: str                       # the scenario *class* name
    trigger_point: tuple            # (x, y, z, yaw) — must sit on the route
    parameters: dict = field(default_factory=dict)   # {tag: {attr: value}}


@dataclass
class Route:
    id: str
    town: str
    keypoints: list = field(default_factory=list)     # [(x, y, z), ...]
    scenarios: list = field(default_factory=list)     # [ScenarioSpec]
    weathers: list = field(default_factory=list)      # [(percentage, preset_name)]
    length: float = 0.0
    road_ids: list = field(default_factory=list)
    junction_ids: list = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Map helpers
# --------------------------------------------------------------------------- #

def load_offline_map(map_name: str | None = None):
    """``carla.Map`` built from the .xodr — no simulator required."""
    return config.get_map(map_name).offline_map()


def get_planner(cmap, resolution: float = PLANNER_RESOLUTION):
    # patch 6 first: on a map with a road shorter than *resolution*, the stock
    # _build_topology walk never terminates and the process is OOM-killed
    # rather than merely slow.  See tritrack/patches.py.
    from tritrack import patches
    patches.patch_route_planner()

    from agents.navigation.global_route_planner import GlobalRoutePlanner
    return GlobalRoutePlanner(cmap, resolution)


def map_summary(cmap) -> dict:
    """Coverage facts about a map: roads, junctions, extent, lane widths."""
    wps = cmap.generate_waypoints(2.0)
    roads, junctions = set(), set()
    xs, ys, widths = [], [], []
    for w in wps:
        roads.add(w.road_id)
        if w.is_junction:
            junctions.add(w.get_junction().id)
        xs.append(w.transform.location.x)
        ys.append(w.transform.location.y)
        if str(w.lane_type) == "Driving":
            widths.append(w.lane_width)
    return {
        "waypoints": len(wps),
        "roads": sorted(roads),
        "junctions": sorted(junctions),
        "topology_edges": len(cmap.get_topology()),
        "recommended_spawn_points": len(cmap.get_spawn_points()),
        "extent_x": (round(min(xs), 2), round(max(xs), 2)) if xs else None,
        "extent_y": (round(min(ys), 2), round(max(ys), 2)) if ys else None,
        "lane_width_mean": round(sum(widths) / len(widths), 2) if widths else None,
    }


def candidate_waypoints(cmap, spacing: float = 5.0, in_junction: bool = False):
    """Non-junction driving waypoints, thinned to roughly *spacing* metres."""
    out, seen = [], set()
    for w in cmap.generate_waypoints(spacing):
        if str(w.lane_type) != "Driving":
            continue
        if w.is_junction and not in_junction:
            continue
        key = (w.road_id, w.lane_id, int(w.s / spacing))
        if key in seen:
            continue
        seen.add(key)
        out.append(w)
    return out


# --------------------------------------------------------------------------- #
# Planning
# --------------------------------------------------------------------------- #

def plan_route(planner, start, end):
    """[(waypoint, RoadOption)] between two ``carla.Location``s (may be empty)."""
    try:
        return planner.trace_route(start, end)
    except Exception:      # planner raises on unreachable / degenerate pairs
        return []


def route_length(plan) -> float:
    total = 0.0
    for (w0, _), (w1, _) in zip(plan, plan[1:]):
        total += w0.transform.location.distance(w1.transform.location)
    return total


def _valid_keypoint_indices(cmap, plan) -> list[int]:
    """Indices of *plan* that are safe to use as route keypoints.

    A keypoint is only useful if ``map.get_waypoint(location)`` — which is what
    the planner does at runtime — projects back onto the very lane the route
    intends.  Inside a junction several lanes overlap within a metre or two, so
    a keypoint there can silently snap onto a crossing lane and make the
    leaderboard plan a completely different path (observed: a 75 m detour).
    """
    import carla

    valid = []
    for i, (w, _) in enumerate(plan):
        if w.is_junction:
            continue
        p = cmap.get_waypoint(w.transform.location, project_to_road=True,
                              lane_type=carla.LaneType.Driving)
        if p is None or p.road_id != w.road_id or p.lane_id != w.lane_id:
            continue
        valid.append(i)
    return valid


def _cumulative(plan) -> list[float]:
    out = [0.0]
    for (w0, _), (w1, _) in zip(plan, plan[1:]):
        out.append(out[-1] + w0.transform.location.distance(w1.transform.location))
    return out


def to_keypoint_indices(cmap, plan, max_gap: float = DEFAULT_MAX_GAP) -> list[int]:
    """Pick plan indices to emit as keypoints: the (trimmed) endpoints, one on
    each side of every junction, and no gap larger than *max_gap*."""
    valid = _valid_keypoint_indices(cmap, plan)
    if len(valid) < 2:
        return []
    valid_set = set(valid)
    dist = _cumulative(plan)

    forced = {valid[0], valid[-1]}
    # Pin every junction traversal from both sides.
    in_junction = [w.is_junction for w, _ in plan]
    for i in range(1, len(plan)):
        if in_junction[i] != in_junction[i - 1]:
            before = [v for v in valid if v < i]
            after = [v for v in valid if v > i]
            if before:
                forced.add(before[-1])
            if after:
                forced.add(after[0])

    chosen = sorted(v for v in forced if valid[0] <= v <= valid[-1])

    # Fill in so that no consecutive pair is further apart than max_gap.
    filled = [chosen[0]]
    for nxt in chosen[1:]:
        cur = filled[-1]
        while dist[nxt] - dist[cur] > max_gap:
            target = dist[cur] + max_gap
            between = [v for v in valid if cur < v < nxt]
            if not between:
                break
            cur = min(between, key=lambda v: abs(dist[v] - target))
            filled.append(cur)
        filled.append(nxt)

    # Drop keypoints that coincide with their predecessor: the dense plan
    # repeats a waypoint wherever two lane sections meet, and a zero-length leg
    # is meaningless to the planner.
    deduped = []
    for idx in sorted(set(filled)):
        if deduped and dist[idx] - dist[deduped[-1]] < 0.5:
            continue
        deduped.append(idx)
    if len(deduped) < 2:
        return sorted(set(filled))
    if deduped[-1] != max(filled):
        deduped[-1] = max(filled)
    return deduped


def indices_to_points(plan, indices) -> list[tuple]:
    pts = []
    for i in indices:
        loc = plan[i][0].transform.location
        pts.append((round(loc.x, 3), round(loc.y, 3), round(loc.z, 3)))
    return pts


def to_keypoints(cmap, plan, max_gap: float = DEFAULT_MAX_GAP) -> list[tuple]:
    return indices_to_points(plan, to_keypoint_indices(cmap, plan, max_gap))


def _leg_error(planner, plan, ref_locs, dist, a: int, b: int, tolerance: float):
    """How badly does re-planning ``a -> b`` differ from the intended path?

    Two things have to hold, and the lateral one alone is not enough: on a small
    map a detour can stay entirely on roads the route already uses, so every
    re-planned point is close to *some* reference point while the leg is twice
    as long as intended.  So compare the leg's *length* against the reference
    arc length as well.
    """
    import carla

    pa, pb = plan[a][0].transform.location, plan[b][0].transform.location
    leg = plan_route(planner, carla.Location(x=pa.x, y=pa.y, z=pa.z),
                     carla.Location(x=pb.x, y=pb.y, z=pb.z))
    if not leg:
        return float("inf"), float("inf"), None

    deviation = max(min(w.transform.location.distance(r) for r in ref_locs)
                    for w, _ in leg)
    expected = dist[b] - dist[a]
    got = route_length(leg)
    length_error = abs(got - expected)
    return deviation, length_error, leg


def refine_keypoints(cmap, planner, plan, indices, tolerance: float = 2.5,
                     max_rounds: int = 20):
    """Insert extra keypoints until re-planning between them reproduces *plan*.

    Returns ``(indices, error)`` where *error* is the worst of the lateral
    deviation and the per-leg length error, both in metres.  A route still above
    *tolerance* afterwards must be discarded rather than shipped: the agent
    would be scored against a path it was never asked to drive.
    """
    ref_locs = [w.transform.location for w, _ in plan]
    dist = _cumulative(plan)
    valid = _valid_keypoint_indices(cmap, plan)
    indices = list(indices)

    for _ in range(max_rounds):
        worst_overall = 0.0
        insert_at = None
        worst_leg = -1.0
        for a, b in zip(indices, indices[1:]):
            deviation, length_error, _ = _leg_error(planner, plan, ref_locs, dist,
                                                    a, b, tolerance)
            error = max(deviation, length_error)
            worst_overall = max(worst_overall, error)
            if error > tolerance and error > worst_leg:
                between = [v for v in valid if a < v < b]
                if between:
                    mid = (dist[a] + dist[b]) / 2
                    worst_leg = error
                    insert_at = min(between, key=lambda v: abs(dist[v] - mid))

        if insert_at is None:
            return indices, worst_overall
        indices = sorted(set(indices + [insert_at]))

    return indices, worst_overall


def replan_through(planner, keypoints):
    """Exactly what the leaderboard does at runtime: chain trace_route() over
    consecutive keypoints.  Returns the dense plan, or [] if a leg is broken."""
    import carla

    locs = [carla.Location(x=x, y=y, z=z) for x, y, z in keypoints]
    dense = []
    for a, b in zip(locs, locs[1:]):
        leg = plan_route(planner, a, b)
        if not leg:
            return []
        dense.extend(leg if not dense else leg[1:])
    return dense


def verify_route(planner, keypoints, reference_plan=None, tolerance: float = 2.5):
    """Re-plan through the keypoints and compare against *reference_plan*.

    Returns ``(ok, message)``.
    """
    replanned = replan_through(planner, keypoints)
    if not replanned:
        return False, "the planner could not connect consecutive keypoints"
    if reference_plan is None:
        return True, f"re-planned {len(replanned)} waypoints"

    ref = [w.transform.location for w, _ in reference_plan]
    worst = max(min(w.transform.location.distance(r) for r in ref)
                for w, _ in replanned)
    length_error = abs(route_length(replanned) - route_length(reference_plan))
    ok = max(worst, length_error) <= tolerance
    return ok, (f"lateral deviation {worst:.2f} m, "
                f"length error {length_error:.2f} m")


# --------------------------------------------------------------------------- #
# Route set generation
# --------------------------------------------------------------------------- #

def build_route(cmap, planner, plan, route_id, town, max_gap=DEFAULT_MAX_GAP,
                tolerance: float = 2.5, weather: str = "ClearNoon",
                min_length: float = 0.0):
    """Turn a dense plan into a :class:`Route`, or return ``None`` if the
    keypoints cannot be made to reproduce the intended path."""
    indices = to_keypoint_indices(cmap, plan, max_gap=max_gap)
    if len(indices) < 2:
        return None, "keypoints could not be placed"
    indices, error = refine_keypoints(cmap, planner, plan, indices, tolerance)
    if error > tolerance:
        return None, f"per-leg error {error:.2f} m"

    # The route the agent actually drives is the *re-planned* one, so measure
    # and describe that, not the plan we started from.  Chained legs each
    # overshoot their target by a metre or so, which accumulates; what must not
    # happen is a detour, hence the relative length bound.
    keypoints = indices_to_points(plan, indices)
    replan = replan_through(planner, keypoints)
    if not replan:
        return None, "re-planning failed"

    trimmed = plan[indices[0]:indices[-1] + 1]
    ref = [w.transform.location for w, _ in trimmed]
    deviation = max(min(w.transform.location.distance(r) for r in ref)
                    for w, _ in replan)
    intended = route_length(trimmed)
    actual = route_length(replan)
    if deviation > tolerance:
        return None, f"lateral deviation {deviation:.2f} m"
    if actual > intended * 1.15 + 5.0:
        return None, f"re-planned path detours ({actual:.0f} m vs {intended:.0f} m)"
    if actual < min_length:
        # Trimming junction-interior endpoints can shorten a candidate below the
        # requested minimum; the length that counts is the one actually driven.
        return None, f"too short after trimming ({actual:.0f} m)"

    roads = {w.road_id for w, _ in replan}
    junctions = {w.get_junction().id for w, _ in replan if w.is_junction}
    message = (f"deviation {deviation:.2f} m, "
               f"driven length {actual:.1f} m vs planned {intended:.1f} m")
    return Route(
        id=str(route_id),
        town=town,
        keypoints=keypoints,
        scenarios=[],
        weathers=[(0, weather), (100, weather)],
        length=round(actual, 1),
        road_ids=sorted(roads),
        junction_ids=sorted(junctions),
    ), message


def generate_routes(cmap, count: int = 6, min_length: float = 80.0,
                    max_length: float = 400.0, seed: int = 0,
                    town: str | None = None, max_gap: float = DEFAULT_MAX_GAP,
                    attempts_per_route: int = 400, weathers=None,
                    tolerance: float = 2.5) -> list[Route]:
    """Sample routes that maximise road/junction coverage of the map.

    Greedy: draw random (start, end) pairs, score each candidate by how much
    previously-uncovered road and junction it adds, keep the best one whose
    keypoints provably reproduce the planned path, repeat.
    """
    town = town or cmap.name
    planner = get_planner(cmap)
    candidates = candidate_waypoints(cmap)
    if len(candidates) < 2:
        raise RuntimeError("map has too few driving waypoints to build routes")

    rng = random.Random(seed)
    covered_roads: set = set()
    covered_junctions: set = set()
    routes: list[Route] = []
    used_signatures: set = set()
    rejected = 0

    for n in range(count):
        scored = []
        for _ in range(attempts_per_route):
            a, b = rng.sample(candidates, 2)
            plan = plan_route(planner, a.transform.location, b.transform.location)
            if len(plan) < 2:
                continue
            length = route_length(plan)
            if not (min_length <= length <= max_length):
                continue

            roads = {w.road_id for w, _ in plan}
            junctions = {w.get_junction().id for w, _ in plan if w.is_junction}
            signature = (plan[0][0].road_id, plan[0][0].lane_id,
                         plan[-1][0].road_id, plan[-1][0].lane_id)
            if signature in used_signatures:
                continue

            gain = (len(roads - covered_roads)
                    + 3 * len(junctions - covered_junctions))
            scored.append((gain, len(scored), plan, signature))

        # Best-first, falling back to the next candidate when one can't be
        # pinned down by keypoints.
        route = None
        for gain, _, plan, signature in sorted(scored, key=lambda t: -t[0])[:25]:
            weather = weathers[n % len(weathers)] if weathers else "ClearNoon"
            route, message = build_route(cmap, planner, plan, n, town,
                                         max_gap=max_gap, tolerance=tolerance,
                                         weather=weather, min_length=min_length)
            if route is not None:
                used_signatures.add(signature)
                break
            rejected += 1

        if route is None:
            break

        covered_roads |= set(route.road_ids)
        covered_junctions |= set(route.junction_ids)
        routes.append(route)
        print(f"  route {route.id}: {route.length:6.1f} m, "
              f"{len(route.keypoints):3d} keypoints, {len(route.road_ids):2d} roads, "
              f"{len(route.junction_ids)} junctions, weather={route.weathers[0][1]} "
              f"[{message}]")

    if rejected:
        print(f"  ({rejected} candidate route(s) discarded: the re-planned path did not "
              f"match the intended one)")
    return routes


# --------------------------------------------------------------------------- #
# XML I/O
# --------------------------------------------------------------------------- #

def routes_to_xml(routes: list[Route]) -> ET.Element:
    root = ET.Element("routes")
    for route in routes:
        r = ET.SubElement(root, "route", id=str(route.id), town=str(route.town))
        wps = ET.SubElement(r, "waypoints")
        for x, y, z in route.keypoints:
            ET.SubElement(wps, "position", x=str(x), y=str(y), z=str(z))

        scen = ET.SubElement(r, "scenarios")
        for spec in route.scenarios:
            s = ET.SubElement(scen, "scenario", name=spec.name, type=spec.type)
            for tag, attrs in spec.parameters.items():
                ET.SubElement(s, tag, **{k: str(v) for k, v in attrs.items()})
            x, y, z, yaw = spec.trigger_point
            ET.SubElement(s, "trigger_point", x=str(x), y=str(y), z=str(z), yaw=str(yaw))

        if route.weathers:
            w = ET.SubElement(r, "weathers")
            for percentage, preset in route.weathers:
                attrs = {"route_percentage": str(percentage)}
                attrs.update({k: str(v) for k, v in WEATHER_PRESETS[preset].items()})
                ET.SubElement(w, "weather", **attrs)
    return root


def write_routes_xml(routes: list[Route], path: Path, header_comment: str = "") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    root = routes_to_xml(routes)
    pretty = minidom.parseString(ET.tostring(root, encoding="unicode")).toprettyxml(indent="   ")
    pretty = "\n".join(line for line in pretty.splitlines() if line.strip())
    if header_comment:
        lines = pretty.splitlines()
        lines.insert(1, f"<!-- {header_comment} -->")
        pretty = "\n".join(lines)
    path.write_text(pretty + "\n")
    return path


def read_routes_xml(path: Path) -> list[Route]:
    routes = []
    for r in ET.parse(path).iter("route"):
        keypoints = [(float(p.attrib["x"]), float(p.attrib["y"]), float(p.attrib["z"]))
                     for p in r.find("waypoints").iter("position")]
        scenarios = []
        scen_root = r.find("scenarios")
        if scen_root is not None:
            for s in scen_root.iter("scenario"):
                trigger = (0.0, 0.0, 0.0, 0.0)
                params = {}
                for elem in list(s):
                    if elem.tag == "trigger_point":
                        trigger = (float(elem.attrib["x"]), float(elem.attrib["y"]),
                                   float(elem.attrib["z"]), float(elem.attrib.get("yaw", 0.0)))
                    else:
                        params[elem.tag] = dict(elem.attrib)
                scenarios.append(ScenarioSpec(
                    name=s.attrib.get("name", ""), type=s.attrib.get("type", ""),
                    trigger_point=trigger, parameters=params))
        routes.append(Route(id=r.attrib["id"], town=r.attrib["town"],
                            keypoints=keypoints, scenarios=scenarios))
    return routes


# --------------------------------------------------------------------------- #
# Scenario placement helper
# --------------------------------------------------------------------------- #

def snap_trigger_to_route(cmap, route: Route, x: float, y: float,
                          max_gap: float = DEFAULT_MAX_GAP) -> tuple:
    """Return a ``(x, y, z, yaw)`` trigger point that lies on *route*.

    The leaderboard drops any scenario whose trigger is more than
    ``DIST_THRESHOLD`` (2 m) from the interpolated route *and* more than 10 deg
    off its heading, so triggers must be snapped, not eyeballed.
    """
    import carla

    planner = get_planner(cmap)
    locs = [carla.Location(x=a, y=b, z=c) for a, b, c in route.keypoints]
    dense = []
    for a, b in zip(locs, locs[1:]):
        leg = plan_route(planner, a, b)
        dense.extend(leg if not dense else leg[1:])
    if not dense:
        raise RuntimeError(f"route {route.id} could not be re-planned")

    target = carla.Location(x=x, y=y, z=0.0)
    best = min(dense, key=lambda wt: wt[0].transform.location.distance(target))
    tf = best[0].transform
    return (round(tf.location.x, 2), round(tf.location.y, 2),
            round(tf.location.z, 2), round(tf.rotation.yaw, 2))


def route_progress_points(cmap, route: Route, every: float = 20.0) -> list[tuple]:
    """Sample ``(x, y, z, yaw, s)`` along a route — handy for picking trigger
    points for hand-authored scenarios."""
    import carla

    planner = get_planner(cmap)
    locs = [carla.Location(x=a, y=b, z=c) for a, b, c in route.keypoints]
    dense = []
    for a, b in zip(locs, locs[1:]):
        leg = plan_route(planner, a, b)
        dense.extend(leg if not dense else leg[1:])

    out, travelled, last = [], 0.0, None
    for w, _ in dense:
        loc = w.transform.location
        if last is not None:
            travelled += loc.distance(last)
        last = loc
        if not out or travelled - out[-1][4] >= every:
            out.append((round(loc.x, 2), round(loc.y, 2), round(loc.z, 2),
                        round(w.transform.rotation.yaw, 2), round(travelled, 1)))
    return out
