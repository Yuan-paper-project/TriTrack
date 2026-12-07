#!/usr/bin/env python3
"""Re-snap route keypoints onto the lane the route can actually be driven along.

A route drawn on the map surface has each keypoint placed on the *geometrically
nearest* lane centre. Inside a junction that is the wrong rule: RoadRunner
exports one connector road per manoeuvre, and several of them overlap the same
strip of tarmac. On complete_scene_3, six connectors pass within 5 m of a single
keypoint, and the nearest one (r43, 1.24 m) is not the one reachable from the
route's approach (r54, 1.38 m) — a 14 cm difference in snapping that costs 213 m
of detour.

That matters because the leaderboard never drives your polyline and never reads
the per-waypoint yaw. ``interpolate_trajectory`` (``route_manipulation.py:145``)
path-finds through the map's *directed* lane graph between consecutive
keypoints, so a keypoint on an unreachable connector forces a legal detour
around the block.

Two passes:

1. Drop keypoints that sit *inside* a junction (the first and last are always
   kept). You take one connector through a junction, not two chained, so a pair
   of keypoints on different connectors of the same junction has no edge between
   them at any cost — the planner must leave and re-enter. Coarse keypoints are
   the leaderboard's design: it fills in the junction manoeuvre itself.
2. Re-snap what remains, in order, each keypoint taking the nearby lane cheapest
   to reach from the previously chosen one. Proximity only breaks ties.

    python3 tools/fix_route_lanes.py routes/created_route_2.xml
    python3 tools/fix_route_lanes.py routes/*.xml --check   # report, write nothing

Input must already be in leaderboard-2.0 form (tools/lb1_to_lb2_routes.py).
Check the "after" ratio it prints: a healthy route is near 1.0x with no problem
legs. A ratio that stays high means the manoeuvre the route asks for does not
exist in the map's lane graph — that is a map/junction-connectivity problem, not
something a route file can fix.
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tritrack import config  # noqa: E402

config.ensure_sys_path()

import carla  # noqa: E402
from agents.navigation.global_route_planner import GlobalRoutePlanner  # noqa: E402

#: Taken from the map registry rather than hardcoded, so this follows
#: TRITRACK_CARLA_ROOT / configs/maps.json like every other entrypoint.
XODR = str(config.get_map("complete_scene_3").xodr)
HOP = 1.0        # the leaderboard's own hop_resolution; >=1.5 drops road 44
RADIUS = 4.0     # how far a keypoint may be moved sideways
MAX_HEADING_ERR = 90.0


def angdiff(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


def dist(p, q) -> float:
    return math.hypot(p.x - q.x, p.y - q.y)


def lane_samples(wmap):
    """Every drivable lane sample on the map, keyed by (road, lane).

    generate_waypoints is the only way to see connectors that overlap in space;
    get_left_lane/get_right_lane walk a single road's lane section and never
    cross to a parallel junction connector.
    """
    out = {}
    for w in wmap.generate_waypoints(1.0):
        if w.lane_type != carla.LaneType.Driving:
            continue
        out.setdefault((w.road_id, w.lane_id), []).append(w)
    return out


def candidates(samples, loc, heading, radius):
    """Nearest sample of each distinct lane within `radius`, heading-compatible."""
    found = []
    for key, wps in samples.items():
        best = min(wps, key=lambda w: dist(w.transform.location, loc))
        d = dist(best.transform.location, loc)
        if d > radius:
            continue
        if heading is not None and angdiff(best.transform.rotation.yaw, heading) > MAX_HEADING_ERR:
            continue
        found.append((d, best))
    return [w for _, w in sorted(found, key=lambda t: t[0])]


def route_len(grp, a, b) -> float:
    if dist(a, b) < 0.01:
        return 0.0
    try:
        trace = grp.trace_route(a, b)
    except Exception:
        return math.inf
    if len(trace) < 2:
        return math.inf
    return sum(dist(trace[k + 1][0].transform.location, trace[k][0].transform.location)
               for k in range(len(trace) - 1))


def choose(grp, samples, locs, radius, verbose=True):
    """Greedy: each keypoint takes the nearby lane cheapest to reach from the last."""
    chosen, moves = [], []
    for i, loc in enumerate(locs):
        nxt = next((locs[j] for j in range(i + 1, len(locs)) if dist(locs[j], loc) > 0.5), None)
        prv = next((locs[j] for j in range(i - 1, -1, -1) if dist(loc, locs[j]) > 0.5), None)
        if nxt is not None:
            heading = math.degrees(math.atan2(nxt.y - loc.y, nxt.x - loc.x))
        elif prv is not None:
            heading = math.degrees(math.atan2(loc.y - prv.y, loc.x - prv.x))
        else:
            heading = None

        cands = candidates(samples, loc, heading, radius)
        if not cands:
            # Nothing heading-compatible nearby: keep the plain nearest lane so
            # the keypoint stays on the road rather than being dropped.
            fallback = candidates(samples, loc, None, radius)
            if not fallback:
                chosen.append(loc)
                continue
            cands = fallback

        if not chosen:
            pick = cands[0]
        else:
            prev_loc = chosen[-1]
            scored = [(route_len(grp, prev_loc, w.transform.location),
                       dist(w.transform.location, loc), w) for w in cands]
            scored.sort(key=lambda t: (t[0], t[1]))
            pick = scored[0][2]
            if math.isinf(scored[0][0]):
                pick = cands[0]

        new = pick.transform.location
        nearest = candidates(samples, loc, None, radius)[0]
        if (pick.road_id, pick.lane_id) != (nearest.road_id, nearest.lane_id):
            moves.append((i, nearest.road_id, nearest.lane_id, pick.road_id, pick.lane_id,
                          dist(new, loc)))
            if verbose:
                print(f"  [{i:>2}] r{nearest.road_id}/l{nearest.lane_id} -> "
                      f"r{pick.road_id}/l{pick.lane_id}  (moved {dist(new, loc):.2f} m)")
        chosen.append(new)
    return chosen, moves


def report(grp, locs, label):
    drawn = planned = 0.0
    problems = []
    for i in range(len(locs) - 1):
        d = dist(locs[i], locs[i + 1])
        p = route_len(grp, locs[i], locs[i + 1])
        if math.isinf(p):
            problems.append(f"{i}->{i+1}: no legal path")
            continue
        drawn += d
        planned += p
        if p > d * 1.8 + 5 or (p < 0.1 and d > 1.0):
            problems.append(f"{i}->{i+1}: drew {d:.1f} m, planner {p:.1f} m")
    ratio = planned / drawn if drawn else float("nan")
    print(f"  {label:<7} drawn {drawn:>7.1f} m | leaderboard route {planned:>7.1f} m "
          f"| ratio {ratio:>5.2f}x | problem legs {len(problems)}")
    for pr in problems:
        print(f"            {pr}")
    return ratio, len(problems)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("routes", nargs="+", type=Path)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--keep-junction-keypoints", action="store_true",
                    help="skip pass 1; re-snap only")
    ap.add_argument("--radius", type=float, default=RADIUS)
    ap.add_argument("--no-backup", action="store_true")
    ap.add_argument("--xodr", default=XODR)
    args = ap.parse_args()

    wmap = carla.Map("map", open(args.xodr).read())
    grp = GlobalRoutePlanner(wmap, HOP)
    samples = lane_samples(wmap)

    for path in args.routes:
        print(f"\n=== {path} ===")
        tree = ET.parse(path)
        root = tree.getroot()
        if root.find(".//waypoints") is None:
            sys.exit(f"{path}: leaderboard-1.0 format — run tools/lb1_to_lb2_routes.py first")

        touched = 0
        for route in root.iter("route"):
            holder = route.find("waypoints")
            elems = list(holder.iter("position"))
            locs = [carla.Location(x=float(e.attrib["x"]), y=float(e.attrib["y"]),
                                   z=float(e.attrib["z"])) for e in elems]
            report(grp, locs, "before")

            kept = locs
            if not args.keep_junction_keypoints:
                kept = [l for i, l in enumerate(locs) if i in (0, len(locs) - 1)
                        or not wmap.get_waypoint(
                            l, project_to_road=True,
                            lane_type=carla.LaneType.Driving).is_junction]
                if len(kept) != len(locs):
                    print(f"  dropped {len(locs) - len(kept)} keypoint(s) inside junctions "
                          f"({len(locs)} -> {len(kept)})")
            if len(kept) < 2:
                print("  too few keypoints left — keeping the original")
                kept = locs

            chosen, moves = choose(grp, samples, kept, args.radius)
            report(grp, chosen, "after")

            if not args.check and (moves or len(chosen) != len(locs)):
                for e in elems:
                    holder.remove(e)
                for loc in chosen:
                    ET.SubElement(holder, "position", x=f"{loc.x:.3f}",
                                  y=f"{loc.y:.3f}", z=f"{loc.z:.3f}")
                touched += max(len(moves), 1)

        if args.check:
            print(f"{path}: check only, nothing written")
        elif touched:
            if not args.no_backup:
                shutil.copy2(path, path.with_suffix(path.suffix + ".pre-lanefix"))
            ET.indent(root, space="   ")
            tree.write(path, encoding="utf-8", xml_declaration=True)
            print(f"{path}: {touched} keypoint(s) re-snapped")
        else:
            print(f"{path}: no change needed")


if __name__ == "__main__":
    main()
