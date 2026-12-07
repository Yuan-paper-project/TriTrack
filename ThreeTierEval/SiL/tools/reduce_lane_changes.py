#!/usr/bin/env python3
"""Move route keypoints so the leaderboard's planner stops inserting needless lane changes.

``GlobalRoutePlanner`` gives lane-change edges **zero cost**
(``_lane_change_link``), so whenever a keypoint sits one lane over from where
the previous leg arrives, the planned route switches lanes -- and always at the
very start of a road segment, because that is the only place a lane-change edge
leaves from. On complete_scene_3 that produces command sequences a
Bench2Drive-trained policy has barely seen:

* back-to-back changes -- route 1 goes LEFT then RIGHT within 8 m, because its
  scenario trigger sits one lane over from the lane the junction delivers into;
* changes that start right after a junction exit, so the command flips from
  LEFT to CHANGELANERIGHT while the car is still finishing the turn
  (routes 0/8/38/39).

``tools/fix_route_lanes.py`` cannot see this: it scores candidate lanes by
route length, and a lane change costs nothing.

For each lane change this tries, around it:

* moving a keypoint onto an adjacent same-direction lane of the same road (same s);
* dropping a non-terminal keypoint;
* with ``--move-triggers``: moving a scenario trigger the same way, so the
  trigger sits in the lane the route actually drives. Triggers never move into
  a junction, and every move is printed -- it changes the benchmark definition.

An edit is kept only if it lowers (lane changes, lane changes starting within
``--junction-gap`` m of a junction exit), every leg still plans, every scenario
trigger stays within the leaderboard's 2 m / 10 deg of the route (the same test
as ``tools/validate_setup.py``), and the route grows by at most
``--max-growth``. Lane changes a turn genuinely needs are left in place, but
may be pushed further from the junction.

    python3 tools/reduce_lane_changes.py routes/cs3_bench100.xml --check
    python3 tools/reduce_lane_changes.py routes/cs3_bench100.xml --move-triggers \\
        --out routes/cs3_bench100_lcfix.xml

The input file is never modified. Run tools/validate_setup.py on the output.
"""

from __future__ import annotations

import argparse
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tritrack import config, routegen  # noqa: E402

config.ensure_sys_path()

import carla  # noqa: E402
from agents.navigation.local_planner import RoadOption  # noqa: E402

LANE_CHANGES = (RoadOption.CHANGELANELEFT, RoadOption.CHANGELANERIGHT)
TRIGGER_DIST = 2.0      # validate_setup.py / leaderboard scenario filter
TRIGGER_YAW = 10.0
TRIGGER_REACH = 20.0    # only triggers this close to a lane change are candidates


def plan(planner, locs):
    """Per-leg plans, or None if any leg has no drivable path."""
    legs = []
    for a, b in zip(locs, locs[1:]):
        leg = routegen.plan_route(planner, a, b)
        if not leg:
            return None
        legs.append(leg)
    return legs


def dense(legs):
    out = []
    for leg in legs:
        out.extend(leg if not out else leg[1:])
    return out


def lane_changes(legs):
    """[(leg index, option, location, metres since the last junction)].

    The planner emits each lane change as a pair of entries; the first is
    where the change starts. Legs are walked whole (not de-duplicated) so a
    change at the very start of a leg is not lost.
    """
    found, prev, since = [], None, math.inf
    for i, leg in enumerate(legs):
        k = 0
        while k < len(leg):
            w, o = leg[k]
            if prev is not None:
                since += w.transform.location.distance(prev.transform.location)
            if w.is_junction:
                since = 0.0
            if o in LANE_CHANGES:
                found.append((i, o, w.transform.location, since))
                if k + 1 < len(leg):
                    prev = leg[k + 1][0]
                    since += leg[k + 1][0].transform.location.distance(w.transform.location)
                k += 2
                continue
            prev = w
            k += 1
    return found


def triggers_ok(triggers, path):
    for x, y, _, yaw in triggers:
        best, best_d = None, 1e9
        for w, _ in path:
            d = math.hypot(w.transform.location.x - x, w.transform.location.y - y)
            if d < best_d:
                best, best_d = w, d
        dyaw = abs((yaw - best.transform.rotation.yaw + 180) % 360 - 180)
        if best_d >= TRIGGER_DIST or dyaw >= TRIGGER_YAW:
            return False
    return True


def neighbours(cmap, loc):
    """Same-road, same-direction driving lanes up to two over, at the same s."""
    wp = cmap.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
    if wp is None or wp.is_junction:
        return []
    out = []
    for step in ("get_left_lane", "get_right_lane"):
        w = wp
        for _ in range(2):
            w = getattr(w, step)()
            if (w is None or w.lane_type != carla.LaneType.Driving
                    or w.road_id != wp.road_id or (w.lane_id > 0) != (wp.lane_id > 0)):
                break
            out.append(w)
    return out


class Scorer:
    def __init__(self, cmap, planner, junction_gap, max_len):
        self.cmap, self.planner = cmap, planner
        self.gap, self.max_len = junction_gap, max_len

    def __call__(self, locs, triggers):
        """(key, legs) or None. Lower key is better."""
        legs = plan(self.planner, locs)
        if legs is None:
            return None
        path = dense(legs)
        length = routegen.route_length(path)
        if length > self.max_len or not triggers_ok(triggers, path):
            return None
        lcs = lane_changes(legs)
        near = sum(1 for *_, since in lcs if since < self.gap)
        return (len(lcs), near, length), legs


def fix_route(cmap, planner, route, args, max_rounds=10):
    locs = [carla.Location(x=x, y=y, z=z) for x, y, z in route.keypoints]
    triggers = [tuple(s.trigger_point) for s in route.scenarios]
    legs = plan(planner, locs)
    if legs is None:
        return None
    base_len = routegen.route_length(dense(legs))
    score = Scorer(cmap, planner, args.junction_gap, base_len * (1 + args.max_growth))
    cur = score(locs, triggers)
    if cur is None:                       # input already violates a trigger
        return None
    start_key, edits = cur[0], []

    for _ in range(max_rounds):
        key, legs = cur
        if key[0] == 0:
            break
        lcs = lane_changes(legs)
        trials = []
        for leg_i in sorted({i for i, *_ in lcs}):
            for j in range(max(0, leg_i - 1), min(len(locs), leg_i + 3)):
                for w in neighbours(cmap, locs[j]):
                    t = list(locs)
                    loc = w.transform.location
                    t[j] = carla.Location(x=loc.x, y=loc.y, z=locs[j].z)
                    trials.append((t, triggers, ("keypoint moved", j, locs[j], loc)))
                if 0 < j < len(locs) - 1:
                    t = locs[:j] + locs[j + 1:]
                    trials.append((t, triggers, ("keypoint dropped", j, locs[j], None)))
        # Pin the lane: a keypoint in the lane the car is in before a change, at
        # the spot the change lands. Because a change is free, the planner also
        # takes pointless left-then-right detours (route 1); a keypoint the
        # detour would have to leave forbids them.
        inserts = []
        for leg_i, _, _, _ in lcs:
            for k, (w, o) in enumerate(legs[leg_i][:-1]):
                if o not in LANE_CHANGES:
                    continue
                landed = legs[leg_i][k + 1][0]
                for n in neighbours(cmap, landed.transform.location):
                    if n.lane_id == w.lane_id or n.road_id == w.road_id:
                        loc = n.transform.location
                        t = locs[:leg_i + 1] + [carla.Location(x=loc.x, y=loc.y, z=locs[leg_i].z)] \
                            + locs[leg_i + 1:]
                        inserts.append((t, ("keypoint inserted", leg_i + 1, loc, None)))
        trials += [(t, triggers, edit) for t, edit in inserts]

        trigger_moves = []
        if args.move_triggers:
            for ti, (x, y, z, yaw) in enumerate(triggers):
                tl = carla.Location(x=x, y=y, z=z)
                if min(loc.distance(tl) for *_, loc, _ in lcs) > TRIGGER_REACH:
                    continue
                for w in neighbours(cmap, tl):
                    loc = w.transform.location
                    proj = cmap.get_waypoint(loc, project_to_road=True)
                    if proj is None or proj.is_junction:
                        continue
                    nt = list(triggers)
                    nt[ti] = (round(loc.x, 2), round(loc.y, 2), z,
                              round(w.transform.rotation.yaw, 2))
                    trigger_moves.append((nt, ("trigger moved", ti, tl, loc)))
            trials += [(locs, nt, edit) for nt, edit in trigger_moves]
            # A trigger in the "wrong" lane and the detour it causes have to be
            # fixed together: either edit alone still fails a check.
            trials += [(t, nt, (e1, e2)) for t, e1 in inserts for nt, e2 in trigger_moves]

        best = None
        for t_locs, t_trig, edit in trials:
            res = score(t_locs, t_trig)
            if res is None or res[0][:2] >= key[:2]:
                continue
            if best is None or res[0] < best[0][0]:
                best = (res, t_locs, t_trig, edit)
        if best is None:
            break
        cur, locs, triggers, edit = best
        edits.extend(edit if isinstance(edit[0], tuple) else [edit])

    return locs, triggers, start_key, cur[0], edits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("routes", type=Path)
    ap.add_argument("--out", type=Path, help="write here (the input is never modified)")
    ap.add_argument("--check", action="store_true", help="report only")
    ap.add_argument("--move-triggers", action="store_true",
                    help="also move scenario triggers into the lane the route drives")
    ap.add_argument("--max-growth", type=float, default=0.15,
                    help="max relative route-length increase per route (default 0.15)")
    ap.add_argument("--junction-gap", type=float, default=10.0,
                    help="a lane change starting closer than this to a junction exit "
                         "counts as 'near' (default 10 m)")
    ap.add_argument("--routes-subset", default="", help="comma-separated route ids")
    args = ap.parse_args()
    if not args.check and not args.out:
        ap.error("give --out or --check")

    cmap = routegen.load_offline_map()
    planner = routegen.get_planner(cmap)
    wanted = {s.strip() for s in args.routes_subset.split(",") if s.strip()}

    tree = ET.parse(args.routes)
    by_id = {r.attrib["id"]: r for r in tree.getroot().iter("route")}
    tot = [0, 0, 0, 0]
    changed = 0
    for route in routegen.read_routes_xml(args.routes):
        rid = str(route.id)
        if wanted and rid not in wanted:
            continue
        res = fix_route(cmap, planner, route, args)
        if res is None:
            print(f"route {rid}: does not plan or already fails a trigger check, skipped")
            continue
        locs, triggers, before, after, edits = res
        tot[0] += before[0]; tot[1] += before[1]; tot[2] += after[0]; tot[3] += after[1]
        if not edits:
            if before[0]:
                print(f"route {rid}: {before[0]} lane change(s) ({before[1]} near a "
                      f"junction exit), none removable")
            continue
        changed += 1
        print(f"route {rid}: lane changes {before[0]} -> {after[0]}, "
              f"near a junction exit {before[1]} -> {after[1]}, "
              f"length {before[2]:.0f} -> {after[2]:.0f} m")
        for kind, idx, old, new in edits:
            tail = f" -> ({new.x:.2f},{new.y:.2f})" if new is not None else ""
            print(f"    {kind} {idx}: ({old.x:.2f},{old.y:.2f}){tail}")

        elem = by_id[rid]
        holder = elem.find("waypoints")
        for e in list(holder):
            holder.remove(e)
        for loc in locs:
            ET.SubElement(holder, "position", x=f"{loc.x:.3f}", y=f"{loc.y:.3f}",
                          z=f"{loc.z:.1f}")
        for tp, (x, y, z, yaw) in zip(elem.iter("trigger_point"), triggers):
            tp.set("x", str(x)); tp.set("y", str(y)); tp.set("z", str(z)); tp.set("yaw", str(yaw))

    print(f"\nlane changes over all routes: {tot[0]} -> {tot[2]}; "
          f"starting within {args.junction_gap:g} m of a junction exit: {tot[1]} -> {tot[3]} "
          f"({changed} route(s) edited)")
    if args.out and not args.check:
        ET.indent(tree.getroot(), space="   ")
        tree.write(args.out, encoding="utf-8", xml_declaration=True)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
