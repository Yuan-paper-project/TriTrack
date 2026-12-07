#!/usr/bin/env python3
"""Inspect the digital-twin map and the routes on it — offline, no simulator.

    # what is on this map
    python tools/inspect_map.py

    # poses along a route, for picking scenario trigger points
    python tools/inspect_map.py --route-points --routes routes/tritrack_routes.xml --route-id 0

    # snap an approximate (x, y) onto a route -> a legal trigger_point
    python tools/inspect_map.py --snap 16.5,16.0 --routes routes/tritrack_routes.xml --route-id 0

    # top-down figure of the road network with the routes drawn on it
    python tools/inspect_map.py --plot results/map.png --routes routes/tritrack_routes.xml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tritrack import config  # noqa: E402

config.ensure_sys_path()

from tritrack import routegen  # noqa: E402


def cmd_summary(cmap, map_spec) -> None:
    s = routegen.map_summary(cmap)
    print(f"map            {map_spec.name}")
    print(f"ue path        {map_spec.ue_path}")
    print(f"xodr           {map_spec.xodr}")
    print(f"roads          {len(s['roads'])}  {s['roads']}")
    print(f"junctions      {len(s['junctions'])}  {s['junctions']}")
    print(f"topology edges {s['topology_edges']}")
    print(f"waypoints @2m  {s['waypoints']}")
    print(f"extent         x {s['extent_x']}   y {s['extent_y']}")
    print(f"lane width     {s['lane_width_mean']} m (mean, driving lanes)")
    print(f"spawn points   {s['recommended_spawn_points']}"
          + ("   <- none; ego still spawns at the route start"
             if s["recommended_spawn_points"] == 0 else ""))
    if map_spec.notes:
        print(f"notes          {map_spec.notes}")


def _load_route(routes_path, route_id):
    routes = routegen.read_routes_xml(routes_path)
    if route_id is None:
        return routes[0]
    for r in routes:
        if str(r.id) == str(route_id):
            return r
    raise SystemExit(f"route id '{route_id}' not in {routes_path} "
                     f"(have {[r.id for r in routes]})")


def cmd_route_points(cmap, routes_path, route_id, every) -> None:
    route = _load_route(routes_path, route_id)
    print(f"route {route.id} on {route.town} — poses every {every} m")
    print(f"{'s [m]':>8}  {'x':>9} {'y':>9} {'z':>7} {'yaw':>8}   trigger_point snippet")
    for x, y, z, yaw, s in routegen.route_progress_points(cmap, route, every=every):
        snippet = f'<trigger_point x="{x}" y="{y}" z="{z}" yaw="{yaw}" />'
        print(f"{s:8.1f}  {x:9.2f} {y:9.2f} {z:7.2f} {yaw:8.2f}   {snippet}")


def cmd_snap(cmap, routes_path, route_id, xy) -> None:
    route = _load_route(routes_path, route_id)
    x, y = (float(v) for v in xy.split(","))
    sx, sy, sz, syaw = routegen.snap_trigger_to_route(cmap, route, x, y)
    print(f"({x}, {y}) snapped onto route {route.id}:")
    print(f'   <trigger_point x="{sx}" y="{sy}" z="{sz}" yaw="{syaw}" />')


def cmd_plot(cmap, out, routes_path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 8))

    road_x, road_y, junc_x, junc_y = [], [], [], []
    for wp in cmap.generate_waypoints(0.5):
        loc = wp.transform.location
        if wp.is_junction:
            junc_x.append(loc.x)
            junc_y.append(-loc.y)
        else:
            road_x.append(loc.x)
            road_y.append(-loc.y)
    ax.plot(road_x, road_y, ".", ms=1.5, color="#9a9a9a", zorder=1,
            label="lane centres")
    ax.plot(junc_x, junc_y, ".", ms=1.5, color="#d08b8b", zorder=2,
            label="junctions")

    if routes_path and Path(routes_path).is_file():
        planner = routegen.get_planner(cmap)
        import carla
        colors = plt.cm.tab10.colors
        for i, route in enumerate(routegen.read_routes_xml(routes_path)):
            locs = [carla.Location(x=a, y=b, z=c) for a, b, c in route.keypoints]
            xs, ys = [], []
            dense = []
            for a, b in zip(locs, locs[1:]):
                leg = routegen.plan_route(planner, a, b)
                dense.extend(leg if not dense else leg[1:])
            for w, _ in dense:
                xs.append(w.transform.location.x)
                ys.append(-w.transform.location.y)
            ax.plot(xs, ys, "-", lw=2, color=colors[i % len(colors)],
                    label=f"route {route.id}", zorder=3)
            if xs:
                ax.plot(xs[0], ys[0], "o", color=colors[i % len(colors)], ms=7, zorder=4)
                ax.plot(xs[-1], ys[-1], "s", color=colors[i % len(colors)], ms=7, zorder=4)
            for spec in route.scenarios:
                sx, sy = spec.trigger_point[0], -spec.trigger_point[1]
                ax.plot(sx, sy, "*", color="black", ms=13, zorder=5)
                ax.annotate(spec.name, (sx, sy), fontsize=7,
                            xytext=(4, 4), textcoords="offset points")
        ax.legend(fontsize=8, loc="best")

    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("-y [m]  (CARLA y is flipped for display)")
    ax.set_title(f"{cmap.name} — road network"
                 + (f" and {Path(routes_path).name}" if routes_path else ""))
    ax.grid(alpha=0.3)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--map", default=None)
    p.add_argument("--routes", default=None)
    p.add_argument("--route-id", default=None)
    p.add_argument("--route-points", action="store_true")
    p.add_argument("--every", type=float, default=20.0)
    p.add_argument("--snap", default=None, metavar="X,Y")
    p.add_argument("--plot", default=None, metavar="OUT.png")
    args = p.parse_args()

    map_spec = config.get_map(args.map)
    cmap = map_spec.offline_map()

    did_something = False
    if args.route_points:
        if not args.routes:
            p.error("--route-points needs --routes")
        cmd_route_points(cmap, args.routes, args.route_id, args.every)
        did_something = True
    if args.snap:
        if not args.routes:
            p.error("--snap needs --routes")
        cmd_snap(cmap, args.routes, args.route_id, args.snap)
        did_something = True
    if args.plot:
        cmd_plot(cmap, args.plot, args.routes)
        did_something = True
    if not did_something:
        cmd_summary(cmap, map_spec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
