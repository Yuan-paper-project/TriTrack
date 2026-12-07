#!/usr/bin/env python3
"""Draw every route's start / end / scenario-trigger into the CARLA viewport.

A read-only sidecar, like ``tools/record_run.py``: it never calls ``tick()``, so
it does not advance the world or change what is being evaluated.  Run it in a
second terminal while an eval is going and the markers appear in the CarlaUE4
window.

    python tools/draw_scenario_points.py --routes routes/cs3_bench100.xml

    green  "R<id> START"    first waypoint of the route
    red    "R<id> END"      last waypoint
    orange "<ScenarioType>" the scenario's trigger point, with a yaw arrow

The leaderboard reloads the world between routes and debug drawings do not
survive that, so the markers are redrawn on a timer.

**Load note.** Each marker is an RPC.  Drawing all 100 routes is ~400 calls per
refresh, which is real traffic against a server we are already investigating for
a tick-handshake stall -- so the default refresh is deliberately slow, and
``--subset`` limits drawing to the routes actually being run.  Use
``--subset 0-24`` to match a chunk.
"""

from __future__ import annotations

import argparse
import time
import xml.etree.ElementTree as ET

from tritrack import config

config.ensure_sys_path()
import carla  # noqa: E402

GREEN = carla.Color(0, 220, 0)
RED = carla.Color(220, 0, 0)
ORANGE = carla.Color(255, 150, 0)


def parse_subset(spec: str, available: list[int]) -> set[int]:
    if not spec:
        return set(available)
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-")
            out.update(range(int(lo), int(hi) + 1))
        elif part:
            out.add(int(part))
    return out & set(available)


def load_routes(path: str) -> list[dict]:
    routes = []
    for r in ET.parse(path).iter("route"):
        wps = r.find("waypoints")
        if wps is None or len(wps) < 2:
            continue
        def loc(node, dz=0.0):
            return carla.Location(x=float(node.get("x")), y=float(node.get("y")),
                                  z=float(node.get("z") or 0.0) + dz)
        scenarios = []
        for s in r.findall(".//scenario"):
            tp = s.find("trigger_point")
            if tp is None:
                continue
            scenarios.append({"type": s.get("type"), "loc": loc(tp),
                              "yaw": float(tp.get("yaw") or 0.0)})
        routes.append({"id": int(r.get("id")), "start": loc(wps[0]),
                       "end": loc(wps[-1]), "scenarios": scenarios})
    return routes


def draw(world, routes, life: float, height: float) -> None:
    dbg = world.debug
    up = carla.Location(z=height)
    for r in routes:
        s, e = r["start"] + up, r["end"] + up
        dbg.draw_point(s, size=0.25, color=GREEN, life_time=life)
        dbg.draw_string(s + carla.Location(z=0.6), f"R{r['id']} START",
                        color=GREEN, life_time=life, draw_shadow=False)
        dbg.draw_point(e, size=0.25, color=RED, life_time=life)
        dbg.draw_string(e + carla.Location(z=0.6), f"R{r['id']} END",
                        color=RED, life_time=life, draw_shadow=False)
        for sc in r["scenarios"]:
            t = sc["loc"] + up
            dbg.draw_point(t, size=0.2, color=ORANGE, life_time=life)
            dbg.draw_string(t + carla.Location(z=0.9), sc["type"],
                            color=ORANGE, life_time=life, draw_shadow=False)
            # a short arrow showing which way the trigger faces
            import math
            rad = math.radians(sc["yaw"])
            tip = t + carla.Location(x=3.0 * math.cos(rad), y=3.0 * math.sin(rad))
            dbg.draw_arrow(t, tip, thickness=0.08, arrow_size=0.25,
                           color=ORANGE, life_time=life)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--routes", default="routes/cs3_bench100.xml")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=2500)
    p.add_argument("--subset", default="", help="e.g. '0-24' or '3,7'; default all")
    p.add_argument("--refresh", type=float, default=8.0,
                   help="seconds between redraws (markers do not survive a world reload)")
    p.add_argument("--height", type=float, default=0.5, help="metres above the road")
    p.add_argument("--once", action="store_true", help="draw a single pass and exit")
    args = p.parse_args()

    routes = load_routes(args.routes)
    wanted = parse_subset(args.subset, [r["id"] for r in routes])
    routes = [r for r in routes if r["id"] in wanted]
    if not routes:
        p.error("no routes selected")

    client = carla.Client(args.host, args.port)
    client.set_timeout(20.0)
    world = client.get_world()
    n_sc = sum(len(r["scenarios"]) for r in routes)
    print(f"drawing {len(routes)} route(s), {n_sc} scenario trigger(s) "
          f"on {world.get_map().name.split('/')[-1]} @ {args.host}:{args.port}",
          flush=True)

    life = args.refresh * 1.6
    while True:
        try:
            draw(world, routes, life, args.height)
        except RuntimeError as exc:
            # world reloads between routes; reconnect and carry on
            print(f"[redraw] {exc}", flush=True)
            try:
                world = client.get_world()
            except RuntimeError:
                pass
        if args.once:
            return 0
        time.sleep(args.refresh)


if __name__ == "__main__":
    raise SystemExit(main())
