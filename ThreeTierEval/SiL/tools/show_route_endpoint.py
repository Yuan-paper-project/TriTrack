#!/usr/bin/env python3
"""Draw a route's end point (and optionally its start) into a *running* CARLA.

Attaches to a server that is already up — typically one the evaluator launched —
purely to add debug geometry so you can see where the route finishes while you
watch the run.

    python tools/show_route_endpoint.py --route-id 2
    python tools/show_route_endpoint.py --route-id 2 --start --spectator

**Passive by design.** It reads the world and calls `world.debug.draw_*`, and
does nothing else: no `world.tick()`, no `apply_settings()`, no `load_world()`.
That matters because the evaluator drives the server in synchronous mode, and a
second client that ticks or re-applies settings steals the tick handshake — the
documented way to wedge a run on this box.

One caveat worth knowing: CARLA renders debug shapes into RGB sensors, not just
the spectator view. Harmless for `baselines/npc_agent.py`, which drives off the
map rather than its camera, but do not use this during a run whose *camera-based
policy output* you intend to interpret — a drawn route bloomed across SimLingo's
input frame and it started describing the painted scene.
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tritrack import config  # noqa: E402

config.ensure_sys_path()

import carla  # noqa: E402


def route_endpoints(routes: Path, route_id: str):
    """Return (start, end) as carla.Location from the route XML."""
    for route in ET.parse(routes).iter("route"):
        if route.get("id") != route_id:
            continue
        pos = route.find("waypoints").findall("position")
        if not pos:
            raise SystemExit(f"route {route_id} has no <position> waypoints")

        def loc(p):
            return carla.Location(x=float(p.get("x")), y=float(p.get("y")),
                                  z=float(p.get("z")))

        return loc(pos[0]), loc(pos[-1]), route.get("town")
    raise SystemExit(f"route id {route_id} not found in {routes}")


def snap_to_road(world, location):
    """The XML stores z=0; lift the marker to the actual road surface."""
    wp = world.get_map().get_waypoint(location, project_to_road=True)
    return wp.transform.location if wp is not None else location


def draw_marker(world, location, label, color, height, life_time):
    base = carla.Location(x=location.x, y=location.y, z=location.z + 0.2)
    top = carla.Location(x=base.x, y=base.y, z=base.z + height)

    # A pillar is what actually reads at distance; the point alone vanishes.
    world.debug.draw_line(base, top, thickness=0.25, color=color,
                          life_time=life_time)
    world.debug.draw_point(base, size=0.35, color=color, life_time=life_time)
    world.debug.draw_string(carla.Location(x=top.x, y=top.y, z=top.z + 0.6),
                            label, draw_shadow=True, color=color,
                            life_time=life_time if life_time else 1e6)
    # A ring at the base marks the spot on the ground plane itself.
    import math
    r, seg = 2.0, 24
    ring = [carla.Location(x=base.x + r * math.cos(2 * math.pi * i / seg),
                           y=base.y + r * math.sin(2 * math.pi * i / seg),
                           z=base.z)
            for i in range(seg + 1)]
    for a, b in zip(ring, ring[1:]):
        world.debug.draw_line(a, b, thickness=0.12, color=color,
                              life_time=life_time)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--routes", default=str(config.ROUTES_DIR / "cs3_routes.xml"))
    ap.add_argument("--route-id", default="2")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2500)
    ap.add_argument("--height", type=float, default=8.0,
                    help="pillar height in metres")
    ap.add_argument("--life-time", type=float, default=0.0,
                    help="seconds; 0 = persist until the world reloads")
    ap.add_argument("--start", action="store_true", help="also mark the start")
    ap.add_argument("--spectator", action="store_true",
                    help="move the spectator camera to look at the end point")
    args = ap.parse_args()

    routes = Path(args.routes).resolve()
    start, end, town = route_endpoints(routes, args.route_id)

    client = carla.Client(args.host, args.port)
    client.set_timeout(20.0)
    world = client.get_world()
    loaded = world.get_map().name.split("/")[-1]
    print(f"[endpoint] connected to {args.host}:{args.port}, map '{loaded}'")
    if town and town.split("/")[-1] != loaded:
        print(f"[endpoint] warning: route targets '{town}' but the server has "
              f"'{loaded}' — is the route still loading?")

    end_on_road = snap_to_road(world, end)
    draw_marker(world, end_on_road, "GOAL", carla.Color(255, 0, 255),
                args.height, args.life_time)
    print(f"[endpoint] GOAL drawn at ({end_on_road.x:.2f}, {end_on_road.y:.2f}, "
          f"{end_on_road.z:.2f})  [xml z={end.z:.2f}]")

    if args.start:
        start_on_road = snap_to_road(world, start)
        draw_marker(world, start_on_road, "START", carla.Color(0, 255, 255),
                    args.height, args.life_time)
        print(f"[endpoint] START drawn at ({start_on_road.x:.2f}, "
              f"{start_on_road.y:.2f}, {start_on_road.z:.2f})")

    if args.spectator:
        spec = world.get_spectator()
        spec.set_transform(carla.Transform(
            carla.Location(x=end_on_road.x, y=end_on_road.y,
                           z=end_on_road.z + 25.0),
            carla.Rotation(pitch=-60.0)))
        print("[endpoint] spectator moved above the goal")

    return 0


if __name__ == "__main__":
    sys.exit(main())
