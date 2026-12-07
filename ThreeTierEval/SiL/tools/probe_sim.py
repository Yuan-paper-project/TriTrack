#!/usr/bin/env python3
"""Probe the map in a *live* simulator — the checks that need a running CARLA.

`validate_setup.py` answers everything the OpenDRIVE knows. This answers the
rest: can a vehicle actually spawn on the route, does it drive, and are the
traffic lights that CARLA generated from the `<signal>` records sane?

    python tools/probe_sim.py                                  # start a server, probe, exit
    python tools/probe_sim.py --routes routes/tritrack_devtest.xml --drive
    python tools/probe_sim.py --port 2000 --no-launch          # use a server that is already up
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tritrack import config  # noqa: E402

config.ensure_sys_path()

import carla  # noqa: E402

from tritrack import routegen  # noqa: E402


def launch_server(port: int, gpu_rank: int = 0):
    cmd = (f"{config.CARLA_ROOT / 'CarlaUE4.sh'} -nosound -carla-rpc-port={port} "
           f"-graphicsadapter={gpu_rank}")
    print(f"launching: {cmd}")
    proc = subprocess.Popen(cmd, shell=True, preexec_fn=os.setsid)
    time.sleep(25)
    return proc


def connect(host: str, port: int, timeout: float = 60.0):
    for attempt in range(20):
        try:
            client = carla.Client(host, port)
            client.set_timeout(timeout)
            client.get_server_version()
            return client
        except Exception:  # noqa: BLE001
            time.sleep(3)
    raise SystemExit(f"could not connect to CARLA at {host}:{port}")


def probe_traffic_lights(world) -> None:
    lights = list(world.get_actors().filter("traffic.traffic_light*"))
    signs = list(world.get_actors().filter("traffic.speed_limit*")) \
        + list(world.get_actors().filter("traffic.stop")) \
        + list(world.get_actors().filter("traffic.yield"))
    print(f"\n--- traffic control ---")
    print(f"traffic lights spawned : {len(lights)}")
    print(f"traffic signs spawned  : {len(signs)}")
    if not lights:
        print("no traffic lights — nothing to check")
        return

    # NB: do NOT call light.get_group_traffic_lights() here. On this map it
    # segfaults the 0.9.15 server (the RoadRunner-exported signals are not all
    # attached to a junction group). Everything below is a plain attribute read.
    for light in lights:
        loc = light.get_transform().location
        print(f"  light {light.id:5d}  pole {light.get_pole_index()}  "
              f"state {str(light.get_state()):6s}  "
              f"green={light.get_green_time():.0f}s "
              f"yellow={light.get_yellow_time():.0f}s "
              f"red={light.get_red_time():.0f}s  "
              f"@ ({loc.x:.1f}, {loc.y:.1f})")
    if all(str(l.get_state()) == "Red" for l in lights):
        print("  ! every light is red at t=0; check below that they cycle — "
              "lights that never turn green deadlock any agent that obeys them")


def probe_route(world, cmap, route, drive: bool, ticks: int,
                tm_port: int = 8010) -> None:
    print(f"\n--- route {route.id} ---")
    start = carla.Location(x=route.keypoints[0][0], y=route.keypoints[0][1],
                           z=route.keypoints[0][2])
    wp = cmap.get_waypoint(start, project_to_road=True,
                           lane_type=carla.LaneType.Driving)
    print(f"first keypoint {start} -> road {wp.road_id} lane {wp.lane_id}, "
          f"surface z={wp.transform.location.z:.2f}")

    blueprint = world.get_blueprint_library().find("vehicle.lincoln.mkz_2020")
    blueprint.set_attribute("role_name", "hero")
    spawn = carla.Transform(wp.transform.location + carla.Location(z=0.5),
                            wp.transform.rotation)
    vehicle = world.try_spawn_actor(blueprint, spawn)
    if vehicle is None:
        print("  ! could not spawn the ego at the route start (blocked geometry?)")
        return
    print(f"  ego spawned (id {vehicle.id})")

    try:
        for _ in range(20):
            world.tick()
        rest = vehicle.get_location()
        print(f"  settled at z={rest.z:.2f} "
              f"(dropped {spawn.location.z - rest.z:.2f} m)")

        light = vehicle.get_traffic_light()
        if light is not None:
            print(f"  at spawn the ego is controlled by traffic light {light.id} "
                  f"in state {vehicle.get_traffic_light_state()}")

        if not drive:
            return

        try:
            vehicle.set_autopilot(True, tm_port)
        except Exception as exc:  # noqa: BLE001
            print(f"  ! autopilot unavailable: {exc}")
            return

        origin = vehicle.get_location()
        stuck_at = None
        for tick in range(ticks):
            world.tick()
            loc = vehicle.get_location()
            speed = vehicle.get_velocity().length()
            if tick % 50 == 0:
                light_state = vehicle.get_traffic_light_state()
                print(f"  t={tick:4d}  moved {origin.distance(loc):6.1f} m  "
                      f"speed {speed * 3.6:5.1f} km/h  light={light_state}")
            if speed < 0.1 and tick > 50 and stuck_at is None:
                stuck_at = (tick, vehicle.get_traffic_light_state(), loc)
        moved = origin.distance(vehicle.get_location())
        print(f"  autopilot drove {moved:.1f} m in {ticks} ticks")
        if moved < 5.0:
            print("  ! the vehicle barely moved — check the light state above and "
                  "whether the lane ahead is obstructed")
    finally:
        vehicle.destroy()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--map", default=None)
    p.add_argument("--routes", default=None, help="probe the routes in this file")
    p.add_argument("--route-id", default=None)
    p.add_argument("--drive", action="store_true",
                   help="also let the traffic manager drive from the route start")
    p.add_argument("--ticks", type=int, default=400)
    p.add_argument("--host", default="localhost")
    # 2500, not 2000/2010/3000 — those are other users' processes on this box.
    p.add_argument("--port", type=int, default=2500)
    p.add_argument("--tm-port", type=int, default=8010)
    p.add_argument("--gpu-rank", type=int, default=0)
    p.add_argument("--no-launch", action="store_true",
                   help="connect to a server that is already running")
    args = p.parse_args()

    map_spec = config.get_map(args.map)
    server = None
    if not args.no_launch:
        server = launch_server(args.port, args.gpu_rank)

    try:
        client = connect(args.host, args.port)
        print(f"connected: client {client.get_client_version()} / "
              f"server {client.get_server_version()}")

        world = client.load_world(map_spec.ue_path)
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        world.apply_settings(settings)
        world.reset_all_traffic_lights()
        # The traffic manager must be synchronous too, or autopilot never ticks.
        traffic_manager = client.get_trafficmanager(args.tm_port)
        traffic_manager.set_synchronous_mode(True)
        for _ in range(10):
            world.tick()

        loaded = world.get_map()
        print(f"loaded map: {loaded.name}")
        print(f"recommended spawn points: {len(loaded.get_spawn_points())}")
        probe_traffic_lights(world)

        if args.routes:
            cmap = loaded
            routes = routegen.read_routes_xml(args.routes)
            if args.route_id is not None:
                routes = [r for r in routes if str(r.id) == str(args.route_id)]
            for route in routes:
                probe_route(world, cmap, route, args.drive, args.ticks,
                            tm_port=args.tm_port)

        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)
    finally:
        if server is not None:
            os.killpg(os.getpgid(server.pid), signal.SIGKILL)
    return 0


if __name__ == "__main__":
    sys.exit(main())
