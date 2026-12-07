#!/usr/bin/env python3
"""Record one video per route while an evaluation runs — a sidecar, not a hook.

Run this alongside ``run_eval.sh``/``run_simlingo.sh``. It connects to the same
CARLA server as a second client, waits for the leaderboard's hero vehicle to
appear, attaches a chase camera to it, and writes the frames out. When the hero
disappears (route over) the frames are encoded to an mp4 and it waits for the
next route.

    # terminal 1
    baselines/run_simlingo.sh --routes routes/cs3_routes.xml --run-id simlingo_v1
    # terminal 2
    python tools/record_run.py --run-id simlingo_v1 --routes routes/cs3_routes.xml

Videos land in ``results/video/<run-id>/``.

Why a sidecar and not an extra sensor on the agent: the agent's ``sensors()``
list is part of what is being evaluated — the leaderboard validates it and the
model consumes it — so adding a camera there would change the run. A second
client only spawns a sensor actor; it never ticks the world (the leaderboard
owns the clock in synchronous mode) and never calls ``load_world``.

``--sensor-tick`` caps the capture rate so the extra render does not eat into
the leaderboard's own per-frame sensor budget; at the default 0.1 s the video
is 10 fps regardless of the simulator's step size.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tritrack import config  # noqa: E402

config.ensure_sys_path()

import carla  # noqa: E402


def scenario_names(routes_path: Path) -> dict[str, str]:
    """route id -> the scenario name that route carries (for file naming)."""
    if not routes_path or not routes_path.is_file():
        return {}
    out = {}
    for route in ET.parse(routes_path).getroot().findall("route"):
        rid = route.get("id")
        scenario = route.find("./scenarios/scenario")
        out[rid] = scenario.get("name") if scenario is not None else "Navigation"
    return out


def route_waypoints(routes_path: Path) -> dict[str, list[tuple[float, float, float]]]:
    """route id -> the <waypoints> of that route in the XML."""
    if not routes_path or not routes_path.is_file():
        return {}
    out = {}
    for route in ET.parse(routes_path).getroot().findall("route"):
        pts = route.find("waypoints")
        if pts is None:
            continue
        out[route.get("id")] = [(float(p.get("x")), float(p.get("y")), float(p.get("z", 0.0)))
                                for p in pts.findall("position")]
    return out


class RouteDrawer:
    """Draws a route into the simulator with the debug helper, so it shows up in
    every camera, including this recorder's.

    Red spheres + index labels mark the route XML's waypoints; green dots trace
    the dense route between them, as the leaderboard interpolates it
    (GlobalRoutePlanner at 1.0 m -- 2.0 m drops road 44 from the graph on this
    map). The planner is built once and reused: building it walks the whole road
    network, which is the step that has leaked memory before, and it uses
    TriTrack's patched _build_topology (patch 6) so the 0.53 m road 19 cannot
    send it into an unbounded walk. Shapes are drawn with life_time=0
    (permanent); the next route's load_world clears them.
    """

    def __init__(self, world):
        from tritrack import patches
        patches.patch_route_planner()
        from agents.navigation.global_route_planner import GlobalRoutePlanner
        self.grp = GlobalRoutePlanner(world.get_map(), 1.0)

    def draw(self, world, pts):
        dbg = world.debug
        locs = [carla.Location(x=x, y=y, z=z) for x, y, z in pts]
        for i, loc in enumerate(locs):
            dbg.draw_point(loc + carla.Location(z=0.6), size=0.25,
                           color=carla.Color(255, 0, 0), life_time=0.0)
            dbg.draw_string(loc + carla.Location(z=1.6), f"WP{i}",
                            color=carla.Color(255, 255, 0), life_time=0.0)
        n = 0
        for a, b in zip(locs, locs[1:]):
            for wp, _ in self.grp.trace_route(a, b):
                dbg.draw_point(wp.transform.location + carla.Location(z=0.3), size=0.08,
                               color=carla.Color(0, 255, 0), life_time=0.0)
                n += 1
        return n


def find_hero(world):
    for actor in world.get_actors().filter("vehicle.*"):
        if actor.attributes.get("role_name") == "hero":
            return actor
    return None


def encode(frame_dir: Path, out_path: Path, fps: int, keep_frames: bool) -> bool:
    frames = sorted(frame_dir.glob("*.jpg"))
    if not frames:
        print(f"[record] no frames in {frame_dir}, skipping encode")
        return False
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-framerate", str(fps),
        "-pattern_type", "glob", "-i", str(frame_dir / "*.jpg"),
    ]
    # A rear camera's frames (see --rear-pip) go in as a picture-in-picture
    # inset, top right. Both cameras tick at the same rate, so pairing frames
    # by order is at most one frame off.
    rear = sorted((frame_dir / "rear").glob("*.jpg"))
    if rear:
        cmd += ["-framerate", str(fps), "-pattern_type", "glob",
                "-i", str(frame_dir / "rear" / "*.jpg"),
                "-filter_complex",
                "[1:v]scale=400:-1,drawbox=0:0:iw:ih:white@0.8:t=3[r];"
                "[0:v][r]overlay=W-w-16:16:shortest=1",
                "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out_path)]
    try:
        subprocess.run(cmd, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"[record] ffmpeg failed for {out_path.name}: {exc}")
        return False
    size_mb = out_path.stat().st_size / 1e6
    print(f"[record] wrote {out_path}  ({len(frames)} frames, {size_mb:.1f} MB)")
    if not keep_frames:
        shutil.rmtree(frame_dir, ignore_errors=True)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True, help="names the output directory")
    ap.add_argument("--routes", type=Path, help="route XML, only used to name the files")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2500)
    ap.add_argument("--out", type=Path, help="default: results/video/<run-id>")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fov", type=float, default=90.0)
    ap.add_argument("--sensor-tick", type=float, default=0.1,
                    help="seconds between captured frames (default 0.1 = 10 fps)")
    ap.add_argument("--view", choices=["chase", "front"], default="chase")
    ap.add_argument("--max-routes", type=int, default=0, help="0 = until killed")
    ap.add_argument("--route-offset", type=int, default=0,
                    help="id of the first route this run drives. The recorder counts\n                         heroes from 0 and has no way to see --routes-subset, so a\n                         chunked run (subset 5-24) or a --resume would otherwise label\n                         every video with the wrong route id.")
    ap.add_argument("--connect-timeout", type=float, default=900.0,
                    help="how long to wait for the server and the first hero")
    ap.add_argument("--keep-frames", action="store_true")
    ap.add_argument("--rear-pip", action="store_true",
                    help="also attach a rear-facing camera and composite it as an inset (top\n"
                         "right). Scenarios that act from behind -- YieldToEmergencyVehicle --\n"
                         "are invisible to a forward camera otherwise.")
    ap.add_argument("--draw-route", action="store_true",
                    help="draw each route's waypoints into the simulator (visible in the video,\n"
                         "and in every other camera on that server -- sidecar runs only)")
    args = ap.parse_args()

    # A driver script stops us with SIGTERM (a backgrounded process in a
    # non-interactive shell ignores SIGINT); treat it like Ctrl-C so pending
    # background encodes are still joined before exit.
    import signal

    def _term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)

    out_dir = args.out or (config.TRITRACK_ROOT / "results" / "video" / args.run_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = scenario_names(args.routes)
    wps_by_route = route_waypoints(args.routes) if args.draw_route else {}
    drawer = None

    # --- connect, retrying: the evaluator usually starts the server itself --- #
    deadline = time.time() + args.connect_timeout
    world = None
    while time.time() < deadline:
        try:
            client = carla.Client(args.host, args.port)
            client.set_timeout(20.0)
            world = client.get_world()
            world.get_settings()
            break
        except Exception:
            time.sleep(3.0)
    if world is None:
        print(f"[record] could not reach CARLA at {args.host}:{args.port}", file=sys.stderr)
        return 1
    print(f"[record] connected to {args.host}:{args.port}; output -> {out_dir}")

    # Attachment is per view, and getting it wrong is not a subtle error.
    # A SpringArm pulls the camera along a collision-tested arm from the parent
    # origin out to the requested offset, which is what keeps a trailing chase
    # camera from ending up inside a wall. On a *front* camera the arm is only
    # ~0.8 m long and starts inside the car, so it never clears the bodywork and
    # the camera stays parked in the cabin: every frame is the seats and the
    # centre console, no road at all (verified on this map 2026-09-07 —
    # SpringArmGhost and Rigid at the same x=0.8, z=1.6 pose give an interior
    # shot and a correct over-the-hood shot respectively). A rigidly attached
    # sensor is also what the leaderboard gives the agent, so `front` now
    # matches the pose the model itself is fed.
    if args.view == "chase":
        cam_tf = carla.Transform(carla.Location(x=-6.5, z=3.2), carla.Rotation(pitch=-14.0))
        attachment = getattr(carla.AttachmentType, "SpringArmGhost",
                             carla.AttachmentType.Rigid)
    else:
        cam_tf = carla.Transform(carla.Location(x=0.8, z=1.6), carla.Rotation(pitch=-5.0))
        attachment = carla.AttachmentType.Rigid

    fps = max(1, round(1.0 / args.sensor_tick))
    manifest = out_dir / "manifest.txt"
    index, recorded = 0, 0
    encoders: list[threading.Thread] = []

    try:
        while True:
            if args.max_routes and recorded >= args.max_routes:
                print("[record] reached --max-routes, exiting")
                return 0

            # wait for a hero
            hero = None
            while hero is None and time.time() < deadline:
                try:
                    hero = find_hero(world)
                except Exception as exc:
                    # The evaluator tears its server down when it exits; the RPC
                    # then times out (20 s). Nothing more will be recorded on
                    # this connection, so finish the pending encodes and leave.
                    print(f"[record] server gone while waiting for a hero: {exc}")
                    return 0
                if hero is None:
                    time.sleep(0.5)
            if hero is None:
                print("[record] no hero appeared before the timeout, exiting")
                return 0

            route_id = index + args.route_offset
            rid = str(route_id)
            label = names.get(rid, f"route{rid}")
            stem = f"route_{route_id:02d}_{label}"
            frame_dir = out_dir / f".frames_{stem}"
            frame_dir.mkdir(parents=True, exist_ok=True)

            bp = world.get_blueprint_library().find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", str(args.width))
            bp.set_attribute("image_size_y", str(args.height))
            bp.set_attribute("fov", str(args.fov))
            bp.set_attribute("sensor_tick", str(args.sensor_tick))

            if args.draw_route and rid in wps_by_route:
                try:
                    if drawer is None:
                        drawer = RouteDrawer(world)
                    n = drawer.draw(world, wps_by_route[rid])
                    print(f"[record] drew route {rid}: {len(wps_by_route[rid])} waypoints, "
                          f"{n} dense points")
                except Exception as exc:  # never lose the video over the overlay
                    print(f"[record] could not draw route {rid}: {exc}")

            camera = world.spawn_actor(bp, cam_tf, attach_to=hero, attachment_type=attachment)
            camera.listen(lambda img, d=frame_dir: img.save_to_disk(str(d / f"{img.frame:08d}.jpg")))
            rear_camera = None
            if args.rear_pip:
                rbp = world.get_blueprint_library().find("sensor.camera.rgb")
                rbp.set_attribute("image_size_x", "640")
                rbp.set_attribute("image_size_y", "360")
                rbp.set_attribute("fov", "100")
                rbp.set_attribute("sensor_tick", str(args.sensor_tick))
                rear_tf = carla.Transform(carla.Location(x=-1.6, z=1.6),
                                          carla.Rotation(pitch=-4.0, yaw=180.0))
                rear_dir = frame_dir / "rear"
                rear_dir.mkdir(exist_ok=True)
                rear_camera = world.spawn_actor(rbp, rear_tf, attach_to=hero,
                                                attachment_type=carla.AttachmentType.Rigid)
                rear_camera.listen(lambda img, d=rear_dir: img.save_to_disk(str(d / f"{img.frame:08d}.jpg")))
            print(f"[record] recording {stem} (hero id {hero.id})")

            # hold until the hero is destroyed -> route finished. The last route
            # of a run ends with the evaluator killing the server, so every RPC
            # from here on may time out: that must not lose the frames already
            # on disk (it did -- the last route of every chunk had no video).
            started = time.time()
            server_alive = True
            while True:
                time.sleep(0.5)
                try:
                    still = find_hero(world)
                except Exception as exc:
                    print(f"[record] lost the server while recording {stem}: {exc}")
                    server_alive = False
                    break
                if still is None or still.id != hero.id:
                    break

            if server_alive:
                try:
                    camera.stop()
                    camera.destroy()
                    if rear_camera is not None:
                        rear_camera.stop()
                        rear_camera.destroy()
                except Exception as exc:
                    print(f"[record] could not destroy the camera for {stem}: {exc}")
                    server_alive = False
            time.sleep(1.5)  # let queued save_to_disk calls drain

            duration = time.time() - started

            # Encode in the background: encoding a long route takes long enough
            # (tens of seconds under GPU/CPU load) that a short next route could
            # start and finish before we get back to watching for heroes.
            def _finish(frame_dir=frame_dir, stem=stem, rid=rid, label=label,
                        duration=duration):
                if encode(frame_dir, out_dir / f"{stem}.mp4", fps, args.keep_frames):
                    with manifest.open("a") as fh:
                        fh.write(f"{stem}.mp4\troute_id={rid}\tscenario={label}\t"
                                 f"wallclock={duration:.0f}s\n")
            t = threading.Thread(target=_finish, daemon=False)
            t.start()
            encoders.append(t)
            recorded += 1
            index += 1
            if not server_alive:
                print("[record] server is gone, finishing the pending encodes and exiting")
                return 0
            # the next hero only spawns after the world reloads
            deadline = time.time() + args.connect_timeout

    except KeyboardInterrupt:
        print("\n[record] interrupted")
        return 0
    finally:
        for t in encoders:
            t.join()


if __name__ == "__main__":
    raise SystemExit(main())
