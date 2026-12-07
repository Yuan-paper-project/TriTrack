#!/usr/bin/env python3
"""Manual driving for the ``complete_scene_3`` digital twin.

Stock ``PythonAPI/examples/manual_control.py`` works on this map too, but it
tells you nothing about *where on the road network* you are -- which is the
whole point when you are checking a freshly patched OpenDRIVE.  This one puts
road/lane/junction ids and the live traffic-light phase on the HUD, and binds
the four junction connecting roads that the 2026-08-25 re-export added to keys
1-4 so you can drive each new turn without hunting for it.

The map's ``.xodr`` is read by the server on every world load, so what you see
here is exactly the installed file -- press ``V`` to print its md5 and compare
against ``maps/complete_scene_3.patched-20260825.xodr``.

Requires a CARLA client matching the server (0.9.15) *and* pygame:

    $TRITRACK_PYTHON tools/manual_control_cs3.py     # the env from tritrack.env

Note the ``cr37`` env ships carla 0.9.16 and segfaults in ``get_world()``
against an 0.9.15 server -- do not use it here.

Controls
    W / Up          throttle          P            autopilot
    S / Down        brake             R            respawn at current point
    A D / Left Rt   steer             N / B        next / previous spawn point
    Space           handbrake         1 2 3 4      jump to a new turn
    Q               toggle reverse    C            cycle camera
    Tab             toggle HUD        V            print map md5 to stdout
    Esc             quit
"""

from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import math
import random
import sys
import weakref

import carla
import numpy as np
import pygame
from pygame.locals import (K_1, K_2, K_3, K_4, K_a, K_b, K_c, K_d, K_n, K_p,
                           K_q, K_r, K_s, K_v, K_w, K_DOWN, K_ESCAPE, K_LEFT,
                           K_RIGHT, K_SPACE, K_TAB, K_UP)

#: Junction connecting roads that only exist in the 2026-08-25 export.  Bound to
#: keys 1-4; the car is dropped on the approach road ~18 m upstream so you
#: actually drive the turn rather than starting inside it.
NEW_TURNS = [36, 49, 88, 128]

MAP_NAME = "complete_scene_3"
BACKUP_M = 18.0


# --------------------------------------------------------------------------- #
# world
# --------------------------------------------------------------------------- #

class World:
    def __init__(self, carla_world, hud, args):
        self.world = carla_world
        self.hud = hud
        self.map = carla_world.get_map()
        self.player = None
        self.camera = None
        self.collision = None
        self._cam_index = 0
        self._bp_filter = args.filter
        self._spawn_points = self.map.get_spawn_points()
        if not self._spawn_points:
            raise RuntimeError("map exposes no recommended spawn points")
        self._spawn_index = args.spawn % len(self._spawn_points)
        self.restart()
        self.world.on_tick(hud.on_world_tick)

    # -- spawning -- #

    def _spawn_at(self, transform):
        bps = self.world.get_blueprint_library().filter(self._bp_filter)
        if not bps:
            raise RuntimeError(f"no vehicle blueprint matches {self._bp_filter!r}")
        bp = random.choice(bps)
        bp.set_attribute("role_name", "hero")
        if bp.has_attribute("color"):
            bp.set_attribute("color", random.choice(
                bp.get_attribute("color").recommended_values))

        transform = carla.Transform(
            carla.Location(transform.location.x, transform.location.y,
                           transform.location.z + 0.5),
            transform.rotation)

        if self.player is not None:
            self.destroy_actors()
        actor = self.world.try_spawn_actor(bp, transform)
        if actor is None:                       # occupied -- nudge upwards once
            transform.location.z += 1.5
            actor = self.world.try_spawn_actor(bp, transform)
        if actor is None:
            raise RuntimeError("could not spawn the ego vehicle")
        self.player = actor
        self._attach_sensors()

    def restart(self):
        tf = self._spawn_points[self._spawn_index]
        self._spawn_at(tf)
        self.hud.notify(f"spawn point {self._spawn_index}/{len(self._spawn_points) - 1}")

    def cycle_spawn(self, step):
        self._spawn_index = (self._spawn_index + step) % len(self._spawn_points)
        self.restart()

    def jump_to_turn(self, i):
        """Drop the car on the approach to ``NEW_TURNS[i]``, facing the turn."""
        road = NEW_TURNS[i]
        cands = [wp for wp in self.map.generate_waypoints(1.0) if wp.road_id == road]
        if not cands:
            self.hud.notify(f"road {road} not in this map", seconds=4.0)
            return
        entry = min(cands, key=lambda wp: wp.s)
        back = entry.previous(BACKUP_M)
        wp = back[0] if back else entry
        self._spawn_at(wp.transform)
        self.hud.notify(f"turn {i + 1}: road {road} (junction {entry.junction_id}), "
                        f"staged on road {wp.road_id}", seconds=4.0)

    # -- sensors -- #

    def _attach_sensors(self):
        bl = self.world.get_blueprint_library()

        cam_bp = bl.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(self.hud.dim[0]))
        cam_bp.set_attribute("image_size_y", str(self.hud.dim[1]))
        self._cam_transforms = [
            (carla.Transform(carla.Location(x=-6.5, z=2.8),
                             carla.Rotation(pitch=-12.0)), carla.AttachmentType.SpringArmGhost),
            (carla.Transform(carla.Location(x=0.9, z=1.3)), carla.AttachmentType.Rigid),
            (carla.Transform(carla.Location(z=32.0), carla.Rotation(pitch=-90.0)),
             carla.AttachmentType.SpringArmGhost),
        ]
        tf, att = self._cam_transforms[self._cam_index]
        self.camera = self.world.spawn_actor(cam_bp, tf, attach_to=self.player,
                                             attachment_type=att)
        weak = weakref.ref(self)
        self.camera.listen(lambda image: World._on_image(weak, image))

        col_bp = bl.find("sensor.other.collision")
        self.collision = self.world.spawn_actor(col_bp, carla.Transform(),
                                                attach_to=self.player)
        self.collision.listen(lambda e: World._on_collision(weak, e))

    def cycle_camera(self):
        self._cam_index = (self._cam_index + 1) % len(self._cam_transforms)
        tf, att = self._cam_transforms[self._cam_index]
        self.camera.destroy()
        cam_bp = self.world.get_blueprint_library().find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(self.hud.dim[0]))
        cam_bp.set_attribute("image_size_y", str(self.hud.dim[1]))
        self.camera = self.world.spawn_actor(cam_bp, tf, attach_to=self.player,
                                             attachment_type=att)
        weak = weakref.ref(self)
        self.camera.listen(lambda image: World._on_image(weak, image))
        self.hud.notify(["chase", "hood", "top-down"][self._cam_index])

    @staticmethod
    def _on_image(weak, image):
        """Runs on a CARLA sensor thread -- copy out, touch no pygame here."""
        self = weak()
        if self is None:
            return
        image.convert(carla.ColorConverter.Raw)
        # ``raw_data`` is only valid for the duration of this callback, and
        # building the pygame surface on this thread segfaults inside
        # ``surfarray.make_surface`` (stock manual_control.py has the same bug).
        # Copy the bytes and let the render loop turn them into a surface.
        self.hud.push_frame(image.width, image.height, bytes(image.raw_data))

    @staticmethod
    def _on_collision(weak, event):
        self = weak()
        if self is None:
            return
        other = getattr(event.other_actor, "type_id", "?")
        self.hud.notify(f"collision with {other}", seconds=3.0)

    def destroy_actors(self):
        for a in (self.camera, self.collision, self.player):
            if a is not None:
                try:
                    a.stop()
                except (AttributeError, RuntimeError):
                    pass
                try:
                    a.destroy()
                except RuntimeError:
                    pass
        self.camera = self.collision = self.player = None


# --------------------------------------------------------------------------- #
# control
# --------------------------------------------------------------------------- #

class Controls:
    def __init__(self, world, client, tm_port):
        self._c = carla.VehicleControl()
        self._steer_cache = 0.0
        self._autopilot = False
        self._client = client
        self._tm_port = tm_port
        self._tm = None

    def _ensure_tm(self):
        """Create the TM lazily.

        Eagerly creating it at startup would take manual driving down with it
        whenever the TM is unhappy -- and it segfaults, so it cannot be caught.
        It does that when the cooked ``TM/<map>.bin`` cache no longer matches the
        installed ``.xodr``; see maps/README.md.
        """
        if self._tm is None:
            self._tm = self._client.get_trafficmanager(self._tm_port)
        return self._tm

    def parse(self, world, clock):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return True
            if event.type != pygame.KEYDOWN:
                continue
            k = event.key
            if k == K_ESCAPE:
                return True
            elif k == K_TAB:
                world.hud.toggle()
            elif k == K_c:
                world.cycle_camera()
            elif k == K_r:
                world.restart()
                self._reset(world)
            elif k == K_n:
                world.cycle_spawn(1)
                self._reset(world)
            elif k == K_b:
                world.cycle_spawn(-1)
                self._reset(world)
            elif k in (K_1, K_2, K_3, K_4):
                world.jump_to_turn({K_1: 0, K_2: 1, K_3: 2, K_4: 3}[k])
                self._reset(world)
            elif k == K_q:
                self._c.reverse = not self._c.reverse
                world.hud.notify("reverse" if self._c.reverse else "forward")
            elif k == K_p:
                self._ensure_tm()
                self._autopilot = not self._autopilot
                world.player.set_autopilot(self._autopilot, self._tm_port)
                world.hud.notify(f"autopilot {'on' if self._autopilot else 'off'} "
                                 f"(tm port {self._tm_port})")
            elif k == K_v:
                od = world.map.to_opendrive()
                print(f"server OpenDRIVE md5 = {hashlib.md5(od.encode()).hexdigest()} "
                      f"({len(od)} bytes)", flush=True)
                world.hud.notify("md5 printed to stdout", seconds=3.0)

        if not self._autopilot:
            self._apply(pygame.key.get_pressed(), clock.get_time() / 1000.0)
            world.player.apply_control(self._c)
        return False

    def _reset(self, world):
        self._c = carla.VehicleControl()
        self._steer_cache = 0.0
        self._autopilot = False

    def _apply(self, keys, dt):
        self._c.throttle = min(self._c.throttle + 0.08, 1.0) \
            if keys[K_UP] or keys[K_w] else 0.0
        self._c.brake = min(self._c.brake + 0.2, 1.0) \
            if keys[K_DOWN] or keys[K_s] else 0.0

        step = 5e-4 * max(dt * 1000.0, 1.0)
        if keys[K_LEFT] or keys[K_a]:
            self._steer_cache = min(-step, self._steer_cache - step)
        elif keys[K_RIGHT] or keys[K_d]:
            self._steer_cache = max(step, self._steer_cache + step)
        else:
            self._steer_cache = 0.0
        self._steer_cache = max(-0.7, min(0.7, self._steer_cache))
        self._c.steer = round(self._steer_cache, 3)
        self._c.hand_brake = keys[K_SPACE]


# --------------------------------------------------------------------------- #
# HUD
# --------------------------------------------------------------------------- #

class HUD:
    def __init__(self, width, height):
        self.dim = (width, height)
        self._show = True
        self._surface = None
        self._pending = None
        self._notes = collections.deque(maxlen=4)
        self._server_fps = 0.0
        self._frame = 0
        self._sim_time = 0.0
        self._lines: list[str] = []
        font = pygame.font.match_font("dejavusansmono") or pygame.font.get_default_font()
        self._font = pygame.font.Font(font, 15)
        self._font_big = pygame.font.Font(font, 17)

    def on_world_tick(self, snapshot):
        delta = snapshot.timestamp.delta_seconds
        self._server_fps = 1.0 / delta if delta > 0 else 0.0
        self._frame = snapshot.frame
        self._sim_time = snapshot.timestamp.elapsed_seconds

    def push_frame(self, width, height, raw):
        """Called from a sensor thread: stash the frame, do no pygame work."""
        self._pending = (width, height, raw)

    def _drain_frame(self):
        """Main thread: turn the most recent stashed frame into a surface."""
        pending, self._pending = self._pending, None
        if pending is None:
            return
        width, height, raw = pending
        # BGRA as delivered by CARLA -> pygame wants RGB, hence the ::-1.
        arr = np.frombuffer(raw, dtype=np.uint8)
        arr = arr.reshape((height, width, 4))[:, :, :3][:, :, ::-1]
        self._surface = pygame.surfarray.make_surface(arr.swapaxes(0, 1))

    def toggle(self):
        self._show = not self._show

    def notify(self, text, seconds=2.0):
        self._notes.append([text, seconds])

    def tick(self, world, clock):
        p = world.player
        v = p.get_velocity()
        speed = 3.6 * math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)
        t = p.get_transform()
        c = p.get_control()

        wp = world.map.get_waypoint(t.location, project_to_road=True,
                                    lane_type=carla.LaneType.Any)
        junction = wp.junction_id if wp.is_junction else -1
        new_turn = " <- NEW" if wp.road_id in NEW_TURNS else ""

        tl = p.get_traffic_light()
        if tl is not None:
            tl_txt = (f"{str(tl.get_state()).split('.')[-1]:<6} "
                      f"{tl.get_elapsed_time():4.1f}s / g{tl.get_green_time():.0f} "
                      f"y{tl.get_yellow_time():.0f} r{tl.get_red_time():.0f}")
        else:
            tl_txt = "-"

        self._lines = [
            f"server {self._server_fps:5.1f} fps   client {clock.get_fps():5.1f} fps",
            f"frame  {self._frame}",
            f"sim    {datetime.timedelta(seconds=int(self._sim_time))}",
            "",
            f"vehicle  {p.type_id.replace('vehicle.', '')}",
            f"speed    {speed:5.1f} km/h",
            f"throttle {c.throttle:4.2f}  brake {c.brake:4.2f}",
            f"steer    {c.steer:+5.2f}   gear {'R' if c.reverse else c.gear}",
            "",
            f"loc   x{t.location.x:8.2f} y{t.location.y:8.2f} z{t.location.z:6.2f}",
            f"yaw   {t.rotation.yaw:8.2f} deg",
            "",
            f"road     {wp.road_id}{new_turn}",
            f"lane     {wp.lane_id}   s {wp.s:6.2f}",
            f"junction {junction if junction >= 0 else '-'}",
            f"lane w   {wp.lane_width:5.2f} m",
            "",
            f"light  {tl_txt}",
        ]

    def render(self, display):
        self._drain_frame()
        if self._surface is not None:
            display.blit(self._surface, (0, 0))
        if self._show:
            panel = pygame.Surface((330, self.dim[1]))
            panel.set_alpha(150)
            panel.fill((0, 0, 0))
            display.blit(panel, (0, 0))
            y = 12
            for line in self._lines:
                if line:
                    display.blit(self._font.render(line, True, (255, 255, 255)), (12, y))
                y += 19
        # notifications
        y = self.dim[1] - 34
        for text, remaining in list(self._notes):
            if remaining > 0:
                surf = self._font_big.render(text, True, (255, 220, 120))
                display.blit(surf, (self.dim[0] // 2 - surf.get_width() // 2, y))
                y -= 26

    def fade(self, seconds):
        for note in self._notes:
            note[1] -= seconds
        while self._notes and self._notes[0][1] <= 0:
            self._notes.popleft()


# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("-p", "--port", type=int, default=2000)
    ap.add_argument("--res", default="1280x720", help="window resolution")
    ap.add_argument("--filter", default="vehicle.tesla.model3",
                    help="ego blueprint filter")
    ap.add_argument("--spawn", type=int, default=0, help="starting spawn point index")
    ap.add_argument("--load-map", action="store_true",
                    help="load complete_scene_3 first (slow; skip if already loaded)")
    ap.add_argument("--tm-port", type=int, default=8000,
                    help="traffic manager port used by the P key")
    ap.add_argument("--timeout", type=float, default=120.0)
    args = ap.parse_args()
    width, height = (int(x) for x in args.res.split("x"))

    client = carla.Client(args.host, args.port)
    client.set_timeout(args.timeout)

    server_v, client_v = client.get_server_version(), client.get_client_version()
    if server_v != client_v:
        print(f"! client {client_v} != server {server_v}; this segfaults in "
              f"get_world(). Use the zhiyuan_b2d env.", file=sys.stderr)
        return 2

    if args.load_map:
        client.load_world(f"/Game/{MAP_NAME}/Maps/{MAP_NAME}/{MAP_NAME}")
    sim = client.get_world()
    loaded = sim.get_map().name
    if MAP_NAME not in loaded:
        print(f"! loaded map is {loaded!r}, not {MAP_NAME}. Re-run with --load-map.",
              file=sys.stderr)
        return 2

    od = sim.get_map().to_opendrive()
    print(f"map {loaded}\nOpenDRIVE md5 {hashlib.md5(od.encode()).hexdigest()} "
          f"({len(od)} bytes)", flush=True)

    pygame.init()
    pygame.font.init()
    display = pygame.display.set_mode((width, height),
                                      pygame.HWSURFACE | pygame.DOUBLEBUF)
    pygame.display.set_caption(f"TriTrack manual control -- {MAP_NAME}")

    world = None
    try:
        hud = HUD(width, height)
        world = World(sim, hud, args)
        controls = Controls(world, client, args.tm_port)
        clock = pygame.time.Clock()
        while True:
            clock.tick_busy_loop(60)
            if controls.parse(world, clock):
                break
            hud.fade(clock.get_time() / 1000.0)
            hud.tick(world, clock)
            hud.render(display)
            pygame.display.flip()
    finally:
        if world is not None:
            world.destroy_actors()
        pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
