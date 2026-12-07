#!/usr/bin/env python3
"""Find where the map's ground ends in a void next to a road, and line it with
street barriers.

complete_scene_3's terrain stops short in places, so an agent that leaves the
road there falls out of the world (route_dev reported at z of -3000 m and
below) instead of hitting anything. This probes the live map with downward
ray casts, finds ground cells that border the void near a driving lane, and
places `static.prop.streetbarrier` props along that boundary.

    python tools/place_edge_barriers.py --port 2600                 # probe, spawn, BEV image
    python tools/place_edge_barriers.py --port 2600 --no-spawn      # probe + JSON only

Writes maps/<map>.edge_barriers.json (positions + yaw) so the same set can be
spawned at eval time, plus BEV images in --out-dir. Needs a server that is
already up (it does not launch one). Never touches traffic lights.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tritrack import config  # noqa: E402

config.ensure_sys_path()
import carla  # noqa: E402

TOWN_PATH = "/Game/{m}/Maps/{m}/{m}"
BARRIER_BP = "static.prop.streetbarrier"
MESH_BP = "static.prop.mesh"
ROLE = "tritrack_edge"          # role_name on mesh props, so re-runs can find and replace them
# Movable things are not ground. Names differ across CARLA versions, so resolve
# whichever exist (0.9.15 has Car/Truck/Bus/..., newer builds had Vehicles).
_SKIP_LABELS = tuple(getattr(carla.CityObjectLabel, n) for n in
                     ("Vehicles", "Car", "Truck", "Bus", "Motorcycle", "Bicycle",
                      "Rider", "Pedestrians", "Train", "Dynamic", "Sky")
                     if hasattr(carla.CityObjectLabel, n))


def ground_z(world, x, y, z_top=60.0, z_bot=-60.0):
    """Highest static hit under (x, y), or None if the ray finds only void."""
    hits = world.cast_ray(carla.Location(x, y, z_top), carla.Location(x, y, z_bot))
    for h in hits:                         # ordered from the start point
        if h.label in _SKIP_LABELS:
            continue
        return h.location.z
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2600)
    ap.add_argument("--map", default=None)
    ap.add_argument("--cell", type=float, default=1.0, help="probe grid (m)")
    ap.add_argument("--near", type=float, default=15.0,
                    help="only probe within this distance of a driving lane (m)")
    ap.add_argument("--spacing", type=float, default=None,
                    help="barrier spacing along the edge (default: barrier length)")
    ap.add_argument("--max-dz", type=float, default=1.0,
                    help="skip edge cells more than this far above/below the nearest lane (m)")
    ap.add_argument("--mesh", default=None,
                    help="comma list of static meshes (paths under /Game/Carla/Static/Vegetation/, "
                         "e.g. Bushes/SM_Bush_M_v1) spawned via static.prop.mesh instead of "
                         "street barriers; one is picked per slot, cycling in order")
    ap.add_argument("--tag", default=None, help="suffix for the output JSON/image names")
    ap.add_argument("--no-spawn", action="store_true")
    ap.add_argument("--no-reload", action="store_true", help="use the world as loaded")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    map_name = args.map or os.environ.get("TRITRACK_MAP", config.DEFAULT_MAP)
    repo = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out_dir or repo / "results" / "edge_barriers")
    out_dir.mkdir(parents=True, exist_ok=True)

    client = carla.Client(args.host, args.port)
    client.set_timeout(120.0)
    world = client.get_world()
    if not args.no_reload and map_name not in world.get_map().name:
        print(f"loading {map_name} ...", flush=True)
        world = client.load_world(TOWN_PATH.format(m=map_name))
    cmap = world.get_map()
    print(f"map: {cmap.name}", flush=True)

    # ---- driving-lane samples -------------------------------------------------
    wps = [w for w in cmap.generate_waypoints(2.0)
           if w.lane_type == carla.LaneType.Driving]
    lane_xy = np.array([[w.transform.location.x, w.transform.location.y] for w in wps])
    lane_z = np.array([w.transform.location.z for w in wps])
    x0, y0 = lane_xy.min(0) - args.near - 2
    x1, y1 = lane_xy.max(0) + args.near + 2
    print(f"{len(wps)} driving waypoints, bbox x[{x0:.0f},{x1:.0f}] y[{y0:.0f},{y1:.0f}]",
          flush=True)

    # ---- probe grid, restricted to cells near a lane --------------------------
    c = args.cell
    xs = np.arange(x0, x1, c)
    ys = np.arange(y0, y1, c)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    from scipy.spatial import cKDTree
    tree = cKDTree(lane_xy)
    dist, _ = tree.query(np.stack([gx.ravel(), gy.ravel()], 1))
    near = (dist <= args.near).reshape(gx.shape)
    # 0 = not probed, 1 = ground, 2 = void
    state = np.zeros(gx.shape, np.int8)
    gz = np.full(gx.shape, np.nan)
    idx = np.argwhere(near)
    t0 = time.time()
    for n, (i, j) in enumerate(idx):
        z = ground_z(world, float(xs[i]), float(ys[j]))
        if z is None:
            state[i, j] = 2
        else:
            state[i, j] = 1
            gz[i, j] = z
        if n and n % 20000 == 0:
            print(f"  probed {n}/{len(idx)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"probed {len(idx)} cells in {time.time() - t0:.0f}s: "
          f"{(state == 1).sum()} ground, {(state == 2).sum()} void", flush=True)

    # ---- boundary: ground cells with a void 4-neighbour -----------------------
    void = state == 2
    nb = np.zeros_like(void)
    nb[1:, :] |= void[:-1, :]
    nb[:-1, :] |= void[1:, :]
    nb[:, 1:] |= void[:, :-1]
    nb[:, :-1] |= void[:, 1:]
    edge = (state == 1) & nb
    cand = np.argwhere(edge)
    print(f"{len(cand)} ground cells border the void", flush=True)

    # outward normal = mean direction to void cells in a 5x5 window
    def normal(i, j):
        acc = np.zeros(2)
        for di in range(-2, 3):
            for dj in range(-2, 3):
                ii, jj = i + di, j + dj
                if 0 <= ii < void.shape[0] and 0 <= jj < void.shape[1] and void[ii, jj]:
                    acc += (di, dj)
        n = np.linalg.norm(acc)
        return acc / n if n else np.array([1.0, 0.0])

    lib = world.get_blueprint_library()
    meshes = []
    if args.mesh:
        for m in args.mesh.split(","):
            m = m.strip().strip("/")
            base = m.split("/")[-1]
            meshes.append(f"/Game/Carla/Static/Vegetation/{m}.{base}")

    def make_bp(k):
        if not meshes:
            return lib.find(BARRIER_BP)
        b = lib.find(MESH_BP)
        b.set_attribute("mesh_path", meshes[k % len(meshes)])
        b.set_attribute("role_name", ROLE)
        return b

    length = args.spacing
    if length is None:
        # measure the prop(s) once: spacing = shortest footprint along the edge
        lens = []
        for k in range(max(1, len(meshes))):
            probe = world.try_spawn_actor(make_bp(k), carla.Transform(carla.Location(x0, y0, 200)))
            if probe is None:
                continue
            world.tick() if world.get_settings().synchronous_mode else world.wait_for_tick()
            ext = probe.bounding_box.extent
            lens.append(2 * ext.x)          # the tool lays the prop's x axis along the edge
            probe.destroy()
        length = min(lens) if lens else 1.5
    print(f"barrier spacing {length:.2f} m", flush=True)

    # greedy thinning along the boundary: keep a cell if nothing kept within spacing
    order = np.lexsort((cand[:, 1], cand[:, 0]))
    kept, kept_xy = [], []
    ktree = None
    for k in order:
        i, j = cand[k]
        p = np.array([xs[i], ys[j]])
        if kept_xy and np.min(np.linalg.norm(np.array(kept_xy) - p, axis=1)) < length * 0.95:
            continue
        kept.append((i, j))
        kept_xy.append(p)

    barriers = []
    for i, j in kept:
        # Only edges a car can reach: ground at road height. Rooftops and
        # courtyards between buildings also border the void but are not drivable.
        _, near_k = tree.query([xs[i], ys[j]])
        if abs(gz[i, j] - lane_z[near_k]) > args.max_dz:
            continue
        nrm = normal(i, j)
        # step back half a cell from the void so the prop sits on ground
        x = float(xs[i] - nrm[0] * c * 0.5)
        y = float(ys[j] - nrm[1] * c * 0.5)
        yaw = math.degrees(math.atan2(nrm[1], nrm[0])) + 90.0   # long axis along the edge
        q = {"x": round(x, 2), "y": round(y, 2), "z": round(float(gz[i, j]), 2),
             "yaw": round(yaw, 1)}
        if meshes:
            q["mesh"] = meshes[len(barriers) % len(meshes)]
        barriers.append(q)
    print(f"{len(barriers)} barriers", flush=True)

    tag = f".{args.tag}" if args.tag else ""
    out_json = repo / "maps" / f"{map_name}.edge_barriers{tag}.json"
    out_json.write_text(json.dumps({"map": map_name,
                                    "blueprint": MESH_BP if meshes else BARRIER_BP,
                                    "cell": c, "near": args.near,
                                    "barriers": barriers}, indent=1))
    print(f"wrote {out_json}", flush=True)

    # ---- 2D overview plot ------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(14, 14))
    vv = np.argwhere(state == 2)
    ax.scatter(xs[vv[:, 0]], ys[vv[:, 1]], s=1, c="#d62728", label="void (no ground)")
    ax.scatter(lane_xy[:, 0], lane_xy[:, 1], s=1, c="#555555", label="driving lanes")
    if barriers:
        b = np.array([[q["x"], q["y"]] for q in barriers])
        ax.scatter(b[:, 0], b[:, 1], s=6, c="#1f77b4", label="barriers")
    ax.set_aspect("equal"); ax.invert_yaxis(); ax.legend(loc="upper right")
    ax.set_title(f"{map_name}: void edges and barrier placement (CARLA x/y)")
    fig.savefig(out_dir / f"edge_barriers_plan{tag}.png", dpi=110, bbox_inches="tight")
    print(f"wrote {out_dir / f'edge_barriers_plan{tag}.png'}", flush=True)

    if args.no_spawn:
        return 0

    # ---- spawn (replacing any barriers from an earlier run of this tool) ---------
    stale = [a.id for a in world.get_actors().filter(BARRIER_BP)] + \
            [a.id for a in world.get_actors().filter(MESH_BP)
             if a.attributes.get("role_name") == ROLE]
    if stale:
        client.apply_batch_sync([carla.command.DestroyActor(a) for a in stale])
        print(f"removed {len(stale)} earlier barriers", flush=True)
    batch = [carla.command.SpawnActor(make_bp(k), carla.Transform(
        carla.Location(q["x"], q["y"], q["z"] + 0.05), carla.Rotation(yaw=q["yaw"])))
        for k, q in enumerate(barriers)]
    res = client.apply_batch_sync(batch)
    ok = sum(1 for r in res if not r.error)
    print(f"spawned {ok}/{len(batch)} barriers", flush=True)

    # ---- BEV camera shots --------------------------------------------------------
    def shot(cx, cy, half, name, res_px=2048):
        fov = 90.0
        z = half / math.tan(math.radians(fov / 2)) + 5
        cam_bp = world.get_blueprint_library().find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(res_px))
        cam_bp.set_attribute("image_size_y", str(res_px))
        cam_bp.set_attribute("fov", str(fov))
        cam = world.spawn_actor(cam_bp, carla.Transform(
            carla.Location(cx, cy, z), carla.Rotation(pitch=-90, yaw=-90)))
        got = {}
        cam.listen(lambda img: got.setdefault("img", img))
        for _ in range(100):
            if "img" in got:
                break
            if world.get_settings().synchronous_mode:
                world.tick()
            else:
                time.sleep(0.1)
        # let streaming settle, then grab a fresh frame
        got.clear()
        for _ in range(100):
            if "img" in got:
                break
            time.sleep(0.1)
        cam.stop()
        cam.destroy()
        if "img" in got:
            got["img"].save_to_disk(str(out_dir / name))
            print(f"wrote {out_dir / name}", flush=True)

    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) / 2
    shot(cx, cy, half, f"bev_full{tag}.png")
    shot(97.0, 25.0, 40.0, f"bev_zoom_x97{tag}.png")
    shot(97.0, 25.0, 12.0, f"bev_close_x97{tag}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
