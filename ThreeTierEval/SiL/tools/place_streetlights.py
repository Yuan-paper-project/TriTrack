#!/usr/bin/env python3
"""Generate street-lamp placements for ``complete_scene_3`` and emit a UE script.

``complete_scene_3`` has no street lighting: neither the source
``complete_scene_3.umap`` (Aug 21 11:38) nor the cooked one contains a single
``StreetLight`` / ``Lamppost`` / ``PointLight`` reference, while
``Town10HD_Opt.umap`` does.  Half of ``routes/cs3_bench100.xml`` is dark -- 25
routes at ``sun_altitude_angle < 0`` and 25 more at dusk -- so a camera-based
agent is being asked to drive an unlit town.

Lamps cannot be added from the client.  ``Default.Package.json`` exposes 95
props and every one is a static mesh (the only lamp-shaped entry, ``GardenLamp``
-> ``SM_GardenLamp``, emits nothing); the ``BP_StreetLight_*`` blueprints ship
in the package but are not spawnable; and the Python API has no light-creation
call at all -- ``LightManager`` only drives lights the *level* already
registers.  So the lamps have to be actors in the level, which means the UE
editor and a re-cook.

What this tool removes is the clicking.  It runs **offline** against the
OpenDRIVE -- no server, so it is safe to run while an eval is going -- and
writes a UE editor Python script that places every lamp for you:

    python3 tools/place_streetlights.py --plot results/streetlights.png
    # then, in the UE editor's Python console:
    #   exec(open('/home/.../streetlights_ue.py').read())

With ``--headless`` the emitted script loads and saves the level itself, so the
whole thing runs from a terminal.  It needs the *real* editor, not the
commandlet -- ``UE4Editor ... -ExecutePythonScript=`` works, while
``UE4Editor-Cmd -run=pythonscript`` segfaults on the first spawn, because
``EditorLevelLibrary.spawn_actor_from_class`` places actors through the
level-editor viewport and a commandlet has none.

The editor script is **idempotent**: it deletes the actors it made last time
(matched by label prefix) before spawning, so you can tune the spacing here and
re-run it there without collecting duplicates.  Re-cooking afterwards overwrites
the installed OpenDRIVE, so copy ``maps/complete_scene_3.patched-20260825.xodr``
back over it -- and do *not* re-run ``fix_light_poses.py``, which is not
idempotent.

Placement rules, all tunable:

* lamps go beside the **outermost** driving lane -- a lane whose right neighbour
  is not another driving lane -- offset ``lane_width / 2 + --offset`` to the
  right of the lane centre, each one yawed so its arm swings back out over that
  lane (see `_yaw_toward`);
* one every ``--spacing`` metres along each such lane, plus one at each junction
  entry (``--junction-setback`` metres back from the junction) so the six
  junctions are lit at the corners where the NPCs negotiate;
* candidates closer than ``--min-sep`` to an accepted lamp are dropped, which is
  what stops opposite carriageways producing pairs a few metres apart;
* any candidate that still lands on a driving lane is pushed out in
  ``--offset-step`` increments and dropped if it cannot be cleared -- a lamp in
  the road would be a collision object for the ego.

Coordinates are converted for the editor exactly as LibCarla does it
(``geom/Location.h:98``): UE centimetres are CARLA metres times 100 on every
axis, with no Y flip, and ``FRotator{pitch, yaw, roll}`` maps straight through.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tritrack import config  # noqa: E402

config.ensure_sys_path()
import carla  # noqa: E402

#: Shipped with CARLA under Content/Carla/Static/StreetLight/.  ``_simple`` is
#: the plain single-head lamp; ``BP_StreetLight_doble`` is the two-headed one
#: and ``BP_Lamppost_short`` a pedestrian-scale post.
DEFAULT_BLUEPRINT = "/Game/Carla/Static/StreetLight/BP_StreetLight_simple.BP_StreetLight_simple"

#: Every actor the editor script creates is labelled with this prefix, which is
#: also how it finds and removes the previous batch.
ACTOR_PREFIX = "TriTrackStreetLight_"

#: The level the lamps go into, as the evaluator resolves it at load time.
LEVEL_PATH = "/Game/complete_scene_3/Maps/complete_scene_3/complete_scene_3"

DEFAULT_XODR = Path(__file__).resolve().parent.parent / "maps" / "complete_scene_3.patched-20260825.xodr"


def _is_outer_lane(wp: carla.Waypoint) -> bool:
    """True when nothing drivable lies to the right of this lane."""
    right = wp.get_right_lane()
    return right is None or right.lane_type != carla.LaneType.Driving


def _offset_location(wp: carla.Waypoint, offset: float) -> carla.Location:
    """A point ``offset`` metres to the right of the lane centre, at road height."""
    tf = wp.transform
    right = tf.get_right_vector()
    return carla.Location(
        x=tf.location.x + right.x * offset,
        y=tf.location.y + right.y * offset,
        z=tf.location.z,
    )


def _clear_of_road(carla_map: carla.Map, loc: carla.Location) -> bool:
    """True when ``loc`` is not on a driving lane."""
    return carla_map.get_waypoint(loc, project_to_road=False,
                                  lane_type=carla.LaneType.Driving) is None


def _push_clear(carla_map: carla.Map, wp: carla.Waypoint, base_offset: float,
                step: float, tries: int) -> carla.Location | None:
    """Move outwards until the lamp is off the drivable surface."""
    for i in range(tries + 1):
        loc = _offset_location(wp, base_offset + i * step)
        if _clear_of_road(carla_map, loc):
            return loc
    return None


def _yaw_toward(lamp: carla.Location, target: carla.Location) -> float:
    """Yaw that swings the lamp's arm out over ``target``.

    Measured from a placed ``BP_StreetLight_simple`` in the editor: both its
    light components sit at local ``(+3.29 m, 0, +7.15 m)``, so the arm runs
    along the actor's local **+X** and the actor's forward vector is the arm.
    CARLA's forward is ``(cos yaw, sin yaw)`` (``geom/Rotation.h``), so aiming
    the arm is just the bearing from the lamp to the point it should light.

    The first version of this rotated ``lane_yaw + 180``, which pointed every
    arm back down the street and threw the light onto the verge instead of the
    carriageway.  The lamp stands ``lane_width / 2 + offset`` (~3.0 m) to the
    side and the arm reaches 3.29 m, so aiming at the lane centre puts the head
    roughly over it.
    """
    return math.degrees(math.atan2(target.y - lamp.y, target.x - lamp.x)) % 360.0


def collect_candidates(carla_map: carla.Map, args) -> list[dict]:
    """Walk the lane graph and propose lamp transforms, road first then junctions."""
    candidates: list[dict] = []

    # --- along the outer edge of every road lane -----------------------------
    # Walked continuously rather than sampled with generate_waypoints(): this map
    # is 71 roads for ~1 km, averaging 15 m each, so per-lane sampling puts one
    # waypoint near every road origin -- clustered at the junctions, and then
    # thinned away again.  Following next() across road boundaries gives lamps
    # at true arc length along a street instead.
    visited: set[tuple[int, int]] = set()
    for entry, _exit in carla_map.get_topology():
        if entry.is_junction or entry.lane_type != carla.LaneType.Driving:
            continue
        if not _is_outer_lane(entry):
            continue
        key = (entry.road_id, entry.lane_id)
        if key in visited:
            continue

        wp = entry
        since_last = args.spacing          # place one at the start of the run
        while True:
            visited.add((wp.road_id, wp.lane_id))
            if since_last >= args.spacing and _is_outer_lane(wp):
                base = wp.lane_width / 2.0 + args.offset
                loc = _push_clear(carla_map, wp, base, args.offset_step, args.offset_tries)
                if loc is not None:
                    candidates.append({"loc": loc,
                                       "yaw": _yaw_toward(loc, wp.transform.location),
                                       "kind": "road"})
                    since_last = 0.0
            nxt = wp.next(args.walk_step)
            if not nxt:
                break
            nwp = nxt[0]
            if nwp.is_junction or nwp.lane_type != carla.LaneType.Driving:
                break                      # junction lamps cover the far side
            if (nwp.road_id, nwp.lane_id) != (wp.road_id, wp.lane_id) \
                    and (nwp.road_id, nwp.lane_id) in visited:
                break                      # already lit from the other direction
            since_last += args.walk_step
            wp = nwp

    # --- one at every junction entry ----------------------------------------
    # The six junctions sit a median 26 m apart and are where the NPCs stall, so
    # they get lit whether or not the spacing pass happened to land nearby.
    seen_junctions: set[int] = set()
    for entry, _exit in carla_map.get_topology():
        if not entry.is_junction:
            continue
        junction = entry.get_junction()
        for jwp, _ in junction.get_waypoints(carla.LaneType.Driving):
            key = (junction.id, round(jwp.transform.location.x, 1),
                   round(jwp.transform.location.y, 1))
            if key in seen_junctions:
                continue
            seen_junctions.add(key)
            back = jwp.previous(args.junction_setback)
            if not back:
                continue
            wp = back[0]
            if wp.is_junction:
                continue
            base = wp.lane_width / 2.0 + args.offset
            loc = _push_clear(carla_map, wp, base, args.offset_step, args.offset_tries)
            if loc is not None:
                candidates.append({"loc": loc,
                                   "yaw": _yaw_toward(loc, wp.transform.location),
                                   "kind": "junction"})

    return candidates


def thin(candidates: list[dict], min_sep: float) -> list[dict]:
    """Drop candidates within ``min_sep`` of one already accepted.

    Junction lamps are offered first so that, where the two passes collide, the
    junction corner is the one that survives.
    """
    ordered = ([c for c in candidates if c["kind"] == "junction"]
               + [c for c in candidates if c["kind"] == "road"])
    kept: list[dict] = []
    for cand in ordered:
        loc = cand["loc"]
        if any(math.dist((loc.x, loc.y), (k["loc"].x, k["loc"].y)) < min_sep for k in kept):
            continue
        kept.append(cand)
    return kept


def write_ue_script(lamps: list[dict], path: Path, blueprint: str,
                    headless: bool = False, level: str = LEVEL_PATH) -> None:
    """Emit the editor-side script: clear the previous batch, then spawn.

    With ``headless`` the script also loads the level and saves it, which is
    what lets it run under ``UE4Editor-Cmd -run=pythonscript`` with no GUI.  In
    the interactive console you already have the level open and want to eyeball
    the result before saving, so that variant does neither.
    """
    rows = ",\n".join(
        "    (%.1f, %.1f, %.1f, %.2f)" % (l["loc"].x * 100.0, l["loc"].y * 100.0,
                                          l["loc"].z * 100.0, l["yaw"])
        for l in lamps
    )
    load_block = (f'    unreal.EditorLevelLibrary.load_level("{level}")\n'
                  if headless else "")
    # quit explicitly: -ExecutePythonScript leaves the editor running when the
    # script does not exit it, and a lingering editor holds the level against
    # the next placement or cook.
    save_block = ("    unreal.EditorLevelLibrary.save_current_level()\n"
                  '    unreal.log("TriTrack: level saved")\n'
                  "    unreal.SystemLibrary.quit_editor()\n" if headless else "")
    how_to_run = (
        f"Run from a terminal -- it loads the level and saves it itself:\n\n"
        f"    DISPLAY=:1 $UE4_ROOT/Engine/Binaries/Linux/UE4Editor \\\n"
        f"        ~/Zhiyuan/carla/Unreal/CarlaUE4/CarlaUE4.uproject \\\n"
        f"        -ExecutePythonScript=\"{path}\" \\\n"
        f"        -nosplash -stdout -unattended\n\n"
        f"It must be the real editor (UE4Editor + -ExecutePythonScript), not the\n"
        f"commandlet (UE4Editor-Cmd -run=pythonscript): EditorLevelLibrary's\n"
        f"spawn_actor_from_class places actors through the level-editor viewport\n"
        f"(FLevelEditorViewportClient::TryPlacingActorFromObject ->\n"
        f"FEditorViewportClient::GetCursorWorldLocationFromMousePos), and a\n"
        f"commandlet has no viewport, so it segfaults on the first spawn.\n"
        f"-nullrhi is not the problem; load_level works, the spawn does not."
        if headless else
        f"Run from the UE editor Python console (Edit > Plugins > Python Editor\n"
        f"Script Plugin must be enabled), with complete_scene_3 open:\n\n"
        f"    exec(open(r\"{path}\").read())\n\n"
        f"Save the level yourself once the lamps look right."
    )
    path.write_text(f'''"""Place TriTrack street lamps.  Generated by tools/place_streetlights.py.

{how_to_run}

Re-running removes the lamps of the previous run first, so it is safe to
regenerate with different spacing and run this again.  Then re-cook:

    make package ARGS="--packages=complete_scene_3"
"""

import unreal

BLUEPRINT = "{blueprint}"
PREFIX = "{ACTOR_PREFIX}"
FOLDER = "TriTrackStreetLights"

# UE centimetres, converted as LibCarla does (geom/Location.h:98): CARLA metres
# x 100 on every axis, no Y flip.  Tuple is (x, y, z, yaw).
LAMPS = [
{rows}
]


def _clear_previous():
    removed = 0
    for actor in unreal.EditorLevelLibrary.get_all_level_actors():
        if actor.get_actor_label().startswith(PREFIX):
            unreal.EditorLevelLibrary.destroy_actor(actor)
            removed += 1
    return removed


def main():
{load_block}    removed = _clear_previous()
    blueprint_class = unreal.EditorAssetLibrary.load_blueprint_class(BLUEPRINT)
    if blueprint_class is None:
        unreal.log_error("could not load " + BLUEPRINT)
        return
    for i, (x, y, z, yaw) in enumerate(LAMPS):
        actor = unreal.EditorLevelLibrary.spawn_actor_from_class(
            blueprint_class,
            unreal.Vector(x, y, z),
            unreal.Rotator(roll=0.0, pitch=0.0, yaw=yaw),
        )
        if actor is None:
            unreal.log_warning("spawn failed at %.1f %.1f %.1f" % (x, y, z))
            continue
        actor.set_actor_label(PREFIX + "%03d" % i)
        actor.set_folder_path(FOLDER)
    unreal.log("TriTrack: removed %d, placed %d street lamps" % (removed, len(LAMPS)))
{save_block}


main()
''')


def write_plot(lamps: list[dict], carla_map: carla.Map, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 12))
    # Walk each lane rather than drawing entry->exit chords: a chord across a
    # curved road or a junction connector draws a street that is not there.
    for entry, _exit in carla_map.get_topology():
        xs, ys, wp, walked = [], [], entry, 0.0
        while walked < 400:
            xs.append(wp.transform.location.x)
            ys.append(wp.transform.location.y)
            nxt = wp.next(2.0)
            if not nxt or nxt[0].road_id != wp.road_id:
                break
            wp = nxt[0]
            walked += 2.0
        ax.plot(xs, ys, color="0.78", linewidth=1.2, zorder=1)
    for kind, colour, label in (("road", "tab:orange", "road lamp"),
                                ("junction", "tab:red", "junction lamp")):
        pts = [(l["loc"].x, l["loc"].y) for l in lamps if l["kind"] == kind]
        if pts:
            ax.scatter(*zip(*pts), s=26, c=colour, label=f"{label} ({len(pts)})", zorder=2)
    ax.set_aspect("equal")
    ax.invert_yaxis()          # CARLA's y grows south; match the in-sim view
    ax.legend(loc="upper right")
    ax.set_title(f"complete_scene_3 street lamps ({len(lamps)})")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print(f"[streetlights] preview  -> {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--xodr", type=Path, default=DEFAULT_XODR,
                   help="OpenDRIVE to read (default: the patched map in maps/)")
    p.add_argument("--spacing", type=float, default=20.0,
                   help="metres between lamps along a lane (default 20)")
    p.add_argument("--offset", type=float, default=1.2,
                   help="metres from the lane edge to the lamp (default 1.2)")
    p.add_argument("--min-sep", type=float, default=9.0,
                   help="drop a lamp within this distance of another (default 9)")
    p.add_argument("--junction-setback", type=float, default=8.0,
                   help="metres back from a junction entry for its corner lamp")
    p.add_argument("--walk-step", type=float, default=2.0,
                   help="lane-graph walk resolution in metres (default 2)")
    p.add_argument("--offset-step", type=float, default=0.5,
                   help="push-out increment when a lamp lands on the road")
    p.add_argument("--offset-tries", type=int, default=6,
                   help="how many increments before giving up on a candidate")
    p.add_argument("--blueprint", default=DEFAULT_BLUEPRINT,
                   help="UE blueprint to place (default BP_StreetLight_simple)")
    p.add_argument("--out-ue", type=Path, default=Path("tools/streetlights_ue.py"),
                   help="editor script to write")
    p.add_argument("--headless", action="store_true",
                   help="emit a script that loads and saves the level itself, "
                        "for UE4Editor -ExecutePythonScript (not the commandlet)")
    p.add_argument("--level", default=LEVEL_PATH,
                   help="level to place the lamps in (headless mode)")
    p.add_argument("--out-json", type=Path, default=Path("maps/streetlights.json"),
                   help="lamp transforms in CARLA metres, for review or reuse")
    p.add_argument("--plot", type=Path, default=None,
                   help="also write a top-down preview PNG")
    args = p.parse_args()

    carla_map = carla.Map("streetlights", args.xodr.read_text())   # offline: no server
    candidates = collect_candidates(carla_map, args)
    lamps = thin(candidates, args.min_sep)

    n_road = sum(1 for l in lamps if l["kind"] == "road")
    n_junc = len(lamps) - n_road
    print(f"[streetlights] {len(candidates)} candidates -> {len(lamps)} lamps "
          f"({n_road} road, {n_junc} junction) at {args.spacing:g} m spacing, "
          f"min separation {args.min_sep:g} m")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(
        [{"x": round(l["loc"].x, 3), "y": round(l["loc"].y, 3),
          "z": round(l["loc"].z, 3), "yaw": round(l["yaw"], 2), "kind": l["kind"]}
         for l in lamps], indent=1))
    print(f"[streetlights] transforms -> {args.out_json}")

    args.out_ue.parent.mkdir(parents=True, exist_ok=True)
    write_ue_script(lamps, args.out_ue.resolve(), args.blueprint,
                    headless=args.headless, level=args.level)
    print(f"[streetlights] editor script -> {args.out_ue}")

    if args.plot:
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        write_plot(lamps, carla_map, args.plot)

    print("\nNext: open complete_scene_3 in the UE editor and run\n"
          f"    exec(open(r\"{args.out_ue.resolve()}\").read())\n"
          "then save the level and re-cook with\n"
          '    make package ARGS="--packages=complete_scene_3"\n'
          "Re-cooking overwrites the installed OpenDRIVE -- copy\n"
          "maps/complete_scene_3.patched-20260825.xodr back over it afterwards.")


if __name__ == "__main__":
    main()
