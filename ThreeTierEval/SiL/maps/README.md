# complete_scene_3 OpenDRIVE snapshots

The file CARLA actually loads lives in the install and is **reverted by every
map re-import**:

    $CARLA_ROOT/CarlaUE4/Content/complete_scene_3/Maps/complete_scene_3/OpenDrive/complete_scene_3.xodr

These are durable copies, not what the server reads.

* `complete_scene_3.pristine-export.xodr` — the untouched 2026-08-17 RoadRunner
  export (identical to the `.xodr.bak` the tools restore from).
* `complete_scene_3.patched.xodr` — the same file after
  `tools/fix_light_poses.py`, `tools/strip_orphan_lights.py` and
  `tools/strip_orphan_roads.py`, i.e. what was running on 2026-08-21.

There is **no `.xosc`** for this map. TriTrack drives it with the
Bench2Drive/leaderboard route XML in `routes/cs3_routes.xml`, which is a
different format from OpenSCENARIO.

## The binary map package (not in git)

The cooked UE4 package is 307 MiB, so it is hosted in the shared cloud folder
rather than the repo.

| | |
|---|---|
| file | `complete_scene_3_e78db150c-dirty.tar.gz` |
| size | 321340640 bytes (307 MiB) |
| sha256 | `31f99e12ee85fef82da68f4cdb55f19a0ed0845cc06c550a6332ea30a56b0159` |
| built | 2026-08-21, CARLA 0.9.15 |
| link | _TODO: paste cloud folder URL here_ |

The `-dirty` suffix means the build tree had uncommitted changes at cook time;
`e78db150c` is the source commit it was cooked from.

### Restoring it on another machine

    export CARLA_ROOT=/path/to/carla_0.9.15

    # 1. verify the transfer before trusting a 307 MiB binary
    sha256sum -c <<< "31f99e12ee85fef82da68f4cdb55f19a0ed0845cc06c550a6332ea30a56b0159  complete_scene_3_e78db150c-dirty.tar.gz"

    # 2. the tar has CarlaUE4/ and Engine/ at top level, so it unpacks
    #    straight into the CARLA root
    tar xzf complete_scene_3_e78db150c-dirty.tar.gz -C "$CARLA_ROOT"

    # 3. REQUIRED: the package ships the pristine RoadRunner export, which
    #    undoes the traffic-light fixes. Re-apply the patched OpenDRIVE.
    cp maps/complete_scene_3.patched.xodr \
       "$CARLA_ROOT/CarlaUE4/Content/complete_scene_3/Maps/complete_scene_3/OpenDrive/complete_scene_3.xodr"

Step 3 is not optional. The xodr inside the tarball is
`bea319e4…` (= `complete_scene_3.pristine-export.xodr`); the runs on
2026-08-21 used `e9f31b3a…` (= `complete_scene_3.patched.xodr`).

### `configs/maps.json` travels now

It used to be gitignored because it held an absolute path, and had to be
recreated by hand on every machine. It is committed as of 2026-09-05: the
`xodr` is written as `${CARLA_ROOT}/...` and expanded by `tritrack/config.py`.
The only machine-specific file left is `tritrack.env` — see `MOVING.md`.

## The 2026-08-25 re-export

`complete_scene_3_patched_manual.xodr` is, despite the name, the **raw**
RoadRunner export of 2026-08-25 — none of the tool patches are in it. It is a
strict geometric superset of the 08-17 pristine export: all 296 planView
segments are byte-identical, plus 19 new ones on four junction connecting
roads — **36** and **49** (junction 30), **88** (junction 60), **128**
(junction 125). Those turns sit inside intersections that are already cooked,
so no re-import is needed to drive them.

Ids were renumbered: **signals +11, controllers +12** (e.g. pole 144 -> 155,
controller 176 -> 188). `tools/fix_light_poses.py` had the old ids hardcoded and
raised `KeyError: pole signal 144 not in this map` until they were updated.

The installed file after patching is `complete_scene_3.patched-20260825.xodr`
(md5 `03582fe33c07e40b1cf21d43f47ce996`). To rebuild it from the raw export:

    INST="$CARLA_ROOT/CarlaUE4/Content/complete_scene_3/Maps/complete_scene_3/OpenDrive/complete_scene_3.xodr"
    cp maps/complete_scene_3_patched_manual.xodr "$INST"
    cp maps/complete_scene_3_patched_manual.xodr "$INST.bak"   # tools only write a .bak if none exists
    python tools/fix_light_poses.py --apply
    python tools/strip_orphan_lights.py --map complete_scene_3 --apply   # default map is still complete_scene_2!
    python tools/strip_orphan_roads.py --map complete_scene_3 --apply

### Then delete signal 187 by hand

The re-export added a 9th traffic light, **signal 187** on new road 88, wired
into controller 191 (phase 3). It has `s~0 t=0 zOffset=0` — dead centre of the
lane at road level, with no pole paired to it — so it is a solid obstacle you
drive into rather than a mast. No tool removes it:
`strip_orphan_lights.py` returns early when the orphan list is empty (187 *is*
controlled, so it is never an orphan), and its `strip()` would leave the
dangling `<control signalId="187"/>` behind. Delete **both** references:

    <signal ... id="187" ...>...</signal>      in road 88's <signals>
    <control signalId="187" type=""/>          in controller 191

That returns junction 60 to the 8 lights / 4 phases it had before the
re-export. Road 88 itself stays drivable — the turn just has no light.

### And move the cached Traffic Manager map aside

The cooked package ships a **cached TM map** baked at import time:

    Content/complete_scene_3/Maps/complete_scene_3/TM/complete_scene_3.bin

`TrafficManagerLocal::SetupLocalMap()` prefers that cache over building from the
live OpenDRIVE, and `InMemoryMap::Load()` trusts it without validating. Once the
08-25 re-export renumbered every road id the cache stopped matching, a
`SimpleWaypoint` came back with a null inner waypoint, and
`InMemoryMap::SetUpSpatialTree()` dereferenced it:

    SIGSEGV in carla::traffic_manager::SimpleWaypoint::GetLocation()
      <- InMemoryMap::SetUpSpatialTree()   (InMemoryMap.cpp:371)
      <- InMemoryMap::Load()               (InMemoryMap.cpp:161)
      <- TrafficManagerLocal::SetupLocalMap()

It fires inside `client.get_trafficmanager()` — before the world is touched — so
`set_autopilot()` and every background-traffic scenario dies with it, from any
client build. The fix is simply:

    mv TM/complete_scene_3.bin TM/complete_scene_3.bin.stale-20260821

TM then builds from the live map in well under a second at this map's size.
Deleting roads alone does *not* invalidate the cache (the 08-21 patched file
dropped roads 18 and 22 and worked fine); it is the **renumbering** that breaks
it. The `.bin` comes back on any re-import, so re-check it then.

`Nav/complete_scene_3.bin` (the pedestrian navmesh) is baked the same way, but
the road geometry is unchanged between exports, so it is still valid — it only
matters if you spawn walkers.

## 2026-09-23: signals 161 and 162 are stop signs

`complete_scene_3.patched-20260923.xodr` (md5 `3a5c41910643a2e56b5fccca082cf91c`)
is the 08-25 patched file with two changes: signal 161 on connector road 66 —
the sign at the roundabout exit into junction 60, world (23.9, 5.1) — and
signal 162 on connector road 37 — the sign at the road-11 entry to junction 30,
world (13.4, 26.4) — are `Stop_DE` type 206 instead of `Yield_DE` type 205.
Done for `cs3_bench100` routes 8 and 5, see
`RUNNING_EVALS.md` "Route review 2026-09-23". This is the installed file since
that date; the previous one is kept as `<install>.xodr.bak-20260923-yield161`.
