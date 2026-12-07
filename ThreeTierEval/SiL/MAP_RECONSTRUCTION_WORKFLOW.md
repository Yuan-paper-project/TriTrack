# complete_scene_2 — CARLA map notes

Working notes for the RoadRunner → CARLA 0.9.15 pipeline.

- Source project (0.9.16-dev):  `$CARLA_SRC`
- Target package install:       `$CARLA_ROOT`
- RoadRunner export:            `$RR_EXPORT`
- Package name:                 `complete_scene_2`
- Map package path:             `/Game/complete_scene_2/Maps/complete_scene_2/complete_scene_2`

Everything below §0–§5 documents the pipeline as worked out on `complete_scene_2`
and still applies. **Active work has since moved to `complete_scene_3`** — see
"Status / resume point" below for where that stands.

---

## Status / resume point (2026-08-17)

`complete_scene_3` is a re-export of the same RoadRunner scene, superseding
`complete_scene_2` as the map currently being worked on. Package path:
`/Game/complete_scene_3/Maps/complete_scene_3/complete_scene_3`. RoadRunner export
now lands in `RoadRunner/F1tenth/Exports/` (not the old `Scenes/Export/` path —
RoadRunner's export target changed at some point; always verify with `find`/mtime
before staging, since exports have also landed in stray locations like
`Karmishth/complete_scene_2/` and empty dirs named after the scene).

**Done for `complete_scene_3`:**
- Bollard material renamed in RoadRunner (`metal_signalFrame_rrx_Prop` →
  `Frame_rrx_Prop`, no `sign`/`light` substring) — bollards now import and are
  correctly placed in the level (confirmed present in the `.umap`).
- Fixed a separate, unrelated broken reference from the same RoadRunner
  session: the placed `Signal_3Light_Bare01` traffic-light-pole prop had been
  accidentally renamed to `Signal_3_Light_Bare01` (extra underscore) in the
  Asset Library, breaking all 13 placements ("Asset files are missing" on
  export). Fixed by renaming the asset back via the RoadRunner Asset Library UI.
- 4 translucent facade materials fixed (§3.1) — `Blend Mode → Opaque` on
  `facade_{8,11,13,15}_facade_texture0_Prop`.
- Sidewalk material reverted to `Concrete1_Sidewalk` (§3.2, option A).
- Packaged, installed into `carla_0.9.15`, and live-verified with
  `manual_control.py` on port 2500 — bollards visible, map loads correctly by
  full path `/Game/complete_scene_3/Maps/complete_scene_3/complete_scene_3`.
- **Traffic light position/orientation fixed** (2026-08-21, re-applied to the
  08-25 re-export). Root cause: RoadRunner exports *two* unrelated `<signal>`
  records per physical light, told apart only by `userData` — a **pole**
  (`vectorSignal signalId=...`, carrying the pose you set in the viewport:
  `t` up to 2.9 m lateral, `zOffset` 1.3-3.0 m of mast height) and a **gate**
  (`vectorSignal gateId=... turnRelation=...`, a lane manoeuvre with no pose at
  all — every gate is written `t="0" zOffset="0"`). CARLA builds its lights from
  the `<controller>` elements, and controllers reference **gates**, so
  `MapBuilder::ComputeSignalTransform` placed each light at
  `GetDirectedPointInNoLaneOffset(s)` — dead centre of the carriageway, lying on
  the road surface — while the poles were never spawned at all
  (`SpawnTrafficLights` only takes signals that belong to a controller or sit on
  a non-junction road; poles are neither). Nothing in any exported file links a
  pole to a gate — that pairing lives only in the `.rrscene` — so it is spelled
  out in the `PAIRING` table in `tools/fix_light_poses.py`, which is the one
  thing there you may need to correct by eye. `tools/fix_light_poses.py --apply`
  solves for the `(s, t)` on each gate's own road that lands on its pole's world
  position and rewrites `s`/`t`/`zOffset`/`hOffset`, mirroring
  `ComputeSignalTransform` exactly (including `ApplyLateralOffset(-t)`), then
  drops the 12 pole records CARLA never spawns. Moving `s` does **not** move the
  stop line: `UTrafficLightComponent::InitializeSign` rebuilds the trigger box
  from lane topology (the junction road's single non-junction predecessor), which
  is independent of `s`.

  This is a **patch to the installed `.xodr`, not a fix in RoadRunner**, so every
  re-import reverts it and it must be re-applied. The full re-apply sequence —
  including `strip_orphan_lights.py`, `strip_orphan_roads.py`, the hand-deletion
  of signal 187 that the 08-25 re-export added, and the stale Traffic Manager
  `.bin` that must be moved aside after an id renumbering — is in
  `maps/README.md`.

**Corrected understanding of §0** (worth reading before touching this again):
`ValidateStaticMesh()`'s `sign`/`light` name filter does **not** block a mesh from
being *imported* — all meshes (including sign/light/bollard ones) become real
`.uasset` content regardless. What it actually gates is `SpawnMeshesToWorld()` —
whether a mesh gets **placed as an actor in the level**. Sign/light-named meshes
import fine but are deliberately never placed, because CARLA spawns its own
functional signs/lights from the `.xodr` `<signal>` records instead. Confirmed
CARLA only has real substitutes for `Stop_DE`(206)/`Yield_DE`(205)/
`MaxSpeed_*_DE`(274)/traffic lights(1000011) — `TrafficLightManager.cpp`'s
constructor has no blueprint for `MaxSpeedZone_End_30_DE`, `Roundabout_DE`,
`PriorityRoad_DE`, `PriorityRoad_Intersection_DE`,
`PriorityOverOncomingTraffic_DE`, `UncontrolledIntersection_DE`,
`NoStraight_DE`, `StraightOrRight_DE`, or `WorkInProgress_DE` — these are a
genuine CARLA content gap, not fixable from RoadRunner. Their mesh assets do
still import successfully and could in principle be dragged into the level
manually as decorative-only static props if ever wanted.

**Open — pick up here next session:**
- [ ] Everything still outstanding from the original `complete_scene_2` TODO
      list below, now equally applicable to `complete_scene_3` (not yet
      redone against `complete_scene_3` specifically): strip alpha from the
      facade atlas in RoadRunner (§4.1, durable fix vs. redoing §3.1 every
      re-import), cap building roofs (§4.2), delete the duplicate old-map
      import so bare `load_world()` is unambiguous (§5), empty pedestrian
      navmesh (only matters if walkers are needed).

---

## Original TODO (complete_scene_2 — superseded by the above for current work)

- [x] ~~Bollards are being silently dropped — rename their material in
      RoadRunner.~~ Done for `complete_scene_3`, see above.
- [x] ~~Fix the 4 translucent facade materials in the editor — §3.1.~~ Done
      for `complete_scene_3`.
- [x] ~~Revert the sidewalk material to `Concrete1_Sidewalk` — §3.2.~~ Done
      for `complete_scene_3`.
- [ ] **Strip alpha from the facade atlas in RoadRunner** so §3.1 stops recurring on every
      re-import — §4.1.
- [ ] **Cap the building roofs in RoadRunner** if top-down views matter — §4.2.
- [ ] **Delete the duplicate old map** from the editor-route import so a bare
      `load_world('complete_scene_2')` is unambiguous — §5, last item.
- [ ] **Pedestrian navmesh is empty** (~40 bytes). Only worth chasing if you need walkers.

---

## 0. Quick answers

**Collisions — yes, on everything.**
`PrepareAssetsForCookingCommandlet.cpp:214-219` sets, for every mesh it spawns:

```cpp
UBodySetup *BodySetup = MeshAsset->BodySetup;
if (BodySetup) {
  BodySetup->CollisionTraceFlag = CTF_UseComplexAsSimple;
  MeshAsset->MarkPackageDirty();
}
```

Verified present in the cooked assets:

| mesh | BodySetup | trace flag |
|---|---|---|
| `Roads_Road_Layer0` | yes | `CTF_UseComplexAsSimple` |
| `Roads_Sidewalk_Layer0` | yes | `CTF_UseComplexAsSimple` |
| `_Prop_4203` (facade) | yes | `CTF_UseComplexAsSimple` |
| `reconstruction_2_..._Prop` (building) | yes | `CTF_UseComplexAsSimple` |

Complex-as-simple means collision uses the render mesh triangles directly — accurate,
but more expensive than primitive collision. Fine at this map's size.

**Road signs — the RoadRunner sign meshes did NOT survive, by design.**
`ValidateStaticMesh()` (`PrepareAssetsForCookingCommandlet.cpp:28-49`) rejects any mesh
whose **asset name or any material name** contains `light` or `sign` (case-insensitive):

```cpp
if (AssetName.Contains(TEXT("light"), ESearchCase::IgnoreCase) ||
    AssetName.Contains(TEXT("sign"),  ESearchCase::IgnoreCase))
  return false;
// ...same test against every material name
```

That is why `Static/Terrain` went from **161 meshes in the project to 19 in the package**.
Excluded: all `*_Sign` meshes, all `*_Signal` meshes, all `light_*` meshes, and the
`Metal_CyclinderPost_*` bollards — the bollards get caught because their material is
`metal_signalFrame_rrx_Prop`, which contains "sign".

This is intentional. CARLA does not want dumb static meshes for signage; it spawns its own
**functional** traffic lights and signs from the OpenDRIVE `<signal>` records. Your `.xodr`
declares 44 of them:

```
13x Signal_3Light_Bare01     5x Yield_DE            3x MaxSpeed_30_DE
 2x StopLine                 2x Roundabout_DE       1x Stop_DE
 1x PriorityRoad_DE          1x PriorityRoad_Intersection_DE
 1x NoStraight_DE            1x StraightOrRight_DE  1x WorkInProgress_DE
 1x UncontrolledIntersection_DE   1x PriorityOverOncomingTraffic_DE
 1x WaitingLine              8x (unnamed)
```

So you get working traffic lights and signs — they just use CARLA's meshes, not
RoadRunner's. Nothing to fix unless you specifically want the RoadRunner artwork, in which
case you'd have to rename the meshes/materials to avoid the words `light` and `sign`, and
you'd get non-functional props.

**The bollards are a genuine loss, though — see TODO.** Losing the sign and signal meshes is
intended; losing `Metal_CyclinderPost_*` is not. They are caught only because their material
is named `metal_signalFrame_rrx_Prop`. Renaming that material in RoadRunner brings them back.

---

## 1. Recreating the map from a RoadRunner export

This is the flow that actually produced a working, textured map. Do not use the Unreal
editor's "Import Into Level" — see §5.

### 1.1 Export from RoadRunner

Export the scene as **FBX + OpenDRIVE**. You need, with matching basenames:

```
complete_scene_2.fbx
complete_scene_2.xodr
```

plus every texture the FBX references (`.png` / `.jpg`). The FBX is ~900 KB, so textures
are **not** embedded — it references them externally by filename and they must sit in the
same directory or materials come through untextured.

### 1.2 Stage into the source project

```bash
cd $CARLA_SRC
mkdir -p Import/complete_scene_2
cp $RR_EXPORT/complete_scene_2.fbx  Import/complete_scene_2/
cp $RR_EXPORT/complete_scene_2.xodr Import/complete_scene_2/
cp $RR_EXPORT/*.png                 Import/complete_scene_2/
cp $RR_EXPORT/*.jpg                 Import/complete_scene_2/
```

61 files, ~82 MB. A subfolder is fine — `Import.py` walks subdirectories (`os.walk`).
Clear out any stale `.fbx` / `.tar.gz` from previous runs first.

### 1.3 Import

```bash
cd $CARLA_SRC
make import ARGS="--package complete_scene_2"
```

CARLA materials are **on by default**; `--no-carla-materials` is the opt-out flag.

This produces `Content/complete_scene_2/` with:

```
Config/complete_scene_2.Package.json
Maps/complete_scene_2/complete_scene_2.umap
Maps/complete_scene_2/OpenDrive/complete_scene_2.xodr
Maps/complete_scene_2/Nav/complete_scene_2.bin      <- pedestrian navmesh
Maps/complete_scene_2/TM/complete_scene_2.bin       <- traffic manager
Static/{Road,RoadLine,SideWalk,Terrain}/complete_scene_2/
```

Two log messages are **benign** and expected:
- `'/Game/Carla/Maps/BaseMap/BaseMap' failed to save` — BaseMap is the read-only template
  the map is built from; the commandlet deliberately reverts it afterwards.
- `Unable to Check Out From Source Control` — no source control; `-nosourcecontrol` is passed.

### 1.4 (optional) Editor edits — see §2 and §3

### 1.5 Package

```bash
cd $CARLA_SRC
make package ARGS="--packages=complete_scene_2"
```

Output: `Dist/complete_scene_2_<tag>.tar.gz` (~293 MB).

Sanity-check before installing:

```bash
tar -tzf Dist/complete_scene_2_*.tar.gz | grep -E "complete_scene_2.*(umap|Layer0)"
```

You want `complete_scene_2.umap` **and** the `*_Layer0` meshes. Also confirm the CARLA
materials survived the cook — this is the check that distinguishes a good build from a
silently broken one:

```bash
mkdir -p /tmp/chk && tar -xzf Dist/complete_scene_2_*.tar.gz -C /tmp/chk \
  CarlaUE4/Content/complete_scene_2/Maps/complete_scene_2/complete_scene_2.umap
strings /tmp/chk/CarlaUE4/Content/complete_scene_2/Maps/complete_scene_2/complete_scene_2.umap \
  | grep GenericMaterials
```

Expect four hits: `M_Road_03_Tiled_V2`, `MI_LargeLandscape_Grass`, `MI_largeM_tile02`,
`M_Road_03_LMW`. Zero hits means materials were not applied and the map will render as
grey/checkerboard.

### 1.6 Install into the 0.9.15 package

```bash
rm -f $CARLA_ROOT/Import/*.tar.gz          # clear stale builds
cp $CARLA_SRC/Dist/complete_scene_2_*.tar.gz \
   $CARLA_ROOT/Import/
cd $CARLA_ROOT
./ImportAssets.sh
```

`ImportAssets.sh` globs **every** `.tar.gz` under `Import/`, so always clear old ones.

### 1.7 Run

```bash
cd $CARLA_ROOT
DISPLAY=:1 ./CarlaUE4.sh -carla-rpc-port=2000 -quality-level=Epic
```

Client — must be the **0.9.15** client; a mismatched client segfaults rather than erroring:

```bash
PYTHONPATH= $TRITRACK_PYTHON your_script.py
```

Load by **full path** (a bare `'complete_scene_2'` is ambiguous while the old
`/Game/Carla/Maps/complete_scene_2/...` import is still installed):

```python
world = client.load_world('/Game/complete_scene_2/Maps/complete_scene_2/complete_scene_2')
```

---

## 2. What to load in the Unreal editor

```bash
cd $CARLA_SRC
make launch
```

Then in the Content Browser:

**The map** (open this to edit actors / materials on placed meshes):

```
/Game/complete_scene_2/Maps/complete_scene_2/complete_scene_2
```

**The four translucent facade material instances** (§3.1):

```
/Game/complete_scene_2/Maps/complete_scene_2/facade_8_facade_texture0_Prop
/Game/complete_scene_2/Maps/complete_scene_2/facade_11_facade_texture0_Prop
/Game/complete_scene_2/Maps/complete_scene_2/facade_13_facade_texture0_Prop
/Game/complete_scene_2/Maps/complete_scene_2/facade_15_facade_texture0_Prop
```

**For the sidewalk revert** (§3.2) — actor in the map World Outliner:

```
complete_scene_2_Roads_Sidewalk_Layer0
```

and the material to assign back to it:

```
/Game/complete_scene_2/Maps/complete_scene_2/Concrete1_Sidewalk
```

After any edit: **File → Save All**, close the editor, then §1.5.

---

## 3. Editor fixes

### 3.1 Translucent facades

**Symptom:** you can see straight through several building fronts, from both sides.

**Cause:** RoadRunner exported four of the five `*_facade_texture0_Prop` material
instances with `BLEND_Translucent`. They all sample the shared atlas `texture_0`, which
carries an alpha channel; RoadRunner's exporter flags a material translucent when the
sampled texture has alpha.

```
facade_1_facade_texture0_Prop      BLEND_Opaque        <- the one that renders correctly
facade_8_facade_texture0_Prop      BLEND_Translucent   <- fix
facade_11_facade_texture0_Prop     BLEND_Translucent   <- fix
facade_13_facade_texture0_Prop     BLEND_Translucent   <- fix
facade_15_facade_texture0_Prop     BLEND_Translucent   <- fix

facade_*_facade_plain1_Prop (all 5)   BLEND_Opaque     (fine)
reconstruction_*_Prop_1     (all 5)   BLEND_Opaque     (fine)
```

Affected buildings — 6 of 7 facade props, sharing 4 materials:

| mesh | material |
|---|---|
| `_Prop_1` | `facade_8_facade_texture0_Prop` |
| `_Prop_2` | `facade_11_facade_texture0_Prop` |
| `_Prop_3` | `facade_13_facade_texture0_Prop` |
| `_Prop_4`, `_Prop_4202`, `_Prop_4203` | `facade_15_facade_texture0_Prop` |
| `_Prop` | `facade_1_facade_texture0_Prop` (already opaque) |

**Fix:** for each of the four, open the material instance and under
**Details → Material Property Overrides** tick **Blend Mode** and set it to **Opaque**.

Use **Masked** instead only if a facade genuinely needs cutout holes — check one in the
editor first. For solid building fronts, Opaque is correct.

### 3.2 Sidewalk material reverted to RoadRunner's

**Symptom:** the sidewalk uses CARLA's tile material instead of your `Concrete1_Sidewalk`.

**Cause:** `PrepareAssetsForCookingCommandlet.cpp:249-253` —

```cpp
else if (AssetName.Contains(SSTags::R_SIDEWALK1) || AssetName.Contains(SSTags::R_SIDEWALK2))
{
  MeshActor->GetStaticMeshComponent()->SetMaterial(0, SidewalkNodeMaterialInstance); // MI_largeM_tile02
  MeshActor->GetStaticMeshComponent()->bReceivesDecals = false;
}
```

`R_SIDEWALK2 = "Roads_Sidewalk"`, and the mesh is `complete_scene_2_Roads_Sidewalk_Layer0`,
so it matches. The road swap uses the separate `R_ROAD1/R_ROAD2` branch and is unaffected
by anything below.

**Fix (option A — per-import, no rebuild):** in the map, select
`complete_scene_2_Roads_Sidewalk_Layer0`, set **Element 0** back to `Concrete1_Sidewalk`,
and re-tick **Receives Decals** (the code turns it off). Save All. Must be redone after
every `make import`.

**Fix (option B — permanent, needs a rebuild):** delete or comment those five lines in
`PrepareAssetsForCookingCommandlet.cpp` and rebuild the editor. Survives re-imports —
better if you iterate on the RoadRunner export.

**Option C — renaming the mesh in RoadRunner so it doesn't match the tag — is NOT
recommended:** the same tag drives folder placement *and* semantic-segmentation labelling,
so the sidewalk would stop being labelled as sidewalk in semseg output.

---

## 4. RoadRunner-side fixes (durable — survive re-imports)

1. **Facade alpha.** Strip the alpha channel from the facade atlas (`texture_0*.png`), or
   set those facade materials to opaque in RoadRunner before export. Removes the need for
   §3.1 entirely.

2. **Building roofs.** The `_Prop_*` facades and `reconstruction_*` photogrammetry meshes
   are open shells with no roof geometry — from directly overhead the top face is the
   facade texture smeared vertically, which reads as flat white. Known issue; only visible
   top-down. Cap them in RoadRunner if you need clean overhead views. Alternatively hide
   them at runtime for top-down capture:
   `world.enable_environment_objects(ids, False)` on the `reconstruction_*` / `_Prop_*`
   objects from `world.get_environment_objects()`.

3. **Sidewalk material** — see §3.2 option C, and why it's not recommended.

---

## 5. Gotchas

**Do not use the editor's "Import Into Level" for the map.** It produces an
`FbxScene_<name>` blueprint and never runs `PrepareAssetsForCooking`, so the meshes are
never spawned as `StaticMeshActor`s and never get CARLA materials. Symptom: geometry either
vanishes from the cooked package entirely, or renders as a grey checkerboard
(`WorldGridMaterial`). Cost us several failed builds.

**Never re-run `make import` after editor edits.** `PrepareMapsForCooking`
(`PrepareAssetsForCookingCommandlet.cpp:570-585`) always loads BaseMap fresh, spawns the
meshes, and `SaveWorld`s over your map — every editor change is silently destroyed. Correct
order is always: `make import` → edit → `make package`.

**Close all UE4 editors before `make package`** if a cook behaves oddly. Not proven to be a
cause here (the 14:32 build succeeded with an editor open), but it removes a variable.

**Assets cannot be relocated with `mv`/`cp`.** A `.uasset`'s identity is its path under
`Content/`, and references store that path inside the binary. Moving files in a shell
breaks every reference. Use the editor's right-click → **Move To**, which writes redirectors
and fixes up referencers.

**Fog washes the scene out.** Default weather here is `fog_density=2.0`,
`fog_distance=0.8` — fog starting 0.8 m from the camera bleaches anything past ~10 m. Not a
texture problem. Runtime-only; resets on restart:

```python
wx = carla.WeatherParameters.ClearNoon
wx.fog_density = 0.0; wx.fog_distance = 0.0; wx.fog_falloff = 0.0
world.set_weather(wx)
```

**Pedestrian navigation is effectively absent.** `Nav/complete_scene_2.bin` cooks to ~40
bytes — RecastBuilder runs but produces an empty navmesh. Vehicles, traffic manager and the
road network are unaffected.

**Server stability.** Two segfaults observed under camera-sensor churn, the second with
`VK_ERROR_DEVICE_LOST` in `VulkanRHI` plus `MESA: Driver does not support the 0x7d67 PCI ID`
(the RTX 5080). Looks like a driver/UE4.26 mismatch, not a map problem. If it bites, try
`-opengl`, `-RenderOffScreen`, or `-quality-level=Low`.

**Two maps named `complete_scene_2` are currently installed.** The old broken editor-route
import is still at `/Game/Carla/Maps/complete_scene_2/complete_scene_2`. Always load by
full path until it's removed:

```
/Game/complete_scene_2/Maps/complete_scene_2/complete_scene_2    <- the good one
```

Cleanup, when you're ready, is to delete from `carla_0.9.15`:
`CarlaUE4/Content/Carla/Maps/complete_scene_2/`,
`CarlaUE4/Content/Carla/Maps/FbxScene_complete_scene_2.*`, and the ~119 loose
material/texture `.uasset` files in `CarlaUE4/Content/Carla/Maps/`.

---

## Moving the map to another machine (verified 2026-09-02)

### Which export is the real one — read this first

`Exports/` contains **two** exports and the names are misleading. The installed
`complete_scene_3` map was built from the file named **`complete_scene_2.*`
(Aug 25)**, not `complete_scene_3.*` (Aug 17). Verified by id-set containment
against the installed OpenDRIVE:

| candidate | roads | signals | patched map is a subset of it? |
|---|---|---|---|
| `Exports/complete_scene_2.xodr` (Aug 25) | 71 | 45 | **yes** — roads missing only `{18, 22}`, signals only removed | 
| `Exports/complete_scene_3.xodr` (Aug 17) | 67 | 44 | no — 25 road ids differ, 14 signals would be invented |

The two `.fbx` are different files (`e7f36749…` vs `5f50110d…`) despite matching
sizes. Importing the Aug-17 one gives a different road network, and since routes,
scenario placements and the light patch all key off **road ids**, everything
downstream silently breaks. Rename the Aug-25 export to `complete_scene_3.*` at
import time so the town name stays what `routes/*.xml` and `configs/maps.json`
reference.

### You do not need to redo the traffic-light work

`maps/complete_scene_3.patched-20260825.xodr` (in git) **is** the patched
OpenDRIVE, byte-identical to the installed one. Its delta from the Aug-25 export
is exactly the three tools and nothing hand-edited:

- roads: subset, missing `{18, 22}` -> `strip_orphan_roads.py`
- signals: subset, 14 removed, **0 added** -> 12 pole records
  (`fix_light_poses.py --apply`) + 2 orphan lights (`strip_orphan_lights.py`)
- the 8 gate lights are rewritten in place (`s`/`t`/`zOffset`/`hOffset`)

So after importing, just copy that file over the installed OpenDRIVE and restart
the server — traffic lights are respawned from the `.xodr` on every world load,
so no re-import is needed. **Do not re-run `fix_light_poses.py` on it**; it is
not idempotent and fails with `KeyError: pole signal 155` when already patched
(that error means "already done", not "broken").

### Unreal-editor edits (building positions/scale) live in the .umap

Anything changed **in the UE editor** — building transforms, scales, actor
placement — is stored in the level, not in the RoadRunner export. Re-importing
the `.fbx` rebuilds the level from scratch and **loses all of it**.

The only portable copy is the **uncooked** source content:

    ~/Zhiyuan/carla/Unreal/CarlaUE4/Content/complete_scene_3/   (127 MB)
        Maps/complete_scene_3/complete_scene_3.umap             1.5 MB
        Maps/  113 uassets -> facade_*, reconstruction_*  = the buildings
        Static/{Terrain(162),Road,RoadLine,SideWalk}

The cooked `.umap` shipped in the install is only 89 KB and is build-specific, so
it is **not** a substitute on a machine with a different CARLA.

Consequence: **a new machine with a different CARLA needs a CARLA _source_
build**, not just a packaged release. Copy the folder above into its
`Unreal/CarlaUE4/Content/complete_scene_3/`, verify in the editor, then

    make package ARGS="--packages=complete_scene_3"

which cooks *your* level against *that* build — preserving the building edits and
fixing the missing-material problem in one step. You do not need the whole 68 GB
source project, only that content folder.

**Check before wiping the old machine:** the source `.umap` was last saved
`2026-08-21 11:38`. Edits made after that (or never saved) are not in it.

**Why the dates look odd:** the installed map is Aug-21 *cooked geometry* plus
the Aug-25 *patched OpenDRIVE* swapped in afterwards — the level was never
re-cooked on Aug 25. So the `.umap` is legitimately older than the export the
road network came from.

### What to copy

1. **Fast path — the cooked package (267 MB):**
   `carla_0.9.15/CarlaUE4/Content/complete_scene_3/`. Drop into the new install's
   `Content/`. Only works if the new machine runs the *same* CARLA build —
   cooked assets are build-specific. Proven on 2026-09-02: this package loaded on
   the `fail2drive` 0.9.15.2 build but rendered with **missing road/lane/terrain
   materials**, because it is `use_carla_materials: true` and cannot bind that
   build's material assets.
2. **Robust path — the Aug-25 RoadRunner export (~101 MB):**
   `Exports/complete_scene_2.{fbx,xodr,rrdata.xml,geojson}` **plus the 78 shared
   texture/material files in that folder** (do not cherry-pick — they are why it
   is 101 MB). Re-import with `ImportAssets.sh` to cook against the new build.
3. **Only to edit the scene:** the 1.9 GB RoadRunner project at
   `RoadRunner/F1tenth/`.

### After the import, on the new machine

- Copy `maps/complete_scene_3.patched-20260825.xodr` over the installed
  OpenDRIVE (see above).
- **Move the TM cache aside**: `Maps/complete_scene_3/TM/complete_scene_3.bin`
  -> `.bin.stale`. A cache baked for different road ids segfaults
  `get_trafficmanager()` inside `libcarla`, before the world is touched.
- `configs/maps.json` no longer needs recreating: it is committed, and its
  `xodr` is written as `${CARLA_ROOT}/...` which `tritrack/config.py` expands.
  Only `tritrack.env` is machine-specific now — see `MOVING.md`.
- The pedestrian nav mesh `Nav/complete_scene_3.bin` is a **40-byte stub**
  (0 tiles) versus 2-4 MB for a stock town, so there is no ambient pedestrian
  traffic and `WalkerAIController` cannot path. Scenario walkers still work —
  they are spawned at explicit transforms and driven by behaviours.

### The material problem has a one-line fix

The 2026-09-02 attempt to drop the cooked package into the `fail2drive` build
rendered with missing road, lane and terrain materials. The cause is in
`PrepareAssetsForCookingCommandlet.cpp`: **every** CARLA material substitution —
marking, road, terrain, sidewalk, curb, gutter — sits inside one guard at line
223,

```cpp
if (bUseCarlaMaterials)
{
  ...
  else if (AssetName.Contains(SSTags::R_SIDEWALK1) || AssetName.Contains(SSTags::R_SIDEWALK2))
  {
    MeshActor->GetStaticMeshComponent()->SetMaterial(0, SidewalkNodeMaterialInstance);
```

fed from `use_carla_materials` in the package's `Config/*.Package.json`
(line 423). With it `true`, the cooked map references *that build's* material
assets, which is exactly what fails to bind on a different build.

Setting it to **`false`** before re-importing fixes two separate problems at
once:

1. the cross-build material dependency disappears — RoadRunner's own materials
   are kept, so there is nothing to fail to bind;
2. **§3.2 becomes unnecessary.** The sidewalk swap that reverts
   `Concrete1_Sidewalk` to CARLA's tile material is the `R_SIDEWALK2` branch
   above, inside the same guard. It stops happening, so the per-import editor
   fix is no longer needed.

That leaves **§3.1** (four translucent facade materials) as the only remaining
editor-only fix — and §4.1 already gives an editor-free equivalent: strip the
alpha channel from the facade atlas `texture_0{,_1..4}.png` in the export before
importing. All five files are in `Exports/` (~29 MB).

**Consequence:** with `use_carla_materials: false` plus the alpha strip, both
editor fixes have editor-free equivalents, so a **packaged CARLA release is
enough** to rebuild this map. The claim above that a new machine "needs a CARLA
*source* build" holds only for preserving arbitrary `.umap` edits; it does not
apply to the two fixes actually documented in §3.
