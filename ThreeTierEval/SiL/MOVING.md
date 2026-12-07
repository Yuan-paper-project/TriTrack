# Moving TriTrack to another machine

Two things move, and they are independent:

| | what | size | how |
|---|---|---|---|
| **1** | the repo | ~120 MB | `git clone` |
| **2** | the CARLA install *with the map already cooked into it* | 31 GB | `rsync` |

`results/` (848 MB) is gitignored and deliberately does **not** travel.

The chosen strategy is to copy the whole CARLA install rather than re-import the
map on the target. See [Why copy the whole install](#why-copy-the-whole-install)
for the reasoning, and `MAP_RECONSTRUCTION_WORKFLOW.md` §"Moving the map to
another machine" for the rebuild-from-export path if you ever need it.

---

## 1. The repo

```bash
git clone https://github.com/KarmishthAnnauth/TriTrack.git
cd TriTrack
cp tritrack.env.example tritrack.env
$EDITOR tritrack.env          # set TRITRACK_CARLA_ROOT and TRITRACK_PYTHON
```

`tritrack.env` is the **only** file that should contain a path specific to one
machine. It is gitignored. Everything else — `configs/maps.json` included —
is machine-independent and travels with the clone.

Recreate the python environment:

```bash
conda env create -f environment.yml       # creates `zhiyuan_b2d`
```

> `environment.yml` is a corrected export, not a raw one. Three entries were
> wrong on the source machine and are annotated inline: `py-trees==0.8.3` and
> `xmlschema==1.0.18` resolved from `~/.local/lib/python3.10` (user site) rather
> than from the env, so `conda env export` never saw them — and `py_trees` is
> imported by 49 leaderboard/scenario_runner files, so an env without it fails
> immediately. `shapely` was recorded as 1.7.1 by a stale pip record while 2.1.2
> was what actually imported.
>
> `rdp` is listed as a dependency in several comments in this repo. Nothing
> imports it. It is not in `environment.yml`.

If the new machine also has packages in `~/.local` that shadow the env, run with
`PYTHONNOUSERSITE=1` to force the env's own copies.

**The SimLingo baseline env** is optional and separate. The model tree and its
2.6 GB checkpoint are not part of this move, but the recipe for its interpreter
is recorded anyway, because that is the part that is hard to reconstruct later:

```bash
conda env create -f environment-simlingo.yml     # creates `simlingo`
```

It carries the same two corrections, and two additional hazards documented in
its header: `torch`/`torchvision` are CUDA-12.8 local-version wheels that do not
exist on plain PyPI (hence the pinned `--extra-index-url`), and `flash-attn`
compiles against the installed torch — it is the line most likely to fail, and
needs `--no-build-isolation` if it does.

## 2. The CARLA install

```bash
# from the old machine — trailing slash on the source matters
rsync -aHAX --info=progress2 \
    /path/to/carla_0.9.15/ \
    <user>@<host>:/path/on/target/carla_0.9.15/
```

This carries `CarlaUE4/Content/complete_scene_3/` (267 MB) already cooked,
including the patched OpenDRIVE, so **none** of the import, traffic-light or
material steps are needed. Then point `TRITRACK_CARLA_ROOT` in `tritrack.env` at
the new location.

Two things to check on the target afterwards, both documented in
`maps/README.md`:

* **The Traffic Manager cache.** `Maps/complete_scene_3/TM/complete_scene_3.bin`
  must still match the installed road ids. It does if you copied the install
  as-is; it does not after any re-import. A stale cache segfaults inside
  `client.get_trafficmanager()`, before the world is touched.
* **`Nav/complete_scene_3.bin`** is a 40-byte stub, so there is no ambient
  pedestrian traffic and `WalkerAIController` cannot path. Scenario walkers are
  unaffected. This is expected, not a symptom of a bad copy.

## 3. Verify

```bash
python tools/validate_setup.py     # offline: install, map, xodr, routes, triggers
./run_eval.sh --smoke              # live: autopilot on routes/cs3_devtest.xml
```

`validate_setup.py` is the acceptance gate. On a correct move it reports
**11 failures, 0 warnings** — and all 11 are pre-existing content issues, not
move problems:

* **9** routes in `tritrack_devtest.xml` / `tritrack_routes.xml` target the
  superseded `complete_scene_2` while the default map is now `complete_scene_3`.
* **2** scenario triggers (`ConstructionObstacleTwoWays_3`,
  `PedestrianCrossing_7`) project into a junction.

Anything else failing is a real problem with the move. In particular a failure
in the `--- installation ---` or `--- python environment ---` block means
`tritrack.env` or the conda env is wrong.

---

## Why copy the whole install

The cooked map package is build-specific. Dropping
`Content/complete_scene_3/` into a *different* CARLA build was tried on
2026-09-02 and the map loaded with **missing road, lane and terrain materials**,
because the package is `use_carla_materials: true` and cannot bind another
build's material assets.

Copying the entire install sidesteps this completely: the cooked assets and the
build they were cooked against stay together, so there is no compatibility
question to get wrong. It costs 31 GB and needs no Unreal toolchain on the
target — which matters, because none of the CARLA source trees on the target
machine is compiled, and completing one would require the carla-patched
UnrealEngine 4.26 fork (~80–100 GB built), not stock 4.26.0-release.

**The known cost:** this build carries the tick-handshake race — it wedges at
routes 1–8, where the `fail2drive` 0.9.15.2 build completes 25/25. If that
becomes the binding constraint, the rebuild path in
`MAP_RECONSTRUCTION_WORKFLOW.md` re-imports the map against a different build,
and §"The material problem has a one-line fix" there records how to avoid the
missing-material result.
