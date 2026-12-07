# TriTrack

A Bench2Drive / CARLA-leaderboard style evaluation framework for driving VLAs on
a **custom digital-twin map** in CARLA 0.9.15.

The stock leaderboard assumes a stock CARLA town. TriTrack keeps the stock
evaluator, scoring and scenario machinery — the numbers stay comparable to
published Bench2Drive results — and adds the parts a custom map needs: map
resolution, offline route authoring against the map's own OpenDRIVE, a place to
put your own scenarios, preflight validation and reporting.

```
TriTrack/
├── run_eval.sh              entrypoint — environment + evaluator
├── tritrack/                the framework
│   ├── config.py            paths and the map registry
│   ├── patches.py           the 4 runtime patches to the vendored leaderboard
│   ├── run_evaluation.py    wrapper around leaderboard_evaluator.main()
│   ├── routegen.py          offline route generation / verification
│   └── report.py            results.json -> Driving Score / Success / ability tables
├── scenarios/     <-- PUT YOUR SCENARIO CLASSES HERE (see scenarios/README.md)
├── routes/                  route XMLs (generated, editable)
├── tools/
│   ├── make_routes.py       generate a route set for a map
│   ├── inspect_map.py       map facts, route poses, trigger snapping, plots
│   ├── validate_setup.py    preflight (offline) — run before every session
│   └── probe_sim.py         preflight (live sim) — spawn, drive, traffic lights
├── configs/                 optional maps.json / abilities.json overrides
├── results/                 run outputs (gitignored)
└── Bench2Drive/             vendored upstream, unmodified
```

## The map

| | |
| --- | --- |
| name | `complete_scene_3` (default; supersedes `complete_scene_2`) |
| Unreal path | `/Game/complete_scene_3/Maps/complete_scene_3/complete_scene_3` |
| OpenDRIVE | `$CARLA_ROOT/CarlaUE4/Content/complete_scene_3/Maps/complete_scene_3/OpenDrive/complete_scene_3.xodr` |
| size | ~108 x 65 m, 6 junctions, mean lane width 3.3 m, 25 mph town roads |
| build notes | `MAP_RECONSTRUCTION_WORKFLOW.md` |

Both twins are registered in `tritrack/config.py` and in `configs/maps.json`;
`complete_scene_2` is kept only because 9 legacy routes still reference it. To
evaluate on a further twin, add a `MapSpec` there (or a `configs/maps.json`
entry) and everything else — route generation, validation, evaluation — works
unchanged. Paths in `configs/maps.json` may use `${CARLA_ROOT}` and
`${TRITRACK_ROOT}`, which is what lets that file be committed.

## Quick start

```bash
cd /path/to/TriTrack

# 0. once per machine: see MOVING.md
cp tritrack.env.example tritrack.env     # set TRITRACK_CARLA_ROOT, TRITRACK_PYTHON
PY=$(sed -n 's/^TRITRACK_PYTHON=//p' tritrack.env)

# 1. preflight (offline, seconds)
$PY tools/validate_setup.py

# 2. preflight (live sim, ~1 min): spawn on the route, drive, list traffic lights
$PY tools/probe_sim.py --routes routes/cs3_devtest.xml --drive

# 3. smoke test: CARLA's own autopilot on the dev route (starts CARLA itself)
./run_eval.sh --smoke

# 4. your agent, full route set
./run_eval.sh --agent /path/to/my_agent.py \
              --routes routes/cs3_routes.xml

# 5. numbers
$PY -m tritrack.report results/<run-id>.json --markdown results/<run-id>.md
```

### Ports — this workstation is shared, and it matters more than it sounds

**Never run on port 2000.** Another user's `vedgar-vedgar_server-1` Docker
container polls 2000 continuously with a mismatched CARLA client. It connects to
whatever server is listening there, calls `load_world()`, and destroys the hero
actor mid-run. What you see is:

* `ERROR: Invalid session: no stream available with id 2`, millions of lines,
* `RuntimeError: A sensor took too long to send their data`,
* `unable to attach actor: parent actor not found`,
* or a plain `Segmentation fault` in the server.

All of which read as "CARLA crashed" or "the GPU is flaky". During development
6 of 8 runs on port 2000 died this way; the same route and agent on **port
2500** produced zero stream errors and ran to a clean finish.

So `--port` defaults to **2500**. Also avoid **2010** and **3000** (another
user's long-lived CARLA servers) and **9090** (a colleague's uvicorn, which is
why the ROS pipeline uses rosbridge 9190). TriTrack refuses to start if
`port`..`port+2` are bound, and warns if you explicitly pass a known-contended
port — but note a *client* like vEDGAR leaves the port bindable, so the bind
check alone cannot catch it. Check ownership with `ss -lntp` before blaming
CARLA, and never kill those processes to free a port.

If a run still fails oddly: `pkill -9 -f CarlaUE4` (yours only) and retry the
affected route with `--routes-subset <id>`. The renderer flags in
`$TRITRACK_CARLA_ARGS` (`-quality-level=Low -RenderOffScreen`, `-opengl`) are
available for the genuine UE4.26/RTX 5080 issues in
`../complete_scene_2_MAP_NOTES.md` §5, but they made no difference to the port
symptoms above.

`run_eval.sh` forwards every flag to `tritrack/run_evaluation.py`, which
forwards anything it does not consume to the Bench2Drive evaluator, so
`--routes-subset 0-2`, `--repetitions 3`, `--record`, `--resume`, `--port`,
`--gpu-rank` etc. all work. Results land in `results/<run-id>.json` with a live
progress file next to it.

**Do not start CARLA yourself** — the evaluator launches and kills its own
server from `$CARLA_ROOT`, on a free port near `--port`.

## Routes

`routes/tritrack_routes.xml` (8 routes, one per weather preset) and
`routes/tritrack_devtest.xml` (1 short route) ship ready to use. Regenerate or
extend them:

```bash
python tools/make_routes.py --count 8 --min-length 80 --max-length 320 \
    --weathers ClearNoon,HardRainNight,ClearSunset --out routes/tritrack_routes.xml
```

Generation is fully offline — `carla.Map` is built straight from the `.xodr`, so
no simulator is involved. Routes are picked greedily for road/junction coverage
(the shipped set covers 53/58 roads and 6/6 junctions).

The one subtlety worth knowing: a leaderboard route is a *sparse* list of
keypoints, and at runtime the leaderboard **re-plans** between them. Keypoints
placed carelessly — inside a junction, where several lanes overlap within a
metre — re-project onto a crossing lane and the ego is sent on a completely
different path. `make_routes.py` only ever emits keypoints that project back
onto their own lane, and rejects any route whose re-planned path deviates
laterally or detours; `validate_setup.py` re-checks this for hand-edited files.

## Scenarios

**Not included — this is the piece you add.** Put your scenario classes in
`TriTrack/scenarios/` and reference them by class name from a route's
`<scenarios>` block. Full instructions, the contract, a working template and the
trigger-point workflow are in **[`scenarios/README.md`](scenarios/README.md)**.

Until then, routes with an empty `<scenarios/>` block run as pure navigation
routes and are reported under the scenario name `Navigation`. The 35 stock
CARLA-leaderboard-2 scenario classes in `Bench2Drive/scenario_runner` are also
available by name — but most of them assume multi-lane / highway geometry that
this small twin does not have, so treat them as reference implementations rather
than a drop-in suite.

## Metrics

`python -m tritrack.report results/*.json` reports, per route and aggregated:

* **Driving Score** — route completion x infraction penalty (leaderboard definition)
* **Route Completion**, **Infraction Score**
* **Success Rate** — route completed with zero infractions (the Bench2Drive
  per-scenario definition)
* infraction counts by type
* success **per scenario** and **per ability** (Overtaking / Merging /
  Emergency_Brake / Give_Way / Traffic_Signs — extend `ABILITY_MAP` in
  `tritrack/report.py` or `configs/abilities.json` with your own classes)

`--markdown` / `--csv` / `--json` write the same content to a file for the
thesis.

## Agents

Any `leaderboard.autoagents.autonomous_agent.AutonomousAgent` subclass works:
point `--agent` at the file. It must define `get_entry_point()`, `sensors()`,
`run_step()`, and set `self.track` to match `--track` (default `SENSORS`).

**In-process Python agent (the default, and the plain Bench2Drive way).** The
evaluator imports your file, calls `sensors()` once, then `run_step(input_data,
timestamp)` every tick with the sensor dict; you return a
`carla.VehicleControl`. Nothing extra to set up — model loading and inference
happen inside the agent process, using `$TRITRACK_PYTHON`
(`zhiyuan_b2d` by default; override it if the VLA needs its own env).

**ROS 2 / carla_ros_bridge agent.** Same `--agent` interface — the agent just
bridges to ROS internally instead of running the model in-process. Export
`TRITRACK_ROS=1` before `run_eval.sh` and it sources `/opt/ros/humble` and
`Zhiyuan_ws`, puts system python3.10 first for `ros2 launch` subprocesses, and
exports `ROSBRIDGE_PORT` (default 9090). Without that variable none of the ROS
environment is touched at all — deliberately, so a pure-Python run cannot pick
up ROS's own tinyxml2/OpenCV/OGRE off `LD_LIBRARY_PATH`.

Baselines worth having in the thesis: `npc_agent.py` (CARLA autopilot — the
practical upper bound on this map) and a constant-zero agent (the floor).

## What TriTrack patches, and why

`tritrack/patches.py` monkey-patches the vendored leaderboard at import time
rather than forking it, so `Bench2Drive/` can still be re-based on upstream:

1. **Map loading** — `client.load_world(town)` is given the full `/Game/...`
   path for registered custom maps, and the "wrong map" assertion compares
   basenames. Needed because two maps named `complete_scene_2` are installed
   and a bare name is ambiguous.
2. **Scenario discovery** — `TriTrack/scenarios/` is scanned in addition to
   `scenario_runner/srunner/scenarios/`.
3. **Route parsing** — a route may omit `<scenarios>` entirely.
4. **Navigation-only routes** — the evaluator indexes `scenario_configs[0]`
   before its own error handling, so a scenario-less route would crash the run;
   a placeholder named `Navigation` is injected and dropped again before any
   scenario is built.
5. **Server arguments** — `$TRITRACK_CARLA_ARGS` is appended to the evaluator's
   `CarlaUE4.sh` command line, which otherwise takes no renderer flags.
   `run_eval.sh` defaults it to `-quality-level=Low -RenderOffScreen`.


## Traffic lights on this map — a finding, not a framework feature

TriTrack does not touch traffic lights; the framework leaves whatever the map
provides alone. But the probe found something you will want to fix in
RoadRunner / the Unreal editor before running a real evaluation, because it
currently caps every agent's score:

CARLA spawns 9 traffic lights and 6 signs from the OpenDRIVE `<signal>` records:

* lights 37 and 38 sit at the same position (2.5, 11.8);
* **the light at (13.8, 3.7) has `green=0s yellow=0s red=0s` and stays red.** It
  also ignores `set_green_time()`, `set_state()` and `freeze()` from the client
  API, so it can only be fixed in the map itself.

Measured, with CARLA's own autopilot on `tritrack_devtest.xml`: the ego pulls
away at 30 km/h, reaches that junction, and the route ends at **2.7-3.7 %
completion** with `AgentBlockedTest` failing. Anything that obeys traffic lights
(the traffic manager and `BasicAgent` alike) stops there permanently.

Two smaller notes from the same investigation, in case they save you time:

* destroying the light actors from the client crashes the 0.9.15 server a few
  seconds later — don't;
* `traffic_light.get_group_traffic_lights()` segfaults the server on this map,
  which is why `probe_sim.py` avoids it.

Re-check after you fix the signals with:

```bash
python tools/probe_sim.py --routes routes/tritrack_devtest.xml --drive
```

## Known limitations of this map

* **No pedestrian navmesh.** The cooked `Nav/complete_scene_2.bin` is ~40 bytes,
  so walkers cannot use CARLA's AI navigation. Drive them explicitly in your
  scenarios.
* **Traffic light plan is broken as exported** — see above; fix in RoadRunner.
* **Background traffic does not spawn.** The leaderboard prints "WARNING: Not
  all actors were spawned" on this map. The ego is unaffected (it spawns at the
  route's first keypoint), and so are scenario-spawned actors (they are placed
  relative to the route). If you want ambient traffic, spawn it from a scenario
  at explicit waypoints. The live server does report 54 recommended spawn
  points, so this is worth revisiting if you need dense traffic.
* **Small and low-speed.** ~108 x 65 m at 25 mph: routes are 80-300 m, and
  highway-style scenarios (merging, cut-in at speed) do not fit.
* **Server stability.** One reproducible crash belongs to the map: calling
  `traffic_light.get_group_traffic_lights()` segfaults the server here, so
  `probe_sim.py` deliberately avoids it. The other crashes seen during
  development were the port-2000 conflict above, not the map or the GPU.
* Bollards, signs and roofs — see `../complete_scene_2_MAP_NOTES.md`.

## Environment

Everything machine-specific lives in one gitignored file, `tritrack.env`:

```bash
cp tritrack.env.example tritrack.env
```

Only two keys are required — `TRITRACK_CARLA_ROOT` (the directory holding
`CarlaUE4.sh`) and `TRITRACK_PYTHON` (a 3.10 interpreter with the leaderboard
deps). `tritrack.env.example` documents the rest. Both `run_eval.sh` and
`tritrack/config.py` read it, so the python entrypoints work without the shell
wrapper. A variable already exported wins over the file, so any single key can
be overridden for one run.

Recreate the interpreter with `conda env create -f environment.yml`. See
`MOVING.md` for the three entries in that file that were wrong in the raw
`conda env export` and had to be corrected by hand.

There are two env recipes:

| file | env | needed for |
| --- | --- | --- |
| `environment.yml` | `zhiyuan_b2d` | everything — the evaluator client |
| `environment-simlingo.yml` | `simlingo` | only `baselines/run_simlingo.sh` |

**Why `TRITRACK_CARLA_ROOT` and not plain `CARLA_ROOT`:** shared workstations
routinely export a stale one. The machine this repo was built on exported
`CARLA_ROOT=~/CC/carla_0.9.15` (a deleted tree) and
`SCENARIO_RUNNER_ROOT=~/CC/op_carla/scenario_runner` (a different checkout with
the same layout but older `atomic_criteria`, so it passes a "does the path look
right" test while silently changing the criteria scores are computed from).
TriTrack ignores both unless they point at something real, and strips shadowing
entries from `PYTHONPATH`, rather than evaluating against the wrong code.
