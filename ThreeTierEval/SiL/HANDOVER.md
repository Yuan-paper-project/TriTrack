# TriTrack — handover

Last updated 2026-08-17. Read `README.md` for how things work; this file is the
"where we are, what's next" note for picking the work back up.

## What this is

Thesis work: a Bench2Drive / CARLA-leaderboard style evaluation framework for
driving VLAs, running on `complete_scene_3` — the RoadRunner digital twin of a
real map — in CARLA 0.9.15 at `~/Zhiyuan/carla_0.9.15`.

**The map under evaluation is now `complete_scene_3`** (2026-08-17), a re-export
of the same scene with the traffic-light pole asset restored; it supersedes
`complete_scene_2`. Same road network — 67 roads, 6 junctions, identical
geometry — with junction/object/signal ids shifted by +2. It is registered in
`configs/maps.json` (not in code), and its routes are `routes/cs3_routes.xml`
(8) and `routes/cs3_devtest.xml` (1). The `tritrack_*.xml` routes are the old
`complete_scene_2` set, kept only for reference.

Design decision worth keeping: `Bench2Drive/` is vendored **unmodified**, and
TriTrack monkey-patches it at import time (`tritrack/patches.py`). That keeps the
scores comparable to published Bench2Drive numbers and lets the vendored copy be
re-based on upstream later. Resist the urge to edit files under `Bench2Drive/`.

## Status

Built and verified end to end (a full run produced scored results in
`results/smoke.json`):

- route generation, offline from the map's `.xodr` — no simulator needed
- preflight validation (offline + live)
- custom-map loading, scenario discovery, navigation-only routes
- evaluation entrypoint, results, reporting

An autopilot baseline now exists on `complete_scene_3` —
`results/autopilot_cs3.{json,md,csv}`, 2026-08-17:

| | |
| --- | --- |
| Driving Score | **31.00** (sd 25.6, min 0, max 80) |
| Route Completion | **47.90** |
| Infraction Score | **0.69** |
| routes completed | 2 of 8 (routes 2 and 7); the other 6 end `Agent got blocked` |

Read that as the practical ceiling on this map *today*, not as the map being
finished — see the light-cycle item below, which costs most of the missing
completion.

Not done, in the order it blocks things:

1. **Traffic-light cycle is too slow for the leaderboard.** See below.
2. **Scenarios — yours to write.** Nothing exists yet in `scenarios/`. This is
   the only missing piece of the benchmark itself.
3. First real VLA evaluation run.

## Next actions

### 1. Shorten the traffic-light cycle at junction 56 (costs ~half the score)

The lights now work — they cycle, and the autopilot drives through junctions.
What is left is a *timing* problem, measured on 2026-08-17:

- every functioning light is **red 47 s, green 10 s**. Junction 56 exports 4
  signal controllers (`ctrl176-179`), CARLA gives each phase its default
  green=10s/yellow=3s, so one full cycle is 4 x (10+3) + 2 = 60 s and each
  approach waits 47 s;
- the leaderboard fails a route with `AgentBlockedTest` after **60 s** below
  0.1 m/s (`leaderboard/scenarios/route_scenario.py:432`, `max_time=60.0`). A
  47 s red plus the few seconds a car is already stationary while decelerating,
  spawning or planning crosses that line;
- consequence in the baseline above: 4 of the 6 blocked routes stop within 10 m
  of a light. Route 6 scores **0.00** — it spawns 6.6 m from light 32/33, the
  light is red, and the route fails before the ego ever moves.

The fix is in RoadRunner: give junction 56 fewer signal phases (2 instead of 4
halves the wait to ~23 s), or split the one oversized junction into the separate
intersections it physically is. CARLA's per-phase 10s/3s defaults are not in the
`.xodr` and cannot be changed there.

A runtime alternative — `set_green_time()` / `set_red_time()` on every light
after world load, from `tritrack/patches.py` — would work, but it changes the
benchmark's semantics from the map's own signal plan, so it is deliberately not
implemented. Decide before publishing numbers.

### 1b. The permanently-red light — removed from the installed .xodr

The light at **(13.8, 3.7)** had `green=0s yellow=0s red=0s` and never turned
green. Root cause, confirmed 2026-08-17: `.xodr` signal id **144** on **road 18,
which has `junction="-1"`**, referenced by no `<controller>`.
`TrafficLightManager.cpp` (`RegisterLightComponentFromOpenDRIVE`) puts any
controller-less signal into its own orphan group with no phase times. The 8
working lights all come from the nameless controller-linked signals 168-175
under junction 56.

**Removed 2026-08-17** with `tools/strip_orphan_lights.py --apply`, which finds
light signals on non-junction roads that no controller references and deletes
the `<signal>` element (backup at `<map>.xodr.bak`, `--restore` undoes it).
Verified live: 8 lights spawn, all 10s/3s/2s, none frozen. Nothing functional
was lost — the signal's own `<validity fromLane="0" toLane="0"/>` covered no
driving lane and road 18 has no `<link>` element at all.

Two caveats:

- **the edit does not survive a re-export/re-import** of the map. Re-run the
  tool after any RoadRunner round-trip, or fix the pole in RoadRunner for good
  by wiring it into junction 56's signal phases;
- that corner now has **no visible traffic light**. CARLA spawns the pole and
  heads from the signal record, and RoadRunner's own pole mesh is never placed
  as an actor (the `sign`/`light` name filter, see the map notes §0). If the
  real intersection has a light, adopting the signal into a controller
  (`<control signalId="144" type="0"/>` under e.g. `ctrl176`) keeps it visible
  and cycling instead.

Also still true: lights 35 and 36 sit at the same position (2.5, 11.8).

Also still true: lights 35 and 36 sit at the same position (2.5, 11.8).

Two things learned the hard way, so nobody retries them:

- destroying the light actors from the client crashes the 0.9.15 server seconds
  later;
- `traffic_light.get_group_traffic_lights()` segfaults the server on this map.

TriTrack deliberately does **not** touch traffic lights. Verify any map fix with:

```bash
python tools/probe_sim.py --map complete_scene_3 --routes routes/cs3_devtest.xml --drive --ticks 2600
```

`--ticks` matters: at the default 400 (20 s) the ego is still waiting out a 47 s
red and the map looks broken when it is not.

### 2. Write the scenarios

Drop `.py` files in `scenarios/` — full instructions and a working template in
`scenarios/README.md`. Short version:

- subclass `BasicScenario`, constructor
  `(world, ego_vehicles, config, randomize=False, debug_mode=False, criteria_enable=True, timeout=60)`
- the **class name** is what a route references via `type="..."`
- read parameters from `config.other_parameters[tag][attr]` (always strings)
- add a `<scenario>` entry to a route in `routes/`, with a trigger point snapped
  onto that route (`tools/inspect_map.py --snap x,y --routes ... --route-id N`)
- keep **one scenario per route** — the leaderboard names each route after
  `scenario_configs[0].name`, so extras don't get their own row in the stats
- add the class name to `ABILITY_MAP` in `tritrack/report.py` (or
  `configs/abilities.json`) or it lands in the "Unassigned" ability row

The map is ~108 x 65 m at 25 mph with 6 junctions and no pedestrian navmesh, so
design for that: junction conflicts, occlusion, stopped obstacles, VRU crossings
driven by explicit transforms — not highway merges or high-speed cut-ins.

### 3. Run an evaluation

```bash
cd ~/Karmishth/TriTrack
PY=$TRITRACK_PYTHON     # from tritrack.env

pkill -9 -f CarlaUE4                                    # your own leftovers only
$PY tools/validate_setup.py --routes routes/cs3_routes.xml

./run_eval.sh --agent /path/to/my_vla_agent.py \
              --routes routes/cs3_routes.xml \
              --repetitions 3 --run-id vla_v1

$PY -m tritrack.report results/vla_v1.json --markdown results/vla_v1.md --csv results/vla_v1.csv
```

For the autopilot upper bound that makes the VLA number interpretable, use
**`baselines/npc_agent.py`**, not the vendored `npc_agent.py`:

```bash
./run_eval.sh --agent baselines/npc_agent.py --routes routes/cs3_routes.xml --run-id autopilot_cs3
```

Why the copy: `BasicAgent` builds its `GlobalRoutePlanner` graph at 2.0 m
sampling, and this map has connecting roads short enough that road 44 drops out
of the graph at >=1.5 m. The stock agent then dies on its first `run_step` with
`networkx.exception.NetworkXNoPath: Node 2 not reachable from 58` — it killed 4
of 8 routes at 0 % before this was found. `baselines/npc_agent.py` is that file
with `sampling_resolution=1.0`, which is what the leaderboard itself uses to
interpolate the reference route (`route_manipulation.py:146`) — which is exactly
why the routes validate but the stock agent still crashes on them. Any agent
that plans with its own `GlobalRoutePlanner` needs the same setting.

The directory is `baselines/`, not `agents/`: TriTrack's root is first on
`PYTHONPATH` and an `agents` package here would race CARLA's own `agents`
package.

`./run_eval.sh --smoke` still points at the vendored npc agent and the old
`complete_scene_2` devtest route, so it will crash-or-block; it needs updating
to the two files above.

## Traps that already cost time

**Port 2000 is poisoned on this shared workstation.** Another user's
`vedgar-vedgar_server-1` container polls it forever with a mismatched CARLA
client, connects to whatever server is there, calls `load_world()` and destroys
the hero actor mid-run. Symptoms look exactly like CARLA or the GPU failing:
millions of `Invalid session: no stream available with id 2`, `A sensor took too
long to send their data`, `parent actor not found`, or a segfault. 6 of 8
development runs on 2000 died this way; the identical run on **2500** was clean.
`--port` now defaults to 2500. Also avoid 2010 and 3000 (another user's CARLA
servers) and 9090 (a colleague's uvicorn — the ROS pipeline uses 9190). Check
with `ss -lntp`; never kill their processes.

**The "tick hang" is the CARLA server dying.** Long runs stop dead: the client
blocks in `scenario_manager.py:168`, the watchdog fires, and the evaluator
breaks out of the route loop, losing every remaining route. It presents as a
lost `world.tick()` handshake, so it was written up for a long time as an
unexplained client-side stall. It is not — the server stops serving and the
client cannot distinguish a dead server from a slow one. Two confirmed
mechanisms:

- **OOM.** `CarlaUE4-Linux-Shipping` grows across a run until the kernel kills
  it — four kills between 2026-08-10 and 2026-08-12 at `anon-rss` 38–53 GB on a
  62 GB box. `SIGKILL` prints nothing, so `results/*.log` shows only
  `Watchdog exception - Timeout of N seconds occured`. Look in the kernel log
  instead: `journalctl -k | grep -i CarlaUE4 | grep -iE "oom-kill|Killed process"`.
- **It is build-specific.** Same route set/leaderboard/client/machine, only the
  CARLA install swapped: `~/yungloon/fail2drive/f2d_carla` (`0.9.15.2-dirty`)
  ran **25/25 routes with 0 watchdogs**; `~/Zhiyuan/carla_0.9.15` wedged at
  route 7, and 7 runs there died at routes 1-8. The catch is that the f2d build
  renders this map with missing materials (cooked references do not bind), so it
  suits autopilot baselines but not camera-based agents. See `RUNNING_EVALS.md`.
- **A live but unresponsive server.** Reproduced repeatedly on 2026-09-02. All RPCs
  stop being answered, but the process is alive and busy: main thread `R` at
  ~3 cores, every worker thread parked in `futex_wait`, `VmRSS` flat at 3.17 GB,
  nothing in the kernel log. A CPU-bound spin in the game thread — not memory,
  not a deadlock, not I/O, and not yet explained. Chunking bounds the damage but
  does not prevent it. A backtrace needs `ptrace_scope=0` or `sudo gdb`; note
  also that another user's CARLA keeps this box's GPU at 99 %.

Both scale with how long one server process lives, so chunk long route sets
(a fresh server per ~25 routes) — see `RUNNING_EVALS.md`. Note the accompanying
traceback in `spawn_parked_vehicles` is a red herring: `parked_vehicles.py` has
data only for `Town12`/`Town13`, so on `complete_scene_3` that `apply_batch_sync`
is an empty batch, and timing out on it just proves the server answered nothing.

**Stale environment variables.** The shell profile exports
`CARLA_ROOT=~/CC/carla_0.9.15` (deleted) and
`SCENARIO_RUNNER_ROOT=~/CC/op_carla/scenario_runner` — a *different* checkout
with the same layout but an older `atomic_criteria`, i.e. different scoring
criteria. TriTrack detects both, ignores them and strips them from `PYTHONPATH`
(`tritrack/config.py`). If a fresh session ever reports weird import errors like
`cannot import name 'ActorBlockedTest'`, this is why.

**Route keypoints inside junctions.** The leaderboard re-plans between route
keypoints at runtime, and a keypoint in a junction re-projects onto a crossing
lane — one generated candidate came back 75 m off course. `make_routes.py` only
emits keypoints that project back onto their own lane and rejects routes whose
re-planned path deviates or detours. Don't hand-write keypoints without running
`tools/validate_setup.py` afterwards.

**Off-route scenario triggers.** More than 2 m or 10° from the route and the
leaderboard silently drops the scenario with a warning — the run then measures
nothing. `validate_setup.py` catches this before you spend simulator time.

**Missing packages.** `ephem` and `tabulate` were absent from `zhiyuan_b2d` and
the leaderboard cannot import without them; installed 2026-08-16. If the VLA
needs a different conda env, that env needs the leaderboard's deps too — run
`validate_setup.py` under it to find out.

## Open decisions

- **Which interpreter runs the agent.** `run_eval.sh` defaults to `zhiyuan_b2d`,
  and the agent is imported in-process, so the VLA's dependencies must live
  there. Override with `TRITRACK_PYTHON=/path/to/env/bin/python3`. If the model
  needs an incompatible env, that is the argument for the ROS route below.
- **Pure Python now, ROS later.** The current plan is in-process Python agents
  (plain Bench2Drive style). `TRITRACK_ROS=1` switches `run_eval.sh` to source
  ROS 2 + `Zhiyuan_ws` and export `ROSBRIDGE_PORT`; nothing ROS-related is
  touched otherwise. Use rosbridge **9190**, not 9090.
- **Route set.** 8 generated routes (53/58 roads, 6/6 junctions). Regenerate with
  a different seed/length/weather mix if the thesis wants a specific design —
  `tools/make_routes.py`. They are deterministic given `--seed`.
- **Ability taxonomy.** `report.py` ships the Bench2Drive buckets. Decide whether
  the thesis reports those or a twin-specific set.

## File map

| path | what |
| --- | --- |
| `run_eval.sh` | entrypoint: environment, then the evaluator |
| `tritrack/config.py` | paths, map registry (`MapSpec`), stale-env handling |
| `tritrack/patches.py` | the 5 runtime patches to the vendored leaderboard |
| `tritrack/run_evaluation.py` | CLI wrapper around `leaderboard_evaluator.main()` |
| `tritrack/routegen.py` | offline route generation, keypoint verification |
| `tritrack/report.py` | results.json → scores, per-scenario, per-ability |
| `scenarios/` | **your scenario classes go here** |
| `baselines/npc_agent.py` | autopilot baseline; npc agent at 1.0 m planner resolution |
| `configs/maps.json` | registers `complete_scene_3` |
| `routes/` | `cs3_routes.xml` (8), `cs3_devtest.xml` (1 short); `tritrack_*.xml` are the old cs2 set |
| `tools/make_routes.py` | generate a route set |
| `tools/inspect_map.py` | map facts, route poses, trigger snapping, plots |
| `tools/validate_setup.py` | offline preflight |
| `tools/probe_sim.py` | live preflight: spawn, drive, traffic lights |
| `tools/strip_orphan_lights.py` | delete controller-less (permanently red) lights from a map's .xodr |
| `results/` | run outputs (gitignored), plus `map_routes.png` |
| `Bench2Drive/` | vendored upstream — do not edit |
