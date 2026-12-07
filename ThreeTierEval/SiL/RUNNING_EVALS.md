# Running an evaluation

Cookbook for starting a TriTrack eval without re-deriving the setup each time.
For *why* things are the way they are, read `HANDOVER.md` and `README.md`; this
file is only the procedure.

Everything runs from the repo root:

```bash
cd ~/Karmishth/TriTrack
```

---

## 0. Preflight (30 seconds, do it every time)

```bash
# a) No leftover CARLA of your own. Never kill another user's.
pgrep -af CarlaUE4
pkill -9 -f CarlaUE4          # only if the list above is yours

# b) The three CARLA ports must be free: RPC 2500, stream 2501, secondary 2502.
ss -lntp | grep -E ':(2500|2501|2502)'

# c) The traffic-manager port must be free too — run_evaluation.py does NOT
#    check this one. A stale manual_control.py / any earlier CARLA client keeps
#    holding TM 8000 after its server dies.
ss -lntp | grep ':8000'
#    If it is taken and the owner is not disposable, pass --traffic-manager-port 8010.

# d) GPU has room (SimLingo wants ~4 GB on top of CARLA).
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

Ports **2000, 2010, 3000 and 9090** belong to other people on this workstation
and must never be used or freed. `--port 2500` is the agreed-free one and is
already the default.

Optional, offline, catches import/route problems before any simulator time:

```bash
$SIMLINGO_PYTHON tools/validate_setup.py \
    --routes routes/<your_routes>.xml --agent baselines/simlingo_agent.py
```

---

## 0b. Prepare a route the generator produced

Routes drawn by an external tool need two fixes before they mean anything. Both
are cheap and offline — run them once per regeneration:

```bash
python3 tools/lb1_to_lb2_routes.py routes/<yours>.xml    # format
$SIMLINGO_PYTHON \
    tools/fix_route_lanes.py routes/<yours>.xml          # lanes (needs carla)
```

`fix_route_lanes.py` prints a before/after summary. What you want is a
**ratio near 1.0x with no problem legs**:

```
  before  drawn   106.0 m | leaderboard route  1264.0 m | ratio 11.92x | problem legs 10
  after   drawn    93.8 m | leaderboard route    96.9 m | ratio  1.03x | problem legs 0
```

The ratio compares the polyline you drew against the route the leaderboard will
actually drive. It matters because the leaderboard never follows your polyline
and never reads the per-waypoint `yaw`: `interpolate_trajectory`
(`route_manipulation.py:145`) path-finds through the map's *directed* lane graph
between consecutive keypoints. `RouteCompletionTest` is a percentage of that
interpolated route, so an 11.92x route scores against a detour you never
intended.

Two distinct things go wrong, and the tool fixes both:

- **Keypoints inside junctions.** You traverse a junction on *one* connector
  road, so two keypoints on different connectors of the same junction have no
  edge between them at any cost — the planner has to leave the junction and
  re-enter. Interior junction keypoints are dropped (first and last are always
  kept); coarse keypoints are the leaderboard's design, and it fills in the
  manoeuvre itself.
- **Keypoints snapped to an unreachable overlapping connector.** RoadRunner
  exports one connector road per manoeuvre and several overlap the same tarmac —
  on this map six connectors pass within 5 m of one keypoint. Snapping to the
  nearest picked `r43` at 1.24 m over `r54` at 1.38 m; that 14 cm cost 213 m of
  detour. The tool re-snaps by what is cheapest to reach from the previous
  keypoint, using proximity only to break ties.

If the ratio stays high after both passes, the route is asking for a manoeuvre
the map's lane graph does not contain — a junction-connectivity problem to fix
in RoadRunner, not in the route file. `tools/fix_route_lanes.py --check` reports
without writing.

---

## 1. Start the eval

Do **not** start CARLA yourself — the evaluator launches its own server from
`$CARLA_ROOT`. `run_eval.sh` fixes up `DISPLAY`, `LD_LIBRARY_PATH` and
`PYTHONPATH` first, which is what an SSH session needs.

### SimLingo

```bash
baselines/run_simlingo.sh \
    --routes routes/generated_route_1.xml \
    --run-id simlingo_gen1 \
    --timeout 180 \
    2>&1 | tee results/simlingo_gen1.log
```

`run_simlingo.sh` is a thin wrapper over `run_eval.sh`: it swaps the interpreter
to the `simlingo` conda env, points `--agent` at the shim
`baselines/simlingo_agent.py`, sets `--agent-config` to the checkpoint and
exports `$ROUTES` / `$SAVE_PATH`. Every `run_eval.sh` flag still works.

### a2e (alpamayo2edge stage-2 student)

```bash
baselines/run_a2e.sh \
    --routes routes/cs3_bench100.xml --routes-subset 7 \
    --run-id a2e_r7 --timeout 180 \
    2>&1 | tee results/a2e_r7.log
```

Two processes, the split the bundle's own `run_closed_loop.sh` uses:

* the **model server** (`A2E_SERVER_PYTHON`, py3.13 / torch 2.10 cu128) holds the
  student on the GPU and answers plan requests over a unix socket;
* the **leaderboard** runs in `TRITRACK_PYTHON` and loads the bundle's own
  `a2e_agent.py`, which holds no model.

`--agent` points *into* the bundle (`$A2E_BUNDLE/code/src/distill/closed_loop/`),
so nothing is copied out of it and the agent's `import a2e_common` resolves via
the evaluator's own `sys.path.insert` (`leaderboard_evaluator.py:122`). The
bundle's `code/run_evaluator.py` is deliberately **not** used: it exists only to
append CARLA flags, which patch 5 (`TRITRACK_CARLA_ARGS`) already does — and it
would run the stock Bench2Drive evaluator, applying none of `tritrack/patches.py`
and so scoring on the stock towns instead of `complete_scene_3`.

Measured on this box (RTX 4090, 24 GB), `k=1 T=0`:

| | |
|---|---|
| student weights | 8.5 GiB allocated, 10.0 GB reserved |
| CARLA at Epic | 6.97 GB — 18.2 of 24.5 GB total, so Epic fits |
| plan latency | ~1.1 s, one plan per 2 ticks (`A2E_PLAN_EVERY`) |
| speed | **~0.063x realtime**, i.e. on a par with SimLingo's 0.062x |

So the SimLingo timings in §Timing carry over: budget **~2-3.5 days** for 100
routes and use the chunked driver rather than one long invocation.

#### Setting the bundle up on a new machine

The export carries no `env/`, so only the "use your own env" path applies:

```bash
uv venv --python 3.13 ~/envs/a2e-server
uv pip install --python ~/envs/a2e-server/bin/python -r $A2E_BUNDLE/requirements-server.txt \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    --extra-index-url https://nvidia-cosmos.github.io/cosmos-dependencies/v1.5.0 \
    --find-links https://whl.natten.org --index-strategy unsafe-best-match
# the three deps/ sources need INSTALLED METADATA, not just PYTHONPATH:
# physical_ai_av/__init__.py calls importlib.metadata.version() on itself, so a
# PYTHONPATH-only setup dies with PackageNotFoundError. Editable installs give
# both the path and the metadata (the bundled env had them this way -- that is
# what the _editable_impl_*.pth files setup.sh rewrites imply).
for d in physical_ai_av alpamayo1.5 cosmos-framework; do
    uv pip install --python ~/envs/a2e-server/bin/python --no-deps -e $A2E_BUNDLE/deps/$d
done
A2E_SERVER_PYTHON=~/envs/a2e-server/bin/python bash $A2E_BUNDLE/setup.sh
```

`setup.sh` is not optional: `code/configs/closed_loop.yaml` ships pointing at the
build machine's `/bulk/users/vla/...` paths, and the server reads
`paths.b2d_cache_root` / `teacher_repo` / `student_repo` from it. `run_a2e.sh`
refuses to start until the file names the local `$A2E_BUNDLE`, rather than
letting the server fail obscurely on a missing action space. `flash-attn` and
`natten` are prebuilt `+cu128.torch210` wheels from those extra indexes, so
nothing compiles — unlike the SimLingo env, this build does not need
`--no-build-isolation`.

#### The 100-route run

```bash
nohup baselines/run_a2e_bench100.sh > /dev/null 2>&1 &    # run id a2e_run7_bench100
CHUNKS="5-24" baselines/run_a2e_bench100.sh               # one chunk only
```

Same chunked/resumable/wedge-killer harness as `run_simlingo_bench100.sh`, with
three differences:

* **One model server for the whole run**, started outside the mem_guard scope
  and shared by every chunk via `A2E_SOCKET` (`run_a2e.sh` skips starting its
  own when that socket is live). The ~16 GB weight load takes minutes and there
  are eight chunks; the server is health-checked between attempts and restarted
  if it died. It survives the scope kill that breaks a wedge, which is the whole
  reason it lives outside the scope.
* **FPV video per route** through the `tools/record_run.py` sidecar
  (`VIDEO=0` to disable, `VIEW=chase` for the chase camera). Deliberately **no**
  `--draw-route`, unlike `tools/run_autopilot_fpv.sh`: it draws into the
  simulator itself and is visible to *every* camera on that server, including
  the three this model drives on.
* **`TRITRACK_LIGHT_CYCLE=fast` by default** (`LIGHT_CYCLE=stock` or empty
  reverts). See below for why, and for what it costs.

#### Launching from a stop, and why patch 9 is on for this model

This student is weak at pulling away from a standstill — that is what the
bundle's creep recovery is for (`A2E_CREEP`, on by default: below 0.1 m/s for
`A2E_CREEP_STUCK_S` = 40 s, then throttle >= 0.4 with brake off for 0.75 s,
SimLingo's rule and values).

The timers interact, and all three are in **game** time:

| | game time | wall clock at 0.063x |
|---|---|---|
| creep fires after | 40 s | ~10.6 min |
| `ActorBlockedTest` fails the route | 60 s | ~15.9 min |
| worst-case red, map default | ~47 s | ~12.4 min |
| worst-case red, `TRITRACK_LIGHT_CYCLE=fast` | ~21 s | ~5.6 min |

So creep gets **one** attempt, with a ~20 s game-time margin, before the route is
failed as *Agent got blocked*. At the map's stock ~47 s red, a model that
correctly stops at reds can burn most of the blocked timer waiting for green
before it has even tried to launch — and a queue needing two cycles (104 s) is a
guaranteed failure. `fast` cuts the worst case to ~21 s and leaves the creep
real room to work.

**This makes the run NOT poolable with `simlingo_bench100_cs3v2`**, which ran at
the map's stock cycle (its logs carry no `traffic lights (N)` line). That was a
deliberate call for this run; see the warning above about mixed-config tables.

#### TriTrack-side driving fixes (`baselines/a2e_tuned_agent.py`)

Measured on `cs3_bench100` route 2, 2026-10-31. The student's **trajectory head
cannot launch from exactly zero speed**: its CoC reads the scene correctly
(*"Turn right at the intersection since the intersection is clear"*) while the
flow head plans +0.02 m over the next second, which the PID turns into
brake 1.00. Standing still is an absorbing state — the images stop changing and
the ego history is all zeros, which is the training set's "standing" signature.

Two independent, opt-in fixes, both in `baselines/a2e_tuned_agent.py`, which
subclasses the bundle's agent (the bundle itself is never modified):

| config | avg speed, route 2 | motion produced by |
|---|---|---|
| bundle creep (0.4 throttle, 0.75 s, 40 s stuck) | 0.006 m/s | harness, ineffective |
| strong creep (0.75, 2.5 s, 4 s stuck) | 1.0 m/s | harness, sawtooth: 5 m/s then decay |
| `A2E_PRIME_HISTORY=1`, creep OFF | 0.35 m/s | **the model itself** |

* **`A2E_PRIME_HISTORY`** — while the ego is below `A2E_PRIME_BELOW` (0.1 m/s),
  the 16-pose ego history handed to the model is replaced by a straight-line
  approach at `A2E_PRIME_SPEED` (3.0 m/s). It wraps `PoseTracker`, so the real
  dead reckoning still drives `to_current()`; only what the model is *told*
  changes. The model then moves under its own control, with no fabricated
  throttle — i.e. the standstill really is partly self-reinforcing through
  proprioception.
* **`A2E_PURE_PURSUIT`** — replaces ONLY the steering. Bench2DriveZoo's PID aims
  at whichever of 6 waypoints (0.5 s apart, so 2.5 m apart at 5 m/s) has a norm
  nearest a fixed 3.5 m; this aims at the point a speed-scaled look-ahead
  `clip(A2E_PP_K * v, A2E_PP_MIN, A2E_PP_MAX)` along the **dense 64-point plan**,
  interpolated by arc length, and steers by `atan2(2 W sin a, L_d)`. Throttle and
  brake remain the parent PID's. `A2E_PP_SMOOTH` (0.5) low-passes the command,
  since pure pursuit is geometric where the PID had damping — **that value is a
  guess, not a measurement; sweep it.**

Both deviate from the bundle's own closed-loop stack, and that PID is the one
behind the published UniAD / VAD / ORION numbers. **A scored run using either
must say so** — report it as "a2e + primed history (+ pure pursuit)", not as the
checkpoint's unaided closed-loop performance. `grep -c CREEP` over the attempt
logs is the attribution check: it says how much motion was the harness pushing
rather than the model driving.

#### Reading a stuck route

A stationary ego is not by itself a bug — check what it was looking at before
concluding anything:

* `results/video/<run-id>/route_<NN>_*.mp4` — the FPV, i.e. the lights, queue and
  signage the model actually saw.
* `results/a2e_viz/<run-id>/<route>/meta/NNNN.json` — the chain-of-cause text,
  the PID's waypoints, `steer`/`throttle`/`brake`, and `creeping`.
* `results/a2e_viz/<run-id>/<route>/creep_events.json` — every creep, with how
  long the ego had been still and where.
* `results/a2e_viz/<run-id>/<route>/metric_info.json` — per-step `location`, the
  cheapest way to prove the ego truly did not move.

### Any other agent (autopilot baseline, your own VLA)

```bash
./run_eval.sh --agent baselines/npc_agent.py \
              --routes routes/generated_route_1.xml \
              --run-id autopilot_gen1 \
              --timeout 180 \
    2>&1 | tee results/autopilot_gen1.log
```

Use `baselines/npc_agent.py`, **not** the vendored leaderboard one — the stock
`BasicAgent` plans at 2.0 m sampling and this map drops road 44 from the graph
above 1.5 m, so it dies on its first `run_step`.

### Useful flags

| Flag | What it does |
|---|---|
| `--routes FILE` | route XML (`routes/*.xml`) |
| `--routes-subset '0'` / `'0-4,7'` | run only some routes from that file |
| `--run-id NAME` | names `results/NAME.json` and `results/NAME.live.txt` |
| `--repetitions N` | repeat each route N times |
| `--timeout SEC` | client RPC + `world.tick` + both watchdogs (see caveat below) |
| `--port` / `--traffic-manager-port` | 2500 / 8000 by default |
| `--resume` | continue an interrupted run from its checkpoint json |
| `--record FILE` | CARLA `.log` recorder file |
| `--map complete_scene_3` | assert every route in the file targets that map |

### World-modifying defaults (patches 8 and 10)

**`TRITRACK_TRAFFIC=low` and `TRITRACK_JUNCTION_GATE=60:1` are the standing
defaults for every evaluation on this map.** They are baked into
`tritrack/patches.py` (`DEFAULT_TRAFFIC_PRESET`, `DEFAULT_JUNCTION_GATE`), so a
plain `./run_eval.sh` already has them and you do not need to export anything.
Do not override them for a normal run: every number in `results/` is measured
under these two, and a run without them cannot be pooled with any of them.

Both fix a failure mode of the *simulator's* background traffic on
`complete_scene_3`, not of the agent under test:

| Default | Env var | What it does | Turn off with |
|---|---|---|---|
| `low` traffic density | `TRITRACK_TRAFFIC` | 1 vehicle in front of the ego (upstream: 2) and 1 behind, junction sources 20 m out, 2 actors each, 40 % | `TRITRACK_TRAFFIC=stock` |
| junction 60 gate `60:1` | `TRITRACK_JUNCTION_GATE` | at most one background vehicle inside the roundabout at a time; the rest are held at the entries | `TRITRACK_JUNCTION_GATE=off` |

Why on by default: the stock Town12/Town13 density puts overlapping feed sources
on a map whose junctions are a median 26 m apart, and CARLA's traffic manager
then deadlocks its own NPCs inside junction 60 — the ego fails on the 60 s
blocked timer queued behind them no matter who is driving (see *Known bad
routes*). A deadlock needs two vehicles negotiating at once, so serving the
roundabout one at a time removes it by construction.

Both print what they applied; grep a run log for `[tritrack] traffic density`
and `[tritrack] junction occupancy gate` to confirm what a run actually used.

A third default of the same kind, since 2026-09-23 (patch 13):
`TRITRACK_EV_SPEED_INCREMENT=3` — the emergency vehicle in
`YieldToEmergencyVehicle` drives at ego + 3 m/s (~11 km/h) instead of upstream's
hardcoded ego + 25 m/s (90 km/h). At the stock value it cannot take any bend on
this map and parks in the edge bushes before it reaches the ego (probed on
route 17). `TRITRACK_EV_SPEED_INCREMENT=stock` restores upstream; the log line
is `[tritrack] emergency vehicle speed increment`.

Fourth, same date (patch 14): `TRITRACK_PED_REACTION_TIME=7` — the
`PedestrianCrossing` walkers step off when the ego is 7 s away instead of
upstream's hardcoded 3.5 s, so they are seen crossing at the crosswalk ahead
rather than under the bumper (route 31 review). `stock` restores 3.5; the log
line is `[tritrack] pedestrian crossing reaction time`.

**These change the world, so a run under the defaults is not directly
comparable to published Bench2Drive numbers.** Only for that comparison, and
never for a normal eval:

```bash
TRITRACK_TRAFFIC=stock TRITRACK_JUNCTION_GATE=off ./run_eval.sh ...
```

**Comparability cutoff — 2026-09-07.** Before that date the density patch was
opt-in and the junction gate did not exist at all (both landed in
`tritrack/patches.py` on 2026-09-07), so every run up to and including 2026-09-06
measured stock density with no gate. Those are a different benchmark: they
cannot be pooled with, or compared against, anything run since. The SimLingo
`bench100` run of 2026-09-06 was deleted for this reason, which is why routes
11-27 have no data and need re-running under the current defaults.

The size of the effect, measured on the routes that were run under both configs:
where the patches changed what the ego met, the same route moved by up to 53 DS
(route 5: 63.8 stock -> 10.9 defaults, on three new vehicle collisions and 4.9x
the time on route); where they did not, it reproduced within 3 DS (routes 7 and
8, identical infraction sets). So a mixed table is not slightly off, it is
meaningless.

Patch 9 (`TRITRACK_LIGHT_CYCLE`) stays **off** by default — the map's original
~47 s red at junction 60.

### SimLingo-only environment switches

```bash
SIMLINGO_DEBUG_VIZ=1 baselines/run_simlingo.sh ...   # front cam + predicted route + language out
SIMLINGO_CKPT=/path/to/pytorch_model.pt ...          # different checkpoint
SIMLINGO_ROOT=/path/to/simlingo ...                  # different repo checkout
SIMLINGO_BRAKE_SPEED=0.4 ...                         # restore upstream brake threshold
SIMLINGO_FPV_VIDEO=results/video/<run-id> ...        # FPV mp4 per route, trajectories overlaid
SIMLINGO_FPV_EVERY=2 ...                             # render every Nth tick (2 = 10 fps, game time)
SIMLINGO_FPV_KEEP_FRAMES=1 ...                       # keep the JPEGs after encoding
```

**`SIMLINGO_BRAKE_SPEED` defaults to 0.15 m/s, not upstream's 0.4.** SimLingo's
PID controller brakes whenever the *predicted* speed falls below this
(`config.brake_speed`, used at `team_code/agent_simlingo.py:817`). At 0.4 the ego
cannot creep: any predicted speed under 0.4 m/s becomes a full stop, which on
this map is most of why it crawls — measured over routes 11-57 at 0.4, median ego
speed was 0.69 m/s, min-speed events made up 82% of all infractions, and 13 of 47
routes died on the 200 s tick cap at a mean 47% completion.

`baselines/simlingo_agent.py` patches `GlobalConfig.__init__` at import time;
nothing under `$SIMLINGO_ROOT` is edited, so a shared checkout stays untouched.
Every run prints the value it used:

```
[tritrack] SimLingo brake_speed = 0.15 m/s (upstream 0.4)
```

**This changes the agent under test**, so it breaks comparability harder than the
world patches above: runs either side of it are different agents, not the same
agent in a different world. Results from routes 11-58 (both September nights)
were all recorded at 0.4 and cannot be pooled with anything run since.

`SIMLINGO_FPV_VIDEO=<dir>` writes `<dir>/<RouteScenario_...>.mp4` per route:
the model's own front camera (`rgb_0`, uncropped) with the reference route
(cyan), predicted path (red), predicted speed waypoints (green), target points
(blue), a speed/control HUD and the language output. The overlay is drawn on a
copy of the frame after the model has run — no sensor is added and nothing is
drawn into the simulator — so the run scores exactly as it would without it.
A `<route>.overlay.jsonl` next to each video holds the per-frame ego pose and
predictions. Videos are named from the route the agent is driving, so subsets
and `--resume` label correctly. Give parallel sessions separate directories.

`SIMLINGO_DEBUG_VIZ=1` writes a frame every 5 steps — front camera, predicted
route/speed waypoints and the model's language output. It is the fastest way to
tell "the model commanded a stop" from "the model got garbage input" — reach for
it before anything else when a route scores badly.

The frames do **not** go under `results/`. `run_simlingo.sh` defaults `$SAVE_PATH`
to the SimLingo repo, so they land in

```
$SIMLINGO_ROOT/eval_results/tritrack/viz/<RouteScenario_..._timestamp>/debug_viz/simlingo/iter_013.ckpt/routes/<route>_<timestamp>/images/
```

with a `metric/metric_info.json` alongside. Set `SAVE_PATH` yourself to keep them
with the run (note the **trailing slash** — the agent string-concatenates it):

```bash
SIMLINGO_DEBUG_VIZ=1 SAVE_PATH=$PWD/results/simlingo_gen1_viz/ baselines/run_simlingo.sh ...
```

Watch them arrive live:

```bash
watch -n5 'find $SIMLINGO_ROOT/eval_results/tritrack/viz -name "*.png" -newer results/<run-id>.log | wc -l'
```

---

## 2. Optional: record a chase-camera video

Second terminal, while the eval runs. It is a sidecar client — it never ticks
the world and does not change what is being evaluated.

```bash
$TRITRACK_PYTHON tools/record_run.py \
    --run-id simlingo_gen1 --routes routes/generated_route_1.xml
```

Videos land in `results/video/<run-id>/`.

---

## 3. Read the results

```bash
$SIMLINGO_PYTHON -m tritrack.report \
    results/simlingo_gen1.json \
    --markdown results/simlingo_gen1.md \
    --csv results/simlingo_gen1.csv
```

Live progress while it runs: `tail -f results/simlingo_gen1.live.txt`, or
`tail -f` the `.log` from the `tee` above.

---

## Traps

**Route XML must be leaderboard-2.0 format** (see §0b for the converter). Bench2Drive parses
`<route><waypoints><position x= y= z=/></waypoints><scenarios/></route>`. The
older leaderboard-1.0 shape — `<waypoint x= y= z= pitch= roll= yaw=/>` directly
under `<route>` — dies with
`AttributeError: 'NoneType' object has no attribute 'iter'` at
`route_parser.py:119`, *after* CARLA has already been started, so it looks like
a simulator problem. `<scenarios/>` is optional (`tritrack/patches.py` inserts an
empty one); `<waypoints>` is not. Routes produced by `tritrack/routegen.py` /
`tools/make_routes.py` are already correct; anything hand-written or exported by
another tool should be checked with:

```bash
python3 -c "import xml.etree.ElementTree as E;print([len(r.find('waypoints') or []) for r in E.parse('routes/YOURS.xml').iter('route')])"
```

**Port 2000.** Another user's `vedgar` container polls it forever with a
mismatched CARLA client, attaches to whatever server it finds and destroys the
hero actor. Symptoms look exactly like CARLA crashing: floods of `Invalid
session: no stream available with id 2`, then `A sensor took too long to send
their data`. Stay on 2500. A free `bind()` does not prove a port is safe — a
foreign *client* leaves the port bindable.

**Traffic-manager port.** `run_evaluation.py` checks 2500/2501/2502 but not the
TM port. In CARLA the first client to ask for a TM on a port hosts it, so a dead
client's TM keeps the port bound and your run silently attaches to it. Check
`ss -lntp | grep :8000` in preflight.

**Inherited environment variables are wrong on this box.** The login shell
exports a `CARLA_ROOT` that no longer exists and a `SCENARIO_RUNNER_ROOT`
pointing at a different checkout with older scoring criteria. `run_eval.sh`
overrides both unconditionally and strips `/CC/` and `op_carla` from
`PYTHONPATH`. Never "fix" this by inheriting them — for any script *outside*
TriTrack, set them explicitly.

**The CARLA server dies mid-run.** This used to be written up here as a "tick
hang" with the cause open. It is not a hang on the client's side: the *server*
stops serving, and the client cannot tell a dead server from a slow one. What
you see is unchanged — the client blocks in `scenario_manager.py:168`, the
watchdog fires, and the evaluator **breaks out of the route loop**, so one bad
tick kills every remaining route.

Two mechanisms are confirmed, and they want different responses:

- **The server is OOM-killed.** `CarlaUE4-Linux-Shipping` grows across a long run
  until the kernel shoots it — four kills on this box between 2026-08-10 and
  2026-08-12 at `anon-rss` **38–53 GB**, on 62 GB of RAM. `SIGKILL` prints
  nothing, which is exactly why the run log shows only the watchdog line and the
  cause looked mysterious. The kernel log is where the evidence is:

  ```bash
  journalctl -k | grep -i CarlaUE4 | grep -iE "oom-kill|Killed process"
  ```

- **It is the CARLA build.** Controlled comparison on 2026-09-02 -- same route
  set, leaderboard, client library, machine, on-screen config, only the install
  swapped:

  | install | result |
  |---|---|
  | `~/yungloon/fail2drive/f2d_carla` (server `0.9.15.2-dirty`) | **25/25 routes, 0 watchdogs** |
  | `~/Zhiyuan/carla_0.9.15` (server `0.9.15`) | wedged at route 7; 7 runs died at routes 1-8 |

  Switch with `TRITRACK_CARLA_ROOT=<path to that build>` (on the original
  workstation: `<fail2drive CARLA build>`).
  **But** that build renders `complete_scene_3` with missing road/lane/terrain
  materials -- it cannot bind the cooked material references, since the package
  is `use_carla_materials: true` and was cooked for the Zhiyuan install. Fine for
  `npc_agent` (ground truth), useless for a camera-based VLA. Re-cooking for f2d
  needs its source tree (`/home/simon/gencarla`), which is not on this box. So:
  **f2d for autopilot baselines, Zhiyuan for anything that reads camera images.**

- **The server wedges while still alive.** Reproduced repeatedly on 2026-09-02
  (route 4 of a 100-route run, then route 9 of a 25-route chunk). Every RPC
  stops being answered and the watchdog fires, but the process is alive and
  **busy**. Caught in the act, the wedged server showed:

  | signal | value | reading |
  |---|---|---|
  | main thread state | `R`, ~3 cores | spinning, not blocked |
  | worker threads | all `futex_wait` | idle, waiting for work |
  | `VmRSS` | 3.17 GB, byte-identical over a minute | not a leak, not GC |
  | kernel log | nothing | not OOM, not a signal |

  So it is a CPU-bound spin in the game thread, not a deadlock and not I/O.
  Chunking limits the blast radius but does **not** prevent it.

  Two things to know when chasing this further. A backtrace needs
  `ptrace_scope=0` or `sudo gdb` — the server is started detached, so plain
  `gdb -p` fails with "Could not attach". And this workstation's GPU is held at
  99 % by another user's CARLA (running 9+ days, 1.5 GB VRAM), which is a
  standing confound for any render-thread theory.

Watch the server's memory on long runs; healthy on this map is ~3 GB:

```bash
watch -n30 'grep VmRSS /proc/$(pgrep -f "CarlaUE4-Linux-Shipping.*carla-rpc-port=2500")/status'
```

Both modes scale with how long a single server process lives, so for a large
route set **chunk the run** — a fresh server every 25 routes rather than one
server for 100:

```bash
for lo in 0 25 50 75; do
    ./run_eval.sh --agent baselines/npc_agent.py \
        --routes routes/cs3_bench100.xml \
        --routes-subset "$lo-$((lo+24))" \
        --run-id autopilot_bench100_$lo --timeout 180
done
```

`--timeout 180` is the compromise — low enough that a dead server does not cost
ten silent minutes, high enough that SimLingo can still load its 2.6 GB
checkpoint inside the agent-setup guard. Don't go to 60. If a run dies with
`progress [1, 8]`, re-run the rest with `--resume` or `--routes-subset`.

**Don't chase `spawn_parked_vehicles`.** When the server stops responding, the
traceback usually surfaces in `route_scenario.py:236`,
`apply_batch_sync(new_parked_vehicles)`. That is a red herring on a custom map:
`leaderboard/utils/parked_vehicles.py` only carries data for `Town12` and
`Town13`, so `complete_scene_3` gets **zero** parking slots and the call is an
*empty* batch. Timing out on an empty batch is itself the proof that the server
had stopped answering every RPC, not evidence about parked cars.

**Map re-imports revert the traffic-light patches.** The fixes live in the
*installed* OpenDRIVE
(`~/Zhiyuan/carla_0.9.15/CarlaUE4/Content/complete_scene_3/Maps/complete_scene_3/OpenDrive/complete_scene_3.xodr`),
not in the RoadRunner source, so every re-cook + `ImportAssets.sh` silently
overwrites them. After any re-import:

```bash
python tools/fix_light_poses.py       # move junction-56 lights onto the poles
python tools/strip_orphan_lights.py   # drop signal 144 (permanently-red group)
```

Then restart the CARLA server — lights are respawned from the .xodr on every
world load, so no second import is needed. Verify the current state with:

```bash
diff -q maps/complete_scene_3.patched.xodr \
  ~/Zhiyuan/carla_0.9.15/CarlaUE4/Content/complete_scene_3/Maps/complete_scene_3/OpenDrive/complete_scene_3.xodr
```

**A run at 100 % CPU and 0 % GPU is not frozen CARLA.** In synchronous mode that
means the client stopped ticking — look at the client, not the server.

**Don't edit anything under `Bench2Drive/`.** It is vendored unmodified and
monkey-patched at import time from `tritrack/patches.py`; that is what keeps the
scores comparable to published Bench2Drive numbers.

---

## Route review 2026-09-23 — `cs3_bench100` routes 0-20

Routes 1, 5, 8, 9, 11, 16, 17, 18 and 19 were re-placed by hand after the
autopilot FPV videos (`results/video/autopilot_fpv2_bench100/`) were reviewed.
The scenario names/types are unchanged; only the keypoints, trigger points and
scenario parameters moved. The previous file is `routes/cs3_bench100.xml.bak-20260923`.

Map facts that drove the placement (offline, from the `.xodr`):

* the physical roundabout is the one-way two-lane circle centred at (35, 9);
  its quadrants belong to junctions 30 / 125 / 60 in the OpenDRIVE, and the
  west quadrant (connector 105) sits under traffic light 184;
* junction 60 is the only signalised crossing; junction 30 (the y≈32 road plus
  the roundabout's north entries, yield signs 162/166/168) and junction 112
  (T-junction on road 7/1, "uncontrolled intersection" sign) are the
  non-signalised ones; 106 and 139 are bends;
* the longest junction-free run is the east loop 25→28→9→8→27 (84 m), then
  23→6→21 (48 m).

| route | scenario | was | now |
|---|---|---|---|
| 1 | SignalizedJunctionLeftTurn | U-hooked round the roundabout on connector 105, never crossed the lit junction | roundabout exit → **left across junction 60** (connector 94, light 186) → road 24/11 → east loop |
| 5 | NonSignalizedJunctionRightTurn | bound to the mini-roundabout entry (125); its flow spawned in the ego's own lane and stalled it at the junction-60 light | starts on road 24 just past junction 60, **right turn at junction 30** under yield sign 162 with pre-populated cross flow from road 25; no traffic light anywhere on the route |
| 8 | VanillaNonSignalizedTurnEncounterStopsign | turned right at junction 60 | **turns left at the sign** (signal 161, now a stop sign, see below), then road 11 → junction 30 → road 17 |
| 9 | OppositeVehicleRunningRedLight | started at the roundabout's east entry and queued behind gated NPCs | enters junction 60 from road 24 (southbound), runner from the west arm (`direction=left`), exits via road 23 / 6 / 7; never enters the roundabout. A first attempt from road 23 got the ego frozen at red: the scenario freezes every light except the one nearest the ego, and the junction-60 poles on the south/east/north approaches carry two co-located lights each, so the wrong one stayed red; only the road-24 approach (light 183) is unambiguous |
| 11 | BlockedIntersection | blocker landed after the road-6/7 bend (junction 139) | trigger on road 7, **blocker at the T-junction 112** exit, route continues through junction 60 (left) to road 6 |
| 16 | VanillaNonSignalizedTurn | continued along the north edge lane into the roundabout; ego ended in the edge bushes | trigger on road 17, **right turn at junction 112**, ends on road 6; never touches the edge lane |
| 17 | YieldToEmergencyVehicle | EV spawned 140 m back (default); route ended 45 m after the trigger | ego starts on road 11 heading into the junction-60 light, trigger 1.6 m later, `distance=8`: the ambulance spawns at the end of the roundabout connector (yaw 29° off the lane, any further back is mid-bend) and pulls up behind the ego on a straight; route continues through the junction to road 6/7. Probed with a sidecar: the EV is a `ConstantVelocityAgent` that cannot steer any bend on this map at speed (understeers straight into the edge bushes at 11 m/s on the road-9 bend; upstream's 25 m/s is hopeless), and it gets no target so its lane-follower picks turns at random — so it needs a straight approach onto a stopped/slow ego and nothing else. The EV stays *behind* the ego (the autopilot never pulls over), which a forward camera cannot show — hence `REAR_PIP=1` / `--rear-pip` in the recorder. See also patch 13 (`TRITRACK_EV_SPEED_INCREMENT`) |
| 18 | ControlLoss | trigger on road 25, but the ego never got past the roundabout entry | route is the **east loop only** (roads 25/28/9/8/27, 0 junctions); noise events land on road 28, road 9 and road 27 |
| 19 | Accident | `distance=26` pushed the third wreck onto the junction-30 entry, spawn failed, scenario skipped | east loop inner lane, trigger on road 9 at (88.7,18.2), `distance=24`: police (79,32) on road 28, cars (69,32) and (63,32) on road 25, end point clamped at the junction-30 entry. Three constraints found on the way: (1) the trigger lane needs a sidewalk to its right for the warning prop (map-edge lanes such as road 23 lane 1 / road 6 lane 1 have none → `'NoneType' object has no attribute 'transform'`); (2) a wreck displaced onto a road-9 bend hits a lamp post (`Couldn't spawn an obstacle actor`); (3) the scenario's end check `WaitUntilInFrontPosition` is a half-plane test with no distance limit, so on this looped map an end point on the return leg counts as already passed and every actor is destroyed seconds after spawning — the end point must be clamped at a junction ahead of the ego |

**Later placements of the same classes (2026-09-24).** The other two or three
placements of each reworked class had the same defects and were corrected with
the same recipes, offline only (validated, not re-driven); previous file
`routes/cs3_bench100.xml.bak-20260924`:

| routes | class | correction |
|---|---|---|
| 33, 65, 97 | SignalizedJunctionLeftTurn | same 105 U-hook → left across junction 60 via connector 94 (route 1's site), different approaches/exits |
| 37, 69 | NonSignalizedJunctionRightTurn | same mini-roundabout binding → route 5's site (road 11 → junction 30). It is the only non-signalised right turn on the map with a crossing arm: entering junction 30 from road 25 has no left arm, so the flow source would fail as on route 0 |
| 72 | VanillaNonSignalizedTurnEncounterStopsign | 105 U-hook → left at sign 161 (route 8's fix). Route 40 already enters from the south arm, for which sign 161 is actually posted, and turns left: unchanged |
| 41, 73 | OppositeVehicleRunningRedLight | approaches from road 23 / road 5 (ambiguous co-located lights) → road-24 approach, runner from road 0. Straight through is the only drivable exit from that arm: connectors 99, 61 and 67 carry a sidewalk lane only |
| 75 | BlockedIntersection | blocker at the road-6/7 bend → trigger moved to road 6 so it lands in junction 60 (keypoints unchanged). Route 43 (junction 112) unchanged |
| 48, 80 | VanillaNonSignalizedTurn | both went straight through junction 112 → 48 turns left from road 7, 80 turns right from road 1 (route 16's fix) |
| 49, 81 | YieldToEmergencyVehicle | default 140 m spawn on bends → route 17's red-light layout, the only one the constant-velocity EV can drive |
| 50, 82 | ControlLoss | noise events land at 14/48/74 m after the trigger (`control_loss.py`), so only the 84 m junction-free east loop fits: 50 clockwise, 82 counter-clockwise (like 18) |
| 51 | Accident | trigger lane without sidewalk (side-prop crash) → route 83's geometry (road 9 lane 1, wrecks on road 28/25, end point at the junction-30 entry). Route 83 unchanged |

Site reuse is now heavier than the generator's (every class above sits on one
or two sites); report per-class results with that in mind.

**Obstacle family, routes 21-32 review (2026-09-24, offline only).** Reviewed on
the same videos: 21, 22, 23, 25, 26, 27, 28, 29 and 31 NOK, 24 ignored, 30 and
32 OK. Previous file `routes/cs3_bench100.xml.bak-20260924b`. The failure modes
are properties of the Bench2Drive classes on this map, so the repeats got the
same treatment:

| rule | why | classes |
|---|---|---|
| trigger lane needs a sidewalk on its right | `_spawn_side_prop` walks `get_right_lane()` and dereferences `None` → scenario skipped with `'NoneType' object has no attribute 'transform'`; the map-edge lanes (6/-1, 7/-1, 9/-1, 27/-1, 25/-1, 23/1, 17/-1, 15/1, …) have none | every obstacle class |
| two-ways classes need a two-way road at the obstacle | opposite flow is spawned on `get_left_lane()` | *TwoWays |
| the 50 m end point must be clamped at a junction *ahead* | `WaitUntilInFrontPosition` half-plane test; an end point past a bend counts as already reached and the actors are destroyed at once (route 19 originally, 28's "despawn") | Accident, Parked, Construction, OpensDoor (+TwoWays) |
| hazards close (6-12 m) and slow | end condition is ego-in-front-of-the-last-rider, which flips when the rider is on a bend; TriTrack motorcycles defaulted to 25 km/h so the autopilot never got in front → `bicycle_speed=12` | HazardAtSideLane, Motorcycle* |
| `<frequency value=…>` not `from/to` | `HazardAtSideLaneTwoWays` / `MotorcycleAtSideLaneTwoWays` read a single value (`'value'` KeyError otherwise); Accident/Parked/Construction TwoWays read an interval | those two |
| pedestrians need a junction entry with a sidewalk to the right | `PedestrianCrossing` walks right lanes to a `Sidewalk`; route 31's entry to junction 106 had none, and its path used the roundabout edge lane | PedestrianCrossing |

Corridors used (trigger lane, into a junction): road 6/23 lane 1 → junction 60
(`A`), road 25 lane 1 → junction 30 (`B`), road 17/1 lane -1 → junction 112
(`C`), road 7 lane 1 → junction 139 (`D`), road 9 lane 1 → road 28/25 →
junction 30 (`E`, obstacles on the straight after the bend).

| route | class | now |
|---|---|---|
| 21 | ConstructionObstacle | E, d=44: cones on the road-25 straight. Road 27 has no room for the 50 m end point before the bend, and on road 7 (first try) the `warningconstruction` trailer beside the trigger protruded into the lane and the autopilot parked behind it |
| 22, 58 | HazardAtSideLane(TwoWays) | C, d=8 |
| 23, 87 | AccidentTwoWays | A, d=14 / d=8 |
| 25, 55, 88 | Construction/Accident/ParkedTwoWays | E, d=40 (obstacle on road 25) |
| 26, 90 | HazardAtSideLaneTwoWays | kept, `frequency value=25`, d=12 / 22; 90 without the U-hook tail |
| 27 | VehicleOpensDoorTwoWays | A, d=24 (route 59's spot, which ran) |
| 28, 54 | MotorcycleAtSideLane / HazardAtSideLane | kept, d=6 so the ego passes them on the road-27 straight |
| 29, 86, 56 | Moto TwoWays / Hazard / ParkedTwoWays | B, d=8-10 |
| 91 | VehicleOpensDoorTwoWays | A, d=24 like 27 (on B the parked car could not spawn on road 25's sidewalk) |
| 31 | PedestrianCrossing | ego comes down road 7, walkers cross at the junction-139 zebra (`ContinentalCrosswalk` on road 144, world (-11,-19)); with patch 14 they step off ~55 m ahead. The junction-60 south entry was tried first: it works but has no zebra |
| 52, 84 | ParkedObstacle | A, d=20 / 12 |
| 60, 61 | MotorcycleAtSideLane(TwoWays) | E riders on road 28 (d=8) / D (d=8) |
| 85 | ConstructionObstacle | E, d=40, like 21 (the road-7 trailer problem made C suspect) |
| 92, 93 | Motorcycle(TwoWays) | kept / A; `bicycle_speed=12` |

**Weathers (2026-09-24).** The generator cycles four presets by route index and
spaces a class's placements 32 routes apart, so every repeat had inherited its
first placement's weather. The 2nd/3rd/4th placement of every class now rotates
through ClearNoon → ClearSunset → HardRainNoon → ClearNight starting from the
first placement's preset (routes 0-32 unchanged). Applied while `orion_bench100`
was on route 55, on the reviewer's call: in that run routes 75-99 carry the
rotated weathers, 33-74 the old ones. Previous file
`routes/cs3_bench100.xml.bak-20260924c`.

Pedestrian repeats: on the reviewer's instruction all three placements (31, 63, 95)
use the junction-139 zebra layout of route 31, with three different weathers
(31 ClearNight, 63 ClearNoon, 95 ClearSunset) instead of the file's default cycle,
which had put all three at night. Unchanged: 20, 24
(ignored by the reviewer; it has the sidewalk defect and will be skipped), 30,
32, 53, 57, 59, 62, 64, 89, 94, 96. Not re-driven: spawn
collisions on the sidewalk (open-door car) cannot be excluded until the next
autopilot pass.

**Autopilot pass over the repeats (2026-09-24).** All 34 repeats changed that day
were driven and filmed (`results/video/autopilot_fpv5_repeats/`). 29 showed
their scenario as intended. Four did not, twice in a row, and on the reviewer's
instruction now carry the *exact* placement of their reviewed sibling from
routes 21-31 with their own weather: 60 ← 28, 87 ← 23, 93 ← 29, 95 ← 31
(`tools`-less one-off, see the scratch script `copy_sibling.py` in the session).
The failure mode was the same each time: the background vehicle the `low`
preset spawns ahead of the ego stalled at the obstacle (or on the road-9 bend)
and the ego queued behind it before reaching the scene. Route 91 (open door)
was moved to route 27's spot after its parked car failed to spawn on road 25's
sidewalk; it works there.

**Map change.** OpenDRIVE signals **161** (the sign at the roundabout exit into
junction 60, world (23.9, 5.1), for route 8) and **162** (the sign at the road-11
entry to junction 30, world (13.4, 26.4), in front of route 5's spawn) were
changed from `Yield_DE`/type 205 to `Stop_DE`/type 206. Installed file and
durable copy `maps/complete_scene_3.patched-20260923.xodr`, md5
`3a5c41910643a2e56b5fccca082cf91c` (was `03582fe3…`); backup next to the
installed file as `complete_scene_3.xodr.bak-20260923-yield161`. CARLA spawns
the sign mesh from the signal record, so no re-cook is needed. Caveat: the
signal sits on connector road 66, so the `traffic.stop` trigger volume the
leaderboard's `RunningStopTest` uses is derived from that road, not from the
ego's approach lanes (road 5) — check the actor's affected waypoints before
scoring stop infractions on route 8.

Still open from the same review (judged OK by eye, but note): route 0's
`SignalizedJunctionRightTurn_1` and route 13's `EnterActorFlow_1` are skipped
at setup on this map ("no lane in the left direction" / `'start_actor_flow'`),
so those two routes run as plain navigation; route 2 uses the same 105 U-hook
as the old route 1.

## Known bad routes

**`cs3_bench100` route 0 — NPC deadlock at the junction-60 roundabout.**
Observed directly on screen 2026-09-05: three background vehicles reach a mutual
standoff at the roundabout and **none of them moves until the background manager
despawns one**. The ego queues behind them and sits still until
`ActorBlockedTest(min_speed=0.1, max_time=60)` (`route_scenario.py:432`) fails
the route as *Agent got blocked*.

It is not a traffic-density problem and not the light phasing: with
`TRITRACK_TRAFFIC` off *and* `TRITRACK_LIGHT_CYCLE=fast` (worst-case red cut from
47 s to 29 s, patch 9) the standoff still happens. The autopilot baseline hits it
too — route 0 scored DS 14.0 / RC 30.7, *Agent got blocked*.

Cost scales with agent speed, which is why it only became obvious with SimLingo:
the autopilot runs at ~2x realtime so a blocked route costs ~30 s of wall clock,
while SimLingo runs at ~0.03x, so the same 60 s timer costs **~36 minutes**.

**`cs3_bench100` route 4 — wedges the simulator (2026-09-07).** Four attempts
under SimLingo on the patched f2d build, all dead: at 0.65 s, 25.8 s, 14.9 s and
81.1 s of game time. The last one is a genuine wedge — ticks stopped at 14:37:18
and the log went completely silent, with no `Watchdog exception` yet (that fires
at 181 s). Skipped on the user's call; the run continued from route 5.

Note the first three of those four were **killed by the driver, not by CARLA** —
its old "no tick for 30 s" rule fired with no watchdog line in the log. So route
4's failure is established by the fourth attempt only. Anything measured before
2026-09-07 14:30 carries that confound.

**Skipped for now.** The SimLingo 100-route driver starts at route 1
(`START_ROUTE` overrides it). Revisit with:

- what makes the three NPCs mutually block — right-of-way on the roundabout
  connectors, or `BackgroundBehavior` handing them paths that cross;
- whether the roundabout's junction connectivity in the `.xodr` is at fault;
- `background_activity.py` despawn rules (`:1083` front-most vehicle, `:2418`
  junction cleared for a scenario) — the standoff resolves only when one fires.
