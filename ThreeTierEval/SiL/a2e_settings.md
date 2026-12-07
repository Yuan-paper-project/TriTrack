# a2e settings — closed-loop controller for the alpamayo2edge stage-2 student

Portable record of the controller configuration that makes `a2e_bundle_run7`
drive on `complete_scene_3`. Written 2026-10-31; everything here was measured on
this map, not assumed.

**Result it produced.** `cs3_bench100` route 3 (198 m, `NonSignalizedJunctionLeftTurn_1`):

| configuration | DS | RC | status |
|---|---|---|---|
| bundle defaults (overnight run of 18 routes) | 4.52 | 7.62 | Agent got blocked |
| plan rejection, creep off | 3.13 | 4.81 | Agent got blocked |
| **this configuration** | **64.00** | **100.00** | **Completed** |

with **0 creeps** — every metre driven by the model's own plans — and no
collisions and no lane departures.

---

## 1. What the model does and does not do

Established by inspecting 4813 saved chain-of-cause samples and 3755 saved plans
across 20 routes. **Do not re-diagnose these from scratch:**

* **Perception and reasoning are fine.** The chain-of-cause is scene-appropriate
  and sometimes finely so — it distinguishes a dedicated left-turn signal phase
  ("Turn left at the intersection since the left-turn traffic light is green")
  from a general green.
* **The trajectory head is fine.** 99.4% of plans are moving plans, median
  16.9 m over the 6.4 s horizon, and ~30% carry real lateral curve (p90 20 m).
  It tracks bends correctly on camera.
* **It flip-flops at a standstill.** ~30% of plans issued at v≈0 come back
  degenerate (0.5–1.6 m instead of ~16.7 m). Bench2DriveZoo's PID reads
  `desired_speed` from the first second of plan, so a degenerate plan commands a
  **full brake**, which kills the momentum the good plans just built.
* **The language head can disagree with the trajectory head.** Observed the CoC
  saying "the lane bends right" while the plan correctly curved left. Trust the
  plan.
* **Chain-of-cause grammar** (useful if you want to act on intent): utterances
  begin with `Stop` (1758 of 4813), `Keep lane`, `Keep distance`, `Turn
  left/right`, `Adapt speed`, `Slow down`, `Nudge right`. At a red light it says
  **"Stop for the red traffic light"** — never "wait". So `^Stop` is a clean
  stop-intent discriminator. Do **not** key on `Keep distance … stopped ahead`:
  the model emits that even when the lead vehicle is far away.

## 2. The one change that mattered

Everything else below is tuning. The decisive fix is the **cross-track term**.

Pure pursuit steers toward a point on the **plan**, and the plan originates at
the ego — so its cross-track error is zero by construction and *nothing can pull
the car back once it has drifted*. That is the whole failure chain seen on 89% of
routes: drift out of lane → hit terrain/kerb/pole → wedge → "Agent got blocked",
sitting at full throttle against scenery.

The fix supplies the missing absolute reference: the **route**. The agent already
computes `route_xy` (near + far target in the ego frame) for the model, so it is
captured by wrapping `cm.route_points_ego`, and a Stanley-style term is added to
the geometric steering command:

```
delta_ct = atan2(A2E_PP_CT_GAIN * e, max(v, A2E_PP_CT_V0))      e = near target's lateral offset
steer   += -degrees(delta_ct) / A2E_PP_MAX_STEER_DEG            CARLA: +steer = right
```

After it: cross-track error median **0.70 m**, max 2.96 m; lane departures gone.

## 3. Files you need

Copy these to the other machine's TriTrack checkout:

| file | role |
|---|---|
| `baselines/a2e_tuned_agent.py` | **the whole controller stack.** Subclasses the bundle's `A2EAgent`; the bundle itself is never modified |
| `baselines/run_a2e.sh` | launcher; picks the shim when `A2E_PRIME_HISTORY` or `A2E_PURE_PURSUIT` is set |
| `baselines/run_a2e_bench100.sh` | chunked/resumable 100-route driver; carries the config below as defaults |
| `tools/overlay_plan.py` | draws the predicted trajectory + aim point onto the FPV video (diagnostics) |

`tritrack.env` needs:

```
A2E_BUNDLE=/path/to/a2e_bundle_run7
A2E_SERVER_PYTHON=/path/to/a2e-server-venv/bin/python
```

## 4. The configuration

Defaults already in `a2e_tuned_agent.py` are marked ✓ — you only need to export
the four that differ. The bench100 driver exports all of them for you.

```bash
export A2E_PRIME_HISTORY=1      # not default
export A2E_PURE_PURSUIT=1       # not default
export A2E_PP_GAIN=2.0          # not default (module default 1.0)
export A2E_PP_VMAX=4.0          # not default (module default 5.0)
export A2E_PP_SMOOTH=0.1        # not default (module default 0.2)
```

| knob | value | what it does / why |
|---|---|---|
| `A2E_PRIME_HISTORY` | 1 | Below `A2E_PRIME_BELOW` the 16-pose ego history handed to the model is replaced by a straight-line approach at `A2E_PRIME_SPEED`. An all-zero history is the training set's "standing" signature, so a stopped ego is fed the strongest possible evidence that it is stopped. With this alone (creep off) the model drives itself at ~0.35 m/s. **Fabricates an observation — report it.** |
| `A2E_PRIME_SPEED` ✓ | 3.0 | m/s of the fabricated approach |
| `A2E_PRIME_BELOW` ✓ | 0.1 | m/s below which priming applies |
| `A2E_PLAN_REJECT` ✓ | 1 | Hold the previous plan when a new one is < `FRAC` of the recent median. Kills the standstill flip-flop. ~30% of plans are rejected at a standstill, ~0 once moving |
| `A2E_PLAN_REJECT_FRAC` ✓ | 0.35 | |
| `A2E_PLAN_REJECT_MIN_REF` ✓ | 5.0 | m; don't reject unless the recent median was at least this long |
| `A2E_PLAN_HOLD` ✓ | 10 | sim ticks (0.5 s). **Bounds the risk**: a short plan can be *correct* (red light, lead vehicle), so an outlier is only held off this long — a model that genuinely means to stop gets its way |
| `A2E_PURE_PURSUIT` | 1 | Replaces **only** the steering. Throttle/brake stay the parent PID's |
| `A2E_PP_CT_GAIN` ✓ | 0.6 | **the cross-track term — the change that mattered.** 0 disables |
| `A2E_PP_CT_V0` ✓ | 2.0 | m/s floor in the Stanley denominator; softens it at rest |
| `A2E_PP_MODE` ✓ | time | aim at the plan's t+`PP_T` point. That is the horizon the checkpoint was *gated* on: `val_t0_ade_3s` 1.10 m vs 3.48 m over the full 6.4 s |
| `A2E_PP_T` ✓ | 2.0 | s |
| `A2E_PP_MIN` / `A2E_PP_MAX` ✓ | 5.0 / **7.0** | m. **7, not 12**: at 11.6 m the aim point lands where the plan is still straight and the bend develops beyond it — measured steer −0.041 against a plan that clearly curved |
| `A2E_PP_R_FRAC` ✓ | 0.5 | `L_d` ≤ this × turn radius; stops a long look-ahead cutting the corner |
| `A2E_PP_GAIN` | **2.0** | Steering gain. The `delta/70°` mapping is *geometrically correct* (CARLA `max_steer_angle` really is 70° for `lincoln.mkz_2020`), so commands legitimately look small. The gain compensates for what pure pursuit lacks: tyre slip, and residual cross-track |
| `A2E_PP_SMOOTH` | **0.1** | low-pass on the steer command; pure pursuit is geometric where the PID had damping |
| `A2E_PP_ALAT` ✓ | 2.0 | m/s². Target speed capped at `sqrt(a_lat / kappa)` |
| `A2E_PP_CURV_T` ✓ | 4.0 | s of plan scanned for the sharpest bend. **Scan the whole plan, not the aim point** — on route 3 the aim point read κ 0.0006 (no reason to slow) while the plan already bent 40 m left; the turn only reached the aim point at 6.3 m/s and it hit the wall at 8.4 |
| `A2E_PP_CURV_STRIDE` ✓ | 5 | plan points per curvature triple (0.5 s). Uses **local (Menger) curvature**, not `2y/(x²+y²)`: the latter is the arc from the *ego* to a point and reads 0.02 where the real bend is 0.07 |
| `A2E_PP_VMAX` | **4.0** | m/s hard ceiling. The curvature cap alone still overshot (7.84 against a 5.45 target) because the speed PID carries a 40-sample integral. **But see the warning below — 4.0 is probably too low.** |
| `A2E_PP_WHEELBASE` ✓ | 2.85 | m, Lincoln MKZ |
| `A2E_PP_MAX_STEER_DEG` ✓ | 70.0 | **verified** from `get_physics_control()` |
| `A2E_CREEP` ✓ | 1 | keep it **on** — see §5 |
| `A2E_CREEP_STUCK_S` ✓ | 4 | **sim** seconds, not wall clock (`stuck_ticks = stuck_s * SIM_HZ`). At ~0.06x realtime, 4 s ≈ 65 s real. The bundle's 40 s is ~10.6 min real and gives only ONE attempt before the 60 s `ActorBlockedTest` |
| `A2E_CREEP_THROTTLE` ✓ | 0.75 | the bundle's 0.4 moves the car ~3 cm; 0.75 reaches 5.3 m/s in one push |
| `A2E_CREEP_S` ✓ | 2.5 | s |
| `A2E_CREEP_V_STILL` | 0.5 | m/s. The bundle hardcodes 0.1 and does not expose it; priming sits just above 0.1, which suppressed the creep entirely. The bench100 driver exports 0.5 |
| `A2E_CREEP_CANCEL_V` ✓ | 1.0 | m/s. **Essential.** The bundle's creep forces `throttle ≥ 0.75, brake = 0` for the *whole* window, so a 2.5 s creep is a 2.5 s full-throttle launch the speed cap cannot touch (1.2 → 6.1 m/s, braking only at 8.2). This ends it once the car is moving |
| `A2E_CREEP_RESPECT_STOP` ✓ | 0 | Optional: suppress the creep while the CoC starts with `Stop`. Off by deliberate choice — the model reasons about lights correctly and the creep now fires rarely. Accepted exposure: with `TRITRACK_LIGHT_CYCLE=fast` a red holds ~21 s, so a legitimately waiting car passes the 4 s timer and may be pushed into the junction |

Map-side, for comparability: `TRITRACK_LIGHT_CYCLE=fast`.

### ⚠ `VMAX` and the 200 s route limit

`scenario_manager.py:183` kills a route at `tick_count > 4000` — **200 s of game
time at 20 Hz** — and reports it as `Failed - TickRuntime`. It is a TIME LIMIT,
not a simulator crash. In the 100-route run, **18 of 87 routes died this way,
every one at exactly 200.1 s**, while completed routes had a median of 97.7 s
and two finished at over 190 s.

A ~200 m route inside 200 s needs **≥1 m/s average including every light wait**.
With `VMAX = 4.0` and this model's stop-start behaviour that is marginal, and the
1263 `min_speed` infractions ("speed is X% of the surrounding traffic's")
corroborate it.

**`VMAX` is a blunt global ceiling, and the corner-speed job is already done by
the curvature cap** (`A2E_PP_ALAT`, which limits speed by bend radius). `VMAX`
only adds a limit on the straights, where speed is free. Raising it to ~7 m/s
while leaving `A2E_PP_ALAT` alone should recover most of those timeouts without
bringing back the understeer that `VMAX` was introduced to stop. Untested at the
time of writing — verify on routes 85 and 89, which timed out at RC 66 and 38.

Do not "fix" a TickRuntime rate by excluding those routes from the aggregate:
they are genuine driving failures (too slow), not void runs.

## 5. Keep the creep

It was tested without (`A2E_CREEP=0`) and every metric got worse: DS 3.13 / RC
4.81 vs 4.52 / 7.62. Its real job is **un-wedging after a collision**, not
launching from rest — with it disabled the car hit terrain and sat there at full
throttle for 60 s. With the rest of this stack working it fired **0 times** on
route 3, so it costs nothing and is there when needed.

## 6. Pitfalls — things that cost hours here

* **Do not shadow module defaults from the shell.** `run_a2e.sh` used to
  `export A2E_PP_MIN=${A2E_PP_MIN:-3.0}`, so changing the Python default did
  nothing. It now only exports what the caller actually set.
* **`A2E_CREEP_STUCK_S` is sim seconds.** Multiply by ~16 for wall clock here.
* **The creep event's `pos` is GPS-derived and noisy.** It showed 1.41 m of
  "movement" where the actor transform showed 0.000 m. For ground truth use
  `results/a2e_viz/<run>/<route>/metric_info.json`, which logs the actor
  `location` every step.
* **A second CARLA client needs `world.wait_for_tick()`** before `get_actors()`
  in synchronous mode, or it sees an empty world.
* **Never `--draw-route`** on the recorder for a scored run: it draws into the
  simulator and is visible to the ego's own cameras.

## 7. Bundle setup on a new machine

The export ships no `env/`, so only the "use your own env" path exists:

```bash
uv venv --python 3.13 ~/envs/a2e-server
uv pip install --python ~/envs/a2e-server/bin/python -r $A2E_BUNDLE/requirements-server.txt \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    --extra-index-url https://nvidia-cosmos.github.io/cosmos-dependencies/v1.5.0 \
    --find-links https://whl.natten.org --index-strategy unsafe-best-match
# the three deps/ need INSTALLED METADATA, not just PYTHONPATH as the README says:
# physical_ai_av/__init__.py calls importlib.metadata.version() on itself
for d in physical_ai_av alpamayo1.5 cosmos-framework; do
    uv pip install --python ~/envs/a2e-server/bin/python --no-deps -e $A2E_BUNDLE/deps/$d
done
A2E_SERVER_PYTHON=~/envs/a2e-server/bin/python bash $A2E_BUNDLE/setup.sh
```

`setup.sh` is **not optional**: `code/configs/closed_loop.yaml` ships pointing at
the build machine's `/bulk/users/vla` paths. `flash-attn` and `natten` are
prebuilt `+cu128.torch210` wheels, so nothing compiles.

Measured here on an RTX 4090: student 8.5 GiB + CARLA ~7 GB = 18.2 / 24.5 GB, so
**Epic quality fits**; ~1.26 s/plan, **~0.06x realtime**.

## 8. How to report a score from this

This stack **deviates from the bundle's own closed-loop setup**, and the steering
it replaces is the Bench2DriveZoo PID behind the published UniAD / VAD / ORION
numbers. Priming additionally fabricates a proprioceptive observation and the
creep a throttle. Report as **"a2e run 7 + TriTrack control stack"**, never as the
checkpoint's unaided closed-loop performance, and state the configuration.

`grep -c CREEP results/<run>_c*.a*.log` is the honesty check: it says how much of
the motion was the harness pushing rather than the model driving. On route 3 it
was zero.
