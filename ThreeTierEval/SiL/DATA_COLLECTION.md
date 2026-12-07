# TriTrack — collecting a SimLingo finetuning dataset

How to build a driving dataset on `complete_scene_3` for finetuning the SimLingo
VLA, how much of it you need, and the traps specific to this map.

`README.md` covers how the framework works; `HANDOVER.md` is the status note.
This file covers only data collection. The mechanism is
[`tools/collect_simlingo_data.py`](tools/collect_simlingo_data.py) and
[`tritrack/collect_patches.py`](tritrack/collect_patches.py).

---

## 1. Why finetune at all

SimLingo scores DS 86.0 / RC 97.1 on 220 stock-town Bench2Drive routes, and
drives fine on stock Town01 through TriTrack's own shim. On `complete_scene_3`
the ego never moves: 0.00 m over 700+ steps, `score_route 0.0`.

The failure is specific, and it is what makes finetuning the right tool:

- the **route head is correct** — the predicted path tracks the street, so the
  model is perceiving the road geometry;
- the **speed waypoints collapse** to zero, so `control_pid` brakes;
- the **language head confabulates** a different false reason each frame
  ("red traffic light", then "stop sign") for things that are not there.

A correct route head with a collapsed speed head is a domain gap, not a broken
integration or a bad sensor config — three independent measurements (Town01
control, the model's own harness, the debug visualiser) say the wiring is fine.
So this is **domain adaptation**, which needs far less data than teaching a
model to drive.

> Before spending a day on collection, re-run the Town01 control to confirm the
> harness still works, and check the speed collapse is not triggered by
> something config-shaped. The confabulated "red traffic light" plus this map's
> real 47 s reds is a suspicious coincidence, and a finetune is an expensive fix
> for a signal-timing artefact.

---

## 2. How much data

**The binding constraint is the map, not the frame count.**

`complete_scene_3` is **913 m of total centerline** across 67 roads, 84 driving
lanes and 6 junctions — and 641 m of that is junction connecting-roads, which
overlap heavily. The 8 routes in `routes/cs3_routes.xml` are 78–355 m each.

The collector saves at **4 frames/sec** (`data_save_freq = 5` at 20 FPS sim), so
with baseline autopilot durations of 35–196 s of game time a route yields
roughly **150–500 frames**, and one pass over all 8 existing routes is only
**1–2k frames**.

Past a few tens of thousands of frames you stop adding information and start
duplicating views. What you are actually buying is **diversity** — routes,
weather, time of day, traffic — not frames.

| Tier | Frames | Collection | What it buys |
|---|---|---|---|
| **0 — sanity** | 1–2k | ~1 h | Proves the pipeline trains and the speed head can move off zero. Deliberately overfit, eval on the same routes. If DS does not budge here, more data will not help. |
| **1 — the target** | **30–50k** | ~4–8 h | 40–60 generated routes covering all 6 junctions in every approach × turn direction, × 4–6 weather/lighting variants. Where a working map-adapted model should appear. |
| **2 — diminishing** | 100k+ | days | Only worth it once you add background traffic and scenarios, i.e. new *behaviour*, not new frames. |

Sizing logic for tier 1: ~6 junctions × ~4 approaches × 3 maneuvers ≈ 70
junction-maneuver combinations, wanting ≥100 samples each. Junctions are a
minority of driving time, so that lands near 10k frames per weather pass at 50
routes × 200 frames — about 40k over four passes.

Generate the wider route set offline, no simulator needed:

```bash
python tools/make_routes.py --map complete_scene_3 --count 50 \
    --min-length 80 --max-length 400 --out routes/cs3_collect.xml
```

---

## 3. Traffic lights: what the `.xodr` does and does not define

This is the single biggest data-quality trap on this map, so it gets its own
section.

### The `.xodr` carries no timing

A traffic light in `complete_scene_3.xodr` (signal 172, road 82, junction 56) is
exactly this:

```
name="" id="172" s=17.15 t=0.0 zOffset=0.0 hOffset=0.0
roll=0.0 pitch=0.0 orientation="none"
dynamic="yes" type="1000001" subtype="-1"
children: [validity, userData]
```

No green/yellow/red field — and no OpenDRIVE attribute for one to live in.
`dynamic="yes"` / `type="1000001"` only mark it as *a traffic light* rather than
a static sign.

The controllers carry the grouping, and nothing more:

```xml
<controller name="ctrl176" id="176" sequence="0">   <!-- signals 168, 169 -->
<controller name="ctrl177" id="177" sequence="1">   <!-- signals 170, 171, 174 -->
<controller name="ctrl178" id="178" sequence="2">   <!-- signal 172 -->
<controller name="ctrl179" id="179" sequence="3">   <!-- signals 173, 175 -->
```

`sequence` is phase *order*, not duration. The 10 s green / 3 s yellow comes
from CARLA's traffic-light component defaults, applied per group at map load.
(The constant is not greppable in this install — the packaged build ships only
client-side LibCarla under `Plugins/carlaviz/` — but it was confirmed by live
measurement: 47 s red, 10 s green on every working light.)

### Why the red is 47 s

CARLA drives a signal group by handing each controller the road in turn:

```
cycle = n_controllers × (green + yellow)
red   = cycle − green          # i.e. the sum of the other phases
```

Junction 56 exports **four** controllers, so an approach waits out three other
phases. The 47 s red is not a duration anyone configured — it is a phase-count
consequence. **You cannot shorten it by editing the `.xodr`.** The map-side fix
is fewer signal phases in RoadRunner (2 instead of 4 roughly halves it), or
splitting junction 56 into the separate intersections it physically is.

### Why it poisons a dataset

Six of eight baseline routes ended blocked at a red. At 4 frames/s a 47 s wait
is ~190 stationary frames, so a naively collected dataset would be nearly **half
"ego stopped at a red light"**. SimLingo's own bucket mix budgets ~14% for that
kind of frame (`start_from_stop: 0.07`, `leading_object_traffic.traffic_light:
0.07`).

And the direction is exactly wrong: the failure being fixed is *the model stops
when it should not*. Training it on a corpus dominated by stopping reinforces
the bug.

Note this is a **data-quality** problem, not a run-survival one:
`leaderboard_autopilot` uses `max_time=180.0` for `AgentBlockedTest`
(`route_scenario.py:433`), not the 60 s the evaluation leaderboard uses, so
collection routes will not *fail* on a 47 s red. They will just fill up with
useless frames.

### The fix: override at runtime, for collection only

`set_green_time` / `set_yellow_time` / `set_red_time` exist and work
(`python_api.md:2422+`, backed by `TrafficLight::SetGreenTime`). The collector
applies them after world load, in `tritrack/collect_patches.py`.

Because red is derived from the other phases, **green+yellow is the lever** and
`set_red_time` is nearly inert for grouped lights. The defaults are green 6 s,
yellow 2 s, which takes the four-phase cycle from ~60 s to 32 s: ~24 s worst
case wait, ~12 s on average, or roughly 48 stationary frames per junction
encounter. That is realistic without being dominant.

**This override is deliberately absent from the evaluation path.** It changes
the benchmark's semantics away from the map's own signal plan, which is fine
when you are not scoring anything and unacceptable when you are. Hence two
patch modules:

| | Evaluation | Collection |
|---|---|---|
| leaderboard | `Bench2Drive/leaderboard` (vendored) | SimLingo's `leaderboard_autopilot` |
| patches | `tritrack/patches.py` | `tritrack/collect_patches.py` |
| touches the world? | **no** | **yes** — retimes lights |

Keep it that way. Publish scores against the map's real signal plan.

> Side effect worth tracking: collecting only under short reds means the model
> sees few long-wait examples. Given the failure mode, erring that way is right
> — but keep a modest share of genuine red-light stops rather than eliminating
> them. The collector's summary reports the stationary fraction so you can see
> where you landed.

---

## 4. The dataset layout contract

`simlingo_training/dataloader/dataset_base.py:190` does:

```python
route_dirs = glob.glob(f"{repo_path}/" + self.data_path + '/data/simlingo/*/*/*/Town*')
```

Neither the depth nor the `Town` prefix is configurable upstream, and a
mismatch fails **silently** — the loader just reports 0 routes. So:

- `$SAVE_PATH` must sit **exactly three levels** below `data/simlingo`;
- route directories must start with **`Town`**. `team_code/autopilot.py:131`
  names them `"<TOWN>_Rep<REPETITION>_<route_index>"` from the environment, so
  `TOWN=Town_cs3` satisfies it. Nothing in the training dataloader parses a
  town *number*, so the suffix is free.

The collector lays out:

```
datasets/cs3_simlingo/
├── data/simlingo/tritrack/routes_training/<Weather>/Town_cs3_Rep0_0/
│   ├── rgb/0000.jpg                 # front camera
│   ├── rgb_augmented/0000.jpg       # a real second camera at a shifted pose
│   ├── measurements/0000.json.gz    # speed, target_speed, route, hazards, ...
│   ├── boxes/0000.json.gz
│   ├── lidar/0000.laz
│   └── results.json.gz              # written at route end
├── routes/                          # the per-weather route XMLs actually driven
├── results/                         # evaluator checkpoints
└── logs/carla.log
```

`routes_training` / `routes_validation` are in the path on purpose:
`dataset_base.py:206-211` splits train/val by testing for those substrings
whenever the dreamer datamodule is active (which `simlingo_seed1` uses). Collect
a held-out slice with `--split routes_validation` and a different route file.

Two more upstream behaviours to know:

- `autopilot.py:135` mkdirs each route dir with `exist_ok=False`, so re-running
  the same `(weather, repetition)` fails route-by-route instead of resuming.
  Use `--resume`, or `--rep-start` to add passes alongside existing ones.
- `filter_infractions_per_route` drops any route dir without `results.json.gz`,
  i.e. every route where CARLA crashed. The collector's summary counts these.

`rgb_augmented` is **not** a synthetic shift — PDM-Lite renders a genuine second
camera at an offset pose during collection, and that is what feeds
`img_shift_augmentation` at training time. It is why storage is ~2 images per
frame.

---

## 5. Storage

~250 KB/frame (two JPEGs, two gzipped JSONs, one LAZ). So:

| Frames | On disk |
|---|---|
| 2k (tier 0) | ~0.5 GB |
| 40k (tier 1) | ~10 GB |
| 100k | ~25 GB |

828 GB free on `/` as of 2026-08-17. Not a constraint. The LiDAR is dead weight
for a vision-only model but `data_agent.py` writes it unconditionally, and
editing that file is not worth the divergence from upstream.

---

## 6. Skip the language labels

Commentary / VQA / Dreamer labels come from generators
(`dataset_generation/language_labels/…`) that depend on PDM-Lite's auxiliary
simulator state and assume CARLA-standard signage and background traffic. On a
twin with German RoadRunner signs (`Stop_DE`, `Yield_DE`), 3.3 m lanes and no
traffic spawns, they will produce garbage.

Set `use_commentary: False` and `use_qa: False` and finetune driving only —
which is also the head that is actually broken. The confabulating language head
is a *symptom* of the speed collapse, not a second problem to fix with data.

---

## 7. Training notes

The reference recipe (`simlingo_training/config/experiment/simlingo_seed1.yaml`)
is InternVL2-1B, LoRA `r=32 alpha=64 dropout=0.1`, `lr 3e-5`, batch 6 × 8 GPUs
= effective 48, 15 epochs, bucket-balanced sampling.

**Hardware.** One RTX 5080, 16 GB. Expect batch 2–4 with bf16 + gradient
checkpointing, so use gradient accumulation ×12–24 to hold the effective batch
near 48. The env is already ahead of the repo's pins and works on Blackwell:
torch 2.7.0+cu128 with `sm_120`, flash-attn 2.7.4, peft 0.13.2, lightning
2.3.3, transformers 4.46.3. `wandb` is absent (install or disable logging);
`deepspeed` is absent and unnecessary single-GPU.

**Overfitting is the danger, not underfitting.** 913 m of road with no
background traffic will happily teach a LoRA "this map = follow the memorised
path", destroying the general ability that makes SimLingo worth evaluating.
Mitigate by mixing original SimLingo data as replay at roughly **10–30% new /
70–90% original**. If you cannot host the HF dataset, go light-touch instead:
LoRA `r=8–16` rather than 32, `lr ~1e-5`, 1–2 epochs.

**Always re-run the Town01 control after a finetune.** It is the forgetting
detector, and a twin score without it is not interpretable.

**Buckets.** `simlingo_seed1` wants `carla_bucket_v12_dreamer` and 15 buckets
from `buckets_paths.pkl`. On a small custom dataset switch to
`carla_no_buckets.yaml`, or regenerate with
`dataset_generation/data_buckets/carla_get_buckets.py`.

---

## 8. Running the collector

```bash
# see the plan, touch nothing
python tools/collect_simlingo_data.py --dry-run

# tier 0 — pipeline sanity, one weather, ~1-2k frames
python tools/collect_simlingo_data.py --weathers ClearNoon --repetitions 1

# tier 1 — the real target
python tools/make_routes.py --map complete_scene_3 --count 50 \
    --min-length 80 --max-length 400 --out routes/cs3_collect.xml
python tools/collect_simlingo_data.py \
    --routes routes/cs3_collect.xml \
    --weathers ClearNoon,CloudyNoon,WetNoon,ClearSunset,HardRainNoon,ClearNight \
    --repetitions 2

# a held-out validation slice
python tools/collect_simlingo_data.py --routes routes/cs3_devtest.xml \
    --split routes_validation --weathers ClearNoon --repetitions 1

# report on what is already on disk
python tools/collect_simlingo_data.py --summarise-only
```

The collector runs its own CARLA server on port **2500** (2000 / 2010 / 3000 /
9090 belong to other users on this workstation). Unlike the evaluation path —
where Bench2Drive's evaluator starts the server, hence `run_eval.sh`'s "do not
start one yourself" — SimLingo's `leaderboard_autopilot` evaluator does not, so
this script owns it and health-checks the RPC port instead of the upstream
blind `sleep 180`.

Read the summary it prints at the end. The number that matters is the
**stationary fraction**; over ~25% means the light timing or the routes need
another look before you train on it.

### Environment

Collection runs under the `simlingo` conda env, but PDM-Lite needs a longer tail
of packages than SimLingo *inference* does. Added 2026-08-17:

| Package | Why |
|---|---|
| `laspy[lazrs]` | `data_agent.py:13` imports it at module level; LiDAR is written unconditionally |
| `gym` | `team_code/birds_eye_view/chauffeurnet.py:8` |
| `h5py` | same file, line 12 |
| `webcolors==1.13` | pinned down from 25.10.0 — `CSS2_HEX_TO_NAMES` was removed upstream, and `data_agent.py:31` imports it. `environment.yaml:241` pins the same version. |

`tools/collect_simlingo_data.py` import-probes the whole stack in the child env
during preflight, so a missing package fails in two seconds rather than several
minutes into a run with the map already loaded.

---

## 9. Checklist before a long collection

1. `--dry-run` first; confirm the route count, weathers and save path.
2. Confirm `--town-tag` starts with `Town` (preflight enforces it).
3. Confirm the light retiming actually applied — `collect_patches` prints the
   read-back values per pass; if CARLA declined them you will see the map
   defaults there.
4. Run tier 0 and read the summary before committing to tier 1.
5. Keep the Town01 control run handy; you need it after training, not before.
