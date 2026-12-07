# ThreeTierEval / SiL — closed-loop VLA evaluation in CARLA

Software-in-the-Loop tier of TriTrack. It evaluates end-to-end driving models
(VLAs) closed-loop in **CARLA 0.9.15** on **`complete_scene_3`**, a digital twin
of a real test site. It uses the **Bench2Drive** leaderboard unmodified, so
Driving Score / Route Completion / Success Rate keep their published definitions.

## How the code is organised

```
SiL/
├── run_eval.sh            entrypoint: sets up env (DISPLAY, LD_LIBRARY_PATH, PYTHONPATH), runs the evaluator
├── tritrack.env.example   the ONLY place for machine-specific paths (copy to tritrack.env)
├── tritrack/              the framework
│   ├── patches.py         runtime monkey-patches of the vendored leaderboard (custom map, traffic, scenarios)
│   ├── run_evaluation.py  wrapper around Bench2Drive's leaderboard_evaluator
│   ├── config.py          paths + map registry
│   ├── routegen.py        offline route generation from the .xodr
│   └── report.py          results json -> DS / RC / SR / infraction / ability tables
├── baselines/             one agent shim + one launcher per model (see below)
├── routes/                route XMLs — cs3_bench100.xml is the 100-route benchmark
├── maps/                  patched .xodr, edge-barrier layouts, map notes
├── scenarios/             custom scenario classes (motorcycle hazard, template)
├── tools/                 validation, route/map tools, mem_guard.sh, rescoring, plotting
├── configs/               map registry / ability-map overrides
├── environment*.yml       conda envs (evaluator + per-model)
├── Bench2Drive/           vendored upstream, UNMODIFIED (all changes go in tritrack/patches.py)
└── results/               run outputs (gitignored)
```

Every model is run as a leaderboard `AutonomousAgent`. A shim in `baselines/`
adapts the model's own inference code. A launcher `baselines/run_<model>.sh`
switches to that model's Python env and forwards every other flag to
`run_eval.sh`. For the full background, see [`FRAMEWORK.md`](FRAMEWORK.md);
for the eval cookbook, traps and known-bad routes, see
[`RUNNING_EVALS.md`](RUNNING_EVALS.md).

---

## 1. Prerequisites

* Linux, an NVIDIA GPU (24 GB was enough for every model except where noted), a
  running X server, or `-RenderOffScreen` (see below).
* conda/miniconda, `git`, `huggingface-cli` (`hf`).
* `systemd --user` (`tools/mem_guard.sh` uses it to cap the memory of each run).

## 2. The CARLA + map package (shared separately)

CARLA 0.9.15 and the cooked `complete_scene_3` map are distributed **together as
one archive**: `carla_0.9.15.tar.zst`, ~27 GB extracted. Always use the
**whole** package. The map binds to CARLA's base materials, so copying only
`Content/complete_scene_3/` into another CARLA build gives untextured roads.

```bash
# extract onto a Linux filesystem (ext4) — NOT exFAT/NTFS: exec bits and symlinks are needed
tar -xpf carla_0.9.15.tar.zst -C /path/to/                # -> /path/to/carla_0.9.15

# sanity checks
test -x /path/to/carla_0.9.15/CarlaUE4.sh && echo "exec bit OK"
XODR=/path/to/carla_0.9.15/CarlaUE4/Content/complete_scene_3/Maps/complete_scene_3/OpenDrive/complete_scene_3.xodr
md5sum "$XODR"     # expected: 3a5c41910643a2e56b5fccca082cf91c
# if it differs, install the patched OpenDRIVE that all results were produced with:
cp maps/complete_scene_3.patched-20260923.xodr "$XODR"
```

## 3. Python environments

The evaluator runs in one env. Most models run their own inference in a
separate env (see the table in §5).

```bash
conda env create -f environment.yml           # -> zhiyuan_b2d  (evaluator: carla 0.9.15, py3.10)
python -c "import carla, py_trees, shapely, xmlschema, ephem, tabulate, dictor"
```

If packages in `~/.local` shadow the env, export `PYTHONNOUSERSITE=1`.

## 4. Configure and smoke-test

```bash
cp tritrack.env.example tritrack.env
$EDITOR tritrack.env
#   TRITRACK_CARLA_ROOT=/path/to/carla_0.9.15                         (required)
#   TRITRACK_PYTHON=/path/to/envs/zhiyuan_b2d/bin/python3             (required)
#   TRITRACK_DISPLAY=:0                       a live X server, or
#   TRITRACK_CARLA_ARGS=-RenderOffScreen      for headless machines
#   + the keys of whichever model(s) you run (§5)

python tools/validate_setup.py     # offline preflight; 11 known failures / 0 warnings is a correct install
./run_eval.sh --smoke              # CARLA autopilot on routes/cs3_devtest.xml
```

`validate_setup.py` always reports 11 failures on a correct install. Nine are
legacy routes that target the old `complete_scene_2` map. Two are scenario
triggers that project into a junction. Any *other* failure is a real problem.

**Do not start CARLA yourself.** The evaluator launches and kills its own
server from `TRITRACK_CARLA_ROOT`. The default ports are RPC `2500` (it also
uses 2501 and 2502) and Traffic Manager `8000`.

---

## 5. Running the models

Model code and weights are **not** in this repo. For each model, clone the
upstream repo, download the weights, build its env, and put the paths in
`tritrack.env`. `tritrack.env.example` documents every key.

| Model | Upstream code | Weights | Env | `tritrack.env` keys |
|---|---|---|---|---|
| **Autopilot** (reference) | — | — | `zhiyuan_b2d` | — |
| **SimLingo** | `github.com/RenzKa/simlingo` | HF `RenzKa/simlingo` → `…/checkpoints/epoch=013.ckpt/pytorch_model.pt` | `conda env create -f environment-simlingo.yml` | `SIMLINGO_ROOT`, `SIMLINGO_CKPT`, `SIMLINGO_PYTHON` |
| **ORION** | `github.com/xiaomi-mlab/Orion` (build its mmcv fork) | `hf download poleyzdk/Orion --local-dir $ORION_ROOT/ckpts` (52.6 GB, needs both `Orion.pth` and `pretrain_qformer/`) | `conda env create -f environment-orion.yml` | `ORION_ROOT`, `ORION_CKPT`, `ORION_PYTHON` (`ORION_PRECISION=fp16` default) |
| **MindDrive** | `github.com/xiaomi-mlab/MindDrive` | `hf download poleyzdk/Minddrive` (`minddrive_3b_rltrain.pth`) | clone of the ORION env + `pip install transformers==4.45.2 lyft_dataset_sdk stable_baselines3 gym h5py` | `MINDDRIVE_ROOT`, `MINDDRIVE_CKPT`, `MINDDRIVE_PYTHON` |
| **ReCogDrive** | `github.com/xiaomi-research/recogdrive` (`pip install -e .`) | HF `owl10/ReCogDrive-VLM-8B` → `$RECOGDRIVE_ROOT/ckpts/ReCogDrive-VLM-8B/`; HF `owl10/ReCogDrive-8B-RL` → `$RECOGDRIVE_ROOT/ckpts/ReCogDrive-8B-RL/` | `conda env create -f environment-recogdrive.yml` | `RECOGDRIVE_ROOT`, `RECOGDRIVE_PYTHON` |
| **Alpamayo 1.5** (bf16, front cam) | `github.com/NVlabs/alpamayo1.5` | HF `nvidia/Alpamayo-1.5-10B` | upstream's py3.12 `uv` venv | `ALPAMAYO_ROOT`, `ALPAMAYO_CKPT`, `ALPAMAYO_PYTHON` |
| **a2e** (alpamayo2edge student) | the a2e closed-loop bundle (`code/`, `assets/ckpt`, `deps/`), distributed separately | inside the bundle | py3.13 venv from `$A2E_BUNDLE/requirements-server.txt`, then `bash $A2E_BUNDLE/setup.sh` once | `A2E_BUNDLE`, `A2E_SERVER_PYTHON` |

The model-specific notes are in each `baselines/<model>_agent.py` docstring,
the header of its `baselines/run_<model>.sh`, and `tritrack.env.example`. They
cover the mmcv fork build, ckpt symlinks for MindDrive, and the a2e controller
settings in [`a2e_settings.md`](a2e_settings.md).

### 5a. Single route / small subset

All launchers forward flags to `run_eval.sh`. With no `--routes`, they run the
dev-test route.

```bash
# Autopilot (pipeline check; ~2x realtime)
./run_eval.sh --agent baselines/npc_agent.py --routes routes/cs3_bench100.xml \
              --routes-subset 1 --run-id autopilot_r1 --timeout 180

baselines/run_simlingo.sh   --routes routes/cs3_bench100.xml --routes-subset 1 --run-id simlingo_r1   --timeout 180
baselines/run_orion.sh      --routes routes/cs3_bench100.xml --routes-subset 1 --run-id orion_r1      --timeout 180
baselines/run_minddrive.sh  --routes routes/cs3_bench100.xml --routes-subset 1 --run-id minddrive_r1  --timeout 180
baselines/run_recogdrive.sh --routes routes/cs3_bench100.xml --routes-subset 1 --run-id recogdrive_r1 --timeout 180
baselines/run_alpamayo.sh   --routes routes/cs3_bench100.xml --routes-subset 1 --run-id alpamayo_r1   --timeout 180
baselines/run_a2e.sh        --routes routes/cs3_bench100.xml --routes-subset 1 --run-id a2e_r1        --timeout 180
```

Useful flags: `--routes-subset '0-4,7'`, `--repetitions N`, `--resume`,
`--port P --traffic-manager-port T` (space parallel sessions 10 apart),
`--record FILE`.

### 5b. Full benchmark (`routes/cs3_bench100.xml`, 100 routes)

A full run with a VLA takes days: SimLingo runs at ~0.06x realtime, ~30
min/route. CARLA 0.9.15 also occasionally wedges. The `*_bench100.sh` harnesses
split the routes into chunks, start a fresh CARLA per chunk, kill wedged runs
and resume automatically. Running the same command again is always safe.

```bash
nohup baselines/run_simlingo_bench100.sh   > /dev/null 2>&1 &
nohup baselines/run_orion_bench100.sh      > /dev/null 2>&1 &
nohup baselines/run_recogdrive_bench100.sh > /dev/null 2>&1 &
nohup baselines/run_alpamayo_bench100.sh   > /dev/null 2>&1 &
nohup baselines/run_a2e_bench100.sh        > /dev/null 2>&1 &

# knobs (env vars): RUN_ID, CHUNKS="1-3 5-24", PORT, TM_PORT, TIMEOUT, MAX_ATTEMPTS, STALL_MIN, <MODEL>_MEM_MAX
# progress: results/<RUN_ID>.driver.log
```

MindDrive has no bench100 harness. Run it in chunks with
`baselines/run_minddrive.sh --routes routes/cs3_bench100.xml --routes-subset … --resume`.

## 6. Results

```bash
python -m tritrack.report results/<run-id>*.json --markdown results/<run-id>.md   # also --csv / --json
python tools/rescore.py ...        # re-aggregate / correct records (see its --help)
```

The report gives Driving Score, Route Completion, Infraction Score, Success
Rate, infractions by type, and success per scenario and per ability.

## 7. Things to keep fixed for comparable numbers

* **Do not edit `Bench2Drive/`.** Put any behaviour change in
  `tritrack/patches.py`.
* The world-modifying defaults in `tritrack/patches.py` are on for every run:
  low traffic density, a roundabout occupancy gate, edge barriers, and the
  emergency-vehicle and pedestrian timing fixes. Every reported result uses
  them. The log prints `[tritrack] …` for each one. See `RUNNING_EVALS.md`
  §"World-modifying defaults".
* **Rendering quality:** `-quality-level=Low` changes the camera images the
  model sees. Only compare runs made at the same quality level. Some
  launchers default to Low to fit in VRAM; this is documented in each
  script's header.
* **Known-bad routes:** in `cs3_bench100`, route 0 is an NPC roundabout
  deadlock and route 4 wedges the simulator. Some harnesses skip them; see
  `RUNNING_EVALS.md` §"Known bad routes".
* Never destroy traffic lights or call `get_group_traffic_lights()` from a
  client. Both crash the 0.9.15 server on this map.

## Further docs

| File | Content |
|---|---|
| [`FRAMEWORK.md`](FRAMEWORK.md) | framework design, patches, routes, metrics, agents |
| [`RUNNING_EVALS.md`](RUNNING_EVALS.md) | eval cookbook, env switches, traps, route reviews, known-bad routes |
| [`MOVING.md`](MOVING.md) | moving the setup to a new machine |
| [`MAP_RECONSTRUCTION_WORKFLOW.md`](MAP_RECONSTRUCTION_WORKFLOW.md) | RoadRunner → CARLA map pipeline |
| [`maps/README.md`](maps/README.md) | `.xodr` patch history and checksums |
| [`scenarios/README.md`](scenarios/README.md) | writing custom scenarios |
| [`DATA_COLLECTION.md`](DATA_COLLECTION.md) | collecting training data on the twin |
| [`HANDOVER.md`](HANDOVER.md) | project state and open work |
