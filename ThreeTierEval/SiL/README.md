# ThreeTierEval / SiL — closed-loop VLA evaluation in CARLA

Software-in-the-Loop tier of TriTrack. It evaluates end-to-end driving models
(VLAs) closed-loop in **CARLA 0.9.15** on **`complete_scene_3`**, a digital twin
of a real test site. It runs on the **Bench2Drive** leaderboard, so Driving Score / Route
Completion / Success Rate keep their published definitions.

## How the code is organised

```
SiL/
├── run_eval.sh            entrypoint: sets up env (DISPLAY, LD_LIBRARY_PATH, PYTHONPATH), runs the evaluator
├── tritrack.env.example   the ONLY place for machine-specific paths (copy to tritrack.env)
├── tritrack/              the framework
│   ├── patches.py         runtime patches of the Bench2Drive leaderboard (custom map, traffic, scenarios)
│   ├── run_evaluation.py  wrapper around Bench2Drive's leaderboard_evaluator
│   ├── config.py          paths + map registry
│   ├── routegen.py        route geometry checks used by validate_setup.py
│   └── report.py          results json -> DS / RC / SR / infraction / ability tables
├── baselines/             one agent shim + one launcher per model (see §6)
├── routes/                cs3_bench100.xml (the 100-route benchmark), cs3_devtest.xml (smoke test)
├── maps/                  the patched OpenDRIVE + edge-barrier layout used by every run
├── scenarios/             custom scenario class used by cs3_bench100 (motorcycle hazard)
├── patches/               bench2drive.patch — applied on top of upstream Bench2Drive
├── tools/                 setup_bench2drive.sh, validate_setup.py, probe_sim.py,
│                          record_run.py (per-route video), rescore.py
├── configs/               map registry / optional ability-map override
├── environment*.yml       conda envs (evaluator + per-model)
└── results/               run outputs (gitignored)
```

Every model is run as a leaderboard `AutonomousAgent`. A shim in `baselines/`
adapts the model's own inference code. A launcher `baselines/run_<model>.sh`
switches to that model's Python env and forwards every other flag to
`run_eval.sh`.

---

## 1. Prerequisites

* Linux, an NVIDIA GPU (24 GB was enough for every model except where noted), a
  running X server, or `-RenderOffScreen` (see below).
* conda/miniconda, `git`, `huggingface-cli` (`hf`).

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

## 3. Bench2Drive

Bench2Drive is not part of this repo. The setup script clones it from
upstream at a pinned commit (`8d587ec`) and applies
`patches/bench2drive.patch`, a small 7-file patch. The patch fixes the
route/scenario parsers for Python 3.10 and resolves `weather.xml`
independently of the CWD. It also stops the evaluator from forcing
`-RenderOffScreen`. Every other change is applied at runtime by
`tritrack/patches.py`.

```bash
tools/setup_bench2drive.sh          # -> ./Bench2Drive
```

## 4. Python environments

The evaluator runs in one env. Most models run their own inference in a
separate env (see the table in §6).

```bash
conda env create -f environment.yml           # -> zhiyuan_b2d  (evaluator: carla 0.9.15, py3.10)
python -c "import carla, py_trees, shapely, xmlschema, ephem, tabulate, dictor"
```

If packages in `~/.local` shadow the env, export `PYTHONNOUSERSITE=1`.

## 5. Configure and smoke-test

```bash
cp tritrack.env.example tritrack.env
$EDITOR tritrack.env
#   TRITRACK_CARLA_ROOT=/path/to/carla_0.9.15                         (required)
#   TRITRACK_PYTHON=/path/to/envs/zhiyuan_b2d/bin/python3             (required)
#   TRITRACK_DISPLAY=:0                       a live X server, or
#   TRITRACK_CARLA_ARGS=-RenderOffScreen      for headless machines
#   + the keys of whichever model(s) you run (§6)

python tools/validate_setup.py     # offline preflight: must end with "all checks passed"
python tools/probe_sim.py --routes routes/cs3_devtest.xml --drive   # optional live check
./run_eval.sh --smoke              # CARLA autopilot on routes/cs3_devtest.xml
```

**Do not start CARLA yourself.** The evaluator launches and kills its own
server from `TRITRACK_CARLA_ROOT`. The default ports are RPC `2500` (it also
uses 2501 and 2502) and Traffic Manager `8000`.

---

## 6. Running the models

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
cover the mmcv fork build for ORION/MindDrive, the MindDrive ckpt symlinks, and
the a2e controller knobs.

### 6a. Single route / small subset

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

### 6b. Full benchmark (`routes/cs3_bench100.xml`, 100 routes)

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

# knobs (env vars): RUN_ID, CHUNKS="1-3 5-24", PORT, TM_PORT, TIMEOUT, MAX_ATTEMPTS, STALL_MIN
# progress: results/<RUN_ID>.driver.log
```

To stop a harness, stop the driver first, then send SIGINT to the evaluator
so it flushes its checkpoint. Afterwards, kill the CARLA server on your port:

```bash
pkill -f run_<model>_bench100.sh
pkill -INT -f tritrack.run_evaluation
pkill -f "CarlaUE4-Linux-Shipping.*carla-rpc-port=2500"
```

MindDrive has no bench100 harness. Run it in chunks with
`baselines/run_minddrive.sh --routes routes/cs3_bench100.xml --routes-subset … --resume`.

## 7. Results

```bash
python -m tritrack.report results/<run-id>*.json --markdown results/<run-id>.md   # also --csv / --json
python tools/rescore.py results/<run-id>*.json   # red-light-corrected scores (raw and corrected both printed)
```

`complete_scene_3` has several traffic-light actors at the same position, so
the stock `RunningRedLightTest` counts one red-light crossing many times.
`tools/rescore.py` collapses the events per light position and re-applies only
that penalty term. Report both the raw and the corrected numbers.

The report gives Driving Score, Route Completion, Infraction Score, Success
Rate, infractions by type, and success per scenario and per ability.

## 8. Things to keep fixed for comparable numbers

* **Do not edit `Bench2Drive/`** beyond `patches/bench2drive.patch`. Put any
  behaviour change in `tritrack/patches.py`.
* The world-modifying defaults in `tritrack/patches.py` are on for every run:
  low traffic density, a roundabout occupancy gate, edge barriers, and the
  emergency-vehicle and pedestrian timing fixes. Every reported result uses
  them. The log prints `[tritrack] …` for each one. The docstrings in
  `tritrack/patches.py` describe each default and its `TRITRACK_*` switch.
* **Rendering quality:** `-quality-level=Low` changes the camera images the
  model sees. Only compare runs made at the same quality level. Some
  launchers default to Low to fit in VRAM; this is documented in each
  script's header.
* **Known-bad routes:** in `cs3_bench100`, route 0 is an NPC roundabout
  deadlock and route 4 wedges the simulator. Some harnesses skip them (see
  each harness header).
* Never destroy traffic lights or call `get_group_traffic_lights()` from a
  client. Both crash the 0.9.15 server on this map.
