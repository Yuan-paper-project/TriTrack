# ThreeTierEval / HiL — VLAs on a Jetson Orin, closed-loop in CARLA

Hardware-in-the-Loop tier of TriTrack. It uses the same digital twin, routes
(`cs3_bench100`, 100 routes) and Bench2Drive leaderboard as [SiL](../SiL).
The difference is where the model runs: **inference runs on a Jetson AGX
Orin**. The Orin talks to the simulator over ROS 2.

```
 Evaluation PC (x86 + GPU)                              Jetson AGX Orin
 ┌──────────────────────────────────────────┐  ZeroTier  ┌─────────────────────────┐
 │ CARLA 0.9.15 (asynchronous, sim = wall)  │  ROS 2 DDS │ model node (container / │
 │ Bench2Drive leaderboard + tritrack       │◄──────────►│ venv), PID controller   │
 │ carla_ros_bridge, JPEG republisher(s)    │ CycloneDDS │ publishes               │
 │ baselines/<model>_ros_agent.py           │            │ /carla/hero/            │
 └──────────────────────────────────────────┘            │   vehicle_control_cmd   │
                                                          └─────────────────────────┘
```

CARLA runs **asynchronously** with a variable time step, so simulated time
equals wall-clock time. The world does not wait for the model: a slow model
reacts late, as it would on a real car. The scores are therefore **not
comparable with synchronous SiL / Bench2Drive numbers**. Compare HiL with HiL.

> This folder covers the **evaluation-PC side**. The Orin side (ROS nodes,
> containers, start scripts) is still to be added. See [orin/README.md](orin/README.md)
> for the interface the launchers expect and the settings used for the thesis.

## How the code is organised

```
HiL/
├── run_bench100.sh        entrypoint: all 100 routes for one model, a subset, or all six
├── run_eval.sh            sets up env (DISPLAY, LD_LIBRARY_PATH, ROS, PYTHONPATH), runs the evaluator
├── tritrack.env.example   the ONLY place for machine-specific paths (copy to tritrack.env)
├── tritrack/              framework (as in SiL), plus the HiL runtime patches in patches.py:
│                          remote ROS agent stack, asynchronous CARLA, sensor_tick, dense
│                          global plan, destroyed-actor guard, tick limit
├── baselines/
│   ├── run_<model>_ros.sh     one launcher per model: CARLA + bridge + republishers here,
│   │                          the model on the Orin over ssh; Ctrl-C / --kill tear both down
│   └── <model>_ros_agent.py   leaderboard ROS2Agent: the model's camera rig + global plan
├── tools/
│   ├── eval_supervisor.sh     relaunches a launcher with --resume after a crash
│   ├── setup_bench2drive.sh   Bench2Drive @ pinned commit + patches/bench2drive.patch
│   ├── setup_ros_bridge.sh    carla_ros_bridge workspace + patches/ros-*.patch
│   ├── validate_setup.py      offline preflight
│   ├── dedup_red_lights.py    red-light miscount correction (see §7)
│   ├── ftheta_republish.py    Alpamayo: pinhole -> f-theta remap + JPEG before the link
│   └── a2e_frame_republish.py alpamayo2edge: training resize 640x360 + JPEG before the link
├── routes/  maps/  scenarios/  configs/   identical to SiL
├── patches/               bench2drive.patch, ros-bridge.patch, ros-carla-msgs.patch
├── orin/                  Jetson side: contract + thesis settings (code to be added)
├── environment.yml        evaluator conda env
└── results/               run outputs (gitignored)
```

## 1. Prerequisites (evaluation PC)

* Ubuntu 22.04, an NVIDIA GPU, and a running X server. On a headless machine,
  use `-RenderOffScreen` instead (§5).
* **ROS 2 Humble** (`/opt/ros/humble`) with these packages:
  ```bash
  sudo apt install ros-humble-desktop ros-humble-rmw-cyclonedds-cpp \
       ros-humble-image-transport-plugins ros-humble-compressed-image-transport \
       ros-humble-cv-bridge ros-humble-derived-object-msgs ros-humble-ackermann-msgs \
       python3-colcon-common-extensions python3-opencv python3-numpy python3-transforms3d
  ```
  The JPEG republishers run under the system `/usr/bin/python3`. That
  interpreter needs `rclpy`, `cv2` and `numpy`.
* **ZeroTier** (or any network both machines share), with the PC and the Orin
  in the same network. You also need passwordless ssh to the Orin:
  `ssh-copy-id user@<orin-ip>`. Run it once, from a real terminal.
* conda/miniconda and `git`.

## 2. CARLA + map package

Use the same package as SiL: `carla_0.9.15.tar.zst`, which bundles CARLA and
the cooked digital twin. For extracting it and the OpenDRIVE md5 check, see
[SiL §2](../SiL/README.md#2-the-carla--map-package-shared-separately).

## 3. Bench2Drive and carla_ros_bridge

```bash
tools/setup_bench2drive.sh          # -> ./Bench2Drive   (upstream 8d587ec + patches/bench2drive.patch)
tools/setup_ros_bridge.sh           # -> ./carla_ros_ws  (ros-bridge e9063d9 + patches/ros-*.patch, colcon build)
```

`ros-bridge.patch` stops the bridge from applying `vehicle_control_cmd`
itself. The leaderboard's ROS2Agent applies that topic on every tick, and
two writers would race. `ros-carla-msgs.patch` adds the `CarlaRoute` message
that the agent uses to publish the global plan.

## 4. Python environment

```bash
conda env create -f environment.yml          # -> zhiyuan_b2d (carla 0.9.15, py3.10, pexpect, transforms3d)
```

No model weights are needed on this machine. The agents in `baselines/` only
forward sensors and controls, so they all run in this one env.

## 5. Configure

```bash
cp tritrack.env.example tritrack.env
$EDITOR tritrack.env
#   TRITRACK_CARLA_ROOT     CARLA package
#   TRITRACK_PYTHON         .../envs/zhiyuan_b2d/bin/python3
#   TRITRACK_ROS_WS_SETUP   .../carla_ros_ws/install/setup.bash
#   TRITRACK_ORIN_HOST      user@<orin-zerotier-ip>
#   ROS_DOMAIN_ID           same value as on the Orin (thesis runs: 7)
#   TRITRACK_DISPLAY=:1     or TRITRACK_CARLA_ARGS=-RenderOffScreen

cp configs/cyclonedds.xml.example configs/cyclonedds.xml
$EDITOR configs/cyclonedds.xml      # this PC's ZeroTier interface + the Orin's IP as peer

python tools/validate_setup.py --routes routes/cs3_bench100.xml \
       --agent baselines/simlingo_ros_agent.py      # must end with "all checks passed"
```

**Do not start CARLA yourself.** The evaluator launches and kills its own
server. It uses ports RPC 2500 (also 2501 and 2502) and Traffic Manager 8000.

## 6. Run the evaluation

The Orin must have the model installed (see [orin/README.md](orin/README.md)).
The launchers start and stop the model on the Orin over ssh. You do not
need a second terminal.

### Full benchmark: all 100 routes, every model

```bash
./run_bench100.sh all                     # simlingo, orion, minddrive, recogdrive, alpamayo, a2e in turn
./run_bench100.sh minddrive               # one model
./run_bench100.sh orion recogdrive        # a subset
```

For each model, `run_bench100.sh` starts `tools/eval_supervisor.sh` around
`baselines/run_<model>_ros.sh`. It uses `routes/cs3_bench100.xml`,
1 repetition, and the Orin settings used for the thesis (listed in
[orin/README.md](orin/README.md)). After a crash, the supervisor relaunches
with `--resume`. It keeps going until `results/hil_<model>_bench100.json`
holds 100 routes. Running the same command again is safe: it skips finished
models and resumes unfinished ones.

| knob (env var) | meaning |
|---|---|
| `RUN_PREFIX` | run id prefix (default `hil` → `results/hil_<model>_bench100.json`) |
| `EXTRA_ARGS` | added to every launch: Orin `key:=value` parameters or `run_eval.sh` flags |
| `MAX_RESTARTS`, `MAX_STUCK` | supervisor limits (default 40 launches; stop after 4 launches in a row with no progress) |
| `TRITRACK_TICK_LIMIT` | route limit in evaluator ticks (default 8000) |

A full model takes from several hours to a day. Run it under a memory guard,
because the evaluator's memory grows over a long run:

```bash
systemd-run --user --scope -p MemoryMax=48G ./run_bench100.sh all
```

Progress is written to `results/hil_<model>_bench100_supervisor.log`, with one
`_attemptN.log` per launch. The model's output goes to `log/orin/orin.log`.

### Single launches (debugging)

```bash
baselines/run_simlingo_ros.sh --routes-subset 0-4 --run-id simlingo_smoke
baselines/run_orion_ros.sh --routes routes/cs3_devtest.xml --pid
baselines/run_minddrive_ros.sh --no-orin          # model already running on the Orin
baselines/run_<model>_ros.sh --kill               # tear down a run that was left behind
```

Without `--routes`, every launcher runs all 100 routes with 1 repetition.
Model flags (`--fast`, `--pid`, ...) and `key:=value` arguments are passed
to the Orin. Every other flag goes to `run_eval.sh`.

## 7. Results

```bash
python tools/dedup_red_lights.py results/hil_<model>_bench100.json     # -> .redlight_dedup.json
python -m tritrack.report results/hil_<model>_bench100.redlight_dedup.json --markdown results/<model>.md
```

On the digital twin, some poles carry 2–3 traffic-light actors. The stock
`RunningRedLightTest` therefore charges one red-light crossing on every tick
the ego stands on the line. `dedup_red_lights.py` collapses consecutive events
at the same light into one and rebuilds only that penalty. It also checks
every other score against the official value. The HiL thesis numbers are the
deduplicated ones. Report both.

Five routes (0, 13, 24, 45, 77) never spawn their scenario, for every model.
They are scored as plain driving.
