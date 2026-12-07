# HiL — Jetson Orin side (TO BE COMPLETED)

The model-side code (ROS 2 nodes, containers/venvs, start scripts, weights)
lives on the Jetson AGX Orin and is **not yet in this repo**. This page
records what the evaluation-PC launchers expect from it, so the Orin side can
be added against a fixed contract.

## Contract with the evaluation PC

| | |
|---|---|
| Location | `$TRITRACK_ORIN_BENCH` (default `/home/orin-vlm/vla_benchmarking/benchmarking`) |
| Started by | `ssh $TRITRACK_ORIN_HOST "cd <dir> && DOMAIN=$ROS_DOMAIN_ID bash <script> <flags> <key:=value ...>"` |
| Transport | ROS 2 Humble, `rmw_cyclonedds_cpp`, CycloneDDS pinned to the ZeroTier interface with the evaluation PC as peer; same `ROS_DOMAIN_ID` on both sides |
| Inputs | `/carla/hero/<camera>/compressed` (JPEG), `/carla/hero/odometry`, `/carla/hero/speedometer`, `/carla/hero/global_plan` (TRANSIENT_LOCAL), `/carla/hero/episode_id` (new id per route → reset model memory) |
| Output | `carla_msgs/CarlaEgoVehicleControl` on `/carla/hero/vehicle_control_cmd` (ORION `--stanley`: `AckermannDrive` on `/carla/hero/ackermann_cmd`) |
| Ready | the node prints the ready string below; the launcher waits for it in `log/orin/orin.log` before starting CARLA |

| Model | Script | Runs in | Ready string | Stop command used by the launcher |
|---|---|---|---|---|
| SimLingo | `simlingo/start_orin.sh` | docker container `sim_ros` | `SimLingo model ready` | `docker exec sim_ros pkill -f simlingo_ros` |
| ORION | `start_orion.sh --pid\|--stanley\|--lite` | docker container `orion_ros` | `ORION model loaded and ready` | `docker exec orion_ros pkill -f orion_ros` |
| MindDrive | `start_minddrive.sh --3b\|--05b [--fast]` | docker container `minddrive_ros` (image layered on ORION's) | `MindDrive model loaded and ready` | `docker exec minddrive_ros pkill -f minddrive_ros` |
| ReCogDrive | `start_recogdrive.sh --2b\|--8b [--int8\|--reference] [--pid\|--pursuit]` | venv, systemd user scope `recogdrive_ros` | `ReCogDrive model loaded and ready` | `systemctl --user stop recogdrive_ros.scope` |
| Alpamayo 1.5 | `start_alpamayo.sh --fast\|--trt\|--reference [--no-nav]` | venv, systemd user scope `alpamayo_ros` | `Alpamayo model loaded and ready` | `systemctl --user stop alpamayo_ros.scope` |
| alpamayo2edge | `start_a2e.sh --fast\|--reference --frames N --steps N --trt DIR [A2E_*=v]` | venv, systemd user scope `a2e_ros` | `alpamayo2edge model loaded and ready` | `systemctl --user stop a2e_ros.scope` |

## Configuration used for the thesis runs

These are the Orin arguments `run_bench100.sh` passes (key:=value are ROS
launch/node parameters):

| Model | Orin arguments |
|---|---|
| SimLingo | `control_hz:=20.0 brake_speed_mps:=0.05 control_timeout_sec:=0.5 max_plan_age_sec:=5.0` |
| ORION | `--pid control_trace:=true replicate_jpeg_quality:=0` |
| MindDrive | `--3b --fast control_trace:=true replicate_jpeg_quality:=0 speed_cap_mps:=3.0 speed_cap_mode:=brake command_lookahead_m:=12 curve_command_deg:=30 curve_command_hold_s:=2.0 pid_aim_dist:=7.0` |
| ReCogDrive | `--2b --pursuit steer_tau_s:=0.2 steer_rate_max:=2.0 forward_plan:=true accel_source:=odom accel_span_s:=0.5 accel_clip_mps2:=5.0` |
| Alpamayo 1.5 | `--fast` |
| alpamayo2edge | `--fast --frames 4 --trt <a2e_env/trt/run9_L1152> A2E_CKPT=<ckpt_run9>` (front camera only) |

Non-accelerated ("stock") baselines used `--reference` (ReCogDrive, Alpamayo,
a2e), `fast_inference:=false` (SimLingo), or the ORION/MindDrive nodes with
their optimisations switched off.

## Known Orin notes

* Set the power mode to MAXN and pin the clocks before a run
  (`sudo nvpmodel -m 0 && sudo jetson_clocks`); after a reboot the board comes
  up in 50 W mode and inference is ~2x slower.
* Never `pip install` into the Jetson torch images without `--no-deps`: RL
  packages pull a CPU-only torch over NVIDIA's build.
* Only one model's container/weights fit on the Orin disk at a time; swap
  images between models when running `./run_bench100.sh all`.
* SimLingo needs `HF_HUB_OFFLINE=1` and the InternVL2-1B cache present, or a
  fresh container downloads it again.

## TODO

- [ ] Add the ROS 2 packages (`simlingo_ros`, `orion_ros`, `minddrive_ros`,
      `recogdrive_ros`, `alpamayo_ros`, `a2e_ros`) and the start scripts.
- [ ] Dockerfiles / venv requirements and weight download instructions per model.
- [ ] Orin-side CycloneDDS config and ZeroTier setup.
