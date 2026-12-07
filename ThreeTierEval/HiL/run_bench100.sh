#!/bin/bash
# Full HiL benchmark: all 100 routes of routes/cs3_bench100.xml (1 repetition)
# for one model or for all six, with the configuration used for the thesis.
#
#   ./run_bench100.sh simlingo          # one model
#   ./run_bench100.sh all               # simlingo orion minddrive recogdrive alpamayo a2e, one after the other
#   ./run_bench100.sh orion minddrive   # any subset, in the order given
#
# Each model runs under tools/eval_supervisor.sh, which relaunches
# baselines/run_<model>_ros.sh with --resume after a crash until
# results/<run-id>.json holds 100 route records. Re-running the same command is
# safe: a finished model is skipped, an unfinished one resumes.
#
# Run ids (results/<run-id>.json) default to hil_<model>_bench100; set
# RUN_PREFIX to change the prefix. Extra Orin key:=value arguments or
# run_eval.sh flags for every model go in EXTRA_ARGS.
#
# Stop a run with Ctrl-C, then clean up whatever is left with
#   baselines/run_<model>_ros.sh --kill

set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

RUN_PREFIX="${RUN_PREFIX:-hil}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
ALL_MODELS=(simlingo orion minddrive recogdrive alpamayo a2e)

# Orin-side paths for alpamayo2edge (front camera x 4 frames, TensorRT engines).
: "${TRITRACK_ORIN_BENCH:=/home/orin-vlm/vla_benchmarking/benchmarking}"
: "${A2E_TRT_DIR:=$TRITRACK_ORIN_BENCH/a2e_env/trt/run9_L1152}"
: "${A2E_CKPT:=/media/orin-vlm/Intenso/ckpt_run9}"

usage() { sed -n 2,19p "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[[ $# -ge 1 ]] || usage
models=("$@")
[[ "${models[0]}" == "all" ]] && models=("${ALL_MODELS[@]}")

done_runs() {
    python3 - "$1" <<'PY' 2>/dev/null || echo 0
import json, sys
try: print(len(json.load(open(sys.argv[1]))["_checkpoint"]["records"]))
except Exception: print(0)
PY
}

run_model() {
    local m="$1" args="" env=()
    case "$m" in
        simlingo)
            args="control_hz:=20.0 brake_speed_mps:=0.05 control_timeout_sec:=0.5 max_plan_age_sec:=5.0"
            env=(TRITRACK_ORIN_READY_TIMEOUT=900) ;;
        orion)
            args="--pid control_trace:=true replicate_jpeg_quality:=0"
            env=(TRITRACK_ORION_READY_TIMEOUT=1200) ;;
        minddrive)
            args="--3b --fast control_trace:=true replicate_jpeg_quality:=0 speed_cap_mps:=3.0 speed_cap_mode:=brake command_lookahead_m:=12 curve_command_deg:=30 curve_command_hold_s:=2.0 pid_aim_dist:=7.0"
            env=(TRITRACK_MINDDRIVE_READY_TIMEOUT=1800) ;;
        recogdrive)
            args="--2b --pursuit steer_tau_s:=0.2 steer_rate_max:=2.0 forward_plan:=true accel_source:=odom accel_span_s:=0.5 accel_clip_mps2:=5.0"
            env=(TRITRACK_RECOGDRIVE_READY_TIMEOUT=1200 TRITRACK_CAMERA_HZ=8) ;;
        alpamayo)
            args="--fast"
            env=(TRITRACK_ALPAMAYO_READY_TIMEOUT=1200) ;;
        a2e)
            args="--fast --frames=4 --trt=$A2E_TRT_DIR A2E_CKPT=$A2E_CKPT"
            env=(TRITRACK_A2E_READY_TIMEOUT=1200 TRITRACK_A2E_CAMERAS=CAM_FRONT) ;;
        *)
            echo "error: unknown model '$m' (expected: ${ALL_MODELS[*]} or all)" >&2
            return 2 ;;
    esac

    local run_id="${RUN_PREFIX}_${m}_bench100"
    local n; n=$(done_runs "results/${run_id}.json")
    if (( n >= 100 )); then
        echo "[bench100] $m: $run_id already complete ($n/100), skipping"
        return 0
    fi
    echo "[bench100] $m: $run_id from $n/100  (progress: results/${run_id}_supervisor.log)"
    env "${env[@]}" \
        EVAL_SCRIPT="baselines/run_${m}_ros.sh" \
        EVAL_EXTRA_ARGS="--repetitions 1 $args $EXTRA_ARGS" \
        tools/eval_supervisor.sh "$run_id" 100
    local rc=$?
    echo "[bench100] $m: supervisor exited rc=$rc at $(done_runs "results/${run_id}.json")/100"
    # Make sure nothing of this model is left on the Orin or here before the next one.
    "baselines/run_${m}_ros.sh" --kill > /dev/null 2>&1 || true
    return $rc
}

trap 'echo; echo "[bench100] interrupted"; exit 130' INT TERM
rc_all=0
for m in "${models[@]}"; do
    run_model "$m" || rc_all=1
done
exit $rc_all
