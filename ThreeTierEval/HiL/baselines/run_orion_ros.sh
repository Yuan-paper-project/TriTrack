#!/bin/bash
# HiL launcher: ORION. Orin script: start_orion.sh (container orion_ros).
#   --pid      (default) Bench2Drive PID in the Orin node, 6 cameras as JPEG
#   --stanley  Autoware trajectory + Stanley on the Orin, carla_ackermann_control here
#   --lite     the distilled Orion-Lite student, one camera
#   Anything of the form key:=value is passed to the Orin launch file.
#
# Starts both halves of the rig: CARLA + carla_ros_bridge + the JPEG
# republisher(s) on this machine, and -- over ssh -- the model on the Jetson
# Orin. The model joins this machine's ROS 2 DDS graph directly (CycloneDDS over
# ZeroTier). CARLA runs asynchronously (sim time = wall time), so a slow model
# is penalised the way it would be on a real car.
#
#   baselines/run_orion_ros.sh                         # all 100 routes of cs3_bench100, 1 repetition
#   baselines/run_orion_ros.sh --routes-subset 0-4 --run-id orion_smoke
#   baselines/run_orion_ros.sh --no-orin               # model already started on the Orin by hand
#   baselines/run_orion_ros.sh --kill                  # clean up a run that was left behind
#
# Every other flag goes to run_eval.sh (--routes-subset, --repetitions, --resume,
# --run-id, --timeout, ...). Ctrl-C stops the Orin model, the evaluator and CARLA.
# For unattended full runs use baselines/run_orion_bench100.sh, which wraps this
# script in tools/eval_supervisor.sh (restart + --resume after a crash).
set -euo pipefail

trap "" PIPE

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRITRACK_ROOT="$(dirname "$HERE")"

source "$TRITRACK_ROOT/tools/load_env.sh"
_tritrack_load_env "${TRITRACK_ENV_FILE:-$TRITRACK_ROOT/tritrack.env}"

: "${TRITRACK_ORION_VARIANT:=pid}"
ROUTES_ARG=(--routes "${TRITRACK_ROOT}/routes/cs3_bench100.xml")
MAP_ARG=(--map complete_scene_3)
REPS_ARG=(--repetitions 1)
EVAL_ARGS=()
ORIN_EXTRA_ARGS=()
for arg in "$@"; do
    case "$arg" in
        --pid)               TRITRACK_ORION_VARIANT=pid;     continue ;;
        --stanley)           TRITRACK_ORION_VARIANT=stanley; continue ;;
        --lite)              TRITRACK_ORION_VARIANT=lite;    continue ;;
        --no-orin)           TRITRACK_ORIN=0; continue ;;
        --kill|--cleanup)    TRITRACK_KILL=1; continue ;;
        *:=*)                ORIN_EXTRA_ARGS+=("$arg"); continue ;;
        --routes|--routes=*) ROUTES_ARG=(); MAP_ARG=() ;;
        --map|--map=*)       MAP_ARG=() ;;
        --repetitions|--repetitions=*) REPS_ARG=() ;;
    esac
    EVAL_ARGS+=("$arg")
done

case "$TRITRACK_ORION_VARIANT" in
    pid|stanley|lite) ;;
    *) echo "error: unknown ORION variant '$TRITRACK_ORION_VARIANT'" >&2
       echo "  Expected one of: pid (default), stanley, lite." >&2
       exit 1 ;;
esac

ORION_CAMERAS=(CAM_FRONT CAM_FRONT_LEFT CAM_FRONT_RIGHT
               CAM_BACK CAM_BACK_LEFT CAM_BACK_RIGHT)

_env_control_mode="${CONTROL_MODE:-}"
_env_ackermann="${TRITRACK_ACKERMANN_PID:-}"

case "$TRITRACK_ORION_VARIANT" in
    pid)
        CAMERAS=("${ORION_CAMERAS[@]}")
        TRITRACK_ORION_RIG=surround
        CONTROL_MODE=vehicle
        TRITRACK_ACKERMANN_PID=0
        : "${TRITRACK_IMAGE_COMPRESS:=1}"
        : "${TRITRACK_ORION_READY_PATTERN:=ORION model loaded and ready}"
        ORIN_VARIANT_FLAG=--pid
        ;;
    stanley)
        CAMERAS=("${ORION_CAMERAS[@]}")
        TRITRACK_ORION_RIG=surround
        CONTROL_MODE=ackermann
        TRITRACK_ACKERMANN_PID=1
        : "${TRITRACK_IMAGE_COMPRESS:=0}"
        : "${TRITRACK_ORION_READY_PATTERN:=ORION model loaded and ready}"
        ORIN_VARIANT_FLAG=--stanley
        ;;
    lite)
        CAMERAS=(rgb_0)
        TRITRACK_ORION_RIG=front
        CONTROL_MODE=vehicle
        TRITRACK_ACKERMANN_PID=0
        : "${TRITRACK_IMAGE_COMPRESS:=1}"
        : "${TRITRACK_ORION_READY_PATTERN:=OrionLiteRosNode ready}"
        ORIN_VARIANT_FLAG=--lite
        ;;
esac
export TRITRACK_ORION_RIG CONTROL_MODE

if [[ -n "$_env_control_mode" && "$_env_control_mode" != "$CONTROL_MODE" ]]; then
    echo "[tritrack] note: CONTROL_MODE=$_env_control_mode was set in the" \
         "environment; --${TRITRACK_ORION_VARIANT} needs $CONTROL_MODE, and that is what is used."
fi
if [[ -n "$_env_ackermann" && "$_env_ackermann" != "$TRITRACK_ACKERMANN_PID" ]]; then
    echo "[tritrack] note: TRITRACK_ACKERMANN_PID=$_env_ackermann was set in the" \
         "environment; --${TRITRACK_ORION_VARIANT} needs $TRITRACK_ACKERMANN_PID, and that is what is used."
fi

export TRITRACK_ROS=1
: "${TRITRACK_ROS_SETUP:=/opt/ros/humble/setup.bash}"
export TRITRACK_ROS_SETUP

if [[ ! -f "$TRITRACK_ROS_SETUP" ]]; then
    echo "error: no ROS 2 setup at $TRITRACK_ROS_SETUP" >&2
    echo "  Set TRITRACK_ROS_SETUP in ${TRITRACK_ENV_FILE:-$TRITRACK_ROOT/tritrack.env}." >&2
    exit 1
fi

if [[ -z "${TRITRACK_ROS_WS_SETUP:-}" || ! -f "${TRITRACK_ROS_WS_SETUP}" ]]; then
    echo "error: TRITRACK_ROS_WS_SETUP is not set to a readable setup.bash" >&2
    echo "  (currently: ${TRITRACK_ROS_WS_SETUP:-<unset>})" >&2
    echo "  It must point at the carla_ros_bridge workspace overlay, e.g." >&2
    echo "    TRITRACK_ROS_WS_SETUP=/path/to/carla_ros_ws/install/setup.bash" >&2
    echo "  Set it in ${TRITRACK_ENV_FILE:-$TRITRACK_ROOT/tritrack.env}." >&2
    exit 1
fi
export TRITRACK_ROS_WS_SETUP

export TRITRACK_ROS_NATIVE=1

: "${TRITRACK_ASYNC:=1}"
export TRITRACK_ASYNC

: "${TRITRACK_RMW:=rmw_cyclonedds_cpp}"
: "${TRITRACK_DDS_CONFIG:=$TRITRACK_ROOT/configs/cyclonedds.xml}"
export RMW_IMPLEMENTATION="$TRITRACK_RMW"
export ROS_LOCALHOST_ONLY=0

if [[ ! -f "$TRITRACK_DDS_CONFIG" ]]; then
    echo "error: no DDS config at $TRITRACK_DDS_CONFIG" >&2
    echo "  It pins the ZeroTier interface and the remote peer; without it DDS" >&2
    echo "  falls back to multicast on every interface (docker, VPN, 4x zt) and" >&2
    echo "  the Orin is not discovered." >&2
    echo "  Set TRITRACK_DDS_CONFIG in ${TRITRACK_ENV_FILE:-$TRITRACK_ROOT/tritrack.env}." >&2
    exit 1
fi
case "$TRITRACK_RMW" in
    *cyclonedds*) export CYCLONEDDS_URI="file://$TRITRACK_DDS_CONFIG" ;;
    *fastrtps*)   export FASTRTPS_DEFAULT_PROFILES_FILE="$TRITRACK_DDS_CONFIG" ;;
esac

_dds_iface=$(grep -oP '<NetworkInterface\s+name="\K[^"]+' "$TRITRACK_DDS_CONFIG" 2>/dev/null | head -1)
_dds_peer=$(grep -oP '<Peer\s+Address="\K[^"]+' "$TRITRACK_DDS_CONFIG" 2>/dev/null | head -1)
_dds_ip=""
[[ -n "$_dds_iface" ]] && _dds_ip=$(ip -4 -o addr show "$_dds_iface" 2>/dev/null | awk '{split($4,a,"/"); print a[1]}' || true)

: "${TRITRACK_ORIN:=1}"
: "${TRITRACK_ORIN_HOST:=}"
: "${TRITRACK_ORION_DIR:=${TRITRACK_ORIN_BENCH:-/home/orin-vlm/vla_benchmarking/benchmarking}}"
: "${TRITRACK_ORION_SCRIPT:=start_orion.sh}"
: "${TRITRACK_ORION_ARGS:=}"
: "${TRITRACK_ORION_SETTLE:=20}"

: "${TRITRACK_ORION_READY_TIMEOUT:=600}"

: "${TRITRACK_IMAGE_COMPRESS:=1}"
: "${TRITRACK_JPEG_QUALITY:=20}"

_replicate_pinned=0
for _a in "${ORIN_EXTRA_ARGS[@]:-}"; do
    [[ "$_a" == replicate_jpeg_quality:=* ]] && _replicate_pinned=1
done
if (( ! _replicate_pinned )); then
    if [[ "$TRITRACK_IMAGE_COMPRESS" == "1" && "$TRITRACK_JPEG_QUALITY" == "20" ]]; then
        ORIN_EXTRA_ARGS+=("replicate_jpeg_quality:=0")
    else
        ORIN_EXTRA_ARGS+=("replicate_jpeg_quality:=20")
    fi
fi
: "${TRITRACK_CAMERA_HZ:=1.5}"
export TRITRACK_CAMERA_HZ
: "${TRITRACK_LINK_MBIT:=15}"

if [[ "$TRITRACK_IMAGE_COMPRESS" != "1" && ${#CAMERAS[@]} -gt 1
      && "${TRITRACK_ALLOW_RAW_SURROUND:-0}" != "1" ]]; then
    echo "error: ${#CAMERAS[@]} raw camera streams would cross the ZeroTier link." >&2
    echo "  That is $(awk -v n=${#CAMERAS[@]} -v hz="$TRITRACK_CAMERA_HZ" \
                        'BEGIN{printf "%.0f", n*5.76*hz}') MB/s against a link that delivers ~1.9 MB/s," >&2
    echo "  so the model would never receive a complete frame and every route" >&2
    echo "  would score zero with the ego never moving." >&2
    echo "  The Orin's --stanley launch file (orion.launch.py) subscribes to the" >&2
    echo "  raw topics and starts no image_decompress_node, so compressing here" >&2
    echo "  would only produce a topic nothing reads." >&2
    echo "  Use --pid (orion_withpid.launch.py), which decompresses on the Orin," >&2
    echo "  or set TRITRACK_ALLOW_RAW_SURROUND=1 if you know the link can take it." >&2
    exit 1
fi

: "${TRITRACK_ORION_CONTAINER:=orion_ros}"
: "${TRITRACK_ORION_STOP:=docker exec ${TRITRACK_ORION_CONTAINER} pkill -f '[o]rion_ros' 2>/dev/null; true}"

_ORIN_SSH=(ssh -o BatchMode=yes -o ConnectTimeout=10
           -o ServerAliveInterval=15 -o ServerAliveCountMax=4
           -o StrictHostKeyChecking=accept-new)

_state_file="${TRITRACK_ROOT}/log/last_run.pids"
_save_state() {
    mkdir -p "$(dirname "$_state_file")" 2>/dev/null || return 0
    {
        echo "_run_start=${_run_start:-0}"
        echo "_orin_pid=${_orin_pid:-}"
        echo "_ackermann_pid=${_ackermann_pid:-}"
        echo "_republish_pids=${_republish_pids[*]:-}"
        echo "_eval_pid=${_eval_pid:-}"
        echo "TRITRACK_ORIN_HOST=${TRITRACK_ORIN_HOST:-}"
        echo "TRITRACK_CARLA_ROOT=${TRITRACK_CARLA_ROOT:-}"
    } > "$_state_file" 2>/dev/null || true
    return 0
}

: "${ACKERMANN_ROLE_NAME:=hero}"
: "${ACKERMANN_LOOP_RATE:=0.05}"

_assert_no_stale_ackermann() {
    local p exe owner pg mypg mine="" theirs=""
    mypg=$(ps -o pgid= -p $$ 2>/dev/null | tr -d " ")
    for p in $(pgrep -f "[c]arla_ackermann_control" 2>/dev/null || true); do
        exe=$(readlink -f "/proc/$p/exe" 2>/dev/null) || continue
        [[ "$exe" == *python* ]] || continue
        owner=$(ps -o user= -p "$p" 2>/dev/null | tr -d " ")
        pg=$(ps -o pgid= -p "$p" 2>/dev/null | tr -d " ")
        [[ -n "$pg" && "$pg" != "$mypg" ]] || continue
        if [[ "$owner" == "$(id -un)" ]]; then
            [[ " $mine " == *" $pg "* ]] || mine="$mine $pg"
        else
            theirs="$theirs $p($owner)"
        fi
    done

    if [[ -n "$theirs" ]]; then
        echo "error: another user is running carla_ackermann_control:$theirs" >&2
        echo "  It would publish /carla/hero/vehicle_control_cmd alongside the Orin." >&2
        echo "  Ask them to stop it, or run with --no-orin and coordinate." >&2
        exit 1
    fi

    if [[ -n "$mine" ]]; then
        echo "[tritrack] stopping a leftover carla_ackermann_control (group(s):$mine )"
        echo "[tritrack]   it would contend with the Orin on /carla/hero/vehicle_control_cmd"
        for pg in $mine; do kill -INT -- "-$pg" 2>/dev/null || true; done
        sleep 2
        for pg in $mine; do kill -KILL -- "-$pg" 2>/dev/null || true; done
    fi
    return 0
}

_want_converter=no
_have_converter=no
if [[ "$CONTROL_MODE" == "ackermann" ]];       then _want_converter=yes; fi
if [[ "$TRITRACK_ACKERMANN_PID" == "1" ]];     then _have_converter=yes; fi
if [[ "$_want_converter" != "$_have_converter" ]]; then
    echo "error: internal: CONTROL_MODE=$CONTROL_MODE with" \
         "TRITRACK_ACKERMANN_PID=$TRITRACK_ACKERMANN_PID for --$TRITRACK_ORION_VARIANT." >&2
    echo "  ackermann needs the converter; vehicle must not have one." >&2
    exit 1
fi

[[ "$TRITRACK_ACKERMANN_PID" == "1" ]] || _assert_no_stale_ackermann

cd "$TRITRACK_ROOT"

_jpeg_kb() {
    local q=$1
    if   (( q >= 90 )); then echo 232
    elif (( q >= 75 )); then echo 138
    elif (( q >= 50 )); then echo  96
    else                     echo  60
    fi
}
if [[ "$TRITRACK_IMAGE_COMPRESS" == "1" ]]; then
    _kb_per_cam=$(_jpeg_kb "$TRITRACK_JPEG_QUALITY")
    _wire_desc="JPEG q${TRITRACK_JPEG_QUALITY}"
else
    _kb_per_cam=5625          # 1600*900*4 bytes
    _wire_desc="RAW"
fi
_wire_mbit=$(awk -v n=${#CAMERAS[@]} -v kb="$_kb_per_cam" -v hz="$TRITRACK_CAMERA_HZ" \
                 'BEGIN{printf "%.0f", n*kb*hz*8/1000}')

cat <<EOF

[tritrack] ROS 2 pipeline -- ORION runs on the Orin, not here.
[tritrack]   variant       ${TRITRACK_ORION_VARIANT} (${ORIN_VARIANT_FLAG})
[tritrack]   transport     native DDS (${RMW_IMPLEMENTATION}), no rosbridge
[tritrack]   dds config    ${TRITRACK_DDS_CONFIG}
[tritrack]   interface     ${_dds_iface:-<none pinned>}  ->  this box ${_dds_ip:-<no address>}
[tritrack]   remote peer   ${_dds_peer:-<none configured>}   (the Orin)
[tritrack]   ROS_DOMAIN_ID ${ROS_DOMAIN_ID:-<unset = 0>}   -- must match on the Orin
[tritrack]   sim mode      $([[ "${TRITRACK_ASYNC}" == "0" ]] && echo "synchronous" || echo "ASYNCHRONOUS, variable time step (sim time = wall time)")
[tritrack]   cameras       ${#CAMERAS[@]} x 1600x900 @ ${TRITRACK_CAMERA_HZ} Hz  (${CAMERAS[*]})
[tritrack]   on the wire   ${_wire_desc}, ~${_wire_mbit} Mbit/s of ~${TRITRACK_LINK_MBIT} measured
[tritrack]   control mode  ${CONTROL_MODE}
[tritrack]   ros logs      ${TRITRACK_ROOT}/log/ros/bridge.log
EOF

if awk -v w="$_wire_mbit" -v l="$TRITRACK_LINK_MBIT" 'BEGIN{exit !(w > 0.7*l)}'; then
    echo "[tritrack]   WARNING: that is over 70% of the usable link budget." >&2
    echo "[tritrack]            Lower TRITRACK_CAMERA_HZ or TRITRACK_JPEG_QUALITY if the" >&2
    echo "[tritrack]            Orin reports missing or skewed camera frames." >&2
fi

if [[ "$TRITRACK_ORIN" == "1" ]]; then
    cat <<EOF
[tritrack]   orin          ${TRITRACK_ORIN_HOST}
[tritrack]                 ${TRITRACK_ORION_DIR}/${TRITRACK_ORION_SCRIPT} ${ORIN_VARIANT_FLAG} ${TRITRACK_ORION_ARGS} ${ORIN_EXTRA_ARGS[*]:-}
[tritrack]   orin log      ${TRITRACK_ROOT}/log/orin/orin.log   (tail -f it in another shell)
EOF
else
    echo "[tritrack]   orin          not started (--no-orin) -- start the model yourself:"
    echo "[tritrack]                 ${TRITRACK_ORION_DIR}/${TRITRACK_ORION_SCRIPT} ${ORIN_VARIANT_FLAG}"
fi

if [[ -n "$_dds_peer" ]]; then
    if ping -c 1 -W 2 "$_dds_peer" >/dev/null 2>&1; then
        echo "[tritrack]   peer $_dds_peer is reachable"
    else
        echo "[tritrack]   WARNING: peer $_dds_peer did not answer a ping --" >&2
        echo "[tritrack]            check ZeroTier is up on the Orin." >&2
    fi
fi

if [[ "$CONTROL_MODE" == "ackermann" ]]; then
    echo "[tritrack]   the Orin publishes /carla/${ACKERMANN_ROLE_NAME}/ackermann_cmd"
    echo "[tritrack]     (ackermann_msgs/AckermannDrive -- NOT .../ackermann_control)"
fi
echo

_ackermann_pid=""
_republish_pids=()
if [[ "$TRITRACK_ACKERMANN_PID" == "1" || "$TRITRACK_IMAGE_COMPRESS" == "1" ]]; then
    set +u
    source "$TRITRACK_ROS_SETUP"
    source "$TRITRACK_ROS_WS_SETUP" || true
    set -u
    export PATH=/usr/bin:$PATH        # system python3 for ros2 launch
    mkdir -p "${TRITRACK_ROOT}/log/ros"
fi

if [[ "$TRITRACK_ACKERMANN_PID" == "1" ]]; then
    setsid ros2 launch carla_ackermann_control carla_ackermann_control.launch.py \
        role_name:="$ACKERMANN_ROLE_NAME" \
        control_loop_rate:="$ACKERMANN_LOOP_RATE" \
        > "${TRITRACK_ROOT}/log/ros/ackermann.log" 2>&1 &
    _ackermann_pid=$!
    _save_state

    sleep 3
    if kill -0 "$_ackermann_pid" 2>/dev/null; then
        echo "[tritrack] carla_ackermann_control PID node started (pid $_ackermann_pid,"
        echo "[tritrack]   role_name=$ACKERMANN_ROLE_NAME, log log/ros/ackermann.log)"
    else
        echo "[tritrack] ERROR: carla_ackermann_control exited immediately." >&2
        sed 's/^/[tritrack]   | /' "${TRITRACK_ROOT}/log/ros/ackermann.log" 2>/dev/null | tail -15 >&2
        echo "[tritrack]   Nothing would convert the Orin's ackermann_cmd, so the ego" >&2
        echo "[tritrack]   would never move. Refusing to run." >&2
        exit 1
    fi
    echo
fi

_say() {
    if ! echo "$@" 2>/dev/null; then
        [[ -w /dev/tty ]] && echo "$@" >/dev/tty 2>/dev/null
    fi
    return 0
}

_orin_pid=""
_orin_log="${TRITRACK_ROOT}/log/orin/orin.log"
_eval_pid=""
_run_start=$(date +%s)
_cleaned=0

_find_carla_pgids() {
    local p cmd exe pg mypg found=""
    mypg=$(ps -o pgid= -p $$ 2>/dev/null | tr -d " ")

    if [[ -n "$_eval_pid" ]]; then
        for p in $(pgrep -P "$_eval_pid" 2>/dev/null || true); do
            cmd=$(tr "\0" " " < "/proc/$p/cmdline" 2>/dev/null) || continue
            [[ "$cmd" == *CarlaUE4* ]] || continue
            pg=$(ps -o pgid= -p "$p" 2>/dev/null | tr -d " ")
            [[ -n "$pg" && "$pg" != "$mypg" ]] || continue
            [[ " $found " == *" $pg "* ]] || found="$found $pg"
        done
    fi

    if [[ -z "$found" && -n "${TRITRACK_CARLA_ROOT:-}" ]]; then
        for p in $(pgrep -u "$(id -u)" -f CarlaUE4 2>/dev/null || true); do
            exe=$(readlink -f "/proc/$p/exe" 2>/dev/null) || continue
            [[ -n "$exe" && "$exe" == "${TRITRACK_CARLA_ROOT%/}/"* ]] || continue
            (( $(ps -o etimes= -p "$p" 2>/dev/null || echo 999999) <= $(( $(date +%s) - _run_start + 120 )) )) || continue
            pg=$(ps -o pgid= -p "$p" 2>/dev/null | tr -d " ")
            [[ -n "$pg" && "$pg" != "$mypg" ]] || continue
            [[ " $found " == *" $pg "* ]] || found="$found $pg"
        done
    fi

    echo "$found"
}

_stop_local() {
    local pgids pg port

    pgids=$(_find_carla_pgids)

    if [[ -n "$_eval_pid" ]] && kill -0 "$_eval_pid" 2>/dev/null; then
        _say "[tritrack] stopping the evaluator (pid $_eval_pid)"
        kill -TERM "$_eval_pid" 2>/dev/null || true
        for _ in $(seq 1 20); do
            kill -0 "$_eval_pid" 2>/dev/null || break
            sleep 0.5
        done
        kill -KILL "$_eval_pid" 2>/dev/null || true
    fi

    for pg in $pgids; do
        port=$(tr "\0" " " < "/proc/$pg/cmdline" 2>/dev/null \
               | grep -oP -- "-carla-rpc-port=\K[0-9]+" | head -1 || true)
        _say "[tritrack] killing CARLA process group $pg${port:+ (rpc port $port)}"
        kill -TERM -- "-$pg" 2>/dev/null || true
    done
    if [[ -n "$pgids" ]]; then
        sleep 3
        for pg in $pgids; do
            kill -KILL -- "-$pg" 2>/dev/null || true
        done
    fi
}

_stop_group() {
    local pid=$1 what=$2 pg
    [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null || return 0
    _say "[tritrack] stopping $what (pid $pid)"
    pg=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d " ")
    kill -TERM "$pid" 2>/dev/null || true
    [[ -n "$pg" && "$pg" == "$pid" ]] && kill -TERM -- "-$pg" 2>/dev/null || true
    for _ in $(seq 1 10); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.5
    done
    if [[ -n "$pg" && "$pg" == "$pid" ]]; then
        kill -KILL -- "-$pg" 2>/dev/null || true
    else
        kill -KILL "$pid" 2>/dev/null || true
    fi
    return 0
}

_cleanup() {
    [[ "$_cleaned" == 1 ]] && return 0
    _cleaned=1

    if [[ -n "$_orin_pid" ]]; then
        _say "[tritrack] stopping the model on $TRITRACK_ORIN_HOST"
        "${_ORIN_SSH[@]}" -o ConnectTimeout=5 "$TRITRACK_ORIN_HOST" \
            "$TRITRACK_ORION_STOP" >/dev/null 2>&1 || true
        kill -TERM "$_orin_pid" 2>/dev/null || true
        for _ in $(seq 1 10); do
            kill -0 "$_orin_pid" 2>/dev/null || break
            sleep 0.5
        done
        kill -KILL "$_orin_pid" 2>/dev/null || true
    fi

    if [[ -n "$_ackermann_pid" ]] && kill -0 "$_ackermann_pid" 2>/dev/null; then
        local _apg
        _say "[tritrack] stopping carla_ackermann_control (pid $_ackermann_pid)"
        _apg=$(ps -o pgid= -p "$_ackermann_pid" 2>/dev/null | tr -d " ")
        kill -INT "$_ackermann_pid" 2>/dev/null || true
        [[ -n "$_apg" && "$_apg" == "$_ackermann_pid" ]] && \
            kill -INT -- "-$_apg" 2>/dev/null || true
        for _ in $(seq 1 10); do
            kill -0 "$_ackermann_pid" 2>/dev/null || break
            sleep 0.5
        done
        if [[ -n "$_apg" && "$_apg" == "$_ackermann_pid" ]]; then
            kill -KILL -- "-$_apg" 2>/dev/null || true
        else
            kill -KILL "$_ackermann_pid" 2>/dev/null || true
        fi
    fi

    local _rp
    for _rp in ${_republish_pids[@]+"${_republish_pids[@]}"}; do
        _stop_group "$_rp" "image republish"
    done

    _stop_local
}

_on_signal() {
    trap "" INT TERM HUP
    set +e          # a teardown step that fails must not skip the ones after it
    _say ""
    _say "[tritrack] interrupted -- stopping the model on the Orin, the evaluator"
    _say "[tritrack] and the CARLA server. This takes a few seconds."
    _cleanup
    exit 130
}
trap _cleanup EXIT
trap _on_signal INT TERM HUP

if [[ "${TRITRACK_KILL:-0}" == "1" ]]; then
    if [[ -f "$_state_file" ]]; then
        while IFS='=' read -r _k _v; do
            case "$_k" in
                _republish_pids)  read -r -a _republish_pids <<< "$_v" ;;
                _run_start|_orin_pid|_ackermann_pid|_eval_pid|TRITRACK_ORIN_HOST|TRITRACK_CARLA_ROOT)
                    printf -v "$_k" '%s' "$_v" ;;
            esac
        done < "$_state_file"
        echo "[tritrack] tearing down the run recorded in log/last_run.pids"
        echo "[tritrack]   evaluator=${_eval_pid:-none}  orin-ssh=${_orin_pid:-none}" \
             "ackermann=${_ackermann_pid:-none}  republish=${_republish_pids[*]:-none}"
        _cleanup
        rm -f "$_state_file"
        echo "[tritrack] done."
    else
        echo "[tritrack] no log/last_run.pids -- nothing recorded to clean up."
    fi
    trap - EXIT
    exit 0
fi

if [[ "$TRITRACK_IMAGE_COMPRESS" == "1" ]]; then
    for _cam in "${CAMERAS[@]}"; do
        _node="republish_$(echo "$_cam" | tr 'A-Z' 'a-z')"
        setsid ros2 run image_transport republish raw compressed \
            --ros-args -r __node:="$_node" \
                       -r in:="/carla/hero/${_cam}/image" \
                       -r out/compressed:="/carla/hero/${_cam}/image/compressed" \
                       -p out.format:=jpeg \
                       -p out.jpeg_quality:="$TRITRACK_JPEG_QUALITY" \
            > "${TRITRACK_ROOT}/log/ros/republish_${_cam}.log" 2>&1 &
        _republish_pids+=($!)
    done
    _save_state

    sleep 4
    _failed=()
    for _i in "${!CAMERAS[@]}"; do
        kill -0 "${_republish_pids[$_i]}" 2>/dev/null || _failed+=("${CAMERAS[$_i]}")
    done
    if (( ${#_failed[@]} )); then
        echo "[tritrack] ERROR: image republish exited immediately for: ${_failed[*]}" >&2
        sed 's/^/[tritrack]   | /' \
            "${TRITRACK_ROOT}/log/ros/republish_${_failed[0]}.log" 2>/dev/null | tail -15 >&2
        echo "[tritrack]   Without every camera the Orin's buffer never completes a" >&2
        echo "[tritrack]   snapshot and the model never infers. Refusing to start." >&2
        exit 1
    fi
    echo "[tritrack] ${#CAMERAS[@]} image republishers started (JPEG q${TRITRACK_JPEG_QUALITY}, pids ${_republish_pids[*]})"
    echo "[tritrack]   /carla/hero/<cam>/image -> /carla/hero/<cam>/image/compressed"
    echo "[tritrack]   logs log/ros/republish_<cam>.log"
    echo
fi

if [[ "$TRITRACK_ORIN" == "1" ]]; then
    mkdir -p "$(dirname "$_orin_log")"

    if [[ -z "$TRITRACK_ORIN_HOST" ]]; then
        echo "error: TRITRACK_ORIN_HOST is not set (user@host of the Jetson Orin)." >&2
        echo "  Set it in tritrack.env, or start the model by hand and pass --no-orin." >&2
        exit 1
    fi
    if ! "${_ORIN_SSH[@]}" "$TRITRACK_ORIN_HOST" true 2>/dev/null; then
        echo "error: cannot ssh to $TRITRACK_ORIN_HOST without a password." >&2
        echo "  Run once, from a real terminal:  ssh-copy-id $TRITRACK_ORIN_HOST" >&2
        echo "  Or start the Orin by hand and re-run with --no-orin." >&2
        exit 1
    fi
    if ! "${_ORIN_SSH[@]}" "$TRITRACK_ORIN_HOST" \
            "test -r '${TRITRACK_ORION_DIR}/${TRITRACK_ORION_SCRIPT}'" 2>/dev/null; then
        echo "error: ${TRITRACK_ORION_SCRIPT} not readable in ${TRITRACK_ORION_DIR}" >&2
        echo "  on $TRITRACK_ORIN_HOST. Set TRITRACK_ORION_DIR / TRITRACK_ORION_SCRIPT." >&2
        exit 1
    fi

    "${_ORIN_SSH[@]}" "$TRITRACK_ORIN_HOST" "$TRITRACK_ORION_STOP" >/dev/null 2>&1 || true

    "${_ORIN_SSH[@]}" -tt "$TRITRACK_ORIN_HOST" \
        "cd '${TRITRACK_ORION_DIR}' && DOMAIN=${ROS_DOMAIN_ID:-0} exec bash '${TRITRACK_ORION_SCRIPT}' ${ORIN_VARIANT_FLAG} ${TRITRACK_ORION_ARGS} ${ORIN_EXTRA_ARGS[*]:-}" \
        > >(stdbuf -oL tr -d '\r' > "$_orin_log") 2>&1 &
    _orin_pid=$!
    _save_state

    if [[ -n "$TRITRACK_ORION_READY_PATTERN" ]]; then
        echo "[tritrack] Orin launched (ssh pid $_orin_pid, log log/orin/orin.log)"
        echo "[tritrack] waiting for the model to load before starting CARLA"
        echo "[tritrack]   watching for \"$TRITRACK_ORION_READY_PATTERN\" (timeout ${TRITRACK_ORION_READY_TIMEOUT}s)"
        echo "[tritrack]   ORION is ~200 s of weights off the SSD; a cold container adds"
        echo "[tritrack]   the colcon build on top. Follow it:  tail -f log/orin/orin.log"
        _ready=0
        _waited=0
        while (( _waited < TRITRACK_ORION_READY_TIMEOUT )); do
            if grep -qE "$TRITRACK_ORION_READY_PATTERN" "$_orin_log" 2>/dev/null; then
                _ready=1
                break
            fi
            if ! kill -0 "$_orin_pid" 2>/dev/null; then
                echo "[tritrack] ERROR: the Orin launch exited while loading." >&2
                sed 's/^/[tritrack]   | /' "$_orin_log" 2>/dev/null | tail -25 >&2
                exit 1
            fi
            sleep 2
            _waited=$(( _waited + 2 ))
            if (( _waited % 30 == 0 )); then
                echo "[tritrack]   still loading (${_waited}s)..."
            fi
        done
        if (( _ready != 1 )); then
            echo "error: the model did not report ready within ${TRITRACK_ORION_READY_TIMEOUT}s." >&2
            echo "  Looked for: $TRITRACK_ORION_READY_PATTERN" >&2
            echo "  Last lines of log/orin/orin.log:" >&2
            sed 's/^/    | /' "$_orin_log" 2>/dev/null | tail -25 >&2
            echo "  Raise TRITRACK_ORION_READY_TIMEOUT, or if the Orin's wording has" >&2
            echo "  changed set TRITRACK_ORION_READY_PATTERN to match (empty skips the wait)." >&2
            exit 1
        fi
        echo "[tritrack] model ready after ${_waited}s -- starting CARLA"
    else
        sleep "$TRITRACK_ORION_SETTLE"
        if kill -0 "$_orin_pid" 2>/dev/null; then
            echo "[tritrack] Orin launched (ssh pid $_orin_pid, log log/orin/orin.log)"
            echo "[tritrack]   no readiness pattern set -- not waiting for the model."
        else
            echo "[tritrack] ERROR: the Orin launch exited immediately." >&2
            sed 's/^/[tritrack]   | /' "$_orin_log" 2>/dev/null | tail -20 >&2
            exit 1
        fi
    fi
    echo
fi

_rc=0
( trap - PIPE
  exec "${TRITRACK_ROOT}/run_eval.sh" \
      --agent "${HERE}/orion_ros_agent.py" \
      "${ROUTES_ARG[@]}" \
      "${MAP_ARG[@]}" \
      ${REPS_ARG[@]+"${REPS_ARG[@]}"} \
      ${EVAL_ARGS[@]+"${EVAL_ARGS[@]}"} ) &
_eval_pid=$!
_save_state

wait "$_eval_pid" || _rc=$?
_eval_pid=""          # exited on its own; nothing left to signal
exit $_rc
