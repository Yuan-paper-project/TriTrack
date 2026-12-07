#!/bin/bash
# HiL launcher: SimLingo. Orin script: start_orin.sh (SimLingo container sim_ros).
#   One front camera (1024x512, JPEG q90 at 10 Hz). The Orin publishes
#   /carla/hero/vehicle_control_cmd itself.
#   Anything of the form key:=value is passed to the Orin launch file.
#
# Starts both halves of the rig: CARLA + carla_ros_bridge + the JPEG
# republisher(s) on this machine, and -- over ssh -- the model on the Jetson
# Orin. The model joins this machine's ROS 2 DDS graph directly (CycloneDDS over
# ZeroTier). CARLA runs asynchronously (sim time = wall time), so a slow model
# is penalised the way it would be on a real car.
#
#   baselines/run_simlingo_ros.sh                         # all 100 routes of cs3_bench100, 1 repetition
#   baselines/run_simlingo_ros.sh --routes-subset 0-4 --run-id simlingo_smoke
#   baselines/run_simlingo_ros.sh --no-orin               # model already started on the Orin by hand
#   baselines/run_simlingo_ros.sh --kill                  # clean up a run that was left behind
#
# Every other flag goes to run_eval.sh (--routes-subset, --repetitions, --resume,
# --run-id, --timeout, ...). Ctrl-C stops the Orin model, the evaluator and CARLA.
# For unattended full runs use baselines/run_simlingo_bench100.sh, which wraps this
# script in tools/eval_supervisor.sh (restart + --resume after a crash).
set -euo pipefail

trap "" PIPE

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRITRACK_ROOT="$(dirname "$HERE")"

source "$TRITRACK_ROOT/tools/load_env.sh"
_tritrack_load_env "${TRITRACK_ENV_FILE:-$TRITRACK_ROOT/tritrack.env}"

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
: "${TRITRACK_ORIN_DIR:=${TRITRACK_ORIN_BENCH:-/home/orin-vlm/vla_benchmarking/benchmarking}/simlingo}"
: "${TRITRACK_ORIN_SCRIPT:=start_orin.sh}"
: "${TRITRACK_ORIN_ARGS:=}"
: "${TRITRACK_ORIN_SETTLE:=12}"

: "${TRITRACK_ORIN_READY_PATTERN:=SimLingo model ready}"
: "${TRITRACK_ORIN_READY_TIMEOUT:=300}"

: "${TRITRACK_IMAGE_COMPRESS:=1}"
: "${TRITRACK_JPEG_QUALITY:=90}"
: "${TRITRACK_IMAGE_TOPIC:=/carla/hero/rgb_0/image}"
: "${TRITRACK_IMAGE_TOPIC_COMPRESSED:=/carla/hero/rgb_0/compressed}"
: "${TRITRACK_ORIN_STOP:=docker exec sim_ros pkill -f '[s]imlingo_ros' 2>/dev/null; pkill -f '[s]imlingo_ros' 2>/dev/null; true}"

_ORIN_SSH=(ssh -o BatchMode=yes -o ConnectTimeout=10
           -o ServerAliveInterval=15 -o ServerAliveCountMax=4
           -o StrictHostKeyChecking=accept-new)

: "${CONTROL_MODE:=vehicle}"
export CONTROL_MODE

_state_file="${TRITRACK_ROOT}/log/last_run.pids"
_save_state() {
    mkdir -p "$(dirname "$_state_file")" 2>/dev/null || return 0
    {
        echo "_run_start=${_run_start:-0}"
        echo "_orin_pid=${_orin_pid:-}"
        echo "_ackermann_pid=${_ackermann_pid:-}"
        echo "_republish_pid=${_republish_pid:-}"
        echo "_eval_pid=${_eval_pid:-}"
        echo "TRITRACK_ORIN_HOST=${TRITRACK_ORIN_HOST:-}"
        echo "TRITRACK_CARLA_ROOT=${TRITRACK_CARLA_ROOT:-}"
    } > "$_state_file" 2>/dev/null || true
    return 0
}

: "${TRITRACK_ACKERMANN_PID:=0}"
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

if [[ "$CONTROL_MODE" == "ackermann" && "$TRITRACK_ACKERMANN_PID" != "1" ]]; then
    echo "error: CONTROL_MODE=ackermann but the carla_ackermann_control node is off." >&2
    echo "  Nothing would convert /carla/hero/ackermann_cmd into vehicle_control_cmd," >&2
    echo "  so the ego would never move and every route would score zero." >&2
    echo "  Either set TRITRACK_ACKERMANN_PID=1 to convert on this machine, or set" >&2
    echo "  CONTROL_MODE=vehicle if the Orin now publishes vehicle_control_cmd itself." >&2
    exit 1
fi

[[ "$TRITRACK_ACKERMANN_PID" == "1" ]] || _assert_no_stale_ackermann

ROUTES_ARG=(--routes "${TRITRACK_ROOT}/routes/cs3_bench100.xml")
MAP_ARG=(--map complete_scene_3)
REPS_ARG=(--repetitions 1)
EVAL_ARGS=()
for arg in "$@"; do
    case "$arg" in
        --no-orin)           TRITRACK_ORIN=0; continue ;;
        --kill|--cleanup)    TRITRACK_KILL=1; continue ;;
        --routes|--routes=*) ROUTES_ARG=(); MAP_ARG=() ;;
        --map|--map=*)       MAP_ARG=() ;;
        --repetitions|--repetitions=*) REPS_ARG=() ;;
    esac
    EVAL_ARGS+=("$arg")
done

cd "$TRITRACK_ROOT"

cat <<EOF

[tritrack] ROS 2 pipeline -- the model runs on the Orin, not here.
[tritrack]   transport     native DDS (${RMW_IMPLEMENTATION}), no rosbridge
[tritrack]   dds config    ${TRITRACK_DDS_CONFIG}
[tritrack]   interface     ${_dds_iface:-<none pinned>}  ->  this box ${_dds_ip:-<no address>}
[tritrack]   remote peer   ${_dds_peer:-<none configured>}   (the Orin)
[tritrack]   ROS_DOMAIN_ID ${ROS_DOMAIN_ID:-<unset = 0>}   -- must match on the Orin
[tritrack]   sim mode      $([[ "${TRITRACK_ASYNC}" == "0" ]] && echo "synchronous" || echo "ASYNCHRONOUS, variable time step (sim time = wall time)")
[tritrack]   camera        ${TRITRACK_CAMERA_HZ:-10} Hz, $([[ "${TRITRACK_IMAGE_COMPRESS}" == "1" ]] && echo "JPEG q${TRITRACK_JPEG_QUALITY} ~$(( ${TRITRACK_CAMERA_HZ:-10} * 112 / 100 )) Mbit/s of ~48" || echo "RAW ~$(( ${TRITRACK_CAMERA_HZ:-10} * 168 / 10 )) Mbit/s of ~48 -- WILL COLLAPSE")
[tritrack]   control mode  ${CONTROL_MODE}
[tritrack]   ros logs      ${TRITRACK_ROOT}/log/ros/bridge.log
EOF

if [[ "$TRITRACK_ORIN" == "1" ]]; then
    cat <<EOF
[tritrack]   orin          ${TRITRACK_ORIN_HOST}
[tritrack]                 ${TRITRACK_ORIN_DIR}/${TRITRACK_ORIN_SCRIPT} ${TRITRACK_ORIN_ARGS}
[tritrack]   orin log      ${TRITRACK_ROOT}/log/orin/orin.log   (tail -f it in another shell)
EOF
else
    echo "[tritrack]   orin          not started (--no-orin) -- start the model yourself"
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
_republish_pid=""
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
        echo "[tritrack] WARNING: carla_ackermann_control exited immediately." >&2
        echo "[tritrack]   In CONTROL_MODE=ackermann the ego will never move." >&2
        echo "[tritrack]   See log/ros/ackermann.log" >&2
        if [[ "$CONTROL_MODE" == "ackermann" ]]; then
            echo "[tritrack]   Refusing to run an ackermann eval without it." >&2
            exit 1
        fi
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

_cleanup() {
    [[ "$_cleaned" == 1 ]] && return 0
    _cleaned=1

    if [[ -n "$_orin_pid" ]]; then
        _say "[tritrack] stopping the model on $TRITRACK_ORIN_HOST"
        "${_ORIN_SSH[@]}" -o ConnectTimeout=5 "$TRITRACK_ORIN_HOST" \
            "$TRITRACK_ORIN_STOP" >/dev/null 2>&1 || true
        kill -TERM "$_orin_pid" 2>/dev/null || true
        for _ in $(seq 1 10); do
            kill -0 "$_orin_pid" 2>/dev/null || break
            sleep 0.5
        done
        kill -KILL "$_orin_pid" 2>/dev/null || true
    fi

    if [[ -n "$_ackermann_pid" ]] && kill -0 "$_ackermann_pid" 2>/dev/null; then
        _say "[tritrack] stopping carla_ackermann_control (pid $_ackermann_pid)"
        local _apg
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

    if [[ -n "$_republish_pid" ]] && kill -0 "$_republish_pid" 2>/dev/null; then
        _say "[tritrack] stopping image republish (pid $_republish_pid)"
        local _rpg
        _rpg=$(ps -o pgid= -p "$_republish_pid" 2>/dev/null | tr -d " ")
        kill -TERM "$_republish_pid" 2>/dev/null || true
        [[ -n "$_rpg" && "$_rpg" == "$_republish_pid" ]] && \
            kill -TERM -- "-$_rpg" 2>/dev/null || true
        for _ in $(seq 1 10); do
            kill -0 "$_republish_pid" 2>/dev/null || break
            sleep 0.5
        done
        if [[ -n "$_rpg" && "$_rpg" == "$_republish_pid" ]]; then
            kill -KILL -- "-$_rpg" 2>/dev/null || true
        else
            kill -KILL "$_republish_pid" 2>/dev/null || true
        fi
    fi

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
                _run_start|_orin_pid|_ackermann_pid|_republish_pid|_eval_pid|TRITRACK_ORIN_HOST|TRITRACK_CARLA_ROOT)
                    printf -v "$_k" '%s' "$_v" ;;
            esac
        done < "$_state_file"
        echo "[tritrack] tearing down the run recorded in log/last_run.pids"
        echo "[tritrack]   evaluator=${_eval_pid:-none}  orin-ssh=${_orin_pid:-none}  ackermann=${_ackermann_pid:-none}"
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
    setsid ros2 run image_transport republish raw compressed \
        --ros-args -r in:="$TRITRACK_IMAGE_TOPIC" \
                   -r out/compressed:="$TRITRACK_IMAGE_TOPIC_COMPRESSED" \
                   -p out.format:=jpeg \
                   -p out.jpeg_quality:="$TRITRACK_JPEG_QUALITY" \
        > "${TRITRACK_ROOT}/log/ros/republish.log" 2>&1 &
    _republish_pid=$!

    sleep 3
    if kill -0 "$_republish_pid" 2>/dev/null; then
        echo "[tritrack] image republish started (pid $_republish_pid, JPEG q${TRITRACK_JPEG_QUALITY})"
        echo "[tritrack]   ${TRITRACK_IMAGE_TOPIC} -> ${TRITRACK_IMAGE_TOPIC_COMPRESSED}"
    else
        echo "[tritrack] ERROR: image republish exited immediately." >&2
        sed 's/^/[tritrack]   | /' "${TRITRACK_ROOT}/log/ros/republish.log" 2>/dev/null | tail -15 >&2
        echo "[tritrack]   Without it the Orin gets no images: raw video is 169 Mbit/s" >&2
        echo "[tritrack]   on a ~48 Mbit/s link. Refusing to start." >&2
        exit 1
    fi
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
            "test -r '${TRITRACK_ORIN_DIR}/${TRITRACK_ORIN_SCRIPT}'" 2>/dev/null; then
        echo "error: ${TRITRACK_ORIN_SCRIPT} not readable in ${TRITRACK_ORIN_DIR}" >&2
        echo "  on $TRITRACK_ORIN_HOST. Set TRITRACK_ORIN_DIR / TRITRACK_ORIN_SCRIPT." >&2
        exit 1
    fi

    "${_ORIN_SSH[@]}" "$TRITRACK_ORIN_HOST" "$TRITRACK_ORIN_STOP" >/dev/null 2>&1 || true

    "${_ORIN_SSH[@]}" -tt "$TRITRACK_ORIN_HOST" \
        "cd '${TRITRACK_ORIN_DIR}' && exec bash '${TRITRACK_ORIN_SCRIPT}' ${TRITRACK_ORIN_ARGS}" \
        > >(stdbuf -oL tr -d '\r' > "$_orin_log") 2>&1 &
    _orin_pid=$!
    _save_state

    if [[ -n "$TRITRACK_ORIN_READY_PATTERN" ]]; then
        echo "[tritrack] Orin launched (ssh pid $_orin_pid, log log/orin/orin.log)"
        echo "[tritrack] waiting for the model to load before starting CARLA"
        echo "[tritrack]   watching for \"$TRITRACK_ORIN_READY_PATTERN\" (timeout ${TRITRACK_ORIN_READY_TIMEOUT}s)"
        echo "[tritrack]   follow it:  tail -f log/orin/orin.log"
        _ready=0
        _waited=0
        while (( _waited < TRITRACK_ORIN_READY_TIMEOUT )); do
            if grep -qE "$TRITRACK_ORIN_READY_PATTERN" "$_orin_log" 2>/dev/null; then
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
            echo "error: the model did not report ready within ${TRITRACK_ORIN_READY_TIMEOUT}s." >&2
            echo "  Looked for: $TRITRACK_ORIN_READY_PATTERN" >&2
            echo "  Last lines of log/orin/orin.log:" >&2
            sed 's/^/    | /' "$_orin_log" 2>/dev/null | tail -25 >&2
            echo "  Raise TRITRACK_ORIN_READY_TIMEOUT, or if the Orin's wording has" >&2
            echo "  changed set TRITRACK_ORIN_READY_PATTERN to match (empty skips the wait)." >&2
            exit 1
        fi
        echo "[tritrack] model ready after ${_waited}s -- starting CARLA"
    else
        sleep "$TRITRACK_ORIN_SETTLE"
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
      --agent "${HERE}/simlingo_ros_agent.py" \
      "${ROUTES_ARG[@]}" \
      "${MAP_ARG[@]}" \
      ${REPS_ARG[@]+"${REPS_ARG[@]}"} \
      ${EVAL_ARGS[@]+"${EVAL_ARGS[@]}"} ) &
_eval_pid=$!
_save_state

wait "$_eval_pid" || _rc=$?
_eval_pid=""          # exited on its own; nothing left to signal
exit $_rc
