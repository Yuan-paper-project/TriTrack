#!/bin/bash
# TriTrack — evaluate a driving agent on the digital-twin map.
#
#   ./run_eval.sh --agent /path/to/my_vla_agent.py
#   ./run_eval.sh --agent ... --routes routes/cs3_bench100.xml --routes-subset 0-2
#   ./run_eval.sh --smoke                     # dummy agent, one short route
#
# Every flag is forwarded to tritrack.run_evaluation, which forwards anything it
# does not recognise to the Bench2Drive leaderboard evaluator.
#
# The evaluator launches its own CARLA server from $CARLA_ROOT — do not start
# one yourself. This script only fixes up the environment first, which is what
# an SSH session needs (no inherited desktop graphics environment).

set -euo pipefail

TRITRACK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------- machine configuration ----------
# Every path specific to one machine lives in tritrack.env (gitignored; see
# tritrack.env.example). Parsed, not sourced: values are taken literally, so a
# path never gets word-split or executed. An already-exported variable wins, so
# a single key can be overridden for one run.
ENV_FILE=${TRITRACK_ENV_FILE:-$TRITRACK_ROOT/tritrack.env}
source "$TRITRACK_ROOT/tools/load_env.sh"
_tritrack_load_env "$ENV_FILE"

# ---------- paths ----------
# TRITRACK_CARLA_ROOT is authoritative. A plain inherited CARLA_ROOT is only
# considered, never trusted: shared workstations routinely export a stale one
# (this repo was moved off a box whose profile pointed it at a deleted tree),
# and inheriting it silently evaluates against the wrong code. Same rule as
# tritrack/config.py:_resolve_carla_root.
if [[ -n "${TRITRACK_CARLA_ROOT:-}" && -x "${TRITRACK_CARLA_ROOT}/CarlaUE4.sh" ]]; then
    export CARLA_ROOT="$TRITRACK_CARLA_ROOT"
elif [[ -n "${CARLA_ROOT:-}" && -x "${CARLA_ROOT}/CarlaUE4.sh" ]]; then
    echo "[tritrack] no valid TRITRACK_CARLA_ROOT, using inherited CARLA_ROOT=$CARLA_ROOT" >&2
    export CARLA_ROOT
else
    echo "error: no CARLA install found." >&2
    echo "  TRITRACK_CARLA_ROOT=${TRITRACK_CARLA_ROOT:-<unset>}" >&2
    echo "  CARLA_ROOT=${CARLA_ROOT:-<unset>}" >&2
    echo "  Set TRITRACK_CARLA_ROOT in $ENV_FILE (cp tritrack.env.example tritrack.env)." >&2
    exit 1
fi

export TRITRACK_ROOT
export BENCH2DRIVE_ROOT=${TRITRACK_BENCH2DRIVE:-$TRITRACK_ROOT/Bench2Drive}
export LEADERBOARD_ROOT="$BENCH2DRIVE_ROOT/leaderboard"
export SCENARIO_RUNNER_ROOT="$BENCH2DRIVE_ROOT/scenario_runner"
export TRITRACK_SCENARIOS=${TRITRACK_SCENARIOS:-$TRITRACK_ROOT/scenarios}

PYTHON=${TRITRACK_PYTHON:-$(command -v python3 || true)}
if [[ -z "$PYTHON" || ! -x "$PYTHON" ]]; then
    echo "error: no python interpreter at TRITRACK_PYTHON=${TRITRACK_PYTHON:-<unset>}" >&2
    echo "  Set it in $ENV_FILE; see environment.yml to recreate the env." >&2
    exit 1
fi
# Asked of the interpreter rather than assembled from a hardcoded python3.10,
# which broke as soon as the env was rebuilt on a different minor version.
CONDA_SITE=$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
PY_PREFIX=$("$PYTHON" -c 'import sys; print(sys.prefix)')

# ---------- display / GPU (SSH sessions do not inherit these) ----------
export DISPLAY=${TRITRACK_DISPLAY:-${DISPLAY:-:1}}
unset SDL_VIDEODRIVER || true
xhost +local: > /dev/null 2>&1 || true

# CUDA. Discovered rather than hardcoded to one machine's 12.8/11.8 pair;
# set TRITRACK_CUDA_LIBS to pin an exact list (and order).
if [[ -z "${TRITRACK_CUDA_LIBS:-}" ]]; then
    _cuda=""
    for _d in /usr/local/cuda*/lib64; do
        [[ -d "$_d" ]] && _cuda="${_cuda:+$_cuda:}$_d"
    done
    TRITRACK_CUDA_LIBS="$_cuda"
fi
[[ -n "$TRITRACK_CUDA_LIBS" ]] && \
    export LD_LIBRARY_PATH="${TRITRACK_CUDA_LIBS}:${LD_LIBRARY_PATH:-}"

# The interpreter's own lib/ — it carries the OpenSSL the system libcrypto may
# be too old for (this repo's original box lacked OPENSSL_3.3.0).
[[ -d "$PY_PREFIX/lib" ]] && \
    export LD_LIBRARY_PATH="$PY_PREFIX/lib:${LD_LIBRARY_PATH:-}"

# ---------- ROS 2 ----------
# Off by default: a plain python agent (the Bench2Drive way) needs none of this,
# and ROS's own copies of tinyxml2/OpenCV/OGRE on LD_LIBRARY_PATH are a way to
# get a hard-to-read library clash in a run that never uses ROS.
# Set TRITRACK_ROS=1 when you switch to the carla_ros_bridge pipeline.
if [[ "${TRITRACK_ROS:-0}" == "1" ]]; then
    ROS_SETUP=${TRITRACK_ROS_SETUP:-/opt/ros/humble/setup.bash}
    if [[ ! -f "$ROS_SETUP" ]]; then
        echo "error: TRITRACK_ROS=1 but no ROS setup at $ROS_SETUP" >&2
        echo "  Set TRITRACK_ROS_SETUP in $ENV_FILE." >&2
        exit 1
    fi
    ROS_PREFIX=$(dirname "$ROS_SETUP")
    export LD_LIBRARY_PATH="$ROS_PREFIX/opt/rviz_ogre_vendor/lib:$ROS_PREFIX/lib/x86_64-linux-gnu:$ROS_PREFIX/lib:${LD_LIBRARY_PATH:-}"
    # `set +u` around both: ament's setup scripts read AMENT_TRACE_SETUP_FILES
    # and friends unset, so sourcing them under this script's `set -u` aborts on
    # "AMENT_TRACE_SETUP_FILES: unbound variable" before ROS is on the path.
    set +u
    source "$ROS_SETUP"
    # Trailing `|| true`: under `set -e` a missing overlay would otherwise abort
    # the whole run, which is how this failed on a machine with no such workspace.
    if [[ -n "${TRITRACK_ROS_WS_SETUP:-}" && -f "${TRITRACK_ROS_WS_SETUP}" ]]; then
        source "${TRITRACK_ROS_WS_SETUP}" || true
    fi
    set -u
    export PATH=/usr/bin:$PATH        # system python3 for ros2 launch subprocesses
    # Only used when an agent launches a local rosbridge. Under
    # TRITRACK_ROS_NATIVE nothing binds it: the Orin joins the DDS graph directly.
    export ROSBRIDGE_PORT=${ROSBRIDGE_PORT:-9190}
    if [[ "${TRITRACK_ROS_NATIVE:-0}" == "1" ]]; then
        echo "[tritrack] ROS 2 environment sourced from $ROS_SETUP (native DDS, no rosbridge)"
    else
        echo "[tritrack] ROS 2 environment sourced from $ROS_SETUP (rosbridge port ${ROSBRIDGE_PORT})"
    fi
fi

# ---------- python path ----------
# Anything inherited that points at the other CARLA checkouts is dropped, for
# the same reason as above — a stray srunner on the path shadows the vendored one.
INHERITED=""
IFS=':' read -ra _entries <<< "${PYTHONPATH:-}"
for e in "${_entries[@]}"; do
    [[ -z "$e" ]] && continue
    [[ "$e" == *"/CC/"* || "$e" == *"op_carla"* ]] && continue
    INHERITED="${INHERITED}:${e}"
done
export PYTHONPATH=${TRITRACK_ROOT}:${LEADERBOARD_ROOT}:${SCENARIO_RUNNER_ROOT}:${CARLA_ROOT}/PythonAPI/carla:${CONDA_SITE}${INHERITED}

# ---------- CARLA server flags ----------
# Appended to the evaluator's own CarlaUE4.sh command line, which otherwise
# takes none. Empty by default so a run matches a plain leaderboard launch.
# If the server crashes or stalls the sensor stream on this box, the documented
# mitigations are:
#   TRITRACK_CARLA_ARGS="-quality-level=Low -RenderOffScreen" ./run_eval.sh ...
#   TRITRACK_CARLA_ARGS="-opengl" ./run_eval.sh ...
export TRITRACK_CARLA_ARGS=${TRITRACK_CARLA_ARGS:-}

# ---------- smoke test shortcut ----------
ARGS=("$@")
if [[ "${1:-}" == "--smoke" ]]; then
    # npc_agent drives with CARLA's own BasicAgent, so a smoke run also proves
    # the generated route is drivable in the real map, not just in the .xodr.
    shift
    ARGS=(--agent "${LEADERBOARD_ROOT}/leaderboard/autoagents/npc_agent.py"
          --routes "${TRITRACK_ROOT}/routes/cs3_devtest.xml"
          --run-id smoke "$@")     # any further flags still apply
    echo "[tritrack] smoke test: npc agent (autopilot) on routes/cs3_devtest.xml"
fi

mkdir -p "${TRITRACK_ROOT}/results"

exec "$PYTHON" -u -m tritrack.run_evaluation "${ARGS[@]}"
