#!/bin/bash
# Evaluate the alpamayo2edge stage-2 student (the a2e_bundle_run7 export) on the
# digital twin.
#
#   baselines/run_a2e.sh                                      # devtest route
#   baselines/run_a2e.sh --routes routes/cs3_bench100.xml --routes-subset 1 --run-id a2e_r1
#
# Everything is forwarded to run_eval.sh (--repetitions / --port / --record /
# --resume all work).
#
# Two processes, the split the bundle's own run_closed_loop.sh uses:
#   * the model server (A2E_SERVER_PYTHON, py3.13 / torch 2.10 cu128) holds the
#     student on the GPU and answers plan requests over a unix socket;
#   * the leaderboard runs in TRITRACK_PYTHON (zhiyuan_b2d, has carla + cv2) and
#     loads the bundle's a2e_agent.py, which holds no model. The agent's own
#     directory goes on sys.path (leaderboard_evaluator.py:122), which is how
#     its `import a2e_common` resolves -- so --agent points INTO the bundle and
#     nothing is copied out of it.
#
# The difference from run_closed_loop.sh is the leaderboard side: this runs
# TriTrack's run_eval.sh, so tritrack/patches.py applies and the run is scored
# on complete_scene_3 instead of the stock Bench2Drive towns. The bundle's own
# code/run_evaluator.py is not used -- patch_server_args already appends
# TRITRACK_CARLA_ARGS to the CarlaUE4.sh command line.
#
# The server is started here and killed on exit, UNLESS A2E_SOCKET already names
# a live socket: run_a2e_bench100.sh starts one server and shares it across
# every chunk, so the ~16 GB weight load is paid once instead of per chunk.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRITRACK_ROOT="$(dirname "$HERE")"

source "$TRITRACK_ROOT/tools/load_env.sh"
_tritrack_load_env "${TRITRACK_ENV_FILE:-$TRITRACK_ROOT/tritrack.env}"

_missing() {
    echo "error: $1 is not set." >&2
    echo "  Set it in ${TRITRACK_ENV_FILE:-$TRITRACK_ROOT/tritrack.env} (A2E_* block)." >&2
    exit 1
}
[[ -n "${A2E_BUNDLE:-}" ]] || _missing A2E_BUNDLE
[[ -n "${A2E_SERVER_PYTHON:-}" ]] || _missing A2E_SERVER_PYTHON

A2E_CKPT=${A2E_CKPT:-$A2E_BUNDLE/assets/ckpt}
# Default: the bundle's own agent, loaded in place. With A2E_PRIME_HISTORY=1 a
# TriTrack shim subclasses it and substitutes the ego history fed to the model
# while the ego is stopped -- stuck recovery by proprioception rather than by
# throttle. See baselines/a2e_primed_agent.py; it fabricates an observation, so
# it is off unless asked for and must be reported with any score.
if [[ "${A2E_PRIME_HISTORY:-0}" != "0" || "${A2E_PURE_PURSUIT:-0}" != "0" ]]; then
    AGENT="$HERE/a2e_tuned_agent.py"
else
    AGENT="$A2E_BUNDLE/code/src/distill/closed_loop/a2e_agent.py"
fi
[[ -f "$AGENT" ]] || { echo "error: no agent at $AGENT (A2E_BUNDLE wrong?)" >&2; exit 1; }
CONFIG="$A2E_BUNDLE/code/configs/closed_loop.yaml"

[[ -x "$A2E_SERVER_PYTHON" ]] || { echo "error: no interpreter at A2E_SERVER_PYTHON=$A2E_SERVER_PYTHON" >&2; exit 1; }

[[ -f "$A2E_CKPT/student.safetensors" ]] || { echo "error: no student.safetensors under A2E_CKPT=$A2E_CKPT" >&2; exit 1; }
# Written by the bundle's setup.sh from closed_loop.yaml.in. Shipped pointing at
# the build machine's /bulk/users/vla paths, which the server would read and
# fail on, so check it was regenerated here rather than trusting its presence.
[[ -f "$CONFIG" ]] || { echo "error: no $CONFIG -- run 'bash $A2E_BUNDLE/setup.sh'" >&2; exit 1; }
if ! grep -q "'$A2E_BUNDLE/assets/cosmos3-edge'" "$CONFIG"; then
    echo "error: $CONFIG does not point at A2E_BUNDLE=$A2E_BUNDLE." >&2
    echo "  Run: A2E_SERVER_PYTHON=$A2E_SERVER_PYTHON bash $A2E_BUNDLE/setup.sh" >&2
    exit 1
fi

# --run-id / --routes, for the per-run output paths. Defaults mirror the other
# baselines: the devtest route unless the caller names one.
ROUTES=${ROUTES:-${TRITRACK_ROOT}/routes/cs3_devtest.xml}
caller_set_routes=0
RUN_ID=a2e
for ((i = 1; i <= $#; i++)); do
    case "${!i}" in
        --routes)   j=$((i + 1)); [[ $j -le $# ]] && { ROUTES="${!j}"; caller_set_routes=1; } ;;
        --routes=*) ROUTES="${!i#--routes=}"; caller_set_routes=1 ;;
        --run-id)   j=$((i + 1)); [[ $j -le $# ]] && RUN_ID="${!j}" ;;
        --run-id=*) RUN_ID="${!i#--run-id=}" ;;
    esac
done

# Sampling. The bundle's documented driving default: one deterministic sample.
A2E_K=${A2E_K:-1}
A2E_TEMPERATURE=${A2E_TEMPERATURE:-0}
A2E_SELECT=${A2E_SELECT:-first}
A2E_SERVER_GPU=${A2E_SERVER_GPU:-0}

# Agent knobs, at the bundle's defaults (flow plan every 2 ticks = 10 Hz, the
# data rate; CoC every 2 s; SimLingo's creep recovery on).
export A2E_PLAN_EVERY=${A2E_PLAN_EVERY:-2}
export A2E_COC_EVERY_S=${A2E_COC_EVERY_S:-2.0}
export A2E_BUNDLE
export A2E_PRIME_HISTORY=${A2E_PRIME_HISTORY:-0}
export A2E_PRIME_SPEED=${A2E_PRIME_SPEED:-3.0}
export A2E_PRIME_BELOW=${A2E_PRIME_BELOW:-0.1}
export A2E_PURE_PURSUIT=${A2E_PURE_PURSUIT:-0}
[[ -n "${A2E_PP_K:-}" ]] && export A2E_PP_K
[[ -n "${A2E_PP_FRAC:-}" ]] && export A2E_PP_FRAC
[[ -n "${A2E_PP_MIN:-}" ]] && export A2E_PP_MIN
[[ -n "${A2E_PP_MAX:-}" ]] && export A2E_PP_MAX
[[ -n "${A2E_PP_SMOOTH:-}" ]] && export A2E_PP_SMOOTH
export A2E_CREEP=${A2E_CREEP:-1}
# NB: SIM seconds, not wall clock (a2e_common.Creeper: stuck_ticks =
# stuck_s * SIM_HZ). At this model's ~0.062x realtime, 1 s of sim time is
# ~16 s of wall clock, so the bundle default of 40 s is ~10.6 min real.
export A2E_CREEP_STUCK_S=${A2E_CREEP_STUCK_S:-40}
export A2E_CREEP_S=${A2E_CREEP_S:-0.75}
export A2E_CREEP_THROTTLE=${A2E_CREEP_THROTTLE:-0.4}
export A2E_SAVE_RGB=${A2E_SAVE_RGB:-0}

# SAVE_PATH is read by the agent (per-route plans/CoC/controls under
# <SAVE_PATH>/<route>/meta/) and, separately, by the leaderboard: set, it allows
# sensor extrinsics out to 100 m instead of 3 m (agent_wrapper.py:25). a2e's
# cameras all sit at z=1.6 m, so only the debug output actually depends on it.
export SAVE_PATH=${SAVE_PATH:-${TRITRACK_ROOT}/results/a2e_viz/${RUN_ID}}
export IS_BENCH2DRIVE=${IS_BENCH2DRIVE:-1}
mkdir -p "$SAVE_PATH"

LOG_DIR=${A2E_LOG_DIR:-${TRITRACK_ROOT}/results/a2e_log/${RUN_ID}}
mkdir -p "$LOG_DIR"

# ---------- model server ----------
# A2E_SOCKET set and live -> someone else (run_a2e_bench100.sh) owns the server.
SERVER_PID=
if [[ -n "${A2E_SOCKET:-}" && -S "${A2E_SOCKET}" ]]; then
    SOCK=$A2E_SOCKET
    echo "[tritrack] a2e: using the model server already on $SOCK"
else
    SOCK=${A2E_SOCKET:-$LOG_DIR/model.sock}
    SERVER_LOG=$LOG_DIR/server.log
    rm -f "$SOCK"
    mkdir -p "$(dirname "$SOCK")"
    echo "[tritrack] a2e: starting the model server (ckpt $A2E_CKPT, k=$A2E_K T=$A2E_TEMPERATURE)"
    echo "[tritrack]   server log: $SERVER_LOG"
    # The server's environment is set, not inherited: PYTHONPATH must carry the
    # bundle's three deps/ sources and nothing of TriTrack's (a stray srunner or
    # the py3.10 site-packages on a py3.13 interpreter is a confusing import
    # error). HF_HUB_OFFLINE keeps cosmos-framework's Wan2.2 VAE lookup on the
    # bundled assets/hf-cache; it resolves it with `uv run`, so uv must be on PATH.
    env -u PYTHONHOME -u PYTHONNOUSERSITE \
        CUDA_VISIBLE_DEVICES="$A2E_SERVER_GPU" \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        HF_HUB_OFFLINE=1 \
        HF_HUB_CACHE="${HF_HUB_CACHE:-$A2E_BUNDLE/assets/hf-cache}" \
        PYTHONPATH="$A2E_BUNDLE/code/src:$A2E_BUNDLE/deps/cosmos-framework:$A2E_BUNDLE/deps/alpamayo1.5/src:$A2E_BUNDLE/deps/physical_ai_av/src" \
        "$A2E_SERVER_PYTHON" -u -m distill.closed_loop.server \
            --config "$CONFIG" --socket "$SOCK" --ckpt "$A2E_CKPT" \
            --k "$A2E_K" --temperature "$A2E_TEMPERATURE" --select "$A2E_SELECT" \
        > "$SERVER_LOG" 2>&1 &
    SERVER_PID=$!

    # The weights are ~16 GB off disk; the bundle allows 900 s for the first load.
    for _ in $(seq "${A2E_SERVER_WAIT:-900}"); do
        [[ -S "$SOCK" ]] && grep -q "READY" "$SERVER_LOG" && break
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "error: the a2e model server died before it was ready:" >&2
            tail -40 "$SERVER_LOG" >&2
            exit 1
        fi
        sleep 1
    done
    if [[ ! -S "$SOCK" ]] || ! grep -q "READY" "$SERVER_LOG"; then
        echo "error: the a2e model server was not ready after ${A2E_SERVER_WAIT:-900}s:" >&2
        tail -40 "$SERVER_LOG" >&2
        kill "$SERVER_PID" 2>/dev/null || true
        exit 1
    fi
    echo "[tritrack] a2e: model server ready on $SOCK -- $(grep 'student loaded' "$SERVER_LOG" | tail -1)"
fi

# Not exec: the server we started is ours to clean up. Without this a wedged or
# interrupted run leaves 10 GB of VRAM held by an orphan.
cleanup() {
    if [[ -n "$SERVER_PID" ]]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        rm -f "$SOCK"
    fi
}
trap cleanup EXIT INT TERM

ROUTES_ARG=(--routes "${ROUTES}")
[[ $caller_set_routes -eq 1 ]] && ROUTES_ARG=()

echo "[tritrack] a2e (alpamayo2edge stage-2, run 7) plan_every=${A2E_PLAN_EVERY} coc_every=${A2E_COC_EVERY_S}s creep=${A2E_CREEP}"
echo "[tritrack]   bundle : ${A2E_BUNDLE}"
echo "[tritrack]   ckpt   : ${A2E_CKPT}"
echo "[tritrack]   viz    : ${SAVE_PATH}"

# Host RAM cap. The model server is deliberately OUTSIDE the scope: when
# run_a2e_bench100.sh shares one server across chunks it kills the scope to
# break a wedge, and that must not take the weights with it. That driver sets
# A2E_MEM_GUARD=0 and owns the scope itself, so the two never nest.
GUARD=()
if [[ "${A2E_MEM_GUARD:-1}" != "0" ]]; then
    GUARD=("${TRITRACK_ROOT}/tools/mem_guard.sh" --mem "${A2E_MEM_MAX:-48G}" --name a2e-eval --)
fi

set +e
"${GUARD[@]}" "${TRITRACK_ROOT}/run_eval.sh" \
    --agent "$AGENT" \
    --agent-config "$SOCK" \
    "${ROUTES_ARG[@]}" \
    "$@"
rc=$?
set -e
exit $rc
