#!/bin/bash
# Evaluate NVIDIA Alpamayo 1.5 (10B, bf16) on the digital twin, front camera only.
#
#   baselines/run_alpamayo.sh                                   # devtest route
#   baselines/run_alpamayo.sh --routes routes/cs3_bench100.xml --routes-subset 1 --run-id alp_r1
#
# Everything is forwarded to run_eval.sh (--repetitions / --port / --record /
# --resume all work). See baselines/alpamayo_agent.py (what the agent supplies)
# and baselines/alpamayo_server.py (how bf16 fits next to CARLA). In short:
#   * the leaderboard runs in TRITRACK_PYTHON (zhiyuan_b2d, py3.10, has carla);
#     the model runs in a child server under ALPAMAYO_PYTHON (py3.12, torch 2.8);
#   * the server is started BEFORE CARLA (TRITRACK_PRELOAD_AGENT=1) so the
#     weights claim their VRAM first, and lives for the whole run;
#   * the run is wrapped in tools/mem_guard.sh (ALPAMAYO_MEM_MAX) -- the server
#     is a child of the evaluator, so the cap covers it and CARLA.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRITRACK_ROOT="$(dirname "$HERE")"

source "$TRITRACK_ROOT/tools/load_env.sh"
_tritrack_load_env "${TRITRACK_ENV_FILE:-$TRITRACK_ROOT/tritrack.env}"

_missing() {
    echo "error: $1 is not set." >&2
    echo "  Set it in ${TRITRACK_ENV_FILE:-$TRITRACK_ROOT/tritrack.env} (ALPAMAYO_* block)." >&2
    exit 1
}
[[ -n "${ALPAMAYO_ROOT:-}" ]] || _missing ALPAMAYO_ROOT
[[ -n "${ALPAMAYO_CKPT:-}" ]] || _missing ALPAMAYO_CKPT
[[ -n "${ALPAMAYO_PYTHON:-}" ]] || _missing ALPAMAYO_PYTHON
if [[ ! -f "$ALPAMAYO_CKPT/model.safetensors.index.json" ]]; then
    echo "error: no bf16 checkpoint at ALPAMAYO_CKPT=$ALPAMAYO_CKPT (drive not mounted?)" >&2
    exit 1
fi
export ALPAMAYO_ROOT ALPAMAYO_CKPT ALPAMAYO_PYTHON
export TRITRACK_PRELOAD_AGENT=1

ROUTES=${ROUTES:-${TRITRACK_ROOT}/routes/cs3_devtest.xml}
caller_set_routes=0
RUN_ID=alpamayo
for ((i = 1; i <= $#; i++)); do
    case "${!i}" in
        --routes)   j=$((i + 1)); [[ $j -le $# ]] && { ROUTES="${!j}"; caller_set_routes=1; } ;;
        --routes=*) ROUTES="${!i#--routes=}"; caller_set_routes=1 ;;
        --run-id)   j=$((i + 1)); [[ $j -le $# ]] && RUN_ID="${!j}" ;;
        --run-id=*) RUN_ID="${!i#--run-id=}" ;;
    esac
done

export ALPAMAYO_VIDEO=${ALPAMAYO_VIDEO:-1}
export ALPAMAYO_VIDEO_DIR=${ALPAMAYO_VIDEO_DIR:-${TRITRACK_ROOT}/results/video/${RUN_ID}}
export ALPAMAYO_LOG_DIR=${ALPAMAYO_LOG_DIR:-${TRITRACK_ROOT}/results/alpamayo_log/${RUN_ID}}
export ALPAMAYO_INFER_EVERY=${ALPAMAYO_INFER_EVERY:-2}

# Host RAM: the bf16 checkpoint is read into host memory before it moves to the
# GPU (~21 GiB), plus ~8.6 GiB of pinned swap copies, plus CARLA and the evaluator.
ALPAMAYO_MEM_MAX=${ALPAMAYO_MEM_MAX:-64G}

ROUTES_ARG=(--routes "${ROUTES}")
[[ $caller_set_routes -eq 1 ]] && ROUTES_ARG=()

echo "[tritrack] Alpamayo 1.5 bf16 cameras=${ALPAMAYO_CAMERAS:-front} infer_every=${ALPAMAYO_INFER_EVERY} nav=${ALPAMAYO_NAV:-1} mem_max=${ALPAMAYO_MEM_MAX}"
echo "[tritrack]   code   : ${ALPAMAYO_ROOT}"
echo "[tritrack]   weights: ${ALPAMAYO_CKPT}"

exec "${TRITRACK_ROOT}/tools/mem_guard.sh" \
    --mem "${ALPAMAYO_MEM_MAX}" --name alpamayo-eval -- \
    "${TRITRACK_ROOT}/run_eval.sh" \
    --agent "${HERE}/alpamayo_agent.py" \
    --agent-config "${ALPAMAYO_CKPT}" \
    "${ROUTES_ARG[@]}" \
    "$@"
