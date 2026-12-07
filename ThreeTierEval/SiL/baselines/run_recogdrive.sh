#!/bin/bash
# Evaluate ReCogDrive (xiaomi-research/recogdrive, 8B VLM + DiffGRPO planner)
# on the digital twin.
#
#   baselines/run_recogdrive.sh                                   # devtest route
#   baselines/run_recogdrive.sh --routes routes/cs3_bench100.xml --routes-subset 1 --run-id rcd_r1
#
# Everything is forwarded to run_eval.sh (--repetitions / --port / --record /
# --resume all work). See baselines/recogdrive_agent.py for what is upstream
# and what is ours. In short:
#   * interpreter: the `recogdrive` conda env (clone of `simlingo`: py3.10,
#     torch 2.7 cu128, transformers 4.46.3, flash-attn; + diffusers, decord);
#   * checkpoints: owl10/ReCogDrive-VLM-8B + owl10/ReCogDrive-8B-RL, i.e. the
#     NAVSIM-trained release -- upstream's Bench2Drive-finetuned model is not
#     public, so this is a zero-shot sim transfer, not a reproduction of the
#     paper's 71.36 DS;
#   * the run is wrapped in tools/mem_guard.sh (RECOGDRIVE_MEM_MAX).

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRITRACK_ROOT="$(dirname "$HERE")"

# Captured before tritrack.env is loaded: that file sets TRITRACK_PYTHON to the
# zhiyuan_b2d interpreter, which has no torch. See run_orion.sh.
_caller_tritrack_python=${TRITRACK_PYTHON:-}

source "$TRITRACK_ROOT/tools/load_env.sh"
_tritrack_load_env "${TRITRACK_ENV_FILE:-$TRITRACK_ROOT/tritrack.env}"

_missing() {
    echo "error: $1 is not set." >&2
    echo "  Set it in ${TRITRACK_ENV_FILE:-$TRITRACK_ROOT/tritrack.env} (RECOGDRIVE_* block)." >&2
    exit 1
}
[[ -n "${RECOGDRIVE_ROOT:-}" ]] || _missing RECOGDRIVE_ROOT
[[ -n "${RECOGDRIVE_PYTHON:-}" ]] || _missing RECOGDRIVE_PYTHON

RECOGDRIVE_VLM=${RECOGDRIVE_VLM:-${RECOGDRIVE_ROOT}/ckpts/ReCogDrive-VLM-8B}
RECOGDRIVE_CKPT=${RECOGDRIVE_CKPT:-${RECOGDRIVE_ROOT}/ckpts/ReCogDrive-8B-RL/ReCogDrive_Diffusion_Planner_8B_RL.ckpt}
for f in "$RECOGDRIVE_VLM/config.json" "$RECOGDRIVE_CKPT"; do
    if [[ ! -f "$f" ]]; then
        echo "error: missing $f" >&2
        echo "  run \$RECOGDRIVE_ROOT/ckpts/download.sh (under tools/mem_guard.sh)" >&2
        exit 1
    fi
done
export RECOGDRIVE_ROOT RECOGDRIVE_VLM RECOGDRIVE_CKPT
export TRITRACK_PYTHON=${_caller_tritrack_python:-$RECOGDRIVE_PYTHON}
# ~/.local site-packages on this box would shadow the env's transformers/torch.
export PYTHONNOUSERSITE=1

ROUTES=${ROUTES:-${TRITRACK_ROOT}/routes/cs3_devtest.xml}
caller_set_routes=0
RUN_ID=recogdrive
for ((i = 1; i <= $#; i++)); do
    case "${!i}" in
        --routes)   j=$((i + 1)); [[ $j -le $# ]] && { ROUTES="${!j}"; caller_set_routes=1; } ;;
        --routes=*) ROUTES="${!i#--routes=}"; caller_set_routes=1 ;;
        --run-id)   j=$((i + 1)); [[ $j -le $# ]] && RUN_ID="${!j}" ;;
        --run-id=*) RUN_ID="${!i#--run-id=}" ;;
    esac
done

export RECOGDRIVE_VIDEO=${RECOGDRIVE_VIDEO:-1}
export RECOGDRIVE_VIDEO_DIR=${RECOGDRIVE_VIDEO_DIR:-${TRITRACK_ROOT}/results/video/${RUN_ID}}
export RECOGDRIVE_LOG_DIR=${RECOGDRIVE_LOG_DIR:-${TRITRACK_ROOT}/results/recogdrive_log/${RUN_ID}}
export RECOGDRIVE_INFER_EVERY=${RECOGDRIVE_INFER_EVERY:-2}
# NAVSIM-style command from the route's shape (see recogdrive_agent.py).
# "roadoption" reproduces the first, superseded bench100 run.
export RECOGDRIVE_CMD_MODE=${RECOGDRIVE_CMD_MODE:-geometry}

RECOGDRIVE_MEM_MAX=${RECOGDRIVE_MEM_MAX:-32G}

ROUTES_ARG=(--routes "${ROUTES}")
[[ $caller_set_routes -eq 1 ]] && ROUTES_ARG=()

echo "[tritrack] ReCogDrive infer_every=${RECOGDRIVE_INFER_EVERY} cmd_mode=${RECOGDRIVE_CMD_MODE} mem_max=${RECOGDRIVE_MEM_MAX}"
echo "[tritrack]   vlm    : ${RECOGDRIVE_VLM}"
echo "[tritrack]   planner: ${RECOGDRIVE_CKPT}"

exec "${TRITRACK_ROOT}/tools/mem_guard.sh" \
    --mem "${RECOGDRIVE_MEM_MAX}" --name recogdrive-eval -- \
    "${TRITRACK_ROOT}/run_eval.sh" \
    --agent "${HERE}/recogdrive_agent.py" \
    --agent-config "${RECOGDRIVE_CKPT}" \
    "${ROUTES_ARG[@]}" \
    "$@"
