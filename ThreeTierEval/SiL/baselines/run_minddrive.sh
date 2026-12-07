#!/bin/bash
# Evaluate MindDrive (xiaomi-mlab/MindDrive) on the digital twin.
#
#   baselines/run_minddrive.sh --routes routes/cs3_bench100.xml --routes-subset 0 --run-id md_r0
#
# Everything is forwarded to run_eval.sh. Mirrors baselines/run_orion.sh — see
# that file for why SAVE_PATH / IS_BENCH2DRIVE are exported here and why the
# run is wrapped in tools/mem_guard.sh. Differences from ORION:
#   * env `tritrack_minddrive` (a clone of tritrack_orion with MindDrive's
#     transformers==4.45.2 pin, plus lyft_dataset_sdk / stable_baselines3 /
#     gym / h5py, which MindDrive's mmcv imports unconditionally);
#   * upstream fp32 (MindDrive-3B is 14.6 GB at fp32 on the 4090), so CARLA
#     runs at -quality-level=Low by default, as ORION does on this card.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRITRACK_ROOT="$(dirname "$HERE")"

_caller_tritrack_python=${TRITRACK_PYTHON:-}

source "$TRITRACK_ROOT/tools/load_env.sh"
_tritrack_load_env "${TRITRACK_ENV_FILE:-$TRITRACK_ROOT/tritrack.env}"

_missing() {
    echo "error: $1 is not set. Set it in ${TRITRACK_ENV_FILE:-$TRITRACK_ROOT/tritrack.env};" >&2
    echo "  see tritrack.env.example for the MINDDRIVE_* keys." >&2
    exit 1
}

[[ -n "${MINDDRIVE_ROOT:-}" ]] || _missing MINDDRIVE_ROOT
[[ -n "${MINDDRIVE_CKPT:-}" ]] || _missing MINDDRIVE_CKPT
[[ -n "${MINDDRIVE_PYTHON:-}" ]] || _missing MINDDRIVE_PYTHON

MINDDRIVE_CONFIG=${MINDDRIVE_CONFIG:-${MINDDRIVE_ROOT}/adzoo/minddrive/configs/minddrive_qwen25_3B_infer.py}

export MINDDRIVE_ROOT MINDDRIVE_CKPT MINDDRIVE_CONFIG
export TRITRACK_PYTHON=${_caller_tritrack_python:-$MINDDRIVE_PYTHON}

[[ -f "$MINDDRIVE_CKPT" ]] || { echo "error: MindDrive checkpoint not found: $MINDDRIVE_CKPT" >&2; exit 1; }
[[ -f "$MINDDRIVE_CONFIG" ]] || { echo "error: MindDrive config not found: $MINDDRIVE_CONFIG" >&2; exit 1; }
# The config loads the LLM from ./Bench2DriveZoo/ckpts/<llm> relative to the
# repo root; failing here beats a from_pretrained traceback after CARLA is up.
_llm=$(grep -oP "^llm_path\s*=\s*'\./\K[^']+" "$MINDDRIVE_CONFIG")
if [[ ! -f "${MINDDRIVE_ROOT}/${_llm}/config.json" ]]; then
    echo "error: ${MINDDRIVE_ROOT}/${_llm} is missing; the config loads its LLM from there." >&2
    echo "  Needs '${MINDDRIVE_ROOT}/Bench2DriveZoo -> .' and ckpts/ links, see tritrack.env.example." >&2
    exit 1
fi

ROUTES=${ROUTES:-${TRITRACK_ROOT}/routes/cs3_devtest.xml}
caller_set_routes=0
RUN_ID=minddrive
for ((i = 1; i <= $#; i++)); do
    case "${!i}" in
        --routes)   j=$((i + 1)); [[ $j -le $# ]] && { ROUTES="${!j}"; caller_set_routes=1; } ;;
        --routes=*) ROUTES="${!i#--routes=}"; caller_set_routes=1 ;;
        --run-id)   j=$((i + 1)); [[ $j -le $# ]] && RUN_ID="${!j}" ;;
        --run-id=*) RUN_ID="${!i#--run-id=}" ;;
    esac
done
export ROUTES

export MINDDRIVE_VIDEO=${MINDDRIVE_VIDEO:-1}
export MINDDRIVE_VIDEO_DIR=${MINDDRIVE_VIDEO_DIR:-${TRITRACK_ROOT}/results/video/${RUN_ID}}

export IS_BENCH2DRIVE=1
export SAVE_PATH=${SAVE_PATH:-${MINDDRIVE_ROOT}/eval_results/tritrack/viz}

export TRITRACK_CARLA_ARGS=${TRITRACK_CARLA_ARGS:-"-RenderOffScreen -quality-level=Low"}

MINDDRIVE_MEM_MAX=${MINDDRIVE_MEM_MAX:-80G}

ROUTES_ARG=(--routes "${ROUTES}")
[[ $caller_set_routes -eq 1 ]] && ROUTES_ARG=()

exec "${TRITRACK_ROOT}/tools/mem_guard.sh" \
    --mem "${MINDDRIVE_MEM_MAX}" --name minddrive-eval -- \
    "${TRITRACK_ROOT}/run_eval.sh" \
    --agent "${HERE}/minddrive_agent.py" \
    --agent-config "${MINDDRIVE_CONFIG}+${MINDDRIVE_CKPT}" \
    "${ROUTES_ARG[@]}" \
    "$@"
