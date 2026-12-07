#!/bin/bash
# Evaluate the ORION VLA (xiaomi-mlab/Orion) on the digital twin.
#
#   baselines/run_orion.sh                                      # devtest route
#   baselines/run_orion.sh --routes routes/cs3_bench100.xml --run-id orion_bench100
#   baselines/run_orion.sh --routes-subset 0 --run-id orion_r0
#
# Everything is forwarded to run_eval.sh (and from there to the evaluator), so
# --repetitions / --port / --record / --resume all work as usual.
#
# This differs from a normal run_eval.sh invocation in five ways:
#   * the interpreter is the `tritrack_orion` conda env, not zhiyuan_b2d — the
#     model needs python 3.8 / torch 2.4.1+cu118 / ORION's mmcv fork, and the
#     agent is imported in-process;
#   * --agent is the shim in baselines/orion_agent.py, not ORION's own
#     team_code/orion_b2d_agent.py (see that file's docstring for why);
#   * --agent-config is "<config>+<checkpoint>", which is how ORION's agent
#     expects to be told both (it splits on '+');
#   * SAVE_PATH and IS_BENCH2DRIVE are exported, and both are load-bearing
#     rather than cosmetic — see below;
#   * the whole run is wrapped in tools/mem_guard.sh.
#
# Why the memory guard is not optional here. Loading ORION means a 38 GB
# checkpoint read to host RAM on top of a model whose weights are already
# resident — a peak in the tens of GB before anything drives. An unbounded
# build on this box hard-froze it once already (2026-09-18; see
# tools/mem_guard.sh for the post-mortem), and a frozen workstation takes out
# every other user's run too. The cap makes an over-allocation kill *this* run
# instead. Raise it with ORION_MEM_MAX if a run is killed at 137.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRITRACK_ROOT="$(dirname "$HERE")"

# ORION_ROOT / ORION_CKPT / ORION_PYTHON come from tritrack.env. They have no
# built-in default: the model tree does not travel with this repo, so a
# baked-in path would just fail later and less clearly on any other machine.
# Captured BEFORE tritrack.env is loaded, for the same reason run_simlingo.sh
# does it — that file sets TRITRACK_PYTHON to the zhiyuan_b2d interpreter and
# _tritrack_load_env exports it, so a plain ${TRITRACK_PYTHON:-$ORION_PYTHON}
# would silently keep zhiyuan_b2d and run the model in an env with no torch.
_caller_tritrack_python=${TRITRACK_PYTHON:-}

source "$TRITRACK_ROOT/tools/load_env.sh"
_tritrack_load_env "${TRITRACK_ENV_FILE:-$TRITRACK_ROOT/tritrack.env}"

_missing() {
    echo "error: $1 is not set." >&2
    echo "  ORION is an optional baseline and is not part of the repo." >&2
    echo "  Set $1 in ${TRITRACK_ENV_FILE:-$TRITRACK_ROOT/tritrack.env} —" >&2
    echo "  see tritrack.env.example for all four ORION_* keys." >&2
    exit 1
}

[[ -n "${ORION_ROOT:-}" ]] || _missing ORION_ROOT
# Orion.pth (38 GB), from huggingface.co/poleyzdk/Orion. The same repo also
# supplies ckpts/pretrain_qformer/, which the config loads by relative path.
[[ -n "${ORION_CKPT:-}" ]] || _missing ORION_CKPT
[[ -n "${ORION_PYTHON:-}" ]] || _missing ORION_PYTHON

# The closed-loop agent config. Note this is NOT interchangeable with
# orion_stage3_fp16.py: that file has no `inference_only_pipeline`, which the
# agent requires. FP16 is selected via ORION_PRECISION instead, which the shim
# applies to whichever config is named here.
ORION_CONFIG=${ORION_CONFIG:-${ORION_ROOT}/adzoo/orion/configs/orion_stage3_agent.py}

export ORION_ROOT ORION_CKPT ORION_CONFIG
export TRITRACK_PYTHON=${_caller_tritrack_python:-$ORION_PYTHON}

if [[ ! -f "$ORION_CKPT" ]]; then
    echo "error: ORION checkpoint not found: $ORION_CKPT" >&2
    echo "  hf download poleyzdk/Orion --local-dir \$ORION_ROOT/ckpts" >&2
    exit 1
fi
if [[ ! -f "$ORION_CONFIG" ]]; then
    echo "error: ORION config not found: $ORION_CONFIG" >&2
    exit 1
fi
# The LLM weights the config reaches for by relative path. Checked here because
# the failure is otherwise a from_pretrained traceback several minutes into a
# run, long after CARLA has started.
if [[ ! -f "${ORION_ROOT}/ckpts/pretrain_qformer/config.json" ]]; then
    echo "error: ${ORION_ROOT}/ckpts/pretrain_qformer/ is missing or incomplete." >&2
    echo "  adzoo/orion/configs/orion_stage3_agent.py:162 loads the LLM from" >&2
    echo "  that relative path; it ships in the same HF repo as Orion.pth." >&2
    exit 1
fi

# agent_simlingo-style: the agent names its debug directory from $ROUTES, so a
# --routes in "$@" has to reach the environment as well as the evaluator.
ROUTES=${ROUTES:-${TRITRACK_ROOT}/routes/cs3_devtest.xml}
caller_set_routes=0
RUN_ID=orion
for ((i = 1; i <= $#; i++)); do
    case "${!i}" in
        --routes)   j=$((i + 1)); [[ $j -le $# ]] && { ROUTES="${!j}"; caller_set_routes=1; } ;;
        --routes=*) ROUTES="${!i#--routes=}"; caller_set_routes=1 ;;
        --run-id)   j=$((i + 1)); [[ $j -le $# ]] && RUN_ID="${!j}" ;;
        --run-id=*) RUN_ID="${!i#--run-id=}" ;;
    esac
done
export ROUTES

# Front-camera video, filmed from the CAM_FRONT array the policy already gets —
# NOT from a second camera. tools/record_run.py attaches its own 1280x720 chase
# camera as an 8th sensor, and this run peaks with ~1 GiB of VRAM to spare, so
# rendering the same view twice is what would tip it into an OOM. The shim pipes
# frames straight to ffmpeg, so nothing but the finished mp4 touches the disk.
# ORION_VIDEO=0 turns it off.
export ORION_VIDEO=${ORION_VIDEO:-1}
export ORION_VIDEO_DIR=${ORION_VIDEO_DIR:-${TRITRACK_ROOT}/results/video/${RUN_ID}}

# BOTH of these are load-bearing, and they are read by different processes.
#
#   IS_BENCH2DRIVE  ORION's agent only adds its top-down `bev` camera when this
#                   is set, but tick() reads input_data['bev'] unconditionally —
#                   unset, every run dies with KeyError: 'bev' on tick 1.
#   SAVE_PATH       the *leaderboard* keys its sensor-extrinsics limit off this
#                   (agent_wrapper.py:24-28): set -> 100 m allowed, unset -> 3 m.
#                   ORION's bev camera sits at z=50 m, so unset it fails sensor
#                   validation. That check runs at leaderboard import time,
#                   which is why this has to be exported here and cannot be set
#                   from inside the agent shim.
export IS_BENCH2DRIVE=1
export SAVE_PATH=${SAVE_PATH:-${ORION_ROOT}/eval_results/tritrack/viz}

# 24 GB of VRAM on this box, shared with the CARLA server; upstream's agent
# config ships fp32_infer=True and its README asks >32 GB for FP32.
export ORION_PRECISION=${ORION_PRECISION:-fp16}

# See the header. 96G leaves ~29 GB of this box's 125 GB for everything else.
ORION_MEM_MAX=${ORION_MEM_MAX:-96G}

# Only supply --routes when the caller did not; passing it twice works (argparse
# keeps the last) but reads as a bug in the process list.
ROUTES_ARG=(--routes "${ROUTES}")
[[ $caller_set_routes -eq 1 ]] && ROUTES_ARG=()

exec "${TRITRACK_ROOT}/tools/mem_guard.sh" \
    --mem "${ORION_MEM_MAX}" --name orion-eval -- \
    "${TRITRACK_ROOT}/run_eval.sh" \
    --agent "${HERE}/orion_agent.py" \
    --agent-config "${ORION_CONFIG}+${ORION_CKPT}" \
    "${ROUTES_ARG[@]}" \
    "$@"
