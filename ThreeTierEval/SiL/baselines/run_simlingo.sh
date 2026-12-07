#!/bin/bash
# Evaluate the SimLingo VLA on the digital twin.
#
#   baselines/run_simlingo.sh                                   # devtest route
#   baselines/run_simlingo.sh --routes routes/cs3_routes.xml --run-id simlingo_v1
#   baselines/run_simlingo.sh --routes-subset 0 --run-id simlingo_r0
#   SIMLINGO_FPV_VIDEO=results/video/simlingo_r0 baselines/run_simlingo.sh ...  # FPV + trajectory mp4 per route
#
# Everything is forwarded to run_eval.sh (and from there to the evaluator), so
# --repetitions / --port / --record / --resume all work as usual.
#
# This only differs from a normal run_eval.sh invocation in three ways:
#   * the interpreter is the `simlingo` conda env, not zhiyuan_b2d — the model's
#     dependencies (torch 2.7 / transformers / flash-attn / hydra) live there,
#     and the agent is imported in-process;
#   * --agent is the shim in baselines/simlingo_agent.py, not SimLingo's own
#     team_code/agent_simlingo.py (see that file's docstring for why);
#   * --agent-config is the model checkpoint, and $ROUTES is exported because
#     the agent reads it directly.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRITRACK_ROOT="$(dirname "$HERE")"

# SIMLINGO_ROOT / SIMLINGO_CKPT / SIMLINGO_PYTHON come from tritrack.env. They
# have no built-in default: the model tree does not travel with this repo, so a
# baked-in path would just fail later and less clearly on any other machine.
# Captured BEFORE tritrack.env is loaded. That file sets TRITRACK_PYTHON to the
# zhiyuan_b2d interpreter, and _tritrack_load_env exports it — so a plain
# ${TRITRACK_PYTHON:-$SIMLINGO_PYTHON} below would silently keep zhiyuan_b2d and
# run the model in the env that has no torch. Only a TRITRACK_PYTHON the caller
# exported should win over SIMLINGO_PYTHON here.
_caller_tritrack_python=${TRITRACK_PYTHON:-}

source "$TRITRACK_ROOT/tools/load_env.sh"
_tritrack_load_env "${TRITRACK_ENV_FILE:-$TRITRACK_ROOT/tritrack.env}"

_missing() {
    echo "error: $1 is not set." >&2
    echo "  SimLingo is an optional baseline and is not part of the repo." >&2
    echo "  Set $1 in ${TRITRACK_ENV_FILE:-$TRITRACK_ROOT/tritrack.env} —" >&2
    echo "  see tritrack.env.example for all three SIMLINGO_* keys." >&2
    exit 1
}

[[ -n "${SIMLINGO_ROOT:-}" ]] || _missing SIMLINGO_ROOT
# The checkpoint (2.6 GB) and its sibling ../../../.hydra/config.yaml, pulled
# from huggingface.co/RenzKa/simlingo.
[[ -n "${SIMLINGO_CKPT:-}" ]] || _missing SIMLINGO_CKPT
export SIMLINGO_ROOT SIMLINGO_CKPT

# The model's env, not zhiyuan_b2d: it needs torch 2.7 / transformers /
# flash-attn / hydra, plus the leaderboard's own deps (ephem, tabulate,
# py-trees, shapely, xmlschema, dictor, rdp).
[[ -n "${SIMLINGO_PYTHON:-}" ]] || _missing SIMLINGO_PYTHON
export TRITRACK_PYTHON=${_caller_tritrack_python:-$SIMLINGO_PYTHON}

# agent_simlingo.py reads $ROUTES itself (only to name its debug directory), so
# a --routes in "$@" has to reach the environment as well as the evaluator.
ROUTES=${ROUTES:-${TRITRACK_ROOT}/routes/cs3_devtest.xml}
caller_set_routes=0
for ((i = 1; i <= $#; i++)); do
    case "${!i}" in
        --routes)   j=$((i + 1)); [[ $j -le $# ]] && { ROUTES="${!j}"; caller_set_routes=1; } ;;
        --routes=*) ROUTES="${!i#--routes=}"; caller_set_routes=1 ;;
    esac
done
export ROUTES
export SAVE_PATH=${SAVE_PATH:-${SIMLINGO_ROOT}/eval_results/tritrack/viz/}

if [[ ! -f "$SIMLINGO_CKPT" ]]; then
    echo "error: SimLingo checkpoint not found: $SIMLINGO_CKPT" >&2
    echo "  point SIMLINGO_CKPT at a local copy (huggingface.co/RenzKa/simlingo)" >&2
    exit 1
fi

# Only supply --routes when the caller did not; passing it twice works (argparse
# keeps the last) but reads as a bug in the process list.
ROUTES_ARG=(--routes "${ROUTES}")
[[ $caller_set_routes -eq 1 ]] && ROUTES_ARG=()

exec "${TRITRACK_ROOT}/run_eval.sh" \
    --agent "${HERE}/simlingo_agent.py" \
    --agent-config "${SIMLINGO_CKPT}" \
    "${ROUTES_ARG[@]}" \
    "$@"
