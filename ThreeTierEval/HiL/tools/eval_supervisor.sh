#!/bin/bash
# Keep a long HiL eval going across evaluator / CARLA crashes.
#
#   EVAL_SCRIPT=baselines/run_<model>_ros.sh tools/eval_supervisor.sh <run-id> [target-runs]
#
# CARLA 0.9.15 under the asynchronous ROS rig crashes now and then (evaluator
# OOM after ~200 runs; "trying to operate on a destroyed actor" -> SIGABRT;
# UE4 "Pure virtual function called"). The leaderboard checkpoints after every
# route and --resume skips what is done, so this loop relaunches $EVAL_SCRIPT
# with --resume until results/<run-id>.json holds target-runs records
# (default 100 = cs3_bench100 x 1 repetition). Each relaunch costs CARLA's
# start-up plus the model's load on the Orin.
#
# Environment:
#   EVAL_SCRIPT       launcher to restart (default baselines/run_simlingo_ros.sh)
#   EVAL_EXTRA_ARGS   appended to every launch (word-split), e.g. Orin key:=value args
#   MAX_RESTARTS      give up after this many launches (default 40)
#   MAX_STUCK         give up after this many launches in a row with no new route (default 4)
#
# Progress: results/<run-id>_supervisor.log, one results/<run-id>_attemptN.log per launch.

set -u
RUN_ID="${1:?usage: eval_supervisor.sh <run-id> [target-runs]}"
TARGET="${2:-100}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Relative to the repo root, so the usage line above stays copy-pasteable.
EVAL_SCRIPT="${EVAL_SCRIPT:-baselines/run_simlingo_ros.sh}"
[[ "$EVAL_SCRIPT" == /* ]] || EVAL_SCRIPT="$ROOT/$EVAL_SCRIPT"
if [[ ! -x "$EVAL_SCRIPT" ]]; then
    echo "error: EVAL_SCRIPT is not an executable launcher: $EVAL_SCRIPT" >&2
    exit 1
fi
JSON="$ROOT/results/${RUN_ID}.json"
SUP_LOG="$ROOT/results/${RUN_ID}_supervisor.log"
MAX_RESTARTS="${MAX_RESTARTS:-40}"
# Launches in a row with zero progress before giving up (see below).
MAX_STUCK="${MAX_STUCK:-4}"

say() { echo "[supervisor $(date +%H:%M:%S)] $*" | tee -a "$SUP_LOG"; }

done_runs() {
    python3 - "$JSON" <<'PY' 2>/dev/null || echo 0
import json,sys
try: print(len(json.load(open(sys.argv[1]))["_checkpoint"]["records"]))
except Exception: print(0)
PY
}

# Bridges are orphaned whenever the evaluator aborts, because the abort skips
# ROSLauncher.terminate().  A survivor publishes on the same topics as the next
# run's bridge and the ego follows whichever message landed last -- an eval that
# looks plausible and is not.  Matched on /proc/<pid>/exe being a python, never
# on the command line alone: a shell whose arguments merely mention the bridge
# matches too, and killing that by process group takes this script with it.
kill_orphan_bridges() {
    local p exe n=0
    for p in $(pgrep -f "[c]arla_ros_bridge" 2>/dev/null || true); do
        [[ "$p" == "$$" ]] && continue
        exe=$(readlink -f "/proc/$p/exe" 2>/dev/null) || continue
        [[ "$exe" == *python* ]] || continue
        kill -TERM "$p" 2>/dev/null && n=$((n+1))
    done
    (( n )) && { sleep 4; for p in $(pgrep -f "[c]arla_ros_bridge" 2>/dev/null || true); do
        [[ "$p" == "$$" ]] && continue; kill -KILL "$p" 2>/dev/null; done; }
    (( n )) && say "cleared $n orphaned bridge process(es)"
    return 0
}

say "watching $RUN_ID, target $TARGET runs (currently $(done_runs))"
say "launcher: $EVAL_SCRIPT"

restarts=0
stuck=0
while :; do
    n=$(done_runs)
    if (( n >= TARGET )); then
        say "COMPLETE: $n/$TARGET runs"; exit 0
    fi
    if (( restarts >= MAX_RESTARTS )); then
        say "giving up after $restarts restarts at $n/$TARGET runs"; exit 1
    fi

    kill_orphan_bridges
    resume_flag=()
    (( n > 0 )) && resume_flag=(--resume)

    say "launch #$((restarts+1)) from $n/$TARGET"
    "$EVAL_SCRIPT" --run-id "$RUN_ID" --timeout 180 \
        "${resume_flag[@]}" ${EVAL_EXTRA_ARGS:-} \
        >> "$ROOT/results/${RUN_ID}_attempt$((restarts+1)).log" 2>&1 &
    child=$!
    wait "$child"; rc=$?

    after=$(done_runs)
    say "launch #$((restarts+1)) exited rc=$rc at $after/$TARGET runs (+$((after-n)))"

    if (( after >= TARGET )); then say "COMPLETE: $after/$TARGET runs"; exit 0; fi
    if (( after == n )); then
        stuck=$((stuck+1))
        blocker=$(grep -aoE "Preparing RouteScenario_[0-9]+ \(repetition [0-9]+\)" \
                  "$ROOT/results/${RUN_ID}_attempt$((restarts+1)).log" 2>/dev/null | tail -1)
        say "WARNING: no progress (attempt $stuck in a row). Last route started: ${blocker:-unknown}"
        if (( stuck >= MAX_STUCK )); then
            say "STUCK: $stuck attempts with zero progress at $after/$TARGET."
            say "  Blocking route: ${blocker:-unknown}"
            say "  Fix it, or skip past it with --routes-subset and rerun."
            exit 2
        fi
        sleep 30
    else
        stuck=0
    fi
    restarts=$((restarts+1))
    sleep 10
done
