#!/bin/bash
# Unattended ReCogDrive run over routes/cs3_bench100.xml: chunked, resumable,
# with a wedge killer. This is the "launcher/killer/resume harness" CLAUDE.md
# says a multi-day run needs.
#
#   baselines/run_recogdrive_bench100.sh                    # run id recogdrive8b_geo2_bench100
#   RUN_ID=rcd_try2 baselines/run_recogdrive_bench100.sh
#   CHUNKS="1-3,5-25" baselines/run_recogdrive_bench100.sh   # one chunk only
#
# Re-running the same command is always safe: finished chunks are skipped and a
# partial chunk continues with --resume.
#
# What it does
#   * Routes 0 and 4 are skipped (documented known-bad: route 0 is an NPC
#     roundabout deadlock, route 4 wedges the simulator — RUNNING_EVALS.md
#     "Known bad routes"), and so is route 53, whose ConstructionObstacle_2
#     blows the evaluator past 8 GB RSS within seconds (reproduced 2026-09-23
#     and 09-26 under the autopilot) and would trip this run's mem_guard cap.
#     The other 97 are split into 4 chunks, one fresh
#     CARLA server per chunk, because both wedge modes scale with server age.
#   * Each chunk has its own checkpoint results/<RUN_ID>_c<lo>.json. When an
#     attempt exits before the chunk is complete it is restarted with --resume,
#     up to MAX_ATTEMPTS, and gives up early after NO_PROGRESS_LIMIT attempts in
#     a row that finish no new route.
#   * Wedge killer: if the attempt's log is silent for STALL_MIN minutes, the
#     whole mem_guard scope and the CARLA server on this run's port are killed
#     and the attempt counts as failed (then resumed). The evaluator's own
#     --timeout watchdog catches most dead servers; this is the backstop for
#     the "busy but answering nothing" wedge that never trips it.
#
# Knobs (environment): RUN_ID, CHUNKS (space-separated --routes-subset specs),
# PORT, TM_PORT, TIMEOUT, MAX_ATTEMPTS, NO_PROGRESS_LIMIT, STALL_MIN, plus
# every RECOGDRIVE_* key run_recogdrive.sh understands.

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRITRACK_ROOT="$(dirname "$HERE")"
RESULTS="$TRITRACK_ROOT/results"
ROUTES="$TRITRACK_ROOT/routes/cs3_bench100.xml"

# recogdrive8b_bench100 (2026-10-05, 16 routes) used the superseded
# RoadOption command mapping and was stopped, as was recogdrive8b_geo_bench100
# (geometry rule v1, flickered on S-bends); this id is the heading-10deg run.
RUN_ID=${RUN_ID:-recogdrive8b_geo2_bench100}
CHUNKS=${CHUNKS:-"1-3,5-25 26-52 54-75 76-99"}
PORT=${PORT:-2500}
TM_PORT=${TM_PORT:-8000}
TIMEOUT=${TIMEOUT:-180}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-8}
NO_PROGRESS_LIMIT=${NO_PROGRESS_LIMIT:-3}
STALL_MIN=${STALL_MIN:-45}

# Interpreters come from tritrack.env, read in a subshell: exporting
# TRITRACK_PYTHON here would make run_recogdrive.sh pick up the zhiyuan_b2d
# interpreter (no torch) instead of RECOGDRIVE_PYTHON.
_envget() { (source "$TRITRACK_ROOT/tools/load_env.sh"
             _tritrack_load_env "${TRITRACK_ENV_FILE:-$TRITRACK_ROOT/tritrack.env}" > /dev/null 2>&1
             echo "${!1:-}"); }
PY=$(_envget TRITRACK_PYTHON); [[ -x "$PY" ]] || PY=python3       # json + tritrack.report

log() { echo "[bench100 $(date '+%F %T')] $*" | tee -a "$RESULTS/${RUN_ID}.driver.log"; }

# "<done> <total>" from a checkpoint, or "0 0" if there is none yet.
progress() {
    "$PY" - "$1" <<'PY' 2>/dev/null || echo "0 0"
import json, sys
p = json.load(open(sys.argv[1]))["_checkpoint"]["progress"]
print(p[0], p[1]) if p else print(0, 0)
PY
}

kill_run() {
    local pid=$1
    systemctl --user stop "recogdrive-eval-${pid}.scope" > /dev/null 2>&1 || kill -TERM "$pid" 2> /dev/null
    # A killed scope is left "failed", which turns the user manager "degraded".
    # mem_guard copes with that now, but don't let failed units pile up.
    systemctl --user reset-failed "recogdrive-eval-${pid}.scope" > /dev/null 2>&1 || true
    sleep 5
    # Only the server on THIS run's port: other users' CARLA instances share the box.
    pkill -f "CarlaUE4-Linux-Shipping.*carla-rpc-port=${PORT}( |$)" 2> /dev/null || true
    sleep 5
}

mkdir -p "$RESULTS"
log "start run_id=$RUN_ID chunks='$CHUNKS' port=$PORT tm=$TM_PORT"

for subset in $CHUNKS; do
    lo=${subset%%[-,]*}
    cid="${RUN_ID}_c${lo}"
    ckpt="$RESULTS/${cid}.json"
    stalls=0
    for ((attempt = 1; attempt <= MAX_ATTEMPTS; attempt++)); do
        read -r done_before total <<< "$(progress "$ckpt")"
        if [[ $total -gt 0 && $done_before -ge $total ]]; then
            log "$cid complete ($done_before/$total)"; break
        fi
        resume=(); [[ -f "$ckpt" ]] && resume=(--resume)
        # Keep each attempt's log: a resumed run otherwise truncates the evidence.
        alog="$RESULTS/${cid}.a${attempt}.log"
        log "$cid attempt $attempt subset=$subset progress=$done_before/$total ${resume[*]:-} -> $alog"

        "$HERE/run_recogdrive.sh" \
            --routes "$ROUTES" --routes-subset "$subset" --run-id "$cid" \
            --port "$PORT" --traffic-manager-port "$TM_PORT" --timeout "$TIMEOUT" \
            "${resume[@]}" > "$alog" 2>&1 &
        pid=$!

        # Wedge watch: log silence for STALL_MIN minutes. The model preload at
        # the start is covered as long as STALL_MIN exceeds it (a few minutes).
        killed=0
        while kill -0 "$pid" 2> /dev/null; do
            sleep 60
            age=$(( $(date +%s) - $(stat -c %Y "$alog" 2> /dev/null || date +%s) ))
            if (( age > STALL_MIN * 60 )); then
                log "$cid attempt $attempt: log silent ${age}s > ${STALL_MIN}m -> killing (wedge)"
                kill_run "$pid"; killed=1; break
            fi
        done
        wait "$pid" 2> /dev/null; rc=$?

        read -r done_after total <<< "$(progress "$ckpt")"
        log "$cid attempt $attempt exited rc=$rc killed=$killed progress=$done_after/$total"
        # Make sure no server outlives the attempt before the next one binds the port.
        pkill -f "CarlaUE4-Linux-Shipping.*carla-rpc-port=${PORT}( |$)" 2> /dev/null || true

        if [[ $total -gt 0 && $done_after -ge $total ]]; then
            log "$cid complete"; break
        fi
        if [[ $done_after -le $done_before ]]; then
            stalls=$((stalls + 1))
            if (( stalls >= NO_PROGRESS_LIMIT )); then
                log "$cid: $stalls attempts without a finished route — giving up on this chunk"
                break
            fi
        else
            stalls=0
        fi
        sleep 20
    done
done

log "all chunks attempted. Report:"
(cd "$TRITRACK_ROOT" && "$PY" -m tritrack.report "$RESULTS/${RUN_ID}"_c*.json) 2>&1 | tee -a "$RESULTS/${RUN_ID}.driver.log" || true
