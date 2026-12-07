#!/bin/bash
# Unattended SimLingo run over routes/cs3_bench100.xml: chunked, resumable,
# with a wedge killer. Same harness as run_orion_bench100.sh /
# run_recogdrive_bench100.sh, for the SimLingo baseline.
#
#   nohup baselines/run_simlingo_bench100.sh > /dev/null 2>&1 &   # run id simlingo_bench100_cs3v2
#   CHUNKS="5-24" baselines/run_simlingo_bench100.sh                # one chunk only
#
# Re-running the same command is always safe: finished chunks are skipped and a
# partial chunk continues with --resume.
#
# What it does
#   * All 100 routes, on the map/route state of 2026-10-08 (signals 161/162
#     STOP, routes 0-32 re-placed, edge bushes on). None of the 2026-09
#     simlingo_r* records are poolable with this run.
#   * Routes with a documented history -- 0 (NPC roundabout deadlock), 4
#     (simulator wedge), 53 (ConstructionObstacle_2 RSS blow-up) -- each get a
#     chunk of their own, so if one wedges or crashes repeatedly it is given up
#     on alone instead of taking its 20 neighbours down with it. The cost is one
#     extra ~1 min checkpoint load per isolated route.
#   * Each chunk has its own checkpoint results/<RUN_ID>_c<lo>.json and one
#     fresh CARLA server (both wedge modes scale with server age). An attempt
#     that exits early is restarted with --resume, up to MAX_ATTEMPTS, and the
#     chunk is given up after NO_PROGRESS_LIMIT attempts that finish no route.
#   * Wedge killer: if the attempt's log is silent for STALL_MIN minutes, the
#     mem_guard scope and the CARLA server on this run's port are killed and the
#     attempt is resumed. SimLingo logs every tick (~0.8 s), so silence is
#     unambiguous.
#   * Everything runs under tools/mem_guard.sh (SIMLINGO_MEM_MAX), which caps
#     the evaluator AND the CARLA server it launches.
#   * CARLA at default (Epic) quality, as every earlier SimLingo run was.
#
# Knobs (environment): RUN_ID, CHUNKS (space-separated --routes-subset specs),
# PORT, TM_PORT, TIMEOUT, MAX_ATTEMPTS, NO_PROGRESS_LIMIT, STALL_MIN,
# SIMLINGO_MEM_MAX, GPU_NEED_MIB, plus every SIMLINGO_* key run_simlingo.sh
# understands.

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRITRACK_ROOT="$(dirname "$HERE")"
RESULTS="$TRITRACK_ROOT/results"
ROUTES="$TRITRACK_ROOT/routes/cs3_bench100.xml"

RUN_ID=${RUN_ID:-simlingo_bench100_cs3v2}
CHUNKS=${CHUNKS:-"0 1-3 4 5-24 25-52 53 54-76 77-99"}
PORT=${PORT:-2500}
TM_PORT=${TM_PORT:-8000}
TIMEOUT=${TIMEOUT:-180}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-8}
NO_PROGRESS_LIMIT=${NO_PROGRESS_LIMIT:-3}
STALL_MIN=${STALL_MIN:-30}
SIMLINGO_MEM_MAX=${SIMLINGO_MEM_MAX:-48G}
GPU_NEED_MIB=${GPU_NEED_MIB:-12000}     # SimLingo ~4 GiB + CARLA ~7 GiB at Epic

# Optional override of SIMLINGO_CKPT (e.g. a local-disk copy of the checkpoint);
# otherwise the value in tritrack.env is used.
[[ -n "${SIMLINGO_CKPT:-}" ]] && export SIMLINGO_CKPT

# Interpreters come from tritrack.env, read in a subshell: exporting
# TRITRACK_PYTHON here would make run_simlingo.sh pick up the zhiyuan_b2d
# interpreter (no torch) instead of SIMLINGO_PYTHON.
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

gpu_free_mib() {
    local total used
    total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    [[ -n "$total" && -n "$used" ]] && echo $((total - used)) || echo 0
}

# Block (not retry) while someone else holds the card: an OOM fails fast and
# would burn every attempt in minutes. See run_orion_bench100.sh / 2026-09-21.
wait_for_gpu() {
    local free waited=0
    while free=$(gpu_free_mib); (( free < GPU_NEED_MIB )); do
        (( waited % 600 == 0 )) && log "waiting for GPU: ${free} MiB free, need ${GPU_NEED_MIB}"
        sleep 60; waited=$((waited + 60))
    done
}

kill_run() {
    local pid=$1
    systemctl --user stop "simlingo-eval-${pid}.scope" > /dev/null 2>&1 || kill -TERM "$pid" 2> /dev/null
    systemctl --user reset-failed "simlingo-eval-${pid}.scope" > /dev/null 2>&1 || true
    sleep 5
    # Only the server on THIS run's port: other users' CARLA instances share the box.
    pkill -f "CarlaUE4-Linux-Shipping.*carla-rpc-port=${PORT}( |$)" 2> /dev/null || true
    sleep 5
}

mkdir -p "$RESULTS"
log "start run_id=$RUN_ID chunks='$CHUNKS' port=$PORT tm=$TM_PORT mem_max=$SIMLINGO_MEM_MAX ckpt=$SIMLINGO_CKPT"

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
        # Numbered past any existing log, since $attempt restarts at 1 every
        # time the driver is re-run (that overwrote c77.a1.log on 2026-10-28).
        n=1; while [[ -e "$RESULTS/${cid}.a${n}.log" ]]; do n=$((n + 1)); done
        alog="$RESULTS/${cid}.a${n}.log"
        wait_for_gpu
        log "$cid attempt $attempt subset=$subset progress=$done_before/$total ${resume[*]:-} -> $alog"

        "$TRITRACK_ROOT/tools/mem_guard.sh" --mem "$SIMLINGO_MEM_MAX" --name simlingo-eval -- \
            "$HERE/run_simlingo.sh" \
            --routes "$ROUTES" --routes-subset "$subset" --run-id "$cid" \
            --port "$PORT" --traffic-manager-port "$TM_PORT" --timeout "$TIMEOUT" \
            "${resume[@]}" > "$alog" 2>&1 &
        pid=$!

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
