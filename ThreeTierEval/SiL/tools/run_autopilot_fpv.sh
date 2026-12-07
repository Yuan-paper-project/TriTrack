#!/bin/bash
# Autopilot (baselines/npc_agent.py) over routes/cs3_bench100.xml on its OWN
# CARLA server, with a first-person video per route and the route drawn into
# the simulator (tools/record_run.py --view front --draw-route).
#
#   tools/run_autopilot_fpv.sh                       # routes 0-99, port 2510 / TM 8010
#   RUN_ID=ap_test CHUNKS="0-4" tools/run_autopilot_fpv.sh
#   REAR_PIP=1 ...                                   # rear-view inset in every video
#
# Runs beside another evaluation without touching it: separate ports (the
# evaluator binds port..port+2), and patch 5 limits the evaluator's crash
# cleanup to its own server.
#
# Memory: the recorder runs under `ulimit -v` (MEM_REC_KB); the evaluator is
# watched instead (it launches the CARLA server as a child, which needs far more
# address space than a ulimit allows) and killed if its RSS passes MEM_EVAL_MB.

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
RESULTS="$ROOT/results"
ROUTES=${ROUTES:-$ROOT/routes/cs3_bench100.xml}
RUN_ID=${RUN_ID:-autopilot_fpv_bench100}
CHUNKS=${CHUNKS:-"0-24 25-49 50-74 75-99"}
PORT=${PORT:-2510}
TM_PORT=${TM_PORT:-8010}
TIMEOUT=${TIMEOUT:-180}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-4}
MEM_REC_KB=${MEM_REC_KB:-8000000}        # recorder address-space cap (~8 GB)
MEM_EVAL_MB=${MEM_EVAL_MB:-8000}         # evaluator RSS kill threshold

PY=$(source "$ROOT/tools/load_env.sh"; _tritrack_load_env "$ROOT/tritrack.env" >/dev/null 2>&1; echo "${TRITRACK_PYTHON:-python3}")
LOG="$RESULTS/${RUN_ID}.driver.log"
log() { echo "[autopilot-fpv $(date '+%F %T')] $*" | tee -a "$LOG"; }

progress() {
    "$PY" - "$1" <<'EOF' 2>/dev/null || echo "0 0"
import json, sys
p = json.load(open(sys.argv[1]))["_checkpoint"]["progress"]
print(p[0], p[1]) if p else print(0, 0)
EOF
}

kill_port_server() {
    pkill -f "CarlaUE4-Linux-Shipping.*carla-rpc-port=${rport:-$PORT}( |$)" 2>/dev/null || true
}

log "start run_id=$RUN_ID chunks='$CHUNKS' port=$PORT tm=$TM_PORT"
for subset in $CHUNKS; do
    lo=${subset%%-*}
    cid="${RUN_ID}_c${lo}"
    ckpt="$RESULTS/${cid}.json"
    for ((attempt = 1; attempt <= MAX_ATTEMPTS; attempt++)); do
        read -r done total <<< "$(progress "$ckpt")"
        if [[ $total -gt 0 && $done -ge $total ]]; then log "$cid complete"; break; fi
        resume=(); [[ -f "$ckpt" ]] && resume=(--resume)
        alog="$RESULTS/${cid}.a${attempt}.log"
        log "$cid attempt $attempt subset=$subset progress=$done/$total -> $alog"

        # Start only once PORT..PORT+2 are free, or the evaluator silently moves
        # to the next free port (find_free_port) and the recorder misses it.
        for _ in $(seq 1 60); do
            ss -ltn | awk '{print $4}' | grep -qE ":(${PORT}|$((PORT+1))|$((PORT+2)))$" || break
            sleep 2
        done

        "$ROOT/run_eval.sh" --agent "$ROOT/baselines/npc_agent.py" \
            --routes "$ROUTES" --routes-subset "$subset" --run-id "$cid" \
            --port "$PORT" --traffic-manager-port "$TM_PORT" --timeout "$TIMEOUT" \
            "${resume[@]}" > "$alog" 2>&1 &
        ev=$!

        # Point the recorder at the port the server actually got.
        rport=""
        for _ in $(seq 1 120); do
            rport=$(grep -m1 -oE "CarlaUE4.sh .*-carla-rpc-port=[0-9]+" "$alog" 2>/dev/null | grep -oE "[0-9]+$")
            [[ -n "$rport" ]] && break
            kill -0 "$ev" 2>/dev/null || break
            sleep 2
        done
        rport=${rport:-$PORT}
        [[ "$rport" != "$PORT" ]] && log "$cid: server came up on port $rport (not $PORT)"
        # --max-routes: the evaluator leaves its server alive but frozen (sync
        # mode, nobody ticking) when it exits, so a recorder that keeps waiting
        # for the next hero only leaves on the fallback TERM below -- ~5 min of
        # dead time per chunk. Telling it how many routes are left makes it
        # exit right after encoding the last one.
        hi=${subset##*-}
        ( ulimit -v "$MEM_REC_KB"
          exec "$PY" -u "$ROOT/tools/record_run.py" --run-id "$RUN_ID" --routes "$ROUTES" \
              --port "$rport" --view front --draw-route --route-offset $((lo + done)) \
              --max-routes $((hi - lo + 1 - done)) ${REAR_PIP:+--rear-pip} \
              --connect-timeout 600 ) > "$RESULTS/${cid}.a${attempt}.record.log" 2>&1 &
        rec=$!

        while kill -0 "$ev" 2>/dev/null; do
            sleep 10
            rss=$(ps -o rss= -p "$ev" --ppid "$ev" 2>/dev/null | awk '{s+=$1} END {print int(s/1024)}')
            evpy=$(pgrep -f "tritrack.run_evaluation.*--run-id ${cid}( |$)" | head -1)
            [[ -n "$evpy" ]] && rss=$(ps -o rss= -p "$evpy" | awk '{print int($1/1024)}')
            if [[ -n "$rss" && "$rss" -gt "$MEM_EVAL_MB" ]]; then
                log "$cid: evaluator RSS ${rss} MB > ${MEM_EVAL_MB} MB -> killing"
                [[ -n "$evpy" ]] && kill -9 "$evpy"
                kill "$ev" 2>/dev/null
            fi
        done
        wait "$ev" 2>/dev/null
        # The recorder notices the server is gone (one RPC timeout, up to 20 s),
        # encodes the last route and exits by itself; TERM is only the fallback.
        # (It used to be TERMed as soon as no ffmpeg was running, which was
        # before it had even started encoding -- the last route of every chunk
        # lost its video that way.)
        for _ in $(seq 1 150); do kill -0 "$rec" 2>/dev/null || break; sleep 2; done
        kill -TERM "$rec" 2>/dev/null
        for _ in $(seq 1 90); do kill -0 "$rec" 2>/dev/null || break; sleep 2; done
        kill -9 "$rec" 2>/dev/null; wait "$rec" 2>/dev/null
        kill_port_server

        read -r done2 total <<< "$(progress "$ckpt")"
        log "$cid attempt $attempt exited progress=$done2/$total"
        if [[ $total -gt 0 && $done2 -ge $total ]]; then log "$cid complete"; break; fi
        sleep 15
    done
done
log "done. Report:"
(cd "$ROOT" && "$PY" -m tritrack.report "$RESULTS/${RUN_ID}"_c*.json) 2>&1 | tee -a "$LOG" || true
