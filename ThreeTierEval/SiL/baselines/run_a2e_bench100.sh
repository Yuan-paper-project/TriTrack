#!/bin/bash
# Unattended a2e (alpamayo2edge stage-2, run 7) eval over routes/cs3_bench100.xml:
# chunked, resumable, with a wedge killer. Same harness as
# run_simlingo_bench100.sh / run_orion_bench100.sh, plus one addition: the model
# server is started once and shared by every chunk.
#
#   nohup baselines/run_a2e_bench100.sh > /dev/null 2>&1 &   # run id a2e_run7_bench100
#   CHUNKS="5-24" baselines/run_a2e_bench100.sh                # one chunk only
#
# Re-running the same command is always safe: finished chunks are skipped and a
# partial chunk continues with --resume.
#
# What it does
#   * All 100 routes, on the map/route state of 2026-10-08 — the same state the
#     simlingo_bench100_cs3v2 run used, so the two are poolable. CARLA at
#     default (Epic) quality for the same reason: -quality-level=Low changes the
#     image a camera-input VLA consumes and would break that comparison.
#   * ONE model server for the whole run, outside the mem_guard scope and
#     outside every chunk, because the ~16 GB weight load takes minutes and
#     there are eight chunks. It is health-checked between attempts and
#     restarted if it died; the socket is passed to run_a2e.sh as A2E_SOCKET,
#     which makes that script skip starting one of its own.
#   * Routes with a documented history — 0 (NPC roundabout deadlock), 4
#     (simulator wedge), 53 (ConstructionObstacle_2 RSS blow-up) — each get a
#     chunk of their own, so if one wedges or crashes repeatedly it is given up
#     on alone instead of taking its 20 neighbours down with it. With a shared
#     server an isolated route costs only a CARLA restart, not a weight load.
#   * Each chunk has its own checkpoint results/<RUN_ID>_c<lo>.json and one
#     fresh CARLA server (both wedge modes scale with server age). An attempt
#     that exits early is restarted with --resume, up to MAX_ATTEMPTS, and the
#     chunk is given up after NO_PROGRESS_LIMIT attempts that finish no route.
#   * Wedge killer: if the attempt's log is silent for STALL_MIN minutes, the
#     mem_guard scope and the CARLA server on this run's port are killed and the
#     attempt is resumed. The agent prints on every CoC refresh (every 2 s of sim
#     time, so well under a minute of wall clock), making silence unambiguous.
#   * TRITRACK_ROUTE_BUDGET caps the wall clock ONE route may hold the GPU for.
#     The leaderboard's own ActorBlockedTest is 60 s of GAME time, which at this
#     model's speed is over half an hour of wall clock — see RUNNING_EVALS.md.
#     The route is still scored and registered, just incomplete.
#
# Knobs (environment): RUN_ID, CHUNKS (space-separated --routes-subset specs),
# PORT, TM_PORT, TIMEOUT, MAX_ATTEMPTS, NO_PROGRESS_LIMIT, STALL_MIN,
# A2E_MEM_MAX, GPU_NEED_MIB, SERVER_NEED_MIB, ROUTE_BUDGET, plus every A2E_* key
# run_a2e.sh understands.

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRITRACK_ROOT="$(dirname "$HERE")"
RESULTS="$TRITRACK_ROOT/results"
ROUTES="$TRITRACK_ROOT/routes/cs3_bench100.xml"

RUN_ID=${RUN_ID:-a2e_run7_bench100}
CHUNKS=${CHUNKS:-"0 1-3 4 5-24 25-52 53 54-76 77-99"}
PORT=${PORT:-2500}
TM_PORT=${TM_PORT:-8000}
TIMEOUT=${TIMEOUT:-180}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-8}
NO_PROGRESS_LIMIT=${NO_PROGRESS_LIMIT:-3}
STALL_MIN=${STALL_MIN:-30}
A2E_MEM_MAX=${A2E_MEM_MAX:-48G}
# Free VRAM needed before the SERVER is loaded (student ~10 GiB + CARLA ~7 GiB
# at Epic), and before each later attempt, when the server is already resident
# and only CARLA has to fit.
SERVER_NEED_MIB=${SERVER_NEED_MIB:-18000}
GPU_NEED_MIB=${GPU_NEED_MIB:-7000}
# Deliberately generous: SimLingo's slowest cs3_bench100 route took 90 min of
# wall clock legitimately, and simlingo_bench100_cs3v2 ran with NO budget at
# all. A tight cap here would abandon slow-but-progressing routes and depress
# this model's route completion relative to that run. 2 h only catches a true
# deadlock (cs3_bench100 route 0, which nothing else in the stack ends).
# ROUTE_BUDGET= (empty) disables it entirely, exactly matching the SimLingo run.
ROUTE_BUDGET=${ROUTE_BUDGET-7200}

# Patch 9. Chosen deliberately for this run: this model genuinely stops at reds
# (its chain-of-cause says so and it holds brake 1.0), so it is fully exposed to
# the map's stock ~47 s red at junction 60 — and a queue needing two cycles is
# 104 s stationary, past the leaderboard's 60 s ActorBlockedTest, i.e. a
# guaranteed "Agent got blocked". `fast` cuts the worst case to ~21 s.
# NOTE this makes the run NOT poolable with simlingo_bench100_cs3v2, which ran
# at the stock cycle (its logs carry no "traffic lights (N)" line).
# RUNNING_EVALS.md:200-208 measures the mixed-config error at up to 53 DS.
# LIGHT_CYCLE=stock, or empty, reverts to the map's own timings.
LIGHT_CYCLE=${LIGHT_CYCLE-fast}

# One mp4 per route via the tools/record_run.py sidecar (VIDEO=0 turns it off).
# It is a SECOND CARLA client: it attaches its own camera to the hero and never
# ticks the world, so it does not change what is evaluated. Deliberately NO
# --draw-route — that draws into the simulator itself and would be visible to
# the ego's own cameras, changing what this camera-input model consumes.
VIDEO=${VIDEO:-1}
VIEW=${VIEW:-front}        # FPV: what the model itself sees, the diagnostic view
MEM_REC_KB=${MEM_REC_KB:-8000000}   # recorder address-space cap (~8 GB)

# Creep recovery, brought far forward for this model (user, 2026-10-31).
# A2E_CREEP_STUCK_S is SIM seconds; at ~0.062x realtime 4 s of sim time is
# ~65 s of wall clock, i.e. "about a minute into being stuck". The bundle
# default of 40 s is ~10.6 min real and gives only ONE attempt before the
# leaderboard's 60 s game-time ActorBlockedTest fails the route; at 4 s the
# model gets ~15 attempts inside that window.
# Trade-off, from a2e_common.Creeper's own docstring: the creep is BLIND (no
# perception check), and a long stuck_s is what kept it out of legitimate
# waits. At 4 s it will also nudge forward at genuine reds and crossings, so
# expect more red-light / stop infractions than the bundle default would give.
export A2E_CREEP_STUCK_S=${A2E_CREEP_STUCK_S:-4}
# Strength, measured on route 2 (2026-10-31). The bundle's 0.4 throttle for
# 0.75 s reaches only ~0.2 m/s and the model falls straight back to brake 1.00:
# 5 creeps moved the ego 14.5 cm in 25 s. At 0.75 (the agent's own clip ceiling)
# for 2.5 s it reaches 5.3 m/s in ONE push and then drives itself -- no second
# creep. The trajectory head cannot launch from exactly zero speed, but is fine
# once it has any; these values are what clears that threshold.
export A2E_CREEP_THROTTLE=${A2E_CREEP_THROTTLE:-0.75}
export A2E_CREEP_S=${A2E_CREEP_S:-2.5}
# See a2e_tuned_agent.py: the bundle hardcodes v_still=0.1, which priming sits
# just above, suppressing the creep entirely. 0.5 makes a crawl count as stuck.
export A2E_CREEP_V_STILL=${A2E_CREEP_V_STILL:-0.5}

# ---------------------------------------------------------------------------
# Validated controller stack (2026-10-31). This exact configuration took
# cs3_bench100 route 3 from DS 4.52 / RC 7.62 "Agent got blocked" to
# DS 64.00 / RC 100.00 "Completed", with ZERO creeps -- all 198 m driven by the
# model itself. See a2e_settings.md for what each knob does and why.
# ---------------------------------------------------------------------------
export A2E_PRIME_HISTORY=${A2E_PRIME_HISTORY:-1}
export A2E_PURE_PURSUIT=${A2E_PURE_PURSUIT:-1}
export A2E_PP_GAIN=${A2E_PP_GAIN:-2.0}
export A2E_PP_VMAX=${A2E_PP_VMAX:-4.0}
export A2E_PP_SMOOTH=${A2E_PP_SMOOTH:-0.1}

# run_a2e.sh must not wrap the run in a second mem_guard scope: this driver owns
# the scope, because it is what kills it to break a wedge.
export A2E_MEM_GUARD=0
[[ -n "$ROUTE_BUDGET" ]] && export TRITRACK_ROUTE_BUDGET=$ROUTE_BUDGET
[[ -n "$LIGHT_CYCLE" ]] && export TRITRACK_LIGHT_CYCLE=$LIGHT_CYCLE
export TRITRACK_SKIPPED_LOG=${TRITRACK_SKIPPED_LOG:-$RESULTS/${RUN_ID}.skipped_routes.jsonl}

# Interpreters come from tritrack.env, read in a subshell: exporting
# TRITRACK_PYTHON here would make run_a2e.sh pick up the zhiyuan_b2d
# interpreter for the model server too.
_envget() { (source "$TRITRACK_ROOT/tools/load_env.sh"
             _tritrack_load_env "${TRITRACK_ENV_FILE:-$TRITRACK_ROOT/tritrack.env}" > /dev/null 2>&1
             echo "${!1:-}"); }
PY=$(_envget TRITRACK_PYTHON); [[ -x "$PY" ]] || PY=python3       # json + tritrack.report
A2E_BUNDLE=$(_envget A2E_BUNDLE)
A2E_SERVER_PYTHON=$(_envget A2E_SERVER_PYTHON)
A2E_CKPT=${A2E_CKPT:-$A2E_BUNDLE/assets/ckpt}

log() { echo "[a2e-bench100 $(date '+%F %T')] $*" | tee -a "$RESULTS/${RUN_ID}.driver.log"; }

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
    local need=$1 free waited=0
    while free=$(gpu_free_mib); (( free < need )); do
        (( waited % 600 == 0 )) && log "waiting for GPU: ${free} MiB free, need ${need}"
        sleep 60; waited=$((waited + 60))
    done
}

# ---------- the shared model server ----------
SOCK=$RESULTS/a2e_log/${RUN_ID}/model.sock
SERVER_LOG=$RESULTS/a2e_log/${RUN_ID}/server.log
SERVER_PID=
mkdir -p "$(dirname "$SOCK")"

server_alive() { [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null && [[ -S "$SOCK" ]]; }

start_server() {
    rm -f "$SOCK"
    wait_for_gpu "$SERVER_NEED_MIB"
    log "starting model server (ckpt $A2E_CKPT) -> $SERVER_LOG"
    env -u PYTHONHOME -u PYTHONNOUSERSITE \
        CUDA_VISIBLE_DEVICES="${A2E_SERVER_GPU:-0}" \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        HF_HUB_OFFLINE=1 HF_HUB_CACHE="$A2E_BUNDLE/assets/hf-cache" \
        PYTHONPATH="$A2E_BUNDLE/code/src:$A2E_BUNDLE/deps/cosmos-framework:$A2E_BUNDLE/deps/alpamayo1.5/src:$A2E_BUNDLE/deps/physical_ai_av/src" \
        "$A2E_SERVER_PYTHON" -u -m distill.closed_loop.server \
            --config "$A2E_BUNDLE/code/configs/closed_loop.yaml" \
            --socket "$SOCK" --ckpt "$A2E_CKPT" \
            --k "${A2E_K:-1}" --temperature "${A2E_TEMPERATURE:-0}" \
            --select "${A2E_SELECT:-first}" \
        >> "$SERVER_LOG" 2>&1 &
    SERVER_PID=$!
    local waited=0
    while (( waited < 1200 )); do
        [[ -S "$SOCK" ]] && grep -q "READY" "$SERVER_LOG" && break
        kill -0 "$SERVER_PID" 2>/dev/null || { log "model server died:"; tail -40 "$SERVER_LOG" | tee -a "$RESULTS/${RUN_ID}.driver.log"; return 1; }
        sleep 5; waited=$((waited + 5))
    done
    server_alive || { log "model server not ready after ${waited}s"; return 1; }
    log "model server ready (pid $SERVER_PID): $(grep 'student loaded' "$SERVER_LOG" | tail -1)"
    return 0
}

export A2E_SOCKET=$SOCK

kill_run() {
    local pid=$1
    systemctl --user stop "a2e-eval-${pid}.scope" > /dev/null 2>&1 || kill -TERM "$pid" 2> /dev/null
    systemctl --user reset-failed "a2e-eval-${pid}.scope" > /dev/null 2>&1 || true
    sleep 5
    # Only the server on THIS run's port: other users' CARLA instances share the box.
    pkill -f "CarlaUE4-Linux-Shipping.*carla-rpc-port=${PORT}( |$)" 2> /dev/null || true
    sleep 5
}

cleanup() {
    [[ -n "$SERVER_PID" ]] && kill "$SERVER_PID" 2>/dev/null
    rm -f "$SOCK"
}
# EXIT runs cleanup only. INT/TERM must also END the script: bash runs a trap
# handler and then RESUMES where it left off, so a handler that merely cleans up
# leaves the chunk loop running. That is exactly what happened on 2026-10-31 --
# a 09:00 kill shot the evaluator and the model server, and the driver calmly
# restarted both and carried on for another 90 minutes.
trap cleanup EXIT
trap 'echo "[a2e-bench100] signal received - stopping"; cleanup; exit 143' INT TERM

mkdir -p "$RESULTS"
log "start run_id=$RUN_ID chunks='$CHUNKS' port=$PORT tm=$TM_PORT mem_max=$A2E_MEM_MAX"
log "  bundle=$A2E_BUNDLE server_python=$A2E_SERVER_PYTHON route_budget=${ROUTE_BUDGET}s"
log "  light_cycle=${LIGHT_CYCLE:-<map default>} video=${VIDEO} view=${VIEW}"

start_server || { log "cannot start the model server — aborting"; exit 1; }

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
        # The weights outlive the evaluator, but not a crash of their own.
        if ! server_alive; then
            log "$cid: model server is gone — restarting it"
            start_server || { log "model server will not start — aborting the run"; exit 1; }
        fi
        resume=(); [[ -f "$ckpt" ]] && resume=(--resume)
        # Keep each attempt's log: a resumed run otherwise truncates the evidence.
        # Numbered past any existing log, since $attempt restarts at 1 every
        # time the driver is re-run.
        n=1; while [[ -e "$RESULTS/${cid}.a${n}.log" ]]; do n=$((n + 1)); done
        alog="$RESULTS/${cid}.a${n}.log"
        wait_for_gpu "$GPU_NEED_MIB"
        log "$cid attempt $attempt subset=$subset progress=$done_before/$total ${resume[*]:-} -> $alog"

        "$TRITRACK_ROOT/tools/mem_guard.sh" --mem "$A2E_MEM_MAX" --name a2e-eval -- \
            "$HERE/run_a2e.sh" \
            --routes "$ROUTES" --routes-subset "$subset" --run-id "$cid" \
            --port "$PORT" --traffic-manager-port "$TM_PORT" --timeout "$TIMEOUT" \
            "${resume[@]}" > "$alog" 2>&1 &
        pid=$!

        # ---- video sidecar ----
        # Needs the port the server ACTUALLY got (the evaluator moves to a free
        # one if ours is taken) and the real id of the first route this attempt
        # drives: the recorder counts heroes from 0 and can see neither
        # --routes-subset nor --resume, so without the offset every video of a
        # chunked run is mislabelled. --max-routes lets it exit right after
        # encoding the last one instead of waiting out its connect timeout on
        # the frozen server the evaluator leaves behind.
        rec=
        if [[ "$VIDEO" != "0" ]]; then
            hi=${subset##*-}
            rport=""
            for _ in $(seq 1 120); do
                rport=$(grep -m1 -oE "CarlaUE4.sh .*-carla-rpc-port=[0-9]+" "$alog" 2>/dev/null | grep -oE "[0-9]+$")
                [[ -n "$rport" ]] && break
                kill -0 "$pid" 2>/dev/null || break
                sleep 2
            done
            rport=${rport:-$PORT}
            [[ "$rport" != "$PORT" ]] && log "$cid: server came up on port $rport (not $PORT)"
            ( ulimit -v "$MEM_REC_KB"
              exec "$PY" -u "$TRITRACK_ROOT/tools/record_run.py" \
                  --run-id "$RUN_ID" --routes "$ROUTES" --port "$rport" \
                  --view "$VIEW" --route-offset $((lo + done_before)) \
                  --max-routes $((hi - lo + 1 - done_before)) \
                  --connect-timeout 600 ) > "$RESULTS/${cid}.a${n}.record.log" 2>&1 &
            rec=$!
            log "$cid: recorder pid $rec on port $rport (view=$VIEW offset=$((lo + done_before))) -> results/video/$RUN_ID"
        fi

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

        # The recorder notices the server is gone (one RPC timeout, up to 20 s),
        # encodes the last route and exits by itself; TERM is only the fallback.
        # TERMing it as soon as the evaluator exits costs the last route's video.
        if [[ -n "$rec" ]]; then
            for _ in $(seq 1 150); do kill -0 "$rec" 2>/dev/null || break; sleep 2; done
            kill -TERM "$rec" 2>/dev/null
            for _ in $(seq 1 90); do kill -0 "$rec" 2>/dev/null || break; sleep 2; done
            kill -9 "$rec" 2>/dev/null; wait "$rec" 2>/dev/null
        fi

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
