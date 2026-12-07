#!/bin/bash
# Stop a running ORION evaluation gracefully, then swap in a staged driver fix.
#
#   tools/orion_stop.sh                 # stop now
#   systemd-run --user --on-calendar=... tools/orion_stop.sh
#
# Order matters, and each step exists for a reason:
#
#   1. the DRIVER first. run_orion_bench100.sh loops over chunks and retries a
#      chunk that exits early -- kill the evaluator while the driver lives and
#      it cheerfully starts the next attempt.
#   2. SIGINT to the evaluator, not SIGKILL. The leaderboard flushes its
#      checkpoint json on interrupt, so the routes already scored survive; a
#      SIGKILL loses the in-flight route's statistics. This is the same
#      sequence tools/gpu_guard.sh uses.
#   3. give the agent time to run destroy(). That is what closes the per-route
#      ffmpeg stdin, and an mp4 whose stdin was never closed has no moov atom
#      -- i.e. an unplayable file. Worth the wait.
#   4. only then our CARLA. Matched on -Masterarbeit/carla_0.9.15, never on the
#      binary name: everyone shares the avsaw1 account here and other people's
#      CARLA servers must never be signalled.
set -uo pipefail

TT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG="$TT/results/orion_stop.log"
say() { echo "[stop $(date '+%F %T')] $*" | tee -a "$LOG"; }

say "stopping ORION evaluation"

say "1/5 driver"
pkill -f "run_orion_bench100" 2>/dev/null && say "    driver signalled" || say "    no driver running"
sleep 2

say "2/5 evaluator (SIGINT, so the checkpoint is flushed)"
if pkill -INT -f "tritrack\.run_evaluation.*orion" 2>/dev/null; then
    say "    SIGINT sent; waiting up to 90s for a clean exit"
    for _ in $(seq 90); do
        pgrep -f "tritrack\.run_evaluation.*orion" > /dev/null 2>&1 || break
        sleep 1
    done
else
    say "    no evaluator running"
fi

say "3/5 waiting for ffmpeg to finalise any open mp4"
for _ in $(seq 60); do
    pgrep -f "ffmpeg.*rawvideo" > /dev/null 2>&1 || break
    sleep 1
done
pgrep -f "ffmpeg.*rawvideo" > /dev/null 2>&1 && { say "    ffmpeg still open, closing"; pkill -f "ffmpeg.*rawvideo"; sleep 3; }

say "4/5 anything left of ours"
pkill -f "tritrack\.run_evaluation.*orion" 2>/dev/null
sleep 2
# pkill's exit status only says it MATCHED something, not that anything died.
# On 2026-09-20 this logged "stopped" while the UE4 binary sailed on holding
# 5.3 GiB of VRAM -- SIGTERM killed the CarlaUE4.sh wrapper, not the server.
# So: signal, verify, escalate.
if pgrep -f "Masterarbeit/carla_0.9.15" > /dev/null 2>&1; then
    pkill -f "Masterarbeit/carla_0.9.15" 2>/dev/null
    for _ in $(seq 20); do
        pgrep -f "Masterarbeit/carla_0.9.15" > /dev/null 2>&1 || break
        sleep 1
    done
    if pgrep -f "Masterarbeit/carla_0.9.15" > /dev/null 2>&1; then
        say "    CARLA ignored SIGTERM, sending SIGKILL"
        pkill -9 -f "Masterarbeit/carla_0.9.15" 2>/dev/null
        sleep 3
    fi
    if pgrep -f "Masterarbeit/carla_0.9.15" > /dev/null 2>&1; then
        say "    WARNING: CARLA STILL RUNNING -- check manually"
    else
        say "    our CARLA stopped"
    fi
else
    say "    no CARLA of ours"
fi
sleep 3

# 5. Swap in the staged driver fix, now that nothing is executing the old file.
#    Editing a bash script WHILE bash is running it corrupts execution, because
#    bash reads the file incrementally as it goes -- which is why this waits
#    until the driver is dead instead of patching in place earlier.
say "5/5 staged driver fix"
if [[ -f "$TT/tools/run_orion_bench100.sh.staged" ]]; then
    if pgrep -f "run_orion_bench100" > /dev/null 2>&1; then
        say "    driver STILL running -- not swapping (would corrupt it)"
    else
        cp "$TT/tools/run_orion_bench100.sh" "$TT/tools/run_orion_bench100.sh.pre-resume-fix" 2>/dev/null
        mv "$TT/tools/run_orion_bench100.sh.staged" "$TT/tools/run_orion_bench100.sh"
        chmod +x "$TT/tools/run_orion_bench100.sh"
        say "    applied (old copy kept as run_orion_bench100.sh.pre-resume-fix)"
    fi
else
    say "    nothing staged"
fi

say "--- final state ---"
say "GPU: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null)"
for f in "$TT"/results/orion_bench100_*.json; do
    [[ -f "$f" ]] || continue
    n=$(python3 -c "import json,sys;print(len(json.load(open(sys.argv[1]))['_checkpoint']['records']))" "$f" 2>/dev/null || echo "?")
    say "  $(basename "$f"): $n routes scored"
done
say "  videos: $(ls "$TT"/results/video/orion_bench100_*/*.mp4 2>/dev/null | wc -l) mp4"
say "done"
