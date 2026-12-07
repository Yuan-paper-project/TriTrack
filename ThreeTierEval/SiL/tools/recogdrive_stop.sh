#!/bin/bash
# Stop a running ReCogDrive evaluation gracefully.
#
#   tools/recogdrive_stop.sh
#   systemd-run --user --on-calendar=09:00 tools/recogdrive_stop.sh
#
# Same sequence and same reasons as tools/orion_stop.sh -- read that file's
# header for the full rationale. In short:
#   1. DRIVER first, or run_recogdrive_bench100.sh just starts the next attempt.
#   2. SIGINT (not SIGKILL) to the evaluator, so the leaderboard flushes its
#      checkpoint json and the routes already scored survive. The chunk file is
#      what `--resume` needs to pick this run back up later.
#   3. wait for the agent's destroy() to close ffmpeg's stdin, or the in-flight
#      mp4 has no moov atom and will not play.
#   4. only then our CARLA, matched on -Masterarbeit/carla_0.9.15 and never on
#      the binary name: this box is shared and other people's servers must
#      never be signalled.
set -uo pipefail

TT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG="$TT/results/recogdrive_stop.log"
say() { echo "[stop $(date '+%F %T')] $*" | tee -a "$LOG"; }

say "stopping ReCogDrive evaluation"

say "1/4 driver"
pkill -f "run_recogdrive_bench100" 2>/dev/null && say "    driver signalled" || say "    no driver running"
sleep 2

say "2/4 evaluator (SIGINT, so the checkpoint is flushed)"
if pkill -INT -f "tritrack\.run_evaluation.*recogdrive" 2>/dev/null; then
    say "    SIGINT sent; waiting up to 120s for a clean exit"
    for _ in $(seq 120); do
        pgrep -f "tritrack\.run_evaluation.*recogdrive" > /dev/null 2>&1 || break
        sleep 1
    done
else
    say "    no evaluator running"
fi

say "3/4 waiting for ffmpeg to finalise any open mp4"
for _ in $(seq 60); do
    pgrep -f "ffmpeg.*rawvideo" > /dev/null 2>&1 || break
    sleep 1
done
pgrep -f "ffmpeg.*rawvideo" > /dev/null 2>&1 && { say "    ffmpeg still open, closing"; pkill -f "ffmpeg.*rawvideo"; sleep 3; }

say "4/4 our CARLA"
pkill -f "tritrack\.run_evaluation.*recogdrive" 2>/dev/null
sleep 2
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
    pgrep -f "Masterarbeit/carla_0.9.15" > /dev/null 2>&1 \
        && say "    WARNING: CARLA STILL RUNNING -- check manually" \
        || say "    our CARLA stopped"
else
    say "    no CARLA of ours"
fi

# A killed mem_guard scope is left "failed", which turns the user manager
# degraded; clear them so the next run's scope checks behave.
systemctl --user reset-failed 2>/dev/null || true

say "stopped. Routes scored so far are in results/${RUN_ID:-recogdrive8b_cap15_bench100}_c*.json"
say "resume with the SAME command: finished chunks skip, a partial chunk continues with --resume"
