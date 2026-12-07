#!/bin/bash
# Run a command inside a memory-capped cgroup so that overcommitting it kills
# the command instead of freezing the workstation.
#
#   tools/mem_guard.sh -- pip install -e .
#   tools/mem_guard.sh --mem 32G --jobs 8 -- python setup.py build_ext --inplace
#   tools/mem_guard.sh --mem 8G --name hfdl -- hf download repo --local-dir ...
#
# Why this exists (2026-09-18). A `python setup.py build_ext --inplace` of
# Orion's vendored mmcv was started with no job cap. ninja defaults to one job
# per core, this box has **32 cores**, and nvcc on those fused-attention kernels
# peaks at 2-4 GB per job -- call it 96 GB against 125 GB of RAM and 1 GB of
# swap, on top of an 8-worker HF download. The box hard-froze at 12:32:03:
# `journalctl -b -1` ends mid-line with no shutdown sequence and, tellingly,
# **no oom-kill record at all**. That is the signature to remember -- the kernel
# never got far enough to reclaim, so there is no tidy "Killed process" line to
# find afterwards. A machine that dies from memory pressure usually leaves
# nothing in the log explaining why.
#
# The fix is to never let a build own all of RAM in the first place:
#
#   * MemoryMax    -- hard cgroup ceiling. Exceed it and the *cgroup* OOM killer
#                     shoots this command only. The desktop, other people's
#                     CARLA servers and sshd are all outside the scope and never
#                     become candidates, which is the whole point: the global
#                     OOM killer picks by badness score and is perfectly happy
#                     to take someone else's 9-day run instead of our build.
#   * MemoryHigh   -- soft ceiling set below MemoryMax. The kernel throttles and
#                     reclaims here rather than killing, so a job that briefly
#                     spikes gets slowed down instead of losing 20 minutes of
#                     compilation. Only a job that stays over MemoryMax dies.
#   * MemorySwapMax=0
#                  -- no swap. With 1 GB of swap there is nothing to gain, and
#                     swapping is exactly how a box goes unresponsive-but-alive
#                     instead of failing fast.
#   * oom_score_adj
#                  -- belt and braces for anything that escapes the scope: mark
#                     ourselves the preferred victim of the *global* OOM killer.
#
# --jobs also exports the variables every build system on this box reads, so a
# capped build does not have to be told twice.
#
# Everyone shares the avsaw1 account here, so this deliberately limits only the
# process tree it starts. It never inspects, signals or constrains anything it
# did not launch.
set -uo pipefail

MEM=${MEM_GUARD_MEM:-32G}
JOBS=${MEM_GUARD_JOBS:-}
NAME=${MEM_GUARD_NAME:-memguard}

usage() {
    sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    echo
    echo "Options:"
    echo "  --mem SIZE    hard cap, systemd syntax (default ${MEM}). MemoryHigh is set to ~80% of it."
    echo "  --jobs N      cap build parallelism: exports MAX_JOBS/NINJAFLAGS/MAKEFLAGS/CMAKE_BUILD_PARALLEL_LEVEL."
    echo "  --name TAG    scope name, for `systemd-cgls` and the log line (default ${NAME})."
    echo "  --            everything after this is the command to run."
    exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mem)  MEM="$2";  shift 2 ;;
        --mem=*)  MEM="${1#--mem=}";  shift ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --jobs=*) JOBS="${1#--jobs=}"; shift ;;
        --name) NAME="$2"; shift 2 ;;
        --name=*) NAME="${1#--name=}"; shift ;;
        -h|--help) usage 0 ;;
        --) shift; break ;;
        *) echo "mem_guard: unexpected argument '$1' (did you forget --?)" >&2; usage 1 ;;
    esac
done

[[ $# -gt 0 ]] || { echo "mem_guard: no command given" >&2; usage 1; }

# MemoryHigh at ~80% of MemoryMax: throttle-and-reclaim before kill-outright.
# Parsed here rather than passed as a percentage because systemd only accepts a
# percentage relative to total RAM, which is not what we mean.
_high=$("${MEM_GUARD_PYTHON:-python3}" - "$MEM" <<'PY' 2>/dev/null
import re, sys
m = re.fullmatch(r'(\d+(?:\.\d+)?)\s*([KMGT]?)', sys.argv[1].strip().upper().rstrip('B'))
if not m:
    sys.exit(1)
val, unit = float(m.group(1)), m.group(2) or ''
print(f"{max(1, int(val * 0.8))}{unit}")
PY
)
[[ -n "$_high" ]] || _high="$MEM"

# The global OOM killer's last-resort victim, if anything escapes the cgroup.
echo 800 > /proc/self/oom_score_adj 2>/dev/null || true

if [[ -n "$JOBS" ]]; then
    # Every build system this repo's dependencies use, in one go. MAX_JOBS is
    # torch's cpp_extension (the one that actually governs the mmcv build);
    # the rest are here so the cap survives a switch to cmake or plain make.
    export MAX_JOBS="$JOBS"
    export NINJAFLAGS="-j$JOBS"
    export MAKEFLAGS="-j$JOBS"
    export CMAKE_BUILD_PARALLEL_LEVEL="$JOBS"
fi

echo "[mem_guard] cap=${MEM} (high=${_high}) swap=0 jobs=${JOBS:-uncapped} -- $*" >&2

# Ask whether the user manager is *reachable*, not whether it is healthy.
# `is-system-running` exits non-zero for "degraded" -- i.e. any one failed user
# unit, such as a finished one-shot timer job -- and this check used to treat
# that as "no systemd", silently running every job uncapped (2026-09-23).
# A degraded manager creates capped scopes perfectly well.
_state=$(systemctl --user is-system-running 2>/dev/null)
if ! command -v systemd-run > /dev/null 2>&1 \
        || [[ "$_state" != running && "$_state" != degraded ]]; then
    # No user systemd session (some SSH setups, no lingering). The job still
    # runs, but ONLY the oom_score_adj nudge protects the box -- which is a
    # weaker guarantee, not an equivalent one. Say so rather than implying the
    # cap was applied.
    echo "[mem_guard] WARNING: no systemd user session; running UNCAPPED with oom_score_adj=800 only." >&2
    exec "$@"
fi

# --scope runs it as a child of this shell (not forked off into a service), so
# stdout/stderr, the exit status and Ctrl-C all behave normally.
exec systemd-run --user --scope --quiet \
    --unit="${NAME}-$$" \
    -p MemoryMax="$MEM" \
    -p MemoryHigh="$_high" \
    -p MemorySwapMax=0 \
    -- "$@"
