#!/bin/bash
# Fetch Bench2Drive (leaderboard + scenario_runner) from upstream at the pinned
# commit and apply patches/bench2drive.patch.
#
#   tools/setup_bench2drive.sh            # -> <SiL>/Bench2Drive
#   tools/setup_bench2drive.sh /some/dir  # elsewhere; then set TRITRACK_BENCH2DRIVE=/some/dir
#
# The patch is small (7 files) and these are its only changes:
#   * Python 3.10: Element.getchildren() -> list(elem) in the route/scenario parsers;
#   * weather.xml is found relative to the module, not the CWD;
#   * the evaluator no longer forces -RenderOffScreen (TRITRACK_CARLA_ARGS controls it);
#   * a 'sensor.pseudo.odom' sensor type is allowed, and the ROS 2 agent base
#     keeps the latest control / uses longer timeouts (ROS pipeline only; the
#     in-process baselines here do not use either).
# Everything else that TriTrack changes is applied at runtime by tritrack/patches.py.

set -euo pipefail

REPO=https://github.com/Thinklab-SJTU/Bench2Drive.git
COMMIT=8d587ec73fecf100028628e3453eba9e9945b659

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
DEST="${1:-$ROOT/Bench2Drive}"

if [[ -e "$DEST" ]]; then
    echo "error: $DEST already exists; remove it first" >&2
    exit 1
fi

git clone "$REPO" "$DEST"
git -C "$DEST" checkout -q "$COMMIT"
git -C "$DEST" apply "$ROOT/patches/bench2drive.patch"
echo "Bench2Drive ready at $DEST ($COMMIT + patches/bench2drive.patch)"
