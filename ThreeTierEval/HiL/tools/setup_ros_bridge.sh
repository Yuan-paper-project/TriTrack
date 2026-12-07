#!/bin/bash
# Build the carla_ros_bridge workspace the HiL rig needs (ROS 2 Humble).
#
#   tools/setup_ros_bridge.sh [workspace-dir]      # default: ./carla_ros_ws
#
# Clones carla-simulator/ros-bridge at the pinned commit, applies
#   patches/ros-bridge.patch      CARLA_VERSION 0.9.15; the bridge no longer
#                                 applies /carla/hero/vehicle_control_cmd itself
#                                 (the leaderboard's ROS2Agent does, every tick --
#                                 two writers made the last one win at random);
#                                 pcl_recorder builds on Humble
#   patches/ros-carla-msgs.patch  adds CarlaRoute / CarlaGnssRoute, the global
#                                 plan messages the leaderboard's ROS2Agent publishes
# and builds it with colcon. Put <workspace>/install/setup.bash into
# TRITRACK_ROS_WS_SETUP in tritrack.env.

set -euo pipefail

REPO=https://github.com/carla-simulator/ros-bridge.git
COMMIT=e9063d97ff5a724f76adbb1b852dc71da1dcfeec
MSGS_COMMIT=081fdcdc8a4f8d4ce936b792c4ef13aba3fd7478

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
WS="${1:-$ROOT/carla_ros_ws}"

if [[ -e "$WS/src/ros-bridge" ]]; then
    echo "error: $WS/src/ros-bridge already exists; remove it first" >&2
    exit 1
fi

mkdir -p "$WS/src"
git clone "$REPO" "$WS/src/ros-bridge"
git -C "$WS/src/ros-bridge" checkout -q "$COMMIT"
git -C "$WS/src/ros-bridge" submodule update --init carla_msgs
git -C "$WS/src/ros-bridge/carla_msgs" checkout -q "$MSGS_COMMIT"
git -C "$WS/src/ros-bridge" apply "$ROOT/patches/ros-bridge.patch"
git -C "$WS/src/ros-bridge/carla_msgs" apply "$ROOT/patches/ros-carla-msgs.patch"

set +u
source /opt/ros/humble/setup.bash
set -u
cd "$WS"
colcon build --symlink-install
echo
echo "carla_ros_bridge workspace ready. In tritrack.env set:"
echo "  TRITRACK_ROS_WS_SETUP=$WS/install/setup.bash"
