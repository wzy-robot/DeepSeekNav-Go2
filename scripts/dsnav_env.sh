#!/bin/bash
# Shared environment for DeepSeekNav door-test scripts (source this file only).
DSNAV_SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DSNAV_ROOT="$(cd "$DSNAV_SCRIPTS/.." && pwd)"
export DSNAV_SCRIPTS DSNAV_ROOT
set +u
source /opt/ros/humble/setup.bash >/dev/null 2>&1
source "$HOME/unitree_ros2/cyclonedds_ws/install/setup.bash" >/dev/null 2>&1
set -u
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
export CYCLONEDDS_HOME="${CYCLONEDDS_HOME:-$HOME/wanyi_go2_control/src/Adaptmodel/third_party/cyclonedds}"
ROS_PY="/opt/ros/humble/local/lib/python3.10/dist-packages:/opt/ros/humble/lib/python3.10/site-packages"
export DSNAV_PYTHONPATH="$ROS_PY:$DSNAV_ROOT"
export PYTHONPATH="$DSNAV_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}"
