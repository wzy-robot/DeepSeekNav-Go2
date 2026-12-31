#!/bin/bash
# ISOLATION DIAGNOSTIC ONLY.
# Runs the DeepSeekNav node with allow_motion:=true so the FULL real compute
# pipeline (LightNet inference + real image/depth processing + waypoint parse
# + TrajectoryBuffer + LocalTracker + cmd publish) is exercised, WHILE the
# go2_adapter control_source stays DISABLED so the adapter DROPS every cmd_vel
# (no SportClient Move reaches Go2).
#
# This script NEVER publishes /deepseeknav/arm, NEVER calls /control/set_auto,
# NEVER calls any /robot/* motion service, NEVER publishes an instruction.
# It only launches the node and captures its fate (exit code + signal +
# faulthandler thread stacks + coredump + RSS peak + thread count).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/.." && pwd)"
LN_ROOT="${HOME}/wanyi_go2_control"
RUN="${ROOT}/run"; LOGS="${ROOT}/logs"
mkdir -p "$RUN" "$LOGS"
TS="$(date +%Y%m%d_%H%M%S)"
ISO_LOG="$LOGS/isolation_${TS}.log"

set +u
source /opt/ros/humble/setup.bash
source "$HOME/unitree_ros2/cyclonedds_ws/install/setup.bash" 2>/dev/null
source "$LN_ROOT/deploy/deepseek_env.sh"
set -u
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
export CYCLONEDDS_HOME="${CYCLONEDDS_HOME:-$LN_ROOT/src/Adaptmodel/third_party/cyclonedds}"
export LD_LIBRARY_PATH="/opt/ros/humble/lib:/opt/ros/humble/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH:-}"
unset ROS_LOCALHOST_ONLY CYCLONEDDS_URI ROS_DISABLE_DAEMON

# crash-capture: Python 3.10 faulthandler dumps all-thread stacks on
# SIGSEGV / SIGABRT / SIGFPE; devmode surfaces resource warnings.
export PYTHONFAULTHANDLER=1
export PYTHONDEVMODE=1
export PYTHONUNBUFFERED=1
# best-effort enable core dumps (soft limit; hard limit may cap it)
ulimit -c unlimited 2>/dev/null || true

ROS_PY="/opt/ros/humble/local/lib/python3.10/dist-packages:/opt/ros/humble/lib/python3.10/site-packages"
export PYTHONPATH="$ROS_PY:$ROOT"

echo "[iso] core soft limit: $(ulimit -c)"
echo "[iso] launching node allow_motion:=true (compute-active, adapter must stay disabled)"
echo "[iso] log: $ISO_LOG"

/usr/bin/python3 -m deepseeknav.nodes.nav_node --ros-args \
  -p config_path:="$ROOT/config/deepseeknav.yaml" \
  -p allow_motion:=true \
  -p log_dir:="$LOGS" 2>&1 | tee "$ISO_LOG"
RC=$?
echo "[iso] node exit rc=$RC"
if [ "$RC" -gt 128 ]; then echo "[iso] SIGNAL = $((RC - 128)) ($(kill -l $((RC - 128))) 2>/dev/null)"; fi
exit "$RC"
