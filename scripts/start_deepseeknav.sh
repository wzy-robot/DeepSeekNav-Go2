#!/bin/bash
# DeepSeekNav 启动：复用既有执行栈安全层，只启动 deepseeknav 节点。
#   传感器(相机) → go2_adapter → lidar_guard → safety_limiter → deepseeknav → /mpc/cmd_vel
# 前提：已有链路（adapter/guard/limiter）要么在跑，要么本脚本负责把它们拉起来。
# 用法: ./start_deepseeknav.sh [--dry-run|--arm]
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"                 # .../src/DeepSeekNav
LN_ROOT="${HOME}/wanyi_go2_control"
LN_DEPLOY="$LN_ROOT/deploy"
ORIG_LIMITER="$LN_ROOT/original_lightnav/safety_limiter.py"
GUARD_PY="$LN_DEPLOY/lidar_guard.py"
RUN="${DSNAV_RUN_DIR:-$ROOT/run}"; LOGS="${DSNAV_LOG_DIR:-$ROOT/logs}"
mkdir -p "$RUN" "$LOGS"

[ "${1:-}" = "--arm" ] && ARM=1 || ARM=0

set +u
source /opt/ros/humble/setup.bash
source "$HOME/unitree_ros2/cyclonedds_ws/install/setup.bash" 2>/dev/null
set -u
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
export CYCLONEDDS_HOME="${CYCLONEDDS_HOME:-$LN_ROOT/src/Adaptmodel/third_party/cyclonedds}"
export LD_LIBRARY_PATH="/opt/ros/humble/lib:/opt/ros/humble/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH:-}"
unset ROS_LOCALHOST_ONLY CYCLONEDDS_URI

ROS_PY="/opt/ros/humble/local/lib/python3.10/dist-packages:/opt/ros/humble/lib/python3.10/site-packages"
SDK_SITE="${HOME}/unitree_sdk2py/venv/lib/python3.10/site-packages"
ADAPTER_PP="$LN_ROOT/original_lightnav/go2_adapter:$HOME/unitree_sdk2py/source/unitree_sdk2_python:$SDK_SITE:$ROS_PY"
NODE_PP="$ROS_PY:$ROOT"

log() { echo "[dsnav] $*"; }
running() { [ -f "$RUN/$1.pid" ] && kill -0 "$(cat "$RUN/$1.pid")" 2>/dev/null; }
spawn() {
  local name=$1; shift
  if running "$name"; then log "$name 已在运行，跳过"; return 0; fi
  nohup "$@" > "$LOGS/${name}.log" 2>&1 &
  echo $! > "$RUN/$name.pid"
  log "$name pid=$(cat "$RUN/$name.pid")"
}

# 0) 相机（D435i：RGB + 对齐深度）
if ! pgrep -f "realsense2_camera_node" >/dev/null 2>&1; then
  log "启动 D435i (align_depth)"
  nohup bash -c "source /opt/ros/humble/setup.bash; source $HOME/wanyi_drivers/camera_ws/install/setup.bash; \
    exec ros2 launch realsense2_camera rs_launch.py enable_depth:=true align_depth.enable:=true depth_module.depth_profile:=640x480x15 enable_gyro:=false enable_accel:=false rgb_camera.color_profile:=640x480x15" \
    > "$LOGS/camera.log" 2>&1 & echo $! > "$RUN/camera.pid"
  sleep 6
fi

# 1) adapter（必须用 LightNav 真机验证版：含 ClassicWalk + 死区补偿）
if ! pgrep -f "go2_adapter.adapter_node" >/dev/null 2>&1; then
  log "启动 go2_adapter"
  nohup env PYTHONPATH="$ADAPTER_PP" "$HOME/unitree_sdk2py/venv/bin/python" -m go2_adapter.adapter_node \
    --ros-args -p network_interface:=enP1p1s0 -p dds_domain_id:=0 \
    -p enable_battery:=false -p incoming_rate_hz:=50.0 -p deadband_min_vx:=0.25 \
    -r web/cmd_vel:=web/cmd_vel_safe -r mpc/cmd_vel:=mpc/cmd_vel_safe \
    > "$LOGS/adapter.log" 2>&1 &
  echo $! > "$RUN/adapter.pid"
  sleep 4
fi

# 2) lidar_guard（雷达已拆：extrinsic_calibrated=false 时无点云输出 PASS_UNCALIBRATED 透传；
#    此层在无雷达时不提供雷达拦截，剩余安全层：safety_limiter 限幅 + adapter watchdog + 深度门控）
if ! pgrep -f "lidar_guard.py" >/dev/null 2>&1; then
  log "启动 vln_lidar_guard"
  nohup /usr/bin/python3 "$GUARD_PY" --ros-args \
    -p lidar_topic:=/livox/lidar -p extrinsic_calibrated:=false \
    -p auto_cmd_in:=/mpc/cmd_vel \
    > "$LOGS/guard.log" 2>&1 &
  echo $! > "$RUN/guard.pid"
  sleep 2
fi

# 3) safety_limiter（/mpc/cmd_vel_guarded -> /mpc/cmd_vel_safe）
if ! pgrep -f "safety_limiter.py" >/dev/null 2>&1; then
  log "启动 safety_limiter"
  nohup env PYTHONPATH="$ROS_PY" /usr/bin/python3 "$ORIG_LIMITER" --ros-args \
    -r /web/cmd_vel:=/web/cmd_vel_guarded -r /mpc/cmd_vel:=/mpc/cmd_vel_guarded \
    -p vx_max:=0.30 -p wz_max:=0.60 \
    > "$LOGS/limiter.log" 2>&1 &
  echo $! > "$RUN/limiter.pid"
  sleep 2
fi

# 4) deepseeknav 节点（system python + ROS + numpy/cv2，不需要 torch）
#    api_mode=relay（默认）: NX 不需要任何 API 环境变量，请求写入 relay/outbox，
#    由台式机 scripts/relay_bridge.py --ssh nvidia-3 调 API 后写回 relay/inbox。
#    api_mode=local:  NX 直连 DeepSeek 兼容 API，需在 shell 中 export DEEPSEEK_BASE_URL/MODEL/API_KEY。
#    api_mode=ollama: 慢脑走工作站本机 Ollama (qwen3.5:4b)，无需 API key。
CFG="$ROOT/config/deepseeknav.yaml"
API_MODE="${DEEPSEEKNAV_API_MODE:-$(sed -n 's/^api_mode:[[:space:]]*//p' "$CFG" | head -1)}"
if [ "$ARM" = "1" ]; then
  log "启动 deepseeknav 节点（allow_motion=true，仍受 dry-run/arm 话题与安全链门控）"
  if [ "$API_MODE" = "relay" ] || [ "$API_MODE" = "ollama" ]; then
    nohup env -u DEEPSEEK_BASE_URL -u DEEPSEEK_MODEL -u DEEPSEEK_API_KEY \
      PYTHONPATH="$NODE_PP" /usr/bin/python3 -m deepseeknav.nodes.nav_node --ros-args \
      -p config_path:="$CFG" -p allow_motion:=true -p log_dir:="$LOGS" \
      > "$LOGS/deepseeknav.log" 2>&1 &
  else
    nohup env PYTHONPATH="$NODE_PP" DEEPSEEK_BASE_URL="${DEEPSEEK_BASE_URL:?}" \
      DEEPSEEK_MODEL="${DEEPSEEK_MODEL:?}" DEEPSEEK_API_KEY="${DEEPSEEK_API_KEY:?}" \
      /usr/bin/python3 -m deepseeknav.nodes.nav_node --ros-args \
      -p config_path:="$CFG" -p allow_motion:=true -p log_dir:="$LOGS" \
      > "$LOGS/deepseeknav.log" 2>&1 &
  fi
else
  log "启动 deepseeknav 节点（DRY-RUN，api_mode=$API_MODE）"
  if [ "$API_MODE" = "ollama" ] || [ "$API_MODE" = "relay" ]; then
    nohup env -u DEEPSEEK_BASE_URL -u DEEPSEEK_MODEL -u DEEPSEEK_API_KEY \
      PYTHONPATH="$NODE_PP" /usr/bin/python3 -m deepseeknav.nodes.nav_node --ros-args \
      -p config_path:="$CFG" -p allow_motion:=false -p log_dir:="$LOGS" \
      > "$LOGS/deepseeknav.log" 2>&1 &
  else
    nohup env PYTHONPATH="$NODE_PP" DEEPSEEK_BASE_URL="${DEEPSEEK_BASE_URL:-}" \
      DEEPSEEK_MODEL="${DEEPSEEK_MODEL:-}" DEEPSEEK_API_KEY="${DEEPSEEK_API_KEY:-}" \
      /usr/bin/python3 -m deepseeknav.nodes.nav_node --ros-args \
      -p config_path:="$CFG" -p allow_motion:=false -p log_dir:="$LOGS" \
      > "$LOGS/deepseeknav.log" 2>&1 &
  fi
fi
echo $! > "$RUN/node.pid"

log "启动完成，网页/终端：ros2 topic echo /deepseeknav/status"
