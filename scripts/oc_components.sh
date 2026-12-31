#!/bin/bash
# Per-component idempotent start / stop + health gates.  Sourced by
# one_click_start.sh / stop_stack.sh.  Requires oc_common.sh already sourced.

# ---- LightNav-0.5 (8051, OUR model; the colleague owns 8050) --------------
oc_component_pattern() {
  case "$1" in
    lightnav05) echo 'lightnav.serving.ws_server.*--port.*'"$OC_LIGHTNAV_PORT" ;;
    camera) echo 'realsense2_camera_node' ;;
    adapter) echo 'go2_adapter.adapter_node' ;;
    limiter) echo 'original_lightnav/safety_limiter.py' ;;
    guard) echo 'deploy/lidar_guard.py' ;;
    node) echo 'deepseeknav.nodes.nav_node' ;;
    *) return 2 ;;
  esac
}

oc_component_pid() {
  local name=$1 pid pat
  pid=$(oc_pid "$name" 2>/dev/null)
  [ -n "$pid" ] && oc_alive "$pid" && { printf '%s\n' "$pid"; return 0; }
  pat=$(oc_component_pattern "$name") || return 2
  pid=$(oc_pgrep "$pat")
  [ -n "$pid" ] && oc_alive "$pid" && { printf '%s\n' "$pid"; return 0; }
  return 1
}

oc_component_up() { oc_component_pid "$1" >/dev/null; }

oc_stop_name() { # oc_stop_name <name> [exact pattern]
  local name=$1 pid pat p
  pat=${2:-}
  [ -z "$pat" ] && pat=$(oc_component_pattern "$name") || return 2
  pid=$(oc_pid "$name" 2>/dev/null)
  oc_alive "$pid" && {
    kill "$pid" 2>/dev/null
    sleep 1
    oc_alive "$pid" && kill -9 "$pid" 2>/dev/null
  }
  for p in $(oc_pids "$pat"); do
    oc_alive "$p" && {
      kill "$p" 2>/dev/null
      sleep 1
      oc_alive "$p" && kill -9 "$p" 2>/dev/null
      oc_log "stopped $name (pid $p)"
    }
  done
  sleep 0.5
  if oc_pids "$pat" | grep -q .; then
    oc_bad "$name is still present: $(oc_pids "$pat" | tr '\n' ' ')"
    rm -f "$OC_RUN/$name.pid"
    return 1
  fi
  rm -f "$OC_RUN/$name.pid"
  oc_log "stopped $name"
  return 0
}

oc_lightnav_up() { oc_component_up lightnav05; }

oc_start_lightnav() {
  oc_clean_stale lightnav05
  local st=1
  if oc_lightnav_ready; then
    oc_ok "LightNav-0.5 READY (reuse, no reload)"
    return 0
  fi
  st=$?
  if [ "$st" = 2 ]; then
    oc_log "LightNav-0.5 loading on $OC_LIGHTNAV_PORT, waiting..."
  else
    oc_log "LightNav-0.5 down, launching (full bf16, preflight-guarded)"
    bash "$OC_SCRIPTS/start_lightnav05.sh" || {
      oc_bad "LightNav-0.5 launcher failed"
      return 1
    }
  fi
  local t0=$SECONDS
  while [ $((SECONDS - t0)) -lt "${LN_READY_TIMEOUT:-360}" ]; do
    oc_lightnav_ready && { oc_ok "LightNav-0.5 READY (port $OC_LIGHTNAV_PORT)"; return 0; }
    sleep 5
  done
  oc_bad "LightNav-0.5 not READY within timeout"
  ls -1t "$OC_LOGS"/lightnav05_*.log 2>/dev/null | head -1 |
    xargs -r tail -20
  return 1
}

oc_stop_lightnav() {
  oc_stop_name lightnav05
}

# ---- D435i camera (RGB + aligned depth) ---------------------------------
oc_camera_up() { oc_component_up camera; }

oc_start_camera() {
  oc_clean_stale camera
  if oc_camera_up; then
    if [ -z "${OC_FORCE_CAMERA:-}" ]; then oc_ok "D435i camera running (reuse)"; return 0; fi
  fi
  oc_log "launching D435i (align_depth)"
  oc_spawn camera bash -c \
    "source /opt/ros/humble/setup.bash;
     source '$HOME/wanyi_drivers/camera_ws/install/setup.bash';
     exec ros2 launch realsense2_camera rs_launch.py enable_depth:=true align_depth.enable:=true \
       depth_module.depth_profile:=640x480x15 enable_gyro:=false enable_accel:=false \
       rgb_camera.color_profile:=640x480x15"
  local rgbhz
  for _ in $(seq 1 15); do
    sleep 2
    oc_camera_up || {
      oc_bad "D435i launch process exited"
      tail -20 "$OC_LOGS/camera.log" 2>/dev/null
      return 1
    }
    if [ "${OC_SKIP_CAMERA_DATA_CHECK:-0}" = 1 ]; then
      # Launch-only contract: verify the launch process remains alive, then
      # leave RGB/Depth/Odom diagnostics to status_all.sh.
      oc_ok "D435i launch process is alive; RGB/Depth check deferred"
      return 0
    fi
    rgbhz=$(oc_topic_hz /camera/camera/color/image_raw 15)
    [ -n "$rgbhz" ] && awk "BEGIN{exit !($rgbhz > 1)}" && { oc_ok "RGB ${rgbhz}Hz flowing"; return 0; }
  done
  oc_bad "RGB not flowing after 30s"
  tail -20 "$OC_LOGS/camera.log" 2>/dev/null
  return 1
}
oc_stop_camera() {
  oc_stop_name camera
}

# ---- go2_adapter --------------------------------------------------------
oc_adapter_up() { oc_component_up adapter; }

oc_start_adapter() {
  oc_clean_stale adapter
  oc_adapter_up && { oc_ok "go2_adapter running (reuse)"; return 0; }
  oc_log "launching go2_adapter"
  oc_spawn adapter env PYTHONPATH="$OC_ADAPTER_PP" "$HOME/unitree_sdk2py/venv/bin/python" -m go2_adapter.adapter_node \
    --ros-args -p network_interface:="$OC_GO2_IFACE" -p dds_domain_id:=0 \
    -p enable_battery:=false -p incoming_rate_hz:=50.0 -p deadband_min_vx:=0.25 \
    -r web/cmd_vel:=web/cmd_vel_safe -r mpc/cmd_vel:=mpc/cmd_vel_safe
  local t0=$SECONDS
  while [ $((SECONDS - t0)) -lt 20 ]; do
    oc_adapter_up && {
      oc_ok "go2_adapter up"
      return 0
    }
    sleep 1
  done
  oc_bad "adapter failed"
  tail -20 "$OC_LOGS/adapter.log" 2>/dev/null
  return 1
}

oc_control_source_disabled() {
  local cs
  cs=$(oc_echo_once /control/source std_msgs/msg/String 2>/dev/null)
  printf '%s' "$cs" | grep -q 'disabled'
}

oc_safe_cmd_zero() {
  local safe
  safe=$(oc_echo_full /mpc/cmd_vel_safe geometry_msgs/msg/TwistStamped 2>/dev/null)
  [ -n "$safe" ] && oc_twist_is_zero 0.001 "$safe"
}

oc_wait_safe_cmd_zero() { # timeout seconds
  local t0=$SECONDS
  local limit=${1:-8}
  while [ $((SECONDS - t0)) -lt "$limit" ]; do
    oc_safe_cmd_zero && return 0
    sleep 0.5
  done
  return 1
}

oc_wait_control_source_disabled() { # timeout seconds
  local t0=$SECONDS
  local limit=${1:-8}
  while [ $((SECONDS - t0)) -lt "$limit" ]; do
    oc_control_source_disabled && return 0
    sleep 0.5
  done
  return 1
}

# ---- safety_limiter -----------------------------------------------------
oc_limiter_up() { oc_component_up limiter; }

oc_start_limiter() {
  oc_clean_stale limiter
  oc_limiter_up && { oc_ok "safety_limiter running (reuse)"; return 0; }
  oc_log "launching safety_limiter"
  oc_spawn limiter env PYTHONPATH="$OC_ROS_PY" /usr/bin/python3 "$OC_LIMITER_PY" --ros-args \
    -r /web/cmd_vel:=/web/cmd_vel_guarded -r /mpc/cmd_vel:=/mpc/cmd_vel_guarded \
    -p vx_max:=0.30 -p wz_max:=0.60
  local t0=$SECONDS
  while [ $((SECONDS - t0)) -lt 15 ]; do
    oc_limiter_up && { oc_ok "safety_limiter up"; return 0; }
    sleep 1
  done
  oc_bad "safety_limiter failed"
  tail -20 "$OC_LOGS/limiter.log" 2>/dev/null
  return 1
}

# ---- lidar_guard --------------------------------------------------------
oc_guard_up() { oc_component_up guard; }

oc_start_guard() {
  oc_clean_stale guard
  oc_guard_up && { oc_ok "lidar_guard running (reuse)"; return 0; }
  oc_log "launching lidar_guard (lidar removed -> PASS_UNCALIBRATED)"
  oc_spawn guard /usr/bin/python3 "$OC_GUARD_PY" --ros-args \
    -p lidar_topic:=/livox/lidar -p extrinsic_calibrated:=false -p auto_cmd_in:=/mpc/cmd_vel
  local t0=$SECONDS
  while [ $((SECONDS - t0)) -lt 15 ]; do
    oc_guard_up && { oc_ok "lidar_guard up"; return 0; }
    sleep 1
  done
  oc_bad "lidar_guard failed"
  tail -20 "$OC_LOGS/guard.log" 2>/dev/null
  return 1
}

# ---- DeepSeekNav node (dry-run default) ---------------------------------
oc_node_up() { oc_component_up node; }

oc_node_status() {
  local raw
  raw=$(oc_echo_once /deepseeknav/status std_msgs/msg/String 2>/dev/null)
  [ -n "$raw" ] && printf '%s\n' "$raw"
}

oc_node_dry_run_true() {
  local raw value
  raw=$(oc_node_status)
  [ -n "$raw" ] || return 1
  value=$(oc_status_json_field dry_run "$raw" 2>/dev/null)
  [ "$value" = true ]
}

oc_node_allow_motion_false() {
  local raw value
  raw=$(oc_node_status)
  [ -n "$raw" ] || return 1
  value=$(oc_status_json_field allow_motion "$raw" 2>/dev/null)
  [ "$value" = false ]
}

oc_rotate_node_log() {
  local stamp
  stamp=$(date +%Y%m%d_%H%M%S)
  [ -f "$OC_LOGS/node.log" ] && mv "$OC_LOGS/node.log" "$OC_LOGS/node_${stamp}.log"
  rm -f "$OC_LOGS/node_exit.log"
}

oc_start_node() {
  oc_clean_stale node
  oc_node_up && { oc_ok "deepseeknav node running (reuse)"; return 0; }
  oc_log "launching deepseeknav node (DRY-RUN allow_motion:=false)"
  oc_rotate_node_log
  oc_spawn node bash -c \
    "export PYTHONUNBUFFERED=1 PYTHONDEVMODE=1 PYTHONPATH='$OC_NODE_PP'
     rc=0
     /usr/bin/python3 -u -m deepseeknav.nodes.nav_node --ros-args \\
       -p config_path:='$OC_CFG' -p allow_motion:=false -p log_dir:='$OC_LOGS' || rc=\$?
     printf 'exit=%s time=%s\\n' \"\$rc\" \"\$(date -Is)\" >> '$OC_LOGS/node_exit.log'
     exit \"\$rc\""
  local t0=$SECONDS
  while [ $((SECONDS - t0)) -lt 20 ]; do
    if oc_node_up && oc_node_status | grep -q .; then
      oc_ok "deepseeknav node up (dry-run)"
      return 0
    fi
    sleep 1
  done
  oc_bad "deepseeknav node failed to start"
  tail -30 "$OC_LOGS/node.log" "$OC_LOGS/node_exit.log" 2>/dev/null
  return 1
}
