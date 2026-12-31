#!/bin/bash
# Read-only aggregate status of the DeepSeekNav stack.  It never cleans stale
# pid files, never calls services, never arms, and never sends motion.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/oc_common.sh"
source "$HERE/oc_components.sh"
oc_source_env

STATUS=0
mark_bad() { oc_bad "$*"; STATUS=1; }

fmt_hz() { local v=${1:-}; [ -n "$v" ] && printf '%s' "$v" || printf 'NO DATA'; }
fmt_num() { local v=${1:-}; [ -n "$v" ] && printf '%s' "$v" || printf 'UNKNOWN'; }
fmt_json() { local v=${1:-}; [ -n "$v" ] && printf '%s' "$v" || printf 'UNKNOWN'; }

echo "=== DeepSeekNav stack status  $(date +%H:%M:%S) ==="
echo "-- components (pid / uptime / RSS) --"
for n in lightnav05 camera adapter limiter guard node; do
  declared=$(oc_pid "$n" 2>/dev/null)
  p=$(oc_component_pid "$n" 2>/dev/null)
  et=$(oc_proc_etimes "$p" 2>/dev/null)
  rss=$(oc_proc_rss_kb "$p" 2>/dev/null)
  if [ -n "$p" ]; then
    printf '  %-12s UP    pid=%-8s uptime=%-10s rss=%s MB\n' \
      "$n" "$p" "${et:-?}" "$([ -n "$rss" ] && awk "BEGIN{printf \"%.1f\", $rss/1024}" || echo '?')"
    [ -n "$declared" ] && [ "$declared" != "$p" ] &&
      printf '               (pid file is stale: %s)\n' "$declared"
  else
    printf '  %-12s DOWN\n' "$n"
    [ -n "$declared" ] && printf '               (pid file is stale: %s)\n' "$declared"
    mark_bad "$n is down"
  fi
done

echo "-- LightNav-0.5 ($OC_LIGHTNAV_PORT; colleague 8050 is not inspected) --"
LN_STATUS=""
if oc_lightnav_ready; then
  LN_STATUS=$(bash "$OC_SCRIPTS/status_lightnav05.sh" 2>/dev/null)
  printf '  READY     %s\n' "$LN_STATUS"
else
  rc=$?
  if [ "$rc" = 2 ]; then
    mark_bad "LightNav-0.5 is loading/not READY"
    echo "  LOADING   port $OC_LIGHTNAV_PORT is open, websocket login is not READY"
  else
    mark_bad "LightNav-0.5 is not READY"
    echo "  DOWN      port $OC_LIGHTNAV_PORT is closed"
  fi
fi

echo "-- ROS2 data flow --"
ODOM_HZ=$(oc_topic_hz /odom 3)
RGB_HZ=$(oc_topic_hz /camera/camera/color/image_raw 3)
DEPTH_HZ=$(oc_topic_hz /camera/camera/aligned_depth_to_color/image_raw 3)
printf '  %-24s %s\n' "/odom Hz" "$(fmt_hz "$ODOM_HZ")"
printf '  %-24s %s\n' "RGB Hz" "$(fmt_hz "$RGB_HZ")"
printf '  %-24s %s\n' "Depth Hz" "$(fmt_hz "$DEPTH_HZ")"
PUB=$(oc_pub_count /mpc/cmd_vel)
printf '  %-24s %s\n' "/mpc/cmd_vel publishers" "$(fmt_num "$PUB")"
CS=$(oc_echo_once /control/source std_msgs/msg/String | sed 's/^data:[[:space:]]*//')
printf '  %-24s %s\n' "control_source" "$(fmt_num "$CS")"
SAFE=$(oc_echo_full /mpc/cmd_vel_safe geometry_msgs/msg/TwistStamped 2>/dev/null)
SAFE_VX=$(oc_twist_value linear_x "$SAFE" 2>/dev/null)
SAFE_WZ=$(oc_twist_value angular_z "$SAFE" 2>/dev/null)
printf '  %-24s vx=%s wz=%s\n' "cmd_vel_safe" "${SAFE_VX:-NO DATA}" "${SAFE_WZ:-NO DATA}"

echo "-- DeepSeekNav node status (dry-run safety) --"
ST=$(oc_node_status 2>/dev/null)
DRY=$(oc_status_json_field dry_run "$ST" 2>/dev/null)
ARMED=$(oc_status_json_field allow_motion "$ST" 2>/dev/null)
STATE=$(oc_status_json_field state "$ST" 2>/dev/null)
TASK=$(oc_status_json_field task "$ST" 2>/dev/null)
printf '  %-24s %s\n' "dry_run" "$(fmt_json "$DRY")"
printf '  %-24s %s\n' "allow_motion" "$(fmt_json "$ARMED")"
printf '  %-24s %s\n' "state" "$(fmt_json "$STATE")"
printf '  %-24s %s\n' "task" "$(fmt_json "${TASK:-<empty>}")"
[ -n "$ST" ] && printf '  raw: %s\n' "$(printf '%s' "$ST" | head -c 1000)"

echo "-- resources --"
printf '  %-24s %s MB\n' "MemAvailable" "$(oc_mem_avail_mb)"
printf '  %-24s %s MB\n' "SwapFree" "$(oc_swap_free_mb)"

echo "-- health verdict --"
awk "BEGIN{exit !((${ODOM_HZ:-0}) >= ${OC_LIGHTNAV_MIN_HZ:-5.0})}" ||
  mark_bad "/odom Hz is ${ODOM_HZ:-NO DATA}"
awk "BEGIN{exit !((${RGB_HZ:-0}) >= ${OC_CAMERA_MIN_HZ:-3.0})}" ||
  mark_bad "RGB Hz is ${RGB_HZ:-NO DATA}"
awk "BEGIN{exit !((${DEPTH_HZ:-0}) >= ${OC_CAMERA_MIN_HZ:-3.0})}" ||
  mark_bad "Depth Hz is ${DEPTH_HZ:-NO DATA}"
[ "$PUB" = 1 ] || mark_bad "/mpc/cmd_vel publisher count should be exactly 1"
printf '%s' "$CS" | rg -q 'disabled' || mark_bad "control_source is not disabled"
[ "$DRY" = true ] || mark_bad "dry_run must be true"
[ "$ARMED" = false ] || mark_bad "allow_motion must be false"
oc_twist_is_zero 0.001 "$SAFE" || mark_bad "cmd_vel_safe must be zero"
oc_control_source_disabled || mark_bad "cannot read a disabled control_source"
oc_node_dry_run_true || mark_bad "DeepSeekNav node is not confirmed dry-run"

if [ "$STATUS" = 0 ]; then
  echo "  PASS: stack is live, dry-run, control disabled, safe output zero"
else
  echo "  FAIL: see the listed items"
fi
exit "$STATUS"

echo "=== DeepSeekNav stack status  $(date +%H:%M:%S) ==="
echo "-- processes (pid  status) --"
for n in lightnav05 camera adapter limiter guard node; do
  oc_clean_stale "$n"
  p=$(oc_pid "$n" 2>/dev/null); st=$(oc_pgrep "$(case $n in
      lightnav05) echo 'ws_server.*--port.*'"$OC_LIGHTNAV_PORT";;
      camera) echo 'realsense2_camera_node';;
      adapter) echo 'go2_adapter.adapter_node';;
      limiter) echo 'safety_limiter.py';;
      guard) echo 'lidar_guard.py';;
      node) echo 'deepseeknav.nodes.nav_node';; esac)")
  if [ -n "${p}${st}" ]; then
    printf '  %-12s UP   pid=%s\n' "$n" "${p:-running}"
  else
    printf '  %-12s DOWN\n' "$n"
  fi
done

echo "-- LightNav-0.5 --"
if oc_lightnav_ready; then echo "  READY (port $OC_LIGHTNAV_PORT)"; else
  oc_port_listeners "$OC_LIGHTNAV_PORT" | rg -q LISTEN \
    && echo "  loading / not ready (port open)" || echo "  NOT RUNNING (port closed)"; fi

echo "-- ros2 health --"
printf '  %-22s %s\n' "/odom Hz" "$(oc_topic_hz /odom nav_msgs/msg/Odometry 3)"
printf '  %-22s %s\n' "RGB Hz" "$(oc_topic_hz /camera/camera/color/image_raw sensor_msgs/msg/Image 3)"
printf '  %-22s %s\n' "depth Hz" "$(oc_topic_hz /camera/camera/aligned_depth_to_color/image_raw sensor_msgs/msg/Image 3)"
printf '  %-22s %s\n' "/mpc/cmd_vel pub" "$(oc_pub_count /mpc/cmd_vel)"
printf '  %-22s %s\n' "control_source" "$(oc_echo_once /control/source std_msgs/msg/String | sed 's/data: //')"
CV=$(oc_echo_once /mpc/cmd_vel_safe geometry_msgs/msg/TwistStamped)
printf '  %-22s %s\n' "cmd_vel_safe" "$(echo "$CV" | tr -d '\n ' | sed 's/linearx:/vx=/;s/angularz:/ wz=/')"

echo "-- node status --"
oc_echo_once /deepseeknav/status std_msgs/msg/String | head -c 240; echo

echo "-- resources --"
printf '  %-22s %s MB\n' "MemAvailable" "$(oc_mem_avail_mb)"
MEMR=$(awk '/SwapFree/{print int($2/1024)}' /proc/meminfo)
printf '  %-22s %s MB\n' "SwapFree" "$MEMR"
