#!/bin/bash
# Stop ONLY DeepSeekNav-owned processes.  Never touches the colleague's 8050
# LightNav-0 stack.  Safe order: hand back control + verify zero speed, then stop
# node -> guard -> limiter -> adapter -> camera [-> LightNav with --all].
# Usage: stop_stack.sh [--all]   (--all also stops LightNav-0.5)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/oc_common.sh"
source "$HERE/oc_components.sh"
oc_source_env
WITH_LN=0
case "${1:-}" in
  --all) WITH_LN=1 ;;
  "") ;;
  *) echo "usage: $0 [--all]"; exit 2 ;;
esac

FAIL=0
stop_component() {
  local name=$1
  oc_stop_name "$name" || FAIL=1
}

echo "=== DeepSeekNav stop (lightnav: $([ "$WITH_LN" = 1 ] && echo stop || echo KEEP)) ==="

# 1) Hand back control via the Adapter services and prove a zero safe output.
if oc_adapter_up; then
  oc_log "handing back control (set_auto=false + /control/stop)"
  timeout 8 ros2 service call /control/set_auto std_srvs/srv/SetBool '{data: false}' \
    2>&1 | tail -1
  timeout 8 ros2 service call /control/stop std_srvs/srv/Trigger '{}' \
    2>&1 | tail -1
fi

oc_wait_control_source_disabled 8 || {
  oc_bad "control_source did not become disabled"
  FAIL=1
}
oc_wait_safe_cmd_zero 8 || {
  oc_bad "cmd_vel_safe did not become/stay zero"
  FAIL=1
}
echo "  control_source: $(oc_echo_once /control/source std_msgs/msg/String | sed 's/^data:[[:space:]]*//')"
echo "  cmd_vel_safe:   $(oc_echo_once /mpc/cmd_vel_safe geometry_msgs/msg/TwistStamped | tr -d '\n ')"

# 2) Reverse dependency order.  Patterns are exact and cannot match 8050.
stop_component node
stop_component guard
stop_component limiter
stop_component adapter
stop_component camera

if [ "$WITH_LN" = 1 ]; then
  stop_component lightnav05
fi

# 3) Confirm no owned ROS publishers remain on the motion input.
PUB=$(oc_pub_count /mpc/cmd_vel)
[ -z "$PUB" ] || [ "$PUB" = 0 ] || {
  oc_bad "/mpc/cmd_vel publisher count is $PUB after stop"
  FAIL=1
}
oc_wait_control_source_disabled 5 || FAIL=1
oc_wait_safe_cmd_zero 5 || FAIL=1

rm -f "$OC_RUN/session" "$OC_RUN/session.env" 2>/dev/null
if [ "$FAIL" = 0 ]; then
  echo "=== stopped. colleague 8050 untouched. ==="
  exit 0
fi
echo "=== stop INCOMPLETE: inspect the remaining owned processes listed above ==="
exit 1

echo "=== DeepSeekNav stop (lightnav: $([ $WITH_LN = 1 ] && echo stop || echo KEEP)) ==="

# safety: hand back control + stop (only via the adapter services we own)
if oc_adapter_up; then
  oc_log "handing back control (set_auto=false) + /control/stop"
  timeout 8 ros2 service call /control/set_auto std_srvs/srv/SetBool "{data: false}" 2>/dev/null | tail -1
  timeout 8 ros2 service call /control/stop  std_srvs/srv/Trigger  "{}" 2>/dev/null | tail -1
  sleep 1
fi
CS=$(oc_echo_once /control/source std_msgs/msg/String)
echo "  control_source: ${CS:-?}"

_stop_pid() { local n=$1 p; p=$(oc_pid "$n" 2>/dev/null)
  [ -n "$p" ] && kill -0 "$p" 2>/dev/null && { kill "$p" 2>/dev/null; sleep 1; kill -9 "$p" 2>/dev/null; oc_log "stopped $n (pid $p)"; }
  rm -f "$OC_RUN/$n.pid"; }
_stop_pat() { local n=$1 pat=$2
  oc_pgrep "$pat" | xargs -r -i sh -c 'kill {} 2>/dev/null; sleep 0.5; kill -9 {} 2>/dev/null' ; oc_log "stopped $n (pattern)"; }

# reverse dependency order
_stop_pid node 2>/dev/null;   oc_node_up  && _stop_pat node 'deepseeknav.nodes.nav_node'
oc_stop_guard() { _stop_pid guard;  oc_guard_up  && _stop_pat guard 'deploy/lidar_guard.py'; }
oc_stop_guard
oc_stop_limiter() { _stop_pid limiter; oc_limiter_up && _stop_pat limiter 'original_lightnav/safety_limiter.py'; }
oc_stop_limiter
_stop_pid adapter 2>/dev/null; oc_adapter_up && _stop_pat adapter 'go2_adapter.adapter_node'
oc_stop_camera
if [ "$WITH_LN" = 1 ]; then oc_stop_lightnav; fi

rm -f "$OC_RUN/session" "$OC_RUN/session.env" 2>/dev/null
echo "=== stopped. colleague 8050 untouched. ==="
