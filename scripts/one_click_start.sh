#!/bin/bash
# DeepSeekNav one-click start.
#
# Default mode is deliberately launch-only.  It reuses live components, starts
# missing components in dependency order, and does not sample ROS topics.  Use
# --check to run the complete health report after launching.
#
# The DeepSeekNav node is always launched in dry-run mode:
#   allow_motion=false, control_source remains Adapter-owned and disabled.
# This script never publishes ARM, set_auto, balance-stand, sit, or motion.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/oc_common.sh"
source "$HERE/oc_components.sh"

RUN_CHECK=0
case "${1:-}" in
  "") ;;
  --check) RUN_CHECK=1 ;;
  *)
    echo "usage: $0 [--check]"
    echo "  default: fast startup only (no complete health checks)"
    echo "  --check: startup, then run scripts/status_all.sh"
    exit 2
    ;;
esac

declare -A COMPONENT_PID=()
declare -A COMPONENT_ACTION=()
FAIL=0

start_component() { # start_component <pid-key> <display> <startup-fn>
  local key=$1 display=$2 fn=$3
  local before after
  before=$(oc_component_pid "$key" 2>/dev/null)
  if ! "$fn"; then
    oc_bad "$display startup failed"
    FAIL=1
    return 1
  fi
  after=$(oc_component_pid "$key" 2>/dev/null)
  COMPONENT_PID[$key]=$after
  if [ -n "$before" ] && [ "$before" = "$after" ]; then
    COMPONENT_ACTION[$key]=REUSE
  else
    COMPONENT_ACTION[$key]=START
  fi
  return 0
}

SESSION="$(date +%Y%m%d_%H%M%S)"
export OC_SESSION="$SESSION"
mkdir -p "$OC_RUN"
echo "$SESSION" > "$OC_RUN/session"

echo "=== DeepSeekNav one-click start  session=$SESSION ==="
T0=$SECONDS
oc_source_env
oc_log "ROS domain=$ROS_DOMAIN_ID  rmw=$RMW_IMPLEMENTATION  Go2 interface=$OC_GO2_IFACE  port=$OC_LIGHTNAV_PORT"

if ! oc_go2_network_ok; then
  oc_bad "Go2 network gate failed: $OC_GO2_IFACE has no global IPv4 address"
  oc_log "run: ip -o addr show dev $OC_GO2_IFACE"
  exit 1
fi
oc_ok "Go2 network interface $OC_GO2_IFACE is configured"

for name in lightnav05 camera adapter limiter guard node; do
  oc_clean_stale "$name"
done

# Launch-only mode: the camera launch function must not sample RGB for 30s.
# The complete data-flow check remains in status_all.sh.
if [ "$RUN_CHECK" = 0 ]; then
  export OC_SKIP_CAMERA_DATA_CHECK=1
  oc_log "mode=launch-only; data/control diagnostics are deferred to status_all.sh"
else
  export OC_SKIP_CAMERA_DATA_CHECK=0
  oc_log "mode=launch + complete health check"
fi

# 1) LightNav-0.5 (the long pole; reuse if READY)
start_component lightnav05 LightNav-0.5 oc_start_lightnav
[ "$FAIL" = 0 ] || { echo "=== ABORT: LightNav not ready ==="; exit 1; }

# 2) camera (RGB + aligned depth)
start_component camera D435i oc_start_camera

# 3) Adapter
start_component adapter go2_adapter oc_start_adapter

# 4) SafetyLimiter
start_component limiter safety_limiter oc_start_limiter

# 5) LidarGuard
start_component guard lidar_guard oc_start_guard

# 6) DeepSeekNav node (always dry-run)
start_component node deepseeknav_node oc_start_node

{
  echo "session=$SESSION"
  echo "started_at=$(date -Is)"
  echo "elapsed_s=$((SECONDS - T0))"
  echo "mode=$([ "$RUN_CHECK" = 1 ] && echo launch+check || echo launch-only)"
  echo "startup_health_checks=$RUN_CHECK"
  echo "dry_run_configured=true"
  echo "allow_motion_configured=false"
  for name in lightnav05 camera adapter limiter guard node; do
    printf '%s_pid=%s\n' "$name" "${COMPONENT_PID[$name]:-UNKNOWN}"
    printf '%s_action=%s\n' "$name" "${COMPONENT_ACTION[$name]:-FAILED}"
  done
  echo "fail=$FAIL"
} > "$OC_RUN/session.env"

echo "ELAPSED_S=$((SECONDS - T0))"
for name in lightnav05 camera adapter limiter guard node; do
  printf 'COMPONENT %-14s action=%-6s pid=%s\n' \
    "$name" "${COMPONENT_ACTION[$name]:-FAILED}" "${COMPONENT_PID[$name]:-NONE}"
done

if [ "$FAIL" != 0 ]; then
  echo "START INCOMPLETE - see FAIL lines above"
  exit 1
fi

if [ "$RUN_CHECK" = 1 ]; then
  echo "=== complete health check ==="
  bash "$HERE/status_all.sh"
  STATUS_RC=$?
  [ "$STATUS_RC" = 0 ] || {
    echo "ONE-CLICK START COMPLETE (health check FAILED)"
    exit 1
  }
fi

echo "ONE-CLICK START COMPLETE"
exit 0
