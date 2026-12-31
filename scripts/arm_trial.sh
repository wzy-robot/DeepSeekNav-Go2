#!/bin/bash
# ARM gate: verify the live stack, sensors, authority, and zero command before arming.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/oc_common.sh"
source "$HERE/oc_components.sh"
oc_source_env
CONFIRM=0; [ "${1:-}" = "--confirm" ] && CONFIRM=1
GATE=0
gate() { local label=$1; shift; if "$@"; then oc_ok "$label"; else oc_bad "$label"; GATE=1; fi; }
hz_at_least() { awk -v hz="${1:-0}" -v minimum="$2" 'BEGIN { exit !(hz >= minimum) }'; }
num_zero() { awk -v x="${1:-invalid}" 'BEGIN { if (x !~ /^-?[0-9]+([.][0-9]+)?$/) exit 1; exit !((x+0) >= -0.001 && (x+0) <= 0.001) }'; }
status_field() {
  local key=$1
  printf '%s' "$ST" | /usr/bin/python3 -c 'import json,sys; key=sys.argv[1]; d=json.load(sys.stdin); 
def find(x):
 if isinstance(x,dict):
  if key in x:return x[key],True
  for y in x.values():
   v,ok=find(y)
   if ok:return v,True
 if isinstance(x,list):
  for y in x:
   v,ok=find(y)
   if ok:return v,True
 return None,False
v,ok=find(d)
if ok and v is not None: print(str(v).lower() if isinstance(v,bool) else v)' "$key"
}

echo "=== ARM gate  $(date +%H:%M:%S) ==="
echo "[1] one-click stack READY"
gate "LightNav-0.5 READY" oc_lightnav_ready
RGBHZ=$(oc_topic_hz /camera/camera/color/image_raw 3)
DEPTHHZ=$(oc_topic_hz /camera/camera/aligned_depth_to_color/image_raw 3)
ODOMHZ=$(oc_topic_hz /odom 3)
gate "camera RGB>=5Hz (${RGBHZ:-0}Hz)" hz_at_least "$RGBHZ" 5
gate "camera Depth>=3Hz (${DEPTHHZ:-0}Hz)" hz_at_least "$DEPTHHZ" 3
gate "odom>=5Hz (${ODOMHZ:-0}Hz)" hz_at_least "$ODOMHZ" 5
gate "adapter running" oc_adapter_up
gate "safety_limiter running" oc_limiter_up
gate "lidar_guard running" oc_guard_up
gate "deepseeknav node running" oc_node_up
PUB=$(oc_pub_count /mpc/cmd_vel)
gate "/mpc/cmd_vel publisher==1 (${PUB:-0})" test "${PUB:-}" = 1

echo "[2] control authority"
gate "control_source disabled" oc_control_source_disabled
gate "cmd_vel_safe is zero" oc_safe_cmd_zero

echo "[3] Go2 DDS state reachable (read-only probe)"
DDS=$(cd "$OC_LN_ROOT" && CYCLONEDDS_HOME="$OC_LN_ROOT/src/Adaptmodel/third_party/cyclonedds" LD_LIBRARY_PATH="/opt/ros/humble/lib:/opt/ros/humble/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH:-}" timeout 12 "$HOME/unitree_sdk2py/venv/bin/python3" src/Adaptmodel/adaptmodel_nx/scripts/probe_state.py 2>&1 | head -8)
if printf '%s' "$DDS" | grep -q 'mode_type'; then oc_ok "Go2 sportmodestate readable"; else oc_bad "Go2 sportmodestate readable"; GATE=1; fi
printf '%s\n' "$DDS" | sed 's/^/    /'

echo "[4] node ARM state machine idle & not armed"
ST=$(timeout 10 ros2 topic echo --no-daemon --spin-time 3 --once --field data /deepseeknav/status std_msgs/msg/String 2>/dev/null | sed '/^---$/d' | tr -d '\n' || true)
DRY=$(status_field dry_run); ALLOW=$(status_field allow_motion); SUBTOTAL=$(status_field subtask_total); AHEAD=$(status_field waypoints_ahead)
test "$DRY" = true && oc_ok "node dry_run==true" || { oc_bad "node dry_run==true"; GATE=1; }
test "$ALLOW" = false && oc_ok "node allow_motion==False" || { oc_bad "node allow_motion==False"; GATE=1; }
test "$SUBTOTAL" = 0 && oc_ok "no active task (subtask_total 0)" || { oc_bad "no active task (subtask_total 0)"; GATE=1; }
if [ -z "$AHEAD" ] || [ "$AHEAD" = 0 ]; then oc_ok "no stale waypoints ahead"; else oc_bad "no stale waypoints ahead ($AHEAD)"; GATE=1; fi

echo "[5] dry-run motion audit"
CMDVX=$(oc_echo_field /mpc/cmd_vel geometry_msgs/msg/TwistStamped twist.linear.x | sed '/^---$/d' | tr -d '[:space:]')
CMDWZ=$(oc_echo_field /mpc/cmd_vel geometry_msgs/msg/TwistStamped twist.angular.z | sed '/^---$/d' | tr -d '[:space:]')
gate "/mpc/cmd_vel linear is zero (${CMDVX:-missing})" num_zero "$CMDVX"
gate "/mpc/cmd_vel angular is zero (${CMDWZ:-missing})" num_zero "$CMDWZ"

echo "=== GATE: $([ "$GATE" = 0 ] && echo PASS || echo BLOCKED) ==="
if [ "$GATE" = 1 ]; then echo "refusing to arm: fix the FAIL lines above."; exit 2; fi
if [ "$CONFIRM" = 0 ]; then echo "GATE PASSED. DRY gate only — nothing armed."; exit 0; fi

echo ">>> OPERATOR --confirm: publishing /deepseeknav/arm=true (node arm sequence)"
export PYTHONPATH="$OC_NODE_PP"
/usr/bin/python3 - <<'PY'
import rclpy, time
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from std_msgs.msg import Bool
rclpy.init()
class P(Node):
 def __init__(self):
  super().__init__('arm_publish')
  q=QoSProfile(depth=10,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL)
  self.pub=self.create_publisher(Bool,'/deepseeknav/arm',q)
p=P(); time.sleep(1.2)
for _ in range(3):
 p.pub.publish(Bool(data=True)); rclpy.spin_once(p,timeout_sec=.2); time.sleep(.3)
p.destroy_node(); rclpy.shutdown(); print('arm request published')
PY
