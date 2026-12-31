#!/bin/bash
# Explicit motion enable for a prepared door test (separate from start).
# Re-runs the sensor/conflict preflight, then publishes /deepseeknav/arm = true.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/dsnav_env.sh"
ROOT="$DSNAV_ROOT"
RUN_DIR="$(cat "$ROOT/run/last_test_run.txt" 2>/dev/null || true)"
[ -n "$RUN_DIR" ] && [ -d "$RUN_DIR" ] || { echo "[arm] no prepared run (run door_test_start.sh first)"; exit 2; }

echo "[arm] quick preflight ..."
/usr/bin/python3 "$HERE/door_test_preflight.py" --config "$ROOT/config/deepseeknav.yaml" \
    --seconds 5 --quiet --json "$RUN_DIR/preflight_arm.json" || {
  echo "[arm] BLOCKED: preflight failed, robot stays disarmed. See $RUN_DIR/preflight_arm.json"; exit 1; }

echo "[arm] publishing /deepseeknav/arm true (5x)"
ros2 topic pub --times 5 --rate 2 /deepseeknav/arm std_msgs/msg/Bool "{data: true}" \
    > "$RUN_DIR/logs/arm_pub.log" 2>&1
OK=0
for _ in $(seq 1 10); do
  S="$(timeout 3 ros2 topic echo --once --full-length /deepseeknav/status 2>/dev/null || true)"
  if echo "$S" | grep -q '"allow_motion": true'; then OK=1; break; fi
  sleep 0.5
done
if [ "$OK" = "1" ]; then
  echo "[arm] ARMED: allow_motion=true; the trial driver will now publish the instruction."
  echo "[arm] stop with: bash $HERE/door_test_stop.sh"
  echo "$(date +%s) armed" >> "$RUN_DIR/arm.log"
  exit 0
fi
echo "[arm] FAILED to confirm allow_motion=true; robot remains disarmed. Check $RUN_DIR/logs/"
exit 1
