#!/bin/bash
# Start one DeepSeekNav door test in DRY-RUN (disarmed) state + recorders.
#   bash scripts/door_test_start.sh <01|02|03>
# It NEVER arms the robot: motion is enabled separately with door_test_arm.sh.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/dsnav_env.sh"
ROOT="$DSNAV_ROOT"

TASK_ID="${1:-}"
[ -z "$TASK_ID" ] && { echo "usage: $0 <01|02|03>"; exit 2; }
shift || true
MAX_OVERRIDE=""
SKIP_PREFLIGHT=0
NO_BAG=0
while [ $# -gt 0 ]; do
  case "$1" in
    --max-seconds) MAX_OVERRIDE="$2"; shift 2 ;;
    --skip-preflight) SKIP_PREFLIGHT=1; shift ;;
    --no-bag) NO_BAG=1; shift ;;
    *) echo "[start] unknown arg $1"; exit 2 ;;
  esac
done

TASKS="$ROOT/config/door_test_tasks.json"
[ -f "$TASKS" ] || { echo "[start] missing $TASKS"; exit 2; }
mapfile -t TINFO < <(/usr/bin/python3 - "$TASKS" "$TASK_ID" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))["tasks"]
t = d.get(sys.argv[2])
if t is None:
    sys.exit(3)
print(t["instruction"])
print(int(t.get("max_seconds", 180)))
PY
)
if [ "${#TINFO[@]}" -lt 2 ]; then echo "[start] unknown task id '$TASK_ID' (use 01/02/03)"; exit 2; fi
INSTR="${TINFO[0]}"
MAXS="${MAX_OVERRIDE:-${TINFO[1]}}"

# refuse to start when a DeepSeekNav node or another trial is already running
if pgrep -f "deepseeknav.nodes.nav_node" >/dev/null 2>&1; then
  echo "[start] a deepseeknav nav_node is already running; run door_test_stop.sh first"; exit 1
fi
if pgrep -f "scripts/run_trial.py" >/dev/null 2>&1; then
  echo "[start] a trial driver is already running; run door_test_stop.sh first"; exit 1
fi

RUN_DIR="$ROOT/runs/door_test_${TASK_ID}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR/logs" "$ROOT/run"
echo "$RUN_DIR" > "$ROOT/run/last_test_run.txt"
echo "[start] task=$TASK_ID max_seconds=$MAXS run_dir=$RUN_DIR"
echo "[start] instruction: $INSTR"

# ---- 1) preflight (read-only): algorithm/config, sensors, conflicts, disk, API
if [ "$SKIP_PREFLIGHT" = "0" ]; then
  /usr/bin/python3 "$HERE/door_test_preflight.py" --config "$ROOT/config/deepseeknav.yaml" \
      --seconds 8 --json "$RUN_DIR/preflight.json" --api-check || {
    echo "[start] PREFLIGHT FAILED - nothing started. See $RUN_DIR/preflight.json"; exit 1; }
else
  echo "[start] preflight skipped by flag"
fi

# ---- 2) rosbag2 raw recorder (separate process; graceful SIGINT via stop-file)
if [ "$NO_BAG" = "0" ]; then
  bash "$HERE/record_bag.sh" --out-dir "$RUN_DIR/bag" --stop-file "$RUN_DIR/STOP_BAG" \
      --duration $((MAXS + 120)) > "$RUN_DIR/logs/bag.out" 2>&1 &
  echo $! > "$RUN_DIR/bag_launcher.pid"
  sleep 1
fi

# ---- 3) DeepSeekNav node in DRY-RUN (allow_motion=false), per-run log dir
DSNAV_LOG_DIR="$RUN_DIR/logs" DSNAV_RUN_DIR="$ROOT/run" \
  bash "$HERE/start_deepseeknav.sh" > "$RUN_DIR/logs/start_node.out" 2>&1
if ! pgrep -f "deepseeknav.nodes.nav_node" >/dev/null 2>&1; then
  echo "[start] nav_node failed to start; see $RUN_DIR/logs/start_node.out and start_node.log"
  tail -5 "$RUN_DIR/logs/start_node.out" 2>/dev/null
  exit 1
fi
# wait until status shows node alive & disarmed
READY=0
for _ in $(seq 1 15); do
  S="$(timeout 3 ros2 topic echo --once --full-length /deepseeknav/status 2>/dev/null || true)"
  if echo "$S" | grep -q '"allow_motion"'; then READY=1; break; fi
  sleep 1
done
if [ "$READY" != "1" ]; then
  echo "[start] nav_node did not publish /deepseeknav/status"; exit 1
fi
echo "$S" | grep -q '"allow_motion": true' && { echo "[start] node is ARMED unexpectedly; stopping"; bash "$HERE/door_test_stop.sh" "$RUN_DIR"; exit 1; }

# ---- 4) live monitor (background, log file)
/usr/bin/python3 "$HERE/door_test_monitor.py" --out "$RUN_DIR/monitor.log" --every 2.0 \
    > /dev/null 2>&1 &
echo $! > "$RUN_DIR/monitor.pid"

# ---- 5) trial driver: records status/odom/cmd/safe/rgb/depth/lidar/video; WAITS for arm
PYTHONPATH="$DSNAV_PYTHONPATH" /usr/bin/python3 "$HERE/run_trial.py" \
    --instruction "$INSTR" --out-dir "$RUN_DIR" --max-seconds "$MAXS" \
    --no-auto-arm --wait-arm-timeout 1800 --stop-file "$RUN_DIR/STOP_TRIAL" \
    > "$RUN_DIR/logs/trial.out" 2>&1 &
echo $! > "$RUN_DIR/trial.pid"

sleep 1
echo "[start] started (DISARMED / dry-run). Nothing moves until you arm explicitly."
echo "  run_dir : $RUN_DIR"
echo "  monitor : tail -f $RUN_DIR/monitor.log"
echo "  ARM     : bash $HERE/door_test_arm.sh"
echo "  STOP    : bash $HERE/door_test_stop.sh"
