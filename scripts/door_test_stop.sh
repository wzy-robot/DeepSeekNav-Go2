#!/bin/bash
# Stop the current door test / EMERGENCY STOP:
#   1) publish /deepseeknav/arm=false (node stops motion, disarms)
#   2) stop trial driver + rosbag2 (graceful) + monitor + nav node
#   3) run data integrity check + generate test report
# Keeps camera / livox / adapter / limiter / guard running (they are shared infra).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/dsnav_env.sh"
ROOT="$DSNAV_ROOT"
RUN_DIR="${1:-$(cat "$ROOT/run/last_test_run.txt" 2>/dev/null || true)}"

echo "[stop] publishing /deepseeknav/arm false ..."
ros2 topic pub --times 5 --rate 4 /deepseeknav/arm std_msgs/msg/Bool "{data: false}" \
    > /dev/null 2>&1 || true

if [ -n "$RUN_DIR" ] && [ -d "$RUN_DIR" ]; then
  touch "$RUN_DIR/STOP_TRIAL" "$RUN_DIR/STOP_BAG"
  if [ -f "$RUN_DIR/trial.pid" ]; then
    pid="$(cat "$RUN_DIR/trial.pid" 2>/dev/null || true)"
    if [ -n "$pid" ]; then
      for _ in $(seq 1 24); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
      kill -0 "$pid" 2>/dev/null && kill -TERM "$pid" 2>/dev/null
    fi
    rm -f "$RUN_DIR/trial.pid"
  fi
  if [ -f "$RUN_DIR/bag_launcher.pid" ]; then
    pid="$(cat "$RUN_DIR/bag_launcher.pid" 2>/dev/null || true)"
    if [ -n "$pid" ]; then
      for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
      kill -0 "$pid" 2>/dev/null && kill -TERM "$pid" 2>/dev/null
    fi
    rm -f "$RUN_DIR/bag_launcher.pid"
  fi
  if [ -f "$RUN_DIR/monitor.pid" ]; then
    pid="$(cat "$RUN_DIR/monitor.pid" 2>/dev/null || true)"
    [ -n "$pid" ] && kill "$pid" 2>/dev/null || true
    rm -f "$RUN_DIR/monitor.pid"
  fi
fi

bash "$HERE/stop_deepseeknav.sh" >/dev/null 2>&1 || true

if [ -n "$RUN_DIR" ] && [ -d "$RUN_DIR" ]; then
  /usr/bin/python3 "$HERE/check_run_data.py" --run-dir "$RUN_DIR" --json "$RUN_DIR/data_check.json" || true
  /usr/bin/python3 "$HERE/door_test_report.py" --run-dir "$RUN_DIR" --out "$RUN_DIR/test_report.md" || true
  echo "[stop] run_dir=$RUN_DIR"
  echo "[stop] data_check=$RUN_DIR/data_check.json report=$RUN_DIR/test_report.md"
else
  echo "[stop] stopped node (no run dir found)"
fi
