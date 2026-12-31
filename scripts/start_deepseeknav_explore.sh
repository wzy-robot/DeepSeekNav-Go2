#!/bin/bash
# Staged bring-up for the explore architecture (DeepSeek slow brain +
# LightNav-0.5 bf16 fast brain on port 8051 + local execution layer).
# Stages are explicit: nothing here loads the model except `service`, and the
# node stage never touches LightNav.  Robot-day order:
#   preflight -> service -> ready -> node -> status -> (operator task topic)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PORT="${LIGHTNAV_PORT:-8051}"
STAGE="${1:-help}"

case "$STAGE" in
  preflight)
    bash "$HERE/lightnav05_preflight.sh" ;;
  service)
    bash "$HERE/start_lightnav05.sh" ;;
  ready)
    for _ in $(seq 1 60); do
      if bash "$HERE/status_lightnav05.sh" >/dev/null 2>&1; then
        echo "[explore] LightNav-0.5 ready on port $PORT"
        exit 0
      fi
      sleep 3
    done
    echo "[explore] LightNav-0.5 NOT ready within 180s; check logs/lightnav05_*.log"
    exit 1 ;;
  node)
    # Robot day only: brings up camera/adapter/guard/limiter + deepseeknav node.
    bash "$HERE/start_deepseeknav.sh" "${2:-}" ;;
  status)
    if command -v ros2 >/dev/null 2>&1; then
      timeout 5 ros2 topic echo --once /deepseeknav/status 2>/dev/null | head -40
    else
      tail -5 "$ROOT/logs/deepseeknav.log" 2>/dev/null
    fi ;;
  stop)
    bash "$HERE/stop_lightnav05.sh" ;;
  *)
    cat <<EOF
usage: bash scripts/start_deepseeknav_explore.sh {preflight|service|ready|node [ --arm]|status|stop}
  preflight  read-only memory/port/weights check (never starts anything)
  service    start LightNav-0.5 full-bf16 ws service on port $PORT
  ready      wait until the ws service answers login
  node       start robot stack + deepseeknav node (robot day; --arm optional)
  status     one-shot /deepseeknav/status readout
  stop       stop ONLY our LightNav-0.5 process
task entry: ros2 topic pub --once /deepseeknav/instruction std_msgs/msg/String '{data: "带我去办公室内的桌子那里。"}'
EOF
    ;;
esac
