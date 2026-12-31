#!/bin/bash
# Stop ONLY the LightNav-0.5 process we started (pid file + cmdline/port match).
# Never touches the 8050 service or any other process.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PORT="${LIGHTNAV_PORT:-8051}"
PID="$(cat "$ROOT/run/lightnav05.pid" 2>/dev/null || true)"
if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
  CMD="$(tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null || true)"
  case "$CMD" in
    *lightnav-serve*"$PORT"*)
      kill "$PID" && echo "[ln05] stopped pid=$PID port=$PORT" ;;
    *)
      echo "[ln05] pid $PID is not our lightnav-serve on port $PORT; left alone" ;;
  esac
else
  echo "[ln05] not running (no live pid)"
fi
