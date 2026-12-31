#!/bin/bash
# 停止 DeepSeekNav（只停本项目节点；默认不动 LightNav/Adaptmodel 的既有进程）
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
RUN="$ROOT/run"
STOP_ALL="${1:-}"
for n in node; do
  if [ -f "$RUN/$n.pid" ]; then
    pid="$(cat "$RUN/$n.pid")"
    if kill -0 "$pid" 2>/dev/null; then kill "$pid"; sleep 1; fi
    rm -f "$RUN/$n.pid"
    echo "[dsnav] stopped $n"
  fi
done
pkill -f "deepseeknav.nodes.nav_node" 2>/dev/null && echo "[dsnav] forced stop deepseeknav"
if [ "$STOP_ALL" = "--all" ]; then
  for n in camera guard limiter adapter; do
    if [ -f "$RUN/$n.pid" ]; then
      pid="$(cat "$RUN/$n.pid")"
      kill "$pid" 2>/dev/null
      rm -f "$RUN/$n.pid"
      echo "[dsnav] stopped $n"
    fi
  done
fi
