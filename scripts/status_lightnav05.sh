#!/bin/bash
# Read-only readiness probe: ws login against the dedicated port.
# Prints rc/horizon/waypoint_dt_s; exit 0 only when the service answers.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PORT="${LIGHTNAV_PORT:-8051}"
PYTHONPATH="$ROOT" python3 - "$PORT" <<'PY'
import sys
from deepseeknav.lightnav_client import MinimalWebSocket
port = sys.argv[1]
try:
    c = MinimalWebSocket(f"ws://127.0.0.1:{port}", timeout_s=3.0)
    c.connect()
    r = c.request({"action": "login", "data": {"clientId": "status-probe"}})
    c.close()
except Exception as exc:
    print(f"NOT_READY {type(exc).__name__}: {exc}")
    sys.exit(1)
rc = r.get("rc")
print(f"rc={rc} horizon={r.get('horizon')} waypoint_dt_s={r.get('waypoint_dt_s')}")
sys.exit(0 if rc == 0 else 1)
PY
