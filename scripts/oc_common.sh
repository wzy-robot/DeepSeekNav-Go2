#!/bin/bash
# Shared library for the DeepSeekNav one-click start / status / stop / arm tools.
# Source this from the other scripts.  No side effects on source.

# ---- layout --------------------------------------------------------------
OC_SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
OC_ROOT="$(cd "$OC_SCRIPTS/.." && pwd)"
OC_LN_ROOT="${HOME}/wanyi_go2_control"
OC_RUN="${OC_ROOT}/run"
OC_LOGS="${OC_ROOT}/logs"
OC_RUNS="${OC_ROOT}/runs"
OC_CFG="$OC_ROOT/config/deepseeknav.yaml"
OC_GUARD_PY="$OC_LN_ROOT/deploy/lidar_guard.py"
OC_LIMITER_PY="$OC_LN_ROOT/original_lightnav/safety_limiter.py"
OC_LIGHTNAV_PORT="${LIGHTNAV_PORT:-8051}"
OC_GO2_IFACE="${OC_GO2_IFACE:-enP1p1s0}"
OC_LIGHTNAV_MIN_HZ="${OC_LIGHTNAV_MIN_HZ:-5.0}"
OC_CAMERA_MIN_HZ="${OC_CAMERA_MIN_HZ:-3.0}"
mkdir -p "$OC_RUN" "$OC_LOGS" "$OC_RUNS"

oc_source_env() {
  set +u
  source /opt/ros/humble/setup.bash >/dev/null 2>&1
  source "$HOME/unitree_ros2/cyclonedds_ws/install/setup.bash" >/dev/null 2>&1
  if [ -f "$OC_LN_ROOT/deploy/deepseek_env.sh" ]; then
    source "$OC_LN_ROOT/deploy/deepseek_env.sh"
  fi
  set -u
  export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
  export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
  export CYCLONEDDS_HOME="${CYCLONEDDS_HOME:-$OC_LN_ROOT/src/Adaptmodel/third_party/cyclonedds}"
  export LD_LIBRARY_PATH="/opt/ros/humble/lib:/opt/ros/humble/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH:-}"
  export ROS_DISABLE_DAEMON=1
  OC_ROS_PY="/opt/ros/humble/local/lib/python3.10/dist-packages:/opt/ros/humble/lib/python3.10/site-packages"
  OC_SDK_SITE="$HOME/unitree_sdk2py/venv/lib/python3.10/site-packages"
  OC_ADAPTER_PP="$OC_LN_ROOT/original_lightnav/go2_adapter:$HOME/unitree_sdk2py/source/unitree_sdk2_python:$OC_SDK_SITE:$OC_ROS_PY"
  OC_NODE_PP="$OC_ROS_PY:$OC_ROOT"
}

oc_log()  { echo "[oc] $*"; }
oc_ok()   { echo "[oc]   ok    $*"; }
oc_warn() { echo "[oc]   WARN  $*"; }
oc_bad()  { echo "[oc]   FAIL  $*"; }

# pid file alive?
oc_alive() {
  local pid="${1:-}"
  [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}
oc_file_alive() { [ -f "$OC_RUN/$1.pid" ] && oc_alive "$(cat "$OC_RUN/$1.pid" 2>/dev/null)"; }
oc_pid()   { [ -f "$OC_RUN/$1.pid" ] && cat "$OC_RUN/$1.pid" 2>/dev/null; }
oc_clean_stale() {
  if [ -f "$OC_RUN/$1.pid" ] && ! oc_file_alive "$1"; then
    oc_warn "$1: stale pid $(cat "$OC_RUN/$1.pid") -> clearing"
    rm -f "$OC_RUN/$1.pid"
  fi
}
# any process matching a pattern (scoped to OUR components only)
oc_pgrep() { pgrep -f "$1" 2>/dev/null | head -1; }
oc_pids() { pgrep -f "$1" 2>/dev/null; }

oc_proc_etimes() {
  local pid="${1:-}"
  [ -n "$pid" ] && oc_alive "$pid" && ps -o etime= -p "$pid" 2>/dev/null | tr -d ' '
}
oc_proc_rss_kb() {
  local pid="${1:-}"
  [ -n "$pid" ] && oc_alive "$pid" && ps -o rss= -p "$pid" 2>/dev/null | tr -d ' '
}

oc_status_json_field() { # <field> <raw ROS data line>
  local key=$1 raw=$2
  raw=${raw#data:}
  raw=${raw#"${raw%%[![:space:]]*}"}
  raw=${raw#\'}
  raw=${raw%\'}
  raw=${raw#"${raw%%[![:space:]]*}"}
  raw=${raw%"${raw##*[![:space:]]}"}
  printf '%s' "$raw" | /usr/bin/python3 -c '
import json,sys
key=sys.argv[1]
try:
    d=json.load(sys.stdin)
except Exception:
    raise SystemExit(1)
def walk(v):
    if isinstance(v,dict):
        if key in v:
            return v[key], True
        for x in v.values():
            out,found=walk(x)
            if found:
                return out, True
    return None, False
value,found=walk(d)
if not found:
    raise SystemExit(1)
if isinstance(value,bool):
    print(str(value).lower())
elif value is None:
    print("null")
else:
    print(value)
' "$key"
}

oc_twist_is_zero() { # <tolerance> [raw TwistStamped YAML text]
  local tol=${1:-0.001}
  printf '%s' "${2:-}" | /usr/bin/python3 -c '
import sys
import yaml

tol = float(sys.argv[1])
try:
    docs = list(yaml.safe_load_all(sys.stdin.read()))
    if not docs:
        raise SystemExit(1)
    msg = docs[0]
    v = float(msg["twist"]["linear"]["x"])
    w = float(msg["twist"]["angular"]["z"])
except Exception:
    raise SystemExit(1)
sys.exit(0 if abs(v) <= tol and abs(w) <= tol else 1)
' "$tol"
}

oc_spawn() {  # oc_spawn <name> <cmd...>  (detached; survives caller teardown)
  local name=$1; shift
  local launcher=setsid
  command -v setsid >/dev/null 2>&1 || launcher=nohup
  "$launcher" "$@" </dev/null > "$OC_LOGS/${name}.log" 2>&1 &
  echo $! > "$OC_RUN/$name.pid"
  oc_log "launched $name pid=$(cat "$OC_RUN/$name.pid")"
}

# ---- health probes (lightweight) ----------------------------------------
oc_topic_hz() { # <topic> [window] -> avg hz; empty means no data
  local t=$1 w=${2:-3} out
  out=$(timeout 15 ros2 topic hz --spin-time 5 --window "$w" "$t" 2>/dev/null |
        grep 'average rate' | tail -1)
  printf '%s\n' "$out" | sed -n 's/.*average rate:[[:space:]]*\([0-9.]*\).*/\1/p'
}
oc_pub_count() { # <topic> -> publisher count
  timeout 12 ros2 topic info --no-daemon --spin-time 8 "$1" 2>/dev/null \
    | sed -n 's/.*[Pp]ublisher count:[[:space:]]*\([0-9]*\).*/\1/p'
}
oc_echo_once() { # <topic> <type>
  timeout 10 ros2 topic echo --no-daemon --spin-time 5 --once --full-length "$1" "$2" 2>/dev/null |
    head -1
}
oc_echo_full() { # <topic> <type>
  timeout 10 ros2 topic echo --no-daemon --spin-time 5 --once --full-length "$1" "$2" 2>/dev/null |
    head -40
}
oc_echo_field() { # <topic> <type> <field>
  timeout 10 ros2 topic echo --no-daemon --spin-time 5 --once --field "$3" "$1" "$2" 2>/dev/null
}
oc_twist_value() { # <linear_x|angular_z> [raw TwistStamped YAML text]
  local key=$1
  printf '%s' "${2:-}" | /usr/bin/python3 -c '
import sys
import yaml

key = sys.argv[1]
try:
    docs = list(yaml.safe_load_all(sys.stdin.read()))
    if not docs:
        raise SystemExit(1)
    msg = docs[0]
    twist = msg["twist"]
    if key == "linear_x":
        print(float(twist["linear"]["x"]))
    elif key == "angular_z":
        print(float(twist["angular"]["z"]))
    else:
        raise SystemExit(2)
except Exception:
    raise SystemExit(1)
' "$key"
}

oc_port_listeners() {
  local port=$1 out
  out=$(ss -ltn "sport = :$port" 2>/dev/null | grep -v '^State' | head)
  [ -n "$out" ] && { printf '%s\n' "$out"; return 0; }
  /usr/bin/python3 - "$port" <<'PY'
import sys

port = int(sys.argv[1])
for path in ("/proc/net/tcp", "/proc/net/tcp6"):
    try:
        with open(path, encoding="ascii") as fh:
            for line in fh.read().splitlines()[1:]:
                parts = line.split()
                if len(parts) < 10:
                    continue
                local, state = parts[1], parts[3]
                try:
                    listening = int(state, 16) == 10
                    local_port = int(local.rsplit(":", 1)[1], 16)
                except ValueError:
                    continue
                if listening and local_port == port:
                    print(f"LISTEN {path} {local}")
    except OSError:
        pass
PY
}

# LightNav readiness: 0=READY, 1=NOT, 2=LOADING (port open, not ready yet)
oc_lightnav_ready() {
  local probe
  probe=$(bash "$OC_SCRIPTS/status_lightnav05.sh" 2>/dev/null)
  [ $? -eq 0 ] && { printf '%s\n' "$probe"; return 0; }
  oc_port_listeners "$OC_LIGHTNAV_PORT" | grep -q LISTEN && return 2
  return 1
}

oc_mem_avail_mb() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
oc_swap_free_mb() { awk '/SwapFree/{print int($2/1024)}' /proc/meminfo; }

oc_go2_network_ok() {
  ip -o addr show dev "$OC_GO2_IFACE" scope global 2>/dev/null | grep -q 'inet '
}
