#!/bin/bash
# Read-only preflight for the LightNav-0.5 BF16 service (dedicated port).
# Checks memory / swap / port / weights / env.  NEVER kills processes, NEVER
# touches swap or the 8050 service, NEVER loads the model.  Exit 1 = do not start.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LN_ROOT="${HOME}/wanyi_go2_control/src/lightnav"
MODEL="$LN_ROOT/models/LightNav-0.5"
PORT="${LIGHTNAV_PORT:-8051}"
MIN_AVAIL_MB="${LN05_MIN_AVAIL_MB:-10240}"   # weights 8.47GiB + runtime headroom
fail=0
say() { echo "[preflight] $*"; }

for f in config.json tokenizer.json processor_config.json \
         model.safetensors.index.json action_tokenizer/vlnce/manifest.json; do
  [ -f "$MODEL/$f" ] || { say "MISSING weights file: $f"; fail=1; }
done
st=$(find "$MODEL" -maxdepth 1 -name '*.safetensors' -size +8G 2>/dev/null | head -1)
[ -n "$st" ] || { say "no >8GiB safetensors (full bf16 weights) in $MODEL"; fail=1; }

avail_kb=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
[ "$avail_kb" -ge $((MIN_AVAIL_MB * 1024)) ] \
  || { say "MemAvailable $((avail_kb / 1024))MB < required ${MIN_AVAIL_MB}MB"; fail=1; }
say "MemAvailable $((avail_kb / 1024))MB (need >= ${MIN_AVAIL_MB}MB)"
swap_kb=$(awk '/^SwapFree:/{print $2}' /proc/meminfo)
say "SwapFree $((swap_kb / 1024))MB (informational; swap is never modified)"

if python3 -c "
import socket, sys
s = socket.socket()
try:
    s.bind(('127.0.0.1', int(sys.argv[1])))
except OSError:
    sys.exit(1)
finally:
    s.close()
" "$PORT" 2>/dev/null; then
  say "port $PORT free"
else
  say "port $PORT already occupied"; fail=1
fi

[ -x "$HOME/miniconda3/envs/Lightnav/bin/python" ] \
  || { say "conda env Lightnav python missing"; fail=1; }

if [ "$fail" = 0 ]; then
  say "PASS: manual start allowed on port $PORT (full bf16, no quant)"
else
  say "FAIL: do NOT start the model; free memory or pick another port first"
fi
exit "$fail"
