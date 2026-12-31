#!/bin/bash
# Start the LightNav-0.5 FULL bf16 serving process on a dedicated port
# (default 8051; 8050 belongs to the colleague's LightNav-0 stack).
# Preflight must pass first.  No quantization env, no ready_file under
# src/lightnav (that tree stays read-only), log/pid kept in DeepSeekNav.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PORT="${LIGHTNAV_PORT:-8051}"

bash "$HERE/lightnav05_preflight.sh" || {
  echo "[ln05] preflight FAILED -> model NOT started"; exit 1; }

set +u
source "$HOME/wanyi_go2_control/src/lightnav/scripts/env05.sh"   # read-only source
set -u
unset LN05_QUANT LIGHTNAV_QUANT                      # full bf16 only
export LIGHTNAV_PORT="$PORT"
# env05.sh sets LN_SRC=$LN_ROOT/LightNav-0.5 and PYTHONPATH=$LN_SRC/src.
# The former LightNav-0.5-Optimized inference code was merged directly into
# LightNav-0.5/src/lightnav (20261231); no separate overlay path is needed.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-5}"
export LN_HISTORY_PROFILE="${LN_HISTORY_PROFILE:-stable}" LN_ACTION_END="${LN_ACTION_END:-1}"
export LN_DELTA_GRAPH="${LN_DELTA_GRAPH:-1}" LN_MIN_CACHE_FRAMES="${LN_MIN_CACHE_FRAMES:-12}"
export LN_HF_CACHE="${LN_HF_CACHE:-1}" LN_EXACT_HISTORY="${LN_EXACT_HISTORY:-1}"
export LN_PROFILE="${LN_PROFILE:-1}" VLN_VIT_CACHE_ENTRIES="${VLN_VIT_CACHE_ENTRIES:-64}"
export MAX_BATCH_SIZE=1 MAX_WAIT_MS=0

mkdir -p "$ROOT/logs" "$ROOT/run"
LOG="$ROOT/logs/lightnav05_$(date +%Y%m%d_%H%M%S).log"
cd "$LN_SRC" || exit 1
setsid "$HOME/miniconda3/envs/Lightnav/bin/python" -u -c "
import sys
from lightnav.serving.ws_server import main
sys.argv = ['lightnav-serve',
            '--model_path', '$LN_MODEL',
            '--task', '${LIGHTNAV_TASK:-vlnce}',
            '--backend', 'hf',
            '--device', 'cuda',
            '--max_new_tokens', '64',
            '--host', '127.0.0.1',
            '--port', '$PORT']
main()
" </dev/null >"$LOG" 2>&1 &
echo $! > "$ROOT/run/lightnav05.pid"
echo "[ln05] started pid=$(cat "$ROOT/run/lightnav05.pid") port=$PORT model=$LN_MODEL log=$LOG"
echo "[ln05] wait for readiness: bash scripts/status_lightnav05.sh"
