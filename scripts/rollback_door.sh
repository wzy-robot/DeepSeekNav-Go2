#!/bin/bash
# Restore DeepSeekNav files on the NX from a backup directory created before an upload.
#   bash scripts/rollback_door.sh [--from <backup_dir>] [--yes]
# Default backup: <project>/backup_pre_fov_20261221 (files replaced by the FOV-loss update),
# falling back to backup_pre_door_20261221 (original pre-door version).
# Only restores files that exist in the backup; added modules (door.py etc.) are left
# in place but unused once engine.py/settings.py/nav_node.py are restored.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
SRC=""
YES=0
while [ $# -gt 0 ]; do
  case "$1" in
    --from) SRC="$2"; shift 2 ;;
    --yes) YES=1; shift ;;
    *) echo "usage: $0 [--from <backup_dir>] [--yes]"; exit 2 ;;
  esac
done
if [ -z "$SRC" ]; then
  if [ -d "$ROOT/backup_pre_fov_20261221" ]; then SRC="$ROOT/backup_pre_fov_20261221"
  elif [ -d "$ROOT/backup_pre_door_20261221" ]; then SRC="$ROOT/backup_pre_door_20261221"
  else echo "[rollback] no backup dir found"; exit 1; fi
fi
echo "[rollback] source=$SRC -> $ROOT"
FILES=()
for rel in deepseeknav/engine.py deepseeknav/settings.py deepseeknav/lidar.py \
           deepseeknav/nodes/nav_node.py config/deepseeknav.yaml scripts/run_trial.py \
           deepseeknav/door_state.py deepseeknav/door.py; do
  if [ -f "$SRC/$rel" ]; then
    FILES+=("$rel")
    echo "  restore $rel"
  fi
done
if [ "$YES" != "1" ]; then
  echo "[rollback] dry run: re-run with --yes to restore (make sure no DeepSeekNav node is running)"
  exit 0
fi
for rel in "${FILES[@]}"; do
  cp -p "$SRC/$rel" "$ROOT/$rel" || { echo "[rollback] FAILED $rel"; continue; }
  # backups may have CRLF line endings; Linux python/bash need LF
  sed -i 's/\r$//' "$ROOT/$rel" 2>/dev/null || true
done
if [ -d "$ROOT/config" ] && [ -f "$ROOT/config/deepseeknav.yaml" ]; then :; fi
echo "[rollback] done. Restart the DeepSeekNav node manually when appropriate (this script never starts/stops processes)."
