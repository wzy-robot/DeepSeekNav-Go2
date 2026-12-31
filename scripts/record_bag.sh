#!/bin/bash
# rosbag2 recorder for one DeepSeekNav door-test run (NX).
#   * completely separate process from the control loop (no shared thread)
#   * records raw 3D lidar + RGB + aligned depth + CameraInfo + Odometry + TF + status/cmd
#   * graceful SIGINT stop (writes metadata.yaml) on --stop-file, --duration or low disk
#   * never publishes anything on ROS topics
# Usage:
#   bash scripts/record_bag.sh --out-dir runs/door_test_01/bag [--stop-file F] [--duration 600]
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
OUT_DIR=""
STOP_FILE=""
DURATION=0
MAX_BAG_MB="${MAX_BAG_MB:-1500}"          # split into new bag file above this size (1.5 GB)
MIN_FREE_GB="${MIN_FREE_GB:-4}"           # stop gracefully below this free space
QOS="$HERE/record_qos.yaml"

while [ $# -gt 0 ]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --stop-file) STOP_FILE="$2"; shift 2 ;;
    --duration) DURATION="$2"; shift 2 ;;
    --max-bag-mb) MAX_BAG_MB="$2"; shift 2 ;;
    --min-free-gb) MIN_FREE_GB="$2"; shift 2 ;;
    *) echo "[bag] unknown arg $1"; exit 2 ;;
  esac
done
[ -z "$OUT_DIR" ] && OUT_DIR="$ROOT/runs/door_bag_$(date +%H%M%S)"
OUT_DIR="$(cd "$(dirname "$OUT_DIR")" 2>/dev/null && pwd || mkdir -p "$(dirname "$OUT_DIR")" && cd "$(dirname "$OUT_DIR")" && pwd)/$(basename "$OUT_DIR")"
[ -z "$STOP_FILE" ] && STOP_FILE="$OUT_DIR/STOP_BAG"
mkdir -p "$OUT_DIR"
rm -f "$STOP_FILE"

set +u
source /opt/ros/humble/setup.bash
source "$HOME/unitree_ros2/cyclonedds_ws/install/setup.bash" 2>/dev/null
set -u
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"

# topics: sensor raw data + robot state + DeepSeekNav decisions (see reports/DEPLOYMENT for QoS)
TOPICS=(
  /livox/lidar
  /livox/imu
  /camera/camera/color/image_raw
  /camera/camera/aligned_depth_to_color/image_raw
  /camera/camera/color/camera_info
  /odom
  /tf
  /tf_static
  /lf/sportmodestate
  /mpc/cmd_vel
  /mpc/cmd_vel_safe
  /deepseeknav/status
  /deepseeknav/instruction
  /deepseeknav/arm
)

FREE_GB="$(df -Pk "$OUT_DIR" | awk 'NR==2 {printf "%.1f", $4/1048576}')"
echo "[bag] out=$OUT_DIR free_gb=$FREE_GB"
if awk "BEGIN{exit !($FREE_GB < $MIN_FREE_GB)}"; then
  echo "[bag] ERROR free space ${FREE_GB}GB < ${MIN_FREE_GB}GB, refusing to record"
  exit 3
fi

ros2 bag record \
  --output "$OUT_DIR" \
  --qos-profile-overrides-path "$QOS" \
  --max-bag-size $((MAX_BAG_MB * 1024 * 1024)) \
  --max-bag-duration 120 \
  "${TOPICS[@]}" > "$OUT_DIR/record.log" 2>&1 &
BAG_PID=$!
echo "$BAG_PID" > "$OUT_DIR/bag.pid"
echo "[bag] rosbag2 pid=$BAG_PID topics=${#TOPICS[@]}"

START=$(date +%s)
REASON="signal"
while kill -0 "$BAG_PID" 2>/dev/null; do
  now=$(date +%s)
  if [ -f "$STOP_FILE" ]; then REASON="stop_file"; break; fi
  if [ "$DURATION" -gt 0 ] && [ $((now - START)) -ge "$DURATION" ]; then REASON="duration"; break; fi
  free_gb="$(df -Pk "$OUT_DIR" | awk 'NR==2 {printf "%.1f", $4/1048576}')"
  if awk "BEGIN{exit !($free_gb < $MIN_FREE_GB)}"; then REASON="disk_low"; break; fi
  sleep 1
done
if kill -0 "$BAG_PID" 2>/dev/null; then
  kill -INT "$BAG_PID" 2>/dev/null
  for _ in $(seq 1 30); do kill -0 "$BAG_PID" 2>/dev/null || break; sleep 0.5; done
  kill -0 "$BAG_PID" 2>/dev/null && kill -TERM "$BAG_PID" 2>/dev/null
fi
rm -f "$OUT_DIR/bag.pid" "$STOP_FILE"
SIZE="$(du -sh "$OUT_DIR" 2>/dev/null | awk '{print $1}')"
echo "[bag] ended reason=$REASON seconds=$(( $(date +%s) - START )) size=$SIZE"
echo "{\"out_dir\": \"$OUT_DIR\", \"reason\": \"$REASON\", \"seconds\": $(( $(date +%s) - START )), \"size\": \"$SIZE\"}" > "$OUT_DIR/bag_summary.json"
