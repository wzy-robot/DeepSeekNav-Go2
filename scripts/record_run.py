#!/usr/bin/env python3
"""Run recorder for DeepSeekNav real-robot trials (runs on the NX, system python + ROS).

Records EVERYTHING of one trial into a run directory:
  run_dir/status.jsonl   every /deepseeknav/status payload (1 Hz, raw JSON + wall clock)
  run_dir/odom.jsonl     odom pose samples (stamp, x, y, yaw, vx, wz) ~20 Hz
  run_dir/cmd.jsonl      /mpc/cmd_vel commands issued by deepseeknav (20 Hz): v, w, stamp
  run_dir/safe.jsonl     /mpc/cmd_vel_safe commands after safety layers (optional)
  run_dir/rgb/*.jpg      RGB frames every ~0.25 s (1280x720 JPEG)
  run_dir/depth/*.npy    aligned depth frames every ~0.25 s (uint16 mm; --depth-hz 4)
  run_dir/lidar/*.npy    Livox PointCloud2 xyz (base/lidar frame, float32) every 0.2 s
  run_dir/camera_info.json   CameraInfo K/D/width/height + frame_id
  run_dir/tf_static.jsonl, tf.jsonl   saved transforms (low rate)
  run_dir/video.mp4      RGB stitched video (4 fps; fallback .avi MJPG)
  run_dir/meta.json      counts + timings + video info

Stops when ``--stop-file`` exists, or after ``--max-seconds`` (default 300).
Usage (NX):
  source /opt/ros/humble/setup.bash
  export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  PYTHONPATH=$ROS_PY:/home/nvidia/wanyi_go2_control/src/DeepSeekNav \
    /usr/bin/python3 -m scripts.record_run --out-dir runs/<name> --stop-file /tmp/ds_rec_stop
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
try:
    from deepseeknav.lidar import cloud_to_xyz
except Exception:  # noqa: BLE001
    cloud_to_xyz = None


def _yaw(q) -> float:
    import math
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _stamp_s(header) -> float:
    return float(header.stamp.sec) + float(header.stamp.nanosec) * 1e-9


class Recorder(Node):
    def __init__(self, out_dir: str, lidar_hz: float = 5.0, depth_hz: float = 4.0,
                 record_lidar: bool = True, lidar_topic: str = "/livox/lidar") -> None:
        super().__init__("dsnav_recorder")
        self.dir = out_dir
        self.rgb_dir = os.path.join(out_dir, "rgb")
        self.depth_dir = os.path.join(out_dir, "depth")
        self.lidar_dir = os.path.join(out_dir, "lidar")
        os.makedirs(self.rgb_dir, exist_ok=True)
        os.makedirs(self.depth_dir, exist_ok=True)
        os.makedirs(self.lidar_dir, exist_ok=True)
        self.depth_period = 1.0 / max(0.1, float(depth_hz))
        self.lidar_period = 1.0 / max(0.1, float(lidar_hz))
        self.f_status = open(os.path.join(out_dir, "status.jsonl"), "w", encoding="utf-8")
        self.f_odom = open(os.path.join(out_dir, "odom.jsonl"), "w", encoding="utf-8")
        self.f_cmd = open(os.path.join(out_dir, "cmd.jsonl"), "w", encoding="utf-8")
        self.f_safe = open(os.path.join(out_dir, "safe.jsonl"), "w", encoding="utf-8")
        self.f_tf_static = open(os.path.join(out_dir, "tf_static.jsonl"), "w", encoding="utf-8")
        self.f_tf = open(os.path.join(out_dir, "tf.jsonl"), "w", encoding="utf-8")
        self.counts = {"status": 0, "odom": 0, "cmd": 0, "safe": 0, "rgb": 0, "depth": 0,
                       "lidar": 0, "tf": 0, "tf_static": 0, "camera_info": 0}
        self._last_rgb_wall = 0.0
        self._last_depth_wall = 0.0
        self._last_lidar_wall = 0.0
        self._last_tf_wall = 0.0
        self._last_odom_wall = 0.0
        self._frames = []
        self.video = None
        self.video_path = ""
        self.video_kind = ""
        self.depth_scale = 0.001  # RealSense 16UC1 in mm
        self.lidar_enabled = bool(record_lidar) and cloud_to_xyz is not None
        self._camera_info = None
        self.end_reason = ""

        sensor_qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT,
                                durability=DurabilityPolicy.VOLATILE)
        cmd_qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(String, "/deepseeknav/status", self._on_status, 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 50)
        self.create_subscription(TwistStamped, "/mpc/cmd_vel", self._on_cmd, cmd_qos)
        self.create_subscription(TwistStamped, "/mpc/cmd_vel_safe", self._on_safe, cmd_qos)
        self.create_subscription(Image, "/camera/camera/color/image_raw", self._on_rgb, sensor_qos)
        self.create_subscription(Image, "/camera/camera/aligned_depth_to_color/image_raw",
                                 self._on_depth_image, sensor_qos)
        self.create_subscription(CameraInfo, "/camera/camera/color/camera_info",
                                 self._on_camera_info, 10)
        if self.lidar_enabled:
            cloud_qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE,
                                   durability=DurabilityPolicy.VOLATILE)
            self.create_subscription(PointCloud2, lidar_topic, self._on_lidar, cloud_qos)
        tf_static_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                                   durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(TFMessage, "/tf_static", self._on_tf_static, tf_static_qos)
        self.create_subscription(TFMessage, "/tf", self._on_tf, 50)
        self.get_logger().info(f"recorder -> {out_dir}")

    # ---------------------------------------------------------------- callbacks
    def _on_status(self, msg: String) -> None:
        self.f_status.write(json.dumps({"wall": round(time.time(), 3), "data": msg.data},
                                       ensure_ascii=False) + "\n")
        self.f_status.flush()
        self.counts["status"] += 1

    def _on_odom(self, msg: Odometry) -> None:
        now = time.time()
        if now - self._last_odom_wall < 0.05:
            return
        self._last_odom_wall = now
        pose = msg.pose.pose
        tw = msg.twist.twist
        rec = {
            "wall": round(now, 3),
            "stamp": round(_stamp_s(msg.header), 3),
            "x": round(float(pose.position.x), 4),
            "y": round(float(pose.position.y), 4),
            "yaw": round(_yaw(pose.orientation), 4),
            "vx": round(float(tw.linear.x), 3),
            "wz": round(float(tw.angular.z), 3),
        }
        self.f_odom.write(json.dumps(rec) + "\n")
        self.f_odom.flush()
        self.counts["odom"] += 1

    def _on_cmd(self, msg: TwistStamped) -> None:
        rec = {"wall": round(time.time(), 3), "stamp": round(_stamp_s(msg.header), 3),
               "v": round(float(msg.twist.linear.x), 4),
               "w": round(float(msg.twist.angular.z), 4)}
        self.f_cmd.write(json.dumps(rec) + "\n")
        self.f_cmd.flush()
        self.counts["cmd"] += 1

    def _on_safe(self, msg: TwistStamped) -> None:
        rec = {"wall": round(time.time(), 3), "stamp": round(_stamp_s(msg.header), 3),
               "v": round(float(msg.twist.linear.x), 4),
               "w": round(float(msg.twist.angular.z), 4)}
        self.f_safe.write(json.dumps(rec) + "\n")
        self.f_safe.flush()
        self.counts["safe"] += 1

    def _on_rgb(self, msg: Image) -> None:
        now = time.time()
        if now - self._last_rgb_wall < 0.25:
            return
        self._last_rgb_wall = now
        try:
            # The D435i color stream is RGB8 on this stack.  Passing the raw
            # bytes straight to cv2 silently swaps R/B.  Convert by encoding
            # name so the saved JPEG, video, and the model input agree.
            from deepseeknav.encoding import bgr_array_from_image
            img = bgr_array_from_image(msg)
            if img is None:
                raise ValueError(f"unsupported RGB encoding {msg.encoding!r}")
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f"rgb decode failed: {exc}")
            return
        stamp = _stamp_s(msg.header)
        name = f"f_{self.counts['rgb']:05d}_t{stamp:.2f}.jpg"
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with open(os.path.join(self.rgb_dir, name), "wb") as fh:
                fh.write(buf.tobytes())
            self.counts["rgb"] += 1
        if self.video is None:
            self._open_video(msg.width, msg.height)
        if self.video is not None:
            self.video.write(img)
            self._frames.append(name)

    def _on_depth_image(self, msg: Image) -> None:
        now = time.time()
        if now - self._last_depth_wall < self.depth_period:
            return
        self._last_depth_wall = now
        try:
            arr = np.frombuffer(msg.data, dtype=np.uint16)
            depth = arr.reshape(msg.height, msg.width)
            name = f"d_{self.counts['depth']:04d}_t{_stamp_s(msg.header):.2f}.npy"
            np.save(os.path.join(self.depth_dir, name), depth)
            self.counts["depth"] += 1
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f"depth decode failed: {exc}")

    def _on_camera_info(self, msg: CameraInfo) -> None:
        self.counts["camera_info"] += 1
        if self._camera_info is not None:
            return
        self._camera_info = {
            "wall": round(time.time(), 3),
            "stamp": round(_stamp_s(msg.header), 3),
            "frame_id": msg.header.frame_id,
            "width": int(msg.width),
            "height": int(msg.height),
            "distortion_model": str(msg.distortion_model),
            "k": [float(v) for v in msg.k],
            "d": [float(v) for v in msg.d],
            "r": [float(v) for v in msg.r],
            "p": [float(v) for v in msg.p],
        }
        try:
            with open(os.path.join(self.dir, "camera_info.json"), "w", encoding="utf-8") as fh:
                json.dump(self._camera_info, fh, ensure_ascii=False, indent=1)
        except OSError:
            pass

    def _on_lidar(self, msg: PointCloud2) -> None:
        now = time.time()
        if now - self._last_lidar_wall < self.lidar_period:
            return
        self._last_lidar_wall = now
        try:
            pts = cloud_to_xyz(msg)
            if pts is None or len(pts) == 0:
                return
            stamp = _stamp_s(msg.header)
            arr = np.asarray(pts, dtype=np.float32)[:, :3]
            name = f"l_{self.counts['lidar']:05d}_t{stamp:.3f}.npy"
            np.save(os.path.join(self.lidar_dir, name), arr)
            self.counts["lidar"] += 1
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f"lidar decode failed: {exc}")

    @staticmethod
    def _tf_rec(msg: TFMessage) -> list:
        out = []
        for tr in msg.transforms:
            t = tr.transform.translation
            q = tr.transform.rotation
            out.append({
                "parent": tr.header.frame_id,
                "child": tr.child_frame_id,
                "stamp": round(_stamp_s(tr.header), 3),
                "t": [round(float(t.x), 4), round(float(t.y), 4), round(float(t.z), 4)],
                "q": [round(float(q.x), 5), round(float(q.y), 5),
                      round(float(q.z), 5), round(float(q.w), 5)],
            })
        return out

    def _on_tf_static(self, msg: TFMessage) -> None:
        recs = self._tf_rec(msg)
        if not recs:
            return
        self.counts["tf_static"] += 1
        self.f_tf_static.write(json.dumps({"wall": round(time.time(), 3), "transforms": recs},
                                          ensure_ascii=False) + "\n")
        self.f_tf_static.flush()

    def _on_tf(self, msg: TFMessage) -> None:
        now = time.time()
        if now - self._last_tf_wall < 1.0:
            return
        self._last_tf_wall = now
        recs = self._tf_rec(msg)
        if not recs:
            return
        self.counts["tf"] += 1
        self.f_tf.write(json.dumps({"wall": round(now, 3), "transforms": recs},
                                   ensure_ascii=False) + "\n")
        self.f_tf.flush()

    def _open_video(self, w: int, h: int) -> None:
        for kind, path in (
            ("mp4", os.path.join(self.dir, "video.mp4")),
            ("avi", os.path.join(self.dir, "video.avi")),
        ):
            fourcc = cv2.VideoWriter_fourcc(*("mp4v" if kind == "mp4" else "MJPG"))
            vw = cv2.VideoWriter(path, fourcc, 4.0, (w, h))
            if vw.isOpened():
                self.video = vw
                self.video_path = path
                self.video_kind = kind
                return
            vw.release()
        self.get_logger().warn("no video writer available; jpgs only")

    # -------------------------------------------------------------------- close
    def close(self) -> None:
        if self.video is not None:
            self.video.release()
            self.video = None
        for fh in (self.f_status, self.f_odom, self.f_cmd, self.f_safe,
                   self.f_tf_static, self.f_tf):
            try:
                fh.close()
            except Exception:  # noqa: BLE001
                pass
        meta = {
            "out_dir": self.dir,
            "counts": self.counts,
            "end_reason": self.end_reason,
            "lidar_enabled": self.lidar_enabled,
            "lidar_period_s": round(self.lidar_period, 3),
            "depth_period_s": round(self.depth_period, 3),
            "camera_info": self._camera_info,
            "video": self.video_path,
            "video_kind": self.video_kind,
            "video_fps": 4.0,
            "rgb_frames": self._frames[:5] + ["..."] + self._frames[-5:] if len(self._frames) > 10 else self._frames,
            "depth_scale_mm_to_m": self.depth_scale,
            "closed_wall": round(time.time(), 3),
        }
        with open(os.path.join(self.dir, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/run")
    ap.add_argument("--stop-file", default="/tmp/ds_rec_stop")
    ap.add_argument("--max-seconds", type=float, default=300.0)
    ap.add_argument("--lidar-hz", type=float, default=5.0)
    ap.add_argument("--depth-hz", type=float, default=4.0)
    ap.add_argument("--no-lidar", action="store_true")
    ap.add_argument("--lidar-topic", default="/livox/lidar")
    ap.add_argument("--min-free-mb", type=float, default=1024.0,
                    help="stop recording gracefully below this free disk space")
    args = ap.parse_args()
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    try:
        os.remove(args.stop_file)
    except OSError:
        pass

    rclpy.init()
    node = Recorder(out_dir, lidar_hz=args.lidar_hz, depth_hz=args.depth_hz,
                    record_lidar=not args.no_lidar, lidar_topic=args.lidar_topic)
    t0 = time.time()
    rc = 0
    _next_disk_check = 0.0
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            if os.path.exists(args.stop_file):
                node.end_reason = "stop_file"
                break
            if time.time() - t0 > args.max_seconds:
                node.end_reason = "max_seconds"
                break
            now = time.time()
            if now >= _next_disk_check:
                _next_disk_check = now + 1.0
                try:
                    free_mb = shutil.disk_usage(out_dir).free / 1e6
                except OSError:
                    free_mb = 1e9
                if free_mb < float(args.min_free_mb):
                    node.end_reason = "disk_low"
                    break
        node.close()
        print(json.dumps({"out_dir": out_dir, "counts": node.counts,
                          "video": node.video_path, "seconds": round(time.time() - t0, 1)}))
    except KeyboardInterrupt:
        node.close()
    except Exception as exc:  # noqa: BLE001
        rc = 1
        try:
            node.close()
        except Exception:  # noqa: BLE001
            pass
        print("recorder error:", type(exc).__name__, exc)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return rc


if __name__ == "__main__":
    sys.exit(main())
