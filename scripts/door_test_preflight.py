#!/usr/bin/env python3
"""Preflight check for DeepSeekNav door tests (runs on NX, read-only).

Checks (no motion, no topic publish, no node start/stop):
  1. new door traversal algorithm loads from config (door_enabled etc.)
  2. sensor health: message rates on Livox / RGB / aligned depth / CameraInfo /
     Odometry / TF / TF_static over a short window (+ depth valid ratio)
  3. control-source / node conflict state: running processes, current
     /deepseeknav/status allow_motion (must be False before arming)
  4. DeepSeek API reachability (optional --api-check, GET /models only; no tokens)
  5. free disk space

Exit code 0 = ready for a DRY-RUN start, 1 = blocking problem.
Usage:
  PYTHONPATH=$ROS_PY:$ROOT /usr/bin/python3 scripts/door_test_preflight.py \
      [--config config/deepseeknav.yaml] [--seconds 3] [--min-free-gb 4] \
      [--api-check] [--json runs/preflight.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

KEY_TOPICS = {
    "/livox/lidar": ("sensor_msgs/msg/PointCloud2", 2.0),
    "/camera/camera/color/image_raw": ("sensor_msgs/msg/Image", 2.0),
    "/camera/camera/aligned_depth_to_color/image_raw": ("sensor_msgs/msg/Image", 2.0),
    "/camera/camera/color/camera_info": ("sensor_msgs/msg/CameraInfo", 0.5),
    "/odom": ("nav_msgs/msg/Odometry", 5.0),
    "/tf": ("tf2_msgs/msg/TFMessage", 3.0),
    "/tf_static": ("tf2_msgs/msg/TFMessage", 1.0),
}
# /tf_static is a latched (TRANSIENT_LOCAL) topic: it delivers its transforms
# once when a subscriber joins, not as a continuous stream.  Rate-based judging
# would falsely fail it; it only needs at least one message received.
LATCHED_TOPICS = {"/tf_static"}
PROC_HINTS = {
    "livox": "livox_ros_driver2",
    "realsense": "realsense2_camera_node",
    "go2_adapter": "go2_adapter.adapter_node",
    "safety_limiter": "safety_limiter.py",
    "lidar_guard": "lidar_guard.py",
    "deepseeknav_node": "deepseeknav.nodes.nav_node",
    "lightnav_web": "vln_web.web_node",
    "trial_driver": "scripts/run_trial.py",
}


def scan_processes() -> dict:
    found = {k: [] for k in PROC_HINTS}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            raw = open(os.path.join("/proc", d, "cmdline"), "rb").read()
        except OSError:
            continue
        cmd = raw.replace(b"\x00", b" ").decode("utf-8", "ignore").strip()
        if not cmd:
            continue
        for name, hint in PROC_HINTS.items():
            if hint in cmd:
                found[name].append({"pid": int(d), "cmd": cmd[:160]})
    return found


def check_algorithm(config_path: str) -> tuple[bool, dict]:
    info = {"ok": False, "errors": []}
    try:
        from deepseeknav.settings import load_settings
        from deepseeknav.door import detect_doors_from_points, DoorTracker  # noqa: F401
        from deepseeknav.door_state import DoorTraversalStateMachine  # noqa: F401
        s = load_settings(config_path)
        info.update({
            "door_enabled": bool(s.door_enabled),
            "fov_blind_deg": float(getattr(s, "door_fov_blind_deg", 0.0)),
            "crossing_coast_timeout_s": float(getattr(s, "door_crossing_coast_timeout_s", 0.0)),
            "coast_stall_timeout_s": float(getattr(s, "door_coast_stall_timeout_s", 0.0)),
            "min_detection_frames": int(s.door_min_detection_frames),
            "approach_distance_m": float(s.door_approach_distance_m),
            "body_clear_margin_m": float(s.door_body_clear_margin_m),
            "api_mode": s.api_mode,
            "model": s.model,
            "door_log_path": s.door_log_path,
        })
        if not s.door_enabled:
            info["errors"].append("door_traversal.enabled is false")
        if not hasattr(s, "door_fov_blind_deg"):
            info["errors"].append("old settings (no FOV-loss parameters): door_state.py/settings.py not updated")
        info["ok"] = not info["errors"]
    except Exception as exc:  # noqa: BLE001
        info["errors"].append(f"{type(exc).__name__}: {exc}")
    return info["ok"], info


def check_api(settings) -> dict:
    """Cheap connectivity check: GET {base}/models (no token usage)."""
    out = {"checked": True, "ok": False}
    base = (getattr(settings, "base_url", "") or "").rstrip("/")
    if not base:
        out["error"] = "base_url empty"
        return out
    key = os.environ.get("DEEPSEEK_API_KEY", "")
    req = urllib.request.Request(base + "/models", method="GET")
    if key:
        req.add_header("Authorization", "Bearer " + key)
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            out["http_status"] = int(resp.status)
            body = resp.read(4000).decode("utf-8", "ignore")
            out["models_sample"] = body[:300]
            out["ok"] = resp.status == 200
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    out["latency_ms"] = round((time.time() - t0) * 1000.0, 1)
    out["has_api_key_env"] = bool(key)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "deepseeknav.yaml"))
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--min-free-gb", type=float, default=4.0)
    ap.add_argument("--api-check", action="store_true")
    ap.add_argument("--json", default="")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    report = {"wall": round(time.time(), 3), "problems": [], "warnings": []}
    problems, warnings = report["problems"], report["warnings"]
    try:
        from deepseeknav.settings import load_settings as _load_settings
        cfg_s = _load_settings(args.config)
    except Exception:  # noqa: BLE001
        cfg_s = None

    free_gb = shutil.disk_usage(ROOT).free / 1e9
    report["disk_free_gb"] = round(free_gb, 2)
    if free_gb < args.min_free_gb:
        problems.append(f"disk free {free_gb:.1f}GB < {args.min_free_gb}GB")

    ok, alg = check_algorithm(args.config)
    report["algorithm"] = alg
    if not ok:
        problems.extend(alg["errors"])

    procs = scan_processes()
    report["processes"] = {k: [p["pid"] for p in v] for k, v in procs.items()}
    for need in ("livox", "realsense", "go2_adapter", "safety_limiter"):
        if not procs[need]:
            warnings.append(f"process not running: {need}")
    if procs["lightnav_web"]:
        warnings.append("LightNav web_node is running (another control source may be active - confirm handover)")
    if procs["deepseeknav_node"]:
        warnings.append("a deepseeknav nav_node is already running (stop it before starting a test)")

    # ---- ROS topic health (read-only subscriptions)
    topics = {}
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CameraInfo, Image, PointCloud2
        from nav_msgs.msg import Odometry
        from std_msgs.msg import String
        from tf2_msgs.msg import TFMessage

        rclpy.init()
        node = Node("dsnav_preflight")
        counts = {t: 0 for t in KEY_TOPICS}
        counts["/deepseeknav/status"] = 0
        extra = {"depth_valid_ratio": None, "lidar_points": None, "status_allow_motion": None,
                 "status_task": None, "status_state": None}
        sensor_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT,
                                durability=DurabilityPolicy.VOLATILE)
        rel_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.VOLATILE)
        latched_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                                 durability=DurabilityPolicy.TRANSIENT_LOCAL)
        try:
            import numpy as np
        except Exception:  # noqa: BLE001
            np = None

        def inc(topic):
            counts[topic] += 1

        def on_depth(msg: Image):
            counts["/camera/camera/aligned_depth_to_color/image_raw"] += 1
            if extra["depth_valid_ratio"] is None and np is not None:
                try:
                    a = np.frombuffer(msg.data, dtype=np.uint16).astype(np.float32) * 0.001
                    band = a[int(a.size * 0.3):int(a.size * 0.7)]
                    vmax = float(getattr(cfg_s, "depth_valid_max_m", 5.0))
                    extra["depth_valid_ratio"] = round(float(np.mean((band > 0.05) & (band < vmax))), 3)
                    extra["depth_valid_max_m"] = vmax
                except Exception:  # noqa: BLE001
                    pass

        def on_lidar(msg: PointCloud2):
            counts["/livox/lidar"] += 1
            if extra["lidar_points"] is None:
                extra["lidar_points"] = int(msg.width) * int(msg.height)

        def on_status(msg: String):
            counts["/deepseeknav/status"] += 1
            try:
                d = json.loads(msg.data)
                extra["status_allow_motion"] = d.get("allow_motion")
                extra["status_task"] = d.get("task")
                extra["status_state"] = d.get("state")
            except Exception:  # noqa: BLE001
                pass

        node.create_subscription(PointCloud2, "/livox/lidar", on_lidar, sensor_qos)
        node.create_subscription(Image, "/camera/camera/color/image_raw",
                                 lambda m: inc("/camera/camera/color/image_raw"), sensor_qos)
        node.create_subscription(Image, "/camera/camera/aligned_depth_to_color/image_raw",
                                 on_depth, sensor_qos)
        node.create_subscription(CameraInfo, "/camera/camera/color/camera_info",
                                 lambda m: inc("/camera/camera/color/camera_info"), rel_qos)
        node.create_subscription(Odometry, "/odom", lambda m: inc("/odom"), sensor_qos)
        node.create_subscription(TFMessage, "/tf", lambda m: inc("/tf"), sensor_qos)
        node.create_subscription(TFMessage, "/tf_static", lambda m: inc("/tf_static"), latched_qos)
        node.create_subscription(String, "/deepseeknav/status", on_status, rel_qos)
        t0 = time.time()
        while time.time() - t0 < args.seconds:
            rclpy.spin_once(node, timeout_sec=0.05)
        node.destroy_node()
        rclpy.shutdown()
        for topic, (_, min_hz) in KEY_TOPICS.items():
            hz = counts[topic] / max(1e-6, args.seconds)
            if topic in LATCHED_TOPICS:
                ok = counts[topic] >= 1
                topics[topic] = {"count": counts[topic], "hz": round(hz, 2), "min_hz": min_hz,
                                 "latched": True, "ok": ok}
                if not ok:
                    problems.append(f"topic {topic} latched but received 0 messages")
                continue
            topics[topic] = {"count": counts[topic], "hz": round(hz, 2), "min_hz": min_hz,
                             "ok": hz >= min_hz}
            if hz < min_hz:
                problems.append(f"topic {topic} rate {hz:.2f} Hz < {min_hz} Hz")
        if extra["depth_valid_ratio"] is not None and extra["depth_valid_ratio"] < 0.05:
            problems.append(f"aligned depth invalid (valid_ratio={extra['depth_valid_ratio']})")
        if extra["lidar_points"] is not None and extra["lidar_points"] <= 0:
            problems.append("livox cloud has 0 points (check xfer_format / extrinsic)")
        if extra["status_allow_motion"] is True:
            problems.append("deepseeknav node reports allow_motion=true (already armed - disarm first)")
        report["topics"] = topics
        report["sensor_extra"] = extra
    except Exception as exc:  # noqa: BLE001
        problems.append(f"ROS topic check failed: {type(exc).__name__}: {exc}")
        report["topics"] = topics

    if args.api_check:
        try:
            from deepseeknav.settings import load_settings
            s = load_settings(args.config)
            api = check_api(s)
        except Exception as exc:  # noqa: BLE001
            api = {"checked": True, "ok": False, "error": str(exc)}
        report["api"] = api
        if not api.get("ok"):
            warnings.append(f"API connectivity check failed: {api.get('error') or api.get('http_status')}")
    else:
        report["api"] = {"checked": False}

    report["ok"] = not problems
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=1)
    if not args.quiet:
        print("[preflight] ok=%s problems=%d warnings=%d" % (report["ok"], len(problems), len(warnings)))
        for p in problems:
            print("  [PROBLEM]", p)
        for w in warnings:
            print("  [warn]", w)
        if "topics" in report:
            for t, v in report["topics"].items():
                print("  topic %-48s %5.2f Hz %s" % (t, v["hz"], "ok" if v["ok"] else "LOW"))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
