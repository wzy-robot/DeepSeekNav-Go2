"""ROS 2 node: DeepSeekNav slow brain (API scheduler) + fast brain (20 Hz tick).

Chain (reuses LightNav's validated safety layers, publishes only to /mpc/cmd_vel):
    /mpc/cmd_vel -> vln_lidar_guard -> /mpc/cmd_vel_guarded
                 -> safety_limiter   -> /mpc/cmd_vel_safe -> go2_adapter -> Go2

Topics
  in : rgb, aligned depth, camera_info, /odom, /livox/lidar (radar scene evidence),
       /deepseeknav/instruction, /deepseeknav/arm, /deepseeknav/sit
  out: /mpc/cmd_vel (TwistStamped 20Hz), /deepseeknav/status (String 1Hz)

The radar cloud is used ONLY for region evidence (corridor judge for the staged
office-exit subtask: front sector open + wall surfaces on both sides).  It never
produces steering: every motion direction still comes from DeepSeek waypoints.

Run with system python + ROS PYTHONPATH (no conda/torch needed):
  PYTHONPATH=$ROS_PY:/home/nvidia/wanyi_go2_control/src/DeepSeekNav /usr/bin/python3 -m deepseeknav.nodes.nav_node
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import Bool, String

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from deepseeknav.api import DeepSeekAPI, OllamaAPI
from deepseeknav.engine import NavEngine, compute_tick
from deepseeknav.door import detect_doors_from_depth, detect_doors_from_points
from deepseeknav.encoding import jpeg_b64_from_rgb8, depth_to_meters
from deepseeknav.frames import Frame
from deepseeknav.geometry import TimedPose, wrap_angle
from deepseeknav.lidar import cloud_to_xyz, depth_front_metrics, lidar_sector_metrics, sector_metrics_from_xyz
from deepseeknav.relay import RelayClient
from deepseeknav.settings import load_settings, require_api_key


def _yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class DeepSeekNavNode(Node):
    def __init__(self) -> None:
        super().__init__("deepseeknav")
        self.declare_parameter("config_path", "")
        self.declare_parameter("allow_motion", False)     # dry-run by default
        self.declare_parameter("log_dir", "/home/nvidia/wanyi_go2_control/src/DeepSeekNav/logs")
        self.declare_parameter("save_frames", True)

        cfg_path = str(self.get_parameter("config_path").value).strip()
        default_cfg = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "config", "deepseeknav.yaml",
        )
        settings = load_settings(cfg_path or default_cfg)
        self.settings = settings
        self.log_dir = str(self.get_parameter("log_dir").value)
        os.makedirs(self.log_dir, exist_ok=True)
        from dataclasses import replace
        settings = replace(settings,
            door_log_path=settings.door_log_path or os.path.join(self.log_dir, "door_transitions.jsonl"),
            llm_log_path=settings.llm_log_path or os.path.join(self.log_dir, "llm_io.jsonl"))
        self.settings = settings
        self.save_frames = bool(self.get_parameter("save_frames").value)

        # ---- API client (local direct / relay / local Ollama) -------------------
        if settings.api_mode == "relay":
            if not settings.relay_dir:
                raise RuntimeError("api_mode=relay requires relay_dir")
            self.api = RelayClient(settings.relay_dir, timeout_s=settings.relay_timeout_s,
                                   max_tokens=settings.api_max_tokens)
            self.get_logger().info(f"API mode: RELAY dir={settings.relay_dir}")
        elif settings.api_mode == "ollama":
            self.api = OllamaAPI(
                settings.base_url, settings.model,
                timeout_s=settings.api_timeout_s,
                max_tokens=settings.api_max_tokens,
                retries=settings.api_retries,
                reasoning_effort=getattr(settings, "api_reasoning_effort", "none"),
            )
            self.get_logger().info(
                f"API mode: OLLAMA base={settings.base_url} model={settings.model}"
            )
        else:
            key = require_api_key(settings)
            self.api = DeepSeekAPI(
                settings.base_url, settings.model, key,
                timeout_s=settings.api_timeout_s,
                max_tokens=settings.api_max_tokens,
                retries=settings.api_retries,
                disable_thinking=getattr(settings, "api_disable_thinking", True),
            )
            self.get_logger().info(
                f"API mode: LOCAL model={settings.model}"
            )

        self.engine = NavEngine(settings, self.api)   # slow brain plan + topology memory inside
        self._depth_m = None              # latest aligned depth (meters)
        self._depth_band = None           # (h,w) vertical band slice bounds cached per frame
        self._col_min = None              # per-column min valid depth in the band
        self._col_ang_deg = None          # per-column azimuth (deg, + right)
        self._lock = threading.Lock()
        self._allow_motion = bool(self.get_parameter("allow_motion").value)
        self._sit_latched = False
        self._search_since = None
        self._fault_since = None
        self._avoid = None                # kept for status compat only; side choice comes from model trajectory
        self._episode_frames = []
        self._status_count = 0
        self._last_tick = None
        self._lidar_metrics = None        # last cloud sector metrics (dict)
        self._lidar_age_at = None         # (mono, stamp_ns)
        self._lidar_stamp_ns = 0
        self._lidar_clouds = 0
        self._depth_metrics = None        # forward depth-column stats (dict)
        self._depth_valid = None          # ratio of valid aligned-depth pixels in the band
        self._depth_fused_valid = None    # fused depth+RGB+lidar validity (bool)
        self._door_obs = []
        self._scene_eval = {"corridor": False, "source": "none", "reason": "init"}

        self._loop = None
        self._loop_thread = None

        # ---- subscriptions ------------------------------------------------------
        sensor_qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT,
                                durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(Image, settings.rgb_topic, self._on_rgb, sensor_qos)
        self.create_subscription(Image, settings.depth_topic, self._on_depth, sensor_qos)
        self.create_subscription(CameraInfo, "/camera/camera/color/camera_info", self._on_color_info, 10)
        self.create_subscription(Odometry, settings.odom_topic, self._on_odom, 50)
        # radar: MID360 PointCloud2 @ ~10 Hz -> scene evidence only (never steering)
        if bool(getattr(settings, "lidar_enabled", True)) and settings.lidar_topic:
            cloud_qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE,
                                   durability=DurabilityPolicy.VOLATILE)
            self.create_subscription(PointCloud2, settings.lidar_topic, self._on_lidar, cloud_qos)

        cmd_qos = QoSProfile(depth=16, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.VOLATILE)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, settings.instruction_topic, self._on_instruction, cmd_qos)
        self.create_subscription(Bool, "/deepseeknav/arm", self._on_arm, cmd_qos)
        self.create_subscription(Bool, "/deepseeknav/sit", self._on_sit, cmd_qos)
        self.create_subscription(Bool, "/deepseeknav/restart", self._on_restart, cmd_qos)
        # audit chain: limiter output + adapter actually-sent speed
        self._safe_cmd = None
        self._sent_cmd = None
        self._move_ref = None
        self._chain_last_t = 0.0
        self.create_subscription(TwistStamped, "/mpc/cmd_vel_safe", self._on_safe_cmd, 10)
        self.create_subscription(TwistStamped, "/cmd_vel", self._on_sent_cmd, 10)

        self.cmd_pub = self.create_publisher(TwistStamped, settings.cmd_topic, 10)
        self.status_pub = self.create_publisher(String, settings.status_topic, 10)
        self.create_timer(1.0 / settings.control_hz, self._tick)
        self.create_timer(1.0, self._publish_status)
        # drives the arm / sit / disarm service sequences on the executor only
        self.create_timer(0.1, self._seq_tick)

        # services needed to arm: /control/set_auto, /control/stop, /robot/walk, /robot/stand
        # Service clients live in a dedicated reentrant callback group so their
        # async responses are serviced by the single-threaded executor while the
        # _seq_tick timer advances the sequence.  They are ONLY ever used from the
        # executor (never from a worker thread) -> no cross-thread Client race.
        from std_srvs.srv import SetBool, Trigger
        from rclpy.callback_groups import ReentrantCallbackGroup
        self._srv_cb_group = ReentrantCallbackGroup()
        self._srv_set_auto = self.create_client(
            SetBool, "/control/set_auto", callback_group=self._srv_cb_group)
        self._srv_stop = self.create_client(
            Trigger, "/control/stop", callback_group=self._srv_cb_group)
        self._srv_walk = self.create_client(
            Trigger, "/robot/walk", callback_group=self._srv_cb_group)
        self._srv_stand = self.create_client(
            Trigger, "/robot/stand", callback_group=self._srv_cb_group)
        self._srv_sit = self.create_client(
            Trigger, "/robot/sit", callback_group=self._srv_cb_group)
        # executor-driven async service sequence state (None = idle)
        self._seq = None

        # start background asyncio loop for the API scheduler
        self._start_loop_thread()
        self.get_logger().info(
            f"deepseeknav up: dry_run={not self._allow_motion} api_mode={settings.api_mode} "
            f"v_max={settings.v_max:.2f} w_max={settings.w_max:.2f} "
            f"dt={settings.waypoint_dt_s:.2f}s H={settings.horizon}"
        )

    # ---------------------------------------------------------------- callbacks
    def _on_rgb(self, msg: Image) -> None:
        try:
            b64 = jpeg_b64_from_rgb8(msg)
        except ValueError as exc:
            self.get_logger().warn(f"rgb decode failed: {exc}")
            return
        stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        frame = Frame(stamp_ns=stamp_ns, jpeg_b64=b64)
        with self._lock:
            self.engine.ingest_frame(frame)
            if self.engine.state[0] == "RUNNING" and self.save_frames:
                # keep bounded episode buffer for optional debugging artefacts
                self._episode_frames.append((stamp_ns, b64))
                if len(self._episode_frames) > 30:
                    self._episode_frames = self._episode_frames[-30:]

    def _on_depth(self, msg: Image) -> None:
        try:
            depth = depth_to_meters(msg)
        except ValueError as exc:
            self.get_logger().warn(f"depth decode failed: {exc}")
            return
        now = time.monotonic()
        stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        # valid-depth ratio: a frame with (almost) no valid pixels must fail
        # closed (trial_0929 had all-invalid aligned depth -> DEPTH_UNKNOWN).
        # Upper bound = depth_valid_max_m (5.0m), NOT depth_max_m*3.0 (2.7m):
        # the scene median depth is ~3.9m, so the old bound rejected ~90% of
        # pixels and every frame looked invalid.
        try:
            band = depth[int(depth.shape[0] * 0.35):int(depth.shape[0] * 0.70)]
            valid_max = float(getattr(self.settings, "depth_valid_max_m", 5.0))
            valid_ratio = float(np.count_nonzero(
                np.isfinite(band) & (band > 0.05) & (band < valid_max)
            )) / float(max(1, band.size))
        except Exception:  # noqa: BLE001
            valid_ratio = 0.0
        depth_valid_raw = valid_ratio >= float(getattr(self.settings, "depth_valid_min_ratio", 0.05))
        # ---- multi-source fusion: depth + RGB + lidar ----------------------
        # RGB must have delivered a decodable frame recently; lidar must carry
        # a fresh cloud with enough points.  When the depth channel itself is
        # broken (all-invalid frame) the lidar geometry substitutes for it
        # instead of failing the door skill closed on a single channel.
        rgb_age = now - self.engine.rgb_age_at[0] if self.engine.rgb_age_at else None
        rgb_ok = rgb_age is not None and rgb_age <= float(self.settings.sensor_stale_s)
        lidar_age = now - self._lidar_age_at[0] if self._lidar_age_at is not None else None
        lidar_ok = (lidar_age is not None and lidar_age <= float(self.settings.lidar_stale_s)
                    and int((self._lidar_metrics or {}).get("n_total") or 0)
                    >= int(getattr(self.settings, "lidar_fusion_min_points", 40)))
        fused = bool(getattr(self.settings, "depth_lidar_fusion", True))
        depth_valid = bool(depth_valid_raw or (fused and lidar_ok and rgb_ok))
        with self._lock:
            self._depth_m = depth
            # ingest keeps the ORIGINAL header stamp: RGB-D pairing and field
            # audit need both (P1-2); never replace with a bare note_depth()
            self.engine.ingest_depth(depth, stamp_ns)
            self._depth_valid = valid_ratio
            self._depth_fused_valid = depth_valid
            self._build_depth_profile(depth)
            self._clearance = self._forward_clearance(depth)   # legacy whole-cone value (status)
            # depth fallback metrics for the corridor judge (forward sector)
            try:
                dmet = depth_front_metrics(self._col_min, self._col_ang_deg, self.settings)
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warn(f"depth metrics failed: {exc}")
                dmet = None
            if dmet is not None:
                self._depth_metrics = dmet
            self._scene_eval = self.engine.ingest_scene(now, depth=dmet)
            door_obs = []
            if bool(getattr(self.settings, "door_enabled", False)) and self.engine._door_skill_active():
                try:
                    stamp_s = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
                    pose = self.engine.odom_pose
                    if pose is not None:
                        door_obs = detect_doors_from_depth(
                            depth, pose, self.settings,
                            fx=getattr(self, "_fx", 0.0) or None,
                            cx=getattr(self, "_cx", 0.0) or None,
                            stamp_s=stamp_s, source="depth")
                except Exception as exc:  # noqa: BLE001
                    self.get_logger().warn(f"door depth detection failed: {exc}")
                    door_obs = []
            self.engine.ingest_door_sensors(
                now, door_obs, depth_valid=depth_valid, depth_metrics=dmet)

    def _on_lidar(self, msg: PointCloud2) -> None:
        """MID360 cloud -> sector range stats + door-opening candidates."""
        now = time.monotonic()
        stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        stamp_s = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        try:
            pts = cloud_to_xyz(msg)
            met = sector_metrics_from_xyz(pts, self.settings, stamp_s=stamp_s)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f"lidar metrics failed: {exc}")
            self.engine.ingest_door_sensors(now, lidar_valid=False)
            return
        lidar_valid = int(met.get("n_total") or 0) >= 40
        door_obs = []
        with self._lock:
            self._lidar_metrics = met
            self._lidar_age_at = (now, stamp_ns)
            self._lidar_stamp_ns = stamp_ns
            self._lidar_clouds = int(getattr(self, "_lidar_clouds", 0)) + 1
            self._scene_eval = self.engine.ingest_scene(now, lidar=met)
            if bool(getattr(self.settings, "door_enabled", False)) and self.engine._door_skill_active():
                try:
                    matched = self.engine.odom.at(stamp_ns, self.settings.odom_match_max_gap_s)
                    pose = matched[0] if matched is not None else self.engine.odom_pose
                    if pose is not None:
                        door_obs = detect_doors_from_points(pts, pose, self.settings,
                                                            stamp_s=stamp_s, source="lidar")
                except Exception as exc:  # noqa: BLE001
                    self.get_logger().warn(f"door lidar detection failed: {exc}")
                    door_obs = []
            self.engine.ingest_door_sensors(now, door_obs, lidar_valid=lidar_valid)

    def _on_color_info(self, msg: CameraInfo) -> None:
        self._fx = float(msg.k[0]) if len(msg.k) > 0 else 0.0
        self._cx = float(msg.k[2]) if len(msg.k) > 2 else 0.0
        if self._fx > 0 and 0 < self._cx < msg.width:
            self.engine.camera_intrinsics = (self._fx, self._cx, msg.width)

    def _on_odom(self, msg: Odometry) -> None:
        pose = msg.pose.pose
        q = pose.orientation
        stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        sample = TimedPose(
            stamp_ns=stamp_ns,
            x=float(pose.position.x),
            y=float(pose.position.y),
            yaw=_yaw_from_quat(q.x, q.y, q.z, q.w),
        )
        tw = msg.twist.twist
        with self._lock:
            self.engine.ingest_odom(sample, float(tw.linear.x), float(tw.angular.z))

    def _on_instruction(self, msg: String) -> None:
        with self._lock:
            started = self.engine.set_instruction(msg.data)
            if started:
                self._episode_frames = []
                if self.engine.nav_mode == "explore":
                    self.engine.chain_log_path = os.path.join(
                        self.log_dir,
                        f"chain_{self.engine.mission_id}_{int(time.time())}.jsonl")
                self.get_logger().info(
                    f"instruction: {msg.data.strip()!r} episode={self.engine.episode} "
                    f"mission={self.engine.mission_id}"
                )

    def _on_restart(self, msg: Bool) -> None:
        """Explicit restart of the SAME task text (new mission/episode)."""
        if not bool(msg.data):
            return
        with self._lock:
            text = self.engine.task_instruction
            if not text:
                return
            self.engine.set_instruction(text, force_new=True)
            self._episode_frames = []
            self.get_logger().warn(
                f"RESTART requested: {text!r} episode={self.engine.episode} "
                f"mission={self.engine.mission_id}"
            )


    # ------------------------------------------------------------------ arm / sit
    # arm / sit / disarm run as an executor-driven async service sequence: the
    # _seq_tick timer issues one call_async per step and polls its Future, so a
    # service client is touched ONLY on the executor thread.  No worker thread
    # ever calls a service client -> no cross-thread Client race.
    def _on_arm(self, msg: Bool) -> None:
        arm = bool(msg.data)
        if self._seq is not None:
            self.get_logger().info(
                f"arm {'ON' if arm else 'OFF'} ignored: a service sequence is running")
            return
        if arm:
            if self._allow_motion:
                self.get_logger().info("arm ON ignored: already armed")
                return
            self._start_arm_sequence()
        else:
            self._start_disarm_sequence("arm OFF")

    def _on_sit(self, msg: Bool) -> None:
        if not bool(msg.data):
            return
        if self._seq is not None:
            self.get_logger().info("sit ignored: a service sequence is running")
            return
        self._start_sit_sequence("SIT requested")

    # ------------------------------------------------ executor-driven sequences
    def _start_arm_sequence(self) -> None:
        steps = [
            {"name": "stand", "kind": "trigger", "client": self._srv_stand, "pre_settle": 0.0},
            {"name": "walk", "kind": "trigger", "client": self._srv_walk, "pre_settle": 2.0},
            {"name": "set_auto", "kind": "bool", "value": True,
             "client": self._srv_set_auto, "pre_settle": 1.0},
        ]
        self._seq = self._new_seq("arm", steps, 6.0, 30.0,
                                  self._on_arm_success, self._on_arm_fail)
        self.get_logger().info("arm sequence start: stand -> walk -> set_auto")

    def _start_disarm_sequence(self, reason: str) -> None:
        steps = [
            {"name": "set_auto", "kind": "bool", "value": False,
             "client": self._srv_set_auto, "pre_settle": 0.0},
            {"name": "stop", "kind": "trigger", "client": self._srv_stop, "pre_settle": 0.0},
        ]
        self._seq = self._new_seq(f"disarm:{reason}", steps, 6.0, 20.0,
                                  self._on_disarm_success, self._on_seq_fail)
        self.get_logger().info(f"disarm sequence start ({reason}): set_auto -> stop")

    def _start_sit_sequence(self, reason: str) -> None:
        steps = [
            {"name": "set_auto", "kind": "bool", "value": False,
             "client": self._srv_set_auto, "pre_settle": 0.0},
            {"name": "stop", "kind": "trigger", "client": self._srv_stop, "pre_settle": 0.0},
            {"name": "sit", "kind": "trigger", "client": self._srv_sit, "pre_settle": 0.0},
        ]
        self._seq = self._new_seq(f"sit:{reason}", steps, 6.0, 30.0,
                                  self._on_sit_success, self._on_seq_fail)
        self.get_logger().warn(
            f"sit sequence start ({reason}): set_auto -> stop -> sit")

    def _new_seq(self, label: str, steps: list, step_timeout: float,
                 overall_timeout: float, on_success, on_fail) -> dict:
        now = time.monotonic()
        return {"label": label, "steps": steps, "i": 0, "fut": None,
                "step_t0": 0.0, "advance_t0": now,
                "step_timeout": step_timeout,
                "overall_t0": now, "overall_timeout": overall_timeout,
                "on_success": on_success, "on_fail": on_fail}

    def _seq_issue(self, seq: dict, step: dict) -> None:
        client = step["client"]
        if not client.service_is_ready():
            return                          # not ready: retry on the next tick
        if step["kind"] == "trigger":
            from std_srvs.srv import Trigger
            req = Trigger.Request()
        else:
            from std_srvs.srv import SetBool
            req = SetBool.Request()
            req.data = bool(step["value"])
        seq["fut"] = client.call_async(req)
        seq["step_t0"] = time.monotonic()

    def _seq_eval(self, fut) -> tuple[bool, str]:
        try:
            res = fut.result()
        except Exception as exc:              # noqa: BLE001
            return False, f"{type(exc).__name__}: {exc}"
        return bool(getattr(res, "success", False)), str(getattr(res, "message", ""))

    def _seq_tick(self) -> None:
        seq = self._seq
        if seq is None:
            return
        now = time.monotonic()
        if now - seq["overall_t0"] > seq["overall_timeout"]:
            step = seq["steps"][seq["i"]]
            self.get_logger().error(
                f"{seq['label']} OVERALL TIMEOUT at step '{step['name']}' "
                f"({now - seq['overall_t0']:.1f}s)")
            self._seq_finish(seq, ok=False)
            return
        step = seq["steps"][seq["i"]]
        fut = seq["fut"]
        if fut is None:
            # honour the inter-step settle gap (Go2 posture/gait is async)
            if now - seq["advance_t0"] < step.get("pre_settle", 0.0):
                return
            self._seq_issue(seq, step)
            return
        if not fut.done():
            if now - seq["step_t0"] > seq["step_timeout"]:
                self.get_logger().error(
                    f"{seq['label']} step '{step['name']}' STEP TIMEOUT "
                    f"(> {seq['step_timeout']:.1f}s)")
                self._seq_finish(seq, ok=False)
            return
        ok, msg = self._seq_eval(fut)
        seq["fut"] = None
        self.get_logger().info(
            f"{seq['label']} step '{step['name']}' -> {ok} ({msg})")
        if not ok:
            self._seq_finish(seq, ok=False)
            return
        seq["i"] += 1
        seq["advance_t0"] = time.monotonic()
        if seq["i"] >= len(seq["steps"]):
            self._seq_finish(seq, ok=True)

    def _seq_finish(self, seq: dict, ok: bool) -> None:
        self._seq = None
        if ok:
            seq["on_success"]()
        else:
            seq["on_fail"](seq)

    # -------------------------------------------------------------- completions
    def _on_arm_success(self) -> None:
        self._allow_motion = True
        self._sit_latched = False
        self._search_since = None
        self._fault_since = None
        self.get_logger().warn("ARMED: real motion enabled (source=auto)")
        self._publish_status()

    def _on_arm_fail(self, seq: dict) -> None:
        # aborted mid-way: set_auto(True) is the LAST step, only issued after
        # stand+walk succeed -> control source is never set auto on failure
        self._allow_motion = False
        self.get_logger().error(
            f"ARM FAILED ({seq['label']}): sequence aborted, auto stays disabled")
        self._publish_status()

    def _on_disarm_success(self) -> None:
        self._allow_motion = False
        self.get_logger().warn("DISARMED: control source disabled")
        self._publish_status()

    def _on_sit_success(self) -> None:
        self._allow_motion = False
        self._sit_latched = True
        # Tell the scheduler that a planned posture subtask (SIT) completed.
        if hasattr(self.engine, "notify_action_done"):
            self.engine.notify_action_done("sit")
        self.get_logger().warn("SIT DOWN (control disabled)")
        self._publish_status()

    def _on_seq_fail(self, seq: dict) -> None:
        self._allow_motion = False
        self.get_logger().error(f"{seq['label']} sequence failed")
        self._publish_status()

    def _on_safe_cmd(self, msg: TwistStamped) -> None:
        with self._lock:
            self._safe_cmd = (time.time(), float(msg.twist.linear.x),
                              float(msg.twist.angular.z))

    def _on_sent_cmd(self, msg: TwistStamped) -> None:
        with self._lock:
            self._sent_cmd = (time.time(), float(msg.twist.linear.x),
                              float(msg.twist.angular.z))

    # ---------------------------------------------------------- depth clearance
    def _azimuth_profile(self, depth_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-column min valid depth in the middle vertical band + azimuth (deg)."""
        fx = getattr(self, "_fx", 0.0)
        cx = getattr(self, "_cx", 0.0)
        h, w = depth_m.shape[:2]
        if fx <= 0.0:
            fx = 0.5 * w / math.tan(math.radians(self.settings.hfov_deg * 0.5))
        rows = slice(int(h * 0.35), int(h * 0.70))
        band = depth_m[rows]
        valid_max = float(getattr(self.settings, "depth_valid_max_m", 5.0))
        band = np.where(
            np.isfinite(band) & (band > 0.05) & (band < valid_max),
            band, np.inf,
        )
        col_min = band.min(axis=0)
        u = np.arange(w)
        ang = np.arctan2(u - cx, fx) * 180.0 / math.pi
        return col_min.astype(np.float32), ang.astype(np.float32)

    def _build_depth_profile(self, depth_m: np.ndarray) -> None:
        try:
            self._col_min, self._col_ang_deg = self._azimuth_profile(depth_m)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f"depth profile failed: {exc}")
            self._col_min, self._col_ang_deg = None, None

    def _camera_front_overhang(self) -> float:
        """Distance from the D435i (camera) forward to the body's front edge.

        20261231: the D435i is mounted at the very front of the head, so
        camera_forward_offset_m equals half the body length and the raw depth
        reading IS the front-edge-to-obstacle distance (overhang = 0).
        """
        half = float(self.settings.robot_length_m) * 0.5
        offset = float(getattr(self.settings, "camera_forward_offset_m", 0.0))
        return max(0.0, half - offset)

    def _gap_from_cols(self, cols: np.ndarray) -> float | None:
        if self._col_min is None or self._col_ang_deg is None:
            return None
        if not bool(cols.any()):
            return None
        vals = self._col_min[cols]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return None
        return float(vals.min()) - self._camera_front_overhang()

    def _forward_clearance(self, depth_m: np.ndarray) -> float | None:
        """Legacy whole-cone min (azimuth within ±cone_deg) in front-edge units."""
        try:
            _col_min, ang = self._azimuth_profile(depth_m)
        except Exception:  # noqa: BLE001
            return None
        cols = np.abs(ang) <= self.settings.depth_cone_deg
        if not bool(cols.any()):
            return None
        vals = _col_min[cols]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return None
        return float(vals.min()) - self._camera_front_overhang()

    def _corridor_clearance(self, bearing_rad: float) -> float | None:
        """Free gap along the MODEL waypoint corridor (narrow band around bearing).

        bearing_rad is the tracker's bearing to the active DeepSeek waypoint row
        in the body frame (+ left, - right).  Camera azimuth is + right, so the
        target azimuth = -degrees(bearing).  Obstacles beside the planned path
        (outside +-depth_path_half_deg around the bearing) do not block motion.
        """
        if self._col_min is None or self._col_ang_deg is None:
            return None
        target = -math.degrees(float(bearing_rad))
        half = float(self.settings.depth_path_half_deg)
        cols = np.abs(self._col_ang_deg - target) <= half
        gap = self._gap_from_cols(cols)
        if gap is None:
            gap = self._lidar_clearance()
        return gap

    def _lidar_clearance(self) -> float | None:
        """Radar fallback clearance for the depth gate (fusion).

        Used when the aligned depth channel has no usable columns (broken /
        all-invalid frame) but the lidar cloud is fresh: the front-sector p10
        range minus half body length is the conservative free gap.
        """
        m = self._lidar_metrics
        if not isinstance(m, dict) or self._lidar_age_at is None:
            return None
        age = time.monotonic() - self._lidar_age_at[0]
        if age > float(self.settings.lidar_stale_s):
            return None
        p10 = m.get("front_p10")
        try:
            p10 = float(p10)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(p10):
            return None
        return p10 - self.settings.robot_length_m * 0.5

    # ---------------------------------------------------------------- scheduler
    def _start_loop_thread(self) -> None:
        import asyncio

        def runner() -> None:
            loop = asyncio.new_event_loop()
            self._loop = loop
            asyncio.set_event_loop(loop)
            stop = asyncio.Event()
            self._stop_event = stop
            loop.create_task(self._scheduler(stop))
            loop.run_forever()

        self._loop_thread = threading.Thread(target=runner, daemon=True, name="deepseeknav-api")
        self._loop_thread.start()

    async def _scheduler(self, stop) -> None:
        import asyncio
        while not stop.is_set():
            try:
                if self.engine.nav_mode == "explore":
                    await self.engine.poll_explore(time.monotonic())
                elif self.engine.should_infer(time.monotonic()):
                    await self.engine.infer_once()
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warn(f"scheduler error: {type(exc).__name__}: {exc}")
            await asyncio.sleep(0.05)

    # -------------------------------------------------------------------- tick
    def _check_fault_watchdog(self, result: dict, now: float) -> None:
        """If motion is armed and a fatal condition persists, put the dog down.

        Transient stops (a single stale tick while a relay reply is overdue) are
        tolerated; only a continuous fault window triggers ``sit`` so that the
        robot is never left standing motionless for long.
        """
        reason = result.get("reason", "")
        searching = reason in ("WAIT_VISUAL_DOOR", "WAIT_DOOR_GEOMETRY")
        fatal = reason.split("+")[0] in (
            "STALE_RGB", "STALE_DEPTH", "STALE_ODOM", "NO_TRAJECTORY",
            "TRAJECTORY_STALE", "NO_ODOM", "LIGHTNAV_DOWN",
            "CONTROL_LOST", "MOTION_STALLED",
        )
        if not self._allow_motion or self._sit_latched or not (searching or fatal):
            self._search_since = self._fault_since = None
            return
        if searching:
            # One bounded wait across all retries and selection changes.
            self._fault_since = None
            if self._search_since is None:
                self._search_since = now
            elapsed = now - self._search_since
            limit = self.settings.door_search_timeout_s
        else:
            if self._fault_since is None:
                self._fault_since = now
            elapsed = now - self._fault_since
            limit = (6.0 if reason in ("CONTROL_LOST", "MOTION_STALLED")
                     else 35.0)
        if elapsed >= limit:
            self._sit_latched = True
            self.get_logger().warn(
                f"fault {result.get('reason')} persisted {elapsed:.1f}s -> sit down"
            )
            self._allow_motion = False
            # sit via the executor-driven service sequence (no worker thread);
            # skip when a service sequence is already in progress
            if self._seq is None:
                self._start_sit_sequence(f"fault {result.get('reason')}")

    def _tick(self) -> None:
        now = time.monotonic()
        # Planned posture action (趴下/坐下): execute /robot/sit instead of
        # handing it to LightNav as navigation.
        if (getattr(self.engine, "pending_action", "") == "sit"
                and not self._sit_latched and self._seq is None
                and self._allow_motion):
            self._start_sit_sequence("plan action: 趴下")
        with self._lock:
            clearance = getattr(self, "_clearance", None)
            # depth gate follows the model waypoint corridor, not a fixed cone
            result = compute_tick(self.engine, now, clearance, self._allow_motion,
                                  clearance_fn=self._corridor_clearance)
            # copy small bits for status
            err = self.engine.last_error
            latency = self.engine.last_latency_ms
            snap = self.engine.trajectories.current
        # Control-path health: the adapter publishes /cmd_vel only while it
        # actually forwards commands.  If we command forward motion but
        # /cmd_vel stops (adapter disabled after stall/disconnect) or odom
        # stays frozen while commanding v>=0.08, zero the command, flag a
        # fault reason so the watchdog sits the dog instead of pushing.
        if (self._allow_motion and not result.get("dry_run", False)
                and abs(float(result["v"])) >= 0.08):
            now_wall = time.time()
            sent = self._sent_cmd
            sent_stale = (sent is None) or (now_wall - float(sent[0]) > 1.0)
            pose = self.engine.odom_pose
            stalled = False
            if pose is not None:
                if self._move_ref is None:
                    self._move_ref = (now_wall, pose.x, pose.y)
                else:
                    ref_t, rx, ry = self._move_ref
                    if math.hypot(pose.x - rx, pose.y - ry) > 0.05:
                        self._move_ref = (now_wall, pose.x, pose.y)
                    elif now_wall - ref_t > 2.5:
                        stalled = True
            if sent_stale or stalled:
                result = dict(result)
                result["v"] = 0.0
                result["w"] = 0.0
                result["reason"] = ("CONTROL_LOST" if sent_stale
                                    else "MOTION_STALLED")
        else:
            self._move_ref = None
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.twist.linear.x = float(result["v"])
        msg.twist.angular.z = float(result["w"])
        self.cmd_pub.publish(msg)

        self._last_tick = {
            "t": round(time.time(), 3),
            "v": round(result["v"], 3),
            "w": round(result["w"], 3),
            "reason": result["reason"],
            "phase": result.get("phase", ""),
            "remaining_m": round(result.get("remaining_m", 0.0), 3),
            "depth_state": result.get("depth_state", ""),
            "dry_run": bool(result["dry_run"]),
            "latency_ms": round(float(latency), 1),
            "error": err,
            "bearing_deg": round(float(result.get("bearing_deg", 0.0)), 1),
            "subtask": result.get("subtask", ""),
            "subtask_index": int(result.get("subtask_index", 0)),
            "subtask_total": int(result.get("subtask_total", 0)),
        }
        self._check_fault_watchdog(result, now)
        if (self.engine.nav_mode == "explore"
                and now - self._chain_last_t >= 0.25):
            self._chain_last_t = now
            with self._lock:
                safe = self._safe_cmd
                sent = self._sent_cmd
                pose = self.engine.odom_pose
            self.engine._chain_event(
                "tick", reason=result["reason"], v=round(result["v"], 3),
                w=round(result["w"], 3),
                safe=(None if safe is None else
                      [round(safe[0], 3), round(safe[1], 3), round(safe[2], 3)]),
                sent=(None if sent is None else
                      [round(sent[0], 3), round(sent[1], 3), round(sent[2], 3)]),
                odom=(None if pose is None else
                      [round(pose.x, 3), round(pose.y, 3), round(pose.yaw, 3)]))

        # frame saving (best effort, small)
        if self.save_frames and snap is not None and self._episode_frames:
            pass

    def _publish_status(self) -> None:
        payload = dict(self._last_tick or {})
        with self._lock:
            payload.update({
                "task": self.engine.task_instruction,
                "instruction": self.engine.instruction,
                "state": self.engine.state[0],
                "episode": self.engine.episode,
                "seq": self.engine.seq,
                "inflight": self.engine.inflight,
                "allow_motion": self._allow_motion,
                "last_result": self.engine.last_infer_result,
                "api_mode": self.settings.api_mode,
                "thinking_disabled": bool(getattr(self.api, "disable_thinking", True)),
                "subtask_index": self.engine.subtask_index,
                "subtask_total": self.engine.subtask_total,
                "subtask_elapsed_m": round(self.engine.subtask_elapsed_m(), 2),
                "mission_id": self.engine.mission_id,
                "state_version": self.engine.state_version,
                "skill": self.engine.current_skill,
                "stale_replies": self.engine.stale_replies,
                "door_pass_count": self.engine.door_pass_count,
                "depth_valid_ratio": self._depth_valid,
                "depth_valid": bool(self._depth_fused_valid),
            })
            payload["nav_mode"] = self.engine.nav_mode
            if self.engine.planner is not None and self.engine.planner.plan is not None:
                _plan = self.engine.planner.plan
                payload["planner"] = {
                    "source": _plan.source, "mission_id": _plan.mission_id,
                    "goal": _plan.goal,
                    "subtasks": [s.to_dict() for s in _plan.subtasks],
                    "current": self.engine.planner.idx,
                    "current_type": (self.engine.planner.current.type
                                     if self.engine.planner.current else ""),
                    "current_success": (self.engine.planner.current.success_condition
                                        if self.engine.planner.current else ""),
                    "error": self.engine.planner.last_error,
                }
            if self.engine.fast is not None:
                payload["lightnav"] = {
                    "connected": self.engine.fast.connected,
                    "server": self.engine.fast.server_info,
                    "chunks": self.engine.fast.chunks,
                    "frames_fed": self.engine.fast.frames_fed,
                    "pointing_streak": self.engine.fast.target_streak,
                    "latency_ms": round(self.engine.fast.last_latency_ms, 1),
                    "apos_px": self.engine.fast.last_apos_px,
                    "error": self.engine.fast.last_error,
                }
            if self.engine.policy is not None:
                _td = self.engine.target_distance_for_control()
                payload["search"] = {
                    "mode": self.engine.policy.mode,
                    "locked_px": self.engine.locked_opos_px,
                    "lock_streak": self.engine._lock_streak,
                    "sweeps": self.engine.policy.rot_idx,
                    "exhausted": self.engine.policy.exhausted,
                    "target_dist_m": (round(_td, 2) if _td is not None else None),
                    "target_body_xy": (self.engine.target_body_xy(include_memory=True)
                                       if _td is not None else None),
                    "target_memory_distance_m": (
                        round(self.engine.target_memory_distance_m(), 2)
                        if self.engine.target_memory_distance_m() is not None
                        else None),
                    "target_memory_position_valid": bool(
                        self.engine.target_memory.position_valid),
                    "arrived_latched": bool(self.engine.arrived_latched),
                    "vis": self.engine._target_visibility(self.engine._clock()),
                    "rgbd_pair_gap_s": (round(self.engine._last_chunk_pair[2], 3)
                                        if self.engine._last_chunk_pair else None),
                    "depth_stamp_ns": self.engine.depth_stamp_ns,
                }
                payload["target_memory"] = self.engine._target_memory_status()
                payload["target_identity_locked"] = self.engine._identity_locked()
                payload["target_visual_tracking"] = bool(self.engine._visual_tracking)
                payload["slow_brain_events"] = {
                    "calls": len(self.engine._slow_event_audit),
                    "pending": sum(1 for e in self.engine._slow_events
                                   if e.status == "PENDING"),
                    "recent": self.engine._slow_event_audit[-20:],
                }
            if self.engine.door_sm is not None and self.engine.door_sm.active:
                payload["door"] = self.engine.door_status()
            plan = self.engine.slow.plan
            if plan is not None:
                payload["plan"] = {
                    "source": plan.source,
                    "subtasks": [s.text for s in plan.subtasks],
                    "current": self.engine.slow.idx,
                }
            mem = self.engine.slow.memory
            payload["topology"] = {
                "nodes": [k for k in mem.nodes.keys()][-8:],
                "edges": len(mem.edges),
                "last_connection": (mem.edges[-1] if mem.edges else None),
            }
            if self.engine.last_completion is not None:
                payload["last_completion"] = self.engine.last_completion
            # scene evidence: radar sector stats + depth openness + corridor verdict
            payload["scene"] = dict(self._scene_eval)
            # live lidar freshness: online only if the last cloud is recent
            lidar_online = False
            lidar_age = None
            if self._lidar_age_at is not None:
                lidar_age = round(time.monotonic() - self._lidar_age_at[0], 2)
                lidar_online = lidar_age <= float(self.settings.lidar_stale_s)
            payload["lidar"] = {
                "online": bool(lidar_online),
                "age_s": lidar_age,
                "clouds": int(getattr(self, "_lidar_clouds", 0)),
                "metrics": self._lidar_metrics,
            }
            payload["depth_open"] = self._depth_metrics
            snap = self.engine.trajectories.current
        if snap is not None:
            payload["model"] = {
                "phase": snap.phase, "stop": snap.stop, "done": snap.done,
                "visible": snap.target_visible, "confidence": snap.confidence,
                "note": snap.note, "clipped": snap.clipped,
            }
            # batch debug: how many waypoints the fast brain returned, first/last
            payload["batch"] = {
                "rows": len(snap.body_waypoints),
                "row0": [round(float(v), 2) for v in snap.body_waypoints[0]] if snap.body_waypoints else [],
                "row_last": [round(float(v), 2) for v in snap.body_waypoints[-1]] if snap.body_waypoints else [],
                "reanchored": bool(getattr(snap, "reanchored", False)),
            }
            payload["waypoints_ahead"] = sum(
                1 for p in snap.points if p.t_s >= time.time())
        self.status_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))


def main(args=None) -> None:
    import rclpy
    rclpy.init(args=args)
    node = DeepSeekNavNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
