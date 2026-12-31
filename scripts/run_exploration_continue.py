#!/usr/bin/env python3
"""Full trial orchestrator for DeepSeekNav (NX): record everything + drive one task.

Runs on the NX with the nav_node already up (api_mode: local) or starts nothing by
itself: it only publishes /deepseeknav/arm and /deepseeknav/instruction and records.

Outputs under ``--out-dir``:
  status.jsonl, odom.jsonl, cmd.jsonl, safe.jsonl, rgb/, depth/, video.mp4, meta.json
  (written by scripts.record_run.Recorder)
  events.jsonl  orchestrator events: arm, instruction, subtask transitions,
                completions, disarm, end reason.

Usage (NX):
  source /opt/ros/humble/setup.bash; export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  PYTHONPATH=$ROS_PY:$ROOT /usr/bin/python3 scripts/run_trial.py \
      --instruction "..." --out-dir runs/<name> --max-seconds 240
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from record_run import Recorder  # noqa: E402


class TrialDriver(Node):
    def __init__(self, out_dir: str, instruction: str, target_total: int) -> None:
        super().__init__("dsnav_trial")
        self.dir = out_dir
        self.instruction = instruction
        self.target_total = target_total
        self.f_events = open(os.path.join(out_dir, "events.jsonl"), "w", encoding="utf-8")
        self._last_status_raw = ""
        self.last_status: dict | None = None
        q_lat = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL)
        q_cmd = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.VOLATILE)
        self.pub_instr = self.create_publisher(String, "/deepseeknav/instruction", q_lat)
        self.pub_arm = self.create_publisher(Bool, "/deepseeknav/arm", q_cmd)
        self.create_subscription(String, "/deepseeknav/status", self._on_status, 10)
        self._events = []
        self._last_sub_idx = -1

    def event(self, kind: str, **extra) -> None:
        rec = {"wall": round(time.time(), 3), "kind": kind}
        rec.update(extra)
        self._events.append(rec)
        self.f_events.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.f_events.flush()

    def _on_status(self, msg: String) -> None:
        raw = msg.data
        if raw == self._last_status_raw:
            return
        self._last_status_raw = raw
        try:
            d = json.loads(raw)
        except ValueError:
            return
        self.last_status = d
        subs = d.get("subtask_total", 0)
        if subs and self.target_total and subs != self.target_total:
            self.event("plan_note", subtask_total=subs, expected=self.target_total,
                       plan=d.get("plan"))
        idx = int(d.get("subtask_index", 0))
        if idx != self._last_sub_idx:
            self._last_sub_idx = idx
            self.event("subtask_changed", index=idx, total=subs,
                       subtask=d.get("subtask"), state=d.get("state"),
                       seq=d.get("seq"), task_elapsed_odom=None,
                       plan=(d.get("plan") or {}).get("subtasks"))
        if "last_completion" in d:
            lc = d["last_completion"]
            key = (lc.get("subtask"), lc.get("to"), round(float(lc.get("displacement_m", 0.0)), 2))
            if key != getattr(self, "_last_completed_key", None):
                self._last_completed_key = key
                self.event("subtask_completed", subtask=lc.get("subtask"),
                           frm=lc.get("from"), to=lc.get("to"),
                           displacement_m=lc.get("displacement_m"),
                           evidence=lc.get("evidence"), note=lc.get("note"),
                           phase=lc.get("phase"))

    def close(self) -> None:
        try:
            self.f_events.close()
        except Exception:  # noqa: BLE001
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--out-dir", default="runs/trial")
    ap.add_argument("--max-seconds", type=float, default=240.0)
    ap.add_argument("--arm-timeout", type=float, default=16.0)
    ap.add_argument("--expected-subtasks", type=int, default=0)
    ap.add_argument("--settle-after", type=float, default=4.0)
    # two-step safety: with --no-auto-arm the driver starts disarmed, records and
    # WAITS for an external explicit arm (scripts/door_test_arm.sh); the
    # instruction is only published after allow_motion became true.
    ap.add_argument("--no-auto-arm", action="store_true")
    ap.add_argument("--wait-arm-timeout", type=float, default=600.0)
    ap.add_argument("--stop-file", default="")
    ap.add_argument("--rec-lidar-hz", type=float, default=5.0)
    ap.add_argument("--rec-depth-hz", type=float, default=4.0)
    args = ap.parse_args()
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    rclpy.init()
    rec = Recorder(out_dir, lidar_hz=args.rec_lidar_hz, depth_hz=args.rec_depth_hz)
    drv = TrialDriver(out_dir, args.instruction, args.expected_subtasks)
    summary = {"ok": False}
    stopped = False
    try:
        time.sleep(0.3)
        if args.no_auto_arm:
            # --- wait for an EXPLICIT external arm (never auto-arm in this mode)
            drv.event("waiting_for_arm", instruction=args.instruction)
            t0 = time.time()
            while time.time() - t0 < args.wait_arm_timeout:
                if args.stop_file and os.path.exists(args.stop_file):
                    stopped = True
                    break
                rclpy.spin_once(rec, timeout_sec=0.02)
                rclpy.spin_once(drv, timeout_sec=0.02)
                st = drv.last_status or {}
                if st.get("allow_motion"):
                    drv.event("armed_external",
                              status={k: st.get(k) for k in ("state", "allow_motion", "api_mode")},
                              waited_s=round(time.time() - t0, 1))
                    break
            if stopped:
                drv.event("run_end", end="stopped_before_arm", seconds=round(time.time() - t0, 1))
                summary["end"] = "stopped_before_arm"
            elif not (drv.last_status or {}).get("allow_motion"):
                drv.event("arm_timeout_waiting", status=drv.last_status)
                summary["end"] = "wait_not_armed"
                stopped = True
        else:
            # --- legacy: auto arm (stand->walk->auto via nav_node worker)
            drv.event("arm_request")
            t0 = time.time()
            last_arm_pub = 0.0
            while time.time() - t0 < args.arm_timeout:
                # republish until the node's subscriber matches (discovery delay)
                if time.time() - last_arm_pub >= 0.8:
                    drv.pub_arm.publish(Bool(data=True))
                    last_arm_pub = time.time()
                rclpy.spin_once(rec, timeout_sec=0.02)
                rclpy.spin_once(drv, timeout_sec=0.02)
                st = drv.last_status or {}
                if st.get("allow_motion"):
                    drv.event("armed", status={k: st.get(k) for k in ("state", "allow_motion", "api_mode")})
                    break
            if not (drv.last_status or {}).get("allow_motion"):
                drv.event("arm_timeout", status=drv.last_status)
                summary["ok"] = False
                summary["end"] = "arm_timeout"
                stopped = True
        if not stopped and (drv.last_status or {}).get("allow_motion"):
            # --- instruction
            drv.event("instruction", text=args.instruction)
            t_start = time.time()
            last_instr_pub = 0.0
            instr_acked = False
            sit_seen = False
            end = "timeout"
            while args.max_seconds <= 0 or time.time() - t_start < args.max_seconds:
                if args.stop_file and os.path.exists(args.stop_file):
                    end = "stop_file"
                    break
                if args.no_auto_arm and (drv.last_status or {}).get("allow_motion") is False:
                    end = "disarmed_during_run"
                    break
                st_now = drv.last_status or {}
                acked_now = (st_now.get("task") == args.instruction
                             or st_now.get("instruction") == args.instruction)
                if acked_now:
                    instr_acked = True
                if not instr_acked and time.time() - last_instr_pub >= 1.0:
                    # publish only until the node acknowledges the task; the
                    # node is idempotent for repeated text, and re-sending
                    # after seq>0 used to reset the episode (trial_0943 bug).
                    drv.pub_instr.publish(String(data=args.instruction))
                    last_instr_pub = time.time()
                rclpy.spin_once(rec, timeout_sec=0.02)
                rclpy.spin_once(drv, timeout_sec=0.02)
                st = drv.last_status or {}
                if st.get("state") == "TASK_DONE":
                    end = "task_done"
                    break
                # watchdog sat the dog down during the trial (fatal fault persisted)
                if st.get("allow_motion") is False and time.time() - t_start > 2.0:
                    sit_seen = True
                    end = "auto_sit_or_disarm"
                    break
            drv.event("run_end", end=end, seconds=round(time.time() - t_start, 1),
                      state=(drv.last_status or {}).get("state"),
                      subtask=(drv.last_status or {}).get("subtask"),
                      subtask_index=(drv.last_status or {}).get("subtask_index"),
                      subtask_total=(drv.last_status or {}).get("subtask_total"),
                      topo=(drv.last_status or {}).get("topology"),
                      sit_seen=sit_seen)
            summary.update({"ok": end == "task_done", "end": end,
                            "seconds": round(time.time() - t_start, 1)})
            # --- disarm: stop issuing commands for safety, keep recording settle frames
            drv.event("disarm_request")
            drv.pub_arm.publish(Bool(data=False))
            t1 = time.time()
            while time.time() - t1 < args.settle_after:
                rclpy.spin_once(rec, timeout_sec=0.02)
                rclpy.spin_once(drv, timeout_sec=0.02)

            # one final snapshot for the summary
            st = drv.last_status or {}
            summary["final"] = {k: st.get(k) for k in (
                "state", "reason", "subtask", "subtask_index", "subtask_total",
                "seq", "last_result", "errors", "error", "topology", "plan",
                "last_completion", "subtask_elapsed_m", "allow_motion")}
            summary["events"] = len(drv._events)
        rec.close()
        drv.close()
        with open(os.path.join(out_dir, "trial_summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=1)
        print(json.dumps(summary, ensure_ascii=False))
    except Exception as exc:  # noqa: BLE001
        print("trial error:", type(exc).__name__, exc)
        try:
            rec.close()
            drv.close()
        except Exception:  # noqa: BLE001
            pass
        return 1
    finally:
        try:
            rec.destroy_node()
            drv.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if summary.get("ok") else 2


if __name__ == "__main__":
    sys.exit(main())
