#!/usr/bin/env python3
"""Live status monitor for DeepSeekNav door tests (reads /deepseeknav/status only).

Prints one compact line whenever the key door/skill state changes (and at least
every --every seconds).  Never publishes anything.
Usage: PYTHONPATH=... /usr/bin/python3 scripts/door_test_monitor.py [--out file.log] [--every 2]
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
from std_msgs.msg import String


class Monitor(Node):
    def __init__(self, out_path: str, every: float) -> None:
        super().__init__("dsnav_door_monitor")
        self.out_path = out_path
        self.every = float(every)
        self.fh = open(out_path, "a", encoding="utf-8") if out_path else None
        self.last_key = None
        self.last_print = 0.0
        self.t0 = time.time()
        q = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(String, "/deepseeknav/status", self._on_status, q)
        self.emit(f"# monitor started {time.strftime('%Y-%m-%d %H:%M:%S')}")

    def emit(self, line: str) -> None:
        line = line.rstrip()
        print(line, flush=True)
        if self.fh is not None:
            self.fh.write(line + "\n")
            self.fh.flush()

    def _on_status(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
        except ValueError:
            return
        door = d.get("door") or {}
        snap = door.get("last_snap") or {}
        key = (
            d.get("allow_motion"), d.get("state"), d.get("subtask_index"), d.get("skill"),
            door.get("state"), door.get("hold_reason"), d.get("reason"),
            d.get("door_pass_count"), d.get("seq"), d.get("episode"),
        )
        now = time.time()
        if key == self.last_key and now - self.last_print < self.every:
            return
        self.last_key = key
        self.last_print = now
        line = (
            f"t={now - self.t0:6.1f}s armed={d.get('allow_motion')} state={d.get('state')} "
            f"ep={d.get('episode')} seq={d.get('seq')} sub[{d.get('subtask_index')}/"
            f"{d.get('subtask_total')}]={str(d.get('subtask') or d.get('instruction') or '')[:18]!r} "
            f"skill={d.get('skill')} door={door.get('state')} hold={door.get('hold_reason') or '-'} "
            f"pass={d.get('door_pass_count')} reason={d.get('reason')} "
            f"v={d.get('v')} w={d.get('w')} d={snap.get('signed_distance')} "
            f"dmin={snap.get('min_body_signed_distance')} lat={snap.get('lateral_error')} "
            f"width={snap.get('free_width')} unc={snap.get('position_uncertainty')} "
            f"age={snap.get('tracking_age_s')} fov_coast={snap.get('fov_coast')} "
            f"model_done={((d.get('model') or {}).get('done'))} lat_ms={d.get('latency_ms')} "
            f"stale={d.get('stale_replies')}"
        )
        self.emit(line)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--every", type=float, default=2.0)
    args = ap.parse_args()
    rclpy.init()
    node = Monitor(args.out, args.every)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
