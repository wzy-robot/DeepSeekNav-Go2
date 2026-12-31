#!/usr/bin/env python3
"""Print one/two /deepseeknav/status payloads as indented JSON (NX probe)."""
import json
import sys
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


def main():
    rclpy.init()
    node = Node("dsnav_status_probe")
    latest = {"d": None}

    def cb(msg):
        try:
            latest["d"] = json.loads(msg.data)
        except Exception:
            pass

    node.create_subscription(String, "/deepseeknav/status", cb, 10)
    t0 = time.time()
    n = 0
    while time.time() - t0 < 8 and n < 2:
        rclpy.spin_once(node, timeout_sec=0.25)
        if latest["d"] is not None:
            print(json.dumps(latest["d"], ensure_ascii=False, indent=1))
            latest["d"] = None
            n += 1
        time.sleep(0.2)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
