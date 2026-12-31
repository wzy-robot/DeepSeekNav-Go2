#!/usr/bin/env python3
"""Count messages on key topics for a few seconds + show robot state/battery (NX probe)."""
import json
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry


def main():
    rclpy.init()
    node = Node("dsnav_topic_probe")
    counts = {"rgb": 0, "depth": 0, "odom": 0, "state": 0}
    last_state = {"v": None}

    node.create_subscription(Image, "/camera/camera/color/image_raw", lambda m: counts.__setitem__("rgb", counts["rgb"] + 1), 10)
    node.create_subscription(Image, "/camera/camera/aligned_depth_to_color/image_raw", lambda m: counts.__setitem__("depth", counts["depth"] + 1), 10)
    node.create_subscription(Odometry, "/odom", lambda m: counts.__setitem__("odom", counts["odom"] + 1), 10)

    def state_cb(msg):
        counts["state"] += 1
        try:
            last_state["v"] = msg.data
        except Exception:
            pass

    node.create_subscription(__import__("std_msgs.msg", fromlist=["String"]).String, "/lf/sportmodestate", state_cb, 10)
    t0 = time.time()
    while time.time() - t0 < 4.0:
        rclpy.spin_once(node, timeout_sec=0.1)
    print("counts:", json.dumps(counts))
    if last_state["v"]:
        print("state:", str(last_state["v"])[:400])
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
