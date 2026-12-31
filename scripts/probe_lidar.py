"""Probe /livox/lidar: field layout + horizontal free-space sectors (offline helper)."""
import math
import sys
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import PointCloud2

_FIELD_DT = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


def cloud_xyz(msg: PointCloud2):
    names = [f.name for f in msg.fields]
    offs = {f.name: (f.offset, f.datatype) for f in msg.fields}
    print("fields:", [(f.name, f.offset, f.datatype) for f in msg.fields])
    print("point_step", msg.point_step, "row_step", msg.row_step, "w", msg.width, "h", msg.height,
          "frame", msg.header.frame_id, "bigendian", msg.is_bigendian)
    if not all(k in offs for k in ("x", "y", "z")):
        print("no xyz fields -> cannot parse")
        return None
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("pad", "u1", (msg.point_step - 12,))]) \
        if offs["x"][0] == 0 and offs["y"][0] == 4 and offs["z"][0] == 8 else None
    if dt is None:
        return None
    buf = np.frombuffer(bytes(msg.data), dtype=dt)
    x = buf["x"].astype(np.float64); y = buf["y"].astype(np.float64); z = buf["z"].astype(np.float64)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & ((x * x + y * y) > 1e-6)
    return x[ok], y[ok], z[ok]


class Probe(Node):
    def __init__(self):
        super().__init__("lidar_probe")
        q = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(PointCloud2, "/livox/lidar", self._cb, q)
        self.n = 0
        self.done = False

    def _cb(self, msg):
        self.n += 1
        if self.n != 3:
            return
        out = cloud_xyz(msg)
        self.done = True
        if out is None:
            return
        x, y, z = out
        print("points:", len(x))
        r = np.hypot(x, y); az = np.degrees(np.arctan2(y, x))
        print("r stats: p5 %.2f p50 %.2f p95 %.2f max %.2f" % (np.percentile(r, 5), np.percentile(r, 50), np.percentile(r, 95), r.max()))
        print("z stats: min %.2f p5 %.2f p50 %.2f p95 %.2f max %.2f" % (z.min(), np.percentile(z, 5), np.percentile(z, 50), np.percentile(z, 95), z.max()))
        # horizontal band: z between -0.6 and 1.8 (assuming lidar z up)
        band = (z > -0.6) & (z < 1.8) & (r > 0.15) & (r < 40.0)
        print("band pts:", int(band.sum()))
        step = 15
        print("az-sector (deg from +x, +left) -> nearest obstacle r (10th pct), median r")
        for a0 in range(-165, 180, step):
            m = band & (az >= a0) & (az < a0 + step)
            if int(m.sum()) < 20:
                print("  %4d..%4d  pts=%4d  (empty)" % (a0, a0 + step, int(m.sum())))
                continue
            rr = r[m]
            print("  %4d..%4d  pts=%4d  p10=%5.2f  p50=%5.2f  p90=%5.2f" % (
                a0, a0 + step, int(m.sum()), np.percentile(rr, 10), np.percentile(rr, 50), np.percentile(rr, 90)))
        self.get_logger().info("probe done")


def main():
    rclpy.init()
    node = Probe()
    while not node.done:
        rclpy.spin_once(node, timeout_sec=0.5)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
