"""Probe lidar z/r structure to separate floor from obstacles; compare band thresholds."""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import PointCloud2


def cloud_xyz(msg):
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    step = msg.point_step
    n = buf.size // step
    mat = buf[: n * step].reshape(n, step)
    out = np.empty((n, 3), dtype=np.float32)
    for i, off in enumerate((0, 4, 8)):
        out[:, i] = np.frombuffer(mat[:, off:off + 4].copy().tobytes(), dtype="<f4")
    return out[np.isfinite(out).all(axis=1)]


class Probe(Node):
    def __init__(self):
        super().__init__("lidar_probe3")
        q = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(PointCloud2, "/livox/lidar", self._cb, q)
        self.n = 0
        self.done = False

    def _cb(self, msg):
        self.n += 1
        if self.n != 4:
            return
        self.done = True
        p = cloud_xyz(msg)
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        r = np.hypot(x, y)
        az = np.degrees(np.arctan2(y, x))
        print("z percentiles per range bin:")
        for lo, hi in ((0.6, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 5.0), (5.0, 10.0)):
            m = (r >= lo) & (r < hi)
            if int(m.sum()) < 5:
                print("  r[%.1f,%.1f) n=%d" % (lo, hi, int(m.sum()))); continue
            zz = z[m]
            print("  r[%.1f,%.1f) n=%5d z: p1=%.2f p5=%.2f p10=%.2f p25=%.2f p50=%.2f p75=%.2f p90=%.2f p99=%.2f" % (
                lo, hi, int(m.sum()), *[np.percentile(zz, q) for q in (1, 5, 10, 25, 50, 75, 90, 99)]))
        for zlo, zhi in ((-0.22, 2.2), (0.10, 2.2), (0.05, 2.2)):
            print("band z in [%.2f,%.2f):" % (zlo, zhi))
            band = (z > zlo) & (z < zhi) & (r > 0.6) & (r < 30.0)
            for a0 in (0, 90, 105, 120, -90, -75, -60, -30, 30, 135, 165):
                m = band & (az >= a0) & (az < a0 + 15)
                c = int(m.sum())
                if c < 10:
                    print("  az %4d..%4d n=%4d empty" % (a0, a0 + 15, c)); continue
                rr = r[m]
                print("  az %4d..%4d n=%4d p10=%5.2f p50=%5.2f p90=%5.2f" % (a0, a0 + 15, c, np.percentile(rr, 10), np.percentile(rr, 50), np.percentile(rr, 90)))
        self.get_logger().info("done")


def main():
    rclpy.init(); node = Probe()
    while not node.done:
        rclpy.spin_once(node, timeout_sec=0.5)
    node.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
