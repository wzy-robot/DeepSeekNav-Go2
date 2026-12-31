"""Probe /livox/lidar geometry: floor plane, self-body returns, obstacle sectors."""
import math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import PointCloud2


def cloud_xyz(msg: PointCloud2):
    out = np.empty((msg.width * msg.height, 3), dtype=np.float32)
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    step = msg.point_step
    n = buf.size // step
    mat = buf[: n * step].reshape(n, step)
    for i, off in enumerate((0, 4, 8)):
        out[:, i] = np.frombuffer(mat[:, off:off + 4].copy().tobytes(), dtype="<f4")
    m = np.isfinite(out).all(axis=1)
    return out[m]


class Probe(Node):
    def __init__(self):
        super().__init__("lidar_probe2")
        q = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(PointCloud2, "/livox/lidar", self._cb, q)
        self.n = 0
        self.done = False

    def _cb(self, msg):
        self.n += 1
        if self.n != 4:
            return
        self.done = True
        pts = cloud_xyz(msg)
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        r = np.hypot(x, y)
        # 1) z histogram
        hist, edges = np.histogram(z, bins=np.arange(-0.6, 6.4, 0.25))
        print("z hist (0.25 m bins):")
        for i, h in enumerate(hist):
            if h:
                print("  z [%5.2f,%5.2f): %5d" % (edges[i], edges[i + 1], h))
        # floor detection: mode of z among points r>1
        zc = z[r > 0.8]
        print("z quantiles (r>0.8): " + " ".join("p%d=%.2f" % (q, np.percentile(zc, q)) for q in (1, 5, 10, 25, 50, 75, 90, 95, 99)))
        # 2) self-body returns: r<0.6
        near = r < 0.6
        print("near points r<0.6:", int(near.sum()))
        if int(near.sum()):
            print("  near xy range x[%.2f,%.2f] y[%.2f,%.2f] z[%.2f,%.2f]" % (x[near].min(), x[near].max(), y[near].min(), y[near].max(), z[near].min(), z[near].max()))
        # 3) obstacle sectors: z in [-0.25, 2.2] and above floor; excluding ground (floor around -0.4)
        band = (z > -0.22) & (z < 2.2) & (r > 0.6) & (r < 30.0)
        print("band pts (z>-0.22 & z<2.2, r>0.6):", int(band.sum()))
        az = np.degrees(np.arctan2(y, x))
        step = 15
        for a0 in range(-180, 180, step):
            m = band & (az >= a0) & (az < a0 + step)
            c = int(m.sum())
            if c < 15:
                print("  %4d..%4d  pts=%4d  (empty/sparse)" % (a0, a0 + step, c))
                continue
            rr = r[m]
            print("  %4d..%4d  pts=%4d  p10=%5.2f p25=%5.2f p50=%5.2f p90=%5.2f max=%5.2f" % (
                a0, a0 + step, c, np.percentile(rr, 10), np.percentile(rr, 25), np.percentile(rr, 50), np.percentile(rr, 90), rr.max()))
        # 4) floor plane fit: points near mode z
        zm = float(np.median(z[(r > 0.8) & (z < 0.0) & (z > -0.6)])) if int(((r > 0.8) & (z < 0.0) & (z > -0.6)).sum()) > 100 else None
        print("floor mode z:", zm)
        self.get_logger().info("done")


def main():
    rclpy.init()
    node = Probe()
    while not node.done:
        rclpy.spin_once(node, timeout_sec=0.5)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
