"""MID360 /livox/lidar sector metrics + depth-band metrics (numpy only).

Radar geometry (probe 2026-12-20): Livox MID360 mounted level under/at the
front of the body, livox_frame x = forward, y = left, z = up, floor plane near
z ~ -0.05..0.05 (sensor frame).  Returns with r < 0.6 are the robot body itself
(x in [-0.11,0.08], y in [-0.09,0.09], z in [0,0.07]).

Only RANGE STATISTICS per horizontal sector are produced here; they feed the
scene judge (deepseeknav.scene.SceneTracker).  No steering comes from this.
"""

from __future__ import annotations

import math

import numpy as np

# datatype ids of sensor_msgs/PointField -> numpy dtype
_DTYPE = {1: "i1", 2: "u1", 3: "<i2", 4: "<u2", 5: "<i4", 6: "<u4", 7: "<f4", 8: "<f8"}


def cloud_to_xyz(msg) -> np.ndarray:
    """Parse x/y/z columns from a PointCloud2 without sensor_msgs_py.

    Vectorised: slices columns by field offset; drops non-finite rows.
    """
    fields = {f.name: f for f in msg.fields}
    for k in ("x", "y", "z"):
        if k not in fields:
            raise ValueError(f"point cloud has no {k} field")
    n = int(msg.width) * int(msg.height)
    step = int(msg.point_step)
    if n <= 0 or step <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if buf.size < n * step:
        n = buf.size // step
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    mat = buf[: n * step].reshape(n, step)
    out = np.empty((n, 3), dtype=np.float32)
    for i, k in enumerate(("x", "y", "z")):
        f = fields[k]
        dt = np.dtype(_DTYPE.get(int(f.datatype), "<f4"))
        col = mat[:, f.offset:f.offset + dt.itemsize].copy().tobytes()
        # copy() on a non-contiguous column makes tobytes contiguous
        arr = np.frombuffer(col, dtype=dt)
        out[:, i] = arr.astype(np.float32)
    return out[np.isfinite(out).all(axis=1)]


def _sector(x, y, r, az, lo, hi) -> tuple[int, float | None, float | None]:
    m = (az >= lo) & (az < hi)
    n = int(np.count_nonzero(m))
    if n < 25:
        return n, None, None
    rr = r[m]
    return n, float(np.percentile(rr, 10)), float(np.percentile(rr, 50))


def sector_metrics_from_xyz(pts, settings, stamp_s: float = 0.0) -> dict:
    """Above-floor range stats in 7 horizontal sectors from base-frame xyz.

    Sectors (azimuth, +left): front, front_left, front_right, left, right,
    rear_left, rear_right.  The first three legacy keys (front/left/right) are
    kept identical to the original implementation; the additional sectors feed
    the door passage evidence (auxiliary) only.
    """
    pts = np.asarray(pts, dtype=np.float64) if pts is not None else np.zeros((0, 3))
    n_total = int(pts.shape[0]) if pts.ndim == 2 and pts.shape[1] >= 3 else 0
    out = {
        "n_total": n_total, "front_p10": None, "front_p50": None, "front_n": 0,
        "left_p10": None, "left_p50": None, "left_n": 0,
        "right_p10": None, "right_p50": None, "right_n": 0,
        "stamp_s": float(stamp_s),
    }
    # extended sectors default to unavailable
    for name in ("front_left", "front_right", "rear_left", "rear_right"):
        out[f"{name}_p10"] = None
        out[f"{name}_p50"] = None
        out[f"{name}_n"] = 0
    if n_total == 0:
        return out
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    r = np.hypot(x, y).astype(np.float64)
    keep = (
        (z >= float(settings.lidar_z_min_m))
        & (z <= float(settings.lidar_z_max_m))
        & (r >= float(settings.lidar_min_range_m))
        & (r <= float(settings.lidar_max_range_m))
    )
    if int(np.count_nonzero(keep)) < 40:
        return out
    xk, yk, rk = x[keep], y[keep], r[keep]
    az = np.degrees(np.arctan2(yk, xk)) - float(getattr(settings, "lidar_yaw_offset_deg", 0.0))
    half = float(settings.lidar_sector_deg)
    lo, hi = float(settings.lidar_side_lo_deg), float(settings.lidar_side_hi_deg)
    n, p10, p50 = _sector(xk, yk, rk, az, -half, half + 1e-6)
    out.update({"front_n": n, "front_p10": p10, "front_p50": p50})
    n, p10, p50 = _sector(xk, yk, rk, az, lo, hi)
    out.update({"left_n": n, "left_p10": p10, "left_p50": p50})
    n, p10, p50 = _sector(xk, yk, rk, az, -hi, -lo)
    out.update({"right_n": n, "right_p10": p10, "right_p50": p50})
    # extended sectors for auxiliary door-passage evidence (MID360 has 360 deg)
    ext = (("front_left", half, lo), ("front_right", -lo, -half),
           ("rear_left", hi, min(165.0, hi + 50.0)),
           ("rear_right", -min(165.0, hi + 50.0), -hi))
    for name, a, b in ext:
        n, p10, p50 = _sector(xk, yk, rk, az, a, b)
        out[f"{name}_n"] = n
        out[f"{name}_p10"] = p10
        out[f"{name}_p50"] = p50
    return out


def lidar_sector_metrics(msg, settings) -> dict:
    """Above-floor range stats: front / left wall / right wall sectors."""
    pts = cloud_to_xyz(msg)
    stamp_s = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
    return sector_metrics_from_xyz(pts, settings, stamp_s=stamp_s)


def depth_front_metrics(col_min, col_ang_deg, settings) -> dict:
    """Forward-sector depth column statistics (open vs near returns).

    ``col_min`` is the per-column minimum valid depth in the middle band (inf
    where no valid depth), ``col_ang_deg`` the azimuth (+ right).  The forward
    sector is |azimuth| <= depth_sector_deg.
    """
    out = {"front_inf_ratio": None, "front_near_ratio": None,
           "front_valid_ratio": None, "front_p50": None, "front_cols": 0}
    if col_min is None or col_ang_deg is None:
        return out
    half = float(getattr(settings, "depth_sector_deg", 20.0))
    cols = np.abs(col_ang_deg) <= half
    n = int(np.count_nonzero(cols))
    out["front_cols"] = n
    if n < 8:
        return out
    vals = np.asarray(col_min)[cols]
    finite = np.isfinite(vals)
    nvalid = int(np.count_nonzero(finite))
    half_len = float(settings.robot_length_m) * 0.5
    out["front_inf_ratio"] = float(n - nvalid) / float(n)
    out["front_valid_ratio"] = float(nvalid) / float(n)
    if nvalid > 0:
        clearance = vals[finite] - half_len
        near_thr = float(getattr(settings, "corridor_depth_front_m", 1.6))
        out["front_near_ratio"] = float(np.count_nonzero(clearance <= near_thr)) / float(n)
        out["front_p50"] = float(np.median(clearance))
    else:
        out["front_near_ratio"] = 0.0
    return out
