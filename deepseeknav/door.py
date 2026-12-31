"""Local door detection, temporary spatial memory and crossing geometry.

This module implements the perception / tracking half of the PASS_DOOR skill:

* ``detect_doors_from_points``  : 3D lidar (Livox) -> wall-opening candidates
  (floor / self returns removed, azimuth-bin range contour -> gap bounded by
  vertical post structure on both sides -> posts in odom frame, free width).
* ``detect_doors_from_depth``   : RGB-D aligned depth -> opening candidates
  (lower-confidence fallback / cross-check; experimental).
* ``DoorTrack`` / ``DoorTracker``: locked temporary door memory in odom with
  association distance / normal / width / time / uncertainty constraints.
  A locked target is NEVER overwritten by another (possibly higher-score)
  door: other observations are only counted as rejected candidates; when the
  target stops being observed the track goes ``coasting`` (odom keeps the
  door fixed in odom) and finally ``lost`` (state machine -> HOLD / FAILED).
* geometry helpers: signed distance to the threshold line, lateral error,
  body-envelope corners and minimum signed distance.

Conventions (identical to ``deepseeknav.geometry``):
  body frame x forward, y left, yaw ccw; odom frame (x, y, yaw).
  Door frame: P_L = left post seen from the robot's front side (robot-left),
  P_R = right post; tangent t = normalize(P_R - P_L) (left -> right),
  normal n = (-t_y, t_x), oriented ONCE so that the robot that locks the door
  is on the negative side (d = dot(P - P_C, n) < 0 in front of the door).
  d > 0 means the robot center is past the threshold line (behind the door).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

from .geometry import TimedPose, wrap_angle

Point2 = tuple[float, float]


# ---------------------------------------------------------------------------
# small vector helpers (pure stdlib)
# ---------------------------------------------------------------------------

def _finite(*vals: float) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals)


def _sub(a: Point2, b: Point2) -> Point2:
    return (a[0] - b[0], a[1] - b[1])


def _add(a: Point2, b: Point2) -> Point2:
    return (a[0] + b[0], a[1] + b[1])


def _mul(a: Point2, k: float) -> Point2:
    return (a[0] * k, a[1] * k)


def _dot(a: Point2, b: Point2) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _norm(a: Point2) -> float:
    return math.hypot(a[0], a[1])


def _unit(a: Point2) -> Point2:
    n = _norm(a)
    if n < 1e-9:
        return (0.0, 0.0)
    return (a[0] / n, a[1] / n)


def body_to_odom(pose: TimedPose, p_body: Point2) -> Point2:
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    return (pose.x + c * p_body[0] - s * p_body[1],
            pose.y + s * p_body[0] + c * p_body[1])


def odom_to_body(pose: TimedPose, p_odom: Point2) -> Point2:
    dx, dy = p_odom[0] - pose.x, p_odom[1] - pose.y
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    return (c * dx + s * dy, -s * dx + c * dy)


# ---------------------------------------------------------------------------
# door geometry
# ---------------------------------------------------------------------------

def door_axes_from_posts(left_post: Point2, right_post: Point2):
    """(center, tangent(left->right), normal (-t_y, t_x), width)."""
    center = ((left_post[0] + right_post[0]) * 0.5,
              (left_post[1] + right_post[1]) * 0.5)
    t = _unit(_sub(right_post, left_post))
    n = (-t[1], t[0])
    width = _norm(_sub(right_post, left_post))
    return center, t, n, width


def orient_normal_towards_front(center: Point2, n: Point2, robot_xy: Point2) -> Point2:
    """Orient n so that the robot is on the negative side (in front of the door)."""
    d = _dot(_sub(robot_xy, center), n)
    if d > 1e-9:
        return (-n[0], -n[1])
    return n


def body_corners(pose: TimedPose, length_m: float, width_m: float,
                 pad_m: float = 0.0) -> list[Point2]:
    """Four body-envelope corners in odom from the pose and robot dimensions."""
    hl = length_m * 0.5 + pad_m
    hw = width_m * 0.5 + pad_m
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    out = []
    for fx, fy in ((hl, hw), (hl, -hw), (-hl, hw), (-hl, -hw)):
        out.append((pose.x + c * fx - s * fy, pose.y + s * fx + c * fy))
    return out


def projected_body_extent(yaw_rel: float, length_m: float, width_m: float,
                          pad_m: float = 0.0) -> float:
    """Width of the rotated body envelope projected on the door tangent."""
    hl = length_m * 0.5 + pad_m
    hw = width_m * 0.5 + pad_m
    return 2.0 * (abs(math.cos(yaw_rel)) * hw + abs(math.sin(yaw_rel)) * hl)


def signed_distance(pose_xy: Point2, center: Point2, normal: Point2) -> float:
    return _dot(_sub(pose_xy, center), normal)


def lateral_error(pose_xy: Point2, center: Point2, tangent: Point2) -> float:
    return _dot(_sub(pose_xy, center), tangent)


@dataclass
class DoorObservation:
    left_post_odom: Point2
    right_post_odom: Point2
    free_width_m: float
    confidence: float = 0.5
    source: str = "lidar"          # lidar | depth | mock
    stamp_s: float = 0.0
    door_width_m: float = 0.0      # nominal frame width (free width if unknown)
    extra: dict = field(default_factory=dict)

    def center(self) -> Point2:
        return ((self.left_post_odom[0] + self.right_post_odom[0]) * 0.5,
                (self.left_post_odom[1] + self.right_post_odom[1]) * 0.5)


@dataclass
class DoorTrack:
    door_id: str
    left_post_odom: Point2
    right_post_odom: Point2
    center_odom: Point2
    door_normal: Point2
    tangent: Point2
    door_width_m: float
    free_width_m: float
    confidence: float = 0.0
    first_seen_timestamp: float = 0.0
    last_seen_timestamp: float = 0.0
    tracking_state: str = "locked"        # locked | coasting | lost
    position_uncertainty_m: float = 0.05
    hits: int = 0
    missed: int = 0
    locked: bool = True
    origin_robot_xy: Point2 = (0.0, 0.0)
    source: str = "lidar"

    def e_interval(self) -> tuple[float, float]:
        """Lateral interval of the two posts along the tangent (e_L, e_R)."""
        e_l = lateral_error(self.left_post_odom, self.center_odom, self.tangent)
        e_r = lateral_error(self.right_post_odom, self.center_odom, self.tangent)
        return (min(e_l, e_r), max(e_l, e_r))

    def to_dict(self) -> dict:
        return {
            "door_id": self.door_id,
            "left_post_odom": [round(self.left_post_odom[0], 3), round(self.left_post_odom[1], 3)],
            "right_post_odom": [round(self.right_post_odom[0], 3), round(self.right_post_odom[1], 3)],
            "center_odom": [round(self.center_odom[0], 3), round(self.center_odom[1], 3)],
            "door_normal": [round(self.door_normal[0], 4), round(self.door_normal[1], 4)],
            "tangent": [round(self.tangent[0], 4), round(self.tangent[1], 4)],
            "door_width": round(self.door_width_m, 3),
            "free_width": round(self.free_width_m, 3),
            "confidence": round(self.confidence, 3),
            "first_seen_timestamp": self.first_seen_timestamp,
            "last_seen_timestamp": self.last_seen_timestamp,
            "tracking_state": self.tracking_state,
            "position_uncertainty": round(self.position_uncertainty_m, 3),
            "hits": self.hits,
            "missed": self.missed,
            "source": self.source,
        }


def _make_door_id(left: Point2, right: Point2, t: float) -> str:
    raw = f"{left[0]:.2f},{left[1]:.2f}|{right[0]:.2f},{right[1]:.2f}|{t:.0f}"
    return "door-" + hashlib.md5(raw.encode()).hexdigest()[:8]


# ---------------------------------------------------------------------------
# lidar 3D point-cloud door (opening) detector
# ---------------------------------------------------------------------------

def _empty_result() -> dict:
    return {"observations": [], "n_points_used": 0, "reason": ""}


def detect_doors_from_points(xyz, pose: TimedPose, settings,
                             stamp_s: float = 0.0,
                             source: str = "lidar") -> list[DoorObservation]:
    """Detect doorway openings in a base-frame point cloud (x fwd, y left, z up).

    Method (chosen for sparse Livox clouds, no global map):
      1. drop floor points (z band), robot-self returns and out-of-range points;
      2. project the remaining points to azimuth bins across the front half
         plane (+-90 deg); a bin is "occupied" when it holds enough points whose
         median range is within the near-wall range;
      3. a doorway is a contiguous run of free bins bounded on BOTH sides by
         occupied bins (so an all-empty / no-return scene is never considered
         passable), with plausible post structure (vertical span) on both sides
         and a free width inside [min_width, max_width];
      4. the posts are the gap-edge points of the two boundary bins, converted
         body -> odom with the pose at observation time.
    Obstacles inside the opening (half-open door leaf, a box) own their angular
    bins and therefore shrink the free run (or split it), so the reported free
    width is the actual usable gap, not the nominal frame width.
    """
    try:
        import numpy as np
    except Exception:  # pragma: no cover - numpy is present on NX / desktop
        return []
    pts = np.asarray(xyz, dtype=np.float64) if xyz is not None else np.zeros((0, 3))
    if pts.ndim != 2 or pts.shape[0] < 5 or pts.shape[1] < 3:
        return []
    if pose is None:
        return []
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    r = np.hypot(x, y)
    keep = (
        np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        & (z >= float(settings.door_lidar_z_lo_m))
        & (z <= float(settings.door_lidar_z_hi_m))
        & (r >= float(settings.door_lidar_min_range_m))
        & (r <= float(getattr(settings, 'door_lidar_filter_range_m', max(9.0, float(settings.door_lidar_max_range_m)))))
    )
    # remove robot-self box (body returns near base_link origin)
    half_l = float(settings.robot_length_m) * 0.5 + 0.06
    half_w = float(settings.robot_width_m) * 0.5 + 0.06
    keep &= ~((np.abs(x) <= half_l) & (np.abs(y) <= half_w))
    pts = pts[keep]
    if pts.shape[0] < int(settings.door_lidar_min_post_points) * 2:
        return []

    # lidar yaw offset (forward axis offset vs body)
    yaw_off = math.radians(float(getattr(settings, "lidar_yaw_offset_deg", 0.0)))
    if abs(yaw_off) > 1e-9:
        c, s = math.cos(-yaw_off), math.sin(-yaw_off)
        x = c * pts[:, 0] - s * pts[:, 1]
        y = s * pts[:, 0] + c * pts[:, 1]
    else:
        x = pts[:, 0]
        y = pts[:, 1]
    z = pts[:, 2]
    r = np.hypot(x, y)
    az = np.degrees(np.arctan2(y, x))  # + left

    # the opening detector analyses the front half plane only: rear returns
    # must NOT be clipped into the edge bins (that would fake a near wall)
    front = (az >= -90.0) & (az < 90.0)
    if int(np.count_nonzero(front)) < int(settings.door_lidar_min_post_points) * 2:
        return []
    x, y, z, r, az = x[front], y[front], z[front], r[front], az[front]

    bin_deg = float(settings.door_lidar_bin_deg)
    # bins across [-90, +90) deg (front half plane), index 0 = -90
    n_bins = int(round(180.0 / bin_deg))
    edges = np.linspace(-90.0, 90.0, n_bins + 1)
    idx = np.clip(((az + 90.0) / bin_deg).astype(int), 0, n_bins - 1)

    min_pts = int(settings.door_lidar_min_bin_points)
    bin_p50 = np.full(n_bins, np.inf)
    bin_n = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        m = idx == b
        n = int(np.count_nonzero(m))
        bin_n[b] = n
        if n >= min_pts:
            # use a low percentile so a bin that contains ANY solid near-wall
            # structure (door post edge, box) is not mixed away by far returns
            bin_p50[b] = float(np.percentile(r[m], 20))

    # ---- detect openings by RANGE DISCONTINUITY between adjacent bins.
    # An opening is where the range contour jumps farther (into the room /
    # corridor behind the doorway) and then drops back to the near wall on the
    # other side.  This also works when the space behind the door is not empty
    # (e.g. the opposite corridor wall at ~6 m is visible through the opening)
    # and when the near wall recedes gradually along the robot's side.
    jump_factor = 1.30
    jump_abs = 0.35

    def _is_deeper(r_far: float, r_near: float) -> bool:
        if not math.isfinite(r_near):
            return False
        if not math.isfinite(r_far):
            return True
        return (r_far >= r_near * jump_factor - 1e-9) and (r_far - r_near >= jump_abs)

    up = np.zeros(n_bins - 1, dtype=bool)      # edge b -> b+1 jumps deeper (gap starts b+1)
    down = np.zeros(n_bins - 1, dtype=bool)    # edge b -> b+1 drops back to wall (gap ends b)
    for b in range(n_bins - 1):
        if _is_deeper(bin_p50[b + 1], bin_p50[b]):
            up[b] = True
        if _is_deeper(bin_p50[b], bin_p50[b + 1]):
            down[b] = True

    obs: list[DoorObservation] = []
    b = 0
    while b < n_bins - 1:
        if not up[b]:
            b += 1
            continue
        b0 = b + 1                    # first bin of the deeper run
        # find the matching drop back to the wall
        b1 = None
        k = b0
        while k < n_bins - 1:
            if down[k]:
                b1 = k
                break
            k += 1
        if b1 is None or b1 < b0:
            b += 1
            continue
        left_b = b1 + 1               # larger azimuth = robot-left post side
        right_b = b0 - 1              # smaller azimuth = robot-right post side
        b = b1 + 1
        if left_b >= n_bins or right_b < 0:
            continue
        if bin_n[left_b] < min_pts or bin_n[right_b] < min_pts:
            continue
        if not (math.isfinite(bin_p50[left_b]) and math.isfinite(bin_p50[right_b])):
            continue

        # vertical post structure required on both boundary bins
        m_l = idx == left_b
        m_r = idx == right_b
        zl = z[m_l]
        zr = z[m_r]
        if zl.size < int(settings.door_lidar_min_post_points) or zr.size < int(settings.door_lidar_min_post_points):
            continue
        if (float(zl.max() - zl.min()) < float(settings.door_lidar_min_post_height_m)
                or float(zr.max() - zr.min()) < float(settings.door_lidar_min_post_height_m)):
            continue

        ref_l = float(bin_p50[left_b])
        ref_r = float(bin_p50[right_b])

        def _edge_point(mask, side: int, ref_range: float) -> Optional[Point2]:
            xs, ys, azs, rs = x[mask], y[mask], az[mask], r[mask]
            if xs.size == 0:
                return None
            # keep only points consistent with the near boundary structure
            # (stray rays through the gap reaching a far wall are dropped)
            m2 = rs <= ref_range * 1.35 + 0.10
            if np.count_nonzero(m2) >= 1:
                xs, ys, azs = xs[m2], ys[m2], azs[m2]
            order = np.argsort(azs)
            xs, ys, azs = xs[order], ys[order], azs[order]
            kk = max(1, min(5, xs.size))
            sel = slice(0, kk) if side > 0 else slice(xs.size - kk, xs.size)
            return (float(np.mean(xs[sel])), float(np.mean(ys[sel])))

        p_left_b = _edge_point(m_l, +1, ref_l)
        p_right_b = _edge_point(m_r, -1, ref_r)
        if p_left_b is None or p_right_b is None:
            continue
        left_post = body_to_odom(pose, p_left_b)
        right_post = body_to_odom(pose, p_right_b)
        width = _norm(_sub(left_post, right_post))
        if width < float(settings.door_min_width_m) or width > float(settings.door_max_width_m):
            continue
        # the opening must be bounded by wall structure within lock range
        boundary_max = max(float(bin_p50[left_b]), float(bin_p50[right_b]))
        if boundary_max > float(settings.door_detect_lock_range_m) + 1.0:
            continue
        center_b = ((p_left_b[0] + p_right_b[0]) * 0.5, (p_left_b[1] + p_right_b[1]) * 0.5)
        rng = math.hypot(center_b[0], center_b[1])
        if rng > float(settings.door_detect_lock_range_m) + width:
            continue
        n_support = min(int(bin_n[left_b]), int(bin_n[right_b]), 20)
        conf = 0.55 + 0.02 * n_support + min(0.15, width / 10.0)
        conf = max(0.2, min(0.95, conf))
        obs.append(DoorObservation(
            left_post_odom=left_post,
            right_post_odom=right_post,
            free_width_m=width,
            door_width_m=width,
            confidence=conf,
            source=source,
            stamp_s=float(stamp_s),
            extra={"n_gap_bins": int(b1 - b0 + 1),
                   "post_points": [int(zr.size), int(zl.size)],
                   "boundary_range": [float(bin_p50[right_b]), float(bin_p50[left_b])]},
        ))
    # sort by confidence descending
    obs.sort(key=lambda o: -o.confidence)
    return obs


# ---------------------------------------------------------------------------
# depth-depth door detector (experimental, lower confidence)
# ---------------------------------------------------------------------------

def detect_doors_from_depth(depth_m, pose: TimedPose, settings,
                            fx: float | None = None, cx: float | None = None,
                            stamp_s: float = 0.0,
                            source: str = "depth") -> list[DoorObservation]:
    """Detect a doorway opening from an aligned depth image (mm or m).

    Experimental fallback / cross-check: a doorway is a contiguous angular run
    of "far / no-return" columns bounded on both sides by near wall columns whose
    3D points are within reach.  Not used as the primary lock source when lidar
    observations are available; it never converts a no-return image (all
    invalid depth) into a passable opening.
    """
    try:
        import numpy as np
    except Exception:  # pragma: no cover
        return []
    if depth_m is None or pose is None:
        return []
    d = np.asarray(depth_m, dtype=np.float64)
    if d.ndim != 2 or d.shape[0] < 8 or d.shape[1] < 16:
        return []
    if float(np.nanmax(d)) > 20.0:
        d = d * 0.001
    h, w = d.shape
    band = d[int(h * 0.30):int(h * 0.72), :]
    valid = np.isfinite(band) & (band > 0.08) & (band < float(settings.door_depth_max_range_m) * 2.0)
    if int(np.count_nonzero(valid)) < 30:
        return []        # no valid depth at all -> never an opening
    col = np.where(valid, band, np.inf).min(axis=0)
    if fx is None or fx <= 0:
        fx = 0.5 * w / math.tan(math.radians(float(settings.hfov_deg) * 0.5))
    if cx is None:
        cx = 0.5 * w
    u = np.arange(w, dtype=np.float64)
    # camera azimuth + right; body + left -> negate
    ang = -np.degrees(np.arctan2(u - cx, fx))

    bin_deg = float(settings.door_depth_bin_deg)
    n_bins = int(round(140.0 / bin_deg))     # [-70, +70] deg
    edges = np.linspace(-70.0, 70.0, n_bins + 1)
    idx = np.clip(((ang + 70.0) / bin_deg).astype(int), 0, n_bins - 1)
    far_m = float(settings.door_depth_far_m)
    wall_m = float(settings.door_depth_wall_m)
    min_cols = int(settings.door_depth_min_bin_cols)
    free = np.ones(n_bins, dtype=bool)
    bin_d = np.full(n_bins, np.inf)
    bin_n = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        m = idx == b
        n = int(np.count_nonzero(m))
        bin_n[b] = n
        if n < min_cols:
            continue
        vals = col[m]
        fin = vals[np.isfinite(vals)]
        if fin.size == 0:
            continue
        d50 = float(np.median(fin))
        bin_d[b] = d50
        if d50 <= wall_m:
            free[b] = False
    obs: list[DoorObservation] = []
    b = 0
    while b < n_bins:
        if not free[b]:
            b += 1
            continue
        b0 = b
        while b < n_bins and free[b]:
            b += 1
        b1 = b - 1
        if b0 == 0 or b1 == n_bins - 1:
            continue
        lb, rb = b1 + 1, b0 - 1
        if bin_n[lb] < min_cols or bin_n[rb] < min_cols:
            continue
        if not (math.isfinite(bin_d[lb]) and math.isfinite(bin_d[rb])):
            continue
        if bin_d[lb] > wall_m or bin_d[rb] > wall_m:
            continue

        def _col_point(bin_i: int, side: int) -> Point2:
            m = idx == bin_i
            vals = col[m]
            a = ang[m]
            ok = np.isfinite(vals)
            vals = vals[ok]
            a = a[ok]
            if vals.size == 0:
                return (0.0, 0.0)
            order = np.argsort(a)
            vals, a = vals[order], a[order]
            k = max(1, vals.size // 3)
            idxs = slice(0, k) if side < 0 else slice(vals.size - k, vals.size)
            depth_med = float(np.median(vals[idxs]))
            az_med = math.radians(float(np.median(a[idxs])))
            return (depth_med * math.cos(az_med), depth_med * math.sin(az_med) + 0.0)

        pl_b = _col_point(lb, +1)   # left side has higher azimuth (+ body left)
        pr_b = _col_point(rb, -1)
        left_post = body_to_odom(pose, pl_b)
        right_post = body_to_odom(pose, pr_b)
        width = _norm(_sub(left_post, right_post))
        if width < float(settings.door_depth_min_width_m) or width > float(settings.door_max_width_m):
            continue
        if pl_b[0] <= 0.05 or pr_b[0] <= 0.05:
            continue
        conf = 0.45
        obs.append(DoorObservation(
            left_post_odom=left_post, right_post_odom=right_post,
            free_width_m=width, door_width_m=width, confidence=conf,
            source=source, stamp_s=float(stamp_s),
        ))
    obs.sort(key=lambda o: -o.confidence)
    return obs


# ---------------------------------------------------------------------------
# DoorTracker: locked temporary door memory
# ---------------------------------------------------------------------------

class DoorTracker:
    """Single locked target door in odom + association / loss handling."""

    def __init__(self, settings) -> None:
        self.s = settings
        self.track: Optional[DoorTrack] = None
        self.candidates_recent: list[tuple[float, DoorObservation]] = []
        self.rejected_observations: int = 0
        self.replaced: int = 0
        self.conflict: bool = False
        self.conflict_reason: str = ""
        self.last_assoc_error_m: float = 0.0
        self.total_observations: int = 0
        self.accepted_observations: int = 0
        self.lock_timestamp: float | None = None
        self._last_update_t: float | None = None

    def reset(self) -> None:
        self.track = None
        self.candidates_recent = []
        self.rejected_observations = 0
        self.replaced = 0
        self.conflict = False
        self.conflict_reason = ""
        self.last_assoc_error_m = 0.0
        self.total_observations = 0
        self.accepted_observations = 0
        self.lock_timestamp = None
        self._last_update_t = None

    # -- validation ---------------------------------------------------------
    def _valid_obs(self, obs: DoorObservation) -> bool:
        if obs is None:
            return False
        lx, ly = obs.left_post_odom
        rx, ry = obs.right_post_odom
        if not _finite(lx, ly, rx, ry, obs.free_width_m, obs.confidence):
            return False
        w = _norm(_sub((rx, ry), (lx, ly)))
        if w < float(self.s.door_min_width_m) or w > float(self.s.door_max_width_m):
            return False
        return True

    def _candidate_normal(self, obs: DoorObservation) -> tuple[Point2, Point2, Point2, float]:
        center, t, n, w = door_axes_from_posts(obs.left_post_odom, obs.right_post_odom)
        return center, t, n, w

    # -- search pooling -----------------------------------------------------
    def _try_lock_from_pool(self, now: float, pose: Optional[TimedPose]) -> Optional[DoorTrack]:
        s = self.s
        max_dist = float(s.door_assoc_max_dist_m)
        max_ang = math.radians(float(s.door_assoc_max_angle_deg))
        min_frames = max(1, int(s.door_min_detection_frames))
        # cluster observations by center + tangent consistency
        clusters: list[list[tuple[float, DoorObservation]]] = []
        for t, obs in self.candidates_recent:
            c, tan, n, w = self._candidate_normal(obs)
            placed = False
            for cl in clusters:
                c0, tan0, n0, w0 = self._candidate_normal(cl[-1][1])
                dist = _norm(_sub(c, c0))
                ang = math.acos(max(-1.0, min(1.0, abs(_dot(_unit(tan), _unit(tan0))))))
                dw = abs(w - w0)
                if (dist <= max_dist and ang <= max_ang
                        and dw <= float(s.door_assoc_max_width_diff_m)):
                    cl.append((t, obs))
                    placed = True
                    break
            if not placed:
                clusters.append([(t, obs)])
        best = None
        for cl in clusters:
            # require distinct frames in a short window
            # Require a current observation and distinct sensor frames.
            if cl[-1][0] != now:
                continue
            cl = list({(o.source, o.stamp_s): (t, o) for t, o in cl}.values())
            n_ok = len(cl)
            if n_ok < min_frames:
                continue
            # use the latest observations for the lock
            recent = cl[-min_frames:]
            pts_l = [o[1].left_post_odom for o in recent]
            pts_r = [o[1].right_post_odom for o in recent]
            lx = sum(p[0] for p in pts_l) / len(pts_l)
            ly = sum(p[1] for p in pts_l) / len(pts_l)
            rx = sum(p[0] for p in pts_r) / len(pts_r)
            ry = sum(p[1] for p in pts_r) / len(pts_r)
            left = (lx, ly)
            right = (rx, ry)
            center, t, n, width = door_axes_from_posts(left, right)
            if pose is not None:
                n = orient_normal_towards_front(center, n, (pose.x, pose.y))
            # if robot is not on the negative side (i.e. no front side info), drop
            conf = sum(o[1].confidence for o in recent) / len(recent)
            free_w = sum(o[1].free_width_m for o in recent) / len(recent)
            tid = _make_door_id(left, right, recent[-1][0])
            tr = DoorTrack(
                door_id=tid, left_post_odom=left, right_post_odom=right,
                center_odom=center, door_normal=n, tangent=t,
                door_width_m=width, free_width_m=min(free_w, width),
                confidence=conf, first_seen_timestamp=cl[0][0],
                last_seen_timestamp=recent[-1][0], tracking_state="locked",
                position_uncertainty_m=0.05, hits=n_ok, missed=0, locked=True,
                origin_robot_xy=(pose.x, pose.y) if pose is not None else (0.0, 0.0),
                source=recent[-1][1].source,
            )
            if best is None or tr.confidence > best.confidence:
                best = tr
        return best

    # -- main update --------------------------------------------------------
    def observe(self, now: float, observations: Optional[Sequence[DoorObservation]],
                pose: Optional[TimedPose], odom_valid: bool = True) -> dict:
        """Update tracking with the observations of ONE sensor frame."""
        s = self.s
        now = float(now)
        dt_step = 0.0 if self._last_update_t is None else max(0.0, now - self._last_update_t)
        dt_step = min(dt_step, 0.5)      # cap for time jumps
        self._last_update_t = now
        self.conflict = False
        self.conflict_reason = ""
        obs_list = [o for o in (observations or []) if self._valid_obs(o)]
        self.total_observations += len(obs_list)
        for o in obs_list:
            if o.stamp_s is None or o.stamp_s <= 0.0:
                o.stamp_s = now

        if self.track is None:
            for o in obs_list:
                self.candidates_recent.append((now, o))
            # keep the pool short
            self.candidates_recent = [
                (t, o) for (t, o) in self.candidates_recent
                if now - t <= float(s.door_match_window_s)
            ]
            tr = self._try_lock_from_pool(now, pose)
            if tr is not None:
                self.track = tr
                self.lock_timestamp = now
                self.candidates_recent = []
                return {"locked": True, "new_lock": True, "associated": True,
                        "state": tr.tracking_state, "conflict": False}
            return {"locked": False, "new_lock": False, "associated": False,
                    "state": "searching", "conflict": False}

        tr = self.track
        # associate at most one observation; reject others (never replace!)
        best = None
        best_err = 1e9
        max_dist = float(s.door_assoc_max_dist_m)
        max_ang = math.radians(float(s.door_assoc_max_angle_deg))
        for o in obs_list:
            c, t, n, w = self._candidate_normal(o)
            dist = _norm(_sub(c, tr.center_odom))
            if dist > max_dist + 0.02:
                continue
            # tangent sign: observation viewed from the opposite side has
            # flipped left/right; align to the stored tangent before checks
            tan = t
            if _dot(t, tr.tangent) < 0:
                # flip posts and tangent (same physical door seen from behind)
                o = DoorObservation(
                    left_post_odom=o.right_post_odom, right_post_odom=o.left_post_odom,
                    free_width_m=o.free_width_m, confidence=o.confidence,
                    source=o.source, stamp_s=o.stamp_s, door_width_m=o.door_width_m,
                )
                c, t, n, w = self._candidate_normal(o)
                tan = t
            ang_diff = math.acos(max(-1.0, min(1.0, _dot(_unit(tan), _unit(tr.tangent)))))
            if ang_diff > max_ang:
                continue
            if abs(w - tr.door_width_m) > float(s.door_assoc_max_width_diff_m) + 0.05:
                continue
            if dist < best_err:
                best_err = dist
                best = (o, c, t, n)
        if best is not None:
            o, c, t, n = best
            alpha = 0.35
            left = (tr.left_post_odom[0] * (1 - alpha) + o.left_post_odom[0] * alpha,
                    tr.left_post_odom[1] * (1 - alpha) + o.left_post_odom[1] * alpha)
            right = (tr.right_post_odom[0] * (1 - alpha) + o.right_post_odom[0] * alpha,
                     tr.right_post_odom[1] * (1 - alpha) + o.right_post_odom[1] * alpha)
            center, tan, nn, width = door_axes_from_posts(left, right)
            # keep locked normal sign (never flip after lock)
            if _dot(nn, tr.door_normal) < 0:
                nn = (-nn[0], -nn[1])
            free_w = tr.free_width_m * (1 - alpha) + o.free_width_m * alpha
            tr.left_post_odom, tr.right_post_odom = left, right
            tr.center_odom = center
            tr.tangent = tan
            tr.door_normal = nn
            tr.door_width_m = width
            tr.free_width_m = min(free_w, width)
            tr.confidence = 0.7 * tr.confidence + 0.3 * o.confidence
            tr.last_seen_timestamp = now
            tr.hits += 1
            tr.missed = 0
            tr.tracking_state = "locked"
            tr.position_uncertainty_m = max(
                0.02, 0.6 * tr.position_uncertainty_m + 0.4 * best_err * 0.5)
            tr.position_uncertainty_m = min(tr.position_uncertainty_m,
                                            float(s.door_max_tracking_uncertainty_m))
            self.last_assoc_error_m = best_err
            self.accepted_observations += 1
            if len(obs_list) > 1:
                # other door candidates seen in the same frame are NOT taken
                self.rejected_observations += len(obs_list) - 1
            return {"locked": True, "new_lock": False, "associated": True,
                    "state": tr.tracking_state, "conflict": False}

        # ---- no associated observation this frame
        if obs_list:
            # other doors exist but are NOT this target -> never replace
            self.rejected_observations += len(obs_list)
        tr.missed += 1
        age = max(0.0, now - tr.last_seen_timestamp)
        if age > float(s.door_tracking_timeout_sec):
            tr.tracking_state = "lost"
        else:
            tr.tracking_state = "coasting"
        if tr.tracking_state == "coasting":
            tr.position_uncertainty_m = min(
                float(s.door_max_tracking_uncertainty_m) * 2.0,
                tr.position_uncertainty_m + float(s.door_uncertainty_growth_mps) * dt_step)
        # if we are locked and an observation is clearly a DIFFERENT door in
        # front (e.g. across the corridor) while the target is lost, do not
        # swap. Only a contradictory observation that geometrically matches
        # the stored posts but reports incompatible free width/angle counts
        # as sensor conflict.
        for o in obs_list:
            c, t, n, w = self._candidate_normal(o)
            dist = _norm(_sub(c, tr.center_odom))
            if dist <= float(s.door_assoc_max_dist_m) * 1.5 and \
                    abs(w - tr.door_width_m) > float(s.door_assoc_max_width_diff_m) * 1.8:
                self.conflict = True
                self.conflict_reason = "door_observation_contradicts_track"
        return {"locked": True, "new_lock": False, "associated": False,
                "state": tr.tracking_state, "conflict": self.conflict}

    def tracking_age(self, now: float) -> float:
        if self.track is None:
            return float("inf")
        return max(0.0, float(now) - self.track.last_seen_timestamp)
