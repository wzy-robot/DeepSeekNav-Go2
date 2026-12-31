"""Persistent spatial Target Memory shared by LightNav, DeepSeek and the controller.

The module deliberately separates four facts that the legacy pixel pipeline
conflated:

* ``identity_locked``: the semantic object identity has been accepted.
* ``visual_tracking``: a fresh camera observation is currently associated.
* ``position_valid``: the remembered metric position is inside the allowed
  uncertainty envelope.
* ``target_confidence``: the fused visual + geometric confidence in that identity.

The stored metric point is a world estimate, not a live control point.  It is
projected into the current robot frame with odometry and camera intrinsics
before any controller may use it.  A visual dropout only clears
``visual_tracking``; it never erases the identity.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field, replace

from .geometry import TimedPose, project_odom_to_body


def _as_pose(value) -> TimedPose | None:
    if value is None:
        return None
    if isinstance(value, TimedPose):
        return value
    try:
        return TimedPose(
            stamp_ns=int(value.stamp_ns), x=float(value.x),
            y=float(value.y), yaw=float(value.yaw))
    except (AttributeError, TypeError, ValueError):
        return None


def _as_tuple(value, size: int) -> tuple[float, ...] | None:
    if value is None:
        return None
    try:
        out = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        return None
    return out if len(out) == size else None


def _image_hash(value: str | None) -> str:
    image = str(value or "")
    if not image:
        return ""
    return hashlib.sha256(image.encode("utf-8", "replace")).hexdigest()[:16]


def _mat2_multiply(a, b):
    return [[a[0][0] * b[0][0] + a[0][1] * b[1][0],
              a[0][0] * b[0][1] + a[0][1] * b[1][1]],
             [a[1][0] * b[0][0] + a[1][1] * b[1][0],
              a[1][0] * b[0][1] + a[1][1] * b[1][1]]]


def _mat2_add(a, b):
    return [[a[0][0] + b[0][0], a[0][1] + b[0][1]],
             [a[1][0] + b[1][0], a[1][1] + b[1][1]]]


def _mat2_inverse(a):
    det = a[0][0] * a[1][1] - a[0][1] * a[1][0]
    if not math.isfinite(det) or abs(det) <= 1e-15:
        return None
    return [[a[1][1] / det, -a[0][1] / det],
             [-a[1][0] / det, a[0][0] / det]]


def _identity_covariance(scale: float = 1.0):
    return [[float(scale), 0.0], [0.0, float(scale)]]


def _fuse_covariance(prior, measurement):
    """Kalman information fusion for two diagonal-ish 2D covariances."""
    p_inv = _mat2_inverse(prior)
    r_inv = _mat2_inverse(measurement)
    if p_inv is None or r_inv is None:
        return prior
    posterior = _mat2_inverse(_mat2_add(p_inv, r_inv))
    return posterior if posterior is not None else prior


def _covariance_trace(cov) -> float:
    if not isinstance(cov, (list, tuple)) or len(cov) != 2:
        return float("inf")
    try:
        value = float(cov[0][0]) + float(cov[1][1])
    except (IndexError, TypeError, ValueError):
        return float("inf")
    return value if math.isfinite(value) else float("inf")


def _propagate_covariance(cov, seconds: float, growth_mps: float):
    elapsed = max(0.0, float(seconds))
    added = (float(growth_mps) * elapsed) ** 2
    if added <= 0.0:
        return cov
    return _mat2_add(cov, [[added, 0.0], [0.0, added]])


@dataclass
class TargetMemory:
    """One semantic target for one mission.

    Positions are metric metres.  The camera frame is the ROS optical frame
    (x right, y down, z forward).  The robot frame follows this project:
    x forward, y left, z up.  ``target_position_odom`` is (x, y, z) in the
    odometry plane; the z is stored for audit and is not used for 2D motion.
    """
    target_name: str = ""
    target_description: str = ""
    original_instruction: str = ""
    target_identity: str = ""

    identity_locked: bool = False
    visual_tracking: bool = False
    position_valid: bool = False
    target_confidence: float = 0.0

    confirmation_frame_id: int = 0
    confirmation_timestamp: float | None = None
    confirmation_source: str = ""
    confirmation_image: str = field(default="", repr=False)
    confirmation_image_hash: str = ""

    target_pixel_uv: tuple[float, float] | None = None
    target_depth_m: float | None = None
    target_position_camera: tuple[float, float, float] | None = None
    target_position_robot: tuple[float, float, float] | None = None
    target_position_odom: tuple[float, float, float] | None = None
    robot_pose_at_confirmation: TimedPose | None = None
    target_position_covariance: list[list[float]] = field(
        default_factory=lambda: _identity_covariance(1.0))

    last_seen_timestamp: float | None = None
    last_seen_mono: float | None = None
    last_valid_rgb_timestamp_ns: int = 0
    last_valid_odom_pose: TimedPose | None = None
    last_valid_target_observation: dict | None = None
    target_confirmation_count: int = 0
    target_memory_created_at: float | None = None

    _covariance_propagated_mono: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.confirmation_image_hash = _image_hash(self.confirmation_image)
        self._sync_legacy_fields()

    @property
    def last_valid_point(self) -> tuple[float, float] | None:
        return self.target_pixel_uv

    @last_valid_point.setter
    def last_valid_point(self, value) -> None:
        self.target_pixel_uv = _as_tuple(value, 2)

    @property
    def last_valid_depth_m(self) -> float | None:
        return self.target_depth_m

    @last_valid_depth_m.setter
    def last_valid_depth_m(self, value) -> None:
        self.target_depth_m = (None if value is None
                                else float(value) if math.isfinite(float(value)) else None)

    def _sync_legacy_fields(self) -> None:
        """Keep the observation dictionary used by existing visual association."""
        obs = self.last_valid_target_observation
        if isinstance(obs, dict) and self.target_position_odom is not None:
            x, y, z = self.target_position_odom
            obs.update({
                "world_x": round(x, 4), "world_y": round(y, 4),
                "world_z": round(z, 4),
            })

    def clear(self, *, target_name: str = "", target_description: str = "") -> None:
        fresh = TargetMemory(target_name=target_name,
                              target_description=target_description)
        self.__dict__.update(fresh.__dict__)

    def lock_from_confirmation(self, *, now_mono: float,
                               confirmation_source: str,
                               target_identity: str,
                               confidence: float,
                               frame_id: int,
                               rgb_stamp_ns: int,
                               pixel_uv,
                               depth_m,
                               camera_position,
                               robot_position,
                               odom_position,
                               capture_pose,
                               observation: dict | None,
                               image_b64: str | None,
                               initial_covariance,
                               target_name: str = "",
                               target_description: str = "",
                               original_instruction: str = "") -> None:
        """Commit the dual-brain decision as the persistent mission identity."""
        pose = _as_pose(capture_pose)
        cov = _as_covariance(initial_covariance)
        self.identity_locked = True
        self.visual_tracking = True
        self.target_identity = str(target_identity or target_name).strip()
        self.target_confidence = _clamp01(confidence)
        self.confirmation_frame_id = int(frame_id or 0)
        self.confirmation_timestamp = float(now_mono)
        self.confirmation_source = str(confirmation_source or "DUAL_BRAIN")
        self.confirmation_image = str(image_b64 or "")
        self.confirmation_image_hash = _image_hash(self.confirmation_image)
        self.target_pixel_uv = _as_tuple(pixel_uv, 2)
        self.target_depth_m = _finite(depth_m)
        self.target_position_camera = _as_tuple(camera_position, 3)
        self.target_position_robot = _as_tuple(robot_position, 3)
        self.target_position_odom = _as_tuple(odom_position, 3)
        self.robot_pose_at_confirmation = pose
        self.target_position_covariance = cov
        self._covariance_propagated_mono = float(now_mono)
        self.last_seen_timestamp = float(now_mono)
        self.last_seen_mono = float(now_mono)
        self.last_valid_rgb_timestamp_ns = int(rgb_stamp_ns or 0)
        self.last_valid_odom_pose = pose
        self.last_valid_target_observation = dict(observation or {})
        self.target_confirmation_count = max(1, self.target_confirmation_count)
        self.target_memory_created_at = float(now_mono)
        self.target_name = target_name or self.target_name
        self.target_description = target_description or self.target_description
        self.original_instruction = original_instruction or self.original_instruction
        self.position_valid = _covariance_trace(cov) <= 1e18
        self._sync_legacy_fields()

    def observe(self, *, now_mono: float, rgb_stamp_ns: int,
                 pixel_uv, depth_m, camera_position, robot_position,
                 odom_position, capture_pose, observation: dict | None,
                 measurement_covariance, quality: float = 1.0,
                 association_confidence: float = 1.0) -> None:
        """Fuse a new associated observation without changing identity."""
        pose = _as_pose(capture_pose)
        point = _as_tuple(odom_position, 3)
        measurement_cov = _as_covariance(measurement_covariance)
        prior = self._predicted_covariance(now_mono, .03)
        if point is not None:
            current = self.target_position_odom
            if current is not None:
                weights = _fusion_weights(prior, measurement_cov)
                fused_xy = (
                    weights[0] * current[0] + weights[1] * point[0],
                    weights[0] * current[1] + weights[1] * point[1],
                )
                point = (fused_xy[0], fused_xy[1], point[2])
            self.target_position_odom = point
            self.target_position_covariance = _fuse_covariance(prior, measurement_cov)
        self.visual_tracking = True
        self._covariance_propagated_mono = float(now_mono)
        self.last_seen_timestamp = float(now_mono)
        self.last_seen_mono = float(now_mono)
        self.target_pixel_uv = _as_tuple(pixel_uv, 2)
        self.target_depth_m = _finite(depth_m)
        self.target_position_camera = _as_tuple(camera_position, 3)
        self.target_position_robot = _as_tuple(robot_position, 3)
        self.last_valid_rgb_timestamp_ns = int(rgb_stamp_ns or 0)
        self.last_valid_odom_pose = pose
        self.last_valid_target_observation = dict(observation or {})
        self.target_confirmation_count += 1
        self.target_confidence = min(
            1.0,
            max(self.target_confidence,
                _clamp01(float(quality) * float(association_confidence))))
        self.position_valid = bool(self.target_position_odom is not None)
        self._sync_legacy_fields()

    def mark_visual_lost(self, now_mono: float) -> None:
        self.visual_tracking = False
        self.last_seen_mono = self.last_seen_mono

    def age_seconds(self, now_mono: float) -> float:
        return self._age_seconds(now_mono)

    def _age_seconds(self, now_mono: float) -> float:
        if self.last_seen_mono is None:
            return float("inf")
        return max(0.0, float(now_mono) - float(self.last_seen_mono))

    def _predicted_covariance(self, now_mono: float, growth_mps: float):
        """Add only the as-yet unaccounted visual-age variance.

        Computing the whole age on every tick makes uncertainty depend on
        polling frequency. An unconfirmed observation has no visual age yet.
        """
        now = float(now_mono)
        seen = self.last_seen_mono
        previous = self._covariance_propagated_mono
        if seen is None:
            self._covariance_propagated_mono = now
            return self.target_position_covariance
        previous = float(seen) if previous is None else previous
        effective_now = max(now, previous)
        old_age = max(0.0, previous - float(seen))
        new_age = max(0.0, effective_now - float(seen))
        added = float(growth_mps) ** 2 * max(0.0, new_age ** 2 - old_age ** 2)
        self._covariance_propagated_mono = effective_now
        return _mat2_add(self.target_position_covariance,
                         [[added, 0.0], [0.0, added]])

    def propagate_to(self, now_mono: float,
                     odom_pose: TimedPose | None = None,
                     odom_covariance_m: float = .025,
                     odom_yaw_covariance_rad: float = .01,
                     growth_mps: float = .03) -> None:
        """Grow uncertainty between visual corrections; positions stay in odom."""
        if self.target_position_odom is None:
            self.position_valid = False
            return
        cov = self._predicted_covariance(now_mono, growth_mps)
        pose = _as_pose(odom_pose)
        if pose is not None and self.last_valid_odom_pose is not None:
            dx = pose.x - self.last_valid_odom_pose.x
            dy = pose.y - self.last_valid_odom_pose.y
            dyaw = math.atan2(math.sin(pose.yaw - self.last_valid_odom_pose.yaw),
                              math.cos(pose.yaw - self.last_valid_odom_pose.yaw))
            motion = math.hypot(dx, dy)
            rot = abs(math.sin(dyaw)) * motion
            if motion > 1e-6 or abs(dyaw) > 1e-6:
                cov = _mat2_add(cov, [[
                    (odom_covariance_m + rot) ** 2, 0.0],
                    [0.0, (odom_covariance_m + rot) ** 2]])
            self.last_valid_odom_pose = pose
        self.target_position_covariance = cov
        self.position_valid = (_covariance_trace(cov) <= 1e18
                                and self.target_position_odom is not None)

    def mark_position_invalid(self, reason: str = "") -> None:
        self.position_valid = False

    def set_position_uncertainty_limit(self, max_trace_m2: float) -> None:
        """Public compatibility hook; the dataclass stores no controller state."""
        self._position_uncertainty_limit = float(max_trace_m2)

    def target_body_xy(self, pose) -> tuple[float, float] | None:
        """Planar target expressed in the current robot frame."""
        pose = _as_pose(pose)
        point = self.target_position_odom
        if pose is None or point is None:
            return None
        body = project_odom_to_body([(point[0], point[1], 0.0)], pose)[0]
        return (float(body[0]), float(body[1]))

    def target_distance_m(self, pose) -> float | None:
        body = self.target_body_xy(pose)
        if body is None:
            return None
        return math.hypot(*body)

    def covariance_trace_m2(self) -> float:
        return _covariance_trace(self.target_position_covariance)

    def to_dict(self) -> dict:
        pose = _pose_to_dict(self.robot_pose_at_confirmation)
        last_pose = _pose_to_dict(self.last_valid_odom_pose)
        cov = [[round(float(v), 5) for v in row]
               for row in self.target_position_covariance]
        image = str(self.confirmation_image or "")
        return {
            "target_name": self.target_name,
            "target_description": self.target_description,
            "original_instruction": self.original_instruction,
            "target_identity": self.target_identity,
            "identity_locked": bool(self.identity_locked),
            "visual_tracking": bool(self.visual_tracking),
            "position_valid": bool(self.position_valid),
            "target_confidence": round(float(self.target_confidence), 3),
            "confirmation_frame_id": int(self.confirmation_frame_id),
            "confirmation_timestamp": self.confirmation_timestamp,
            "confirmation_source": self.confirmation_source,
            "confirmation_image_attached": bool(image),
            "confirmation_image_chars": len(image),
            "confirmation_image_hash": self.confirmation_image_hash,
            "target_pixel_uv": (_round_tuple(self.target_pixel_uv, 2)
                                 if self.target_pixel_uv is not None else None),
            "target_depth_m": (None if self.target_depth_m is None
                                else round(float(self.target_depth_m), 3)),
            "target_position_camera": (_round_tuple(self.target_position_camera, 3)
                                         if self.target_position_camera is not None else None),
            "target_position_robot": (_round_tuple(self.target_position_robot, 3)
                                       if self.target_position_robot is not None else None),
            "target_position_odom": (_round_tuple(self.target_position_odom, 3)
                                      if self.target_position_odom is not None else None),
            "robot_pose_at_confirmation": pose,
            "target_position_covariance": cov,
            "position_uncertainty_m": round(math.sqrt(max(
                0.0, self.covariance_trace_m2())), 3),
            "last_seen_timestamp": self.last_seen_timestamp,
            "last_valid_rgb_timestamp_ns": int(self.last_valid_rgb_timestamp_ns),
            "last_valid_odom_pose": last_pose,
            "last_valid_target_observation": self.last_valid_target_observation,
            "target_confirmation_count": int(self.target_confirmation_count),
            "target_memory_created_at": self.target_memory_created_at,
            # Compatibility keys used by the existing visual association path.
            "last_valid_point": (_round_tuple(self.target_pixel_uv, 2)
                                  if self.target_pixel_uv is not None else None),
            "last_valid_depth_m": (None if self.target_depth_m is None
                                    else round(float(self.target_depth_m), 3)),
        }


def _clamp01(value) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _finite(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _round_tuple(value, size: int) -> list[float]:
    return [round(float(v), 3) for v in tuple(value)[:size]]


def _pose_to_dict(pose: TimedPose | None) -> dict | None:
    if pose is None:
        return None
    return {"stamp_ns": int(pose.stamp_ns), "x": round(float(pose.x), 4),
            "y": round(float(pose.y), 4), "yaw": round(float(pose.yaw), 4)}


def _as_covariance(value) -> list[list[float]]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return _identity_covariance(1.0)
    try:
        out = [[float(value[0][0]), float(value[0][1])],
               [float(value[1][0]), float(value[1][1])]]
    except (IndexError, TypeError, ValueError):
        return _identity_covariance(1.0)
    if not all(math.isfinite(v) for row in out for v in row):
        return _identity_covariance(1.0)
    return out


def _fusion_weights(prior, measurement) -> tuple[float, float]:
    """Return scalar position weights from trace information."""
    pi = 1.0 / max(1e-12, _covariance_trace(prior))
    mi = 1.0 / max(1e-12, _covariance_trace(measurement))
    total = pi + mi
    return (pi / total, mi / total)

