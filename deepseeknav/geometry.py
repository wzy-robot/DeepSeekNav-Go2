"""Planar geometry, pose interpolation and frame transforms.

Conventions (same as LightNav):
  * body frame: x forward (m), y left (m), yaw counter-clockwise (rad).
  * odom frame: world-plane pose (x, y, yaw), supplied by go2_adapter /odom.
  * a waypoint row (x, y, yaw) is a *pose* in the robot frame at the capture
    frame; rows are cumulative along the chunk, one ``waypoint_dt_s`` apart.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TimedPose:
    stamp_ns: int
    x: float
    y: float
    yaw: float


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def pose_at_stamp(
    history: list[TimedPose] | tuple[TimedPose, ...],
    stamp_ns: int,
    max_gap_s: float,
) -> tuple[TimedPose, float] | None:
    """Interpolate the odom pose at a sensor timestamp (LightNav geometry.py port)."""
    if not history or max_gap_s < 0.0:
        return None
    stamps = [s.stamp_ns for s in history]
    index = bisect.bisect_left(stamps, stamp_ns)
    if index <= 0:
        nearest = history[0]
        gap_s = abs(nearest.stamp_ns - stamp_ns) / 1e9
        return (nearest, gap_s) if gap_s <= max_gap_s else None
    if index >= len(history):
        nearest = history[-1]
        gap_s = abs(nearest.stamp_ns - stamp_ns) / 1e9
        return (nearest, gap_s) if gap_s <= max_gap_s else None

    left = history[index - 1]
    right = history[index]
    left_gap_s = (stamp_ns - left.stamp_ns) / 1e9
    right_gap_s = (right.stamp_ns - stamp_ns) / 1e9
    gap_s = min(left_gap_s, right_gap_s)
    if left_gap_s > max_gap_s and right_gap_s > max_gap_s:
        return None
    if right_gap_s > max_gap_s:
        return left, left_gap_s
    if left_gap_s > max_gap_s:
        return right, right_gap_s
    span_ns = right.stamp_ns - left.stamp_ns
    if span_ns <= 0:
        return left, gap_s
    ratio = (stamp_ns - left.stamp_ns) / span_ns
    yaw = left.yaw + ratio * wrap_angle(right.yaw - left.yaw)
    return (
        TimedPose(
            stamp_ns=stamp_ns,
            x=left.x + ratio * (right.x - left.x),
            y=left.y + ratio * (right.y - left.y),
            yaw=wrap_angle(yaw),
        ),
        gap_s,
    )


def project_body_to_odom(
    waypoints,
    capture_pose: TimedPose,
) -> list[tuple[float, float, float]]:
    """Project body-frame waypoints into odom using the capture pose."""
    c = math.cos(capture_pose.yaw)
    s = math.sin(capture_pose.yaw)
    return [
        (
            capture_pose.x + c * forward - s * lateral,
            capture_pose.y + s * forward + c * lateral,
            wrap_angle(capture_pose.yaw + yaw),
        )
        for forward, lateral, yaw in waypoints
    ]


def project_odom_to_body(
    odom_points,
    origin: TimedPose,
) -> list[tuple[float, float, float]]:
    c = math.cos(origin.yaw)
    s = math.sin(origin.yaw)
    return [
        (
            c * (x - origin.x) + s * (y - origin.y),
            -s * (x - origin.x) + c * (y - origin.y),
            wrap_angle(yaw - origin.yaw),
        )
        for x, y, yaw in odom_points
    ]


def to_body(pose: tuple[float, float, float], target: tuple[float, float]) -> tuple[float, float]:
    """Express a point in the body frame of ``pose`` (x forward, y left)."""
    dx = target[0] - pose[0]
    dy = target[1] - pose[1]
    c = math.cos(pose[2])
    s = math.sin(pose[2])
    return (c * dx + s * dy, -s * dx + c * dy)


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])
