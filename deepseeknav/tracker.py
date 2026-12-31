"""Local high-rate trajectory tracker (the "fast brain").

Pure python, no numpy/casadi. Two layers:

1. ``TrajectoryCache``: keeps a time-stamped, odom-anchored trajectory built
   from DeepSeek predictions.  Each prediction row is projected with the pose
   at the *capture frame* into odom, so odom motion during API latency is
   compensated automatically.  New predictions replace the old trajectory.
   Old trajectories are kept usable until ``stale_s`` then dropped -> stop.

2. ``LocalTracker``: at 20 Hz, picks a look-ahead point on the active trajectory
   (expressed in the current body frame via odom), computes a unicycle-like
   command (v, w) with accel limits, Go2 dead-band handling and end-of-path
   braking.  The MPC-class trajectory optimisation used by LightNav is replaced
   here by a simpler geometric tracker so the prototype has no casadi dependency.

All numbers are conservative and align with LightNav's validated limits:
v_max 0.30, w_max 0.45, a_v 0.60, a_w 1.50, Go2 dead-band 0.05-0.20 m/s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .geometry import TimedPose, project_body_to_odom, project_odom_to_body, wrap_angle


@dataclass
class TrackPoint:
    """One trajectory row in odom."""
    t_s: float          # absolute time when this row should be reached
    x: float
    y: float
    yaw: float


@dataclass
class TrajectorySnapshot:
    episode: int
    seq: int
    capture_stamp_ns: int
    received_mono: float
    points: list[TrackPoint] = field(default_factory=list)
    body_waypoints: list[tuple[float, float, float]] = field(default_factory=list)
    phase: str = ""
    stop: bool = False
    done: bool = False
    target_visible: bool | None = None
    confidence: float = 0.0
    note: str = ""
    clipped: int = 0
    latency_ms: float = 0.0
    reanchored: bool = False
    rotate_w: float | None = None     # search-rotation speed override (policy)

    @property
    def start_time(self) -> float:
        return self.points[0].t_s if self.points else 0.0

    @property
    def end_time(self) -> float:
        return self.points[-1].t_s if self.points else 0.0

    def remaining_distance_from(self, pose: TimedPose, now: float) -> float:
        """Remaining path length from current pose along future rows."""
        future = [p for p in self.points if p.t_s >= now]
        if not future:
            return 0.0
        prev = (pose.x, pose.y)
        total = math.hypot(future[0].x - prev[0], future[0].y - prev[1])
        prev = (future[0].x, future[0].y)
        for p in future[1:]:
            total += math.hypot(p.x - prev[0], p.y - prev[1])
            prev = (p.x, p.y)
        return total


class TrajectoryBuffer:
    """Holds the current prediction trajectory and handles staleness."""

    def __init__(self, waypoint_dt_s: float, horizon: int, stale_s: float = 1.5) -> None:
        self.dt = float(waypoint_dt_s)
        self.horizon = int(horizon)
        self.stale_s = float(stale_s)
        self.current: TrajectorySnapshot | None = None
        self._episode = 0

    def new_episode(self) -> int:
        self._episode += 1
        self.current = None
        return self._episode

    def update(
        self,
        prediction,
        body_waypoints,
        capture_pose: TimedPose,
        capture_stamp_ns: int,
        seq: int,
        received_mono: float,
        latency_ms: float = 0.0,
        anchor_time_s: float | None = None,
        reanchor_pose: TimedPose | None = None,
    ) -> TrajectorySnapshot:
        """Project body waypoints into odom and anchor their absolute times.

        With a slow gateway (several seconds per reply) anchoring to the capture
        stamp makes every row already expire by the time the prediction arrives,
        so the robot stalls the whole cycle.  ``anchor_time_s`` lets the caller
        anchor the chunk to the moment the reply was received (the model's rows
        describe motion from the capture pose; odom projection keeps positions
        valid while the tracker schedules them from now).  When omitted the old
        capture-stamp behaviour is kept for offline callers/tests.
        """
        # When a slow reply arrives after the dog has already walked past the
        # planned rows (all rows sit behind the current pose), projecting from
        # the capture pose would yield a chunk entirely behind the robot ->
        # PATH_BEHIND stop every cycle.  ``reanchor_pose`` re-anchors the same
        # local path shape onto the robot's CURRENT pose (rigid transform), so
        # the backlog row 0..N keeps being useful while the next reply is in
        # flight.  Normal-latency replies stay odom-compensated (capture pose).
        anchor_pose = reanchor_pose if reanchor_pose is not None else capture_pose
        odom_pts = project_body_to_odom(body_waypoints, anchor_pose)
        t0_s = anchor_time_s if anchor_time_s is not None else capture_stamp_ns / 1e9
        pts = []
        for i, (x, y, yaw) in enumerate(odom_pts):
            t_s = t0_s + (i + 1) * self.dt
            pts.append(TrackPoint(t_s=t_s, x=x, y=y, yaw=yaw))
        self.current = TrajectorySnapshot(
            episode=self._episode,
            seq=seq,
            capture_stamp_ns=capture_stamp_ns,
            received_mono=received_mono,
            points=pts,
            body_waypoints=list(body_waypoints),
            phase=prediction.phase,
            stop=prediction.stop,
            done=prediction.done,
            target_visible=prediction.target_visible,
            confidence=prediction.confidence,
            note=prediction.note,
            clipped=prediction.clipped,
            latency_ms=latency_ms,
            reanchored=reanchor_pose is not None,
        )
        return self.current

    def is_stale(self, now_mono: float) -> bool:
        if self.current is None:
            return True
        return (now_mono - self.current.received_mono) > self.stale_s

    def clear(self) -> None:
        self.current = None

    def active_future_points(self, now_mono: float, odom_stamp_ns: int) -> list[TrackPoint]:
        """Rows whose scheduled absolute time is still ahead of now.

        ``now_mono`` and odom times share the same wall/ROS clock? They differ:
        TrackPoint.t_s uses ROS/odom time (header stamps), while ``now_mono`` is
        monotonic. The caller converts: we accept ``now_s`` derived from the
        odom stamp + age instead.  See LocalTracker.step.
        """
        if self.current is None:
            return []
        return list(self.current.points)


def is_pivot_waypoints(body_waypoints, in_place_turn_m: float = 0.06) -> bool:
    """True when a prediction chunk is a pure in-place rotation.

    All rows sit at (nearly) the same position while the heading changes
    cumulatively, e.g. [(0,0,-0.15), (0,0,-0.30), ..., (0,0,-1.5)].  Such a
    chunk must be executed by its YAW delta (rotate by ~86 deg), never by the
    bearing to its (noise-level) position.  A pivot keeps its absolute target
    heading, so it must NOT be re-anchored onto the current pose.
    """
    pts = list(body_waypoints or [])
    if len(pts) < 2:
        return False
    spread = max(
        math.hypot(float(p[0]) - float(pts[0][0]), float(p[1]) - float(pts[0][1]))
        for p in pts
    )
    yaw_span = abs(wrap_angle(float(pts[-1][2]) - float(pts[0][2])))
    return spread <= float(in_place_turn_m) and yaw_span >= 0.10


class TrackerOutput:
    __slots__ = ("v", "w", "reason", "lookahead_m", "remaining_m", "bearing_rad")

    def __init__(self, v: float, w: float, reason: str, lookahead_m: float = 0.0,
                 remaining_m: float = 0.0, bearing_rad: float = 0.0) -> None:
        self.v = float(v)
        self.w = float(w)
        self.reason = reason
        self.lookahead_m = lookahead_m
        self.remaining_m = remaining_m
        # bearing to the targeted MODEL waypoint row, relative to current heading
        # (+ left, - right).  The depth gate checks a narrow corridor along this
        # direction instead of a fixed forward cone.
        self.bearing_rad = float(bearing_rad)

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"TrackerOutput(v={self.v:.3f}, w={self.w:.3f}, reason={self.reason})"


class LocalTracker:
    """20 Hz command generator from an odom-anchored trajectory."""

    def __init__(self, settings) -> None:
        self.s = settings
        self._prev_v = 0.0
        self._prev_w = 0.0
        self._pivot_dir = 0
        self._pivot_reverse_streak = 0

    def reset(self) -> None:
        self._prev_v = 0.0
        self._prev_w = 0.0
        self._pivot_dir = 0
        self._pivot_reverse_streak = 0

    # -- helpers -------------------------------------------------------------
    def _accel_limit(self, target_v: float, target_w: float) -> tuple[float, float]:
        dt = 1.0 / self.s.control_hz
        dv = self.s.a_v * dt
        dw = self.s.a_w * dt
        v = max(self._prev_v - dv, min(self._prev_v + dv, target_v))
        w = max(self._prev_w - dw, min(self._prev_w + dw, target_w))
        return v, w

    def _apply_deadband(self, v: float, w: float) -> tuple[float, float]:
        """Go2 cannot step below 0.25 m/s (0.05-0.20 dead zone) and needs |wz|~0.5 to turn.

        While the accel ramp is still below ``min_step_v`` we send 0 instead of a
        sub-deadband value: the adapter would otherwise boost 0.03 -> 0.25 in one
        tick (a jump) anyway.  The dog simply starts stepping when v reaches 0.25.
        """
        if abs(w) < 0.02:                      # micro-twitch -> snap to 0
            w = 0.0
            if 0.005 < abs(v) < self.s.min_step_v:
                v = 0.0
            return v, w
        if abs(v) < 0.03:
            # pure rotation: lift w to Go2's working minimum
            if 0.005 < abs(w) < self.s.rotate_w:
                w = math.copysign(self.s.rotate_w, w)
            return 0.0, w
        if 0.005 < abs(v) < self.s.min_step_v:
            # diagonal case: a sub-deadband v would be silently lifted to
            # 0.25 by the adapter (deadband_min_vx) -> pivot instead of
            # creeping faster than commanded (P2-4)
            v = 0.0
        return v, w

    def _clamp(self, v: float, w: float) -> tuple[float, float]:
        v = max(0.0, min(self.s.v_max, v))       # forward only, no reverse
        w = max(-self.s.w_max, min(self.s.w_max, w))
        return v, w

    # -- main step ------------------------------------------------------------
    def step(
        self,
        snapshot: TrajectorySnapshot | None,
        pose: TimedPose,
        now_s: float,
        remaining_m: float | None = None,
    ) -> TrackerOutput:
        """Compute (v, w) for the current tick.

        ``now_s`` is the current time on the same clock as ``TrackPoint.t_s``
        (ROS/odom UTC epoch seconds). Caller passes ``odom_stamp_s + odom_age``
        so latency compensation is exact.
        """
        self._prev_v = float(self._prev_v)
        self._prev_w = float(self._prev_w)
        if snapshot is None or not snapshot.points:
            self.reset()
            return TrackerOutput(0.0, 0.0, "NO_TRAJECTORY")

        if snapshot.stop:
            # immediate full stop (safety): do not ramp out slow sub-deadband steps
            self.reset()
            return TrackerOutput(0.0, 0.0, "MODEL_STOP", remaining_m or 0.0)

        if snapshot.done:
            ramp_v, ramp_w = self._accel_limit(0.0, 0.0)
            self._prev_v, self._prev_w = ramp_v, ramp_w
            return TrackerOutput(ramp_v, ramp_w, "GOAL_DONE", remaining_m or 0.0)

        future = [p for p in snapshot.points if p.t_s >= now_s - 0.02]
        if not future:
            ramp_v, ramp_w = self._accel_limit(0.0, 0.0)
            self._prev_v, self._prev_w = ramp_v, ramp_w
            return TrackerOutput(ramp_v, ramp_w, "TRAJECTORY_EXHAUSTED", 0.0, 0.0)

        # Express every remaining row in the CURRENT body frame.  With a slow
        # API the rows are anchored at reply time, so the dog may already have
        # passed several of them (they sit behind the robot); picking the first
        # future row blindly made the bearing atan2(by,bx) flip sign.  The old
        # fallback picked the FURTHEST row, whose absolute heading is the sum of
        # all planned turns: that gave sudden huge in-place rotations (e.g. turn
        # right then swing back left).  Pick the first row that is actually
        # ahead of the dog instead, and only ever steer toward a nearby row's
        # heading, never a far-end heading.
        body_rows = project_odom_to_body(
            [(p.x, p.y, p.yaw) for p in future], pose
        )

        # ---- pure in-place rotation chunk --------------------------------
        # The model's OWN rows say "rotate on the spot": all rows share one
        # (noise-level) position while the cumulative heading changes, e.g.
        # [(0,0,-0.15), (0,0,-0.30), ..., (0,0,-1.5)] = clockwise right turn.
        # Steering must follow those YAW deltas, never the position bearing:
        # the bearing to a point that is only odom noise around the anchor
        # flipped sign and made the dog turn LEFT while the model said right
        # ("左右不分" in the corridor).  Target error = chunk's final heading
        # expressed relative to the CURRENT pose (odom projection keeps an
        # absolute heading; a re-anchored pivot keeps the relative shape).
        pivot_flag = is_pivot_waypoints(snapshot.body_waypoints, self.s.in_place_turn_m)
        if not pivot_flag and len(body_rows) >= 2:
            p0x, p0y = body_rows[0][0], body_rows[0][1]
            spread = max(math.hypot(bx - p0x, by - p0y) for bx, by, _ in body_rows)
            yaw_span = abs(wrap_angle(body_rows[-1][2] - body_rows[0][2]))
            pivot_flag = spread <= self.s.in_place_turn_m and yaw_span >= 0.10
        if pivot_flag and body_rows:
            target_err = wrap_angle(body_rows[-1][2])
            rem_m = remaining_m if remaining_m is not None else 0.0
            rem_rad = min(self.s.in_place_turn_m * 2.0, 0.12)
            if abs(target_err) > rem_rad:
                direction = 1 if target_err > 0.0 else -1
                if self._pivot_dir == 0:
                    self._pivot_dir = direction
                    self._pivot_reverse_streak = 0
                elif direction != self._pivot_dir:
                    self._pivot_reverse_streak += 1
                    need = max(1, int(getattr(
                        self.s, "pivot_reverse_confirm_chunks", 2)))
                    if self._pivot_reverse_streak < need:
                        # Fast-brain flip-flop guard (20261231): under <novis>
                        # consecutive chunks alternate rotl/rotr.  With the 30°
                        # pivot clamp a left 30° then right 30° cancels the
                        # sweep and looks like endless left-right head shaking.
                        # Ignore a single opposite chunk (hold still); only
                        # accept the reverse after it repeats `need` chunks.
                        ramp_v, ramp_w = self._accel_limit(0.0, 0.0)
                        self._prev_v, self._prev_w = ramp_v, ramp_w
                        return TrackerOutput(ramp_v, ramp_w,
                                             "PIVOT_REVERSE_HOLD", 0.0, rem_m)
                    self._pivot_dir = direction
                    self._pivot_reverse_streak = 0
                else:
                    self._pivot_reverse_streak = 0
                rw = getattr(snapshot, "rotate_w", None) or self.s.rotate_w
                w = math.copysign(rw, target_err)
                ramp_v, ramp_w = self._accel_limit(0.0, w)
                self._prev_v, self._prev_w = ramp_v, ramp_w
                out_v, out_w = self._apply_deadband(ramp_v, ramp_w)
                out_v, out_w = self._clamp(out_v, out_w)
                return TrackerOutput(out_v, out_w, "ROTATE_TO_HEADING",
                                     abs(target_err), rem_m, target_err)
            # heading reached the chunk's final orientation: hold until the
            # next batch plans forward motion from this new heading.
            ramp_v, ramp_w = self._accel_limit(0.0, 0.0)
            self._prev_v, self._prev_w = ramp_v, ramp_w
            return TrackerOutput(ramp_v, ramp_w, "PIVOT_DONE", 0.0, rem_m)

        # non-pivot chunk: forget the pivot direction memory
        self._pivot_dir = 0
        self._pivot_reverse_streak = 0

        min_fwd = max(0.10, self.s.end_brake_m)

        def _first_ahead(start: int) -> int | None:
            for i in range(start, len(body_rows)):
                if body_rows[i][0] >= min_fwd:
                    return i
            return None

        idx = _first_ahead(0)
        if idx is None:
            # No row clearly ahead: either only a row just in front (bx in
            # (0, min_fwd)) or everything is behind.  Chasing rows that are
            # already behind means walking backward / swinging the heading
            # around; hold instead and wait for the next prediction.
            best = max(range(len(body_rows)), key=lambda i: body_rows[i][0])
            if body_rows[best][0] <= 0.0:
                ramp_v, ramp_w = self._accel_limit(0.0, 0.0)
                self._prev_v, self._prev_w = ramp_v, ramp_w
                return TrackerOutput(ramp_v, ramp_w, "PATH_BEHIND", 0.0, 0.0)
            idx = best

        bx, by, byaw = body_rows[idx]
        dist = math.hypot(bx, by)

        # Close to the selected row: advance to the NEXT row ahead (not to the
        # far end of the chunk) so the reference heading moves smoothly along
        # the planned curve.
        if dist < self.s.end_brake_m:
            nxt = _first_ahead(idx + 1)
            if nxt is not None:
                idx = nxt
            else:
                cand = [i for i in range(idx + 1, len(body_rows)) if body_rows[i][0] > 0.0]
                if cand:
                    idx = cand[-1]
            bx, by, byaw = body_rows[idx]
            dist = math.hypot(bx, by)

        # Steering reference = BEARING to the next ahead point, not the row's
        # absolute heading `byaw`.  The chunk was planned in the capture frame
        # but the reply arrives seconds later, by which time the dog may have
        # turned a lot; comparing `byaw` with the CURRENT pose then gives a
        # large error of the opposite sign -> sudden wide turn back the other
        # way (right turn then huge left swing).  Bearing is relative to the
        # current heading by construction, so it stays consistent.
        heading_err = math.atan2(by, bx) if (abs(bx) + abs(by)) > 1e-6 else 0.0
        bearing = heading_err

        # end-of-path brake
        rem = remaining_m
        if rem is None:
            rem = snapshot.remaining_distance_from(pose, now_s)

        # 1) Heading too far off -> rotate in place
        if abs(heading_err) > self.s.turn_in_place_rad:
            w = math.copysign(self.s.rotate_w, heading_err)
            v = 0.0
            ramp_v, ramp_w = self._accel_limit(v, w)
            self._prev_v, self._prev_w = ramp_v, ramp_w   # keep ramp intent
            out_v, out_w = self._apply_deadband(ramp_v, ramp_w)
            out_v, out_w = self._clamp(out_v, out_w)
            return TrackerOutput(out_v, out_w, "ROTATE_TO_HEADING", dist, rem, heading_err)

        # 2) Cruise toward look-ahead point
        bearing_err = bearing  # body frame bearing to target
        # proportional steering, capped by w_max
        w = max(-self.s.w_max, min(self.s.w_max, bearing_err * 2.2))
        v = self.s.v_max
        if rem <= self.s.end_brake_m:
            v = max(0.0, self.s.v_max * (rem / self.s.end_brake_m))
        elif rem < self.s.end_brake_m * 2.0:
            v = self.s.v_max
        if abs(bearing_err) > self.s.turn_in_place_rad:
            v = 0.0
        ramp_v, ramp_w = self._accel_limit(v, w)
        self._prev_v, self._prev_w = ramp_v, ramp_w       # keep ramp intent
        out_v, out_w = self._apply_deadband(ramp_v, ramp_w)
        out_v, out_w = self._clamp(out_v, out_w)
        return TrackerOutput(out_v, out_w, "TRACK", dist, rem, bearing_err)


def time_to_trajectory_end(snapshot: TrajectorySnapshot | None, now_s: float) -> float:
    """Seconds until the last scheduled row (<= 0 when the trajectory is exhausted)."""
    if snapshot is None or not snapshot.points:
        return 0.0
    return max(0.0, snapshot.end_time - now_s)


def needs_new_prediction(
    snapshot: TrajectorySnapshot | None,
    pose: TimedPose,
    now_s: float,
    min_progress_m: float = 0.12,
) -> bool:
    """True when the remaining path is short enough to request a fresh trajectory."""
    if snapshot is None or snapshot.stop or snapshot.done:
        return snapshot is None
    rem = snapshot.remaining_distance_from(pose, now_s)
    return rem <= min_progress_m
