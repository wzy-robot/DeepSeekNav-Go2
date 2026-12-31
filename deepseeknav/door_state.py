"""Local PASS_DOOR state machine + lidar temporal passage evidence.

States: SEARCH -> APPROACH -> ALIGN -> CROSSING -> CLEARING -> PASSED
        (APPROACHED for approach-only tasks; HOLD / FAILED for safety)
        IDLE when the skill is not active.

The geometric threshold-line crossing is the PRIMARY completion criterion:
  * the door target was locked and the robot was on the front (negative) side;
  * the robot center crossed the threshold line d=0 with the body envelope
    fitting inside the measured free opening (clearance >= min_clearance);
  * the whole body envelope has left the threshold by ``body_clear_margin_m``;
  * odom + tracking were valid/continuous and the condition held for
    ``completion_stable_sec``.

Radar temporal evidence (DoorPassageEvidence) is AUXILIARY: corridor=true is
never required, missing sectors are "unavailable" (never fabricated), and only a
strong, explicit contradiction (e.g. both sides still squeezed against the body
while geometry claims the body cleared) forces HOLD.  If lidar evidence is
unavailable altogether the geometric criterion is accepted with a longer stable
window (conservative degradation).

Nothing in this module talks to ROS or the API.  It is driven by the engine /
offline tests with plain python values.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import deque
from typing import Optional

from .door import (
    DoorObservation,
    DoorTracker,
    DoorTrack,
    body_corners,
    door_axes_from_posts,
    lateral_error,
    orient_normal_towards_front,
    projected_body_extent,
    signed_distance,
)
from .geometry import TimedPose, wrap_angle

IDLE = "IDLE"
SEARCH = "SEARCH"
APPROACH = "APPROACH"
ALIGN = "ALIGN"
APPROACHED = "APPROACHED"
CROSSING = "CROSSING"
CLEARING = "CLEARING"
PASSED = "PASSED"
HOLD = "HOLD"
FAILED = "FAILED"

ACTIVE_MOTION_STATES = (APPROACH, ALIGN, CROSSING, CLEARING)
HOLDING_STATES = (HOLD, FAILED)


# ---------------------------------------------------------------------------
# lidar temporal evidence (auxiliary)
# ---------------------------------------------------------------------------

class DoorPassageEvidence:
    """Time-windowed lidar/depth sector evidence around the door passage."""

    def __init__(self, settings) -> None:
        self.s = settings
        self.window_s = float(settings.door_evidence_window_s)
        self.samples: deque = deque(maxlen=80)   # (t, lidar dict or None)
        self.latest: tuple[float, Optional[dict], Optional[dict]] | None = None
        self.reset()

    def reset(self) -> None:
        self.samples.clear()
        self.latest = None
        self.seen_narrow = {"left": False, "right": False}
        self.side_min = {"left": None, "right": None}
        self.released = {"left": False, "right": False}
        self.expanded = {"left": False, "right": False}
        self.side_valid = {"left": False, "right": False}
        self.front_valid = False
        self.rear_posts_seen = False
        self.available = False

    @staticmethod
    def _val(m: dict, key: str):
        if not isinstance(m, dict):
            return None
        if int(m.get(f"{key}_n") or 0) < 25:
            return None
        v = m.get(f"{key}_p50")
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) else None

    def _side_reset_if_stale(self, now: float) -> None:
        # keep flags for the whole pass (they describe the door-pass history)
        pass

    def observe(self, now: float, lidar: dict | None = None,
                depth: dict | None = None) -> dict:
        now = float(now)
        if lidar is not None:
            self.samples.append((now, dict(lidar)))
            # drop old samples from the window
            while self.samples and now - self.samples[0][0] > self.window_s:
                self.samples.popleft()
            self.latest = (now, dict(lidar), dict(depth) if depth is not None else None)
        elif depth is not None and self.latest is not None:
            t, lm, _ = self.latest
            self.latest = (t, lm, dict(depth))

        narrow_m = float(self.s.door_evidence_narrow_m)
        release_m = float(self.s.door_evidence_release_m)
        expand_d = float(self.s.door_evidence_expand_delta_m)
        recent_cut = now - self.window_s
        for t, m in self.samples:
            if t < recent_cut:
                continue
            for side in ("left", "right"):
                v = self._val(m, side)
                if v is None:
                    continue
                self.side_valid[side] = True
                if v <= narrow_m:
                    self.seen_narrow[side] = True
                    cur = self.side_min[side]
                    self.side_min[side] = v if cur is None else min(cur, v)
                elif self.seen_narrow[side]:
                    if v >= release_m:
                        self.released[side] = True
                    if self.side_min[side] is not None and v >= self.side_min[side] + expand_d:
                        self.expanded[side] = True
                if v >= release_m and self.seen_narrow[side]:
                    self.released[side] = True
            fv = self._val(m, "front")
            if fv is not None:
                self.front_valid = True
            # posts behind: rear-side sectors carry nearby returns
            for key in ("rear_left", "rear_right"):
                rv = self._val(m, key)
                if rv is not None and 0.30 <= rv <= 2.50:
                    self.rear_posts_seen = True
        if self.samples:
            self.available = True
        return self.flags(now)

    def flags(self, now: float) -> dict:
        corridor = False
        front_open = False
        if self.latest is not None:
            _, m, _ = self.latest
            if isinstance(m, dict) and int(m.get("front_n") or 0) >= 25:
                p10 = m.get("front_p10")
                p50 = m.get("front_p50")
                try:
                    p10f, p50f = float(p10), float(p50)
                    front_open = (p10f >= float(self.s.corridor_front_p10_m)
                                  and p50f >= float(self.s.corridor_front_p50_m))
                except (TypeError, ValueError):
                    front_open = False
            l = self._val(m, "left") if isinstance(m, dict) else None
            r = self._val(m, "right") if isinstance(m, dict) else None
            if front_open and l is not None and r is not None:
                corridor = (float(self.s.corridor_side_min_p10_m) <= l <= float(self.s.corridor_side_max_p50_m)
                            and float(self.s.corridor_side_min_p10_m) <= r <= float(self.s.corridor_side_max_p50_m))
        def _opt(flag: bool, valid: bool):
            return bool(flag) if valid else None
        return {
            "available": bool(self.available),
            "left_space_released": _opt(self.released["left"], self.side_valid["left"]),
            "right_space_released": _opt(self.released["right"], self.side_valid["right"]),
            "door_posts_behind": _opt(self.rear_posts_seen, True) if self.available else None,
            "side_narrowing_detected": _opt(
                self.seen_narrow["left"] or self.seen_narrow["right"],
                self.side_valid["left"] or self.side_valid["right"]),
            "side_expansion_detected": _opt(
                self.expanded["left"] or self.expanded["right"],
                self.side_valid["left"] or self.side_valid["right"]),
            "corridor_detected": corridor if self.available else None,
            "front_open": front_open if self.available else None,
        }

    def conflict_now(self, body_cleared: bool) -> tuple[bool, str]:
        """Strong sensor contradiction: robot still squeezed in a narrow slot
        while the geometric criterion claims the whole body cleared."""
        if not body_cleared or self.latest is None:
            return False, ""
        _, m, _ = self.latest
        if not isinstance(m, dict):
            return False, ""
        lp = m.get("left_p10")
        rp = m.get("right_p10")
        try:
            lp, rp = float(lp), float(rp)
        except (TypeError, ValueError):
            return False, ""
        lim = float(self.s.door_evidence_side_conflict_m)
        if lp < lim and rp < lim:
            return True, f"sides_squeezed(L={lp:.2f},R={rp:.2f})"
        return False, ""


# ---------------------------------------------------------------------------
# state machine
# ---------------------------------------------------------------------------

class DoorTraversalStateMachine:
    def __init__(self, settings) -> None:
        self.s = settings
        self.tracker = DoorTracker(settings)
        self.evidence = DoorPassageEvidence(settings)
        self.state = IDLE
        self.prev_state = IDLE
        self.active = False
        self.allow_cross = True
        self.state_since = 0.0
        self.hold_reason = ""
        self.transitions: list[dict] = []
        self.events: list[dict] = []          # one-shot semantic events (PASSED/APPROACHED)
        self._passed_emitted = False
        self._approached_emitted = False
        self._pose_hist: deque = deque(maxlen=400)
        self._last_pose: Optional[TimedPose] = None
        self._last_t: Optional[float] = None
        self._last_d: Optional[float] = None
        self._front_seen = False
        self._cross_verified = False
        self._crossing_t: Optional[float] = None
        self._cleared_since: Optional[float] = None
        self._max_d_seen: Optional[float] = None
        self._odom_ok_since: Optional[float] = None
        self._lost_since: Optional[float] = None
        self._reconfirm_from: Optional[str] = None
        self._commit_t: Optional[float] = None
        self._hold_from_state: str = ""
        # blind-zone coast bookkeeping (target left the front FOV naturally)
        self._coast_ref_metric: Optional[float] = None
        self._coast_progress_t: Optional[float] = None
        self._coast_active: bool = False
        self._latest_snapshot: dict = {}
        self._last_sensor_flags = {"odom_valid": True, "depth_valid": True, "lidar_valid": True}
        self._log_fh = None
        self.log_path = (getattr(settings, "door_log_path", "") or "").strip()

    # ----------------------------------------------------------- lifecycle
    def start(self, now: float = 0.0, allow_cross: bool = True,
              keep_track: bool = False) -> None:
        """Activate (or re-activate) the skill.

        ``keep_track`` keeps an already locked target door (FIND -> PASS_DOOR
        handoff); otherwise the tracker/evidence are reset.
        """
        now = float(now)
        self.active = True
        self.allow_cross = bool(allow_cross)
        if not keep_track or self.tracker.track is None:
            self.tracker.reset()
            self.evidence.reset()
            self._pose_hist.clear()
            self._last_pose = None
            self._last_t = None
            self._last_d = None
            self._front_seen = False
            self._cross_verified = False
            self._crossing_t = None
            self._cleared_since = None
            self._max_d_seen = None
            self._passed_emitted = False
            self._approached_emitted = False
            self._odom_ok_since = None
            self._lost_since = None
            self._commit_t = None
            self._hold_from_state = ""
            self._coast_ref_metric = None
            self._coast_progress_t = None
            self._coast_active = False
            self._goto(SEARCH, "skill_start", now)
        else:
            # continue tracking the already locked door
            self._goto(APPROACH, "pass_door_resume_locked", now) if self.state in (IDLE, SEARCH) else None

    def stop(self) -> None:
        self.active = False
        if self.state != IDLE:
            self.prev_state = self.state
            self.state = IDLE
            self.state_since = 0.0

    def set_allow_cross(self, allow_cross: bool) -> None:
        self.allow_cross = bool(allow_cross)

    # ----------------------------------------------------------- helpers
    @property
    def door(self) -> Optional[DoorTrack]:
        return self.tracker.track

    def _goto(self, new_state: str, reason: str, now: float, geom: dict | None = None) -> bool:
        if new_state == self.state:
            return False
        old = self.state
        self.prev_state = old
        self.state = new_state
        self.state_since = float(now)
        if new_state == CROSSING and old != CROSSING:
            self._commit_t = float(now)
        elif new_state in (APPROACH, ALIGN, SEARCH, APPROACHED, HOLD, FAILED, PASSED, IDLE):
            if old in (CROSSING, CLEARING):
                self._commit_t = None
            self._coast_ref_metric = None
            self._coast_progress_t = None
            # keep the last blind-coast flag on terminal transitions so the
            # logged PASSED/HOLD snapshot records that the target was lost via
            # a natural FOV exit; clear it when re-entering a navigation state
            if new_state in (APPROACH, ALIGN, SEARCH, APPROACHED, IDLE):
                self._coast_active = False
        elif new_state == CLEARING and self._commit_t is None:
            self._commit_t = float(now)
        if new_state != HOLD:
            self.hold_reason = ""
        elif reason:
            self.hold_reason = reason
        tr = {"timestamp": float(now), "t": float(now), "previous_state": old,
              "current_state": new_state, "transition_reason": reason}
        if geom:
            tr.update(geom)
        self.transitions.append(tr)
        if len(self.transitions) > 2000:
            self.transitions = self.transitions[-2000:]
        return True

    def _set_hold(self, reason: str, now: float, geom: dict | None = None) -> None:
        if self.state == HOLD and self.hold_reason == reason:
            return
        if self.state != HOLD:
            self._hold_from_state = self.state
        self._goto(HOLD, reason, now, geom=geom)
        self._cleared_since = None

    def _geometry(self, pose: TimedPose) -> dict | None:
        tr = self.tracker.track
        if tr is None:
            return None
        s = self.s
        xy = (pose.x, pose.y)
        d = signed_distance(xy, tr.center_odom, tr.door_normal)
        e = lateral_error(xy, tr.center_odom, tr.tangent)
        yaw_n = math.atan2(tr.door_normal[1], tr.door_normal[0])
        yaw_err = wrap_angle(pose.yaw - yaw_n)
        corners = body_corners(pose, float(s.robot_length_m), float(s.robot_width_m),
                               float(getattr(s, "door_robot_pad_m", 0.0)))
        d_c = [signed_distance(c, tr.center_odom, tr.door_normal) for c in corners]
        e_c = [lateral_error(c, tr.center_odom, tr.tangent) for c in corners]
        e_lo, e_hi = tr.e_interval()
        min_cl = float(s.door_min_clearance_m)
        extent = projected_body_extent(yaw_err, float(s.robot_length_m),
                                       float(s.robot_width_m),
                                       float(getattr(s, "door_robot_pad_m", 0.0)))
        width_ok = (extent + 2.0 * min_cl) <= tr.free_width_m + 1e-6
        passable = (float(s.robot_width_m) + 2.0 * min_cl) <= tr.free_width_m + 1e-6
        centered_ok = (min(e_c) >= e_lo + min_cl - 1e-6 and max(e_c) <= e_hi - min_cl + 1e-6)
        return {
            "passable": bool(passable),
            "signed_distance": d,
            "lateral_error": e,
            "yaw_error": yaw_err,
            "min_body_signed_distance": min(d_c),
            "corners_d": d_c,
            "corners_e": e_c,
            "width_ok": bool(width_ok),
            "centered_ok": bool(centered_ok),
            "extent": extent,
            "free_width_m": float(tr.free_width_m),
        }

    def _centered_at(self, pose: TimedPose) -> bool:
        tr = self.tracker.track
        if tr is None:
            return False
        if pose is None:
            return False
        g = self._geometry_at(pose)
        return bool(g["centered_ok"] and g["width_ok"])

    def _geometry_at(self, pose: TimedPose) -> dict:
        tr = self.tracker.track
        s = self.s
        xy = (pose.x, pose.y)
        d = signed_distance(xy, tr.center_odom, tr.door_normal)
        e = lateral_error(xy, tr.center_odom, tr.tangent)
        corners = body_corners(pose, float(s.robot_length_m), float(s.robot_width_m),
                               float(getattr(s, "door_robot_pad_m", 0.0)))
        d_c = [signed_distance(c, tr.center_odom, tr.door_normal) for c in corners]
        e_c = [lateral_error(c, tr.center_odom, tr.tangent) for c in corners]
        e_lo, e_hi = tr.e_interval()
        min_cl = float(s.door_min_clearance_m)
        yaw_n = math.atan2(tr.door_normal[1], tr.door_normal[0])
        yaw_err = wrap_angle(pose.yaw - yaw_n)
        extent = projected_body_extent(yaw_err, float(s.robot_length_m),
                                       float(s.robot_width_m),
                                       float(getattr(s, "door_robot_pad_m", 0.0)))
        width_ok = (extent + 2.0 * min_cl) <= tr.free_width_m + 1e-6
        passable = (float(s.robot_width_m) + 2.0 * min_cl) <= tr.free_width_m + 1e-6
        centered_ok = (min(e_c) >= e_lo + min_cl - 1e-6 and max(e_c) <= e_hi - min_cl + 1e-6)
        return {"passable": bool(passable), "signed_distance": d, "lateral_error": e, "yaw_error": yaw_err,
                "min_body_signed_distance": min(d_c), "corners_d": d_c,
                "corners_e": e_c, "width_ok": bool(width_ok),
                "centered_ok": bool(centered_ok), "extent": extent,
                "free_width_m": float(tr.free_width_m)}

    def _verify_crossing(self, prev: Optional[TimedPose], pose: TimedPose,
                         prev_d: Optional[float], d_now: float) -> tuple[bool, str]:
        """Validate that the segment prev -> pose crosses the threshold through
        the opening with the body envelope fitting (interpolated crossing pose)."""
        if prev is None or prev_d is None:
            return False, "no_history"
        # d_now can be exactly 0.0 (center exactly on the threshold line on a
        # sampled tick) -> it still counts as crossing when moving forward.
        if not (prev_d <= 0.0 <= d_now and d_now > prev_d + 1e-12):
            return False, "no_sign_change"
        dyaw = wrap_angle(pose.yaw - prev.yaw)
        yaw = wrap_angle(prev.yaw + dyaw * (0.5 if abs(dyaw) > 1e-9 else 0.0))
        frac = prev_d / max(1e-9, (prev_d - d_now))
        frac = max(0.0, min(1.0, frac))
        cx = prev.x + frac * (pose.x - prev.x)
        cy = prev.y + frac * (pose.y - prev.y)
        cyaw = wrap_angle(prev.yaw + frac * dyaw)
        cross_pose = TimedPose(pose.stamp_ns, cx, cy, cyaw)
        if not self._centered_at(cross_pose):
            return False, "crossing_lateral_out_of_bounds"
        return True, "threshold_crossed"

    def _detect_odom_jump(self, now: float, pose: TimedPose, explicit: bool) -> bool:
        if explicit:
            return True
        s = self.s
        if self._last_pose is None or self._last_t is None:
            return False
        dt = float(now) - float(self._last_t)
        if dt <= 1e-3:
            return False
        dist = math.hypot(pose.x - self._last_pose.x, pose.y - self._last_pose.y)
        dyaw = abs(wrap_angle(pose.yaw - self._last_pose.yaw))
        if dist > float(s.door_odom_jump_step_m):
            return True
        if dist / dt > float(s.door_odom_max_speed_mps):
            return True
        if dyaw / dt > float(s.door_odom_max_yaw_rate_rps):
            return True
        return False

    def _fov_loss_explainable(self, pose: Optional[TimedPose],
                              geom: Optional[dict]) -> bool:
        """Is losing the target observation explained by the front-FOV geometry?

        The lidar opening detector only analyses the front half plane
        (azimuth in [-90, +90) deg).  While a committed crossing is in
        progress the door posts / centre naturally move beside and then behind
        the robot, so the target stops being observed:

          * door centre beside/behind the robot: body-frame bx <= 0, or
          * |bearing| of the door centre >= door_fov_blind_deg (near the edge
            of the front half plane), or
          * body at/over the threshold line (signed_distance >= -door_fov_near_m):
            the posts are then at +-90 deg and cannot be seen by both bins.

        Anything else (door still well inside the front FOV) is an ABNORMAL
        loss and must keep the normal tracking_timeout_sec -> HOLD behaviour.
        """
        tr = self.tracker.track
        if tr is None or pose is None or geom is None:
            return False
        edge_deg = float(getattr(self.s, "door_fov_blind_deg", 78.0))
        # the opening detector needs BOTH posts inside the front half plane
        # (+-90 deg) with margin: if either post is beside/behind the robot or
        # at the edge of the half plane, the gap cannot be closed and losing
        # the observation is geometrically expected (e.g. close/oblique pass
        # near one door post, or the posts moving behind while crossing).
        for post in (tr.left_post_odom, tr.right_post_odom, tr.center_odom):
            bx, by = self._body_vec(pose, post)
            if bx <= 0.05:
                return True
            if abs(math.degrees(math.atan2(by, bx))) >= edge_deg:
                return True
        if float(geom["signed_distance"]) >= -float(getattr(self.s, "door_fov_near_m", 0.12)):
            return True
        return False

    def _blind_coast_reason(self, now: float, geom: Optional[dict]) -> Optional[str]:
        """Progress / absolute-time budget while coasting blind in a crossing.

        Blind coast is NOT an unlimited timeout removal:
          - the observation may be missing at most door_crossing_coast_timeout_s
            (counted from the moment the normal tracking_timeout_sec expired),
          - the robot must keep making forward progress (signed distance or
            min body signed distance increasing by door_coast_progress_min_m);
            no progress for door_coast_stall_timeout_s -> HOLD.
        """
        s = self.s
        tmo = float(s.door_tracking_timeout_sec)
        excess = max(0.0, self.tracker.tracking_age(now) - tmo)
        if excess > float(getattr(s, "door_crossing_coast_timeout_s", 12.0)):
            return "crossing_coast_timeout"
        if geom is None:
            return "crossing_coast_stalled"
        metric = max(float(geom["signed_distance"]), float(geom["min_body_signed_distance"]))
        if self._coast_ref_metric is None or self._coast_progress_t is None:
            self._coast_ref_metric = metric
            self._coast_progress_t = float(now)
            return None
        step = float(getattr(s, "door_coast_progress_min_m", 0.02))
        if metric >= self._coast_ref_metric + step:
            self._coast_ref_metric = metric
            self._coast_progress_t = float(now)
            return None
        if float(now) - self._coast_progress_t > float(getattr(s, "door_coast_stall_timeout_s", 2.0)):
            return "crossing_coast_stalled"
        return None

    def _matches_visual(self, pose, obs, bearing):
        x, y = self._body_vec(pose, obs.center())
        angle = math.atan2(y, x)
        return (x > 0.15 and abs(angle) <= math.radians(self.s.hfov_deg / 2)
                and abs(wrap_angle(angle - bearing)) <= math.radians(self.s.door_detect_bearing_tol_deg))

    def _door_in_front_ok(self, pose: TimedPose, g: dict) -> bool:
        tr = self.tracker.track
        if tr is None:
            return False
        if g["signed_distance"] >= 0.0:
            return False
        dist = math.hypot(tr.center_odom[0] - pose.x, tr.center_odom[1] - pose.y)
        if dist > float(self.s.door_detect_lock_range_m) * 1.25:
            return False
        return True

    # ----------------------------------------------------------- main update
    def update(self, now: float, pose: Optional[TimedPose], *,
               odom_valid: bool = True,
               depth_valid: bool = True,
               lidar_valid: bool = True,
               odom_jump: bool = False,
               observations: Optional[list[DoorObservation]] = None,
               lidar_metrics: Optional[dict] = None,
               depth_metrics: Optional[dict] = None,
               expected_bearing_rad: Optional[float] = None,
               llm_done: bool = False,
               context: Optional[dict] = None) -> dict:
        now = float(now)
        ctx = context or {}
        self._last_sensor_flags = {"odom_valid": bool(odom_valid and pose is not None),
                                   "depth_valid": bool(depth_valid),
                                   "lidar_valid": bool(lidar_valid)}
        if not self.active:
            snap = self._snapshot(now, pose, None, llm_done=llm_done, context=ctx)
            snap["event"] = None
            self._latest_snapshot = snap
            return snap

        # PASSED is one-shot terminal for this skill
        if self.state == PASSED:
            snap = self._snapshot(now, pose, self._geometry(pose) if pose else None,
                                  llm_done=llm_done, context=ctx)
            snap["event"] = None
            self._latest_snapshot = snap
            return snap

        if self.state == FAILED:
            snap = self._snapshot(now, pose, self._geometry(pose) if pose else None,
                                  llm_done=llm_done, context=ctx)
            snap["event"] = None
            self._latest_snapshot = snap
            return snap

        # ---- odom validity
        if pose is None or not odom_valid:
            self._odom_ok_since = None
            self._set_hold("odom_invalid", now)
            snap = self._snapshot(now, pose, None, llm_done=llm_done, context=ctx)
            snap["event"] = None
            self._latest_snapshot = snap
            return snap
        explicit_jump = bool(odom_jump)
        jumped = self._detect_odom_jump(now, pose, explicit_jump)
        if jumped:
            self.tracker.candidates_recent.clear()
            self._cross_verified = False
            self._crossing_t = None
            self._cleared_since = None
            self._odom_ok_since = None
            self._reconfirm_from = self.state if self.state not in (HOLD,) else self._reconfirm_from
            self._goto(HOLD, "odom_jump", now,
                       geom=self._geometry(pose))
            self._last_pose = pose
            self._last_t = now
            self._last_d = None
            snap = self._snapshot(now, pose, self._geometry(pose), llm_done=llm_done, context=ctx)
            snap["event"] = None
            self._latest_snapshot = snap
            return snap

        # ---- sensor validity (safety HOLD, fail closed)
        # update last pose only after jump check
        prev_pose = self._last_pose
        prev_d = self._last_d
        if self.state != HOLD or self.hold_reason not in ("odom_invalid", "odom_jump"):
            pass
        if self._odom_ok_since is None:
            self._odom_ok_since = now

        if not depth_valid:
            self._set_hold("depth_invalid", now, geom=self._geometry(pose))
            self._last_pose, self._last_t = pose, now
            snap = self._snapshot(now, pose, self._geometry(pose), llm_done=llm_done, context=ctx)
            snap["event"] = None
            self._latest_snapshot = snap
            return snap
        if bool(self.s.door_enable_lidar_evidence) and not lidar_valid:
            self._set_hold("lidar_invalid", now, geom=self._geometry(pose))
            self._last_pose, self._last_t = pose, now
            snap = self._snapshot(now, pose, self._geometry(pose), llm_done=llm_done, context=ctx)
            snap["event"] = None
            self._latest_snapshot = snap
            return snap

        if (self.state == HOLD and self.tracker.track is None
                and self.hold_reason in ("lidar_invalid", "depth_invalid")):
            self.tracker.candidates_recent.clear()
            self.hold_reason = ""
            self._goto(SEARCH, "sensors_restored", now)

        # ---- evidence update
        self.evidence.observe(now, lidar_metrics if lidar_valid else None, depth_metrics)

        # No sensor may seed a track without a current visual selection.
        obs_in = list(observations or [])
        if self.tracker.track is None:
            if self.state != SEARCH or expected_bearing_rad is None or not math.isfinite(expected_bearing_rad):
                self.tracker.candidates_recent.clear()
                obs_in = []
            else:
                # Revalidate older samples too when the selected direction changes.
                self.tracker.candidates_recent = [
                    (t, o) for t, o in self.tracker.candidates_recent
                    if now - t <= self.s.door_match_window_s
                    and self._matches_visual(pose, o, expected_bearing_rad)]
                obs_in = [o for o in obs_in if self._matches_visual(pose, o, expected_bearing_rad)]

        # ---- tracker update
        tr_info = self.tracker.observe(now, obs_in, pose, odom_valid)

        geom = self._geometry(pose)
        d_now = geom["signed_distance"] if geom else None

        # ---- pose history + odom jump recovery timer
        if self.state == HOLD and self.hold_reason in ("odom_invalid", "odom_jump"):
            ok_for = now - (self._odom_ok_since if self._odom_ok_since is not None else now)
            if ok_for < float(self.s.door_reconfirm_sec):
                self._last_pose, self._last_t = pose, now
                snap = self._snapshot(now, pose, geom, llm_done=llm_done, context=ctx)
                snap["event"] = None
                self._latest_snapshot = snap
                return snap
            # odom recovered: re-confirm door + progress before leaving HOLD
            if self.tracker.track is None or self.tracker.tracking_age(now) > float(self.s.door_tracking_timeout_sec):
                self.hold_reason = "door_tracking_lost"
                self._last_pose, self._last_t = pose, now
                snap = self._snapshot(now, pose, geom, llm_done=llm_done, context=ctx)
                snap["event"] = None
                self._latest_snapshot = snap
                return snap
            if geom["signed_distance"] > 0.0 and not self._cross_verified:
                self.hold_reason = "crossing_unverified"
                self._last_pose, self._last_t = pose, now
                snap = self._snapshot(now, pose, geom, llm_done=llm_done, context=ctx)
                snap["event"] = None
                self._latest_snapshot = snap
                return snap
            self._goto(APPROACH if geom["signed_distance"] <= 0.0 else CLEARING,
                       "odom_reconfirmed", now, geom=geom)

        # ---- HOLD recovery checks for other reasons
        if self.state == HOLD:
            reason = self.hold_reason
            recovered = False
            if reason in ("door_lost", "door_tracking_lost", "door_uncertain"):
                tr = self.tracker.track
                unc_lim = float(self.s.door_max_tracking_uncertainty_m) * (
                    3.0 if self._hold_from_state in (CROSSING, CLEARING) else 1.0)
                if (tr is not None
                        and self.tracker.tracking_age(now) <= float(self.s.door_tracking_timeout_sec)
                        and tr.position_uncertainty_m <= unc_lim):
                    recovered = True
                    self._lost_since = None
            elif reason == "clearance_insufficient":
                if geom is not None and geom["passable"] and geom["width_ok"] and self.tracker.tracking_age(now) <= float(self.s.door_tracking_timeout_sec):
                    recovered = True
            elif reason == "sensor_conflict":
                if (not self.tracker.conflict
                        and not self.evidence.conflict_now(body_cleared=False)[0]
                        and self.tracker.tracking_age(now) <= float(self.s.door_tracking_timeout_sec)):
                    recovered = True
            elif reason == "depth_invalid" or reason == "lidar_invalid":
                # sensors valid again (checked above); need door tracking healthy
                if (self.tracker.track is not None
                        and self.tracker.tracking_age(now) <= float(self.s.door_tracking_timeout_sec)):
                    recovered = True
            if recovered and geom is not None:
                self.hold_reason = ""
                if geom["signed_distance"] > 0.0:
                    if self._cross_verified:
                        self._goto(CLEARING, f"recovered_from_{reason}", now, geom=geom)
                    else:
                        self._goto(HOLD, "crossing_unverified", now, geom=geom)
                else:
                    if geom["signed_distance"] >= -float(self.s.door_approach_distance_m) - float(self.s.door_approach_tolerance_m):
                        self._goto(ALIGN, f"recovered_from_{reason}", now, geom=geom)
                    else:
                        self._goto(APPROACH, f"recovered_from_{reason}", now, geom=geom)

        # ---- door lost / tracking timeout handling
        if self.state not in (SEARCH, HOLD, FAILED):
            tr = self.tracker.track
            if (self.state == ALIGN and geom is not None and tr is not None):
                tol_a = float(self.s.door_approach_tolerance_m)
                yaw_tol_a = math.radians(float(getattr(self.s, "door_align_yaw_tol_deg", 40.0)))
                lat_allow_a = max(0.05, geom["free_width_m"] / 2.0 - float(self.s.robot_width_m) / 2.0) + 0.5 * tol_a
                near_commit = (geom["signed_distance"] >= -float(self.s.door_approach_distance_m) - tol_a
                               and abs(geom["lateral_error"]) <= lat_allow_a)
                if near_commit and self._commit_t is None:
                    self._commit_t = now
            if tr is None:
                self._set_hold("door_lost", now, geom=geom)
            else:
                age = self.tracker.tracking_age(now)
                tmo = float(self.s.door_tracking_timeout_sec)
                max_unc = float(self.s.door_max_tracking_uncertainty_m)
                tol_a = float(self.s.door_approach_tolerance_m)
                align_commit = (self.state == ALIGN and geom is not None
                                and self._commit_t is not None
                                and geom["signed_distance"] >= -float(self.s.door_approach_distance_m) - tol_a)
                committed = (self.state == CROSSING or (self.state == CLEARING and self._cross_verified)
                             or align_commit)
                # NORMAL FOV-exit during a committed crossing vs ABNORMAL loss:
                # only a geometrically explained exit (door beside/behind or
                # body at/over the threshold) allows blind coasting.  A target
                # lost while still well inside the front FOV holds after the
                # normal tracking_timeout_sec exactly as before.
                blind_explained = bool(committed and self._fov_loss_explainable(pose, geom))
                unc_limit = max_unc * (3.0 if (blind_explained and age > tmo) else 1.0)
                if tr.position_uncertainty_m > unc_limit:
                    self._set_hold("door_uncertain", now, geom=geom)
                elif age <= tmo:
                    # target observed within the normal timeout: healthy
                    self._coast_ref_metric = None
                    self._coast_progress_t = None
                    self._coast_active = False
                    if self.tracker.conflict and not blind_explained:
                        self._set_hold("sensor_conflict", now, geom=geom)
                elif blind_explained:
                    # blind-zone coast: door stays fixed in odom; odom-jump,
                    # lidar-invalid and uncertainty guards above remain active
                    self._coast_active = True
                    if self.tracker.conflict:
                        self._set_hold("sensor_conflict", now, geom=geom)
                    else:
                        why = self._blind_coast_reason(now, geom)
                        if why:
                            self._set_hold(why, now, geom=geom)
                else:
                    self._coast_active = False
                    self._coast_ref_metric = None
                    self._coast_progress_t = None
                    self._set_hold("door_tracking_lost", now, geom=geom)

        # HOLD: lost too long -> FAILED; never auto-success on timeout
        if self.state == HOLD:
            if self.hold_reason in ("door_tracking_lost", "door_lost", "door_uncertain",
                                    "crossing_coast_stalled", "crossing_coast_timeout"):
                if self._lost_since is None:
                    self._lost_since = self.state_since
                if now - self._lost_since >= float(self.s.door_max_lost_sec):
                    self._goto(FAILED, "door_lost_timeout", now, geom=geom)
            self._last_pose, self._last_t = pose, now
            self._last_d = d_now
            snap = self._snapshot(now, pose, geom, llm_done=llm_done, context=ctx)
            snap["event"] = None
            self._latest_snapshot = snap
            return snap

        # ---- normal state logic
        if self.state == SEARCH:
            if geom is not None:
                if geom["signed_distance"] >= 0.0:
                    self._set_hold("door_not_in_front", now, geom=geom)
                elif self._door_in_front_ok(pose, geom):
                    self._front_seen = True
                    self._goto(APPROACH, "target_door_confirmed", now, geom=geom)
        elif self.state == APPROACH:
            if geom is None:
                pass
            elif geom["signed_distance"] >= 0.0:
                # crossed between two updates (e.g. late lock / low update rate)
                ok, why = self._verify_crossing(prev_pose, pose, prev_d, geom["signed_distance"])
                if ok and self.allow_cross:
                    self._cross_verified = True
                    self._crossing_t = now
                    self._goto(CLEARING, "recovered_crossing_from_history", now, geom=geom)
                elif not self.allow_cross:
                    self._set_hold("approach_only_overshoot", now, geom=geom)
                else:
                    self._set_hold(why if why != "no_sign_change" else "crossing_unverified",
                                   now, geom=geom)
            elif not geom["passable"]:
                self._set_hold("clearance_insufficient", now, geom=geom)
            elif self.allow_cross:
                ap_d = -float(self.s.door_approach_distance_m)
                tol = float(self.s.door_approach_tolerance_m)
                lat_allow = max(0.05, geom["free_width_m"] / 2.0 - float(self.s.robot_width_m) / 2.0) + 0.5 * tol
                in_front_zone = (geom["signed_distance"] >= ap_d - tol
                                 and abs(geom["lateral_error"]) <= lat_allow)
                if self._dist_to_approach(pose) <= tol or in_front_zone:
                    self._goto(ALIGN, "approach_point_reached", now, geom=geom)
            else:
                if self._dist_to_approach(pose) <= float(self.s.door_approach_tolerance_m):
                    if self._goto(APPROACHED, "approach_only_reached", now, geom=geom):
                        self._emit_event("APPROACHED", now, reason="approach_only_reached")
        elif self.state == ALIGN:
            if geom is None:
                pass
            elif geom["signed_distance"] >= 0.0:
                ok, why = self._verify_crossing(prev_pose, pose, prev_d, geom["signed_distance"])
                if ok and self.allow_cross:
                    self._cross_verified = True
                    self._crossing_t = now
                    self._goto(CLEARING, "recovered_crossing_from_history", now, geom=geom)
                else:
                    self._set_hold(why if why != "no_sign_change" else "crossing_unverified",
                                   now, geom=geom)
            elif not geom["passable"]:
                self._set_hold("clearance_insufficient", now, geom=geom)
            else:
                tol = float(self.s.door_approach_tolerance_m)
                lat_allow = max(0.05, geom["free_width_m"] / 2.0 - float(self.s.robot_width_m) / 2.0) + 0.5 * tol
                near = (geom["signed_distance"] >= -float(self.s.door_approach_distance_m) - tol
                        and abs(geom["lateral_error"]) <= lat_allow)
                if self._dist_to_align(pose) <= tol:
                    near = True
                yaw_tol = math.radians(float(getattr(self.s, "door_align_yaw_tol_deg", 40.0)))
                if near and geom["centered_ok"] and geom["width_ok"] and abs(geom["yaw_error"]) <= yaw_tol:
                    if not geom["width_ok"]:
                        self._set_hold("clearance_insufficient", now, geom=geom)
                    elif self.allow_cross:
                        self._goto(CROSSING, "aligned_for_crossing", now, geom=geom)
                        self._max_d_seen = geom["signed_distance"]
                    else:
                        if self._goto(APPROACHED, "approach_only_reached", now, geom=geom):
                            self._emit_event("APPROACHED", now, reason="approach_only_reached")
        elif self.state == APPROACHED:
            # terminal for approach-only subtasks; never enters CROSSING
            pass
        elif self.state == CROSSING:
            if geom is None:
                pass
            elif geom["signed_distance"] >= 0.0:
                ok, why = self._verify_crossing(prev_pose, pose, prev_d, geom["signed_distance"])
                if ok:
                    self._cross_verified = True
                    self._crossing_t = now
                    self._max_d_seen = max(self._max_d_seen or 0.0, geom["signed_distance"])
                    self._goto(CLEARING, "center_crossed_threshold", now, geom=geom)
                else:
                    self._set_hold(why, now, geom=geom)
            else:
                if not geom["centered_ok"]:
                    self._set_hold("crossing_lateral_out_of_bounds", now, geom=geom)
                else:
                    # backing out while still in front of the threshold
                    if self._max_d_seen is not None and geom["signed_distance"] < min(-0.05, self._max_d_seen - 0.25) \
                            and geom["signed_distance"] < 0.0:
                        self._goto(APPROACH if geom["signed_distance"] < -float(self.s.door_approach_distance_m)
                                   else ALIGN, "backed_out", now, geom=geom)
                        self._max_d_seen = geom["signed_distance"]
                    else:
                        self._max_d_seen = max(self._max_d_seen if self._max_d_seen is not None
                                               else -99.0, geom["signed_distance"])
        elif self.state == CLEARING:
            if geom is None:
                self._set_hold("door_lost", now, geom=geom)
            else:
                d_now = geom["signed_distance"]
                if d_now <= 0.0:
                    # backed out behind the threshold -> crossing no longer valid
                    self._cross_verified = False
                    self._crossing_t = None
                    self._cleared_since = None
                    self._goto(ALIGN, "backed_out_of_threshold", now, geom=geom)
                elif geom["min_body_signed_distance"] < float(self.s.door_body_clear_margin_m) - 1e-9:
                    self._cleared_since = None
                    if not geom["centered_ok"]:
                        self._set_hold("clearance_insufficient", now, geom=geom)
                else:
                    # body envelope fully past the threshold line
                    conflict, why = self.evidence.conflict_now(body_cleared=True)
                    if conflict:
                        self._set_hold("sensor_conflict", now, geom=geom)
                        self._cleared_since = None
                    else:
                        if self._cleared_since is None:
                            self._cleared_since = now
                        needed = float(self.s.door_completion_stable_sec)
                        if not self.evidence.available:
                            needed += 0.30     # conservative degradation
                        if now - self._cleared_since >= needed - 1e-9:
                            self._goto(PASSED, "body_cleared_stable", now, geom=geom)
                            self._emit_event("PASSED", now, reason="body_cleared_stable")

        self._last_pose = pose
        self._last_t = now
        self._last_d = d_now
        snap = self._snapshot(now, pose, geom, llm_done=llm_done, context=ctx)
        event = None
        if self.state == PASSED and self._passed_emitted and not snap.get("_event_delivered"):
            event = "PASSED"
        elif self.state == APPROACHED and self._approached_emitted and not snap.get("_event_delivered"):
            event = "APPROACHED"
        snap["event"] = event if event and self._consume_event(event) else None
        self._latest_snapshot = snap
        return snap

    # ----------------------------------------------------------- events
    def _emit_event(self, name: str, now: float, reason: str = "") -> None:
        if name == "PASSED":
            if self._passed_emitted:
                return
            self._passed_emitted = True
        elif name == "APPROACHED":
            if self._approached_emitted:
                return
            self._approached_emitted = True
        ev = {"event": name, "timestamp": float(now), "reason": reason}
        ev.update(self._event_payload(now))
        self.events.append(ev)
        self._pending_event = ev

    def _consume_event(self, name: str) -> bool:
        ev = getattr(self, "_pending_event", None)
        if ev is not None and ev.get("event") == name:
            self._pending_event = None
            return True
        return False

    def _event_payload(self, now: float) -> dict:
        tr = self.tracker.track
        out = {"door_id": tr.door_id if tr else "",
               "state": self.state}
        return out

    # ----------------------------------------------------------- targets
    def _approach_point(self):
        tr = self.tracker.track
        if tr is None:
            return None
        dist = float(self.s.door_approach_distance_m)
        return (tr.center_odom[0] - tr.door_normal[0] * dist,
                tr.center_odom[1] - tr.door_normal[1] * dist)

    def _align_point(self):
        tr = self.tracker.track
        if tr is None:
            return None
        dist = max(0.35, float(self.s.robot_length_m) * 0.5 + 0.12)
        return (tr.center_odom[0] - tr.door_normal[0] * dist,
                tr.center_odom[1] - tr.door_normal[1] * dist)

    def _dist_to_approach(self, pose: TimedPose) -> float:
        p = self._approach_point()
        if p is None:
            return float("inf")
        return math.hypot(p[0] - pose.x, p[1] - pose.y)

    def _dist_to_align(self, pose: TimedPose) -> float:
        p = self._align_point()
        if p is None:
            return float("inf")
        return math.hypot(p[0] - pose.x, p[1] - pose.y)

    def local_target(self, pose: Optional[TimedPose] = None) -> Optional[dict]:
        """Local navigation target (odom) for the active door state.

        Returns ``{"point": (x, y), "yaw": rad, "mode": str}`` or None when the
        state is not locally driven (SEARCH / HOLD / FAILED / PASSED).
        """
        tr = self.tracker.track
        if tr is None:
            return None
        if self.state in (APPROACH, APPROACHED):
            p = self._approach_point()
            mode = "approach"
        elif self.state == ALIGN:
            # two-stage alignment: first centre on the front point in front of
            # the door, then aim through the opening so pure-pursuit steering
            # rotates the heading toward a feasible (possibly diagonal) crossing
            p_align = self._align_point()
            tol = float(self.s.door_approach_tolerance_m)
            at_front = (pose is not None and p_align is not None
                        and math.hypot(p_align[0] - pose.x, p_align[1] - pose.y) <= tol)
            if not at_front and p_align is not None:
                p = p_align
                mode = "align_center"
            else:
                depth = float(self.s.robot_length_m) * 0.5 + float(self.s.door_body_clear_margin_m) + 0.45
                p = (tr.center_odom[0] + tr.door_normal[0] * depth,
                     tr.center_odom[1] + tr.door_normal[1] * depth)
                mode = "align_turn"
        elif self.state in (CROSSING, CLEARING):
            depth = float(self.s.robot_length_m) * 0.5 + float(self.s.door_body_clear_margin_m) + 0.45
            p = (tr.center_odom[0] + tr.door_normal[0] * depth,
                 tr.center_odom[1] + tr.door_normal[1] * depth)
            mode = "cross"
        else:
            return None
        if p is None:
            return None
        if pose is not None:
            yaw = math.atan2(p[1] - pose.y, p[0] - pose.x)
        else:
            yaw = math.atan2(tr.door_normal[1], tr.door_normal[0])
        return {"point": p, "yaw": yaw, "mode": mode}

    # ----------------------------------------------------------- snapshots
    @staticmethod
    def _body_vec(pose: TimedPose, p_odom):
        dx, dy = p_odom[0] - pose.x, p_odom[1] - pose.y
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        return (c * dx + s * dy, -s * dx + c * dy)

    def _snapshot(self, now: float, pose: Optional[TimedPose], geom: Optional[dict],
                  llm_done: bool = False, context: Optional[dict] = None) -> dict:
        tr = self.tracker.track
        ctx = context or {}
        ev_flags = self.evidence.flags(now) if self.evidence.samples else {
            "available": False,
            "left_space_released": None, "right_space_released": None,
            "door_posts_behind": None, "side_narrowing_detected": None,
            "side_expansion_detected": None, "corridor_detected": None,
            "front_open": None,
        }
        latest = self.evidence.latest
        lm = latest[1] if latest else None
        def _mval(m, key):
            if not isinstance(m, dict):
                return None
            return m.get(key)
        safety_reason = ""
        if self.state == HOLD:
            safety_reason = self.hold_reason
        elif self.state == FAILED:
            safety_reason = self.transitions[-1]["transition_reason"] if self.transitions else "failed"
        body_cleared = bool(geom and geom["min_body_signed_distance"] >= float(self.s.door_body_clear_margin_m))
        snap = {
            "timestamp": float(now),
            "state": self.state,
            "prev_state": self.prev_state,
            "door_id": tr.door_id if tr else ctx.get("door_id", ""),
            "door_confidence": round(tr.confidence, 3) if tr else None,
            "door_width": round(tr.door_width_m, 3) if tr else None,
            "free_width": round(tr.free_width_m, 3) if tr else None,
            "signed_distance": round(geom["signed_distance"], 3) if geom else None,
            "min_body_signed_distance": round(geom["min_body_signed_distance"], 3) if geom else None,
            "lateral_error": round(geom["lateral_error"], 3) if geom else None,
            "yaw_error": round(geom["yaw_error"], 3) if geom else None,
            "left_clearance": _mval(lm, "left_p50"),
            "right_clearance": _mval(lm, "right_p50"),
            "odom_valid": bool(self._last_sensor_flags["odom_valid"]),
            "depth_valid": bool(self._last_sensor_flags["depth_valid"]),
            "lidar_valid": bool(self._last_sensor_flags["lidar_valid"]),
            "crossing_verified": bool(self._cross_verified),
            "body_cleared": body_cleared,
            "local_done": bool(self.state == PASSED or self.state == APPROACHED),
            "llm_done": bool(llm_done),
            "safety_reason": safety_reason,
            "tracking_age_s": round(self.tracker.tracking_age(now), 3) if tr else None,
            "position_uncertainty": round(tr.position_uncertainty_m, 3) if tr else None,
            "tracking_state": tr.tracking_state if tr else "none",
            "fov_coast": bool(self._coast_active),
            "blind_zone": bool(self._fov_loss_explainable(pose, geom)) if geom is not None else False,
            "evidence": ev_flags,
            "transition_reason": self.transitions[-1]["transition_reason"] if self.transitions else "",
        }
        if tr is not None:
            snap["door"] = tr.to_dict()
        target = self.local_target(pose)
        if target is not None:
            snap["local_target"] = {"point": [round(target["point"][0], 3),
                                              round(target["point"][1], 3)],
                                    "yaw": round(target["yaw"], 3),
                                    "mode": target["mode"]}
        return snap


# ---------------------------------------------------------------------------
# skill mapping (semantic subtasks -> execution skills, kind-driven)
# ---------------------------------------------------------------------------

def plan_skill_for(subtasks, idx: int) -> dict:
    """Map the subtask at ``idx`` to an execution skill WITHOUT hard-coding
    indices: the decision uses only subtask kinds (+ the next subtask kind).

    Returns ``{"skill": str, "indices": [int, ...], "allow_cross": bool}``.
    """
    if idx < 0 or idx >= len(subtasks):
        return {"skill": "NAV", "indices": [], "allow_cross": False}
    sub = subtasks[idx]
    kind = getattr(sub, "kind", "generic")
    nxt = subtasks[idx + 1] if idx + 1 < len(subtasks) else None
    if kind == "find":
        return {"skill": "FIND_TARGET_DOOR", "indices": [idx], "allow_cross": False}
    if kind == "approach":
        # 靠近门阶段只走模型导航(NAV)：人工过门规则只在 exit/enter 时启用
        return {"skill": "NAV", "indices": [idx], "allow_cross": False}
    if kind == "exit":
        return {"skill": "PASS_DOOR", "indices": [idx], "allow_cross": True}
    if kind == "enter":
        turn = getattr(sub, "turn", "")
        if turn and not re.search(r"门|办公室|房间|室内|箱", getattr(sub, "text", "")):
            # "向右转进入走廊" = turning into the corridor, NOT passing a door
            skill = "TURN_RIGHT" if turn == "右转" else ("TURN_LEFT" if turn == "左转" else "TURN")
            return {"skill": skill, "indices": [idx], "allow_cross": False}
        return {"skill": "PASS_DOOR", "indices": [idx], "allow_cross": True}
    if kind == "turn":
        turn = getattr(sub, "turn", "")
        if turn == "右转":
            return {"skill": "TURN_RIGHT", "indices": [idx], "allow_cross": False}
        if turn == "左转":
            return {"skill": "TURN_LEFT", "indices": [idx], "allow_cross": False}
        return {"skill": "TURN", "indices": [idx], "allow_cross": False}
    return {"skill": "NAV", "indices": [idx], "allow_cross": False}


def write_door_log(record: dict, path: str) -> None:
    """Append one transition record (jsonl); silently ignore I/O errors."""
    if not path:
        return
    try:
        d = os.path.dirname(os.path.abspath(path))
        if d:
            os.makedirs(d, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass
