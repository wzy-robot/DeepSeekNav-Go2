"""Local goal-search policy: move-first exploration, small-angle observation,
local recovery after loss.  System-added logic on top of LightNav-0.5 (which
natively follows the instruction and reports target visibility via opos).

Priority (per design review):
  1. target seen/locked      -> NORMAL (model-led tracking/approach)
  2. locked target lost      -> REOBSERVE hold, then LOCAL rotate/step near the
                                last trusted target bearing (identity kept)
  3. no target, path open    -> model-led movement; when the model stalls,
                                bounded local MOVE steps (search_move_m budget)
  4. no target, path blocked -> small-angle ROTATE observation (search_rot_deg)
  5. budgets exhausted       -> exhausted=True -> slow-brain replan

All actions are bounded in distance/time; every resulting trajectory still goes
through the existing tracker + depth/lidar safety gates in compute_tick.
"""

from __future__ import annotations

import math

NORMAL = "NORMAL"
MOVE = "MOVE"
ROTATE = "ROTATE"
REOBSERVE = "REOBSERVE"
TEMPORARY_LOSS = "TEMPORARY_LOSS"
MEMORY_APPROACH = "MEMORY_APPROACH"
# continuous, intent-driven sweep (ROTATE_AND_OBSERVE): chained segments, no
# fixed total angle, interrupted by target re-acquisition, bounded by deadline
SPIN = "SPIN"


class TargetSearchPolicy:
    def __init__(self, settings) -> None:
        s = settings
        self.rot_rad = float(getattr(s, "search_rot_deg", 20.0)) * math.pi / 180.0
        self.rotate_w = float(getattr(s, "search_rotate_w", 0.25))
        self.move_m = float(getattr(s, "search_move_m", 0.4))
        self.vmax = float(getattr(s, "search_vmax", 0.15))
        self.max_moves = int(getattr(s, "search_max_moves", 8))
        self.total_s = float(getattr(s, "search_total_s", 60.0))
        self.reobserve_s = float(getattr(s, "search_reobserve_sec", 3.0))
        self.local_budget_m = float(getattr(s, "local_search_budget_m", 0.5))
        # measured LightNav-0.5 latency (~2-7 s/chunk) makes a 0.4 m MOVE step
        # outlive its schedule; without a cap the policy can freeze in MOVE.
        self.mode = NORMAL
        self.action_timeout_s = float(getattr(s, "search_action_timeout_s", 8.0))
        self.action_started_at = None
        self.spin_step = float(getattr(s, "search_spin_step_deg", 30.0)) * math.pi / 180.0
        self.spin_timeout_s = float(getattr(s, "search_spin_timeout_s", 24.0))
        self.spin_until = None
        self.spun_total = 0.0
        self.started_at = None
        self.moves = 0
        self.rot_idx = 0
        self.rot_dir = 1
        self.rot_start_yaw = None
        self.rot_done_yaw = None
        self.move_start_xy = None
        self.move_dist = 0.0
        self.local_spent_m = 0.0
        self.local_rots = 0
        self.exhausted = False
        self.idle_since = None
        self.lost_since = None
        self.reobserve_since = None
        # Target Memory Lock: target identity survives a visual dropout.  A
        # valid spatial memory authorises bounded MEMORY_APPROACH; only when
        # it is absent does the policy use the short TEMPORARY_LOSS hold and
        # local recovery cycles.  Clearing memory is owned by the engine.
        self.temp_loss_s = float(getattr(s, "target_temp_loss_sec", self.reobserve_s))
        self.memory_control_max_s = float(getattr(s, "target_memory_control_max_s", 60.0))
        self.recovery_cycles = 0
        self.recovery_max = int(getattr(s, "target_recovery_max_cycles", 3))
        self.temporal_loss = False

    def reset(self) -> None:
        self.mode = NORMAL
        self.action_started_at = None
        self.spin_until = None
        self.spun_total = 0.0
        self.started_at = None
        self.moves = 0
        self.rot_idx = 0
        self.rot_dir = 1
        self.rot_start_yaw = None
        self.rot_done_yaw = None
        self.move_start_xy = None
        self.move_dist = 0.0
        self.local_spent_m = 0.0
        self.local_rots = 0
        self.exhausted = False
        self.idle_since = None
        self.lost_since = None
        self.reobserve_since = None
        self.recovery_cycles = 0
        self.temporal_loss = False

    # ------------------------------------------------------------ helpers
    def _budget_left(self, now: float) -> bool:
        if self.exhausted:
            return False
        if self.started_at is not None and now - self.started_at >= self.total_s:
            self.exhausted = True
            return False
        return True

    def _start_rotate(self, now: float, odom_yaw: float, dir_hint: int) -> dict:
        self.rot_idx += 1
        self.mode = ROTATE
        self.action_started_at = now
        self.rot_dir = dir_hint if dir_hint else (-self.rot_dir if self.rot_idx > 1 else 1)
        self.rot_start_yaw = float(odom_yaw)
        self.rot_done_yaw = self.rot_start_yaw + self.rot_dir * self.rot_rad
        return {"mode": ROTATE, "rot_yaw": self.rot_done_yaw,
                "rotate_w": self.rotate_w, "exhausted": False}

    def _start_move(self, now: float, pose, local: bool) -> dict:
        self.moves += 1
        self.mode = MOVE
        self.action_started_at = now
        self.move_start_xy = (pose.x, pose.y)
        self.move_dist = self.move_m if not local else min(self.move_m, self.local_budget_m)
        if local:
            self.local_spent_m += self.move_dist
        return {"mode": MOVE, "move_dist": self.move_dist,
                "vmax": self.vmax, "exhausted": False}

    def rotate_reached(self, odom_yaw: float) -> bool:
        if self.rot_done_yaw is None:
            return True
        err = odom_yaw - self.rot_done_yaw
        err = math.atan2(math.sin(err), math.cos(err))
        return abs(err) <= 0.08

    def move_reached(self, pose) -> bool:
        if self.move_start_xy is None:
            return True
        d = math.hypot(pose.x - self.move_start_xy[0], pose.y - self.move_start_xy[1])
        return d >= self.move_dist - 0.05

    def finish_action(self, clear_lost: bool = True) -> None:
        self.mode = NORMAL
        self.idle_since = None
        self.spin_until = None
        if clear_lost:
            self.lost_since = None
            self.recovery_cycles = 0
            self.temporal_loss = False
        self.rot_done_yaw = None
        self.move_start_xy = None

    def start_spin(self, now: float, odom_yaw: float, dir_hint: int) -> dict:
        """Begin the continuous sweep: one segment of spin_step radians.
        No total angle is fixed: segments chain while the deadline allows and
        the target stays un-sighted."""
        self.mode = SPIN
        self.rot_dir = dir_hint if dir_hint else 1
        self.rot_start_yaw = float(odom_yaw)
        self.rot_done_yaw = self.rot_start_yaw + self.rot_dir * self.spin_step
        self.action_started_at = now
        self.spin_until = now + self.spin_timeout_s
        self.spun_total = 0.0
        return {"mode": SPIN, "rot_yaw": self.rot_done_yaw,
                 "rotate_w": self.rotate_w, "exhausted": False}

    # ------------------------------------------------------------ main
    def update(self, now: float, *, subtask_type: str, target_seen: bool,
               locked: bool, model_stop: bool, traj_stalled: bool,
               forward_blocked: bool, odom_yaw: float, pose,
               rot_dir_hint: int = 0, identity_locked: bool | None = None,
               temp_target_loss: bool = False,
               memory_valid: bool = False,
               memory_age_s: float | None = None,
               memory_distance_m: float | None = None,
               memory_stop_reached: bool = False) -> dict:
        """Advance the search state; returns action dict for the engine."""
        identity_locked = locked if identity_locked is None else bool(identity_locked)
        temp_target_loss = bool(temp_target_loss)
        self.temporal_loss = bool(temp_target_loss and identity_locked and not target_seen)
        out = {"mode": self.mode, "rot_yaw": None, "move_dist": None,
               "rotate_w": self.rotate_w, "vmax": self.vmax,
               "exhausted": self.exhausted}
        if self.started_at is None:
            self.started_at = now
        # central time cap: a MOVE/ROTATE action that cannot finish (deadband
        # ramp, expired local snapshot) must not park the policy forever
        if (self.mode in (ROTATE, MOVE) and self.action_started_at is not None
                and now - self.action_started_at > self.action_timeout_s):
            self.finish_action(clear_lost=False)
            out["mode"] = self.mode
        # --- continuous sweep (ROTATE_AND_OBSERVE intent) -------------------
        if self.mode == SPIN:
            if target_seen:
                # re-acquired: sweep stops instantly (interrupt, not
                # completion); normal handling takes over below
                self.finish_action(clear_lost=True)
                out["mode"] = self.mode
            elif self.spin_until is None:
                self.finish_action(clear_lost=False)
                out["mode"] = NORMAL
                return out
            elif now > self.spin_until:
                self.finish_action(clear_lost=False)
                out["mode"] = self.mode
                out["sweep_timeout"] = True
            else:
                if self.rotate_reached(odom_yaw):
                    # chain the next segment: no fixed total, deadline-bound
                    self.spun_total += abs(self.spin_step)
                    self.rot_start_yaw = float(odom_yaw)
                    self.rot_done_yaw = (self.rot_start_yaw
                                         + self.rot_dir * self.spin_step)
                out["mode"] = SPIN
                out["rot_yaw"] = self.rot_done_yaw
                out["rotate_w"] = self.rotate_w
                return out
        # 1) target visible: tracking always wins
        if target_seen:
            self.finish_action()
            out["mode"] = NORMAL
            return out
        # 2) locked target lost: local recovery, never global re-search
        if identity_locked:
            if self.lost_since is None:
                self.lost_since = now
            lost_for = now - self.lost_since
            age_is_fresh = (memory_age_s is None
                            or float(memory_age_s) <= self.memory_control_max_s)
            if (memory_valid and age_is_fresh
                    and memory_distance_m is not None):
                self.mode = MEMORY_APPROACH
                out["mode"] = MEMORY_APPROACH
                out["memory_age_s"] = (None if memory_age_s is None
                                         else round(float(memory_age_s), 3))
                out["memory_distance_m"] = round(float(memory_distance_m), 3)
                out["memory_stop_reached"] = bool(memory_stop_reached)
                return out
            if not temp_target_loss and lost_for < self.reobserve_s:
                self.mode = REOBSERVE        # legacy caller: hold and keep feeding frames
                out["mode"] = REOBSERVE
                return out
            if temp_target_loss and lost_for < self.temp_loss_s:
                # No usable spatial memory: hold only for the configured
                # observation window.  This is not a global search state.
                self.mode = TEMPORARY_LOSS
                out["mode"] = TEMPORARY_LOSS
                return out
            if not self._budget_left(now):
                self.exhausted = True
                out["exhausted"] = True
                out["mode"] = NORMAL
                return out
            if self.mode in (ROTATE, MOVE):
                out["mode"] = self.mode
                return out
            if self.recovery_cycles >= self.recovery_max:
                self.exhausted = True
                out["exhausted"] = True
                out["mode"] = NORMAL
                return out
            if self.recovery_cycles == 0:
                out["recovery_required"] = True
            if self.local_rots < 2:
                self.local_rots += 1
                self.recovery_cycles += 1
                out.update(self._start_rotate(now, odom_yaw, rot_dir_hint))
                return out
            if self.local_spent_m < self.local_budget_m:
                self.recovery_cycles += 1
                out.update(self._start_move(now, pose, local=True))
                return out
            self.exhausted = True
            out["exhausted"] = True
            out["mode"] = NORMAL
            return out
            out["mode"] = self.mode
            return out
        # 3/4) no target at all: model-led movement first, local move on stall
        if self.mode in (MOVE, ROTATE):
            out["mode"] = self.mode
            return out
        if model_stop or traj_stalled:
            if self.idle_since is None:
                self.idle_since = now
                out["mode"] = NORMAL
                return out
            if now - self.idle_since < 0.8:
                out["mode"] = NORMAL
                return out
            self.idle_since = None
            if not self._budget_left(now):
                out["exhausted"] = True
                out["mode"] = NORMAL
                return out
            if subtask_type == "HOLD_AND_OBSERVE":
                out["mode"] = REOBSERVE     # stand still, keep observing
                return out
            if subtask_type == "ROTATE_AND_OBSERVE":
                # continuous sweep: no fixed total angle, deadline-bounded,
                # interrupted the moment the target re-appears
                out.update(self.start_spin(now, odom_yaw, rot_dir_hint))
                return out
            if forward_blocked:
                out.update(self._start_rotate(now, odom_yaw, rot_dir_hint))
                return out
            if self.moves < self.max_moves:
                out.update(self._start_move(now, pose, local=False))
                return out
            out.update(self._start_rotate(now, odom_yaw, rot_dir_hint))
            return out
        self.idle_since = None
        out["mode"] = NORMAL
        return out
