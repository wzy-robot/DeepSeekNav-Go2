"""Pure-python navigation engine: slow-brain subtasks + fast-brain (NX direct API) ticks.

Layer split (per user architecture):

* SLOW brain (``SlowBrain``): splits the natural-language task into COARSE
  subtasks (e.g. 走出办公室门 -> 进入走廊右转 -> 进入右手边第一个门) and keeps the
  semantic topological memory (place nodes + connection edges).  It produces no
  waypoints and never calls the multimodal API; on the NX its subtask plan can
  come from the desktop WorkBuddy output (``planner_plan_path``) or the built-in
  rule splitter.
* FAST brain (this engine + ``LocalTracker``): sees the current + past RGB
  frames, calls the company multimodal API directly from the NX (thinking
  disabled) and plans local navigation points for the CURRENT MOMENT of only
  the current subtask: each reply carries 5-10 cumulative waypoints.  Normally
  only the first (row 0) is executed; once it is reached the engine immediately
  requests the next batch, and the remaining 5-10 rows are backup targets that
  the tracker keeps executing one by one if the next reply is slow/stalled.
  When the reply reports the current subtask completed, the engine hands the
  result back to the slow brain, which records the semantic connection and then
  the engine moves on to the next subtask.

No ROS imports here: the NX node wraps this engine with rclpy subscriptions and
publishers, and tests drive it with fake sensors/API.
"""

from __future__ import annotations

import json
import math
import os
import hashlib
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace

from .frames import Frame, FrameBuffer, OdomHistory
from .geometry import TimedPose, project_body_to_odom, project_odom_to_body, wrap_angle
from .door_state import (
    ACTIVE_MOTION_STATES,
    APPROACH as DOOR_APPROACH,
    APPROACHED as DOOR_APPROACHED,
    CLEARING as DOOR_CLEARING,
    CROSSING as DOOR_CROSSING,
    FAILED as DOOR_FAILED,
    HOLD as DOOR_HOLD,
    IDLE as DOOR_IDLE,
    PASSED as DOOR_PASSED,
    SEARCH as DOOR_SEARCH,
    ALIGN as DOOR_ALIGN,
    DoorTraversalStateMachine,
    plan_skill_for,
    write_door_log,
)
from .geometry import TimedPose as _TimedPose
from .geometry import project_body_to_odom as _project_body_to_odom
from .target_memory import TargetMemory
from .turn_control import MeasuredTurn, turn_angle_rad


def _as_timed_pose(value):
    if value is None:
        return None
    try:
        return _TimedPose(int(value.stamp_ns), float(value.x),
                           float(value.y), float(value.yaw))
    except (AttributeError, TypeError, ValueError):
        return None


def _clamp01(value) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0

from .protocol import build_messages, is_posture_action, parse_api_content
from .scene import SceneTracker
from .settings import Settings
from .slow_brain import FilePlanner, SlowBrain, TopoMemory, classify_subtask, completion_text_evidence
from .tracker import (
    LocalTracker,
    TrackPoint,
    TrajectoryBuffer,
    TrajectorySnapshot,
    is_pivot_waypoints,
    needs_new_prediction,
    time_to_trajectory_end,
)


# Slow-brain subtask types that share the search-phase completion semantics
# (identity locked -> COMPLETED): the intent vocabulary of the vision-feedback
# architecture plus the legacy EXPLORE/CONFIRM_TARGET pair.
SEARCH_INTENT_TYPES = ("EXPLORE", "CONFIRM_TARGET", "ROTATE_AND_OBSERVE",
                       "MOVE_AND_OBSERVE", "MOVE_AND_ROTATE",
                       "HOLD_AND_OBSERVE")

# Event-driven slow-brain calls.  Normal LightNav/execution control never
# appends TASK_PLAN-style events; these types are the only allowed triggers.
SLOW_EVENT_TARGET_CANDIDATE = "TARGET_CANDIDATE"
SLOW_EVENT_TARGET_DETECT = "TARGET_DETECT"
SLOW_EVENT_TARGET_RECOVERY = "TARGET_RECOVERY_REQUIRED"
SLOW_EVENT_TARGET_AMBIGUOUS = "TARGET_AMBIGUOUS"
SLOW_EVENT_APPROACH_FAILED = "APPROACH_FAILED"
SLOW_EVENT_ARRIVAL_CANDIDATE = "ARRIVAL_CANDIDATE"


@dataclass
class SlowEvent:
    """A single, deduplicated event for the event-driven DeepSeek slow brain."""
    event_id: str
    event_type: str
    dedupe_key: str
    created_mono: float
    created_state_version: int
    mission_id: str
    subtask_index: int
    frame_id: int = 0
    payload: dict = field(default_factory=dict)
    status: str = "PENDING"
    started_mono: float | None = None
    completed_mono: float | None = None
    decision: dict | None = None

    def to_dict(self) -> dict:
        return {"event_id": self.event_id, "event_type": self.event_type,
                  "dedupe_key": self.dedupe_key, "status": self.status,
                  "created_mono": self.created_mono, "mission_id": self.mission_id,
                  "subtask_index": self.subtask_index, "frame_id": self.frame_id,
                  "started_mono": self.started_mono,
                  "completed_mono": self.completed_mono,
                  "decision": self.decision}



class NavEngine:
    def __init__(self, settings: Settings, api, tracker: LocalTracker | None = None,
                 clock=None, slow_brain: SlowBrain | None = None) -> None:
        self.s = settings
        self.api = api
        self._clock = clock or time.monotonic
        self.frames = FrameBuffer(settings.history_frames, settings.frame_stride)
        self.odom = OdomHistory()
        # explore mode rescales LightNav rows (0.1 s model spacing) to Go2 wall
        # time via lightnav_chunk_dt_s; legacy keeps the DeepSeek dt.
        _row_dt = (float(getattr(settings, "lightnav_chunk_dt_s", 0.4))
                   if str(getattr(settings, "nav_mode", "legacy")) == "explore"
                   else settings.waypoint_dt_s)
        self.trajectories = TrajectoryBuffer(_row_dt, settings.horizon,
                                             settings.trajectory_stale_s)
        self.tracker = tracker or LocalTracker(settings)

        if slow_brain is None:
            planner = FilePlanner(getattr(settings, "planner_plan_path", "") or "")
            memory = TopoMemory(getattr(settings, "topo_memory_path", "") or "")
            slow_brain = SlowBrain(memory=memory, planner=planner if planner.path else None)
        self.slow = slow_brain

        self.state = ("IDLE", "")            # (state, error): IDLE | RUNNING | TASK_DONE
        self.task_instruction = ""           # whole user task
        self.instruction = ""                # current subtask text (what fast brain executes)
        self.subtask_index = 0
        self.subtask_total = 0
        self._explicit_turn = None
        self.subtask_start_xy: tuple[float, float] | None = None
        self._route_trace: list[dict] = []
        self._route_replay: dict | None = None
        self.episode = 0
        self.seq = 0
        self.inflight = False
        self.last_infer_mono = 0.0
        self.last_infer_s = 0.0              # ROS-time of capture used
        self.last_error = ""
        self.last_latency_ms = 0.0
        self.last_infer_result = ""
        self.last_completion: dict | None = None
        self.pending_advance = False         # reply completed a subtask; next batch is for the next subtask

        # freshness inputs (filled by node callbacks)
        self.rgb_age_at = None               # (mono, stamp_ns)
        self.depth_age_at = None
        self.odom_age_at = None
        self.odom_twist = (0.0, 0.0)         # vx, wz from /odom twist
        self.odom_pose: TimedPose | None = None

        # scene evidence (radar + depth) for the staged exit subtask
        self.scene = SceneTracker(settings)
        self._no_scene_since: float | None = None
        self._exit_stage_started_mono: float = 0.0
        self.scene_driven_completions = 0

        # ---- local door traversal skill (PASS_DOOR) + mission bookkeeping ----
        self.mission_id = ""
        self._mission_counter = 0
        self.state_version = 0
        self.current_skill = "NAV"
        self.skill_indices: list[int] = []
        self.door_sm: DoorTraversalStateMachine | None = None
        self.door_log_records: list[dict] = []
        self.door_pass_count = 0
        self.door_approach_count = 0
        self.door_pass_events: list[dict] = []
        self.door_local_snap: TrajectorySnapshot | None = None
        self.door_local_snap_mono = 0.0
        self._door_obs_pending: list = []
        self._door_lidar_valid: tuple[float, bool] | None = None
        self._door_depth_valid: tuple[float, bool] | None = None
        self._door_lidar_metrics: dict | None = None
        self._door_depth_metrics: dict | None = None
        self._door_last_logged_state = "IDLE"
        self._door_event_consumed = False
        self.stale_replies = 0
        self.last_llm_done = False
        self.last_request_ctx: dict | None = None
        self.camera_intrinsics = None
        self._visual_door = None
        self.door_last_snap: dict | None = None

        # ---- architecture mode: explore = LLM slow brain + LightNav fast brain
        self.nav_mode = str(getattr(settings, "nav_mode", "legacy"))
        self.planner = None
        self.fast = None
        self._pending_plan: str | None = None
        self._feed_mono = 0.0
        self._fed_stamp_ns = 0
        self.last_chunk_error = ""
        self._last_chunk = None
        self._last_chunk_pair = None        # RGB-D pair captured with _last_chunk
        self._last_chunk_rgb_stamp = 0
        self._lock_seq = None
        self._last_in_tol_px = None
        # distance samples: (mono, rgb_stamp, depth_stamp, metres)
        self._dist_hist: list[tuple[float, int, int, float]] = []
        # Target Memory Lock state.  Identity and visual tracking are separate:
        # identity_locked is persistent for the mission; visual_tracking is
        # True only for a fresh, reliable, associated observation.
        self.target_memory = TargetMemory()
        self._lock_candidate_px: tuple[float, float] | None = None
        self._lock_candidate_frame = (0, 0)
        self._lock_outlier_count = 0
        self._visual_tracking = False
        self._last_chunk_capture_pose: TimedPose | None = None
        # Event-driven DeepSeek collaboration: the local state machine owns
        # normal APPROACH; only the events above can queue a slow-brain call.
        self._target_candidate: dict | None = None
        self._slow_events: list[SlowEvent] = []
        self._slow_events_completed: set[str] = set()
        self._slow_event_audit: list[dict] = []
        self._slow_event_rate: list[float] = []
        self._slow_event_seq = 0
        self._slow_task = None
        self._last_target_detect_mono = -1e9
        self._state_lock = threading.Lock()  # target state shared with the 20 Hz tick
        self._vis_last_seen_mono = None
        self._vis_lost_mono = None
        self._vis_last_rgb_stamp = 0
        self._vis_state = "LOST"        # event-based: updated per NEW chunk only
        self.arrived_latched = False
        self._arrive_close_since = None
        self._arrive_started_mono = None
        self._arrive_timeouts = 0
        # Posture action handshake with the ROS node (/sit service): the
        # scheduler requests it, the node executes it and calls
        # notify_action_done(); the final subtask never goes to LightNav.
        self.pending_action = ""
        self._action_done = False
        self._lock_position_clipped = False
        # Frozen odom XY of the locked target for the final straight approach
        # (set once within target_terminal_approach_m; cleared per mission).
        self._terminal_anchor_xy: tuple[float, float] | None = None
        self._action_mode = "NORMAL"
        # search-interrupt stamp: model replies whose REQUEST predates an
        # interrupt (target re-acquired / search cancelled) are visual events
        # from the past: they must never resume motion or touch the lock
        self._interrupt_mono: float | None = None
        self._prev_policy_mode = "NORMAL"
        self.last_depth_state = ""
        self.chain_log_path = ""
        self._chain_run_id = ""
        self.policy = None
        self.locked_opos_px = None
        self._lock_frame = (0, 0)
        self._lock_tol_px = 40.0
        self._lock_streak = 0
        self.depth_ref = None
        self.depth_stamp_ns = 0
        self._depth_hist = deque(maxlen=16)  # bounded (stamp_ns, depth) for RGB-D pairing
        self._search_snap = None
        if self.nav_mode == "explore":
            from .lightnav_adapter import LightNavFastBrain
            from .slow_brain_llm import LLMSlowBrain
            from .search_policy import TargetSearchPolicy
            self.planner = LLMSlowBrain(
                api, settings,
                llm_log_path=str(getattr(settings, "llm_log_path", "") or ""))
            self.fast = LightNavFastBrain(settings)
            self.policy = TargetSearchPolicy(settings)
            self.state = ("PLANNING", "")

    # ------------------------------------------------------------------ inputs
    def set_instruction(self, text: str, mission_id: str | None = None,
                        force_new: bool = False) -> bool:
        """Start / replace / cancel a mission (idempotent for repeats).

        Repeating the SAME instruction for an active mission is a no-op: it must
        not reset episode / door state / progress (the trial_0943 republish bug
        bumped the episode up to 144 and repeatedly wiped the task history).
        A new task needs different text, an explicit new ``mission_id`` or
        ``force_new=True`` (restart).  Empty text cancels.
        """
        text = (text or "").strip()
        if not text:
            self.task_instruction = ""
            self.instruction = ""
            self.state = ("IDLE", "")
            self.mission_id = ""
            self.current_skill = "NAV"
            self.skill_indices = []
            self.trajectories.clear()
            self.tracker.reset()
            self.slow.reset()
            if self.door_sm is not None:
                self.door_sm.stop()
            self.door_local_snap = None
            self.subtask_total = 0
            self.subtask_index = 0
            self._no_scene_since = None
            self._exit_stage_started_mono = 0.0
            self._pending_plan = None
            self._last_chunk = None
            self._last_chunk_pair = None
            self._fed_stamp_ns = 0
            self._reset_identity()
            self.arrived_latched = False
            self._arrive_timeouts = 0
            self._arrive_started_mono = None
            self._arrive_close_since = None
            self.pending_action = ""
            self._action_done = False
            if self.fast is not None:
                self.fast.close()
            self.state_version += 1
            return True
        if not force_new and self.state[0] in ("RUNNING", "TASK_DONE"):
            if mission_id is not None:
                if mission_id == self.mission_id and text == self.task_instruction:
                    return False      # duplicate request of the same mission
            elif self.task_instruction == text:
                return False          # identical text while the mission is active
        self.task_instruction = text
        self._mission_counter += 1
        if mission_id:
            self.mission_id = str(mission_id)
        else:
            import hashlib
            h = hashlib.md5(text.encode("utf-8")).hexdigest()[:6]
            self.mission_id = f"m{self._mission_counter}-{h}"
        self.episode = self.trajectories.new_episode()
        self.frames.reset()
        self.seq = 0
        self.inflight = False
        self.last_completion = None
        self.pending_advance = False
        self.last_error = ""
        self.state = ("RUNNING", "")
        self.trajectories.clear()
        self.tracker.reset()
        self.state_version += 1
        self.current_skill = "NAV"
        self.skill_indices = []
        if self.nav_mode == "explore":
            # LLM slow brain plans asynchronously (event-driven); the fast brain
            # is LightNav, not the DeepSeek waypoint API.  Door skill stays off.
            self._pending_plan = text
            self.state = ("PLANNING", "")
            self.instruction = ""
            self.subtask_index = 0
            self.subtask_total = 0
            self._last_chunk = None
            self._last_chunk_pair = None
            self._reset_identity()
            self.arrived_latched = False
            self._arrive_timeouts = 0
            self._arrive_started_mono = None
            self._arrive_close_since = None
            self.pending_action = ""
            self._action_done = False
            if self.fast is not None:
                self.fast.close()
            return True
        self._door_obs_pending = []
        self._door_lidar_valid = None
        self._door_depth_valid = None
        self._door_lidar_metrics = None
        self._door_depth_metrics = None
        self._door_last_logged_state = "IDLE"
        self._door_event_consumed = False
        self._local_completion_consumed = None
        self.door_local_snap = None
        self.door_log_records = []
        self.door_pass_events = []
        if self.door_sm is not None:
            self.door_sm.stop()
        self.door_sm = DoorTraversalStateMachine(self.s) if bool(getattr(self.s, "door_enabled", False)) else None
        # ---- slow brain: coarse subtask plan + start node in topology memory
        self._route_replay = (self.slow.memory.route_for(text)
                              if bool(getattr(self.s, "route_memory_enabled", True))
                              and hasattr(self.slow, "memory") else None)
        if self._route_replay:
            self._chain_event("route_memory_loaded", points=len(self._route_replay.get("waypoints", [])), target=text)
        plan = self.slow.start_instruction(text, start_pose=self.odom_pose,
                                           timestamp_s=self._est_ros_time())
        self.subtask_total = len(plan.subtasks)
        self.subtask_index = 0
        self._no_scene_since = None
        self._exit_stage_started_mono = 0.0
        self._apply_subtask(plan.subtasks[0].text if plan.subtasks else text)
        return True

    def _is_sit_subtask(self, sub) -> bool:
        if sub is None:
            return False
        stype = str(getattr(sub, "type", "") or "").upper()
        instr = str(getattr(sub, "instruction", "") or "")
        return stype == "SIT" or (stype == "NAV" and is_posture_action(instr))

    def notify_action_done(self, action: str = "sit") -> None:
        """Called by the ROS node after /robot/sit succeeded."""
        if action == self.pending_action:
            self._action_done = True

    def _apply_subtask(self, subtask_text: str) -> None:
        """Switch the fast brain to a new current subtask (fresh prediction)."""
        self._explicit_turn = None
        self._visual_door = None
        self.instruction = subtask_text
        self.target_memory.target_description = subtask_text
        cur = self.planner.current if self.planner is not None else None
        if self._is_sit_subtask(cur):
            self.pending_action = "sit"
            self._action_done = False
            self.trajectories.clear()
            self._search_snap = None
            self._last_chunk = None
            self._last_chunk_pair = None
        else:
            self.pending_action = ""
            self._action_done = False
        self.subtask_start_xy = (
            (self.odom_pose.x, self.odom_pose.y) if self.odom_pose is not None else None
        )
        self._route_trace = []
        self.trajectories.clear()       # force should_infer -> True for the new subtask
        self.tracker.reset()
        self.inflight = False
        self.pending_advance = False
        self._arrive_started_mono = None   # fresh ARRIVE evidence window
        # clock used for the "no scene metrics at all" fallback window
        self._exit_stage_started_mono = float(self._clock())
        self.state_version += 1
        self._door_event_consumed = False
        self.door_local_snap = None
        prev_skill = self.current_skill
        self._update_skill_for_current_subtask(prev_skill)

    # ------------------------------------------------- explore mode loop
    async def plan_now(self) -> None:
        """Consume the pending instruction: one event-driven LLM planning call."""
        if self.planner is None or self._pending_plan is None:
            return
        text = self._pending_plan
        self._pending_plan = None
        jpeg = None
        if bool(getattr(self.s, "slowbrain_vision", False)):
            frame = self.frames.latest()
            jpeg = frame.jpeg_b64 if frame is not None else None
        self._slow_event_rate.append(self._clock())
        plan_event = SlowEvent(
            event_id=f"{self.mission_id}:TASK_PLAN:{self._slow_event_seq}",
            event_type="TASK_PLAN", dedupe_key="task_plan",
            created_mono=self._clock(), created_state_version=self.state_version,
            mission_id=self.mission_id, subtask_index=0,
            frame_id=int((self.frames.latest().stamp_ns if self.frames.latest() is not None else 0)),
            status="RUNNING", started_mono=self._clock(),
            payload={"target_memory_action": "RESET"},
        )
        self._slow_event_seq += 1
        self._slow_event_audit.append(plan_event.to_dict())
        # Keep the legacy/status topology memory scoped to this mission too, so
        # old target names never leak into status or route persistence.
        if hasattr(self.slow, "memory"):
            self.slow.memory.reset()
            self.slow.memory.scope_to_mission(self.mission_id)
        plan = await self.planner.start_task(text, jpeg, mission_id=self.mission_id)
        plan_event.status = "COMPLETED"
        plan_event.completed_mono = self._clock()
        plan_event.decision = {"decision": "PLAN", "subtasks": plan.count,
                                "source": plan.source}
        self._record_slow_event(plan_event)
        self.subtask_index = 0
        self.subtask_total = plan.count
        self.instruction = plan.subtasks[0].instruction if plan.subtasks else text
        self.state = ("RUNNING", "")
        self.state_version += 1
        self._apply_subtask(self.instruction)
        self._chain_run_id = f"{self.mission_id}-e{self.episode}"
        self.target_memory.target_name = self.task_instruction
        self.target_memory.target_description = self.instruction
        self._chain_event("plan_ready", source=plan.source, goal=plan.goal,
                          subtasks=[s.to_dict() for s in plan.subtasks])

    def _chain_event(self, kind: str, **fields) -> None:
        """Per-run control-chain audit log (jsonl); never contains secrets."""
        path = (getattr(self, "chain_log_path", "") or "").strip()
        if not path:
            return
        rec = {"t": round(self._clock(), 3), "run": self._chain_run_id,
               "kind": kind, "mission": self.mission_id, "episode": self.episode,
               "subtask_index": self.subtask_index}
        rec.update(fields)
        try:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _should_infer_explore(self, now: float, force: bool = False) -> bool:
        if self.state[0] != "RUNNING" or self.fast is None or not self.fast.connected:
            return False
        if self.planner is None or self.planner.current is None:
            return False
        if now - self.last_infer_mono < float(self.s.infer_min_interval_s):
            return False
        if not self.frames.latest() or self.odom.latest() is None:
            return False
        if force:
            return True              # re-observe hold: keep querying the model
        snap = self.trajectories.current
        if snap is None:
            return True
        if snap.stop or time_to_trajectory_end(snap, self._est_ros_time()) <= 0.05:
            return True
        return False

    def _explicit_turn_state(self, now: float):
        """Return odometry-anchored turn state; model rows never drive this skill."""
        sub = self.planner.current if self.planner is not None else None
        if self.nav_mode != "explore" or sub is None or sub.type not in ("TURN_LEFT", "TURN_RIGHT"):
            return None
        pose = self.odom_pose
        if (pose is None or self.odom_age_at is None
                or now - self.odom_age_at[0] > self.s.odom_stale_s):
            return None
        if self._explicit_turn is None:
            self._explicit_turn = MeasuredTurn(
                1 if sub.type == "TURN_LEFT" else -1,
                turn_angle_rad(sub.instruction, float(getattr(self.s, "search_rot_deg", 20.0))),
                pose.stamp_ns, pose.yaw)
            self.trajectories.clear()
            self._search_snap = None
            self.tracker.reset()
        self._explicit_turn.update(pose.stamp_ns, pose.yaw)
        return self._explicit_turn

    async def poll_explore(self, now: float) -> None:
        """Scheduler entry: plan -> feed frames at checkpoint rate -> infer chunks."""
        if self.planner is None:
            return
        if self._pending_plan is not None:
            await self.plan_now()
            return
        if self.state[0] != "RUNNING" or self.fast is None:
            return
        sub = self.planner.current
        if sub is not None and self._is_sit_subtask(sub):
            # Posture action (趴下/坐下): the ROS node drives /robot/sit; the
            # fast brain must never navigate it (no <rotl>/<rotr> wobble).
            if self.pending_action != "sit":
                self.pending_action = "sit"
                self._action_done = False
            if self._action_done:
                self._complete_subtask(sub, None, "posture_action_done")
            return
        # Target perception is independent from LightNav's action service.
        # Continue DeepSeek detection while LightNav is reconnecting.
        fast_ready = self.fast.connected or self.fast.connect()
        frame = self.frames.latest()
        feed_hz = max(0.5, float(getattr(self.s, "lightnav_feed_hz", 10.0)))
        # Only NEW camera frames enter the checkpoint's frame buffer: repeating
        # the same frame at feed_hz would inflate the SlowFast history with
        # duplicates when the camera is slower than the feed rate.
        if (fast_ready and frame is not None and frame.stamp_ns != self._fed_stamp_ns
                and now - self._feed_mono >= 1.0 / feed_hz):
            self._fed_stamp_ns = frame.stamp_ns
            self._feed_mono = now
            self.fast.feed_frame(frame.jpeg_b64)
        if frame is not None and self.planner.current is not None:
            self._maybe_queue_target_detection(now, frame)
        # DeepSeek planning/perception runs as a background asyncio task. Its
        # multi-second API latency must not serialize LightNav chunk requests.
        await self._process_slow_events(now)
        sub = self.planner.current
        if sub is not None and sub.type in ("TURN_LEFT", "TURN_RIGHT"):
            turn = self._explicit_turn_state(now)
            if turn is not None and turn.update(self.odom_pose.stamp_ns, self.odom_pose.yaw):
                self._complete_subtask(sub, None, "measured_turn_angle_reached")
            return
        if not fast_ready:
            return
        if self.arrived_latched:
            return                      # mission ended on arrival: no new motion
        ch = self._last_chunk
        sub = self.planner.current
        if sub is None:
            return
        if await self._check_arrival(now, sub):
            return                      # arrival latched / timed out: motion cleared
        if self.policy is not None:
            if ch is not None and ch.subtask_id == self.subtask_index + 1:
                if self.target_memory.confirmation_source != "DEEPSEEK_BBOX":
                    self._update_identity_lock(ch, self._last_chunk_pair,
                                                self._last_chunk_rgb_stamp,
                                                self._last_chunk_capture_pose)
                # Visual re-acquisition INTERRUPTS search: retract the search
                # action, drop the search snapshot and every row that predates
                # the sighting; the fresh chunk that carried the sighting was
                # already lock-processed, the next inference (snap None) moves
                # with rows aimed at the target as last seen.
                if (self._target_visibility(now) == "TRACKING"
                        and self._action_mode in ("MOVE", "ROTATE", "SPIN",
                                                  "REOBSERVE",
                                                  "TEMPORARY_LOSS")):
                    self._interrupt_mono = now
                    self._chain_event("target_reacquired",
                                      action_mode=self._action_mode,
                                      lock_streak=self._lock_streak)
                    self._search_snap = None
                    self.trajectories.clear()
                    self.tracker.reset()
                    if self.policy is not None:
                        self.policy.finish_action(clear_lost=True)
                    self._action_mode = "NORMAL"
            # Movement gating is observation-based (P1-4): a fresh in-tolerance
            # sighting authorises tracking immediately; the multi-frame streak
            # requirement gates COMPLETION, not motion.  Model visibility
            # flicker (point/blank alternation) must not park the robot.
            vis = self._target_visibility(now)
            seen = vis == "TRACKING"
            identity_locked = self._identity_locked()
            locked = self.locked_opos_px is not None
            if self.odom_pose is not None:
                if self.policy.mode == "ROTATE" and self.policy.rotate_reached(self.odom_pose.yaw):
                    self.policy.finish_action(clear_lost=False)
                elif self.policy.mode == "MOVE" and self.policy.move_reached(self.odom_pose):
                    self.policy.finish_action(clear_lost=False)
            info = self.policy.update(
                now, subtask_type=sub.type, target_seen=seen, locked=locked,
                model_stop=bool(ch.stop) if ch is not None else False,
                traj_stalled=(self.trajectories.current is not None
                              and self._traj_stalled(now)),
                forward_blocked=getattr(self, "last_depth_state", "") == "STOP",
                odom_yaw=self.odom_pose.yaw if self.odom_pose is not None else 0.0,
                pose=self.odom_pose, rot_dir_hint=self._rot_dir_hint(),
                identity_locked=identity_locked,
                temp_target_loss=bool(identity_locked and not seen),
                memory_valid=self._target_memory_control_ready(now),
                memory_age_s=(self.target_memory.age_seconds(now)
                              if self.target_memory.last_seen_mono is not None
                              else None),
                memory_distance_m=self.target_memory_distance_m(),
                memory_stop_reached=(
                    self.target_memory_distance_m() is not None
                    and self.target_memory_distance_m()
                    <= self._target_stop_distance()))
            prev_mode = self._prev_policy_mode
            self._prev_policy_mode = info["mode"]
            if prev_mode != info["mode"]:
                self._chain_event("policy", mode=info["mode"],
                                  rot_yaw=info.get("rot_yaw"),
                                  move_dist=info.get("move_dist"))
            if info.get("sweep_timeout"):
                self._chain_event("search_exhausted", reason="sweep_timeout")
                await self._replan_after_error(now, frame, "sweep_timeout")
                return
            if info.get("recovery_required"):
                self._queue_slow_event(
                    SLOW_EVENT_TARGET_RECOVERY,
                    {"lightnav_summary": self._target_candidate_payload().get(
                        "lightnav_summary", {}),
                     "lost_for_s": round(now - float(self._vis_lost_mono or now), 1),
                     "target_memory": self._target_memory_status()},
                    f"target_recovery:{int(float(self._vis_lost_mono or now))}",
                    frame_id=int(self._last_chunk_rgb_stamp),
                )
            if info["exhausted"]:
                self._chain_event("search_exhausted")
                await self._replan_after_error(now, frame, "search_exhausted")
                return
            mode = info["mode"]
            if mode != self._action_mode:
                self._action_mode = mode
                if mode == "MOVE" and self.odom_pose is not None:
                    self._search_snap = self._build_move_snapshot(now, info["move_dist"])
                elif mode in ("ROTATE", "SPIN") and self.odom_pose is not None:
                    self._search_snap = self._build_sweep_snapshot(
                        now, info["rot_yaw"], info.get("rotate_w"))
                elif mode == "MEMORY_APPROACH":
                    self._search_snap = self._build_memory_approach_snapshot(now)
                elif mode in ("REOBSERVE", "TEMPORARY_LOSS"):
                    self._search_snap = None
                    self.trajectories.clear()
                    self.tracker.reset()
                else:
                    self._search_snap = None
            # The memory vector changes with every odom sample; rebuild it even
            # when the policy mode itself remains stable.
            if mode == "MEMORY_APPROACH":
                rebuilt = self._build_memory_approach_snapshot(now)
                if rebuilt is not None:
                    self._search_snap = rebuilt
            if mode in ("MOVE", "ROTATE"):
                return          # validated behaviour: local sweeps never query
                                # the model (bounded physical search)
            # REOBSERVE falls through on purpose: the trajectory was just
            # cleared (robot holds position) but inference MUST continue so the
            # model can re-acquire the target; without this a lost target could
            # never be re-observed (P1-4 deadlock).  The force flag queries the
            # model even while an inert row set is still scheduled.
            if (ch is not None and ch.subtask_id == self.subtask_index + 1
                    and sub.type in SEARCH_INTENT_TYPES):
                self._try_complete_explore(ch)
        if self._should_infer_explore(
                now, force=self._action_mode in (
                    "REOBSERVE", "TEMPORARY_LOSS", "MEMORY_APPROACH")):
            await self.infer_once_explore(now)

    def _rot_dir_hint(self) -> int:
        """Rotate toward the side of the last trusted target pixel (+1 left)."""
        px = getattr(self.fast, "last_opos_px", None) if self.fast else None
        if px and self.camera_intrinsics is not None:
            return -1 if px[0] > self.camera_intrinsics[1] else 1
        return 0

    def _build_move_snapshot(self, now: float, dist: float):
        from .tracker import TrackPoint, TrajectorySnapshot
        pose = self.odom_pose
        if pose is None or not dist:
            return None
        vmax = max(0.05, float(getattr(self.s, "search_vmax", 0.15)))
        span = max(1.0, dist / vmax + 0.8)
        rows = [(dist * (i + 1) / 4.0, 0.0, 0.0) for i in range(4)]
        odo = project_body_to_odom(rows, pose)
        pts = [TrackPoint(t_s=self._est_ros_time() + span * (i + 1) / 4.0,
                          x=ox, y=oy, yaw=oyaw) for i, (ox, oy, oyaw) in enumerate(odo)]
        return TrajectorySnapshot(
            episode=self.episode, seq=-1, capture_stamp_ns=pose.stamp_ns,
            received_mono=now, points=pts, body_waypoints=rows,
            phase="search_move", stop=False, done=False, target_visible=False,
            confidence=1.0, note="local explore step", clipped=0,
            latency_ms=0.0, reanchored=False)

    def _build_memory_approach_snapshot(self, now: float):
        """Build a local trajectory from TargetMemory alone (no current pixels).

        The target object centre is never approached as a collision point:
        the final path stops ``target_approach_stop_m`` in front of it.  The
        snapshot is rebuilt at scheduler cadence, so Odom drift enters the
        target-relative vector and the covariance check at every cycle.
        """
        from .tracker import TrackPoint, TrajectorySnapshot
        pose = self.odom_pose
        if pose is None or not self._target_memory_control_ready(now):
            return None
        body = self.target_memory_body_xy()
        if body is None:
            return None
        bx, by = float(body[0]), float(body[1])
        distance = math.hypot(bx, by)
        stop_m = self._target_stop_distance()
        travel = max(0.0, distance - stop_m)
        heading = math.atan2(by, bx)
        rows: list[tuple[float, float, float]] = []
        stop = travel <= 0.05
        if stop:
            rows = [(0.0, 0.0, 0.0) for _ in range(4)]
        elif abs(heading) > .25:
            # A pure pivot chunk commands the heading correction first.  The
            # tracker's pivot detector recognizes the zero-translation ramp.
            rows = [(0.0, 0.0, heading * (i + 1) / 4.0) for i in range(4)]
        else:
            rows = [(travel * (i + 1) / 4.0, 0.0, 0.0) for i in range(4)]
        odo = project_body_to_odom(rows, pose)
        row_dt = max(.05, float(getattr(self.s, "lightnav_chunk_dt_s", .4)))
        speed_cap = max(.05, float(getattr(self.s, "search_vmax", .25)))
        span = max(1.0, travel / speed_cap + 4.0 * row_dt)
        pts = [TrackPoint(t_s=self._est_ros_time() + span * (i + 1) / 4.0, x=ox, y=oy, yaw=oyaw)
               for i, (ox, oy, oyaw) in enumerate(odo)]
        return TrajectorySnapshot(
            episode=self.episode, seq=-1, capture_stamp_ns=pose.stamp_ns,
            received_mono=now, points=pts, body_waypoints=rows,
            phase="target_memory_approach", stop=stop, done=False,
            target_visible=False,
            confidence=float(self.target_memory.target_confidence),
            note="spatial target memory", clipped=0, latency_ms=0.0,
            reanchored=False)

    def _reset_identity(self) -> None:
        """Drop the target memory + all live target evidence.  Called on new
        mission / cancel / restart / replan / mission end: the previous
        target must never leak into the next one (P2-2)."""
        with self._state_lock:
            self.locked_opos_px = None
            self._lock_frame = (0, 0)
            self._lock_streak = 0
            self._lock_seq = None
            self._last_in_tol_px = None
            self._dist_hist = []
            self.target_memory = TargetMemory(
                target_name=self.task_instruction,
                target_description=self.instruction,
            )
            self._lock_candidate_px = None
            self._lock_candidate_frame = (0, 0)
            self._lock_outlier_count = 0
            self._terminal_anchor_xy = None
            self._lock_position_clipped = False
            self._visual_tracking = False
            self._target_candidate = None
            self._vis_state = "LOST"
            self._target_height_max_m = None
            self._target_high_hint = False
        self._vis_last_seen_mono = None
        self._vis_lost_mono = None
        self._vis_last_rgb_stamp = 0
        self._last_chunk_capture_pose = None

    def _mark_visibility_lost(self) -> None:
        """First-wins: the loss timestamp is never extended by later frames."""
        if self._vis_lost_mono is None:
            self._vis_lost_mono = self._clock()

    def _identity_locked(self) -> bool:
        """Target identity (Target Memory Lock), not live visibility."""
        return bool(getattr(self.target_memory, "identity_locked", False))

    def _temp_loss_active(self, now: float) -> bool:
        """Short visual dropout while Target Memory remains valid."""
        if not self._identity_locked():
            return False
        if self._vis_lost_mono is None:
            return True
        return (now - self._vis_lost_mono
                <= float(getattr(self.s, "target_temp_loss_sec", 12.0)))

    def _target_memory_status(self) -> dict:
        """Read-only snapshot for telemetry; never used as a control input."""
        return self.target_memory.to_dict()

    def _refresh_position_validity(self, now: float | None = None) -> None:
        now = float(self._clock() if now is None else now)
        mem = self.target_memory
        mem.propagate_to(
            now, self.odom_pose,
            odom_covariance_m=float(getattr(self.s, "target_odom_covariance_m", .025)),
            odom_yaw_covariance_rad=float(getattr(self.s, "target_odom_yaw_covariance_rad", .01)),
            growth_mps=float(getattr(self.s, "target_position_growth_mps", .03)))
        z_now = self._target_height_above_ground_m()
        if z_now is not None:
            prev_z = getattr(self, "_target_height_max_m", None)
            self._target_height_max_m = (z_now if prev_z is None
                                         else max(float(prev_z), z_now))
        if self._target_pixel_above_horizon():
            self._target_high_hint = True
        trace = mem.covariance_trace_m2()
        limit = float(getattr(self.s, "target_position_covariance_max_m2", 1.0))
        # While the target is still far, a looser position uncertainty is
        # harmless (approach only needs bearing); close to it the base limit
        # applies unchanged.  Without this, a locked high/black target lost
        # its visual corrections and expired after ~15-40 s mid-approach.
        dist = self.target_memory_distance_m()
        scale = float(getattr(self.s, "target_position_covariance_dist_scale", 0.5))
        if dist is not None and dist > 0.0 and scale > 0.0:
            limit = max(limit, (float(dist) * scale) ** 2)
        mem.position_valid = bool(
            mem.identity_locked
            and mem.target_position_odom is not None
            and mem.target_confidence >= float(getattr(
                self.s, "target_memory_min_confidence", .55))
            and trace <= limit)

    def _target_memory_control_ready(self, now: float | None = None) -> bool:
        """Spatial Target Memory is usable for approach (not live vision)."""
        # 20261231: honor the switch (was a dead flag).  Disabled = purely
        # visual: no memory-guided approach, no memory-based arrival/distance.
        if not bool(getattr(self.s, "target_memory_enabled", True)):
            return False
        now = float(self._clock() if now is None else now)
        self._refresh_position_validity(now)
        mem = self.target_memory
        age = mem.age_seconds(now)
        if (not mem.identity_locked or not mem.position_valid
                or self.odom_pose is None
                or age > float(getattr(self.s, "target_memory_control_max_s", 60.0))):
            return False
        return mem.target_distance_m(self.odom_pose) is not None

    def target_memory_distance_m(self) -> float | None:
        """Planar distance from the current odom pose to the remembered target."""
        if self.odom_pose is None:
            return None
        return self.target_memory.target_distance_m(self.odom_pose)

    def target_memory_body_xy(self) -> tuple[float, float] | None:
        if self.odom_pose is None:
            return None
        return self.target_memory.target_body_xy(self.odom_pose)

    def _terminal_anchor(self, now: float | None = None) -> tuple[float, float] | None:
        """Freeze the locked target XY once it is within terminal range.

        Near the target the main body leaves the frame (only the stand/pole is
        visible); re-updating XY from clipped detections made the memory jump
        5-9 cm and the distance oscillate across the arrival radius.  Once
        frozen, the last 1 m is a straight odom-driven approach with tiny
        steering authority.
        """
        if not self._target_memory_control_ready(now):
            return None
        if self._terminal_anchor_xy is not None:
            return self._terminal_anchor_xy
        mem = self.target_memory
        pose = self.odom_pose
        pos = mem.target_position_odom
        if pose is None or pos is None or len(pos) < 2:
            return None
        ax, ay = float(pos[0]), float(pos[1])
        dist = math.hypot(ax - pose.x, ay - pose.y)
        if dist > float(getattr(self.s, "target_terminal_approach_m", 1.0)):
            return None
        bearing = wrap_angle(math.atan2(ay - pose.y, ax - pose.x) - pose.yaw)
        if abs(bearing) > float(getattr(
                self.s, "target_terminal_enter_bearing_rad", 0.40)):
            return None
        self._terminal_anchor_xy = (ax, ay)
        self._chain_event(
            "terminal_anchor_frozen", odom=[round(ax, 3), round(ay, 3)],
            dist_m=round(dist, 3), bearing_deg=round(math.degrees(bearing), 1))
        return self._terminal_anchor_xy

    # ---- height-aware target geometry (no map required) --------------------
    def _target_height_above_ground_m(self) -> float | None:
        """Remembered target height (m above ground) for the locked object."""
        mem = self.target_memory
        z = None
        if mem.target_position_odom is not None:
            try:
                z = float(mem.target_position_odom[2])
            except (TypeError, ValueError, IndexError):
                z = None
        if z is None and isinstance(mem.last_valid_target_observation, dict):
            z = mem.last_valid_target_observation.get("world_z")
        try:
            z = float(z)
        except (TypeError, ValueError):
            return None
        return z if math.isfinite(z) else None

    def _target_is_high(self) -> bool:
        """True for raised targets (TV/monitor on stand, signal light, head).

        Low floor objects (bucket, foam box) stay at 0.3-0.5 m and are seen
        until very close; raised targets leave the TOP of the camera frame
        metres away and must be approached by remembered 3D position with a
        larger viewing stop distance.
        """
        if bool(getattr(self, "_target_high_hint", False)):
            return True
        z = self._target_height_above_ground_m()
        best = getattr(self, "_target_height_max_m", None)
        if best is not None:
            z = float(best) if z is None else max(float(z), float(best))
        if z is None:
            return False
        return z >= float(getattr(self.s, "target_high_height_m", 0.75))

    def _target_pixel_above_horizon(self) -> bool:
        """Detection centre above the camera's optical axis (image centre).

        A fixed forward camera at ~0.4-0.6 m sees raised objects (TV/monitor
        on a stand, signal light, people) above the image centre and floor
        objects (bucket, foam box) below it.  Independent of depth noise from
        black/glossy surfaces, so a noisy near probe on a TV frame cannot
        downgrade a raised target to a floor target.
        """
        mem = self.target_memory
        px = mem.target_pixel_uv
        if px is None:
            return False
        try:
            v = float(px[1])
        except (TypeError, ValueError, IndexError):
            return False
        h = float(getattr(self.s, "image_height", 480))
        horizon = float(self._cy_norm()) * h
        margin = 0.05 * h
        return v <= horizon - margin

    def _target_stop_distance(self) -> float:
        """Approach stop distance in front of the target's ground projection.

        Uniform for every target (low or raised): no per-target-type rule.
        """
        return max(0.0, float(getattr(self.s, "target_approach_stop_m", 0.25)))

    def _target_arrive_radius(self) -> float:
        """Arrival radius: also uniform for every target."""
        return max(0.0, float(getattr(self.s, "arrive_radius_m", 0.60)))

    def _target_blind_enter_distance_m(self) -> float | None:
        """Distance below which the target centre leaves the camera frame.

        Fixed camera geometry: a target at height z is visible only while
        |z - camera_height| / distance stays inside the vertical half-FOV.
        Independent of the target's width/type; informational (telemetry and
        the approach note), not a stopping rule.
        """
        z = self._target_height_above_ground_m()
        if z is None:
            return None
        cam = float(getattr(self.s, "camera_height_m", 0.35))
        fy = max(1e-6, float(self._fy_norm()))
        cy = float(self._cy_norm())
        tan_top = max(1e-3, cy / fy)
        tan_bottom = max(1e-3, (1.0 - cy) / fy)
        if z >= cam:
            return max(0.0, (z - cam) / tan_top)
        return max(0.0, (cam - z) / tan_bottom)

    def _slow_rate_ok(self, now: float) -> bool:
        limit = max(1, int(getattr(self.s, "slow_event_rate_limit_per_min", 12)))
        self._slow_event_rate = [t for t in self._slow_event_rate if now - t < 60.0]
        return len(self._slow_event_rate) < limit

    def _record_slow_event(self, event: SlowEvent, **fields) -> None:
        rec = {
            "event_id": event.event_id,
            "event_type": event.event_type,
            "trigger_mono": round(event.created_mono, 3),
            "phase": self.state[0],
            "subtask_type": (self.planner.current.type
                             if self.planner is not None and self.planner.current is not None
                             else ""),
            "subtask_index": event.subtask_index,
            "frame_id": event.frame_id,
            "lightnav_summary": event.payload.get("lightnav_summary", {}),
            "status": event.status,
            "request_ms": (round((event.started_mono - event.created_mono) * 1000, 1)
                           if event.started_mono is not None else None),
            "response_ms": (round((event.completed_mono - event.started_mono) * 1000, 1)
                            if event.started_mono is not None and event.completed_mono is not None
                            else None),
            "decision": event.decision,
            "target_memory_action": event.payload.get("target_memory_action", "NONE"),
        }
        rec.update(fields)
        self._slow_event_audit.append(rec)
        self._chain_event("slow_brain_event", **rec)

    def _queue_slow_event(self, event_type: str, payload: dict,
                          dedupe_key: str, frame_id: int = 0) -> SlowEvent | None:
        """Queue an event at most once while it is active; stale events are ignored."""
        if event_type in {e.event_type for e in self._slow_events
                          if e.status == "PENDING" and e.dedupe_key == dedupe_key}:
            return None
        key = f"{self.mission_id}:{event_type}:{dedupe_key}".encode("utf-8", "replace")
        event_id = f"{self.mission_id}:{event_type}:{self._slow_event_seq}:{hashlib.md5(key).hexdigest()[:8]}"
        event = SlowEvent(
            event_id=event_id, event_type=event_type, dedupe_key=dedupe_key,
            created_mono=self._clock(), created_state_version=self.state_version,
            mission_id=self.mission_id, subtask_index=self.subtask_index,
            frame_id=int(frame_id), payload=dict(payload),
        )
        self._slow_event_seq += 1
        self._slow_events.append(event)
        self._chain_event("slow_brain_event_queued",
                           event_id=event_id, event_type=event_type,
                           dedupe_key=dedupe_key, frame_id=int(frame_id))
        return event

    def _maybe_queue_target_detection(self, now: float, frame: Frame) -> None:
        """Queue a fresh DeepSeek image detection without a LightNav candidate."""
        if self._identity_locked() and self.target_memory.confirmation_source != "DEEPSEEK_BBOX":
            return
        interval = max(1.0, float(getattr(
            self.s, "target_semantic_detect_interval_s", 3.0)))
        if now - self._last_target_detect_mono < interval:
            return
        if any(e.event_type == SLOW_EVENT_TARGET_DETECT
               and e.status in ("PENDING", "RUNNING") for e in self._slow_events):
            return
        capture = self.odom.at(int(frame.stamp_ns), self.s.odom_match_max_gap_s)
        pair = self._match_rgbd_pair(int(frame.stamp_ns))
        if capture is None or pair is None:
            return
        pose, _gap = capture
        self._last_target_detect_mono = now
        self._queue_slow_event(
            SLOW_EVENT_TARGET_DETECT,
            {"jpeg_b64": frame.jpeg_b64, "frame_id": int(frame.stamp_ns),
             "capture_pose": pose, "rgbd_pair": pair,
             "frame_size": (int(self.s.image_width), int(self.s.image_height))},
            f"target_detect:{int(frame.stamp_ns)}", frame_id=int(frame.stamp_ns))

    async def _run_slow_event(self, event: SlowEvent) -> None:
        """Run one slow semantic event concurrently with the fast scheduler."""
        frozen_jpeg = str(event.payload.get("jpeg_b64", "") or "")
        frame_id = int(event.payload.get("frame_id", event.frame_id) or event.frame_id)
        event_meta = {"frame_id": frame_id, "rgb_stamp_ns": frame_id,
                      "image_attached": bool(frozen_jpeg),
                      "image_base64_chars": len(frozen_jpeg)}
        calls_before = int(getattr(self.planner, "calls", 0) or 0)
        try:
            if not frozen_jpeg:
                event.status = "BLOCKED"
                event.decision = {"decision": "REJECT", "reason": "frozen_frame_evidence_required"}
            elif event.event_type == SLOW_EVENT_TARGET_DETECT:
                w, h = event.payload.get("frame_size", (self.s.image_width, self.s.image_height))
                result = await self.planner.detect_target_event(
                    event.event_id, frame_id, self.task_instruction, frozen_jpeg,
                    int(w), int(h))
                if (event.mission_id != self.mission_id
                        or event.created_state_version != self.state_version):
                    event.status = "STALE"
                    event.decision = {"decision": "IGNORE", "reason": "mission_or_state_changed"}
                else:
                    event.decision = result
                    event.status = "COMPLETED"
                    event.payload["target_memory_action"] = (
                        "UPDATED" if self._accept_target_detection(event, result)
                        else "NO_UPDATE")
            else:
                result = await self._dispatch_slow_event(event, frozen_jpeg)
                event.decision = result
                event.status = "COMPLETED"
        except Exception as exc:  # noqa: BLE001
            event.status = "FAILED"
            event.decision = {"decision": "REJECT",
                              "reason": f"{type(exc).__name__}:{exc}"}
        event.completed_mono = self._clock()
        self._record_slow_event(
            event, **event_meta, request_sent=bool(frozen_jpeg),
            api_calls=int(getattr(self.planner, "calls", 0) or 0) - calls_before)

    def _identity_matches_goal(self, identity: str, goal: str) -> bool:
        """Light guard against locking a wrong object.

        On 15:03 qwen returned DETECTED target_identity="电视" for the goal
        "去红绿灯那块" and the engine accepted it.  Require at least one shared
        alphanumeric/CJK character between identity and task instruction.
        Empty identity or empty goal defers to the caller.
        """
        ident = "".join(ch for ch in str(identity or "") if ch.isalnum())
        text = "".join(ch for ch in str(goal or "") if ch.isalnum())
        if not ident or not text:
            return True
        return any(ch in text for ch in ident)

    def _tv_bbox_too_small(self, bbox, depth: float, frame_size,
                           clipped: bool) -> tuple[bool, float | None]:
        """True when an unclipped TV box implies a desk-monitor-sized object.

        width_m = pixel_width * depth / fx.  The 20261231 failure: a desktop
        monitor (0.34 m wide) was labelled 电视; the real TV is ~1.2 m wide.
        Clipped boxes have truncated width and are left to the clip gate.
        """
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            return False, None
        if clipped:
            return False, None
        fx = None
        if self.camera_intrinsics:
            try:
                fx = float(self.camera_intrinsics[0])
            except (TypeError, ValueError, IndexError):
                fx = None
        if not fx or fx <= 1.0:
            return False, None
        try:
            px_w = float(bbox[2]) - float(bbox[0])
        except (TypeError, ValueError, IndexError):
            return False, None
        width_m = max(0.0, px_w) * float(depth) / fx
        limit = float(getattr(self.s, "target_tv_min_width_m", 0.60))
        return (width_m < limit), round(width_m, 3)

    @staticmethod
    def _bbox_is_clipped(bbox, frame_size, margin_px: float = 6.0) -> bool:
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            return True
        try:
            fw, fh = float(frame_size[0]), float(frame_size[1])
            x1, y1, x2, y2 = (float(v) for v in bbox)
        except (TypeError, ValueError, IndexError):
            return True
        if fw <= 0 or fh <= 0 or x2 <= x1 or y2 <= y1:
            return True
        # a full-frame / edge-touching / tiny box is not a clean target centre
        if (x2 - x1) < 0.06 * fw or (y2 - y1) < 0.06 * fh:
            return True
        return (x1 <= margin_px or y1 <= margin_px
                or x2 >= fw - margin_px or y2 >= fh - margin_px)

    def _accept_target_detection(self, event: SlowEvent, result: dict) -> bool:
        """Fuse DeepSeek's independent bbox with the frame-matched RGB-D/odom."""
        if str(result.get("decision", "")).upper() != "DETECTED":
            return False
        confidence = float(result.get("confidence", 0.0))
        min_conf = float(getattr(self.s, "target_identity_min_confidence", .75))
        if confidence < min_conf:
            # Partially visible target clipped by the frame edge: a large TV
            # half out of the top of the frame was reported DETECTED conf 0.5
            # (14:34:38 run) and silently dropped by the 0.75 gate.  Accept
            # edge-clipped boxes at the lower partial threshold.
            partial_min = float(getattr(
                self.s, "target_identity_min_confidence_partial", 0.40))
            box = result.get("bbox_px")
            clipped = False
            if isinstance(box, (list, tuple)) and len(box) == 4:
                try:
                    x1, y1, x2, y2 = (float(v) for v in box)
                    fw = float(getattr(self.s, "image_width", 640))
                    fh = float(getattr(self.s, "image_height", 480))
                    clipped = (x1 <= 2.0 or y1 <= 2.0
                               or x2 >= fw - 2.0 or y2 >= fh - 2.0)
                except (TypeError, ValueError):
                    clipped = False
            if not (clipped and confidence >= partial_min):
                self._chain_event("target_detection_rejected",
                                  event_id=event.event_id, reason="low_confidence",
                                  confidence=confidence, clipped=clipped)
                return False
        identity_str = str(result.get("target_identity") or "").strip()
        if identity_str and not self._identity_matches_goal(
                identity_str, self.task_instruction or ""):
            self._chain_event("target_detection_rejected",
                              event_id=event.event_id, reason="identity_mismatch",
                              target_identity=identity_str,
                              goal=str(self.task_instruction or "")[:60])
            return False
        payload = event.payload
        point = result.get("center_px")
        pair = payload.get("rgbd_pair")
        pose = _as_timed_pose(payload.get("capture_pose"))
        if point is None or pair is None or pose is None:
            return False
        frame_size = payload.get("frame_size", (self.s.image_width, self.s.image_height))
        self._lock_frame = (int(frame_size[0]), int(frame_size[1]))
        bbox = result.get("bbox_px")
        clipped = self._bbox_is_clipped(bbox, frame_size)
        depth = self._sample_target_depth(point, pair[3], bbox=bbox)
        if depth is None:
            self._chain_event("target_detection_rejected", event_id=event.event_id,
                              reason="untrusted_paired_depth", point=point)
            return False
        tv_goal = ("电视" in str(self.task_instruction or "")
                   or "电视" in str(identity_str or ""))
        if tv_goal:
            too_small, width_m = self._tv_bbox_too_small(
                bbox, float(depth), frame_size, clipped)
            if too_small:
                self._chain_event(
                    "target_detection_rejected", event_id=event.event_id,
                    reason="target_too_small_for_tv", target_identity=identity_str,
                    bbox_px=bbox, depth_m=round(float(depth), 3),
                    estimated_width_m=width_m,
                    min_width_m=float(getattr(self.s, "target_tv_min_width_m", 0.60)))
                return False
        geometry = self._target_geometry(point, depth, pose, frame_size)
        if geometry is None:
            return False
        observation = dict(geometry["observation"])
        observation.update({"depth_stamp_ns": int(pair[1]),
                            "rgb_stamp_ns": int(event.frame_id)})
        now = self._clock()
        identity = str(result.get("target_identity") or self.task_instruction)
        if self._identity_locked():
            old = self.target_memory.target_position_odom
            new = geometry["odom_position"]
            # 20261231: once locked, a clipped / full-frame / edge-touching bbox
            # has its center pixel on the TV edge or the wall behind it; using
            # it teleported the target ~0.6 m sideways and parked the robot on
            # the wall.  Skip the XY update (keep the visibility/identity lock)
            # and also cap single-update motion to target_xy_update_max_m.
            if self._terminal_anchor_xy is not None or clipped:
                self._chain_event(
                    "target_point_rejected",
                    reason=("terminal_anchor_frozen" if self._terminal_anchor_xy is not None
                            else "bbox_clipped"),
                    event_id=event.event_id, bbox_px=bbox,
                    depth_m=round(float(depth), 3),
                    target_identity=identity)
                self.target_memory.last_seen_mono = now
                self.target_memory.visual_tracking = True
                self._visual_tracking = True
                self._vis_last_seen_mono = now
                self._vis_lost_mono = None
                self._vis_last_rgb_stamp = int(event.frame_id)
                self._vis_state = "TRACKING"
                return True
            xy_max = float(getattr(self.s, "target_xy_update_max_m", 0.25))
            if self._lock_position_clipped:
                xy_max = max(xy_max, float(getattr(
                    self.s, "target_semantic_assoc_max_m", 0.8)))
            assoc_max = min(
                max(float(getattr(self.s, "target_semantic_assoc_max_m", .8)),
                    float(getattr(self.s, "target_semantic_assoc_frac", 0.35))
                    * max(0.0, float(depth))),
                xy_max)
            if old is None or math.dist(old[:2], new[:2]) > xy_max:
                self._chain_event("target_detection_rejected", event_id=event.event_id,
                                  reason="metric_association_outlier", target_identity=identity,
                                  candidate_odom=[round(float(v), 3) for v in new[:2]],
                                  memory_odom=([round(float(v), 3) for v in old[:2]]
                                               if old is not None else None),
                                  max_m=round(xy_max, 3))
                return False
            self.target_memory.observe(
                now_mono=now, rgb_stamp_ns=int(event.frame_id),
                pixel_uv=point, depth_m=depth,
                camera_position=geometry["camera_position"],
                robot_position=geometry["robot_position"],
                odom_position=geometry["odom_position"], capture_pose=pose,
                observation=observation,
                measurement_covariance=geometry["measurement_covariance"],
                quality=float(result.get("confidence", 0.0)),
                association_confidence=float(result.get("confidence", 0.0)))
            if old is not None and math.dist(old[:2], new[:2]) > 0.10:
                self._lock_position_clipped = False
        else:
            self._lock_position_clipped = clipped
            self._target_candidate = {
                "point": tuple(point), "streak": 1, "depth_m": depth,
                "frame_id": int(event.frame_id), "rgb_stamp_ns": int(event.frame_id),
                "pose": pose, "observation": observation,
                "jpeg_b64": str(payload.get("jpeg_b64", "")),
            }
            self.locked_opos_px = tuple(point)
            self._lock_candidate_px = tuple(point)
            self._lock_candidate_frame = tuple(self._lock_frame)
            self._lock_streak = 1
            self._last_in_tol_px = tuple(point)
            self._last_chunk_capture_pose = pose
            if not self._establish_target_memory_from_candidate(
                    event, {**result, "source": "DEEPSEEK_BBOX"}):
                self._target_candidate = None
                return False
        self.target_memory.confirmation_source = "DEEPSEEK_BBOX"
        self.target_memory.visual_tracking = True
        self._visual_tracking = True
        self._vis_last_seen_mono = now
        self._vis_lost_mono = None
        self._vis_last_rgb_stamp = int(event.frame_id)
        self._vis_state = "TRACKING"
        self._chain_event("deepseek_target_detection", event_id=event.event_id,
                          frame_id=int(event.frame_id), center_px=list(point),
                          bbox_px=result.get("bbox_px"), depth_m=round(float(depth), 3),
                          confidence=round(float(result.get("confidence", 0.0)), 3),
                          target_position_odom=[round(float(v), 3)
                                                for v in geometry["odom_position"]])
        return True

    def _target_candidate_payload(self) -> dict:
        cand = self._target_candidate or {}
        chunk = self._last_chunk
        # Use the candidate's own LightNav response.  `_last_chunk` is normally
        # the same response, while the event may be dispatched one scheduler
        # cycle later.
        raw = (getattr(chunk, "raw", {}) if chunk is not None else {})
        return {
            "lightnav_summary": {
                "frame_id": int(cand.get("frame_id", cand.get("rgb_stamp_ns", 0)) or 0),
                "opos_px": cand.get("point"),
                "opos_state": getattr(chunk, "opos_state", "") if chunk is not None else "",
                "visible": getattr(chunk, "visible", None) if chunk is not None else None,
                "stop": bool(getattr(chunk, "stop", False)) if chunk is not None else False,
                "latency_ms": (getattr(chunk, "latency_ms", 0.0)
                               if chunk is not None else 0.0),
                "pointing": raw.get("pointing", {}) if isinstance(raw, dict) else {},
                "response_seq": int(getattr(chunk, "seq", -1) if chunk is not None else -1),
                "depth_rgb_stamp_ns": int(cand.get("rgb_stamp_ns", 0) or 0),
                "depth_stamp_ns": (int(cand["observation"].get("depth_stamp_ns", 0))
                                   if isinstance(cand.get("observation"), dict) else 0),
                "depth_m": cand.get("depth_m"),
                "confirmation_streak": cand.get("streak", 0),
                "rgb_stamp_ns": int(cand.get("rgb_stamp_ns", 0) or 0),
            },
            "current_state": {
                "state": self.state[0],
                "subtask_type": (self.planner.current.type
                                 if self.planner is not None and self.planner.current is not None
                                 else ""),
                "subtask_index": self.subtask_index,
                "odom_pose": self._odom_pose_dict(self.odom_pose),
            },
            "target_memory": self._target_memory_status(),
            "frame_id": int(cand.get("frame_id", cand.get("rgb_stamp_ns", 0)) or 0),
            # Internal only: _record_slow_event never serializes this payload.
            "jpeg_b64": cand.get("jpeg_b64"),
        }

    def _odom_pose_dict(self, pose) -> dict | None:
        if pose is None:
            return None
        return {"stamp_ns": int(pose.stamp_ns), "x": round(float(pose.x), 4),
                "y": round(float(pose.y), 4), "yaw": round(float(pose.yaw), 4)}

    async def _process_slow_events(self, now: float) -> None:
        """Schedule one semantic event without waiting on its network roundtrip."""
        if self.nav_mode != "explore" or self.planner is None:
            return
        if self._slow_task is not None:
            if not self._slow_task.done():
                return
            try:
                self._slow_task.result()
            except Exception as exc:  # noqa: BLE001
                self._chain_event("slow_event_task_error", error=f"{type(exc).__name__}:{exc}")
            self._slow_task = None
        self._slow_events = [e for e in self._slow_events
                             if e.status in ("PENDING", "RUNNING")]
        if any(e.status == "RUNNING" for e in self._slow_events):
            return
        if not self._slow_events:
            return
        event = self._slow_events[0]
        if not self._slow_rate_ok(now):
            return
        if event.event_type in (SLOW_EVENT_TARGET_CANDIDATE, SLOW_EVENT_TARGET_DETECT):
            if self._identity_locked():
                if event.event_type == SLOW_EVENT_TARGET_CANDIDATE:
                    event.status = "STALE"
                    event.decision = {"decision": "IGNORE", "reason": "target_memory_locked"}
                    self._record_slow_event(event)
                    return
            if event.created_state_version != self.state_version:
                event.status = "STALE"
                event.decision = {"decision": "IGNORE", "reason": "state_advanced"}
                self._record_slow_event(event)
                return
        event.status = "RUNNING"
        event.started_mono = now
        self._slow_event_rate.append(now)
        import asyncio as _asyncio
        self._slow_task = _asyncio.create_task(self._run_slow_event(event))

    async def _dispatch_slow_event(self, event: SlowEvent, jpeg_b64: str | None) -> dict:
        if event.event_type == SLOW_EVENT_TARGET_CANDIDATE:
            payload = event.payload if isinstance(event.payload, dict) and event.payload.get("lightnav_summary") \
                else self._target_candidate_payload()
            event.payload = payload
            res = await self.planner.confirm_target_event(
                event.event_id, event.event_type, self.task_instruction,
                payload["current_state"], payload["lightnav_summary"],
                payload["target_memory"], jpeg_b64)
            if str(res.get("decision", "")).upper() == "CONFIRM_TARGET":
                event.payload["target_memory_action"] = (
                    "LOCKED" if self._establish_target_memory_from_candidate(event, res)
                    else "NO_CANDIDATE")
            else:
                event.payload["target_memory_action"] = "NOT_LOCKED"
            return res
        if event.event_type in (SLOW_EVENT_TARGET_RECOVERY,
                                SLOW_EVENT_TARGET_AMBIGUOUS,
                                SLOW_EVENT_APPROACH_FAILED,
                                SLOW_EVENT_ARRIVAL_CANDIDATE):
            await self._replan_after_error(self._clock(), self.frames.latest(),
                                           event.event_type)
            return {"decision": "REPLAN", "reason": event.event_type}
        return {"decision": "IGNORE", "reason": "unknown_event"}

    def _establish_target_memory_from_candidate(self, event: SlowEvent | None = None,
                                               decision: dict | None = None) -> bool:
        cand = self._target_candidate
        if cand is None:
            return False
        now = self._clock()
        mem = self.target_memory
        observation = cand.get("observation")
        pose = _as_timed_pose(cand.get("pose"))
        pixel = cand.get("point")
        depth = cand.get("depth_m")
        frame_id = int(cand.get("frame_id")
                        or cand.get("rgb_stamp_ns") or 0)
        rgb_stamp = int(cand.get("rgb_stamp_ns") or frame_id)
        confidence = _clamp01((decision or {}).get("confidence", 1.0))
        min_confidence = float(getattr(self.s, "target_identity_min_confidence", .75))
        if (not isinstance(observation, dict)
                or pixel is None
                or pose is None
                or confidence < min_confidence):
            return False
        try:
            odom_position = (float(observation["world_x"]),
                             float(observation["world_y"]),
                             float(observation["world_z"]))
            camera_position = tuple(float(observation[k]) for k in (
                "camera_x_right_m", "camera_y_down_m", "camera_z_forward_m"))
            robot_position = tuple(float(observation[k]) for k in (
                "robot_x_forward_m", "robot_y_left_m", "robot_z_up_m"))
            measurement = observation.get("measurement_covariance")
        except (IndexError, KeyError, TypeError, ValueError):
            return False
        confirmation_distance = math.dist(
            (pose.x, pose.y), (odom_position[0], odom_position[1]))
        if (not math.isfinite(confirmation_distance)
                or confirmation_distance
                < float(getattr(self.s, "target_confirmation_min_distance_m", .05))
                or confirmation_distance
                > float(getattr(self.s, "target_confirmation_max_distance_m", 8.0))):
            return False
        image = str(cand.get("jpeg_b64", "")
                     or self._target_candidate_payload().get("jpeg_b64", "")
                     or "")
        mem.confirmation_image = image
        mem.lock_from_confirmation(
            now_mono=now,
            confirmation_source=str(
                (decision or {}).get("source") or "LIGHTNAV+DEEPSEEK"
            ),
            target_identity=str((decision or {}).get("target_identity")
                                 or self.task_instruction),
            confidence=confidence,
            frame_id=frame_id,
            rgb_stamp_ns=rgb_stamp,
            pixel_uv=pixel,
            depth_m=depth,
            camera_position=camera_position,
            robot_position=robot_position,
            odom_position=odom_position,
            capture_pose=pose,
            observation=observation,
            image_b64=image,
            initial_covariance=measurement,
            target_name=self.task_instruction,
            target_description=self.instruction,
            original_instruction=self.task_instruction)
        mem.target_confirmation_count = max(int(cand.get("streak", 0)), 1)
        self._refresh_position_validity(now)
        self._vis_state = self._target_visibility(now)
        self._chain_event("target_memory_locked",
                           event_id=(event.event_id if event is not None else ""),
                           decision=(decision or {}).get("decision", "LOCAL"),
                           target_identity=(decision or {}).get("target_identity", ""),
                           streak=mem.target_confirmation_count,
                           point=(list(mem.last_valid_point)
                                  if mem.last_valid_point is not None else None),
                           depth_m=(None if mem.last_valid_depth_m is None
                                    else round(float(mem.last_valid_depth_m), 3)),
                            target_position_odom=(
                                [round(v, 3) for v in mem.target_position_odom]
                                if mem.target_position_odom is not None else None),
                            target_position_robot=(
                                [round(v, 3) for v in mem.target_position_robot]
                                if mem.target_position_robot is not None else None),
                            position_uncertainty_m=round(math.sqrt(max(
                                0.0, mem.covariance_trace_m2())), 3),
                            target_confidence=round(float(mem.target_confidence), 3),
                            confirmation_image_hash=mem.confirmation_image_hash)
        if bool(getattr(self.s, "route_memory_enabled", True)) and hasattr(self.slow, "memory"):
            self.slow.memory.save_route(self.task_instruction, self._route_trace, target_odom=(list(mem.target_position_odom) if mem.target_position_odom else None), confidence=float(mem.target_confidence))
            self._chain_event("route_memory_saved", points=len(self._route_trace), target=self.task_instruction)
        self._target_candidate = None
        self._advance_plan_to_approach()
        return True

    def _advance_plan_to_approach(self) -> None:
        """Target identity confirmed: search stage ends, local APPROACH owns tracking."""
        plan = self.planner.plan if self.planner is not None else None
        if plan is None:
            return
        idx = next((i for i, s in enumerate(plan.subtasks)
                    if s.type == "APPROACH"), None)
        if idx is None:
            return
        self.planner.idx = idx
        self.subtask_index = idx
        self._apply_subtask(plan.subtasks[idx].instruction)
        self._last_chunk = None
        self._last_chunk_pair = None
        self.state_version += 1

    def _target_visibility(self, now: float) -> str:
        """TRACKING means fresh, associated, reliable visual evidence.

        TEMPORARY_LOSS is deliberately NOT LOST: the target identity remains
        locked, while motion is held at zero speed.  Only after the configured
        bounded recovery window can the policy enter LOST/REPLAN.  Historical
        pixel coordinates are never promoted to live control coordinates.
        """
        if not self._identity_locked() and self.locked_opos_px is None:
            return "NO_TARGET"
        if self._visual_tracking and self._lock_streak > 0:
            return "TRACKING"
        if self._temp_loss_active(now):
            return "TEMPORARY_LOSS"
        return "LOST"

    def _update_identity_lock(self, chunk, pair=None, rgb_stamp: int = 0,
                               capture_pose: TimedPose | None = None) -> None:
        """Update Target Memory and live visual tracking separately.

        New targets require N reliable, non-clamped, visible observations.
        Once locked, a single ``novis``, edge point, clamped point, or motion
        induced pixel jump causes only TEMPORARY_LOSS: the identity remains
        available and stale live samples are cleared so blind forward motion
        cannot be authorized.  Outliers never replace the locked identity.
        """
        now = self._clock()
        old_state = self._target_visibility(now)
        if capture_pose is not None:
            self._last_chunk_capture_pose = capture_pose

        def publish_state() -> None:
            state = self._target_visibility(now)
            self._vis_state = state
            if state != old_state:
                self._chain_event(
                    "target_visibility", old=old_state, new=state,
                    identity_locked=self._identity_locked(),
                    visual_tracking=bool(self._visual_tracking),
                    lock_streak=self._lock_streak,
                    outliers=self._lock_outlier_count,
                )

        def mark_tracking() -> None:
            self._visual_tracking = True
            self._vis_lost_mono = None
            self._vis_last_seen_mono = now

        def mark_temp_loss() -> None:
            self._visual_tracking = False
            self._mark_visibility_lost()

        def reset_candidate() -> None:
            self._lock_candidate_px = None
            self._lock_streak = 0
            self._last_in_tol_px = None
            self._dist_hist = []

        px = chunk.opos_px
        if px is None:
            mark_temp_loss()
            publish_state()
            return
        if getattr(self, "_lock_seq", None) == chunk.seq:
            return
        self._lock_seq = chunk.seq
        fresh = (not rgb_stamp) or (rgb_stamp != self._vis_last_rgb_stamp)
        if fresh:
            self._vis_last_rgb_stamp = int(rgb_stamp)

        visible = getattr(chunk, "visible", True)
        visible_ok = visible is not False
        reject_reason = self._target_point_reject_reason(chunk, px)
        point_quality = 1.0
        if reject_reason in ("partial_bottom", "partial_top"):
            partial_depth = (self._sample_target_depth(px, pair[3])
                             if pair is not None else None)
            if partial_depth is None:
                reject_reason = "partial_depth_required"
            else:
                point_quality = 0.8
        is_partial = reject_reason in ("partial_bottom", "partial_top")
        if not visible_ok or (reject_reason and not is_partial):
            self._chain_event(
                "target_point_rejected",
                visible=(None if visible is None else bool(visible)),
                point_valid=(visible_ok and not reject_reason),
                point_quality=point_quality,
                reason=("not_visible" if not visible_ok else reject_reason),
                opos_px=(list(px) if px is not None else None),
                lock_streak=self._lock_streak,
                identity_locked=self._identity_locked(),
            )
            if self._identity_locked():
                mark_temp_loss()
            else:
                reset_candidate()
            publish_state()
            return

        if self._identity_locked():
            self._last_point_quality = point_quality
            projected = self._project_target_pixel(chunk, now)
            if point_quality < 1.0:
                # A clamped bottom edge is not the object's optical centre.
                # Compare it with the last trusted edge using the base window;
                # the fused metric memory (not this pixel) drives navigation.
                projected = None
            reference = projected if projected is not None else self.target_memory.last_valid_point
            tol = self._target_association_tolerance(chunk, projected, now)
            accepted = True
            if reference is not None:
                try:
                    if point_quality < 1.0:
                        # The bottom row is a clipping row, not an object
                        # centre.  Its horizontal ray remains meaningful.
                        accepted = (abs(float(px[0]) - float(reference[0]))
                                    <= tol)
                    else:
                        accepted = math.hypot(
                            float(px[0]) - float(reference[0]),
                            float(px[1]) - float(reference[1])) <= tol
                except (TypeError, ValueError, IndexError):
                    accepted = False
            if accepted:
                self._lock_streak = max(1, self._lock_streak + 1)
                self._lock_outlier_count = 0
                self._last_in_tol_px = tuple(px)
                mark_tracking()
                self._append_dist_sample_with_quality(pair, px, rgb_stamp,
                                                       point_quality)
                self._record_target_observation(px, pair, int(rgb_stamp),
                                                quality=point_quality)
                self.target_memory.visual_tracking = True
                self.target_memory.target_confirmation_count = max(
                    int(self.target_memory.target_confirmation_count),
                    self._lock_streak,
                )
            else:
                # The live sample is stale; Target Memory is intentionally kept.
                self._lock_streak = 0
                self._lock_outlier_count += 1
                self._last_in_tol_px = None
                self._dist_hist = []
                mark_temp_loss()
            publish_state()
            return

        candidate = self._lock_candidate_px
        frame = tuple(chunk.frame_size or (0, 0))
        tol = self._target_association_tolerance(chunk, None, now)
        if candidate is not None:
            try:
                matched = math.hypot(float(px[0]) - float(candidate[0]),
                                      float(px[1]) - float(candidate[1])) <= tol
            except (TypeError, ValueError, IndexError):
                matched = False
            self._lock_streak = self._lock_streak + 1 if matched else 1
        else:
            self._lock_streak = 1
        self._lock_candidate_px = tuple(px)
        self._lock_candidate_frame = frame
        self._last_in_tol_px = tuple(px)
        # Live tracking uses the candidate immediately; Target Memory remains
        # unconfirmed until N observations + the event-driven DeepSeek reply.
        self.locked_opos_px = tuple(px)
        self._lock_outlier_count = 0
        mark_tracking()
        self._append_dist_sample_with_quality(pair, px, rgb_stamp, point_quality)
        self._record_target_observation(px, pair, int(rgb_stamp),
                                        quality=point_quality)
        need = max(1, int(getattr(self.s, "lightnav_target_found_frames", 3)))
        if self._lock_streak >= need:
            self.locked_opos_px = tuple(self._lock_candidate_px)
            self._lock_frame = self._lock_candidate_frame
            self._lock_tol_px = float(getattr(self.s, "lock_tol_px", 40.0))
            mem = self.target_memory
            mem.visual_tracking = True
            self._target_candidate = {
                "point": tuple(self._lock_candidate_px),
                "streak": self._lock_streak,
                "depth_m": mem.last_valid_depth_m,
                "frame_id": int(mem.last_valid_rgb_timestamp_ns),
                "rgb_stamp_ns": int(mem.last_valid_rgb_timestamp_ns),
                "pose": mem.last_valid_odom_pose,
                "observation": mem.last_valid_target_observation,
            }
            # The confirmation is queued and dispatched later.  Retrieve the
            # *source* frame used by LightNav, not the newest camera image.
            source_stamp = int(mem.last_valid_rgb_timestamp_ns)
            frozen = self.frames.get(source_stamp)
            self._chain_event(
                "target_candidate",
                frame_id=source_stamp,
                rgb_stamp_ns=source_stamp,
                image_attached=(frozen is not None),
                point=list(self._lock_candidate_px),
                depth_m=(None if mem.last_valid_depth_m is None
                         else round(float(mem.last_valid_depth_m), 3)),
                streak=self._lock_streak,
                point_quality=point_quality,
                source_frame_in_cache=(frozen is not None),
            )
            if frozen is not None and int(frozen.stamp_ns) == source_stamp:
                self._target_candidate["jpeg_b64"] = frozen.jpeg_b64
            # LightNav pointing is retained for diagnostics and local action
            # conditioning only. DeepSeek's independent bbox detector owns
            # semantic identity and metric target-memory initialization.
        publish_state()

    def _append_dist_sample(self, pair, px, rgb_stamp: int = 0) -> None:
        self._append_dist_sample_with_quality(pair, px, rgb_stamp, 1.0)

    def _append_dist_sample_with_quality(self, pair, px, rgb_stamp: int = 0,
                                          quality: float = 1.0) -> None:
        if pair is None:
            return                      # no trusted RGB-D pair: no sample (P1-2)
        depth = self._sample_target_depth(px, pair[3])
        if depth is None:
            return                      # patch rejected (floor/background/edge)
        mono = self._clock()
        rgb_stamp, depth_stamp = int(pair[0]), int(pair[1])
        # The D435i sits at the front edge (camera_forward_offset_m = half body
        # length), so raw depth is the FRONT-to-target distance.  All engine
        # distances (memory / valid distance / stop radii) use CENTER-to-target:
        # add the camera's forward offset to keep live samples and TargetMemory
        # on the same metric.
        center_range = float(depth) + float(
            getattr(self.s, "camera_forward_offset_m", 0.0))
        with self._state_lock:
            if any(stamp == depth_stamp for _m, _r, stamp, _v in self._dist_hist):
                return                  # one depth frame -> at most one sample
            self._dist_hist.append((mono, rgb_stamp, depth_stamp, center_range))
            self._dist_hist = self._dist_hist[-3:]
        self._record_target_observation(px, pair, int(rgb_stamp), depth,
                                        quality=quality)

    def _current_frame_size(self, chunk) -> tuple[float, float]:
        fs = getattr(chunk, "frame_size", None)
        if isinstance(fs, (tuple, list)) and len(fs) == 2:
            w = float(fs[0]) if float(fs[0]) > 0 else float(self.s.image_width)
            h = float(fs[1]) if float(fs[1]) > 0 else float(self.s.image_height)
            return (w, h)
        return (float(self.s.image_width), float(self.s.image_height))

    def _point_is_reliable(self, chunk, px: tuple[float, float] | None) -> bool:
        """Reject absent, clamped, and near-edge points as target locks."""
        if px is None:
            return False
        raw = getattr(chunk, "raw", None)
        pointing = raw.get("pointing", {}) if isinstance(raw, dict) else {}
        if self._target_point_reject_reason(chunk, px):
            return False
        return True

    def _target_point_reject_reason(self, chunk,
                                     px: tuple[float, float] | None) -> str:
        """Return ``clamped`` / ``partial_bottom`` / ``partial_top`` / ``edge``.

        A bottom-clamped point is the normal LightNav response when a large
        nearby LOW object (bucket, foam box) has left the lower image edge.
        Symmetrically, a top-clamped point is the normal response when a
        RAISED target (TV/monitor on a stand) leaves the upper edge while the
        identity is locked.  Both are valid PARTIAL evidence when the
        orthogonal axis is unclamped and paired depth is available.  A clamped
        point never creates a NEW identity (candidate lock still requires
        non-clamped evidence).
        """
        if px is None:
            return "absent"
        raw = getattr(chunk, "raw", None)
        pointing = raw.get("pointing", {}) if isinstance(raw, dict) else {}
        w, h = self._current_frame_size(chunk)
        scale_x = w / max(1.0, float(self.s.image_width))
        scale_y = h / max(1.0, float(self.s.image_height))
        margin = float(getattr(self.s, "target_edge_margin_px", 12.0))
        margin_x = margin * max(0.5, scale_x)
        margin_y = margin * max(0.5, scale_y)
        try:
            x, y = float(px[0]), float(px[1])
        except (TypeError, ValueError, IndexError):
            return "invalid"
        horizontal_ok = margin_x <= x <= w - margin_x
        top_ok = y >= margin_y
        bottom_ok = y <= h - margin_y
        if (not isinstance(pointing, dict)
                or not bool(pointing.get("opos_clamped", False))):
            if horizontal_ok and top_ok and bottom_ok:
                return ""
            return "edge"
        if (bool(getattr(self.s, "target_accept_bottom_clamped", True))
                and horizontal_ok and top_ok and not bottom_ok):
            return "partial_bottom"
        if (bool(getattr(self.s, "target_accept_top_clamped", True))
                and self._identity_locked()
                and horizontal_ok and bottom_ok and not top_ok):
            return "partial_top"
        return "clamped"

    def _fx_norm(self) -> float:
        ci = self.camera_intrinsics
        if ci is not None:
            fx, _cx, width = float(ci[0]), float(ci[1]), float(ci[2])
            if width > 0.0:
                return fx / width
        hfov = math.radians(max(1.0, float(self.s.hfov_deg)))
        return 0.5 / max(1e-6, math.tan(0.5 * hfov))

    def _cx_norm(self) -> float:
        ci = self.camera_intrinsics
        if ci is not None and float(ci[2]) > 0.0:
            return float(ci[1]) / float(ci[2])
        return 0.5

    def _fy_norm(self) -> float:
        ci = self.camera_intrinsics
        if ci is not None and len(ci) >= 3 and float(ci[2]) > 0.0:
            fy = float(ci[4]) if len(ci) > 4 and float(ci[4]) > 0.0 else float(ci[0])
            return fy / float(ci[2])
        return self._fx_norm()

    def _cy_norm(self) -> float:
        ci = self.camera_intrinsics
        if ci is not None and len(ci) > 5 and float(ci[2]) > 0.0:
            cy = float(ci[5]) if float(ci[5]) > 0.0 else 0.5 * float(ci[2])
            return cy / float(ci[2])
        return 0.5

    def _target_geometry(self, px: tuple[float, float], depth_m: float,
                         capture_pose: TimedPose | None,
                         frame_size: tuple[float, float]):
        """Triangulate an aligned-depth pixel into camera/robot/odom frames.

        Returns ``None`` when the camera projection is not numerically usable.
        The 2D covariance is a conservative range/cross-range estimate from
        depth, pixel and odometry uncertainties; it is fused, not averaged by
        ad-hoc heuristics.
        """
        if depth_m is None:
            return None
        depth = float(depth_m)
        if not math.isfinite(depth) or depth <= 0.05:
            return None
        pose = capture_pose
        if pose is None:
            return None
        w, h = (float(frame_size[0]), float(frame_size[1]))
        fx, fy = self._fx_norm(), self._fy_norm()
        cx, cy = self._cx_norm(), self._cy_norm()
        u_norm = float(px[0]) / max(1.0, w)
        v_norm = float(px[1]) / max(1.0, h)
        if not all(math.isfinite(v) for v in (u_norm, v_norm, fx, fy, cx, cy)):
            return None
        if fx <= 0.0 or fy <= 0.0:
            return None

        # Camera optical frame: x right, y down, z forward.
        cam_x = depth * (u_norm - cx) / fx
        cam_y = depth * (v_norm - cy) / fy
        cam_z = depth
        # Robot frame: x forward, y left, z up.  The D435i has no measured
        # base_link extrinsic in this runtime; the documented camera offsets
        # are applied in the planar robot frame.
        body_forward = cam_z + float(getattr(self.s, "camera_forward_offset_m", 0.0))
        body_left = -cam_x + float(getattr(self.s, "camera_left_offset_m", 0.0))
        target_height = (float(getattr(self.s, "camera_height_m", 0.35))
                          - cam_y)
        odom = _project_body_to_odom([(body_forward, body_left, 0.0)], pose)
        if not odom:
            return None
        odom_x, odom_y, _ = odom[0]
        target_position = (float(odom_x), float(odom_y), float(target_height))

        horizontal_range = math.hypot(body_forward, body_left)
        depth_std = max(0.01, float(getattr(self.s, "target_depth_std_m", 0.12)))
        pixel_std_px = max(0.5, float(getattr(self.s, "target_pixel_std_px", 8.0)))
        odom_std = max(0.01, float(getattr(self.s, "target_odom_std_m", 0.25)))
        yaw_std = max(0.001, float(getattr(self.s, "target_odom_yaw_std_rad", 0.08)))
        # fx/fy are normalized by the image width here; convert the pixel
        # standard deviation to the same normalized focal length.
        angular_std = max(1e-5, pixel_std_px / max(1.0, w) / fx)
        var_range = depth_std ** 2 + max(0.05, horizontal_range * angular_std) ** 2
        var_cross = max(0.05, horizontal_range * angular_std) ** 2
        var_odom = odom_std ** 2 + (abs(math.sin(yaw_std)) * horizontal_range) ** 2
        measurement_covariance = [[var_range + var_odom, 0.0],
                                  [0.0, var_cross + var_odom]]
        observation = {
            "world_x": round(float(odom_x), 4),
            "world_y": round(float(odom_y), 4),
            "world_z": round(float(target_height), 4),
            "camera_x_right_m": round(cam_x, 4),
            "camera_y_down_m": round(cam_y, 4),
            "camera_z_forward_m": round(cam_z, 4),
            "robot_x_forward_m": round(body_forward, 4),
            "robot_y_left_m": round(body_left, 4),
            "robot_z_up_m": round(target_height, 4),
            "depth_m": round(depth, 4),
            "u_norm": round(u_norm, 5),
            "v_norm": round(v_norm, 5),
            "frame_width": int(round(w)),
            "frame_height": int(round(h)),
            "measurement_covariance": [[round(v, 6) for v in row]
                                      for row in measurement_covariance],
        }
        return {
            "camera_position": (cam_x, cam_y, cam_z),
            "robot_position": (body_forward, body_left, target_height),
            "odom_position": target_position,
            "observation": observation,
            "measurement_covariance": measurement_covariance,
        }

    def _project_target_pixel(self, chunk, _now: float) -> list[float] | None:
        """Project the last metric target observation into the CURRENT image.

        Returns None when no geometric prediction is available.  A None
        projection must never cause an identity reset.
        """
        obs = self.target_memory.last_valid_target_observation
        pose = self._last_chunk_capture_pose or self.odom_pose
        if obs is None or pose is None:
            return None
        try:
            x = float(obs["world_x"]); y = float(obs["world_y"])
            z = float(obs["world_z"])
        except (KeyError, TypeError, ValueError):
            return None
        try:
            bx, by, _byaw = project_odom_to_body([(x, y, 0.0)], pose)[0]
        except (IndexError, ValueError, TypeError):
            return None
        bx, by = float(bx), float(by)
        horizontal_range = math.hypot(bx, by)
        if bx <= 0.25 or horizontal_range <= 0.25:
            return None
        fx, cx = self._fx_norm(), self._cx_norm()
        fy, cy = self._fy_norm(), self._cy_norm()
        bearing = math.atan2(by, bx)
        half_fov = math.radians(max(1.0, float(self.s.hfov_deg))) * 0.5
        if abs(bearing) >= half_fov - 0.05:
            return None
        u_norm = cx - math.tan(bearing) / fx
        v_norm = (cy + (z - float(self.s.camera_height_m))
                  / (horizontal_range * fy))
        if not all(math.isfinite(v) for v in (u_norm, v_norm)):
            return None
        w, h = self._current_frame_size(chunk)
        return [u_norm * w, v_norm * h]

    def _target_association_tolerance(self, chunk, projected,
                                       _now: float) -> float:
        w, _h = self._current_frame_size(chunk)
        scale = max(1.0, w / max(1.0, float(self.s.image_width)))
        base = float(getattr(self.s, "target_assoc_base_px", 40.0)) * scale
        cap = float(getattr(self.s, "target_assoc_max_px", 180.0)) * scale
        if projected is None:
            return min(cap, max(base, float(self.s.lock_tol_px) * scale))
        try:
            ref = (float(projected[0]), float(projected[1]))
            current = (float(self.target_memory.last_valid_point[0]),
                       float(self.target_memory.last_valid_point[1]))
        except (TypeError, ValueError, IndexError):
            return min(cap, max(base, float(self.s.lock_tol_px) * scale))
        # Motion is measured in the source image.  Convert it to the current
        # image before applying the gain, so resolution changes cannot inflate
        # the association window.
        stored_w, _stored_h = self._current_frame_size(chunk)
        last_w = stored_w
        obs = self.target_memory.last_valid_target_observation
        if isinstance(obs, dict) and obs.get("frame_width"):
            last_w = float(obs["frame_width"])
        motion_scale = stored_w / max(1.0, last_w)
        motion_px = math.hypot(ref[0] - current[0], ref[1] - current[1])
        motion_scale = motion_px * motion_scale
        return min(cap, max(base, base + motion_scale * float(getattr(
            self.s, "target_assoc_motion_gain", 0.75))))

    def _record_target_observation(self, px: tuple[float, float], pair,
                                   rgb_stamp: int,
                                   depth: float | None = None,
                                   quality: float = 1.0) -> None:
        """Update Target Memory only from a point accepted by the lock."""
        if px is None:
            return
        mem = self.target_memory
        pose = self._last_chunk_capture_pose or self.odom_pose
        w, h = self._current_frame_size(self._last_chunk)
        u_norm = float(px[0]) / max(1.0, w)
        v_norm = float(px[1]) / max(1.0, h)
        if depth is None and pair is not None:
            depth = self._sample_target_depth(px, pair[3])
        if depth is None:
            return
        geometry = self._target_geometry(px, depth, pose, (w, h))
        if geometry is None:
            return
        new_pos = geometry["odom_position"]
        # A locked target is static in odom: a visual-point update must stay
        # consistent with the remembered position.  A tracking point that slips
        # off the object (e.g. onto the floor/background) samples a far depth
        # (measured 1.29 -> 3.27 m) and teleports the position metres away, so
        # the controller believes the target is far, the near-target depth-gate
        # relaxation stops applying and the robot stalls.  Reject such updates.
        new_pos = geometry["odom_position"]
        if mem.identity_locked:
            old_pos = mem.target_position_odom
            if old_pos is not None and len(old_pos) >= 2:
                assoc_max = float(getattr(self.s, "target_xy_update_max_m", 0.25))
                if self._lock_position_clipped:
                    assoc_max = max(
                        assoc_max,
                        float(getattr(self.s, "target_semantic_assoc_max_m", 0.8)))
                if math.dist(old_pos[:2], new_pos[:2]) > assoc_max:
                    self._chain_event(
                        "target_point_rejected", reason="metric_association_outlier",
                        point=[float(px[0]), float(px[1])],
                        depth_m=round(float(depth), 3),
                        candidate_odom=[round(float(v), 3) for v in new_pos[:2]],
                        memory_odom=[round(float(v), 3) for v in old_pos[:2]],
                        assoc_max_m=round(assoc_max, 3),
                        target_identity=getattr(mem, "target_identity", ""))
                    return
            z = float(new_pos[2]) if len(new_pos) > 2 else 0.0
            z_min = float(getattr(self.s, "target_position_min_height_m", -0.05))
            z_max = float(getattr(self.s, "target_position_max_height_m", 3.0))
            if not math.isfinite(z) or z < z_min or z > z_max:
                self._chain_event(
                    "target_point_rejected", reason="implausible_height",
                    height_m=round(z, 3), point=[float(px[0]), float(px[1])],
                    depth_m=round(float(depth), 3),
                    target_identity=getattr(mem, "target_identity", ""))
                return
            # Edge / top-clipped tracking pixel: refresh liveness only, never XY.
            margin = float(getattr(self.s, "target_xy_edge_margin_frac", 0.12))
            if (u_norm < margin or u_norm > 1.0 - margin
                    or v_norm < margin or v_norm > 1.0 - margin):
                self._chain_event(
                    "target_point_rejected", reason="edge_point",
                    point=[float(px[0]), float(px[1])],
                    depth_m=round(float(depth), 3),
                    target_identity=getattr(mem, "target_identity", ""))
                mem.last_seen_mono = float(self._clock())
                return
        observation = dict(geometry["observation"])
        observation.update({
            "depth_stamp_ns": (int(pair[1]) if isinstance(pair, (tuple, list))
                               and len(pair) >= 2 else 0),
            "rgb_stamp_ns": int(rgb_stamp),
        })
        mem.last_valid_point = (float(px[0]), float(px[1]))
        mem.target_pixel_uv = (float(px[0]), float(px[1]))
        mem.target_depth_m = float(depth)
        mem.target_position_camera = tuple(geometry["camera_position"])
        mem.target_position_robot = tuple(geometry["robot_position"])
        mem.target_position_odom = tuple(geometry["odom_position"])
        mem.last_valid_rgb_timestamp_ns = int(rgb_stamp)
        mem.last_valid_odom_pose = pose
        mem.last_valid_target_observation = observation
        if mem.identity_locked:
            mem.observe(
                now_mono=float(self._clock()), rgb_stamp_ns=int(rgb_stamp),
                pixel_uv=(float(px[0]), float(px[1])), depth_m=float(depth),
                camera_position=geometry["camera_position"],
                robot_position=geometry["robot_position"],
                odom_position=geometry["odom_position"],
                capture_pose=pose, observation=observation,
                measurement_covariance=geometry["measurement_covariance"],
                quality=quality, association_confidence=quality)
            if self._terminal_anchor_xy is not None and mem.target_position_odom is not None:
                # Terminal straight approach: keep the frozen XY; near-range
                # partial/stand-only detections may not drift the anchor.
                ax, ay = self._terminal_anchor_xy
                mem.target_position_odom = (ax, ay, mem.target_position_odom[2])
            self._refresh_position_validity()
        mem.visual_tracking = True

    def _identity_ok(self) -> bool:
        """Completion requires an established Target Memory Lock."""
        return bool(self._identity_locked())

    def _traj_stalled(self, now: float) -> bool:
        snap = self.trajectories.current
        if snap is None or snap.stop:
            return True
        ttl = float(getattr(self.s, "lightnav_chunk_ttl_s", 12.0))
        if now - snap.received_mono > ttl:
            return True
        return time_to_trajectory_end(snap, self._est_ros_time()) <= 0.05

    def _build_sweep_snapshot(self, now: float, yaw_target: float, rotate_w=None):
        from .tracker import TrackPoint, TrajectorySnapshot
        pose = self.odom_pose
        if pose is None:
            return None
        rw = rotate_w or float(self.s.rotate_w)
        span = max(1.0, abs(yaw_target - pose.yaw) / max(0.05, rw) + 1.0)
        snap = TrajectorySnapshot(
            episode=self.episode, seq=-1, capture_stamp_ns=pose.stamp_ns,
            received_mono=now,
            points=[TrackPoint(t_s=self._est_ros_time() + 0.5, x=pose.x, y=pose.y, yaw=pose.yaw),
                    TrackPoint(t_s=self._est_ros_time() + span, x=pose.x, y=pose.y, yaw=yaw_target)],
            body_waypoints=[(0.0, 0.0, 0.0), (0.0, 0.0, yaw_target - pose.yaw)],
            phase="search_sweep", stop=False, done=False, target_visible=False,
            confidence=1.0, note="local sweep", clipped=0, latency_ms=0.0,
            reanchored=False)
        snap.rotate_w = rotate_w
        return snap
        snap.rotate_w = rotate_w
        return snap

    def _depth_patch_ok(self, d, u: float, v: float) -> float | None:
        """Trusted median depth of a 9x9 patch, or None when the patch is mixed
        (surface edge / hole) at this point."""
        r = 4
        h, w = d.shape
        patch = d[max(0, int(v) - r):min(h, int(v) + r + 1),
                  max(0, int(u) - r):min(w, int(u) + r + 1)]
        if patch.size == 0:
            return None
        vmax = float(getattr(self.s, "depth_valid_max_m", 8.0))
        vals = [float(x) for x in patch.reshape(-1)
                if x == x and 0.05 < x < vmax]
        min_ratio = float(getattr(self.s, "depth_patch_min_ratio", 0.5))
        if len(vals) < min_ratio * patch.size:
            return None
        vals.sort()
        median = vals[len(vals) // 2]
        # Far-range depth noise is range-proportional: a fixed 0.35 m spread
        # rejected every detect beyond ~5 m.  Keep the strict floor and grow
        # the allowance with the measured range.
        spread = max(float(getattr(self.s, "depth_patch_max_spread_m", 0.35)),
                     float(getattr(self.s, "depth_patch_spread_frac", 0.08)) * median)
        if vals[-1] - vals[0] > spread:
            return None
        return median

    def _sample_target_depth(self, px, depth, bbox=None) -> float | None:
        """Median depth of a small patch around the CURRENT target pixel on the
        GIVEN (paired) depth frame.  None when the patch is not trustworthy:
        too few valid pixels (background hole / sky) or a depth edge inside
        the patch (the target/floor border would mix two surfaces).

        When ``bbox`` is supplied, the centre patch and probes across the box
        are all evaluated.  If several are trusted, the CLOSEST one is used:
        a black TV screen often returns the background wall behind it (e.g.
        5.7 m when the TV is ~2 m away) while its bezel/stand returns the true
        nearer surface.  Under-estimating the range makes the robot stop
        earlier (safe); over-estimating would walk past the target.
        """
        if depth is None:
            return None
        d = depth
        fw, fh = self._lock_frame
        if not fw or not fh:
            fw, fh = float(self.s.image_width), float(self.s.image_height)
        h, w = d.shape

        def to_depth_xy(p):
            return (float(p[0]) * w / fw, float(p[1]) * h / fh)

        u, v = to_depth_xy(px)
        candidates: list[float] = []
        out = self._depth_patch_ok(d, u, v)
        if out is not None:
            candidates.append(float(out))
        if bbox and len(bbox) == 4:
            try:
                x1, y1, x2, y2 = (float(b) for b in bbox)
            except (TypeError, ValueError):
                x1 = y1 = x2 = y2 = 0.0
            if (all(math.isfinite(val) for val in (x1, y1, x2, y2))
                    and x2 > x1 and y2 > y1):
                # Dense grid over the detected box: a fixed handful of probes
                # missed the solid bezel/stand between the black screen holes
                # and fell through to the background wall (measured on real
                # frames: 4.5-5.7 m for a TV ~1.5-2 m away).  Every probe must
                # still pass the same ratio/spread gates.
                xs = (0.15, 0.25, 0.35, 0.5, 0.65, 0.75, 0.85)
                ys = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
                for fx_ in xs:
                    for fy_ in ys:
                        cu, cv = to_depth_xy((x1 + (x2 - x1) * fx_,
                                              y1 + (y2 - y1) * fy_))
                        val = self._depth_patch_ok(d, cu, cv)
                        if val is not None:
                            candidates.append(float(val))
        if not candidates:
            return None
        return min(candidates)

    def target_distance_m(self) -> float | None:
        """Latest target distance estimate from the MOST RECENT in-tolerance
        opos pixel, sampled on the depth frame paired with that pixel's
        chunk (never a newer, unpaired depth map).  Pure read: the history
        that gates arrival is filled frame-by-frame in _update_identity_lock;
        a single sample is NOT trustworthy, see target_distance_valid()."""
        with self._state_lock:
            px = self._last_in_tol_px
        pair = self._last_chunk_pair
        if px is None or pair is None:
            return None
        if self.camera_intrinsics is None:
            return None
        raw = self._sample_target_depth(px, pair[3])
        if raw is None:
            return None
        # center metric: front-edge camera depth + camera_forward_offset_m
        return float(raw) + float(
            getattr(self.s, "camera_forward_offset_m", 0.0))

    def target_distance_valid(self, include_memory: bool = False) -> float | None:
        """Validated target distance: median of recent samples only when they
        agree on count (>= 2), freshness (age <= dist_sample_ttl_s), cadence
        (consecutive gaps <= dist_sample_max_gap_s) and value (spread <=
        dist_valid_spread_m).  Unvalidated estimates must never gate arrival
        or the hard stop.

        ``include_memory=True`` enables a second, explicitly validated source:
        the Kalman-fused TargetMemory.  It may be used for approach/arrival
        while the live camera is temporarily blind, and never replaces live
        samples when they are fresh.
        """
        now = self._clock()
        ttl = float(getattr(self.s, "dist_sample_ttl_s", 12.0))
        max_gap = float(getattr(self.s, "dist_sample_max_gap_s", 6.0))
        spread_lim = float(getattr(self.s, "dist_valid_spread_m", 0.2))

        def _memory_fallback() -> float | None:
            # 20261231: live samples becoming inconsistent (spread > limit) or
            # gappy near the target must NOT disable the validated memory
            # fallback used by arrival + the locked-target depth-gate
            # relaxation.  Previously only len<2 fell back; a stale 1.1 m
            # sample lingering 25 s made control_dist None, so the robot
            # braked at 0.33-0.40 m and missed a 20-30 cm stop.
            if include_memory and self._target_memory_control_ready(now):
                return self.target_memory_distance_m()
            return None

        with self._state_lock:
            self._dist_hist = [sm for sm in self._dist_hist if now - sm[0] <= ttl]
            if len(self._dist_hist) < 2:
                return _memory_fallback()
            vals = [sm[3] for sm in self._dist_hist]
            if max(vals) - min(vals) > spread_lim:
                return _memory_fallback()
            for a, b in zip(self._dist_hist, self._dist_hist[1:]):
                if b[0] - a[0] > max_gap:
                    return _memory_fallback()
            ordered = sorted(vals)
            return ordered[len(ordered) // 2]

    def target_distance_for_control(self) -> float | None:
        """Distance accepted by the approach controller: live first, memory fallback."""
        return self.target_distance_valid(include_memory=True)

    def target_body_xy(self, include_memory: bool = False) -> tuple[float, float] | None:
        dist = self.target_distance_m()
        if dist is None:
            if include_memory and self._target_memory_control_ready():
                return self.target_memory_body_xy()
            return None
        if self.camera_intrinsics is None:
            return None
        fx, cx, _w = self.camera_intrinsics
        with self._state_lock:
            px = self._last_in_tol_px
        if px is None:
            return None
        depth = self._last_chunk_pair[3] if self._last_chunk_pair else self.depth_ref
        if depth is None:
            return None
        fw, fh = self._lock_frame
        if not fw or not fh:
            fw, fh = float(self.s.image_width), float(self.s.image_height)
        u = px[0] * depth.shape[1] / fw
        bearing = math.atan2(cx - u, fx)     # +left
        return (dist * math.cos(bearing), dist * math.sin(bearing))

    @staticmethod
    def _same_recovery_target(old_sub, new_sub) -> bool:
        """Conservative association: a recovery plan is not a new mission.

        Preserve spatial memory only for target-oriented steps with matching
        object words. Different landmarks and navigation steps must reset it.
        """
        import re
        allowed = {"APPROACH", "ARRIVE", "CONFIRM_TARGET"}
        if old_sub is None or new_sub is None:
            return False
        if old_sub.type not in allowed or new_sub.type not in allowed:
            return False
        ignored = set("approach arrive stop before at the a an to go move hold position meters meter m avoid obstacles please find confirm target towards slowly".split())
        def words(text):
            return {w for w in re.findall(r"[a-z]+|[\u4e00-\u9fff]+", text.lower())
                    if w not in ignored}
        a, b = words(old_sub.instruction), words(new_sub.instruction)
        return bool(a and b and len(a & b) / len(a | b) >= 0.6)

    @staticmethod
    def _plan_keeps_target(plan, memory) -> bool:
        """True when a replanned plan still refers to the same target object.

        A replan after search exhaustion / arrival timeout is a recovery inside
        the same mission.  Wiping a locked 3D target memory there forces the
        robot to search and re-lock from scratch even after walking most of
        the way.  Keep the memory when the new plan text still mentions the
        locked identity, goal words, or object-name shingles.
        """
        import re
        if plan is None or memory is None or not getattr(memory, "identity_locked", False):
            return False
        subs = getattr(plan, "subtasks", None) or []
        text = " ".join(str(getattr(s, "instruction", "") or "")
                        for s in subs).lower()
        if not text.strip():
            return False
        sources = (getattr(memory, "target_identity", ""),
                   getattr(memory, "original_instruction", ""),
                   getattr(memory, "target_name", ""),
                   getattr(memory, "target_description", ""))
        tokens = set()
        for src in sources:
            low = str(src or "").lower()
            tokens.update(w for w in re.findall(r"[a-z]{3,}", low))
            for run in re.findall(r"[\u4e00-\u9fff]+", low):
                if len(run) >= 2:
                    tokens.add(run)
                if len(run) > 3:
                    for i in range(len(run) - 1):
                        tokens.add(run[i:i + 2])
        tokens -= {"the", "and", "for", "with", "this", "that", "into",
                   "from", "target", "avoid", "while", "keep", "find"}
        return any(tok and tok in text for tok in tokens)

    async def _replan_after_error(self, now: float, frame, reason: str) -> None:
        self.last_chunk_error = reason
        recovery_mission = self.mission_id
        recovery_version = self.state_version
        recovery_sub = self.planner.current
        recovery_memory = self.target_memory
        from .protocol import FastFeedback
        fb = FastFeedback(self.mission_id, self.subtask_index + 1, status="FAILED",
                          need_replan=True, reason=reason)
        self.planner.results.append(fb.to_dict())
        jpeg = frame.jpeg_b64 if bool(getattr(self.s, "slowbrain_vision", False)) else None
        self._slow_event_rate.append(now)
        event = SlowEvent(
            event_id=f"{self.mission_id}:REPLAN:{self._slow_event_seq}:{reason}",
            event_type="REPLAN", dedupe_key=f"replan:{reason}",
            created_mono=now, created_state_version=self.state_version,
            mission_id=self.mission_id, subtask_index=self.subtask_index,
            frame_id=int(frame.stamp_ns if frame is not None else 0),
            status="RUNNING", started_mono=now,
            payload={"target_memory_action": "PENDING_ASSOCIATION", "reason": reason},
        )
        self._slow_event_seq += 1
        self._slow_event_audit.append(event.to_dict())
        plan = await self.planner.replan(fb, jpeg)
        if (self.mission_id != recovery_mission
                or self.state_version != recovery_version):
            self.last_infer_result = "stale_replan"
            return
        next_sub = plan.subtasks[0] if plan.subtasks else None
        preserve = (recovery_memory.identity_locked
                    and (self._same_recovery_target(recovery_sub, next_sub)
                         or self._plan_keeps_target(plan, recovery_memory)))
        event.payload["target_memory_action"] = "PRESERVE" if preserve else "RESET"
        event.status = "COMPLETED"; event.completed_mono = self._clock()
        event.decision = {"decision": "REPLAN", "source": plan.source,
                           "subtasks": plan.count, "reason": reason}
        self._record_slow_event(event)
        self.subtask_index = 0
        self.subtask_total = plan.count
        self.instruction = plan.subtasks[0].instruction if plan.subtasks else self.instruction
        self.trajectories.clear()
        self.tracker.reset()
        self.state_version += 1
        self._apply_subtask(self.instruction)
        self._last_chunk = None
        self._last_chunk_pair = None
        self._search_snap = None
        # Clear old pixels/visibility even when preserving the metric target.
        self._reset_identity()
        if preserve:
            self.target_memory = recovery_memory
            self.target_memory.visual_tracking = False
            self._mark_visibility_lost()
            self._refresh_position_validity(self._clock())
            self._chain_event("replan_target_memory_preserved",
                              target_identity=recovery_memory.target_identity)
        self._arrive_started_mono = None
        self._arrive_close_since = None
        if self.policy is not None:
            self.policy.reset()
        self.last_infer_result = "replan"

    async def infer_once_explore(self, now: float) -> None:
        sub = self.planner.current
        frame = self.frames.latest()
        if sub is None or frame is None or self.fast is None:
            return
        action_instruction = sub.instruction
        if (self.target_memory.identity_locked
                and self.target_memory.confirmation_source == "DEEPSEEK_BBOX"):
            body_xy = self.target_memory_body_xy()
            if body_xy is not None:
                bx, by = body_xy
                distance = math.hypot(bx, by)
                bearing_deg = math.degrees(math.atan2(by, bx))
                action_instruction += (
                    f"\nDeepSeek已确认并锁定目标：{self.task_instruction}。"
                    f"当前RGB-D/里程计融合估计目标在机体坐标 x={bx:.2f}m, "
                    f"y={by:.2f}m，距离约{distance:.2f}m，方位{bearing_deg:.1f}度。"
                    f"请结合最新图像连续接近该已锁定目标，不要切换到相似物体；"
                    f"到目标前{self._target_stop_distance():.2f}m减速并停止。"
                )
        capture = self.odom.at(frame.stamp_ns, self.s.odom_match_max_gap_s)
        if capture is None:
            return
        capture_pose, _gap = capture
        # RGB-D pairing is captured with the REQUEST frame: the reply's opos
        # pixel refers to this frame, so the depth must be the one taken at
        # this moment (within rgbd_pair_max_gap_s) - never a newer map that
        # arrived during inference (P1-2).
        pair = self._match_rgbd_pair(int(frame.stamp_ns))
        self._chain_event("rgbd_pair", rgb_stamp=int(frame.stamp_ns),
                          depth_stamp=(pair[1] if pair else None),
                          gap_s=(round(pair[2], 3) if pair else None))
        import asyncio as _asyncio
        self.inflight = True
        self.last_infer_mono = now
        req_mono = now          # request-side clock for the stale-reply gate
        req_mission = self.mission_id
        req_version = self.state_version
        try:
            if bool(getattr(self.fast, "blocking_io", True)):
                chunk = await _asyncio.to_thread(
                    self.fast.request_chunk, self.mission_id, self.subtask_index + 1,
                    action_instruction, frame.jpeg_b64)
            else:
                chunk = self.fast.request_chunk(
                    self.mission_id, self.subtask_index + 1,
                    action_instruction, frame.jpeg_b64)
        finally:
            self.inflight = False
        if (self.mission_id != req_mission or self.state_version != req_version
                or self.state[0] not in ("RUNNING", "PLANNING")):
            self.stale_replies += 1
            self.last_infer_result = "stale_task_reply"
            return
        self.last_latency_ms = float(chunk.latency_ms or 0.0)
        if not chunk.ok:
            await self._replan_after_error(now, frame, chunk.error)
            return
        if (self._interrupt_mono is not None
                and req_mono < self._interrupt_mono):
            # reply was requested BEFORE the last search interrupt: its
            # camera view predates the re-acquisition -> stale vision, drop
            self.stale_replies += 1
            self._chain_event("stale_reply_dropped",
                              req_mono=round(req_mono, 3),
                              interrupt_mono=round(self._interrupt_mono, 3))
            self.last_infer_result = "stale"
            return
        # A delayed camera-relative turn cannot be reinterpreted at a new
        # heading. Hold and request a fresh view instead of re-anchoring it.
        current_pose = self.odom_pose
        if current_pose is not None:
            drift = abs(wrap_angle(current_pose.yaw - capture_pose.yaw))
            if drift > float(self.s.reanchor_yaw_rad):
                self.stale_replies += 1
                self.trajectories.clear()
                self.tracker.reset()
                self._chain_event("stale_heading_reply_dropped",
                                  yaw_drift_rad=round(drift, 3))
                self.last_infer_result = "stale_heading"
                return
        from .protocol import Prediction
        rows = self._clamp_pivot_rows(chunk.rows)
        pred = Prediction(waypoints=rows, phase=f"lightnav:{sub.type}",
                          stop=chunk.stop, done=False, target_visible=chunk.visible,
                          note=f"apos={chunk.apos_state}", confidence=1.0, raw_ok=True)
        self.last_chunk_error = ""
        self._last_chunk = chunk
        self._last_chunk_pair = pair
        self._last_chunk_rgb_stamp = int(frame.stamp_ns)
        self._last_chunk_capture_pose = capture_pose
        self._update_identity_lock(chunk, pair, int(frame.stamp_ns), capture_pose)
        if self._try_complete_explore(chunk):
            return
        # Late-reply compensation identical to the legacy path: re-anchor the
        # same body-frame rows onto the CURRENT pose when everything sits behind
        # the dog or the heading drifted (LightNav rows are capture-frame poses).
        reanchor_pose = None
        now_pose = self.odom_pose
        if now_pose is not None:
            odom_pts = project_body_to_odom(pred.waypoints, capture_pose)
            body_now = project_odom_to_body(odom_pts, now_pose)
            all_behind = not any(bx >= 0.05 for bx, by, _byaw in body_now)
            yaw_delta = abs(wrap_angle(now_pose.yaw - capture_pose.yaw))
            if all_behind or yaw_delta > float(self.s.reanchor_yaw_rad):
                reanchor_pose = now_pose
        self.seq += 1
        snap = self.trajectories.update(
            prediction=pred, body_waypoints=pred.waypoints,
            capture_pose=capture_pose, capture_stamp_ns=frame.stamp_ns,
            seq=self.seq, received_mono=self._clock(), latency_ms=self.last_latency_ms,
            anchor_time_s=self._est_ros_time(), reanchor_pose=reanchor_pose)
        self._chain_event(
            "chunk", raw=chunk.raw,
            capture=[round(capture_pose.x, 3), round(capture_pose.y, 3),
                     round(capture_pose.yaw, 3)],
            body_rows=[[round(v, 3) for v in r] for r in chunk.rows],
            # rows AS EXECUTED (pivot-clamped); pivot_clamp events carry the
            # original vs clamped target yaw, ticks carry the odom yaw delta
            executed_rows=[[round(v, 3) for v in r] for r in rows],
            odom_rows=[[round(p.x, 3), round(p.y, 3), round(p.yaw, 3),
                        round(p.t_s, 2)] for p in (snap.points if snap else [])])
        self.last_infer_result = "ok"

    def _clamp_pivot_rows(self, rows) -> list:
        """Execution-layer pivot limiter (measured: model pivot chunks span
        148-162 deg each -> the dog accumulated >2000 deg of in-place spin and
        swept freshly locked targets out of view every cycle). PURE-PIVOT
        chunks (all rows at ~the current position, no forward travel) get
        their cumulative yaw clamped to +-max_pivot_yaw_deg. Travel chunks
        (normal translation + small heading corrections) and pivots already
        within the cap pass through untouched. Rows are clamped, NEVER
        dropped: the pivot completes at the cap and the remaining rows
        register as reached at the current position (no stale row, no
        mis-consumed forward motion)."""
        if not rows:
            return []
        cap = math.radians(float(getattr(self.s, "max_pivot_yaw_deg", 30.0)))
        in_place = float(getattr(self.s, "in_place_turn_m", 0.06))
        yaws = [float(r[2]) for r in rows]
        if (max(yaws) - min(yaws) <= cap
                or not all(abs(float(r[0])) <= in_place and abs(float(r[1])) <= in_place
                           for r in rows)):
            return [(float(r[0]), float(r[1]), float(r[2])) for r in rows]
        # rebuild the pivot ramp toward the capped heading: rows stay a
        # monotonic 0 -> signed(cap) sweep so the tracker's pivot detector
        # still fires and rotates EXACTLY to the cap (per-chunk spin bound)
        target = math.copysign(cap, yaws[-1])
        n = float(len(rows))
        clamped = [(float(r[0]), float(r[1]), target * (i + 1) / n)
                   for i, r in enumerate(rows)]
        self._chain_event("pivot_clamp",
                          orig_last_yaw=round(yaws[-1], 3),
                          clamped_last_yaw=round(clamped[-1][2], 3),
                          cap_deg=round(math.degrees(cap), 1),
                          odom_yaw=(None if self.odom_pose is None
                                    else round(self.odom_pose.yaw, 3)))
        return clamped

    def _try_complete_explore(self, chunk) -> bool:
        """Subtask completion from LightNav feedback (system-supported criterion)."""
        sub = self.planner.current
        if sub is None:
            return False
        if sub.type in ("TURN_LEFT", "TURN_RIGHT"):
            return False  # only measured odometry may complete explicit turns
        streak = int(self.fast.target_streak) if self.fast is not None else 0
        # Identity verification uses the ENGINE streak (frozen across blank
        # chunks, reset only on out-of-tolerance pixels); the adapter streak
        # resets on every non-point reply and starves completion when the
        # model's visibility flickers between chunks.
        lock_ok = self._identity_ok()
        dist = self.target_distance_valid()
        arrive_r = self._target_arrive_radius()
        complete = False
        why = ""
        if sub.type in SEARCH_INTENT_TYPES:
            complete = lock_ok
            why = "identity_locked"
        elif sub.type == "APPROACH":
            # Blind approach: with a locked identity the validated memory
            # distance is accepted here (the live-only ``dist`` is None once
            # the target leaves the frame); ARRIVE still latches separately.
            ctrl_dist = self.target_distance_for_control()
            dist_ok = ctrl_dist is not None and ctrl_dist <= arrive_r * 1.5
            vis = bool(chunk.visible) and lock_ok
            if dist_ok:
                complete = bool(chunk.stop) or vis or lock_ok
                why = "approach_close_evidence"
            else:
                # stop alone is NOT arrival: need movement evidence + live target
                complete = (dist is None and bool(chunk.stop) and vis
                            and self.subtask_elapsed_m() >= 0.25)
                why = "approach_stop_evidence"
        elif sub.type == "ARRIVE":
            # P1-5: reliable distance evidence is MANDATORY; the model stop only
            # corroborates it.  Unknown distance must never end the mission.
            dist_ok = dist is not None and dist <= arrive_r
            complete = bool(chunk.stop) and dist_ok
            why = "arrive_stop_and_distance"
        else:  # TURN_* / PASS_DOOR / NAV: model stop ends the subtask
            complete = bool(chunk.stop)
            why = "model_stop"
        if not complete:
            return False
        return self._complete_subtask(sub, dist, why, streak)

    def _complete_subtask(self, sub, dist, why: str, streak: int = 0) -> bool:
        """Record completion + advance the plan.  The final subtask ends the
        mission; ending on ARRIVE additionally sets the ARRIVED latch (P1-1):
        every later tick stays zero-velocity and stale chunks are rejected."""
        self._chain_event("subtask_done", type=sub.type, target_found=streak > 0,
                          target_dist_m=(round(dist, 2) if dist is not None else None),
                          lock_streak=self._lock_streak, why=why)
        from .protocol import FastFeedback
        fb = FastFeedback(self.mission_id, self.subtask_index + 1, status="COMPLETED",
                          target_found=streak > 0,
                          target_identity=sub.instruction if sub.type in
                          ("EXPLORE", "CONFIRM_TARGET") else None,
                          target_position=self.target_body_xy(),
                          need_replan=False, reason=sub.success_condition or why)
        self.planner.record_completion(fb, arrival_pose=self.odom_pose,
                                       displacement_m=self.subtask_elapsed_m())
        nxt = self.planner.advance()
        self.state_version += 1
        self._last_chunk = None
        self._last_chunk_pair = None
        self._arrive_close_since = None
        self.pending_action = ""
        self._action_done = False
        if nxt is None:
            self.state = ("TASK_DONE", "")
            self.arrived_latched = sub.type == "ARRIVE"
            self._reset_identity()
            self._chain_event("task_done", type=sub.type, latched=self.arrived_latched)
            self.trajectories.clear()
            self._search_snap = None
            self.tracker.reset()
            if self.policy is not None:
                self.policy.reset()
            self.inflight = False
            self.last_infer_result = "task_done"
            return True
        self.subtask_index += 1
        self.instruction = nxt.instruction
        self._arrive_started_mono = None
        self._apply_subtask(nxt.instruction)
        self.last_infer_result = "subtask_done"
        return True

    async def _check_arrival(self, now: float, sub) -> bool:
        """Chunk-independent arrival logic (P1-1/P1-5).  Returns True when this
        scheduler cycle was consumed (mission latched, or timeout replan/fail).

        * ARRIVE + validated distance <= arrive_radius_m sustained for
          arrive_latch_confirm_s -> completion via distance evidence (the model
          stop is NOT required) -> TASK_DONE + ARRIVED latch.
        * ARRIVE for arrive_timeout_s without distance evidence -> stop motion,
          notify the slow brain (replan); the second attempt fails the mission.
          A timeout is never disguised as TASK_DONE."""
        s = self.s
        if sub.type not in ("APPROACH", "ARRIVE"):
            return False
        if sub.type == "ARRIVE" and self._arrive_started_mono is None:
            self._arrive_started_mono = now
        dist = self.target_distance_valid()
        arrive_r = self._target_arrive_radius()
        stop_r = max(float(getattr(s, "arrive_stop_m", .45)),
                     self._target_stop_distance())
        control_dist = self.target_distance_for_control()
        memory_ok = self._target_memory_control_ready(now)
        # evidence must come from a VISIBLE, locked target: stale samples from
        # before an occlusion may never complete the arrival (P1-4/P1-5).  A
        # spatially valid TargetMemory is the explicit replacement for the live
        # visual channel, not a stale sample.
        # Memory-based arrival evidence uses arrive_radius_m, not stop_r:
        # the depth safety gate itself halts at stop_gap_m + robot_length/2
        # (~0.56 m), which can be larger than stop_r (0.50 m).  Requiring
        # <= stop_r here deadlocks ARRIVE in DEPTH_STOP with a locked target.
        vis_ok = (self._target_visibility(now) == "TRACKING"
                  or (memory_ok
                      and self.target_memory_distance_m() is not None
                      and self.target_memory_distance_m() <= arrive_r))
        close = (control_dist is not None and control_dist <= stop_r
                 and self._identity_ok() and vis_ok)
        if sub.type == "ARRIVE":
            if (control_dist is not None and control_dist <= arrive_r
                    and self._identity_ok() and vis_ok):
                if self._arrive_close_since is None:
                    self._arrive_close_since = now
                elif now - self._arrive_close_since >= float(
                        getattr(s, "arrive_latch_confirm_s", 1.5)):
                    self._complete_subtask(
                        sub, control_dist,
                        ("arrive_target_memory_distance"
                         if memory_ok and self._target_visibility(now) != "TRACKING"
                         else "arrive_distance_evidence"))
                    return True
            else:
                self._arrive_close_since = None
            timeout_s = float(getattr(s, "arrive_timeout_s", 30.0))
            if (self._arrive_started_mono is not None
                    and now - self._arrive_started_mono >= timeout_s):
                return await self._arrive_timeout(now)
            return False
        # APPROACH: track the close-distance sustain (telemetry / early brake);
        # the per-tick hard stop in compute_tick already zeroes motion <= stop_r
        if close:
            if self._arrive_close_since is None:
                self._arrive_close_since = now
        else:
            self._arrive_close_since = None
        return False

    async def _arrive_timeout(self, now: float) -> bool:
        self._arrive_timeouts += 1
        dist = self.target_distance_valid()
        self._chain_event("arrive_timeout", attempt=self._arrive_timeouts,
                          dist_valid=(dist is not None),
                          dist_m=(round(dist, 2) if dist is not None else None))
        # stop motion first: no stale rows may survive the escape
        self.trajectories.clear()
        self._search_snap = None
        self._last_chunk = None
        self._last_chunk_pair = None
        self.tracker.reset()
        self._arrive_started_mono = None
        self._arrive_close_since = None
        if self._arrive_timeouts >= 2:
            self.state = ("TASK_FAILED", "arrive_timeout_no_distance_evidence")
            self._reset_identity()
            self.inflight = False
            self.last_infer_result = "arrive_failed"
            return True
        frame = self.frames.latest()
        await self._replan_after_error(now, frame,
                                       "arrive_timeout_no_distance_evidence")
        return True

    # ------------------------------------------------------- door skill mapping
    def _update_skill_for_current_subtask(self, prev_skill: str = "") -> None:
        if not bool(getattr(self.s, "door_enabled", False)) or self.door_sm is None:
            self.current_skill = "NAV"
            self.skill_indices = []
            self._door_last_logged_state = "IDLE"
            return
        plan = self.slow.plan
        subtasks = plan.subtasks if plan is not None else []
        info = plan_skill_for(subtasks, self.slow.idx)
        skill = info["skill"]
        self.current_skill = skill
        self.skill_indices = list(info["indices"])
        now = float(self._clock())
        sm = self.door_sm
        if skill == "PASS_DOOR":
            if (prev_skill == "FIND_TARGET_DOOR" and sm.active
                    and sm.tracker.track is not None):
                # FIND locked the door locally: keep the same track and continue
                sm.set_allow_cross(True)
                self._door_last_logged_state = sm.state
            else:
                self.door_sm = DoorTraversalStateMachine(self.s)
                self.door_sm.start(now, allow_cross=True)
                self._door_last_logged_state = "IDLE"
                self._door_obs_pending = []
        elif skill == "APPROACH_ONLY":
            if not (prev_skill == "FIND_TARGET_DOOR" and sm.active and sm.tracker.track is not None):
                self.door_sm = DoorTraversalStateMachine(self.s)
                self.door_sm.start(now, allow_cross=False)
                self._door_last_logged_state = "IDLE"
                self._door_obs_pending = []
            else:
                sm.set_allow_cross(False)
        elif skill == "FIND_TARGET_DOOR":
            if not (sm.active and sm.state in (DOOR_SEARCH, DOOR_APPROACH)):
                self.door_sm = DoorTraversalStateMachine(self.s)
                self.door_sm.start(now, allow_cross=False)
                self._door_last_logged_state = "IDLE"
                self._door_obs_pending = []
        else:
            if sm.active:
                sm.stop()
            self._door_last_logged_state = "IDLE"

    def _door_skill_active(self) -> bool:
        return (bool(getattr(self.s, "door_enabled", False))
                and self.nav_mode != "explore"
                and self.door_sm is not None and self.door_sm.active)

    # ------------------------------------------------------- door sensors in
    def ingest_door_sensors(self, now_mono: float, observations=None, *,
                            lidar_valid: bool | None = None,
                            depth_valid: bool | None = None,
                            lidar_metrics: dict | None = None,
                            depth_metrics: dict | None = None) -> None:
        """Feed door perception results from the node (lidar clouds / depth)."""
        if observations:
            self._door_obs_pending.extend(list(observations))
        if lidar_valid is not None:
            self._door_lidar_valid = (float(now_mono), bool(lidar_valid))
        if depth_valid is not None:
            self._door_depth_valid = (float(now_mono), bool(depth_valid))
        if lidar_metrics is not None:
            self._door_lidar_metrics = dict(lidar_metrics)
        if depth_metrics is not None:
            self._door_depth_metrics = dict(depth_metrics)

    def _expected_bearing_rad(self, now: float) -> float | None:
        # A waypoint may describe a detour. Only an explicit image selection
        # authorizes associating door posts, in the capture camera frame.
        if self._visual_door is None or self.odom_pose is None:
            return None
        version, capture, angle, received = self._visual_door
        pose = self.odom_pose
        if (version != self.state_version or now - received > self.s.door_selection_ttl_s
                or math.hypot(pose.x - capture.x, pose.y - capture.y) > 0.15):
            return None
        bearing = wrap_angle(angle + capture.yaw - pose.yaw)
        return bearing if abs(bearing) <= math.radians(self.s.hfov_deg / 2) else None

    def _door_depth_ok(self, now_mono: float) -> bool:
        if self._door_depth_valid is None:
            return True
        t, ok = self._door_depth_valid
        if float(now_mono) - t > float(self.s.sensor_stale_s):
            return False
        return bool(ok)

    def _door_lidar_ok(self, now_mono: float) -> bool:
        if self._door_lidar_valid is None:
            return True
        t, ok = self._door_lidar_valid
        if float(now_mono) - t > float(self.s.lidar_stale_s):
            return False
        return bool(ok)

    def _door_log_transition(self, snap: dict, ctx: dict) -> None:
        rec = {
            "timestamp": round(float(snap.get("timestamp", 0.0)), 3),
            "mission_id": self.mission_id,
            "episode_id": self.episode,
            "subtask_index": self.subtask_index,
            "subtask": self.instruction,
            "door_id": snap.get("door_id", ""),
            "previous_state": snap.get("prev_state", ""),
            "current_state": snap.get("state", ""),
            "transition_reason": snap.get("transition_reason", ""),
            "door_confidence": snap.get("door_confidence"),
            "door_width": snap.get("door_width"),
            "free_width": snap.get("free_width"),
            "signed_distance": snap.get("signed_distance"),
            "min_body_signed_distance": snap.get("min_body_signed_distance"),
            "lateral_error": snap.get("lateral_error"),
            "yaw_error": snap.get("yaw_error"),
            "left_clearance": snap.get("left_clearance"),
            "right_clearance": snap.get("right_clearance"),
            "odom_valid": snap.get("odom_valid"),
            "depth_valid": snap.get("depth_valid"),
            "lidar_valid": snap.get("lidar_valid"),
            "crossing_verified": snap.get("crossing_verified"),
            "body_cleared": snap.get("body_cleared"),
            "local_done": snap.get("state") == DOOR_PASSED,
            "llm_done": self.last_llm_done,
            "safety_reason": snap.get("safety_reason", ""),
            # extra diagnostics: natural FOV-exit coasting vs abnormal loss
            "tracking_state": snap.get("tracking_state"),
            "tracking_age_s": snap.get("tracking_age_s"),
            "position_uncertainty": snap.get("position_uncertainty"),
            "fov_coast": snap.get("fov_coast"),
            "blind_zone": snap.get("blind_zone"),
        }
        self.door_log_records.append(rec)
        if bool(getattr(self.s, "door_enable_debug_log", True)) and getattr(self.s, "door_log_path", ""):
            write_door_log(rec, self.s.door_log_path)

    def step_door(self, now_mono: float) -> dict | None:
        """Advance the local door state machine once (called at control rate)."""
        if not self._door_skill_active() or self.odom_pose is None:
            return None
        now_mono = float(now_mono)
        sm = self.door_sm
        obs = self._door_obs_pending
        self._door_obs_pending = []
        odom_age = (now_mono - self.odom_age_at[0]) if self.odom_age_at else 999.0
        odom_ok = odom_age <= float(self.s.odom_stale_s)
        ctx = {"mission_id": self.mission_id, "episode_id": self.episode,
               "subtask_index": self.subtask_index, "subtask": self.instruction}
        snap = sm.update(
            now_mono, self.odom_pose,
            odom_valid=odom_ok,
            depth_valid=self._door_depth_ok(now_mono),
            lidar_valid=self._door_lidar_ok(now_mono),
            odom_jump=False,
            observations=obs,
            lidar_metrics=self._door_lidar_metrics,
            depth_metrics=self._door_depth_metrics,
            expected_bearing_rad=self._expected_bearing_rad(now_mono),
            llm_done=self.last_llm_done,
            context=ctx,
        )
        # enrich snapshot with actual sensor validity of this tick
        snap["depth_valid"] = bool(self._door_depth_ok(now_mono))
        snap["lidar_valid"] = bool(self._door_lidar_ok(now_mono))
        snap["odom_valid"] = bool(odom_ok)
        self.door_last_snap = snap
        if snap["state"] != self._door_last_logged_state:
            self._door_log_transition(snap, ctx)
            self._door_last_logged_state = snap["state"]
        event = snap.get("event")
        if event == "PASSED" and self.current_skill == "PASS_DOOR":
            self._on_door_passed(now_mono, snap)
        elif event == "APPROACHED" and self.current_skill == "APPROACH_ONLY":
            self.door_approach_count += 1
            self._complete_skill_locally(now_mono, snap, evidence="local_door_approach")
        elif sm.state == DOOR_APPROACH and self.current_skill == "FIND_TARGET_DOOR" and sm.tracker.track is not None:
            # local door detection can complete FIND without waiting for the model
            self._complete_skill_locally(now_mono, snap, evidence="local_door_detected")
        # build / clear local trajectory for the active motion states
        if self.door_sm is not None and self.door_sm.active and self.door_sm.state in ACTIVE_MOTION_STATES:
            self._build_door_local_snapshot(now_mono)
        else:
            self.door_local_snap = None
        return snap

    def _build_door_local_snapshot(self, now_mono: float) -> None:
        if self.door_sm is None or self.odom_pose is None:
            self.door_local_snap = None
            return
        target = self.door_sm.local_target(self.odom_pose)
        if target is None:
            self.door_local_snap = None
            return
        pose = self.odom_pose
        tx, ty = target["point"]
        now_s = self._est_ros_time()
        dist = math.hypot(tx - pose.x, ty - pose.y)
        step = max(0.05, float(self.s.v_max) * float(self.s.waypoint_dt_s))
        rows = []
        horizon = max(2, int(self.s.horizon))
        for i in range(1, horizon + 1):
            if dist <= 1e-6:
                frac = 1.0
            else:
                frac = min(1.0, (i * step) / dist)
            px = pose.x + (tx - pose.x) * frac
            py = pose.y + (ty - pose.y) * frac
            yaw = target["yaw"] if dist > 0.05 else pose.yaw
            rows.append(TrackPoint(t_s=now_s + i * float(self.s.waypoint_dt_s),
                                   x=px, y=py, yaw=yaw))
        self.door_local_snap = TrajectorySnapshot(
            episode=self.episode, seq=-1,
            capture_stamp_ns=pose.stamp_ns, received_mono=now_mono,
            points=rows, body_waypoints=[],
            phase=f"door_{target['mode']}", stop=False, done=False,
            target_visible=True, confidence=1.0,
            note="local door target", clipped=0, latency_ms=0.0, reanchored=False,
        )

    def _on_door_passed(self, now_mono: float, snap: dict) -> None:
        if self._door_event_consumed:
            return
        self._door_event_consumed = True
        self.door_pass_count += 1
        trk = (self.door_sm.tracker.track.to_dict()
               if (self.door_sm is not None and self.door_sm.tracker.track is not None) else None)
        self.door_pass_events.append({
            "timestamp": float(now_mono),
            "subtask_index": self.subtask_index,
            "subtask": self.instruction,
            "episode": self.episode,
            "mission_id": self.mission_id,
            "door": trk,
            "snap": {k: snap.get(k) for k in (
                "signed_distance", "min_body_signed_distance", "lateral_error", "yaw_error",
                "free_width", "door_width", "crossing_verified", "body_cleared", "local_done")},
        })
        indices = list(self.skill_indices) or [self.slow.idx]
        last_rec = None
        for _ in indices:
            sub = self.slow.current_subtask
            if sub is None:
                break
            rec = self.slow.finish_current(
                arrival_pose=self.odom_pose,
                timestamp_s=self._est_ros_time(),
                model_phase="local_door_pass",
                model_note="本地过门判定通过（几何门槛线+机身包络+稳定时间）",
                frames_n=len(self.frames.select()),
                evidence="local_door_passed",
                displacement_m=self.subtask_elapsed_m(),
            )
            if rec is None:
                break
            rec["door"] = {
                "door_id": snap.get("door_id"),
                "signed_distance": snap.get("signed_distance"),
                "min_body_signed_distance": snap.get("min_body_signed_distance"),
                "lateral_error": snap.get("lateral_error"),
                "free_width": snap.get("free_width"),
            }
            last_rec = rec
        self.last_completion = last_rec
        self.state_version += 1
        if self.slow.current_subtask is None:
            self.state = ("TASK_DONE", "")
            self.trajectories.clear()
            self.tracker.reset()
            self.inflight = False
            self.last_infer_result = "task_done"
            self.current_skill = ""
            self.skill_indices = []
            if self.door_sm is not None:
                self.door_sm.stop()
            self.door_local_snap = None
            return
        self.subtask_index = self.slow.idx
        self._apply_subtask(self.slow.current_subtask.text)

    def _complete_skill_locally(self, now_mono: float, snap: dict, evidence: str) -> None:
        sub = self.slow.current_subtask
        if sub is None:
            return
        if getattr(self, "_local_completion_consumed", None) == (self.mission_id, self.subtask_index, self.episode):
            return
        self._local_completion_consumed = (self.mission_id, self.subtask_index, self.episode)
        rec = self.slow.finish_current(
            arrival_pose=self.odom_pose,
            timestamp_s=self._est_ros_time(),
            model_phase="local_skill",
            model_note="本地门技能完成",
            frames_n=len(self.frames.select()),
            evidence=evidence,
            displacement_m=self.subtask_elapsed_m(),
        )
        self.last_completion = rec
        self.state_version += 1
        if self.slow.current_subtask is None:
            self.state = ("TASK_DONE", "")
            self.trajectories.clear()
            self.tracker.reset()
            self.inflight = False
            self.last_infer_result = "task_done"
            self.current_skill = ""
            self.skill_indices = []
            if self.door_sm is not None:
                self.door_sm.stop()
            self.door_local_snap = None
            return
        self.subtask_index = self.slow.idx
        self._apply_subtask(self.slow.current_subtask.text)

    def door_status(self) -> dict | None:
        if self.door_sm is None:
            return None
        return {
            "enabled": bool(getattr(self.s, "door_enabled", False)),
            "skill": self.current_skill,
            "state": self.door_sm.state,
            "hold_reason": self.door_sm.hold_reason,
            "door": self.door_sm.tracker.track.to_dict() if self.door_sm.tracker.track else None,
            "door_count": self.door_pass_count,
            "skill_indices": list(self.skill_indices),
            "state_version": self.state_version,
            "visual_bearing_rad": self._expected_bearing_rad(self._clock()),
            "last_snap": self.door_last_snap,
        }

    def turn_sweep_ok(self, skill: str | None = None) -> tuple[bool, str]:
        """Independent sweep-safety gate before a TURN_RIGHT / TURN_LEFT subtask."""
        if not bool(getattr(self.s, "door_enabled", False)):
            return True, ""
        skill = skill or self.current_skill
        side = "right" if skill == "TURN_RIGHT" else ("left" if skill == "TURN_LEFT" else "")
        if not side:
            return True, ""
        m = self._door_lidar_metrics
        evidence = self._door_lidar_valid
        source = str(getattr(self.s, "lidar_topic", "/livox/lidar"))
        if evidence is None:
            return False, f"{side}_sweep_source_missing:{source}"
        stamp, valid = evidence
        age = self._clock() - stamp
        if not valid or age < 0 or age > float(getattr(self.s, "lidar_stale_s", 1.2)):
            return False, f"{side}_sweep_source_invalid_or_stale:{source}"
        radius = float(self.s.door_turn_sweep_radius_m)
        val = None
        if isinstance(m, dict):
            for key in (f"{side}_p10", f"{side}_p50"):
                v = m.get(key)
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(v):
                    val = v
                    break
        if val is None:
            if bool(self.s.door_turn_sweep_require_evidence):
                return False, f"{side}_sweep_unavailable"
            return True, ""
        if val < radius:
            return False, f"{side}_clearance={val:.2f}<{radius:.2f}"
        return True, f"{side}_clearance={val:.2f}"

    def subtask_elapsed_m(self) -> float:
        if self.subtask_start_xy is None or self.odom_pose is None:
            return 0.0
        return math.hypot(self.odom_pose.x - self.subtask_start_xy[0],
                          self.odom_pose.y - self.subtask_start_xy[1])

    def ingest_frame(self, frame: Frame) -> None:
        self.frames.push(frame)
        self.rgb_age_at = (self._clock(), frame.stamp_ns)

    def ingest_odom(self, sample: TimedPose, vx: float, wz: float) -> None:
        self.odom.push(sample)
        self.odom_pose = sample
        if self.state[0] == "RUNNING" and self.subtask_start_xy is None:
            # first odom after the instruction/subtask switch anchors the
            # displacement check used for subtask completion evidence
            self.subtask_start_xy = (sample.x, sample.y)
        self.odom_twist = (float(vx), float(wz))
        if self.state[0] == "RUNNING" and self.subtask_start_xy is not None and bool(getattr(self.s, "route_memory_enabled", True)):
            self._route_trace.append({"x": sample.x - self.subtask_start_xy[0], "y": sample.y - self.subtask_start_xy[1], "yaw": sample.yaw})
            self._route_trace = self._route_trace[-int(getattr(self.s, "route_memory_max_points", 120)):]
        self.odom_age_at = (self._clock(), sample.stamp_ns)

    def note_depth(self) -> None:
        self.depth_age_at = (self._clock(), self.depth_stamp_ns)

    def ingest_depth(self, depth, stamp_ns: int) -> None:
        """Latest aligned depth + its ORIGINAL header stamp (never discarded:
        RGB-D pairing and field audit need both, P1-2).  Bounded history keeps
        only the last 16 frames for pairing lookups."""
        self.depth_ref = depth
        self.depth_stamp_ns = int(stamp_ns)
        self._depth_hist.append((int(stamp_ns), depth))
        self.depth_age_at = (self._clock(), int(stamp_ns))

    def _match_rgbd_pair(self, rgb_stamp: int):
        """Depth frame closest in time to the given RGB stamp, or None when no
        frame is within rgbd_pair_max_gap_s.  Callers MUST treat None as
        'distance unknown' - never silently fall back to a newer depth map."""
        if not self._depth_hist:
            return None
        best = min(self._depth_hist, key=lambda item: abs(item[0] - rgb_stamp))
        gap_s = abs(best[0] - rgb_stamp) / 1e9
        if gap_s > float(getattr(self.s, "rgbd_pair_max_gap_s", 0.25)):
            return None
        return (int(rgb_stamp), int(best[0]), float(gap_s), best[1])

    # ------------------------------------------------------------ scene evidence
    def ingest_scene(self, now_mono: float, lidar: dict | None = None,
                     depth: dict | None = None) -> dict:
        """Feed radar/depth region metrics (computed by the node) into SceneTracker."""
        if lidar is not None:
            self._door_lidar_metrics = dict(lidar)
            self._door_lidar_valid = (float(now_mono), True)
        if depth is not None:
            self._door_depth_metrics = dict(depth)
        ev = self.scene.observe(float(now_mono), lidar=lidar, depth=depth)
        avail = bool(ev.available)
        if avail:
            self._no_scene_since = None
        elif self._no_scene_since is None:
            self._no_scene_since = float(now_mono)
        return ev.to_dict()

    def scene_available(self) -> bool:
        return bool(self.scene.last_eval.available)

    # --------------------------------------------------------------- scheduling
    def _ahead_rows(self, snap: TrajectorySnapshot, pose: TimedPose, now_s: float):
        """(active_idx, dist_to_active, ahead_count) in the CURRENT body frame.

        Returns None when no future row exists.
        """
        future = [p for p in snap.points if p.t_s >= now_s - 0.02]
        if not future:
            return None
        rows = project_odom_to_body([(p.x, p.y, p.yaw) for p in future], pose)
        # "ahead" for waypoint-consumption accounting: anything still in front
        # of the dog (row 0 sits ~one step, 0.12 m, in front).
        min_fwd = 0.05
        ahead = [i for i in range(len(rows)) if rows[i][0] >= min_fwd]
        if not ahead:
            return (len(rows), 0.0, 0)
        idx = ahead[0]
        bx, by, _ = rows[idx]
        return (idx, math.hypot(bx, by), len(ahead))

    def should_infer(self, now_mono: float) -> bool:
        if self.nav_mode == "explore":
            return False        # poll_explore drives the LightNav fast brain
        if self.state[0] != "RUNNING":
            return False
        if self.inflight:
            return False
        if self._door_skill_active() and self.door_sm.tracker.track is not None:
            return False
        if now_mono - self.last_infer_mono < self.s.infer_min_interval_s:
            return False
        # need at least one frame and a capture pose
        if not self.frames.latest() or self.odom.latest() is None:
            return False
        if self._door_skill_active() and self.door_sm.state == DOOR_SEARCH:
            return True
        snap = self.trajectories.current
        if snap is None:
            return True
        if self.trajectories.is_stale(now_mono):
            return True
        if snap.done:
            return False
        if snap.stop:
            # a 'stop' prediction is only a temporary "hold"; the model may see
            # a feasible detour after the robot / obstacle view changes, so keep
            # polling at the normal minimum interval instead of freezing forever.
            return now_mono - self.last_infer_mono >= self.s.infer_min_interval_s
        if self.odom_pose is not None:
            now_s = self._est_ros_time()
            # Pure in-place rotation chunk: do NOT request new batches while
            # the pivot is being executed (the robot's heading is changing
            # right now; replies captured mid-rotation would fight each other).
            # Request again only once the chunk's final heading has been reached.
            if is_pivot_waypoints(snap.body_waypoints, self.s.in_place_turn_m):
                future = [p for p in snap.points if p.t_s >= now_s - 0.02]
                if not future:
                    return True
                err = wrap_angle(future[-1].yaw - self.odom_pose.yaw)
                return abs(err) <= 0.14
            ah = self._ahead_rows(snap, self.odom_pose, now_s)
            if ah is None:
                return True
            idx, dist, ahead_count = ah
            # (a) the first waypoint of the batch has been executed (passed or
            #     reached): request the NEXT batch for the current moment.
            #     Rows 1..N remain as backup targets while the reply is in flight.
            if idx >= 1 or dist <= self.s.waypoint_reach_m:
                return True
            # (b) only a few backups left: keep requesting to avoid running dry.
            if ahead_count <= self.s.backup_trigger_rows:
                return True
            # (c) safety fallback: long stalled chunk nearing its scheduled end
            if time_to_trajectory_end(snap, now_s) <= self.s.request_min_lead_s:
                return True
            if needs_new_prediction(snap, self.odom_pose, now_s, self.s.request_min_progress_m):
                return True
        return False

    def _est_ros_time(self) -> float:
        if self.odom_age_at is None or self.odom_pose is None:
            return 0.0
        mono_now = self._clock()
        return self.odom_pose.stamp_ns / 1e9 + (mono_now - self.odom_age_at[0])

    def build_request(self) -> tuple[list[dict], int, int] | None:
        latest = self.frames.latest()
        if latest is None:
            return None
        capture = self.odom.at(latest.stamp_ns, self.s.odom_match_max_gap_s)
        if capture is None:
            self.last_error = "no odom pose near capture stamp"
            return None
        capture_pose, _gap = capture
        if self.current_skill == "FIND_TARGET_DOOR":
            # Stationary recognition needs no trajectory or historical frames.
            prompt = ("当前任务：" + self.instruction +
                      "。只识别本帧目标门，忽略家具间隙。请标出门洞左右内缘之间的中心，"
                      "不要标门把手或门板。door_center_x 是中心横坐标除以图像宽度，左0右1。"
                      "不确定时 target_visible=false，中心填null。只返回 JSON，格式示例："
                      '{"target_visible":false,"door_center_x":null,"confidence":0,"note":"简短说明"}')
            msgs = [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + latest.jpeg_b64}},
                {"type": "text", "text": prompt}]}]
            return msgs, latest.stamp_ns, int(capture_pose.stamp_ns)
        picks = self.frames.select()
        images = [f.jpeg_b64 for f in picks]
        rel_poses = []
        for f in picks[:-1]:
            m = self.odom.at(f.stamp_ns, self.s.odom_match_max_gap_s)
            if m is None:
                continue
            p, _ = m
            c = math.cos(capture_pose.yaw)
            sn = math.sin(capture_pose.yaw)
            dx = p.x - capture_pose.x
            dy = p.y - capture_pose.y
            rel_poses.append(
                (
                    c * dx + sn * dy,
                    -sn * dx + c * dy,
                    wrap_angle(p.yaw - capture_pose.yaw),
                )
            )
        vx, wz = self.odom_twist
        # current subtask + semantic topological memory note go to the fast brain
        current_id = self.slow.from_node_id
        memory_ctx = self.slow.memory.context_text(current_id)
        scene_ctx = self.scene.prompt_block(0.0)
        msgs = build_messages(
            self.s, self.task_instruction, images, (vx, 0.0, wz), rel_poses,
            subtask=self.instruction, memory_context=memory_ctx,
            scene_context=scene_ctx,
        )
        return msgs, latest.stamp_ns, int(capture_pose.stamp_ns)

    # ------------------------------------------------- subtask completion handoff
    def _no_scene_elapsed(self, now_mono: float) -> float:
        """Seconds since perception has had no fresh radar/depth metrics."""
        start = self._no_scene_since
        if start is None:
            start = self._exit_stage_started_mono
        return float(now_mono) - float(start)

    def _exit_scene_decision(self, pred, now_mono: float, done_flag: bool,
                             model_signal: bool, model_evidence: str) -> tuple[bool, str]:
        """Scene-evidence decision for the final "出办公室门" stage.

        Real-time perception (radar sector ranges / depth openness -> corridor)
        verifies the exit:
          * radar/depth fresh and reports corridor:
              - model done/text accepted after exit_scene_min_s of corridor
                (evidence keeps the model tag + scene tag);
              - stage ends BY ITSELF after exit_scene_hold_s of corridor even if
                the model keeps describing forward motion without "done"
                (evidence auto_corridor, or model text + auto_corridor).
          * radar/depth fresh and NOT corridor: the model's done/text is
            rejected (still in office / door area) -> keep planning.
          * no radar/depth metrics at all: after scene_fallback_s the model
            signal is accepted (evidence fallback_*).
        All evidence is region judgement only; direction still comes from the
        model's own waypoint rows.
        """
        s = self.s
        ev = self.scene.last_eval
        hold = self.scene.corridor_hold(now_mono)
        elapsed = self.subtask_elapsed_m()
        if ev.available:
            in_corridor = bool(ev.corridor) and hold + 1e-6 >= float(s.exit_scene_min_s) \
                and elapsed + 1e-6 >= float(s.exit_scene_min_m)
            if in_corridor:
                tag = f"scene_corridor({ev.source},{hold:.1f}s)"
                if model_signal:
                    return True, model_evidence + "+" + tag
                if hold >= float(s.exit_scene_hold_s):
                    return True, f"auto_corridor({ev.source},{hold:.1f}s)"
                return False, ""
            # perception does not see corridor yet (or hold not long enough):
            # a model "done"/phrase must NOT end the stage here
            return False, ""
        # ---- no radar/depth metrics at all -> model signal after fallback window
        if self._no_scene_elapsed(now_mono) >= float(s.scene_fallback_s):
            if model_signal:
                tag = "fallback_done_flag" if done_flag else "fallback_" + model_evidence
                return True, tag + "(no_scene)"
        return False, ""

    def _try_complete_subtask(self, pred, capture_pose: TimedPose | None,
                              now_mono: float | None = None) -> bool:
        """Detect that the current subtask is done and hand it to the slow brain.

        Completion comes from the model's explicit ``done`` flag or a strong
        completion phrase in the Chinese note/phase (never from negated
        clauses).  The final "出办公室门" stage is additionally verified by
        radar/depth scene evidence (see ``_exit_scene_decision``); exit/enter
        need real odom displacement so a mis-labelled "已出门" without movement
        is ignored.  The doorway stages (find/approach) end on the model's own
        report: they are progress inside the exit, not corridor arrival.
        """
        sub = self.slow.current_subtask
        if sub is None:
            self.last_llm_done = bool(getattr(pred, "done", False))
            return False
        kind = classify_subtask(sub.text).kind
        now = float(now_mono if now_mono is not None else self._clock())
        done_flag = bool(getattr(pred, "done", False))
        self.last_llm_done = done_flag
        # PASS_DOOR is judged by the LOCAL physical criterion only: an LLM
        # done=true can never complete (or bypass) the door crossing.
        if bool(getattr(self.s, "door_enabled", False)) and self.current_skill in ("PASS_DOOR", "FIND_TARGET_DOOR", "APPROACH_ONLY"):
            return False
        model_signal = False
        evidence = ""
        if done_flag:
            model_signal = True
            evidence = "done_flag"
        else:
            ok, phrase = completion_text_evidence(sub.text, pred.phase, pred.note)
            if ok and not pred.stop:
                model_signal = True
                evidence = f"text:{phrase}"

        if kind == "exit":
            complete, evidence = self._exit_scene_decision(
                pred, now, done_flag, model_signal, evidence)
        elif kind == "find":
            # locating the door can be reported from the first view (no movement
            # needed); it must not be accepted on a "stop" reply
            complete = model_signal and not pred.stop
        elif kind == "approach":
            # approaching the doorway needs real movement toward it
            complete = model_signal and self.subtask_elapsed_m() >= 0.25
            if not complete:
                return False
        else:
            complete = model_signal
        if not complete:
            return False
        if kind in ("exit", "enter") and self.subtask_elapsed_m() + 1e-6 < 0.25:
            # must have actually moved out / into something
            return False

        pose_now = self.odom_pose or capture_pose
        record = self.slow.finish_current(
            arrival_pose=pose_now,
            timestamp_s=self._est_ros_time(),
            model_phase=pred.phase,
            model_note=pred.note,
            frames_n=len(self.frames.select()),
            evidence=evidence,
            displacement_m=self.subtask_elapsed_m(),
        )
        if record is not None and kind == "exit" and (
                "scene_corridor" in evidence or "auto_corridor" in evidence):
            self.scene_driven_completions += 1
            record["scene"] = self.scene.last_eval.to_dict()
        self.last_completion = record
        if self.slow.current_subtask is None:
            # all subtasks done -> task complete, hold the robot
            self.state = ("TASK_DONE", "")
            self.trajectories.clear()
            self.tracker.reset()
            self.inflight = False
            self.last_infer_result = "task_done"
            return True
        # advance to next coarse subtask; next reply will plan for it
        self.subtask_index = self.slow.idx
        self._apply_subtask(self.slow.current_subtask.text)
        self.last_infer_result = "subtask_done"
        return True

    def _reply_still_valid(self, ctx: dict) -> bool:
        """A reply is valid only for the exact mission/episode/subtask/state
        version that produced it; otherwise it must be discarded."""
        if self.state[0] != "RUNNING":
            return False
        if ctx.get("mission_id") != self.mission_id:
            return False
        if ctx.get("episode_id") != self.episode:
            return False
        if ctx.get("subtask_index") != self.subtask_index:
            return False
        if ctx.get("subtask") != self.instruction:
            return False
        if ctx.get("state_version") != self.state_version:
            return False
        if ctx.get("skill") != self.current_skill:
            return False
        if self.door_sm is not None and self.door_sm.active and ctx.get("skill") in (
                "PASS_DOOR", "APPROACH_ONLY", "FIND_TARGET_DOOR"):
            if self.door_sm.state in (DOOR_PASSED, DOOR_FAILED):
                return False
        return True

    # ------------------------------------------------------- LLM I/O logging
    @staticmethod
    def _pred_summary(pred) -> dict:
        wps = list(getattr(pred, "waypoints", []) or [])
        return {
            "phase": getattr(pred, "phase", ""),
            "stop": bool(getattr(pred, "stop", False)),
            "done": bool(getattr(pred, "done", False)),
            "target_visible": bool(getattr(pred, "target_visible", False)),
            "door_center_x": pred.door_center_x,
            "confidence": getattr(pred, "confidence", None),
            "note": getattr(pred, "note", ""),
            "clipped": int(getattr(pred, "clipped", 0) or 0),
            "n_waypoints": len(wps),
            "row0": [round(float(v), 3) for v in wps[0]] if wps else [],
            "row_last": [round(float(v), 3) for v in wps[-1]] if wps else [],
        }

    def _log_llm_io(self, ctx: dict, res, status: str,
                    parsed: dict | None = None, error: str = "") -> None:
        """Append one DeepSeek request/response record (per-run jsonl).

        Runs in the async inference task (NOT the 20 Hz control timer) and
        never raises; used to count real API replies and debug latency.
        """
        path = (getattr(self.s, "llm_log_path", "") or "").strip()
        if not path:
            return
        rec = {
            "wall": round(float(self._clock()), 3),
            "mission_id": ctx.get("mission_id"),
            "episode_id": ctx.get("episode_id"),
            "subtask_index": ctx.get("subtask_index"),
            "subtask": ctx.get("subtask"),
            "skill": ctx.get("skill"),
            "state_version": ctx.get("state_version"),
            "door_id": ctx.get("door_id"),
            "frame_id": ctx.get("frame_id"),
            "request_timestamp": ctx.get("request_timestamp"),
            "capture_pose": ctx.get("capture_pose"),
            "latency_ms": (None if res is None else getattr(res, "latency_ms", None)),
            "status": status,
            "error": error,
            "response_content": (None if res is None else getattr(res, "content", None)),
            "parsed": parsed,
            "applied_seq": None,
        }
        try:
            d = os.path.dirname(os.path.abspath(path))
            if d:
                os.makedirs(d, exist_ok=True)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass

    async def infer_once(self) -> TrajectorySnapshot | None:
        """Run one API round-trip and update the trajectory buffer."""
        if self.state[0] == "TASK_DONE":
            self.last_error = ""
            return None
        if not self.should_infer(self._clock()):
            return None
        req = self.build_request()
        if req is None:
            return None
        msgs, capture_stamp_ns, _pose_stamp = req
        matched_req = self.odom.at(capture_stamp_ns, self.s.odom_match_max_gap_s)
        req_capture_pose = matched_req[0] if matched_req else self.odom_pose
        req_ctx = {
            "mission_id": self.mission_id,
            "episode_id": self.episode,
            "subtask_index": self.subtask_index,
            "subtask": self.instruction,
            "skill": self.current_skill,
            "state_version": self.state_version,
            "door_id": (self.door_sm.tracker.track.door_id
                        if (self.door_sm is not None and self.door_sm.tracker.track is not None) else ""),
            "frame_id": int(capture_stamp_ns),
            "request_timestamp": float(self._clock()),
            "capture_pose": (None if req_capture_pose is None else
                             (req_capture_pose.x, req_capture_pose.y, req_capture_pose.yaw)),
        }
        self.last_request_ctx = req_ctx
        self.inflight = True
        self.last_infer_mono = self._clock()
        self.last_error = ""
        try:
            res = await self.api.complete(msgs)
        except Exception as exc:  # noqa: BLE001
            res = None
            self.last_error = f"api exception: {type(exc).__name__}: {exc}"
            self.last_infer_result = "error"
        finally:
            self.inflight = False

        if res is None or not getattr(res, "ok", False):
            if res is not None:
                self.last_error = f"api error: {res.error}"
            self.last_infer_result = "error"
            self._log_llm_io(req_ctx, res, "api_error", error=self.last_error)
            return None

        # ---- stale-reply rejection (late reply after local progress / new task)
        if not self._reply_still_valid(req_ctx):
            self.stale_replies += 1
            self.last_infer_result = "stale_reply"
            self._log_llm_io(req_ctx, res, "stale_reply")
            return None

        self.last_latency_ms = float(getattr(res, "latency_ms", 0.0))
        try:
            if req_ctx["skill"] == "FIND_TARGET_DOOR":
                from .protocol import extract_json_object, parse_prediction
                payload = extract_json_object(res.content)
                if not isinstance(payload, dict):
                    raise ValueError("expected a visual selection object")
                # Recognition responses must never provide motion commands.
                payload.update(waypoints=[[0, 0, 0]], done=False)
                pred = parse_prediction(payload, self.s)
            else:
                pred = parse_api_content(res.content, self.s)
        except ValueError as exc:
            self.last_error = f"parse error: {exc}"
            self.last_infer_result = "parse_error"
            self._log_llm_io(req_ctx, res, "parse_error", error=str(exc))
            return None

        matched = self.odom.at(capture_stamp_ns, self.s.odom_match_max_gap_s)
        capture_pose = matched[0] if matched else self.odom_pose
        if capture_pose is None:
            self.last_error = "no odom pose for capture stamp"
            return None

        # ---- result back to slow brain: subtask done? -> topology memory
        # handle on the reply pose (odom is live, not the capture pose)
        if self._door_skill_active() and self.door_sm.tracker.track is None:
            self._visual_door = None
            if (pred.target_visible is True and pred.door_center_x is not None
                    and not pred.stop and req_capture_pose is not None):
                angle = math.atan((1 - 2 * pred.door_center_x)
                                  * math.tan(math.radians(self.s.hfov_deg / 2)))
                if self.camera_intrinsics is not None:
                    fx, cx, width = self.camera_intrinsics
                    angle = math.atan2(cx - pred.door_center_x * width, fx)
                self._visual_door = (req_ctx["state_version"], req_capture_pose, angle, self._clock())
        if self._try_complete_subtask(pred, capture_pose, self._clock()):
            self._log_llm_io(req_ctx, res, "completed_subtask", parsed=self._pred_summary(pred))
            return None  # snapshot cleared / new subtask pending; no trajectory from this reply
        if bool(getattr(pred, "done", False)):
            # "done" was reported but rejected (e.g. no real displacement yet):
            # do not let snapshot.done freeze inference for the whole stale window;
            # keep following this reply's waypoints and keep replanning.
            pred.done = False

        # ---- latency compensation: re-anchor at the CURRENT pose when the
        # reply arrived too late and every planned row would sit behind the dog
        reanchor_pose = None
        now_pose = self.odom_pose
        pivot_chunk = is_pivot_waypoints(pred.waypoints, self.s.in_place_turn_m)
        if now_pose is not None and capture_pose is not None and not pivot_chunk:
            odom_pts = project_body_to_odom(pred.waypoints, capture_pose)
            body_now = project_odom_to_body(odom_pts, now_pose)
            all_behind = not any(bx >= 0.05 for bx, by, _byaw in body_now)
            # The reply arrives ~8 s later; if the dog rotated noticeably since
            # capture, the chunk (planned in the OLD heading frame) would pull
            # the dog back toward the stale orientation -> left/right confusion.
            # Re-anchor the same path shape at the CURRENT pose/heading.  Pure
            # pivot chunks are excluded: they keep an absolute target heading.
            yaw_delta = abs(wrap_angle(now_pose.yaw - capture_pose.yaw))
            if all_behind or yaw_delta > self.s.reanchor_yaw_rad:
                reanchor_pose = now_pose

        self.seq += 1
        self.last_error = ""
        self.last_infer_result = "ok"
        snap = self.trajectories.update(
            prediction=pred,
            body_waypoints=pred.waypoints,
            capture_pose=capture_pose,
            capture_stamp_ns=capture_stamp_ns,
            seq=self.seq,
            received_mono=self._clock(),
            latency_ms=self.last_latency_ms,
            anchor_time_s=self._est_ros_time(),
            reanchor_pose=reanchor_pose,
        )
        self._log_llm_io(req_ctx, res, "ok", parsed={
            **self._pred_summary(pred),
            "done_accepted": bool(getattr(pred, "done", False)),
            "reanchored": reanchor_pose is not None,
        })
        return snap

    async def run_loop(self, stop_event, poll_s: float = 0.05) -> None:
        """Background scheduler: keeps calling infer_once while needed."""
        while not stop_event.is_set():
            if self.should_infer(self._clock()):
                await self.infer_once()
            await _sleep(poll_s)


async def _sleep(seconds: float) -> None:
    import asyncio

    await asyncio.sleep(seconds)


# ---------------------------------------------------------------------------
# Command tick (fast brain + gates)
# ---------------------------------------------------------------------------

def depth_gate_decision(clearance_m: float | None, settings: Settings) -> tuple[str, float]:
    if clearance_m is None or not math.isfinite(clearance_m):
        return ("UNKNOWN", 0.0)
    if clearance_m <= settings.stop_gap_m:
        return ("STOP", 0.0)
    if clearance_m <= settings.brake_gap_m:
        scale = max(
            0.15,
            (clearance_m - settings.stop_gap_m)
            / max(1e-3, settings.brake_gap_m - settings.stop_gap_m),
        )
        return ("BRAKE", scale)
    return ("PASS", 1.0)


def compute_tick(engine: NavEngine, now_mono: float, depth_clearance_m: float | None,
                 allow_motion: bool, clearance_fn=None) -> dict:
    """One 20 Hz control tick. Returns command and status dict.

    Safety order: instruction active -> obs fresh -> trajectory -> tracker ->
    depth corridor gate -> dry-run gate.

    ``clearance_fn`` (optional) receives the tracker's target bearing (rad,
    relative to the current heading) and returns the free gap along the
    MODEL's active waypoint corridor.  The node uses it so obstacles beside the
    planned path (e.g. a box on the left while the doors straight ahead are
    open) do not block motion.  When omitted the fixed ``depth_clearance_m`` is
    used (tests/offline scripts).
    """
    s = engine.s
    out = {
        "v": 0.0, "w": 0.0, "reason": "IDLE", "phase": "",
        "remaining_m": 0.0, "depth_state": "UNKNOWN", "latency_ms": 0.0,
        "dry_run": not allow_motion, "bearing_deg": 0.0, "subtask": "",
        "subtask_index": 0, "subtask_total": 0,
    }
    if engine.arrived_latched:
        # ARRIVED latch outranks everything: zero velocity, no stale execution
        out.update({"reason": "ARRIVED", "subtask_index": engine.subtask_index,
                    "subtask_total": engine.subtask_total})
        return out
    if engine.state[0] == "TASK_FAILED":
        out.update({"reason": "TASK_FAILED", "phase": engine.state[1],
                    "subtask_index": engine.subtask_index,
                    "subtask_total": engine.subtask_total})
        return out
    if engine.state[0] == "TASK_DONE":
        out.update({"reason": "TASK_DONE", "subtask_index": engine.subtask_index,
                    "subtask_total": engine.subtask_total})
        return out
    if engine.state[0] != "RUNNING" or not engine.instruction:
        if engine.nav_mode == "explore":
            if engine.state[0] == "PLANNING":
                return out | {"reason": "PLANNING"}
        out["reason"] = "IDLE"
        return out
    if (engine.nav_mode == "explore" and engine.fast is not None
            and not engine.fast.connected):
        return out | {"reason": "LIGHTNAV_DOWN"}

    # freshness
    rgb_age = now_mono - engine.rgb_age_at[0] if engine.rgb_age_at else None
    odom_age = now_mono - engine.odom_age_at[0] if engine.odom_age_at else None
    depth_age = now_mono - engine.depth_age_at[0] if engine.depth_age_at else None
    if rgb_age is None or rgb_age > s.sensor_stale_s:
        return out | {"reason": "STALE_RGB"}
    if depth_age is None or depth_age > s.sensor_stale_s:
        return out | {"reason": "STALE_DEPTH"}
    if odom_age is None or odom_age > s.odom_stale_s:
        return out | {"reason": "STALE_ODOM"}

    if engine.odom_pose is None:
        return out | {"reason": "NO_ODOM"}

    sub = engine.planner.current if engine.planner is not None else None
    if engine.nav_mode == "explore" and sub is not None and engine._is_sit_subtask(sub):
        return out | {
            "reason": ("ACTION_DONE" if engine._action_done else "ACTION_SIT_WAIT"),
            "subtask": engine.instruction,
            "subtask_index": engine.subtask_index,
            "subtask_total": engine.subtask_total,
            "depth_state": engine.last_depth_state or "UNKNOWN",
        }

    if engine.nav_mode == "explore" and sub is not None and sub.type in ("TURN_LEFT", "TURN_RIGHT"):
        turn = engine._explicit_turn_state(now_mono)
        ok, why = engine.turn_sweep_ok(sub.type)
        if turn is None:
            return out | {"reason": "TURN_WAIT_ODOM"}
        if turn.invalid:
            return out | {"reason": "TURN_ODOM_DISCONTINUITY"}
        if not ok:
            return out | {"reason": "TURN_SWEEP_UNSAFE:" + why}
        done = turn.update(engine.odom_pose.stamp_ns, engine.odom_pose.yaw)
        return out | {
            "v": 0.0,
            "w": turn.angular_velocity(s.w_max) if allow_motion else 0.0,
            "reason": "TURN_ANGLE_REACHED" if done else "TURN_IN_PLACE",
            "subtask": engine.instruction,
            "subtask_index": engine.subtask_index,
            "subtask_total": engine.subtask_total,
            "turn_progress_deg": round(math.degrees(turn.progress), 1),
            "turn_target_deg": round(math.degrees(turn.angle), 1)}

    # ---- terminal straight approach (last ~1 m of a locked target) ----------
    # Near the target the main body leaves the camera frame (only the stand /
    # pole remains).  Fast-brain chunks still swing left/right there, and a few
    # degrees of yaw at 0.3 m moves the target tens/hundreds of pixels.  So
    # once the locked target is within target_terminal_approach_m and roughly
    # ahead: freeze its odom XY, ignore chunk/pivot/search steering and drive a
    # straight odom line with a very small yaw-rate limit; arrival still uses
    # the frozen memory distance (20-30 cm front-edge stop).
    if (engine.nav_mode == "explore" and sub is not None
            and sub.type in ("APPROACH", "ARRIVE")
            and engine._identity_locked()
            and engine._target_memory_control_ready(now_mono)):
        anchor = engine._terminal_anchor(now_mono)
        if anchor is not None:
            pose = engine.odom_pose
            dx = float(anchor[0]) - float(pose.x)
            dy = float(anchor[1]) - float(pose.y)
            dist = math.hypot(dx, dy)
            b_err = wrap_angle(math.atan2(dy, dx) - float(pose.yaw))
            dead = float(getattr(s, "target_terminal_deadband_rad", 0.035))
            w_max = abs(float(getattr(s, "target_terminal_w_max", 0.06)))
            kp = float(getattr(s, "target_terminal_kp", 0.6))
            align = float(getattr(s, "target_terminal_align_rad", 0.30))
            v_nom = max(0.0, float(getattr(s, "target_terminal_speed_mps", 0.16)))
            stop_r = max(float(getattr(s, "arrive_stop_m", 0.25)),
                         engine._target_stop_distance())
            w_cmd = 0.0 if abs(b_err) <= dead else max(-w_max, min(w_max, kp * b_err))
            v_cmd = v_nom if abs(b_err) <= align else 0.0
            if dist <= stop_r + 1e-6:
                v_cmd, w_cmd = 0.0, 0.0
            if clearance_fn is not None:
                clearance = clearance_fn(b_err)
            else:
                clearance = depth_clearance_m
            if clearance is not None and math.isfinite(clearance):
                # locked target in range: same relaxed collision floor as the
                # normal gate (hard stop 5 cm, light brake 5-16 cm)
                floor = 0.05
                brake = max(0.16, float(getattr(s, "stop_gap_m", 0.16)))
                if clearance <= floor:
                    depth_state, scale = "STOP", 0.0
                elif clearance <= brake:
                    depth_state, scale = "BRAKE", max(
                        0.15, (clearance - floor) / max(1e-3, brake - floor))
                else:
                    depth_state, scale = "PASS", 1.0
            else:
                depth_state, scale = "UNKNOWN", 0.0
            if depth_state == "UNKNOWN":
                v_cmd, w_cmd = 0.0, 0.0
                reason = "TERMINAL_APPROACH+DEPTH_UNKNOWN"
            elif depth_state == "STOP":
                v_cmd, w_cmd = 0.0, 0.0
                reason = "TERMINAL_APPROACH+DEPTH_STOP"
            elif depth_state == "BRAKE":
                v_cmd *= scale
                w_cmd *= scale
                reason = "TERMINAL_APPROACH+BRAKE"
            else:
                reason = "TERMINAL_APPROACH"
            if not allow_motion:
                v_cmd, w_cmd = 0.0, 0.0
            engine.last_depth_state = depth_state
            out.update({
                "v": v_cmd, "w": w_cmd, "reason": reason,
                "remaining_m": max(0.0, dist - stop_r),
                "depth_state": depth_state,
                "latency_ms": engine.last_latency_ms,
                "bearing_deg": round(math.degrees(b_err), 1),
                "subtask": engine.instruction,
                "subtask_index": engine.subtask_index,
                "subtask_total": engine.subtask_total,
                "phase": "terminal_approach",
                "depth_clearance_m": (round(float(clearance), 3)
                                      if clearance is not None and math.isfinite(clearance)
                                      else None),
                "terminal_anchor": [round(anchor[0], 3), round(anchor[1], 3)],
            })
            return out

    if engine.nav_mode == "explore" and engine._action_mode in (
            "REOBSERVE", "TEMPORARY_LOSS"):
        # A valid spatial memory lets the local controller continue.  Only
        # REOBSERVE and a target with no usable memory receive a zero-velocity
        # observation hold.
        if engine._action_mode == "TEMPORARY_LOSS" and engine._target_memory_control_ready(now_mono):
            memory_snap = engine._build_memory_approach_snapshot(now_mono)
            if memory_snap is not None:
                engine._search_snap = memory_snap
                engine._action_mode = "MEMORY_APPROACH"
        if engine._action_mode in ("REOBSERVE", "TEMPORARY_LOSS"):
            return out | {
                "reason": ("TEMPORARY_LOSS_HOLD"
                           if engine._action_mode == "TEMPORARY_LOSS"
                           else "REOBSERVE_HOLD"),
                "subtask": engine.instruction,
                "subtask_index": engine.subtask_index,
                "subtask_total": engine.subtask_total}

    # ---- local door-pass skill update at control rate (never blocked by API)
    door_active = engine._door_skill_active()
    door_state = DOOR_IDLE
    if door_active:
        dsnap = engine.step_door(now_mono)
        if engine.state[0] == "TASK_DONE":
            out.update({"reason": "TASK_DONE", "subtask_index": engine.subtask_index,
                        "subtask_total": engine.subtask_total})
            return out
        if not engine._door_skill_active():
            door_active = False
        elif engine.door_sm is not None:
            door_state = engine.door_sm.state
            if door_state in (DOOR_HOLD, DOOR_FAILED, DOOR_PASSED, DOOR_APPROACHED):
                why = engine.door_sm.hold_reason if door_state == DOOR_HOLD else ""
                reason = ("DOOR_HOLD" + (":" + why if why else "")) if door_state == DOOR_HOLD else (
                    "DOOR_FAILED" if door_state == DOOR_FAILED else (
                        "DOOR_PASSED_HANDOFF" if door_state == DOOR_PASSED else "DOOR_APPROACHED"))
                out.update({"reason": reason, "subtask": engine.instruction,
                            "subtask_index": engine.subtask_index,
                            "subtask_total": engine.subtask_total,
                            "door_state": door_state, "door_skill": engine.current_skill})
                return out

    # trajectory gate: local door target trajectory takes over in
    # APPROACH/ALIGN/CROSSING/CLEARING; otherwise the model trajectory is used.
    if door_active and door_state == DOOR_SEARCH:
        # Hold for visual identification at the initial exit. On subsequent
        # corridor searches only model trajectories may explore for the room.
        candidate = engine.trajectories.current
        if (engine.current_skill == "FIND_TARGET_DOOR" or candidate is None
                or candidate.target_visible is not False):
            return out | {"reason": "WAIT_VISUAL_DOOR" if engine._expected_bearing_rad(now_mono) is None
                          else "WAIT_DOOR_GEOMETRY", "door_state": door_state,
                          "subtask": engine.instruction, "subtask_index": engine.subtask_index,
                          "subtask_total": engine.subtask_total}
    snap = engine.trajectories.current
    sweep_active = bool(engine.nav_mode == "explore" and engine.policy is not None
                        and engine._action_mode in (
                            "MOVE", "ROTATE", "SPIN", "MEMORY_APPROACH")
                        and engine._search_snap is not None)
    if sweep_active:
        snap = engine._search_snap
    use_local = bool(
        door_active and engine.door_sm is not None
        and engine.door_sm.state in ACTIVE_MOTION_STATES
        and engine.door_local_snap is not None
        and engine.current_skill in ("PASS_DOOR", "APPROACH_ONLY")
    )
    if use_local:
        snap = engine.door_local_snap
    if snap is None:
        return out | {"reason": "NO_TRAJECTORY", "door_state": door_state,
                      "door_skill": engine.current_skill}
    stale = (engine._traj_stalled(now_mono)
             if (engine.nav_mode == "explore" and not sweep_active)
             else ((now_mono - snap.received_mono)
                   > float(getattr(s, "lightnav_chunk_ttl_s", 12.0)))
             if sweep_active
             else engine.trajectories.is_stale(now_mono))
    if not use_local and stale:
        return out | {"reason": "TRAJECTORY_STALE", "phase": snap.phase,
                      "door_state": door_state, "door_skill": engine.current_skill}

    pose = engine.odom_pose
    now_s = pose.stamp_ns / 1e9 + (now_mono - engine.odom_age_at[0])
    remaining = snap.remaining_distance_from(pose, now_s)

    tr = engine.tracker.step(snap, pose, now_s, remaining_m=remaining)
    bearing = float(getattr(tr, "bearing_rad", 0.0))
    if clearance_fn is not None:
        clearance = clearance_fn(bearing)
    else:
        clearance = depth_clearance_m

    depth_state, scale = depth_gate_decision(clearance, s)
    # Near a verified locked target, the object in the forward cone IS the goal:
    # the generic obstacle stop_gap (~0.56 m raw depth) deadlocks final APPROACH
    # and ARRIVE.  Only for that locked target inside arrive_radius_m, relax to a
    # 5 cm hard collision floor (5..16 cm brake zone); every other obstacle keeps
    # the full stop_gap/brake_gap protection.
    if (engine.nav_mode == "explore" and engine._identity_locked()
            and clearance is not None and math.isfinite(clearance)):
        td_gate = engine.target_distance_for_control()
        arrive_r = engine._target_arrive_radius()
        relax_r = max(arrive_r, float(getattr(s, "target_gate_relax_m", 1.2)))
        if td_gate is not None and td_gate <= relax_r:
            floor, brake = 0.05, max(0.16, float(getattr(s, "stop_gap_m", 0.16)))
            if clearance <= floor:
                depth_state, scale = "STOP", 0.0
            elif clearance <= brake:
                depth_state = "BRAKE"
                scale = max(0.15, (clearance - floor) / max(1e-3, brake - floor))
            else:
                depth_state, scale = "PASS", 1.0
    engine.last_depth_state = depth_state
    v, w = tr.v, tr.w
    if engine.nav_mode == "explore" and engine.policy is not None \
            and engine.policy.mode == "MOVE":
        # explore steps must not fall below the adapter deadband floor: a lower
        # command would be lifted upstream anyway (silent speed mismatch)
        v = min(v, float(getattr(s, "search_vmax", 0.25)))
    # Detour/steering direction comes ONLY from DeepSeek's own waypoint rows
    # (or, inside PASS_DOOR, from the locked door geometry local target).
    # No other hand-written obstacle steering exists here.
    if depth_state == "UNKNOWN":
        if tr.reason == "ROTATE_TO_HEADING":
            v, w = 0.0, tr.w
            reason = "PIVOT_TO_TRACK_HEADING"
        else:
            v, w = 0.0, 0.0
            reason = tr.reason + "+DEPTH_UNKNOWN"
    elif depth_state == "STOP":
        if tr.reason == "ROTATE_TO_HEADING":
            v, w = 0.0, tr.w
            reason = "PIVOT_TO_TRACK_HEADING"
        else:
            v, w = 0.0, 0.0
            reason = "DEPTH_STOP"
    elif depth_state == "BRAKE":
        if tr.reason == "ROTATE_TO_HEADING":
            v, w = 0.0, tr.w
            reason = "ROTATE_TO_HEADING"
        else:
            v *= scale
            w *= scale
            reason = tr.reason + "+BRAKE"
    else:
        reason = tr.reason

    # ---- independent sweep-safety gate for turn subtasks after PASS_DOOR
    if bool(getattr(s, "door_enabled", False)) and engine.current_skill in ("TURN_RIGHT", "TURN_LEFT"):
        ok, why = engine.turn_sweep_ok()
        if not ok:
            v, w = 0.0, 0.0
            reason = "TURN_SWEEP_UNSAFE:" + why
    if not allow_motion:
        v, w = 0.0, 0.0
    # validated target distance near arrival: authoritative FULL stop (v AND w),
    # applied after every gate so no branch can reintroduce motion (P1-1)
    if (engine.nav_mode == "explore"
            and engine._action_mode in ("NORMAL", "MEMORY_APPROACH")):
        td = engine.target_distance_for_control()
        stop_radius = max(
            float(getattr(s, "arrive_stop_m", 0.45)),
            engine._target_stop_distance())
        if td is not None and td <= stop_radius:
            v, w = 0.0, 0.0

    out.update({
        "v": v, "w": w, "reason": reason, "phase": snap.phase,
        "remaining_m": remaining, "depth_state": depth_state,
        "latency_ms": engine.last_latency_ms, "done": snap.done, "stop": snap.stop,
        "bearing_deg": round(math.degrees(bearing), 1),
        "subtask": engine.instruction, "subtask_index": engine.subtask_index,
        "subtask_total": engine.subtask_total,
        "door_state": door_state, "door_skill": engine.current_skill,
    })
    return out
