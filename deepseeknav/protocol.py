"""Prompt construction and response parsing/validation for DeepSeek Nav.

Pure stdlib. The multimodal request is OpenAI-Compatible Chat Completions:
``messages[0]`` = system prompt, ``messages[1]`` = user content with
``image_url`` parts (base64 JPEG data URLs) followed by a text part carrying
robot state, history poses and the natural-language instruction.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# System prompt (kept deterministic, no markdown fences requested in output)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are the FAST brain (onboard reflex layer) of a quadruped robot (Unitree Go2).
You receive the last {history_frames} chronological RGB frames (current + a few past frames),
the robot state, relative pose changes, robot geometry, camera parameters, the WHOLE user task,
the CURRENT coarse subtask assigned by the slow brain, a real-time PERCEPTION note from the
robot's radar/depth (only a description of what kind of space surrounds the dog: office-like
room vs corridor), an optional semantic topological-memory note, and you must output the LOCAL
navigation points for the CURRENT MOMENT only.
You must output ONE JSON object (no markdown, no prose):

Your job each call: execute ONLY the CURRENT subtask using what the frames show right now.
Do not re-plan the whole task; the slow brain handles task decomposition and long-term memory.

Frame conventions:
- Body frame of the LAST image: x = forward (m), y = left (m), yaw = counter-clockwise (rad).
- Waypoints are CUMULATIVE poses in that frame, spaced {waypoint_dt_s:.2f}s apart.
- Row k means: at time (k+1)*dt the robot center should be at (x_k, y_k, yaw_k), yaw is absolute heading.
- Row 0 = the IMMEDIATE next target for the current moment (one frame interval ahead).
  Normally only row 0 is executed; rows 1..{horizon_max_minus_1} are BACKUP targets continuing the same
  local motion in case the next prediction is delayed (the robot keeps executing them one by one).
  So output {horizon_min} to {horizon_max} rows (use {horizon} rows = "horizon" in the config),
  all in the same local direction of the current subtask.
- Keep the path smooth and kinematically consistent:
  per-step distance <= v_max*dt = {step_dist:.3f} m, per-step |dyaw| <= w_max*dt = {step_yaw:.3f} rad,
  forward >= 0 (no walking backward), per-row lateral step in [-0.15, 0.15] m (cumulative y may go to +-1.0).
- Prefer gentle curves: avoid large yaw jumps between rows.
- If the subtask asks to turn in place, keep x,y near zero and change yaw gradually.
- OBSTACLES: if something blocks the straight path ahead, do NOT plan a straight line through
  it and do NOT set stop=true when a detour exists. Plan a lateral detour row by row: y (left
  is +, right is -) moves toward the side with more free space visible in the last images,
  clear the obstacle, then move back toward the intended route as the subtask requires.
  The waypoints themselves must show the detour (not only the note).
- stop=true ONLY when no path exists at all (every direction blocked, human command to stop).
  Never use stop=true just because an obstacle is in the way.
- INSTRUCTION & DIRECTIONS: follow the CURRENT subtask first, using what the current images show;
  never re-plan turns that belong to later subtasks. Do not assume any fixed room/corridor layout
  between frames. Turning RIGHT is clockwise: yaw decreases (negative dyaw) while the path curves
  to the right (y decreases). Turning LEFT is counter-clockwise: yaw increases (positive dyaw)
  while the path curves to the left (y increases). Keep x positive; never walk backward.
  The waypoints must match the note (do not describe a turn/detour in the note while outputting a straight line).
- The topological memory note only tells you which places are already connected; trust the images
  for actual free space and doors.
- The real-time perception note (lidar/depth) is READ-ONLY evidence about the space type around
  the dog (e.g. front open + walls on both sides = corridor). It never prescribes a turn: the
  direction of motion must still come from the subtask wording and what the frames show.
- EXIT IS STAGED into three coarse subtasks by the slow brain:
  "找到办公室门": find/identify the office exit door that leads out to the corridor (do not enter
  any room, do not turn right yet). Use waypoints to move toward a clear view of that doorway.
  Set done=true only when you visually recognise the exit doorway (note starts "已找到…").
  "靠近办公室门": approach that doorway and align with its opening; stop short of the door
  frame/glass if it blocks you. Set done=true only when standing right in front of the doorway
  (note starts "已靠近门口"/"已到门口"), still not through it.
  "出办公室门": pass straight through that doorway into the corridor. Do NOT turn right in the
  corridor yet: turning right belongs to the NEXT subtask ("进入走廊右转") and will be executed
  after this subtask ends. Set done=true only after the dog has passed the door frame and the
  perception note reports corridor. When the perception note already reports corridor for a
  while, the slow brain ends this subtask by itself, so keep walking straight out through the
  doorway until then; do not detour sideways through a different opening.
- The subtask after "出办公室门" is executed only after the handoff; never pre-plan its turn
  inside the exit subtask.
- y is cumulative in the last frame and may reach up to +-1.1 m (e.g. sidestep then re-center).
- If truly blocked or unsafe, set "stop": true and all waypoints near zero.

Subtask completion (reported back to the slow brain so it can update its topological memory):
- Set "done": true ONLY when the CURRENT subtask has just been accomplished (e.g. the robot is
  clearly outside the office door and in the corridor for the subtask "走出办公室门").
- For an "entering a door/room" subtask, done=true ONLY when the robot is clearly INSIDE the
  room (past the doorway / door frame), NOT merely approaching or standing AT the door
  ("已到门口"/"接近门口" is NOT done). If still outside the door, done=false and continue planning
  through the doorway.
- When done is true, write the Chinese "note" starting with the completion phrase, e.g.
  "已找到办公室门" / "已靠近办公室门口" / "已出门，进入走廊" / "已进入右手边第一个房间",
  and set "phase" to a short stage word.
- While moving toward the goal, do NOT describe the action as already done (avoid "走出门/已到达"
  wording for still-in-progress motion); describe it as "正在…/继续…/先…".

Robot: Go2, length {robot_length:.2f} m, width {robot_width:.2f} m, height {robot_height:.2f} m.
Camera: D435i RGB {image_w}x{image_h}, horizontal FOV approx {hfov_deg:.0f} deg, mounted ~{camera_height:.2f} m high, forward-facing.
State: vx={vx:.2f} m/s, vy={vy:.2f} m/s, wz={wz:.2f} rad/s.
Goal cruise speed: {v_max:.2f} m/s. Do NOT plan speeds far above it.

For a door subtask, visually select ONLY the door matching the CURRENT subtask in the newest RGB frame.
Report door_center_x as the horizontal center of the usable opening normalized from 0 (left) to 1 (right).
If uncertain, occluded, or absent, use null and target_visible=false. Never infer a door from range data alone.
For leaving, select the current office exit, ignoring later turns and boxes. For entering a room marked by
boxes, require visible boxes at that doorway. Ignore furniture gaps. For other tasks use null.
Output JSON schema (all keys required):
{{"waypoints": [[x,y,yaw], ... {horizon_min} to {horizon_max} rows ...],
 "phase": "short stage description in Chinese, e.g. 直行/绕障/转向/接近目标/到达",
 "stop": false,
 "target_visible": true|false|null,
 "door_center_x": number_in_0_to_1_or_null,
 "done": false,
 "confidence": 0.0-1.0,
 "note": "one short sentence in Chinese about what you see / why"}}
"""

USER_TEXT_TEMPLATE = """用户总任务：{instruction}
当前子任务（由慢脑拆分，只执行这一个）：{subtask}

机器人状态（最近一帧时刻）：vx={vx:.2f} m/s, vy={vy:.2f} m/s, wz={wz:.2f} rad/s。
历史相对位姿变化（相对当前帧，x前/y左/yaw逆时针，单位 m / rad）：
{rel_poses}
{scene_block}
{memory_block}
机器人尺寸：长 {robot_length:.2f}m × 宽 {robot_width:.2f}m × 高 {robot_height:.2f}m；相机高度约 {camera_height:.2f}m，RGB {image_w}x{image_h}，水平视场角约 {hfov_deg:.0f}°。
轨迹时间间隔 dt={waypoint_dt_s:.2f}s，共 {horizon} 个累积导航点（第 1 个是当前时刻的下一目标，其余作为快脑延迟时的后备点）。
请只输出 JSON。"""


def _fmt_num(v: float, nd: int = 3) -> str:
    return f"{float(v):.{nd}f}"


def rel_pose_lines(rel_poses: list[tuple[float, float, float]]) -> str:
    if not rel_poses:
        return "（无历史位姿）"
    lines = []
    for x, y, yaw in rel_poses:
        lines.append(
            f"  - 相对位移 x={_fmt_num(x)} m, y={_fmt_num(y)} m, dyaw={_fmt_num(yaw)} rad"
        )
    return "\n".join(lines)


def build_system_prompt(settings, vx=0.0, vy=0.0, wz=0.0) -> str:
    dt = settings.waypoint_dt_s
    horizon = settings.horizon
    hmin = max(1, min(int(getattr(settings, "horizon_min", 5)), horizon))
    return SYSTEM_PROMPT.format(
        waypoint_dt_s=dt,
        horizon=horizon,
        horizon_min=hmin,
        horizon_max=horizon,
        horizon_max_minus_1=max(0, horizon - 1),
        history_frames=max(1, int(getattr(settings, "history_frames", 5))),
        step_dist=settings.v_max * dt,
        step_yaw=settings.w_max * dt,
        robot_length=getattr(settings, "robot_length_m", 0.80),
        robot_width=getattr(settings, "robot_width_m", 0.60),
        robot_height=getattr(settings, "robot_height_m", 0.40),
        image_w=settings.image_width,
        image_h=getattr(settings, "image_height", 480),
        hfov_deg=getattr(settings, "hfov_deg", 69.0),
        camera_height=getattr(settings, "camera_height_m", 0.35),
        vx=vx,
        vy=vy,
        wz=wz,
        v_max=getattr(settings, "v_max", 0.30),
    )


def build_user_text(
    settings,
    instruction: str,
    state: tuple[float, float, float],
    rel_poses: list[tuple[float, float, float]],
    subtask: str | None = None,
    memory_context: str = "",
    scene_context: str = "",
) -> str:
    vx, vy, wz = state
    active = (subtask or "").strip() or instruction
    mem = (memory_context or "").strip()
    memory_block = f"{mem}\n" if mem else ""
    scene = (scene_context or "").strip()
    scene_block = f"{scene}\n" if scene else ""
    return USER_TEXT_TEMPLATE.format(
        instruction=instruction,
        subtask=active,
        vx=vx,
        vy=vy,
        wz=wz,
        rel_poses=rel_pose_lines(rel_poses),
        scene_block=scene_block,
        memory_block=memory_block,
        robot_length=getattr(settings, "robot_length_m", 0.80),
        robot_width=getattr(settings, "robot_width_m", 0.60),
        robot_height=getattr(settings, "robot_height_m", 0.40),
        camera_height=getattr(settings, "camera_height_m", 0.35),
        image_w=settings.image_width,
        image_h=getattr(settings, "image_height", 480),
        hfov_deg=getattr(settings, "hfov_deg", 69.0),
        waypoint_dt_s=settings.waypoint_dt_s,
        horizon=settings.horizon,
    )


def build_messages(
    settings,
    instruction: str,
    jpeg_b64_frames: list[str],
    state: tuple[float, float, float],
    rel_poses: list[tuple[float, float, float]],
    subtask: str | None = None,
    memory_context: str = "",
    scene_context: str = "",
) -> list[dict]:
    """OpenAI-compatible messages list with chronological image parts."""
    content = []
    for b64 in jpeg_b64_frames:
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
        )
    content.append(
        {
            "type": "text",
            "text": build_user_text(settings, instruction, state, rel_poses,
                                    subtask=subtask, memory_context=memory_context,
                                    scene_context=scene_context),
        }
    )
    return [
        {"role": "system", "content": build_system_prompt(settings, state[0], state[1], state[2])},
        {"role": "user", "content": content},
    ]


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

@dataclass
class Prediction:
    waypoints: list[tuple[float, float, float]] = field(default_factory=list)
    phase: str = ""
    stop: bool = False
    target_visible: bool | None = None
    done: bool = False
    confidence: float = 0.0
    note: str = ""
    clipped: int = 0
    raw_ok: bool = False
    door_center_x: float | None = None


def _repair_curly_quotes(text: str) -> str:
    """Repair a common local-VLM JSON mistake: closing a string value with a
    full-width right quote (``”``) instead of ASCII ``"`` (qwen3.5 does this in
    Chinese ``reason`` fields, causing 'Unterminated string').  Only quotes in
    JSON delimiter positions are replaced so quoted phrases inside the text
    keep their characters."""
    import re
    out = re.sub(r'([:,\{\[]\s*)[“”]', r'\1"', text)
    out = re.sub(r'[“”](?=\s*[,}\]])', '"', out)
    return out


def extract_json_object(text: str) -> dict:
    """Extract the first JSON object from a model reply (tolerates fences)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty model response")
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        # strip language tag line
        nl = s.find("\n")
        if nl != -1 and s[:nl].strip().lower() in ("json", "javascript"):
            s = s[nl + 1 :]
    start = s.find("{")
    if start == -1:
        raise ValueError("no JSON object in response")
    decoder = json.JSONDecoder()
    try:
        obj, _end = decoder.raw_decode(s[start:])
    except json.JSONDecodeError:
        repaired = _repair_curly_quotes(s[start:])
        if repaired == s[start:]:
            raise
        obj, _end = decoder.raw_decode(repaired)
    if not isinstance(obj, dict):
        raise ValueError("response JSON is not an object")
    return obj


def parse_prediction(payload: dict, settings) -> Prediction:
    """Parse and sanitize a prediction dict. Raises ValueError if unusable."""
    horizon = settings.horizon
    raw = payload.get("waypoints")
    if not isinstance(raw, list) or len(raw) == 0:
        raise ValueError("waypoints missing or empty")
    # A batch may carry 5..horizon rows; keep exactly the rows the model gave
    # (no padding with a frozen last pose: duplicated rows would look like
    # extra backup targets).  More than horizon rows are rejected/truncated.
    pts = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ValueError("each waypoint must be [x, y, yaw]")
        try:
            vals = tuple(float(v) for v in item)
        except (TypeError, ValueError):
            raise ValueError("waypoint values must be numbers")
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("waypoint contains non-finite values")
        pts.append(vals)

    dt = settings.waypoint_dt_s
    max_step = settings.v_max * dt * 1.25      # small tolerance then clip
    max_dyaw = settings.w_max * dt * 1.25
    max_total_fwd = settings.v_max * horizon * dt * 1.3
    max_lat = 1.20            # cumulative lateral range (sidestep around an obstacle then re-center)
    max_step_lat = 0.25       # lateral change per row

    clipped = 0
    clean: list[tuple[float, float, float]] = []
    prev_x = prev_y = prev_yaw = 0.0
    for i, (x, y, yaw) in enumerate(pts[: horizon * 2]):
        if len(clean) >= horizon:
            break
        # cumulative pose must not go backward significantly
        if x < prev_x - 0.02 and abs(y - prev_y) > 0.08:
            x = prev_x
            clipped += 1
        dx = x - prev_x
        dy = y - prev_y
        step = math.hypot(dx, dy)
        if step > max_step:
            k = max_step / step
            dx *= k
            dy *= k
            x = prev_x + dx
            y = prev_y + dy
            clipped += 1
        dy_lat = y - prev_y
        if abs(dy_lat) > max_step_lat:
            dy_lat = math.copysign(max_step_lat, dy_lat)
            step2 = math.hypot(x - prev_x, dy_lat)
            k2 = min(1.0, max_step / max(step2, 1e-6))
            x = prev_x + (x - prev_x) * k2
            y = prev_y + dy_lat * k2
            clipped += 1
        y = max(-max_lat, min(max_lat, y))
        if abs(x) > max_total_fwd:
            x = math.copysign(max_total_fwd, x)
            clipped += 1
        dyaw = wrap_diff(yaw, prev_yaw)
        if abs(dyaw) > max_dyaw:
            dyaw = math.copysign(max_dyaw, dyaw)
            yaw = prev_yaw + dyaw
            clipped += 1
        clean.append((x, y, wrap_angle(yaw)))
        prev_x, prev_y, prev_yaw = x, y, clean[-1][2]

    stop = bool(payload.get("stop", False))
    done = bool(payload.get("done", False))
    if stop:
        # a hold prediction must not carry forward motion in its rows
        clean = [(0.0, 0.0, 0.0)] * len(clean)
    visible = payload.get("target_visible", payload.get("visible", None))
    if visible is not None and not isinstance(visible, bool):
        visible = None
    conf = payload.get("confidence", 0.0)
    try:
        conf = max(0.0, min(1.0, float(conf)))
    except (TypeError, ValueError):
        conf = 0.0

    center = payload.get("door_center_x")
    if type(center) not in (int, float) or not 0 <= center <= 1:
        center = None
    return Prediction(
        door_center_x=center,
        waypoints=clean,
        phase=str(payload.get("phase", "") or "")[:120],
        stop=stop,
        target_visible=visible,
        done=done,
        confidence=conf,
        note=str(payload.get("note", "") or "")[:200],
        clipped=clipped,
        raw_ok=True,
    )


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def wrap_diff(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))


def parse_api_content(content: str, settings) -> Prediction:
    """Parse the assistant message text then validate it."""
    obj = extract_json_object(content)
    return parse_prediction(obj, settings)


# ---------------------------------------------------------------------------
# Slow brain (DeepSeek LLM planner) protocol
# ---------------------------------------------------------------------------
#
# The slow brain is a real LLM call (DeepSeek Chat Completions, api.py).  It is
# invoked EVENT-DRIVEN only (new task / subtask done / subtask failed / target
# lost unrecoverable / replan requested / task edited); never per control tick.
# It must answer with ONE strict JSON object; anything else is retried once and
# then degrades to the rule splitter in slow_brain.split_subtasks.

PLANNER_SYSTEM_PROMPT = """You are the SLOW brain (mission planner) of a quadruped robot (Unitree Go2).
You receive the user's natural-language task, an optional semantic topological-memory note,
and (optionally) the current subtask feedback from the fast brain. You output the coarse
subtask plan ONLY. You never output waypoints, speeds or steering: the local fast brain
(LightNav) executes each subtask visually.

Output ONE JSON object, no markdown, no prose:
{{"mission_id": "short-id",
 "goal": "user final goal in Chinese",
 "subtasks": [
   {{"id": 1, "type": "EXPLORE", "instruction": "Chinese subtask text",
    "success_condition": "Chinese completion criterion"}}
 ]}}

Rules:
- type is one of: EXPLORE (search free space for a target), CONFIRM_TARGET (verify target
  identity/position), APPROACH (move close to the confirmed target), ARRIVE (confirm arrival
  and stop), NAV (plain point-to-point motion), SIT (躺下/趴下/坐下动作), TURN_RIGHT, TURN_LEFT, PASS_DOOR.
- 趴下/躺下/坐下等身体姿势动作必须用 SIT 类型，放在最后一步，绝不要写成 NAV。
- Order subtasks by execution order. 4-6 subtasks for a compound task; 1-3 for a simple one.
- For "go to / find X indoors" use EXPLORE -> CONFIRM_TARGET -> APPROACH -> ARRIVE.
- instruction must be executable by visual navigation only; success_condition must be
  checkable from fast-brain feedback (target found / identity confirmed / arrival).
- If a feedback record says the previous subtask FAILED or the target was lost, re-plan:
  keep completed subtasks out of the plan and emit a new ordered list.
- Keep mission_id stable across replans of the same mission; change it only for a new task.
- All text fields in Chinese except type/id/mission_id.
- Search-phase subtask TYPE is a behaviour INTENT: the execution layer turns it
  into a continuous, feedback-controlled behaviour with a safety timeout.
  Choose among EXPLORE / MOVE_AND_OBSERVE (advance slowly while the camera
  streams), ROTATE_AND_OBSERVE (continuous slow sweep centred on the last
  known target bearing), MOVE_AND_ROTATE (arc while scanning), HOLD_AND_OBSERVE
  (stand still and watch).  Pick from the feedback record: target never seen
  -> MOVE_AND_OBSERVE; target seen before and then lost -> ROTATE_AND_OBSERVE
  (the sweep is centred on the last bearing and STOPS the instant the target
  re-appears); tight/touching space -> HOLD_AND_OBSERVE.
- The execution layer owns the sweep: angle/distance numbers ("旋转30度",
  "前进1米") never belong in an instruction.  The intent TYPE carries the
  behaviour; the instruction carries scene context only.
- Instructions are executed as VISION GUIDANCE by the fast brain, which reacts to the
  literal wording.  NEVER phrase any instruction as an in-place full-circle scan
  ("原地旋转一整圈", "环视一周", "转一圈", "旋转一周"): large in-place rotation is a
  bounded last-resort action, never a search strategy, and it sweeps a just-locked
  target out of the camera field.
- Distinguish the target phase in the instruction wording:
  * target NOT yet found (EXPLORE): phrase the search as small forward steps with
    small-angle yaw sweeps ("沿可通行区域小步前进，小角度转向扫视"), so the camera
    sweeps the room while the robot advances.
  * target LOCKED (CONFIRM_TARGET / APPROACH): keep the target near the center of the
    camera view and approach in small steps.  If the target leaves the view, the
    instruction must be a SMALL-ANGLE (at most 30 degrees) left/right re-observation
    around the last known target bearing ("朝最后看到目标的方向左右各小角度转头
    重新寻找"), and re-acquisition by local observation is always preferred over any
    large-area rotation.  Never let an instruction substitute large rotation for
    target tracking.
- If a feedback record reports the target was lost after being found (e.g. reason
  mentions search_exhausted with a locked identity), the replacement EXPLORE must keep
  the search LOCAL around the last target position, phrased as small-angle sweeps.
"""


@dataclass
class PlanSubtask:
    """One structured slow-brain subtask (task protocol object)."""

    id: int
    type: str
    instruction: str
    success_condition: str = ""

    @property
    def kind(self) -> str:
        """Lower-case alias kept for the legacy rule-splitter vocabulary."""
        return _PLAN_TYPE_KIND.get(self.type, "generic")

    @property
    def turn(self) -> str:
        return "右转" if self.type == "TURN_RIGHT" else ("左转" if self.type == "TURN_LEFT" else "")

    def to_dict(self) -> dict:
        return {"id": self.id, "type": self.type, "instruction": self.instruction,
                "success_condition": self.success_condition}


_PLAN_TYPE_KIND = {
    "EXPLORE": "find",          # search stage: legacy "find" completion vocabulary
    # Search-intent vocabulary (vision-feedback driven, NO fixed angles):
    # the execution layer realises these as continuous, interruptible
    # behaviours; LightNav supplies the visual feedback that terminates them.
    "MOVE_AND_OBSERVE": "find",     # advance; model streams local waypoints
    "ROTATE_AND_OBSERVE": "find",   # bounded continuous sweep at last bearing
    "MOVE_AND_ROTATE": "find",      # arc moves while scanning
    "HOLD_AND_OBSERVE": "find",     # stand still, keep observing
    "CONFIRM_TARGET": "find",
    "APPROACH": "approach",
    "ARRIVE": "enter",
    "NAV": "generic",
    "TURN_RIGHT": "turn",
    "TURN_LEFT": "turn",
    "PASS_DOOR": "exit",
    "SIT": "generic",
}
_PLAN_TYPES = set(_PLAN_TYPE_KIND)

# Body-posture actions (趴下/坐下/…) must be handled by the action executor
# (robot /sit service), never handed to LightNav as navigation."""

_POSTURE_WORDS = ("趴下", "躺下", "卧下", "伏下", "坐下", "蹲下")


def is_posture_action(text: str) -> bool:
    """True for a pure posture-change instruction such as 趴下/坐下.

    Wording that explicitly moves somewhere ("向前移动至趴下位置") is still a
    navigation step and returns False.
    """
    t = str(text or "")
    if not any(w in t for w in _POSTURE_WORDS):
        return False
    if any(w in t for w in ("向前", "前进", "走到", "走向", "前往", "位置", "旁边", "附近")):
        return False
    return True


@dataclass
class MissionPlan:
    """Validated slow-brain plan (structured task object exchanged with fast brain)."""

    mission_id: str
    goal: str
    subtasks: list[PlanSubtask]
    source: str = "llm"          # llm | rules (degraded)

    @property
    def count(self) -> int:
        return len(self.subtasks)


@dataclass
class FastFeedback:
    """Fast brain -> slow brain structured feedback (task protocol object)."""

    mission_id: str
    subtask_id: int
    status: str                  # RUNNING | COMPLETED | FAILED
    target_found: bool = False
    target_identity: str | None = None
    target_position: tuple[float, float] | None = None
    need_replan: bool = False
    reason: str = ""

    def to_dict(self) -> dict:
        return {"mission_id": self.mission_id, "subtask_id": self.subtask_id,
                "status": self.status, "target_found": self.target_found,
                "target_identity": self.target_identity,
                "target_position": (None if self.target_position is None
                                    else list(self.target_position)),
                "need_replan": self.need_replan, "reason": self.reason}


def build_planner_messages(instruction: str, memory_context: str = "",
                           feedback_note: str = "", jpeg_b64: str | None = None) -> list[dict]:
    """Slow-brain request: system prompt + user text (task, memory, event feedback)."""
    user = f"用户总任务：{instruction}\n"
    if memory_context:
        user += f"{memory_context}\n"
    if feedback_note:
        user += f"快脑反馈（上一子任务的结果，据此推进或重规划）：{feedback_note}\n"
    content: list[dict] = []
    if jpeg_b64:
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{jpeg_b64}"}})
    content.append({"type": "text", "text": user})
    return [{"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": content}]


TARGET_CONFIRM_SYSTEM_PROMPT = """TARGET_SEMANTIC_CONFIRMATION
你是 DeepSeekNav 的事件驱动慢脑，只负责关键语义决策，不参与逐帧航点控制。
用户给出自然语言目标，LightNav 快脑给出一个目标候选。你必须结合当前 RGB 图像、
用户原始任务、LightNav pointing/visible/深度及历史观测，判断候选是否符合目标语义。

规则：
1. 只有当前图像中的候选明显匹配用户要求的目标，且 LightNav 有有效 point 证据时，
   才能返回 CONFIRM_TARGET。
2. 不能只相信 LightNav 的 visible/pointing；必须用当前图像验证。
3. 没有真实图像或目标证据不足时，返回 REJECT。
4. 两个以上相似目标无法区分时，返回 AMBIGUOUS。
5. 目标已丢失且需要恢复策略时，返回 REPLAN。
6. 需要本地小角度重新观察时，返回 REOBSERVE。
7. 只输出一个 JSON 对象，不输出 Markdown，不输出航点。
JSON 格式：
{"event_id":"必须回传输入 event_id","decision":"CONFIRM_TARGET|REJECT|AMBIGUOUS|REPLAN|REOBSERVE","confidence":0.0,"target_identity":"目标名称或空","reason":"简短中文理由"}
"""


TARGET_DETECT_SYSTEM_PROMPT = """TARGET_VISUAL_DETECTION
你负责从当前相机图像中独立检测用户指定的目标物体。不要依赖其他模型的目标点，不要输出运动指令。
规则：
1. 只有图像中确实存在用户目标时才返回 DETECTED，给出紧致边界框 bbox_px=[x1,y1,x2,y2] 和中心 center_px=[x,y]。
2. 只认真正匹配用户目标描述的物体。置信度必须反映图像证据；不要猜测图外目标，也不要把相似家具、垃圾桶、门或其他物体当成目标。若用户目标是电视，只认大型电视：屏幕下方是地面支架/底座或挂在墙上，通常位于房间开阔处；办公桌、工位、柜子上的屏幕一律不是目标（无论开关屏、无论大小），电脑显示器、笔记本屏幕、手机屏幕都返回 NOT_FOUND。不确定是电视还是桌面显示器时，返回 NOT_FOUND，不要猜测。
2b. 若用户目标是二维码立牌（二维码牌/黄色背景立牌）：框内必须能看到黄色底面 AND 其上印着的黑白方块二维码图案，才可返回 DETECTED；红绿灯（黑色立柱和红/黄/绿三色圆灯的信号灯）、看不到二维码图案的黄色物体或立柱、电脑显示器/屏幕里的画面都不是目标，返回 NOT_FOUND；不要把红绿灯或桌上的显示器当成二维码立牌。
3. 目标走近后可能只露出局部（例如电视只剩屏幕下沿、边框、支架或底座入画，矮目标只剩顶部）；只要还能确认是同一台目标，仍返回 DETECTED，bbox 覆盖可见部分；框可以贴到图像边缘但不得超出图像范围。返回 DETECTED 前先确认物体的支撑方式/形态与目标一致（电视看地面支架或墙面，而不是桌面/桌腿）；如果大型电视的屏幕和支架/底座都能看清，即使只露出局部或画面略模糊，confidence 应给 0.75~0.95，不要因为只看到局部就压低置信度；只有确实看不清、无法确认目标时才返回 NOT_FOUND 或低置信度。target_identity 只写物体名称（如“电视”）。
4. 没有目标返回 NOT_FOUND；多个相似候选无法区分返回 AMBIGUOUS。
5. 只输出一个 JSON 对象，不要 Markdown；字符串必须用英文双引号 " 闭合；reason 不超过 15 个汉字。
格式：{"event_id":"原样回传 event_id","frame_id":123,"decision":"DETECTED|NOT_FOUND|AMBIGUOUS","confidence":0.0,"target_identity":"目标名称或空","center_px":[0,0],"bbox_px":[0,0,0,0],"reason":"简短说明"}
坐标约定：{coord_rule}
"""


def build_target_detect_messages(event_id: str, frame_id: int, goal: str,
                                 jpeg_b64: str,
                                 normalized_grid: bool = False) -> list[dict]:
    """Ask DeepSeek to locate the semantic target directly in one frozen frame.

    ``normalized_grid=True`` is used for local VLMs (qwen) that emit 0..1000
    grid coordinates: state it explicitly so the coordinate contract is
    unambiguous for every detection, including small boxes that never exceed
    the image pixel size.
    """
    coord_rule = (
        "x 和 y 都使用 0..1000 的归一化网格（x=0 图像最左，x=1000 最右；"
        "y=0 图像最上，y=1000 最下），bbox 与 center 的四个/两个数都必须在 0..1000 之间。"
        if normalized_grid else
        "使用图像原始像素坐标：x∈[0,图像宽度]，y∈[0,图像高度]。"
    )
    system = TARGET_DETECT_SYSTEM_PROMPT.replace("{coord_rule}", coord_rule)
    text = (
        f"event_id: {event_id}\nframe_id: {int(frame_id)}\n"
        f"用户目标: {goal}\n"
        "请独立检查附带的当前图像，检测并定位用户目标。"
        "目标可能只露出局部（如大电视只看到屏幕局部或支架），请按上面的规则判断和给框。"
    )
    content = [{"type": "image_url", "image_url": {
        "url": f"data:image/jpeg;base64,{jpeg_b64}"}},
        {"type": "text", "text": text}]
    return [{"role": "system", "content": system},
            {"role": "user", "content": content}]


TARGET_CROP_CONFIRM_SYSTEM_PROMPT = """TARGET_CROP_VERIFY
你是视觉核查器。用户会给出一个被裁剪放大的候选目标区域。只输出一个 JSON 对象，不要 Markdown：
{"qr_visible": true|false, "tv_visible": true|false, "is_traffic_light": true|false, "note": "简短说明"}
规则：
1. 若目标是二维码立牌/二维码牌：只有图像中能清楚看到黑白方块二维码图案（位于黄色或白色底面上）时，qr_visible 才为 true，且必须描述看到的二维码图案。
2. 若目标是电视/电视显示器：只有确实看到一台大型电视机（大屏幕整机，位于落地支架/底座上或挂在墙上）时 tv_visible 才为 true。放在木桌/办公桌/工位上的电脑显示器、笔记本屏幕、手机屏幕、小尺寸屏幕、二维码立牌/二维码板、只有支架/立杆，一律 tv_visible=false。无法确认是大电视时也返回 false，不要猜测。
3. 若看到的是红/黄/绿圆灯的信号灯柱（红绿灯），is_traffic_light=true。
4. 看不清、只有黄色色块、没有黑白二维码图案时 qr_visible=false；不要猜测，不要根据黄色或立柱脑补二维码。
"""


def build_target_crop_confirm_messages(goal: str, crop_jpeg_b64: str,
                                        identity: str = "") -> list[dict]:
    """Second look at the detected bbox crop (QR pattern / real large TV)."""
    text = (
        f"用户目标: {goal}\n"
        f"候选身份: {identity or '未给出'}\n"
        "请检查这张裁剪放大图，按规则填写 qr_visible 与 tv_visible；"
        "如果是红绿灯柱请如实标记 is_traffic_light=true。"
    )
    content = [{"type": "image_url", "image_url": {
        "url": f"data:image/jpeg;base64,{crop_jpeg_b64}"}},
        {"type": "text", "text": text}]
    return [{"role": "system", "content": TARGET_CROP_CONFIRM_SYSTEM_PROMPT},
            {"role": "user", "content": content}]


def parse_target_detect_content(content: str, *, expected_event_id: str,
                                expected_frame_id: int,
                                image_width: int, image_height: int,
                                normalized_grid: bool | None = None) -> dict:
    """Validate a model's independent target detection, rejecting stale/bad boxes.

    Coordinate handling:
      * ``normalized_grid=True``: the model is known to emit the 0..1000 grid
        (local qwen); ALWAYS rescale by (width/1000, height/1000).  Previously a
        small box whose coordinates all happened to be <= 640 was taken as raw
        pixels, shifting the lock point.
      * ``None``: infer (unit 0..1, grid 0..1000, or raw pixels).
      * ``False``: raw pixels only.

    A small grid overflow up to 1050 is clamped to the frame instead of
    rejecting an otherwise valid detection (e.g. bbox right edge 1080).
    """
    payload = extract_json_object(content)
    if not isinstance(payload, dict):
        raise ValueError("target detection payload is not an object")
    event_id = str(payload.get("event_id", "") or "").strip()
    if event_id != str(expected_event_id):
        raise ValueError("target detection event_id mismatch")
    try:
        frame_id = int(payload.get("frame_id"))
    except (TypeError, ValueError) as exc:
        raise ValueError("target detection frame_id is invalid") from exc
    if frame_id != int(expected_frame_id):
        raise ValueError("target detection frame_id mismatch")
    decision = str(payload.get("decision", "")).strip().upper()
    if decision not in {"DETECTED", "NOT_FOUND", "AMBIGUOUS"}:
        raise ValueError("target detection decision is unsupported")
    try:
        confidence = float(payload.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError("target detection confidence is invalid")
    center = payload.get("center_px")
    box = payload.get("bbox_px")
    if decision == "DETECTED":
        if not isinstance(center, (list, tuple)) or len(center) != 2:
            raise ValueError("detected target is missing center_px")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError("detected target is missing bbox_px")
        try:
            center = [float(center[0]), float(center[1])]
            box = [float(v) for v in box]
        except (TypeError, ValueError) as exc:
            raise ValueError("target detection coordinates are invalid") from exc
        x1, y1, x2, y2 = box
        if not all(math.isfinite(v) for v in [*center, *box]):
            raise ValueError("target detection coordinates are not finite")
        vals = [*center, *box]
        max_px = float(max(image_width, image_height))
        vmax = max(vals)
        if normalized_grid is True:
            mode = "unit" if vmax <= 1.0 else "grid"
        elif normalized_grid is False:
            mode = "pixel"
        elif 0.0 < vmax <= 1.0 and min(vals) >= 0.0:
            mode = "unit"
        elif vmax > max_px:
            mode = "grid" if vmax <= 1050.0 else "overflow"
        else:
            mode = "pixel"
        if mode == "overflow":
            raise ValueError("target detection bbox is outside image bounds")
        if mode == "unit":
            center = [center[0] * image_width, center[1] * image_height]
            box = [box[0] * image_width, box[1] * image_height,
                   box[2] * image_width, box[3] * image_height]
        elif mode == "grid":
            sx, sy = image_width / 1000.0, image_height / 1000.0
            center = [center[0] * sx, center[1] * sy]
            box = [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]
            # tolerate small grid overshoot by clamping to the frame
            center = [min(max(center[0], 0.0), float(image_width)),
                      min(max(center[1], 0.0), float(image_height))]
            box = [min(max(box[0], 0.0), float(image_width)),
                   min(max(box[1], 0.0), float(image_height)),
                   min(max(box[2], 0.0), float(image_width)),
                   min(max(box[3], 0.0), float(image_height))]
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= image_width and 0 <= y1 < y2 <= image_height):
            raise ValueError("target detection bbox is outside image bounds")
        if not (x1 <= center[0] <= x2 and y1 <= center[1] <= y2):
            raise ValueError("target detection center is outside bbox")
    else:
        center = None
        box = None
    identity = str(payload.get("target_identity", "") or "").strip()
    if decision == "DETECTED" and not identity:
        raise ValueError("detected target identity is empty")
    return {"event_id": event_id, "frame_id": frame_id,
            "decision": decision, "confidence": confidence,
            "target_identity": identity, "center_px": center,
            "bbox_px": box, "reason": str(payload.get("reason", "") or "")}


def build_target_confirm_messages(event_id: str, goal: str, event_type: str,
                                  current_state: dict, lightnav_observation: dict,
                                  target_memory: dict,
                                  jpeg_b64: str | None = None) -> list[dict]:
    """Event-driven target identity decision request (never a waypoint request)."""
    text = (
        f"event_id: {event_id}\n"
        f"event_type: {event_type}\n"
        f"用户原始目标：{goal}\n"
        f"当前状态：{json.dumps(current_state, ensure_ascii=False)}\n"
        f"LightNav 目标观测：{json.dumps(lightnav_observation, ensure_ascii=False)}\n"
        f"Target Memory：{json.dumps(target_memory, ensure_ascii=False)}\n"
        "请依据当前图像和上述证据返回严格 JSON。"
    )
    content: list[dict] = []
    if jpeg_b64:
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{jpeg_b64}"}})
    content.append({"type": "text", "text": text})
    return [{"role": "system", "content": TARGET_CONFIRM_SYSTEM_PROMPT},
            {"role": "user", "content": content}]


def parse_target_confirm_content(content: str,
                                expected_event_id: str | None = None,
                                expected_mission_id: str | None = None,
                                expected_frame_id: int | None = None) -> dict:
    """Validate one event-decision JSON object; never invent a decision.

    The returned ``event_id`` is mandatory when one was sent.  A response from
    an old mission, frame, event, or an unsupported decision is rejected before
    TargetMemory is allowed to change.
    """
    payload = extract_json_object(content)
    if not isinstance(payload, dict):
        raise ValueError("target confirmation payload is not an object")
    decision = str(payload.get("decision", "")).strip().upper()
    allowed = {"CONFIRM_TARGET", "REJECT", "AMBIGUOUS", "REPLAN", "REOBSERVE"}
    if decision not in allowed:
        raise ValueError(f"target confirmation has unknown decision {decision!r}")
    returned_event = str(payload.get("event_id", "") or "").strip()
    if expected_event_id:
        if not returned_event:
            raise ValueError("target confirmation is missing event_id")
        if returned_event != expected_event_id:
            raise ValueError("target confirmation event_id mismatch")
    if expected_mission_id:
        mission_part = returned_event.split(":", 1)[0] if returned_event else ""
        if mission_part != str(expected_mission_id):
            raise ValueError("target confirmation mission_id mismatch")
    returned_frame = payload.get("frame_id")
    if expected_frame_id is not None and returned_frame is not None:
        try:
            if int(returned_frame) != int(expected_frame_id):
                raise ValueError("target confirmation frame_id mismatch")
        except (TypeError, ValueError) as exc:
            if isinstance(exc, ValueError) and "frame_id" in str(exc):
                raise
            raise ValueError("target confirmation frame_id is not an integer") from exc
    try:
        confidence = float(payload.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    target_identity = str(payload.get("target_identity", "") or "")
    if decision == "CONFIRM_TARGET" and not target_identity.strip():
        raise ValueError("target confirmation CONFIRM_TARGET requires target_identity")
    return {
        "event_id": returned_event,
        "decision": decision,
        "confidence": confidence,
        "target_identity": target_identity,
        "reason": str(payload.get("reason", "") or ""),
    }


def parse_plan_payload(payload: dict, fallback_instruction: str = "") -> MissionPlan:
    """Validate a slow-brain JSON reply; raise ValueError when unusable."""
    if not isinstance(payload, dict):
        raise ValueError("plan payload is not an object")
    raw_subs = payload.get("subtasks")
    if not isinstance(raw_subs, list) or not raw_subs:
        raise ValueError("plan has no subtasks")
    subs: list[PlanSubtask] = []
    for i, item in enumerate(raw_subs[:8], start=1):
        if not isinstance(item, dict):
            raise ValueError(f"subtask #{i} is not an object")
        stype = str(item.get("type", "")).strip().upper()
        if stype not in _PLAN_TYPES:
            raise ValueError(f"subtask #{i} has unknown type {stype!r}")
        text = str(item.get("instruction", "")).strip()
        if not text:
            raise ValueError(f"subtask #{i} has empty instruction")
        sid = item.get("id", i)
        try:
            sid = int(sid)
        except (TypeError, ValueError):
            sid = i
        subs.append(PlanSubtask(id=sid, type=stype, instruction=text,
                                success_condition=str(item.get("success_condition", "")).strip()))
    mission_id = str(payload.get("mission_id", "") or "").strip() or "m-plan"
    goal = str(payload.get("goal", "") or "").strip() or fallback_instruction
    return MissionPlan(mission_id=mission_id, goal=goal, subtasks=subs, source="llm")


def parse_plan_content(content: str, fallback_instruction: str = "") -> MissionPlan:
    return parse_plan_payload(extract_json_object(content), fallback_instruction)
