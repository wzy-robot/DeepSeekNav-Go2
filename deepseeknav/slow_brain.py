"""Slow brain: coarse subtask planning + semantic topological memory.

Architecture (cloud-edge split agreed with the user):

* Slow brain receives the natural-language task and splits it into COARSE
  subtasks (e.g. "走出办公室门" -> "进入走廊右转" -> "进入右手边第一个门").
  It does NOT output waypoints and does NOT call the multimodal API.
  The rule-based splitter below is deterministic and offline; a desktop
  WorkBuddy planner can be plugged in later through ``SlowBrain(planner=...)``
  (callable ``instruction -> list[str]``) without touching the fast brain.
* Fast brain (NX, 20 Hz + local direct API) executes ONE current subtask: it
  looks at the current + past frames, outputs local navigation points for the
  current moment (5-10 rows; normally only the first row is executed, the rest
  are backups while a fresh prediction is delayed).
* When the fast brain reports the current subtask completed, the result is
  returned to the slow brain.  The slow brain then writes the semantic
  topological memory: places (office, corridor, right-hand first door ...) as
  nodes with odom poses, and the transitions between them as edges
  ("办公室 ↔ 走廊 via 走出办公室门").  The memory is persisted as JSON and
  injected (short text) into the fast brain's prompt so later subtasks know
  what connects to what.

Pure stdlib, no ROS/numpy, unit-testable offline.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from typing import Callable, Optional

# ---------------------------------------------------------------------------
# Subtask planning (coarse)
# ---------------------------------------------------------------------------

_FILLER_RE = re.compile(r"^(?:先|首先|然后|接着|随后|之后)\s*")
# connectors that separate two coarse actions
_CONNECTOR_RE = re.compile(
    r"(?:[，,；;]?\s*(?:然后|接着|随后|之后|并且|并|而后|再然后|再)\s*)|(?:[，,；;。])"
)
# door-exit prefix inside a segment: "走出办公室门" from "走出办公室门进入走廊右转"
_EXIT_PREFIX_RE = re.compile(
    r"^\s*(?:(?:先|首先)\s*)?(?:(?:走|跑|挪|移)\s*)?出\s*[^，,。；;]*?门[口]?\s*"
)
_EXIT_KIND_RE = re.compile(
    r"(?:走|挪|移|跑)?出(?!发|去|席)\s*[^，,。；;]*?门|出门"
    r"|(?:走|挪|移|跑)?出\s*(?:当前|这个|这间|该|本)?\s*(?:办公室|房间|室内|屋(?:子)?)"
)
_ENTER_KIND_RE = re.compile(r"进入|进到|走进|走入|走到|进门")
_TURN_RE = re.compile(r"右转|右拐|左转|左拐|转弯|拐弯")
# The exit stage itself is staged into: find the door -> approach -> pass through
# into the corridor.  A "door area" stage is recognised by these verbs.
_FIND_RE = re.compile(r"找到|寻找|寻路|搜[索寻]|定位.*门|锁定.*门")
_APPROACH_RE = re.compile(r"靠近|接近|走近|逼近|驶近")


@dataclass
class Subtask:
    text: str
    kind: str = "generic"        # find | approach | exit | enter | turn | generic
    turn: str = ""               # "右转" / "左转" / "" (direction word from the task)


@dataclass
class SubtaskPlan:
    instruction: str
    subtasks: list[Subtask] = field(default_factory=list)
    source: str = "rules"


_DEPARTURE_RE = re.compile(
    r"^\s*(?:从|在|位于)\s*[^，,。；;里内中]{1,12}(?:里|内|中)?\s*(?:出发|开始)[，,；;]?\s*"
)


def _clean_segment(seg: str) -> str:
    seg = seg.strip()
    seg = _FILLER_RE.sub("", seg).strip()
    seg = _DEPARTURE_RE.sub("", seg).strip()
    return seg.strip(" ，,；;。").strip()


_PURE_STOP_RE = re.compile(r"(?:停止|停下|停住)[。.!！]?$")
_ACTION_VERB_RE = re.compile(
    r"走|跑|进入|进到|走进|走入|右转|左转|右拐|左拐|拐弯|转弯|寻找|靠近|接近|绕过|沿|穿过|出去|出来"
)


def _is_pure_stop_clause(seg: str) -> bool:
    seg = (seg or "").strip()
    if not seg or not _PURE_STOP_RE.search(seg):
        return False
    return _ACTION_VERB_RE.search(seg) is None


def classify_subtask(text: str) -> Subtask:
    turn = ""
    m = _TURN_RE.search(text)
    if m:
        turn = "右转" if ("右" in m.group(0)) else ("左转" if "左" in m.group(0) else "转弯")
    if _FIND_RE.search(text):
        kind = "find"
    elif _APPROACH_RE.search(text):
        kind = "approach"
    elif _EXIT_KIND_RE.search(text):
        kind = "exit"
    elif _ENTER_KIND_RE.search(text):
        kind = "enter"
    elif m:
        kind = "turn"
    else:
        kind = "generic"
    return Subtask(text=text, kind=kind, turn=turn)


def split_subtasks(instruction: str) -> list[Subtask]:
    """Split a natural-language navigation task into coarse subtasks.

    Example:
      "走出办公室门进入走廊右转然后进入右手边第一个门"
      -> ["走出办公室门", "进入走廊右转", "进入右手边第一个门"]

    Falls back to one subtask carrying the whole instruction when nothing
    coarse can be separated (the slow brain still accepts it).
    """
    text = (instruction or "").strip()
    if not text:
        return []
    raw_parts = [p for p in _CONNECTOR_RE.split(text) if p and p.strip()]
    segments: list[str] = []
    enter_after_turn = re.compile(
        r"^(?:向右|向左|往右|往左)?\s*(?:右转|右拐|左转|左拐|转弯)[，,；;]?\s*(?=(?:进入|进到|走进|走入|走到|进门))"
    )
    for part in raw_parts:
        m = _EXIT_PREFIX_RE.match(part)
        if m and m.end() < len(part.strip()):
            rest = part[m.end():].strip()
            # keep a trailing pure turn ("出门右转") together with the exit
            if rest and _TURN_RE.fullmatch(rest.strip(" ，,。；;")):
                segments.append(_clean_segment(part[:m.end()] + rest))
            elif enter_after_turn.match(rest):
                tm = enter_after_turn.match(rest)
                turn_part = rest[:tm.end()].strip(" ，,；;")
                tail = rest[tm.end():].strip(" ，,；;")
                segments.append(_clean_segment(part[:m.end()] + turn_part))
                if tail:
                    segments.append(_clean_segment(tail))
            else:
                segments.append(_clean_segment(part[:m.end()]))
                segments.append(_clean_segment(rest))
        else:
            segments.append(_clean_segment(part))
    # Trailing pure stop / completion clauses ("整个机身通过门框后停止",
    # "并在办公室内停止", "停止") belong to the PREVIOUS action, not a new
    # navigation subtask: merge them so the preceding skill (e.g. PASS_DOOR)
    # ends the task directly.
    merged: list[str] = []
    for seg in segments:
        if not seg:
            continue
        if merged and _is_pure_stop_clause(seg):
            merged[-1] = merged[-1] + "，" + seg
        else:
            merged.append(seg)
    segments = merged
    # Stage the exit: "出办公室门" is split into COARSE stages
    #   找到办公室门 -> 靠近办公室门 -> 出办公室门
    # so the fast brain first LOCATES the office door, then approaches the
    # doorway, then passes through it.  Once the dog has passed the door it is
    # already in the corridor -> the next subtask ("进入走廊右转") does the
    # corridor turn.  An exit segment that already carries the turn word
    # ("走出办公室门右转") is kept as one stage (legacy wording).
    staged: list[str] = []
    for seg in segments:
        if not seg:
            continue
        sub = classify_subtask(seg)
        if sub.kind == "exit" and not sub.turn:
            office = place_of_exit(seg) or "出口"
            staged.append(f"找到{office}门")
            staged.append(f"靠近{office}门")
            staged.append(seg)
        else:
            staged.append(seg)
    subs = [classify_subtask(s) for s in staged if s]
    if not subs:
        subs = [classify_subtask(_clean_segment(text))]
    return subs


def place_of_enter(text: str) -> str:
    """Extract the place name right after an enter verb ("进入走廊右转" -> "走廊")."""
    m = re.search(r"(?:进入|进到|走进|走入|走到|进门|进)\s*([^，,。；;]*)", text)
    if not m:
        return ""
    place = m.group(1).strip()
    # drop a trailing turn clause: "走廊右转" / "走廊后右拐" -> "走廊"
    place = re.sub(
        r"(?:后)?\s*(?:向右|向左|往右|往左)?\s*(?:右转|右拐|左转|左拐|转弯|拐弯).*$",
        "",
        place,
    ).strip()
    place = re.sub(r"(?:内|里面|里)?\s*去$", "", place).strip()
    place = re.sub(r"(?:内|里面|里)$", "", place).strip()
    place = re.sub(r"(?:里面|房间内|室内)$", "房间", place).strip()
    return place


def place_of_exit(text: str) -> str:
    """Place the robot leaves: "走出办公室门" -> "办公室"; "" when unknown."""
    m = re.search(r"出(?!发|去|席)\s*([^，,。；;]{0,12}?)\s*门", text)
    if not m:
        return ""
    return m.group(1).strip()


def start_place_label(instruction: str) -> str:
    """Semantic label of the start node (where the robot is when the task begins)."""
    p = place_of_exit(instruction)
    if p:
        return p
    # explicit departure wording first: "从走廊出发…" / "在走廊里开始…"
    m = re.search(
        r"(?:从|在|位于)\s*([^，,。；;里内中]{1,12})(?:里|内|中)?\s*(?:出发|开始)",
        instruction,
    )
    if m and m.group(1).strip():
        return m.group(1).strip()
    m = re.search(
        r"(?:从|在|位于)\s*([^，,。；;里内中]{1,12})(?:里|内|中)?\s*"
        r"(?:进入|走向|右转|左转|右拐|左拐|转弯|走|出发|前进|前行)",
        instruction,
    )
    if m and m.group(1).strip():
        return m.group(1).strip()
    return "起点"


_STAGE_VERBS = r"(?:找到|寻找|搜索|寻路|锁定|定位|靠近|接近|走近|逼近)"


def _stage_target(text: str) -> str:
    """Door object named in a find/approach stage: '找到办公室门' -> '办公室门'."""
    m = re.search(_STAGE_VERBS + r"\s*(.+)$", (text or "").strip())
    if not m:
        return ""
    target = m.group(1).strip(" ，,。；;")
    target = re.sub(r"(?:门口|门前|入口)$", "", target).strip()
    return target


def destination_label(sub: Subtask, next_sub: Optional[Subtask]) -> str:
    """Semantic label of the node reached when ``sub`` completes."""
    if sub.kind == "find":
        target = _stage_target(sub.text)
        return target or "出口门"
    if sub.kind == "approach":
        target = _stage_target(sub.text)
        if not target:
            return "门口"
        return target + "口" if target.endswith("门") else target + "处"
    if sub.kind == "exit":
        if next_sub is not None:
            place = place_of_enter(next_sub.text)
            if place:
                return place
        return "门外"
    place = place_of_enter(sub.text)
    if place:
        if sub.turn:
            return f"{place}{sub.turn}处"
        return place
    if sub.kind == "turn" and sub.turn:
        return f"{sub.turn}处"
    # generic motion: use a short phrase as the place label
    short = sub.text.strip()
    return short[:16] if short else "下一地点"


# ---------------------------------------------------------------------------
# Semantic topological memory
# ---------------------------------------------------------------------------

def _norm_label(label: str) -> str:
    return re.sub(r"\s+", "", (label or "").strip()) or "未命名地点"


class TopoMemory:
    """Places (nodes) + traversed connections (edges) remembered by the slow brain.

    Nodes carry the odom pose where the place was reached; edges carry the
    subtask that connected two places (e.g. 办公室 ↔ 走廊 via 走出办公室门).
    """

    def __init__(self, path: str = "", max_transitions: int = 40) -> None:
        self.path = (path or "").strip()
        self.max_transitions = int(max_transitions)
        self.nodes: dict[str, dict] = {}
        self.edges: list[dict] = []
        self.transitions: list[dict] = []
        self.routes: list[dict] = []
        if self.path and os.path.isfile(self.path):
            self.load()

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {"version": 1, "nodes": self.nodes, "edges": self.edges,
                "transitions": self.transitions, "routes": self.routes}

    def load(self) -> bool:
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            nodes = data.get("nodes") or {}
            if isinstance(nodes, dict):
                self.nodes = nodes
            self.edges = list(data.get("edges") or [])
            self.transitions = list(data.get("transitions") or [])
            self.routes = list(data.get("routes") or [])
            return True
        except (OSError, ValueError, TypeError):
            return False

    def reset(self) -> None:
        """Clear in-memory history so a new mission starts with no stale places."""
        self.nodes = {}
        self.edges = []
        self.transitions = []
        self.routes = []

    def scope_to_mission(self, mission_id: str) -> None:
        """Persist this mission under a separate file, never overwriting shared history."""
        if not self.path:
            return
        import re as _re
        base, ext = os.path.splitext(self.path)
        tag = _re.sub(r"[^A-Za-z0-9_-]", "", str(mission_id or ""))[:24]
        if not tag:
            import time as _time
            tag = _time.strftime("%Y%m%d_%H%M%S")
        suffix = f"_{tag}"
        if base.endswith(suffix):
            return
        self.path = f"{base}{suffix}{ext}"

    def save(self) -> None:
        if not self.path:
            return
        try:
            d = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(d, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".topo_", suffix=".json", dir=d)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)
        except OSError:
            pass

    # ------------------------------------------------------------ mutation
    def save_route(self, task: str, points, target_odom=None,
                   confidence: float = 0.0) -> None:
        """Persist a compact relative route and its confirmed target pose."""
        route_points = []
        for point in points or []:
            if not isinstance(point, dict):
                continue
            try:
                item = {key: float(point[key]) for key in ("x", "y", "yaw")}
            except (KeyError, TypeError, ValueError):
                continue
            if all(math.isfinite(value) for value in item.values()):
                route_points.append(item)
        target = None
        if target_odom is not None:
            try:
                candidate = [float(value) for value in target_odom]
                if candidate and all(math.isfinite(value) for value in candidate):
                    target = candidate
            except (TypeError, ValueError):
                target = None
        task_key = (task or "").strip()
        if not task_key:
            return
        record = {
            "task": task_key,
            "points": route_points[-120:],
            "target_odom": target,
            "confidence": max(0.0, min(1.0, float(confidence))),
        }
        self.routes = [item for item in self.routes
                       if item.get("task") != task_key]
        self.routes.append(record)
        self.routes = self.routes[-self.max_transitions:]
        self.save()

    def add_node(self, label: str, pose=None, kind: str = "place",
                 timestamp_s: Optional[float] = None) -> str:
        lab = _norm_label(label)
        node = self.nodes.get(lab)
        if node is None:
            node = {"label": lab, "kind": kind, "visits": 0,
                    "x": None, "y": None, "yaw": None,
                    "first_t": timestamp_s, "last_t": timestamp_s}
            self.nodes[lab] = node
        node["visits"] = int(node.get("visits", 0)) + 1
        node["last_t"] = timestamp_s
        if pose is not None:
            node["x"] = float(getattr(pose, "x", 0.0))
            node["y"] = float(getattr(pose, "y", 0.0))
            node["yaw"] = float(getattr(pose, "yaw", 0.0))
            if node["first_t"] is None:
                node["first_t"] = timestamp_s
        return lab

    def node_pose(self, node_id: str) -> Optional[tuple[float, float]]:
        node = self.nodes.get(node_id)
        if not node or node.get("x") is None or node.get("y") is None:
            return None
        return (float(node["x"]), float(node["y"]))

    def add_edge(self, from_id: str, to_id: str, action: str,
                 timestamp_s: Optional[float] = None,
                 displacement_m: float = 0.0) -> Optional[dict]:
        if not from_id or not to_id or from_id == to_id:
            return None
        key = (from_id, to_id)
        for e in self.edges:
            if (e.get("from"), e.get("to")) == key:
                e["count"] = int(e.get("count", 0)) + 1
                e["last_t"] = timestamp_s
                acts = e.setdefault("actions", [])
                if action and action not in acts:
                    acts.append(action)
                if displacement_m > float(e.get("max_displacement_m", 0.0)):
                    e["max_displacement_m"] = round(float(displacement_m), 2)
                return e
        edge = {
            "from": from_id, "to": to_id,
            "actions": [action] if action else [],
            "count": 1,
            "last_t": timestamp_s,
            "max_displacement_m": round(float(displacement_m), 2),
        }
        self.edges.append(edge)
        return edge

    def add_transition(self, record: dict) -> None:
        self.transitions.append(record)
        if len(self.transitions) > self.max_transitions:
            self.transitions = self.transitions[-self.max_transitions:]

    # ------------------------------------------------------------ prompt text
    def context_text(self, current_id: str = "", max_edges: int = 6) -> str:
        """Short Chinese summary for the fast-brain prompt (empty when memory empty)."""
        if not self.nodes and not self.edges:
            return ""
        lines = ["语义拓扑记忆（慢脑已探索并记住的地点连接，仅供参考，不要假设未列出的布局）："]
        nodes = list(self.nodes.items())[-8:]
        for label, node in nodes:
            # pose values are NOT injected (odom resets across robot restarts); the
            # memory prompt only tells the model which places exist and how they connect
            mark = "（当前所在）" if label == current_id else ""
            lines.append(f"- 地点「{label}」{mark}")
        for e in self.edges[-max_edges:]:
            acts = e.get("actions") or []
            via = f"（通过「{acts[-1]}」）" if acts else ""
            lines.append(f"- 连接：{e.get('from')} ↔ {e.get('to')} {via}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Slow brain
# ---------------------------------------------------------------------------

class FilePlanner:
    """Loads a coarse subtask plan produced on the desktop (WorkBuddy output).

    JSON file schema: ``{"instruction": "...", "subtasks": ["...", "..."]}``.
    If the file is missing, unparsable or written for a different instruction,
    a ValueError is raised so ``SlowBrain`` falls back to the rule splitter.
    """

    def __init__(self, path: str) -> None:
        self.path = path

    def __call__(self, instruction: str) -> list[str]:
        with open(self.path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError("planner plan is not a JSON object")
        planned_for = str(data.get("instruction", "") or "").strip()
        subs = data.get("subtasks")
        if not isinstance(subs, list) or not subs:
            raise ValueError("planner plan has no subtasks")
        if planned_for and planned_for != (instruction or "").strip():
            raise ValueError("planner plan is for a different instruction")
        return [str(s).strip() for s in subs if str(s).strip()]


class SlowBrain:
    """Coarse planner + result receiver that maintains the topological memory."""

    def __init__(self, memory: Optional[TopoMemory] = None,
                 planner: Optional[Callable[[str], list[str]]] = None) -> None:
        self.memory = memory or TopoMemory()
        self.planner = planner
        self.plan: Optional[SubtaskPlan] = None
        self.idx = 0
        self.from_node_id = ""
        self.results: list[dict] = []
        # distance accumulated inside the staged exit (find/approach stages) so
        # the final office<->corridor edge records the whole way out
        self._stage_disp = 0.0

    # ------------------------------------------------------------ planning
    def start_instruction(self, instruction: str, start_pose=None,
                          timestamp_s: Optional[float] = None) -> SubtaskPlan:
        text = (instruction or "").strip()
        subs: list[Subtask] = []
        source = "rules"
        if self.planner is not None:
            try:
                planned = self.planner(text)
                if planned:
                    # external (desktop WorkBuddy) wording is kept verbatim
                    subs = [classify_subtask(str(s).strip().strip(" ，,；;。").strip())
                            for s in planned if s and str(s).strip()]
                    source = "external"
            except Exception:  # noqa: BLE001 - planner failure falls back to rules
                subs = []
        if not subs:
            subs = split_subtasks(text)
        if not subs:
            subs = [Subtask(text=text, kind="generic")]
        self.plan = SubtaskPlan(instruction=text, subtasks=subs, source=source)
        self.idx = 0
        self.results = []
        self._stage_disp = 0.0
        self.from_node_id = self.memory.add_node(
            start_place_label(text), start_pose, kind="start", timestamp_s=timestamp_s
        )
        return self.plan

    @property
    def plan_count(self) -> int:
        return len(self.plan.subtasks) if self.plan else 0

    @property
    def current_subtask(self) -> Optional[Subtask]:
        if self.plan is None:
            return None
        if 0 <= self.idx < len(self.plan.subtasks):
            return self.plan.subtasks[self.idx]
        return None

    # ------------------------------------------------------------ result intake
    def finish_current(self, arrival_pose=None, timestamp_s: Optional[float] = None,
                       model_phase: str = "", model_note: str = "",
                       frames_n: int = 0, evidence: str = "",
                       displacement_m: Optional[float] = None) -> Optional[dict]:
        """Receive the fast brain's completion report for the current subtask.

        Find/approach stages are doorway PROGRESS inside the exit, not places
        of their own: they are logged as transitions without a new node/edge
        (the topological place connection is still 办公室 <-> 走廊, recorded
        when the exit stage itself completes).  Any other subtask records the
        semantic connection (from place -> destination place) in the
        topological memory, persists it, and advances to the next subtask.
        """
        sub = self.current_subtask
        if sub is None:
            return None
        next_idx = self.idx + 1
        next_sub = (self.plan.subtasks[next_idx]
                    if self.plan and next_idx < len(self.plan.subtasks) else None)
        displacement = 0.0
        if displacement_m is not None:
            displacement = float(displacement_m)
        elif arrival_pose is not None:
            from_pose = self.memory.node_pose(self.from_node_id)
            if from_pose is not None:
                displacement = math.hypot(
                    float(getattr(arrival_pose, "x", 0.0)) - from_pose[0],
                    float(getattr(arrival_pose, "y", 0.0)) - from_pose[1],
                )

        if sub.kind in ("find", "approach"):
            self._stage_disp += displacement
            record = {
                "episode_instruction": self.plan.instruction if self.plan else "",
                "subtask": sub.text,
                "stage": sub.kind,
                "from": self.from_node_id,
                "to": None,
                "action": sub.text,
                "connected": False,
                "displacement_m": round(displacement, 2),
                "phase": model_phase,
                "note": model_note,
                "frames_n": int(frames_n),
                "evidence": evidence,
                "timestamp_s": timestamp_s,
            }
            self.memory.add_transition(record)
            self.results.append(record)
            self.idx = next_idx
            return record

        total_disp = displacement + self._stage_disp
        self._stage_disp = 0.0
        dest_label = destination_label(sub, next_sub)
        from_id = self.from_node_id
        to_id = self.memory.add_node(dest_label, arrival_pose, kind="place",
                                     timestamp_s=timestamp_s)
        edge = self.memory.add_edge(from_id, to_id, sub.text, timestamp_s, total_disp)
        record = {
            "episode_instruction": self.plan.instruction if self.plan else "",
            "subtask": sub.text,
            "from": from_id,
            "to": to_id,
            "action": sub.text,
            "connected": edge is not None,
            "displacement_m": round(total_disp, 2),
            "phase": model_phase,
            "note": model_note,
            "frames_n": int(frames_n),
            "evidence": evidence,
            "timestamp_s": timestamp_s,
        }
        self.memory.add_transition(record)
        self.memory.save()
        self.results.append(record)
        self.from_node_id = to_id
        self.idx = next_idx
        return record

    def reset(self) -> None:
        self.plan = None
        self.idx = 0
        self.from_node_id = ""
        self.results = []
        self._stage_disp = 0.0


# ---------------------------------------------------------------------------
# Completion evidence (fast brain -> slow brain result signal)
# ---------------------------------------------------------------------------

_NEG_MARKERS = ("尚未", "还没", "还没有", "还未", "未", "没有", "无法", "不能",
                "未能", "看不到", "看不见", "未见", "不在", "没能", "还未到")
# Planning / in-progress wording: a clause like "正向右前方走出门并顺走廊方向前进" or
# "先直行出门后右转" describes an ACTION, not an accomplished subtask.
_PROGRESS_MARKERS = ("正", "正在", "将", "将要", "即将", "准备", "打算", "先", "再",
                     "继续", "仍", "还在", "要", "需", "需要", "建议", "可以",
                     "试图", "尝试", "下一步", "随后", "待")
_COMPLETE_PHRASES = {
    # staged exit: first LOCATE the office exit door, then APPROACH the doorway
    "find": ("已找到", "找到门了", "已找到了", "已锁定", "已定位到", "已定位", "已识别到出口",
             "已看到出口门", "已发现出口门", "已确认出口门", "找到出口了",
             "已找到办公室门", "已找到办公室出口"),
    "approach": ("已靠近", "已接近", "已到门口", "已到达门口", "已在门口", "已站到门口",
                 "已到门前", "已在门前", "已靠近门口", "已接近门口", "已靠近办公室门",
                 "已走到门口", "已走到门前", "已抵达门口", "已抵达门前", "已到办公室门口"),
    "exit": ("已出门", "已经出门", "出门了", "出了门", "已出门口", "已走出门", "已经走出门",
             "已走出门口", "已经走出", "走出门了", "走出门口了", "已离开办公室", "已离开",
             "离开办公室了", "已在门外", "已到门外", "已在走廊", "已到走廊", "已进入走廊",
             "进入走廊了", "已经进入走廊"),
    # "enter" must mean actually INSIDE / crossed the doorway.  Weak phrases like
    # "已到达门口" are deliberately NOT listed: standing at the door is not entering
    # the room (the previous run stopped at "已到门口" without going in).
    "enter": ("已进入", "已经进入", "进入了", "已进到", "已经进来", "进门了", "已进门",
              "进了门", "进入完成", "已进入房间", "已进入第一个门", "已进入右手",
              "已在房间内", "已在里面", "进入房间了", "已进了房间", "已进入室内",
              "已走进房间", "已走进", "已经进到", "已经在里面", "已经进入房间"),
    "turn": ("已转向", "已完成转向", "转向完成", "已完成右转", "已完成左转", "已完成右拐",
             "已完成左拐", "已右转", "已右拐", "已左转", "已左拐", "已转弯", "已拐入",
             "已转向右", "已转向左", "已转到", "右转完成了", "转向了"),
    "generic": ("已完成", "完成", "已到达", "到达目标", "已到达目的地", "到达目的地"),
}
_CLAUSE_RE = re.compile(r"[，,。；;！!？?\n]+")


def completion_text_evidence(subtask_text: str, phase: str, note: str) -> tuple[bool, str]:
    """Detect an explicit "subtask completed" statement in the model's Chinese text.

    Only strong completion phrases count; negated clauses ("尚未到达", "还没走出")
    are ignored so that plan descriptions or obstacle notes do not complete a
    subtask prematurely.
    """
    sub = classify_subtask(subtask_text)
    phrases = list(_COMPLETE_PHRASES.get(sub.kind, _COMPLETE_PHRASES["generic"]))
    if sub.turn:
        # "进入走廊右转" is completed when the turn itself is reported done
        phrases += _COMPLETE_PHRASES["turn"]
    for text in (note or "", phase or ""):
        for clause in _CLAUSE_RE.split(text):
            c = clause.strip()
            if not c:
                continue
            if any(neg in c for neg in _NEG_MARKERS):
                continue
            if any(mark in c for mark in _PROGRESS_MARKERS):
                continue
            for ph in phrases:
                if ph in c:
                    return True, ph
    return False, ""
