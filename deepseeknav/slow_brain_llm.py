"""LLM slow brain: DeepSeek Chat Completions as the mission planner.

Replaces the rule splitter as the PRIMARY planner (slow_brain.split_subtasks
stays as the degraded fallback).  Calls are EVENT-DRIVEN only:

  * new / edited user task            -> plan_task()
  * subtask FAILED / target lost /
    fast brain requests replan       -> replan()
  * subtask COMPLETED                -> advance locally; re-plan only when the
                                        plan is exhausted but the goal is open

Never called per control tick.  The reply must be strict JSON (see
protocol.PLAN_SYSTEM_PROMPT / parse_plan_payload); on validation failure it is
re-asked once, then degrades to the rule splitter with source="rules".

Semantic topological memory (slow_brain.TopoMemory) is reused: completions are
recorded as transitions/edges exactly like the rule slow brain, and the memory
text is injected into planner prompts so replans know explored connections.
"""

from __future__ import annotations

import json
import os
import time
from typing import Optional

from .protocol import (
    FastFeedback,
    MissionPlan,
    PlanSubtask,
    build_planner_messages,
    build_target_confirm_messages,
    build_target_crop_confirm_messages,
    build_target_detect_messages,
    extract_json_object,
    parse_plan_content,
    parse_target_confirm_content,
    parse_target_detect_content,
    is_posture_action,
)
from .slow_brain import Subtask, TopoMemory, classify_subtask, split_subtasks

# Rule-splitter kind -> planner subtask type (degraded fallback vocabulary).
_KIND_TO_TYPE = {
    "find": "EXPLORE",
    "approach": "APPROACH",
    "exit": "PASS_DOOR",
    "enter": "APPROACH",
    "turn": "TURN_RIGHT",
    "generic": "NAV",
}


def rules_fallback_plan(instruction: str, mission_id: str = "m-rules") -> MissionPlan:
    """Deterministic degraded plan from the legacy rule splitter."""
    subs = split_subtasks(instruction) or [Subtask(text=instruction, kind="generic")]
    out: list[PlanSubtask] = []
    for i, sub in enumerate(subs, start=1):
        stype = _KIND_TO_TYPE.get(sub.kind, "NAV")
        if sub.kind == "turn" and sub.turn == "左转":
            stype = "TURN_LEFT"
        out.append(PlanSubtask(id=i, type=stype, instruction=sub.text,
                               success_condition="快脑报告该子任务完成"))
    return MissionPlan(mission_id=mission_id, goal=instruction, subtasks=out, source="rules")


class LLMSlowBrain:
    """Event-driven DeepSeek planner + task context + topology memory."""

    def __init__(self, api, settings, memory: Optional[TopoMemory] = None,
                 llm_log_path: str = "") -> None:
        self.api = api
        self.s = settings
        self.memory = memory if memory is not None else TopoMemory(
            getattr(settings, "topo_memory_path", "") or "")
        self.llm_log_path = str(llm_log_path or getattr(settings, "llm_log_path", "") or "")
        self.plan: Optional[MissionPlan] = None
        self.idx = 0
        self.task_instruction = ""
        self.results: list[FastFeedback] = []
        self.last_error = ""
        self.calls = 0

    @staticmethod
    def _message_has_image(messages: list[dict]) -> bool:
        for message in messages:
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, list):
                continue
            if any(isinstance(part, dict) and part.get("type") == "image_url"
                   for part in content):
                return True
        return False

    @staticmethod
    def _raw_response(res) -> dict:
        """A safe, bounded representation of the API reply (never auth/base64)."""
        content = str(getattr(res, "content", "") or "")
        return {
            "ok": bool(getattr(res, "ok", False)),
            "http_status": int(getattr(res, "status", 0) or 0),
            "attempts": int(getattr(res, "attempts", 0) or 0),
            "latency_ms": round(float(getattr(res, "latency_ms", 0.0) or 0.0), 3),
            "error": str(getattr(res, "error", "") or ""),
            "content": content[:8000],
            "content_chars": len(content),
        }

    def _log(self, **fields) -> None:
        """Append one audit line without blocking the control loop."""
        path = self.llm_log_path
        if not path:
            return
        record = {
            "timestamp": round(time.time(), 3),
            "mission_id": str(self.plan.mission_id if self.plan is not None else ""),
            "instruction": self.task_instruction,
        }
        for key, value in fields.items():
            if key == "image_base64_chars":
                record[key] = int(value)
            elif key == "raw_response":
                record[key] = self._raw_response(value)
            else:
                record[key] = value
        try:
            parent = os.path.dirname(os.path.abspath(path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass

    @staticmethod
    def _image_chars(jpeg_b64: Optional[str]) -> int:
        return len(jpeg_b64) if isinstance(jpeg_b64, str) else 0

    # ------------------------------------------------------------ properties
    @property
    def current(self) -> Optional[PlanSubtask]:
        if self.plan is None or not (0 <= self.idx < len(self.plan.subtasks)):
            return None
        return self.plan.subtasks[self.idx]

    @property
    def memory_text(self) -> str:
        return self.memory.context_text()

    @staticmethod
    def _ensure_arrival_tail(plan: MissionPlan) -> MissionPlan:
        """Target-finding plans must end with ARRIVE, then any posture action.

        * Missing APPROACH/ARRIVE before target completion is appended so a
          REPLAN that only returned [CONFIRM_TARGET] can never report TASK_DONE
          metres away from the target.
        * Posture actions ("从站立姿势移动到趴下姿势" etc.) are pulled out of
          NAV, given type SIT and placed AFTER ARRIVE: LightNav must never
          execute "趴下" as navigation (it produced 30 s of in-place <rotl>/
          <rotr> wobble and target loss), and no extra ARRIVE is appended after
          the action.
        """
        actions: list[PlanSubtask] = []
        rest: list[PlanSubtask] = []
        for sub in plan.subtasks:
            stype = str(getattr(sub, "type", "") or "").upper()
            instr = str(getattr(sub, "instruction", "") or "")
            if stype == "SIT" or (stype == "NAV" and is_posture_action(instr)):
                sub.type = "SIT"
                actions.append(sub)
            else:
                rest.append(sub)
        target_stages = {"EXPLORE", "CONFIRM_TARGET", "APPROACH", "ARRIVE"}
        stages = [str(getattr(s, "type", "") or "").upper() for s in rest]
        if any(t in target_stages for t in stages):
            next_id = max((int(getattr(s, "id", 0) or 0) for s in rest + actions),
                          default=0) + 1
            if "APPROACH" not in stages:
                rest.append(PlanSubtask(
                    id=next_id, type="APPROACH",
                    instruction="朝目标方向缓慢接近，保持目标在视野中心",
                    success_condition="接近目标"))
                next_id += 1
            if not rest or str(getattr(rest[-1], "type", "") or "").upper() != "ARRIVE":
                rest.append(PlanSubtask(
                    id=next_id, type="ARRIVE",
                    instruction="到达目标位置并停止",
                    success_condition="已抵达"))
        plan.subtasks = rest + actions
        return plan

    # ------------------------------------------------------------ planning
    async def _call_planer(self, feedback_note: str, jpeg_b64: Optional[str],
                           *, event_type: str = "TASK_PLAN") -> MissionPlan:
        msgs = build_planner_messages(self.task_instruction, self.memory_text,
                                      feedback_note=feedback_note, jpeg_b64=jpeg_b64)
        last_err = ""
        has_image = self._message_has_image(msgs)
        frame_id = int(getattr(self.s, "frame_id", 0) or 0)
        for attempt in range(2):  # one re-ask on malformed JSON, then rules
            self.calls += 1
            res = await self.api.complete(msgs)
            parsed: dict | None = None
            plan: MissionPlan | None = None
            status = "api_error"
            if not getattr(res, "ok", False):
                last_err = f"api error: {getattr(res, 'error', '')}"
            else:
                try:
                    plan = parse_plan_content(res.content, self.task_instruction)
                    status = "ok"
                    parsed = {
                        "source": plan.source,
                        "subtask_count": len(plan.subtasks),
                        "subtasks": [sub.to_dict() for sub in plan.subtasks],
                    }
                except ValueError as exc:
                    last_err = f"plan json invalid: {exc}"
                    status = "parse_error"
            self._log(
                event_type=event_type,
                event_id=f"{event_type}:{self.calls}",
                frame_id=frame_id,
                rgb_stamp_ns=0,
                request_sent=True,
                image_attached=has_image,
                image_base64_chars=self._image_chars(jpeg_b64),
                raw_response=res,
                response_ms=round(float(getattr(res, "latency_ms", 0.0) or 0.0), 3),
                http_status=int(getattr(res, "status", 0) or 0),
                parsed_decision=status,
                identity_locked=False,
                parsed_plan=parsed,
                error=last_err if status != "ok" else "",
                attempt=attempt + 1,
            )
            if status == "ok" and plan is not None:
                return self._ensure_arrival_tail(plan)
        self.last_error = last_err
        return self._ensure_arrival_tail(
            rules_fallback_plan(self.task_instruction))

    async def start_task(self, instruction: str, jpeg_b64: Optional[str] = None,
                         mission_id: str = "") -> MissionPlan:
        self.task_instruction = (instruction or "").strip()
        self.idx = 0
        self.results = []
        # Each mission gets a clean topological memory: places/edges from
        # prior tasks (e.g. an earlier "blue water jug") must not steer
        # the planner toward a different target object.
        self.memory.reset()
        self.memory.scope_to_mission(mission_id)
        self.plan = await self._call_planer("", jpeg_b64, event_type="TASK_PLAN")
        self.memory.add_node("起点", timestamp_s=None)
        return self.plan

    async def replan(self, feedback: FastFeedback, jpeg_b64: Optional[str] = None) -> MissionPlan:
        note = (f"子任务 #{feedback.subtask_id} 状态={feedback.status}；"
                f"reason={feedback.reason or '无'}；"
                f"target_found={feedback.target_found}")
        self.plan = await self._call_planer(note, jpeg_b64,
                                            event_type="REPLAN")
        self.idx = 0
        return self.plan

    async def confirm_target_event(self, event_id: str, event_type: str,
                                    goal: str, current_state: dict,
                                    lightnav_observation: dict,
                                    target_memory: dict,
                                    jpeg_b64: Optional[str] = None) -> dict:
        """Event-driven semantic target confirmation; no waypoints are requested."""
        msgs = build_target_confirm_messages(
            event_id, goal, event_type, current_state, lightnav_observation,
            target_memory, jpeg_b64)
        self.calls += 1
        observation = lightnav_observation if isinstance(lightnav_observation, dict) else {}
        request_meta = {
            "event_id": str(event_id),
            "event_type": str(event_type),
            "frame_id": int(observation.get("frame_id")
                            or observation.get("rgb_stamp_ns") or 0),
            "rgb_stamp_ns": int(observation.get("rgb_stamp_ns")
                                or observation.get("frame_id") or 0),
            "request_sent": True,
            "image_attached": self._message_has_image(msgs),
            "image_base64_chars": self._image_chars(jpeg_b64),
        }
        res = await self.api.complete(msgs)
        parsed: dict
        status = "api_error"
        error = ""
        if not getattr(res, "ok", False):
            error = f"api_error:{getattr(res, 'error', 'unknown')}"
            parsed = {"event_id": event_id, "decision": "REJECT",
                      "confidence": 0.0, "target_identity": "",
                      "reason": error}
        else:
            try:
                parsed = parse_target_confirm_content(
                    res.content,
                    expected_event_id=event_id,
                    expected_mission_id=str(event_id).split(":", 1)[0],
                    expected_frame_id=request_meta["frame_id"] or None,
                )
                status = str(parsed.get("decision", "REJECT"))
            except (ValueError, TypeError) as exc:
                self.last_error = str(exc)
                error = f"invalid_json:{exc}"
                status = "parse_error"
                parsed = {"event_id": event_id, "decision": "REJECT",
                          "confidence": 0.0, "target_identity": "",
                          "reason": error}
        self._log(
            **request_meta,
            raw_response=res,
            response_ms=round(float(getattr(res, "latency_ms", 0.0) or 0.0), 3),
            http_status=int(getattr(res, "status", 0) or 0),
            parsed_decision=status,
            identity_locked=(status == "CONFIRM_TARGET"),
            parsed_decision_payload=parsed,
            error=error,
        )
        return parsed

    # ---------------------------------------------------------- crop verify
    @staticmethod
    def _needs_crop_confirm(goal: str, parsed: dict) -> bool:
        """High-risk detections get a crop second look.

        * QR-stand goals: qwen once labelled a traffic-light stand as a QR
          board (0.82).
        * TV goals: qwen repeatedly labelled the small desktop monitor (and a
          QR stand) as the large TV.  The crop verifier sees the candidate box
          alone and answers tv_visible=false for desk monitors.
        """
        text = f"{goal or ''} {parsed.get('target_identity') or ''}"
        # TV detections are guarded geometrically (target_tv_min_width_m) in
        # the engine; the crop verifier was unreliable for desk monitors.
        return "二维码" in text

    @staticmethod
    def _crop_confirm_jpeg(jpeg_b64: str, bbox, image_width: int,
                           image_height: int, pad: float = 0.25):
        """Crop the detected box (+padding, upscaled) to a JPEG base64 string."""
        try:
            import base64

            import cv2
            import numpy as np
        except Exception:  # noqa: BLE001
            return None
        try:
            raw = base64.b64decode(jpeg_b64)
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8),
                               cv2.IMREAD_COLOR)
            if img is None or getattr(img, "size", 0) == 0:
                return None
            ih, iw = img.shape[:2]
            sx = iw / max(1.0, float(image_width))
            sy = ih / max(1.0, float(image_height))
            x1, y1, x2, y2 = (float(v) for v in bbox)
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            px, py = bw * pad, bh * pad
            cx1 = max(0, int(round((x1 - px) * sx)))
            cy1 = max(0, int(round((y1 - py) * sy)))
            cx2 = min(iw, int(round((x2 + px) * sx)))
            cy2 = min(ih, int(round((y2 + py) * sy)))
            if cx2 - cx1 < 8 or cy2 - cy1 < 8:
                return None
            crop = img[cy1:cy2, cx1:cx2]
            short = min(crop.shape[0], crop.shape[1])
            if short < 224:
                scale = 224.0 / max(1.0, float(short))
                crop = cv2.resize(
                    crop, (max(1, int(crop.shape[1] * scale)),
                           max(1, int(crop.shape[0] * scale))),
                    interpolation=cv2.INTER_CUBIC)
            ok, enc = cv2.imencode(
                ".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if not ok:
                return None
            return base64.b64encode(enc.tobytes()).decode("ascii")
        except Exception:  # noqa: BLE001
            return None

    async def _confirm_target_crop(self, event_id: str, frame_id: int, goal: str,
                                   jpeg_b64: str, parsed: dict,
                                   image_width: int, image_height: int):
        """Ask the model on the enlarged bbox crop. True/False/None(inconclusive)."""
        bbox = parsed.get("bbox_px")
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            return None
        crop_b64 = self._crop_confirm_jpeg(jpeg_b64, bbox, image_width,
                                           image_height)
        if crop_b64 is None:
            return None
        msgs = build_target_crop_confirm_messages(
            goal, crop_b64, parsed.get("target_identity") or "")
        res = await self.api.complete(msgs, max_tokens=160, temperature=0.0)
        if not getattr(res, "ok", False):
            return None
        try:
            obj = extract_json_object(getattr(res, "content", "") or "")
        except Exception:  # noqa: BLE001
            obj = {}
        text = f"{goal or ''} {parsed.get('target_identity') or ''}"
        key = "tv_visible" if ("电视" in text and "二维码" not in text) else "qr_visible"
        verdict = obj.get(key) if isinstance(obj, dict) else None
        if verdict is None and key == "tv_visible" and isinstance(obj, dict):
            # tolerate models that only return the boolean without exact key
            for alt in ("tv", "is_tv", "tv_screen_visible"):
                if alt in obj:
                    verdict = obj.get(alt)
                    break
        if isinstance(verdict, str):
            verdict = verdict.strip().lower() in ("true", "yes", "1", "是")
        if verdict is None:
            return None
        return bool(verdict)

    async def detect_target_event(self, event_id: str, frame_id: int,
                                  goal: str, jpeg_b64: str,
                                  image_width: int, image_height: int) -> dict:
        """DeepSeek-only target detection on a frozen frame; never returns motion."""
        api_mode = str(getattr(self.s, "api_mode", "") or "").lower()
        model = str(getattr(self.s, "model", "") or "").lower()
        # Local qwen emits the 0..1000 grid; tell it explicitly and parse with
        # that contract so small boxes (all coords <= 640) are also rescaled.
        normalized_grid = (api_mode == "ollama") or ("qwen" in model)
        msgs = build_target_detect_messages(event_id, frame_id, goal, jpeg_b64,
                                            normalized_grid=normalized_grid)
        self.calls += 1
        res = await self.api.complete(msgs, max_tokens=420, temperature=0.0)
        status = "api_error"
        error = ""
        parsed: dict
        if not getattr(res, "ok", False):
            error = f"api_error:{getattr(res, 'error', 'unknown')}"
            parsed = {"event_id": event_id, "frame_id": int(frame_id),
                      "decision": "NOT_FOUND", "confidence": 0.0,
                      "target_identity": "", "center_px": None,
                      "bbox_px": None, "reason": error}
        else:
            try:
                parsed = parse_target_detect_content(
                    res.content, expected_event_id=event_id,
                    expected_frame_id=int(frame_id),
                    image_width=int(image_width), image_height=int(image_height),
                    normalized_grid=normalized_grid)
                status = str(parsed["decision"])
            except (ValueError, TypeError) as exc:
                error = f"invalid_detection:{exc}"
                status = "parse_error"
                parsed = {"event_id": event_id, "frame_id": int(frame_id),
                          "decision": "NOT_FOUND", "confidence": 0.0,
                          "target_identity": "", "center_px": None,
                          "bbox_px": None, "reason": error}
            if (status == "DETECTED"
                    and bool(getattr(self.s, "target_qr_crop_confirm", True))
                    and self._needs_crop_confirm(goal, parsed)):
                verdict = await self._confirm_target_crop(
                    event_id, frame_id, goal, jpeg_b64, parsed,
                    image_width, image_height)
                if verdict is False:
                    error = "crop_confirm_rejected"
                    status = "NOT_FOUND"
                    parsed = {"event_id": event_id, "frame_id": int(frame_id),
                              "decision": "NOT_FOUND", "confidence": 0.0,
                              "target_identity": "", "center_px": None,
                              "bbox_px": None, "reason": "crop_confirm_rejected"}
        self._log(
            event_type="TARGET_DETECT", event_id=event_id,
            frame_id=int(frame_id), rgb_stamp_ns=int(frame_id),
            request_sent=True, image_attached=self._message_has_image(msgs),
            image_base64_chars=self._image_chars(jpeg_b64),
            raw_response=res,
            response_ms=round(float(getattr(res, "latency_ms", 0.0) or 0.0), 3),
            http_status=int(getattr(res, "status", 0) or 0),
            parsed_decision=status, identity_locked=(status == "DETECTED"),
            parsed_detection=parsed, error=error)
        return parsed

    # ------------------------------------------------------------ completion
    def advance(self) -> Optional[PlanSubtask]:
        """Move to the next subtask after a COMPLETED feedback; None = plan done."""
        self.idx += 1
        return self.current

    def record_completion(self, feedback: FastFeedback,
                          arrival_pose=None, displacement_m: float = 0.0) -> None:
        """Store the completion in topology memory (edges like the rule slow brain)."""
        sub = None
        if self.plan and 0 <= feedback.subtask_id - 1 < len(self.plan.subtasks):
            sub = self.plan.subtasks[feedback.subtask_id - 1]
        if sub is None:
            sub = self.current
        if sub is None:
            return
        label = sub.instruction[:16] or "下一地点"
        to_id = self.memory.add_node(label, arrival_pose)
        self.memory.add_edge("起点", to_id, sub.instruction, displacement_m=displacement_m)
        rec = feedback.to_dict()
        rec["subtask"] = sub.instruction
        self.results.append(rec)
        self.memory.save()
