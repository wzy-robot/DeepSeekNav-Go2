"""Fast-brain adapter: DeepSeekNav task protocol <-> LightNav ws serving protocol.

LightNav-0.5 is used THROUGH its own serving stack (src/lightnav is read-only):
one ws connection = one session; ``reset`` at episode boundaries; frames are
fed at the checkpoint rate with an empty instruction (buffer-only); a request
carrying the instruction runs one inference and returns 10 body-frame rows
(@1/video_fps) + pointing + stop (serving/protocol.py prediction_payload).

Conversion rules (documented, not guessed):
  * rows are the model's OWN body-frame waypoints; the adapter does not invent
    actions.  Time rescaling to ``lightnav_chunk_dt_s`` happens in the engine so
    the existing LocalTracker can follow the geometry at Go2 speeds.
  * ``target_found`` is a SYSTEM-SUPPORTED signal: stable ``apos_state=="point"``
    pointing across N consecutive replies (LightNav does not natively report
    "subtask completed"); ``target_position`` stays None (the model has no
    metric localization) until a local estimator is added.
  * transport errors / timeouts become ``error`` -> engine raises need_replan.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .lightnav_client import MinimalWebSocket, WebSocketError


@dataclass
class ChunkResult:
    ok: bool
    rows: list[tuple[float, float, float]]
    dt_model_s: float = 0.1
    stop: bool = False
    visible: bool | None = None
    # opos channel = the TARGET object in view (serving/protocol.py):
    # apos is the affordance/where-to-go point (may carry rot_left/rot_right
    # rotate directives), NOT the target.  Target evidence must use opos.
    opos_px: tuple[float, float] | None = None
    opos_state: str = "none"
    apos_px: tuple[float, float] | None = None
    apos_state: str = "none"
    latency_ms: float = 0.0
    seq: int = -1
    subtask_id: int = 0
    frame_size: tuple[int, int] | None = None
    error: str = ""
    raw: dict | None = None       # compact server payload copy for audit logging


class LightNavFastBrain:
    """Session + episode bookkeeping around one ws connection."""

    def __init__(self, settings, client: MinimalWebSocket | None = None) -> None:
        self.s = settings
        self.client = client or MinimalWebSocket(
            getattr(settings, "lightnav_url", "ws://127.0.0.1:8050"),
            timeout_s=float(getattr(settings, "lightnav_timeout_s", 20.0)))
        self.connected = False
        self.server_info: dict = {}
        self.blocking_io = True      # ws round trips block: run off the loop thread
        self.episode_key: tuple[str, int] | None = None
        self._ep_key: tuple[str, int] = ("", 0)
        self.seq = 0
        self.frames_fed = 0
        self.chunks = 0
        self.target_streak = 0          # consecutive opos=="point" replies
        self.last_opos_px: tuple[float, float] | None = None
        self.last_apos_px: tuple[float, float] | None = None
        self.last_apos_state = "none"
        self.last_error = ""
        self.last_latency_ms = 0.0
        self._connect_fail_mono = -1e9
        self._connect_cooldown_s = 2.0

    # ------------------------------------------------------------ session
    def connect(self) -> bool:
        if self.connected:
            return True
        if time.monotonic() - self._connect_fail_mono < self._connect_cooldown_s:
            return False        # back off: a dead service must not stall the loop
        try:
            self.client.connect()
            res = self.client.request({"action": "login", "data": {"clientId": "deepseeknav"}})
        except (OSError, WebSocketError, ValueError) as exc:
            self.last_error = f"lightnav connect failed: {type(exc).__name__}: {exc}"
            self._connect_fail_mono = time.monotonic()
            self.connected = False
            return False
        if int(res.get("rc", 1)) != 0:
            self.last_error = f"lightnav login rc={res.get('rc')}: {res.get('msg', '')}"
            self._connect_fail_mono = time.monotonic()
            return False
        self.connected = True
        self.server_info = {"horizon": res.get("horizon"),
                            "waypoint_dt_s": res.get("waypoint_dt_s"),
                            "task": res.get("task")}
        self.episode_key = None
        return True

    def close(self) -> None:
        try:
            self.client.close()
        finally:
            self.connected = False

    def _ensure_episode(self, mission_id: str, subtask_id: int) -> None:
        key = (mission_id, subtask_id)
        if self.episode_key == key:
            return
        res = self.client.request({"action": "reset", "data": {}})
        if int(res.get("rc", 1)) != 0:
            raise WebSocketError(f"reset rc={res.get('rc')}: {res.get('msg', '')}")
        self.episode_key = key
        self._ep_key = key

    # ------------------------------------------------------------ ws round trips
    def feed_frame(self, jpeg_b64: str) -> bool:
        """Buffer-only step (empty instruction): frame recorded, no inference."""
        try:
            self._ensure_episode(*self._ep_key)
            res = self.client.request({"action": "next", "data": {
                "seq": self.seq, "image": jpeg_b64, "instruction": ""}},
                deadline_s=float(getattr(self.s, "lightnav_ack_timeout_s", 3.0)))
            self.seq += 1
            self.frames_fed += 1
            return int(res.get("rc", 1)) == 0
        except (OSError, WebSocketError, ValueError) as exc:
            self.last_error = f"feed failed: {type(exc).__name__}: {exc}"
            self.connected = False
            return False

    def request_chunk(self, mission_id: str, subtask_id: int,
                      instruction: str, jpeg_b64: str) -> ChunkResult:
        """One inference for the current subtask; returns model rows + feedback."""
        self.seq += 1
        seq = self.seq
        try:
            self._ensure_episode(mission_id, subtask_id)
            res = self.client.request({"action": "next", "data": {
                "seq": seq, "image": jpeg_b64, "instruction": instruction}},
                deadline_s=float(getattr(self.s, "lightnav_timeout_s", 20.0)))
        except (OSError, WebSocketError, ValueError) as exc:
            self.connected = False
            self.last_error = f"inference failed: {type(exc).__name__}: {exc}"
            return ChunkResult(ok=False, rows=[], error=self.last_error, seq=seq)
        if int(res.get("rc", 1)) != 0:
            err = f"server rc={res.get('rc')}: {res.get('msg', '')}"
            self.last_error = err
            return ChunkResult(ok=False, rows=[], error=err, seq=seq)
        # LightNav-0 returns actions as a bare list, LightNav-0.5 as
        # {"step":..,"actions":[[x,y,yaw],...]} (serving/protocol.py).
        raw_actions = res.get("actions")
        if isinstance(raw_actions, dict):
            raw_actions = raw_actions.get("actions") or []
        rows = []
        for item in (raw_actions or []):
            try:
                rows.append((float(item[0]), float(item[1]), float(item[2])))
            except (TypeError, ValueError, IndexError):
                rows = []
                break
        pointing = res.get("pointing") or {}
        apos = pointing.get("apos_px")
        opos = pointing.get("opos_px")
        self.last_latency_ms = float(res.get("latency_ms") or 0.0)
        self.chunks += 1
        opos_state = str(pointing.get("opos_state", "none"))
        apos_state = str(pointing.get("apos_state", "none"))
        if opos_state == "point":
            self.target_streak += 1
        else:
            self.target_streak = 0
        self.last_apos_state = apos_state
        self.last_opos_px = tuple(opos) if isinstance(opos, list) and len(opos) == 2 else None
        self.last_apos_px = tuple(apos) if isinstance(apos, list) and len(apos) == 2 else None
        raw = {
            "rc": res.get("rc"), "stop": bool(res.get("stop")),
            "visible": res.get("visible"),
            "waypoint_dt_s": res.get("waypoint_dt_s"),
            "latency_ms": res.get("latency_ms"),
            "pointing": pointing, "raw_text": res.get("raw_text"),
        }
        return ChunkResult(
            raw=raw,
            ok=bool(rows), rows=rows,
            dt_model_s=float(res.get("waypoint_dt_s") or 0.1),
            stop=bool(res.get("stop")),
            visible=res.get("visible"),
            opos_px=self.last_opos_px, opos_state=opos_state,
            apos_px=self.last_apos_px, apos_state=apos_state,
            latency_ms=self.last_latency_ms, seq=seq, subtask_id=subtask_id,
            frame_size=(tuple(pointing.get("frame_size"))
                        if isinstance(pointing.get("frame_size"), list)
                        and len(pointing.get("frame_size")) == 2 else None),
            error="" if rows else "empty action rows",
        )
