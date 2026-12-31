"""Offline tests for the explore architecture (LLM slow brain + LightNav fast brain).

No ROS, no network, no GPU: fake planner API, fake ws client, fake fast brain.
Covers the task protocol, the LLM slow brain fallback, the LightNav adapter,
the engine explore loop (plan -> chunks -> completion -> TASK_DONE), the
safety reasons in compute_tick and the door-skill isolation.
"""

import asyncio
import json
import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepseeknav.api import ApiResult
from deepseeknav.engine import NavEngine, compute_tick
from deepseeknav.frames import Frame
from deepseeknav.geometry import TimedPose
from deepseeknav.lightnav_adapter import ChunkResult, LightNavFastBrain
from deepseeknav.lightnav_client import WebSocketError
from deepseeknav.protocol import FastFeedback, parse_plan_payload
from deepseeknav.settings import Settings
from deepseeknav.slow_brain_llm import LLMSlowBrain, rules_fallback_plan

PLAN_JSON = """{"mission_id": "m-explore", "goal": "go to the desk",
 "subtasks": [
  {"id": 1, "type": "EXPLORE", "instruction": "find the desk", "success_condition": "found"},
  {"id": 2, "type": "CONFIRM_TARGET", "instruction": "confirm desk", "success_condition": "confirmed"},
  {"id": 3, "type": "APPROACH", "instruction": "approach desk", "success_condition": "close"},
  {"id": 4, "type": "ARRIVE", "instruction": "arrive", "success_condition": "arrived"}]}"""
TARGET_CONFIRM_JSON = """{"decision":"CONFIRM_TARGET","confidence":0.9,
 "target_identity":"desk","reason":"图像中的目标与用户任务一致"}"""

ROWS = [[0.3 * (i + 1), 0.0, 0.0] for i in range(10)]


def _settings(**kw):
    base = dict(
        nav_mode="explore", horizon=10, waypoint_dt_s=0.40, infer_min_interval_s=0.0,
        trajectory_stale_s=30.0, lightnav_chunk_dt_s=0.4,
        lightnav_target_found_frames=1, lightnav_feed_hz=10.0,
        search_rot_deg=20.0, search_rotate_w=0.5, search_move_m=0.4,
        search_vmax=0.15, search_max_moves=4, search_total_s=60.0,
        local_search_budget_m=0.5, search_reobserve_sec=3.0, lock_tol_px=40.0,
        arrive_radius_m=0.8,
        lightnav_chunk_ttl_s=12.0,
        request_min_progress_m=0.12, control_hz=20.0, v_max=0.30, w_max=0.45,
        a_v=0.60, a_w=1.50, turn_in_place_rad=0.70, rotate_w=0.50, min_step_v=0.25,
        end_brake_m=0.15, sensor_stale_s=0.60, odom_stale_s=0.50,
        odom_match_max_gap_s=0.30, depth_cone_deg=32.0, stop_gap_m=0.16,
        brake_gap_m=0.40, depth_max_m=0.90, door_enabled=True,
    )
    base.update(kw)
    return Settings(**base)


class FakeAPI:
    def __init__(self, content=PLAN_JSON, latency_ms=100.0,
                 target_content=TARGET_CONFIRM_JSON):
        self.content = content
        self.target_content = target_content
        self.latency_ms = latency_ms
        self.calls = 0

    async def complete(self, messages, **kwargs):
        self.calls += 1
        system = ""
        text_parts: list[str] = []
        if isinstance(messages, list) and messages and isinstance(messages[0], dict):
            system = str(messages[0].get("content", ""))
            for part in (messages[-1].get("content", [])
                         if isinstance(messages[-1], dict) else []):
                if isinstance(part, dict) and part.get("type") == "text":
                    text_parts.append(str(part.get("text", "")))
        content = (self.target_content
                    if "TARGET_SEMANTIC_CONFIRMATION" in system else self.content)
        if "TARGET_SEMANTIC_CONFIRMATION" in system:
            match = re.search(r"event_id:\s*([^\r\n]+)", "\n".join(text_parts))
            if match:
                payload = json.loads(self.target_content)
                payload["event_id"] = match.group(1).strip()
                content = json.dumps(payload, ensure_ascii=False)
        await asyncio.sleep(0)
        return ApiResult(ok=True, content=content, latency_ms=self.latency_ms)


class FakeClient:
    """Minimal stand-in for MinimalWebSocket speaking the serving protocol."""

    def __init__(self, fail_connect=False, fail_next=False):
        self.fail_connect = fail_connect
        self.fail_next = fail_next
        self.requests = []
        self.closed = False

    def connect(self):
        if self.fail_connect:
            raise WebSocketError("refused")
        self.requests.append(("connect",))

    def request(self, obj, deadline_s=None):
        self.requests.append(obj)
        action = obj.get("action")
        if action == "login":
            return {"rc": 0, "msg": "ok", "task": "vlnce", "horizon": 10,
                    "waypoint_dt_s": 0.1}
        if action == "reset":
            return {"rc": 0, "msg": "ok"}
        if action == "next":
            if self.fail_next:
                raise WebSocketError("server gone")
            data = obj.get("data", {})
            if not data.get("instruction"):
                return {"rc": 0, "seq": data.get("seq"), "msg": "image received"}
            return {"rc": 0, "seq": data.get("seq"),
                    "actions": {"step": 1, "actions": ROWS},
                    "waypoint_dt_s": 0.1, "stop": False, "visible": True,
                    "latency_ms": 123.0,
                    "pointing": {"apos_state": "point", "apos_px": [320.0, 240.0],
                                 "opos_state": "point", "opos_px": [320.0, 240.0],
                                 "frame_size": [640, 480]}}
        return {"rc": 400, "msg": "unknown"}

    def close(self):
        self.closed = True


class FakeFast:
    def __init__(self):
        self.connected = True
        self.blocking_io = False
        self.target_streak = 0
        self.last_latency_ms = 0.0
        self.last_opos_px = None
        self.last_apos_px = None
        self.last_error = ""
        self.chunks = 0
        self.frames_fed = 0
        self.stop = False
        self.visible = False
        self.show_opos = False

    def connect(self):
        self.connected = True
        return True

    def close(self):
        self.connected = False

    def feed_frame(self, jpeg):
        self.frames_fed += 1
        return True

    def request_chunk(self, mission_id, subtask_id, instruction, jpeg):
        self.chunks += 1
        self.last_latency_ms = 100.0
        if self.target_streak and self.show_opos:
            self.last_apos_px = (320.0, 240.0)
            self.last_opos_px = (320.0, 240.0)
        opos_px = self.last_opos_px if self.target_streak and self.show_opos else None
        return ChunkResult(ok=True, rows=list(ROWS), dt_model_s=0.1,
                           stop=self.stop, visible=self.visible,
                           opos_px=opos_px,
                           opos_state="point" if opos_px else "not_visible",
                           apos_px=self.last_apos_px,
                           apos_state="point" if self.target_streak else "none",
                           latency_ms=100.0, seq=self.chunks, subtask_id=subtask_id)


def _camera(engine, t, depth_m=0.3):
    """Fresh RGB frame + same-stamp aligned depth = a trusted RGB-D pair."""
    import numpy as np
    stamp = int(t * 1e9)
    engine.ingest_frame(Frame(stamp_ns=stamp, jpeg_b64="Zm9v"))
    engine.ingest_depth(np.full((480, 640), depth_m, dtype=np.float32), stamp)


def _sensors(engine, t):
    _camera(engine, t)
    engine.ingest_odom(TimedPose(stamp_ns=int(t * 1e9), x=0.0, y=0.0, yaw=0.0), 0.3, 0.0)


class ProtocolTest(unittest.TestCase):
    def test_plan_accepts_search_intents(self):
        plan = parse_plan_payload({"mission_id": "m", "goal": "g", "subtasks": [
            {"id": 1, "type": "ROTATE_AND_OBSERVE",
             "instruction": "朝最后看到目标的方向缓慢扫视"},
            {"id": 2, "type": "MOVE_AND_OBSERVE",
             "instruction": "沿可通行区域小步前进扫视"},
            {"id": 3, "type": "HOLD_AND_OBSERVE", "instruction": "停下观察"},
            {"id": 4, "type": "APPROACH", "instruction": "接近"},
            {"id": 5, "type": "ARRIVE", "instruction": "停"}]})
        self.assertEqual([s.type for s in plan.subtasks],
                         ["ROTATE_AND_OBSERVE", "MOVE_AND_OBSERVE",
                          "HOLD_AND_OBSERVE", "APPROACH", "ARRIVE"])

    def test_parse_plan_valid(self):
        plan = parse_plan_payload({"mission_id": "m1", "goal": "g",
                                   "subtasks": [{"id": 1, "type": "EXPLORE",
                                                 "instruction": "find desk"}]})
        self.assertEqual(plan.subtasks[0].type, "EXPLORE")
        self.assertEqual(plan.subtasks[0].kind, "find")

    def test_parse_plan_rejects_unknown_type(self):
        with self.assertRaises(ValueError):
            parse_plan_payload({"subtasks": [{"id": 1, "type": "FLY",
                                              "instruction": "x"}]})

    def test_parse_plan_rejects_empty(self):
        with self.assertRaises(ValueError):
            parse_plan_payload({"subtasks": []})

    def test_feedback_dict(self):
        fb = FastFeedback("m", 1, "COMPLETED", target_found=True,
                          target_position=(1.0, 2.0))
        self.assertEqual(fb.to_dict()["target_position"], [1.0, 2.0])

    def test_rules_fallback_maps_kinds(self):
        plan = rules_fallback_plan("走出办公室门然后右转")
        self.assertEqual(plan.source, "rules")
        types = [s.type for s in plan.subtasks]
        self.assertIn("EXPLORE", types)
        self.assertIn("TURN_RIGHT", types)


class SlowBrainLLMTest(unittest.TestCase):
    def test_start_task_uses_llm_plan(self):
        brain = LLMSlowBrain(FakeAPI(), _settings())
        plan = asyncio.run(brain.start_task("go to desk"))
        self.assertEqual(plan.source, "llm")
        self.assertEqual(plan.count, 4)
        self.assertEqual(brain.current.type, "EXPLORE")

    def test_invalid_json_degrades_to_rules(self):
        brain = LLMSlowBrain(FakeAPI(content="not json"), _settings())
        plan = asyncio.run(brain.start_task("go to desk"))
        self.assertEqual(plan.source, "rules")

    def test_replan_after_failure(self):
        brain = LLMSlowBrain(FakeAPI(), _settings())
        asyncio.run(brain.start_task("go to desk"))
        fb = FastFeedback("m", 1, "FAILED", need_replan=True, reason="lost")
        plan = asyncio.run(brain.replan(fb))
        self.assertEqual(plan.source, "llm")
        self.assertEqual(brain.idx, 0)

    def test_record_completion_advances_memory(self):
        brain = LLMSlowBrain(FakeAPI(), _settings())
        asyncio.run(brain.start_task("go to desk"))
        fb = FastFeedback("m", 1, "COMPLETED", target_found=True)
        brain.record_completion(fb, displacement_m=1.0)
        self.assertTrue(brain.memory.edges)
        brain.advance()
        self.assertEqual(brain.current.type, "CONFIRM_TARGET")


class AdapterTest(unittest.TestCase):
    def test_ws_url_host_port_parsing(self):
        from deepseeknav.lightnav_client import MinimalWebSocket
        cases = [
            ("ws://127.0.0.1:8051", "127.0.0.1", 8051),
            ("ws://127.0.0.1:8050/xyz", "127.0.0.1", 8050),
            ("ws://localhost/watch", "localhost", 80),
            ("ws://10.0.0.5:9000", "10.0.0.5", 9000),
        ]
        for url, host, port in cases:
            c = MinimalWebSocket(url)
            self.assertEqual((c.host, c.port), (host, port), url)

    def test_ws_envelope_unwrapped(self):
        from deepseeknav.lightnav_client import MinimalWebSocket
        c = MinimalWebSocket("ws://127.0.0.1:8051")
        c.send_json = lambda obj: None
        # 0.5 serving envelope -> flat body returned
        c.recv_json = lambda deadline_s=None: {
            "action": "login", "data": {"rc": 0, "horizon": 10}}
        self.assertEqual(c.request({"action": "login"}),
                         {"rc": 0, "horizon": 10})
        # flat response (older server / test doubles) stays untouched
        c.recv_json = lambda deadline_s=None: {"rc": 0, "msg": "flat"}
        self.assertEqual(c.request({"action": "login"}),
                         {"rc": 0, "msg": "flat"})

    def test_login_reset_and_chunk(self):
        client = FakeClient()
        brain = LightNavFastBrain(_settings(), client=client)
        self.assertTrue(brain.connect())
        self.assertTrue(brain.feed_frame("Zm9v"))
        chunk = brain.request_chunk("m", 1, "find desk", "Zm9v")
        self.assertTrue(chunk.ok)
        self.assertEqual(len(chunk.rows), 10)
        self.assertEqual(chunk.opos_state, "point")
        self.assertEqual(brain.target_streak, 1)
        actions = [r["action"] for r in client.requests if isinstance(r, dict)]
        # feed establishes the default episode, the first chunk resets to (m,1)
        self.assertEqual(actions, ["login", "reset", "next", "reset", "next"])

    def test_streak_resets_on_non_pointing(self):
        class NoPoint(FakeClient):
            def request(self, obj, deadline_s=None):
                res = super().request(obj, deadline_s)
                if obj.get("action") == "next" and obj.get("data", {}).get("instruction"):
                    res["pointing"] = {"apos_state": "not_visible", "apos_px": None}
                return res

        brain = LightNavFastBrain(_settings(), client=NoPoint())
        brain.connect()
        brain.request_chunk("m", 1, "find desk", "Zm9v")
        self.assertEqual(brain.target_streak, 0)
        self.assertIsNone(brain.last_apos_px)

    def test_lightnav0_bare_list_actions(self):
        class BareList(FakeClient):
            def request(self, obj, deadline_s=None):
                res = super().request(obj, deadline_s)
                if obj.get("action") == "next" and obj.get("data", {}).get("instruction"):
                    res.pop("pointing", None)
                    res["actions"] = ROWS          # LightNav-0 shape
                    res.pop("waypoint_dt_s", None)
                return res

        brain = LightNavFastBrain(_settings(), client=BareList())
        brain.connect()
        chunk = brain.request_chunk("m", 1, "find desk", "Zm9v")
        self.assertTrue(chunk.ok)
        self.assertEqual(len(chunk.rows), 10)
        self.assertEqual(chunk.dt_model_s, 0.1)

    def test_transport_error_becomes_chunk_error(self):
        client = FakeClient()
        client.connect()
        client.fail_next = True
        brain = LightNavFastBrain(_settings(), client=client)
        brain.connected = True
        chunk = brain.request_chunk("m", 1, "find desk", "Zm9v")
        self.assertFalse(chunk.ok)
        self.assertIn("inference failed", chunk.error)


class ExploreEngineTest(unittest.TestCase):
    def _engine(self, fast=None):
        engine = NavEngine(_settings(), FakeAPI())
        if fast is not None:
            engine.fast = fast
        return engine

    def test_plan_then_chunk_then_completion(self):
        fast = FakeFast()
        clock = [100.0]
        engine = NavEngine(_settings(), FakeAPI(), clock=lambda: clock[0])
        engine.fast = fast
        t = 100.0

        def step(x):
            clock[0] = x
            asyncio.run(engine.poll_explore(x))

        self.assertTrue(engine.set_instruction("go to the desk in the office"))
        self.assertEqual(engine.state[0], "PLANNING")
        out = compute_tick(engine, t, 1.0, True)
        self.assertEqual(out["reason"], "PLANNING")
        step(t + 0.1)
        self.assertEqual(engine.state[0], "RUNNING")
        self.assertIn("desk", engine.instruction)
        clock[0] = t + 0.2
        _sensors(engine, t + 0.2)
        step(t + 0.2)
        self.assertEqual(engine.last_infer_result, "ok")
        self.assertIsNotNone(engine.trajectories.current)
        self.assertEqual(fast.frames_fed, 1)
        # first opos reply locks the identity; a second completes EXPLORE/CONFIRM
        fast.show_opos = True
        fast.target_streak = 1
        fast.visible = True
        _sensors(engine, t + 4.6)
        step(t + 4.6)                      # reliable target candidate queued
        self.assertIsNotNone(engine.locked_opos_px)
        self.assertFalse(engine._identity_locked())
        self.assertEqual(engine.subtask_index, 0)
        _sensors(engine, t + 8.8)
        step(t + 8.8)                      # event confirms identity -> APPROACH
        self.assertEqual(engine.subtask_index, 3)
        self.assertTrue(engine._identity_locked())
        fast.stop = True
        fast.visible = True
        _sensors(engine, t + 12.8)
        engine.ingest_odom(TimedPose(stamp_ns=int((t + 12.8) * 1e9), x=0.4,
                                     y=0.0, yaw=0.0), 0.3, 0.0)
        step(t + 12.8)                     # ARRIVE stop + validated distance -> TASK_DONE
        self.assertEqual(engine.state[0], "TASK_DONE")
        self.assertTrue(engine.arrived_latched)   # arrival ended the mission

    def test_target_distance_validation_and_hard_stop(self):
        fast = FakeFast()
        clock = [100.0]
        engine = NavEngine(_settings(), FakeAPI(), clock=lambda: clock[0])
        engine.fast = fast
        engine.camera_intrinsics = (607.0, 323.0, 640)
        t = 100.0
        engine.set_instruction("go to the desk")
        clock[0] = t + 0.1
        asyncio.run(engine.poll_explore(t + 0.1))
        clock[0] = t + 0.2
        _sensors(engine, t + 0.2)
        asyncio.run(engine.poll_explore(t + 0.2))
        fast.show_opos = True
        fast.target_streak = 1
        fast.visible = True
        _sensors(engine, t + 4.6)           # fresh frame+depth for the opos chunk
        clock[0] = t + 4.6
        asyncio.run(engine.poll_explore(t + 4.6))       # opos chunk: lock + sample 1
        self.assertIsNotNone(engine.locked_opos_px)
        self.assertIsNone(engine.target_distance_valid())   # 1 sample: unvalidated
        _sensors(engine, t + 8.8)
        clock[0] = t + 8.8
        asyncio.run(engine.poll_explore(t + 8.8))       # sample 2 -> validated
        self.assertAlmostEqual(engine.target_distance_valid(), 0.3, places=3)
        clock[0] = t + 8.9
        _sensors(engine, t + 8.9)
        # force a moving snapshot: without the hard stop the tracker ramps v>0
        engine.policy.mode = "MOVE"
        engine._search_snap = engine._build_move_snapshot(clock[0], 0.4)
        for _ in range(12):
            out = compute_tick(engine, t + 8.9, 1.0, True)
            self.assertEqual(out["v"], 0.0)   # validated 0.3 <= arrive_stop_m

    def test_distance_sampling_rejects_bad_frames_and_lost_identity(self):
        import numpy as np
        clock = [100.0]
        engine = NavEngine(_settings(), FakeAPI(), clock=lambda: clock[0])
        engine.camera_intrinsics = (607.0, 323.0, 640)
        t = 100.0
        # depth edge inside the target patch (rows >= 240 are close): the
        # patch median would mix two surfaces -> sample must be rejected
        edge = np.ones((480, 640), dtype=np.float32)
        edge[240:, :] = 0.2
        clean = np.ones((480, 640), dtype=np.float32) * 0.8

        def chunk(px, seq):
            return ChunkResult(ok=True, rows=list(ROWS), opos_px=px,
                               opos_state="point", seq=seq, subtask_id=1)

        def pair(depth, stamp):
            return (int(stamp * 1e9), int(stamp * 1e9), 0.0, depth)

        # lock chunk: no frame_size -> settings 640x480 fallback must work,
        # but the edge patch yields no sample
        clock[0] = t
        engine._update_identity_lock(chunk((320.0, 240.0), 1), pair(edge, t), t,
                                       TimedPose(int(t * 1e9), 0.0, 0.0, 0.0))
        self.assertIsNotNone(engine.locked_opos_px)
        self.assertEqual(engine._dist_hist, [])
        # second in-tolerance chunk on the same bad patch: still no sample
        clock[0] = t
        engine._update_identity_lock(chunk((322.0, 241.0), 2), pair(edge, t), t,
                                       TimedPose(int(t * 1e9), 0.0, 0.0, 0.0))
        self.assertEqual(engine._dist_hist, [])
        # unpaired chunk (depth stale/mismatched at request time): no sample
        engine._update_identity_lock(chunk((321.0, 240.0), 3), None, t,
                                       TimedPose(int(t * 1e9), 0.0, 0.0, 0.0))
        self.assertEqual(engine._dist_hist, [])
        self.assertIsNone(engine.target_distance_valid())
        # clean depth, distinct frames: sample 1 (unvalidated)
        clock[0] = t + 1.0
        engine._update_identity_lock(chunk((321.0, 240.0), 4), pair(clean, t + 1.0), t + 1.0,
                                       TimedPose(int((t + 1.0) * 1e9), 0.0, 0.0, 0.0))
        self.assertEqual(len(engine._dist_hist), 1)
        self.assertIsNone(engine.target_distance_valid())
        # the SAME depth frame must not contribute a second sample
        clock[0] = t + 1.5
        engine._update_identity_lock(chunk((320.0, 240.0), 5), pair(clean, t + 1.0), t + 1.5,
                                       TimedPose(int((t + 1.5) * 1e9), 0.0, 0.0, 0.0))
        self.assertEqual(len(engine._dist_hist), 1)
        # distinct frame -> sample 2 -> validated 0.8
        clock[0] = t + 2.0
        engine._update_identity_lock(chunk((320.0, 240.0), 6), pair(clean, t + 2.0), t + 2.0,
                                       TimedPose(int((t + 2.0) * 1e9), 0.0, 0.0, 0.0))
        self.assertAlmostEqual(engine.target_distance_valid(), 0.8, places=3)
        self.assertTrue(engine._establish_target_memory_from_candidate())
        # Out of tolerance clears stale live evidence, not Target Memory.
        clock[0] = t + 3.0
        engine._update_identity_lock(chunk((500.0, 240.0), 7), pair(clean, t + 3.0), t + 3.0,
                                       TimedPose(int((t + 3.0) * 1e9), 0.0, 0.0, 0.0))
        self.assertEqual(engine._lock_streak, 0)
        self.assertIsNone(engine._last_in_tol_px)
        self.assertEqual(engine._dist_hist, [])
        self.assertIsNone(engine.target_distance_valid())
        self.assertTrue(engine._identity_locked())
        self.assertEqual(engine._target_visibility(t + 3.0), "TEMPORARY_LOSS")

    # ---- P1-1: ARRIVED latch -----------------------------------------------
    def test_arrived_latch_blocks_old_waypoints(self):
        import numpy as np
        clock = [100.0]
        engine = NavEngine(_settings(), FakeAPI(), clock=lambda: clock[0])
        engine.fast = FakeFast()
        engine.camera_intrinsics = (607.0, 323.0, 640)
        t = 100.0
        engine.set_instruction("go to the desk")
        clock[0] = t + 0.1
        asyncio.run(engine.poll_explore(t + 0.1))
        depth = np.ones((480, 640), dtype=np.float32) * 0.3

        def pair_at(stamp):
            return (int(stamp * 1e9), int(stamp * 1e9), 0.0, depth)

        def chunk(seq):
            return ChunkResult(ok=True, rows=list(ROWS), opos_px=(320.0, 240.0),
                               opos_state="point", seq=seq, subtask_id=1)

        clock[0] = t + 1.0
        engine._update_identity_lock(chunk(1), pair_at(t + 1.0), t + 1.0,
                                       TimedPose(int((t + 1.0) * 1e9), 0.0, 0.0, 0.0))
        clock[0] = t + 2.0
        engine._update_identity_lock(chunk(2), pair_at(t + 2.0), t + 2.0,
                                       TimedPose(int((t + 2.0) * 1e9), 0.0, 0.0, 0.0))
        self.assertAlmostEqual(engine.target_distance_valid(), 0.3, places=3)
        self.assertTrue(engine._establish_target_memory_from_candidate())
        # jump to the final subtask with the target locked and close
        engine.planner.idx = 3
        engine.subtask_index = 3
        engine.instruction = "arrive"
        sub = engine.planner.current
        clock[0] = t + 6.0
        self.assertFalse(asyncio.run(engine._check_arrival(t + 6.0, sub)))
        clock[0] = t + 7.6                       # > arrive_latch_confirm_s
        self.assertTrue(asyncio.run(engine._check_arrival(t + 7.6, sub)))
        self.assertEqual(engine.state[0], "TASK_DONE")
        self.assertTrue(engine.arrived_latched)
        self.assertIsNone(engine.trajectories.current)
        self.assertIsNone(engine._search_snap)
        self.assertIsNone(engine._last_chunk)
        # stale waypoints + MOVE policy must NOT resurrect motion, w stays 0
        engine.policy.mode = "MOVE"
        engine.ingest_odom(TimedPose(stamp_ns=int((t + 8) * 1e9), x=0.2,
                                     y=0.0, yaw=0.0), 0.3, 0.0)
        engine._search_snap = engine._build_move_snapshot(t + 8.0, 1.0)
        for _ in range(5):
            out = compute_tick(engine, t + 8.0, 1.0, True)
            self.assertEqual((out["v"], out["w"]), (0.0, 0.0))
            self.assertEqual(out["reason"], "ARRIVED")
        # no new inference / chunk acceptance while latched
        before = engine.fast.chunks
        clock[0] = t + 9.0
        asyncio.run(engine.poll_explore(t + 9.0))
        self.assertEqual(engine.fast.chunks, before)

    def test_new_task_clears_arrived_latch(self):
        clock = [100.0]
        engine = NavEngine(_settings(), FakeAPI(), clock=lambda: clock[0])
        engine.fast = FakeFast()
        t = 100.0
        engine.set_instruction("go to the desk")
        clock[0] = t + 0.1
        asyncio.run(engine.poll_explore(t + 0.1))
        engine.state = ("TASK_DONE", "")
        engine.arrived_latched = True
        self.assertTrue(engine.set_instruction("take the chair"))
        self.assertFalse(engine.arrived_latched)
        self.assertEqual(engine.state[0], "PLANNING")
        self.assertEqual(engine.mission_id and engine.state[0], "PLANNING")

    # ---- P1-2: RGB-D pairing -------------------------------------------------
    def test_rgbd_stamp_mismatch_rejects_sampling(self):
        import numpy as np
        engine = NavEngine(_settings(), FakeAPI())
        engine.camera_intrinsics = (607.0, 323.0, 640)
        t = 100.0
        # depth frame 5 s away from the RGB frame stamp -> no trusted pair
        engine.ingest_depth(np.ones((480, 640), dtype=np.float32) * 0.3,
                            int((t + 5.0) * 1e9))
        self.assertIsNone(engine._match_rgbd_pair(int(t * 1e9)))
        pair = engine._match_rgbd_pair(int((t + 5.1) * 1e9))   # 0.1 s -> ok
        self.assertIsNotNone(pair)
        self.assertAlmostEqual(pair[2], 0.1, places=3)
        # an unpaired chunk must never contribute a distance sample
        engine._update_identity_lock(
            ChunkResult(ok=True, rows=list(ROWS), opos_px=(320.0, 240.0),
                        opos_state="point", seq=1, subtask_id=1), None, t)
        self.assertIsNotNone(engine.locked_opos_px)
        self.assertEqual(engine._dist_hist, [])
        self.assertIsNone(engine.target_distance_valid())

    # ---- P1-3: sample expiry --------------------------------------------------
    def test_expired_distance_samples_invalidated(self):
        import numpy as np
        clock = [100.0]
        engine = NavEngine(_settings(), FakeAPI(), clock=lambda: clock[0])
        engine.camera_intrinsics = (607.0, 323.0, 640)
        depth = np.ones((480, 640), dtype=np.float32) * 0.5

        def pair_at(stamp):
            return (int(stamp * 1e9), int(stamp * 1e9), 0.0, depth)

        def chunk(seq):
            return ChunkResult(ok=True, rows=list(ROWS), opos_px=(320.0, 240.0),
                               opos_state="point", seq=seq, subtask_id=1)

        clock[0] = 100.0
        engine._update_identity_lock(chunk(1), pair_at(100.0), 100.0,
                                       TimedPose(100_000_000_000, 0.0, 0.0, 0.0))
        clock[0] = 103.0
        engine._update_identity_lock(chunk(2), pair_at(103.0), 103.0,
                                       TimedPose(103_000_000_000, 0.0, 0.0, 0.0))
        self.assertAlmostEqual(engine.target_distance_valid(), 0.5, places=3)
        clock[0] = 103.0 + 26.0               # > dist_sample_ttl_s (25)
        self.assertIsNone(engine.target_distance_valid())

    # ---- P1-4: occlusion / loss ------------------------------------------------
    def _locked_engine(self, clock, t=100.0, *, memory_control_max_s=60.0):
        fast = FakeFast()
        engine = NavEngine(_settings(target_temp_loss_sec=1.0,
                                      target_memory_control_max_s=memory_control_max_s),
                            FakeAPI(), clock=lambda: clock[0])
        engine.fast = fast
        engine.camera_intrinsics = (607.0, 323.0, 640)
        engine.set_instruction("go to the desk")
        clock[0] = t + 0.1
        asyncio.run(engine.poll_explore(t + 0.1))
        clock[0] = t + 0.2
        _sensors(engine, t + 0.2)
        asyncio.run(engine.poll_explore(t + 0.2))
        fast.show_opos = True
        fast.target_streak = 1
        fast.visible = True
        _sensors(engine, t + 4.6)
        clock[0] = t + 4.6
        asyncio.run(engine.poll_explore(t + 4.6))       # lock + EXPLORE done
        self.assertIsNotNone(engine.locked_opos_px)
        self.assertTrue(engine._establish_target_memory_from_candidate())
        return engine, fast

    def test_occlusion_stops_blind_advance_and_recovers(self):
        clock = [100.0]
        engine, fast = self._locked_engine(clock)
        t = 100.0
        # occlusion: opos absent well past the grace window
        fast.show_opos = False
        _sensors(engine, t + 8.8)
        clock[0] = t + 8.8
        asyncio.run(engine.poll_explore(t + 8.8))
        # the no-opos chunk surfaces during infer; the policy flips on the next
        # scheduler cycle (~50 ms in production)
        clock[0] = t + 8.85
        asyncio.run(engine.poll_explore(t + 8.85))
        self.assertEqual(engine._target_visibility(t + 8.8), "TEMPORARY_LOSS")
        self.assertTrue(engine._identity_locked())
        self.assertEqual(engine.policy.mode, "MEMORY_APPROACH")
        # The live target is occluded, but the spatial memory supplies the
        # approach trajectory.  This synthetic target is already inside the
        # 0.5 m stop radius, so the controller remains stationary.
        clock[0] = t + 8.9
        _sensors(engine, t + 8.9)
        out = compute_tick(engine, t + 8.9, 1.0, True)
        self.assertNotEqual("TEMPORARY_LOSS_HOLD", out["reason"])
        self.assertEqual((out["v"], out["w"]), (0.0, 0.0))
        # target reappears in tolerance: identity verified -> tracking resumes
        fast.show_opos = True
        _sensors(engine, t + 9.2)
        clock[0] = t + 9.2
        asyncio.run(engine.poll_explore(t + 9.2))
        self.assertEqual(engine._target_visibility(t + 9.2), "TRACKING")
        clock[0] = t + 9.4
        _sensors(engine, t + 9.4)
        asyncio.run(engine.poll_explore(t + 9.4))
        self.assertEqual(engine.policy.mode, "NORMAL")

    def test_move_action_timeout_unfreezes_policy(self):
        from deepseeknav.search_policy import TargetSearchPolicy
        pol = TargetSearchPolicy(_settings(search_action_timeout_s=2.0))
        pose = TimedPose(stamp_ns=0, x=0.0, y=0.0, yaw=0.0)

        def up(now):
            return pol.update(now, subtask_type="EXPLORE", target_seen=False,
                              locked=False, model_stop=True, traj_stalled=True,
                              forward_blocked=False, odom_yaw=0.0, pose=pose)

        self.assertEqual(up(0.0)["mode"], "NORMAL")     # idle first window
        self.assertEqual(up(1.0)["mode"], "MOVE")       # idle >= 0.8 -> step
        # the robot never reaches the step (deadband ramp / stale rows):
        # the action cap must release MOVE instead of parking the policy
        self.assertEqual(up(3.5)["mode"], "NORMAL")

    def test_single_glimpse_gates_motion_not_completion(self):
        clock = [100.0]
        engine = NavEngine(_settings(lightnav_target_found_frames=3), FakeAPI(),
                           clock=lambda: clock[0])
        engine.fast = FakeFast()
        engine.camera_intrinsics = (607.0, 323.0, 640)
        t = 100.0
        engine.set_instruction("go to the desk")
        clock[0] = t + 0.1
        asyncio.run(engine.poll_explore(t + 0.1))
        clock[0] = t + 0.2
        _sensors(engine, t + 0.2)
        asyncio.run(engine.poll_explore(t + 0.2))
        engine.fast.show_opos = True
        engine.fast.target_streak = 1
        engine.fast.visible = True
        _sensors(engine, t + 4.6)
        clock[0] = t + 4.6
        asyncio.run(engine.poll_explore(t + 4.6))      # single in-tol glimpse
        self.assertEqual(engine._lock_streak, 1)
        self.assertFalse(engine._identity_ok())        # completion stays strict
        clock[0] = t + 4.8
        asyncio.run(engine.poll_explore(t + 4.8))
        # motion gating is observation-based: the policy tracks, it does not
        # drop into REOBSERVE while the latest sighting is fresh
        self.assertEqual(engine.policy.mode, "NORMAL")

    def test_explore_completion_robust_to_visibility_flicker(self):
        clock = [100.0]
        engine = NavEngine(_settings(lightnav_target_found_frames=3), FakeAPI(),
                           clock=lambda: clock[0])
        engine.fast = FakeFast()
        engine.camera_intrinsics = (607.0, 323.0, 640)
        t = 100.0
        engine.set_instruction("go to the desk")
        clock[0] = t + 0.1
        asyncio.run(engine.poll_explore(t + 0.1))
        clock[0] = t + 0.2
        _sensors(engine, t + 0.2)
        asyncio.run(engine.poll_explore(t + 0.2))
        fast = engine.fast
        fast.show_opos = True
        # point / blank / point / blank / point at chunk cadence (~4.2 s):
        # the adapter streak flickers, the engine streak must survive blanks
        for i, dt in enumerate([4.6, 8.8, 13.0, 17.2, 21.4]):
            fast.show_opos = (i % 2 == 0)
            fast.target_streak = 1 if fast.show_opos else 0
            fast.visible = bool(fast.show_opos)
            _sensors(engine, t + dt)
            clock[0] = t + dt
            asyncio.run(engine.poll_explore(t + dt))
        # The third reliable sighting queues TARGET_CANDIDATE.  One scheduler
        # cycle later the event-driven slow brain confirms it.
        fast.show_opos = True
        fast.target_streak = 1
        fast.visible = True
        _sensors(engine, t + 25.6)
        clock[0] = t + 25.6
        asyncio.run(engine.poll_explore(t + 25.6))
        self.assertGreaterEqual(engine._lock_streak, 3)
        self.assertTrue(engine._identity_ok())
        self.assertTrue(engine.target_memory.identity_locked)
        self.assertEqual(engine.subtask_index, 3)      # confirmed -> APPROACH -> ARRIVE

    def test_validation_cadence_matches_chunk_period(self):
        import numpy as np
        clock = [100.0]
        engine = NavEngine(_settings(), FakeAPI(), clock=lambda: clock[0])
        engine.camera_intrinsics = (607.0, 323.0, 640)
        depth = np.ones((480, 640), dtype=np.float32) * 0.6

        def pair_at(stamp):
            return (int(stamp * 1e9), int(stamp * 1e9), 0.0, depth)

        def chunk(seq):
            return ChunkResult(ok=True, rows=list(ROWS), opos_px=(320.0, 240.0),
                               opos_state="point", seq=seq, subtask_id=1)

        clock[0] = 100.0
        engine._update_identity_lock(chunk(1), pair_at(100.0), 100.0,
                                       TimedPose(100_000_000_000, 0.0, 0.0, 0.0))
        clock[0] = 111.0
        engine._update_identity_lock(chunk(2), pair_at(111.0), 111.0,
                                       TimedPose(111_000_000_000, 0.0, 0.0, 0.0))
        # gap 11 s <= dist_sample_max_gap_s (15): validates at real cadence
        self.assertAlmostEqual(engine.target_distance_valid(), 0.6, places=3)
        clock[0] = 130.0
        engine._update_identity_lock(chunk(3), pair_at(130.0), 130.0,
                                       TimedPose(130_000_000_000, 0.0, 0.0, 0.0))
        # gap 19 s > 15: must NOT validate
        self.assertIsNone(engine.target_distance_valid())

    def test_persistent_loss_replans(self):
        clock = [100.0]
        # Spatial TargetMemory is deliberately disabled in this regression:
        # it validates the fallback recovery/replan chain when no valid metric
        # target position remains.
        engine, fast = self._locked_engine(
            clock, memory_control_max_s=0.0)
        t = 100.0
        fast.show_opos = False
        _sensors(engine, t + 8.8)
        clock[0] = t + 8.8
        asyncio.run(engine.poll_explore(t + 8.8))       # lost_since set, REOBSERVE
        clock[0] = t + 8.85
        asyncio.run(engine.poll_explore(t + 8.85))
        # exhaust the bounded local-recovery budget
        engine.policy.local_rots = 2
        engine.policy.local_spent_m = engine.policy.local_budget_m
        _sensors(engine, t + 12.0)
        clock[0] = t + 12.0
        asyncio.run(engine.poll_explore(t + 12.0))     # lost_for 3.2 >= reobserve
        self.assertTrue(any(r.get("status") == "FAILED" for r in engine.planner.results))
        self.assertEqual(engine.subtask_index, 0)      # replanned from scratch
        self.assertIsNone(engine.locked_opos_px)       # identity wiped by replan

    # ---- pivot gate: clamped model spin, bounded recovery -------------------
    def _pivot_rows(self, step=0.52, n=6):
        # ~177 deg cumulative in-place pivot (real-run chunks were 148-162 deg)
        return [(0.0, 0.0, step * (i + 1)) for i in range(n)]

    def test_pivot_clamp_limits_model_spin(self):
        import math
        engine = NavEngine(_settings(), FakeAPI())
        # (1) 148+ deg pivot is capped at max_pivot_yaw_deg = 30
        out = engine._clamp_pivot_rows(self._pivot_rows())
        span = max(r[2] for r in out) - min(r[2] for r in out)
        self.assertLessEqual(span, math.radians(30.0) + 1e-9)
        # (2) rows are CLAMPED, never dropped: same count, pivot completes at
        #     the cap; the tracker's rotation target is the capped value
        self.assertEqual(len(out), 6)
        self.assertAlmostEqual(out[-1][2], math.radians(30.0), places=6)
        from deepseeknav.tracker import LocalTracker, TrackPoint, TrajectorySnapshot
        tr = LocalTracker(_settings())
        pose = TimedPose(stamp_ns=100_000_000_000, x=0.0, y=0.0, yaw=0.0)
        pts = [TrackPoint(t_s=100.0 + 0.4 * (i + 1), x=0.0, y=0.0, yaw=r[2])
               for i, r in enumerate(out)]
        snap = TrajectorySnapshot(episode=1, seq=1, capture_stamp_ns=100_000_000_000,
                                  received_mono=100.0, points=pts, body_waypoints=out)
        step = tr.step(snap, pose, 100.0, remaining_m=0.0)
        self.assertEqual(step.reason, "ROTATE_TO_HEADING")   # rotate to capped target
        self.assertEqual(step.v, 0.0)
        # rotate the pose TO the cap: the pivot then completes (no stale rows,
        # no mis-consumed forward motion)
        done_pose = TimedPose(stamp_ns=100_400_000_000, x=0.0, y=0.0,
                              yaw=math.radians(30.0))
        after = tr.step(snap, done_pose, 100.4, remaining_m=0.0)
        self.assertNotEqual(after.reason, "ROTATE_TO_HEADING")
        # (3) normal travel chunks (with large heading corrections) pass
        #     through untouched, and pivots inside the cap pass through too
        travel = [(0.25 * (i + 1), 0.0, 0.52 * (i + 1)) for i in range(6)]
        self.assertEqual(engine._clamp_pivot_rows(travel),
                         [(0.25 * (i + 1), 0.0, 0.52 * (i + 1)) for i in range(6)])
        small = [(0.0, 0.0, 0.10 * (i + 1)) for i in range(4)]    # 22.9 deg
        self.assertEqual(engine._clamp_pivot_rows(small),
                         [(0.0, 0.0, 0.10 * (i + 1)) for i in range(4)])

    def test_locked_lost_pivot_cannot_blind_advance(self):
        import math
        clock = [100.0]
        engine, fast = self._locked_engine(clock)
        t = 100.0
        fast.show_opos = False
        _sensors(engine, t + 8.8)
        clock[0] = t + 8.8
        asyncio.run(engine.poll_explore(t + 8.8))
        clock[0] = t + 8.85
        asyncio.run(engine.poll_explore(t + 8.85))
        self.assertEqual(engine.policy.mode, "MEMORY_APPROACH")
        # a big model pivot arriving while the locked target is out of view is
        # capped ...
        out = engine._clamp_pivot_rows(self._pivot_rows())
        self.assertLessEqual(max(r[2] for r in out), math.radians(30.0) + 1e-9)
        # ... and a model pivot must not override the spatial target controller.
        # This target is already inside the stop radius, so v AND w stay zero.
        clock[0] = t + 8.9
        _sensors(engine, t + 8.9)
        tick = compute_tick(engine, t + 8.9, 1.0, True)
        self.assertNotEqual("TEMPORARY_LOSS_HOLD", tick["reason"])
        self.assertEqual((tick["v"], tick["w"]), (0.0, 0.0))

    def test_local_rotate_step_respects_angle_cap(self):
        import math
        from deepseeknav.search_policy import TargetSearchPolicy
        pol = TargetSearchPolicy(_settings(search_rot_deg=20.0,
                                            search_reobserve_sec=1.0))
        pose = TimedPose(stamp_ns=0, x=0.0, y=0.0, yaw=0.0)

        def up(now, seen=False):
            return pol.update(now, subtask_type="APPROACH", target_seen=seen,
                              locked=True, model_stop=False, traj_stalled=False,
                              forward_blocked=False, odom_yaw=0.0, pose=pose,
                              rot_dir_hint=+1)

        self.assertEqual(up(0.0)["mode"], "REOBSERVE")
        out = up(1.5)                                   # past the 1 s hold
        self.assertEqual(out["mode"], "ROTATE")
        # (5) the recovery turn is a bounded small-angle step toward the hint
        self.assertLessEqual(abs(math.degrees(pol.rot_done_yaw - pol.rot_start_yaw)),
                             20.0 + 1e-6)
        self.assertGreater(pol.rot_done_yaw, pol.rot_start_yaw)   # hint +1 = left
        # re-acquisition resumes normal tracking (6)
        reached = TimedPose(stamp_ns=0, x=0.0, y=0.0, yaw=pol.rot_done_yaw)
        pol.rotate_reached(reached.yaw)
        self.assertEqual(up(2.0, seen=True)["mode"], "NORMAL")

    def test_spin_sweep_chains_without_fixed_total(self):
        import math
        from deepseeknav.search_policy import TargetSearchPolicy, SPIN
        pol = TargetSearchPolicy(_settings(search_spin_step_deg=30.0,
                                            search_spin_timeout_s=8.0))
        pose = TimedPose(stamp_ns=0, x=0.0, y=0.0, yaw=0.0)

        def up(now, yaw=0.0, seen=False):
            return pol.update(now, subtask_type="ROTATE_AND_OBSERVE",
                              target_seen=seen, locked=False, model_stop=True,
                              traj_stalled=True, forward_blocked=False,
                              odom_yaw=yaw, pose=pose, rot_dir_hint=+1)

        self.assertEqual(up(0.0)["mode"], "NORMAL")        # idle window first
        self.assertEqual(up(1.0)["mode"], SPIN)            # sweep starts
        yaw, t, segs = 0.0, 1.0, 0
        while True:
            t += 0.7
            yaw = pol.rot_done_yaw                        # dog follows the segment
            out = up(t, yaw=yaw)
            if out.get("sweep_timeout"):
                break
            self.assertEqual(out["mode"], SPIN)
            segs += 1
            self.assertLess(t, 20.0)                      # deadline must fire
        # segments chained past a FULL circle: no fixed total was preset;
        # the DEADLINE, not an angle budget, ended the sweep
        # 11 chained 30-degree segments inside the 8s window; the sweep was
        # cut by the DEADLINE, and no total-angle cap exists in the policy
        self.assertGreaterEqual(pol.spun_total, math.radians(300.0))
        self.assertGreaterEqual(segs, 10)
        self.assertEqual(pol.mode, "NORMAL")

    def test_spin_interrupted_by_reacquisition(self):
        from deepseeknav.search_policy import TargetSearchPolicy, SPIN
        pol = TargetSearchPolicy(_settings(search_spin_step_deg=30.0,
                                            search_spin_timeout_s=8.0))
        pose = TimedPose(stamp_ns=0, x=0.0, y=0.0, yaw=0.0)

        def up(now, seen=False):
            return pol.update(now, subtask_type="ROTATE_AND_OBSERVE",
                              target_seen=seen, locked=True, model_stop=False,
                              traj_stalled=False, forward_blocked=False,
                              odom_yaw=0.0, pose=pose, rot_dir_hint=+1)

        self.assertEqual(up(0.0)["mode"], "REOBSERVE")
        up(3.5)                                           # past the hold
        pol.start_spin(3.6, 0.0, +1)
        self.assertEqual(pol.mode, SPIN)
        # target re-appears: the sweep stops INSTANTLY (interrupt, not budget)
        out = up(4.0, seen=True)
        self.assertEqual(out["mode"], "NORMAL")
        self.assertIsNone(pol.spin_until)

    def test_reacquisition_interrupts_search_and_clears_rows(self):
        clock = [100.0]
        engine, fast = self._locked_engine(clock)
        t = 100.0
        # The target was just lost visually; the local recovery sweep is active.
        engine._visual_tracking = False
        engine._vis_lost_mono = t + 7.7
        engine._vis_state = "TEMPORARY_LOSS"
        # Keep this test focused on re-acquisition interruption, not arrival.
        engine._dist_hist = []
        engine._last_chunk_pair = None
        # a sweep is in progress with a search snapshot + active rows
        engine.policy.mode = "SPIN"
        engine.policy.spin_until = t + 30.0
        engine._action_mode = "SPIN"
        engine._search_snap = engine._build_sweep_snapshot(t + 8.0, 1.0, 0.5)
        # the processed chunk says the target is in tolerance again
        _sensors(engine, t + 8.0)
        clock[0] = t + 8.0
        asyncio.run(engine.poll_explore(t + 8.0))
        clock[0] = t + 8.05
        asyncio.run(engine.poll_explore(t + 8.05))
        # search action retracted, search rows dropped, interrupt stamped
        self.assertEqual(engine._action_mode, "NORMAL")
        self.assertIsNone(engine._search_snap)
        # The stale search rows are gone.  A fresh, target-led APPROACH row
        # may be requested in the same scheduler cycle.
        self.assertIsNotNone(engine.trajectories.current)
        self.assertNotEqual(engine.trajectories.current.phase, "search_sweep")
        # the sweep is gone from the policy as well (the REOBSERVE/NORMAL
        # transition closed the action); the stamped-interrupt path itself is
        # covered by test_stale_reply_after_interrupt_is_dropped
        self.assertNotEqual(engine.policy.mode, "SPIN")

    def test_stale_reply_after_interrupt_is_dropped(self):
        clock = [100.0]
        engine, fast = self._locked_engine(clock)
        t = 100.0
        # an interrupt happened at t+9; this request left BEFORE it (t+8)
        engine._interrupt_mono = t + 9.0
        _sensors(engine, t + 8.0)
        clock[0] = t + 8.0
        asyncio.run(engine.infer_once_explore(t + 8.0))
        # the view behind that reply predates the re-acquisition: dropped
        self.assertEqual(engine.last_infer_result, "stale")
        self.assertGreaterEqual(engine.stale_replies, 1)
        self.assertIsNone(engine.trajectories.current)

    def test_spin_snapshot_drives_rotation_not_forward(self):
        clock = [100.0]
        engine, fast = self._locked_engine(clock)
        t = 100.0
        engine.policy.mode = "SPIN"
        engine._action_mode = "SPIN"
        engine._search_snap = engine._build_sweep_snapshot(t + 8.0, 0.6, 0.5)
        clock[0] = t + 8.0
        _sensors(engine, t + 8.0)
        # production parity: while a sweep runs the model keeps replying, so
        # the trajectory-freshness gate sees recent rows; seed it here
        engine.trajectories.current = engine._search_snap
        out = compute_tick(engine, t + 8.0, 1.0, True)
        self.assertEqual(out["v"], 0.0)          # sweep never drives forward
        self.assertNotEqual(out["w"], 0.0)       # it rotates (bounded, gated)

    def test_arrived_and_dryrun_gate_pivot_snapshots(self):
        clock = [100.0]
        engine = NavEngine(_settings(), FakeAPI(), clock=lambda: clock[0])
        engine.fast = FakeFast()
        t = 100.0
        engine.set_instruction("go to the desk")
        clock[0] = t + 0.1
        asyncio.run(engine.poll_explore(t + 0.1))
        _sensors(engine, t + 8.0)
        engine.ingest_odom(TimedPose(stamp_ns=int((t + 8) * 1e9), x=0.2,
                                     y=0.0, yaw=0.0), 0.3, 0.0)
        engine.state = ("TASK_DONE", "")
        engine.arrived_latched = True
        engine.policy.mode = "MOVE"
        engine._search_snap = engine._build_move_snapshot(t + 8.0, 1.0)
        out = compute_tick(engine, t + 8.0, 1.0, True)
        self.assertEqual(out["reason"], "ARRIVED")
        self.assertEqual((out["v"], out["w"]), (0.0, 0.0))
        # emergency/dry-run gate: allow_motion=False zeroes any snapshot
        engine.arrived_latched = False
        engine.state = ("RUNNING", "")
        out = compute_tick(engine, t + 8.0, 1.0, False)
        self.assertEqual((out["v"], out["w"]), (0.0, 0.0))
        self.assertTrue(out["dry_run"])

    # ---- P1-5: ARRIVE evidence + timeout ----------------------------------------
    def test_arrive_requires_distance_evidence(self):
        clock = [100.0]
        engine = NavEngine(_settings(), FakeAPI(), clock=lambda: clock[0])
        engine.fast = FakeFast()
        engine.camera_intrinsics = (607.0, 323.0, 640)
        t = 100.0
        engine.set_instruction("go to the desk")
        clock[0] = t + 0.1
        asyncio.run(engine.poll_explore(t + 0.1))
        engine.planner.idx = 3
        engine.subtask_index = 3
        engine.instruction = "arrive"
        chunk = ChunkResult(ok=True, rows=list(ROWS), stop=True, visible=True,
                            opos_px=(320.0, 240.0), opos_state="point",
                            seq=1, subtask_id=4)
        engine._update_identity_lock(chunk, None, 0)    # locked, but unpaired depth
        self.assertIsNone(engine.target_distance_valid())
        self.assertFalse(engine._try_complete_explore(chunk))   # stop alone insufficient
        self.assertEqual(engine.planner.idx, 3)         # mission NOT ended

    def test_arrive_timeout_replans_then_fails(self):
        clock = [100.0]
        engine = NavEngine(_settings(), FakeAPI(), clock=lambda: clock[0])
        engine.fast = FakeFast()
        t = 100.0
        engine.set_instruction("go to the desk")
        clock[0] = t + 0.1
        asyncio.run(engine.poll_explore(t + 0.1))
        engine.planner.idx = 3
        engine.subtask_index = 3
        engine.instruction = "arrive"
        sub = engine.planner.current
        clock[0] = t + 1.0
        self.assertFalse(asyncio.run(engine._check_arrival(t + 1.0, sub)))
        clock[0] = t + 31.5                            # > arrive_timeout_s (30)
        self.assertTrue(asyncio.run(engine._check_arrival(t + 31.5, sub)))
        self.assertEqual(engine._arrive_timeouts, 1)
        self.assertEqual(engine.state[0], "RUNNING")   # replanned, never TASK_DONE
        self.assertTrue(any(r.get("status") == "FAILED"
                            for r in engine.planner.results))
        self.assertEqual(engine.subtask_index, 0)
        # second evidence-less ARRIVE -> mission fails explicitly
        engine.planner.idx = 3
        engine.subtask_index = 3
        engine.instruction = "arrive"
        sub = engine.planner.current
        clock[0] = t + 32.0
        asyncio.run(engine._check_arrival(t + 32.0, sub))
        clock[0] = t + 63.0
        self.assertTrue(asyncio.run(engine._check_arrival(t + 63.0, sub)))
        self.assertEqual(engine.state[0], "TASK_FAILED")
        self.assertEqual(engine._arrive_timeouts, 2)

    # ---- P2-1: thread safety -----------------------------------------------------
    def test_concurrent_target_state_no_exception(self):
        import threading
        import numpy as np
        engine = NavEngine(_settings(), FakeAPI())
        engine.camera_intrinsics = (607.0, 323.0, 640)
        depth = np.ones((480, 640), dtype=np.float32) * 0.5
        errors = []

        def writer():
            try:
                for i in range(1500):
                    t = 100.0 + i * 0.01
                    px = (320.0, 240.0) if i % 2 else (600.0, 100.0)
                    engine._update_identity_lock(
                        ChunkResult(ok=True, rows=list(ROWS), opos_px=px,
                                    opos_state="point", seq=i, subtask_id=1),
                        (int(t * 1e9), int(t * 1e9), 0.0, depth), t)
            except Exception as exc:                    # pragma: no cover
                errors.append(exc)

        def reader():
            try:
                for _ in range(1500):
                    engine.target_distance_valid()
                    engine.target_distance_m()
                    engine._target_visibility(100.0)
            except Exception as exc:                    # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        self.assertEqual(errors, [])

    # ---- P2-4: deadband / zero-speed ------------------------------------------------
    def test_search_speed_deadband_consistency(self):
        from deepseeknav.tracker import LocalTracker, TrackPoint, TrajectorySnapshot
        s = _settings(search_vmax=0.25)     # production value = adapter floor
        tr = LocalTracker(s)
        pose = TimedPose(stamp_ns=100_000_000_000, x=0.0, y=0.0, yaw=0.0)
        pts = [TrackPoint(t_s=100.0 + 0.4 * (i + 1), x=0.25 * (i + 1),
                         y=0.0, yaw=0.0) for i in range(6)]
        snap = TrajectorySnapshot(episode=1, seq=1, capture_stamp_ns=100_000_000_000,
                                  received_mono=100.0, points=pts,
                                  body_waypoints=[(0.25 * (i + 1), 0.0, 0.0)
                                                  for i in range(6)])
        for i in range(40):
            out = tr.step(snap, pose, 100.0 + i * 0.05, remaining_m=1.5)
            # Go2 deadband: forward output is exactly 0 or >= min_step_v,
            # never a sub-deadband value the adapter would silently lift
            self.assertTrue(out.v == 0.0 or out.v >= s.min_step_v - 1e-9,
                            f"sub-deadband speed {out.v} leaked")
            self.assertLessEqual(out.v, s.v_max + 1e-9)

    def test_zero_speed_never_lifted(self):
        from deepseeknav.tracker import LocalTracker
        tr = LocalTracker(_settings())
        self.assertEqual(tr._apply_deadband(0.0, 0.0), (0.0, 0.0))
        v, _w = tr._apply_deadband(0.0, 0.6)
        self.assertEqual(v, 0.0)             # pure rotation keeps v exactly 0
        engine = NavEngine(_settings(), FakeAPI())
        engine.state = ("TASK_DONE", "")
        out = compute_tick(engine, 100.0, 1.0, True)
        self.assertEqual((out["v"], out["w"]), (0.0, 0.0))
        engine.arrived_latched = True
        out = compute_tick(engine, 100.0, 1.0, True)
        self.assertEqual((out["v"], out["w"]), (0.0, 0.0))
        self.assertEqual(out["reason"], "ARRIVED")

    def test_move_exploration_when_stalled_without_target(self):
        fast = FakeFast()
        clock = [100.0]
        engine = NavEngine(_settings(), FakeAPI(), clock=lambda: clock[0])
        engine.fast = fast
        t = 100.0

        def step(x):
            clock[0] = x
            asyncio.run(engine.poll_explore(x))

        engine.set_instruction("find the desk")
        step(t + 0.1)
        clock[0] = t + 0.2
        _sensors(engine, t + 0.2)
        step(t + 0.2)
        fast.stop = True
        step(t + 4.6)                      # expired chunk -> stop chunk applied
        self.assertEqual(fast.chunks, 2)
        step(t + 6.2)                      # idle >= 0.8s, path open -> MOVE
        self.assertEqual(engine.policy.mode, "MOVE")
        self.assertIsNotNone(engine._search_snap)
        self.assertEqual(engine._search_snap.phase, "search_move")
        self.assertEqual(fast.chunks, 2)   # sweep does not call the model
        clock[0] = t + 6.3
        _sensors(engine, t + 6.3)
        out = {"v": 0.0}
        for _ in range(12):                 # accel ramp reaches Go2 deadband
            out = compute_tick(engine, t + 6.3, 1.0, True)
        self.assertGreater(out["v"], 0.0)  # walk-and-observe step
        self.assertEqual(out["phase"], "search_move")

    def test_blocked_path_rotates_small_angle(self):
        fast = FakeFast()
        clock = [100.0]
        engine = NavEngine(_settings(), FakeAPI(), clock=lambda: clock[0])
        engine.fast = fast
        t = 100.0

        def step(x):
            clock[0] = x
            asyncio.run(engine.poll_explore(x))

        engine.set_instruction("find the desk")
        step(t + 0.1)
        clock[0] = t + 0.2
        _sensors(engine, t + 0.2)
        step(t + 0.2)
        fast.stop = True
        engine.last_depth_state = "STOP"   # blocked -> small-angle observation
        step(t + 4.6)                      # idle window starts on stalled chunk
        step(t + 6.2)
        self.assertEqual(engine.policy.mode, "ROTATE")
        self.assertIsNotNone(engine._search_snap)
        self.assertEqual(engine._search_snap.phase, "search_sweep")
        clock[0] = t + 6.3
        _sensors(engine, t + 6.3)
        out = compute_tick(engine, t + 6.3, 1.0, True)
        self.assertEqual(out["v"], 0.0)
        self.assertGreater(abs(out["w"]), 0.0)
        # Go2 deadband floors pure rotation; the 20 deg angle is the real bound
        self.assertLessEqual(abs(out["w"]), 0.45 + 1e-6)

    def test_move_speed_cap_and_chain_log(self):
        import tempfile
        fast = FakeFast()
        clock = [100.0]
        engine = NavEngine(_settings(), FakeAPI(), clock=lambda: clock[0])
        engine.fast = fast
        engine.chain_log_path = os.path.join(
            tempfile.gettempdir(), f"chain_test_{id(engine)}.jsonl")
        t = 100.0
        engine.set_instruction("find the desk")
        clock[0] = t + 0.1
        asyncio.run(engine.poll_explore(t + 0.1))
        clock[0] = t + 0.2
        _sensors(engine, t + 0.2)
        asyncio.run(engine.poll_explore(t + 0.2))
        fast.stop = True
        clock[0] = t + 4.6
        asyncio.run(engine.poll_explore(t + 4.6))
        clock[0] = t + 6.2
        asyncio.run(engine.poll_explore(t + 6.2))
        self.assertEqual(engine.policy.mode, "MOVE")
        clock[0] = t + 6.3
        _sensors(engine, t + 6.3)
        out = {"v": 0.0}
        for _ in range(12):
            out = compute_tick(engine, t + 6.3, 1.0, True)
        self.assertLessEqual(out["v"], 0.25 + 1e-6)   # deadband floor respected
        with open(engine.chain_log_path) as fh:
            kinds = {json.loads(l)["kind"] for l in fh}
        self.assertIn("chunk", kinds)
        self.assertIn("plan_ready", kinds)
        os.remove(engine.chain_log_path)

    def test_lightnav_down_is_fail_closed(self):
        engine = self._engine(FakeFast())
        t = 200.0
        engine.set_instruction("go to desk")
        asyncio.run(engine.poll_explore(t))       # plan first -> RUNNING
        engine.fast.connected = False
        _sensors(engine, t)
        out = compute_tick(engine, t, 1.0, True)
        self.assertEqual(out["reason"], "LIGHTNAV_DOWN")
        self.assertEqual(out["v"], 0.0)

    def test_door_skill_isolated_in_explore(self):
        engine = self._engine(FakeFast())
        self.assertFalse(engine._door_skill_active())
        self.assertIsNone(engine.door_sm)
        engine.set_instruction("go to desk")
        self.assertIsNone(engine.step_door(300.0))

    def test_chunk_error_triggers_replan(self):
        class BrokenFast(FakeFast):
            def request_chunk(self, mission_id, subtask_id, instruction, jpeg):
                self.chunks += 1
                return ChunkResult(ok=False, rows=[], error="boom",
                                   subtask_id=subtask_id)

        fast = BrokenFast()
        engine = self._engine(fast)
        t = 400.0
        engine.set_instruction("go to desk")
        asyncio.run(engine.poll_explore(t))
        self.assertEqual(engine.state[0], "RUNNING")
        _sensors(engine, t + 0.1)
        asyncio.run(engine.poll_explore(t + 0.1))
        self.assertEqual(engine.last_infer_result, "replan")
        self.assertEqual(engine.subtask_index, 0)


if __name__ == "__main__":
    unittest.main()
