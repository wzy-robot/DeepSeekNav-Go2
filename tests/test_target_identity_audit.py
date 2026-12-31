"""Regression tests for frozen target frames, target-point quality and DeepSeek audits.

Offline only: no ROS, no LightNav service, no robot motion.
"""

import asyncio
import json
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from deepseeknav.api import ApiResult
from deepseeknav.engine import NavEngine
from deepseeknav.frames import Frame, FrameBuffer
from deepseeknav.geometry import TimedPose
from deepseeknav.lightnav_adapter import ChunkResult
from deepseeknav.protocol import parse_target_confirm_content
from deepseeknav.slow_brain_llm import LLMSlowBrain

from tests.test_explore_arch import (
    FakeAPI, FakeFast, _settings, _sensors,
)
from tests.test_target_memory import _clocked, _pair, _point_chunk


def _event_json(event_id, decision="CONFIRM_TARGET", frame_id=None,
                target_identity="蓝色大桶水"):
    payload = {
        "event_id": event_id,
        "decision": decision,
        "confidence": 0.9,
        "target_identity": target_identity,
        "reason": "图像证据支持该判断",
    }
    if frame_id is not None:
        payload["frame_id"] = int(frame_id)
    return json.dumps(payload, ensure_ascii=False)


class _RecordingAPI:
    def __init__(self, content="{}"):
        self.content = content
        self.calls = 0
        self.messages = []

    async def complete(self, messages, **kwargs):
        self.calls += 1
        self.messages.append(messages)
        return ApiResult(ok=True, content=self.content, latency_ms=12.0,
                         status=200, attempts=1)


class FrameCacheTest(unittest.TestCase):
    def test_exact_frame_is_retrievable_and_expires_from_cache(self):
        cache = FrameBuffer(history_frames=1, stride=1)
        first = Frame(100, "Zmlyc3Q=")
        cache.push(first)
        cache.push(Frame(110, "c2Vjb25k"))
        self.assertIs(first, cache.get(100))
        self.assertIsNone(cache.get(105))
        for stamp in range(120, 120 + 24):
            cache.push(Frame(stamp, "eA=="))
        self.assertIsNone(cache.get(100))


class FrozenTargetFrameTest(unittest.TestCase):
    def _engine_with_camera(self, stamp):
        engine = NavEngine(_settings(lightnav_target_found_frames=1), FakeAPI())
        engine.camera_intrinsics = (607.0, 323.0, 640)
        engine.set_instruction("blue water jug")
        engine.ingest_frame(Frame(int(stamp * 1e9), "c3RhbXA="))
        engine.ingest_depth(np.full((480, 640), 1.131, dtype=np.float32),
                            int(stamp * 1e9))
        engine.ingest_odom(TimedPose(int(stamp * 1e9), 0.0, 0.0, 0.0), .3, 0.0)
        return engine

    def test_candidate_keeps_source_frame_after_camera_advances(self):
        engine = self._engine_with_camera(100.0)
        engine._update_identity_lock(
            _point_chunk((320.0, 240.0), seq=1),
            _pair(100.0, 1.131), int(100.0 * 1e9),
            TimedPose(int(100.0 * 1e9), 0.0, 0.0, 0.0))
        first = engine._target_candidate_payload()
        self.assertEqual("c3RhbXA=", first.get("jpeg_b64"))
        self.assertEqual(int(100.0 * 1e9), int(first["frame_id"]))

        engine.ingest_frame(Frame(int(106.0 * 1e9), "bmV3"))
        second = engine._target_candidate_payload()
        self.assertEqual("c3RhbXA=", second.get("jpeg_b64"))
        self.assertEqual(int(100.0 * 1e9), int(second["frame_id"]))

    def test_two_candidates_do_not_share_frames(self):
        engine = self._engine_with_camera(100.0)
        engine._update_identity_lock(
            _point_chunk((320.0, 240.0), seq=1),
            _pair(100.0, 1.131), int(100.0 * 1e9),
            TimedPose(int(100.0 * 1e9), 0.0, 0.0, 0.0))
        first = engine._target_candidate_payload()
        engine.ingest_frame(Frame(int(110.0 * 1e9), "c2Vjb25k"))
        engine.ingest_depth(np.full((480, 640), 1.200, dtype=np.float32),
                            int(110.0 * 1e9))
        engine.ingest_odom(TimedPose(int(110.0 * 1e9), 0.1, 0.0, 0.0), .3, 0.0)
        engine._update_identity_lock(
            _point_chunk((325.0, 242.0), seq=2),
            _pair(110.0, 1.200), int(110.0 * 1e9),
            TimedPose(int(110.0 * 1e9), 0.1, 0.0, 0.0))
        second = engine._target_candidate_payload()
        self.assertEqual("c3RhbXA=", first.get("jpeg_b64"))
        self.assertEqual("c2Vjb25k", second.get("jpeg_b64"))
        self.assertNotEqual(int(first["frame_id"]), int(second["frame_id"]))


class TargetPointQualityTest(unittest.TestCase):
    def _chain(self, path, **kw):
        engine, clock, _ = _clocked(**kw)
        engine.chain_log_path = os.path.join(path, "chain.jsonl")
        engine.set_instruction("blue jug")
        return engine, clock

    def _events(self, path):
        out = []
        with open(os.path.join(path, "chain.jsonl"), encoding="utf-8") as fh:
            for line in fh:
                out.append(json.loads(line))
        return out

    def test_clamped_edge_and_not_visible_are_not_identity_evidence(self):
        with tempfile.TemporaryDirectory() as path:
            for label, chunk_kwargs, expected in (
                ("clamped", {"clamped": True}, "clamped"),
                ("edge", {}, "edge"),
                ("not_visible", {}, "not_visible"),
            ):
                with self.subTest(case=label):
                    engine, _ = self._chain(
                        path,
                        lightnav_target_found_frames=1,
                        target_edge_margin_px=12.0)
                    point = (5.0, 240.0) if label == "edge" else (320.0, 240.0)
                    chunk = _point_chunk(point, 1, **chunk_kwargs)
                    if label == "not_visible":
                        chunk.visible = False
                    engine._update_identity_lock(
                        chunk, _pair(100.0, 1.131), 100.0,
                        TimedPose(int(100e9), 0.0, 0.0, 0.0))
                    self.assertIsNone(engine._target_candidate)
                    self.assertEqual(0, engine._lock_streak)
                    self.assertFalse(engine._identity_locked())
                    reject = [x for x in self._events(path)
                              if x.get("kind") == "target_point_rejected"]
                    self.assertTrue(reject)
                    self.assertEqual(expected, reject[-1]["reason"])
                    self.assertFalse(reject[-1]["point_valid"])

    def test_normal_points_create_candidate_and_visible_true_alone_does_not_lock(self):
        engine, _ = self._chain(
            tempfile.TemporaryDirectory().name,
            lightnav_target_found_frames=1)
        chunk = _point_chunk((320.0, 240.0), 1)
        chunk.visible = True
        engine._update_identity_lock(
            chunk, _pair(100.0, 1.131), 100.0,
            TimedPose(int(100e9), 0.0, 0.0, 0.0))
        self.assertIsNotNone(engine._target_candidate)
        self.assertFalse(engine._identity_locked())


class DeepSeekTargetConfirmationAuditTest(unittest.TestCase):
    def _brain(self, api, path, event_type="TARGET_CANDIDATE"):
        brain = LLMSlowBrain(api, _settings(), llm_log_path=path)
        brain.task_instruction = "带我去当前办公室内的蓝色大桶水面前半米停下"
        brain.plan = None
        return brain

    def _call(self, brain, event_id, frame_id, content):
        api = _RecordingAPI(content)
        brain.api = api
        return asyncio.run(brain.confirm_target_event(
            event_id, "TARGET_CANDIDATE",
            "带我去当前办公室内的蓝色大桶水面前半米停下",
            {"state": "RUNNING", "subtask_type": "EXPLORE"},
            {"frame_id": frame_id, "rgb_stamp_ns": frame_id,
             "opos_px": [451.52, 285.84], "depth_m": 1.131},
            {"identity_locked": False}, "Zm9v"))

    def test_confirm_target_locks_and_audit_records_image_and_raw_response(self):
        with tempfile.TemporaryDirectory() as path:
            log = os.path.join(path, "llm_io.jsonl")
            frame_id = int(100.0 * 1e9)
            event_id = "m-test:TARGET_CANDIDATE:1:aaaa"
            brain = self._brain(_RecordingAPI(), log)
            result = self._call(
                brain, event_id, frame_id,
                _event_json(event_id, frame_id=frame_id))
            self.assertEqual("CONFIRM_TARGET", result["decision"])
            records = [json.loads(x) for x in open(log, encoding="utf-8")]
            self.assertEqual(1, len(records))
            record = records[0]
            self.assertTrue(record["request_sent"])
            self.assertTrue(record["image_attached"])
            self.assertEqual(frame_id, int(record["frame_id"]))
            self.assertEqual(frame_id, int(record["rgb_stamp_ns"]))
            self.assertIn("content", record["raw_response"])
            self.assertEqual("CONFIRM_TARGET", record["parsed_decision"])
            self.assertTrue(record["identity_locked"])
            self.assertNotIn("api_key", json.dumps(record).lower())
            messages = brain.api.messages[-1]
            content = messages[1]["content"]
            self.assertTrue(any(p.get("type") == "image_url" for p in content))
            text = " ".join(p.get("text", "") for p in content
                            if p.get("type") == "text")
            self.assertIn("带我去当前办公室内的蓝色大桶水面前半米停下", text)
            self.assertIn(str(frame_id), text)

    def test_reject_invalid_json_and_timeout_never_lock(self):
        event_id = "m-test:TARGET_CANDIDATE:2:bbbb"
        cases = {
            "reject": _event_json(event_id, decision="REJECT"),
            "invalid": "not json",
            "timeout": None,
        }
        for label, content in cases.items():
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as path:
                    log = os.path.join(path, "llm_io.jsonl")
                    brain = self._brain(_RecordingAPI(), log)
                    api = _RecordingAPI(content)
                    if label == "timeout":
                        async def fail(*args, **kwargs):
                            return ApiResult(ok=False, error="socket timeout",
                                              status=0, latency_ms=1.0)
                        api.complete = fail
                    brain.api = api
                    result = asyncio.run(brain.confirm_target_event(
                        event_id, "TARGET_CANDIDATE", "goal",
                        {"state": "RUNNING"},
                        {"frame_id": 100, "rgb_stamp_ns": 100},
                        {}, "Zm9v"))
                    self.assertNotEqual("CONFIRM_TARGET", result["decision"])
                    record = json.loads(open(log, encoding="utf-8").read())
                    self.assertFalse(record["identity_locked"])

    def test_parser_rejects_stale_event_mission_and_frame(self):
        event_id = "m-current:TARGET_CANDIDATE:3:cccc"
        payload = json.loads(_event_json(event_id, frame_id=200))
        payload["event_id"] = "m-old:TARGET_CANDIDATE:1:dddd"
        with self.assertRaises(ValueError):
            parse_target_confirm_content(json.dumps(payload),
                                        expected_event_id=event_id)
        payload = json.loads(_event_json(event_id, frame_id=200))
        with self.assertRaises(ValueError):
            parse_target_confirm_content(json.dumps(payload),
                                        expected_event_id=event_id,
                                        expected_mission_id="m-current",
                                        expected_frame_id=100)
        payload = json.loads(_event_json(event_id))
        payload.pop("event_id")
        with self.assertRaises(ValueError):
            parse_target_confirm_content(json.dumps(payload),
                                        expected_event_id=event_id)


class ExploreConfirmationAuditTest(unittest.TestCase):
    def test_event_payload_contains_frozen_frame_in_llm_log(self):
        with tempfile.TemporaryDirectory() as path:
            log = os.path.join(path, "llm_io.jsonl")
            clock = [100.0]
            api = FakeAPI()
            fast = FakeFast()
            engine = NavEngine(_settings(lightnav_target_found_frames=1), api,
                               clock=lambda: clock[0])
            engine.planner.llm_log_path = log
            engine.fast = fast
            engine.camera_intrinsics = (607.0, 323.0, 640)
            engine.set_instruction("go to the blue water jug")
            clock[0] = 100.1
            asyncio.run(engine.poll_explore(100.1))
            _sensors(engine, 100.2)
            clock[0] = 100.2
            asyncio.run(engine.poll_explore(100.2))
            fast.show_opos = True
            fast.target_streak = 1
            fast.visible = True
            _sensors(engine, 104.6)
            clock[0] = 104.6
            asyncio.run(engine.poll_explore(104.6))
            frame_id = int(104.6 * 1e9)
            _sensors(engine, 106.0)
            clock[0] = 106.0
            asyncio.run(engine.poll_explore(106.0))
            self.assertTrue(engine._identity_locked())
            records = [json.loads(x) for x in open(log, encoding="utf-8")]
            target = [x for x in records
                      if x.get("event_type") == "TARGET_CANDIDATE"]
            self.assertEqual(1, len(target))
            self.assertTrue(target[0]["image_attached"])
            self.assertEqual(frame_id, int(target[0]["frame_id"]))
            self.assertIn("event_id", target[0]["raw_response"]["content"])


if __name__ == "__main__":
    unittest.main()
