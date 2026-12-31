"""Offline tests for height-aware blind approach and detection robustness.

Covers the two field problems seen on the TV-on-stand task:
  1. locked target lost mid-approach (memory expiry, replan wipe, clamp/loss);
  2. raised targets leaving the top of the frame metres away (blind distance,
     viewing stop distance, partial-top evidence, depth/bbox parsing).

No ROS, no camera service, no network and no robot motion.
"""

import asyncio
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from deepseeknav.engine import NavEngine
from deepseeknav.geometry import TimedPose
from deepseeknav.lightnav_adapter import ChunkResult
from deepseeknav.protocol import (
    build_target_detect_messages,
    parse_plan_payload,
    parse_target_detect_content,
)
from deepseeknav.target_memory import TargetMemory

from tests.test_explore_arch import FakeAPI, _camera, _sensors, _settings
from tests.test_target_memory import _clocked, _lock_direct, _pair


def _top_chunk(px, seq, clamped=True):
    return ChunkResult(
        ok=True, rows=[(0.3, 0.0, 0.0)], visible=True, opos_px=px,
        opos_state="point", frame_size=(640, 480), seq=seq, subtask_id=1,
        raw={"pointing": {"opos_px": list(px), "opos_clamped": bool(clamped)}})


def _plan(mid, goal, items):
    return parse_plan_payload({
        "mission_id": mid, "goal": goal,
        "subtasks": [{"id": i + 1, "type": t, "instruction": ins,
                      "success_condition": "ok"}
                     for i, (t, ins) in enumerate(items)]})


class HeightAwareTargetTest(unittest.TestCase):
    def test_high_target_gets_viewing_stop_distance(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("带我去电视显示器那")
        _lock_direct(engine, clock, point=(320.0, 100.0), depth=2.0)
        self.assertTrue(engine._target_is_high())
        self.assertAlmostEqual(0.25, engine._target_stop_distance())
        self.assertAlmostEqual(0.8, engine._target_arrive_radius())
        self.assertGreater(engine._target_blind_enter_distance_m(), 0.8)

    def test_low_target_keeps_original_stop(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("blue jug")
        _lock_direct(engine, clock, point=(320.0, 240.0), depth=1.5)
        self.assertFalse(engine._target_is_high())
        self.assertAlmostEqual(0.25, engine._target_stop_distance())
        self.assertAlmostEqual(0.8, engine._target_arrive_radius())

    def test_above_horizon_pixel_marks_high_target_despite_near_depth(self):
        # noisy near depth gives a low z, but the detection centre sits well
        # above the image centre (raised object)
        engine, clock, _ = _clocked()
        engine.set_instruction("tv")
        _lock_direct(engine, clock, point=(320.0, 80.0), depth=0.45)
        self.assertLess(engine._target_height_above_ground_m(), 0.75)
        self.assertTrue(engine._target_pixel_above_horizon())
        self.assertTrue(engine._target_is_high())
        self.assertAlmostEqual(0.25, engine._target_stop_distance())

    def test_floor_target_below_horizon_stays_low(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("jug")
        _lock_direct(engine, clock, point=(320.0, 300.0), depth=2.0)
        self.assertFalse(engine._target_pixel_above_horizon())
        self.assertFalse(engine._target_is_high())
        self.assertAlmostEqual(0.25, engine._target_stop_distance())

    def test_memory_snapshot_stops_at_high_viewing_distance(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("tv")
        _lock_direct(engine, clock, point=(320.0, 100.0), depth=2.5)
        clock[0] = 104.0
        _sensors(engine, 104.0)
        snap = engine._build_memory_approach_snapshot(104.0)
        self.assertIsNotNone(snap)
        self.assertFalse(snap.stop)
        self.assertAlmostEqual(2.25, snap.body_waypoints[-1][0], delta=0.15)
        # walked forward to about 0.22 m from the target: stop = 0.25 m
        clock[0] = 105.0
        _camera(engine, 105.0)
        engine.ingest_odom(TimedPose(int(105e9), 2.28, 0.0, 0.0), 0.3, 0.0)
        snap2 = engine._build_memory_approach_snapshot(105.0)
        self.assertIsNotNone(snap2)
        self.assertTrue(snap2.stop)

    def test_memory_survives_past_old_fixed_covariance_limit(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("tv")
        _lock_direct(engine, clock, point=(320.0, 100.0), depth=3.0)
        clock[0] = 140.0
        engine.ingest_odom(TimedPose(int(140e9), 0.0, 0.0, 0.0), 0.3, 0.0)
        engine._refresh_position_validity(140.0)
        trace = engine.target_memory.covariance_trace_m2()
        self.assertGreater(trace, 0.2)     # old fixed 1.0 m2 limit would fail
        self.assertTrue(engine.target_memory.position_valid)
        self.assertTrue(engine._target_memory_control_ready(140.0))
        # still bounded: far beyond the distance-scaled envelope expires
        clock[0] = 400.0
        engine._refresh_position_validity(400.0)
        self.assertFalse(engine.target_memory.position_valid)

    def test_high_target_arrives_from_memory_without_current_pixels(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("go to the tv")
        clock[0] = 100.1
        asyncio.run(engine.poll_explore(100.1))
        _lock_direct(engine, clock, point=(320.0, 40.0), depth=0.55)
        self.assertTrue(engine._identity_locked())
        self.assertTrue(engine._target_is_high())
        engine.planner.idx = 3
        engine.subtask_index = 3
        engine.instruction = "arrive"
        sub = engine.planner.current
        engine._visual_tracking = False
        engine._vis_lost_mono = 101.0
        clock[0] = 104.0
        _sensors(engine, 104.0)
        self.assertFalse(asyncio.run(engine._check_arrival(104.0, sub)))
        clock[0] = 105.6
        _sensors(engine, 105.6)
        self.assertTrue(asyncio.run(engine._check_arrival(105.6, sub)))
        self.assertEqual("TASK_DONE", engine.state[0])


    def test_approach_advances_to_arrive_from_memory_only(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("go to the tv")
        clock[0] = 100.1
        asyncio.run(engine.poll_explore(100.1))
        _lock_direct(engine, clock, point=(320.0, 40.0), depth=1.0)
        engine.planner.idx = 2
        engine.subtask_index = 2
        engine.instruction = engine.planner.current.instruction
        clock[0] = 104.0
        _sensors(engine, 104.0)
        self.assertEqual("APPROACH", engine.planner.current.type)
        chunk = ChunkResult(ok=True, rows=[], visible=False, opos_px=None,
                            opos_state="not_visible", seq=5, subtask_id=3)
        self.assertTrue(engine._try_complete_explore(chunk))
        self.assertEqual("ARRIVE", engine.planner.current.type)

    def test_low_stand_detection_does_not_downgrade_high_target(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("tv")
        _lock_direct(engine, clock, point=(320.0, 40.0), depth=1.0)
        self.assertTrue(engine._target_is_high())
        # a later observation whose centre lands on the low stand must not
        # turn the high-target viewing stop back into 0.5 m
        engine.target_memory.target_position_odom = (
            engine.target_memory.target_position_odom[0],
            engine.target_memory.target_position_odom[1], 0.3)
        engine._refresh_position_validity(104.0)
        self.assertTrue(engine._target_is_high())
        self.assertAlmostEqual(0.25, engine._target_stop_distance())


class PartialEvidenceTest(unittest.TestCase):
    def test_top_clamped_point_only_valid_after_identity_lock(self):
        # unlocked: clamped top point cannot create a new identity
        engine, clock, _ = _clocked(lightnav_target_found_frames=1)
        engine.set_instruction("tv")
        engine._update_identity_lock(
            _top_chunk((320.0, 3.0), 1), _pair(100.0, 2.0), 100.0,
            TimedPose(int(100e9), 0.0, 0.0, 0.0))
        self.assertFalse(engine._identity_locked())
        self.assertIsNone(engine._target_candidate)
        # locked high target: the target leaving the TOP edge is partial
        # evidence, not a visual loss
        engine2, clock2, _ = _clocked()
        engine2.set_instruction("tv")
        _lock_direct(engine2, clock2, point=(320.0, 100.0), depth=2.0)
        before = engine2.target_memory.target_confirmation_count
        clock2[0] = 105.0
        engine2._update_identity_lock(
            _top_chunk((321.0, 3.0), 2), _pair(105.0, 2.0), 105.0,
            TimedPose(int(105e9), 0.0, 0.0, 0.0))
        self.assertTrue(engine2._identity_locked())
        self.assertTrue(engine2._visual_tracking)
        self.assertGreater(engine2.target_memory.target_confirmation_count, before)
        self.assertEqual(
            "partial_top",
            engine2._target_point_reject_reason(_top_chunk((321.0, 3.0), 3), (321.0, 3.0)))

    def test_replan_keeps_locked_memory_when_plan_still_mentions_target(self):
        engine = NavEngine(_settings(), FakeAPI(), clock=lambda: 100.0)
        engine.set_instruction("带我去电视显示器那")
        old = SimpleNamespace(type="CONFIRM_TARGET",
                              instruction="确认目标身份为电视显示器并锁定位置")
        plan = _plan(engine.mission_id, "带我去电视显示器那", [
            ("EXPLORE", "沿可通行区域小步前进，小角度转向扫视寻找电视显示"),
            ("APPROACH", "保持目标在视野中心，朝最后看到的位置小步靠近")])
        async def replan(*args, **kwargs):
            return plan
        engine.planner = SimpleNamespace(current=old, results=[], replan=replan)
        mem = TargetMemory(identity_locked=True, target_identity="电视显示器")
        mem.original_instruction = "带我去电视显示器那"
        engine.target_memory = mem
        engine.locked_opos_px = (120.0, 200.0)
        engine._visual_tracking = True
        asyncio.run(engine._replan_after_error(100.0, None, "search_exhausted"))
        self.assertIs(engine.target_memory, mem)
        self.assertTrue(engine.target_memory.identity_locked)
        self.assertIsNone(engine.locked_opos_px)
        # a plan that switched to a different object does NOT keep memory
        door_plan = _plan(engine.mission_id, "go to the office door", [
            ("APPROACH", "Approach the office door")])
        self.assertFalse(NavEngine._plan_keeps_target(door_plan, mem))


class DepthAndParsingTest(unittest.TestCase):
    def test_depth_multiprobe_and_far_range(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("tv")
        engine._lock_frame = (640, 480)
        depth = np.zeros((480, 640), dtype=np.float32)
        depth[330:400, 240:400] = 6.0        # only lower bbox region has depth
        bbox = [240.0, 60.0, 400.0, 420.0]   # centre lies in the black screen hole
        self.assertIsNone(engine._sample_target_depth((320.0, 240.0), depth))
        got = engine._sample_target_depth((320.0, 240.0), depth, bbox=bbox)
        self.assertIsNotNone(got)
        self.assertAlmostEqual(6.0, got, places=3)

        # far-range spread: 0.4 m > old fixed 0.35 m, accepted by range scaling
        noisy = np.full((480, 640), 5.6, dtype=np.float32)
        noisy[:, 1::2] = 6.0
        far = engine._sample_target_depth((320.0, 240.0), noisy)
        self.assertIsNotNone(far)
        self.assertAlmostEqual(5.8, far, delta=0.21)

    def test_depth_prefers_closest_trusted_probe(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("tv")
        engine._lock_frame = (640, 480)
        depth = np.full((480, 640), np.nan, dtype=np.float32)
        depth[76:85, 316:325] = 5.7      # centre patch: background wall behind TV
        depth[100:140, 380:420] = 2.0    # lower bbox probe: actual TV bezel
        bbox = [160.0, 0.0, 640.0, 160.0]
        got = engine._sample_target_depth((320.0, 80.0), depth, bbox=bbox)
        self.assertAlmostEqual(2.0, got, places=2)

    def test_detection_parser_grid_small_values_and_overflow(self):
        small = ('{"event_id":"e1","frame_id":1,"decision":"DETECTED","confidence":0.95,'
                 '"target_identity":"television","center_px":[235,335],'
                 '"bbox_px":[175,280,300,420],"reason":"ok"}')
        parsed = parse_target_detect_content(
            small, expected_event_id="e1", expected_frame_id=1,
            image_width=640, image_height=480, normalized_grid=True)
        self.assertAlmostEqual(235 * 0.64, parsed["center_px"][0], places=3)
        self.assertAlmostEqual(335 * 0.48, parsed["center_px"][1], places=3)
        # unknown model grid: small values stay raw pixels (legacy inference)
        legacy = parse_target_detect_content(
            small, expected_event_id="e1", expected_frame_id=1,
            image_width=640, image_height=480)
        self.assertAlmostEqual(235.0, legacy["center_px"][0], places=3)

        # 1080 grid overflow is clamped to the frame (was a hard parse_error)
        over = ('{"event_id":"e1","frame_id":1,"decision":"DETECTED","confidence":0.95,'
                '"target_identity":"television","center_px":[960,120],'
                '"bbox_px":[880,0,1080,360],"reason":"ok"}')
        parsed2 = parse_target_detect_content(
            over, expected_event_id="e1", expected_frame_id=1,
            image_width=640, image_height=480, normalized_grid=True)
        self.assertAlmostEqual(640.0, parsed2["bbox_px"][2], places=3)
        self.assertAlmostEqual(0.0, parsed2["bbox_px"][1], places=3)

    def test_detection_parser_repairs_chinese_closing_quote(self):
        content = ('{"event_id":"e1","frame_id":1,"decision":"NOT_FOUND",'
                   '"confidence":0.0,"target_identity":"","center_px":[0,0],'
                   '"bbox_px":[0,0,0,0],"reason":"图像中未检测到电视。”}')
        parsed = parse_target_detect_content(
            content, expected_event_id="e1", expected_frame_id=1,
            image_width=640, image_height=480)
        self.assertEqual("NOT_FOUND", parsed["decision"])
        self.assertIn("未检测到电视", parsed["reason"])
        # quoted phrase inside a reason must keep working after repair
        inner = ('{"event_id":"e1","frame_id":1,"decision":"NOT_FOUND",'
                 '"confidence":0.0,"target_identity":"","center_px":[0,0],'
                 '"bbox_px":[0,0,0,0],"reason":"看到的“显示器”是电脑显示器”}')
        # first ” closes the value only in delimiter position; the inner “ ” stays
        parsed2 = extract_safe(inner)
        self.assertEqual("NOT_FOUND", parsed2["decision"])

    def test_detection_prompt_declares_grid_and_partial_visibility(self):
        msgs = build_target_detect_messages("e1", 1, "查找电视", "AAAA",
                                            normalized_grid=True)
        text = msgs[0]["content"] + msgs[1]["content"][1]["text"]
        self.assertIn("0..1000", text)
        self.assertIn("支架", text)
        self.assertIn("电视", text)


def extract_safe(content):
    from deepseeknav.protocol import extract_json_object
    return extract_json_object(content)


if __name__ == "__main__":
    unittest.main()
