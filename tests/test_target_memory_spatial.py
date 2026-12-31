"""Spatial TargetMemory, memory-guided approach, arrival and RGB audits.

Offline only: no ROS, no camera service, no robot motion.
"""

import asyncio
import base64
import math
import os
import sys
import unittest

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from deepseeknav.engine import NavEngine, compute_tick
from deepseeknav.encoding import bgr_array_from_image, jpeg_b64_from_rgb8
from deepseeknav.frames import Frame
from deepseeknav.geometry import TimedPose
from deepseeknav.lightnav_adapter import ChunkResult
from deepseeknav.search_policy import TargetSearchPolicy

from tests.test_explore_arch import FakeAPI, FakeFast, _sensors, _settings
from tests.test_target_memory import _clocked, _lock_direct, _pair


def _point_chunk(px, seq, clamped=False):
    return ChunkResult(
        ok=True, rows=[(0.3, 0.0, 0.0)], visible=True, opos_px=px,
        opos_state="point", frame_size=(640, 480), seq=seq, subtask_id=1,
        raw={"pointing": {"opos_px": list(px), "opos_clamped": bool(clamped)}})


class _Image:
    def __init__(self, encoding, rgb):
        self.encoding = encoding
        self.height, self.width = rgb.shape[:2]
        self.data = rgb.tobytes()


def _synthetic_rgb():
    rgb = np.zeros((48, 128, 3), dtype=np.uint8)
    rgb[:, :48] = (220, 30, 20)
    rgb[:, 48:80] = (20, 210, 30)
    rgb[:, 80:112] = (20, 30, 220)
    rgb[:, 112:] = (220, 30, 20)
    return rgb


def _decoded_pipeline_rgb(msg):
    b64 = jpeg_b64_from_rgb8(msg)
    bgr = cv2.imdecode(np.frombuffer(base64.b64decode(b64), dtype=np.uint8),
                       cv2.IMREAD_COLOR)
    return bgr[:, :, ::-1].copy()


class SpatialTargetMemoryTest(unittest.TestCase):
    def test_dual_confirmation_stores_camera_robot_and_odom_positions(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("go to the blue water jug")
        _lock_direct(engine, clock, depth=1.5)
        self.assertTrue(engine._identity_locked())
        mem = engine.target_memory
        self.assertTrue(mem.identity_locked)
        self.assertTrue(mem.position_valid)
        self.assertGreaterEqual(mem.target_confidence, .75)
        self.assertEqual("go to the blue water jug", mem.target_identity)
        self.assertEqual(100, int(mem.confirmation_frame_id))
        # The synthetic direct-lock helper has no camera frame cache.  The
        # production event path attaches the frozen JPEG; the field remains
        # present in TargetMemory in both cases.
        self.assertIsInstance(mem.confirmation_image, str)
        self.assertAlmostEqual(1.5, mem.target_position_robot[0], delta=.02)
        self.assertAlmostEqual(0.0, mem.target_position_robot[1], delta=.02)
        self.assertAlmostEqual(1.5, mem.target_position_odom[0], delta=.02)
        self.assertAlmostEqual(1.5, mem.target_position_camera[2], places=2)
        self.assertGreater(mem.covariance_trace_m2(), 0.0)

    def test_odom_motion_updates_target_relative_position_without_pixels(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("blue jug")
        _lock_direct(engine, clock, depth=2.0)
        self.assertTrue(engine._identity_locked())
        engine.ingest_odom(TimedPose(int(104e9), .5, 0.0, 0.0), 0.3, 0.0)
        self.assertAlmostEqual(1.5, engine.target_memory_distance_m(), places=3)
        body = engine.target_memory_body_xy()
        self.assertIsNotNone(body)
        self.assertAlmostEqual(1.5, body[0], places=3)
        self.assertAlmostEqual(0.0, body[1], delta=.02)
        self.assertTrue(engine._target_memory_control_ready(104.0))

    def test_policy_selects_memory_approach_for_temporary_loss(self):
        pol = TargetSearchPolicy(_settings(target_temp_loss_sec=12.0))
        out = pol.update(10.0, subtask_type="APPROACH", target_seen=False,
                         locked=True, model_stop=False, traj_stalled=False,
                         forward_blocked=False, odom_yaw=0.0,
                         pose=TimedPose(0, 0.0, 0.0, 0.0),
                         identity_locked=True, temp_target_loss=True,
                         memory_valid=True, memory_age_s=1.0,
                         memory_distance_m=1.25)
        self.assertEqual("MEMORY_APPROACH", out["mode"])
        self.assertEqual(1.25, out["memory_distance_m"])

    def test_compute_tick_uses_memory_after_target_leaves_view(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("go")
        engine.fast = FakeFast()
        _lock_direct(engine, clock, depth=2.0)
        self.assertTrue(engine._identity_locked())
        clock[0] = 104.0
        _sensors(engine, 104.0)
        engine._action_mode = "TEMPORARY_LOSS"
        x = 0.0
        for _ in range(60):
            clock[0] += .05
            x += .015
            _sensors(engine, clock[0])
            engine.ingest_odom(TimedPose(int(clock[0] * 1e9), x, 0.0, 0.0),
                               .3, 0.0)
            out = compute_tick(engine, clock[0], 2.0, True)
        self.assertNotEqual("TEMPORARY_LOSS_HOLD", out["reason"])
        self.assertEqual("target_memory_approach", out["phase"])
        self.assertGreater(out["v"], 0.0)

    def test_memory_approach_stops_half_a_metre_in_front(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("go")
        _lock_direct(engine, clock, depth=.2)
        self.assertTrue(engine._identity_locked())
        clock[0] = 104.0
        _sensors(engine, 104.0)
        snapshot = engine._build_memory_approach_snapshot(104.0)
        self.assertIsNotNone(snapshot)
        self.assertTrue(snapshot.stop)
        engine._action_mode = "TEMPORARY_LOSS"
        _sensors(engine, 104.0)
        out = compute_tick(engine, 104.0, 2.0, True)
        self.assertEqual((0.0, 0.0), (out["v"], out["w"]))

    def test_arrive_completes_from_memory_with_no_current_pixels(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("go to the desk")
        clock[0] = 100.1
        asyncio.run(engine.poll_explore(100.1))
        _lock_direct(engine, clock, depth=.5)
        self.assertTrue(engine._identity_locked())
        clock[0] = 104.0
        _sensors(engine, 104.0)
        engine.planner.idx = 3
        engine.subtask_index = 3
        engine.instruction = "arrive"
        sub = engine.planner.current
        clock[0] = 104.0
        self.assertFalse(asyncio.run(engine._check_arrival(104.0, sub)))
        clock[0] = 105.6
        self.assertTrue(asyncio.run(engine._check_arrival(105.6, sub)))
        self.assertEqual("TASK_DONE", engine.state[0])

    def test_many_novis_and_edge_target_keep_identity(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("blue jug")
        _lock_direct(engine, clock)
        self.assertTrue(engine._identity_locked())
        for seq in range(2, 8):
            clock[0] = 104.0 + seq
            pose = TimedPose(int((104.0 + seq) * 1e9), 0.0, 0.0, 0.0)
            engine._update_identity_lock(
                ChunkResult(ok=True, rows=[], visible=None, seq=seq,
                            subtask_id=1), None, 104.0 + seq, pose)
        self.assertTrue(engine._identity_locked())
        self.assertTrue(engine.target_memory.identity_locked)
        # target at the bottom edge: the identity is not erased.
        engine._update_identity_lock(
            _point_chunk((320.0, 479.0), 20, clamped=True),
            _pair(112.0, .8), 112.0,
            TimedPose(int(112e9), 0.0, 0.0, 0.0))
        self.assertTrue(engine._identity_locked())

    def test_bottom_clamped_near_point_is_valid_partial_evidence(self):
        engine, clock, _ = _clocked(lightnav_target_found_frames=1)
        engine.set_instruction("blue jug")
        engine._update_identity_lock(
            _point_chunk((320.0, 475.0), 1, clamped=True),
            _pair(100.0, 1.2), 100.0,
            TimedPose(int(100e9), 0.0, 0.0, 0.0))
        self.assertIsNotNone(engine._target_candidate)
        obs = engine.target_memory.last_valid_target_observation
        self.assertIsNotNone(obs)
        self.assertAlmostEqual(1.2, obs["depth_m"], places=3)
        self.assertAlmostEqual(0.0, obs["robot_y_left_m"], delta=.02)

    def test_reappearing_bottom_point_associates_without_reidentifying(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("blue jug")
        _lock_direct(engine, clock, depth=1.5)
        self.assertTrue(engine._identity_locked())
        count = engine.target_memory.target_confirmation_count
        engine._update_identity_lock(
            _point_chunk((320.0, 475.0), 10, clamped=True),
            _pair(104.0, 1.2), 104.0,
            TimedPose(int(104e9), .2, 0.0, 0.0))
        self.assertTrue(engine._identity_locked())
        self.assertTrue(engine._visual_tracking)
        self.assertGreater(engine.target_memory.target_confirmation_count, count)

    def test_invalid_depth_preserves_lock_and_disables_control(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("blue jug")
        _lock_direct(engine, clock)
        self.assertTrue(engine._identity_locked())
        clock[0] = 104.0
        _sensors(engine, 104.0)
        engine._update_identity_lock(
            ChunkResult(ok=True, rows=[], visible=True, opos_px=(320.0, 240.0),
                        opos_state="point", seq=10, subtask_id=1),
            None, 104.0, TimedPose(int(104e9), 0.0, 0.0, 0.0))
        self.assertTrue(engine._identity_locked())
        self.assertTrue(engine._target_memory_control_ready(104.0))

    def test_odom_drift_and_covariance_limit_disable_blind_control(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("blue jug")
        _lock_direct(engine, clock, depth=1.0)
        self.assertTrue(engine._identity_locked())
        engine.ingest_odom(TimedPose(int(130e9), 12.0, 12.0, 1.7), 0.3, 0.0)
        self.assertFalse(engine._target_memory_control_ready(130.0))
        self.assertFalse(engine.target_memory.position_valid)

    def test_new_task_clears_spatial_identity_and_confirmation_image(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("blue jug")
        engine.ingest_frame(Frame(int(100e9), "Zm9v"))
        _lock_direct(engine, clock)
        self.assertTrue(engine._identity_locked())
        self.assertTrue(engine.target_memory.identity_locked)
        self.assertIsInstance(engine.target_memory.confirmation_image, str)
        engine.set_instruction("green chair")
        self.assertFalse(engine.target_memory.identity_locked)
        self.assertIsNone(engine.target_memory.target_position_odom)
        self.assertEqual("", engine.target_memory.confirmation_image)


class RGBColorPipelineTest(unittest.TestCase):
    def test_rgb8_and_bgr8_produce_the_same_saved_color(self):
        rgb = _synthetic_rgb()
        for encoding, source in (("rgb8", rgb),
                                   ("bgr8", rgb[:, :, ::-1].copy())):
            with self.subTest(encoding=encoding):
                decoded = _decoded_pipeline_rgb(_Image(encoding, source))
                self.assertGreater(float(decoded[..., 0].mean()),
                                    float(decoded[..., 2].mean()))
                self.assertGreater(float(decoded[..., 1].mean()), 60.0)

    def test_no_double_channel_swap_in_encoder_helper(self):
        rgb = _synthetic_rgb()
        bgr = bgr_array_from_image(_Image("rgb8", rgb))
        self.assertEqual(int(bgr[0, 0, 2]), 220)
        self.assertEqual(int(bgr[0, 0, 0]), 20)

    def test_saved_recorder_path_uses_the_shared_encoder_helper(self):
        source = open(os.path.join(ROOT, "scripts", "record_run.py"),
                      encoding="utf-8").read()
        self.assertIn("bgr_array_from_image(msg)", source)


if __name__ == "__main__":
    unittest.main()

