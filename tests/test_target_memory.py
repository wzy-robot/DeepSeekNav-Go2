"""Target Memory Lock, TEMPORARY_LOSS and event-driven slow-brain tests.

Offline only: no ROS, no LightNav, no network and no robot motion.
"""

import asyncio
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepseeknav.engine import NavEngine, compute_tick
from deepseeknav.geometry import TimedPose
from deepseeknav.lightnav_adapter import ChunkResult
from deepseeknav.search_policy import TargetSearchPolicy
from deepseeknav.settings import Settings

from tests.test_explore_arch import FakeAPI, FakeFast, _settings, _sensors


def _clocked(settings=None, **kw):
    base = _settings(**kw)
    clock = [100.0]
    api = FakeAPI()
    engine = NavEngine(base, api, clock=lambda: clock[0])
    engine.camera_intrinsics = (607.0, 323.0, 640)
    engine._clock_ref = clock
    engine._api_ref = api
    return engine, clock, api


def _pair(stamp, depth=0.5):
    return (int(stamp * 1e9), int(stamp * 1e9), 0.0,
            np.full((480, 640), depth, dtype=np.float32))


def _point_chunk(px=(320.0, 240.0), seq=1, clamped=False):
    return ChunkResult(
        ok=True, rows=[(0.3, 0.0, 0.0)], dt_model_s=0.1, stop=False,
        visible=True, opos_px=px, opos_state="point", frame_size=(640, 480),
        seq=seq, subtask_id=1,
        raw={"pointing": {"opos_px": list(px), "opos_clamped": bool(clamped)}})


def _lock_direct(engine, clock, point=(320.0, 240.0), depth=0.5, seq=1):
    clock[0] = 100.0
    pose = TimedPose(int(100.0 * 1e9), 0.0, 0.0, 0.0)
    engine._last_chunk_capture_pose = pose
    engine._update_identity_lock(_point_chunk(point, seq), _pair(100.0, depth),
                                  100.0, pose)
    assert engine._establish_target_memory_from_candidate()
    engine.state = ("RUNNING", "")
    engine.instruction = engine.instruction or "approach target"


class FrozenCandidateFrameTest(unittest.TestCase):
    def test_target_candicate_uses_frozen_frame_id(self):
        class CapturingAPI(FakeAPI):
            def __init__(self):
                super().__init__()
                self.seen = []

            async def complete(self, messages, **kwargs):
                text = ""
                if messages and isinstance(messages[-1], dict):
                    for part in messages[-1].get("content", []):
                        if part.get("type") == "text":
                            text += part.get("text", "")
                self.seen.append(text)
                return await super().complete(messages, **kwargs)

        clock = [100.0]
        api = CapturingAPI()
        fast = FakeFast()
        engine = NavEngine(_settings(lightnav_target_found_frames=1), api,
                           clock=lambda: clock[0])
        engine.fast = fast
        engine.camera_intrinsics = (607.0, 323.0, 640)
        engine.set_instruction("blue jug")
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
        self.assertEqual(frame_id, int(engine._target_candidate["frame_id"]))

        # A new camera frame arrives before the event is dispatched.  The API
        # payload must still name the frozen candidate frame.
        _sensors(engine, 106.0)
        clock[0] = 106.0
        asyncio.run(engine.poll_explore(106.0))
        self.assertTrue(any(f'"frame_id": {frame_id}' in x for x in api.seen))
        self.assertFalse(any(f'"frame_id": {int(106.0 * 1e9)}' in x for x in api.seen))


class TargetMemoryPolicyTest(unittest.TestCase):
    def test_event_confirm_creates_memory_and_approach(self):
        clock = [100.0]
        api = FakeAPI()
        fast = FakeFast()
        engine = NavEngine(_settings(lightnav_target_found_frames=1,
                                      arrive_radius_m=0.1),
                            api, clock=lambda: clock[0])
        engine.fast = fast
        engine.camera_intrinsics = (607.0, 323.0, 640)

        def step(t):
            clock[0] = t
            asyncio.run(engine.poll_explore(t))

        engine.set_instruction("go to the blue water jug")
        step(100.1)
        _sensors(engine, 100.2)
        step(100.2)
        fast.show_opos = True
        fast.target_streak = 1
        fast.visible = True
        _sensors(engine, 104.6)
        step(104.6)
        self.assertIsNotNone(engine._target_candidate)
        self.assertFalse(engine._identity_locked())
        events = [e for e in engine._slow_events if e.event_type == "TARGET_CANDIDATE"]
        self.assertEqual(1, len(events))
        self.assertEqual("PENDING", events[0].status)

        _sensors(engine, 108.8)
        step(108.8)
        self.assertTrue(engine._identity_locked())
        self.assertEqual(2, engine.subtask_index)
        self.assertEqual("APPROACH", engine.planner.current.type)
        calls = [x["event_type"] for x in engine._slow_event_audit]
        self.assertIn("TASK_PLAN", calls)
        self.assertIn("TARGET_CANDIDATE", calls)

    def test_normal_approach_makes_no_extra_slow_brain_calls(self):
        clock = [100.0]
        api = FakeAPI()
        fast = FakeFast()
        engine = NavEngine(_settings(lightnav_target_found_frames=1), api,
                           clock=lambda: clock[0])
        engine.fast = fast
        engine.camera_intrinsics = (607.0, 323.0, 640)
        engine.set_instruction("go")
        clock[0] = 100.1
        asyncio.run(engine.poll_explore(100.1))
        _sensors(engine, 100.2)
        clock[0] = 100.2
        asyncio.run(engine.poll_explore(100.2))
        fast.show_opos = True
        fast.target_streak = 1
        fast.visible = True
        for t in (104.6, 108.8):
            _sensors(engine, t)
            clock[0] = t
            asyncio.run(engine.poll_explore(t))
        self.assertTrue(engine._identity_locked())
        calls = len(engine._slow_event_audit)
        for t in (112.0, 115.0, 118.0):
            _sensors(engine, t)
            clock[0] = t
            asyncio.run(engine.poll_explore(t))
        self.assertEqual(calls, len(engine._slow_event_audit))

    def test_single_novis_preserves_identity_and_uses_temporary_loss(self):
        engine, clock, _ = _clocked(target_temp_loss_sec=12.0)
        engine.set_instruction("blue jug")
        _lock_direct(engine, clock)
        clock[0] = 104.0
        chunk = ChunkResult(ok=True, rows=[], visible=None, seq=2, subtask_id=1)
        engine._update_identity_lock(chunk, None, 104.0,
                                      TimedPose(int(104e9), 0.0, 0.0, 0.0))
        self.assertTrue(engine._identity_locked())
        self.assertFalse(engine._visual_tracking)
        self.assertEqual("TEMPORARY_LOSS", engine._target_visibility(104.0))
        pol = TargetSearchPolicy(_settings(target_temp_loss_sec=12.0))
        out = pol.update(104.0, subtask_type="APPROACH", target_seen=False,
                         locked=True, model_stop=False, traj_stalled=False,
                         forward_blocked=False, odom_yaw=0.0,
                         pose=TimedPose(0, 0.0, 0.0, 0.0),
                         identity_locked=True, temp_target_loss=True)
        self.assertEqual("TEMPORARY_LOSS", out["mode"])

    def test_motion_compensated_point_association_keeps_identity(self):
        engine, clock, _ = _clocked(target_assoc_base_px=40.0,
                                     target_assoc_motion_gain=0.75,
                                     target_assoc_max_px=180.0)
        engine.set_instruction("blue jug")
        _lock_direct(engine, clock)
        obs = engine.target_memory.last_valid_target_observation
        self.assertIsNotNone(obs)
        obs.update({"world_x": 1.0, "world_y": 0.0, "world_z": 0.35})
        clock[0] = 104.0
        pose = TimedPose(int(104e9), 0.0, 0.0, 0.2)
        # The projection moves far more than 40px because the robot yawed.
        # The association tolerance includes that predicted motion.
        engine._update_identity_lock(_point_chunk((500.0, 240.0), 2), _pair(104.0),
                                      104.0, pose)
        self.assertTrue(engine._identity_locked())
        self.assertTrue(engine._visual_tracking)
        self.assertEqual("TRACKING", engine._target_visibility(104.0))

    def test_edge_clamped_point_cannot_create_memory(self):
        engine, clock, _ = _clocked(lightnav_target_found_frames=1)
        engine.set_instruction("blue jug")
        clock[0] = 100.0
        engine._update_identity_lock(
            _point_chunk((20.0, 240.0), 1, clamped=True), _pair(100.0), 100.0,
            TimedPose(int(100e9), 0.0, 0.0, 0.0))
        self.assertIsNone(engine._target_candidate)
        self.assertEqual(0, engine._lock_streak)
        self.assertFalse(engine._identity_locked())

        _lock_direct(engine, clock, seq=2)
        # A duplicate sequence id is inert, including a clamped point.
        memory = engine._target_memory_status()
        clock[0] = 104.0
        engine._update_identity_lock(
            _point_chunk((320.0, 470.0), 2, clamped=True), _pair(104.0), 104.0,
            TimedPose(int(104e9), 0.0, 0.0, 0.0))
        self.assertTrue(engine._identity_locked())
        self.assertEqual(memory, engine._target_memory_status())

    def test_temporary_loss_at_stopping_distance_is_zero_velocity(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("go")
        engine.fast = FakeFast()
        _lock_direct(engine, clock)
        engine.state = ("RUNNING", "")
        engine._action_mode = "TEMPORARY_LOSS"
        clock[0] = 104.0
        _sensors(engine, 104.0)
        out = compute_tick(engine, 104.0, 1.0, True)
        self.assertNotEqual("TEMPORARY_LOSS_HOLD", out["reason"])
        self.assertEqual((0.0, 0.0), (out["v"], out["w"]))

    def test_reacquisition_resumes_normal_policy(self):
        pol = TargetSearchPolicy(_settings(target_temp_loss_sec=12.0))
        pose = TimedPose(0, 0.0, 0.0, 0.0)
        first = pol.update(0.0, subtask_type="APPROACH", target_seen=False,
                           locked=True, model_stop=False, traj_stalled=False,
                           forward_blocked=False, odom_yaw=0.0, pose=pose,
                           identity_locked=True, temp_target_loss=True)
        self.assertEqual("TEMPORARY_LOSS", first["mode"])
        second = pol.update(1.0, subtask_type="APPROACH", target_seen=True,
                            locked=True, model_stop=False, traj_stalled=False,
                            forward_blocked=False, odom_yaw=0.0, pose=pose,
                            identity_locked=True, temp_target_loss=False)
        self.assertEqual("NORMAL", second["mode"])

    def test_continuous_recovery_failure_latches_exhausted(self):
        pol = TargetSearchPolicy(_settings(target_temp_loss_sec=0.1,
                                            target_recovery_max_cycles=1,
                                            search_action_timeout_s=0.1))
        pose = TimedPose(0, 0.0, 0.0, 0.0)
        kwargs = dict(subtask_type="APPROACH", target_seen=False, locked=True,
                      model_stop=False, traj_stalled=False, forward_blocked=False,
                      odom_yaw=0.0, pose=pose, identity_locked=True,
                      temp_target_loss=True)
        self.assertEqual("TEMPORARY_LOSS", pol.update(0.0, **kwargs)["mode"])
        second = pol.update(0.2, **kwargs)
        self.assertEqual("ROTATE", second["mode"])
        self.assertTrue(second.get("recovery_required"))
        self.assertTrue(pol.update(0.31, **kwargs).get("exhausted"))

    def test_new_task_clears_target_memory(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("blue jug")
        _lock_direct(engine, clock)
        self.assertTrue(engine._identity_locked())
        engine.set_instruction("green chair")
        self.assertFalse(engine._identity_locked())
        self.assertIsNone(engine._target_candidate)

    def test_event_queue_is_deduplicated(self):
        engine, _, _ = _clocked()
        self.assertIsNotNone(engine._queue_slow_event(
            "TARGET_CANDIDATE", {}, "target_candidate"))
        self.assertIsNone(engine._queue_slow_event(
            "TARGET_CANDIDATE", {}, "target_candidate"))
        self.assertEqual(1, len(engine._slow_events))

    def test_arrived_and_dry_run_keep_temporary_loss_safe(self):
        engine, clock, _ = _clocked()
        engine.set_instruction("go")
        _lock_direct(engine, clock)
        _sensors(engine, 104.0)
        engine.state = ("TASK_DONE", "")
        engine.arrived_latched = True
        engine._action_mode = "TEMPORARY_LOSS"
        out = compute_tick(engine, 104.0, 1.0, True)
        self.assertEqual("ARRIVED", out["reason"])
        self.assertEqual((0.0, 0.0), (out["v"], out["w"]))
        engine.arrived_latched = False
        engine.state = ("RUNNING", "")
        out = compute_tick(engine, 104.0, 1.0, False)
        self.assertTrue(out["dry_run"])
        self.assertEqual((0.0, 0.0), (out["v"], out["w"]))


if __name__ == "__main__":
    unittest.main()
