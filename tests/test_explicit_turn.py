"""Offline regressions: explicit turns never translate or end on model stop."""
import asyncio
import json
import math
import unittest
from test_explore_arch import FakeAPI, FakeFast, _settings, _camera
from deepseeknav.engine import NavEngine, compute_tick
from deepseeknav.geometry import TimedPose
from deepseeknav.turn_control import MeasuredTurn, turn_angle_rad


class ExplicitTurnTest(unittest.TestCase):
    def make(self, kind="TURN_RIGHT", text="小角度右转"):
        self.clock = [100.0]
        payload = {"mission_id": "turn-test", "goal": "exit", "subtasks": [
            {"id": 1, "type": kind, "instruction": text},
            {"id": 2, "type": "EXPLORE", "instruction": "find open exit"}]}
        self.e = NavEngine(_settings(), FakeAPI(content=json.dumps(payload)),
                           clock=lambda: self.clock[0])
        self.e.fast = FakeFast()
        self.e.set_instruction("find exit")
        asyncio.run(self.e.poll_explore(100.0))
        self.e.fast.connected = True
        self.e._door_lidar_metrics = {"left_p10": 2.0, "right_p10": 2.0}
        self.e._maybe_queue_target_detection = lambda *args: None
        self.sensors(100.0, 0.0)
        return self.e

    def sensors(self, t, yaw):
        self.clock[0] = t
        self.e.ingest_door_sensors(t, lidar_valid=True)
        _camera(self.e, t)
        self.e.ingest_odom(TimedPose(int(t * 1e9), 0.0, 0.0, yaw), 0.0, 0.0)

    def test_right_turn_zero_translation_without_model_rows(self):
        e = self.make()
        out = compute_tick(e, 100.0, 1.0, True)
        self.assertEqual(out['v'], 0.0)
        self.assertLess(out['w'], 0.0)
        self.assertEqual(out['reason'], 'TURN_IN_PLACE')
        e.fast.stop = True
        asyncio.run(e.poll_explore(100.0))
        self.assertEqual(e.subtask_index, 0)
        self.assertEqual(e.fast.chunks, 0)

    def test_left_turn_and_dry_run(self):
        e = self.make('TURN_LEFT', '小角度左转')
        self.assertGreater(compute_tick(e, 100.0, 1.0, True)['w'], 0.0)
        out = compute_tick(e, 100.0, 1.0, False)
        self.assertEqual((out['v'], out['w']), (0.0, 0.0))

    def test_reached_angle_advances_once_and_clears_state(self):
        e = self.make()
        compute_tick(e, 100.0, 1.0, True)
        for i in range(1, 5):
            self.sensors(100.0 + i * .2, -math.radians(5 * i))
            out = compute_tick(e, self.clock[0], 1.0, True)
            self.assertEqual(out['v'], 0.0)
        self.assertEqual(out['w'], 0.0)
        asyncio.run(e.poll_explore(self.clock[0]))
        self.assertEqual(e.subtask_index, 1)
        self.assertEqual(e.planner.current.type, 'EXPLORE')
        self.assertIsNone(e._explicit_turn)
        self.assertIsNone(e.trajectories.current)

    def test_no_motion_cannot_complete_by_time(self):
        e = self.make()
        for i in range(20):
            self.sensors(100.0 + i * .1, 0.0)
            compute_tick(e, self.clock[0], 1.0, False)
            asyncio.run(e.poll_explore(self.clock[0]))
        self.assertEqual(e.subtask_index, 0)

    def test_stale_sensors_and_sweep_remain_blocking(self):
        e = self.make()
        self.assertEqual(compute_tick(e, 102.0, 1.0, True)['w'], 0.0)
        e.s = _settings(door_turn_sweep_require_evidence=True)
        e._door_lidar_metrics = None
        out = compute_tick(e, 100.0, 1.0, True)
        self.assertEqual(out['w'], 0.0)
        self.assertTrue(out['reason'].startswith('TURN_SWEEP_UNSAFE:'))

    def test_missing_and_expired_sweep_source_block_motion(self):
        e = self.make()
        e._door_lidar_valid = None
        out = compute_tick(e, 100.0, 1.0, True)
        self.assertEqual((out['v'], out['w']), (0.0, 0.0))
        self.assertIn('source_missing', out['reason'])
        e._door_lidar_valid = (90.0, True)
        out = compute_tick(e, 100.0, 1.0, True)
        self.assertEqual((out['v'], out['w']), (0.0, 0.0))
        self.assertIn('stale', out['reason'])

    def test_yaw_wrap_wrong_direction_and_jump(self):
        t = MeasuredTurn(1, math.radians(20), 1000000000, math.radians(179))
        t.update(1200000000, math.radians(-176))
        self.assertAlmostEqual(math.degrees(t.progress), 5.0)
        t.update(1400000000, math.radians(179))
        self.assertAlmostEqual(t.progress, 0.0)
        self.assertFalse(t.update(1600000000, 0.0))
        self.assertTrue(t.invalid)
        self.assertEqual(t.angular_velocity(.45), 0.0)

    def test_angle_contract(self):
        self.assertAlmostEqual(turn_angle_rad('右转90度'), math.pi / 2)
        self.assertAlmostEqual(turn_angle_rad('turn right 30 degrees'), math.pi / 6)
        self.assertAlmostEqual(turn_angle_rad('小角度右转'), math.radians(20))

if __name__ == '__main__':
    unittest.main()
