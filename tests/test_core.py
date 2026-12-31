"""Offline unit tests for DeepSeekNav pure-python core (no numpy/ROS needed).

Run:  python tests/test_core.py     (Windows / NX system python)
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepseeknav.geometry import TimedPose, pose_at_stamp, project_body_to_odom
from deepseeknav.protocol import extract_json_object, parse_prediction
from deepseeknav.settings import Settings
from deepseeknav.tracker import LocalTracker, TrajectoryBuffer, needs_new_prediction
from deepseeknav.protocol import Prediction


def _pred(pts, phase="直行", stop=False, done=False):
    return Prediction(waypoints=pts, phase=phase, stop=stop, done=done)


class GeometryTest(unittest.TestCase):
    def test_pose_interpolation(self):
        h = [TimedPose(0, 0, 0, 0), TimedPose(1_000_000_000, 1.0, 0, 0)]
        p, gap = pose_at_stamp(h, 500_000_000, 0.6)
        self.assertAlmostEqual(p.x, 0.5)
        self.assertAlmostEqual(gap, 0.5)

    def test_project_body_to_odom(self):
        cap = TimedPose(0, 1.0, 2.0, 1.5707963267948966)  # facing +y
        out = project_body_to_odom([(1.0, 0.0, 0.0)], cap)
        self.assertAlmostEqual(out[0][0], 1.0)
        self.assertAlmostEqual(out[0][1], 3.0)


class ProtocolTest(unittest.TestCase):
    def test_extract_fenced_json(self):
        obj = extract_json_object('```json\n{"waypoints": [[0.1,0,0]]}\n```')
        self.assertEqual(obj["waypoints"], [[0.1, 0, 0]])

    def test_parse_clips_bad_row_and_keeps_batch_size(self):
        s = Settings(horizon=10, waypoint_dt_s=0.4, v_max=0.30)
        # 1.0 m in 0.4 s = 2.5 m/s -> must be clipped to 0.12 m step
        pred = parse_prediction(
            {"waypoints": [[1.0, 0.0, 0.0]], "stop": False, "confidence": 0.9}, s
        )
        # rows are kept as given (no padding with frozen duplicates): a batch
        # may carry 5..horizon rows
        self.assertEqual(len(pred.waypoints), 1)
        self.assertAlmostEqual(pred.waypoints[0][0], 0.30 * 0.4 * 1.25)
        self.assertGreater(pred.clipped, 0)
        # a 12-row answer is truncated to horizon (max 10 waypoints per batch)
        pred2 = parse_prediction(
            {"waypoints": [[0.12 * (i + 1), 0.0, 0.0] for i in range(12)]}, s
        )
        self.assertEqual(len(pred2.waypoints), 10)

    def test_parse_stop_zeroes_rows(self):
        s = Settings(horizon=10, waypoint_dt_s=0.4)
        pred = parse_prediction(
            {"waypoints": [[0.1, 0, 0], [0.2, 0, 0]], "stop": True}, s
        )
        self.assertTrue(pred.stop)
        self.assertEqual(pred.waypoints, [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)])


class TrackerTest(unittest.TestCase):
    def setUp(self):
        self.s = Settings(horizon=10, waypoint_dt_s=0.4, control_hz=20.0,
                          v_max=0.30, w_max=0.45, a_v=0.60, a_w=1.50,
                          lookahead_m=0.45, turn_in_place_rad=0.70,
                          rotate_w=0.50, min_step_v=0.25, end_brake_m=0.15,
                          trajectory_stale_s=1.5)

    def test_straight_cruise_reaches_vmax_after_accel(self):
        buf = TrajectoryBuffer(0.4, 10)
        cap = TimedPose(1_000_000_000, 0.0, 0.0, 0.0)
        pts = [(0.12 * (i + 1), 0.0, 0.0) for i in range(10)]
        snap = buf.update(_pred(pts), pts, cap, cap.stamp_ns, 1, received_mono=0.0)
        tr = LocalTracker(self.s)
        # at t = capture + 0.2s (before first row) and pose still at origin
        now_s = cap.stamp_ns / 1e9 + 0.2
        pose = TimedPose(cap.stamp_ns + int(0.2e9), 0.0, 0.0, 0.0)
        out = tr.step(snap, pose, now_s)
        # accel ramp below min_step_v -> send 0 (no sub-deadband jump)
        self.assertAlmostEqual(out.v, 0.0, places=3)
        # many ticks -> reaches deadband-boosted vmax
        for k in range(40):
            pose = TimedPose(cap.stamp_ns + int((0.2 + k * 0.05) * 1e9), 0.0, 0.0, 0.0)
            now_s = cap.stamp_ns / 1e9 + 0.2 + k * 0.05
            out = tr.step(snap, pose, now_s)
        self.assertGreater(out.v, 0.2499)
        self.assertAlmostEqual(out.v, 0.30, places=2)
        self.assertEqual(out.reason, "TRACK")

    def test_trajectory_exhausted_stops(self):
        buf = TrajectoryBuffer(0.4, 10)
        cap = TimedPose(1_000_000_000, 0.0, 0.0, 0.0)
        pts = [(0.1, 0.0, 0.0)]
        snap = buf.update(_pred(pts), pts, cap, cap.stamp_ns, 1, received_mono=0.0)
        tr = LocalTracker(self.s)
        # 2 s later: all rows are in the past
        now_s = cap.stamp_ns / 1e9 + 2.0
        pose = TimedPose(cap.stamp_ns + int(2e9), 0.8, 0.0, 0.0)
        out = tr.step(snap, pose, now_s)
        self.assertLess(out.v, 0.02)
        self.assertEqual(out.reason, "TRAJECTORY_EXHAUSTED")

    def test_rotate_in_place_uses_deadband_lift(self):
        buf = TrajectoryBuffer(0.4, 10)
        cap = TimedPose(1_000_000_000, 0.0, 0.0, 0.0)
        # target 90 deg left, 0.1 m ahead: yaw 1.57
        pts = [(0.05, 0.3, 1.57)] * 5
        snap = buf.update(_pred(pts), pts, cap, cap.stamp_ns, 1, received_mono=0.0)
        tr = LocalTracker(self.s)
        now_s = cap.stamp_ns / 1e9 + 0.3
        pose = TimedPose(cap.stamp_ns + int(0.3e9), 0.0, 0.0, 0.0)
        out = tr.step(snap, pose, now_s)
        # a_w*dt per tick = 0.075 then deadband lifts at crossing
        self.assertGreater(out.w, 0.0)
        self.assertEqual(out.v, 0.0)

    def test_needs_new_prediction(self):
        buf = TrajectoryBuffer(0.4, 3)
        cap = TimedPose(1_000_000_000, 0.0, 0.0, 0.0)
        pts = [(0.2, 0, 0), (0.4, 0, 0), (0.6, 0, 0)]
        snap = buf.update(_pred(pts), pts, cap, cap.stamp_ns, 1, received_mono=0.0)
        pose = TimedPose(cap.stamp_ns + int(0.5e9), 0.25, 0.0, 0.0)
        now_s = cap.stamp_ns / 1e9 + 0.5
        self.assertTrue(needs_new_prediction(snap, pose, now_s, 0.40))
        pose2 = TimedPose(cap.stamp_ns + int(0.2e9), 0.0, 0.0, 0.0)
        self.assertFalse(needs_new_prediction(snap, pose2, cap.stamp_ns / 1e9 + 0.2, 0.40))


if __name__ == "__main__":
    unittest.main()
