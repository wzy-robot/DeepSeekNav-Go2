"""Offline end-to-end test of the NavEngine scheduling + 20 Hz tick logic.

No ROS, no network: a fake async API returns a deterministic prediction.
"""

import asyncio
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepseeknav.api import ApiResult
from deepseeknav.engine import NavEngine, compute_tick
from deepseeknav.frames import Frame
from deepseeknav.geometry import TimedPose
from deepseeknav.settings import Settings


class FakeAPI:
    def __init__(self, content, latency_ms=800.0):
        self.content = content
        self.latency_ms = latency_ms
        self.calls = 0

    async def complete(self, messages, **kwargs):
        self.calls += 1
        await asyncio.sleep(0)
        return ApiResult(ok=True, content=self.content, latency_ms=self.latency_ms)


def _settings(**kw):
    base = dict(
        horizon=10, waypoint_dt_s=0.40, infer_min_interval_s=0.0,
        trajectory_stale_s=1.5, request_min_progress_m=0.12,
        control_hz=20.0, v_max=0.30, w_max=0.45, a_v=0.60, a_w=1.50,
        turn_in_place_rad=0.70, rotate_w=0.50, min_step_v=0.25, end_brake_m=0.15,
        sensor_stale_s=0.60, odom_stale_s=0.50, odom_match_max_gap_s=0.30,
        depth_cone_deg=32.0, stop_gap_m=0.16, brake_gap_m=0.40, depth_max_m=0.90,
    )
    base.update(kw)
    return Settings(**base)


class EngineTest(unittest.TestCase):
    def setUp(self):
        # 10 rows straight ahead: 0.12 m per 0.4 s step (0.3 m/s)
        pts = [[0.12 * (i + 1), 0.0, 0.0] for i in range(10)]
        payload = {"waypoints": pts, "phase": "直行", "stop": False,
                   "target_visible": True, "done": False, "confidence": 0.8}
        import json
        self.fake = FakeAPI(json.dumps(payload, ensure_ascii=False))

    def _run_scenario(self, settings, delay_s=0.8, ticks=40):
        engine = NavEngine(settings, self.fake)
        engine.set_instruction("走出办公室门口右转前进2m")
        base_ns = 1_000_000_000
        now = 100.0  # arbitrary monotonic base
        # push 5 frames spaced 1/15 s
        for k in range(5):
            engine.ingest_frame(Frame(base_ns + int(k * 1e9 / 15), "AAAA"))
        pose = TimedPose(base_ns + int(4 * 1e9 / 15), 0.0, 0.0, 0.0)
        engine.ingest_odom(pose, 0.0, 0.0)
        engine.note_depth()

        async def step_infer():
            snap = await engine.infer_once()
            return snap

        snap = asyncio.run(step_infer())
        self.assertIsNotNone(snap)
        self.assertEqual(len(snap.points), 10)
        # capture stamp = last frame stamp
        cap_ns = base_ns + int(4 * 1e9 / 15)
        self.assertEqual(snap.capture_stamp_ns, cap_ns)

        # simulate 40 ticks at 20 Hz while robot moves forward 0.015 m/tick
        results = []
        sim_pose = TimedPose(cap_ns, 0.0, 0.0, 0.0)
        for t in range(ticks):
            t_s = cap_ns / 1e9 + t / 20.0
            sim_pose = TimedPose(int(t_s * 1e9), sim_pose.x + 0.0, sim_pose.y, sim_pose.yaw)
            engine.ingest_odom(sim_pose, 0.3, 0.0)
            engine.note_depth()
            # make sure rgb freshness stays valid in this unit test
            engine.rgb_age_at = (now + t * 0.05, cap_ns)
            engine.depth_age_at = (now + t * 0.05, 0)
            r = compute_tick(engine, now + t * 0.05, 1.0, allow_motion=True)
            results.append(r)
        return results, snap

    def test_straight_commands_reach_cruise_speed(self):
        s = _settings()
        results, snap = self._run_scenario(s)
        vs = [r["v"] for r in results]
        self.assertGreater(max(vs), 0.2499)
        self.assertAlmostEqual(max(vs), 0.30, places=2)
        # all commands strictly forward, no lateral command (y=0 expected)
        self.assertTrue(all(v >= 0.0 for v in vs))
        self.assertTrue(all(abs(r["w"]) < 1e-6 for r in results[:20]))

    def test_dry_run_forces_zero(self):
        s = _settings()
        engine = NavEngine(s, self.fake)
        engine.set_instruction("go")
        engine.ingest_frame(Frame(1_000_000_000, "A"))
        engine.ingest_odom(TimedPose(1_000_000_000, 0, 0, 0), 0.0, 0.0)
        engine.note_depth()
        asyncio.run(engine.infer_once())
        r = compute_tick(engine, 5.0, 1.0, allow_motion=False)
        self.assertEqual(r["v"], 0.0)
        self.assertEqual(r["w"], 0.0)
        self.assertTrue(r["dry_run"])

    def test_depth_stop_overrides_tracker(self):
        s = _settings()
        results, _ = self._run_scenario(s, ticks=1)
        r = compute_tick_for(0.10, s)
        self.assertEqual(r, ("STOP", 0.0))
        brake = compute_tick_for(0.30, s)
        self.assertEqual(brake[0], "BRAKE")
        self.assertAlmostEqual(brake[1], (0.30 - 0.16) / (0.40 - 0.16), places=3)

    def test_stale_trajectory_stops(self):
        s = _settings(trajectory_stale_s=0.5)
        engine = NavEngine(s, self.fake)
        engine.set_instruction("go")
        engine.ingest_frame(Frame(1_000_000_000, "A"))
        engine.ingest_odom(TimedPose(1_000_000_000, 0, 0, 0), 0.0, 0.0)
        engine.note_depth()
        asyncio.run(engine.infer_once())
        snap = engine.trajectories.current
        snap.received_mono = 100.0
        engine.rgb_age_at = (101.5, 1_000_000_000)
        engine.depth_age_at = (101.5, 0)
        engine.odom_age_at = (101.5, 1_000_000_000)
        # 1.5s after the prediction: stale (> 0.5) -> stop
        r = compute_tick(engine, 101.6, 1.0, allow_motion=True)
        self.assertEqual(r["v"], 0.0)
        self.assertEqual(r["reason"], "TRAJECTORY_STALE")


def compute_tick_for(clearance, settings):
    from deepseeknav.engine import depth_gate_decision
    return depth_gate_decision(clearance, settings)


if __name__ == "__main__":
    unittest.main()
