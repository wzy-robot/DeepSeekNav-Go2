from dataclasses import replace
import asyncio
import json
import unittest
from deepseeknav.api import ApiResult
from deepseeknav.door import DoorObservation
from deepseeknav.engine import NavEngine, compute_tick
from deepseeknav.frames import Frame
from deepseeknav.geometry import TimedPose
from deepseeknav.settings import Settings


class VisualDoorTest(unittest.TestCase):
    async def complete(self, messages):
        return ApiResult(ok=True, content=json.dumps(dict(
            waypoints=[[0.1, -0.15, -0.3]] * 5, target_visible=True,
            door_center_x=self.center, done=True, stop=False)), latency_ms=1)

    def setUp(self):
        self.now = 10.
        self.engine = NavEngine(Settings(door_enabled=True), self, clock=lambda: self.now)
        self.engine.set_instruction("出办公室门，右拐，进入门口有箱子的那个房间内")
        self.front = DoorObservation((2, .5), (2, -.5), 1.)
        self.right = DoorObservation((1.528, -1.021), (1.799, -1.723), .752)
        self.tick(self.right)

    def tick(self, obs):
        e = self.engine
        self.now += .1
        stamp = int(self.now * 1e9)
        e.ingest_odom(TimedPose(stamp, .196, .526, -.105), 0., 0.)
        e.ingest_frame(Frame(stamp, "AAAA"))
        e.note_depth()
        obs = replace(obs, stamp_s=self.now)
        e.ingest_door_sensors(self.now, [obs], depth_valid=True, lidar_valid=True)
        return compute_tick(e, self.now, 2., True)

    def wait(self, obs):
        for _ in range(4):
            out = self.tick(obs)
            self.assertEqual((out["v"], out["w"]), (0., 0.))
            self.assertIsNone(self.engine.door_sm.tracker.track)

    def test_requires_visual_match(self):
        self.wait(self.right)
        self.center = .64
        asyncio.run(self.engine.infer_once())
        self.wait(self.right)
        self.assertEqual(self.engine.subtask_index, 0)
        for _ in range(3):
            self.tick(self.front)
        # Visual-match evidence completes the find subtask; the approach stage
        # maps to NAV by design (plan_skill_for: manual door rules apply only
        # to exit/enter kinds), so PASS_DOOR is not expected at this point.
        self.assertEqual(self.engine.slow.idx, 1)
        self.assertEqual(self.engine.current_skill, "NAV")

    def test_sparse_matching_after_slow_reply(self):
        self.center = .64
        self.now += 32
        self.tick(self.right)
        asyncio.run(self.engine.infer_once())
        for _ in range(3):
            self.now += 1.15
            self.tick(self.front)
        # Same mapping as test_requires_visual_match: find -> approach(NAV).
        self.assertEqual(self.engine.slow.idx, 1)
        self.assertEqual(self.engine.current_skill, "NAV")

    def test_one_frame_cannot_supply_three_hits(self):
        self.center = .64
        asyncio.run(self.engine.infer_once())
        sm = self.engine.door_sm
        obs = replace(self.front, stamp_s=self.now)
        sm.update(self.now, self.engine.odom_pose, observations=[obs]*3,
                  expected_bearing_rad=-.2)
        self.assertIsNone(sm.tracker.track)

    def test_visual_only_request(self):
        self.center = .64
        self.wait(self.right)
        messages, _, _ = self.engine.build_request()
        parts = messages[-1]["content"]
        self.assertEqual(sum(p["type"] == "image_url" for p in parts), 1)
        self.assertIn("door_center_x", parts[-1]["text"])
        self.engine.camera_intrinsics = (607., 323., 640)
        asyncio.run(self.engine.infer_once())
        self.assertAlmostEqual(self.engine._expected_bearing_rad(self.now), -.142, places=2)
        self.wait(self.right)

    def test_invalid_and_expired(self):
        for self.center in (None, True, -1, 2, "0.64"):
            asyncio.run(self.engine.infer_once())
            self.wait(self.front)
        self.center = .64
        asyncio.run(self.engine.infer_once())
        self.now += self.engine.s.door_selection_ttl_s + 1
        self.wait(self.front)


if __name__ == "__main__":
    unittest.main()
