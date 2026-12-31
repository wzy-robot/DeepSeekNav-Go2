"""Offline tests: staged office-exit (find door -> approach -> exit) driven by
radar/depth scene evidence, with the corridor turn left to the NEXT subtask."""

import asyncio
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepseeknav.api import ApiResult
from deepseeknav.engine import NavEngine, compute_tick
from deepseeknav.frames import Frame
from deepseeknav.geometry import TimedPose
from deepseeknav.scene import SceneTracker
from deepseeknav.settings import Settings
from deepseeknav.slow_brain import split_subtasks


class QueueAPI:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.seen_texts = []

    async def complete(self, messages, **kwargs):
        self.calls += 1
        user = messages[1]["content"]
        self.seen_texts.append([p["text"] for p in user if p.get("type") == "text"][0])
        await asyncio.sleep(0)
        content = self.replies.pop(0) if self.replies else "__STALL__"
        if content is None:
            return ApiResult(ok=False, error="timed out", latency_ms=9000.0)
        if content == "__STALL__":
            return ApiResult(ok=False, error="timed out", latency_ms=9000.0)
        return ApiResult(ok=True, content=content, latency_ms=600.0)


def _settings(**kw):
    base = dict(
        horizon=10, horizon_min=5, waypoint_dt_s=0.40, infer_min_interval_s=0.0,
        trajectory_stale_s=30.0, request_min_progress_m=0.12,
        control_hz=20.0, v_max=0.30, w_max=0.45, a_v=0.60, a_w=1.50,
        turn_in_place_rad=0.70, rotate_w=0.50, min_step_v=0.25, end_brake_m=0.15,
        waypoint_reach_m=0.12, backup_trigger_rows=3,
        request_min_lead_s=1.4, request_lead_latency_factor=1.25,
        sensor_stale_s=0.60, odom_stale_s=0.50, odom_match_max_gap_s=0.30,
        depth_cone_deg=32.0, depth_path_half_deg=16.0,
        stop_gap_m=0.16, brake_gap_m=0.40, depth_max_m=0.90, hfov_deg=69.0,
        image_width=640, image_height=480, robot_length_m=0.80,
    )
    base.update(kw)
    return Settings(**base)


def _straight(rows=10, step=0.14, done=False, phase="直行", note="", stop=False):
    return json.dumps({
        "waypoints": [[step * (i + 1), 0.0, 0.0] for i in range(rows)],
        "phase": phase, "stop": stop, "target_visible": True,
        "done": done, "confidence": 0.8, "note": note,
    }, ensure_ascii=False)


def _turn(rows=6, dyaw=-0.18, phase="右转", note=""):
    """Pure in-place clockwise (right) turn rows: same anchor position, yaw decreases."""
    return json.dumps({
        "waypoints": [[0.0, 0.0, dyaw * (i + 1)] for i in range(rows)],
        "phase": phase, "stop": False, "target_visible": True,
        "done": False, "confidence": 0.8, "note": note,
    }, ensure_ascii=False)


# radar-like metric dicts (office: front blocked by desks/box, left glass open)
OFFICE = {"front_p10": 1.1, "front_p50": 2.3, "front_n": 300,
          "left_p10": 3.0, "left_p50": 5.5, "left_n": 300,
          "right_p10": 1.9, "right_p50": 2.2, "right_n": 300}
CORRIDOR = {"front_p10": 2.4, "front_p50": 3.6, "front_n": 300,
            "left_p10": 1.2, "left_p50": 1.4, "left_n": 300,
            "right_p10": 1.1, "right_p50": 1.3, "right_n": 300}
DOORWAY = {"front_p10": 1.6, "front_p50": 2.0, "front_n": 300,
           "left_p10": 0.9, "left_p50": 1.1, "left_n": 300,
           "right_p10": 0.8, "right_p50": 1.0, "right_n": 300}


class SceneJudgeTest(unittest.TestCase):
    def test_office_origin_is_not_corridor(self):
        t = SceneTracker(_settings())
        ev = t.observe(100.0, lidar=OFFICE)
        self.assertTrue(ev.available)
        self.assertFalse(ev.corridor)
        self.assertFalse(ev.lidar_corridor)

    def test_corridor_signature(self):
        t = SceneTracker(_settings())
        ev = t.observe(100.0, lidar=CORRIDOR)
        self.assertTrue(ev.corridor)
        self.assertTrue(ev.lidar_corridor)
        self.assertEqual(ev.source, "lidar")

    def test_front_open_without_side_walls_is_not_corridor(self):
        # open hall: front long, left/right far -> corridor verdict False
        hall = {"front_p10": 3.0, "front_p50": 4.5, "front_n": 300,
                "left_p10": 3.5, "left_p50": 5.0, "left_n": 300,
                "right_p10": 4.0, "right_p50": 6.0, "right_n": 300}
        t = SceneTracker(_settings())
        self.assertFalse(t.observe(100.0, lidar=hall).corridor)

    def test_doorway_not_corridor(self):
        t = SceneTracker(_settings())
        ev = t.observe(100.0, lidar=DOORWAY)
        self.assertFalse(ev.corridor, ev.reason)

    def test_debounce_requires_continuous_corridor(self):
        t = SceneTracker(_settings())
        t.observe(100.0, lidar=CORRIDOR)
        self.assertEqual(t.corridor_hold(100.5), 0.5)
        # one office measurement breaks the hold
        t.observe(101.0, lidar=OFFICE)
        self.assertEqual(t.corridor_hold(101.0), 0.0)
        t.observe(101.05, lidar=CORRIDOR)
        self.assertAlmostEqual(t.corridor_hold(101.4), 0.35, places=6)

    def test_stale_radar_falls_back_to_depth(self):
        s = _settings()
        t = SceneTracker(s)
        t.observe(100.0, lidar=CORRIDOR)
        # radar goes stale after lidar_stale_s -> depth-only metrics decide
        open_depth = {"front_inf_ratio": 0.80, "front_near_ratio": 0.05,
                      "front_valid_ratio": 0.20, "front_p50": 2.2, "front_cols": 200}
        ev = t.observe(102.0, depth=open_depth)
        self.assertEqual(ev.source, "depth")
        self.assertTrue(ev.corridor)
        self.assertTrue(ev.depth_corridor)
        self.assertFalse(ev.lidar_corridor)

    def test_depth_only_near_office_is_not_corridor(self):
        s = _settings()
        t = SceneTracker(s)
        near_depth = {"front_inf_ratio": 0.10, "front_near_ratio": 0.85,
                      "front_valid_ratio": 0.90, "front_p50": 1.1, "front_cols": 200}
        ev = t.observe(100.0, depth=near_depth)
        self.assertFalse(ev.corridor)
        self.assertEqual(ev.source, "depth")

    def test_radar_corridor_wins_over_near_depth(self):
        # depth saturates on a close corridor wall but radar geometry is clear:
        # radar verdict must stand (source lidar+depth, verdict lidar)
        t = SceneTracker(_settings())
        near_depth = {"front_inf_ratio": 0.10, "front_near_ratio": 0.2,
                      "front_valid_ratio": 0.90, "front_p50": 1.5, "front_cols": 200}
        ev = t.observe(100.0, lidar=CORRIDOR, depth=near_depth)
        self.assertTrue(ev.corridor)
        self.assertTrue(ev.lidar_corridor)
        self.assertEqual(ev.to_dict()["verdict_source"], "lidar")

    def test_prompt_block_is_region_only(self):
        t = SceneTracker(_settings())
        t.observe(100.0, lidar=CORRIDOR)
        txt = t.prompt_block(100.0)
        self.assertIn("走廊", txt)
        self.assertIn("雷达", txt)
        for word in ("右转", "左转", "向右", "向左"):
            self.assertNotIn(word, txt)


class StagedPlanTest(unittest.TestCase):
    def test_exit_staged_into_find_approach_exit(self):
        subs = split_subtasks("出办公室门进入走廊右转，然后进入右手边的第一个门的房间内去。")
        self.assertEqual([s.text for s in subs],
                         ["找到办公室门", "靠近办公室门", "出办公室门",
                          "进入走廊右转", "进入右手边的第一个门的房间内去"])
        self.assertEqual([s.kind for s in subs],
                         ["find", "approach", "exit", "enter", "enter"])
        self.assertEqual(subs[3].turn, "右转")
        # the corridor turn is a SEPARATE subtask after the exit
        self.assertEqual(subs[2].turn, "")

    def test_doorway_stage_done_allowed_without_corridor(self):
        # find/approach only need the model report (no corridor yet), so the
        # exit stage is reached via handoffs while the dog is still in the office
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        s = _settings(topo_memory_path=os.path.join(tmp.name, "topo.json"))
        api = QueueAPI([_straight(phase="寻找", note="已找到办公室门，位于右前方"),
                        _straight(phase="靠近", note="已靠近办公室门口，门框就在前方")])
        eng = NavEngine(s, api)
        eng.set_instruction("出办公室门进入走廊右转，然后进入右手边的第一个门的房间内去。")
        base = 1_000_000_000
        for k in range(5):
            eng.ingest_frame(Frame(base + int(k * 1e9 / 15), "AAAA"))
        eng.ingest_odom(TimedPose(base + int(4 * 1e9 / 15), 0.0, 0.0, 0.0), 0.0, 0.0)
        eng.note_depth()
        t = base / 1e9 + 4 / 15
        eng.ingest_scene(100.0, lidar=OFFICE)
        snap = asyncio.run(eng.infer_once())
        self.assertIsNone(snap)
        self.assertEqual(eng.instruction, "靠近办公室门")
        self.assertEqual(eng.subtask_index, 1)
        self.assertIsNotNone(eng.last_completion)
        # not connected to topology yet (doorway stages are inside the exit)
        self.assertEqual(eng.last_completion.get("to"), None)
        self.assertEqual(eng.slow.from_node_id, "办公室")
        # approach stage: move 0.4 m forward, then report near the door
        t2 = t + 2.0
        eng.ingest_odom(TimedPose(int(t2 * 1e9), 0.4, 0.0, 0.0), 0.3, 0.0)
        eng.odom_age_at = (100.2, int(t2 * 1e9))
        eng.rgb_age_at = (100.2, int(t2 * 1e9))
        eng.depth_age_at = (100.2, 0)
        eng.ingest_frame(Frame(int(t2 * 1e9), "AAAA"))
        eng.last_infer_mono = 100.0
        eng.trajectories.clear()
        snap2 = asyncio.run(eng.infer_once())
        self.assertIsNone(snap2)
        self.assertEqual(eng.instruction, "出办公室门")
        self.assertEqual(eng.subtask_index, 2)
        # still no office<->corridor edge yet
        self.assertEqual(len(eng.slow.memory.edges), 0)


class ExitSceneGateTest(unittest.TestCase):
    def _engine(self, replies, **kw):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        s = _settings(topo_memory_path=os.path.join(tmp.name, "topo.json"), **kw)
        api = QueueAPI(replies)
        self.clock_t = 100.0
        eng = NavEngine(s, api, clock=lambda: self.clock_t)
        eng.set_instruction("出办公室门进入走廊右转，然后进入右手边的第一个门的房间内去。")
        base = 1_000_000_000
        for k in range(5):
            eng.ingest_frame(Frame(base + int(k * 1e9 / 15), "AAAA"))
        eng.ingest_odom(TimedPose(base + int(4 * 1e9 / 15), 0.0, 0.0, 0.0), 0.0, 0.0)
        eng.note_depth()
        eng.rgb_age_at = (100.0, base + int(4 * 1e9 / 15))
        eng.depth_age_at = (100.0, 0)
        eng.odom_age_at = (100.0, base + int(4 * 1e9 / 15))
        eng.last_infer_mono = -10.0
        return eng, api, tmp

    def _jump_to_exit(self, eng, x=1.0, now=200.0):
        """Skip find/approach: force the slow brain into the exit stage."""
        self.clock_t = now
        eng.slow.idx = 2
        eng.subtask_index = 2
        eng._apply_subtask(eng.slow.current_subtask.text)
        eng.subtask_start_xy = (0.0, 0.0)
        self._at(eng, now, x, 0.0, 0.0)

    def _at_now(self, eng, now):
        """Advance the mock clock to ``now`` keeping sensors fresh."""
        self.clock_t = now
        p = eng.odom_pose
        t_ns = int(p.stamp_ns)
        eng.odom_age_at = (now, t_ns)
        eng.rgb_age_at = (now, t_ns)
        eng.depth_age_at = (now, 0)

    def _at(self, eng, now, x, y=0.0, yaw=0.0):
        t_ns = int((now - 100.0) * 1e9) + 1_000_000_000
        eng.ingest_odom(TimedPose(t_ns, x, y, yaw), 0.3, 0.0)
        eng.odom_age_at = (now, t_ns)
        eng.rgb_age_at = (now, t_ns)
        eng.depth_age_at = (now, 0)
        eng.ingest_frame(Frame(t_ns, "AAAA"))

    def _at(self, eng, now, x, y=0.0, yaw=0.0):
        t_ns = int((now - 100.0) * 1e9) + 1_000_000_000
        eng.ingest_odom(TimedPose(t_ns, x, y, yaw), 0.3, 0.0)
        eng.odom_age_at = (now, t_ns)
        eng.rgb_age_at = (now, t_ns)
        eng.depth_age_at = (now, 0)
        eng.ingest_frame(Frame(t_ns, "AAAA"))

    def _scenes(self, eng, lidar, times, depth=None):
        """Feed the same metric at several clock times (advancing the clock)."""
        for t in times:
            self.clock_t = t
            eng.ingest_scene(t, lidar=lidar, depth=depth)

    def test_model_done_rejected_while_radar_says_office(self):
        eng, api, _ = self._engine([_straight(done=True, phase="出门", note="已出门，进入走廊")])
        self._jump_to_exit(eng, x=1.0, now=200.0)
        self._scenes(eng, OFFICE, [200.0, 200.5, 201.0])
        eng.trajectories.clear()
        eng.last_infer_mono = -10.0
        snap = asyncio.run(eng.infer_once())
        # rejected: radar shows office space, dog is still inside the room
        self.assertIsNotNone(snap)
        self.assertEqual(eng.instruction, "出办公室门")
        self.assertEqual(eng.subtask_index, 2)
        self.assertIsNone(eng.last_completion)

    def test_done_accepted_after_corridor_hold(self):
        eng, api, _ = self._engine([_straight(done=True, phase="出门", note="已出门，进入走廊")])
        self._jump_to_exit(eng, x=1.4, now=200.0)
        self._scenes(eng, CORRIDOR, [200.0, 200.4, 200.9])   # hold 0.9 s >= 0.8
        eng.trajectories.clear()
        eng.last_infer_mono = -10.0
        snap = asyncio.run(eng.infer_once())
        self.assertIsNone(snap)
        self.assertEqual(eng.instruction, "进入走廊右转")
        self.assertEqual(eng.subtask_index, 3)
        rec = eng.last_completion
        self.assertEqual((rec["from"], rec["to"]), ("办公室", "走廊"))
        self.assertIn("scene_corridor", rec["evidence"])
        self.assertEqual(rec["scene"]["verdict_source"], "lidar")
        # the corridor turn belongs to the new subtask now
        self.assertEqual(eng.slow.current_subtask.turn, "右转")

    def test_done_rejected_when_corridor_hold_too_short(self):
        eng, api, _ = self._engine([_straight(done=True, phase="出门", note="已出门，进入走廊")])
        self._jump_to_exit(eng, x=1.4, now=200.0)
        self._scenes(eng, CORRIDOR, [200.0, 200.3])         # hold 0.3 s < 0.8
        eng.trajectories.clear()
        eng.last_infer_mono = -10.0
        snap = asyncio.run(eng.infer_once())
        self.assertIsNotNone(snap)
        self.assertEqual(eng.instruction, "出办公室门")

    def test_exit_ends_by_perception_after_hold_without_done(self):
        # model keeps planning straight (no done, no completion phrase); once
        # the radar has reported corridor for exit_scene_hold_s the exit ends
        eng, api, _ = self._engine([_straight(done=False, phase="直行出走廊",
                                              note="正沿走廊直行，前方畅通")])
        self._jump_to_exit(eng, x=2.0, now=200.0)
        self._scenes(eng, CORRIDOR, [200.0, 200.5, 201.0, 202.5])  # hold 2.5 >= 2.4
        eng.trajectories.clear()
        eng.last_infer_mono = -10.0
        snap = asyncio.run(eng.infer_once())
        self.assertIsNone(snap)
        rec = eng.last_completion
        self.assertIn("auto_corridor", rec["evidence"])
        self.assertEqual((rec["from"], rec["to"]), ("办公室", "走廊"))
        self.assertEqual(eng.instruction, "进入走廊右转")

    def test_exit_auto_scene_requires_displacement(self):
        eng, api, _ = self._engine([_straight(done=False, phase="直行", note="直行")])
        self._jump_to_exit(eng, x=0.4, now=200.0)   # < exit_scene_min_m 0.8
        self._scenes(eng, CORRIDOR, [200.0, 201.0, 202.0, 202.5])
        eng.trajectories.clear()
        eng.last_infer_mono = -10.0
        snap = asyncio.run(eng.infer_once())
        self.assertIsNotNone(snap)
        self.assertEqual(eng.instruction, "出办公室门")

    def test_depth_fallback_corridor_when_radar_missing(self):
        eng, api, _ = self._engine([_straight(done=True, phase="出门", note="已出门，进入走廊")])
        self._jump_to_exit(eng, x=1.5, now=200.0)
        # no lidar metric at all (radar removed / not publishing), depth open
        open_depth = {"front_inf_ratio": 0.80, "front_near_ratio": 0.05,
                      "front_valid_ratio": 0.20, "front_p50": 2.2, "front_cols": 200}
        self._scenes(eng, None, [200.0, 200.9], depth=open_depth)
        eng.trajectories.clear()
        eng.last_infer_mono = -10.0
        snap = asyncio.run(eng.infer_once())
        self.assertIsNone(snap)
        rec = eng.last_completion
        self.assertIn("scene_corridor(depth", rec["evidence"])
        self.assertEqual(eng.instruction, "进入走廊右转")

    def test_no_scene_at_all_falls_back_to_model_done(self):
        eng, api, _ = self._engine([_straight(done=True, phase="出门", note="已出门，进入走廊")],
                                   scene_fallback_s=3.0)
        self._jump_to_exit(eng, x=1.5, now=200.0)
        # exit stage started at clock 200.0; scene never arrives -> fallback
        # window counts from the stage start (not from a never-seen metric)
        self.assertIsNone(eng._no_scene_since)
        self.clock_t = 203.5
        eng.trajectories.clear()
        eng.last_infer_mono = -10.0
        snap = asyncio.run(eng.infer_once())
        self.assertIsNone(snap)
        rec = eng.last_completion
        self.assertIn("fallback_done_flag", rec["evidence"])
        self.assertEqual(eng.instruction, "进入走廊右转")

    def test_scene_seen_once_but_now_stale_falls_back_after_window(self):
        eng, api, _ = self._engine([_straight(done=True, phase="出门", note="已出门，进入走廊")],
                                   scene_fallback_s=3.0)
        self._jump_to_exit(eng, x=1.5, now=200.0)
        self._scenes(eng, OFFICE, [200.0])
        # metrics stop arriving: stale, available False from t=202 (age > 1.2 s)
        for t in (201.0, 202.0, 203.0, 205.0):
            self.clock_t = t
            eng.ingest_scene(t, lidar=None, depth=None)
        eng.trajectories.clear()
        eng.last_infer_mono = -10.0
        snap = asyncio.run(eng.infer_once())
        self.assertIsNone(snap)
        rec = eng.last_completion
        self.assertIn("fallback_done_flag", rec["evidence"])

    def test_prompt_carries_scene_block_after_exit(self):
        eng, api, _ = self._engine([_turn(phase="右转", note="沿走廊右转"),
                                    _turn(phase="右转", note="继续右转")])
        self._jump_to_exit(eng, x=1.5, now=200.0)
        self._scenes(eng, CORRIDOR, [200.0, 201.5, 202.5])   # hold 2.5 >= 2.4
        eng.trajectories.clear()
        eng.last_infer_mono = -10.0
        asyncio.run(eng.infer_once())
        self.assertEqual(eng.instruction, "进入走廊右转")
        # next reply for the corridor-turn subtask is the turn reply
        eng.trajectories.clear()
        eng.last_infer_mono = -10.0
        self.clock_t = 201.0
        eng.odom_age_at = (201.0, eng.odom_pose.stamp_ns)
        eng.rgb_age_at = (201.0, eng.odom_pose.stamp_ns)
        eng.depth_age_at = (201.0, 0)
        snap = asyncio.run(eng.infer_once())
        self.assertIsNotNone(snap)
        user_txt = api.seen_texts[-1]
        self.assertIn("当前子任务（由慢脑拆分，只执行这一个）：进入走廊右转", user_txt)
        self.assertIn("实时感知（雷达/深度", user_txt)
        self.assertIn("当前空间=走廊", user_txt)
        # the corridor right-turn rows are a pure pivot: yaw decreases -> the
        # tracker must rotate CLOCKWISE (w < 0) even though positions are ~zeros
        # (directions come ONLY from the model rows, never from scene/heuristics)
        from deepseeknav.engine import compute_tick
        eng.tracker.reset()
        ws = []
        for _ in range(4):
            r = compute_tick(eng, eng._clock(), 1.0, allow_motion=True)
            ws.append(r["w"])
        self.assertTrue(all(w < 0.0 for w in ws), ws)
        self.assertIn(r["reason"], ("ROTATE_TO_HEADING", "PIVOT_TO_TRACK_HEADING"))
        self.assertEqual(r["v"], 0.0)


class _NumpyLidarTest(unittest.TestCase):
    """Numpy-only: sector stats from a synthetic cloud (skipped without numpy)."""

    @classmethod
    def setUpClass(cls):
        try:
            import numpy  # noqa: F401
            from deepseeknav import lidar  # noqa: F401
        except Exception:  # noqa: BLE001
            raise unittest.SkipTest("numpy/lidar module unavailable on this host")

    def test_sector_metrics_office_vs_corridor(self):
        import numpy as np
        from deepseeknav.lidar import lidar_sector_metrics

        class Msg:
            pass

        def make(points):
            m = Msg()
            m.width, m.height = len(points), 1
            m.point_step = 26
            arr = np.zeros((len(points), 26), dtype=np.uint8)
            p = np.asarray(points, dtype=np.float32)
            arr[:, 0:4] = p[:, 0].copy().view(np.uint8).reshape(-1, 4)
            arr[:, 4:8] = p[:, 1].copy().view(np.uint8).reshape(-1, 4)
            arr[:, 8:12] = p[:, 2].copy().view(np.uint8).reshape(-1, 4)
            m.data = arr.tobytes()
            m.header = type("H", (), {"stamp": type("S", (), {"sec": 1, "nanosec": 0})()})()
            m.fields = [type("F", (), {"name": n, "offset": o, "datatype": 7})()
                        for n, o in (("x", 0), ("y", 4), ("z", 8))]
            return m

        s = _settings()
        # office-like: floor points + desk wall ahead at 1.3 m, open left, box right
        pts = [(r * np.cos(a), r * np.sin(a), -0.05) for r in (1.0, 2.0, 3.0)
               for a in np.radians(np.arange(-60, 61, 5))]
        pts += [(1.3 * np.cos(a), 1.3 * np.sin(a), 0.8) for a in np.radians(np.arange(-25, 26, 1))]
        pts += [(-0.7 * 1.0, 2.0, 0.5), (0.5, -2.0, 0.6)] * 40
        pts += [(0.05, 0.05, 0.02)] * 50                 # self-body returns -> excluded
        met = lidar_sector_metrics(make(pts), s)
        self.assertIsNotNone(met["front_p10"])
        self.assertLess(met["front_p50"], 2.0)
        self.assertIsNotNone(met["left_p50"])
        self.assertGreater(met["left_p50"], 1.5)

        # corridor: free ahead (3-6 m), walls both sides ~1.2 m
        cor = [(r * np.cos(a), r * np.sin(a), -0.05) for r in (1.0, 2.0, 3.0)
               for a in np.radians(np.arange(-180, 181, 5))]
        cor += [(3.5 * np.cos(a), 3.5 * np.sin(a), 1.0) for a in np.radians(np.arange(-24, 25, 1))]
        for yside in (1.2, -1.2):
            for x in np.linspace(0.2, 0.45, 15):
                cor += [(x, yside, 0.9), (x, yside, 1.4)]
        met2 = lidar_sector_metrics(make(cor), s)
        self.assertGreater(met2["front_p10"], 2.5)
        self.assertLess(met2["left_p50"], 2.0)
        self.assertLess(met2["right_p50"], 2.0)
        self.assertEqual(met2["front_n"] > 0, True)

    def test_depth_front_metrics(self):
        import numpy as np
        from deepseeknav.lidar import depth_front_metrics
        s = _settings()
        ang = np.linspace(-30, 30, 61).astype(np.float32)
        # open corridor: half columns inf, half far -> near ratio 0
        cols = np.where(np.abs(ang) <= 20, np.where(np.arange(61) % 2 == 0, np.inf, 3.0), 1.0)
        met = depth_front_metrics(cols.astype(np.float32), ang, s)
        self.assertGreater(met["front_inf_ratio"], 0.4)
        self.assertEqual(met["front_near_ratio"], 0.0)
        # office: all near (clearance 0.6 <= 1.6)
        cols2 = np.full(61, 1.0, dtype=np.float32)   # 1.0 - 0.4 = 0.6
        met2 = depth_front_metrics(cols2, ang, s)
        self.assertEqual(met2["front_near_ratio"], 1.0)
        self.assertEqual(met2["front_inf_ratio"], 0.0)


if __name__ == "__main__":
    unittest.main()
