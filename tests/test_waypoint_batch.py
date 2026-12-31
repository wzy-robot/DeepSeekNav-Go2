"""Offline tests: fast brain executes row 0 of a 5-10 waypoint batch, keeps the
rest as backups while the next batch is delayed, and hands subtask results to
the slow brain (semantic topological memory)."""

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
from deepseeknav.settings import Settings


class QueueAPI:
    """Fake API returning queued replies; records every request text."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.seen_texts = []

    async def complete(self, messages, **kwargs):
        self.calls += 1
        user = messages[1]["content"]
        self.seen_texts.append([p["text"] for p in user if p.get("type") == "text"][0])
        await asyncio.sleep(0)
        if self.replies:
            content = self.replies.pop(0)
        else:
            content = None
        if content is None:
            return ApiResult(ok=False, error="timed out", latency_ms=9000.0)
        return ApiResult(ok=True, content=content, latency_ms=800.0)


def _settings(**kw):
    base = dict(
        horizon=10, horizon_min=5, waypoint_dt_s=0.40, infer_min_interval_s=0.0,
        trajectory_stale_s=30.0, request_min_progress_m=0.12,
        control_hz=20.0, v_max=0.30, w_max=0.45, a_v=0.60, a_w=1.50,
        turn_in_place_rad=0.70, rotate_w=0.50, min_step_v=25.0,
        end_brake_m=0.15, waypoint_reach_m=0.12, backup_trigger_rows=3,
        request_min_lead_s=1.4, request_lead_latency_factor=1.25,
        sensor_stale_s=0.60, odom_stale_s=0.50, odom_match_max_gap_s=0.30,
        depth_cone_deg=32.0, depth_path_half_deg=16.0,
        stop_gap_m=0.16, brake_gap_m=0.40, depth_max_m=0.90, hfov_deg=69.0,
        image_width=640, image_height=480, robot_length_m=0.80,
    )
    base.update(kw)
    base["min_step_v"] = 0.25
    return Settings(**base)


def _straight(rows=10, step=0.12, done=False, phase="直行", note=""):
    return json.dumps({
        "waypoints": [[step * (i + 1), 0.0, 0.0] for i in range(rows)],
        "phase": phase, "stop": False, "target_visible": True,
        "done": done, "confidence": 0.8, "note": note,
    }, ensure_ascii=False)


class BatchTest(unittest.TestCase):
    def setUp(self):
        self.base_ns = 1_000_000_000
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _engine(self, replies, **kw):
        s = _settings(topo_memory_path=os.path.join(self.tmp.name, "topo.json"), **kw)
        api = QueueAPI(replies)
        self.clock_t = 1000.0
        eng = NavEngine(s, api, clock=lambda: self.clock_t)
        eng.set_instruction("走出办公室门进入走廊右转然后进入右手边第一个门")
        for k in range(5):
            eng.ingest_frame(Frame(self.base_ns + int(k * 1e9 / 15), "AAAA"))
        eng.ingest_odom(TimedPose(self.base_ns + int(4 * 1e9 / 15), 0.0, 0.0, 0.0), 0.0, 0.0)
        eng.note_depth()
        self.start_ns = self.base_ns + int(4 * 1e9 / 15)
        self.cap_s = self.start_ns / 1e9
        # test hook: live odom stamp for handoffs
        eng.cap_ns = self.start_ns
        return eng, api

    def _move_and_infer(self, eng, api, ticks=40, v=0.3, yaw=0.0):
        """Simulate robot moving forward at v; returns list of tick results."""
        results = []
        for t in range(ticks):
            self.clock_t = 1000.0 + t * 0.05
            t_s = self.cap_s + t / 20.0
            p = eng.odom_pose
            new_x = p.x + v / 20.0
            pose = TimedPose(int(t_s * 1e9), new_x, p.y, p.yaw)
            eng.ingest_odom(pose, v, 0.0)
            eng.note_depth()
            eng.ingest_frame(Frame(int(t_s * 1e9), "AAAA"))
            eng.rgb_age_at = (self.clock_t, int(t_s * 1e9))
            eng.depth_age_at = (self.clock_t, 0)
            eng.odom_age_at = (self.clock_t, int(t_s * 1e9))
            r = compute_tick(eng, self.clock_t, 1.0, allow_motion=True)
            results.append(r)
            if eng.should_infer(self.clock_t):
                asyncio.run(eng.infer_once())
        return results

    def test_row0_executed_then_next_batch_requested_at_reach(self):
        # three batches: straight (10 rows), straight (10), straight (10)
        eng, api = self._engine([_straight(10), _straight(10), _straight(10)])
        asyncio.run(eng.infer_once())
        snap1 = eng.trajectories.current
        self.assertEqual(len(snap1.points), 10)
        # 0.12 m per 0.4 s row; at 0.3 m/s row 0 (0.12 m) is reached after 0.4 s
        ticks = self._move_and_infer(eng, api, ticks=9, v=0.3)  # 0.45 s -> 0.135 m
        # accel ramp: v reaches Go2 min_step (0.25) after ~0.45 s of ticks
        self.assertTrue(any(r["v"] > 0.0 for r in ticks), [r["v"] for r in ticks])
        self.assertTrue(all(r["v"] >= 0.0 for r in ticks))
        self.assertGreaterEqual(api.calls, 2, "must request next batch once row 0 is reached")
        # the request for batch 2 still carries the SAME current subtask
        # (the exit is staged: first stage = locate the office door)
        self.assertIn("当前子任务（由慢脑拆分，只执行这一个）：找到办公室门", api.seen_texts[1])
        self.assertIn("用户总任务：走出办公室门进入走廊右转然后进入右手边第一个门", api.seen_texts[1])
        # the first 10-row chunk is NOT fully consumed: rows after row0 stay usable
        self.assertIsNotNone(eng.trajectories.current)
        self.assertEqual(len(eng.trajectories.current.points), 10)

    def test_backup_rows_keep_moving_when_next_batch_stalls(self):
        # only one good reply, then all later replies time out (fast brain stalled)
        eng, api = self._engine([_straight(10), None, None, None])
        asyncio.run(eng.infer_once())
        eng.tracker._prev_v = 0.30
        ticks = self._move_and_infer(eng, api, ticks=60, v=0.30)  # 3.0 s -> ~0.9 m
        # backups continue: dog keeps moving after the stalled replies
        moving = [r for r in ticks[10:] if r["v"] > 0.0]
        self.assertTrue(moving, "backup waypoints must keep executing while API stalls")
        moved = eng.odom_pose.x
        self.assertGreater(moved, 0.75, f"expected ~0.9m using backup rows, got {moved:.2f}")
        # API failures are recorded, trajectory stays alive until stale window
        self.assertIn(eng.last_infer_result, ("ok", "error"))
        # no hand-written lateral steering: w stays ~0 on a straight batch
        self.assertTrue(all(abs(r["w"]) < 1e-6 for r in ticks), [r["w"] for r in ticks[:10]])

    def test_slow_reply_reanchors_at_current_pose(self):
        # capture at x=0, reply arrives when the dog has already walked 1.5 m
        # forward: every row planned from the capture pose is behind -> the
        # same local path shape is re-anchored onto the current pose.
        eng, api = self._engine([_straight(10)])
        now_s = self.cap_s + 5.0
        pose_now = TimedPose(int(now_s * 1e9), 1.5, 0.0, 0.0)
        eng.ingest_odom(pose_now, 0.3, 0.0)
        # frames/odom are now 5 s newer than the capture stamp (reply arrived late)
        eng.odom_age_at = (1000.0, int(now_s * 1e9))
        eng.rgb_age_at = (1000.0, int((now_s - 5.0) * 1e9))
        eng.depth_age_at = (1000.0, 0)
        snap = asyncio.run(eng.infer_once())
        self.assertIsNotNone(snap)
        self.assertTrue(snap.reanchored)
        # rows now ahead of the current pose (odom x 1.62..2.7)
        self.assertAlmostEqual(snap.points[0].x, 1.62, places=2)
        eng.tracker._prev_v = 0.25
        r = compute_tick(eng, 1000.0, 0.85, allow_motion=True)
        self.assertGreater(r["v"], 0.0)
        self.assertNotIn("PATH_BEHIND", r["reason"])
        self.assertEqual(r["reason"], "TRACK")

    def test_corridor_right_turn_pivot_follows_yaw_not_position(self):
        # Real failure from trial_1438: in the corridor at yaw~+12 deg (robot
        # had already turned left during API latency), reply rows say
        # [(0.28,0,0), ..., (0.26,-0.7,-1.4)] = move forward a bit then turn
        # clockwise RIGHT to -1.4 rad.  Old logic re-anchored and steered by the
        # position bearing -> sent w=-0.45 then swung v to +0.3 with w=-0.45
        # while bear was 70-82 deg LEFT -> dog turned the wrong way.
        # Expected: pivot detection uses the cumulative yaw delta -> clockwise.
        eng, api = self._engine([])
        s = eng.s
        # capture at yaw 0, dog now rotated +0.21 rad (~12 deg) at capture+8 s
        cap = TimedPose(self.start_ns, 0.0, 0.0, 0.0)
        eng.trajectories.clear()
        # rows: first nearly straight, then a pivot to -1.4 rad (cumulative yaw)
        pts = [(0.28, 0.0, 0.0), (0.28, 0.0, -0.15), (0.28, 0.0, -0.4), (0.28, 0.0, -0.8),
               (0.28, 0.0, -1.4)]
        rows = [(0.28 * (1 - i * 0.0), 0.0, yaw) for i, yaw in enumerate([0.0, -0.15, -0.4, -0.8, -1.4])]
        from deepseeknav.protocol import Prediction
        pred = Prediction(waypoints=rows, phase="右转", stop=False, done=False)
        now_s = cap.stamp_ns / 1e9 + 8.0
        now_pose = TimedPose(int(now_s * 1e9), 0.2, 0.0, 0.21)
        eng.odom_pose = now_pose
        eng.odom_age_at = (1000.0, int(now_s * 1e9))
        snap = eng.trajectories.update(pred, rows, cap, cap.stamp_ns, 5, 1000.0,
                                       latency_ms=8000.0, anchor_time_s=now_s)
        # pivot rows keep their absolute heading (no re-anchor for pure pivot)
        rows_pivot = [(0.0, 0.0, 0.0), (0.0, 0.0, -0.15), (0.0, 0.0, -0.4), (0.0, 0.0, -0.8),
                      (0.0, 0.0, -1.4)]
        snap2 = eng.trajectories.update(pred, rows_pivot, cap, cap.stamp_ns, 6, 1000.0,
                                        latency_ms=8000.0, anchor_time_s=now_s)
        eng.tracker._prev_v, eng.tracker._prev_w = 0.0, 0.0
        r = compute_tick(eng, 1000.0, 1.0, allow_motion=True)
        self.assertLess(r["w"], 0.0, "must rotate CLOCKWISE (right): w<0")
        self.assertIn(r["reason"], ("PIVOT_TO_TRACK_HEADING", "ROTATE_TO_HEADING"))
        self.assertEqual(r["v"], 0.0)

    def test_pivot_relative_rows_steered_by_remaining_yaw(self):
        # pivot chunk anchored at reply time while the dog sits at yaw +0.35
        # (already turned left); target final yaw is relative -1.4 from the
        # anchor heading -> remaining rotation = -1.4 - 0.35 -> clockwise.
        eng, api = self._engine([])
        eng.trajectories.clear()
        now_s = self.cap_s + 6.0
        now_pose = TimedPose(int(now_s * 1e9), 0.3, 0.0, 0.35)
        rows = [(0.0, 0.0, 0.0), (0.0, 0.0, -0.15), (0.0, 0.0, -0.4), (0.0, 0.0, -0.8),
                (0.0, 0.0, -1.4)]
        from deepseeknav.protocol import Prediction
        pred = Prediction(waypoints=rows, phase="右转", stop=False, done=False)
        # re-anchored pivot: absolute times from reply, coordinates relative to now_pose
        snap = eng.trajectories.update(pred, rows, now_pose, int(now_s * 1e9), 1, 1000.0,
                                       latency_ms=8000.0, anchor_time_s=now_s, reanchor_pose=now_pose)
        eng.odom_pose = now_pose
        eng.odom_age_at = (1000.0, int(now_s * 1e9))
        eng.rgb_age_at = (1000.0, int(now_s * 1e9))
        eng.depth_age_at = (1000.0, 0)
        eng.ingest_frame(Frame(int(now_s * 1e9), "AAAA"))
        eng.tracker._prev_v, eng.tracker._prev_w = 0.0, 0.0
        r = compute_tick(eng, 1000.0, 1.0, allow_motion=True)
        self.assertLess(r["w"], 0.0)
        self.assertIn(r["reason"], ("PIVOT_TO_TRACK_HEADING", "ROTATE_TO_HEADING"))

    def test_forward_chunk_rotated_robot_reanchors_at_current_heading(self):
        # chunk planned straight along the capture heading (0), but the dog has
        # since rotated +52 deg (~0.9 rad).  Without re-anchor the old rows lie
        # in the old heading sector -> bearing says turn LEFT back; with
        # re-anchor the same path shape is laid along the NEW heading.
        eng, api = self._engine([_straight(10)])
        eng.trajectories.clear()
        now_s = self.cap_s + 6.0
        yaw = 0.9
        now_pose = TimedPose(int(now_s * 1e9), 0.3, 0.0, yaw)
        eng.ingest_odom(now_pose, 0.3, 0.0)
        eng.odom_age_at = (1000.0, int(now_s * 1e9))
        eng.rgb_age_at = (1000.0, int((now_s - 6.0) * 1e9))
        eng.depth_age_at = (1000.0, 0)
        snap = asyncio.run(eng.infer_once())
        self.assertIsNotNone(snap)
        self.assertTrue(snap.reanchored)
        eng.tracker._prev_v, eng.tracker._prev_w = 0.25, 0.0
        r = compute_tick(eng, 1000.0, 0.85, allow_motion=True)
        self.assertGreater(r["v"], 0.0)
        self.assertLess(abs(r["bearing_deg"]), 10.0, r)
        self.assertNotIn("PATH_BEHIND", r["reason"])

    def test_depth_stop_when_model_path_blocked_but_not_when_side_blocked(self):
        # straight batch; full forward cone clearance small (side obstacle only)
        # -> explicit clearance_fn along model bearing returns large value
        eng, api = self._engine([_straight(10)])
        asyncio.run(eng.infer_once())
        now = 1000.0
        # robot is at the capture pose; odom age tick = "now"
        eng.odom_age_at = (now, eng.odom_pose.stamp_ns)
        # first tick only ramps v (accel limit 0.6*0.05 = 0.03 < 0.25 deadband)
        eng.tracker._prev_v = 0.25
        # gate says STOP on raw cone, but corridor along model bearing is free
        r_side = compute_tick(eng, now, 0.10, allow_motion=True,
                              clearance_fn=lambda bearing: 0.85)
        self.assertGreater(r_side["v"], 0.0)
        self.assertNotIn("DEPTH_STOP", r_side["reason"])
        # corridor along the model's path itself is blocked -> hold
        r_blocked = compute_tick(eng, now, 0.85, allow_motion=True,
                                 clearance_fn=lambda bearing: 0.10)
        self.assertEqual(r_blocked["v"], 0.0)
        self.assertEqual(r_blocked["reason"], "DEPTH_STOP")
        # no clearance_fn -> legacy fixed gate
        r_fixed = compute_tick(eng, now, 0.10, allow_motion=True)
        self.assertEqual(r_fixed["reason"], "DEPTH_STOP")


class SubtaskHandoffTest(unittest.TestCase):
    def setUp(self):
        self.base_ns = 1_000_000_000
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _engine(self, replies):
        s = _settings(topo_memory_path=os.path.join(self.tmp.name, "topo.json"))
        api = QueueAPI(replies)
        self.clock_t = 100.0
        eng = NavEngine(s, api, clock=lambda: self.clock_t)
        eng.set_instruction("走出办公室门进入走廊右转然后进入右手边第一个门")
        for k in range(5):
            eng.ingest_frame(Frame(self.base_ns + int(k * 1e9 / 15), "AAAA"))
        eng.ingest_odom(TimedPose(self.base_ns + int(4 * 1e9 / 15), 0.0, 0.0, 0.0), 0.0, 0.0)
        eng.note_depth()
        self.cap_ns = self.base_ns + int(4 * 1e9 / 15)
        eng.cap_ns = self.cap_ns
        eng.rgb_age_at = (100.0, self.cap_ns)
        eng.depth_age_at = (100.0, 0)
        eng.odom_age_at = (100.0, self.cap_ns)
        eng.last_infer_mono = -10.0
        return eng, api

    def _at(self, eng, now, x, y, yaw=0.0):
        t_ns = int(self.cap_ns) + int((now - 100.0) * 1e9)
        eng.ingest_odom(TimedPose(t_ns, x, y, yaw), 0.3, 0.0)
        eng.odom_age_at = (now, t_ns)
        eng.rgb_age_at = (now, t_ns)
        eng.depth_age_at = (now, 0)
        eng.ingest_frame(Frame(t_ns, "AAAA"))

    def test_done_handoff_records_exit_connection_and_switches_subtask(self):
        # staged exit: locate door -> approach door -> pass through into corridor.
        # The final exit stage is verified by radar corridor evidence, and the
        # corridor right turn becomes the NEXT subtask.
        eng, api = self._engine([_straight(10, done=True, phase="寻找", note="已找到办公室门"),
                                 _straight(10, done=True, phase="靠近", note="已靠近办公室门口"),
                                 _straight(10, done=True, phase="出门", note="已出门，进入走廊"),
                                 _straight(10, done=True, phase="出门", note="已出门，进入走廊"),
                                 _straight(10, done=False, phase="右转", note="继续右转")])
        # 1) find stage: accepted immediately (no movement needed), no node yet
        asyncio.run(eng.infer_once())
        self.assertIsNone(eng.trajectories.current)
        self.assertEqual(eng.instruction, "靠近办公室门")
        self.assertEqual(eng.subtask_index, 1)
        self.assertEqual(eng.slow.from_node_id, "办公室")
        self.assertIsNone(eng.last_completion.get("to"))
        # 2) approach stage: needs real movement toward the doorway
        eng.last_infer_mono = -10.0
        self.clock_t = 120.0
        self._at(eng, 120.0, 0.0, 1.4, 0.0)     # moved 1.4 m (forward in this test)
        self.assertTrue(eng.should_infer(120.0))
        snap = asyncio.run(eng.infer_once())
        self.assertIsNone(snap)
        self.assertEqual(eng.instruction, "走出办公室门")
        self.assertEqual(eng.subtask_index, 2)
        self.assertEqual(eng.slow.from_node_id, "办公室")
        # 3) exit stage: model says done, but NO radar corridor evidence ->
        #    rejected, dog is still considered inside the office/doorway area
        eng.trajectories.clear()
        eng.last_infer_mono = -10.0
        self.clock_t = 125.0
        self._at(eng, 125.0, 0.0, 2.2, 0.0)
        snap = asyncio.run(eng.infer_once())
        self.assertIsNotNone(snap)
        self.assertEqual(eng.instruction, "走出办公室门")
        # the last recorded handoff is still the approach stage, not the exit
        self.assertEqual(eng.last_completion.get("stage"), "approach")
        self.assertIsNone(eng.last_completion.get("to"))
        # 4) radar reports corridor steadily -> done accepted, edge recorded
        corridor = {"front_p10": 2.4, "front_p50": 3.6,
                    "left_p50": 1.4, "right_p50": 1.3}
        for t in (125.4, 125.8, 126.2):        # hold 0.8 s = exit_scene_min_s
            self.clock_t = t
            eng.ingest_scene(t, lidar=corridor)
        self.clock_t = 126.2
        eng.odom_age_at = (126.2, eng.odom_pose.stamp_ns)
        eng.rgb_age_at = (126.2, eng.odom_pose.stamp_ns)
        eng.depth_age_at = (126.2, 0)
        eng.trajectories.clear()
        eng.last_infer_mono = -10.0
        snap = asyncio.run(eng.infer_once())
        self.assertIsNone(snap)
        self.assertEqual(eng.last_infer_result, "subtask_done")
        rec = eng.last_completion
        self.assertEqual((rec["from"], rec["to"]), ("办公室", "走廊"))
        self.assertGreaterEqual(rec["displacement_m"], 0.25)
        self.assertIn("scene_corridor(lidar", rec["evidence"])
        # the corridor right turn is the NEXT subtask, not inside the exit
        self.assertEqual(eng.instruction, "进入走廊右转")
        self.assertEqual(eng.subtask_index, 3)
        self.assertEqual(eng.slow.current_subtask.turn, "右转")

    def test_plan_text_with_done_word_does_not_advance(self):
        eng, api = self._engine([_straight(10), _straight(10, done=False, phase="直行出门后右转",
                                                         note="前方玻璃门可通行，先直行出门后右转")])
        asyncio.run(eng.infer_once())
        eng.trajectories.clear()
        eng.last_infer_mono = -10.0
        self._at(eng, 120.0, 0.0, 1.4, 0.0)
        eng.odom_pose = TimedPose(eng.cap_ns, 1.4, 0.0, 0.0)
        eng.ingest_odom(TimedPose(int(120.0 * 1e9), 1.4, 0.0, 0.0), 0.3, 0.0)
        eng.last_infer_mono = 100.0
        snap = asyncio.run(eng.infer_once())
        self.assertIsNotNone(snap)
        self.assertEqual(eng.subtask_index, 0)
        self.assertIsNone(eng.last_completion)

    def test_all_subtasks_done_holds_robot(self):
        eng, api = self._engine([_straight(10)])
        # fast-forward slow brain through all subtasks directly
        eng.subtask_start_xy = (0.0, -0.3)
        eng.odom_pose = TimedPose(eng.cap_ns, 0.0, 0.3, 0.0)
        for i in range(eng.subtask_total):
            eng.slow.idx = i
            eng.slow.plan.subtasks[i] = eng.slow.plan.subtasks[i].__class__(
                text="到达目的地", kind="enter")
            eng._try_complete_subtask(type("P", (), {"done": True, "phase": "", "note": "",
                                                      "stop": False})(), None)
        self.assertEqual(eng.state[0], "TASK_DONE")
        r = compute_tick(eng, 1000.0, 1.0, allow_motion=True)
        self.assertEqual(r["v"], 0.0)
        self.assertEqual(r["reason"], "TASK_DONE")


if __name__ == "__main__":
    unittest.main()
