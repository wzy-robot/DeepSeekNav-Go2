"""Offline tests: slow-brain subtask split + semantic topological memory + handoff."""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepseeknav.geometry import TimedPose
from deepseeknav.slow_brain import (
    FilePlanner,
    SlowBrain,
    TopoMemory,
    classify_subtask,
    completion_text_evidence,
    split_subtasks,
)


class SplitTest(unittest.TestCase):
    def test_task_split_three_subtasks(self):
        subs = split_subtasks("走出办公室门进入走廊右转然后进入右手边第一个门")
        self.assertEqual([s.text for s in subs],
                         ["走出办公室门", "进入走廊右转", "进入右手边第一个门"])
        self.assertEqual([s.kind for s in subs], ["exit", "enter", "enter"])
        self.assertEqual(subs[1].turn, "右转")
        self.assertEqual(subs[2].turn, "")

    def test_variant_wording(self):
        subs = split_subtasks("走出办公室门口进入走廊后右拐，进入右手边第一个的房间内")
        self.assertEqual([s.text for s in subs][0], "走出办公室门口")
        self.assertEqual([s.kind for s in subs], ["exit", "enter", "enter"])

    def test_exit_then_immediate_turn_stays_together(self):
        subs = split_subtasks("走出办公室门右转进入走廊")
        self.assertEqual([s.text for s in subs], ["走出办公室门右转", "进入走廊"])
        self.assertEqual(subs[0].kind, "exit")
        self.assertEqual(subs[0].turn, "右转")

    def test_single_task(self):
        subs = split_subtasks("前进两米")
        self.assertEqual(len(subs), 1)


class EvidenceTest(unittest.TestCase):
    def test_completion_phrases(self):
        ok, ph = completion_text_evidence("走出办公室门", "出门", "已出门，进入走廊")
        self.assertTrue(ok)
        ok, _ = completion_text_evidence("进入右手边第一个门", "进入", "已进入右手边第一个房间")
        self.assertTrue(ok)
        ok, _ = completion_text_evidence("进入右手边第一个门", "接近目标", "已到达右手边第一个门口")
        self.assertTrue(ok)

    def test_negated_and_plan_text_not_completion(self):
        ok, _ = completion_text_evidence("走出办公室门", "接近出口", "尚未走出办公室门，仍在门口")
        self.assertFalse(ok)
        ok, _ = completion_text_evidence("走出办公室门", "直行出门后右转", "前方是玻璃门，先直行出门后右转")
        self.assertFalse(ok)
        ok, _ = completion_text_evidence("进入右手边第一个门", "接近目标", "还没进入房间")
        self.assertFalse(ok)


class TopoTest(unittest.TestCase):
    def _brain(self, tmp):
        mem = TopoMemory(path=os.path.join(tmp, "topo.json"))
        return SlowBrain(memory=mem)

    def test_subtask_result_creates_semantic_edge(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = self._brain(tmp)
            plan = b.start_instruction(
                "走出办公室门进入走廊右转然后进入右手边第一个门",
                start_pose=TimedPose(0, 0.4, 0.2, 0.0), timestamp_s=10.0,
            )
            self.assertEqual(len(plan.subtasks), 3)
            self.assertEqual(b.from_node_id, "办公室")
            # fast brain finishes subtask 1: outside the door, in the corridor
            rec1 = b.finish_current(TimedPose(0, 1.6, 0.1, 0.0), timestamp_s=25.0,
                                    model_phase="出门", model_note="已出门，进入走廊")
            self.assertEqual(rec1["from"], "办公室")
            self.assertEqual(rec1["to"], "走廊")
            self.assertTrue(rec1["connected"])
            self.assertAlmostEqual(rec1["displacement_m"], 1.2, places=2)
            self.assertEqual(b.current_subtask.text, "进入走廊右转")
            # subtask 2: walk corridor then turn right in it
            rec2 = b.finish_current(TimedPose(0, 3.0, -1.5, -1.57), timestamp_s=40.0,
                                    model_phase="转向", model_note="已转")
            self.assertEqual(rec2["to"], "走廊右转处")
            self.assertEqual(b.current_subtask.text, "进入右手边第一个门")
            # subtask 3: enter the first room on the right
            rec3 = b.finish_current(TimedPose(0, 3.1, -2.2, -1.57), timestamp_s=55.0,
                                    model_phase="进入", model_note="已进入右手边第一个房间")
            self.assertEqual(rec3["to"], "右手边第一个门")
            self.assertIsNone(b.current_subtask)
            # memory persisted: 办公室 connected to 走廊, corridor to its right-turn spot
            saved = json.load(open(os.path.join(tmp, "topo.json"), encoding="utf-8"))
            pairs = {(e["from"], e["to"]) for e in saved["edges"]}
            self.assertIn(("办公室", "走廊"), pairs)
            self.assertIn(("走廊", "走廊右转处"), pairs)
            self.assertIn(("走廊右转处", "右手边第一个门"), pairs)
            self.assertIn("办公室", saved["nodes"])
            txt = b.memory.context_text(current_id="右手边第一个门")
            self.assertIn("办公室", txt)
            self.assertIn("走廊", txt)
            # reload from disk: memory survives a restart
            mem2 = TopoMemory(path=os.path.join(tmp, "topo.json"))
            self.assertIn(("办公室", "走廊"),
                          {(e["from"], e["to"]) for e in mem2.edges})

    def test_file_planner_from_desktop_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan_path = os.path.join(tmp, "plan.json")
            with open(plan_path, "w", encoding="utf-8") as fh:
                json.dump({"instruction": "走出办公室门进入走廊右转然后进入右手边第一个门",
                           "subtasks": ["先出门", "在走廊右转", "进入右边第一个房间"]},
                          fh, ensure_ascii=False)
            planner = FilePlanner(plan_path)
            b = SlowBrain(planner=planner)
            plan = b.start_instruction("走出办公室门进入走廊右转然后进入右手边第一个门")
            self.assertEqual(plan.source, "external")
            self.assertEqual([s.text for s in plan.subtasks],
                             ["先出门", "在走廊右转", "进入右边第一个房间"])
            # a plan written for another instruction is ignored -> rule splitter
            b2 = SlowBrain(planner=planner)
            plan2 = b2.start_instruction("前进两米")
            self.assertEqual(plan2.source, "rules")
            self.assertEqual([s.text for s in plan2.subtasks], ["前进两米"])

    def test_classify(self):
        self.assertEqual(classify_subtask("出门").kind, "exit")
        self.assertEqual(classify_subtask("右转").kind, "turn")
        self.assertEqual(classify_subtask("右转").turn, "右转")


if __name__ == "__main__":
    unittest.main()
