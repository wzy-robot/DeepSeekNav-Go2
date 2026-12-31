"""Unit tests for the move-first goal-search policy (search_policy.py)."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepseeknav.geometry import TimedPose
from deepseeknav.search_policy import MOVE, NORMAL, REOBSERVE, ROTATE, TargetSearchPolicy
from deepseeknav.settings import Settings

POSE = TimedPose(stamp_ns=0, x=0.0, y=0.0, yaw=0.0)


def _pol(**kw):
    base = dict(search_rot_deg=20.0, search_rotate_w=0.5, search_move_m=0.4,
                search_vmax=0.15, search_max_moves=2, search_total_s=60.0,
                search_reobserve_sec=1.0, local_search_budget_m=0.5)
    base.update(kw)
    return TargetSearchPolicy(Settings(**base))


def _u(p, now, **kw):
    args = dict(subtask_type="EXPLORE", target_seen=False, locked=False,
                model_stop=True, traj_stalled=True, forward_blocked=False,
                odom_yaw=0.0, pose=POSE)
    args.update(kw)
    return p.update(now, **args)


class SearchPolicyTest(unittest.TestCase):
    def test_target_seen_always_wins(self):
        p = _pol()
        p.update(1.0, subtask_type="EXPLORE", target_seen=True, locked=False,
                 model_stop=True, traj_stalled=True, forward_blocked=False,
                 odom_yaw=0.0, pose=POSE)
        self.assertEqual(p.mode, NORMAL)
        info = p.update(2.0, subtask_type="EXPLORE", target_seen=True, locked=True,
                        model_stop=True, traj_stalled=True, forward_blocked=False,
                        odom_yaw=0.0, pose=POSE)
        self.assertEqual(info["mode"], NORMAL)

    def test_stall_open_path_moves_not_rotates(self):
        p = _pol(search_max_moves=1)
        info = _u(p, 1.0)
        self.assertEqual(info["mode"], NORMAL)          # idle window
        info = _u(p, 1.9)
        self.assertEqual(info["mode"], MOVE)            # open path -> move
        self.assertAlmostEqual(info["move_dist"], 0.4)
        info = _u(p, 3.0)                               # still in MOVE
        self.assertEqual(info["mode"], MOVE)
        p.finish_action()
        _u(p, 4.0)                                      # idle window restarts
        info = _u(p, 4.9)                               # move budget used -> rotate
        self.assertEqual(info["mode"], ROTATE)

    def test_blocked_path_rotates_small_angle(self):
        p = _pol()
        info = _u(p, 1.0, forward_blocked=True)
        self.assertEqual(info["mode"], NORMAL)
        info = _u(p, 1.9, forward_blocked=True)
        self.assertEqual(info["mode"], ROTATE)
        self.assertAlmostEqual(info["rot_yaw"], math.radians(20.0), places=3)
        self.assertAlmostEqual(info["rotate_w"], 0.5)

    def test_loss_then_local_recovery_bounded(self):
        p = _pol(search_reobserve_sec=1.0)
        info = _u(p, 1.0, locked=True, model_stop=False, traj_stalled=False)
        self.assertEqual(info["mode"], REOBSERVE)
        info = _u(p, 2.5, locked=True, model_stop=False, traj_stalled=False)
        self.assertEqual(info["mode"], ROTATE)          # bias observation 1
        p.finish_action(clear_lost=False)
        info = _u(p, 3.0, locked=True, model_stop=False, traj_stalled=False)
        self.assertEqual(info["mode"], ROTATE)          # bias observation 2
        p.finish_action(clear_lost=False)
        info = _u(p, 3.5, locked=True, model_stop=False, traj_stalled=False)
        self.assertEqual(info["mode"], MOVE)            # short local step
        self.assertLessEqual(info["move_dist"], 0.5)
        p.finish_action(clear_lost=False)
        info = _u(p, 4.0, locked=True, model_stop=False, traj_stalled=False)
        self.assertEqual(info["mode"], MOVE)            # second local step
        p.finish_action(clear_lost=False)
        info = _u(p, 4.5, locked=True, model_stop=False, traj_stalled=False)
        self.assertTrue(info["exhausted"])              # bounded: replan afterwards

    def test_total_time_budget(self):
        p = _pol(search_total_s=2.0, search_max_moves=99)
        _u(p, 1.0)
        info = _u(p, 3.5)                               # 2.5s > total
        self.assertTrue(info["exhausted"])


if __name__ == "__main__":
    unittest.main()
