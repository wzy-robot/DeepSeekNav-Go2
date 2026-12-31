"""Unit tests for the executor-driven arm / sit / disarm service state machine.

The sequencer (DeepSeekNavNode._seq_tick / _start_*_sequence) issues one
``call_async`` per step on the ROS executor and polls the Future, so a service
Client is touched ONLY inside ``_seq_tick``.  These tests drive the state machine
with mock service clients + mock Futures + a controllable monotonic clock and
assert: success path, per-step failure, step & overall timeout, mid-way failure
never reaching ``set_auto(True)``, duplicate ARM suppression, the stand->walk->
set_auto order, and that no client call ever happens outside ``_seq_tick``.

Run under the ROS env (rclpy + std_srvs available):
  source /opt/ros/humble/setup.bash
  PYTHONPATH=$ROS_PY:repo python -m pytest tests/test_arm_sequence.py
"""
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepseeknav.nodes import nav_node as nn           # noqa: E402
from deepseeknav.nodes.nav_node import DeepSeekNavNode  # noqa: E402


class _FakeTime:
    def __init__(self):
        self.t = 1000.0

    def monotonic(self):
        return self.t


class _Resp:
    def __init__(self, success, message=""):
        self.success = success
        self.message = message


class _Future:
    def __init__(self, behaviour, resp):
        self._behaviour = behaviour      # 'ok' | 'fail' | 'never'
        self._resp = resp

    def done(self):
        return self._behaviour in ("ok", "fail")

    def result(self):
        return self._resp


class _Client:
    def __init__(self, name, behaviour, calls, guard):
        self.name = name
        self.behaviour = behaviour       # default behaviour for issued calls
        self.calls = calls
        self.guard = guard

    def service_is_ready(self):
        return True

    def call_async(self, req):
        # executor discipline: a client is ONLY touched while _seq_tick runs
        assert self.guard["in_tick"], f"client {self.name} touched outside _seq_tick"
        self.calls.append((self.name, getattr(req, "data", None)))
        if self.behaviour == "ok":
            return _Future("ok", _Resp(True, "ok"))
        if self.behaviour == "fail":
            return _Future("fail", _Resp(False, "refused"))
        return _Future("never", _Resp(False, "pending"))


class _Logger:
    def info(self, *a, **k): pass
    def warn(self, *a, **k): pass
    def error(self, *a, **k): pass


def _harness(behaviours):
    """Build a bare node exposing only the sequencer surface under test."""
    node = object.__new__(DeepSeekNavNode)
    node._seq = None
    node._allow_motion = False
    node._sit_latched = False
    node._search_since = None
    node._fault_since = None
    node.get_logger = lambda: _Logger()
    node._publish_status = lambda: None
    calls = []
    guard = {"in_tick": False}
    node._srv_stand = _Client("stand", behaviours.get("stand", "ok"), calls, guard)
    node._srv_walk = _Client("walk", behaviours.get("walk", "ok"), calls, guard)
    node._srv_set_auto = _Client("set_auto", behaviours.get("set_auto", "ok"), calls, guard)
    node._srv_stop = _Client("stop", behaviours.get("stop", "ok"), calls, guard)
    node._srv_sit = _Client("sit", behaviours.get("sit", "ok"), calls, guard)
    node._calls = calls
    node._guard = guard
    return node


def _drive(node, clock, dt=0.5, max_steps=500):
    """Tick the sequencer with the executor, advancing the fake clock."""
    guard = node._guard
    for _ in range(max_steps):
        guard["in_tick"] = True
        try:
            node._seq_tick()
        finally:
            guard["in_tick"] = False
        clock.t += dt
        if node._seq is None:
            return
    raise AssertionError("sequence did not finish within budget")


def _tick(node):
    """One guarded executor tick (mirrors _drive's single step)."""
    node._guard["in_tick"] = True
    try:
        node._seq_tick()
    finally:
        node._guard["in_tick"] = False


class ArmSequenceTest(unittest.TestCase):
    def setUp(self):
        self.clock = _FakeTime()
        self._saved_time = nn.time
        nn.time = self.clock

    def tearDown(self):
        nn.time = self._saved_time

    def test_success_sets_allow_motion_and_order(self):
        node = _harness({})
        node._start_arm_sequence()
        _drive(node, self.clock)
        names = [c[0] for c in node._calls]
        self.assertEqual(names, ["stand", "walk", "set_auto"])
        auto = [c for c in node._calls if c[0] == "set_auto"][0]
        self.assertIs(auto[1], True)
        self.assertTrue(node._allow_motion)
        self.assertIsNone(node._seq)

    def test_midway_failure_aborts_before_set_auto(self):
        node = _harness({"walk": "fail"})
        node._start_arm_sequence()
        _drive(node, self.clock)
        names = [c[0] for c in node._calls]
        self.assertNotIn("set_auto", names)
        self.assertFalse(node._allow_motion)

    def test_step_timeout_aborts(self):
        node = _harness({"walk": "never"})
        node._start_arm_sequence()
        # big clock jumps so the walk step trips its 6s step timeout
        _drive(node, self.clock, dt=4.0)
        names = [c[0] for c in node._calls]
        self.assertNotIn("set_auto", names)
        self.assertFalse(node._allow_motion)

    def test_overall_timeout_aborts(self):
        node = _harness({"stand": "never"})
        node._start_arm_sequence()
        _drive(node, self.clock, dt=5.0)   # stand never resolves -> overall 30s
        self.assertFalse(node._allow_motion)
        self.assertIsNone(node._seq)

    def test_duplicate_arm_requests_ignored(self):
        node = _harness({})
        msg_on = types.SimpleNamespace(data=True)
        node._on_arm(msg_on)
        self.assertIsNotNone(node._seq)          # sequence in flight
        _tick(node)
        calls0 = len(node._calls)                # after 'stand' issued
        # a second arm ON while one is running must be a no-op
        self.clock.t += 0.1
        node._on_arm(msg_on)
        self.assertEqual(len(node._calls), calls0)
        # once armed, a further arm ON is ignored
        _drive(node, self.clock)
        self.assertTrue(node._allow_motion)
        before = len(node._calls)
        node._on_arm(msg_on)
        self.assertIsNone(node._seq)
        self.assertEqual(len(node._calls), before)

    def test_set_auto_true_is_last_step(self):
        node = _harness({})
        node._start_arm_sequence()
        _drive(node, self.clock)
        names = [c[0] for c in node._calls]
        self.assertEqual(names[-1], "set_auto")

    def test_sit_sequence_order_and_latch(self):
        node = _harness({})
        node._allow_motion = True
        node._start_sit_sequence("unit")
        _drive(node, self.clock)
        names = [c[0] for c in node._calls]
        self.assertEqual(names, ["set_auto", "stop", "sit"])
        auto = [c for c in node._calls if c[0] == "set_auto"][0]
        self.assertIs(auto[1], False)
        self.assertFalse(node._allow_motion)
        self.assertTrue(node._sit_latched)

    def test_disarm_sequence(self):
        node = _harness({})
        node._allow_motion = True
        node._start_disarm_sequence("unit")
        _drive(node, self.clock)
        names = [c[0] for c in node._calls]
        self.assertEqual(names, ["set_auto", "stop"])
        self.assertFalse(node._allow_motion)


if __name__ == "__main__":
    unittest.main(verbosity=2)
