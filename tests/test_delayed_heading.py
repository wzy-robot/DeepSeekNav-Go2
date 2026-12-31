import asyncio
from deepseeknav.engine import NavEngine
from deepseeknav.geometry import TimedPose
from tests.test_explore_arch import FakeAPI, FakeFast, _settings, _sensors

def run_delayed(yaw):
    engine=NavEngine(_settings(),FakeAPI(),clock=lambda:100.1)
    class DelayedFast(FakeFast):
        def request_chunk(self,*args):
            result=super().request_chunk(*args)
            engine.ingest_odom(TimedPose(int(100.1e9),0.,0.,yaw),0.,0.)
            return result
    engine.fast=DelayedFast()
    engine.set_instruction('go to the blue jug')
    _sensors(engine,100.)
    asyncio.run(engine.plan_now())
    asyncio.run(engine.infer_once_explore(100.1))
    return engine

def test_delayed_reply_after_large_turn_is_not_reanchored():
    engine=run_delayed(.7)
    assert engine.last_infer_result=='stale_heading'
    assert engine.seq==0
    assert engine.stale_replies==1
    assert engine.locked_opos_px is None

def test_small_heading_change_keeps_valid_reply():
    engine=run_delayed(.05)
    assert engine.last_infer_result=='ok'
    assert engine.seq==1
