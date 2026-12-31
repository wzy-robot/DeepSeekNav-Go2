import asyncio
from types import SimpleNamespace
from deepseeknav.engine import NavEngine
from deepseeknav.target_memory import TargetMemory
from deepseeknav.protocol import parse_plan_payload
from tests.test_explore_arch import FakeAPI, FakeFast, _settings, _sensors


def sub(text, kind='APPROACH'):
    return SimpleNamespace(type=kind, instruction=text)


def test_recovery_same_jug_keeps_association():
    assert NavEngine._same_recovery_target(
        sub('Approach the blue water jug under the wooden shelf. Avoid obstacles.'),
        sub('Go to the blue water jug under the wooden shelf.'))


def test_recovery_new_object_does_not_keep_association():
    assert not NavEngine._same_recovery_target(sub('Approach the blue water jug'), sub('Approach the office door'))
    assert not NavEngine._same_recovery_target(sub('Approach the blue water jug'), sub('Turn left', 'TURN_LEFT'))


def test_same_target_replan_keeps_metric_memory_but_not_old_pixels():
    e=NavEngine(_settings(),FakeAPI(),clock=lambda:100.)
    e.set_instruction('approach the blue water jug')
    old=sub('Approach the blue water jug')
    plan=parse_plan_payload({'mission_id':e.mission_id,'goal':e.task_instruction,'subtasks':[{'id':1,'type':'APPROACH','instruction':old.instruction}]})
    async def replan(*args): return plan
    e.planner=SimpleNamespace(current=old, results=[], replan=replan)
    mem=TargetMemory(identity_locked=True, target_identity='blue water jug')
    e.target_memory=mem
    e.locked_opos_px=(120,200)
    e._visual_tracking=True
    asyncio.run(e._replan_after_error(100.,None,'tracking_lost'))
    assert e.target_memory is mem
    assert e.target_memory.identity_locked
    assert e.locked_opos_px is None
    assert not e._visual_tracking
    assert e._vis_lost_mono==100.
    e.set_instruction('new office door task', force_new=True)
    assert not e.target_memory.identity_locked


def test_cancel_during_inference_cannot_restore_trajectory():
    e=NavEngine(_settings(),FakeAPI(),clock=lambda:100.1)
    class CancelFast(FakeFast):
        def request_chunk(self,*args):
            result=super().request_chunk(*args)
            e.set_instruction('')
            return result
    e.fast=CancelFast()
    e.set_instruction('approach blue water jug')
    _sensors(e,100.)
    asyncio.run(e.plan_now())
    asyncio.run(e.infer_once_explore(100.1))
    assert e.state[0]=='IDLE'
    assert e.last_infer_result=='stale_task_reply'
    assert e.seq==0
