import math
from deepseeknav.target_memory import TargetMemory
from deepseeknav.geometry import TimedPose

def memory():
    return TargetMemory(target_position_odom=(2.,0.,0.),last_seen_mono=0.,
                        last_valid_odom_pose=TimedPose(0,0.,0.,0.),
                        target_position_covariance=[[.04,0.],[0.,.04]])

def test_stationary_covariance_is_independent_of_poll_count():
    one,many=memory(),memory()
    pose=TimedPose(0,0.,0.,0.)
    one.propagate_to(10.,pose)
    for i in range(1,201):many.propagate_to(i/20.,pose)
    assert math.isclose(one.covariance_trace_m2(),many.covariance_trace_m2(),abs_tol=1e-10)
    assert math.isclose(many.covariance_trace_m2(),.26,abs_tol=1e-10)

def test_repeated_timestamp_does_not_add_variance():
    mem=memory();pose=TimedPose(0,0.,0.,0.)
    mem.propagate_to(5.,pose);before=mem.covariance_trace_m2()
    for _ in range(100):mem.propagate_to(5.,pose)
    assert mem.covariance_trace_m2()==before

def test_unconfirmed_candidate_does_not_gain_infinite_age_variance():
    mem=TargetMemory(target_position_odom=(2.,0.,0.))
    mem.propagate_to(100.)
    assert math.isfinite(mem.covariance_trace_m2())
