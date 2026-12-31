from deepseeknav.engine import NavEngine
from deepseeknav.geometry import TimedPose
from tests.test_explore_arch import _settings, FakeAPI


def test_local_paths_use_ros_epoch_and_keep_monotonic_freshness():
    e=NavEngine(_settings(),FakeAPI(),clock=lambda:100.)
    ros=1798427000.
    e.ingest_odom(TimedPose(int(ros*1e9),0.,0.,0.),0.,0.)
    e._target_memory_control_ready=lambda now:True
    e.target_memory_body_xy=lambda:(2.,0.)
    e.target_memory.target_confidence=.9
    paths=[e._build_move_snapshot(100.,.5),
           e._build_memory_approach_snapshot(100.),
           e._build_sweep_snapshot(100.,.3)]
    for path in paths:
        assert path.received_mono==100.
        assert path.start_time>ros
        assert path.end_time>ros
        e.tracker.reset()
        result=e.tracker.step(path,e.odom_pose,ros,remaining_m=path.remaining_distance_from(e.odom_pose,ros))
        assert result.reason!='TRAJECTORY_EXHAUSTED'
