"""Geodesic rotation checks: quaternion sign and Euler wrapping invariant."""
import numpy as np
from scipy.spatial.transform import Rotation


def rotation_distance_deg(initial, target):
    rotations=Rotation.from_matrix(np.asarray([initial,target]))
    return float(np.degrees((rotations[0].inv()*rotations[1]).magnitude()))


def rotation_path_metrics(matrices):
    rotations=Rotation.from_matrix(np.asarray(matrices))
    net=float(np.degrees((rotations[0].inv()*rotations[-1]).magnitude()))
    path=float(np.degrees((rotations[:-1].inv()*rotations[1:]).magnitude()).sum()) if len(rotations)>1 else 0.0
    return {'net_rotation_deg':net,'angular_path_deg':path,'excess_rotation_deg':max(0.0,path-net)}


def rotation_metrics_over_intervals(times,matrices,intervals):
    """Measure a complete named phase, invariant to waypoint subdivision."""
    times=np.asarray(times);selected=np.zeros(len(times),dtype=bool);segments=0
    for begin,end in intervals:
        mask=(times>=begin)&(times<end)
        if np.any(mask):selected|=mask;segments+=1
    count=int(np.count_nonzero(selected))
    if count<2:return None
    return dict(rotation_path_metrics(np.asarray(matrices)[selected]),samples=count,segments=segments)


def command_tracking_quality(packets,control_hz=30,max_step_rad=.05):
    """Check next-control-sample references against the online feedback limit."""
    dt=1./control_hz;begin=max(a['timestamp'][0] for a in packets.values())
    end=min(a['timestamp'][-1] for a in packets.values())-dt
    times=np.arange(begin,end,dt)
    if len(times)<2:raise ValueError('Not enough samples for the online command compatibility check')
    result={}
    for side,a in packets.items():
        state=np.stack([np.interp(times,a['timestamp'],a['joint_positions'][:,i]) for i in range(6)],axis=1)
        target=np.stack([np.interp(times+dt,a['timestamp'],a['master_qpos'][:,i]) for i in range(6)],axis=1)
        error=abs(target-state);clipped=np.max(error,axis=1)>max_step_rad+1e-4
        result[side]={'maximum_next_command_feedback_gap_rad':float(error.max()),
                      'clipped_frame_fraction':float(np.mean(clipped)),
                      'online_step_limit_rad':max_step_rad,'control_hz':control_hz}
    return result
