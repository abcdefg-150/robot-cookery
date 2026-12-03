"""One C2 time law through tool-entry waypoints; full validation is mandatory."""
import numpy as np
import transforms3d as t3d

from scripts.w1_dual_trajectory import smooth_trajectory,stretch_trajectory


def continuous_joint_route(segments,velocity_limits,acceleration_limits):
    """Join geometric knots before time scaling, rather than stopped trajectories."""
    joined=[]
    for segment in segments:
        segment=np.asarray(segment,dtype=float)
        if segment.ndim!=2 or not len(segment) or not np.isfinite(segment).all():
            raise ValueError('Expected nonempty finite joint-knot segments')
        if joined and not np.allclose(joined[-1],segment[0],atol=1e-8,rtol=0):
            raise ValueError('Disconnected joint route')
        for q in segment:
            if not joined or np.linalg.norm(q-joined[-1])>1e-9:joined.append(q.copy())
    if len(joined)<2:raise ValueError('Tool route contains no motion')
    joined=np.asarray(joined)
    # Parameterize geometry by joint travel instead of IK sample density.
    # Very close, noisy IK knots otherwise create large artificial derivatives.
    distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(joined,axis=0)/np.asarray(velocity_limits),axis=1))]
    plan=smooth_trajectory(joined,np.asarray(velocity_limits),
                           np.asarray(acceleration_limits),jerk_limits=8.,knot_parameters=distance/distance[-1])
    plan.update(tool_entry_continuous=True,tool_entry_joint_knots=len(joined),
                intermediate_command_stops=0)
    return plan


def plan_tool_entry(task,side,waypoints,start=None,max_duration=10.,min_duration=0.):
    """Build a single branch, then check its complete interpolated trajectory."""
    from envs.robot.cartesian_trajectory import cartesian_knots
    co=task.dual_coordinator;planner=getattr(task.robot,side+'_planner')
    current=co._q(side) if start is None else np.asarray(start);segments=[]
    for position,rotation in waypoints:
        tcp=co._object_tcp(side,position,rotation)
        virtual=np.r_[tcp[:3,3]-tcp[:3,:3]@[.12,0,0],t3d.quaternions.mat2quat(tcp[:3,:3])]
        ee=task.robot._trans_from_gripper_to_endlink(virtual,arm_tag=side)
        base=planner.robot_origion_pose
        p,q=planner._trans_from_world_to_base(np.r_[base.p,base.q],np.r_[ee.p,ee.q])
        knots=cartesian_knots(planner.pose_ik,current,np.asarray(p)+planner.frame_bias,q)
        if knots is None:return None
        segments.append(knots);current=knots[-1]
    if not segments:return None
    candidates=[]
    # Preserve every pose waypoint. Additional geometric samples are guides,
    # not individually stopped targets; compare sparse and denser safe curves.
    for guides in (0,1,2,4):
        sampled=[]
        for segment in segments:
            ids=np.unique(np.rint(np.linspace(0,len(segment)-1,guides+2)).astype(int))
            sampled.append(segment[ids])
        plan=continuous_joint_route(sampled,planner.trajectory_velocity_limits,planner.trajectory_acceleration_limits)
        if plan['duration_s']<min_duration:
            plan=stretch_trajectory(plan,min_duration)
            plan['all_control_samples_collision_checked']=False
        if plan['duration_s']>max_duration:
            print('[W1 entry candidate]',guides,plan['duration_s'],'duration rejected',flush=True)
            continue
        # Validate the new interpolated path, including possible overshoot.
        if not co._validate(side,plan):
            if getattr(task,'keep_failed_tool_plan',False):task.last_failed_tool_plan=plan
            print('[W1 entry candidate]',guides,plan['duration_s'],'path rejected',plan.get('validation_failure'),flush=True)
            continue
        print('[W1 entry candidate]',guides,plan['duration_s'],'accepted',flush=True)
        plan.update(tool_entry_pose_waypoints=len(waypoints),tool_entry_guides_per_segment=guides)
        candidates.append(plan)
    return min(candidates,key=lambda x:x['duration_s']) if candidates else None
