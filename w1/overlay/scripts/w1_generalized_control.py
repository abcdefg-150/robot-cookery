"""Reachable arm assignment and paired/single food batches with v7 safeguards."""
import numpy as np
import transforms3d as t3d
from .w1_dual_control import DualFoodCoordinator
from .w1_generalized_scene import FOOD_ORDER,LEGACY_OWNER,choose_assignment


class GeneralizedFoodCoordinator(DualFoodCoordinator):
    def __init__(self,task):
        super().__init__(task);self.staging_adjustments=[];self.planned_object_rotations={};self.clearance_home_returns=[];self.release_replans=[]

    def _plan(self,side,tcp,start=None):
        plan=super()._plan(side,tcp,start)
        if plan is None or plan['duration_s']<=8. or self.task.held_entity.get(side) is not None:return plan
        # Cartesian continuation near a wrist limit can produce a very slow
        # empty-hand return. Compare a smooth joint path to the same endpoint,
        # retaining every collision, rotation-loop and dynamics check.
        from .w1_dual_trajectory import smooth_trajectory
        planner=getattr(self.task.robot,f'{side}_planner')
        direct=smooth_trajectory(np.stack([plan['position'][0],plan['position'][-1]]),
            np.asarray(planner.trajectory_velocity_limits),np.asarray(planner.trajectory_acceleration_limits),jerk_limits=8.)
        if direct['duration_s']<.75*plan['duration_s'] and self._validate(side,direct):
            direct['empty_hand_joint_shortcut']=True
            direct['_empty_hand_fallback']=plan
            return direct
        # A straight joint shortcut may sweep the pan. Compare a short
        # outward Cartesian waypoint, preserving the same home pose and
        # checking the entire combined rotation path and control samples.
        from scipy.spatial.transform import Rotation,Slerp
        poses=self.checker.spheres(side,plan['position'][[0,-1]],return_poses=True)[1]['link6'].copy()
        poses[:,:3,3]+=poses[:,:3,:3]@np.array([0,0,.2466])
        poses[:,:3,:3]=poses[:,:3,:3]@t3d.euler.euler2mat(0,-np.pi/2,0)
        orientations=Slerp([0,1],Rotation.from_matrix(poses[:,:3,:3]))
        offsets=((.08,-.04,0.),(.04,-.04,.04),(.08,-.08,.05),(0.,-.10,.04),(.04,-.08,0.))
        for alpha in (.5,.33,.67):
            for lateral,back,lift in offsets:
                position=(1-alpha)*poses[0,:3,3]+alpha*poses[1,:3,3]
                position+=np.array([lateral if side=='right' else -lateral,back,lift])
                first=super()._plan(side,self._tcp(position,orientations(alpha).as_matrix()),start=plan['position'][0])
                if first is None:continue
                second=super()._plan(side,tcp,start=first['position'][-1])
                if second is None or first['duration_s']+second['duration_s']>=.75*plan['duration_s']:continue
                combined=dict(first)
                for field in ('position','velocity','acceleration','jerk'):
                    combined[field]=np.concatenate([first[field],second[field][1:]],axis=0)
                combined['duration_s']=first['duration_s']+second['duration_s']
                if not self._validate(side,combined):continue
                combined.update(empty_hand_detour={'alpha':alpha,'offset_m':[lateral,back,lift],
                    'original_duration_s':plan['duration_s']},_empty_hand_fallback=plan)
                return combined
        return plan

    def _object_plan(self,kind,side,position):
        plan,rotation=super()._object_plan(kind,side,position)
        self.planned_object_rotations[side]=rotation
        return plan,rotation

    def _right_release_lookahead(self,plans):
        task=self.task;kind=task.grasp_intents['right'];xy=task.transfer_plans[kind]['target_xy']
        task.release_height_hints.pop(kind,None)
        rotation=self.planned_object_rotations['right']
        p,r=task._food_release_target(kind,'right',xy,rotation=rotation,require_reachable=False)
        for extra in (0.,.01,.02,.03,.04,.05):
            candidate=p+[0,0,extra]
            task.open_gripper_clearance=True
            try:lower=self._plan('right',self._object_tcp('right',candidate,r),start=plans['right']['position'][-1])
            finally:task.open_gripper_clearance=False
            if lower is None:continue
            left=np.repeat(plans['left']['position'][-1:],len(lower['position']),axis=0)
            if self.checker.clearance(left,lower['position'],open_gripper=True)<self.checker.margin:continue
            task.release_height_hints[kind]=float(candidate[2]);return True
        return False

    def _execute(self,label,plans,states):
        if not (label.endswith('_TRANSFER') and set(plans)=={'left','right'}):
            before=self.task._record_step
            try:result=super()._execute(label,plans,states)
            except RuntimeError as error:
                # Paired checking can reject a individually clear shortcut.
                # Fall back only before any physical step has executed.
                if self.task._record_step!=before or not str(error).startswith(('Dual sweep collision:','Synchronized path invalid:')):
                    raise
                if not any(p and '_empty_hand_fallback' in p for p in plans.values()):raise
                plans={s:p.get('_empty_hand_fallback',p) for s,p in plans.items()}
                result=super()._execute(label,plans,states)
            if any(p.get('empty_hand_joint_shortcut') for p in plans.values()):
                self.executed[-1]['empty_hand_joint_shortcuts']=[s for s,p in plans.items() if p.get('empty_hand_joint_shortcut')]
            if any(p.get('empty_hand_detour') for p in plans.values()):
                self.executed[-1]['empty_hand_detours']={s:p['empty_hand_detour'] for s,p in plans.items() if p.get('empty_hand_detour')}
            if any(p.get('vertical_food_lift_m') for p in plans.values()):
                self.executed[-1]['vertical_food_lift_m']={s:p['vertical_food_lift_m'] for s,p in plans.items() if p.get('vertical_food_lift_m')}
            self.clearance_home_returns.extend({'stage':label,'arm':s} for s,p in plans.items() if p.get('pan_clearance_home_return'))
            return result
        kind=self.task.grasp_intents['left']
        for choice in (None,(-.18,-.055,.065),(-.20,-.065,.065),(-.20,-.08,.085),(-.22,-.08,.10)):
            try:
                if choice is None:candidate=plans;position=None
                else:
                    dx,dy,lift=choice;position=np.r_[self.task.pot_center[:2]+[dx,dy],self.task.pot_rim+lift]
                    plan,_=self._object_plan(kind,'left',position);candidate=dict(plans,left=plan)
                if not self._right_release_lookahead(candidate):continue
                super()._execute(label,candidate,states)
            except RuntimeError as error:
                if str(error).startswith(('Dual sweep collision:','No smooth low-rotation object path:')):continue
                raise
            if position is not None:self.staging_adjustments.append({'stage':label,'food':kind,'left_staging_position':position.tolist()})
            return
        raise RuntimeError('No collision-free paired transport staging: '+label)

    def _refresh_food_grasps(self,names,configs):
        # The props may settle/roll during the several-second approach.
        # Refit the real hull at the last observed pose before descending.
        self.task.refresh_grasp_pose=True
        try:return {side:self.task._select_grasp(kind,side) for side,kind in names.items()}
        finally:self.task.refresh_grasp_pose=False

    def _release_rotations(self,rotation):
        yield 0.,rotation
        for angle in (.01,.03,.06,.10):
            for r in ((0,0,angle),(0,0,-angle),(angle,0,0),(-angle,0,0),(0,angle,0),(0,-angle,0)):
                yield angle,t3d.euler.euler2mat(*r)@rotation

    def _left_release_lookahead(self,kind,position,rotation,start):
        # Use the same small orientation alternatives as actual lowering.
        # Testing only the nominal wrist branch can falsely reject entry
        # before the contact-pose lowering controller gets to run.
        task=self.task
        for angle,r in self._release_rotations(rotation):
            p,r=task._food_release_target(kind,'left',position[:2],rotation=r,require_reachable=False)
            p[2]=max(float(p[2]),float(position[2]))
            for extra in (0.,.005,.01,.02,.03,.04,.05,.06):
                candidate=p+[0,0,extra]
                plan=self._plan('left',self._object_tcp('left',candidate,r),start=start)
                if plan is None:continue
                task.open_gripper_clearance=True
                try:clear=task._path_clear('left',plan['position'][-1:])
                finally:task.open_gripper_clearance=False
                if clear:return plan,candidate
        return None,position

    def _move(self,label,targets,states):
        plans={}
        for side,target in targets.items():
            kind=self.task.grasp_intents.get(side)
            cache=self.task.grasp_route_cache.get((kind,side))
            if label.endswith('_LIFT') and kind in FOOD_ORDER:
                fingers={'g2_left_link':0.,'g2_right_link':0.}
                links=getattr(self.task.robot,side+'_entity').get_links()
                for contact in self.task.scene.get_contacts():
                    if not any(body.entity.name==kind for body in contact.bodies):continue
                    impulse=sum(float(np.linalg.norm(point.impulse)) for point in contact.points)
                    for body in contact.bodies:
                        if body in links and body.entity.name in fingers:fingers[body.entity.name]+=impulse
                if min(fingers.values())<.001:
                    raise RuntimeError(f'No reliable bilateral contact before lifting {kind}: {fingers}')
                # Clear the supporting surface vertically before lateral
                # transport. A diagonal initial lift can roll a curved
                # pepper against the table even with a firm contact grasp.
                vertical=self.task._tcp_matrix(side).copy();vertical[2,3]+=.04
                first=self._plan(side,vertical,start=self._q(side));plans[side]=None
                if first is None:continue
                second=self._plan(side,target,start=first['position'][-1])
                if second is None:continue
                combined=dict(first)
                for field in ('position','velocity','acceleration','jerk'):
                    combined[field]=np.concatenate([first[field],second[field][1:]],axis=0)
                combined.update(duration_s=first['duration_s']+second['duration_s'],vertical_food_lift_m=.04)
                if self._validate(side,combined):plans[side]=combined
            elif label.endswith('_LOWER') and kind in FOOD_ORDER:
                # Re-observed contact grasps can differ slightly from the
                # predicted grip used before pan entry. Recheck the actual
                # branch and the final finger opening. Yaw is unconstrained;
                # a small tilt can avoid a wrist limit after grip settling.
                peer='left' if side=='right' else 'right';plans[side]=None
                goal=target@self.task.held_frames[side]
                for angle,rotation in self._release_rotations(goal[:3,:3]):
                    p,r=self.task._food_release_target(kind,side,goal[:2,3],rotation=rotation,require_reachable=False)
                    p[2]=max(float(p[2]),float(goal[2,3]))
                    for extra in (0.,.005,.01,.02,.03,.04,.05,.06):
                        candidate=self._object_tcp(side,p+[0,0,extra],r)
                        plan=self._plan(side,candidate,start=self._q(side))
                        if plan is None:continue
                        self.task.open_gripper_clearance=True
                        try:opening_clear=self.task._path_clear(side,plan['position'][-1:])
                        finally:self.task.open_gripper_clearance=False
                        if not opening_clear:continue
                        pair={side:plan['position'][-1:],peer:self._q(peer)[None]}
                        if self.checker.clearance(pair['left'],pair['right'],open_gripper=True)<self.checker.margin:continue
                        plans[side]=plan
                        self.task.placement_release_heights[kind]=float(p[2]+extra)
                        if extra or angle:self.release_replans.append({'stage':label,'food':kind,'extra_height_m':extra,
                            'orientation_adjustment_deg':float(np.degrees(angle))})
                        break
                    if plans[side] is not None:break
            elif label.endswith('_APPROACH') and cache is not None and np.allclose(cache['target'],target,atol=1e-6) and np.allclose(cache['plan']['position'][0],self._q(side),atol=1e-6):
                plans[side]=cache['plan']
            else:plans[side]=self._plan(side,target)
        self._execute(label,plans,states)

    def _assignment(self):
        task=self.task;feasible={};evidence={}
        for kind in FOOD_ORDER:
            x=float(task.foods[kind].pose.p[0]);preferred='left' if x<0 else 'right'
            order=(preferred,'right' if preferred=='left' else 'left')
            for side in order:
                if side!=preferred and abs(x)>.10 and feasible.get((kind,preferred),False):
                    feasible[kind,side]=False
                    evidence[kind+'/'+side]={'evaluated':False,'reason':'Preferred nearby arm has a verified grasp'}
                    continue
                try:
                    task._select_grasp(kind,side);feasible[kind,side]=True
                    evidence[kind+'/'+side]={'evaluated':True,'reachable':True}
                except RuntimeError as error:
                    feasible[kind,side]=False;evidence[kind+'/'+side]={'evaluated':True,'reachable':False,'reason':str(error)}
        assignment,cost=choose_assignment({k:task.foods[k].pose.p[:2] for k in FOOD_ORDER},feasible)
        task.scene_sample['assignment']=assignment
        task.generalized_assignment=assignment;task.grasp_assignment_checks={'candidates':evidence,'selected_cost':cost}
        print('[W1 assignment]',assignment,flush=True)
        return assignment

    def _retreat_plans(self,side):
        yield from super()._retreat_plans(side)
        actual=self.task._tcp_matrix(side);home=self.task.home_targets[side]
        r=t3d.quaternions.quat2mat(home[3:]);target=self._tcp(np.asarray(home[:3])+r@[.12,0,0],r)
        for offset in ([0,0,.10],[.035 if side=='right' else -.035,0,.10]):
            lifted=actual.copy();lifted[:3,3]+=offset
            first=self._plan(side,lifted)
            if first is None:continue
            second=self._plan(side,target,start=first['position'][-1])
            if second is None:continue
            combined=dict(first)
            for field in ('position','velocity','acceleration','jerk'):
                combined[field]=np.concatenate([first[field],second[field][1:]],axis=0)
            combined.update(duration_s=first['duration_s']+second['duration_s'],pan_clearance_home_return=True)
            if self._validate(side,combined):yield combined

    def _slot(self,kind,side):
        configured = getattr(self.task, 'pan_release_offsets', {})
        if kind in configured:
            return self.task.pot_center[:2] + np.asarray(configured[kind], dtype=float)
        original={'green_pepper':[-.025,-.025],'small_pepper':[.060,-.025],
                  'eggplant':[-.055,-.015],'potato':[.030,.065]}
        alternate={'green_pepper':[.020,-.025],'small_pepper':[-.055,-.040],
                   'eggplant':[.025,-.035],'potato':[-.025,.055]}
        return self.task.pot_center[:2]+np.asarray((original if side==LEGACY_OWNER[kind] else alternate)[kind])

    def _single(self,index,kind,side):
        task=self.task;config=task._select_grasp(kind,side);task.grasp_intent=None;task.grasp_intents={side:kind}
        prefix=f'PAIR_{index}';state=lambda phase:{side:kind.upper()+'_'+phase}
        start=task.foods[kind].pose.p.copy();r=t3d.euler.euler2mat(*config['grasp_rotation_rpy'])
        self._move(prefix+'_APPROACH',{side:self._tcp(start+config['approach_offset'],r)},state('APPROACH'))
        self._grippers(prefix+'_OPEN',{side:1.},state('APPROACH'))
        config=self._refresh_food_grasps({side:kind},{side:config})[side];r=t3d.euler.euler2mat(*config['grasp_rotation_rpy'])
        start=task.foods[kind].pose.p.copy()
        self._move(prefix+'_DESCEND',{side:self._tcp(start+config['grasp_offset'],r)},state('DESCEND'))
        self._grippers(prefix+'_GRASP',{side:0.},state('GRASP'))
        task.held_entity[side]=task.foods[kind];task._remember_grasp(side,task.foods[kind]);lift=task.foods[kind].pose.p.copy()
        self._move(prefix+'_LIFT',{side:self._object_tcp(side,lift+config['lift_vector'],task.foods[kind].pose.to_transformation_matrix()[:3,:3])},state('LIFT'))
        task._wait(.2);task.pick_checks[kind]=bool(task.foods[kind].pose.p[2]>lift[2]+.07)
        if not task.pick_checks[kind]:raise RuntimeError('Physical singleton grasp failed: '+kind)
        task._remember_grasp(side,task.foods[kind]);xy=self._slot(kind,side)
        begin=task.foods[kind].pose.to_transformation_matrix()[:3,:3]
        plan,rotation=self._object_plan(kind,side,np.r_[xy,task.pot_rim+.065])
        from .w1_motion_quality import rotation_distance_deg
        task.transfer_plans[kind]={'orientation_change_deg':rotation_distance_deg(begin,rotation),'yaw_constrained':False,'target_xy':xy.tolist()}
        self._execute(prefix+'_TRANSFER',{side:plan},state('TRANSFER'))
        p,r=task._food_release_target(kind,side,xy)
        self._move(prefix+'_LOWER',{side:self._object_tcp(side,p,r)},state('RELEASE'))
        self._grippers(prefix+'_RELEASE',{side:1.},state('RELEASE'))
        task.held_entity[side]=None;task.grasp_intents={};task._wait(.2)
        self._execute(prefix+'_RETREAT',{side:self._retreat_plan(side)},state('RETREAT'))
        task._wait(.3)
        if not task._food_inside(kind):raise RuntimeError('Singleton food outside pan: '+kind)

    def run(self):
        task=self.task;owners=self._assignment();queues={side:[k for k in FOOD_ORDER if owners[k]==side] for side in ('left','right')};index=0
        # Record the actual batch identities for frame-aligned language labels.
        task.scene_sample['food_batches']=[]
        last={side:queues[side][-1] if queues[side] else None for side in queues}
        while queues['left'] or queues['right']:
            index+=1
            if queues['left'] and queues['right']:
                left=queues['left'].pop(0);right=queues['right'].pop(0)
                task.scene_sample['food_batches'].append([left,right])
                self._pair(index,left,right,self._slot(left,'left'),self._slot(right,'right'))
            else:
                side='left' if queues['left'] else 'right';kind=queues[side].pop(0)
                task.scene_sample['food_batches'].append([kind,None] if side=='left' else [None,kind])
                self._single(index,kind,side)
        targets={}
        for side in ('left','right'):
            home=task.home_targets[side];r=t3d.quaternions.quat2mat(home[3:]);targets[side]=self._tcp(np.asarray(home[:3])+r@[.12,0,0],r)
        self._move('PAIR_FINAL_PARK',targets,{s:last[s].upper()+'_PARK' if last[s] else 'IDLE' for s in last})
        self._grippers('PAIR_FINAL_CLOSE',{'left':0.,'right':0.},{'left':'IDLE','right':'IDLE'});task.grasp_intents={}

    def report(self):
        return dict(super().report(),staging_adjustments=self.staging_adjustments,
                    intermediate_home_returns=len(self.clearance_home_returns),pan_clearance_home_returns=self.clearance_home_returns,
                    actual_release_replans=self.release_replans)
