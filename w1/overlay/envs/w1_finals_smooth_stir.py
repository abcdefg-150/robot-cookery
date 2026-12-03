"""Continuous tool-entry motion with the v12 contact-feedback expert."""
import numpy as np

from .w1_finals_real_stir import w1_finals_real_stir
from scripts.w1_tool_route import plan_tool_entry
from scripts.w1_motion_quality import rotation_distance_deg


class w1_finals_smooth_stir(w1_finals_real_stir):
    def setup_demo(self,**kwargs):
        self.continuous_tool_entry=None
        super().setup_demo(**kwargs)

    def _execute_stir_entry(self,arm,waypoints):
        side=str(arm);waypoints=list(waypoints)
        before=self._record_step*self.scene.get_timestep()
        # Reach the opening with the original checked transfer. Blending the
        # long flat transfer into the short tilt can cut the rim or magnify
        # singular-wrist IK noise. Only the five tilt targets are blended.
        actual=self.spatula.pose.to_transformation_matrix()
        skip=(getattr(self,'continuous_entry_skip_redundant_transport',False)
              and np.linalg.norm(actual[:3,3]-waypoints[0][0])<.003
              and rotation_distance_deg(actual[:3,:3],waypoints[0][1])<.5)
        if not skip:self._move_tool(arm,*waypoints[0])
        transport_end=self._record_step*self.scene.get_timestep()
        plan=self._continuous_entry_plan(side,waypoints[1:])
        if plan is None:raise RuntimeError('No fully checked continuous tool-entry route')
        co=self.dual_coordinator
        print('[W1 continuous entry plan]',{'rotation_waypoints':len(waypoints)-1,'duration_s':plan['duration_s'],
            'maximum_joint_velocity_rad_s':float(abs(plan['velocity']).max()),
            'maximum_joint_jerk_rad_s3':float(abs(plan['jerk']).max())},flush=True)
        co._execute('STIR_APPROACH',{side:plan},{side:'STIR_APPROACH'})
        # One endpoint check; no waiting or replanning at intermediate angles.
        self._wait(.15)
        position,rotation=waypoints[-1]
        actual=self.spatula.pose.to_transformation_matrix()
        error=float(np.linalg.norm(actual[:3,3]-position))
        angle=rotation_distance_deg(rotation,actual[:3,:3])
        tip=np.asarray(self.tool_metadata['blade_tip'])
        self.tool_tracking.append({'phase':'STIR_APPROACH','position_error_m':error,
            'rotation_error_deg':angle,'tip_actual':(actual[:3,3]+actual[:3,:3]@tip).tolist(),
            'tip_target':(np.asarray(position)+rotation@tip).tolist()})
        if error>.04 or angle>45:raise RuntimeError('Tool grasp lost during continuous entry')
        self._remember_grasp(side,self.spatula)
        self.continuous_tool_entry={'start_s':before,'duration_s':transport_end-before+plan['duration_s'],
            'scope':'checked transport followed by one continuous tilt',
            'transport_duration_s':transport_end-before,'rotation_duration_s':plan['duration_s'],
            'transport_rotation_boundary_stop':not skip,'rotation_segments':1,
            'waypoints':len(waypoints),'rotation_waypoints':len(waypoints)-1,'joint_knots':plan['tool_entry_joint_knots'],
            'intermediate_command_stops':0,'endpoint_settle_s':.15,
            'position_error_m':error,'rotation_error_deg':angle,
            'all_control_samples_collision_checked':bool(plan['all_control_samples_collision_checked'])}
        print('[W1 continuous tool entry]',self.continuous_tool_entry,flush=True)

    def _continuous_entry_plan(self, side, waypoints):
        return plan_tool_entry(self,side,waypoints,
            max_duration=getattr(self,'continuous_entry_max_duration',6.5),min_duration=3.)

    def play_once(self):
        info=super().play_once()
        info['continuous_tool_entry']=self.continuous_tool_entry
        return info
