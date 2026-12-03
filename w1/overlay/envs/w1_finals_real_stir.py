"""Experimental real-wrist stirring prior; requires fresh physical acceptance."""
import numpy as np
from scipy.spatial.transform import Rotation

from .w1_finals_generalized import w1_finals_generalized, ROOT
from scripts.w1_real_stir_prior import RealStirPrior, retarget_rotation
from scripts.w1_stir_sweep import sweep_frame, sweep_targets, inward_cross_targets


class w1_finals_real_stir(w1_finals_generalized):
    def setup_demo(self, **kwargs):
        options=kwargs.get('stir_wrist_prior') or {}
        self.real_stir_prior=RealStirPrior(ROOT/options['file'],options.get('episode','episode_0050'),
                                          options.get('template_index',0))
        self.real_stir_rotation_cap=float(options.get('maximum_relative_rotation_deg',6.))
        self.real_stir_return_lift=float(options.get('return_lift_m',.005))
        if not 0.<self.real_stir_rotation_cap<=6. or not 0.<self.real_stir_return_lift<=.010:
            raise ValueError('Experimental wrist motion limited to six degrees and ten mm lift')
        self.real_stir_reference=None
        self.real_stir_contact_height=None
        self.real_stir_refinements_seen=0
        self.real_stir_legs=[]
        super().setup_demo(**kwargs)
        if not self.stir_sweep_enabled or self.stir_blade_down_rad is None:
            raise ValueError('Real wrist candidate requires wide-sweep and blade-angle guards')

    def _prior_rotation(self,phase):
        reference,held=self.real_stir_reference
        rotation=retarget_rotation(reference,held,self.real_stir_prior.relative_quaternion(phase),
                                   self.real_stir_rotation_cap)
        # Keep the user's nominal entry angle; real absolute tool inclination
        # was not calibrated. The measured body increment still supplies roll/yaw.
        pitch=float(np.arcsin(np.clip(-rotation[2,0],-1,1)))
        correction=np.clip(pitch,self.stir_blade_down_rad-np.deg2rad(5),
                            self.stir_blade_down_rad+np.deg2rad(5))-pitch
        axis=np.cross([0.,0.,1.],rotation[:,0]);axis/=np.linalg.norm(axis)
        return Rotation.from_rotvec(axis*correction).as_matrix()@rotation

    def _move_wide_stir(self,arm):
        actual=self.spatula.pose.to_transformation_matrix();point=self._stir_contact_point()
        observed=actual[:3,3]+actual[:3,:3]@point
        pushing=self.fsm_state=='STIR_PUSH'
        if self.real_stir_reference is None:
            self.real_stir_reference=(actual[:3,:3].copy(),self.held_frames[str(arm)][:3,:3].copy())
            self.stir_sweep_frame=sweep_frame(observed,self.stir_plan['heading_rad'],self.pot_center)
            self.real_stir_contact_height=float(observed[2])
        anchor,forward,lateral=self.stir_sweep_frame
        # Anchor contact depth independently from the lifted return. Do not
        # subtract a nominal lift from feedback: passive tool rotation can
        # make the actual vertical motion different from the command.
        new_refinements=self.recovery_contact_refinements[self.real_stir_refinements_seen:]
        self.real_stir_contact_height-=sum(max(0.,x['observed_descent_m']) for x in new_refinements)
        self.real_stir_refinements_seen=len(self.recovery_contact_refinements)
        low=self.real_stir_prior.template['reference_phase']
        return_phase=min(1.,low+.30)
        push_rotation=self._prior_rotation(low)
        return_rotation=self._prior_rotation(return_phase)
        if pushing:
            lanes=(0.,) if self.stir_sweep_pair%2==0 else (.025,.020,.015)
            choices=[(half,lane) for lane in lanes for half in (.030,.025,.0225)]
        else:
            half,lane=self._stir_sweep_selected
            choices=[(half,lane)]
        for half,lane in choices:
            pattern='outer_reciprocal' if lane==0. else 'inward_cross_sweep'
            target_function=sweep_targets if lane==0. else inward_cross_targets
            positive,negative=target_function(anchor,forward,lateral,half,lane,self.real_stir_contact_height)
            negative[2]+=self.real_stir_return_lift
            route=[(positive-push_rotation@point,push_rotation),
                   (negative-return_rotation@point,return_rotation)]
            if not pushing:route=route[1:]
            if not all(self._stir_candidate_geometry_clear(p,p,r) for p,r in route):continue
            if not self._object_route_reachable(arm,route):continue
            root,r=route[0]
            self._execute_tool_move(arm,root,r)
            after=self.spatula.pose.to_transformation_matrix();center=after[:3,3]+after[:3,:3]@point
            item={'phase':self.fsm_state,'pair':self.stir_sweep_pair,
                  'pattern':pattern,
                  'selected_total_span_m':2*half,'selected_lane_m':lane,
                  'before_blade_center_m':observed.tolist(),'target_blade_center_m':(root+r@point).tolist(),
                  'after_blade_center_m':center.tolist(),'real_cycle_phase':low if pushing else return_phase,
                  'target_blade_down_deg':float(np.rad2deg(np.arcsin(np.clip(-r[2,0],-1,1)))),
                  'return_lift_m':0. if pushing else self.real_stir_return_lift}
            self.stir_sweep_legs.append(item);self.real_stir_legs.append(item)
            self._stir_sweep_selected=half,lane
            if not pushing:self.stir_sweep_pair+=1
            print('[W1 real wrist prior]',item,flush=True)
            return
        raise RuntimeError('No complete safe real-wrist sweep; refusing an unchecked pose fallback')

    def play_once(self):
        info=super().play_once()
        info['real_stir_prior']={'status':'experimental_physical_acceptance_required',
            'source':self.real_stir_prior.provenance(),
            'maximum_relative_rotation_deg':self.real_stir_rotation_cap,
            'absolute_real_blade_angle_calibrated':False,
            'return_lift_m':self.real_stir_return_lift,'legs':self.real_stir_legs}
        return info
