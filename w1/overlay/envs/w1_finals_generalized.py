"""Versioned scene variation; the v7 task remains available unchanged by config."""
from copy import deepcopy
import numpy as np
import sapien
import transforms3d as t3d
from .w1_finals_real import w1_finals_real,ROOT
from scripts.w1_generalized_scene import sample_scene,LEGACY_OWNER,handle_clearance,box_parts_intersect_handle,collision_surface_samples,aabb_outside_cylinder


class w1_finals_generalized(w1_finals_real):
    def setup_demo(self,**kwargs):
        if kwargs.get('scene_variation') is not None:
            raise ValueError('Use generalized_scene_variation for v8; scene_variation belongs to v7_diverse')
        self.scene_sample=sample_scene(kwargs.get('seed',0),kwargs.get('generalized_scene_variation'))
        self.generalized_assignment={}
        self.grasp_route_cache={}
        self.release_height_hints={}
        self.stir_adaptations=[]
        self.tool_grasp_paths={}
        self.stir_direction_sign=1
        self._stir_contact_pivot_done=False
        self.stir_engagement=None
        self.stir_sweep_config=kwargs.get('stir_sweep') or {}
        self.stir_sweep_enabled=bool(self.stir_sweep_config.get('enabled',False))
        self.stir_sweep_frame=None
        self.stir_sweep_pair=0
        self.stir_sweep_legs=[]
        self.stir_recovery_config=kwargs.get('stir_recovery') or {}
        self.stir_recovery_enabled=bool(self.stir_recovery_config.get('enabled',False))
        self.recovery_supervision_started=False
        self.recovery_probe_active=False
        self.stir_recovery_report={}
        self.recovery_contact_refinements=[]
        self._recovery_last_refinement_reversal=0
        blade_down=kwargs.get('stir_blade_down_deg')
        self.stir_blade_down_rad=None if blade_down is None else np.deg2rad(float(blade_down))
        if self.stir_blade_down_rad is not None and (not np.isfinite(self.stir_blade_down_rad) or not 0.<self.stir_blade_down_rad<np.pi/3):
            raise ValueError('stir_blade_down_deg must be between 0 and 60 degrees')
        if self.stir_recovery_enabled and self.stir_blade_down_rad is None:
            raise ValueError('Recovery collection requires a configured blade-down angle')
        if self.stir_recovery_enabled:
            step=float(self.stir_recovery_config.get('descent_step_m',.005))
            if not np.isfinite(step) or not 0.<step<=.005:
                raise ValueError('Recovery descent_step_m must be positive and at most 0.005 m')
        self.stir_speed_scale=float(kwargs.get('stir_speed_scale',.15))
        self.stir_stroke_m=float(kwargs.get('stir_stroke_m',.025))
        super().setup_demo(**kwargs)
        contact=kwargs.get('g2_contact_model',{})
        self.gripper_contact_model={'static_friction':float(contact.get('static_friction',1.2)),
            'dynamic_friction':float(contact.get('dynamic_friction',1.0)),
            'patch_radius_m':float(contact.get('patch_radius_m',.008)),
            'min_patch_radius_m':float(contact.get('min_patch_radius_m',.006)),
            'stiffness':6000.,'damping':200.,'force_limit_N_per_finger':50.,
            'basis':'Engineering soft-pad contact approximation; not hardware-identified coefficients'}
        model=self.gripper_contact_model
        material=self.scene.create_physical_material(model['static_friction'],model['dynamic_friction'],0.)
        for side in ('left','right'):
            setattr(self.robot,side+'_gripper_stiffness',model['stiffness'])
            setattr(self.robot,side+'_gripper_damping',model['damping'])
            entity=getattr(self.robot,side+'_entity')
            for link in entity.get_links():
                if link.name not in ('g2_left_link','g2_right_link'):continue
                for shape in link.get_collision_shapes():
                    shape.physical_material=material
                    shape.patch_radius=model['patch_radius_m'];shape.min_patch_radius=model['min_patch_radius_m']
            for joint in entity.get_active_joints():
                if joint.name in ('g2_left_joint','g2_right_joint'):
                    joint.set_drive_property(stiffness=model['stiffness'],damping=model['damping'],force_limit=50)
        self.scene_sample['gripper_contact_model']=model
        self.scene_sample['arm_base_poses']={s:np.r_[getattr(self.robot,s+'_entity_origion_pose').p,
            getattr(self.robot,s+'_entity_origion_pose').q].tolist() for s in ('left','right')}

    def setup_scene(self,**kwargs):
        super().setup_scene(**kwargs)
        scale=self.scene_sample['light_scale'];gain=np.asarray(self.scene_sample['light_color_gain'])
        self.scene.set_ambient_light(np.asarray(self.scene.ambient_light)*scale*gain)
        for light in self.direction_light_lst+self.point_light_lst:light.color=np.asarray(light.color)*scale*gain

    def create_table_and_wall(self,**kwargs):
        super().create_table_and_wall(**kwargs)
        if self.scene_sample['background']=='whiteboard':
            from .utils.create_actor import create_box
            self.generalization_backboard=create_box(self.scene,sapien.Pose([0,.35,1.20]),
                half_size=[1.5,.012,.50],color=(.72,.72,.70),name='data3_backboard',is_static=True)

    def load_actors(self):
        super().load_actors()
        assert not self._recording,'Scene sampling is initialization-only'
        sample=self.scene_sample;initial={k:a.pose.p.copy() for k,a in self.foods.items()}
        for kind,actor in self.foods.items():
            source=sample['sources'].get(kind,kind)
            xy=np.asarray(sample.get('positions',{}).get(kind,initial[source][:2]))+sample['food_jitter_xy'][kind]
            yaw=sample['food_yaw'][kind];r=t3d.euler.euler2mat(0,0,yaw)
            actor.set_pose(sapien.Pose([*xy,initial[kind][2]],t3d.quaternions.mat2quat(r)))
            cfg=self.assets[kind];cfg['initial_xy']=xy.tolist()
            cfg['grasp_offset']=(r@np.asarray(cfg.get('grasp_offset',[0,0,0]))).tolist()
            for field in ('real_grasp_rotation_rpy','preferred_grasp_rotation_rpy'):
                if field in cfg:cfg[field]=list(t3d.euler.mat2euler(r@t3d.euler.euler2mat(*cfg[field])))
        yaw=sample['pan_yaw'];self.pot.set_pose(sapien.Pose(self.pot_center,t3d.euler.euler2quat(0,0,yaw)))
        cfg=self.assets['pan'];builder=self.scene.create_actor_builder()
        builder.add_convex_collision_from_file(str(ROOT/cfg['handle_collision']),
            material=self.scene.create_physical_material(1.,.9,0.))
        builder.set_initial_pose(self.pot.pose);self.pan_handle=builder.build_static(name='skillet')
        bounds=np.asarray(cfg['handle_collision_bounds_m']);self.handle_center=bounds.mean(0);self.handle_half=(bounds[1]-bounds[0])/2
        self._base_grasp_configs={k:deepcopy(self.assets[k]) for k in self.foods}
        import trimesh
        self._food_grasp_centers={k:trimesh.convex.convex_hull(v).center_mass for k,v in self.food_vertices.items()}
        boxes=[];collision_meshes=[]
        for part in self.tool_metadata['parts']:
            if 'collision_mesh' in part:
                mesh=trimesh.load(ROOT/part['collision_mesh'],force='mesh').convex_hull
                bounds=mesh.bounds
                boxes.append((bounds.mean(0),(bounds[1]-bounds[0])/2))
            else:
                boxes.append((part['center'],part['half_size']))
                mesh=trimesh.creation.box(extents=np.asarray(part['half_size'])*2)
                mesh.apply_translation(part['center'])
            collision_meshes.append(mesh)
        self._tool_part_centers=np.asarray([v[0] for v in boxes]);self._tool_part_halves=np.asarray([v[1] for v in boxes])
        self.tool_vertices=collision_surface_samples(collision_meshes)
        sample['tool_collision_sampling']={'part_surface_max_edge_m':.003,'voxel_m':.002,
                                          'all_part_vertices_retained':True,'points':len(self.tool_vertices)}
        sample['spawn_poses']={k:np.r_[a.pose.p,a.pose.q].tolist() for k,a in self.foods.items()}
        sample['pan_pose']=np.r_[self.pot.pose.p,self.pot.pose.q].tolist()
        sample['tool_grasp_point_tool_local']=self.tool_metadata['grasp_point_tool_local']
        sample['pan_handle_collision']=cfg['handle_collision']

    def _select_grasp(self,kind,side):
        side=str(side)
        if kind=='spatula':
            self.tool_grasp_paths={}
            point=np.asarray(self.tool_metadata['grasp_point_tool_local'])
            lift=.10 if abs(self.scene_sample['pan_yaw'])>1. else .13
            self.scene_sample['tool_lift_height_m']=lift
            self.tool_metadata['lift_vector']=[0,0,lift]
            self.tool_metadata['approach_offset']=(self.spatula.pose.to_transformation_matrix()[:3,:3]@point+[0,0,lift]).tolist()
            return super()._select_grasp(kind,side)
        cfg=deepcopy(self._base_grasp_configs[kind]);cfg['lift_vector']=[.07 if side=='left' else -.07,-.07,.13]
        if kind=='small_pepper':
            # The thin curved prop can roll before descent. A fixed offset
            # from the imported mesh origin can then hit only one jaw.
            # Center the clamp over the observed collision volume instead.
            center=self.foods[kind].pose.to_transformation_matrix()[:3,:3]@self._food_grasp_centers[kind]
            cfg['grasp_offset'][:2]=center[:2].tolist()
        if getattr(self,'refresh_grasp_pose',False):
            cfg['real_grasp_rotation_rpy']=list(t3d.euler.mat2euler(self._tcp_matrix(side)[:3,:3]))
            cfg['preferred_grasp_rotation_rpy']=cfg['real_grasp_rotation_rpy']
        elif side!=LEGACY_OWNER[kind]:
            points=self.food_vertices[kind]@self.foods[kind].pose.to_transformation_matrix()[:3,:3].T
            _,axes=np.linalg.eigh(np.cov(points[:,:2].T));axis=axes[:,-1];yaw=float(np.arctan2(axis[1],axis[0]))
            vertical=np.array([[0,-1,0],[0,0,1],[-1,0,0]],float)
            choices=[t3d.euler.euler2mat(0,0,yaw+i*np.pi)@vertical for i in (0,1)]
            desired=t3d.euler.euler2mat(-np.pi/2 if side=='left' else 2.47,np.pi/2,0)
            choices.sort(key=lambda r:-np.trace(desired.T@r))
            cfg['real_grasp_rotation_rpy']=list(t3d.euler.mat2euler(choices[0]))
            cfg['preferred_grasp_rotation_rpy']=cfg['real_grasp_rotation_rpy']
        self.assets[kind]=cfg
        return super()._select_grasp(kind,side)

    def _grasp_rotation_candidates(self,name,arm,candidates):
        if name=='spatula':
            if self.stir_blade_down_rad is not None:
                axis=self.spatula.pose.to_transformation_matrix()[:3,0]
                yaw=float(np.arctan2(axis[1],axis[0]));vertical=np.array([[0,-1,0],[0,0,1],[-1,0,0]],float)
                aligned=t3d.euler.euler2mat(0,0,yaw)@vertical
                return [aligned@t3d.euler.euler2mat(angle,0,0) for angle in (.15,-.15,0.,.30,-.30)]
            if abs(self.scene_sample['pan_yaw'])>1.:
                axis=self.spatula.pose.to_transformation_matrix()[:3,0]
                yaw=float(np.arctan2(axis[1],axis[0]));vertical=np.array([[0,-1,0],[0,0,1],[-1,0,0]],float)
                aligned=t3d.euler.euler2mat(0,0,yaw)@vertical
                # Keep the thin, table-supported handle at the physically
                # tested vertical grasp; adjust the entry path after pickup.
                return [aligned,aligned@t3d.euler.euler2mat(np.pi,0,0)]
            return candidates
        if str(arm)==LEGACY_OWNER[name]:return candidates
        preferred=t3d.euler.euler2mat(*self.assets[name]['real_grasp_rotation_rpy'])
        choices=[preferred]
        for angle in (.10,.20):
            choices.extend(t3d.euler.euler2mat(*r)@preferred for r in ((angle,0,0),(-angle,0,0),(0,angle,0),(0,-angle,0)))
        return choices+list(candidates)

    def _grasp_height_candidates(self,name):
        if name=='spatula' and abs(self.scene_sample['pan_yaw'])>1.:
            return (-.006,-.004,-.002)
        return super()._grasp_height_candidates(name)

    def _accept_grasp_route(self,name,arm,targets,rotation):
        if name=='spatula':
            if (self.stir_blade_down_rad is not None or abs(self.scene_sample['pan_yaw'])>1.) and hasattr(self,'dual_coordinator'):
                return self._accept_tool_grasp(arm,targets,rotation)
            return True
        if not hasattr(self,'dual_coordinator'):return True
        co=self.dual_coordinator;start=None;first=None
        for p in targets:
            plan=co._plan(str(arm),co._tcp(p,rotation),start=start)
            if plan is None:return False
            if first is None:first=plan
            start=plan['position'][-1]
        self.grasp_route_cache[name,str(arm)]={'target':co._tcp(targets[0],rotation),'plan':first}
        return True

    def _accept_tool_grasp(self,arm,targets,rotation):
        """Choose the contact grasp by its complete future entry branch."""
        print('[W1 tool preflight] candidate_rpy',t3d.euler.mat2euler(rotation),flush=True)
        side=str(arm);co=self.dual_coordinator;plans=[];start=None
        for p in targets:
            plan=co._plan(side,co._tcp(p,rotation),start=start)
            if plan is None:
                print('[W1 tool preflight] approach/descend rejected',flush=True);return False
            plans.append(plan);start=plan['position'][-1]
        held=self.held_entity.get(side);frame=self.held_frames.get(side);state=self.fsm_state
        try:
            self.held_entity[side]=self.spatula
            self.held_frames[side]=np.linalg.inv(co._tcp(targets[-1],rotation))@self.spatula.pose.to_transformation_matrix()
            lift=co._plan(side,co._tcp(targets[-1]+np.asarray(self.tool_metadata['lift_vector']),rotation),start=start)
            if lift is None:
                print('[W1 tool preflight] lift rejected',flush=True);return False
            actual=self.spatula.pose.to_transformation_matrix();heading0=np.arctan2(actual[1,0],actual[0,0]);tip=self._stir_contact_point()
            lifted=actual.copy();lifted[:3,3]+=self.tool_metadata['lift_vector']
            for heading in self._stir_heading_candidates(heading0):
                delta=heading-heading0;direction=t3d.euler.euler2mat(0,0,heading)[:,0]
                for pitch in self._stir_pitch_candidates():
                    r=t3d.euler.euler2mat(0,0,heading)@t3d.euler.euler2mat(0,pitch,0)@t3d.euler.euler2mat(np.pi,0,0)
                    for kind in self._stir_food_candidates():
                        heights=self._stir_food_height_offsets() if self.stir_blade_down_rad is not None else (.014,.024,.034,.044)
                        for extra,root,end in self._stir_corridors(kind,direction,r,heights,tip):
                            if not self._stir_candidate_geometry_clear(root,end,r):continue
                            # Reject unreachable endpoints before constructing
                            # thousands of continuous entry samples. Seed the
                            # same lifted branch that will actually execute.
                            qroot=self._tool_endpoint_ik(side,root,r,lift['position'][-1])
                            if qroot is None:continue
                            qend=self._tool_endpoint_ik(side,end,r,qroot)
                            if qend is None:continue
                            self.fsm_state='STIR_LOWER'
                            if not self._path_clear(side,np.stack([qroot,qend])):continue
                            for hover in self._stir_hover_candidates(root,r):
                                if self._tool_endpoint_ik(side,hover,r,qroot) is None:continue
                                self.fsm_state='STIR_APPROACH'
                                entry=self._stir_entry_waypoints(side,hover,r,start=lift['position'][-1],tool_pose=lifted)
                                if entry is None:continue
                                self.fsm_state='STIR_LOWER'
                                if not self._tool_entry_preflight(side,entry,root,end,r,start=lift['position'][-1]):continue
                                self.tool_grasp_paths={phase:{'target':co._tcp(p,rotation),'plan':plan}
                                    for phase,p,plan in zip(('SPATULA_APPROACH','SPATULA_DESCEND'),targets,plans)}
                                print('[W1 tool grasp] verified future entry',delta,pitch,kind,flush=True)
                                return True
            print('[W1 tool preflight] future entry rejected',flush=True);return False
        finally:
            self.held_entity[side]=held;self.fsm_state=state
            if frame is None:self.held_frames.pop(side,None)
            else:self.held_frames[side]=frame

    def _tool_endpoint_ik(self,side,position,rotation,start):
        """Cheap bounded IK filter; accepted routes still receive full checks."""
        co=self.dual_coordinator;planner=getattr(self.robot,f'{side}_planner');base=planner.robot_origion_pose
        tcp=co._object_tcp(side,position,rotation)
        virtual=np.r_[tcp[:3,3]-tcp[:3,:3]@[.12,0,0],t3d.quaternions.mat2quat(tcp[:3,:3])]
        ee=self.robot._trans_from_gripper_to_endlink(virtual,arm_tag=side)
        p,q=planner._trans_from_world_to_base(np.r_[base.p,base.q],np.r_[ee.p,ee.q])
        return planner.pose_ik.solve(np.asarray(p)+planner.frame_bias,q,np.asarray(start),
            max_restarts=4 if self.stir_blade_down_rad is not None else 0)

    def _object_route_reachable(self,arm,waypoints,start=None):
        side=str(arm)
        if not hasattr(self,'dual_coordinator') or self.held_entity.get(side) is not self.spatula:
            return super()._object_route_reachable(arm,waypoints,start=start)
        # Use the same bounded, jerk-limited planner for preflight and
        # execution. A checked joint-space continuation can reach the bowl
        # when a straight Cartesian interpolation crosses a wrist limit.
        co=self.dual_coordinator;current=co._q(side) if start is None else np.asarray(start)
        for position,rotation in waypoints:
            plan=co._plan(side,co._object_tcp(side,position,rotation),start=current)
            if plan is None:return False
            current=plan['position'][-1]
        return True

    def _execute_tool_move(self,arm,position,rotation):
        from scripts.w1_motion_quality import rotation_distance_deg
        side=str(arm);co=self.dual_coordinator
        plan=co._plan(side,co._object_tcp(side,position,rotation),start=co._q(side))
        if plan is None:raise RuntimeError('No validated low-rotation tool path: '+self.fsm_state)
        co._execute(self.fsm_state,{side:plan},{side:self.fsm_state})
        self._wait(.15)
        actual=self.spatula.pose.to_transformation_matrix();tip=np.asarray(self.tool_metadata['blade_tip'])
        error=float(np.linalg.norm(actual[:3,3]-position));angle=rotation_distance_deg(rotation,actual[:3,:3])
        self.tool_tracking.append({'phase':self.fsm_state,'position_error_m':error,'rotation_error_deg':angle,
            'tip_actual':(actual[:3,3]+actual[:3,:3]@tip).tolist(),
            'tip_target':(np.asarray(position)+rotation@tip).tolist()})
        print(f'[W1 tool tracking] phase={self.fsm_state} position_error={error:.4f}m rotation_error={angle:.1f}deg',flush=True)
        if error>.04 or angle>45:raise RuntimeError(f'Tool grasp lost during {self.fsm_state}: {error:.3f} m, {angle:.1f} deg')
        self._remember_grasp(side,self.spatula)

    def _tcp_move(self,position,tilt_y=0.,orientation=None):
        cached=self.tool_grasp_paths.get(self.fsm_state)
        if cached is not None and orientation is not None:
            co=self.dual_coordinator;side=str(self.tool_arm);target=co._tcp(position,orientation)
            if np.allclose(target,cached['target'],atol=1e-6) and np.allclose(co._q(side),cached['plan']['position'][0],atol=1e-5):
                return co._execute(self.fsm_state,{side:cached['plan']},{side:self.fsm_state})
        return super()._tcp_move(position,tilt_y=tilt_y,orientation=orientation)

    def _path_clear(self,side,path):
        if not hasattr(self,'dual_coordinator'):return super()._path_clear(side,path)
        self.last_mesh_rejection=None
        def reject(reason):self.last_mesh_rejection=reason;return False
        path=np.asarray(path)
        if not hasattr(self,'_gripper_hulls') and not super()._path_clear(side,path[:1]):return False
        # Reuse vectorized physical-URDF FK for the complete path. Dense
        # collision surfaces are checked in bounded batches, retaining every
        # control point without a Python FK loop for each 4 ms sample.
        spheres,poses=self.dual_coordinator.checker.spheres(side,path,
            getattr(self,'open_gripper_clearance',False),return_poses=True)
        flange=poses['link6']
        if self.minimal_rotation and len(path)>1:
            from scripts.w1_motion_quality import rotation_path_metrics
            if rotation_path_metrics(flange[:,:3,:3])['excess_rotation_deg']>self.rotation_path_slack_deg:return reject('rotation_loop')
        if handle_clearance(spheres,self.pot.pose.to_transformation_matrix(),self.handle_center,self.handle_half)<.004:return reject('robot_pan_handle')
        entity=getattr(self.robot,f'{side}_entity');joints=entity.get_active_joints();names=[j.name for j in joints];q=entity.get_qpos()
        widths=[q[names.index(n)] for n in ('g2_left_joint','g2_right_joint')]
        if getattr(self,'open_gripper_clearance',False):widths=[.036,.036]
        goal_width=sum(float(joints[names.index(n)].get_drive_target()[0]) for n in ('g2_left_joint','g2_right_joint'))
        held=self.held_entity.get(side) if goal_width<.065 else None
        pieces=[self._gripper_hulls['g2_base_link']+[0,0,.0955]]
        for name,r,opening in (('g2_left_link',t3d.euler.euler2mat(0,-np.pi/2,0),widths[0]),
                               ('g2_right_link',t3d.euler.euler2mat(np.pi,-np.pi/2,0),widths[1])):
            pieces.append((self._gripper_hulls[name]+[0,0,opening])@r.T+[0,0,.166])
        hand=np.concatenate(pieces)
        profile=self.assets['pan']['collision_approximation'];radii=np.r_[0,profile['radii_m']]
        heights=np.r_[self.assets['pan']['floor_height'],profile['heights_m']]
        def intersects(points,margin):
            local=points-self.pot_center;radius=np.linalg.norm(local[...,:2],axis=-1)
            height=np.interp(radius,radii,heights)
            return bool(np.any((radius<profile['outer_radius_m']+max(margin,0))&
                (local[...,2]>-.005)&(local[...,2]<height+margin)))
        object_pose=None
        if self.held_entity.get(side) is not None and side in self.held_frames:
            tcp=flange.copy();tcp[:,:3,3]+=tcp[:,:3,:3]@np.array([0,0,.2466])
            tcp[:,:3,:3]=tcp[:,:3,:3]@t3d.euler.euler2mat(0,-np.pi/2,0)
            object_pose=tcp@self.held_frames[side]
        vertices=None
        if held is not None and object_pose is not None:
            vertices=self.tool_vertices if held is self.spatula else self.food_vertices[next(k for k,v in self.foods.items() if v is held)]
        stirring=self.fsm_state in {'STIR_LOWER','STIR_PUSH','STIR_REVERSE','STIR_WITHDRAW'} or self.fsm_state.startswith('STIR_RECOVERY_') or (
            self.fsm_state.startswith('TURN_') and any(s in self.fsm_state for s in ('INSERT','SCOOP','WITHDRAW')))
        lift_origin = getattr(self, '_tool_lift_origin', None)
        for begin in range(0,len(path),24):
            f=flange[begin:begin+24]
            if intersects(hand@f[:,:3,:3].transpose(0,2,1)+f[:,None,:3,3],.006):return reject('gripper_pan')
            if vertices is not None:
                transform=object_pose[begin:begin+24]
                if held is self.spatula:
                    if not hasattr(self,'_tool_cover_corners'):
                        offsets=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
                        self._tool_cover_corners=(self._tool_part_centers[:,None,:]+
                            self._tool_part_halves[:,None,:]*offsets).reshape(-1,3)
                    cover=self._tool_cover_corners@transform[:,:3,:3].transpose(0,2,1)+transform[:,None,:3,3]
                    margin=max(.006,*self._stir_collision_margins())
                    if np.all(aabb_outside_cylinder(cover,self.pot_center,profile['outer_radius_m']+margin)):
                        continue
                points=vertices@transform[:,:3,:3].transpose(0,2,1)+transform[:,None,:3,3]
                if held is self.spatula and stirring:
                    handle=vertices[:,0]<.10;hm,bm=self._stir_collision_margins()
                    blade_points = points[:,~handle]
                    if lift_origin is None:
                        if intersects(points[:,handle],hm) or intersects(blade_points,bm):return reject('tool_pan')
                    else:
                        # Permit only separation from an observed bottom contact.
                        # Near the bowl surface, each tool point must stay above
                        # its observed starting clearance and rise almost vertically.
                        local = points - self.pot_center
                        radius = np.linalg.norm(local[...,:2],axis=-1)
                        gap = local[...,2] - np.interp(radius,radii,heights)
                        margin = np.where(handle, hm, bm)
                        near = (radius < profile['outer_radius_m'] + margin) & (gap < margin)
                        baseline = lift_origin - self.pot_center
                        initial_gap = baseline[:,2] - np.interp(np.linalg.norm(baseline[:,:2],axis=1),radii,heights)
                        drift = np.linalg.norm(points[...,:2] - lift_origin[:,:2], axis=-1)
                        if np.any(near & ((gap < np.where(handle, 0., -.0005)) | (gap < np.minimum(initial_gap,margin)-.0005)
                                          | (drift > .0015))):
                            return reject('blade_contact_release')
                elif intersects(points,.002 if held is self.spatula else 0.):return reject('held_object_pan')
        if self.held_entity.get(side) is self.spatula and object_pose is not None:
            if box_parts_intersect_handle(object_pose,self._tool_part_centers,self._tool_part_halves,
                self.pot.pose.to_transformation_matrix(),self.handle_center,self.handle_half):return reject('tool_pan_handle')
        return True

    def _precheck_joint_knots(self,side,knots):
        # Reject blocked or looping candidates before expanding them into
        # thousands of time-scaled samples. Accepted paths still receive
        # the inherited complete 250 Hz validation.
        return self._path_clear(side,np.asarray(knots))

    def _make_food_coordinator(self):
        from scripts.w1_generalized_control import GeneralizedFoodCoordinator
        return GeneralizedFoodCoordinator(self)

    def _stir_food_height_offsets(self):
        # Keep the curved blade away from the bowl while contacting the
        # upper part of the small props. Contact/visible-motion gates remain.
        if self.stir_blade_down_rad is not None:return (.004,.014,.024,.034,.044,.054,.064,.074)
        return (.004,.014,.024,.034,.044)

    def _stir_motion_scale(self):
        return self.stir_speed_scale

    def _stir_stroke_length(self):
        return self.stir_stroke_m

    def _stir_food_candidates(self):
        if self.stir_blade_down_rad is not None:return ('small_pepper','potato','green_pepper','eggplant')
        return ('potato','green_pepper','eggplant','small_pepper')

    def _stir_contact_point(self):
        return np.asarray(self.tool_metadata['blade_center'])

    def _stir_collision_margins(self):
        return .003,.003

    def _stir_candidate_geometry_clear(self,root,end,rotation):
        profile=self.assets['pan']['collision_approximation']
        for p in (root,end):
            points=self.tool_vertices@rotation.T+p
            if points[:,2].min()<self.table_top+.001:return False
            local=points-self.pot_center;radius=np.linalg.norm(local[:,:2],axis=1)
            height=np.interp(radius,np.r_[0,profile['radii_m']],np.r_[self.assets['pan']['floor_height'],profile['heights_m']])
            if np.any((radius<profile['outer_radius_m']+.003)&(local[:,2]<height+.003)):return False
        return True

    def _stir_heading_candidates(self,heading):
        if self.stir_blade_down_rad is not None:
            return tuple(heading+x for x in (-.80,-.60,-1.0,-.45,0.,.30))
        choices=super()._stir_heading_candidates(heading)
        if abs(self.scene_sample['pan_yaw'])>1.:
            # Enter beside a forward-facing handle from the right-hand side.
            # The inherited 75-degree entry bound and physical handle guard
            # still apply to every candidate and the entire approach path.
            return tuple(heading+x for x in (.30,.45,.60,.80,1.0))
        return choices+tuple(heading+x for x in (.45,.60,.80,1.0))

    def _stir_pitch_candidates(self):
        if self.stir_blade_down_rad is not None:
            return (self.stir_blade_down_rad,)
        if abs(self.scene_sample['pan_yaw'])>1.:return (.20,.25,.4,.55)
        return super()._stir_pitch_candidates()

    def _stir_hover_candidates(self,root,rotation):
        high=super()._stir_hover_candidates(root,rotation)
        # The blade can hover inside the open bowl while the shaft clears
        # the rim; validate the actual mesh rather than lifting its entire
        # lowest envelope above the rim beyond the robot's reach.
        low=[np.asarray(root)+[0,0,h] for h in (.005,.008,.012,.025,.04,.055)]
        return high+low if abs(self.scene_sample['pan_yaw'])<1. else low

    def _stir_entry_waypoints(self,arm,hover,rotation,start=None,tool_pose=None):
        if self.stir_blade_down_rad is not None:
            actual=self.spatula.pose.to_transformation_matrix() if tool_pose is None else tool_pose
            from scipy.spatial.transform import Rotation,Slerp
            point=self._stir_contact_point();end_center=np.asarray(hover)+rotation@point
            flat=actual[:3,:3]
            orientations=Slerp([0,1],Rotation.from_matrix(np.stack([flat,rotation])))
            lowest=float(((self.tool_vertices-point)@flat.T)[:,2].min())
            # Keep the blade centre over the opening while tilting. A
            # straight flange interpolation lets the long blade sag through
            # the rim even when both endpoint poses are clear.
            for right_offset in (.025,.05,0.):
                for clearance in (.008,.02):
                    entry_center=end_center.copy();entry_center[0]+=right_offset
                    entry_center[2]=self.pot_rim+clearance-lowest
                    route=[(entry_center-flat@point,flat)]
                    for alpha in (.2,.4,.6,.8,1.):
                        r=orientations(alpha).as_matrix()
                        center=(1-alpha)*entry_center+alpha*end_center
                        route.append((center-r@point,r))
                    if self._object_route_reachable(arm,route,start=start):return route
            return None
        direct=super()._stir_entry_waypoints(arm,hover,rotation,start,tool_pose)
        if direct is not None:return direct
        actual=self.spatula.pose.to_transformation_matrix() if tool_pose is None else tool_pose
        # Bow the transfer above the rim while gradually changing yaw/pitch.
        # Turning at the pickup position or moving in a straight line can
        # respectively exceed the wrist reach or sweep the blade through
        # the rim, even when both endpoints are clear.
        from scipy.spatial.transform import Rotation,Slerp
        orientations=Slerp([0,1],Rotation.from_matrix(np.stack([actual[:3,:3],rotation])))
        co=self.dual_coordinator
        for elevation in (.035,.02,.05):
            for outward in (0.,.025):
                route=[];q=co._q(str(arm)) if start is None else np.asarray(start)
                for alpha in (.33,.67):
                    p=(1-alpha)*actual[:3,3]+alpha*np.asarray(hover)
                    p=p+np.array([outward,0,elevation])*np.sin(np.pi*alpha)
                    r=orientations(alpha).as_matrix()
                    q=self._tool_endpoint_ik(str(arm),p,r,q)
                    if q is None or not self._path_clear(str(arm),q[None]):break
                    route.append((p,r))
                if len(route)!=2:continue
                route.append((hover,rotation))
                if self._object_route_reachable(arm,route,start=start):return route
        tip=self._stir_contact_point();heading=float(np.arctan2(rotation[1,0],rotation[0,0]))
        flat=t3d.euler.euler2mat(0,0,heading)@t3d.euler.euler2mat(np.pi,0,0)
        above=np.r_[(hover+rotation@tip)[:2],self.pot_rim+.02]
        route=[(above-flat@tip,flat),(hover,rotation)]
        if self._object_route_reachable(arm,route,start=start):return route
        for offset in ([.025,-.08,0],[0,-.10,0],[.025,-.10,.025]):
            via=actual[:3,3]+offset
            route=[(via,actual[:3,:3]),(via,rotation),(hover,rotation)]
            if self._object_route_reachable(arm,route,start=start):return route
        return None

    def _engage_stir_pitch(self,arm):
        """Verify the real blade angle without pressing rigid food downward."""
        point=self._stir_contact_point()
        for attempt in range(4):
            pose=self.spatula.pose.to_transformation_matrix();rotation=pose[:3,:3]
            center=rotation@point+pose[:3,3]
            pitch=float(np.arcsin(np.clip(-rotation[2,0],-1,1)))
            if abs(pitch-self.stir_blade_down_rad)<=np.deg2rad(5.):
                blade=self.tool_vertices[self.tool_vertices[:,0]>.12]@rotation.T+pose[:3,3]
                self.stir_engagement={'mode':'blade_pitch','requested_blade_down_deg':float(np.rad2deg(self.stir_blade_down_rad)),
                    'observed_blade_down_deg':float(np.rad2deg(pitch)),'minimum_blade_world_z_m':float(blade[:,2].min()),
                    'pan_floor_world_z_m':self.pot_floor,'pan_rim_world_z_m':self.pot_rim,
                    'before_blade_center_m':center.tolist(),'after_blade_center_m':center.tolist(),
                    'feedback_attempt':attempt}
                self.stir_adaptations.append(dict(phase='STIR_ENGAGEMENT',**self.stir_engagement))
                print('[W1 stir engagement]',self.stir_engagement,flush=True)
                return
            correction=float(np.clip(self.stir_blade_down_rad-pitch,-.05,.05))
            # Pitch about the horizontal lateral world axis; local Y
            # reverses when the tool is initially back-up (roll near pi).
            axis=np.cross([0.,0.,1.],rotation[:,0])
            candidate=t3d.axangles.axangle2mat(axis,correction)@rotation
            root=center-candidate@point
            if not self._stir_candidate_geometry_clear(root,root,candidate):break
            if not self._object_route_reachable(arm,[(root,candidate)]):break
            self._execute_tool_move(arm,root,candidate)
        raise RuntimeError('No safe contact posture within five degrees of the requested blade pitch')

    def _observe_physics(self):
        if getattr(self,'recovery_probe_active',False):
            contacted=set()
            for contact in self.scene.get_contacts():
                names={body.entity.name for body in contact.bodies}
                if 'spatula' in names and any(np.linalg.norm(p.impulse)>1e-7 for p in contact.points):
                    contacted.update(names&set(self.foods))
            self.recovery_probe.observe(self.scene.get_timestep(),contacted,{k:v.pose.p for k,v in self.foods.items()})
        super()._observe_physics()

    def _before_stir_contact(self,arm,root,rotation,direction):
        if not self.stir_recovery_enabled:return
        from scripts.w1_stir_recovery import RecoveryProbe
        actual=self.spatula.pose.to_transformation_matrix();r=actual[:3,:3]
        rng=np.random.default_rng(np.random.SeedSequence([int(self.scene_sample['seed']),23103]))
        clearance=float(rng.uniform(.006,.012))
        stroke=float(rng.uniform(.012,.018))
        sign=1 if rng.random()<.5 else -1
        food_top=max(float((self.food_vertices[k]@v.pose.to_transformation_matrix()[:3,:3].T+v.pose.p)[:,2].max()) for k,v in self.foods.items())
        blade=self.tool_vertices[self.tool_vertices[:,0]>.12]@r.T+actual[:3,3]
        lift=max(.012,food_top+clearance-float(blade[:,2].min()))
        shallow_probe = bool(self.stir_recovery_config.get('use_descent_step_for_probe', False))
        if shallow_probe:
            lift = float(self.stir_recovery_config['descent_step_m'])
        if lift>.09:raise RuntimeError('Recovery probe would need more than 9 cm lift')
        start=actual[:3,3]+[0,0,lift];end=start+sign*stroke*np.asarray(direction)
        self._transition('STIR_RECOVERY_SETUP')
        # Preflight setup, both probe strokes and the corrective return before
        # physically entering a perturbed state. No actor pose is changed.
        route=[(start,r),(end,r),(start,r),(actual[:3,3],r)]
        if not self._object_route_reachable(arm,route):
            raise RuntimeError('No complete collision-free high-start recovery route')
        self._execute_tool_move(arm,start,r)
        self.recovery_probe=RecoveryProbe({k:v.pose.p for k,v in self.foods.items()})
        self.recovery_probe_active=True
        try:
            self._transition('STIR_RECOVERY_PROBE');self._execute_tool_move(arm,end,r)
            self._transition('STIR_RECOVERY_REVERSE');self._execute_tool_move(arm,start,r)
        finally:self.recovery_probe_active=False
        self._transition('STIR_RECOVERY_DETECT')
        evidence=self.recovery_probe.report()
        self.stir_recovery_report={'mode':'shallow_probe' if shallow_probe else 'high_start','seed':int(self.scene_sample['seed']),
            'requested_lift_m':lift,'food_clearance_m':None if shallow_probe else clearance,'probe_stroke_m':stroke,
            'probe_direction_sign':sign,'probe':evidence,'probe_end_time_s':self._record_step*self.scene.get_timestep()}
        print('[W1 recovery probe]',self.stir_recovery_report,flush=True)
        if not evidence['miss_verified']:raise RuntimeError('Injected probe did not physically verify a miss')
        # All earlier commands, including intentional misses, remain in the raw
        # recording but are excluded from the policy's expert action targets.
        self.recovery_supervision_started=True
        self.stir_recovery_report['expert_start_time_s']=self._record_step*self.scene.get_timestep()
        self._transition('STIR_RECOVERY_ADJUST')
        self._execute_tool_move(arm,actual[:3,3],r)

    def check_success(self):
        passed=super().check_success()
        if self.stir_recovery_enabled:
            verified=bool(self.stir_recovery_report.get('probe',{}).get('miss_verified')
                and self.recovery_supervision_started and self.stir_monitor.success)
            self.info['success_checks']['successful_stir_recovery']=verified
            self.stir_recovery_report['recovered']=verified
            return bool(passed and verified)
        return passed

    def _refine_recovery_contact(self,arm,progress):
        """Refine an ineffective contact using bounded, fully checked descent."""
        if (not (self.stir_recovery_enabled or getattr(self,'stir_sweep_enabled',False)) or self.fsm_state!='STIR_PUSH'
                or progress['maximum_food_displacement_m']>=self.stir_monitor.minimum_food_motion_m
                or progress['direction_reversals']<=self._recovery_last_refinement_reversal
                or len(self.recovery_contact_refinements)>=3):return
        actual=self.spatula.pose.to_transformation_matrix();r=actual[:3,:3]
        step=float(self.stir_recovery_config.get('descent_step_m',.005))
        goal=actual[:3,3]+[0,0,-step]
        if not self._stir_candidate_geometry_clear(goal,goal,r):return
        previous=self.fsm_state;self._transition('STIR_RECOVERY_ADJUST')
        try:
            if not self._object_route_reachable(arm,[(goal,r)]):return
            self._execute_tool_move(arm,goal,r)
            observed=self.spatula.pose.to_transformation_matrix()
            point=self._stir_contact_point();before=actual[:3,3]+r@point
            after=observed[:3,3]+observed[:3,:3]@point
            item={'food_motion_before_m':progress['maximum_food_displacement_m'],
                'direction_reversals_before':progress['direction_reversals'],
                'requested_descent_m':step,'observed_descent_m':float(before[2]-after[2])}
            self.recovery_contact_refinements.append(item)
            self._recovery_last_refinement_reversal=progress['direction_reversals']
            self.stir_recovery_report['contact_refinements']=self.recovery_contact_refinements
            if self.stir_engagement is not None:
                self.stir_engagement['after_blade_center_m']=after.tolist()
            print('[W1 recovery contact refinement]',item,flush=True)
        finally:self._transition(previous)

    def _stir_cycles_complete(self,cycles):
        return not self.stir_sweep_enabled or self.stir_sweep_pair>=2

    def _move_wide_stir(self,arm):
        from scripts.w1_stir_sweep import sweep_frame,sweep_targets
        actual=self.spatula.pose.to_transformation_matrix();r=actual[:3,:3]
        point=self._stir_contact_point();observed=actual[:3,3]+r@point
        if self.stir_sweep_frame is None:
            self.stir_sweep_frame=sweep_frame(observed,self.stir_plan['heading_rad'],self.pot_center)
        anchor,forward,lateral=self.stir_sweep_frame
        height=min(float(observed[2]),self.stir_engagement['after_blade_center_m'][2]+.0005)
        pushing=self.fsm_state=='STIR_PUSH'
        if pushing:
            lanes=(0.,) if self.stir_sweep_pair%2==0 else (.025,.020,.015)
            choices=[(half,lane) for lane in lanes for half in ((.030,.025,.0225) if lane==0. else (.025,.0225))]
        else:
            half,lane=self._stir_sweep_selected
            choices=[(candidate,lane) for candidate in (half,.025,.0225) if candidate<=half]
        for half,lane in choices:
            for lift in (0.,.001,.002):
                positive,negative=sweep_targets(anchor,forward,lateral,half,lane,height+lift)
                if not self._stir_candidate_geometry_clear(positive-r@point,negative-r@point,r):continue
                targets=[positive,negative] if pushing else [negative]
                route=[(p-r@point,r) for p in targets]
                if not self._object_route_reachable(arm,route):continue
                goal=targets[0]
                self._execute_tool_move(arm,goal-r@point,r)
                after=self.spatula.pose.to_transformation_matrix()
                observed_after=after[:3,3]+after[:3,:3]@point
                self.stir_sweep_legs.append({'phase':self.fsm_state,'pair':self.stir_sweep_pair,
                    'selected_total_span_m':2*half,'selected_lane_m':lane,
                    'before_blade_center_m':observed.tolist(),'target_blade_center_m':goal.tolist(),
                    'after_blade_center_m':observed_after.tolist()})
                self._stir_sweep_selected=(half,lane)
                if not pushing:self.stir_sweep_pair+=1
                print('[W1 wide stir]',self.stir_sweep_legs[-1],flush=True)
                return
        raise RuntimeError('No safe wide stirring lane; refusing fallback to a narrow repeated stroke')

    def _move_tool(self,arm,position,rotation):
        phase=self.fsm_state
        result=self._move_tool_contact(arm,position,rotation)
        if phase=='STIR_LOWER' and self.stir_blade_down_rad is not None and self.stir_engagement is None:
            self._engage_stir_pitch(arm)
        return result

    def _move_tool_contact(self,arm,position,rotation):
        if self.fsm_state=='STIR_LOWER':
            from scripts.w1_motion_quality import rotation_distance_deg
            actual=self.spatula.pose.to_transformation_matrix();current=actual[:3,:3]
            tip=self._stir_contact_point();center=np.asarray(position)+rotation@tip
            observed_center=actual[:3,3]+current@tip
            contacts=[c for c in self.scene.get_contacts() if 'spatula' in {b.entity.name for b in c.bodies}
                and bool({b.entity.name for b in c.bodies}&set(self.foods))]
            touching_food=any(np.linalg.norm(point.impulse)>1e-7 for c in contacts for point in c.points)
            separation=min((float(point.separation) for c in contacts for point in c.points),default=float('inf'))
            if (touching_food or separation<=.003) and np.linalg.norm(observed_center[:2]-self.pot_center[:2])<self.pot_radius-.005:
                # Start short pushes from an existing contact or a <=3 mm
                # food proximity manifold. Proximity alone never contributes
                # to the independent force-contact or visible-motion judge.
                self.stir_adaptations.append({'phase':self.fsm_state,'already_touching_food':touching_food,
                    'food_surface_separation_m':separation,
                    'commanded_orientation_change_deg':0.,'observed_blade_center_m':observed_center.tolist()})
                if not touching_food:
                    for tilt in (-.03,-.06):
                        contact_rotation=current@t3d.euler.euler2mat(0,tilt,0)
                        root=observed_center-contact_rotation@tip
                        if not self._object_route_reachable(arm,[(root,contact_rotation)]):continue
                        self.stir_adaptations[-1]['commanded_orientation_change_deg']=float(abs(np.degrees(tilt)))
                        return self._execute_tool_move(arm,root,contact_rotation)
                return self._execute_tool_move(arm,actual[:3,3],current)
            # Food contact during entry can passively tilt the thin handle.
            # Lower the observed blade toward the contact point while keeping
            # its orientation, instead of commanding a corrective twist.
            for clearance in (0.,.002,.004,.006,.01):
                root=center-current@tip+[0,0,clearance]
                if not self._object_route_reachable(arm,[(root,current)]):continue
                self.stir_adaptations.append({'phase':self.fsm_state,
                    'observed_orientation_difference_deg':rotation_distance_deg(rotation,current),
                    'commanded_orientation_change_deg':0.,'blade_center_height_adjustment_m':clearance})
                return self._execute_tool_move(arm,root,current)
            raise RuntimeError('No collision-free lowering path for the observed blade orientation')
        if self.fsm_state not in {'STIR_PUSH','STIR_REVERSE'}:
            return self._execute_tool_move(arm,position,rotation)
        # Follow the observed contact surface. Keep the current orientation
        # while making a short planar stroke instead of undoing passive tool
        # rotation caused by the food and pressing toward a fixed height.
        from scripts.w1_motion_quality import rotation_distance_deg
        progress=self.stir_monitor.report()
        self._refine_recovery_contact(arm,progress)
        if self.stir_sweep_enabled:return self._move_wide_stir(arm)
        if (self.fsm_state=='STIR_PUSH' and progress['direction_reversals']>=1
                and progress['maximum_food_displacement_m']<self.stir_monitor.minimum_food_motion_m
                and not self.stir_recovery_enabled
                and not getattr(self,'_stir_contact_pivot_done',False)):
            observed=self.spatula.pose.to_transformation_matrix();tip=self._stir_contact_point()
            center=observed[:3,3]+observed[:3,:3]@tip;previous=self.fsm_state
            self._transition('STIR_LOWER')
            for tilt in (-.03,-.06):
                candidate=observed[:3,:3]@t3d.euler.euler2mat(0,tilt,0)
                root=center-candidate@tip
                if not self._object_route_reachable(arm,[(root,candidate)]):continue
                self.stir_adaptations.append({'phase':'STIR_CONTACT_PIVOT',
                    'reason':'Food displacement below configured minimum after a reciprocal stroke',
                    'food_displacement_before_m':progress['maximum_food_displacement_m'],
                    'commanded_orientation_change_deg':float(abs(np.degrees(tilt)))})
                self._execute_tool_move(arm,root,candidate)
                self._stir_contact_pivot_done=True
                break
            self._transition(previous)
        actual=self.spatula.pose.to_transformation_matrix();current=actual[:3,:3]
        tip=self._stir_contact_point();observed_tip=actual[:3,3]+current@tip
        heading=self.stir_plan['heading_rad'];direction=np.array([np.cos(heading),np.sin(heading),0.])
        preferred=getattr(self,'stir_direction_sign',1)
        for polarity in (preferred,-preferred):
            sign=(1 if self.fsm_state=='STIR_PUSH' else -1)*polarity
            for stroke in (self._stir_stroke_length(),.018,.012):
                goal_tip=observed_tip+sign*stroke*direction
                if np.linalg.norm(goal_tip[:2]-self.pot_center[:2])>self.pot_radius-.005:continue
                lifts=(-.002,0.,.002,.004,.006) if self.stir_monitor.time_since_contact>.5 else (0.,.002,.004,.006)
                for lift in lifts:
                    if self.stir_engagement is not None:
                        ceiling=self.stir_engagement['after_blade_center_m'][2]+(.0005 if self.stir_recovery_enabled else .002)
                        lift=min(lift,float(ceiling-goal_tip[2]))
                        if lift<-.004:continue
                    root=goal_tip-current@tip+[0,0,lift]
                    if not self._object_route_reachable(arm,[(root,current)]):continue
                    self.stir_direction_sign=polarity
                    self.stir_adaptations.append({'phase':self.fsm_state,'observed_orientation_difference_deg':rotation_distance_deg(rotation,current),
                        'commanded_orientation_change_deg':0.,'stroke_m':stroke,'stroke_direction_sign':polarity,'blade_tip_height_adjustment_m':lift,
                        'observed_blade_center_m':observed_tip.tolist(),'target_blade_center_m':(goal_tip+[0,0,lift]).tolist()})
                    return self._execute_tool_move(arm,root,current)
        raise RuntimeError('No collision-free short stirring stroke from the observed contact grasp')

    def _food_release_target(self,kind,arm,xy,rotation=None,require_reachable=True):
        p,r=super()._food_release_target(kind,arm,xy,rotation,require_reachable)
        p[2]=max(float(p[2]),self.release_height_hints.get(kind,0.))
        if require_reachable:self.placement_release_heights[kind]=float(p[2])
        return p,r

    def _return_rotation_allowed(self,rest,rotation):
        points=self.tool_vertices@rotation.T+np.asarray(rest)
        local=(points[:,:2]-self.tool_rest[:2])@self.tool_return_rotation
        return bool(np.all(np.abs(local-self.tool_return_offset)<np.asarray(self.tool_return_half)-.005))

    def play_once(self):
        info=super().play_once()
        info.update(scene_sample=self.scene_sample,generalized_assignment=self.generalized_assignment,
                    grasp_assignment_checks=self.grasp_assignment_checks,
                    placement_release_heights=self.placement_release_heights,
                    tool_grasp_anchor=self.tool_metadata['grasp_point_tool_local'],stir_adaptations=self.stir_adaptations,
                    stir_engagement=self.stir_engagement)
        if self.stir_recovery_enabled:info['stir_recovery']=self.stir_recovery_report
        if self.stir_sweep_enabled:
            info['stir_sweep']={'requested_total_span_m':.060,'requested_lane_spacing_m':.025,
                'completed_pairs':self.stir_sweep_pair,'legs':self.stir_sweep_legs,
                'contact_refinements':self.recovery_contact_refinements}
        return info
