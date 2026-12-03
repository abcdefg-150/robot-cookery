"""Right-lower to left-upper stirring along the spatula work-frame X axis."""
import numpy as np
import transforms3d as t3d
from scipy.spatial.transform import Rotation, Slerp
from scipy.spatial import ConvexHull

from .w1_finals_smooth_stir import w1_finals_smooth_stir
from scripts.w1_tool_frames import tool_frames, frame_poses, bounded_push_distance
from scripts.w1_tool_route import plan_tool_entry
from scripts.w1_real_stir_prior import retarget_rotation
from scripts.w1_motion_quality import rotation_distance_deg


class w1_finals_diagonal_stir(w1_finals_smooth_stir):
    def setup_demo(self, **kwargs):
        options = kwargs.get('diagonal_stir') or {}
        self.diagonal_heading = np.deg2rad(float(options.get('table_heading_deg', 135.)))
        if not np.deg2rad(130.) <= self.diagonal_heading <= np.deg2rad(140.):
            raise ValueError('Diagonal push must point from table right-lower to left-upper')
        self.diagonal_axis = np.array([np.cos(self.diagonal_heading), np.sin(self.diagonal_heading), 0.])
        self.diagonal_legs = []
        self.diagonal_repositions = []
        self.diagonal_depth_retries = 0
        self.spatula_grasp_mode = options.get('spatula_grasp_mode','inclined')
        if self.spatula_grasp_mode not in ('inclined','vertical','prefer_vertical','v14_inclined'):
            raise ValueError('Unknown spatula grasp mode')
        self.spatula_grasp_advance_m = float(options.get('spatula_grasp_advance_m', 0.))
        self.spatula_grasp_height_offset_m = float(options.get('spatula_grasp_height_offset_m', 0.))
        self.spatula_grip_stiffness = float(options.get('spatula_grip_stiffness', 6000.))
        self.inward_stroke_m = options.get('inward_stroke_m')
        if self.inward_stroke_m is not None:
            self.inward_stroke_m = float(self.inward_stroke_m)
            if not .015 <= self.inward_stroke_m <= .065:
                raise ValueError('inward_stroke_m must be within 15–65 mm')
        self.inward_left_min_stroke_m = float(options.get('inward_left_min_stroke_m', .025))
        self.inward_left_hover_clearance_m = float(options.get('inward_left_hover_clearance_m', .010))
        self.inward_depth_offsets_m = tuple(float(x) for x in options.get(
            'inward_depth_offsets_m', (.004, .009, .014, .019, .024)))
        self.inward_left_approach_descent_m = float(options.get('inward_left_approach_descent_m', .020))
        self.inward_left_max_stroke_m = float(options.get('inward_left_max_stroke_m', self.inward_stroke_m or .045))
        self.inward_left_depth_bias_m = float(options.get('inward_left_depth_bias_m', 0.))
        if not self.inward_depth_offsets_m or any(x <= 0. or x > .035 for x in self.inward_depth_offsets_m):
            raise ValueError('inward_depth_offsets_m must contain depths in (0, 35] mm')
        self.first_push_travel_m = options.get('first_push_travel_m')
        if self.first_push_travel_m is not None and not .008 <= self.first_push_travel_m <= .045:
            raise ValueError('first_push_travel_m must be within 8–45 mm')
        self.vertical_contact_release = bool(options.get("vertical_contact_release", False))
        self.height_aware_return_edge = bool(options.get('height_aware_return_edge', False))
        self.pan_release_offsets = options.get('pan_release_offsets') or {}
        self.inward_strokes = []
        # Keep both deliberate misses and the corrective expert stroke in the
        # native episode. Only verified strokes are used for success checks.
        self.inward_attempts = []
        self.inward_contact = None
        self.short_push_m = options.get('lane_change_short_push_m')
        if self.short_push_m is not None:
            self.short_push_m = float(self.short_push_m)
            if not .012 <= self.short_push_m <= .060:
                raise ValueError('lane_change_short_push_m must be within 12–60 mm')
        self.diagonal_lane = 0.
        self.lane_attempts = []
        self.stir_target_food = None
        self.continuous_entry_max_duration = 20.
        self.continuous_entry_skip_redundant_transport = True
        self.tool_path_ik_restarts = 8
        self.diagonal_anchor = None
        self.diagonal_containment = {'samples': 0, 'food_escape_samples': 0,
                                     'maximum_food_hull_radius_m': 0.}
        super().setup_demo(**kwargs)
        self.spatula_frames = tool_frames(self.tool_metadata)
        if self.inward_stroke_m is not None:
            self.scene_sample['stir_pattern'] = 'inward_alternating_faces'
        self.tool_frame_definitions = {
            'schema': 'w1_spatula_work_frames_v2', 'parent': 'spatula', 'units': 'm',
            'pose_order': 'world xyz + wxyz',
            'axes': {'x': 'blade centre toward blade lip', 'y': 'blade width, Z cross X',
                     'z': 'working-face normal orthogonal to blade work X'},
            'tool_from_frame': {k: v.tolist() for k, v in self.spatula_frames.items()},
            'training_images_contain_debug_axes': False,
        }

    def load_actors(self):
        super().load_actors()
        if self.spatula_grasp_advance_m or self.spatula_grasp_height_offset_m:
            original = np.asarray(self.tool_metadata['grasp_point_tool_local'])
            shifted = original + [self.spatula_grasp_advance_m, 0., self.spatula_grasp_height_offset_m]
            self.tool_metadata['grasp_point_tool_local'] = shifted.tolist()
            self.scene_sample['tool_grasp_point_tool_local'] = shifted.tolist()
            self.scene_sample['tool_grasp_point_original_tool_local'] = original.tolist()

    def _apply_spatula_grip_stiffness(self, side):
        entity = getattr(self.robot, f'{side}_entity')
        for joint in entity.get_active_joints():
            if joint.name in ('g2_left_joint', 'g2_right_joint'):
                joint.set_drive_property(stiffness=self.spatula_grip_stiffness, damping=200., force_limit=50.)

    def _pick(self, kind, side):
        grasp = super()._pick(kind, side)
        if kind == 'spatula' and self.spatula_grip_stiffness != 6000.:
            # Use the baseline gain while the jaws close. Increase the
            # steady holding gain once the thin neck is already clamped.
            self._apply_spatula_grip_stiffness(side)
        return grasp

    def export_tool_frames(self):
        return frame_poses(self.spatula.pose.to_transformation_matrix(), self.spatula_frames)

    def _stir_heading_candidates(self, heading):
        # A failed diagonal corridor must be rejected, never silently replaced
        # by the older opposite diagonal or a transverse sweep.
        return (self.diagonal_heading,)

    def _grasp_rotation_candidates(self, name, arm, candidates):
        if name != 'spatula':
            return super()._grasp_rotation_candidates(name, arm, candidates)
        axis = self.spatula.pose.to_transformation_matrix()[:3, 0]
        yaw = float(np.arctan2(axis[1], axis[0]))
        vertical = np.array([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]])
        aligned = t3d.euler.euler2mat(0., 0., yaw) @ vertical
        if self.spatula_grasp_mode == 'vertical':
            return [aligned]
        if self.spatula_grasp_mode == 'v14_inclined':
            return [aligned @ t3d.euler.euler2mat(0., 0., -.8)]
        # Lean along the handle while preserving the transverse jaw-closing
        # axis. A vertical grip leaves the flange outside the right arm's
        # reach after the tool is pitched down along the new diagonal.
        inclined = [aligned @ t3d.euler.euler2mat(0., 0., lean) @ t3d.euler.euler2mat(roll, 0., 0.)
                    for lean in (-1., -.8, -.6) for roll in (0., .15, -.15)]
        return [aligned, *inclined] if self.spatula_grasp_mode == 'prefer_vertical' else inclined

    def _grasp_height_candidates(self, name):
        if name == 'spatula':
            # The inclined jaw pads need tabletop clearance. This is a TCP
            # height search, not a displacement of the tested handle junction.
            return (0., .002, -.002, .004, .006, .008)
        return super()._grasp_height_candidates(name)

    def _stir_food_candidates(self):
        return tuple(k for k in ('green_pepper','eggplant','potato','small_pepper') if k in self.foods)

    def _stir_food_height_offsets(self):
        return (.054, .064, .044, .074)

    def _stir_start_backoff(self):
        # Finish the wrist turn in the near/right corridor before reaching
        # the food. Turning directly on a vegetable passively tips the blade.
        return .065

    def _stir_pitch_candidates(self):
        desired = t3d.euler.euler2mat(0.,0.,self.diagonal_heading) @ t3d.euler.euler2mat(
            0.,self.stir_blade_down_rad,0.) @ t3d.euler.euler2mat(np.pi,0.,0.)
        tool = desired @ self.spatula_frames['spatula_work'][:3,:3].T
        return (float(np.arcsin(np.clip(-tool[2,0],-1,1))),)

    def _prior_rotation(self, phase):
        reference, held = self.real_stir_reference
        rotation = retarget_rotation(reference, held, self.real_stir_prior.relative_quaternion(phase),
                                     self.real_stir_rotation_cap)
        work = rotation @ self.spatula_frames['spatula_work'][:3,:3]
        pitch = float(np.arcsin(np.clip(-work[2,0],-1,1)))
        correction = np.clip(pitch,self.stir_blade_down_rad-np.deg2rad(5),
                             self.stir_blade_down_rad+np.deg2rad(5))-pitch
        axis = np.cross([0.,0.,1.],work[:,0]);axis /= np.linalg.norm(axis)
        return t3d.axangles.axangle2mat(axis,correction) @ rotation

    def _stir_entry_waypoints(self, arm, hover, rotation, start=None, tool_pose=None):
        actual = self.spatula.pose.to_transformation_matrix() if tool_pose is None else tool_pose
        point = self._stir_contact_point()
        flat = actual[:3, :3]
        orientations = Slerp([0., 1.], Rotation.from_matrix(np.stack([flat, rotation])))
        # Turn in empty space to the near/right of the pan, then enter the
        # bowl with the working orientation already established. A turn
        # directly above a vegetable bends the grasp instead of moving food.
        for dx, height in ((.20, .86), (.22, .875), (.20, .89), (.18, .86)):
            first = actual[:3, 3] + flat @ point
            last = np.array([self.pot_center[0]+dx, self.pot_center[1]-.08, height])
            route = [(first-flat@point, flat)]
            for alpha in (.2, .4, .6, .8, 1.):
                r = orientations(alpha).as_matrix()
                center = (1.-alpha)*first + alpha*last
                route.append((center-r@point, r))
            inside = np.array([self.pot_center[0]+.065, self.pot_center[1]-.065,
                               max(self.pot_rim+.025, float((np.asarray(hover)+rotation@point)[2]))])
            for approach in ([(hover, rotation)], [(inside-rotation@point, rotation), (hover, rotation)]):
                candidate = route + approach
                q = self.dual_coordinator._q(str(arm)) if start is None else np.asarray(start)
                for p, r in candidate:
                    q = self._tool_endpoint_ik(str(arm), p, r, q)
                    if q is None:break
                if q is None:continue
                plan=plan_tool_entry(self,str(arm),candidate[1:],start=start,max_duration=20.,min_duration=3.)
                if plan is not None and plan['all_control_samples_collision_checked']:
                    self._diagonal_entry_plan=plan
                    self._diagonal_entry_targets=candidate[1:]
                    return candidate
        return None

    def _tool_entry_preflight(self, arm, entry, root, end, rotation, start=None):
        plan=getattr(self,'_diagonal_entry_plan',None)
        if plan is None or not plan['all_control_samples_collision_checked']:return False
        return self._object_route_reachable(arm,[(root,rotation),(end,rotation)],start=plan['position'][-1])

    def _continuous_entry_plan(self, side, waypoints):
        plan=getattr(self,'_diagonal_entry_plan',None)
        targets=getattr(self,'_diagonal_entry_targets',[])
        same=(len(targets)==len(waypoints) and all(np.allclose(p,q) and np.allclose(r,s)
              for (p,r),(q,s) in zip(targets,waypoints)))
        if (same and plan is not None and plan['all_control_samples_collision_checked']
                and np.allclose(plan['position'][0],self.dual_coordinator._q(str(side)),atol=1e-5,rtol=0)):
            return plan
        return super()._continuous_entry_plan(side,waypoints)

    def _execute_stir_entry(self, arm, waypoints):
        super()._execute_stir_entry(arm, waypoints)
        entry = self.continuous_tool_entry
        entry['scope'] = 'checked transport, continuous free-space tilt and angled pan approach'
        entry['tilt_and_approach_duration_s'] = entry.pop('rotation_duration_s')
        entry['rotation_waypoints'] = 5
        entry['angled_approach_waypoints'] = len(waypoints)-6

    def _food_hulls_world(self):
        return {k: self.food_vertices[k] @ a.pose.to_transformation_matrix()[:3, :3].T + a.pose.p
                for k, a in self.foods.items()}

    def _rim_limited_stroke(self, start, direction, rotation, point, maximum, hulls):
        blade = (self.tool_vertices-point) @ rotation.T
        return bounded_push_distance(start, direction, hulls, self.pot_center,
            self.pot_radius-.008, maximum,
            blade_front_reach=max(0.,float(np.max(blade@direction))))

    def _stir_corridors(self, kind, direction, rotation, height_offsets, contact_point):
        hulls = self._food_hulls_world()
        lateral = np.array([-direction[1],direction[0],0.])
        for offset in (0.,-.030,.030,-.040,.040):
            for extra,root,_ in super()._stir_corridors(kind,direction,rotation,height_offsets,contact_point):
                root += offset*lateral
                blade_center = root+rotation@contact_point
                relative = blade_center-self.pot_center
                if relative[0] <= 0 or relative[1] >= 0:
                    continue
                length,guarded = self._rim_limited_stroke(blade_center,direction,rotation,contact_point,
                                                        self.short_push_m or .060,hulls)
                if length < .012:
                    break
                end = root+min(length,self._stir_stroke_length())*direction
                yield extra,root,end

    def _engage_stir_pitch(self, arm):
        # Once food contact has passively raised the blade, pitching around
        # its centre would drive its tip farther into the pan. Use the tip
        # auxiliary frame as a fixed pivot and lift the shaft instead.
        for attempt in range(3):
            actual = self.spatula.pose.to_transformation_matrix()
            rotation = actual[:3, :3]
            work = rotation @ self.spatula_frames['spatula_work'][:3,:3]
            pitch = float(np.arcsin(np.clip(-work[2, 0], -1, 1)))
            correction = self.stir_blade_down_rad - pitch
            if abs(correction) <= np.deg2rad(5.):
                blade=self.tool_vertices[self.tool_vertices[:,0]>.12]@rotation.T+actual[:3,3]
                center=actual[:3,3]+rotation@self._stir_contact_point()
                self.stir_engagement={'mode':'blade_pitch','angle_reference':'spatula_work_x',
                    'requested_blade_down_deg':float(np.rad2deg(self.stir_blade_down_rad)),
                    'observed_blade_down_deg':float(np.rad2deg(pitch)),
                    'observed_shaft_down_deg':float(np.rad2deg(np.arcsin(np.clip(-rotation[2,0],-1,1)))),
                    'minimum_blade_world_z_m':float(blade[:,2].min()),'pan_floor_world_z_m':self.pot_floor,
                    'pan_rim_world_z_m':self.pot_rim,'before_blade_center_m':center.tolist(),
                    'after_blade_center_m':center.tolist(),'feedback_attempt':attempt}
                self.stir_adaptations.append(dict(phase='STIR_ENGAGEMENT',**self.stir_engagement))
                return
            if abs(correction) > np.deg2rad(20.):
                raise RuntimeError('Observed blade pitch needs more than a small contact correction')
            point = self.spatula_frames['spatula_tip'][:3, 3]
            pivot = actual[:3, 3] + rotation @ point
            axis = np.cross([0., 0., 1.], work[:, 0])
            axis /= np.linalg.norm(axis)
            route = []
            for alpha in (.25, .5, .75, 1.):
                r = t3d.axangles.axangle2mat(axis, alpha * correction) @ rotation
                route.append((pivot - r @ point, r))
            if not all(self._stir_candidate_geometry_clear(p, p, r) for p, r in route):
                raise RuntimeError('Tip-pivot contact adjustment intersects the pan')
            plan = plan_tool_entry(self, str(arm), route, max_duration=6.5, min_duration=1.25)
            if plan is None:raise RuntimeError('No fully checked tip-pivot pitch correction')
            self.dual_coordinator._execute('STIR_LOWER', {str(arm): plan}, {str(arm): 'STIR_LOWER'})
            self._wait(.15)
            self._remember_grasp(str(arm), self.spatula)
            self.stir_adaptations.append({'phase':'STIR_ENGAGEMENT', 'mode':'continuous_tip_pivot',
                'attempt':attempt, 'pivot_frame':'spatula_tip', 'pivot_world_m':pivot.tolist(),
                'requested_pitch_change_deg':float(np.rad2deg(correction)),
                'duration_s':plan['duration_s'], 'all_control_samples_collision_checked':True})
        raise RuntimeError('Physical blade pitch did not converge after tip-pivot correction')

    def _observe_physics(self):
        super()._observe_physics()
        if self.inward_contact is not None:
            self._observe_inward_contact()
        if (getattr(self,'stir_monitor',None) is not None and self.stir_monitor.active
                and self.fsm_state in {'STIR_PUSH','STIR_REVERSE'}):
            if not hasattr(self,'diagonal_planar_motion'):self.diagonal_planar_motion={}
            for name in self.stir_monitor.contacted:
                distance=float(np.linalg.norm(self.foods[name].pose.p[:2]-self.stir_monitor.initial_foods[name][:2]))
                self.diagonal_planar_motion[name]=max(distance,self.diagonal_planar_motion.get(name,0.))
        if (getattr(self, '_recording', False)
                and self.fsm_state in {'STIR_APPROACH','STIR_LOWER', 'STIR_PUSH', 'STIR_REVERSE','STIR_REPOSITION',
                                       'STIR_RECOVERY_ADJUST','STIR_WITHDRAW'}):
            radii = [float(np.linalg.norm(v[:, :2] - self.pot_center[:2], axis=1).max())
                     for v in self._food_hulls_world().values()]
            audit = self.diagonal_containment
            audit['samples'] += 1
            audit['maximum_food_hull_radius_m'] = max(audit['maximum_food_hull_radius_m'], *radii)
            audit['food_escape_samples'] += int(max(radii) >= self.pot_radius + .003)

    def _observe_inward_contact(self):
        actual = self.spatula.pose.to_transformation_matrix()
        tip = actual[:3, 3] + actual[:3, :3] @ self.spatula_frames['spatula_tip'][:3, 3]
        for contact in self.scene.get_contacts():
            names = {body.entity.name for body in contact.bodies}
            if 'spatula' not in names or not any(np.linalg.norm(p.impulse) > 1e-7 for p in contact.points):
                continue
            for name in names.intersection(self.foods):
                center = self.foods[name].pose.p
                below = float(center[2] - tip[2])
                if below > 0.:
                    self.inward_contact[name] = max(self.inward_contact.get(name, 0.), below)

    def _inward_candidates(self, sign, rotation, tip, hulls):
        forward = self.diagonal_axis
        lateral = np.cross([0., 0., 1.], forward)
        axes = np.stack((forward, lateral, [0., 0., 1.]))
        blade = ((self.tool_vertices[self.tool_vertices[:, 0] > .12] - tip) @ rotation.T) @ axes.T
        leading = blade[blade[:, 0] * sign >= np.quantile(blade[:, 0] * sign, .55)][::7]
        floor = self.pot_floor - self.pot_center[2]
        previous_foods = set(self.stir_monitor.moved_foods)
        max_food_z = max(hull[:, 2].max() for hull in hulls.values()) - self.pot_center[2]
        options = []
        for name, hull in hulls.items():
            position = (self.foods[name].pose.p - self.pot_center) @ axes.T
            local = (hull - self.pot_center) @ axes.T
            planes = ConvexHull(local).equations
            normals, offsets = planes[:, :3], planes[:, 3]
            surface_distance = leading @ normals.T + offsets
            depths = np.asarray(self.inward_depth_offsets_m) if self.inward_strokes else np.array([.004, .009, .014, .019])
            heights = np.unique(np.maximum(floor + .005, position[2] - depths))
            for lane in position[1] + np.array([0., -.015, .015, -.030, .030, -.045, .045]):
                if lane < local[:, 1].min() - .040 or lane > local[:, 1].max() + .040:
                    continue
                for z in heights:
                    if z > position[2] - .002:
                        continue
                    # Project only the portion of the blade low enough to
                    # reach food. On the return side the shaft points into
                    # the motion and must not count as a leading blade edge.
                    low_blade = blade[blade[:, 2] + z < max_food_z + .002]
                    if not len(low_blade):
                        continue
                    reach = max(0., float((low_blade[:, 0] * sign).max()))
                    half_width = float(np.abs(low_blade[:, 1]).max())
                    face_distance = surface_distance
                    if sign < 0 and self.height_aware_return_edge:
                        # The high heel of the pitched spatula passes over short
                        # vegetables. Only the submerged blade can lead this push.
                        active = blade[blade[:, 2] + z < local[:, 2].max() + .002]
                        if not len(active):
                            continue
                        along_push = active[:, 0] * sign
                        lip = active[along_push >= np.quantile(along_push, .55)][::7]
                        face_distance = lip @ normals.T + offsets
                    for distance in np.arange(.015, .115, .0075):
                        uvz = np.array([-sign * distance, lane, z])
                        start = uvz @ axes + self.pot_center
                        max_travel = min(distance, self.inward_stroke_m, sign * (
                            start[0] - self.pot_center[0]) / abs(forward[0]))
                        if sign < 0:
                            max_travel = min(max_travel, self.inward_left_max_stroke_m)
                        if max_travel < .014:
                            continue
                        initial = face_distance + uvz @ normals.T
                        gap = float(initial.max(axis=1).min())
                        if not -.003 <= gap <= max_travel + .003:
                            continue
                        length, guarded = bounded_push_distance(
                            start, sign * forward, hulls, self.pot_center, self.pot_radius - .008,
                            max_travel, blade_half_width=half_width, blade_front_reach=reach)
                        if length < .014:
                            continue
                        shifts = np.linspace(.004, length, 6)[:, None] * sign * normals[:, 0]
                        engagement = (initial[None] + shifts[:, None, :]).max(axis=2).min(axis=1)
                        if engagement.min() > .002:
                            continue
                        end = start + length * sign * forward
                        if not self._stir_candidate_geometry_clear(start - rotation @ tip, end - rotation @ tip, rotation):
                            continue
                        preferred_food = 'green_pepper' if sign > 0 else 'eggplant'
                        score = (name in previous_foods, name != preferred_food,
                                 abs(gap - .004) + max(0., engagement.min()) * 2.
                                 - .35 * length - .25 * (position[2] - z))
                        options.append((score, name, start, end, guarded))
        for _, name, start, end, guarded in sorted(options, key=lambda option: option[0]):
            yield name, start, end, guarded

    def _rank_inward_approaches(self, candidates, hulls, tool_offsets, descent):
        """Prefer low starts with the least food in the vertical descent path."""
        shadows = []
        for hull in hulls.values():
            floor = hull.copy()
            floor[:, 2] = self.pot_floor - .005
            planes = ConvexHull(np.concatenate((hull, floor))).equations
            shadows.append((hull.min(0), hull.max(0), planes[:, :3], planes[:, 3]))

        def overlap(candidate):
            points = tool_offsets[::3] + candidate[1] + [0., 0., descent]
            maximum, cumulative = 0., 0.
            for lower, upper, normals, offsets in shadows:
                nearby = points[np.all((points[:, :2] >= lower[:2]) &
                                       (points[:, :2] <= upper[:2]), axis=1) & (points[:, 2] < upper[2])]
                if not len(nearby):
                    continue
                penetration = np.maximum(0., -(nearby @ normals.T + offsets).max(axis=1))
                maximum = max(maximum, float(penetration.max()))
                cumulative += float(penetration.sum())
            return maximum, cumulative

        return sorted(candidates, key=overlap)

    def _stir(self):
        if self.inward_stroke_m is None:
            return super()._stir()
        arm = self.tool_arm
        self._transition('STIR_SEARCH')
        kind, heading, pitch, extra, root, end, rotation, direction = self._minimal_stir_plan(arm)
        self.stir_plan = {'target_food': kind, 'heading_rad': heading, 'pitch_rad': pitch,
                          'height_offset_m': extra, 'start_root': root.tolist(), 'end_root': end.tolist(),
                          'stroke_m': self.inward_stroke_m, 'contact_point_tool_local': self._stir_contact_point().tolist()}
        self._transition('STIR_APPROACH')
        self._execute_stir_entry(arm, self._minimal_stir_entry)
        if self.stir_recovery_enabled:
            self._before_stir_contact(arm, root, rotation, direction)
        planner = getattr(self.robot, f'{arm}_planner')
        velocity, acceleration = planner.trajectory_velocity_limits, planner.trajectory_acceleration_limits
        scale = self._stir_motion_scale()
        planner.trajectory_velocity_limits = (np.asarray(velocity) * scale).tolist()
        planner.trajectory_acceleration_limits = (np.asarray(acceleration) * scale).tolist()
        self.stir_monitor.begin(direction, {k: v.pose.p for k, v in self.foods.items()})
        try:
            for sign in (1, -1, 1):
                self._execute_inward_stroke(arm, sign, rotation)
                if self.vertical_contact_release:
                    self._lift_after_inward_push(arm)
        finally:
            planner.trajectory_velocity_limits, planner.trajectory_acceleration_limits = velocity, acceleration
        self._transition('STIR_WITHDRAW')
        self._move_tool(arm, *self._minimal_tool_withdraw(arm))
        if not self.stir_monitor.success:
            raise RuntimeError(f'Insufficient inward stirring: {self.stir_monitor.report()}')
        self._transition('STIR_VERIFIED')
        self.stir_monitor.active = False

    def _lift_after_inward_push(self, arm):
        actual = self.spatula.pose.to_transformation_matrix()
        actual_rotation = actual[:3, :3]
        self._transition('STIR_WITHDRAW')
        self._tool_lift_origin = self.tool_vertices @ actual_rotation.T + actual[:3, 3]
        try:
            self._execute_tool_move(arm, actual[:3, 3] + [0., 0., .018], actual_rotation)
        finally:
            self._tool_lift_origin = None
        raised = self.spatula.pose.to_transformation_matrix()
        if not self._stir_candidate_geometry_clear(raised[:3, 3], raised[:3, 3], raised[:3, :3]):
            raise RuntimeError('Blade did not regain pan clearance after vertical release')

    def _execute_inward_stroke(self, arm, sign, rotation):
        tip = self.spatula_frames['spatula_tip'][:3, 3]
        actual = self.spatula.pose.to_transformation_matrix()
        actual_rotation = actual[:3, :3]
        current_tip = actual[:3, 3] + actual_rotation @ tip
        lift_rotation = actual_rotation if self.inward_strokes else rotation
        lift_shift = lift_rotation @ tip
        shift = rotation @ tip
        hulls = self._food_hulls_world()
        tool_offsets = self.tool_vertices - tip
        lowest = min(float((tool_offsets @ r[2]).min()) for r in (lift_rotation, rotation))
        clear_z = max(self.pot_rim, *(hull[:, 2].max() for hull in hulls.values())) - lowest
        lift_clearance = .010 if self.inward_strokes else .006
        if sign < 0:
            lift_clearance = self.inward_left_hover_clearance_m
        stroke_state = 'STIR_PUSH' if sign > 0 else 'STIR_REVERSE'
        self._transition('STIR_REPOSITION')
        release = current_tip
        if self.inward_strokes:
            previous_sign = 1 if self.inward_strokes[-1]['side'] == 'right' else -1
            # Unload the pushing face before the high traverse. Pull a few
            # millimetres away from the pile while lifting the blade.
            release = current_tip - previous_sign * .009 * self.diagonal_axis + [0., 0., .018]
        candidates = self._inward_candidates(sign, rotation, tip, hulls)
        descent = self.inward_left_approach_descent_m if sign < 0 else .010
        if self.inward_strokes:
            candidates = self._rank_inward_approaches(candidates, hulls, tool_offsets @ rotation.T, descent)
        for name, start, end, guarded in candidates:
            if sign < 0 and np.linalg.norm(end - start) < self.inward_left_min_stroke_m:
                continue
            if sign < 0 and self.inward_left_depth_bias_m:
                floor_guard = self.pot_floor + .005
                start = start.copy(); end = end.copy()
                start[2] = max(floor_guard, start[2] - self.inward_left_depth_bias_m)
                end[2] = max(floor_guard, end[2] - self.inward_left_depth_bias_m)
                if not self._stir_candidate_geometry_clear(start - rotation @ tip, end - rotation @ tip, rotation):
                    continue
            # Candidate retries begin from the measured tool pose left by the
            # previous attempt. This is important after a shallow miss: using
            # the original start pose would hide the recovery motion from the
            # collision check and can create a discontinuous command.
            actual = self.spatula.pose.to_transformation_matrix()
            current_tip = actual[:3, 3] + actual[:3, :3] @ tip
            lift_rotation = actual[:3, :3]
            lift_shift = lift_rotation @ tip
            release = current_tip + [0., 0., .018]
            # On later strokes reserve the last part of descent for the
            # inward sweep, so the blade enters at the side of the food.
            approach = start + [0., 0., descent] if self.inward_strokes else start
            height = max(clear_z + lift_clearance, current_tip[2] + .006, approach[2] + .012)
            rise, across = np.r_[release[:2], height], np.r_[start[:2], height]
            # A physical push may pitch the tool in the jaws. Lift out with
            # that measured orientation before restoring pitch over the bowl.
            route = [(rise - lift_shift, lift_rotation), *[(p - shift, rotation) for p in (across, approach, end)]]
            if self.inward_strokes:
                route.insert(0, (release - lift_shift, lift_rotation))
            self.fsm_state = stroke_state
            try:
                clear = self._object_route_reachable(arm, route)
            finally:
                self.fsm_state = 'STIR_REPOSITION'
            if not clear:
                continue
            print('[W1 inward plan]', {'side': 'right' if sign > 0 else 'left', 'target_food': name,
                                      'start_tip_m': start.tolist(), 'end_tip_m': end.tolist()}, flush=True)
            for position, orientation in route[:-2]:
                self._execute_tool_move(arm, position, orientation)
            self._transition('STIR_LOWER')
            self._execute_tool_move(arm, *route[-2])
            actual = self.spatula.pose.to_transformation_matrix()
            before = actual[:3, 3] + actual[:3, :3] @ tip
            target_center = self.foods[name].pose.p.copy()
            contact_depth_correction = 0.
            # A flexible jaw grip can lift the long blade even when the wrist
            # endpoint tracks well. Measure the actual tip before pushing;
            # lower in <=5 mm checked steps until it is below the food centre.
            desired_z = float(target_center[2] - .004)
            if before[2] > desired_z:
                needed = float(before[2] - desired_z)
                if needed > .030:
                    self.inward_attempts.append({'phase': 'STIR_LOWER', 'side': 'left' if sign < 0 else 'right',
                        'target_food': name, 'actual_tip_m': before.tolist(),
                        'food_center_m': target_center.tolist(), 'required_descent_m': needed,
                        'reason': 'tip_too_high_for_safe_closed_loop_correction'})
                    continue
                self._transition('STIR_RECOVERY_ADJUST')
                while before[2] > desired_z + .001:
                    actual = self.spatula.pose.to_transformation_matrix()
                    current_tip = actual[:3, 3] + actual[:3, :3] @ tip
                    step_m = min(.005, float(current_tip[2] - desired_z), .030 - contact_depth_correction)
                    if step_m < .0001:
                        break
                    target_tip = current_tip + [0., 0., -step_m]
                    root = target_tip - actual[:3, :3] @ tip
                    route_clear = (self._stir_candidate_geometry_clear(root, root, actual[:3, :3])
                                   and self._object_route_reachable(arm, [(root, actual[:3, :3])]))
                    if not route_clear:
                        break
                    self._execute_tool_move(arm, root, actual[:3, :3])
                    contact_depth_correction += step_m
                    actual = self.spatula.pose.to_transformation_matrix()
                    before = actual[:3, 3] + actual[:3, :3] @ tip
                self._transition('STIR_LOWER')
                # If further lowering is blocked, the measured blade may
                # already be under the food. Check the sweep from this pose.
                below_center = before[2] < float(self.foods[name].pose.p[2]) - .001
                sweep_clear = below_center and self._object_route_reachable(arm, [route[-1]])
                if not sweep_clear:
                    self.inward_attempts.append({'phase': 'STIR_LOWER', 'side': 'left' if sign < 0 else 'right',
                        'target_food': name, 'actual_tip_m': before.tolist(),
                        'food_center_m': self.foods[name].pose.p.tolist(),
                        'observed_descent_m': contact_depth_correction,
                        'reason': 'closed_loop_depth_correction_blocked'})
                    continue
            goal_root, goal_rotation = route[-1]
            if self.first_push_travel_m and not self.inward_strokes:
                observed_rotation = actual[:3, :3]
                planned_tip = goal_root + goal_rotation @ tip
                remaining = np.linalg.norm((planned_tip - before)[:2])
                fraction = min(1., self.first_push_travel_m / max(remaining, 1e-9))
                goal_tip = before + fraction * (planned_tip - before)
                orientations = Rotation.from_matrix([observed_rotation, goal_rotation])
                goal_rotation = Slerp([0., 1.], orientations)(fraction).as_matrix()
                goal_root = goal_tip - goal_rotation @ tip
                if not self._object_route_reachable(arm, [(goal_root, goal_rotation)]):
                    continue
            before_center = actual[:3, 3] + actual[:3, :3] @ self._stir_contact_point()
            start_time = self._record_step * self.scene.get_timestep()
            self._transition(stroke_state)
            self.inward_contact = {}
            try:
                self._execute_tool_move(arm, goal_root, goal_rotation)
                contacts = self.inward_contact
            finally:
                self.inward_contact = None
            actual = self.spatula.pose.to_transformation_matrix()
            after = actual[:3, 3] + actual[:3, :3] @ tip
            if self.first_push_travel_m:
                fingers = set()
                for contact in self.scene.get_contacts():
                    names = {body.entity.name for body in contact.bodies}
                    if 'spatula' in names and any(np.linalg.norm(p.impulse) > 1e-7 for p in contact.points):
                        fingers.update(names.intersection({'g2_left_link', 'g2_right_link'}))
                if len(fingers) != 2:
                    raise RuntimeError(f'Spatula lost bilateral finger contact after {stroke_state}: {fingers}')
            face_normal = actual[:3, :3] @ self.spatula_frames['spatula_work'][:3, 2]
            face_projection = float(face_normal @ (sign * self.diagonal_axis))
            planned_face = 'back' if sign > 0 else 'working_face'
            if (sign * (before[0] - self.pot_center[0]) < .005 or sign * (before[0] - after[0]) < .005
                    or abs(after[0] - self.pot_center[0]) >= abs(before[0] - self.pot_center[0])
                    or (face_projection < 0) != (sign > 0) or not contacts
                    or self.diagonal_containment['food_escape_samples']):
                attempt = {'phase': stroke_state, 'side': 'right' if sign > 0 else 'left',
                           'target_food': name, 'before_tip_m': before.tolist(),
                           'after_tip_m': after.tolist(), 'tip_below_contacted_food_center_m': contacts,
                           'face_projection': face_projection,
                           'contained': self.diagonal_containment['food_escape_samples'] == 0,
                           'reason': 'shallow_or_misdirected_contact'}
                self.inward_attempts.append(attempt)
                print('[W1 inward recovery miss]', attempt, flush=True)
                unsafe = (sign * (before[0] - self.pot_center[0]) < .005
                          or (face_projection < 0) != (sign > 0)
                          or self.diagonal_containment['food_escape_samples'] > 0)
                if unsafe:
                    raise RuntimeError(f'Inward recovery stopped after unsafe direction, face or containment: {attempt}')
                self._transition('STIR_RECOVERY_ADJUST')
                self._transition('STIR_REPOSITION')
                # Continue through the precomputed, collision-checked lane
                # alternatives. Food hulls are re-read for each physical
                # command, and the next route starts from the observed pose.
                continue
            center_offset = actual[:3, :3] @ (self._stir_contact_point() - tip)
            report = {'phase': stroke_state, 'pair': len(self.inward_strokes),
                      'pattern': 'inward_alternating_faces', 'side': 'right' if sign > 0 else 'left',
                      'face': planned_face, 'face_projection': face_projection, 'target_food': name,
                      'start_s': start_time, 'end_s': self._record_step * self.scene.get_timestep(),
                      'before_tip_m': before.tolist(), 'after_tip_m': after.tolist(),
                      'closed_loop_depth_correction_m': contact_depth_correction,
                      'before_blade_center_m': before_center.tolist(),
                      'after_blade_center_m': (after + center_offset).tolist(),
                      'selected_total_span_m': float(np.linalg.norm(end - start)),
                      'tip_below_contacted_food_center_m': contacts, 'guarded_foods': guarded}
            self.inward_strokes.append(report)
            self.diagonal_legs.append(report)
            self.stir_sweep_legs.append(report)
            self.diagonal_repositions.append({'before_stroke': len(self.inward_strokes),
                                               'target_food': name, 'tip_lift_height_m': float(height)})
            self.stir_monitor.reversals = len(self.inward_strokes) - 1
            print('[W1 inward stroke]', report, self.stir_monitor.report(), flush=True)
            return
        raise RuntimeError(f'No safe low inward stroke from {"right" if sign > 0 else "left"} side')

    def _prepare_stir_cycle(self, arm, cycle):
        monitor = self.stir_monitor
        if monitor.minimum_moved_foods is None or cycle == 0:
            return
        if self.short_push_m is not None:
            if not self._completed_short_lane() or not monitor.success:
                self._prepare_short_push_lane(arm, cycle)
            return
        if monitor.success:
            return
        if self.stir_target_food is None:
            self.stir_target_food = self.stir_plan['target_food']
        remaining = [name for name in self._stir_food_candidates() if name not in monitor.moved_foods]
        if cycle == 1 and self.stir_target_food in remaining and not monitor.moved_foods:
            return
        # Prefer unfulfilled ingredients and keep the X axis aligned while
        # changing lanes above the ingredients between complete strokes.
        remaining.sort(key=lambda name: (name == self.stir_target_food,
                                        -monitor.peak_planar_food_motion[name]))
        actual = self.spatula.pose.to_transformation_matrix()
        point = self.spatula_frames['spatula_work'][:3,3]
        rotation = self._prior_rotation(self.real_stir_prior.template['reference_phase'])
        forward = self.diagonal_axis
        old_anchor = self.diagonal_anchor
        hulls = self._food_hulls_world()
        if self.stir_target_food in remaining and self.diagonal_repositions and self.diagonal_depth_retries < 2:
            step = float(self.stir_recovery_config.get('descent_step_m',.005))
            old_phase = self.fsm_state
            self._transition('STIR_RECOVERY_ADJUST')
            try:
                for advance in (0.,.010,.020):
                    anchor = old_anchor+advance*forward
                    anchor[2] = self.real_stir_contact_height-step
                    travel, _ = self._rim_limited_stroke(anchor,forward,rotation,point,.060,hulls)
                    root = anchor-rotation@point
                    end = root+min(travel,.025)*forward
                    if travel<.008 or not self._stir_candidate_geometry_clear(root,end,rotation):
                        continue
                    # The sloping near wall can block a straight descent.
                    # Move inward on the same axis before lowering if needed.
                    route = [(root,rotation)]
                    if advance:
                        over = root.copy()
                        over[2] += step+self.real_stir_return_lift
                        route.insert(0,(over,rotation))
                    if not self._object_route_reachable(arm,route+[(end,rotation),(root,rotation)]):
                        continue
                    for position, orientation in route:
                        self._execute_tool_move(arm,position,orientation)
                    self.diagonal_anchor = anchor
                    self.real_stir_contact_height = float(anchor[2])
                    self.diagonal_depth_retries += 1
                    item = {'phase':'STIR_RECOVERY_ADJUST','target_food':self.stir_target_food,
                            'requested_descent_m':step,'forward_offset_m':advance,
                            'reason':'target food below movement threshold'}
                    self.stir_adaptations.append(item)
                    print('[W1 diagonal depth retry]',item,flush=True)
                    return
            finally:
                self._transition(old_phase)
        tops = [float(hull[:,2].max()) for hull in hulls.values()]
        blade_min = float(((self.tool_vertices-point)@rotation.T)[:,2].min())
        clearance_z = max(self.pot_rim,max(tops)) + .008 - blade_min
        current_center = actual[:3,3] + actual[:3,:3]@point
        old_phase = self.fsm_state
        self._transition('STIR_REPOSITION')
        try:
            for name in remaining:
                for _, root, end in self._stir_corridors(name,forward,rotation,self._stir_food_height_offsets(),point):
                    anchor = root+rotation@point
                    if np.linalg.norm(anchor[:2]-old_anchor[:2])<.012:
                        continue
                    rise = current_center.copy()
                    rise[2] = max(clearance_z,current_center[2]+.012)
                    over = anchor.copy()
                    over[2] = rise[2]
                    route = [(rise-rotation@point,rotation),(over-rotation@point,rotation),(root,rotation)]
                    if not self._stir_candidate_geometry_clear(root,end,rotation):
                        continue
                    if not self._object_route_reachable(arm,route+[(end,rotation),(root,rotation)]):
                        continue
                    for position, orientation in route:
                        self._execute_tool_move(arm,position,orientation)
                    self.diagonal_anchor = anchor
                    self.real_stir_contact_height = float(anchor[2])
                    self.real_stir_refinements_seen = len(self.recovery_contact_refinements)
                    self.stir_target_food = name
                    self.diagonal_depth_retries = 0
                    item = {'before_cycle':cycle+1,'target_food':name,'anchor_world_m':anchor.tolist(),
                            'already_moved_foods':monitor.moved_foods}
                    self.diagonal_repositions.append(item)
                    print('[W1 diagonal retarget]',item,flush=True)
                    return
        finally:
            self._transition(old_phase)

    def _short_push_anchors(self, name, hulls, rotation, point):
        """Find low approaches where the leading blade can enter below the food centre."""
        forward = self.diagonal_axis
        lateral = np.cross([0., 0., 1.], forward)
        axes = np.stack([forward, lateral, [0., 0., 1.]])
        hull = hulls[name]
        local = (hull - self.pot_center) @ axes.T
        blade = ((self.tool_vertices[self.tool_vertices[:, 0] > .12] - point) @ rotation.T) @ axes.T
        low, high = blade.min(0), blade.max(0)
        center = self.foods[name].pose.p - self.pot_center
        cross = float(center @ lateral)
        toward_middle = -1. if cross > 0. else 1.
        planes = ConvexHull(local).equations
        normals, offsets = planes[:, :3], planes[:, 3]
        lip = blade[(blade[:, 0] >= .005) & (blade[:, 2] <= .002)][::5]
        lip_planes = lip @ normals.T + offsets
        lower_surface = np.quantile(local[:, 2], (.25, .44, .58))
        low_floor = self.pot_floor - self.pot_center[2] + .005
        candidate_heights = np.unique(np.maximum(low_floor, lower_surface - .004))
        front_surfaces = np.quantile(local[:, 0], (.22, .40, .56, .72))
        candidates = []
        for side_offset in (.020, 0., .035, .048, -.018):
            lane = cross + toward_middle * side_offset
            if lane + high[1] < local[:, 1].min() or lane + low[1] > local[:, 1].max():
                continue
            for lowest_z in candidate_heights:
                z = lowest_z - low[2]
                for front in front_surfaces:
                    for gap in (.008, .016):
                        uvz = np.array([front - high[0] - gap, lane, z])
                        anchor = uvz @ axes + self.pot_center
                        length, guarded = self._rim_limited_stroke(anchor, forward, rotation, point,
                                                                  self.short_push_m, hulls)
                        if length < .014:
                            continue
                        active_lip = lip[:, 2] + z < np.median(local[:, 2])
                        if not np.any(active_lip):
                            continue
                        start_plane = lip_planes[active_lip] + uvz @ normals.T
                        before = float(np.min(start_plane.max(axis=1)))
                        shifts = np.linspace(0., length, 7)[1:, None] * normals[:, 0]
                        near = (start_plane[None] + shifts[:, None, :]).max(axis=2).min(axis=1)
                        if before < -.005 or near.min() > .003:
                            continue
                        end = anchor + length * forward
                        if not self._stir_candidate_geometry_clear(anchor - rotation @ point, end - rotation @ point, rotation):
                            continue
                        score = abs(before - .004) + max(float(near.min()), 0.) * 2.
                        candidates.append((score, anchor, length, guarded))
        for _, anchor, length, guarded in sorted(candidates, key=lambda item: item[0]):
            yield anchor, length, guarded

    def _prepare_short_push_lane(self, arm, cycle):
        monitor = self.stir_monitor
        if self.stir_target_food is None:
            self.stir_target_food = self.stir_plan['target_food']
        remaining = [name for name in self._stir_food_candidates() if name not in monitor.moved_foods]
        if not remaining and not self._completed_short_lane():
            remaining = list(self._stir_food_candidates())
        remaining.sort(key=lambda name: (name == self.stir_target_food,
                                         -monitor.peak_planar_food_motion[name]))
        actual = self.spatula.pose.to_transformation_matrix()
        point = self.spatula_frames['spatula_work'][:3, 3]
        rotation = self._prior_rotation(self.real_stir_prior.template['reference_phase'])
        forward = self.diagonal_axis
        lateral = np.cross([0., 0., 1.], forward)
        center = actual[:3, 3] + actual[:3, :3] @ point
        previous = self.diagonal_anchor
        hulls = self._food_hulls_world()
        offsets = (self.tool_vertices - point) @ rotation.T
        offsets_low, offsets_high = offsets.min(0), offsets.max(0)
        lowest_safe = max(self.pot_rim, *(h[:, 2].max() for h in hulls.values())) - offsets_low[2]
        old_phase = self.fsm_state
        self._transition('STIR_REPOSITION')
        try:
            for name in remaining:
                for anchor, length, guarded in self._short_push_anchors(name, hulls, rotation, point):
                    cross_shift = float((anchor - previous) @ lateral)
                    if abs(cross_shift) < .012 or any(
                            np.linalg.norm(anchor - tried) < .008 for tried in self.lane_attempts):
                        continue
                    root = anchor - rotation @ point
                    end = root + length * forward
                    # Clear the pan profile and produce a lift before the
                    # lateral move. Keep the terminal approach vertical.
                    travel = np.linspace(center[:2], anchor[:2], 7)
                    hover = max(center[2], anchor[2]) + .012
                    for z in (hover, max(hover, lowest_safe + .008)):
                        rise = np.r_[center[:2], z]
                        over = np.r_[anchor[:2], z]
                        if not all(self._stir_candidate_geometry_clear(p, p, rotation)
                                   for p in np.c_[travel, np.full(len(travel), z)] - rotation @ point):
                            continue
                        # At a low hover, check the actual blade/shaft box
                        # over each food before translating across the pan.
                        if z < lowest_safe and any(
                                np.any(np.all((h >= (offsets_low + [*xy, z] - .006)) &
                                              (h <= (offsets_high + [*xy, z] + .006)), axis=1))
                                for xy in travel for h in hulls.values()):
                            continue
                        route = [(rise - rotation @ point, rotation),
                                 (over - rotation @ point, rotation), (root, rotation)]
                        self.fsm_state = 'STIR_PUSH'
                        try:
                            clear = self._object_route_reachable(arm, route + [(end, rotation), (root, rotation)])
                        finally:
                            self.fsm_state = 'STIR_REPOSITION'
                        if not clear:
                            continue
                        for position, orientation in route:
                            self._execute_tool_move(arm, position, orientation)
                        observed = self.spatula.pose.to_transformation_matrix()
                        observed = observed[:3, 3] + observed[:3, :3] @ point
                        self.diagonal_anchor = anchor
                        self.diagonal_lane += cross_shift
                        self.lane_attempts.append(anchor.copy())
                        self.real_stir_contact_height = float(anchor[2])
                        self.real_stir_refinements_seen = len(self.recovery_contact_refinements)
                        self.stir_target_food = name
                        item = {'before_cycle': cycle + 1, 'target_food': name,
                                'anchor_world_m': anchor.tolist(), 'cross_shift_m': cross_shift,
                                'observed_cross_shift_m': float((observed - center) @ lateral),
                                'requested_short_push_m': length, 'lift_m': float(z - center[2]),
                                'planned_blade_below_target_middle_m': float(
                                    np.median(hulls[name][:, 2]) - (anchor[2] + offsets_low[2])),
                                'already_moved_foods': monitor.moved_foods, 'guarded_foods': guarded}
                        self.diagonal_repositions.append(item)
                        print('[W1 diagonal lane change]', item, flush=True)
                        return
            print('[W1 diagonal lane change] No feasible new lane for', remaining, flush=True)
        finally:
            self._transition(old_phase)

    def _move_wide_stir(self, arm):
        actual = self.spatula.pose.to_transformation_matrix()
        point = self.spatula_frames['spatula_work'][:3, 3]
        observed = actual[:3, 3] + actual[:3, :3] @ point
        pushing = self.fsm_state == 'STIR_PUSH'
        if self.real_stir_reference is None:
            self.real_stir_reference = (actual[:3, :3].copy(), self.held_frames[str(arm)][:3, :3].copy())
            self.diagonal_anchor = observed.copy()
            self.lane_attempts.append(observed.copy())
            self.real_stir_contact_height = float(observed[2])
        changes = self.recovery_contact_refinements[self.real_stir_refinements_seen:]
        self.real_stir_contact_height -= sum(max(0., x['observed_descent_m']) for x in changes)
        self.real_stir_refinements_seen = len(self.recovery_contact_refinements)
        low = self.real_stir_prior.template['reference_phase']
        phase = low if pushing else min(1., low + .30)
        rotation = self._prior_rotation(phase)
        forward = self.diagonal_axis
        # Keep the measured wrist prior, but reject any substantial change of
        # tool working direction rather than commanding a sideways stroke.
        work = rotation @ self.spatula_frames['spatula_work'][:3,:3]
        shaft = work[:2, 0] / np.linalg.norm(work[:2, 0])
        if shaft @ forward[:2] < np.cos(np.deg2rad(8.)):
            raise RuntimeError('Spatula work X axis no longer matches the diagonal push')
        anchor = self.diagonal_anchor.copy()
        anchor[2] = self.real_stir_contact_height
        if pushing:
            # Resume from current along-track position; do not drift by adding
            # a new full stroke to the feedback endpoint on every cycle.
            along = float((observed - anchor) @ forward)
            start = anchor + max(0., along) * forward
            maximum = max(0., (self.short_push_m or .060) - max(0., along))
            if maximum < .008:
                raise RuntimeError('No diagonal pushing room remains; return before retrying')
            allowed, guarded = self._rim_limited_stroke(start,forward,rotation,point,maximum,self._food_hulls_world())
            lengths = [min(allowed, x) for x in (.060, .050, .040, .030, .020, .012)]
            candidates = [(start + length * forward, length) for length in dict.fromkeys(lengths) if length >= .008]
        else:
            guarded = []
            candidates = [(anchor + [0, 0, self.real_stir_return_lift],
                           float((observed - anchor) @ forward))]
        for target, length in candidates:
            root = target - rotation @ point
            back_rotation = self._prior_rotation(min(1., low + .30))
            back = anchor + [0, 0, self.real_stir_return_lift]
            route = [(root, rotation)]
            if pushing: route.append((back - back_rotation @ point, back_rotation))
            if not all(self._stir_candidate_geometry_clear(p, p, r) for p, r in route): continue
            if not self._object_route_reachable(arm, route): continue
            before_s = self._record_step * self.scene.get_timestep()
            self._execute_tool_move(arm, root, rotation)
            after = self.spatula.pose.to_transformation_matrix()
            center = after[:3, 3] + after[:3, :3] @ point
            item = {'phase': self.fsm_state, 'pair': self.stir_sweep_pair,
                'pattern': 'diagonal_axial_reciprocal', 'start_s': before_s,
                'end_s': self._record_step * self.scene.get_timestep(),
                'heading_deg': float(np.rad2deg(self.diagonal_heading)),
                'work_frame': 'spatula_work', 'push_axis_world': forward.tolist(),
                'selected_total_span_m': float(length), 'selected_lane_m': self.diagonal_lane,
                'guarded_foods': guarded, 'rim_margin_m': .008,
                'before_blade_center_m': observed.tolist(), 'target_blade_center_m': target.tolist(),
                'after_blade_center_m': center.tolist(), 'real_cycle_phase': phase,
                'target_blade_down_deg': float(np.rad2deg(np.arcsin(np.clip(-work[2, 0], -1, 1)))),
                'return_lift_m': 0. if pushing else self.real_stir_return_lift}
            self.stir_sweep_legs.append(item)
            self.real_stir_legs.append(item)
            self.diagonal_legs.append(item)
            if not pushing: self.stir_sweep_pair += 1
            print('[W1 diagonal work-frame stir]', item, flush=True)
            if self.diagonal_containment['food_escape_samples']:
                raise RuntimeError('A food hull left the pan during diagonal stirring')
            return
        if pushing and not candidates:
            raise RuntimeError(f'Rim guard closed the axial push corridor: {allowed*1000:.1f} mm available, foods={guarded}')
        raise RuntimeError('No fully checked axial push/return inside the pan boundary')

    def _return_rotation_allowed(self, rest, rotation):
        # Place with the original settled orientation. Releasing the curved
        # blade while still pitched lets the handle slide as it falls flat.
        return (rotation_distance_deg(self.tool_initial_rest_pose[:3,:3],rotation)<=3.
                and super()._return_rotation_allowed(rest,rotation))

    def _completed_short_lane(self):
        return any(abs(change['observed_cross_shift_m']) >= .012
                   and any(leg['phase'] == 'STIR_PUSH' and leg['pair'] == change['before_cycle'] - 1
                           for leg in self.diagonal_legs)
                   for change in self.diagonal_repositions)

    def _stir_cycles_complete(self, cycles):
        return super()._stir_cycles_complete(cycles) and (self.short_push_m is None or self._completed_short_lane())

    def check_success(self):
        passed=super().check_success()
        planar=max(getattr(self,'diagonal_planar_motion',{}).values(),default=0.)
        checks=self.info['success_checks']
        monitor=self.stir_monitor
        checks['visible_diagonal_food_push']=(planar>=.005 if monitor.minimum_moved_foods is None
            else len(monitor.moved_foods)>=monitor.minimum_moved_foods)
        checks['foods_contained_throughout_tool_task']=(self.diagonal_containment['samples']>0
            and self.diagonal_containment['food_escape_samples']==0)
        if self.short_push_m is not None:
            checks['physical_lane_change_with_short_push'] = self._completed_short_lane()
        if self.inward_stroke_m is not None:
            checks['inward_right_back_left_face_right_back'] = len(self.inward_strokes) == 3
        return bool(passed and checks['visible_diagonal_food_push'] and checks['foods_contained_throughout_tool_task']
                    and checks.get('physical_lane_change_with_short_push', True)
                    and checks.get('inward_right_back_left_face_right_back', True))

    def play_once(self):
        info = super().play_once()
        info['tool_frames'] = self.tool_frame_definitions
        info['stir_sweep'].update(requested_lane_spacing_m=.012 if self.short_push_m is not None else 0.,
                                  pattern='diagonal_axial_reciprocal')
        info['diagonal_stir'] = {'schema': 'right_lower_to_left_upper_v1',
            'table_axes': 'world +X right, +Y away from robot, +Z up',
            'heading_deg': float(np.rad2deg(self.diagonal_heading)),
            'push_axis_world': self.diagonal_axis.tolist(), 'legs': self.diagonal_legs,
            'repositions': self.diagonal_repositions,
            'attempts_including_retries': self.inward_attempts,
            'spatula_grasp_mode': self.spatula_grasp_mode,
            'spatula_grasp_advance_m': self.spatula_grasp_advance_m,
            'spatula_grasp_height_offset_m': self.spatula_grasp_height_offset_m,
            'lane_change_short_push_m': self.short_push_m,
            'contacted_food_planar_motion_m':getattr(self,'diagonal_planar_motion',{}),
            'containment': self.diagonal_containment,
            'guard_model': 'observed food hull translation envelope plus full tool/arm collision validation'}
        if self.inward_stroke_m is not None:
            info['stir_sweep'].update(pattern='inward_alternating_faces', requested_total_span_m=self.inward_stroke_m)
            info['diagonal_stir'].update(schema='inward_alternating_faces_v1', inward_strokes=self.inward_strokes)
        return info
