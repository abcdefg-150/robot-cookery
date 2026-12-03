"""Measure whole-path EE rotation in a native W1 demonstration."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from w1_recording import load_actions
from w1_motion_quality import rotation_path_metrics,rotation_metrics_over_intervals,command_tracking_quality


def analyze(directory):
    directory=Path(directory)
    info=json.loads((directory/'scene_info.json').read_text())
    meta=json.loads((directory/'meta.json').read_text())
    packets={s:load_actions(directory,s) for s in ('left','right')}
    start=meta['created_at']
    transitions=info['fsm_transitions']
    results=[];intervals=[]
    if info.get('paired_foods'):
        for side,timeline in info['arm_fsm_transitions'].items():
            for index,transition in enumerate(timeline):
                if not transition['state'].startswith(('SMALL_PEPPER','POTATO','GREEN_PEPPER','EGGPLANT')):continue
                end=timeline[index+1]['time'] if index+1<len(timeline) else meta['finished_at']-start
                intervals.append((side,transition['state'],transition['time'],end,index))
    for index,transition in enumerate(transitions):
        phase=transition['state'];begin=transition['time']
        end=transitions[index+1]['time'] if index+1<len(transitions) else meta['finished_at']-start
        if phase.startswith(('SMALL_PEPPER','POTATO')):side='right'
        elif phase.startswith(('GREEN_PEPPER','EGGPLANT')):side='left'
        elif phase.startswith(('SPATULA','STIR')):side=info['tool_arm']
        elif phase=='FINAL_PARK':side=info['tool_arm']
        elif phase in ('FINAL_LEFT_PARK','TOOL_CLEARANCE_PARK'):side='left'
        else:continue
        if info.get('paired_foods') and phase.startswith(('SMALL_PEPPER','POTATO','GREEN_PEPPER','EGGPLANT')):continue
        intervals.append((side,phase,begin,end,index))
    for side,phase,begin,end,index in intervals:
        packet=packets[side];times=packet['timestamp']-start
        mask=(times>=begin)&(times<end)
        if np.count_nonzero(mask)<2:continue
        ee=packet['ee_positions'][mask]
        results.append({'phase':phase,'stage_index':index,'arm':side,'duration_s':float(end-begin),
                        'translation_path_m':float(np.linalg.norm(np.diff(ee[:,:3],axis=0),axis=1).sum()),
                        **rotation_path_metrics(Rotation.from_quat(ee[:,3:]).as_matrix())})
    transfers=[r for r in results if r['phase'].endswith('_TRANSFER')]
    packet=packets[info['tool_arm']];tool_times=packet['timestamp']-start
    tool_rotations=Rotation.from_quat(packet['ee_positions'][:,3:]).as_matrix()
    totals={phase:rotation_metrics_over_intervals(tool_times,tool_rotations,
                [(begin,end) for side,p,begin,end,index in intervals if p==phase and side==info['tool_arm']])
            for phase in ('STIR_APPROACH','STIR_LOWER')}
    entry=totals['STIR_APPROACH'];lower=totals['STIR_LOWER']
    checks={'all_four_food_transfers_measured':len(transfers)==4,
            'food_transfer_rotation_below_30deg':len(transfers)==4 and all(r['angular_path_deg']<=30 for r in transfers),
            'stir_entry_below_75deg':entry is not None and entry['angular_path_deg']<=75,
            'stir_lower_keeps_orientation':lower is not None and lower['angular_path_deg']<=15,
            'no_extra_rotation_loops':bool(results) and all(r['excess_rotation_deg']<=25 for r in results)
                and all(r is None or r['excess_rotation_deg']<=25 for r in totals.values())}
    command_quality=command_tracking_quality(packets)
    checks['next_commands_compatible_with_online_limit']=all(r['clipped_frame_fraction']==0 for r in command_quality.values())
    coordination=None
    if info.get('paired_foods'):
        from scipy.ndimage import gaussian_filter1d
        t=packets['left']['timestamp'];dt=float(np.median(np.diff(t)))
        activity=[]
        for side in ('left','right'):
            q=gaussian_filter1d(packets[side]['joint_positions'],2,axis=0)
            activity.append(np.max(abs(np.gradient(q,dt,axis=0)),axis=1)>.03)
        end=max(row['time'] for rows in info['arm_fsm_transitions'].values() for row in rows
                if row['state']=='IDLE' or row['state'].startswith(('SMALL_PEPPER','POTATO','GREEN_PEPPER','EGGPLANT')))
        concurrent=float(np.count_nonzero(activity[0]&activity[1]&((t-start)<end))*dt)
        coordination={'observed_both_arms_moving_s':concurrent,'activity_threshold_rad_s':.03,
                      'planned':info['dual_coordination']}
        from scipy.signal import savgol_filter
        smoothness={}
        for side in ('left','right'):
            packet=packets[side];mask=(packet['timestamp']-start)<end
            points=packet['ee_positions'][mask,:3];joints=packet['joint_positions'][mask]
            residual=points-savgol_filter(points,31,3,axis=0)
            joint_residual=joints-savgol_filter(joints,31,3,axis=0)
            smoothness[side]={'ee_high_frequency_rms_m':float(np.sqrt(np.mean(np.sum(residual**2,axis=1)))),
                              'ee_high_frequency_p99_m':float(np.percentile(np.linalg.norm(residual,axis=1),99)),
                              'joint_high_frequency_rms_rad':float(np.sqrt(np.mean(joint_residual**2)))}
        coordination['actual_smoothness']=smoothness
        coordination['smoothness_method']='250 Hz feedback minus 31-sample cubic Savitzky-Golay trend, paired-food stages only'
        checks['actual_dual_arm_overlap_over_5s']=concurrent>5.
        checks['paired_collision_sweeps_passed']=info['dual_coordination']['minimum_predicted_clearance_m']>=info['dual_coordination']['required_clearance_m']
        checks['dual_ee_high_frequency_rms_below_1mm']=all(s['ee_high_frequency_rms_m']<.001 for s in smoothness.values())
        checks['dual_command_jerk_bounded']=all(p['jerk_rad_s3']<=8.001 for stage in info['dual_coordination']['stages'] for p in stage['command_peaks'].values())
    grip=None;sample=meta['extra'].get('scene_sample')
    sweep=None
    if info.get('stir_sweep'):
        truth=[json.loads(line) for line in (directory/'extra/ground_truth.jsonl').read_text().splitlines()]
        stroke_frames=[row for row in truth if row['fsm_state'] in {'STIR_PUSH','STIR_REVERSE'}]
        poses=np.asarray([row['poses']['spatula_pose'] for row in stroke_frames])
        r=Rotation.from_quat(poses[:,[4,5,6,3]])
        centers=r.apply(np.tile(info['stir_plan']['contact_point_tool_local'],(len(poses),1)))+poses[:,:3]
        heading=info['stir_plan']['heading_rad'];axis=np.array([np.cos(heading),np.sin(heading)])
        lateral=np.array([-axis[1],axis[0]])
        sweep={'actual_along_span_m':float(np.ptp(centers[:,:2]@axis)),
               'actual_cross_span_m':float(np.ptp(centers[:,:2]@lateral)),
               'completed_pairs':info['stir_sweep']['completed_pairs']}
        if info.get('diagonal_stir'):
            # Axial stirring replaces the deliberately transverse v12 pattern.
            # A rim-limited stroke must not be forced to travel 4 cm. Verify
            # execution against its safe requested length and contact outcome.
            diagonal=info['diagonal_stir']
            checks['diagonal_heading_right_lower_to_left_upper']=130.<=diagonal['heading_deg']<=140.
            if diagonal.get('repositions'):
                times=np.asarray([row['timestamp']-start for row in stroke_frames])
                spans=[]
                for leg in diagonal['legs']:
                    mask=(times>=leg['start_s'])&(times<leg['end_s'])
                    if np.any(mask):spans.append(float(np.ptp(centers[mask,:2]@lateral)))
                sweep['maximum_stroke_cross_span_m']=max(spans,default=float('inf'))
            checks['diagonal_no_transverse_sweep']=sweep.get('maximum_stroke_cross_span_m',sweep['actual_cross_span_m'])<=.015
            checks['diagonal_foods_remain_inside_pan']=diagonal['containment']['samples']>0 and diagonal['containment']['food_escape_samples']==0
            legs=diagonal['legs'];push=[x for x in legs if x['phase']=='STIR_PUSH']
            requested=max((x['selected_total_span_m'] for x in push),default=float('inf'))
            checks['diagonal_actual_coverage_matches_safe_stroke']=sweep['actual_along_span_m']>=max(.008,.8*requested)
            checks['diagonal_pushes_follow_forward_axis']=bool(push) and all(
                (np.asarray(x['after_blade_center_m'])-x['before_blade_center_m'])[:2]@axis>.005 for x in push)
            checks['diagonal_work_frames_recorded']=all('spatula_work_pose' in row['poses'] and 'spatula_tip_pose' in row['poses'] for row in truth)
            metrics=info['stir_metrics']
            if 'minimum_moved_foods' in metrics:
                count=sum(distance>=metrics['minimum_food_displacement_m'] for distance in metrics['peak_planar_food_motion_m'].values())
                checks['minimum_distinct_foods_moved']=count>=metrics['minimum_moved_foods']
        else:
            checks['wide_stir_actual_along_span_at_least_4cm']=sweep['actual_along_span_m']>=.040
            checks['wide_stir_actual_cross_span_at_least_12mm']=sweep['actual_cross_span_m']>=.012
        if info['stir_sweep'].get('pattern') == 'inward_alternating_faces':
            strokes = info['diagonal_stir']['inward_strokes']
            checks['three_low_inward_strokes'] = (
                [(stroke['side'], stroke['face']) for stroke in strokes]
                == [('right', 'back'), ('left', 'working_face'), ('right', 'back')]
                and all(stroke['tip_below_contacted_food_center_m'] for stroke in strokes))
        else:
            checks['wide_stir_at_least_two_complete_pairs']=sweep['completed_pairs']>=2
    if sample and 'tool_grasp_point_tool_local' in sample:
        from w1_recording import interpolate
        truth=[json.loads(line) for line in (directory/'extra/ground_truth.jsonl').read_text().splitlines()]
        side=info['tool_arm'];base=np.asarray(sample['arm_base_poses'][side]);b=Rotation.from_quat(base[[4,5,6,3]]).as_matrix()
        times=np.asarray([r['timestamp'] for r in truth]);packet=packets[side]
        world=interpolate(times,packet['timestamp'],packet['ee_positions'][:,:3])@b.T+base[:3]
        poses=np.asarray([r['poses']['spatula_pose'] for r in truth]);r=Rotation.from_quat(poses[:,[4,5,6,3]]).as_matrix()
        local=np.einsum('nji,nj->ni',r,world-poses[:,:3])
        lift=np.array([row['fsm_state']=='SPATULA_LIFT' for row in truth])
        held=np.array([row['fsm_state'].startswith(('STIR','SPATULA_LIFT','SPATULA_RETURN_APPROACH','SPATULA_RETURN_LOWER')) for row in truth])
        target=np.asarray(sample['tool_grasp_point_tool_local'])
        grip={'target_tool_local_m':target.tolist(),'lift_median_tool_local_m':np.median(local[lift],axis=0).tolist(),
              'held_axial_error_p99_m':float(np.percentile(abs(local[held,0]-target[0]),99)),
              'held_axial_range_m':float(np.ptp(local[held,0]))}
        grasp_key = ('tool_grasp_at_configured_axial_point' if 'tool_grasp_point_original_tool_local' in sample
                     else 'tool_grasp_at_handle_junction')
        checks[grasp_key]=bool(np.any(lift) and abs(np.median(local[lift,0])-target[0])<.010)
        checks['tool_axial_slip_below_15mm']=grip['held_axial_error_p99_m']<.015
    return {'episode':str(directory),'quaternion_order':'xyzw','sampling_hz':meta['extra']['physics_hz'],
            'metric':'SO(3) geodesic increments over every recorded physical sample',
            'success':all(checks.values()),'checks':checks,'stages':results,'phase_rotation_totals':totals,'dual_coordination':coordination,
            'tool_grasp_quality':grip,'command_tracking_quality':command_quality,'stir_sweep_quality':sweep}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--require-pass',action='store_true')
    args=parser.parse_args();report=analyze(args.episode)
    if args.output:args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if args.require_pass and not report['success']:raise SystemExit(1)


if __name__=='__main__':main()
