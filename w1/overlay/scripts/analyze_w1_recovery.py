"""Independently verify physical misses, corrections and policy supervision."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from w1_stir_recovery import expert_suffix_indices, RECOVERY_INSTRUCTION
from analyze_w1_stir_depth import measure

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
PROBE={'STIR_RECOVERY_PROBE','STIR_RECOVERY_REVERSE'}
FORCED=PROBE|{'STIR_RECOVERY_SETUP','STIR_RECOVERY_DETECT'}


def blade_centers(rows,point):
    poses=np.asarray([row['poses']['spatula_pose'] for row in rows])
    rotations=Rotation.from_quat(poses[:,[4,5,6,3]]).as_matrix()
    return rotations@np.asarray(point)+poses[:,:3]


def analyze(folder):
    folder=Path(folder);summary=json.loads((folder/'collection_summary.json').read_text());reports=[]
    spec=importlib.util.spec_from_file_location('recovery_actual_pi05_reader',ROOT/'XPolicyLab/policy/Pi_05/openpi/scripts/process_data.py')
    reader=importlib.util.module_from_spec(spec);sys.modules[spec.name]=reader;spec.loader.exec_module(reader)
    for index,item in enumerate(summary['accepted']):
        native=folder/'candidates'/f"seed_{item['seed']:04d}"
        info=json.loads((native/'scene_info.json').read_text());meta=json.loads((native/'meta.json').read_text())
        rows=[json.loads(line) for line in (native/'extra/ground_truth.jsonl').open()]
        probes=[row for row in rows if row['fsm_state'] in PROBE]
        adjusts=[row for row in rows if row['fsm_state']=='STIR_RECOVERY_ADJUST']
        assert len(probes)>=2 and len(adjusts)>=2,'Missing complete probe/correction records'
        foods=set(info['pick_checks'])-{'spatula'}
        contacts=[contact for row in probes for contact in row['contacts']
                  if 'spatula' in contact['bodies'] and set(contact['bodies'])&foods and contact['impulse_Ns']>1e-7]
        food_motion=max(float(np.linalg.norm(np.asarray([row['poses'][k+'_pose'][:2] for row in probes])
                        -np.asarray(probes[0]['poses'][k+'_pose'][:2]),axis=1).max()) for k in foods)
        point=meta['extra']['spatula_metadata']['blade_center']
        centers=blade_centers(probes,point);adjust=blade_centers(adjusts,point)
        path=float(np.linalg.norm(np.diff(centers[:,:2],axis=0),axis=1).sum())
        descent=float(adjust[0,2]-adjust[-1,2])
        depth=measure(native);evidence=info['stir_recovery']['probe']
        hdf=folder/f'w1_finals_real/w1_g2/data/episode_{index:07d}.hdf5'
        with h5py.File(hdf,'r') as f:
            mask=f['additional_info/expert_action_valid'][:];ids=expert_suffix_indices(mask)
            phases=f['additional_info/fsm_state'].asstr()[:]
            allowed_phases=all(p not in FORCED for p in phases[ids])
            boundary=bool(f['additional_info/timestamps'][ids[0]]>=info['stir_recovery']['expert_start_time_s']+1/30-1e-7)
            raw_action=np.concatenate([f['action/'+side+'_'+kind+'_joint_states'][:] for side in ['left','right'] for kind in ['arm','ee']],axis=1)
        data=reader.load_data(hdf)
        checks={'sampled_probe_has_no_force_food_contact':len(contacts)==0,
            'physics_probe_monitor_also_verified_no_contact':bool(evidence['miss_verified'] and evidence['force_contact_duration_s']==0 and evidence['samples']>=2),
            'probe_did_not_move_food_2mm':food_motion<.002,
            'probe_actually_moved_at_least_15mm':path>=.015,
            'expert_correction_lowered_blade_at_least_5mm':descent>=.005,
            'food_visibly_pushed_after_correction':depth['maximum_planar_food_motion_during_strokes_m']>=.005,
            'effective_stirring_at_least_2s':info['stir_metrics']['motion_duration_s']>=2.,
            'full_task_success':all(info['success_checks'].values()),
            'no_severe_or_inter_arm_contacts':depth['no_severe_or_inter_arm_contacts'],
            'perturbation_frames_excluded_from_expert_targets':allowed_phases and boundary and int(ids[0])>0,
            'actual_pi05_reader_selects_exact_contiguous_suffix':np.array_equal(data['source_frame_indices'],ids),
            'actual_pi05_reader_keeps_target_actions_unshifted':np.array_equal(data['action'],raw_action[ids]),
            'suffix_instruction_matches_holding_tool_start':data['instructions']==[RECOVERY_INSTRUCTION]}
        report={'seed':item['seed'],'profile':item['scene_profile'],'status':'passed' if all(checks.values()) else 'failed',
            'raw_frames':len(mask),'expert_training_frames':len(ids),'excluded_prefix_frames':int(ids[0]),
            'probe_sampled_frames':len(probes),'probe_actual_planar_path_m':path,'probe_food_planar_motion_m':food_motion,
            'probe_force_contact_samples':len(contacts),'expert_actual_blade_descent_m':descent,
            'food_planar_motion_after_correction_m':depth['maximum_planar_food_motion_during_strokes_m'],
            'stir_metrics':info['stir_metrics'],'checks':checks}
        reports.append(report);print(json.dumps(report,indent=2),flush=True)
    return {'status':'passed' if reports and all(r['status']=='passed' for r in reports) else 'failed','episodes':reports}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('collection',type=Path)
    parser.add_argument('--output',type=Path);args=parser.parse_args();report=analyze(args.collection)
    (args.output or args.collection/'recovery_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    if report['status']!='passed':raise SystemExit('Recovery-data validation failed')
