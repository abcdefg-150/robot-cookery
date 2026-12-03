"""Measure physical blade depth and food motion from accepted native records."""
import argparse
import json
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]


def measure(native):
    info=json.loads((native/'scene_info.json').read_text())
    meta=json.loads((native/'meta.json').read_text())
    rows=[json.loads(line) for line in (native/'extra/ground_truth.jsonl').open()]
    ids=[i for i,row in enumerate(rows) if row['fsm_state'] in {'STIR_PUSH','STIR_REVERSE'}]
    assert ids,'No physical reciprocal stirring samples'
    poses=np.asarray([rows[i]['poses']['spatula_pose'] for i in ids])
    rotations=Rotation.from_quat(poses[:,[4,5,6,3]]).as_matrix()
    tool=meta['extra']['spatula_metadata'];point=np.asarray(tool['blade_center'])
    centers=np.einsum('nij,j->ni',rotations,point)+poses[:,:3]
    pitch_rotations=rotations
    frames=meta['extra'].get('tool_frames')
    if frames is not None:
        pitch_rotations=rotations@np.asarray(frames['tool_from_frame']['spatula_work'])[:3,:3]
    pitches=np.rad2deg(np.arcsin(np.clip(-pitch_rotations[:,2,0],-1,1)))
    contacted=set()
    for i in ids:
        for contact in rows[i]['contacts']:
            if 'spatula' in contact['bodies'] and contact['impulse_Ns']>1e-7:
                contacted.update(set(contact['bodies'])&set(info['pick_checks'])-{'spatula'})
    foods={}
    for name in contacted:
        positions=np.asarray([rows[i]['poses'][name+'_pose'][:3] for i in ids])
        foods[name]=float(np.linalg.norm(positions[:,:2]-positions[0,:2],axis=1).max())
    vertices=[]
    for part in tool['parts']:
        if 'collision_mesh' in part:mesh=trimesh.load(ROOT/part['collision_mesh'],force='mesh').convex_hull
        else:
            mesh=trimesh.creation.box(extents=np.asarray(part['half_size'])*2);mesh.apply_translation(part['center'])
        vertices.extend(mesh.vertices)
    vertices=np.asarray(vertices);vertices=vertices[vertices[:,0]>.12]
    points=vertices@rotations[::12].transpose(0,2,1)+poses[::12,None,:3]
    return {'median_blade_center_z_m':float(np.median(centers[:,2])),
        'blade_pitch_reference':'spatula_work_x' if frames is not None else 'asset_shaft_x',
        'median_lowest_blade_z_m':float(np.median(points[:,:,2].min(axis=1))),
        'median_blade_down_deg':float(np.median(pitches)),
        'blade_down_p05_p95_deg':np.percentile(pitches,[5,95]).tolist(),
        'contacted_foods':sorted(contacted),'food_planar_motion_during_strokes_m':foods,
        'maximum_planar_food_motion_during_strokes_m':max(foods.values(),default=0.),
        'stir_engagement':info.get('stir_engagement'),'stir_metrics':info['stir_metrics'],
        'base_poses':info['scene_sample']['arm_base_poses'],
        'no_severe_or_inter_arm_contacts':info['collision_quality']['severe_event_count']==info['collision_quality']['inter_arm_contact_count']==0}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('collection',type=Path);parser.add_argument('--baseline',type=Path)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    summary=json.loads((args.collection/'collection_summary.json').read_text());reports=[]
    for item in summary['accepted']:
        seed=item['seed'];native=args.collection/'candidates'/f'seed_{seed:04d}'
        current=measure(native);e=current['stir_engagement'];assert e is not None
        checks={
            'visible_planar_food_push_at_least_5mm':current['maximum_planar_food_motion_during_strokes_m']>=.005,
            'food_motion_meets_configured_threshold':current['stir_metrics']['maximum_food_displacement_m']>=current['stir_metrics']['minimum_food_displacement_m'],
            'effective_motion_over_2s':current['stir_metrics']['motion_duration_s']>=2.,
            'no_severe_or_inter_arm_contacts':current['no_severe_or_inter_arm_contacts']}
        if e.get('mode')=='blade_pitch':
            checks['blade_physically_below_pan_rim']=e['minimum_blade_world_z_m']<e['pan_rim_world_z_m']-.005
            checks['blade_above_pan_floor']=e['minimum_blade_world_z_m']>e['pan_floor_world_z_m']-.004
        else:
            achieved=e['before_blade_center_m'][2]-e['after_blade_center_m'][2]
            checks['physical_extra_descent_at_least_2mm']=achieved>=.002 and abs(achieved-e['achieved_descent_m'])<1e-8
        if e.get('requested_blade_down_deg') is not None:
            checks['observed_blade_pitch_within_5deg_of_requested']=abs(current['median_blade_down_deg']-e['requested_blade_down_deg'])<=5.
        row={'seed':seed,'profile':item['scene_profile'],'current':current}
        if args.baseline and (args.baseline/'candidates'/f'seed_{seed:04d}'/'scene_info.json').exists():
            previous=measure(args.baseline/'candidates'/f'seed_{seed:04d}');row['baseline']=previous
            row['median_blade_center_deeper_m']=previous['median_blade_center_z_m']-current['median_blade_center_z_m']
            row['median_lowest_blade_deeper_m']=previous['median_lowest_blade_z_m']-current['median_lowest_blade_z_m']
            checks['observed_stirring_blade_edge_at_least_2mm_deeper']=row['median_lowest_blade_deeper_m']>=.002
            checks['base_mounting_unchanged']=current['base_poses']==previous['base_poses']
        row['checks']=checks;row['status']='passed' if all(checks.values()) else 'failed';reports.append(row)
        print(json.dumps({'seed':seed,'checks':checks,'engagement':e,'planar_food_motion_m':current['maximum_planar_food_motion_during_strokes_m']},indent=2),flush=True)
    report={'status':'passed' if all(r['status']=='passed' for r in reports) else 'failed','episodes':reports}
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    if report['status']!='passed':raise SystemExit('Physical deeper-engagement validation failed')


if __name__=='__main__':main()
