"""Independent native/archive/HDF5 and optional actual Pi0.5 batch validation."""
import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import zipfile
import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from w1_recording import read_tsf,load_actions
from convert_w1_native import validate
from analyze_w1_motion import analyze as analyze_motion

ROOT=Path(__file__).resolve().parents[1]


def validate_collection(folder,pi05_read_all=False,check_source=False,min_layouts=1):
    folder=Path(folder);summary=json.loads((folder/'collection_summary.json').read_text());reports=[]
    if check_source:
        hashes=json.loads((folder/'provenance.json').read_text())['sha256']
        for name,digest in hashes.items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError('Source differs: '+name)
    reader=None
    if pi05_read_all:
        path=ROOT/'XPolicyLab/policy/Pi_05/openpi/scripts/process_data.py'
        spec=importlib.util.spec_from_file_location('w1_actual_pi05_reader',path);reader=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=reader;spec.loader.exec_module(reader)
    profiles=set();physical=set();role_change=False;pan_yaws=[]
    for index,item in enumerate(summary['accepted']):
        native=folder/'candidates'/f"seed_{item['seed']:04d}";meta=json.loads((native/'meta.json').read_text())
        info=json.loads((native/'scene_info.json').read_text());cached=json.loads((native/'motion_quality.json').read_text())
        quality=analyze_motion(native)
        assert cached['success'] and all(quality['checks'].get(k)==v for k,v in cached['checks'].items()),'Raw motion checks differ from collector report'
        assert meta['extra']['success'] and quality['success'] and all(info['success_checks'].values())
        assert info['collision_quality']['severe_event_count']==info['collision_quality']['inter_arm_contact_count']==0
        indices={}
        for p in native.rglob('*.jsonl'):
            data=p.with_suffix('.jsonl.idx').read_bytes();assert data[:8]==b'IDV1Q   ' and int.from_bytes(data[8:16],'little')==p.stat().st_size
            offsets=np.frombuffer(data[16:],dtype='<u8');assert offsets[0]==0 and np.all(np.diff(offsets)>0)
            with p.open('rb') as f:
                for offset in offsets:
                    assert f.tell()==int(offset),'Index offset differs: '+str(p)
                    json.loads(f.readline())
                assert f.tell()==p.stat().st_size,'Unindexed trailing data: '+str(p)
            indices[str(p.relative_to(native))]=len(offsets)
        cameras={}
        for camera in ('front','left','right'):
            for kind,ext in [('rgb','mp4'),('depth','mkv')]:
                path=native/f'sensors/cam_{camera}_{kind}.{ext}';clock=read_tsf(path)
                media=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height,pix_fmt','-of','json',str(path)],text=True))['streams'][0]
                assert int(media['nb_read_frames'])==len(clock) and media['width']==640 and media['height']==480
                if kind=='depth':assert media['pix_fmt']=='gray16le'
                subprocess.run(['ffmpeg','-v','error','-xerror','-err_detect','explode','-i',str(path),'-f','null','-'],check=True)
                cameras[path.name]={'frames':len(clock),'maximum_timestamp_gap_s':float(np.diff(clock).max()),'full_decode_passed':True}
        for side in ('left','right'):assert len(load_actions(native,side)['timestamp'])==indices[f'actions/{side}_arm.jsonl']
        with zipfile.ZipFile(folder/f'native_episode_{index:04d}.zip') as archive:assert archive.testzip() is None
        first=json.loads((native/'extra/ground_truth.jsonl').open().readline());q=np.asarray(first['poses']['spatula_pose'][3:])
        normal=Rotation.from_quat(q[[1,2,3,0]]).apply([0,0,1]);assert normal[2]<-.8
        hdf=folder/f'w1_finals_real/w1_g2/data/episode_{index:07d}.hdf5';hdf_report=validate(hdf)
        with h5py.File(hdf,'r') as f:
            frames=len(f['state/left_arm_joint_states']);assert float(f['additional_info/frequency'][()])==30
            for side in ('left','right'):
                assert len(f[f'additional_info/{side}_fsm_state'])==frames
                gap=abs(f[f'action/{side}_arm_joint_states'][:]-f[f'state/{side}_arm_joint_states'][:])
                assert float(gap.max())<=.0501
            stage_report=None
            if 'additional_info/fsm_instruction' in f:
                from w1_stage_instructions import PAIRS,OBJECT_NAMES,stage_instruction,arm_instruction,subtask_index
                batches=meta['extra'].get('scene_sample',{}).get('food_batches')
                if batches is None:batches=meta['extra'].get('scene_variation',{}).get('pair_foods')
                pairs=PAIRS if batches is None else {str(i):tuple(OBJECT_NAMES[k.upper()] if k else None for k in pair)
                                                     for i,pair in enumerate(batches,1)}
                phases=f['additional_info/fsm_state'].asstr()[:]
                assert f['additional_info/fsm_instruction'].asstr()[:].tolist()==[stage_instruction(p,pairs) for p in phases]
                for side in ('left','right'):
                    arm=f[f'additional_info/{side}_fsm_state'].asstr()[:]
                    assert f[f'additional_info/{side}_fsm_instruction'].asstr()[:].tolist()==[
                        arm_instruction(p,a,side,pairs) for p,a in zip(phases,arm,strict=True)]
                assert f['additional_info/subtask_index'][:].tolist()==[subtask_index(p,pairs) for p in phases]
                stage_report={'status':'passed','all_frames':frames,'actual_food_batches':batches}
        pi_report=None
        if reader is not None:
            with h5py.File(hdf,'r') as f:
                selected=np.flatnonzero(f['additional_info/expert_action_valid'][:]) if 'additional_info/expert_action_valid' in f else np.arange(frames)
            data=reader.load_data(hdf);training_frames=len(selected)
            assert data['state'].shape==data['action'].shape==(training_frames,14) and data['frequency']==30
            assert np.array_equal(data['source_frame_indices'],selected)
            assert all(v.shape==(training_frames,480,640,3) and v.dtype==np.uint8 for v in data['images'].values())
            assert len(data['images'])==3 and 'stir' in data['instructions'][0].lower()
            pi_report={'status':'passed','all_frames':training_frames,'raw_recording_frames':frames,
                       'excluded_prefix_frames':int(selected[0]),'state_action_shape':[training_frames,14],'rgb_cameras':3}
            del data;gc.collect()
        sample=meta['extra'].get('scene_sample',{});profile=sample.get('id','fixed');profiles.add(profile)
        if sample:
            signature={'foods':{k:np.round(v[:2],2).tolist() for k,v in sample['spawn_poses'].items()},'pan':np.round(sample['pan_pose'],2).tolist()}
            physical.add(json.dumps(signature,sort_keys=True));pan_yaws.append(sample['pan_yaw'])
            from w1_generalized_scene import LEGACY_OWNER
            role_change|=any(LEGACY_OWNER[k]!=s for k,s in sample['assignment'].items())
        reports.append({'index':index,'seed':item['seed'],'profile':profile,'frames':frames,'status':'passed',
                        'native_indices':indices,'cameras':cameras,'archive_crc_passed':True,'initial_working_face_normal_world':normal.tolist(),
                        'hdf5':hdf_report,'pi05_reader':pi_report,'motion_quality_checks':quality['checks'],
                        'stage_instructions':stage_report,
                        'tool_grasp_quality':quality.get('tool_grasp_quality'),'stir_metrics':info['stir_metrics']})
        print(f'Validated episode {index}, seed {item["seed"]}, profile {profile}, {frames} frames',flush=True)
    assert len(profiles)>=min_layouts
    if physical:assert len(physical)>=min_layouts,'Insufficient distinct physical scenes'
    assert set(summary.get('required_profiles',[]))<=profiles,'Required profiles are missing'
    return {'status':'passed','episodes':reports,'total_frames':sum(x['frames'] for x in reports),
            'scene_profiles':sorted(profiles),'distinct_physical_scenes':len(physical),'nonlegacy_food_assignment_observed':role_change,
            'pan_yaws_rad':pan_yaws,'source_hashes_checked':check_source,'actual_pi05_all_frames_read':pi05_read_all,
            'raw_motion_recomputed':True,'all_jsonl_index_offsets_checked':True,'all_native_media_fully_decoded':True,
            'training_started':False}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path)
    p.add_argument('--pi05-read-all',action='store_true');p.add_argument('--check-source',action='store_true')
    p.add_argument('--min-layouts',type=int,default=1);args=p.parse_args()
    report=validate_collection(args.folder,args.pi05_read_all,args.check_source,args.min_layouts)
    (args.folder/'end_to_end_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'episodes':len(report['episodes']),'frames':report['total_frames'],'profiles':report['scene_profiles']},indent=2))


if __name__=='__main__':main()
