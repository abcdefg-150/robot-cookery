"""Exercise the installed online contract; this is not a policy task rollout."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.w1_sim_interface import W1Simulation,joint_packet

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--config',default='w1_finals_generalized_v8')
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
output=args.output
output.parent.mkdir(parents=True,exist_ok=True)
assert not output.exists()
sim=W1Simulation(args.config)
def targets(side):
    return {j.name:float(j.get_drive_target()[0]) for j in getattr(sim.task.robot,side+'_entity').get_active_joints()}
try:
    obs=sim.reset(1)
    assert obs['state'].shape==(14,) and set(obs['images'])=={'cam_head','cam_left_wrist','cam_right_wrist'}
    assert all(a.shape==(480,640,3) and a.dtype==np.uint8 for a in obs['images'].values())
    assert all(a.shape==(480,640) and a.dtype==np.uint16 for a in obs['depths'].values())
    before={s:targets(s) for s in ('left','right')}
    bad=obs['state'].astype(float).copy();bad[0]+=.02
    bad[7]=sim.task.robot.right_planner.pose_ik.upper[0]+.1
    try:sim.step(bad)
    except ValueError:pass
    else:raise AssertionError('Invalid right-arm command was accepted')
    assert sim.control_steps==0 and all(targets(s)==before[s] for s in before)
    physics=0
    for index in range(30):
        action=obs['state'].astype(float).copy();opening=.072*(index+1)/30
        action[[6,13]]=opening
        obs,reward,success,truncated,info=sim.step(action);physics+=info['physics_steps']
        assert not success and not truncated and reward==0
        for side in ('left','right'):
            drive=targets(side)
            assert abs(drive['g2_left_joint']+drive['g2_right_joint']-opening)<1e-6
    assert physics==250
    maximum=0.
    for index in range(5):
        feedback={s:np.asarray(joint_packet(sim.task,s)['joint_positions']) for s in ('left','right')}
        action=obs['state'].astype(float).copy()
        action[0]=feedback['left'][0]+.2;action[7]=feedback['right'][0]-.2
        obs,_,_,_,_=sim.step(action)
        for side in feedback:
            drive=targets(side);q=np.array([drive[f'joint{i}'] for i in range(1,7)])
            gap=float(abs(q-feedback[side]).max());maximum=max(maximum,gap)
            assert gap<=.050001
    report={'status':'passed','config':args.config,
        'scope':'Online interface only; no trained policy or complete task success claimed',
        'control_hz':30,'hold_steps':30,'hold_physics_steps':physics,'additional_clipping_steps':5,
        'maximum_command_feedback_gap_rad':maximum,'joint_step_limit_rad':.05,
        'meter_gripper_openings_verified':[.036,.072],'atomic_both_arm_validation_passed':True,
        'rgb_cameras':3,'rgb_shape':[480,640,3],'depth_unit':'mm','depth_dtype':'uint16'}
    output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
finally:sim.close()
