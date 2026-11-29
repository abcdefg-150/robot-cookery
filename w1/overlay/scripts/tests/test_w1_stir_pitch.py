"""Exercise the real pitch-feedback method without importing GPU scene modules."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
import transforms3d as t3d

# Isolate the production method so this geometry/controller regression stays CPU-only.
source=Path(__file__).resolve().parents[2]/'envs/w1_finals_generalized.py'
cls=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.ClassDef))
method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_engage_stir_pitch')
namespace={'np':np,'t3d':t3d,'print':lambda *a,**kw:None}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),str(source),'exec'),namespace)
engage=namespace['_engage_stir_pitch']
refine_method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_refine_recovery_contact')
exec(compile(ast.fix_missing_locations(ast.Module(body=[refine_method],type_ignores=[])),str(source),'exec'),namespace)
refine=namespace['_refine_recovery_contact']


def fake_task(pitch,heading,roll,clear=True):
    matrix=np.eye(4);matrix[:3,:3]=t3d.euler.euler2mat(roll,np.deg2rad(pitch),heading);matrix[:3,3]=[0.,0.,.90]
    commands=[];point=np.array([.169,0.,.006])
    task=SimpleNamespace(spatula=SimpleNamespace(pose=SimpleNamespace(to_transformation_matrix=lambda:matrix.copy())),
        stir_blade_down_rad=np.deg2rad(45.),tool_vertices=np.array([[.15,0.,0.],[.19,.02,.01]]),
        pot_floor=.746,pot_rim=.824,stir_adaptations=[],_stir_contact_point=lambda:point,
        _stir_candidate_geometry_clear=lambda *args:clear,_object_route_reachable=lambda *args:clear)
    def execute(arm,root,rotation):
        commands.append((np.array(root),np.array(rotation)));matrix[:3,:3]=rotation;matrix[:3,3]=root
    task._execute_tool_move=execute
    return task,matrix,commands,point


class StirPitchTest(unittest.TestCase):
    def recovery_task(self):
        task,matrix,commands,point=fake_task(45.,.5,np.pi)
        task.stir_recovery_enabled=True;task.fsm_state='STIR_PUSH'
        task.stir_recovery_config={'descent_step_m':.005}
        task.stir_monitor=SimpleNamespace(minimum_food_motion_m=.010)
        task._recovery_last_refinement_reversal=0;task.recovery_contact_refinements=[]
        task.stir_recovery_report={};task.stir_engagement={}
        task._transition=lambda state:setattr(task,'fsm_state',state)
        return task,matrix,commands,point

    def test_recovery_refinement_is_limited_to_three_five_mm_steps(self):
        task,matrix,commands,_=self.recovery_task();before=matrix[2,3]
        for reversal in range(1,6):
            refine(task,'right',{'maximum_food_displacement_m':.003,'direction_reversals':reversal})
        self.assertEqual(len(commands),3);self.assertAlmostEqual(before-matrix[2,3],.015)
        self.assertEqual(task.fsm_state,'STIR_PUSH')

    def test_recovery_refinement_stops_when_food_motion_is_sufficient(self):
        task,_,commands,_=self.recovery_task()
        refine(task,'right',{'maximum_food_displacement_m':.011,'direction_reversals':1})
        self.assertEqual(commands,[])

    def test_blocked_recovery_refinement_preserves_stage_and_does_not_move(self):
        task,_,commands,_=self.recovery_task();task._object_route_reachable=lambda *args:False
        refine(task,'right',{'maximum_food_displacement_m':.003,'direction_reversals':1})
        self.assertEqual(commands,[]);self.assertEqual(task.fsm_state,'STIR_PUSH')

    def test_feedback_converges_with_front_and_back_up_and_holds_blade_center(self):
        for pitch in [35.,39.,51.,55.]:
            for heading in [0.,.5,-.8]:
                for roll in [0.,np.pi,np.pi-.1,np.pi+.1]:
                    with self.subTest(pitch=pitch,heading=heading,roll=roll):
                        task,matrix,commands,point=fake_task(pitch,heading,roll)
                        center=matrix[:3,3]+matrix[:3,:3]@point
                        engage(task,'right')
                        self.assertLessEqual(abs(task.stir_engagement['observed_blade_down_deg']-45.),5.)
                        self.assertGreater(len(commands),0)
                        for root,rotation in commands:
                            np.testing.assert_allclose(root+rotation@point,center,atol=1e-12)
                            self.assertAlmostEqual(np.arctan2(rotation[1,0],rotation[0,0]),heading)
    def test_already_suitable_pitch_does_not_command_extra_rotation(self):
        task,_,commands,_=fake_task(43.,.5,np.pi);engage(task,'right')
        self.assertEqual(commands,[]);self.assertEqual(task.stir_engagement['feedback_attempt'],0)
    def test_blocked_correction_is_rejected_without_motion(self):
        task,_,commands,_=fake_task(35.,.5,np.pi,clear=False)
        with self.assertRaises(RuntimeError):engage(task,'right')
        self.assertEqual(commands,[])


if __name__=='__main__':unittest.main()
