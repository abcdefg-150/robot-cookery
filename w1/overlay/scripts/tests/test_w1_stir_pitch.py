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
