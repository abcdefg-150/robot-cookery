import unittest
import numpy as np
from scripts.w1_generalized_scene import sample_scene,choose_assignment,handle_clearance,box_parts_intersect_handle


class SceneVariationTests(unittest.TestCase):
    def test_collision_surface_detects_rim_crossing_between_hull_vertices(self):
        import trimesh
        from scripts.w1_generalized_scene import collision_surface_samples
        mesh=trimesh.creation.box(extents=[.24,.014,.006]);mesh.apply_translation([.10,0,.023])
        def minimum_gap(points):
            radius=np.linalg.norm(points[:,:2],axis=1);inside=radius<.10
            floor=np.where(radius>.085,.04,0.)
            return np.min((points[:,2]-floor)[inside])
        self.assertGreater(minimum_gap(mesh.vertices),0.)
        self.assertLess(minimum_gap(collision_surface_samples([mesh])),-.015)

    def test_new_task_selection_keeps_v7_entry_available(self):
        from scripts.w1_sim_interface import task_configuration
        self.assertEqual(task_configuration('w1_finals_real_v7')['task_name'],'w1_finals_real')
        self.assertEqual(task_configuration('w1_finals_generalized_v8')['task_name'],'w1_finals_generalized')
        config=task_configuration('w1_finals_generalized_v8')
        self.assertIn('generalized_scene_variation',config)
        self.assertNotIn('scene_variation',config)
        from scripts.w1_scene_variation import perturb_optical_pose
        self.assertTrue(np.allclose(perturb_optical_pose(np.eye(4),{'translation_m':[0,0,0],'rpy_deg':[0,0,0]}),np.eye(4)))

    def test_seed_reproduces_physics_and_appearance(self):
        self.assertEqual(sample_scene(13),sample_scene(13))
        self.assertNotEqual(sample_scene(13),sample_scene(18))
        self.assertEqual(len({sample_scene(i)['id'] for i in range(5)}),5)

    def test_role_follows_position_not_food_name(self):
        points={'green_pepper':[.4,0],'small_pepper':[-.4,0],'potato':[.4,-.2],'eggplant':[-.4,-.2]}
        available={(k,s):True for k in points for s in ('left','right')}
        roles,_=choose_assignment(points,available)
        self.assertEqual(roles['green_pepper'],'right');self.assertEqual(roles['small_pepper'],'left')

    def test_reachability_overrides_distance(self):
        roles,_=choose_assignment({'potato':[-.15,0]},{('potato','left'):False,('potato','right'):True})
        self.assertEqual(roles,{'potato':'right'})
        with self.assertRaises(RuntimeError):choose_assignment({'potato':[0,0]}, {})

    def test_handle_rotation_is_applied_to_the_obstacle(self):
        pose=np.eye(4);pose[:3,:3]=np.diag([-1,-1,1])
        sphere=np.array([[[0.,-.25,.05,.01]]]);center=np.array([0,.25,.05]);half=np.array([.02,.1,.015])
        self.assertLess(handle_clearance(sphere,pose,center,half),0)
        self.assertGreater(handle_clearance(sphere,np.eye(4),center,half),.3)

    def test_rotated_tool_part_uses_separating_axes(self):
        from scipy.spatial.transform import Rotation
        pose=np.eye(4)[None];pose[0,:3,:3]=Rotation.from_euler('z',45,degrees=True).as_matrix()
        handle_center=np.zeros(3);handle_half=np.array([.1,.1,.1])
        self.assertTrue(box_parts_intersect_handle(pose,[[0,0,0]],[[.2,.01,.01]],np.eye(4),handle_center,handle_half,margin=0))
        pose[0,:3,3]=[.2,-.2,0]
        self.assertFalse(box_parts_intersect_handle(pose,[[0,0,0]],[[.2,.01,.01]],np.eye(4),handle_center,handle_half,margin=0))


if __name__=='__main__':unittest.main()
