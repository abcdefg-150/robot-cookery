import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from scripts.w1_motion_quality import rotation_distance_deg,rotation_path_metrics,rotation_metrics_over_intervals,command_tracking_quality


class RotationPathTests(unittest.TestCase):
    def test_phase_rotation_is_invariant_to_waypoint_subdivision(self):
        times=np.arange(5.)
        matrices=Rotation.from_euler('z',[0,10,20,30,40],degrees=True).as_matrix()
        whole=rotation_metrics_over_intervals(times,matrices,[(0,5)])
        split=rotation_metrics_over_intervals(times,matrices,[(k,k+1) for k in range(5)])
        for key in ('net_rotation_deg','angular_path_deg','excess_rotation_deg'):
            self.assertAlmostEqual(whole[key],split[key])
        self.assertAlmostEqual(split['angular_path_deg'],40)

    def test_phase_loop_cannot_be_hidden_across_waypoints(self):
        times=np.arange(5.)
        matrices=Rotation.from_euler('x',[0,30,60,30,0],degrees=True).as_matrix()
        total=rotation_metrics_over_intervals(times,matrices,[(0,3),(3,5)])
        self.assertAlmostEqual(total['angular_path_deg'],120)
        self.assertAlmostEqual(total['net_rotation_deg'],0)
        self.assertGreater(total['excess_rotation_deg'],25)

    def test_full_turn_is_detected_despite_equal_endpoints(self):
        matrices=Rotation.from_euler('z',np.linspace(0,360,361),degrees=True).as_matrix()
        metrics=rotation_path_metrics(matrices)
        self.assertAlmostEqual(metrics['net_rotation_deg'],0)
        self.assertAlmostEqual(metrics['excess_rotation_deg'],360)

    def test_shortest_rotation_crossing_euler_wrap_is_allowed(self):
        matrices=Rotation.from_euler('z',np.linspace(179,181,21),degrees=True).as_matrix()
        metrics=rotation_path_metrics(matrices)
        self.assertAlmostEqual(metrics['net_rotation_deg'],2)
        self.assertAlmostEqual(metrics['excess_rotation_deg'],0)

    def test_out_and_back_rotation_is_detected(self):
        matrices=Rotation.from_euler('x',[0,30,60,30,0],degrees=True).as_matrix()
        self.assertAlmostEqual(rotation_path_metrics(matrices)['excess_rotation_deg'],120)

    def test_single_pose_has_no_motion(self):
        metrics=rotation_path_metrics(np.eye(3)[None])
        self.assertEqual(metrics,{'net_rotation_deg':0.0,'angular_path_deg':0.0,'excess_rotation_deg':0.0})

    def test_distance_is_geodesic(self):
        self.assertAlmostEqual(rotation_distance_deg(np.eye(3),Rotation.from_euler('z',350,degrees=True).as_matrix()),10)


class CommandTrackingTests(unittest.TestCase):
    def packet(self,lag=0.):
        t=np.arange(0,1,.004);q=np.repeat((.5*t)[:,None],6,axis=1)
        master=np.c_[q+lag,np.zeros(len(t))]
        return {'timestamp':t,'joint_positions':q,'master_qpos':master}

    def test_smooth_command_is_compatible_with_30hz_step_limit(self):
        r=command_tracking_quality({'left':self.packet()})['left']
        self.assertEqual(r['clipped_frame_fraction'],0)
        self.assertAlmostEqual(r['maximum_next_command_feedback_gap_rad'],.5/30)

    def test_teleoperation_intent_is_not_mistaken_for_executable_command(self):
        r=command_tracking_quality({'right':self.packet(.2)})['right']
        self.assertEqual(r['clipped_frame_fraction'],1)
        self.assertGreater(r['maximum_next_command_feedback_gap_rad'],.2)


if __name__=='__main__':unittest.main()
