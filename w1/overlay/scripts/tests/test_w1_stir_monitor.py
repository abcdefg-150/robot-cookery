import unittest
import numpy as np
from scripts.w1_stir_monitor import StirMonitor


class StirMonitorTest(unittest.TestCase):
    def run_motion(self,seconds=3,contact=True,inside=True,food_motion=.01,reciprocal=True,minimum_food_motion=.005):
        monitor=StirMonitor(minimum_food_motion_m=minimum_food_motion);monitor.begin([1,0],{'potato':np.zeros(3)})
        for time in np.arange(0,seconds,.004):
            x=.025*np.sin(2*np.pi*time) if reciprocal else .025*time
            monitor.observe(.004,[x,0],inside,{'potato'} if contact else set(),{'potato':[food_motion,0,0]})
        return monitor
    def test_two_seconds_of_reciprocal_motion_and_visible_contact_pass(self):
        self.assertTrue(self.run_motion().success)
    def test_short_motion_fails(self):self.assertFalse(self.run_motion(seconds=1.9).success)
    def test_one_way_motion_fails(self):self.assertFalse(self.run_motion(reciprocal=False).success)
    def test_no_contact_fails(self):self.assertFalse(self.run_motion(contact=False).success)
    def test_no_visible_food_motion_fails(self):self.assertFalse(self.run_motion(food_motion=.001).success)
    def test_outside_pan_fails(self):self.assertFalse(self.run_motion(inside=False).success)
    def test_static_contact_does_not_count_waiting(self):
        monitor=StirMonitor();monitor.begin([1,0],{'potato':np.zeros(3)})
        for _ in range(1000):monitor.observe(.004,[0,0],True,{'potato'},{'potato':[.01,0,0]})
        self.assertFalse(monitor.success);self.assertEqual(monitor.motion_s,0)
    def test_deeper_stir_requires_ten_mm_instead_of_surface_grazing(self):
        self.assertFalse(self.run_motion(food_motion=.008,minimum_food_motion=.010).success)
        self.assertTrue(self.run_motion(food_motion=.012,minimum_food_motion=.010).success)

    def test_three_distinct_planar_displacements_during_stirring(self):
        monitor=StirMonitor(minimum_moved_foods=3)
        names=('pepper','potato','eggplant','small_pepper')
        monitor.begin([1,0],{name:np.zeros(3) for name in names})
        foods={'pepper':[.02,0,0],'potato':[.007,0,0],'eggplant':[.003,0,0],'small_pepper':[0,0,.03]}
        for time in np.arange(0,3,.004):
            monitor.observe(.004,[.025*np.sin(2*np.pi*time),0],True,{'pepper'},foods)
        self.assertEqual(monitor.moved_foods,['pepper','potato'])
        self.assertFalse(monitor.success)
        foods['eggplant']=[.005,.001,0]
        monitor.observe(.004,[.02,0],False,{'pepper'},foods)
        self.assertFalse(monitor.success)
        monitor.observe(.004,[.026,0],True,{'pepper'},foods)
        self.assertEqual(monitor.moved_foods,['eggplant','pepper','potato'])
        self.assertTrue(monitor.success)


if __name__=='__main__':unittest.main()
