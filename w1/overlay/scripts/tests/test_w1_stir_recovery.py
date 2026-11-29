import unittest
import numpy as np
from scripts.w1_stir_recovery import RecoveryProbe, expert_suffix_indices


class StirRecoveryTest(unittest.TestCase):
    def test_stationary_food_without_force_contact_verifies_a_miss(self):
        probe=RecoveryProbe({'potato':np.zeros(3)})
        for _ in range(10):probe.observe(.004,set(),{'potato':np.zeros(3)})
        self.assertTrue(probe.report()['miss_verified'])

    def test_one_physical_contact_rejects_the_miss(self):
        probe=RecoveryProbe({'potato':np.zeros(3)})
        probe.observe(.004,{'potato'},{'potato':np.zeros(3)})
        probe.observe(.004,set(),{'potato':np.zeros(3)})
        self.assertFalse(probe.report()['miss_verified'])

    def test_food_horizontal_motion_rejects_the_miss(self):
        probe=RecoveryProbe({'potato':np.zeros(3)})
        for _ in range(10):probe.observe(.004,set(),{'potato':[.003,0,0]})
        self.assertFalse(probe.report()['miss_verified'])

    def test_no_observation_is_not_a_verified_miss(self):
        self.assertFalse(RecoveryProbe({'potato':np.zeros(3)}).report()['miss_verified'])

    def test_expert_suffix_keeps_original_frame_indices(self):
        np.testing.assert_array_equal(expert_suffix_indices([0,0,1,1,1]),[2,3,4])

    def test_holes_cannot_be_bridged_into_an_action_chunk(self):
        with self.assertRaises(ValueError):expert_suffix_indices([0,1,0,1,1])

    def test_empty_or_single_frame_supervision_is_rejected(self):
        for mask in ([0,0,0],[0,0,1]):
            with self.assertRaises(ValueError):expert_suffix_indices(mask)

    def test_invalid_mask_values_are_rejected(self):
        with self.assertRaises(ValueError):expert_suffix_indices([0,.5,1])


if __name__=='__main__':unittest.main()
