import tempfile
import unittest
from pathlib import Path
import h5py
from scripts.w1_stage_instructions import write_stage_instructions


class StageInstructionTests(unittest.TestCase):
    def write(self, phases, left, right, batches):
        directory=tempfile.TemporaryDirectory();self.addCleanup(directory.cleanup)
        file=h5py.File(Path(directory.name)/'episode.hdf5','w');self.addCleanup(file.close)
        group=file.create_group('additional_info')
        for key,values in [('fsm_state',phases),('left_fsm_state',left),('right_fsm_state',right)]:
            group.create_dataset(key,data=values,dtype=h5py.string_dtype())
        write_stage_instructions(file,batches,stirring=True)
        return group

    def test_swapped_peppers_follow_actual_grasp_assignment(self):
        group=self.write(['PAIR_1_GRASP'],['SMALL_PEPPER_GRASP'],['GREEN_PEPPER_GRASP'],
                         [['small_pepper','green_pepper']])
        text=group['fsm_instruction'].asstr()[0]
        self.assertIn('small green pepper with the left',text)
        self.assertIn('large green pepper with the right',text)
        self.assertEqual(group['subtask_index'][0],0)

    def test_mixed_batch_and_singleton_do_not_receive_wrong_food_labels(self):
        group=self.write(['PAIR_1_GRASP','PAIR_2_LOWER'],['POTATO_GRASP','IDLE'],
                         ['GREEN_PEPPER_GRASP','SMALL_PEPPER_RELEASE'],
                         [['potato','green_pepper'],[None,'small_pepper']])
        self.assertEqual(group['subtask_index'][:].tolist(),[3,0])
        self.assertEqual(group['left_fsm_instruction'].asstr()[1],'Hold the left arm still.')
        self.assertIn('small green pepper',group['fsm_instruction'].asstr()[1])


if __name__=='__main__':unittest.main()
