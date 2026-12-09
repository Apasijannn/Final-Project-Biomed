import unittest
from pathlib import Path

import numpy as np
from eval_unified_classes import CORE, compose, counts, inventory, scores


class UnifiedEvaluationTest(unittest.TestCase):
    def test_raster_merge_keeps_hole_and_scoped_union(self):
        layers = np.array([[[1, 0, 1], [0, 0, 0]], [[1, 0, 0], [0, 0, 0]]])
        multiclass = compose((2, 3), layers, [7, 5], [.2, .8], None)
        self.assertEqual(multiclass.tolist(), [[5, 0, 7], [0, 0, 0]])
        blood = compose((2, 3), layers, [7, 5], [.2, .8], 7)
        self.assertEqual(blood.tolist(), [[True, False, True], [False, False, False]])
        with self.assertRaises(ValueError):
            compose((2, 4), layers, [7, 5], [.2, .8], None)

    def test_semantic_ignore_and_absent_metrics(self):
        gt = np.array([[2, 2, 5, 255]], dtype=np.uint8)
        pred = np.array([[2, 5, 5, 2]], dtype=np.uint8)
        stat = counts(gt, pred, None)
        self.assertEqual(stat[2].tolist(), [1, 0, 1])
        self.assertEqual(stat[5].tolist(), [1, 1, 0])
        self.assertEqual(scores(*stat[2]), (0.5, 2 / 3))
        self.assertEqual(scores(0, 4, 0), (None, None))
        valid = gt != 255
        self.assertEqual(scores(*counts(gt[valid] == 2, pred[valid] == 2, 7)[7]), (0.5, 2 / 3))
        self.assertEqual(scores(*counts(gt == 2, pred == 2, 7)[7]), (1 / 3, 0.5))

    def test_real_inventory_covers_13_without_using_flagged_blood(self):
        root = Path('E:/Kuliah/Dataset/Fix_Data_FP_Biomedic')
        if not root.is_dir():
            self.skipTest('local unified data not mounted')
        names, groups = inventory(root)
        self.assertEqual(len(names), 13)
        self.assertEqual(set(CORE) | {7, 8}, set(range(13)))
        self.assertEqual([len(group) for group in groups.values()], [2240, 1356, 53])
        blood, cystic = groups['lchemseg'], groups['endoscapes']
        self.assertEqual(sum(item.mask is not None for item in blood), 1152)
        self.assertTrue(all(x.mask is not None for x in cystic))
        self.assertEqual(len({x.operation for x in cystic}), 10)
        self.assertEqual(sum(x.operation == 'video12' for x in groups['cholec']), 640)


if __name__ == '__main__':
    unittest.main()
