import unittest

import numpy as np

from score_activity import score


class ActivityTest(unittest.TestCase):
    def test_overlap_and_global_permutation(self):
        ref = np.array([[1, 0], [1, 1], [0, 1]], dtype=bool)
        hyp = np.zeros((3, 8))
        hyp[:, [6, 2]] = ref
        self.assertEqual(score(ref, hyp)["der"], 0)
        hyp[-1, [6, 2]] = [1, 0]
        self.assertEqual(score(ref, hyp)["der"], 0.25)

    def test_strict_threshold_and_false_alarm(self):
        ref = np.array([[1], [0]], dtype=bool)
        hyp = np.zeros((2, 8))
        hyp[:, 0] = [0.5, 1]
        self.assertEqual(score(ref, hyp)["der"], 2)

    def test_invalid_inputs(self):
        for value in (np.nan, -0.1, 1.1):
            with self.assertRaises(ValueError):
                score(np.ones((1, 1), bool), np.full((1, 8), value))
        with self.assertRaises(ValueError):
            score(np.zeros((1, 1), bool), np.zeros((1, 8)))
