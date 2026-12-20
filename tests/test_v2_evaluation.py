"""Synthetic checks; no actual home data."""
import unittest
import numpy as np
from v2.evaluation import split_parks, conformal_threshold, prediction_sets, evaluate


class V2EvaluationTests(unittest.TestCase):
    def test_disjoint_and_reproducible(self):
        parks = np.repeat([f"park-{i}" for i in range(15)], 5)
        s = split_parks(parks)
        for part in s:
            np.testing.assert_array_equal(s[part], split_parks(parks)[part])
        groups = [set(parks[idx]) for idx in s.values()]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        self.assertEqual(sum(map(len,s.values())), len(parks))

    def test_small_calibration_abstains(self):
        p = [[.9,.05,.05],[.1,.8,.1]]
        q = conformal_threshold(p, [0,1], .1)
        self.assertEqual(q, 1)
        self.assertTrue(prediction_sets(p,q).all())

    def test_exact_order_statistic(self):
        p = [[x, (1-x)/2, (1-x)/2] for x in [.9,.8,.7,.6,.5]]
        self.assertAlmostEqual(conformal_threshold(p,[0]*5,.4), .4)

    def test_review_and_dark_errors(self):
        p = [[.95,.04,.01],[.4,.3,.3],[.95,.04,.01],[.1,.1,.8]]
        result = evaluate(p,[0,1,2,2],.15)
        self.assertEqual(result["answered_share"], .5)
        self.assertEqual(result["review_share"], .5)
        self.assertEqual(result["dark_roofs_incorrectly_auto_answered"], 1)
        self.assertEqual(result["accuracy_when_answered"], .5)

    def test_no_dark_roofs_metric_undefined(self):
        self.assertIsNone(evaluate([[.9,.05,.05]],[0],.2)["dark_recall"])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError): split_parks(["a","b"])
        with self.assertRaises(ValueError): conformal_threshold([[.2,.2,.2]],[0])
        with self.assertRaises(ValueError): evaluate([[.9,.05,.05]],[3],.2)


if __name__ == "__main__":
    unittest.main()
