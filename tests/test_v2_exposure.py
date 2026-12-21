import unittest
import numpy as np
import pandas as pd
from v2.exposure import CountyExposureReference,percentile,county_summary

def example(n=100):
    x=np.linspace(0,1,n)
    return pd.DataFrame({"dark_roof_prob_v3":x,"ring_green_share":1-x,
        "roof_tree_cover":1-x,"nearest_neighbor_m":30-20*x,"surface_temp_f":100+40*x,
        "needs_human_check_v3":False})

class ExposureTests(unittest.TestCase):
    def test_fixed_reference_ties_and_score_monotonicity(self):
        f=example()
        ref=CountyExposureReference("A",f)
        score=ref.score(f,county="A")
        self.assertTrue(score.balanced.is_monotonic_increasing)
        self.assertAlmostEqual(score.balanced.iloc[80],ref.score(f.iloc[[80]],county="A").balanced.iloc[0])
        self.assertEqual(percentile([1],[1,1,1])[0],50)

    def test_missing_invalid_and_unknown_review(self):
        f=example()
        ref=CountyExposureReference("A",f)
        one=f.iloc[[80]].copy()
        one["ring_green_share"]=2
        out=ref.score(one,county="A")
        self.assertTrue(pd.isna(out.balanced.iloc[0]))
        self.assertTrue(out.review_required.iloc[0])
        one=f.iloc[[80]].drop(columns="needs_human_check_v3")
        self.assertTrue(ref.score(one,county="A").roof_review_required.iloc[0])
        one["needs_human_check_v3"]="False"
        self.assertFalse(ref.score(one,county="A").roof_review_required.iloc[0])

    def test_reference_is_not_cross_county_and_needs_support(self):
        with self.assertRaises(ValueError):CountyExposureReference("A",example(10))
        ref=CountyExposureReference("A",example())
        with self.assertRaises(ValueError):ref.score(example(),county="B")

    def test_public_aggregate(self):
        f=example()
        out=county_summary(CountyExposureReference("A",f).score(f,county="A"),"A")
        self.assertEqual(out["homes"],100)
        self.assertEqual(out["balanced_high"],20)
        self.assertEqual(out["comparisons"]["balanced"]["baseline_high_retained"],1)
        self.assertNotIn("osm_id",out)
