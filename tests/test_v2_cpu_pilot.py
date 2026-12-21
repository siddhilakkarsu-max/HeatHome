import unittest
import numpy as np
import pandas as pd
from v2.cpu_pilot import crop_features,run_pilot

class CPUPilotTests(unittest.TestCase):
    def test_feature_shape(self):
        self.assertEqual(crop_features(np.zeros((4,32,32),dtype=np.uint8)).shape,(129,))
        with self.assertRaises(ValueError):crop_features(np.ones((3,32,32)))

    def test_synthetic_end_to_end(self):
        # Synthetic fixtures are only a software check, not measured performance.
        rng=np.random.default_rng(8)
        xs=np.tile([0,1,2],60)
        ids=[str(i) for i in range(len(xs))]
        homes=pd.DataFrame({"osm_id":ids,"park_id":np.repeat([str(i) for i in range(20)],9),
                            "roof_brightness":np.array([.8,.5,.2])[xs]})
        labs=pd.DataFrame({"osm_id":ids,"roof":np.array(["bright","medium","dark"])[xs],"labeler":"Claude (AI)"})
        pics={i:np.clip(rng.normal([200,128,50][c],10,(4,32,32)),0,255).astype(np.uint8)
              for i,c in zip(ids,xs)}
        result=run_pilot(homes,labs,pics,bootstrap_reps=10)
        self.assertEqual(sum(v["homes"] for v in result["counts"].values()),len(ids))
        self.assertEqual(result["selected_test"]["n"],result["counts"]["test"]["homes"])
        self.assertIn("AI-label-only",result["status"])
