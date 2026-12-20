import unittest
import numpy as np
import pandas as pd
from v2.external import sample_external,evaluate_external

class ExternalTests(unittest.TestCase):
    def test_sample_is_blind_and_repeatable(self):
        f=pd.DataFrame({"osm_id":[str(i) for i in range(30)],"park_id":["a"]*15+["b"]*15,
                        "lat":33,"lon":-112,"naip_date":"2025-01-01","roof_brightness":.6,
                        "roof_pred_v3":"dark","heat_risk_score_v3":100})
        a=sample_external(f,"Pima County, AZ",target=10)
        b=sample_external(f.sample(frac=1,random_state=1),"Pima County, AZ",target=10)
        pd.testing.assert_frame_equal(a,b)
        self.assertNotIn("roof_pred_v3",a)
        self.assertEqual(len(a),10)
        with self.assertRaises(ValueError):sample_external(f,"Maricopa County, AZ")

    def test_eval_uses_frozen_threshold_and_baseline(self):
        y=np.tile([0,1,2],10)
        rows=pd.DataFrame({"osm_id":range(len(y)),"park_id":np.repeat(["a","b","c"],10),
                           "county":"Pima County, AZ","roof":np.array(["bright","medium","dark"])[y],
                           "roof_brightness":np.array([.9,.6,.1])[y]})
        p=np.eye(3)[y]*.8+.2/3
        out=evaluate_external(rows,p,.25,(.3,.8))
        self.assertEqual(out["frozen_model"]["accuracy"],1)
        self.assertEqual(out["baseline"]["accuracy"],1)
        self.assertEqual(out["frozen_conformal"]["set_coverage"],1)
        self.assertNotIn("osm_id",out)
