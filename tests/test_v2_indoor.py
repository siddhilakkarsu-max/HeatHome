import unittest
import numpy as np
import pandas as pd
from v2.indoor_validation import validate_indoor

class IndoorTests(unittest.TestCase):
    def test_rank_correlation_and_no_identifiers(self):
        x=np.arange(12)
        f=pd.DataFrame({"home_token":[str(i) for i in x],"park_token":np.repeat(["a","b","c"],4),
                        "exposure_percentile":x*5,"indoor_temp_f":75+x,"surface_temp_f":100-x})
        r=validate_indoor(f,reps=50)
        self.assertAlmostEqual(r["spearman"]["exposure_to_indoor"],1)
        self.assertAlmostEqual(r["spearman"]["surface_to_indoor"],-1)
        self.assertNotIn("home_token",r)
        with self.assertRaises(ValueError):validate_indoor(pd.concat([f,f]))
