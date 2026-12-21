import unittest
import pandas as pd
from v2.label_audit import audit

class LabelAuditTests(unittest.TestCase):
    def test_pairing_unclear_and_aggregate_only(self):
        data = pd.DataFrame({"osm_id": ["a","b","c","d","a","b","c","d","e"],
                             "labeler": ["AI"]*4+["human"]*5,
                             "roof": ["bright","dark","medium","unclear",
                                      "bright","dark","bright","bright","dark"]})
        out = audit(data,"AI","human")
        self.assertEqual(out["shared_labels"],4)
        self.assertEqual(out["excluded_unclear"],1)
        self.assertAlmostEqual(out["agreement"],2/3)
        self.assertAlmostEqual(out["cohens_kappa"],.5)
        self.assertEqual(sum(map(sum,out["confusion_matrix"])),3)
        self.assertNotIn("osm_id",out)
