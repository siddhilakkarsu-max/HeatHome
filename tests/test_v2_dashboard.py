import json
import unittest
from pathlib import Path
from dashboard.build import public_data

class DashboardPrivacyTests(unittest.TestCase):
    def test_only_allowlisted_aggregates(self):
        root=Path(__file__).resolve().parents[1]
        source=json.loads((root/"results/results_v3.json").read_text())
        source["counties"][0]["osm_id"]="PRIVATE"
        source["counties"][0]["lat"]=123
        source["cv"]["Color (RGB)"]["home_id"]="PRIVATE"
        data=public_data(source)
        serialized=json.dumps(data)
        self.assertNotIn("PRIVATE",serialized)
        self.assertNotIn("case_study",data)
        self.assertNotIn("lat",data["counties"][0])
        self.assertEqual(sum(c["homes"] for c in data["counties"]),15949)
        self.assertEqual(sum(c["parks"] for c in data["counties"]),64)
