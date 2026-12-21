import unittest
import numpy as np
import pandas as pd
from v2.label_plan import make_plan,validate_plan,human_rows,training_rows,ROLES
from v2.benchmark import metrics,select_candidate,fit_brightness,predict_brightness,park_bootstrap


class LabelPlanTests(unittest.TestCase):
    def setUp(self):
        self.homes=pd.DataFrame({"osm_id":[str(i) for i in range(240)],
                                 "park_id":np.repeat([str(p) for p in range(12)],20),
                                 "roof_brightness":np.tile(np.linspace(.1,.9,20),12)})
        self.targets=dict(zip(ROLES,[30,20,20,30]))
        self.m,self.s=make_plan(self.homes,self.homes.osm_id,targets=self.targets)

    def test_reproducible_park_disjoint_plan(self):
        m,s=make_plan(self.homes.sample(frac=1,random_state=3),self.homes.osm_id,targets=self.targets)
        pd.testing.assert_frame_equal(m,self.m)
        pd.testing.assert_frame_equal(s,self.s)
        self.assertEqual(self.m.role.value_counts().to_dict(),self.targets)
        self.assertTrue(self.m.osm_id.is_unique)
        self.assertEqual(len(self.s),12)
        self.assertEqual(self.m.groupby("park_id").role.nunique().max(),1)
        self.assertNotIn("roof_brightness",self.m)
        self.assertNotIn("roof",self.m)

    def test_reject_split_tampering(self):
        m=self.m.copy()
        m.loc[0,"role"]=next(r for r in ROLES if r!=m.loc[0,"role"])
        with self.assertRaises(ValueError):validate_plan(m,self.s)

    def test_human_only_overrides_ai_on_training_parks(self):
        ratings=pd.DataFrame({"label_token":self.m.label_token,"rater":"human","roof":"dark"})
        human=human_rows(self.m,ratings,"human")
        ai=self.homes.assign(labeler="Claude (AI)",roof="bright")
        out=training_rows(human,ai,self.homes,self.s)
        self.assertEqual(set(out.park_id),set(self.s.loc[self.s.role.eq("train"),"park_id"]))
        self.assertEqual(set(out.loc[out.source.eq("human"),"roof"]),{"dark"})
        self.assertTrue(out.osm_id.is_unique)
        self.assertFalse(set(out.osm_id)&set(self.m.loc[~self.m.role.eq("train"),"osm_id"]))

    def test_unclear_human_not_replaced_and_incomplete_rejected(self):
        ratings=pd.DataFrame({"label_token":self.m.label_token,"rater":"human","roof":"unclear"})
        with self.assertRaises(ValueError):human_rows(self.m,ratings.iloc[:-1],"human")
        h=human_rows(self.m,ratings,"human")
        ai=self.homes.assign(labeler="Claude (AI)",roof="dark")
        out=training_rows(h,ai,self.homes,self.s)
        self.assertFalse(set(out.osm_id)&set(h.osm_id))


class BenchmarkTests(unittest.TestCase):
    def test_metrics_select_only_dev(self):
        y=[0,0,1,1,2,2]
        a=metrics(y,[0,0,1,1,0,2])
        b=metrics(y,[0,1,1,2,2,2])
        self.assertEqual(a["dark_recall"],.5)
        self.assertEqual(b["dark_recall"],1)
        self.assertEqual(select_candidate({"A":a,"B":b}),"B")

    def test_rule_fit(self):
        x=np.array([.1,.2,.4,.5,.8,.9])
        y=np.array([2,2,1,1,0,0])
        np.testing.assert_array_equal(predict_brightness(x,*fit_brightness(x,y)),y)

    def test_park_bootstrap(self):
        y=[0,2,0,2]
        out=park_bootstrap(y,y,["x","x","y","y"],reps=10)
        self.assertEqual(out["accuracy"]["interval_95"],[1,1])
        self.assertEqual(out["dark_recall"]["valid_resamples"],10)

    def test_undefined_dark_recall(self):
        a=metrics([0,1],[0,1])
        self.assertIsNone(a["dark_recall"])
        with self.assertRaises(ValueError):select_candidate({"A":a})
