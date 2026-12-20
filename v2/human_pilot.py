"""Exploratory human-only grouped CV on the existing 60 labels.

Fixed Extra Trees (same hyperparameters as CPU pilot) and brightness baseline,
without AI labels in training or human test-based tuning. The small class
support and potential label-order/rubric disagreement limit interpretation.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold
from v2.cpu_pilot import crop_features,SEED
from v2.evaluation import CLASSES
from v2.benchmark import metrics,fit_brightness,predict_brightness,park_bootstrap


def run(homes,labels,pictures,rater):
    r=labels.loc[labels.labeler.eq(rater),["osm_id","roof"]].drop_duplicates("osm_id",keep="last")
    r=r[r.roof.isin(CLASSES)].merge(homes[["osm_id","park_id","roof_brightness"]],on="osm_id",validate="one_to_one")
    r=r[r.osm_id.isin(pictures)&pd.to_numeric(r.roof_brightness,errors="coerce").between(0,1)].sort_values("osm_id").reset_index(drop=True)
    y=r.roof.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    if r.park_id.isna().any() or r.park_id.nunique()<5 or np.bincount(y,minlength=3).min()<2:
        raise ValueError("Insufficient human-label support to run grouped CV")
    X=np.stack([crop_features(pictures[o]) for o in r.osm_id])
    pred=np.full(len(r),-1)
    base=np.full(len(r),-1)
    splits=[]
    for train,test in GroupKFold(n_splits=5).split(X,y,r.park_id):
        if len(np.unique(y[train]))!=3:
            raise ValueError("A training fold lacks a roof class; no reroll")
        model=ExtraTreesClassifier(n_estimators=200,class_weight="balanced",min_samples_leaf=2,random_state=SEED,n_jobs=2)
        model.fit(X[train],y[train])
        pred[test]=model.predict(X[test])
        lo,hi=fit_brightness(r.roof_brightness.iloc[train],y[train])
        base[test]=predict_brightness(r.roof_brightness.iloc[test],lo,hi)
        splits.append({"train_homes":len(train),"train_parks":int(r.park_id.iloc[train].nunique()),
                       "test_homes":len(test),"test_parks":int(r.park_id.iloc[test].nunique())})
    return {"status":"exploratory HUMAN-only grouped cross-validation; label alignment/rubric must be checked",
            "homes":len(r),"parks":int(r.park_id.nunique()),"folds":splits,
            "extra_trees":metrics(y,pred),"brightness_baseline":metrics(y,base),
            "park_bootstrap_descriptive":park_bootstrap(y,pred,r.park_id,seed=SEED),
            "limitations":"Only 60 existing human labels; pooled out-of-fold predictions, not a locked final test; class support small; possible disagreement or ordering issue; no calibration claims."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--rater",required=True)
    a=p.parse_args()
    root=a.directory
    homes=pd.read_csv(root/"homes_scored_si.csv",dtype={"osm_id":str,"park_id":str})
    labels=pd.read_csv(root/"labels.csv",dtype={"osm_id":str})
    with np.load(root/"crops4.npz",allow_pickle=False) as z:
        pictures=dict(zip(z["ids"].astype(str),z["x"]))
    out=run(homes,labels,pictures,a.rater)
    private=root/"private_phase2";private.mkdir(exist_ok=True)
    with (private/"human_only_pilot_aggregate.json").open("x") as f:json.dump(out,f,indent=2)
    print(json.dumps(out,indent=2))
if __name__=="__main__":
    main()
