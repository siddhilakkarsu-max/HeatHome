"""Train a lightweight AI-label pilot on the private V1 artifacts, without GPU.

This experiment predicts existing Claude-generated roof labels, not independent
human ground truth. It is not the final benchmark or the frozen CNN.
Usage: python -m v2.cpu_pilot /path/to/heathome_output
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from v2.evaluation import CLASSES,conformal_threshold,evaluate
from v2.benchmark import metrics,fit_brightness,predict_brightness,select_candidate,park_bootstrap

SEED=2027


def crop_features(crop):
    """Features from centered 24x24 NAIP RGB+NIR pixels; not household metadata."""
    arr=np.asarray(crop,dtype=float)
    if arr.shape!=(4,32,32) or not np.isfinite(arr).all() or arr.min()<0 or arr.max()>255:
        raise ValueError("Expected an 8-bit four-band 32x32 image")
    x=arr[:,4:28,4:28]/255
    lum=.2126*x[0]+.7152*x[1]+.0722*x[2]
    ndvi=(x[3]-x[0])/np.maximum(x[3]+x[0],1e-6)
    stack=np.concatenate([x,lum[None],ndvi[None]])
    # Each band has robust distribution summaries and a spatial 4x4 grid.
    quant=np.quantile(stack,[.1,.25,.5,.75,.9],axis=(1,2)).T.ravel()
    grid=stack.reshape(6,4,6,4,6).mean(axis=(2,4)).ravel()
    grad=np.array([np.abs(np.diff(lum,axis=0)).mean(),np.abs(np.diff(lum,axis=1)).mean(),lum.std()])
    return np.concatenate([quant,grid,grad])


def run_pilot(homes,labels,pictures,*,bootstrap_reps=1000):
    rows=labels.loc[labels.labeler.eq("Claude (AI)"),["osm_id","roof"]].drop_duplicates("osm_id",keep="last")
    rows=rows[rows.roof.isin(CLASSES)].merge(homes[["osm_id","park_id","roof_brightness"]],on="osm_id",validate="one_to_one")
    rows=rows[rows.osm_id.isin(pictures)&pd.to_numeric(rows.roof_brightness,errors="coerce").between(0,1)].sort_values("osm_id").reset_index(drop=True)
    if rows.park_id.isna().any() or rows.park_id.nunique()<5:
        raise ValueError("Need valid IDs and at least five parks")
    y=rows.roof.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    X=np.stack([crop_features(pictures[o]) for o in rows.osm_id])
    fold=np.full(len(rows),-1)
    for i,(_,idx) in enumerate(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(X,y,rows.park_id)):
        fold[idx]=i
    ix={"train":np.flatnonzero(fold>=3),"development":np.flatnonzero(fold==2),
        "calibration":np.flatnonzero(fold==1),"test":np.flatnonzero(fold==0)}
    for role,idx in ix.items():
        if len(idx)<9 or len(np.unique(y[idx]))!=3:
            raise ValueError(f"Fixed pilot split lacks class support in {role}; do not reroll")
    tr,d,c,t=(ix[k] for k in ("train","development","calibration","test"))
    models={
        "logistic":make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced",max_iter=1500,random_state=SEED)),
        "extra_trees":ExtraTreesClassifier(n_estimators=200,class_weight="balanced",min_samples_leaf=2,random_state=SEED,n_jobs=2),
        "hist_gradient_boosting":HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=9,min_samples_leaf=8,random_state=SEED)}
    dev={}
    for name,model in models.items():
        if name=="hist_gradient_boosting":
            model.fit(X[tr],y[tr],sample_weight=compute_sample_weight("balanced",y[tr]))
        else:
            model.fit(X[tr],y[tr])
        dev[name]=metrics(y[d],model.predict(X[d]))
    winner=select_candidate(dev)
    model=models[winner]
    q=conformal_threshold(model.predict_proba(X[c]),y[c],.1)
    p=model.predict_proba(X[t])
    base=predict_brightness(rows.roof_brightness.iloc[t],*fit_brightness(rows.roof_brightness.iloc[tr],y[tr]))
    return {"status":"AI-label-only CPU pilot; no independent human accuracy claims",
            "seed":SEED,"selected_model":winner,"development":dev,
            "baseline":metrics(y[t],base),"selected_test":metrics(y[t],p.argmax(1)),
            "conformal":evaluate(p,y[t],q),"conformal_threshold":q,
            "park_bootstrap":park_bootstrap(y[t],p.argmax(1),rows.park_id.iloc[t].to_numpy(),reps=bootstrap_reps),
            "counts":{k:{"homes":len(idx),"parks":int(rows.park_id.iloc[idx].nunique())} for k,idx in ix.items()}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    root=args.directory
    homes=pd.read_csv(root/"homes_scored_si.csv",dtype={"osm_id":str,"park_id":str})
    labels=pd.read_csv(root/"labels.csv",dtype={"osm_id":str})
    with np.load(root/"crops4.npz",allow_pickle=False) as z:
        pics=dict(zip(z["ids"].astype(str),z["x"]))
    result=run_pilot(homes,labels,pics)
    private=root/"private_phase2"
    private.mkdir(exist_ok=True)
    with (private/"cpu_ai_label_pilot_aggregate.json").open("x") as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
