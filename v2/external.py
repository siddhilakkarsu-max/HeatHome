"""External-county evaluation planning using independent, blinded human labels."""
from __future__ import annotations
import numpy as np
import pandas as pd
from v2.evaluation import CLASSES,evaluate
from v2.benchmark import metrics,predict_brightness,park_bootstrap

EXTERNAL_COUNTIES=("Pima County, AZ","Harris County, TX")


def sample_external(frame,county,*,target=160,seed=2027):
    if county not in EXTERNAL_COUNTIES:
        raise ValueError("External study is predeclared for Pima and Harris")
    required={"osm_id","park_id","lat","lon","naip_date","roof_brightness"}
    if not required<=set(frame.columns):
        raise ValueError(f"Missing source fields: {required-set(frame.columns)}")
    f=frame[list(sorted(required))].copy()
    if not f.osm_id.is_unique or f.osm_id.isna().any() or f.park_id.isna().any():
        raise ValueError("Source needs unique home and valid park IDs")
    if target<=0:
        raise ValueError("Positive target required")
    f=f.sort_values("osm_id").reset_index(drop=True)
    rng=np.random.default_rng(seed)
    f=f.iloc[rng.choice(len(f),size=min(len(f),target),replace=False)].reset_index(drop=True)
    f["county"]=county
    prefix="P" if county.startswith("Pima") else "H"
    f.insert(0,"label_token",[f"{prefix}{i+1:04d}" for i in range(len(f))])
    return f


def evaluate_external(rows,probabilities,threshold,baseline,*,minimum=5):
    """Evaluate frozen model without recalibration or external threshold fitting."""
    if len(rows)!=len(probabilities) or not set(rows.roof)<=set(CLASSES):
        raise ValueError("One probability vector per independently labeled, usable roof")
    if rows.osm_id.duplicated().any() or rows.county.nunique()!=1:
        raise ValueError("Evaluate unique, same-county homes")
    y=rows.roof.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    support=np.bincount(y,minlength=3)
    if (support<minimum).any() or rows.park_id.nunique()<2:
        raise ValueError("Insufficient independent label or park support")
    base=predict_brightness(rows.roof_brightness,*baseline)
    pred=np.asarray(probabilities).argmax(1)
    return {"county":rows.county.iloc[0],"homes":len(rows),"parks":int(rows.park_id.nunique()),
            "baseline":metrics(y,base),"frozen_model":metrics(y,pred),
            "frozen_conformal":evaluate(probabilities,y,threshold),
            "park_bootstrap":{"baseline":park_bootstrap(y,base,rows.park_id),
                              "frozen_model":park_bootstrap(y,pred,rows.park_id)}}
