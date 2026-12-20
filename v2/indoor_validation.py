"""Descriptive comparison with independently measured indoor heat.

Input must contain one consented, anonymized observation per home for a
predeclared measurement window; repeated logger readings must be aggregated
first. Nothing in this module identifies residents or diagnoses heat danger.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def _rho(x,y):
    a=pd.Series(x).rank(method="average").to_numpy()
    b=pd.Series(y).rank(method="average").to_numpy()
    if np.std(a)==0 or np.std(b)==0:
        return None
    return float(np.corrcoef(a,b)[0,1])


def validate_indoor(frame,*,seed=2027,reps=1000):
    required={"home_token","park_token","exposure_percentile","indoor_temp_f","surface_temp_f"}
    if not required<=set(frame.columns):
        raise ValueError("Expected one pre-aggregated, tokenized observation per home")
    if frame.home_token.isna().any() or frame.park_token.isna().any() or not frame.home_token.is_unique:
        raise ValueError("Missing or duplicated home/park identifiers")
    if reps<1:
        raise ValueError("Positive bootstrap repetitions required")
    f=frame.copy()
    for c in ("exposure_percentile","indoor_temp_f","surface_temp_f"):
        f[c]=pd.to_numeric(f[c],errors="coerce")
    valid=np.isfinite(f[["exposure_percentile","indoor_temp_f","surface_temp_f"]]).all(axis=1)&f.exposure_percentile.between(0,100)
    f=f[valid].reset_index(drop=True)
    if len(f)<10 or f.park_token.nunique()<2:
        raise ValueError("Pilot requires at least ten complete homes in two or more parks")
    a,b,c=f.exposure_percentile.to_numpy(),f.indoor_temp_f.to_numpy(),f.surface_temp_f.to_numpy()
    groups=[np.flatnonzero(f.park_token.eq(p).to_numpy()) for p in f.park_token.unique()]
    rng=np.random.default_rng(seed)
    sims={"exposure":[],"surface":[]}
    for _ in range(reps):
        idx=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])
        for key,x in (("exposure",a),("surface",c)):
            v=_rho(x[idx],b[idx])
            if v is not None:sims[key].append(v)
    return {"homes":len(f),"parks":len(groups),"excluded_incomplete":len(frame)-len(f),
            "spearman":{"exposure_to_indoor":_rho(a,b),"surface_to_indoor":_rho(c,b)},
            "park_bootstrap":{k:{"interval_95":np.quantile(v,[.025,.975]).tolist() if v else None,
                                 "defined_replicates":len(v),"total_replicates":reps} for k,v in sims.items()},
            "limitation":"Descriptive consented pilot; not a clinical risk model or a causal estimate."}
