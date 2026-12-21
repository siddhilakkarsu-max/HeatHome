"""Experimental environmental exposure ranking, NOT a validated indoor-risk model.

Scores are percentiles relative to a fixed county reference. They are not
comparable between counties, are not death/illness probabilities, and must
not be used to gate aid. No learned climate weights are claimed.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

FEATURES = ("roof","greenery","spacing","surface_temperature")
SCENARIOS = {
    "balanced": ((1,1,1,1),-1),
    "roof_emphasis": ((2,1,1,1),-1),
    "vegetation_emphasis": ((1,2,1,1),-1),
    "without_spacing": ((1,1,0,1),-1),
    "spacing_reversed": ((1,1,1,1),1),
    "without_surface_temperature": ((1,1,1,0),-1),
}


def _numeric(df, col, lo=None, hi=None):
    a=pd.to_numeric(df[col],errors="coerce").to_numpy(dtype=float) if col in df else np.full(len(df),np.nan)
    valid=np.isfinite(a)
    if lo is not None:valid &= a>=lo
    if hi is not None:valid &= a<=hi
    return np.where(valid,a,np.nan)


def indicators(df):
    """Return physical proxies. Missing/invalid measurements remain missing."""
    return pd.DataFrame({
        "roof":_numeric(df,"dark_roof_prob_v3",0,1),
        "greenery":-(_numeric(df,"ring_green_share",0,1)+_numeric(df,"roof_tree_cover",0,1))/2,
        "spacing":_numeric(df,"nearest_neighbor_m",0),
        "surface_temperature":_numeric(df,"surface_temp_f"),
    },index=df.index)


def percentile(values, reference):
    """Empirical midrank percentile against a fixed finite reference."""
    a=np.asarray(values,float)
    r=np.sort(np.asarray(reference,float))
    r=r[np.isfinite(r)]
    if not len(r):
        raise ValueError("Empty reference")
    result=(np.searchsorted(r,a,"left")+np.searchsorted(r,a,"right"))/(2*len(r))*100
    return np.where(np.isfinite(a),result,np.nan)


class CountyExposureReference:
    """Fit all predeclared weight/sign scenarios on one complete-case reference."""
    def __init__(self,county,reference,min_complete=50):
        if not isinstance(county,str) or not county.strip():
            raise ValueError("A county label is required")
        self.county=county
        a=indicators(reference).to_numpy()
        valid=np.isfinite(a).all(1)
        self.n_reference=int(valid.sum())
        if min_complete<2 or self.n_reference<min_complete:
            raise ValueError("Insufficient complete reference homes; do not fabricate percentiles")
        self.ref=a[valid]
        self.score_refs={}
        for scenario,(weights,sign) in SCENARIOS.items():
            self.score_refs[scenario]=self._raw(self.ref,weights,sign)

    def _raw(self,a,weights,sign):
        signed=np.array([1,1,sign,1])
        w=np.asarray(weights,float)
        active=w>0
        ranks=np.column_stack([percentile(a[:,i]*signed[i],self.ref[:,i]*signed[i])
                               for i in np.flatnonzero(active)])
        return ranks@w[active]/w[active].sum()

    def score(self,df,*,county):
        if county!=self.county:
            raise ValueError("Use the matching county reference")
        a=indicators(df).to_numpy()
        out=pd.DataFrame(index=df.index)
        out["missing_indicators"]=(~np.isfinite(a)).sum(1)
        for key,(weights,sign) in SCENARIOS.items():
            raw=self._raw(a,weights,sign)
            out[key]=percentile(raw,self.score_refs[key])
        cols=list(SCENARIOS)
        complete=out[cols].notna().all(axis=1)
        all_high=out[cols].ge(80).all(axis=1)
        any_high=out[cols].ge(80).any(axis=1)
        out["scenario_spread"]=out[cols].max(axis=1)-out[cols].min(axis=1)
        out.loc[~complete,"scenario_spread"]=np.nan
        out["scenario_unstable"]=complete & any_high & ~all_high
        # Unknown uncertainty is reviewed. Strings such as "False" aren't truthy flags.
        raw_flag=df.get("needs_human_check_v3",pd.Series(index=df.index,dtype=object))
        known_clear=raw_flag.astype(str).str.lower().isin(("false","0","0.0"))
        out["roof_review_required"]=~known_clear
        out["review_required"]=(out.missing_indicators>0)|out.scenario_unstable|out.roof_review_required
        out["stable_high_exposure"]=complete & all_high
        return out


def county_summary(scored,county,*,minimum=50):
    """Aggregate research metrics, no identifiers or coordinates."""
    n=len(scored)
    if n<minimum:
        raise ValueError("Small cohort; suppress aggregate output")
    valid=scored.balanced.notna()
    high=scored.balanced.ge(80)
    comparison={}
    for scenario in SCENARIOS:
        paired=valid & scored[scenario].notna()
        overlap=(high & paired & scored[scenario].ge(80)).sum()
        baseline=(high & paired).sum()
        comparison[scenario]={"paired_homes":int(paired.sum()),
                              "baseline_high_retained":float(overlap/baseline) if baseline else None}
    return {"county":county,"homes":n,"scored_complete":int(valid.sum()),
            "missing_any_indicator":int((scored.missing_indicators>0).sum()),
            "balanced_high":int(high.sum()),"stable_high":int(scored.stable_high_exposure.sum()),
            "review_required":int(scored.review_required.sum()),
            "scenario_unstable":int(scored.scenario_unstable.sum()),
            "comparisons":comparison}
