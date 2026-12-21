"""Phase 2 benchmark helpers. Candidate selection uses development parks only."""
from __future__ import annotations
import numpy as np
from v2.evaluation import CLASSES


def metrics(y, pred):
    y,pred = np.asarray(y),np.asarray(pred)
    if y.ndim!=1 or y.shape!=pred.shape or not len(y) or not np.isin(y,range(3)).all() or not np.isin(pred,range(3)).all():
        raise ValueError("Expected matching nonempty 1D class-index arrays")
    cm = np.zeros((3,3),dtype=int)
    np.add.at(cm,(y.astype(int),pred.astype(int)),1)
    support = cm.sum(1)
    predicted = cm.sum(0)
    f1 = np.divide(2*cm.diagonal(),support+predicted,out=np.zeros(3),where=(support+predicted)>0)
    return {"n":len(y),"accuracy":float((y==pred).mean()),"macro_f1":float(f1.mean()),
            "dark_recall":float(cm[2,2]/support[2]) if support[2] else None,
            "dark_precision":float(cm[2,2]/predicted[2]) if predicted[2] else None,
            "class_support":dict(zip(CLASSES,map(int,support))),"confusion_matrix":cm.tolist()}


def select_candidate(development_metrics):
    """Fixed objective: mean of dark-roof recall and macro F1.

    Tie-break by macro F1 then earlier insertion order. Test data are never
    accepted by this function. Dark roofs must be represented in development.
    """
    if not development_metrics or any(m["dark_recall"] is None for m in development_metrics.values()):
        raise ValueError("Development metrics need dark-roof support")
    return max(development_metrics,key=lambda name:(
        .5*(development_metrics[name]["dark_recall"]+development_metrics[name]["macro_f1"]),
        development_metrics[name]["macro_f1"]))


def predict_brightness(x,lo,hi):
    return np.where(np.asarray(x)<lo,2,np.where(np.asarray(x)<hi,1,0))


def fit_brightness(x,y):
    """Fit the V1-style brightness baseline on training data only."""
    x,y=np.asarray(x,float),np.asarray(y)
    if x.shape!=y.shape or x.ndim!=1 or not len(x) or not np.isfinite(x).all() or not np.isin(y,range(3)).all():
        raise ValueError("Invalid training brightness/labels")
    best = (-1.,0.,1.)
    for lo in np.linspace(.1,.6,51):
        for hi in np.linspace(lo+.02,.9,45):
            acc=float((predict_brightness(x,lo,hi)==y).mean())
            if acc>best[0]:
                best=(acc,float(lo),float(hi))
    return best[1:]


def park_bootstrap(y,pred,parks,*,seed=2027,reps=1000):
    """Descriptive percentile intervals from resampling entire test parks.

    Homes within a park are correlated. With few parks these intervals are
    unstable and not proof of generalization. Undefined dark-recall resamples
    are dropped and counted.
    """
    y,pred,parks=np.asarray(y),np.asarray(pred),np.asarray(parks)
    metrics(y,pred)
    if parks.shape!=y.shape or reps<1 or len(np.unique(parks))<2:
        raise ValueError("Need matching park IDs, at least two parks, positive reps")
    groups=[np.flatnonzero(parks==p) for p in np.unique(parks)]
    rng=np.random.default_rng(seed)
    vals={k:[] for k in ("accuracy","macro_f1","dark_recall")}
    for _ in range(reps):
        idx=np.concatenate([groups[i] for i in rng.integers(0,len(groups),size=len(groups))])
        m=metrics(y[idx],pred[idx])
        for k in vals:
            if m[k] is not None:
                vals[k].append(m[k])
    return {k:{"interval_95":np.quantile(v,[.025,.975]).tolist() if v else None,
               "valid_resamples":len(v),"total_resamples":reps} for k,v in vals.items()}
