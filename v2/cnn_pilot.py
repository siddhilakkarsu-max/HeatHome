"""Run the predeclared three-CNN AI-label pilot on GPU or CPU.

Requires torch + torchvision, including ImageNet pretrained weights.
Not an independent human-label accuracy experiment.
Usage: python -m v2.cnn_pilot /private/path/to/heathome_output
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from v2.evaluation import CLASSES,conformal_threshold,evaluate
from v2.benchmark import metrics,fit_brightness,predict_brightness,select_candidate,park_bootstrap
from v2.roof_models import CANDIDATES,train_candidate

SEED=2027


def main():
    import torch
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    root=args.directory
    private=root/"private_phase2"
    private.mkdir(exist_ok=True)
    result_path=private/"cnn_ai_label_pilot_aggregate.json"
    if result_path.exists():
        raise FileExistsError("Locked pilot already recorded; do not reroll")
    homes=pd.read_csv(root/"homes_scored_si.csv",dtype={"osm_id":str,"park_id":str})
    labels=pd.read_csv(root/"labels.csv",dtype={"osm_id":str})
    with np.load(root/"crops4.npz",allow_pickle=False) as z:
        pictures=dict(zip(z["ids"].astype(str),z["x"]))
    r=labels.loc[labels.labeler.eq("Claude (AI)"),["osm_id","roof"]].drop_duplicates("osm_id",keep="last")
    r=r[r.roof.isin(CLASSES)].merge(homes[["osm_id","park_id","roof_brightness"]],on="osm_id",validate="one_to_one")
    r=r[r.osm_id.isin(pictures)&pd.to_numeric(r.roof_brightness,errors="coerce").between(0,1)].sort_values("osm_id").reset_index(drop=True)
    if r.park_id.isna().any():
        raise ValueError("Missing park assignment")
    r["y"]=r.roof.map({c:i for i,c in enumerate(CLASSES)})
    fold=np.full(len(r),-1)
    for i,(_,idx) in enumerate(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(r,r.y,r.park_id)):
        fold[idx]=i
    train,dev,cal,test=[r[m].reset_index(drop=True) for m in (fold>=3,fold==2,fold==1,fold==0)]
    groups=[set(f.park_id) for f in (train,dev,cal,test)]
    if any(groups[i]&groups[j] for i in range(4) for j in range(i)):
        raise ValueError("Park leakage")
    for role,f in zip(("train","development","calibration","test"),(train,dev,cal,test)):
        if len(f)<9 or set(f.roof)!=set(CLASSES):
            raise ValueError(f"{role}: insufficient class support")
        print(role,len(f),"homes",f.park_id.nunique(),"parks",f.roof.value_counts().to_dict(),flush=True)
    trained,development={},{}
    for name in CANDIDATES:
        model,predict=train_candidate(name,train,pictures,seed=SEED,epochs=12)
        development[name]=metrics(dev.y.to_numpy(),predict(dev).argmax(1))
        trained[name]=(model,predict)
        print("Development",name,development[name]["accuracy"],development[name]["macro_f1"],development[name]["dark_recall"],flush=True)
    winner=select_candidate(development)
    selected=trained[winner][1]
    q=conformal_threshold(selected(cal),cal.y.to_numpy(),.1)
    p_test=selected(test)
    y=test.y.to_numpy()
    lo,hi=fit_brightness(train.roof_brightness,train.y.to_numpy())
    base=predict_brightness(test.roof_brightness,lo,hi)
    result={"status":"AI-label-only CNN pilot; no independent human accuracy claims",
            "seed":SEED,"device":"cuda" if torch.cuda.is_available() else "cpu",
            "epochs":12,"selected_model":winner,"development":development,
            "baseline":metrics(y,base),"selected_test":metrics(y,p_test.argmax(1)),
            "conformal":evaluate(p_test,y,q),"conformal_threshold":q,
            "park_bootstrap":park_bootstrap(y,p_test.argmax(1),test.park_id,seed=SEED),
            "counts":{k:{"homes":len(f),"parks":int(f.park_id.nunique())}
                      for k,f in zip(("train","development","calibration","test"),(train,dev,cal,test))}}
    with result_path.open("x") as f:
        json.dump(result,f,indent=2)
    # Pilot checkpoint stays private and is intentionally named differently
    # from the main human-reviewed frozen checkpoint.
    torch.save(trained[winner][0].state_dict(),private/"cnn_ai_label_pilot.pt")
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":
    main()
