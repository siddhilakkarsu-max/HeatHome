"""Report agreement with an independently selected rater, using private labels.csv.

Outputs aggregate metrics only. Do not publish raw label files or identifiers.
Usage: python -m v2.label_audit /private/labels.csv --rater "Siddhi"
"""
from __future__ import annotations
import argparse
import json
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from v2.evaluation import CLASSES


def audit(labels, reference, rater):
    if reference == rater:
        raise ValueError("Choose two different raters")
    needed = {"osm_id", "roof", "labeler"}
    if not needed <= set(labels.columns):
        raise ValueError(f"Label file must contain {sorted(needed)}")
    frame = labels.loc[labels.labeler.isin([reference, rater]), list(needed)].copy()
    if frame.osm_id.isna().any() or frame.roof.isna().any():
        raise ValueError("Missing ID or roof label")
    valid = {*CLASSES, "unclear"}
    if not set(frame.roof) <= valid:
        raise ValueError("Unexpected roof category")
    frame = frame.drop_duplicates(["osm_id", "labeler"], keep="last")
    p = frame.pivot(index="osm_id", columns="labeler", values="roof")
    if rater not in p or reference not in p:
        raise ValueError("Both labelers must exist in labels.csv")
    shared = p[[reference, rater]].dropna()
    usable = shared[shared[reference].isin(CLASSES) & shared[rater].isin(CLASSES)]
    if usable.empty:
        raise ValueError("No shared non-unclear ratings")
    matrix = confusion_matrix(usable[reference],usable[rater],labels=CLASSES)
    agree = float((usable[reference] == usable[rater]).mean())
    # Kappa is undefined if both raters put every item into the same class.
    expected = float((matrix.sum(0)*matrix.sum(1)).sum() / len(usable)**2)
    kappa = None if expected == 1 else float(cohen_kappa_score(usable[reference],usable[rater],labels=CLASSES))
    return {"shared_labels": len(shared), "usable_labels": len(usable),
            "excluded_unclear": len(shared)-len(usable), "agreement": agree,
            "cohens_kappa": kappa, "classes": list(CLASSES), "confusion_matrix": matrix.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels")
    parser.add_argument("--reference", default="Claude (AI)")
    parser.add_argument("--rater", required=True)
    a = parser.parse_args()
    print(json.dumps(audit(pd.read_csv(a.labels, dtype={"osm_id": str}),a.reference,a.rater),indent=2))


if __name__ == "__main__":
    main()
