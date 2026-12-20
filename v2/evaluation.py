"""Leakage-resistant park-disjoint model evaluation and uncertainty.

Classes are ordered bright, medium, dark, matching notebooks 2 and 3.
Only use probabilities from a model fitted on the training parks. Keep
calibration and test parks untouched; do not refit before reporting metrics.
"""
from __future__ import annotations

import math
import numpy as np

CLASSES = ("bright", "medium", "dark")
DARK = 2


def split_parks(park_ids, *, seed=42, calibration_fraction=.2, test_fraction=.2):
    """Return indices for train/calibration/test, assigning entire parks.

    Fractions refer to parks, not houses. Inspect class support before training.
    Park IDs must be globally unique (e.g. county + OSM park ID).
    """
    parks = np.asarray(park_ids, dtype=str)
    if parks.ndim != 1 or any(not x.strip() or x.lower() in {"nan", "none"} for x in parks):
        raise ValueError("Each row must have a valid park ID")
    unique = np.unique(parks)
    if len(unique) < 3:
        raise ValueError("At least three distinct parks are required")
    if not (0 < calibration_fraction < 1 and 0 < test_fraction < 1
            and calibration_fraction + test_fraction < 1):
        raise ValueError("Fractions must be positive and sum to less than 1")
    rng = np.random.default_rng(seed)
    unique = rng.permutation(unique)
    n_cal = max(1, round(len(unique) * calibration_fraction))
    n_test = max(1, round(len(unique) * test_fraction))
    if n_cal + n_test >= len(unique):
        raise ValueError("Fractions leave no training parks")
    return {
        "train": np.flatnonzero(np.isin(parks, unique[n_cal+n_test:])),
        "calibration": np.flatnonzero(np.isin(parks, unique[:n_cal])),
        "test": np.flatnonzero(np.isin(parks, unique[n_cal:n_cal+n_test])),
    }


def _probs(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[1] != len(CLASSES):
        raise ValueError("Expected N x 3 probability matrix")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Probabilities must be finite and in [0, 1]")
    if not np.allclose(p.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Each probability row must sum to one")
    return p


def _labels(y, n):
    y = np.asarray(y)
    if y.shape != (n,) or not np.isin(y, range(len(CLASSES))).all():
        raise ValueError("Expected one integer class index per row")
    return y.astype(int)


def conformal_threshold(p_cal, y_cal, alpha=.1):
    """Exact split-conformal order statistic of 1 - true-class probability.

    Returns 1 if not enough calibration observations for the requested level,
    producing the full set rather than overstating certainty. Marginal coverage
    theory assumes exchangeability; spatial clustering/domain shift may break it.
    """
    p = _probs(p_cal)
    y = _labels(y_cal, len(p))
    if not 0 < alpha < 1 or len(p) == 0:
        raise ValueError("Need nonempty calibration and 0 < alpha < 1")
    scores = 1 - p[np.arange(len(p)), y]
    k = math.ceil((len(scores) + 1) * (1-alpha))
    return 1.0 if k > len(scores) else float(np.sort(scores)[k-1])


def prediction_sets(p, threshold):
    """Boolean class sets. An empty or multi-class set requires human review."""
    p = _probs(p)
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0, 1]")
    return (1 - p) <= threshold


def evaluate(p, y, threshold):
    """Report held-out model metrics and actual set coverage, not promises."""
    p = _probs(p)
    y = _labels(y, len(p))
    if not len(y):
        raise ValueError("Test set is empty")
    pred = p.argmax(axis=1)
    sets = prediction_sets(p, threshold)
    sizes = sets.sum(axis=1)
    single = sizes == 1
    dark = y == DARK
    def ratio(num, den):
        return float(num / den) if den else None
    dark_tp = ((pred == DARK) & dark).sum()
    f1 = []
    for c in range(len(CLASSES)):
        tp = ((pred == c) & (y == c)).sum()
        f1.append(ratio(2*tp, (pred == c).sum() + (y == c).sum()))
    covered = sets[np.arange(len(y)), y]
    return {
        "n": len(y), "class_support": {c: int((y == i).sum()) for i,c in enumerate(CLASSES)},
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(np.mean([x or 0 for x in f1])),
        "dark_recall": ratio(dark_tp, dark.sum()),
        "dark_precision": ratio(dark_tp, (pred == DARK).sum()),
        "set_coverage": float(covered.mean()),
        "answered_share": float(single.mean()),
        "review_share": float((~single).mean()),
        "empty_set_share": float((sizes == 0).mean()),
        "accuracy_when_answered": ratio((single & covered).sum(), single.sum()),
        "dark_in_set_recall": ratio((dark & covered).sum(), dark.sum()),
        "dark_roofs_incorrectly_auto_answered": int((dark & single & ~covered).sum()),
    }
