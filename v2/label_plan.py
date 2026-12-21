"""Fixed, private, blinded human-label collection for the Phase 2 benchmark."""
from __future__ import annotations

import numpy as np
import pandas as pd

from v2.evaluation import CLASSES

ROLES = ("train", "development", "calibration", "test")
DEFAULT_TARGETS = dict(zip(ROLES, (160, 80, 100, 160)))
SEED = 2027
LABELS = (*CLASSES, "unclear")


def _ids(s, name):
    if s.isna().any():
        raise ValueError(f"Missing {name}")
    s = s.astype(str)
    if s.str.strip().eq("").any():
        raise ValueError(f"Empty {name}")
    return s


def make_plan(homes, crop_ids, *, seed=SEED, targets=None):
    """Return private manifest and assignment of every eligible park.

    Train sampling balances five brightness ranks to enrich unusual roofs.
    Development, calibration and test samples are uniform within their
    randomly assigned park pools; they are NOT picked by predicted class.
    Roles are determined before labels. This is a single-county experiment.
    """
    targets = DEFAULT_TARGETS.copy() if targets is None else dict(targets)
    if set(targets) != set(ROLES) or any(not isinstance(v, (int,np.integer)) or v <= 0 for v in targets.values()):
        raise ValueError("Provide positive integer targets for all four roles")
    required = {"osm_id","park_id","roof_brightness"}
    if not required <= set(homes.columns):
        raise ValueError(f"Missing fields: {required - set(homes.columns)}")
    f = homes[list(sorted(required))].copy()
    f["osm_id"] = _ids(f.osm_id,"home ID")
    f["park_id"] = _ids(f.park_id,"park ID")
    if not f.osm_id.is_unique:
        raise ValueError("Home IDs must be unique")
    f["roof_brightness"] = pd.to_numeric(f.roof_brightness, errors="coerce")
    f = f[f.osm_id.isin({str(i) for i in crop_ids}) & f.roof_brightness.between(0,1)].sort_values("osm_id").reset_index(drop=True)
    parks = sorted(f.park_id.unique())
    if len(parks) < 8:
        raise ValueError("Need at least eight eligible parks (at least two per role)")
    rng = np.random.default_rng(seed)
    parks = rng.permutation(parks)
    n = len(parks)
    # Roughly 40/20/20/20, reserving at least two parks per held-out role.
    m = max(2, min(round(n*.2),(n-2)//3))
    sizes = [n-3*m, m, m, m]
    split = pd.DataFrame({"park_id":parks,"role":np.repeat(ROLES,sizes)})
    f = f.merge(split,on="park_id",validate="many_to_one")
    selected = []
    for role in ROLES:
        pool = f[f.role.eq(role)].reset_index(drop=True)
        k = min(len(pool),targets[role])
        if role == "train":
            # Rank bins handle identical brightness values without losing rows.
            pool = pool.sort_values(["roof_brightness","osm_id"]).reset_index(drop=True)
            bins = np.array_split(np.arange(len(pool)),5)
            # Round-robin draws across bins up to the target, with no repeats.
            orders = [list(rng.permutation(b)) for b in bins]
            chosen = []
            while len(chosen)<k:
                for batch in orders:
                    if batch and len(chosen)<k:
                        chosen.append(batch.pop())
            taken = pool.iloc[chosen]
        else:
            taken = pool.iloc[rng.choice(len(pool),size=k,replace=False)]
        selected.append(taken[["osm_id","park_id","role"]])
    manifest = pd.concat(selected,ignore_index=True)
    manifest = manifest.iloc[rng.permutation(len(manifest))].reset_index(drop=True)
    manifest.insert(0,"label_token",[f"R{i+1:04d}" for i in range(len(manifest))])
    validate_plan(manifest,split)
    return manifest,split


def validate_plan(manifest, split):
    """Reject modified or malformed assignment tables."""
    if set(manifest.columns)!={"label_token","osm_id","park_id","role"} or set(split.columns)!={"park_id","role"}:
        raise ValueError("Unexpected manifest/assignment columns")
    if manifest.isna().any().any() or split.isna().any().any():
        raise ValueError("Missing plan fields")
    if not manifest.label_token.is_unique or not manifest.osm_id.is_unique or not split.park_id.is_unique:
        raise ValueError("Duplicate token/home/park")
    if set(split.role)!=set(ROLES) or set(manifest.role)!=set(ROLES):
        raise ValueError("Each required role must be present")
    expected = manifest.park_id.map(split.set_index("park_id").role)
    if not expected.eq(manifest.role).all():
        raise ValueError("Manifest disagrees with the park assignment")


def human_rows(manifest, ratings, rater):
    """Join completed blinded labels. Never let an incomplete queue silently pass."""
    cols = {"label_token","rater","roof"}
    if not cols <= set(ratings.columns):
        raise ValueError("Ratings must have label_token, rater, roof")
    mine = ratings.loc[ratings.rater.eq(rater),["label_token","roof"]].copy()
    if not mine.label_token.is_unique:
        raise ValueError("Duplicate ratings for this rater")
    if not set(mine.roof) <= set(LABELS):
        raise ValueError("Invalid roof label")
    if set(mine.label_token)!=set(manifest.label_token):
        raise ValueError("Complete every image (use unclear where necessary) before training")
    return manifest.merge(mine,on="label_token",validate="one_to_one")


def training_rows(human, old_labels, homes, split, *, ai_rater="Claude (AI)"):
    """AI-assisted training only; held-out parks are excluded in their entirety.

    Independent human labels override AI labels, including unclear labels,
    which are excluded rather than overwritten with AI guesses.
    """
    cols = ["osm_id","park_id","role","roof"]
    actual = human.loc[human.role.eq("train"),cols].copy()
    known = homes[["osm_id","park_id"]].merge(split,on="park_id",validate="many_to_one")
    ai = old_labels.loc[old_labels.labeler.eq(ai_rater),["osm_id","roof"]].drop_duplicates("osm_id",keep="last")
    ai = ai.merge(known.loc[known.role.eq("train")],on="osm_id",validate="one_to_one")
    ai = ai[~ai.osm_id.isin(actual.osm_id)]
    out = pd.concat([ai[cols].assign(source="AI"),actual.assign(source="human")],ignore_index=True)
    return out[out.roof.isin(CLASSES)].reset_index(drop=True)
