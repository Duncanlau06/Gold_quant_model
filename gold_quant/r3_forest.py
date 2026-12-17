"""Round 3 (r3_forest): bagged trees with large leaves and label-overlap-aware subsampling."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from .models import make_model
from .validation import purged_walk_forward

# Pre-registered configs (fixed a priori). max_samples=0.1 ~ 1/horizon of rows per tree.
CONFIGS = {
    "rf_leaf200": dict(kind="rf", min_samples_leaf=200, max_samples=0.1),
    "rf_leaf400": dict(kind="rf", min_samples_leaf=400, max_samples=0.1),
    "et_leaf200": dict(kind="et", min_samples_leaf=200, max_samples=0.1),
    "et_leaf400": dict(kind="et", min_samples_leaf=400, max_samples=0.1),
}
# Round-3b variants, added AFTER seeing that the pre-registered leaf sizes collapsed the trees to
# near-stumps (always-long signal). Literature-inspired, counted in the trial total.
CONFIGS_LIT = {
    "rf_sadorsky_leaf5": dict(kind="rf", min_samples_leaf=5, max_samples=None),  # Sadorsky 2021-style default RF
    "rf_leaf20_ms10": dict(kind="rf", min_samples_leaf=20, max_samples=0.1),  # leaf scaled to subsample
    "et_leaf20_ms10": dict(kind="et", min_samples_leaf=20, max_samples=0.1),
}
N_EST = 200


def make_forest(kind, min_samples_leaf, max_samples, seed=42):
    cls = RandomForestClassifier if kind == "rf" else ExtraTreesClassifier
    # max_samples=0.1 with min_samples_leaf=200 needs >=~4000 rows; for smaller windows
    # a leaf can't hold 200 of the 10% subsample, so trees are simply stumps (root only):
    # the leaf size is therefore expressed relative to the subsample below.
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", cls(n_estimators=N_EST, max_features="sqrt", min_samples_leaf=min_samples_leaf,
                    bootstrap=True, max_samples=max_samples, n_jobs=1, random_state=seed)),
    ])


def walk_forward_forest(X, y, cfgs=CONFIGS, horizon=10, min_train=756, refit_every=21,
                        embargo=1, seed=42, perm_every=4, perm_config="rf_leaf200"):
    folds = purged_walk_forward(len(X), horizon, min_train, refit_every, None, embargo)
    probs = {m: np.full(len(X), np.nan) for m in ["logit", *cfgs]}
    base = np.full(len(X), np.nan)
    perm, impur = {}, {}
    for i, fold in enumerate(folds):
        ytr = y.iloc[fold.train]
        ok = ytr.notna().to_numpy()
        Xtr, ytr = X.iloc[fold.train][ok], ytr[ok].astype(int)
        if ytr.nunique() < 2:
            continue
        Xte = X.iloc[fold.test]
        base[fold.test] = ytr.mean()
        lg = make_model("logit").fit(Xtr, ytr)
        probs["logit"][fold.test] = lg.predict_proba(Xte)[:, 1]
        for name, c in cfgs.items():
            model = make_forest(c["kind"], c["min_samples_leaf"], c["max_samples"], seed)
            model.fit(Xtr, ytr)
            probs[name][fold.test] = model.predict_proba(Xte)[:, 1]
            if name == perm_config:
                impur[X.index[fold.refit]] = pd.Series(model.named_steps["clf"].feature_importances_, index=X.columns)
                if i % perm_every == 0:
                    # Diagnostic only (never feeds predictions): permutation importance on the
                    # last 252 *training* rows' labels are realised, so use the most recent
                    # 504 training rows as a pseudo-holdout? They are in-sample for the bagged
                    # model, so use the test fold's realised-by-then rows instead is look-ahead.
                    # We use in-sample training rows (honest about being in-sample).
                    sub = slice(-504, None)
                    r = permutation_importance(model, Xtr.iloc[sub], ytr.iloc[sub], n_repeats=3,
                                               random_state=seed, scoring="roc_auc", n_jobs=1)
                    perm[X.index[fold.refit]] = pd.Series(r.importances_mean, index=X.columns)
    probs = pd.DataFrame(probs, index=X.index)
    return probs, pd.Series(base, index=X.index, name="base_rate"), pd.DataFrame(perm).T, pd.DataFrame(impur).T, folds
