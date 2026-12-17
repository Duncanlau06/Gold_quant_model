"""Round 3 (r3_gbm): LightGBM and CatBoost, heavily regularised, same purged walk-forward."""
from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

from .config import Config
from .features import make_features, make_labels, modelling_frame
from .models import make_model
from .validation import purged_walk_forward

# economically justified signs (others unconstrained = 0)
MONO = {"real10": -1, "real10_chg_21": -1, "dxy_ret_21": -1, "dxy_dist_ma200": -1,
        "gld_ret_63": 1, "gld_ret_252": 1, "gld_dist_ma200": 1, "bei10_chg_21": 1}

_LGB = dict(n_estimators=100, learning_rate=0.02, num_leaves=4, max_depth=2, min_child_samples=200,
            reg_lambda=20.0, subsample=0.7, subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_jobs=1)

CONFIGS = {  # fixed a priori
    "lgb_base": ("lgb", dict()),
    "lgb_extra": ("lgb", dict(extra_trees=True, num_leaves=6, max_depth=3, min_child_samples=300, n_estimators=150)),
    "lgb_mono": ("lgb", dict(mono=True)),
    "cat_ordered": ("cat", dict(boosting_type="Ordered")),
    "cat_plain": ("cat", dict(boosting_type="Plain")),
}
# Literature-inspired (Gu-Kelly-Xiu: shallow trees, strong shrinkage), pre-registered AFTER the main run was launched
LIT_CONFIGS = {
    "lgb_stumps": ("lgb", dict(num_leaves=2, max_depth=1, n_estimators=200, min_child_samples=300)),
    "cat_depth2": ("cat", dict(boosting_type="Ordered", depth=2)),
}
CONFIGS.update(LIT_CONFIGS)


def make_gbm(name: str, columns, seed=42):
    kind, ov = CONFIGS[name]
    ov = dict(ov)
    if kind == "lgb":
        mono = ov.pop("mono", False)
        p = {**_LGB, **ov}
        if mono:
            p["monotone_constraints"] = [MONO.get(c, 0) for c in columns]
        return LGBMClassifier(random_state=seed, **p)
    ov.setdefault("depth", 3)
    return CatBoostClassifier(iterations=150, learning_rate=0.03, l2_leaf_reg=30, rsm=0.7,
                              random_seed=seed, thread_count=1, verbose=0, allow_writing_files=False, **ov)


def walk_forward(X, y, names, horizon=10, min_train=756, refit_every=21, embargo=1, seed=42):
    folds = purged_walk_forward(len(X), horizon, min_train, refit_every, None, embargo)
    allm = ["logit", "xgb", *names]
    probs = {m: np.full(len(X), np.nan) for m in allm}
    base = np.full(len(X), np.nan)
    for fold in folds:
        ytr = y.iloc[fold.train]
        ok = ytr.notna().to_numpy()
        Xtr, ytr = X.iloc[fold.train][ok], ytr[ok].astype(int)
        if ytr.nunique() < 2:
            continue
        Xte = X.iloc[fold.test]
        base[fold.test] = ytr.mean()
        for m in allm:
            model = make_model(m, seed=seed) if m in ("logit", "xgb") else make_gbm(m, X.columns, seed)
            model.fit(Xtr, ytr)
            probs[m][fold.test] = model.predict_proba(Xte)[:, 1]
    df = pd.DataFrame(probs, index=X.index)
    return df, pd.Series(base, index=X.index, name="base_rate"), folds


def build(ds, cfg=Config()):
    feats = make_features(ds, cross_asset_lag=cfg.cross_asset_lag)
    labels = make_labels(ds.gld, ds.rf, cfg.horizon)
    X, lab, _ = modelling_frame(feats, labels)
    return X, lab
