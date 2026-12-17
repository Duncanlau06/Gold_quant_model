"""Round 3 (sparse): L1 / elastic-net logistic models, nested-CV regularisation,
feature-selection stability, long horizons. All fitting uses training windows only."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .models import _clip, make_model
from .validation import purged_walk_forward

C_FIXED_L1 = 0.005  # a priori: strong (roughly 5-10 of ~30 features survive at n_eff~400)
C_FIXED_EN = 0.01
EN_RATIO = 0.5
C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1)


def _pipe(penalty: str, C: float, l1_ratio: float | None = None, seed=42):
    kw = dict(solver="saga", C=C, max_iter=3000, tol=1e-3, random_state=seed)
    if penalty == "l1":
        clf = LogisticRegression(l1_ratio=1.0, **kw) if _new_sk() else LogisticRegression(penalty="l1", **kw)
    else:
        clf = LogisticRegression(l1_ratio=l1_ratio, **kw) if _new_sk() else LogisticRegression(penalty="elasticnet", l1_ratio=l1_ratio, **kw)
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                     ("clip", FunctionTransformer(_clip)), ("clf", clf)])


def _new_sk() -> bool:
    import inspect
    return "alpha" in inspect.signature(LogisticRegression).parameters


def _nested_C(X, y, horizon, penalty, l1_ratio, seed, n_splits=4):
    """Pick C by expanding-window CV with a purge gap of `horizon`, inside the training window."""
    n = len(X)
    cuts = np.linspace(n * 0.4, n, n_splits + 1).astype(int)
    scores = {c: [] for c in C_GRID}
    for a, b in zip(cuts[:-1], cuts[1:]):
        tr, te = np.arange(0, a - horizon), np.arange(a, b)
        if len(tr) < 200 or y.iloc[tr].nunique() < 2:
            continue
        for c in C_GRID:
            m = _pipe(penalty, c, l1_ratio, seed).fit(X.iloc[tr], y.iloc[tr])
            scores[c].append(log_loss(y.iloc[te], m.predict_proba(X.iloc[te])[:, 1], labels=[0, 1]))
    mean = {c: np.mean(v) for c, v in scores.items() if v}
    return min(mean, key=mean.get) if mean else C_FIXED_L1


def walk_forward_sparse(X, y, horizon, kinds=("logit_l2", "l1", "enet", "l1_cv"), min_train=756,
                        refit_every=21, embargo=1, seed=42):
    folds = purged_walk_forward(len(X), horizon, min_train, refit_every, None, embargo)
    probs = {k: np.full(len(X), np.nan) for k in kinds}
    base = np.full(len(X), np.nan)
    sel = {k: {} for k in kinds}
    chosenC = {}
    cols = list(X.columns)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for f in folds:
            ytr = y.iloc[f.train]
            ok = ytr.notna().to_numpy()
            Xtr, ytr = X.iloc[f.train][ok], ytr[ok].astype(int)
            if ytr.nunique() < 2:
                continue
            Xte = X.iloc[f.test]
            base[f.test] = ytr.mean()
            for k in kinds:
                if k == "logit_l2":
                    m = make_model("logit", seed=seed)
                elif k == "l1":
                    m = _pipe("l1", C_FIXED_L1, seed=seed)
                elif k == "enet":
                    m = _pipe("enet", C_FIXED_EN, EN_RATIO, seed)
                else:
                    c = _nested_C(Xtr.reset_index(drop=True), ytr.reset_index(drop=True), horizon, "l1", None, seed)
                    chosenC[X.index[f.refit]] = c
                    m = _pipe("l1", c, seed=seed)
                m.fit(Xtr, ytr)
                probs[k][f.test] = m.predict_proba(Xte)[:, 1]
                coef = pd.Series(m.named_steps["clf"].coef_[0], index=m.named_steps["impute"].get_feature_names_out(cols)).reindex(cols)
                sel[k][X.index[f.refit]] = coef
    probs = pd.DataFrame(probs, index=X.index)
    return probs, pd.Series(base, index=X.index), {k: pd.DataFrame(v).T for k, v in sel.items()}, pd.Series(chosenC)
