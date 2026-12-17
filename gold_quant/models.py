"""Model definitions with hyperparameters fixed in advance.

Financial returns have a very low signal-to-noise ratio, and with 10-day labels on
daily data neighbouring samples share 9 of their 10 days, so the *effective* sample
size is roughly n / horizon. Both models are therefore heavily regularised. The
strengths were calibrated on synthetic data only (``scripts/calibrate_regularisation.py``):
with no signal, out-of-sample log loss must be no worse than always predicting the
base rate, while a weak planted signal must still be detected. Real data played no
part in choosing them.

No class re-weighting is applied: it distorts probabilities, and the label (beat
cash or not) is close to balanced.
"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

MODEL_NAMES = ("logit", "xgb")

LOGIT_L2 = 1000.0  # penalty strength (= 1 / C in older scikit-learn)
XGB_PARAMS = dict(
    n_estimators=100,
    learning_rate=0.02,
    max_depth=2,
    min_child_weight=100,  # >= ~400 samples per leaf at p(1-p) ~ 0.25
    reg_lambda=20.0,
    subsample=0.7,
    colsample_bytree=0.7,
)

# scikit-learn 1.10 replaced C with alpha = 1 / C; support both.
_HAS_ALPHA = "alpha" in inspect.signature(LogisticRegression).parameters


def _logistic(strength: float) -> LogisticRegression:
    if _HAS_ALPHA:
        return LogisticRegression(alpha=strength, max_iter=5000)
    return LogisticRegression(C=1.0 / strength, max_iter=5000)


def _clip(x):
    return np.clip(x, -4.0, 4.0)  # winsorise standardised features at 4 sigma


def make_model(name: str, seed: int = 42, n_jobs: int = 1, **overrides):
    """``overrides``: ``l2`` for the logit, any XGBoost parameter for ``xgb``."""
    if name == "logit":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("clip", FunctionTransformer(_clip)),
                ("clf", _logistic(overrides.get("l2", LOGIT_L2))),
            ]
        )
    if name == "xgb":
        params = {**XGB_PARAMS, **overrides}
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=seed,
            n_jobs=n_jobs,
            verbosity=0,
            **params,
        )
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")


def feature_importance(name: str, model, columns: list[str]) -> pd.Series:
    """Standardised coefficients for the logit, normalised gain for XGBoost."""
    if name == "logit":
        clf = model.named_steps["clf"]
        kept = model.named_steps["impute"].get_feature_names_out(columns)
        return pd.Series(clf.coef_[0], index=kept).reindex(columns)
    if name == "xgb":
        gain = model.get_booster().get_score(importance_type="gain")
        s = pd.Series({columns[int(k[1:])] if k.startswith("f") and k[1:].isdigit() else k: v for k, v in gain.items()})
        s = s.reindex(columns).fillna(0.0)
        return s / s.sum() if s.sum() > 0 else s
    raise ValueError(name)
