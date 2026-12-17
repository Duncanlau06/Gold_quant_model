"""Round 3 (kernel / nearest-neighbour): models and a walk-forward loop copied from
pipeline.walk_forward_predict with the model factory swapped. All scalers / PCA live
inside the per-fold pipeline, so they are fit on the training window only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from .models import _clip, make_model
from .validation import purged_walk_forward


class CalibratedSVC(BaseEstimator, ClassifierMixin):
    """RBF SVC fit on the first 80% of the (time-ordered) training window; Platt scaling
    fit on the last 20%. Training is subsampled by `stride` for speed."""

    def __init__(self, C=0.1, gamma="scale", stride=2, seed=0):
        self.C, self.gamma, self.stride, self.seed = C, gamma, stride, seed

    def fit(self, X, y):
        y = np.asarray(y)
        n = len(y)
        cut = int(n * 0.8)
        # leave a 10-day gap between the SVC fit block and the calibration block
        fit_idx = np.arange(0, max(cut - 10, 1), self.stride)
        self.svc_ = SVC(C=self.C, gamma=self.gamma, kernel="rbf").fit(X[fit_idx], y[fit_idx])
        d = self.svc_.decision_function(X[cut:]).reshape(-1, 1)
        self.platt_ = LogisticRegression(C=1.0).fit(d, y[cut:])
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return self.platt_.predict_proba(self.svc_.decision_function(X).reshape(-1, 1))


def _pre():
    return [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("clip", FunctionTransformer(_clip))]


def make_r3_model(name: str, seed: int = 42):
    if name == "logit":
        return make_model("logit")
    if name in ("nys_a_std", "nys_b_std"):  # post-hoc fix: standardise kernel features before the logit
        return _nys({"nys_a_std": 0.5, "nys_b_std": 0.1}[name], seed, standardise=True)
    if name.startswith("nys"):  # nys_g{gamma-mult}: Nystroem RBF + strongly regularised logit
        mult = {"nys_a": 0.5, "nys_b": 0.1}[name]
        return _nys(mult, seed)
    if name == "svc_rbf":
        return Pipeline(_pre() + [("clf", CalibratedSVC(C=0.1, gamma="scale", stride=2, seed=seed))])
    if name == "knn300":
        return Pipeline(_pre() + [("clf", KNeighborsClassifier(300))])
    if name == "knn500":
        return Pipeline(_pre() + [("clf", KNeighborsClassifier(500))])
    if name == "pca5_knn300":
        return Pipeline(_pre() + [("pca", PCA(5)), ("clf", KNeighborsClassifier(300))])
    if name == "pca5_knn500":
        return Pipeline(_pre() + [("pca", PCA(5)), ("clf", KNeighborsClassifier(500))])
    if name == "knn50":  # literature variant: small k (nearest-neighbour forecasting)
        return Pipeline(_pre() + [("clf", KNeighborsClassifier(50))])
    if name == "pca5_knn50":
        return Pipeline(_pre() + [("pca", PCA(5)), ("clf", KNeighborsClassifier(50))])
    if name == "svc_rbf_C1":  # literature variant: larger C as in Huang et al. grid
        return Pipeline(_pre() + [("clf", CalibratedSVC(C=1.0, gamma="scale", stride=2, seed=seed))])
    if name == "gnb":
        return Pipeline(_pre() + [("clf", GaussianNB())])
    if name == "lda":
        return Pipeline(_pre() + [("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))])
    raise ValueError(name)


def _nys(mult, seed, standardise=False):
    class _G(Nystroem):  # gamma = mult / n_features, set at fit time
        def fit(self, X, y=None):
            self.gamma = mult / X.shape[1]
            return super().fit(X, y)
    # Without standardising, the kernel features are tiny (values in 0..1, mostly near 0), so
    # C=1e-3 shrinks every coefficient to ~0 and the model predicts the base rate (always long).
    steps = [("map", _G(n_components=100, random_state=seed))]
    if standardise:
        steps.append(("scale_k", StandardScaler()))
    return Pipeline(_pre() + steps + [("clf", LogisticRegression(C=1e-3, max_iter=5000))])


MODELS = ["logit", "nys_a", "nys_b", "svc_rbf", "knn300", "knn500", "pca5_knn300", "pca5_knn500", "gnb", "lda"]


def walk_forward_r3(X, y, models, horizon=10, min_train=756, refit_every=21, embargo=1, seed=42):
    folds = purged_walk_forward(len(X), horizon, min_train, refit_every, None, embargo)
    probs = {m: np.full(len(X), np.nan) for m in models}
    base = np.full(len(X), np.nan)
    for fold in folds:
        ytr = y.iloc[fold.train]
        ok = ytr.notna().to_numpy()
        Xtr, ytr = X.iloc[fold.train][ok], ytr[ok].astype(int)
        if ytr.nunique() < 2:
            continue
        Xte = X.iloc[fold.test]
        base[fold.test] = ytr.mean()
        for m in models:
            model = make_r3_model(m, seed)
            model.fit(Xtr.to_numpy(), ytr.to_numpy())
            probs[m][fold.test] = model.predict_proba(Xte.to_numpy())[:, 1]
    return pd.DataFrame(probs, index=X.index), pd.Series(base, index=X.index, name="base_rate"), folds

LIT_MODELS = ["logit", "knn50", "pca5_knn50", "svc_rbf_C1"]
