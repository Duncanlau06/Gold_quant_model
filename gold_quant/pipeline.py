"""End-to-end experiment: features -> purged walk-forward predictions -> backtest."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .backtest import buy_and_hold, performance, run_backtest, signal_from_probs, trend_signal
from .config import Config
from .data import Dataset
from .evaluation import classification_report
from .features import make_features, make_labels, modelling_frame
from .models import feature_importance, make_model
from .validation import Fold, purged_walk_forward

log = logging.getLogger(__name__)


@dataclass
class ExperimentResult:
    config: Config
    X: pd.DataFrame
    labels: pd.DataFrame
    probs: pd.DataFrame  # out-of-sample P(GLD beats cash), one column per model + "ensemble"
    base_rate: pd.Series  # share of positive labels in the training window behind each prediction
    importances: dict[str, pd.DataFrame]  # refit date x feature, per model
    folds: list[Fold]
    dropped_features: list[str] = field(default_factory=list)


def walk_forward_predict(
    X: pd.DataFrame,
    y: pd.Series,
    models=("logit", "xgb"),
    horizon: int = 10,
    min_train: int = 756,
    refit_every: int = 21,
    max_train: int | None = None,
    embargo: int = 1,
    seed: int = 42,
    n_jobs: int = 1,
    model_params: dict | None = None,
):
    """``model_params`` maps a model name to overrides passed to ``make_model``."""
    model_params = model_params or {}
    folds = purged_walk_forward(len(X), horizon, min_train, refit_every, max_train, embargo)
    probs = {m: np.full(len(X), np.nan) for m in models}
    base = np.full(len(X), np.nan)
    imps = {m: {} for m in models}
    cols = list(X.columns)
    for fold in folds:
        ytr = y.iloc[fold.train]
        ok = ytr.notna().to_numpy()
        Xtr, ytr = X.iloc[fold.train][ok], ytr[ok].astype(int)
        if ytr.nunique() < 2:
            continue
        Xte = X.iloc[fold.test]
        base[fold.test] = ytr.mean()
        for m in models:
            model = make_model(m, seed=seed, n_jobs=n_jobs, **model_params.get(m, {}))
            model.fit(Xtr, ytr)
            probs[m][fold.test] = model.predict_proba(Xte)[:, 1]
            imps[m][X.index[fold.refit]] = feature_importance(m, model, cols)
    probs = pd.DataFrame(probs, index=X.index)
    if len(models) > 1:
        probs["ensemble"] = probs[list(models)].mean(axis=1)
    importances = {m: pd.DataFrame(v).T for m, v in imps.items()}
    return probs, pd.Series(base, index=X.index, name="base_rate"), importances, folds


def run_experiment(ds: Dataset, cfg: Config = Config(), model_params: dict | None = None) -> ExperimentResult:
    feats = make_features(ds, cross_asset_lag=cfg.cross_asset_lag)
    labels = make_labels(ds.gld, ds.rf, cfg.horizon)
    X, lab, dropped = modelling_frame(feats, labels)
    if dropped:
        log.warning("Dropped features that start too late: %s", dropped)
    probs, base, imps, folds = walk_forward_predict(
        X,
        lab["label"],
        models=cfg.models,
        horizon=cfg.horizon,
        min_train=cfg.min_train,
        refit_every=cfg.refit_every,
        max_train=cfg.max_train,
        embargo=cfg.embargo,
        seed=cfg.seed,
        n_jobs=cfg.n_jobs,
        model_params=model_params,
    )
    return ExperimentResult(cfg, X, lab, probs, base, imps, folds, dropped)


def evaluate(
    res: ExperimentResult,
    ds: Dataset,
    cost_bps: float | None = None,
    threshold: float | pd.Series | None = None,
    execution_lag: int | None = None,
) -> dict:
    """Forecast skill and backtests of every model and of the benchmarks, all on the
    same out-of-sample days. Arguments left as None take the experiment's config;
    ``threshold`` may be a series (e.g. ``res.base_rate``)."""
    cfg = res.config
    cost = cfg.cost_bps if cost_bps is None else cost_bps
    thr = cfg.threshold if threshold is None else threshold
    lag = cfg.execution_lag if execution_lag is None else execution_lag
    asset_ret = ds.gld.pct_change()
    oos = res.probs.dropna(how="all")

    forecasts, backtests = {}, {}
    for m in oos.columns:
        forecasts[m] = classification_report(oos[m], res.labels["label"], res.labels["fwd_excess"], res.base_rate)
        sig = signal_from_probs(oos[m], thr)
        backtests[m] = run_backtest(sig, asset_ret, ds.rf, cost, lag)

    start = min(bt.index[0] for bt in backtests.values())
    end = min(bt.index[-1] for bt in backtests.values())
    trend = trend_signal(ds.gld).loc[oos.index[0] :]
    backtests["trend_200d"] = run_backtest(trend, asset_ret, ds.rf, cost, lag)
    backtests["buy_and_hold"] = buy_and_hold(asset_ret, ds.rf)
    backtests = {k: v.loc[start:end] for k, v in backtests.items()}
    perf = pd.DataFrame({k: performance(v) for k, v in backtests.items()}).T
    return {"forecasts": pd.DataFrame(forecasts).T, "performance": perf, "backtests": backtests}
