"""End-to-end behaviour on synthetic data with and without a planted signal."""
import pandas as pd
import pytest

from gold_quant.config import Config
from gold_quant.evaluation import classification_report
from gold_quant.pipeline import evaluate, run_experiment
from gold_quant.synthetic import synthetic_dataset


def _auc(signal, seed):
    ds = synthetic_dataset(signal=signal, seed=seed)
    res = run_experiment(ds, Config(refit_every=63, models=("logit",)))
    rep = classification_report(res.probs["logit"], res.labels["label"], res.labels["fwd_excess"], res.base_rate)
    return res, rep


def test_finds_planted_signal():
    _, rep = _auc(signal=1.0, seed=11)
    assert rep["auc"] > 0.57
    assert rep["log_loss_skill"] > 0


def test_no_signal_no_skill():
    res, rep = _auc(signal=0.0, seed=12)
    assert abs(rep["auc"] - 0.5) < 0.05
    # Regularisation keeps noise-fitting in check: with the original, weaker settings the
    # skill on null data averaged about -0.05 (see scripts/calibrate_regularisation.py).
    assert rep["log_loss_skill"] > -0.025
    # nothing is predicted before the first model exists
    first = res.folds[0].refit
    assert res.probs["logit"].iloc[:first].isna().all()
    assert res.probs["logit"].iloc[first:].notna().all()


def test_evaluate_compares_on_identical_days():
    ds = synthetic_dataset(signal=0.5, seed=13, end="2012-12-31")
    res = run_experiment(ds, Config(refit_every=63))
    ev = evaluate(res, ds)
    spans = {(v.index[0], v.index[-1], len(v)) for v in ev["backtests"].values()}
    assert len(spans) == 1
    assert {"logit", "xgb", "ensemble", "trend_200d", "buy_and_hold"} <= set(ev["performance"].index)
    assert isinstance(ev["forecasts"], pd.DataFrame)
