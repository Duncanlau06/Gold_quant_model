"""Tests for gold_quant/r3_hmm.py: filtered probabilities use no future data, states
are ordered calm -> risky, and the filter matches hmmlearn where it should."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("hmmlearn")

from gold_quant import r3_hmm as R  # noqa: E402
from gold_quant.validation import purged_walk_forward  # noqa: E402


def _two_regime_series(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    state = np.zeros(n, dtype=int)
    for t in range(1, n):
        state[t] = state[t - 1] if rng.random() < 0.98 else 1 - state[t - 1]
    sd = np.where(state == 1, 3.0, 1.0)
    r = rng.normal(0, sd)
    return np.column_stack([r, np.log(pd.Series(r).rolling(10).std().bfill().to_numpy())]), state


def test_states_sorted_by_variance_and_recovered():
    X, state = _two_regime_series()
    par = R.fit_hmm(X, 2, "O1", seed=1)
    assert par.covars[0, 0, 0] < par.covars[1, 0, 0]
    filt = R.forward_filter(X, par)
    acc = ((filt[:, 1] > 0.5).astype(int) == state).mean()
    assert acc > 0.85


def test_filter_has_no_lookahead():
    X, _ = _two_regime_series(800)
    par = R.fit_hmm(X, 2, "O1", seed=1)
    full = R.forward_filter(X, par)
    for cut in (100, 400, 799):
        part = R.forward_filter(X[: cut + 1], par)
        np.testing.assert_allclose(part, full[: cut + 1], atol=1e-12)


def test_filter_matches_hmmlearn_at_last_step_but_not_smoothed():
    from hmmlearn.hmm import GaussianHMM

    X, _ = _two_regime_series(600)
    par = R.fit_hmm(X, 2, "O1", seed=1)
    m = GaussianHMM(2, "full", init_params="")
    m.startprob_, m.transmat_, m.means_, m.covars_ = par.startprob, par.transmat, par.means, par.covars
    smooth = m.predict_proba(X)
    filt = R.forward_filter(X, par)
    np.testing.assert_allclose(filt[-1], smooth[-1], atol=1e-8)  # identical only at the last day
    np.testing.assert_allclose(R.smoothed_probs(X, par), smooth, atol=1e-6)
    assert np.abs(filt - smooth).mean() > 1e-3  # smoothing uses the future


def test_walk_forward_uses_only_past_observations():
    X, _ = _two_regime_series(1200)
    idx = pd.bdate_range("2010-01-01", periods=len(X))
    obs = pd.DataFrame(X, index=idx, columns=["ret", "log_rv10"])
    feats = pd.DataFrame({"f": np.random.default_rng(2).normal(size=len(X))}, index=idx)
    y = pd.Series((np.random.default_rng(3).random(len(X)) > 0.5).astype(float), index=idx)
    folds = purged_walk_forward(len(X), 10, 600, 100, None, 1)
    a = R.walk_forward_regimes("t", obs, "O1", 2, feats, y, folds, min_obs=500)
    # tamper with every observation after the first test block: earlier output must not change
    cut = folds[0].test[-1]
    obs2 = obs.copy()
    obs2.iloc[cut + 1:] = obs2.iloc[cut + 1:] * 5 + 3
    b = R.walk_forward_regimes("t", obs2, "O1", 2, feats, y, folds, min_obs=500)
    first = idx[folds[0].test]
    pd.testing.assert_frame_equal(a.probs.loc[first], b.probs.loc[first])
    pd.testing.assert_series_equal(a.logit_probs.loc[first], b.logit_probs.loc[first])
