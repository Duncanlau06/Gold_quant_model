"""Tests for r3_meta: no look-ahead in the meta-labeling walk-forward and sizing rules."""
import numpy as np
import pandas as pd

from gold_quant.r3_meta import expanding_rank, ldp_bet_size, meta_walk_forward, regime_features, sizing
from gold_quant.synthetic import synthetic_dataset


def test_expanding_rank_uses_only_past():
    idx = pd.bdate_range("2020-01-01", periods=400)
    p = pd.Series(np.random.default_rng(0).random(400), index=idx)
    mask = pd.Series(True, index=idx)
    r = expanding_rank(p, mask, min_obs=50)
    assert r.iloc[:50].isna().all()
    i = 300
    expected = (p.iloc[:i] < p.iloc[i]).mean()
    assert abs(r.iloc[i] - expected) < 1e-12
    p2 = p.copy()
    p2.iloc[i + 1 :] = 0.99  # changing the future must not change today's rank
    assert expanding_rank(p2, mask, min_obs=50).iloc[: i + 1].equals(r.iloc[: i + 1])


def test_sizing_flat_when_primary_flat_and_ldp_range():
    idx = pd.bdate_range("2020-01-01", periods=5)
    p = pd.Series([0.3, 0.5, 0.6, 0.9, np.nan], index=idx)
    prim = pd.Series([1, 1, 0, 1, 0], index=idx, dtype=float)
    out = sizing("L", p, pd.Series(0.5, index=idx), prim)
    assert out.iloc[0] == 0 and out.iloc[1] == 0 and out.iloc[2] == 0 and 0 < out.iloc[3] < 1 and np.isnan(out.iloc[4])
    assert (ldp_bet_size(p).dropna() >= 0).all()


def test_meta_walk_forward_is_point_in_time():
    ds = synthetic_dataset(end="2011-12-31", seed=1)
    X = regime_features(ds).dropna(axis=1, how="all").iloc[260:]
    label = (ds.gld.pct_change().shift(-5) > 0).astype(float).reindex(X.index)
    label.iloc[-5:] = np.nan
    prim = (np.arange(len(X)) % 3 != 0).astype(float)
    prim = pd.Series(prim, index=X.index)
    kw = dict(models=("logit",), horizon=5, min_train=300, refit_every=50)
    p_full, _, _ = meta_walk_forward(X, label, prim, **kw)
    cut = 700
    p_cut, _, _ = meta_walk_forward(X.iloc[:cut], label.iloc[:cut].where(np.arange(cut) < cut - 5), prim.iloc[:cut], **kw)
    a, b = p_full["logit"].iloc[:cut].dropna(), p_cut["logit"].dropna()
    pd.testing.assert_series_equal(a.loc[b.index], b, check_names=False)
