import numpy as np
import pandas as pd
import pytest

from gold_quant import multi as m
from gold_quant.backtest import run_backtest

CLASSES = {"x": ["A", "B"], "y": ["C"]}


@pytest.fixture(scope="module")
def prices():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2004-01-01", periods=1500)
    p = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0002, [0.01, 0.02, 0.005], (1500, 3)), axis=0)), idx, list("ABC"))
    p.iloc[:300, 1] = np.nan  # B lists later
    return p


@pytest.mark.parametrize("short", [False, True])
def test_weights_ignore_the_future(prices, short):
    def w(p):
        return m.size(p.pct_change(fill_method=None), m.trend(p, short), CLASSES, scale_on_signal=short)

    full = w(prices)
    for cut in (600, 1100):
        pd.testing.assert_frame_equal(w(prices.iloc[:cut]), full.iloc[:cut])


def test_weights_respect_caps_and_listing(prices):
    r = prices.pct_change(fill_method=None)
    w = m.size(r, None, CLASSES)
    assert w.abs().sum(axis=1).max() <= 1 + 1e-9
    assert (w["B"].iloc[: 300 + m.WARMUP] == 0).all() and w["B"].iloc[-1] > 0
    off = m.trend(prices)
    off["A"] = 0.0
    w2 = m.size(r, off, CLASSES)
    assert (w2["A"] == 0).all()
    assert (w2 <= w + 1e-12).all().all()  # switching A off never adds to the others


def test_single_asset_matches_gold_backtest(prices):
    p, rf = prices["A"], pd.Series(0.0001, index=prices.index)
    sig = m.trend(prices[["A"]])
    a = m.run_portfolio(sig, p.pct_change().to_frame(), rf, 2.0, start=p.index[250], every=1)
    b = run_backtest(sig["A"].loc[p.index[249]:], p.pct_change(), rf, 2.0)
    np.testing.assert_allclose(a["ret"].iloc[1:], b["ret"].loc[a.index[1]:], atol=1e-6, rtol=0)  # paying the entry cost shifts drifted weights by ~1e-8


def test_backtest_accounting():
    idx = pd.bdate_range("2020-01-01", periods=4)
    r = pd.DataFrame({"A": [0, 0, 0.10, 0.0], "B": [0, 0, 0.0, -0.05]}, idx, dtype=float)
    rf = pd.Series(0.001, index=idx)
    w = pd.DataFrame({"A": 1.0, "B": -0.5}, idx)
    bt = m.run_portfolio(w, r, rf, 0.0, start=idx[1], every=100, spread=0.252)
    # net 0.5: half in cash; short fee 0.252 / 252 * 0.5
    assert bt["ret"].iloc[0] == pytest.approx(0.5 * 0.001 - 0.0005)
    assert bt["ret"].iloc[1] == pytest.approx(0.1, abs=1e-3)
    held = bt.attrs["held"].iloc[2]
    assert held["A"] == pytest.approx(1.1 / 1.1, abs=2e-3) and held["B"] == pytest.approx(-0.5 / 1.1, abs=2e-3)
    with pytest.raises(ValueError):
        m.run_portfolio(w, r, rf, lag=0)


def test_pooled_forecast_is_point_in_time(prices):
    rf = pd.Series(0.0, index=prices.index)
    full, _ = m.pooled_probs(prices, rf)
    cut, _ = m.pooled_probs(prices.iloc[:1300], rf)
    pd.testing.assert_frame_equal(cut, full.loc[cut.index], check_freq=False)


def test_within_asset_auc_ignores_level_differences():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2010-01-01", periods=2000)
    # Asset A rises more often and always gets a higher forecast: no timing skill at all.
    y = pd.DataFrame({"A": rng.random(2000) < 0.7, "B": rng.random(2000) < 0.3}, idx).astype(float)
    p = pd.DataFrame({"A": 0.7 + 0.01 * rng.random(2000), "B": 0.3 + 0.01 * rng.random(2000)}, idx)
    res = m.mean_within_asset_auc(p, y, n_boot=50)
    assert abs(res["auc"] - 0.5) < 0.03


def test_alpha_recovers_known_value():
    rng = np.random.default_rng(0)
    b = pd.Series(rng.normal(0, 0.01, 5000))
    a = m.alpha(0.5 * b + 0.0004 + rng.normal(0, 0.002, 5000), b)
    assert a["alpha_annual"] == pytest.approx(0.1008, abs=0.02) and a["beta"]["b"] == pytest.approx(0.5, abs=0.02)
    assert a["t"] > 5
