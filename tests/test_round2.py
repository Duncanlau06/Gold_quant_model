"""Tests for the round-2 additions: volatility forecasts, execution and weighting."""
import numpy as np
import pandas as pd
import pytest

from gold_quant.backtest import rebalance, run_backtest, run_backtest_open
from gold_quant.data import research_end
from gold_quant.pipeline import recency_weights
from gold_quant.risk import (
    daily_variance,
    diebold_mariano,
    ewma_variance,
    forward_variance,
    har_design,
    qlike,
    walk_forward_har,
)


@pytest.fixture
def ohlc():
    """GARCH-like prices (volatility clusters) with an open, high and low each day."""
    rng = np.random.default_rng(0)
    n = 1500
    idx = pd.bdate_range("2010-01-01", periods=n)
    var = np.empty(n)
    r = np.empty(n)
    var[0] = 1e-4
    for t in range(n):
        if t:
            var[t] = 2e-6 + 0.08 * r[t - 1] ** 2 + 0.9 * var[t - 1]
        r[t] = np.sqrt(var[t]) * rng.standard_normal()
    close = 100 * np.exp(np.cumsum(r))
    open_ = close * np.exp(-0.5 * r + 0.002 * rng.standard_normal(n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, np.sqrt(var) / 2)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, np.sqrt(var) / 2)))
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close}, index=idx)


def test_forward_variance_looks_strictly_ahead():
    r = pd.Series([0.0, 0.1, 0.2, 0.3, 0.4], index=pd.bdate_range("2020-01-01", periods=5))
    fv = forward_variance(r, horizon=2)
    assert fv.iloc[0] == pytest.approx((0.1**2 + 0.2**2) / 2)  # days 1 and 2, not day 0
    assert fv.iloc[-2:].isna().all()


def test_har_forecasts_do_not_change_when_the_future_changes(ohlc):
    ret = np.log(ohlc["Close"]).diff()
    X = har_design(daily_variance(ohlc))
    full = walk_forward_har(X, forward_variance(ret, 21), min_train=400)
    cut = ohlc.index[1100]
    altered = ohlc.copy()
    altered.loc[altered.index > cut, ["Open", "High", "Low", "Close"]] *= np.linspace(1, 3, (altered.index > cut).sum())[:, None]
    ret2 = np.log(altered["Close"]).diff()
    part = walk_forward_har(har_design(daily_variance(altered)), forward_variance(ret2, 21), min_train=400)
    both = pd.concat([full, part], axis=1).loc[:cut].dropna()
    assert len(both) > 100
    np.testing.assert_allclose(both.iloc[:, 0], both.iloc[:, 1])


def test_har_beats_a_flat_forecast_when_volatility_clusters(ohlc):
    ret = np.log(ohlc["Close"]).diff()
    target = forward_variance(ret, 21)
    har = walk_forward_har(har_design(daily_variance(ohlc)), target, min_train=400)
    flat = pd.Series((ret**2).mean(), index=har.index)
    df = pd.concat({"y": target, "har": har, "flat": flat}, axis=1).dropna()
    assert qlike(df["y"], df["har"]).mean() < qlike(df["y"], df["flat"]).mean()


def test_qlike_and_diebold_mariano():
    y = pd.Series([1.0, 2.0, 3.0])
    assert qlike(y, y).abs().max() < 1e-12
    rng = np.random.default_rng(1)
    good = pd.Series(rng.random(500) * 0.1)
    bad = good + 0.5
    dm = diebold_mariano(good, bad, lags=5)
    assert dm["mean_diff"] < 0 and dm["p_value"] < 0.01


def test_ewma_uses_only_past_returns():
    r = pd.Series(np.zeros(50), index=pd.bdate_range("2020-01-01", periods=50))
    r.iloc[30] = 0.05
    v = ewma_variance(r)
    assert v.iloc[29] == 0 and v.iloc[30] > 0


def test_open_execution_splits_overnight_and_session():
    idx = pd.bdate_range("2020-01-01", periods=4)
    close = pd.Series([100.0, 110.0, 121.0, 121.0], index=idx)
    open_ = pd.Series([100.0, 105.0, 115.5, 121.0], index=idx)
    rf = pd.Series(0.0, index=idx)
    sig = pd.Series([1.0, 1.0, 1.0, 1.0], index=idx)  # buy at the close of day 0
    bt = run_backtest_open(sig, open_, close, rf, cost_bps=0)
    # day 1: entered at the open, so the overnight gap 100 -> 105 is missed
    assert bt["ret"].iloc[0] == pytest.approx(110 / 105 - 1)
    # day 2: held overnight and through the session = close-to-close return
    assert bt["ret"].iloc[1] == pytest.approx(121 / 110 - 1)
    close_exec = run_backtest(sig, close.pct_change(), rf, cost_bps=0)
    assert close_exec["ret"].iloc[0] == pytest.approx(0.10)  # close execution earns the gap


def test_rebalance_holds_positions_between_dates():
    idx = pd.bdate_range("2020-01-01", periods=7)
    sig = pd.Series([np.nan, 1, 0, 1, 0, 1, 0], index=idx, dtype=float)
    out = rebalance(sig, 3)
    assert np.isnan(out.iloc[0])
    assert out.iloc[1:].tolist() == [1, 1, 1, 0, 0, 0]


def test_recency_weights():
    w = recency_weights(np.arange(100), halflife=50)
    assert w.mean() == pytest.approx(1.0)
    assert w[-1] / w[49] == pytest.approx(2.0, rel=0.03)
    assert recency_weights(np.arange(10), None) is None


def test_holdout_is_cut_off_by_default():
    assert research_end(None) == "2026-12-31"
    assert research_end("2030-01-01") == "2026-12-31"
    assert research_end("2020-01-01") == "2020-01-01"
    assert research_end(None, include_holdout=True) is None


def test_cot_features_use_only_published_reports():
    from gold_quant.data import cot_available, cot_features

    weeks = pd.date_range("2010-01-05", periods=400, freq="7D")  # Tuesdays
    rng = np.random.default_rng(0)
    cot = pd.DataFrame({"oi": 1000.0, "mm_long": rng.uniform(300, 600, 400), "mm_short": 200.0,
                        "pm_long": 100.0, "pm_short": rng.uniform(200, 500, 400)}, index=weeks)
    cal = pd.bdate_range("2010-01-01", weeks[-1] + pd.Timedelta(days=30))
    base = cot_features(cot, cal)
    # a report is first used a week after its reference date, never earlier
    assert base.loc[: weeks[0] + pd.Timedelta(days=6)].isna().all().all()
    # changing a report leaves every day before its availability unchanged
    k = 300
    bumped = cot.copy()
    bumped.iloc[k, bumped.columns.get_loc("mm_long")] += 500
    alt = cot_features(bumped, cal)
    cut = weeks[k] + pd.Timedelta(days=7)
    pd.testing.assert_frame_equal(base.loc[: cut - pd.Timedelta(days=1)], alt.loc[: cut - pd.Timedelta(days=1)])
    assert not base.loc[cut].equals(alt.loc[cut])
    # shutdown-delayed reports wait for the backlog date
    av = cot_available(pd.DatetimeIndex(["2019-01-08", "2019-04-02"]))
    assert av[0] == pd.Timestamp("2019-03-15") and av[1] == pd.Timestamp("2019-04-09")
    # and so do the reports held up by the ION outage of February 2023
    av = cot_available(pd.DatetimeIndex(["2023-01-24", "2023-01-31", "2023-03-07", "2023-03-14"]))
    assert list(av.strftime("%Y-%m-%d")) == ["2023-01-31", "2023-03-24", "2023-03-24", "2023-03-21"]
