"""Execution timing and costs."""
import numpy as np
import pandas as pd
import pytest

from gold_quant.backtest import buy_and_hold, performance, run_backtest, vol_target_weights
from gold_quant.evaluation import sharpe


@pytest.fixture
def market():
    idx = pd.bdate_range("2010-01-01", periods=2500)
    r = pd.Series(np.random.default_rng(7).normal(0.0002, 0.01, len(idx)), index=idx)
    return r, pd.Series(0.0, index=idx)


def test_signal_earns_the_next_days_return(market):
    r, rf = market
    sig = pd.Series(0.0, index=r.index)
    sig.iloc[100] = 1.0
    bt = run_backtest(sig, r, rf, cost_bps=0.0)
    assert bt["ret"].loc[r.index[101]] == pytest.approx(r.iloc[101])
    assert bt["ret"].loc[r.index[100]] == 0.0


def test_knowing_todays_return_is_worthless_with_correct_timing(market):
    r, rf = market
    peek = (r > 0).astype(float)  # a "signal" that sees the day's own return
    leaky = sharpe(run_backtest(peek, r, rf, 0.0, execution_lag=0)["excess"].to_numpy())
    honest = sharpe(run_backtest(peek, r, rf, 0.0, execution_lag=1)["excess"].to_numpy())
    assert leaky > 10  # same-day timing turns hindsight into a fantastic backtest
    assert abs(honest) < 1.0  # with next-day execution it is just noise


def test_costs_charged_on_turnover(market):
    r, rf = market
    flip = pd.Series(np.arange(len(r)) % 2, index=r.index, dtype=float)
    free = run_backtest(flip, r, rf, cost_bps=0.0)
    paid = run_backtest(flip, r, rf, cost_bps=5.0)
    assert (free["ret"] - paid["ret"]).iloc[1:].round(12).eq(5e-4).all()
    assert performance(paid)["turnover_per_year"] == pytest.approx(252, rel=0.01)


def test_cash_yield_when_flat(market):
    r, _ = market
    rf = pd.Series(0.0001, index=r.index)
    bt = run_backtest(pd.Series(0.0, index=r.index), r, rf, cost_bps=0.0)
    assert np.allclose(bt["ret"], 0.0001)
    assert np.allclose(bt["excess"], 0.0)


def test_vol_target_uses_only_past_returns(market):
    r, _ = market
    w = vol_target_weights(r, target=0.10)
    shocked = r.copy()
    shocked.iloc[1500:] *= 5  # a volatility explosion later on ...
    w2 = vol_target_weights(shocked, target=0.10)
    pd.testing.assert_series_equal(w.iloc[:1500], w2.iloc[:1500])  # ... cannot change earlier weights
    assert w2.iloc[1600] < w.iloc[1600]  # but it does cut exposure once it happens
    assert w.dropna().le(1.0).all()  # never levered


def test_buy_and_hold_compounds_asset_returns(market):
    r, rf = market
    bt = buy_and_hold(r, rf)
    assert performance(bt)["total_return"] == pytest.approx((1 + r).prod() - 1)
