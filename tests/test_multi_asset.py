"""Round 5: the multi-asset code, on made-up prices only."""
import numpy as np
import pandas as pd
import pytest

from gold_quant.backtest import run_backtest, trend_signal, vol_target_weights
from gold_quant.multi_asset import (CLASSES, FUNDS, MUTUAL_FUNDS, OTHER_FUNDS, VERSIONS, at_risk_of, fixed_mix, month_ends, rule,
                                    run_version, simulate, wanted_shares)

DAYS = pd.bdate_range("2005-01-03", periods=1500)
START = DAYS[300]


@pytest.fixture(scope="module")
def closes():
    rng = np.random.default_rng(1)
    vol = np.array([0.16, 0.18, 0.22, 0.06, 0.24, 0.17]) / np.sqrt(252)
    return pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0003, 1, (len(DAYS), 6)) * vol, axis=0)), index=DAYS, columns=CLASSES)


@pytest.fixture(scope="module")
def rf():
    return pd.Series(0.03 / 252, index=DAYS)


def test_one_asset_is_the_gold_strategy(closes, rf):
    gold = closes[["gold"]]
    c = closes["gold"]
    signal = (trend_signal(c) * vol_target_weights(c.pct_change())).loc[START:]
    for lag in (1, 2):
        old = run_backtest(signal, c.pct_change(), rf, cost_bps=0.0, execution_lag=lag).loc[DAYS[302]:]
        new = run_version(gold, rf, "equal_shares", START, cost_bps=0.0, lag=lag).loc[DAYS[302]:]
        assert np.allclose(old["ret"], new["ret"], atol=1e-14)
    old, new = (f["excess"].mean() / f["excess"].std() * 252 ** 0.5 for f in (
        run_backtest(signal, c.pct_change(), rf, 2.0), run_version(gold, rf, "equal_shares", START)))
    assert abs(old - new) < 1e-3  # only the tiny trades that undo price moves differ


def test_no_version_looks_ahead(closes):
    rng = np.random.default_rng(2)
    cut = DAYS[700]
    wrong = closes.copy()
    wrong.loc[wrong.index > cut] = 100 * np.exp(rng.normal(0, 0.05, wrong.loc[wrong.index > cut].shape))
    for v in ("equal_shares", "equal_risk", "no_trend"):
        a, b = wanted_shares(closes, v), wanted_shares(wrong, v)
        pd.testing.assert_frame_equal(a.loc[:cut], b.loc[:cut])
        assert not np.allclose(a.loc[cut:].iloc[1:], b.loc[cut:].iloc[1:])


def test_result_of_a_day_uses_only_shares_wanted_before_it(closes, rf):
    """A jump on one day earns only what was wanted at the close before (or two closes before)."""
    shares = pd.DataFrame(0.0, index=DAYS, columns=CLASSES)
    shares.loc[DAYS[400], "gold"] = 0.5
    c = pd.DataFrame(100.0, index=DAYS, columns=CLASSES)
    c.loc[DAYS[401]:, "gold"] = 110.0
    c.loc[DAYS[402]:, "gold"] = 121.0
    zero = rf * 0
    on_time = simulate(shares, c, zero, START, cost_bps=0.0)["ret"]
    late = simulate(shares, c, zero, START, cost_bps=0.0, lag=2)["ret"]
    assert on_time[on_time != 0].round(12).to_dict() == {DAYS[401]: 0.05}
    assert late[late != 0].round(12).to_dict() == {DAYS[402]: 0.05}


def test_shares_stay_within_their_limits(closes):
    for v in ("equal_shares", "no_trend"):
        w = wanted_shares(closes, v).dropna()
        assert (w >= 0).all().all() and (w <= 1 / 6 + 1e-12).all().all()
    risk = wanted_shares(closes, "equal_risk").dropna()
    assert (risk.sum(axis=1) <= 1 + 1e-12).all()
    assert risk["Treasuries"].max() > 1 / 6  # the calm asset gets more money
    assert set(VERSIONS) == {"equal_shares", "month_end", "equal_risk", "no_trend"}
    with pytest.raises(ValueError):
        wanted_shares(closes, "best_of_all")


def test_assets_that_have_joined_divide_the_money(closes):
    late = closes.copy()
    late.loc[: DAYS[499], "commodities"] = np.nan
    w = wanted_shares(late, "no_trend")
    before, after = w.loc[DAYS[600]], w.loc[DAYS[710]]
    assert before["commodities"] == 0 and before["Treasuries"] == pytest.approx(1 / 5)
    assert after["commodities"] > 0 and after["Treasuries"] == pytest.approx(1 / 6)
    assert w.loc[: DAYS[198]].isna().all().all() and w.loc[DAYS[199]].notna().all()


def test_month_ends():
    days = pd.DatetimeIndex(["2018-03-28", "2018-03-29", "2018-04-02", "2018-04-30", "2018-05-01"])  # Good Friday on the 30th
    assert month_ends(days).tolist() == [False, True, False, True, False]
    assert month_ends(pd.bdate_range("2026-12-01", "2026-12-21")).sum() == 0  # an unfinished month has no last day
    assert month_ends(pd.bdate_range("2026-12-01", "2026-12-31")).iloc[-1]


def test_monthly_version_trades_once_a_month(closes, rf):
    bt = run_version(closes, rf, "month_end", START)
    traded = bt.index[bt["turnover"] > 1e-12][1:]  # the first trade starts the strategy
    after_month_end = month_ends(DAYS).shift(1, fill_value=False)
    assert after_month_end.reindex(traded).all()
    assert bt["turnover"].sum() < run_version(closes, rf, "equal_shares", START)["turnover"].sum()


def test_costs_and_drift_by_hand():
    days = pd.bdate_range("2020-01-06", periods=4)
    c = pd.DataFrame({"a": [100, 110, 110, 121.0], "b": [100, 100, 90, 90.0]}, index=days)
    half = pd.DataFrame(0.5, index=days, columns=["a", "b"])
    bt = simulate(half, c, pd.Series(0.0, index=days), days[0], cost_bps=100.0)
    # day 1: +5%, 1% on the money invested; the shares drift to 0.55/1.05 and 0.50/1.05 and are restored
    assert bt["ret"].iloc[0] == pytest.approx(0.05 - 0.01)
    assert bt["turnover"].iloc[1] == pytest.approx(abs(0.5 - 0.55 / 1.05) + abs(0.5 - 0.5 / 1.05))
    assert bt["ret"].iloc[1] == pytest.approx(-0.05 - bt["turnover"].iloc[1] * 0.01)
    held = fixed_mix(c, pd.Series(0.0, index=days), {"a": 0.5, "b": 0.5}, days[0], cost_bps=0.0)
    assert (1 + held["ret"]).prod() == pytest.approx((1.21 + 0.90) / 2)  # nothing traded within a month


def test_uninvested_money_earns_the_bill_rate(closes, rf):
    nothing = pd.DataFrame(0.0, index=DAYS, columns=CLASSES)
    bt = simulate(nothing, closes, rf, START)
    assert np.allclose(bt["ret"], 0.03 / 252) and np.allclose(bt["excess"], 0)


def test_same_risk_costs_the_borrowing_spread(closes, rf):
    one, many = run_version(closes[["gold"]], rf, "equal_shares", START), run_version(closes, rf, "equal_shares", START)
    scaled, k = at_risk_of(many, one, spread=0.0)
    assert k > 1 and scaled["excess"].std() == pytest.approx(one["excess"].std())
    dearer, _ = at_risk_of(many, one, spread=0.01)
    assert dearer["ret"].sum() < scaled["ret"].sum()


def test_fund_lists_cover_the_same_classes():
    assert list(FUNDS) == list(CLASSES[:5]) == list(MUTUAL_FUNDS) and list(OTHER_FUNDS) == list(CLASSES)
    names = [*FUNDS.values(), *OTHER_FUNDS.values(), *MUTUAL_FUNDS.values()]
    assert len(set(names)) == len(names)


def test_evaluation_script_on_made_up_prices(closes, rf):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import r5_multi_asset as S

    other = closes * np.exp(np.random.default_rng(3).normal(0, 0.001, closes.shape))
    early = closes.copy()
    early.loc[: DAYS[250], "commodities"] = np.nan
    r, runs = S.evaluate(closes, other, early, rf, rf, start=DAYS[700], end=DAYS[-1], early_end=DAYS[690])
    assert r["test"]["days"] == len(DAYS) - 701 and r["early"]["end"] == str(DAYS[690].date())
    assert r["early"]["start"] == str(DAYS[201].date())  # 200 closes, one close late, first return the day after
    assert len(r["variants"]) == 8 and r["decision"]["checks"]["4. no look-ahead"]
    assert all(len(b) == r["test"]["days"] for b in runs.values())


def _made(sharpe, drawdown, p=0.2):
    names = {"equal_shares": (sharpe, drawdown), "gold strategy": (0.5, -0.3), "no_trend": (0.4, -0.4), "month_end": (sharpe - 0.02, drawdown)}
    return {"performance": {k: {"sharpe": s, "max_drawdown": d} for k, (s, d) in names.items()},
            "differences": {"equal_shares - gold strategy": {"p": p}}}


def test_decision_rule():
    import r5_multi_asset as S

    fine = {"without gold": {"sharpe": 0.7, "gold strategy": 0.5}}
    good = S.decide(_made(0.8, -0.1), _made(0.9, -0.1), fine, leak=False)
    assert good["recommended"] and not good["gain shown (p < 0.05)"] and good["trend filter stays"] and good["month_end may be used"]
    assert not S.decide(_made(0.8, -0.35), _made(0.9, -0.1), fine, False)["recommended"]  # deeper worst loss
    assert not S.decide(_made(0.8, -0.1), _made(0.4, -0.1), fine, False)["recommended"]  # not better in the earlier years
    assert not S.decide(_made(0.8, -0.1), _made(0.9, -0.1), {"without gold": {"sharpe": 0.4, "gold strategy": 0.5}}, False)["recommended"]
    assert not S.decide(_made(0.8, -0.1), _made(0.9, -0.1), fine, leak=True)["recommended"]
