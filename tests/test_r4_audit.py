"""Audit of round 4: an independent backtest, corrupted futures, release dates, size of the tests.

The helpers live in scripts/r4_audit.py. Tests marked ``xfail`` describe open findings of
reports/round4/r4_audit.md; remove the mark together with the bug.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import r4_audit as A  # noqa: E402
from gold_quant.evaluation import deflated_sharpe  # noqa: E402
from gold_quant.r4 import gold_specific as G  # noqa: E402
from gold_quant.r4 import harness as H  # noqa: E402
from gold_quant.r4 import macro as M  # noqa: E402
from gold_quant.r4.core import (RawStore, RawTable, forward_targets, refit_schedule, synthetic_panel,  # noqa: E402
                                trainable)

START, END = "2008-12-04", "2015-12-31"


@pytest.fixture(scope="module")
def market():
    days = A.nyse_days("2006-01-03", END)
    rng = np.random.default_rng(8)
    vol = 0.01 * np.exp(0.5 * A.ar_scores(60, len(days), 1, rng)[:, 0])
    close = pd.Series(100 * np.exp(np.cumsum(0.0002 + vol * rng.standard_t(5, len(days)))), index=days)
    return H.Market(close, pd.Series(0.03 / 252, index=days))


# ------------------------------------------------------------------- arithmetic
@pytest.mark.parametrize("half_life", [2, 60])
def test_harness_matches_a_plain_loop_to_the_cent(market, half_life):
    days, rng = market.close.index, np.random.default_rng(half_life)
    s = pd.Series(1.5 * A.ar_scores(half_life, len(days), 1, rng)[:, 0], index=days)
    s[rng.random(len(s)) < 0.05] = np.nan  # missing days are neutral
    s = s.drop(s.loc["2011-03-01":"2011-04-15"].index)
    gap = A.compare_backtests(market, s, START, END)
    assert gap["dollars"] < 0.01 and gap["sharpe"] < 1e-9 and gap["max_drawdown"] < 1e-9


def test_labels_and_volatility_by_hand(market):
    px, cash, days = list(market.close), list(market.rf), market.close.index
    assert np.allclose(A.loop_vol(px)[63:], H.sizing_vol(market.close).iloc[63:], rtol=1e-12)
    for h, skip in ((21, 0), (10, 1)):
        t = forward_targets(market.close, h, market.rf, skip=skip)
        last = len(px) - h - skip - 1
        for i in (70, 500, last):
            assert t["y"].iloc[i] == pytest.approx(A.loop_target(px, cash, i, h, skip), rel=1e-9)
            assert t["end"].iloc[i] == days[i + h + skip]
        assert t[["y", "end"]].iloc[last + 1 :].isna().all().all()


def test_training_labels_are_public_on_the_decision_day():
    panel = synthetic_panel(6, "2006-01-01", "2010-12-31", seed=1)
    calendar = A.nyse_days("2006-01-02", "2010-12-31")
    for asset in panel.assets:
        end = forward_targets(panel.series(asset), 21, skip=1)["end"]
        public = panel.available(asset).reindex(end).to_numpy()
        for split in refit_schedule(calendar, "2008-12-04")[::3]:
            used = trainable(end, split.refit).to_numpy()
            assert used.any() and end[used].max() < split.refit and pd.Series(public[used]).max() <= split.refit


# ------------------------------------------------------------------- look-ahead
def _store(table: pd.DataFrame) -> RawStore:
    days = pd.bdate_range("2004-01-01", "2024-06-28")
    return RawStore(days, {"gld_cot_gold": G.cot_table(table)})


def _reports() -> pd.DataFrame:
    weeks = pd.date_range("2004-01-06", "2024-06-25", freq="W-TUE")
    rng = np.random.default_rng(0)
    cols = list(G.COT_TABLES["gld_cot_gold"][2].values())
    return pd.DataFrame(rng.uniform(100, 200, (len(weeks), len(cols))), index=weeks, columns=cols).assign(oi=1000.0)


def _positioning(store: RawStore) -> pd.DataFrame:
    f = G._cot_features("gld_cot_gold", store["gld_cot_gold"])
    return pd.DataFrame({k: store.align(v, "gld_cot_gold") for k, v in f.items()})


def _moved(cutoffs) -> dict:
    store = _store(_reports())
    full = _positioning(store)
    return {c: hit for i, c in enumerate(cutoffs) if (hit := A.moved(full, _positioning(A.corrupt(store, c, i)), c))}


def test_wrong_future_numbers_do_not_change_past_positioning():
    assert _moved(["2009-01-02", "2013-09-30", "2013-10-22", "2019-02-15", "2024-02-20"]) == {}


@pytest.mark.xfail(reason="open finding: reports after a backlog are usable before the backlog (cot_available, cot_release)", strict=False)
def test_wrong_future_numbers_do_not_change_past_positioning_after_a_backlog():
    assert _moved(["2013-11-13", "2013-11-20", "2023-03-22"]) == {}


def test_corruption_finds_a_planted_leak():
    days = pd.bdate_range("2010-01-01", "2012-12-31")
    x = pd.DataFrame({"x": np.random.default_rng(0).normal(size=len(days)).cumsum() + 100}, index=days)
    store = RawStore(days, {"late": RawTable.daily(x, 1)})
    honest = lambda s: s.align(s["late"]["x"].diff(5), "late").to_frame("f")  # noqa: E731
    leaky = lambda s: s["late"]["x"].diff(5).reindex(s.calendar).to_frame("f")  # noqa: E731  (ignores the lag)
    for build, expected in ((honest, {}), (leaky, {"f": "2011-06-15"})):
        assert A.moved(build(store), build(A.corrupt(store, "2011-06-15")), "2011-06-15") == expected


@pytest.mark.parametrize("table, freq", [
    ("mac_cpi", "MS"), ("mac_pce", "MS"), ("mac_labor", "MS"), ("mac_indpro", "MS"), ("mac_deficit", "MS"), ("mac_gdp", "QS"),
    ("mac_claims", "W-SAT"), ("mac_h41", "W-WED"), ("mac_custody", "W-WED"), ("mac_usd", "B"), ("mac_rates", "B")])
def test_macro_rows_become_public_in_order(table, freq):
    ref = pd.date_range("2001-01-01", "2026-09-30", freq=freq)
    assert A.inversions(pd.Series(M.release_dates(table, ref), index=ref)) == []


@pytest.mark.xfail(reason="open finding: use avail.cummax() in cot_available and cot_release", strict=False)
def test_positioning_reports_become_public_in_order():
    weeks = pd.date_range("2000-06-06", "2026-06-30", freq="W-TUE")
    assert A.inversions(G.cot_release(weeks)) == []


@pytest.mark.xfail(reason="open finding: CPI, PPI and the Treasury statement can come after the 20th", strict=False)
def test_no_number_is_used_before_its_known_release():
    assert A.early_releases().empty


@pytest.mark.xfail(reason="open finding: two reports a week since December 2026, windows count rows", strict=False)
def test_positioning_has_one_report_per_week():
    twice = pd.bdate_range("2027-01-04", "2027-03-31")
    twice = twice[twice.dayofweek.isin([0, 2])]
    table = G.cot_table(pd.DataFrame({"oi": 1.0}, index=twice))
    assert table.data.index.to_period("W").is_unique


def test_calendar_rules():
    days = A.nyse_days("2001-01-01", "2026-12-31")
    closed = ["2001-09-11", "2004-06-11", "2012-10-29", "2018-12-05", "2022-06-20", "2025-01-09", "2026-04-03", "2026-12-25"]
    assert not days.isin(pd.to_datetime(closed)).any()
    assert pd.to_datetime(["2001-09-17", "2010-12-31", "2021-06-18", "2021-12-31", "2026-12-21"]).isin(days).all()
    if not (A.ROOT / "data" / "raw" / "yahoo_ohlc_GLD.csv").exists():
        pytest.skip("no cached prices")
    out = A.check_calendar(1)["GLD"]
    assert out["missing"] == [] and out["extra"] == []


# ------------------------------------------------------------------- statistics
def test_fast_tests_equal_the_harness(market):
    """The size figures of the report come from vectorised copies: they must be the same tests."""
    days = market.close.loc[START:].index
    v = H.sizing_vol(market.close).reindex(days).to_numpy()
    ex = (market.close.pct_change() - market.rf).reindex(days).to_numpy()
    S = np.clip(A.ar_scores(21, len(days), 2, np.random.default_rng(2)), -3, 3)
    P = A.positions_many(S, v)
    X, N = A.excess_many(P, ex), A.excess_many(A.positions_many(0 * S[:, :1], v), ex)
    y = forward_targets(market.close, 21, market.rf)["y"].reindex(days)
    sharpe, ic = A.SharpeTest(len(days) - 1, 200).p(X, N), A.RankICTest(y.to_numpy(), 21, 200)(S)
    lab = (y > 0).astype(float).where(y.notna())
    auc = A.AUCTest(lab.to_numpy(), n_boot=200)
    for j in range(2):
        s = pd.Series(S[:, j], index=days)
        assert np.array_equal(P[:, j], H._positions(S[:, j], v))
        assert sharpe[j] == H.sharpe_diff(pd.Series(X[:, j]), pd.Series(N[:, 0]), n_boot=200)["p"]
        a, b = H.rank_ic(s, y, block=21, n_boot=200), H.auc_interval(s, lab, n_boot=200)
        assert [ic[k][j] for k in ("ic", "p", "lo", "hi")] == pytest.approx([a[k] for k in ("ic", "p", "lo", "hi")], abs=1e-5)
        assert auc(S[:, j]) == pytest.approx((b["lo"], b["hi"]), abs=2e-3)  # ties at the clip are split


def test_fast_panel_test_equals_the_harness():
    panel = synthetic_panel(8, "2004-01-01", "2014-12-31", seed=3)
    F = A.PanelTest(panel, end="2014-12-31", n_boot=100)
    S = A.panel_scores("mixed", 21, len(F.days), len(F.assets), np.random.default_rng(1))
    a = F(S)
    b = H.evaluate_panel(pd.DataFrame(S, index=F.days, columns=F.assets), panel, 21, end="2014-12-31", n_boot=100, synthetic=True)
    assert a["mean_ic"] == pytest.approx(b["mean_ic"], abs=1e-6) and a["ic_lo"] == pytest.approx(b["ic_ci"][0], abs=1e-5)
    assert (a["ic_p"], a["sharpe_p"]) == (b["ic_p"], b["sharpe_p"]) and a["sharpe"] == pytest.approx(b["timing_sharpe"], abs=1e-6)


def test_random_scores_rarely_look_skilful(market):
    """One-sided 5% tests on 400 random scores. The IC test rejects too often when scores are
    persistent (see the report), hence the generous limit; it must not get worse."""
    days = market.close.loc[START:].index
    v = H.sizing_vol(market.close).reindex(days).to_numpy()
    ex = (market.close.pct_change() - market.rf).reindex(days).to_numpy()
    y = forward_targets(market.close, 21, market.rf)["y"].reindex(days).to_numpy()
    sharpe, ic = A.SharpeTest(len(days) - 1, 300), A.RankICTest(y, 21, 300)
    neutral = A.excess_many(A.positions_many(np.zeros((len(days), 1)), v), ex)
    for hl, limit in ((5, 0.10), (126, 0.22)):
        S = np.clip(A.ar_scores(hl, len(days), 400, np.random.default_rng(hl)), -3, 3)
        assert (sharpe.p(A.excess_many(A.positions_many(S, v), ex), neutral) < 0.05).mean() < 0.10
        assert 0.01 < (ic(S)["p"] < 0.05).mean() < limit


def test_deflated_sharpe_is_the_published_formula():
    rng = np.random.default_rng(4)
    x = 0.0006 + 0.01 * rng.standard_t(4, 4000) - 0.002 * (rng.random(4000) < 0.02)
    trials = rng.normal(0.4, 0.15, 150)
    assert deflated_sharpe(pd.Series(x), trials) == pytest.approx(A.own_dsr(x, trials), abs=1e-9)
