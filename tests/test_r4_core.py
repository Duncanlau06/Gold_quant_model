"""Round-4 contract: the leak detector catches leaks, targets and splits are point-in-time."""
import numpy as np
import pandas as pd
import pytest

from gold_quant.r4.core import (
    Panel,
    RawStore,
    RawTable,
    check_point_in_time,
    check_prefix_invariance,
    forward_targets,
    refit_schedule,
    synthetic_panel,
    to_score,
    trainable,
)


@pytest.fixture(scope="module")
def store():
    cal = pd.bdate_range("2004-01-01", "2012-12-31")
    rng = np.random.default_rng(0)
    px = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(cal)))), index=cal, name="close")
    months = pd.date_range("2003-01-01", "2012-12-01", freq="MS")
    macro = pd.DataFrame({"cpi": 200 + np.cumsum(rng.normal(0.3, 0.2, len(months)))}, index=months)
    return RawStore(cal, {
        "gold": RawTable.daily(px, 0),
        "late": RawTable.daily(px.rename("x") * 2, 1),
        "macro": RawTable(macro, pd.Series(months + pd.DateOffset(months=1, days=14), index=months)),
    })


def _clean(s: RawStore) -> pd.DataFrame:
    g = s["gold"]["close"]
    yoy = s["macro"]["cpi"].pct_change(12)
    return pd.DataFrame({
        "mom": np.log(g / g.shift(21)).reindex(s.calendar),
        "late": s.align(s["late"]["x"], "late"),
        "cpi": s.align(yoy, "macro"),
    })


def test_clean_features_pass(store):
    check_point_in_time(_clean, store)


@pytest.mark.parametrize("leak", ["full_sample_scaling", "centred_window", "reference_date", "backfill", "future_return"])
def test_every_kind_of_leak_is_caught(store, leak):
    def build(s):
        X = _clean(s)
        g = s["gold"]["close"]
        if leak == "full_sample_scaling":
            X["mom"] = (X["mom"] - X["mom"].mean()) / X["mom"].std()
        elif leak == "centred_window":
            X["mom"] = g.rolling(21, center=True).mean().reindex(s.calendar)
        elif leak == "reference_date":  # ignores the publication lag
            X["late"] = s["late"]["x"].reindex(s.calendar)
            X["late"] = X["late"].shift(-1)
        elif leak == "backfill":
            X["mom"] = X["mom"].where(X.index.dayofweek == 4).bfill()
        else:
            X["mom"] = np.log(g.shift(-5) / g).reindex(s.calendar)
        return X

    with pytest.raises(AssertionError):
        check_point_in_time(build, store)


def test_release_dates_are_respected(store):
    cpi = store.align(store["macro"]["cpi"], "macro")
    jan = store["macro"]["cpi"].loc["2010-01-01"]
    assert cpi.loc["2010-02-12"] != jan  # January's number is out on 15 February
    assert cpi.loc["2010-02-15"] == jan
    late = store.align(store["late"]["x"], "late")
    day = pd.Timestamp("2010-06-08")
    assert late.loc[day] == store["late"]["x"].loc[pd.Timestamp("2010-06-07")]


def test_stale_values_expire(store):
    dead = store["gold"]["close"].loc[:"2008-06-30"]
    kept = store.align(dead, "gold")
    gone = store.align(dead, "gold", max_stale_days=10)
    assert kept.loc["2010-01-04"] == dead.iloc[-1]
    assert np.isnan(gone.loc["2010-01-04"]) and gone.loc["2008-07-03"] == dead.iloc[-1]


def test_raw_table_rejects_impossible_dates():
    idx = pd.bdate_range("2020-01-01", periods=5)
    df = pd.DataFrame({"x": range(5)}, index=idx)
    with pytest.raises(ValueError):
        RawTable(df, pd.Series(idx - pd.Timedelta(days=1), index=idx))


def test_targets_are_forward_and_unknown_stays_unknown():
    px = pd.Series(np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 300))), index=pd.bdate_range("2020-01-01", periods=300))
    t = forward_targets(px, 10)
    i = 150
    assert t["fwd"].iloc[i] == pytest.approx(np.log(px.iloc[i + 10] / px.iloc[i]))
    assert t["end"].iloc[i] == px.index[i + 10]
    assert t["y"].iloc[-10:].isna().all() and t["end"].iloc[-10:].isna().all()
    skipped = forward_targets(px, 10, skip=1)
    assert skipped["fwd"].iloc[i] == pytest.approx(np.log(px.iloc[i + 11] / px.iloc[i + 1]))
    # the volatility in the denominator only uses returns up to day t
    cut = forward_targets(px.iloc[: i + 1], 10)
    assert cut["vol"].iloc[i] == pytest.approx(t["vol"].iloc[i])


def test_cash_is_subtracted_over_the_same_days():
    idx = pd.bdate_range("2020-01-01", periods=120)
    px = pd.Series(100.0 * 1.001 ** np.arange(120), index=idx) * np.exp(np.random.default_rng(0).normal(0, 1e-3, 120))
    rf = pd.Series(0.0002, index=idx)
    a, b = forward_targets(px, 5)["fwd"], forward_targets(px, 5, rf)["fwd"]
    np.testing.assert_allclose((a - b).dropna(), 5 * np.log1p(0.0002), rtol=1e-9)


def test_training_labels_are_known_before_the_decision():
    px = synthetic_panel(1, end="2010-12-31").close["GOLD"].dropna()
    t = forward_targets(px, 21)
    folds = refit_schedule(px.index, "2008-12-04", 21)
    assert folds[0].test[0] == folds[0].refit == px.index[px.index >= "2008-12-04"][0]
    covered = np.concatenate([f.test for f in folds])
    assert list(covered) == list(px.index[px.index >= "2008-12-04"])
    for f in folds:
        known = t["end"][trainable(t["end"], f.refit)]
        assert known.max() < f.refit


def test_score_is_relative_to_training_forecasts():
    train = np.random.default_rng(0).normal(0.3, 0.1, 5000)
    s = to_score([0.3, 0.4, 5.0], train)
    assert s[0] == pytest.approx(0, abs=0.05) and s[1] == pytest.approx(1, abs=0.05) and s[2] == 3
    assert (to_score([1.0, 2.0], np.ones(10)) == 0).all()  # a constant model has no view


def test_panel_truncation_respects_closing_times():
    p = synthetic_panel(4, end="2006-12-31")
    cut = pd.Timestamp("2005-06-15")
    q = p.truncate(cut)
    same, late = p.assets[0], p.assets[1]
    assert bool(p.meta.at[same, "same_close"]) and not bool(p.meta.at[late, "same_close"])
    assert q.series(same).index[-1] == p.series(same).loc[:cut].index[-1]
    assert q.series(late).index[-1] < cut  # that day's close is not known yet at 16:00
    known = p.known(p.series(late), late, p.close.index)
    assert known.loc[cut] == p.series(late).loc[: cut - pd.Timedelta(days=1)].iloc[-1]


def test_prefix_invariance_catches_a_model_that_peeks():
    p = synthetic_panel(3, end="2008-12-31")

    def honest(panel):
        s = panel.series("GOLD")
        return (np.log(s).diff(63)).rename("score")

    def peeking(panel):
        s = honest(panel)
        return (s - s.mean()) / s.std()

    check_prefix_invariance(honest, p, "2007-06-29")
    with pytest.raises(AssertionError):
        check_prefix_invariance(peeking, p, "2007-06-29")


def test_panel_needs_complete_meta():
    p = synthetic_panel(2, end="2000-12-31")
    with pytest.raises(ValueError):
        Panel(p.close, p.meta.drop(columns="precious"))
