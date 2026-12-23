"""Round-4 harness: finds planted skill, finds none in noise, and records every look."""
import numpy as np
import pandas as pd
import pytest

from gold_quant.r4 import ensemble as E
from gold_quant.r4 import harness as H
from gold_quant.r4.core import forward_targets, synthetic_panel


@pytest.fixture(scope="module")
def market():
    cal = pd.bdate_range("2004-11-18", "2020-12-31")
    rng = np.random.default_rng(5)
    px = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, len(cal)))), index=cal)
    return H.Market(px, pd.Series(0.00005, index=cal))


def _score(market, skill, seed=0, horizon=10):
    """Noise plus ``skill`` times the (standardised) future return."""
    y = forward_targets(market.close, horizon)["y"].fillna(0.0)
    noise = pd.Series(np.random.default_rng(seed).normal(0, 1, len(y)), index=y.index)
    noise = noise.ewm(span=21).mean()
    s = skill * y + noise / noise.std()
    return (s / s.std()).clip(-3, 3)


def test_sizing_rule():
    idx = pd.bdate_range("2020-01-01", periods=7)
    vol = pd.Series(0.20, index=idx)
    pos = H.size_position(pd.Series([0.0, 0.1, 2.0, 5.0, -2.0, -1.9, 0.0], index=idx), vol)
    assert pos.iloc[0] == pytest.approx(0.5)  # neutral: risk budget / volatility
    assert pos.iloc[1] == pos.iloc[0]  # small changes are not traded
    assert pos.iloc[2] == pytest.approx(1.0) and pos.iloc[3] == pytest.approx(1.0)  # never above the cap
    assert pos.iloc[4] == 0.0  # a wanted position of zero is taken
    assert pos.iloc[5] == 0.0 and pos.iloc[6] == pytest.approx(0.5)
    assert H.size_position(pd.Series(-3.0, index=idx), vol, floor=-1.0).iloc[0] == pytest.approx(-0.25)


def test_skill_is_found_and_noise_is_not(market):
    good = H.score_metrics(_score(market, 0.25), 10, market, end="2020-12-31", rotations=100)
    assert good["ic_10"]["lo"] > 0.05 and good["vs neutral"]["diff"] > 0.2 and good["timing"]["p"] < 0.05
    noise = [H.score_metrics(_score(market, 0.0, s), 10, market, end="2020-12-31", rotations=0) for s in range(4)]
    assert abs(np.mean([m["ic_10"]["ic"] for m in noise])) < 0.05
    assert abs(np.mean([m["vs neutral"]["diff"] for m in noise])) < 0.15


def test_same_day_knowledge_earns_nothing(market):
    """A score that only knows today's own return must not profit: positions start tomorrow."""
    today = (market.close.pct_change() * 100).clip(-3, 3).fillna(0.0)
    m = H.score_metrics(today, 10, market, end="2020-12-31", rotations=0)
    assert abs(m["vs neutral"]["diff"]) < 0.35


def test_registration_is_enforced(market, tmp_path):
    s = _score(market, 0.0).loc["2008-12-04":]
    with pytest.raises(PermissionError):
        H.evaluate_gold(s, "me", "x", market=market, reports=tmp_path)
    H.register("me", "x", 10, {"a": 1}, "h", "s", "primary", reports=tmp_path)
    with pytest.raises(ValueError):
        H.register("me", "x", 10, {"a": 2}, "h", "s", reports=tmp_path)
    with pytest.raises(ValueError):
        H.register("me", "y", 10, {}, "h", "s", "primary", reports=tmp_path)  # one primary each
    H.evaluate_gold(s, "me", "x", market=market, reports=tmp_path)
    H.evaluate_gold(s, "me", "x", market=market, reports=tmp_path)  # same numbers: free
    s.rename_axis("day").to_csv(tmp_path / "s.csv")  # also after a round trip through a file
    back = pd.read_csv(tmp_path / "s.csv", index_col=0, parse_dates=True).iloc[:, 0].rename("other name")
    H.evaluate_gold(back, "me", "x", market=market, reports=tmp_path)
    assert len(pd.read_csv(tmp_path / "ledger.csv")) == 1
    with pytest.raises(PermissionError):
        H.evaluate_gold(s * 0.5, "me", "x", market=market, reports=tmp_path)
    H.evaluate_gold(s * 0.5, "me", "x", bugfix="scaling was wrong", market=market, reports=tmp_path)
    assert len(pd.read_csv(tmp_path / "ledger.csv")) == 2
    for k in range(H.MAX_CONFIGS_PER_AGENT - 1):
        H.register("me", f"extra{k}", 10, {}, "h", "s", reports=tmp_path)
    with pytest.raises(ValueError):
        H.register("me", "one too many", 10, {}, "h", "s", reports=tmp_path)


def test_fast_versions_match_the_reference_code(market):
    """The rotation test and the AUC interval use faster arithmetic than rounds 1-3; same numbers."""
    from gold_quant.backtest import run_backtest
    from gold_quant.evaluation import block_bootstrap_auc, sharpe

    s = _score(market, 0.1).loc["2008-12-04":]
    vol = H.sizing_vol(market.close)
    slow = run_backtest(H.size_position(s, vol), market.close.pct_change(), market.rf, H.COST_BPS)["excess"].loc[s.index[1]:]
    fast = H.rotation_test(s, market.close, market.rf, vol, n=2)
    assert fast["sharpe"] == pytest.approx(sharpe(slow.to_numpy()), abs=1e-9)
    y = forward_targets(market.close, 10)["y"].reindex(s.index)
    lab = (y > 0).astype(float).where(y.notna())
    a = H.auc_interval(s, lab, n_boot=50)
    np.testing.assert_allclose([a["lo"], a["hi"]], block_bootstrap_auc(s, lab, n_boot=50), atol=1e-9)


def test_stationary_bootstrap_has_the_right_block_length():
    idx = H.stationary_indices(20000, 21, np.random.default_rng(0))
    assert idx.min() >= 0 and idx.max() < 20000
    jumps = ((np.diff(idx) != 1) & (np.diff(idx) != -19999)).mean()
    assert 1 / jumps == pytest.approx(21, rel=0.1)


def test_panel_skill_test():
    def scores(p):
        return pd.DataFrame({a: np.tanh(np.log(p.series(a)).diff(63) / (np.log(p.series(a)).diff().std() * 8)) for a in p.assets})

    strong = synthetic_panel(10, seed=1, momentum=0.08)
    r = H.evaluate_panel(scores(strong), strong, 21, end="2014-12-31", synthetic=True)
    assert r["ic_ci"][0] > 0 and r["timing_sharpe"] > 0.5 and r["n_assets"] == 9  # GOLD is excluded
    none = synthetic_panel(10, seed=2, momentum=0.0)
    r0 = H.evaluate_panel(scores(none), none, 21, end="2014-12-31", synthetic=True)
    assert r0["ic_ci"][0] < 0.0 < r0["ic_ci"][1] + 0.06


def test_volatility_indices_do_not_count_as_skill():
    p = synthetic_panel(6, seed=4, end="2012-12-31")
    rng = np.random.default_rng(0)
    level = pd.Series(rng.normal(0, 0.05, len(p.close)), index=p.close.index).ewm(halflife=5).mean() * 8
    p.close["VIX"] = 20 * np.exp(level)  # reverts to its mean: trivially "predictable"
    p.meta.loc["VIX"] = {"ticker": "VIX", "cls": "vol", "kind": "index", "precious": False, "same_close": False, "funded": False}
    s = pd.DataFrame({a: -np.log(p.series(a) / p.series(a).rolling(250).mean()) for a in p.assets})
    r = H.evaluate_panel(s, p, 21, end="2012-12-31", synthetic=True)
    assert "VIX" not in r["by_asset"].index and r["n_assets"] == 5


def test_the_panel_test_period_is_guarded(tmp_path):
    p = synthetic_panel(5, seed=3, end="2012-12-31")
    s = pd.DataFrame({a: np.log(p.series(a)).diff(63) for a in p.assets})
    H.evaluate_panel(s, p, 21, start="2000-01-03", end="2008-11-28", reports=tmp_path)  # development: free
    H.evaluate_panel(s, p, 21, start="2000-01-03", end="2008-11-28", precious=True, version=1, reports=tmp_path)
    assert not (tmp_path / "panel_ledger.csv").exists()
    test = dict(end="2012-12-31", reports=tmp_path)
    with pytest.raises(PermissionError):
        H.evaluate_panel(s, p, 21, **test)
    H.register("me", "x", 21, {}, "h", "s", reports=tmp_path)
    test |= dict(agent="me", name="x")
    for forbidden in (dict(precious=True), dict(version=1)):  # gold itself, and the measure used before the audit
        with pytest.raises(PermissionError):
            H.evaluate_panel(s, p, 21, **test, **forbidden)
    for horizon, skip in ((63, 1), (21, 5)):  # known scores at another horizon would be an unrecorded second look
        with pytest.raises(PermissionError):
            H.evaluate_panel(s, p, horizon, skip=skip, **test)
    with pytest.raises(ValueError):  # leaving out markets that went badly
        H.evaluate_panel(s.drop(columns="A02"), p, 21, **test)
    with pytest.raises(ValueError):  # or days
        H.evaluate_panel(s.iloc[::2], p, 21, **test)
    H.evaluate_panel(s, p, 21, **test)
    H.evaluate_panel(s, p, 21, **test)  # same numbers: free
    log = pd.read_csv(tmp_path / "panel_ledger.csv")
    assert len(log) == 1 and log["n_assets"].iloc[0] == 4 and log["ic_lo_4"].iloc[0] <= log["ic_lo"].iloc[0] <= log["mean_ic"].iloc[0]
    with pytest.raises(PermissionError):
        H.evaluate_panel(-s, p, 21, **test)
    H.evaluate_panel(-s, p, 21, **test, bugfix="sign was wrong")
    assert pd.read_csv(tmp_path / "panel_ledger.csv")["bugfix"].tolist()[1:] == ["sign was wrong"]


def test_only_what_can_be_bought_counts_as_skill():
    p = synthetic_panel(6, seed=4, end="2012-12-31")
    before = H.skill_markets(p)
    assert before == [a for a in p.assets if a != "GOLD"] and H.skill_markets(p, precious=True) == ["GOLD"]
    for name, cls, kind in (("VWEHX", "bond", "fund"), ("CNY", "fx", "spot"), ("VIX", "vol", "index")):
        p.close[name] = p.close["A01"]
        p.meta.loc[name] = {"ticker": name, "cls": cls, "kind": kind, "precious": False, "same_close": True, "funded": False}
    assert H.skill_markets(p) == before


def test_interest_is_not_skill(monkeypatch):
    """Funds that earn the T-bill rate plus noise: knowing the rate must not look like a forecast."""
    p, rng = synthetic_panel(8, seed=5, end="2014-12-31"), np.random.default_rng(1)
    cal = p.close.index
    rate = pd.Series(np.where(cal.year % 4 < 2, 0.08, 0.0) / 252, cal)
    monkeypatch.setattr(H, "cash_returns", lambda: rate)
    for a in p.assets:
        p.close[a] = 100 * np.exp(np.cumsum(np.log1p(rate.to_numpy()) + rng.normal(0, 0.002, len(cal))))
    p.meta["funded"] = True
    s = pd.DataFrame({a: rate / rate.std() for a in p.assets})
    total, over_cash = (H.evaluate_panel(s, p, 21, end="2014-12-31", synthetic=True, version=v, n_boot=200) for v in (1, 2))
    assert total["mean_ic"] > 0.25 and abs(over_cash["mean_ic"]) < 0.08
    assert total["timing_sharpe"] > 2 and abs(over_cash["timing_sharpe"]) < 0.8


def test_rotation_p_value_is_never_zero(market):
    s = _score(market, 1.0).loc["2008-12-04":]  # a score that knows the future
    r = H.rotation_test(s, market.close, market.rf, H.sizing_vol(market.close), n=50)
    assert r["p"] == pytest.approx(1 / 51)


def test_sizing_with_another_volatility_forecast(market):
    s = _score(market, 0.0)
    base = H.score_metrics(s, 10, market, end="2020-12-31", rotations=0)
    same = H.score_metrics(s, 10, market, end="2020-12-31", rotations=0, vol=H.sizing_vol(market.close))
    high = H.score_metrics(s, 10, market, end="2020-12-31", rotations=0, vol=H.sizing_vol(market.close) * 2)
    assert same["performance"]["model"] == base["performance"]["model"]
    assert high["performance"]["model"]["exposure"] < 0.7 * base["performance"]["model"]["exposure"]


def test_ensemble_uses_only_the_past(market):
    rng = np.random.default_rng(0)
    S = pd.DataFrame(rng.normal(0, 1, (len(market.close), 5)), index=market.close.index, columns=E.FAMILIES).ewm(span=10).mean()
    cut = pd.Timestamp("2014-03-03")
    pd.testing.assert_series_equal(E.equal_weight(S).loc[:cut], E.equal_weight(S.loc[:cut]))
    full, w = E.shrunk_weights(S, market.close, market.rf)
    part, _ = E.shrunk_weights(S.loc[:cut], market.close.loc[:cut], market.rf.loc[:cut])
    pd.testing.assert_series_equal(full.loc[:cut], part)
    assert np.allclose(w.sum(axis=1), 1) and (w >= 0).all().all()
    t = E.trend_score(market.close)
    pd.testing.assert_series_equal(t.loc[:cut], E.trend_score(market.close.loc[:cut]))
    assert t.abs().max() <= 2
