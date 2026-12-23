"""Round-4 macro family: no look-ahead, finds a planted signal, finds nothing in persistent noise."""
import numpy as np
import pandas as pd
import pytest

from gold_quant.r4 import events, gold_specific, macro, market_state, volatility
from gold_quant.r4 import harness as H
from gold_quant.r4 import models_macro as M
from gold_quant.r4.core import check_prefix_invariance, forward_targets

GROUPS, PER_GROUP = 6, 4
FIRST = "2006-01-02"
MONTH = 0.95 ** (1 / 21)  # the inputs' monthly autocorrelation is 0.95


def made_up_data(seed=0, effect=0.0, years=18) -> M.MacroData:
    """Slow features in six groups (four versions of one idea each) and a random-walk price. With
    ``effect`` > 0 the idea behind group g0 moves next month's return: ``effect`` is its correlation.
    Two features start late, some have gaps, half have an expected sign, the first 40% is a stand-in."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("1998-01-01", periods=int(years * 261))
    n = len(cal)
    shocks = rng.normal(size=(n, GROUPS * (1 + PER_GROUP))) * np.sqrt(1 - MONTH**2)
    slow = np.zeros_like(shocks)
    slow[0] = rng.normal(size=slow.shape[1])
    for t in range(1, n):
        slow[t] = MONTH * slow[t - 1] + shocks[t]
    idea, own = slow[:, :GROUPS], slow[:, GROUPS:]
    X = np.repeat(idea, PER_GROUP, axis=1) * 0.8 + own * 0.6
    X[: n // 3, 5] = X[: n // 2, 10] = np.nan
    X[rng.random(n) < 0.05, 7] = np.nan
    r = 0.01 * (rng.normal(size=n) + effect / np.sqrt(21) * np.r_[0.0, idea[:-1, 0]])
    names = [f"g{i // PER_GROUP}_{i % PER_GROUP}" for i in range(X.shape[1])]
    group = [f"g{i // PER_GROUP}" for i in range(X.shape[1])]
    table = pd.DataFrame({"group": group, "sign": [1, 0] * (len(names) // 2), "theme": [g if g < "g3" else "rest" for g in group]}, index=names)
    return M.MacroData(pd.DataFrame(X, cal, names), pd.Series(100 * np.exp(np.cumsum(r)), cal), pd.Series(0.0, cal),
                       pd.Series(np.arange(n) < 0.4 * n, cal), table)


def skill(data, spec, first=FIRST):
    s = M.walk_forward(data, spec, first)
    return H.rank_ic(s, forward_targets(data.close, 21, data.rf)["y"].reindex(s.index), 21, n_boot=300)


# ---------------------------------------------------------------- no look-ahead
@pytest.mark.parametrize("spec", [*M.CONFIGS.values(), M.Spec("group"), M.Spec("vote", window=None), M.Spec("pls", components=2)],
                         ids=[*M.CONFIGS, "group", "vote", "pls"])
def test_scores_do_not_change_when_later_data_is_removed(spec):
    check_prefix_invariance(lambda d: M.walk_forward(d, spec, FIRST), made_up_data(years=14), "2010-06-15")


def test_the_check_catches_a_leak(monkeypatch):
    """The same check fails if training uses outcomes that were not known yet."""
    monkeypatch.setattr(M, "trainable", lambda end, refit: end <= refit + pd.offsets.BDay(120))
    with pytest.raises(AssertionError, match="change when later data is removed"):
        check_prefix_invariance(lambda d: M.walk_forward(d, M.CONFIGS[M.PRIMARY], FIRST), made_up_data(years=14), "2010-06-15")


def test_zscores_use_the_past_and_do_not_blow_up_in_quiet_times():
    X = made_up_data(years=8).X
    for window in (1260, None):
        full, cut = M.zscores(X, window), X.index[1500]
        pd.testing.assert_frame_equal(full.loc[:cut], M.zscores(X.loc[:cut], window))
        assert full.abs().max().max() <= 3 and full.iloc[:251].isna().all().all()
    rate = pd.Series(np.r_[np.random.default_rng(0).normal(0, 1, 1500), np.zeros(1500), 0.05], name="rate").to_frame()
    assert abs(M.zscores(rate).iloc[-1, 0]) < 0.2  # five years without a move, then a tiny one


# --------------------------------------------------------- signal and no signal
@pytest.mark.parametrize("name", ["bayes_groups", "shrunk_slopes"])
def test_finds_a_planted_signal_in_one_group(name):
    data, trace = made_up_data(seed=1, effect=0.35), []
    got = skill(data, M.CONFIGS[name])
    assert got["ic"] > 0.15 and got["p"] < 0.01
    M.walk_forward(data, M.CONFIGS[name], FIRST, trace=trace)
    weight = trace[-1][1].abs().groupby(data.table["group"]).sum()
    assert weight.idxmax() == "g0" and weight["g0"] > 2 * weight.drop("g0").max()


def test_finds_nothing_in_persistent_noise():
    """The trap of this family: slow inputs and overlapping outcomes. A fit on the full sample "explains"
    pure noise; the walk-forward scores of the same model must not."""
    runs, in_sample = [], []
    for seed in range(100, 124):
        data = made_up_data(seed, years=16)
        runs.append(skill(data, M.CONFIGS[M.PRIMARY]))
        y = forward_targets(data.close, 21)["y"]
        Z = M.zscores(data.X).fillna(0.0)[y.notna()]
        fit = Z @ np.linalg.lstsq(Z.to_numpy(), y.dropna().to_numpy(), rcond=None)[0]
        in_sample.append(H.rank_ic(fit, y, 21, n_boot=100))
    ic = np.array([r["ic"] for r in runs])
    assert np.mean([r["p"] < 0.05 for r in in_sample]) > 0.9 and np.mean([r["ic"] for r in in_sample]) > 0.2
    assert abs(ic.mean()) < 3 * ic.std(ddof=1) / np.sqrt(len(ic))  # centred on zero
    assert sum(r["p"] < 0.05 for r in runs) <= 5  # about one in twenty is expected, 6 of 24 has odds below 1 in 1000


# --------------------------------------------------------------------- the fit
def weighted_example(seed=0, n=600, p=6):
    rng = np.random.default_rng(seed)
    Z = np.cumsum(rng.normal(size=(n, p)), axis=0) * 0.1 + rng.normal(size=(n, p))  # trending, so means matter
    Z[:150, 1] = Z[:320, 2] = np.nan
    Z[rng.random(n) < 0.1, 3] = np.nan
    y = rng.normal(size=n) + 0.3 * Z[:, 0]
    y[:40] = np.nan
    source = (np.arange(n) >= 250).astype(int)
    return Z, y, np.where(source == 0, 0.6, 1.0), source


def centred_by_hand(Z, y, w, source):
    ok = np.isfinite(Z) & np.isfinite(y)[:, None]
    C = np.zeros_like(Z)
    for s in (0, 1):
        for j in range(Z.shape[1]):
            r = ok[:, j] & (source == s)
            if r.any():
                C[r, j] = Z[r, j] - np.average(Z[r, j], weights=w[r])
    return C, np.where(np.isfinite(y), y, 0.0)


def test_running_sums_equal_direct_sums_with_gaps_and_late_starts():
    Z, y, w, source = weighted_example()
    m = M._Moments(Z, y, w, source, joint=True)
    for k in (150, 260, 600):
        m.extend(k)
    C, y0 = centred_by_hand(Z, y, w, source)
    zy, zz, mean = m.centred()
    np.testing.assert_allclose(m.gram(), (C * w[:, None]).T @ C, atol=1e-9)
    np.testing.assert_allclose(zy, (C * w[:, None]).T @ y0, atol=1e-9)
    np.testing.assert_allclose(zz, np.diag(m.gram()), atol=1e-9)
    ok = np.isfinite(Z[:, 2]) & np.isfinite(y)
    assert mean[2] == pytest.approx(np.average(Z[ok, 2], weights=w[ok]))


def test_primary_is_the_posterior_of_a_regression_with_equal_room_for_each_group():
    Z, y, w, source = weighted_example()
    groups = np.array(["a", "a", "a", "b", "b", "c"])
    m = M._Moments(Z, y, w, source, joint=True)
    m.extend(len(y))
    spec = M.CONFIGS[M.PRIMARY]
    got = M.slopes(spec, m, np.zeros(6), groups)
    variance = spec.prior_r2 / 3 / np.array([3, 3, 3, 2, 2, 1])  # of each coefficient; sums to prior_r2
    assert variance.sum() == pytest.approx(spec.prior_r2)
    C, y0 = centred_by_hand(Z, y, w, source)
    k = np.sqrt(w / spec.horizon)  # overlapping outcomes: 21 days count as one observation
    rows, rhs = np.vstack([C * k[:, None], np.diag(variance**-0.5)]), np.r_[y0 * k, np.zeros(6)]
    np.testing.assert_allclose(got, np.linalg.lstsq(rows, rhs, rcond=None)[0], rtol=1e-6)


def test_shrunk_slopes_respect_expected_signs():
    Z, y, w, source = weighted_example()
    m = M._Moments(Z, y, w, source, joint=False)
    m.extend(len(y))
    sign = np.array([-1.0, 1, 0, 1, -1, 0])  # feature 0 truly has a positive effect
    spec = M.CONFIGS["shrunk_slopes"]
    b = M.slopes(spec, m, sign, None)
    zy, zz, _ = m.centred()
    assert zy[0] > 0 and b[0] == 0 and (b * sign >= 0).all()
    free = (zy / 21 + spec.prior_months * spec.prior_ic * sign) / (zz / 21 + spec.prior_months)
    np.testing.assert_allclose(b[2:], np.where(free * sign < 0, 0, free)[2:])


def test_each_group_counts_once_however_many_features_it_has():
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"group": list("aaabbcddd"), "theme": list("xxxxxxyyy")}, index=[f"f{i}" for i in range(9)])
    Z = pd.DataFrame(rng.normal(size=(50, 9)), columns=table.index).mask(rng.random((50, 9)) < 0.3)
    by_group = Z.T.groupby(table["group"]).mean()
    by_theme = by_group.groupby(pd.Series({"a": "x", "b": "x", "c": "x", "d": "y"})).mean()
    for levels, want in (((), Z.mean(axis=1)), (("group",), by_group.mean()), (("group", "theme"), by_theme.mean())):
        W = M.averaging_weights(Z.notna().to_numpy(), table, levels)
        np.testing.assert_allclose((Z.fillna(0.0).to_numpy() * W).sum(axis=1), want.fillna(0.0), atol=1e-12)


# ------------------------------------------------------- features and priors
def test_feature_table_leaves_out_gold_trend_and_signs_that_came_later():
    published_later = ["evt_season_autumn", "gld_cot_oi_growth_13w", "gld_skew_63d"]  # papers of 2013, 2012 and 2018
    specs = [s for mod in (macro, market_state, gold_specific, events, volatility) for s in mod.SPECS]
    docs = pd.DataFrame([vars(s) for s in specs]).set_index("name")
    table = M.feature_table(docs)
    assert not set(table["group"]) & set(M.TREND_GROUPS) and not set(table.index) & set(M.TREND_LOOKALIKES)
    assert (table.loc[[*published_later, *M.SIGN_REMOVED], "sign"] == 0).all()
    assert (docs.loc[list(M.SIGN_REMOVED), "sign"] != 0).all()  # each of them had a sign to remove
    kept = table.index[table["sign"] != 0]
    assert (table.loc[kept, "sign"] == docs.loc[kept, "sign"]).all() and table["theme"].notna().all()
