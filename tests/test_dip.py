"""Round 6: buying dips, on made-up prices."""
import numpy as np
import pandas as pd
import pytest

from gold_quant.dip import CONDITIONS, confirmed, dip_trade, dips, positions

DAYS = pd.bdate_range("2003-01-01", periods=1600)


def made(seed=0):
    rng = np.random.default_rng(seed)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0002, 0.011, len(DAYS)))), DAYS)
    X = pd.DataFrame(rng.normal(size=(len(DAYS), 5)), DAYS, [*CONDITIONS, "a", "b"])
    return close, pd.Series(0.02 / 252, DAYS), X


def test_dip_opens_and_closes():
    c = pd.Series([100.0] * 63 + [94, 96, 99, 101, 94] + [94.0] * 70, pd.bdate_range("2020-01-01", periods=138))
    held = dip_trade(c, pd.Series(True, c.index))
    assert held.iloc[62] == 0 and held.iloc[63:66].tolist() == [1, 1, 1] and held.iloc[66] == 0  # back at 100: sold
    assert held.iloc[67] == 1 and dips(c).iloc[67]
    assert dip_trade(c, pd.Series(False, c.index)).sum() == 0


def test_two_of_three():
    X = pd.DataFrame([[-1, -1, 1], [-1, 1, 1], [-1, np.nan, -1]], columns=CONDITIONS)
    assert confirmed(X).tolist() == [True, False, True]


@pytest.mark.parametrize("version", ["dip_features", "dip_all", "dip_model", "dip trades alone", "gold strategy"])
def test_no_look_ahead(version):
    close, rf, X = made()
    cut = DAYS[1200]
    other, _, other_X = made(1)
    c2 = close.where(close.index <= cut, other * 2)
    X2 = X.copy()
    X2.loc[X2.index > cut] = other_X.loc[other_X.index > cut]
    a, b = positions(close, rf, X, version), positions(c2, rf, X2, version)
    pd.testing.assert_series_equal(a.loc[:cut], b.loc[:cut])
    assert a.dropna().between(0, 1).all()


def test_versions_add_to_the_gold_strategy():
    close, rf, X = made()
    gold = positions(close, rf, X, "gold strategy").dropna()
    for v in ("dip_features", "dip_all", "dip_model"):
        p = positions(close, rf, X, v).loc[gold.index]
        assert (p >= gold - 1e-12).all()
    assert positions(close, rf, X, "dip_model").sum() > gold.sum()  # the model does get trained and buys
