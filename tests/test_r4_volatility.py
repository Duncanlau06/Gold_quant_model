import numpy as np
import pandas as pd
import pytest

from gold_quant.r4 import volatility as vol
from gold_quant.r4.core import RawStore, RawTable, check_point_in_time, check_prefix_invariance


@pytest.fixture(scope="module")
def store():
    rng = np.random.default_rng(0)
    cal = pd.bdate_range("2003-01-01", "2010-03-31")
    n = len(cal)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = close * np.exp(rng.normal(0, 0.004, n))
    gold = pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.004,
                         "low": np.minimum(open_, close) * 0.996, "close": close,
                         "is_gld": (cal >= "2004-11-18").astype(float)}, index=cal)
    tables = {"gold": RawTable.daily(gold, 0)}
    for name in (*vol.YAHOO, "vol_vix3m"):
        x = pd.Series(20 * np.exp(0.3 * np.sin(np.arange(n) / 40) + rng.normal(0, 0.05, n)), index=cal)
        if name == "vol_gvz":
            x = x.loc["2005-06-01":]
        tables[name] = RawTable.daily(x.rename("close"), 1)
    return RawStore(cal, tables)


def test_features_match_specs_and_pass_look_ahead(store):
    X = vol.build(store)
    assert list(X.columns) == [s.name for s in vol.SPECS]
    assert 25 <= len(vol.SPECS) <= 35
    assert X.iloc[-1].notna().all()
    check_point_in_time(vol.build, store)


def test_semivariances_add_up(store):
    r = np.log(store["gold"]["close"]).diff()
    pos, neg = vol.semivariance(r, 21)
    pd.testing.assert_series_equal(pos + neg, (r**2).rolling(21).mean(), check_names=False)


def test_forecasts_are_positive_complete_and_prefix_invariant(store):
    fc = vol.forecasts(store)
    assert list(fc.columns) == list(vol.FORECASTS)
    assert fc.notna().all().all() and (fc > 0).all().all()
    s = vol.vol_forecast(store)
    assert s.index[0] == pd.Timestamp("2008-12-04") and s.index.equals(store.calendar[store.calendar >= s.index[0]])
    check_prefix_invariance(lambda st: vol.forecasts(st), store, "2009-07-15")
