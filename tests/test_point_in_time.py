"""No look-ahead: features and labels only use what was known at the time."""
import numpy as np
import pandas as pd
import pytest

from gold_quant.data import assemble_dataset
from gold_quant.features import make_features, make_labels
from gold_quant.synthetic import synthetic_raw


def _truncate(yahoo, fred_daily, macro_raw, cutoff):
    """Inputs as they existed at the close of `cutoff`."""
    y = yahoo.loc[:cutoff]
    f = {k: s.loc[:cutoff] for k, s in fred_daily.items()}
    m = {}
    for k, (values, released) in macro_raw.items():
        known = pd.DatetimeIndex(released) <= cutoff
        m[k] = (values[known], pd.DatetimeIndex(released)[known])
    return y, f, m


@pytest.mark.parametrize("cutoff", ["2009-03-09", "2011-08-22", "2014-12-31"])
def test_features_unchanged_when_future_data_is_removed(cutoff):
    cutoff = pd.Timestamp(cutoff)
    raw = synthetic_raw(end="2016-06-30", seed=3)
    full = make_features(assemble_dataset(*raw))
    past = make_features(assemble_dataset(*_truncate(*raw, cutoff)))
    common = past.index[past.index <= cutoff]
    assert len(common) > 1000
    pd.testing.assert_frame_equal(full.loc[common], past.loc[common], rtol=1e-12, atol=1e-12)


def test_labels_look_forward_exactly_horizon_days():
    idx = pd.bdate_range("2020-01-01", periods=30)
    price = pd.Series(np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 30))), index=idx)
    rf = pd.Series(0.0001, index=idx)
    lab = make_labels(price, rf, horizon=5)
    t = 10
    fwd = np.log(price.iloc[t + 5] / price.iloc[t])
    assert lab["fwd_ret"].iloc[t] == pytest.approx(fwd)
    assert lab["fwd_excess"].iloc[t] == pytest.approx(fwd - 5 * np.log1p(0.0001))
    assert lab["label"].iloc[t] == float(fwd - 5 * np.log1p(0.0001) > 0)
    # the last `horizon` labels are unknown, not "down"
    assert lab["label"].iloc[-5:].isna().all()
    assert lab["label"].iloc[:-5].notna().all()


def test_cross_asset_features_are_lagged_one_extra_day():
    raw = synthetic_raw(end="2010-12-31", seed=5)
    ds = assemble_dataset(*raw)
    lag0 = make_features(ds, cross_asset_lag=0)
    lag1 = make_features(ds, cross_asset_lag=1)
    pd.testing.assert_series_equal(lag1["dxy_ret_21"], lag0["dxy_ret_21"].shift(1))
    # gold's own features are known at the close and are not lagged
    pd.testing.assert_series_equal(lag1["gld_ret_21"], lag0["gld_ret_21"])
