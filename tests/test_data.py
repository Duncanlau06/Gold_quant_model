"""Release-date handling of macro data."""
import numpy as np
import pandas as pd

from gold_quant.data import asof_align, assemble_dataset, fixed_release_dates, macro_transforms, parse_first_release
from gold_quant.synthetic import synthetic_raw


def test_fixed_release_dates_are_after_real_publication():
    jan = pd.DatetimeIndex(["2024-01-01"])
    # January 2024 CPI was published 2024-02-13, payrolls 2024-02-02
    assert fixed_release_dates("CPI", jan)[0] == pd.Timestamp("2024-02-20")
    assert fixed_release_dates("PAYROLLS", jan)[0] == pd.Timestamp("2024-02-12")
    # H.4.1: Wednesday level, released Thursday 16:30 ET, usable at Friday's close
    assert fixed_release_dates("FED_BS", pd.DatetimeIndex(["2024-01-03"]))[0] == pd.Timestamp("2024-01-05")


def test_asof_align_hides_values_until_available():
    cal = pd.bdate_range("2024-02-01", "2024-03-29")
    values = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2024-01-01", "2024-02-01"]))
    available = pd.DatetimeIndex(["2024-02-13", "2024-03-12"])
    out = asof_align(values, available, cal)
    assert out.loc[:"2024-02-12"].isna().all()
    assert (out.loc["2024-02-13":"2024-03-11"] == 1.0).all()
    assert (out.loc["2024-03-12":] == 2.0).all()


def test_asof_align_ignores_stale_late_release():
    # an older period published after a newer one must not overwrite it
    cal = pd.bdate_range("2025-11-03", "2025-12-31")
    values = pd.Series([10.0, 9.0], index=pd.DatetimeIndex(["2025-10-01", "2025-09-01"]))
    available = pd.DatetimeIndex(["2025-11-14", "2025-11-20"])
    out = asof_align(values, available, cal)
    assert (out.loc["2025-11-20":] == 10.0).all()


def test_parse_first_release_keeps_initial_print():
    payload = {"observations": [
        {"realtime_start": "2024-02-02", "realtime_end": "2024-03-07", "date": "2024-01-01", "value": "157000"},
        {"realtime_start": "2024-03-08", "realtime_end": "9999-12-31", "date": "2024-01-01", "value": "157229"},
        {"realtime_start": "2024-03-08", "realtime_end": "9999-12-31", "date": "2024-02-01", "value": "157500"},
        {"realtime_start": "2024-04-05", "realtime_end": "9999-12-31", "date": "2024-03-01", "value": "."},
    ]}
    df = parse_first_release(payload)
    assert list(df.index) == [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-02-01")]
    assert df.loc["2024-01-01", "value"] == 157000
    assert df.loc["2024-01-01", "released"] == pd.Timestamp("2024-02-02")


def test_cpi_yoy_uses_twelve_months_not_rows():
    idx = pd.date_range("2020-01-01", "2022-12-01", freq="MS").delete(30)  # one month never published
    cpi = pd.Series(100 * 1.01 ** np.arange(len(idx)), index=idx)
    yoy = macro_transforms("CPI", cpi)["cpi_yoy"]
    # each value compares with the same month a year earlier, so a gap creates NaN, not a 13-month change
    assert pd.Timestamp("2022-07-01") not in yoy.index  # the missing month itself
    assert pd.Timestamp("2023-07-01") not in yoy.index
    assert yoy.loc["2021-03-01"] == np.float64(100 * (cpi.loc["2021-03-01"] / cpi.loc["2020-03-01"] - 1))


def test_cash_rate_is_known_in_advance():
    ds = assemble_dataset(*synthetic_raw(end="2008-12-31", seed=2))
    expected = (ds.market["IRX"] / 100 / 252).shift(1)
    pd.testing.assert_series_equal(ds.rf.iloc[5:], expected.iloc[5:].clip(lower=0).rename("rf"))
