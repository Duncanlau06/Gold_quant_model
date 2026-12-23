"""Gold-specific features: parsing, availability rules and look-ahead, on made-up tables."""
import numpy as np
import pandas as pd
import pytest

from gold_quant.r4 import gold_specific as g
from gold_quant.r4.core import RawStore, RawTable, check_point_in_time

D = pd.Timestamp


def archive_sheet(rows):
    cols = ["Date", *g.ARCHIVE_COLUMNS]
    return pd.DataFrame([[d, *([v] * len(g.ARCHIVE_COLUMNS))] for d, v in rows], columns=cols)


def test_holiday_text_is_missing():
    out = g.parse_archive(archive_sheet([("24-Nov-2004", 5.0), ("25-Nov-2004", "US Holiday"),
                                         ("26-Nov-2004", "NYSE Closed"), ("29-Nov-2004", "HOLIDAY")]))
    assert list(out.index) == [D("2004-11-24")]
    sheet = archive_sheet([("24-Nov-2004", 5.0)])
    sheet[sheet.columns[6]] = "AWAITED"  # premium column
    assert np.isnan(g.parse_archive(sheet)["premium"].iloc[0])


def test_renamed_header_is_an_error():
    with pytest.raises(ValueError, match="Tonnes of Gold"):
        g.parse_archive(archive_sheet([("24-Nov-2004", 5.0)]).rename(columns={"Tonnes of Gold": "Tonnes"}))


def test_tonnes_are_not_visible_at_that_days_close():
    cal = pd.bdate_range("2020-03-02", "2020-03-13")
    table = g.trust_table(pd.DataFrame({"tonnes": np.arange(len(cal), dtype=float)}, index=cal))
    store = RawStore(cal, {"gld_trust": table})
    seen = store.align(store["gld_trust"]["tonnes"], "gld_trust")
    assert seen[D("2020-03-06")] == 3.0  # Friday close sees Thursday's tonnes, not Friday's (4)
    assert seen[D("2020-03-09")] == 4.0
    assert D("2020-03-06") not in store.truncate("2020-03-06")["gld_trust"].index


@pytest.mark.parametrize("report, first_use", [
    ("2024-06-04", "2024-06-11"),  # ordinary week: the Friday (7th) is too early
    ("2000-09-05", "2000-09-26"),  # reports every other week
    ("2013-10-08", "2013-11-29"),  # government shutdown
    ("2018-12-24", "2019-03-15"),
    ("2023-01-31", "2023-03-24"),  # ION incident
])
def test_cot_availability(report, first_use):
    assert g.cot_release(pd.DatetimeIndex([report]))[D(report)] == D(first_use)


def test_tuesday_report_is_not_visible_that_friday():
    reports = pd.DatetimeIndex(["2024-05-28", "2024-06-04"])
    store = RawStore(pd.bdate_range("2024-06-03", "2024-06-14"),
                     {"c": g.cot_table(pd.DataFrame({"oi": [1.0, 2.0]}, index=reports))})
    seen = store.align(store["c"]["oi"], "c")
    assert seen[D("2024-06-07")] == 1.0  # Friday of the report week
    assert seen[D("2024-06-10")] == 1.0
    assert seen[D("2024-06-11")] == 2.0


def made_up_store(seed=0):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2003-01-01", "2008-12-31")
    n = len(cal)
    close = 40 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = close * np.exp(rng.normal(0, 0.003, n))
    is_gld = (cal >= "2004-11-18").astype(float)
    gold = pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.004,
                         "low": np.minimum(open_, close) * 0.996, "close": close, "is_gld": is_gld}, index=cal)
    days = cal[is_gld == 1]
    m = len(days)
    oz = np.full(m, 0.095)
    nav = close[-m:] * np.exp(rng.normal(0, 0.002, m))
    ounces = 2e7 * np.exp(np.cumsum(rng.normal(0, 0.005, m)))
    trust = pd.DataFrame({"close": close[-m:], "oz_per_share": oz, "nav": nav, "indicative": close[-m:],
                          "mid": close[-m:], "premium": rng.normal(0, 0.1, m),
                          "volume": rng.lognormal(15, 0.4, m), "ounces": ounces, "tonnes": ounces / 32150.7}, index=days)
    weeks = pd.date_range("2000-01-04", "2008-12-30", freq="W-TUE")
    tables = {"gold": RawTable.daily(gold, 0), "gld_trust": g.trust_table(trust)}
    for name, (_, _, columns, _first) in g.COT_TABLES.items():
        vals = rng.uniform(100, 200, (len(weeks), len(columns)))
        frame = pd.DataFrame(vals, index=weeks, columns=list(columns.values()))
        frame["oi"] = rng.uniform(1000, 2000, len(weeks))
        tables[name] = g.cot_table(frame.loc["2006-01-01":] if name == "gld_cot_disagg" else frame)
    return RawStore(cal, tables)


def test_features_are_point_in_time_and_documented():
    store = made_up_store()
    X = g.build(store)
    assert list(X.columns) == [s.name for s in g.SPECS]
    assert 25 <= X.shape[1] <= 40
    assert X.iloc[-1].notna().all()
    assert all(s.sign in (-1, 0, 1) and s.why for s in g.SPECS)
    cuts = ["2004-11-30", "2006-07-07", "2007-03-02", "2008-06-13"]
    check_point_in_time(g.build, store, cutoffs=cuts)


def test_session_features_start_after_the_fund():
    X = g.build(made_up_store())
    cols = [c for c in X if any(k in c for k in ("overnight", "ny_session", "tug", "close_location"))]
    assert X.loc[:"2004-11-18", cols].isna().all().all()
    assert X["gld_skew_63d"].loc["2003-06-30":].notna().all()


def test_stale_fix_is_left_out():
    days = pd.bdate_range("2019-01-01", periods=30)
    d = pd.DataFrame({"close": 100.0, "oz_per_share": 0.095, "nav": 100.0 + np.arange(30), "indicative": 110.0,
                      "premium": 0.0, "volume": 1e6, "ounces": 2e7, "tonnes": 600.0}, index=days)
    base = g._trust_features(d)["gld_fix_to_close_21d"].iloc[-1]
    d.loc[days[-1], "nav"] = d["nav"].iloc[-2]  # London holiday: previous fix repeated
    got = g._trust_features(d)["gld_fix_to_close_21d"].iloc[-1]
    used = np.log(110.0 / d["nav"].iloc[-21:-1]).mean() * 21
    assert got == pytest.approx(used) and got != pytest.approx(base)


def test_disaggregated_report_is_unknown_before_its_first_publication():
    weeks = pd.date_range("2006-06-13", "2010-03-30", freq="W-TUE")
    a = g.cot_table(pd.DataFrame({"oi": 1.0}, index=weeks), g.DISAGG_HISTORY).available
    assert a.min() == pd.Timestamp("2009-10-21") and a.is_monotonic_increasing
    assert a.loc["2010-01-05"] == pd.Timestamp("2010-01-12")  # later reports keep the weekly rule
