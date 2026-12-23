"""Release rules and point-in-time behaviour of the round-4 macro module (offline)."""
import numpy as np
import pandas as pd
import pytest

from gold_quant.r4 import macro
from gold_quant.r4.core import AS_OF, RawStore, check_point_in_time


def day(s):
    return pd.Timestamp(s)


def visible(table, ref, on):
    """Is the row dated ``ref`` public at the close of ``on``?"""
    data = pd.DataFrame({"v": [1.0]}, index=pd.DatetimeIndex([ref]))
    return len(macro.make_table(table, data).truncate(on).data) == 1


@pytest.mark.parametrize("table, ref, hidden, shown", [
    ("mac_rates", "2010-01-08", "2010-01-08", "2010-01-11"),
    ("mac_tp", "2010-01-04", "2010-01-13", "2010-01-14"),
    ("mac_cpi", "2010-01-01", "2010-02-26", "2010-03-01"),
    ("mac_labor", "2010-01-01", "2010-02-11", "2010-02-12"),
    ("mac_h41", "2010-01-06", "2010-01-07", "2010-01-08"),
    ("mac_h41", "2010-11-24", "2010-11-26", "2010-11-29"),  # Thanksgiving week
    ("mac_claims", "2010-01-02", "2010-01-07", "2010-01-08"),
    ("mac_m2", "2010-01-01", "2010-02-26", "2010-03-01"),
    ("mac_usd", "2010-01-04", "2010-01-12", "2010-01-13"),
    ("mac_usd", "2010-01-08", "2010-01-12", "2010-01-13"),
    ("mac_gdp", "2010-01-01", "2010-04-30", "2010-05-05"),
    # shutdowns
    ("mac_labor", "2013-09-01", "2013-10-21", "2013-10-23"),
    ("mac_cpi", "2013-09-01", "2013-10-29", "2013-11-01"),
    ("mac_labor", "2025-09-01", "2025-10-31", "2025-11-21"),
    ("mac_labor", "2025-11-01", "2025-12-15", "2025-12-17"),
    ("mac_cpi", "2025-09-01", "2025-10-31", "2025-11-28"),
    ("mac_claims", "2025-10-04", "2025-10-31", "2025-11-24"),
    ("mac_pce", "2018-12-01", "2019-02-28", "2019-03-04"),
    ("mac_deficit", "2018-12-01", "2019-02-12", "2019-02-20"),
])
def test_release_dates(table, ref, hidden, shown):
    assert not visible(table, ref, hidden)
    assert visible(table, ref, shown)


def test_release_dates_never_run_backwards():
    for table in macro.SERIES:
        ref = pd.date_range("2012-01-01", "2026-11-01", freq="MS")
        assert macro.release_dates(table, ref).is_monotonic_increasing


def made_up_store(seed=0):
    rng = np.random.default_rng(seed)
    freq = {"mac_rates": "B", "mac_tp": "B", "mac_h41": "W-WED", "mac_custody": "W-WED", "mac_cpi": "MS",
            "mac_pce": "MS", "mac_labor": "MS", "mac_claims": "W-SAT", "mac_indpro": "MS", "mac_umich": "MS",
            "mac_m2": "MS", "mac_deficit": "MS", "mac_gdp": "QS", "mac_usd": "B", "mac_epu": "D",
            "mac_intl": "MS", "mac_ecb": "W-FRI", "mac_boj": "MS", "mac_gpr": "D"}
    first = {"DFII5": "2003-01-01", "DFII10": "2003-01-01", "T10YIE": "2003-01-01", "T5YIFR": "2003-01-01",
             "DTWEXBGS": "2006-01-01", "WMTSECL1": "2007-07-01"}
    tables = {}
    for table, rule in freq.items():
        idx = pd.date_range("1998-01-01", "2012-12-31", freq=rule)
        cols = list(macro.SERIES.get(table, ("GPRD",))) + (["RRPONTSYD"] if table == "mac_h41" else [])
        data = pd.DataFrame({c: 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))) for c in cols}, index=idx)
        if table == "mac_h41":
            data["WALCL"] *= 1e4
            data["RRPONTSYD"] /= 100
        if table == "mac_deficit":
            data = -data
        for c in data.columns.intersection(first):
            data.loc[data.index < first[c], c] = np.nan
        tables[table] = macro.make_table(table, data)
    return RawStore(pd.bdate_range("2000-08-30", "2012-12-31"), tables)


def test_build_matches_specs_and_has_no_look_ahead():
    store = made_up_store()
    X = macro.build(store)
    assert list(X.columns) == [s.name for s in macro.SPECS]
    assert 35 <= X.shape[1] <= 50
    assert all(s.sign in (-1, 0, 1) and s.why for s in macro.SPECS)
    assert X.loc["2010-01-01":].notna().mean().min() > 0.95
    check_point_in_time(macro.build, store, cutoffs=["2003-03-03", "2006-02-15", "2007-09-03", "2009-07-21"])


def test_cpi_value_appears_on_its_release_day():
    store = made_up_store()
    cpi = store["mac_cpi"]["CPIAUCSL"]
    yoy = lambda m: 100 * (cpi[day(m)] / cpi[day(m) - pd.DateOffset(years=1)] - 1)
    x = macro.build(store)["mac_cpi_yoy"]
    assert x[day("2010-02-26")] == pytest.approx(yoy("2009-12-01"))
    assert x[day("2010-03-01")] == pytest.approx(yoy("2010-01-01"))


def test_discontinued_series_goes_missing():
    store = made_up_store()
    t = store.tables["mac_tp"]
    store.tables["mac_tp"] = t.truncate("2009-06-30")
    x = macro.build(store)["mac_term_premium_chg_63"]
    assert np.isfinite(x[day("2009-07-01")]) and np.isnan(x[day("2009-09-01")])


@pytest.mark.skipif(not (macro.CACHE / "gpr_daily.csv").exists(), reason="no cached data")
def test_cached_tables_respect_the_last_day():
    tables = macro.load(pd.bdate_range("2000-08-30", AS_OF))
    assert all(t.data.index.max() <= AS_OF for t in tables.values())
