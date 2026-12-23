"""Event and calendar features: known dates, what was visible when, and no look-ahead."""
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from gold_quant.r4 import event_dates as ed
from gold_quant.r4 import events as ev
from gold_quant.r4.core import RawStore, RawTable, check_point_in_time

# Every change of the Fed's target in FRED (DFEDTAR to 2008, DFEDTARU after), 2000 to 2026.
TARGET_CHANGES = """
2000-02-02 2000-03-21 2000-05-16 2001-01-03 2001-01-31 2001-03-20 2001-04-18 2001-05-15
2001-06-27 2001-08-21 2001-09-17 2001-10-02 2001-11-06 2001-12-11 2002-11-06 2003-06-25
2004-06-30 2004-08-10 2004-09-21 2004-11-10 2004-12-14 2005-02-02 2005-03-22 2005-05-03
2005-06-30 2005-08-09 2005-09-20 2005-11-01 2005-12-13 2006-01-31 2006-03-28 2006-05-10
2006-06-29 2007-09-18 2007-10-31 2007-12-11 2008-01-22 2008-01-30 2008-03-18 2008-04-30
2008-10-08 2008-10-29 2008-12-16 2015-12-16 2016-12-14 2017-03-16 2017-06-15 2017-12-14
2018-03-22 2018-06-14 2018-09-27 2018-12-20 2019-08-01 2019-09-19 2019-10-31 2020-03-04
2020-03-16 2022-03-17 2022-05-05 2022-06-16 2022-07-28 2022-09-22 2022-11-03 2022-12-15
2023-02-02 2023-03-23 2023-05-04 2023-07-27 2024-09-19 2024-11-08 2024-12-19 2025-09-18
2025-10-30 2025-12-11 2026-09-17 2026-12-10""".split()


def days(*x):
    return pd.DatetimeIndex(x)


@lru_cache(maxsize=1)
def store(start="2000-08-30", end="2026-12-21") -> RawStore:
    rng = np.random.default_rng(1)
    cal = pd.bdate_range(start, end)

    def walk():
        return pd.Series(100 * np.exp(np.cumsum(rng.standard_t(3, len(cal)) * 0.008)), index=cal)

    close = walk()
    gold = pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                         "is_gld": (cal >= "2004-11-18").astype(float)})
    y2 = pd.Series(3 + np.cumsum(rng.normal(0, 0.03, len(cal))), index=cal, name="y2")
    return RawStore(cal, {"gold": RawTable.daily(gold, 0),
                          "evt_dgs2": RawTable.daily(y2, 1),
                          "evt_spx": RawTable.daily(walk().rename("close"), 0)})


@lru_cache(maxsize=1)
def built() -> pd.DataFrame:
    return ev.build(store())


def test_specs_match_columns_and_signs():
    X = built()
    assert list(X.columns) == [s.name for s in ev.SPECS]
    assert 25 <= len(ev.SPECS) <= 35 and all(s.name.startswith("evt_") for s in ev.SPECS)
    assert {s.name for s in ev.SPECS if s.sign} == {"evt_season_gold", "evt_season_autumn"}


def test_every_target_change_is_on_or_just_after_a_listed_date():
    fomc = ed.held(ed.fomc_schedule()).union(ed.FOMC_UNSCHEDULED)
    for change in pd.to_datetime(TARGET_CHANGES):
        # one business day later, or Monday after a Sunday announcement
        assert any(d in fomc for d in (change, change - pd.offsets.BDay(1), change - pd.Timedelta(days=1))), change


def test_scheduled_fomc_count_and_known_dates():
    s = ed.held(ed.fomc_schedule())
    per_year = pd.Series(1, index=s).groupby(s.year).sum()
    # 2027: seven decisions, October is a strategy meeting
    assert per_year[2020] == per_year[2027] == 7 and (per_year.drop([2020, 2027]) == 8).all()
    for d in ["2008-12-16", "2013-09-18", "2015-12-16", "2024-11-07", "2026-12-09"]:
        assert pd.Timestamp(d) in s
    assert not ed.FOMC_UNSCHEDULED.isin(s).any()


def test_unscheduled_moves_are_invisible_beforehand():
    X = ev.proximity_features(days("2001-01-02", "2008-01-18", "2008-10-07", "2020-03-02"))
    # next *scheduled* meetings: 31 Jan 2001, 30 Jan 2008, 29 Oct 2008, 18 Mar 2020
    assert X["evt_fomc_days_to"].tolist() == [21, 8, 16, 12]
    assert not X["evt_fomc_next1"].any()


def test_march_2020_meeting_stays_scheduled_until_cancelled():
    X = ev.proximity_features(days("2020-03-13", "2020-03-16", "2020-03-17", "2020-04-29"))
    assert X["evt_fomc_days_to"].iloc[0] == 3 and X["evt_fomc_next5"].iloc[0] == 1
    assert X["evt_fomc_days_to"].iloc[1] == 32  # 29 April
    assert X["evt_fomc_days_to"].iloc[2] == 31
    assert X["evt_fomc_days_since"].iloc[1] == 33  # since 29 January: 18 March never happened
    assert X["evt_fomc_days_since"].iloc[3] == 0


def test_revised_2027_schedule_appears_only_when_announced():
    s = ed.fomc_schedule()
    before, _ = ev.neighbours(days("2026-11-11"), s[s["date"] >= "2027-10-01"])
    after, _ = ev.neighbours(days("2026-11-12"), s[s["date"] >= "2027-10-01"])
    assert before[0] == np.busday_count("2026-11-12", "2027-10-28")
    assert after[0] == np.busday_count("2026-11-13", "2027-11-18")


@pytest.mark.parametrize("ref, release", [
    ((2003, 6), "2003-07-03"), ((2009, 6), "2009-07-02"), ((2009, 12), "2010-01-08"),
    ((2012, 3), "2012-04-06"), ((2013, 12), "2014-01-10"), ((2019, 12), "2020-01-10"),
    ((2024, 10), "2024-11-01"), ((2024, 12), "2025-01-10"), ((2025, 6), "2025-07-03"),
    ((2025, 12), "2026-01-09"), ((2026, 4), "2026-05-08"), ((2026, 6), "2026-07-02"),
    ((2026, 11), "2026-12-04"), ((2026, 12), "2027-01-08")])
def test_jobs_rule(ref, release):
    assert ed.jobs_rule(*ref) == pd.Timestamp(release)


def test_jobs_shutdown_delays():
    held = ed.held(ed.jobs_schedule())
    for d in ["2013-10-22", "2013-11-08", "2025-11-20", "2025-12-16", "2026-02-11"]:
        assert pd.Timestamp(d) in held
    for d in ["2013-10-04", "2013-11-01", "2025-10-03", "2025-11-07", "2025-12-05", "2026-02-06"]:
        assert pd.Timestamp(d) not in held
    to, _ = ev.neighbours(days("2013-09-30", "2013-10-16", "2013-10-17"), ed.jobs_schedule())
    assert to[0] == 4  # still expected on 4 October
    assert to[1] > 20  # postponed, no new date yet
    assert to[2] == 3  # 22 October announced


def test_market_and_demand_calendar():
    f = ev.calendar_flags(days("2024-03-14", "2024-03-28", "2024-01-26", "2024-09-30", "2024-02-09"))
    assert f["evt_opex_week"].iloc[0] == 1  # 15 March 2024 is a third Friday
    assert f["evt_turn_of_month"].iloc[1] == 1  # next day is the last business day of March
    assert f["evt_first_notice"].iloc[2] == 1  # 31 January 2024, February contract
    assert f["evt_season_autumn"].iloc[3] == 0  # the next 21 days are all in October
    assert ev.calendar_flags(days("2024-08-30"))["evt_season_autumn"].iloc[0] == 1
    assert f["evt_lny_ahead"].iloc[4] == pytest.approx(44 / 45)


def test_event_reaction_timing():
    cal = pd.bdate_range("2003-01-01", periods=12)
    z = np.arange(12, dtype=float)
    y2 = pd.Series(np.arange(12) * 0.1, index=cal)
    avail = pd.Series(cal + pd.offsets.BDay(1), index=cal)
    for gld, at in [(np.ones(12), 3), (np.zeros(12), 4)]:  # afternoon news after the futures settle
        f = ev.reaction_features(cal, z, gld, y2, avail, cal[[3]], "fomc", True)
        assert f["evt_fomc_ret"].first_valid_index() == cal[at] and f["evt_fomc_ret"].iloc[at] == at
        assert f["evt_fomc_post2"].first_valid_index() == cal[at + 2]
        assert f["evt_fomc_dy2"].first_valid_index() == cal[4]  # yield: next business day
    sunday = ev.reaction_features(cal, z, np.ones(12), y2, avail, days("2003-01-05"), "fomc", True)
    assert sunday["evt_fomc_ret"].first_valid_index() == pd.Timestamp("2003-01-06")


def test_season_uses_earlier_years_only():
    cal = pd.bdate_range("2001-01-01", "2003-12-31")
    z = pd.Series(np.where(cal.year == 2001, 1.0, -5.0), index=cal)
    s = ev.season_feature(cal, z)
    assert s.loc[:"2001-10-31"].isna().all()
    assert s.loc["2002-03-01"] == pytest.approx(np.sqrt(21) / 11)  # one past year, prior of ten


def test_point_in_time():
    cutoffs = ["2001-01-03", "2008-10-07", "2008-10-08", "2012-05-15", "2013-10-10", "2020-03-13",
               "2020-03-16", "2025-11-17", "2026-11-11", "2026-12-01"]
    check_point_in_time(ev.build, store(), cutoffs=[pd.Timestamp(c) for c in cutoffs])
