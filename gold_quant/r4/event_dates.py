"""Static event tables for round 4, and what was known about them on each day.

Every scheduled event is a row ``(date, known_from, hidden_from)``: at the close of day t it
is visible when ``known_from <= t < hidden_from``. That is how a meeting that was cancelled,
or a report that a shutdown postponed, keeps its original date until the day the change
became public. Unscheduled events are listed separately and are never visible in advance.

Sources and verification: reports/round4/data_events.md.
"""
from __future__ import annotations

import pandas as pd

ALWAYS = pd.Timestamp("1990-01-01")
NEVER = pd.Timestamp("2100-01-01")

# --------------------------------------------------------------------------- FOMC
# Decision day (last day) of each scheduled meeting, month-day by year.
_FOMC = {
    2000: "02-02 03-21 05-16 06-28 08-22 10-03 11-15 12-19",
    2001: "01-31 03-20 05-15 06-27 08-21 10-02 11-06 12-11",
    2002: "01-30 03-19 05-07 06-26 08-13 09-24 11-06 12-10",
    2003: "01-29 03-18 05-06 06-25 08-12 09-16 10-28 12-09",
    2004: "01-28 03-16 05-04 06-30 08-10 09-21 11-10 12-14",
    2005: "02-02 03-22 05-03 06-30 08-09 09-20 11-01 12-13",
    2006: "01-31 03-28 05-10 06-29 08-08 09-20 10-25 12-12",
    2007: "01-31 03-21 05-09 06-28 08-07 09-18 10-31 12-11",
    2008: "01-30 03-18 04-30 06-25 08-05 09-16 10-29 12-16",
    2009: "01-28 03-18 04-29 06-24 08-12 09-23 11-04 12-16",
    2010: "01-27 03-16 04-28 06-23 08-10 09-21 11-03 12-14",
    2011: "01-26 03-15 04-27 06-22 08-09 09-21 11-02 12-13",
    2012: "01-25 03-13 04-25 06-20 08-01 09-13 10-24 12-12",
    2013: "01-30 03-20 05-01 06-19 07-31 09-18 10-30 12-18",
    2014: "01-29 03-19 04-30 06-18 07-30 09-17 10-29 12-17",
    2015: "01-28 03-18 04-29 06-17 07-29 09-17 10-28 12-16",
    2016: "01-27 03-16 04-27 06-15 07-27 09-21 11-02 12-14",
    2017: "02-01 03-15 05-03 06-14 07-26 09-20 11-01 12-13",
    2018: "01-31 03-21 05-02 06-13 08-01 09-26 11-08 12-19",
    2019: "01-30 03-20 05-01 06-19 07-31 09-18 10-30 12-11",
    2020: "01-29 04-29 06-10 07-29 09-16 11-05 12-16",  # March: see _CHANGED
    2021: "01-27 03-17 04-28 06-16 07-28 09-22 11-03 12-15",
    2022: "01-26 03-16 05-04 06-15 07-27 09-21 11-02 12-14",
    2023: "02-01 03-22 05-03 06-14 07-26 09-20 11-01 12-13",
    2024: "01-31 03-20 05-01 06-12 07-31 09-18 11-07 12-18",
    2025: "01-29 03-19 05-07 06-18 07-30 09-17 10-29 12-10",
    2026: "01-28 03-18 04-29 06-17 07-29 09-16 10-28 12-09",
    2027: "01-27 03-17 04-28 06-09 07-28 09-15",  # October to December: see _CHANGED
}
_REVISED_2027 = pd.Timestamp("2026-11-12")  # October became strategy-only, December moved to November
_CHANGED = [
    ("2020-03-18", ALWAYS, "2020-03-15"),  # cancelled by the Sunday meeting of 15 March
    ("2027-10-27", ALWAYS, _REVISED_2027),
    ("2027-12-08", ALWAYS, _REVISED_2027),
    ("2027-11-17", _REVISED_2027, NEVER),
]

# Rate decisions taken between scheduled meetings, by the day they were announced.
FOMC_UNSCHEDULED = pd.DatetimeIndex(
    ["2001-01-03", "2001-04-18", "2001-09-17", "2008-01-22", "2008-10-08", "2020-03-03", "2020-03-15"])


def _rows(rows) -> pd.DataFrame:
    out = pd.DataFrame(rows, columns=["date", "known_from", "hidden_from"])
    return out.apply(pd.to_datetime).sort_values("date").reset_index(drop=True)


def fomc_schedule() -> pd.DataFrame:
    rows = [(f"{y}-{md}", ALWAYS, NEVER) for y, s in _FOMC.items() for md in s.split()]
    return _rows(rows + _CHANGED)


# ------------------------------------------------------------- employment report
def _third_friday_after_reference_week(year: int, month: int) -> pd.Timestamp:
    d = pd.Timestamp(year, month, 12)
    saturday = d + pd.Timedelta(days=(5 - d.dayofweek) % 7)  # week runs Sunday to Saturday
    return saturday + pd.Timedelta(days=6 + 14)


def jobs_rule(year: int, month: int) -> pd.Timestamp:
    """Scheduled release day of the report for reference month ``month``."""
    d = _third_friday_after_reference_week(year, month)
    if d.month == 1 and d.day <= 3:  # turn of the year: one week later
        return d + pd.Timedelta(days=7)
    if d.month == 7 and d.day in (3, 4):  # Independence Day (observed): the Thursday before
        return pd.Timestamp(d.year, 7, 3 if d.day == 4 else 2)
    return d


# rule date -> (day the old date was given up, day the new date was announced, new date)
_JOBS_DELAYED = {
    "2013-10-04": ("2013-10-01", "2013-10-17", "2013-10-22"),
    "2013-11-01": ("2013-10-01", "2013-10-17", "2013-11-08"),
    "2025-10-03": ("2025-10-01", "2025-11-14", "2025-11-20"),
    "2025-11-07": ("2025-10-01", None, None),  # October report never published on its own
    "2025-12-05": ("2025-10-01", "2025-11-21", "2025-12-16"),
    "2026-02-06": ("2026-02-02", "2026-02-05", "2026-02-11"),
}


def jobs_schedule() -> pd.DataFrame:
    rows = []
    for ref in pd.date_range("1999-12-01", "2027-12-01", freq="MS"):
        d = jobs_rule(ref.year, ref.month)
        change = _JOBS_DELAYED.get(f"{d:%Y-%m-%d}")
        if change is None:
            rows.append((d, ALWAYS, NEVER))
            continue
        hidden, announced, new = change
        rows.append((d, ALWAYS, hidden))
        if new is not None:
            rows.append((new, announced, NEVER))
    return _rows(rows)


def held(schedule: pd.DataFrame) -> pd.DatetimeIndex:
    """Dates on which a scheduled event actually took place (rows never withdrawn before them)."""
    return pd.DatetimeIndex(schedule.loc[schedule["hidden_from"] > schedule["date"], "date"])


# --------------------------------------------------------------- demand calendar
LUNAR_NEW_YEAR = pd.DatetimeIndex("""
2000-02-05 2001-01-24 2002-02-12 2003-02-01 2004-01-22 2005-02-09 2006-01-29 2007-02-18
2008-02-07 2009-01-26 2010-02-14 2011-02-03 2012-01-23 2013-02-10 2014-01-31 2015-02-19
2016-02-08 2017-01-28 2018-02-16 2019-02-05 2020-01-25 2021-02-12 2022-02-01 2023-01-22
2024-02-10 2025-01-29 2026-02-17 2027-02-06""".split())

DIWALI = pd.DatetimeIndex("""
2000-10-26 2001-11-14 2002-11-04 2003-10-25 2004-11-12 2005-11-01 2006-10-21 2007-11-09
2008-10-28 2009-10-17 2010-11-05 2011-10-26 2012-11-13 2013-11-03 2014-10-23 2015-11-11
2016-10-30 2017-10-19 2018-11-07 2019-10-27 2020-11-14 2021-11-04 2022-10-24 2023-11-12
2024-10-31 2025-10-20 2026-11-08 2027-10-29""".split())
