"""Event and calendar features: central-bank meetings, economic releases, gold's reaction to
them, large moves and their aftermath, seasonality and the demand and market calendars.

Look-ahead rules used here:

* Distances to and from events are counted in Monday-to-Friday days from the date alone, never
  by counting rows of ``store.calendar``, so truncating the data cannot change them. (Exchange
  holidays therefore count as days.)
* Only events visible on day t (see ``event_dates``) enter a forward-looking feature.
* Features ending in "next..." describe the days *after* t, which the score formed at the close
  of t earns.
* Reactions use returns up to t; the 2-year yield is usable one business day later.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import load_fred, load_yahoo
from . import event_dates as ed
from .core import AS_OF, FeatureSpec, RawStore, RawTable, ewma_vol

CACHE_NAME = "events"
DECAY_HALF_LIFE = 10.0  # trading days, for event reactions
SHOCK_HALF_LIFE = 21.0
SHOCK_SD = 3.0
SEASON_PRIOR_YEARS = 10.0  # shrinkage of the seasonal mean towards zero
HOLIDAY_WINDOW = 45  # calendar days
CAP = 40  # business days, for distances to events
DAY = np.timedelta64(1, "D")

_GOLD = "Yahoo GLD / GC=F"
_SAME = "known at the same day's close"
_SCHED = "schedule published in advance"


def _s(name, group, why, sign=0, source=_GOLD, lag=_SAME):
    return FeatureSpec(name, group, source, lag, why, sign)


def _proximity(name, why):
    return _s(name, "event_proximity", why, source="static event tables", lag=_SCHED)


def _calendar(name, group, why, sign=0):
    return _s(name, group, why, sign, source="static calendar rule", lag="known in advance")


_Y2 = "FRED DGS2 and " + _GOLD
_NEXT_BDAY = "yield usable the next business day"

SPECS = [
    _proximity("evt_fomc_days_to", "Positions and uncertainty build ahead of a scheduled Fed decision."),
    _proximity("evt_fomc_days_since", "Information from the last decision is absorbed over the following weeks."),
    _proximity("evt_fomc_next1", "A decision on the next day is a concentrated dose of rate and dollar risk."),
    _proximity("evt_fomc_next5", "The week before a decision differs in risk-taking and liquidity."),
    _proximity("evt_fomc_next10", "A decision within two weeks sits inside the forecast horizon."),
    _proximity("evt_major_next10", "More scheduled releases mean more macro news risk in the next two weeks."),
    _proximity("evt_fomc_even_week", "Risk premia have been found to cluster in even weeks of the FOMC cycle (stocks)."),
    _proximity("evt_jobs_days_to", "The employment report is the release that moves gold futures most."),
    _s("evt_fomc_ret", "event_reaction", "Gold's response to the last Fed decision, fading, may continue or reverse."),
    _s("evt_fomc_post2", "event_reaction", "Follow-through in the two days after a decision shows slow digestion."),
    _s("evt_fomc_dy2", "event_reaction", "The 2-year yield change measures the policy surprise of the last decision.",
       source="FRED DGS2", lag=_NEXT_BDAY),
    _s("evt_fomc_ret_avg3", "event_reaction", "Repeated gains or losses on Fed days show how gold takes this policy phase."),
    _s("evt_fomc_defy", "event_reaction", "Gold rising although yields rose on a Fed day points to demand beyond rates.",
       source=_Y2, lag=_NEXT_BDAY),
    _s("evt_jobs_ret", "event_reaction", "Gold's response to the last jobs report, fading, may continue or reverse."),
    _s("evt_jobs_post2", "event_reaction", "Follow-through in the two days after the report shows slow digestion."),
    _s("evt_jobs_dy2", "event_reaction", "The 2-year yield change measures the rate news in the last jobs report.",
       source="FRED DGS2", lag=_NEXT_BDAY),
    _s("evt_jobs_ret_avg3", "event_reaction", "Repeated gains or losses on jobs days show how gold takes the data."),
    _s("evt_jobs_defy", "event_reaction", "Gold rising although yields rose on jobs day points to demand beyond rates.",
       source=_Y2, lag=_NEXT_BDAY),
    _s("evt_gold_shock", "shock", "The direction and size of the last 3-sigma move may carry an aftermath."),
    _s("evt_gold_shock_age", "shock", "Effects of a large move fade with time."),
    _s("evt_gold_shock_n63", "shock", "A cluster of large moves marks a stressed market."),
    _s("evt_spx_shock", "shock", "Gold has been a short-lived safe haven after extreme stock losses.",
       source="Yahoo ^GSPC"),
    _s("evt_spx_shock_n63", "shock", "Repeated extreme stock moves mark stress that drives safe-asset demand.",
       source="Yahoo ^GSPC"),
    _s("evt_season_gold", "seasonality",
       "Past years' average return in the coming calendar month captures recurring seasonality.", 1),
    _calendar("evt_season_autumn", "seasonality", "Baur (2013) reports high gold returns in September and November.", 1),
    _calendar("evt_lny_ahead", "demand_calendar", "Chinese jewellery and gift buying peaks before Lunar New Year."),
    _calendar("evt_lny_after", "demand_calendar", "Chinese physical demand drops back after Lunar New Year."),
    _calendar("evt_diwali_ahead", "demand_calendar", "Indian gold buying for the festival and wedding season."),
    _calendar("evt_diwali_after", "demand_calendar", "Indian festival demand passes after Diwali."),
    _calendar("evt_turn_of_month", "market_calendar", "Month-end rebalancing and new-month flows cluster here."),
    _calendar("evt_opex_week", "market_calendar", "Hedging of expiring US options can move or pin prices."),
    _calendar("evt_first_notice", "market_calendar", "Longs must roll COMEX gold before the first notice day."),
    _calendar("evt_index_roll", "market_calendar", "Commodity index funds roll futures on fixed business days."),
    _calendar("evt_january", "market_calendar", "Year-start allocation flows enter in January."),
]


# ------------------------------------------------------------------------- data
def load(calendar: pd.DatetimeIndex, refresh: bool = False) -> dict[str, RawTable]:
    from .store import CACHE

    cache = CACHE / CACHE_NAME
    end = min(pd.Timestamp(calendar[-1]), AS_OF)
    y2 = load_fred("DGS2", "1999-01-01", cache_dir=cache, refresh=refresh).loc[:end]
    spx = load_yahoo("1999-01-01", tickers={"GSPC": "^GSPC"}, cache_dir=cache, refresh=refresh)["GSPC"]
    return {
        "evt_dgs2": RawTable.daily(y2.rename("y2"), 1, "FRED DGS2"),
        "evt_spx": RawTable.daily(spx.dropna().loc[:end].rename("close"), 0, "Yahoo ^GSPC"),
    }


# ----------------------------------------------------------------- date helpers
def _d(x) -> np.ndarray:
    return np.asarray(pd.DatetimeIndex(x).values, dtype="datetime64[D]")


def _bdays(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Monday-to-Friday days in (a, b]."""
    return np.busday_count(a + DAY, b + DAY)


def neighbours(days: pd.DatetimeIndex, schedule: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """For each day t: business days to the next visible event after t, and since the last
    visible event at or before t (NaN if there is none)."""
    t, e = _d(days)[:, None], _d(schedule["date"])[None, :]
    visible = (_d(schedule["known_from"])[None, :] <= t) & (t < _d(schedule["hidden_from"])[None, :])
    far = np.datetime64("2200-01-01")
    nxt = np.where(visible & (e > t), e, far).min(axis=1)
    prv = np.where(visible & (e <= t), e, np.datetime64("1800-01-01")).max(axis=1)
    t = t[:, 0]
    to = np.where(nxt < far, _bdays(t, np.minimum(nxt, far)), np.nan)
    has = prv > np.datetime64("1800-01-01")
    since = np.where(has, _bdays(np.where(has, prv, t), t), np.nan)
    return to, since


def count_ahead(days: pd.DatetimeIndex, schedule: pd.DataFrame, horizon: int) -> np.ndarray:
    """Number of visible events in the next ``horizon`` business days."""
    t = _d(days)
    end = np.busday_offset(t, horizon, roll="backward")
    e = _d(schedule["date"])[None, :]
    visible = (_d(schedule["known_from"])[None, :] <= t[:, None]) & (t[:, None] < _d(schedule["hidden_from"])[None, :])
    return (visible & (e > t[:, None]) & (e <= end[:, None])).sum(axis=1).astype(float)


def _month_bday(days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1-based business day of the month, and business days left after it."""
    month = days.astype("datetime64[M]")
    first, after = month.astype("datetime64[D]"), (month + np.timedelta64(1, "M")).astype("datetime64[D]")
    return np.busday_count(first, days + DAY), np.busday_count(days + DAY, after)


def first_notice_days(years) -> pd.DatetimeIndex:
    """Last business day before each active COMEX gold contract month."""
    months = [pd.Timestamp(y, m, 1) for y in years for m in (2, 4, 6, 8, 10, 12)]
    return pd.DatetimeIndex([m - pd.offsets.BDay(1) for m in months])


def calendar_flags(days: pd.DatetimeIndex) -> pd.DataFrame:
    """Flags for the business day after each t, and the seasonal and holiday distances."""
    t = _d(days)
    nxt = np.busday_offset(t, 1, roll="backward")
    pos, left = _month_bday(nxt)
    n = pd.DatetimeIndex(nxt)
    first = n.to_period("M").to_timestamp()
    third_friday = first + pd.to_timedelta((4 - first.dayofweek) % 7 + 14, unit="D")
    opex = (n - pd.to_timedelta(n.dayofweek, unit="D")) == (third_friday - pd.Timedelta(days=4))
    notice = _d(first_notice_days(range(1999, 2029)))
    k = np.searchsorted(notice, nxt)  # first notice day on or after the next business day
    out = {
        "evt_turn_of_month": (pos <= 3) | (left == 0),
        "evt_opex_week": np.asarray(opex),
        "evt_first_notice": np.busday_count(nxt, notice[k]) < 5,
        "evt_index_roll": (pos >= 5) & (pos <= 9),
        "evt_january": np.asarray(n.month == 1),
    }
    ahead = np.stack([np.busday_offset(t, k, roll="backward") for k in range(1, 22)], axis=1)
    month = ahead.astype("datetime64[M]").astype(int) % 12 + 1
    out["evt_season_autumn"] = np.isin(month, (9, 11)).mean(axis=1)
    for name, holidays in (("lny", ed.LUNAR_NEW_YEAR), ("diwali", ed.DIWALI)):
        h = _d(holidays)
        gap = (h[None, :] - t[:, None]).astype(int)
        to = np.where(gap > 0, gap, 10_000).min(axis=1)
        since = np.where(gap <= 0, -gap, 10_000).min(axis=1)
        out[f"evt_{name}_ahead"] = np.clip((HOLIDAY_WINDOW - to) / HOLIDAY_WINDOW, 0, None)
        out[f"evt_{name}_after"] = np.clip((HOLIDAY_WINDOW - since) / HOLIDAY_WINDOW, 0, None)
    return pd.DataFrame(out, index=days).astype(float)


def cpi_schedule() -> pd.DataFrame:
    """Proxy for CPI releases: the 9th business day of each month (window: days 7 to 11)."""
    months = np.arange(np.datetime64("2000-01"), np.datetime64("2028-01")).astype("datetime64[D]")
    mid = np.busday_offset(months, 8, roll="forward")
    return pd.DataFrame({"date": pd.DatetimeIndex(mid), "known_from": ed.ALWAYS, "hidden_from": ed.NEVER})


def proximity_features(days: pd.DatetimeIndex) -> pd.DataFrame:
    fomc, jobs = ed.fomc_schedule(), ed.jobs_schedule()
    to, since = neighbours(days, fomc)
    jobs_to, _ = neighbours(days, jobs)
    # Cycle week of the next business day: week 0 runs from the day before a meeting to three
    # days after it, week 1 covers days 4 to 8, and so on.
    cycle_day = np.where(to == 1, 0, since + 1)
    week = np.floor((cycle_day + 1) / 5)
    ten = count_ahead(days, fomc, 10)
    return pd.DataFrame({
        "evt_fomc_days_to": np.minimum(to, CAP),
        "evt_fomc_days_since": np.minimum(since, CAP),
        "evt_fomc_next1": (to <= 1).astype(float),
        "evt_fomc_next5": (to <= 5).astype(float),
        "evt_fomc_next10": (to <= 10).astype(float),
        "evt_major_next10": ten + count_ahead(days, jobs, 10) + count_ahead(days, cpi_schedule(), 10),
        "evt_fomc_even_week": np.where(np.isnan(week), np.nan, (week % 2 == 0).astype(float)),
        "evt_jobs_days_to": np.minimum(jobs_to, CAP),
    }, index=days)


# -------------------------------------------------------------------- reactions
def _decayed_at(n: int, pos: np.ndarray, val: np.ndarray, half_life: float | None) -> np.ndarray:
    """Step series: from position pos[i] on, the value val[i] (the latest wins), fading."""
    out = np.full(n, np.nan)
    ok = (pos < n) & np.isfinite(val)
    for p, v in zip(pos[ok], val[ok]):  # in time order
        age = np.arange(n - p)
        out[p:] = v if half_life is None else v * 0.5 ** (age / half_life)
    return out


def reaction_features(days: pd.DatetimeIndex, z: np.ndarray, is_gld: np.ndarray, y2: pd.Series,
                      y2_available: pd.Series, events: pd.DatetimeIndex, prefix: str,
                      after_futures_settle: bool) -> pd.DataFrame:
    """Gold's vol-scaled return and the 2-year yield change on the announcement days.

    Before GLD existed the price is the COMEX settlement at 13:30 New York, so an afternoon
    announcement (``after_futures_settle``) shows up in the next day's return."""
    n, events = len(days), events.sort_values()
    pos = days.searchsorted(events)  # first trading day on or after the announcement
    in_range = (pos < n) & (events >= days[0])
    events, pos = events[in_range], pos[in_range]
    if after_futures_settle:
        late = (is_gld[pos] == 0) & (days[pos] == events)
        pos = pos + late.astype(int)
        events, pos = events[pos < n], pos[pos < n]
    ret = z[pos]
    post_pos = pos + 2
    post = np.array([(z[p + 1] + z[p + 2]) / np.sqrt(2) if p + 2 < n else np.nan for p in pos])

    change = y2.diff()
    i = y2.index.searchsorted(events)
    have = i < len(y2)
    have[have] &= (y2.index[i[have]] - events[have]).days <= 4
    dy, dy_pos = np.full(len(events), np.nan), np.full(len(events), n)
    dy[have] = change.to_numpy()[i[have]]
    dy_pos[have] = np.maximum(days.searchsorted(pd.DatetimeIndex(y2_available.to_numpy()[i[have]])), pos[have])

    avg3 = pd.Series(ret).rolling(3, min_periods=3).mean().to_numpy()
    both = np.isfinite(ret) & np.isfinite(dy)
    defy = np.where(both, np.where((ret > 0) & (dy > 0), 1.0, np.where((ret < 0) & (dy < 0), -1.0, 0.0)), np.nan)
    return pd.DataFrame({
        f"evt_{prefix}_ret": _decayed_at(n, pos, ret, DECAY_HALF_LIFE),
        f"evt_{prefix}_post2": _decayed_at(n, post_pos, post, DECAY_HALF_LIFE),
        f"evt_{prefix}_dy2": _decayed_at(n, dy_pos, dy, DECAY_HALF_LIFE),
        f"evt_{prefix}_ret_avg3": _decayed_at(n, pos, avg3, None),
        f"evt_{prefix}_defy": _decayed_at(n, dy_pos, defy, DECAY_HALF_LIFE),
    }, index=days)


# ----------------------------------------------------------------------- shocks
def shock_features(close: pd.Series) -> pd.DataFrame:
    """Large moves of one market on its own days: last signed size (fading), age, count."""
    r = np.log(close).diff()
    z = r / r.rolling(63, min_periods=40).std().shift(1)
    hit = z.abs() > SHOCK_SD
    n = np.arange(len(z), dtype=float)
    last_at = pd.Series(np.where(hit, n, np.nan), index=z.index).ffill()
    age = (pd.Series(n, index=z.index) - last_at).clip(upper=252)
    size = z.where(hit).ffill()
    known = z.notna()
    return pd.DataFrame({
        "shock": (size * 0.5 ** (age / SHOCK_HALF_LIFE)).fillna(0.0).where(known),
        "age": age.fillna(252.0).where(known),
        "n63": hit.astype(float).rolling(63, min_periods=1).sum().where(known),
    })


# ------------------------------------------------------------------ seasonality
def season_feature(days: pd.DatetimeIndex, z: pd.Series) -> pd.Series:
    """Average vol-scaled return, in earlier calendar years, of the months covered by the next
    21 business days; shrunk towards zero by n / (n + prior)."""
    table = z.groupby([days.year, days.month]).mean().unstack().reindex(columns=range(1, 13))
    count = table.notna().cumsum()
    est = (table.fillna(0.0).cumsum() / (count + SEASON_PRIOR_YEARS)).where(count > 0)
    est.index = est.index + 1  # usable in later years only
    est = est.reindex(range(int(days.year.min()), int(days.year.max()) + 1))
    t = _d(days)
    ahead = np.stack([np.busday_offset(t, k, roll="backward") for k in range(1, 22)], axis=1)
    month = ahead.astype("datetime64[M]").astype(int) % 12
    row = est.index.get_indexer(days.year)
    values = est.to_numpy()[row[:, None], month] * np.sqrt(21)
    ok = np.isfinite(values).sum(axis=1)
    out = np.where(ok == 21, np.nansum(values, axis=1) / 21, np.nan)
    return pd.Series(out, index=days)


# ------------------------------------------------------------------------ build
def build(store: RawStore) -> pd.DataFrame:
    days = pd.DatetimeIndex(store.calendar)
    gold = store["gold"].reindex(days)
    close = gold["close"]
    r = np.log(close).diff()
    z = r / ewma_vol(r).shift(1)
    y2 = store["evt_dgs2"]["y2"]
    avail = store.tables["evt_dgs2"].available

    fomc = ed.held(ed.fomc_schedule()).union(ed.FOMC_UNSCHEDULED)
    jobs = ed.held(ed.jobs_schedule())
    # Only announcements that have happened by the last day of the data.
    fomc, jobs = fomc[fomc <= days[-1]], jobs[jobs <= days[-1]]
    is_gld = gold["is_gld"].to_numpy()

    parts = [
        proximity_features(days),
        reaction_features(days, z.to_numpy(), is_gld, y2, avail, fomc, "fomc", True),
        reaction_features(days, z.to_numpy(), is_gld, y2, avail, jobs, "jobs", False),
        shock_features(close).add_prefix("evt_gold_").rename(columns={
            "evt_gold_age": "evt_gold_shock_age", "evt_gold_n63": "evt_gold_shock_n63"}),
    ]
    spx = shock_features(store["evt_spx"]["close"])
    parts.append(pd.DataFrame({
        "evt_spx_shock": store.align(spx["shock"], "evt_spx", 10),
        "evt_spx_shock_n63": store.align(spx["n63"], "evt_spx", 10),
    }, index=days))
    parts.append(season_feature(days, z).rename("evt_season_gold").to_frame())
    parts.append(calendar_flags(days))
    X = pd.concat(parts, axis=1)
    return X[[s.name for s in SPECS]]
