"""Data download, caching and point-in-time alignment.

Everything is aligned to the GLD trading calendar, and a value is placed on a trading
day only if it was public at that day's close:

* Closes of other Yahoo markets are forward-filled onto the GLD calendar (past values
  only). Features built from them get one more day of lag in ``features.py`` because
  several of these markets (futures, DXY, VIX) settle after the 16:00 ET equity close.
* FRED daily market series are published the next business day, so they become
  usable one business day after their observation date.
* FRED macro series are placed on their *release* date, not the date of the period
  they describe. With a FRED API key, ALFRED first-release vintages give the exact
  release date and the unrevised number. Without a key, a conservative fixed
  publication lag is used and the values are the latest (revised) vintage; that
  fallback is documented as an approximation.
"""
from __future__ import annotations

import io
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import FRED_DAILY, FRED_MACRO, HOLDOUT_START, YAHOO_TICKERS

log = logging.getLogger(__name__)

DEFAULT_CACHE = Path(__file__).resolve().parent.parent / "data" / "raw"
# Yahoo rejects the default python-requests agent; FRED, conversely, stalls requests that
# claim to be a browser. So only the Yahoo fallback sends a browser-style agent.
_YAHOO_HEADERS = {"User-Agent": "Mozilla/5.0"}
_FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"
_FRED_API = "https://api.stlouisfed.org/fred/series/observations"
_YAHOO_CHART = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"


# ----------------------------------------------------------------------- helpers
def _naive_dates(idx) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(idx)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def _write_series(s: pd.Series, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    s.rename("value").to_frame().to_csv(path, index_label="date")


def _read_series(path: Path) -> pd.Series:
    df = pd.read_csv(path, parse_dates=["date"], index_col="date")
    return df["value"].astype("float64")


def _get(url: str, params: dict, timeout: int = 60, attempts: int = 4, headers: dict | None = None) -> requests.Response:
    """GET with exponential backoff: public data endpoints drop connections now and then."""
    for i in range(attempts):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code < 500 and r.status_code != 429:
                r.raise_for_status()
                return r
            err = requests.HTTPError(f"HTTP {r.status_code} from {url}")
        except (requests.ConnectionError, requests.Timeout) as exc:
            err = exc
        if i < attempts - 1:
            time.sleep(2 ** (i + 1))
    raise err


# --------------------------------------------------------------------- downloads
def download_yahoo(symbol: str, start: str, end: str | None = None) -> pd.Series:
    """Daily adjusted close of one Yahoo symbol, indexed by exchange-local date."""
    try:
        import yfinance as yf

        df = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False, threads=False)
        if df is not None and len(df):
            close = df["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            close = close.astype("float64")
            close.index = _naive_dates(close.index)
            close = close[~close.index.duplicated(keep="last")].dropna()
            if len(close):
                return close.rename(symbol)
    except Exception as exc:  # pragma: no cover - network dependent
        log.warning("yfinance failed for %s (%s); trying the chart API directly", symbol, exc)
    return _yahoo_chart(symbol, start, end)


def download_yahoo_ohlc(symbol: str, start: str, end: str | None = None) -> pd.DataFrame:  # pragma: no cover
    """Daily adjusted open, high, low and close of one Yahoo symbol."""
    import yfinance as yf

    df = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False, threads=False)
    if df is None or not len(df):
        raise RuntimeError(f"no OHLC data for {symbol}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].astype("float64")
    df.index = _naive_dates(df.index)
    return df[~df.index.duplicated(keep="last")].dropna()


def _yahoo_chart(symbol: str, start: str, end: str | None) -> pd.Series:  # pragma: no cover
    p1 = int(pd.Timestamp(start, tz="UTC").timestamp())
    stop = pd.Timestamp(end, tz="UTC") if end else pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1)
    params = {
        "period1": p1,
        "period2": int(stop.timestamp()),
        "interval": "1d",
        "events": "div,splits",
        "includeAdjustedClose": "true",
    }
    url = _YAHOO_CHART.format(symbol=requests.utils.quote(symbol))
    res = _get(url, params, timeout=30, headers=_YAHOO_HEADERS).json()["chart"]["result"][0]
    tz = res["meta"].get("exchangeTimezoneName", "America/New_York")
    idx = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(tz).normalize().tz_localize(None)
    ind = res["indicators"]
    values = (ind.get("adjclose") or [{}])[0].get("adjclose") or ind["quote"][0]["close"]
    s = pd.Series(values, index=idx, dtype="float64", name=symbol)
    return s[~s.index.duplicated(keep="last")].dropna()


def download_fred(series_id: str, start: str) -> pd.Series:  # pragma: no cover - network
    """Latest-vintage FRED series from the public CSV endpoint (no API key needed)."""
    r = _get(_FRED_CSV, {"id": series_id, "cosd": start}, timeout=90)
    df = pd.read_csv(io.StringIO(r.text))
    s = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    s.index = pd.to_datetime(df.iloc[:, 0])
    return s.dropna().astype("float64").rename(series_id)


def download_fred_first_release(series_id: str, api_key: str, start: str) -> pd.DataFrame:  # pragma: no cover
    """First-release values and their release dates from ALFRED (needs a FRED API key)."""
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "realtime_start": "1776-07-04",
        "realtime_end": "9999-12-31",
        "observation_start": start,
        "output_type": 4,  # initial release only
    }
    return parse_first_release(_get(_FRED_API, params, timeout=120).json())


def parse_first_release(payload: dict) -> pd.DataFrame:
    """Turn an ALFRED observations payload into ``value`` and ``released`` columns,
    indexed by reference date, keeping the earliest release of each observation."""
    obs = pd.DataFrame(payload.get("observations", []))
    if obs.empty:
        return pd.DataFrame(columns=["value", "released"], index=pd.DatetimeIndex([], name="date"))
    obs["value"] = pd.to_numeric(obs["value"], errors="coerce")
    obs = obs.dropna(subset=["value"])
    obs["date"] = pd.to_datetime(obs["date"])
    obs["released"] = pd.to_datetime(obs["realtime_start"])
    obs = obs.sort_values(["date", "released"]).drop_duplicates("date", keep="first")
    return obs.set_index("date")[["value", "released"]]


# ------------------------------------------------------------- cached loaders
def load_yahoo(
    start: str,
    end: str | None = None,
    tickers: dict[str, str] = YAHOO_TICKERS,
    cache_dir: Path = DEFAULT_CACHE,
    refresh: bool = False,
) -> pd.DataFrame:
    """Adjusted closes for ``tickers`` (columns named by their keys), union of dates.
    A ticker that cannot be downloaded is skipped with a warning."""
    out = {}
    for name, symbol in tickers.items():
        path = Path(cache_dir) / f"yahoo_{_safe(symbol)}.csv"
        if path.exists() and not refresh:
            s = _read_series(path)
        else:
            try:
                s = download_yahoo(symbol, start, end)
            except Exception as exc:  # pragma: no cover - network dependent
                log.warning("Skipping %s (%s): %s", name, symbol, exc)
                continue
            if s.empty:
                log.warning("Skipping %s (%s): no data", name, symbol)
                continue
            _write_series(s, path)
        out[name] = s
    df = pd.DataFrame(out).sort_index()
    df = df.loc[pd.Timestamp(start):]
    return df.loc[: pd.Timestamp(end)] if end else df


def load_yahoo_ohlc(
    symbol: str, start: str, end: str | None = None, cache_dir: Path = DEFAULT_CACHE, refresh: bool = False
) -> pd.DataFrame:
    path = Path(cache_dir) / f"yahoo_ohlc_{_safe(symbol)}.csv"
    if path.exists() and not refresh:
        df = pd.read_csv(path, parse_dates=["date"], index_col="date")
    else:
        df = download_yahoo_ohlc(symbol, start, end)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index_label="date")
    df = df.loc[pd.Timestamp(start):]
    return df.loc[: pd.Timestamp(end)] if end else df


def load_fred(series_id: str, start: str, cache_dir: Path = DEFAULT_CACHE, refresh: bool = False) -> pd.Series:
    path = Path(cache_dir) / f"fred_{_safe(series_id)}.csv"
    if path.exists() and not refresh:
        return _read_series(path)
    s = download_fred(series_id, start)
    _write_series(s, path)
    return s


def load_fred_first_release(
    series_id: str, api_key: str, start: str, cache_dir: Path = DEFAULT_CACHE, refresh: bool = False
) -> pd.DataFrame:
    path = Path(cache_dir) / f"alfred_{_safe(series_id)}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=["date", "released"], index_col="date")
    df = download_fred_first_release(series_id, api_key, start)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index_label="date")
    return df


# ---------------------------------------------------- point-in-time alignment
def fixed_release_dates(name: str, ref_dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Conservative release dates used when no FRED API key is available.

    Typical schedules: CPI between the 10th and 15th of the following month; payrolls
    on the first Friday of the following month (occasionally the second); the Fed's
    H.4.1 balance sheet (Wednesday level) on Thursday at 16:30 ET, after the close.
    Government shutdowns (2013, 2025) delayed some releases beyond these rules, and between
    June 2014 and April 2015 five CPI reports came one to four trading days after the 20th;
    only the ALFRED vintage path handles those exactly. (Round 4 has its own, later rule.)
    """
    ref_dates = pd.DatetimeIndex(ref_dates)
    if name == "CPI":
        return ref_dates + pd.DateOffset(months=1, days=19)  # the 20th of the next month
    if name == "PAYROLLS":
        return ref_dates + pd.DateOffset(months=1, days=11)  # the 12th of the next month
    if name == "FED_BS":
        return ref_dates + pd.Timedelta(days=2)  # Wednesday level, usable at Friday's close
    raise KeyError(f"no release rule for {name}")


def asof_align(values: pd.Series, available, calendar: pd.DatetimeIndex) -> pd.Series:
    """Value known at the close of each calendar day.

    ``values`` is indexed by reference date and ``available`` gives, for each value,
    the first day at whose close it was public. On each calendar day the result holds
    the newest reference period already available; a stale release (an older period
    published after a newer one) never overwrites newer information.
    """
    tbl = pd.DataFrame(
        {
            "ref": pd.DatetimeIndex(values.index),
            "available": pd.DatetimeIndex(available),
            "value": np.asarray(values, dtype="float64"),
        }
    ).dropna()
    tbl = tbl.sort_values(["available", "ref"])
    tbl = tbl[tbl["ref"] >= tbl["ref"].cummax()]
    tbl = tbl.drop_duplicates("available", keep="last")
    cal = pd.DataFrame({"date": pd.DatetimeIndex(calendar).as_unit("ns")})
    tbl["available"] = tbl["available"].dt.as_unit("ns")  # fresh downloads and caches can differ in precision
    out = pd.merge_asof(cal, tbl[["available", "value"]], left_on="date", right_on="available", direction="backward")
    return pd.Series(out["value"].to_numpy(), index=pd.DatetimeIndex(calendar), name=values.name)


def macro_transforms(name: str, values: pd.Series) -> dict[str, pd.Series]:
    """Features computed at the series' native frequency, indexed by reference date,
    so each one becomes available with the release of its newest input."""
    values = values.sort_index()
    if name == "CPI":
        monthly = values.reindex(pd.date_range(values.index.min(), values.index.max(), freq="MS"))
        yoy = 100 * (monthly / monthly.shift(12) - 1)
        return {"cpi_yoy": yoy.dropna(), "cpi_accel": (yoy - yoy.shift(3)).dropna()}
    if name == "PAYROLLS":
        monthly = values.reindex(pd.date_range(values.index.min(), values.index.max(), freq="MS"))
        return {"payrolls_6m_ann": (100 * ((monthly / monthly.shift(6)) ** 2 - 1)).dropna()}
    if name == "FED_BS":
        prev = values.copy()
        prev.index = prev.index + pd.Timedelta(weeks=13)
        return {"fed_bs_13w": np.log(values / prev.reindex(values.index)).dropna()}
    raise KeyError(name)


# ------------------------------------------------------------------- dataset
@dataclass
class Dataset:
    calendar: pd.DatetimeIndex  # GLD trading days
    gld: pd.Series  # GLD adjusted close
    rf: pd.Series  # cash return earned over day t (rate known at t-1)
    market: pd.DataFrame  # other Yahoo closes on the calendar, not yet lagged
    fred: pd.DataFrame  # FRED daily series, usable from their availability date
    macro: pd.DataFrame  # macro features placed on their release dates
    info: dict = field(default_factory=dict)
    gld_ohlc: pd.DataFrame | None = None  # adjusted open/high/low/close on the calendar


def assemble_dataset(
    yahoo: pd.DataFrame,
    fred_daily: dict[str, pd.Series],
    macro_raw: dict[str, tuple[pd.Series, pd.DatetimeIndex]],
    info: dict | None = None,
    ffill_limit: int = 5,
) -> Dataset:
    """Align raw series to the GLD calendar. ``macro_raw`` maps a macro name to
    (values by reference date, release dates)."""
    gld = yahoo["GLD"].dropna()
    calendar = pd.DatetimeIndex(gld.index)

    market = {}
    for col in yahoo.columns.drop("GLD"):
        s = yahoo[col].dropna()
        market[col] = s.reindex(s.index.union(calendar)).ffill(limit=ffill_limit).reindex(calendar)
    market = pd.DataFrame(market, index=calendar)

    if "IRX" in market:
        rf = (market["IRX"] / 100 / 252).shift(1).fillna(0.0).clip(lower=0.0)
    else:
        rf = pd.Series(0.0, index=calendar)

    fred = {}
    for name, s in fred_daily.items():
        available = s.index + pd.offsets.BDay(1)
        fred[name] = asof_align(s, available, calendar)
    fred = pd.DataFrame(fred, index=calendar)

    macro = {}
    for name, (values, released) in macro_raw.items():
        released = pd.Series(pd.DatetimeIndex(released), index=values.index)
        for feat, series in macro_transforms(name, values).items():
            macro[feat] = asof_align(series, released.reindex(series.index), calendar)
    macro = pd.DataFrame(macro, index=calendar)

    return Dataset(calendar, gld, rf.rename("rf"), market, fred, macro, info or {})


def build_dataset(
    start: str = "2004-01-01",
    end: str | None = None,
    cache_dir: Path = DEFAULT_CACHE,
    refresh: bool = False,
    fred_api_key: str | None = None,
    include_holdout: bool = False,
) -> Dataset:
    """Download (or read from cache) everything and align it point-in-time.

    ``fred_api_key`` defaults to the ``FRED_API_KEY`` environment variable. With a key,
    macro data uses ALFRED first releases; without one, the fixed-lag fallback.
    """
    if fred_api_key is None:
        fred_api_key = os.getenv("FRED_API_KEY") or None
    end = research_end(end, include_holdout)
    yahoo = load_yahoo(start, end, cache_dir=cache_dir, refresh=refresh)
    if "GLD" not in yahoo:
        raise RuntimeError("GLD prices could not be loaded; check network access to Yahoo Finance")

    fred_daily = {}
    for name, sid in FRED_DAILY.items():
        try:
            fred_daily[name] = load_fred(sid, start, cache_dir, refresh)
        except Exception as exc:  # pragma: no cover - network dependent
            log.warning("Skipping FRED %s: %s", sid, exc)

    macro_raw, mode = {}, {}
    # Start earlier so year-over-year changes exist at the start of the sample.
    macro_start = str((pd.Timestamp(start) - pd.DateOffset(years=2)).date())
    for name, sid in FRED_MACRO.items():
        try:
            if fred_api_key:
                try:
                    fr = load_fred_first_release(sid, fred_api_key, macro_start, cache_dir, refresh)
                    if fr.empty:
                        raise ValueError("empty ALFRED response")
                    released = pd.DatetimeIndex(fr["released"]) + pd.offsets.BDay(1)
                    macro_raw[name] = (fr["value"], released)
                    mode[name] = "alfred_first_release"
                    continue
                except Exception as exc:  # pragma: no cover - network dependent
                    log.warning("ALFRED failed for %s (%s); using fixed release lags", sid, exc)
            s = load_fred(sid, macro_start, cache_dir, refresh)
            macro_raw[name] = (s, fixed_release_dates(name, s.index))
            mode[name] = "fixed_lag_latest_vintage"
        except Exception as exc:  # pragma: no cover - network dependent
            log.warning("Skipping macro %s: %s", sid, exc)

    info = {"yahoo": list(yahoo.columns), "fred_daily": list(fred_daily), "macro_mode": mode}
    ds = assemble_dataset(yahoo, fred_daily, macro_raw, info)
    try:
        ohlc = load_yahoo_ohlc(YAHOO_TICKERS["GLD"], start, end, cache_dir, refresh)
        ds.gld_ohlc = ohlc.reindex(ds.calendar)
    except Exception as exc:  # pragma: no cover - network dependent
        log.warning("GLD open/high/low unavailable (%s); range-based volatility disabled", exc)
    return ds


def research_end(end: str | None, include_holdout: bool = False) -> str | None:
    """Last date research may use: the day before HOLDOUT_START unless the holdout is
    explicitly requested (once, for the final evaluation)."""
    if include_holdout:
        return end
    cap = (pd.Timestamp(HOLDOUT_START) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return cap if end is None or pd.Timestamp(end) > pd.Timestamp(cap) else end


# --- CFTC Commitments of Traders ---------------------------------------------------

COT_URL = "https://publicreporting.cftc.gov/resource/72hh-3qpy.json"  # disaggregated, futures only
COT_GOLD_CODE = "088691"  # COMEX gold
COT_COLUMNS = {
    "open_interest_all": "oi",
    "m_money_positions_long_all": "mm_long",
    "m_money_positions_short_all": "mm_short",
    "prod_merc_positions_long": "pm_long",
    "prod_merc_positions_short": "pm_short",
}
# Report dates whose publication was held up, and a conservative date by which the backlog
# had been published: three US government shutdowns, and the February 2023 cyber incident at
# ION, a clearing software vendor (CFTC releases 8655-23 and 8662-23; the CFTC's log of special
# announcements has the last two late reports coming out on 14 and 16 March). Upper bounds:
# using a report before it appeared would be look-ahead; using it later only makes it stale.
COT_DELAYS = [
    ("2013-10-01", "2013-10-29", "2013-11-29"),
    ("2018-12-18", "2019-03-05", "2019-03-15"),
    ("2023-01-31", "2023-03-07", "2023-03-24"),
    ("2025-09-30", "2026-01-20", "2026-01-31"),
]


def download_cot(code: str = COT_GOLD_CODE) -> pd.DataFrame:  # pragma: no cover - network
    params = {
        "$where": f"cftc_contract_market_code='{code}'",
        "$select": ",".join(["report_date_as_yyyy_mm_dd", *COT_COLUMNS]),
        "$order": "report_date_as_yyyy_mm_dd",
        "$limit": 50000,
    }
    rows = _get(COT_URL, params).json()
    df = pd.DataFrame(rows).rename(columns=COT_COLUMNS)
    df.index = _naive_dates(pd.to_datetime(df.pop("report_date_as_yyyy_mm_dd")))
    df.index.name = "date"
    return df.astype("float64").sort_index()


def load_cot(cache_dir: Path = DEFAULT_CACHE, refresh: bool = False) -> pd.DataFrame:
    path = Path(cache_dir) / f"cftc_cot_{COT_GOLD_CODE}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=["date"], index_col="date")
    df = download_cot()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index_label="date")
    return df


def cot_available(report_dates: pd.DatetimeIndex, lag_days: int = 7) -> pd.DatetimeIndex:
    """First day at whose close each weekly report may be used.

    Positions as of Tuesday are published on Friday afternoon; using them from the
    following Tuesday (``lag_days`` = 7) leaves a margin for holiday delays. Reports held
    up by a shutdown or an outage (``COT_DELAYS``) wait until the backlog date, and so do the
    reports after them: their changes and z-scores look back over the ones held back.
    """
    avail = pd.Series(pd.DatetimeIndex(report_dates) + pd.Timedelta(days=lag_days), index=report_dates)
    for first, last, cleared in COT_DELAYS:
        hit = (avail.index >= pd.Timestamp(first)) & (avail.index <= pd.Timestamp(last))
        avail[hit] = avail[hit].clip(lower=pd.Timestamp(cleared))
    return pd.DatetimeIndex(avail.cummax().to_numpy())


def cot_features(cot: pd.DataFrame, calendar: pd.DatetimeIndex, lag_days: int = 7,
                 z_window: int = 156) -> pd.DataFrame:
    """Weekly positioning features on the report calendar, then aligned to ``calendar``.

    The z-scores use only reports up to and including each week, so every value
    depends on data published by its availability date.
    """
    mm = (cot["mm_long"] - cot["mm_short"]) / cot["oi"]
    pm = (cot["pm_long"] - cot["pm_short"]) / cot["oi"]

    def z(s: pd.Series) -> pd.Series:
        roll = s.rolling(z_window, min_periods=z_window // 2)
        return (s - roll.mean()) / roll.std()

    weekly = {"cot_mm_net_z": z(mm), "cot_mm_net_chg4": mm.diff(4), "cot_pm_net_z": z(pm)}
    avail = cot_available(cot.index, lag_days)
    return pd.DataFrame({k: asof_align(v, avail, calendar) for k, v in weekly.items()})
