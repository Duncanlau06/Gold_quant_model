"""Round-4 market panel: daily prices of about 100 markets, cleaned with rules that only
look at the past.

``load_panel()`` returns a ``core.Panel`` cut at ``core.AS_OF``. Every raw download is kept
as one file per ticker under ``data/r4/raw/``; the cleaned panel is cached in
``data/r4/panel.pkl``.

Cleaning (``clean``), applied per asset:

1. duplicate dates keep the last row; weekend rows are dropped (BTC, a few FX and futures);
2. zero and negative prices become NaN (for example CL=F on 2020-04-20);
3. from the 10th identical close in a row on, the repeats are NaN. The rule counts the run
   so far, so the first nine stay: blanking the whole run would use the future;
4. open, high and low are blanked on days where they do not bracket the close;
5. the vendor errors listed by hand in ``CORRECTIONS`` are blanked.

No rule looks at later prices, so ``Panel.truncate(day)`` is what was known on that day.

Limits: Yahoo's continuous futures are unadjusted front-month prices, so they contain roll
gaps; they are left as they are. Adjusted stock and fund prices are rescaled by later
dividends, which leaves returns unchanged but not price levels: use them only in ratios.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import _naive_dates, _safe, download_fred
from .core import AS_OF, Panel
from .store import CACHE

log = logging.getLogger(__name__)

RAW = CACHE / "raw"
FIELDS = ("open", "high", "low", "close", "volume")
MIN_DAYS = 756
STALE_RUN = 10
START = "1950-01-01"

# ------------------------------------------------------------------- universe
_rows: list[tuple] = []


def _add(cls, kind, tickers, source="yahoo", precious=False, same_close=True, funded=True):
    for item in tickers.split():
        ident, _, ticker = item.partition(":")
        _rows.append((ident, source, ticker or ident, cls, kind, precious, same_close, funded))


_FUT = dict(same_close=False, funded=False)  # settle after or near the close; no cash tied up

_add("metal", "index", "GOLD:spliced", source="splice", precious=True)
_add("metal", "future", "SILVER:SI=F PLATINUM:PL=F PALLADIUM:PA=F", precious=True, **_FUT)
_add("metal", "etf", "SLV", precious=True)
_add("metal", "future", "COPPER:HG=F", **_FUT)
_add("miner", "index", "XAU:^XAU HUI:^HUI", precious=True)
_add("miner", "stock", "NEM B AEM KGC HMY AU GFI RGLD WPM FNV PAAS HL CDE", precious=True)
_add("miner", "etf", "GDX GDXJ", precious=True)
_add("energy", "future", "WTI:CL=F BRENT:BZ=F NATGAS:NG=F HEATOIL:HO=F GASOLINE:RB=F", **_FUT)
_add("grain", "future", "CORN:ZC=F WHEAT:ZW=F SOYBEAN:ZS=F SOYOIL:ZL=F SOYMEAL:ZM=F KCWHEAT:KE=F OATS:ZO=F RICE:ZR=F",
     **_FUT)
_add("soft", "future", "COFFEE:KC=F SUGAR:SB=F COTTON:CT=F OJ:OJ=F", **_FUT)
_add("livestock", "future", "CATTLE:LE=F HOGS:HE=F FEEDER:GF=F", **_FUT)
# Mutual fund NAVs are published after 16:00.
_add("bond", "fund", "VUSTX VFITX VFISX VWESX VWEHX VBMFX VIPSX FNMIX", same_close=False)
_add("bond", "future", "ZN:ZN=F ZB:ZB=F ZF:ZF=F ZT:ZT=F", **_FUT)
_add("bond", "etf", "TLT IEF SHY TIP LQD HYG EMB")
_add("equity", "index", "SPX:^GSPC NASDAQ:^IXIC NDX:^NDX DOW:^DJI RUT:^RUT DJT:^DJT DJU:^DJU N225:^N225 "
     "FTSE:^FTSE DAX:^GDAXI CAC:^FCHI HSI:^HSI ASX:^AXJO SENSEX:^BSESN KOSPI:^KS11 TAIEX:^TWII "
     "TSX:^GSPTSE SMI:^SSMI AEX:^AEX STI:^STI")
# Sao Paulo and Mexico City can close at or after 16:00 New York.
_add("equity", "index", "BOVESPA:^BVSP IPC:^MXX", same_close=False)
_add("equity", "etf", "EEM EFA XLE XLU XLP XLK XLF XLV XLI XLB XLY IYR")
# Currencies, all as US dollars per unit of foreign currency. FRED's H.10 table is published
# the following week, but the market rate itself was observable on the day, so it is treated
# as known the next business day.
_add("fx", "fx", "EUR:DEXUSEU JPY:DEXJPUS GBP:DEXUSUK CHF:DEXSZUS AUD:DEXUSAL CAD:DEXCAUS NZD:DEXUSNZ "
     "SEK:DEXSDUS NOK:DEXNOUS MXN:DEXMXUS ZAR:DEXSFUS INR:DEXINUS CNY:DEXCHUS KRW:DEXKOUS SGD:DEXSIUS "
     "BRL:DEXBZUS DKK:DEXDNUS TWD:DEXTAUS THB:DEXTHUS", source="fred", **_FUT)
_add("fx", "index", "DXY:DX-Y.NYB", **_FUT)
_add("crypto", "index", "BTC:BTC-USD", same_close=False)
_add("vol", "index", "VIX:^VIX MOVE:^MOVE GVZ:^GVZ", **_FUT)

UNIVERSE = pd.DataFrame(
    _rows, columns=["id", "source", "ticker", "cls", "kind", "precious", "same_close", "funded"]
).set_index("id")

# FRED series quoted as foreign currency per dollar, to be inverted.
INVERT = {"DEXJPUS", "DEXSZUS", "DEXCAUS", "DEXSDUS", "DEXNOUS", "DEXMXUS", "DEXSFUS", "DEXINUS", "DEXCHUS",
          "DEXKOUS", "DEXSIUS", "DEXBZUS", "DEXDNUS", "DEXTAUS", "DEXTHUS"}

# Vendor errors, found by inspection, as (asset, first day, last day, reason). The listed
# rows are blanked. This is the only step that was chosen with hindsight.
CORRECTIONS: list[tuple[str, str, str, str]] = [
    ("PLATINUM", "2000-04-24", "2000-04-25", "565 and 775 between 498 and 438"),
    ("HMY", "1995-09-27", "1995-09-28", "30% lower for two days between 6.92 and 7.04"),
    ("SUGAR", "2000-04-28", "2000-04-28", "zero-volume print of 5.16 between 6.18 and 6.53"),
    ("RICE", "2000-05-17", "2000-05-17", "another contract's price, 12% below both neighbours"),
    ("RICE", "2000-05-25", "2000-05-25", "another contract's price, 12% below both neighbours"),
    ("SOYBEAN", "2008-09-12", "2008-09-12", "close 1490 above the day's high of 1379; neighbours 1216 and 1179"),
    ("GVZ", "2009-03-17", "2009-03-18", "22.6 and 25.7 while the index traded at 35 to 42"),
    ("GVZ", "2009-03-23", "2009-03-23", "29.8 between 38.9 and 36.3"),
]


# ------------------------------------------------------------------- downloads
def _download_yahoo(ticker: str, attempts: int = 4) -> pd.DataFrame:  # pragma: no cover - network
    import yfinance as yf

    for i in range(attempts):
        try:
            df = yf.Ticker(ticker).history(start=START, end=str((AS_OF + pd.Timedelta(days=1)).date()),
                                           auto_adjust=True, actions=False, raise_errors=True)
            if df is not None and len(df):
                df = df.rename(columns=str.lower)[list(FIELDS)].astype("float64")
                df.index = _naive_dates(df.index)
                return df
            raise RuntimeError("empty")
        except Exception as exc:
            if i == attempts - 1:
                raise
            log.warning("%s: %s; retrying", ticker, exc)
            time.sleep(3 * 2 ** i)
    raise AssertionError("unreachable")


def raw_frame(source: str, ticker: str, refresh: bool = False) -> pd.DataFrame:
    """Unclean download of one ticker (columns ``FIELDS``), cached as its own file."""
    if source == "splice":
        from .store import base_store

        gold = base_store(refresh)["gold"]
        return gold.reindex(columns=list(FIELDS))
    path = RAW / f"{source}_{_safe(ticker)}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=["date"], index_col="date")
    if source == "fred":
        s = download_fred(ticker, START)
        df = pd.DataFrame({"close": s}).reindex(columns=list(FIELDS))
    else:
        df = _download_yahoo(ticker)
    time.sleep(0.7)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")  # never leave a half-written cache behind
    df.to_csv(tmp, index_label="date")
    tmp.replace(path)
    return df


# --------------------------------------------------------------------- cleaning
def clean(raw: pd.DataFrame, asset: str, corrections=None) -> pd.DataFrame:
    """Apply the cleaning rules of the module docstring to one asset."""
    df = raw.reindex(columns=list(FIELDS)).astype("float64")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[df.index.dayofweek < 5].loc[:AS_OF]
    price = ["open", "high", "low", "close"]
    df[price] = df[price].where(df[price] > 0)
    df["volume"] = df["volume"].where(df["volume"] >= 0)
    for name, first, last, _why in CORRECTIONS if corrections is None else corrections:
        if name == asset:
            df.loc[pd.Timestamp(first):pd.Timestamp(last)] = np.nan
    df = df[df["close"].notna()]
    close = df["close"]
    run = close.groupby((close != close.shift()).cumsum()).cumcount() + 1
    df = df[run < STALE_RUN].copy()
    tol = 1e-6 * df["close"]
    bad = (df["high"] < df[["open", "close", "low"]].max(axis=1) - tol) | (
        df["low"] > df[["open", "close", "high"]].min(axis=1) + tol)
    df.loc[bad, ["open", "high", "low"]] = np.nan
    return df


def to_usd(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """US dollars per unit of foreign currency for a FRED exchange rate."""
    if ticker not in INVERT:
        return raw
    out = raw.copy()
    out["close"] = 1.0 / raw["close"].where(raw["close"] > 0)
    return out


def build_panel(refresh: bool = False) -> tuple[Panel, dict[str, str]]:
    """(panel, dropped asset -> reason)."""
    frames, dropped = {}, {}
    for ident, row in UNIVERSE.iterrows():
        try:
            raw = raw_frame(row.source, row.ticker, refresh)
        except Exception as exc:  # pragma: no cover - network
            dropped[ident] = f"download failed: {exc}"
            log.warning("dropping %s: %s", ident, exc)
            continue
        if row.source == "fred":
            raw = to_usd(raw, row.ticker)
        df = clean(raw, ident)
        if len(df) < MIN_DAYS:
            dropped[ident] = f"only {len(df)} days"
            continue
        frames[ident] = df
    wide = {f: pd.DataFrame({k: v[f] for k, v in frames.items()}).sort_index() for f in FIELDS}
    meta = UNIVERSE.loc[list(frames)].copy()
    return Panel(wide["close"], meta, wide["open"], wide["high"], wide["low"], wide["volume"]), dropped


def load_panel(refresh: bool = False) -> Panel:
    path = CACHE / "panel.pkl"
    if path.exists() and not refresh:
        return pd.read_pickle(path)
    panel, dropped = build_panel(refresh)
    if dropped:
        log.warning("dropped from the panel: %s", dropped)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    pd.to_pickle(panel, tmp)
    tmp.replace(path)
    return panel
