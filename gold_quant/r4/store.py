"""Assembles the round-4 feature store.

``base_store`` holds the traded asset and cash on the gold calendar, extended back to
August 2000 with COMEX futures (GLD only starts in November 2004). Each source module adds
its raw tables and features. A module in ``MODULES`` must define

* ``SPECS``: a list of ``FeatureSpec``, one per feature;
* ``load(calendar, refresh=False) -> dict[str, RawTable]``: download or read the cache;
* ``build(store) -> DataFrame``: features on ``store.calendar``, using only the store.

``feature_store`` runs them all, applies the look-ahead test to each module and returns the
features with their documentation.
"""
from __future__ import annotations

import importlib
import importlib.util
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import DEFAULT_CACHE, load_yahoo, load_yahoo_ohlc
from .core import AS_OF, FeatureSpec, RawStore, RawTable, check_point_in_time

log = logging.getLogger(__name__)

START = "2000-08-30"  # first day of Yahoo's continuous COMEX gold series
MODULES = ("market_state", "macro", "gold_specific", "events", "volatility")
CACHE = Path(DEFAULT_CACHE).parent / "r4"


def splice_gold(gld: pd.DataFrame, futures: pd.DataFrame) -> pd.DataFrame:
    """GLD prices, continued backwards with futures prices scaled to meet GLD on its first
    day. Columns open, high, low, close (lower case) and ``is_gld``."""
    gld, futures = (d.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna() for d in (gld, futures))
    first = gld.index[0]
    anchor = futures["close"].loc[:first]
    old = futures.loc[futures.index < first] * (gld["close"].iloc[0] / anchor.iloc[-1])
    return pd.concat([old.assign(is_gld=0.0), gld.assign(is_gld=1.0)])


def base_store(refresh: bool = False) -> RawStore:
    """Calendar, ``gold`` (open/high/low/close/is_gld) and ``cash`` (annual T-bill yield, %)."""
    gld = load_yahoo_ohlc("GLD", "2004-01-01", refresh=refresh)
    fut = load_yahoo_ohlc("GC=F", "2000-01-01", refresh=refresh)
    gold = splice_gold(gld, fut).loc[START:AS_OF]
    irx = load_yahoo("1999-01-01", tickers={"IRX": "^IRX"}, refresh=refresh)["IRX"].dropna().loc[:AS_OF]
    return RawStore(pd.DatetimeIndex(gold.index), {
        "gold": RawTable.daily(gold, 0, "Yahoo GLD; COMEX GC=F before 2004-11-18"),
        "cash": RawTable.daily(irx.rename("yield"), 0, "Yahoo ^IRX"),
    })


def gold_close(store: RawStore) -> pd.Series:
    return store["gold"]["close"].reindex(store.calendar)


def cash_return(store: RawStore) -> pd.Series:
    """Simple cash return earned over each calendar day, from the yield known the day before."""
    y = store.align(store["cash"]["yield"], "cash")
    return (y / 100 / 252).shift(1).fillna(0.0).clip(lower=0.0)


def available_modules() -> list[str]:
    return [m for m in MODULES if importlib.util.find_spec(f"gold_quant.r4.{m}") is not None]


def raw_store(modules=None, refresh: bool = False) -> RawStore:
    """Base tables plus the raw tables of every source module."""
    store = base_store(refresh)
    for m in modules or available_modules():
        store = store.merged(importlib.import_module(f"gold_quant.r4.{m}").load(store.calendar, refresh=refresh))
    return store


def build_module(name: str, store: RawStore, check: bool = True) -> tuple[pd.DataFrame, list[FeatureSpec]]:
    mod = importlib.import_module(f"gold_quant.r4.{name}")
    X = mod.build(store)
    names = [s.name for s in mod.SPECS]
    if sorted(names) != sorted(X.columns) or len(set(names)) != len(names):
        raise ValueError(f"{name}: SPECS and built columns differ: {sorted(set(names) ^ set(X.columns))}")
    if check:
        check_point_in_time(mod.build, store)
    return X[names].replace([np.inf, -np.inf], np.nan), list(mod.SPECS)


@lru_cache(maxsize=1)
def feature_store(check: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(features by day, documentation by feature). Reads ``data/r4/features.pkl`` when it
    exists; ``build_feature_store`` recreates it."""
    path = CACHE / "features.pkl"
    if not path.exists():
        return build_feature_store(check=check)
    return pd.read_pickle(path), pd.read_pickle(CACHE / "specs.pkl")


def build_feature_store(check: bool = True, refresh: bool = False, modules=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    store = raw_store(modules, refresh)
    frames, specs = [], []
    for m in modules or available_modules():
        X, s = build_module(m, store, check)
        frames.append(X)
        specs += [{**vars(x), "module": m} for x in s]
        log.info("%s: %d features", m, X.shape[1])
    X = pd.concat(frames, axis=1)
    if X.columns.has_duplicates:
        raise ValueError(f"feature names used twice: {sorted(X.columns[X.columns.duplicated()])}")
    docs = pd.DataFrame(specs).set_index("name")
    docs["first_day"] = X.apply(lambda c: c.first_valid_index())
    docs["coverage_test"] = X.loc["2008-12-04":].notna().mean()
    CACHE.mkdir(parents=True, exist_ok=True)
    X.to_pickle(CACHE / "features.pkl")
    docs.to_pickle(CACHE / "specs.pkl")
    return X, docs
