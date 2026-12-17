"""Synthetic market data with the same shape as the real dataset.

Used by the tests and for running the pipeline offline. ``signal`` plants a genuine,
known relationship (gold drifts against the dollar's recent trend) so tests can check
that the pipeline finds real structure, and finds none when there is none.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Dataset, assemble_dataset, fixed_release_dates


def synthetic_raw(start: str = "2004-01-01", end: str = "2016-12-31", seed: int = 0, signal: float = 0.0):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range(start, end)
    n = len(cal)

    def walk(sigma, s0, mu=0.0):
        return s0 * np.exp(np.cumsum(rng.normal(mu, sigma, n)))

    dxy = walk(0.005, 90.0)
    dxy_trend = pd.Series(np.log(dxy)).diff(21).shift(2).fillna(0.0).to_numpy()
    gold_ret = rng.normal(0.0002, 0.01, n) - signal * np.sign(dxy_trend) * 0.002
    yahoo = pd.DataFrame(
        {
            "GLD": 100 * np.exp(np.cumsum(gold_ret)),
            "DXY": dxy,
            "TNX": np.clip(3 + np.cumsum(rng.normal(0, 0.03, n)), 0.2, None),
            "IRX": np.clip(1 + np.cumsum(rng.normal(0, 0.02, n)), 0.0, None),
            "VIX": 20 * np.exp(pd.Series(rng.normal(0, 0.05, n)).ewm(alpha=0.05).mean().to_numpy() * 5),
            "MOVE": 90 * np.exp(pd.Series(rng.normal(0, 0.05, n)).ewm(alpha=0.05).mean().to_numpy() * 5),
            "SILVER": walk(0.018, 15.0),
            "COPPER": walk(0.015, 3.0),
            "SPY": walk(0.012, 120.0, 0.0003),
        },
        index=cal,
    )
    # other markets miss a few days that GLD trades (different holiday calendars)
    for col in yahoo.columns.drop("GLD"):
        yahoo.loc[yahoo.sample(frac=0.01, random_state=int(rng.integers(1e9))).index, col] = np.nan

    days = pd.date_range(start, end, freq="D")
    fred_daily = {
        "REAL10": pd.Series(1 + np.cumsum(rng.normal(0, 0.03, len(cal))), index=cal),
        "BEI10": pd.Series(2 + np.cumsum(rng.normal(0, 0.02, len(cal))), index=cal),
        "Y2": pd.Series(np.clip(2 + np.cumsum(rng.normal(0, 0.03, len(cal))), 0.1, None), index=cal),
        "FFR": pd.Series(np.clip(1.5 + np.cumsum(rng.normal(0, 0.01, len(days))), 0.05, None), index=days),
    }
    months = pd.date_range(pd.Timestamp(start) - pd.DateOffset(years=2), end, freq="MS")
    weeks = pd.date_range(pd.Timestamp(start) - pd.DateOffset(years=1), end, freq="W-WED")
    cpi = pd.Series(200 * np.exp(np.cumsum(rng.normal(0.002, 0.002, len(months)))), index=months)
    payrolls = pd.Series(130000 * np.exp(np.cumsum(rng.normal(0.001, 0.002, len(months)))), index=months)
    fed_bs = pd.Series(1e6 * np.exp(np.cumsum(rng.normal(0.001, 0.01, len(weeks)))), index=weeks)
    macro_raw = {
        "CPI": (cpi, fixed_release_dates("CPI", cpi.index)),
        "PAYROLLS": (payrolls, fixed_release_dates("PAYROLLS", payrolls.index)),
        "FED_BS": (fed_bs, fixed_release_dates("FED_BS", fed_bs.index)),
    }
    return yahoo, fred_daily, macro_raw


def synthetic_dataset(start: str = "2004-01-01", end: str = "2016-12-31", seed: int = 0, signal: float = 0.0) -> Dataset:
    yahoo, fred_daily, macro_raw = synthetic_raw(start, end, seed, signal)
    return assemble_dataset(yahoo, fred_daily, macro_raw, {"source": "synthetic", "seed": seed, "signal": signal})
