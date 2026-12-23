"""Round 5: the gold strategy's rule on six asset classes (rules: reports/round5/PROTOCOL.md).

The rule for one asset is the strategy that rounds 1 to 4 could not beat on gold: hold it while
its close is above the average of the last 200 closes, in a size that aims at 15% volatility
and never exceeds 100%. Here each of six asset classes gets one sixth of the money and the
rule runs within each sixth. Nothing is fitted.

``wanted_shares`` turns closes into the share of the money wanted in each asset at each close,
``simulate`` trades towards those shares and returns the daily result.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import trend_signal, vol_target_weights
from .data import load_yahoo

CACHE = Path(__file__).resolve().parent.parent / "data" / "r5"
CLASSES = ("US stocks", "foreign stocks", "real estate", "Treasuries", "commodities", "gold")
# The oldest US-listed fund per class. Gold comes from the caller, as in rounds 1 to 4.
FUNDS = dict(zip(CLASSES, ("SPY", "EFA", "IYR", "IEF", "GSG")))
OTHER_FUNDS = dict(zip(CLASSES, ("VTI", "VEA", "VNQ", "TLT", "DBC", "IAU")))
MUTUAL_FUNDS = dict(zip(CLASSES, ("VFINX", "VGTSX", "VGSIX", "VFITX", "PCRIX")))
VERSIONS = ("equal_shares", "month_end", "equal_risk", "no_trend")


# ------------------------------------------------------------------------ data
def load_closes(funds: dict[str, str], calendar: pd.DatetimeIndex, gold: pd.Series | None = None,
                refresh: bool = False) -> pd.DataFrame:
    """Closes adjusted for dividends on the days of ``calendar``. A missing day keeps the last
    close, for at most five days. ``gold`` adds gold's own series."""
    raw = load_yahoo("1980-01-01", tickers=funds, cache_dir=CACHE, refresh=refresh)
    missing = set(funds) - set(raw)
    if missing:
        raise RuntimeError(f"no prices for {sorted(missing)}")
    series = {k: raw[k] for k in funds} | ({"gold": gold} if gold is not None else {})
    return pd.DataFrame({k: s.dropna().reindex(calendar, method="ffill", limit=5) for k, s in series.items()})


# ---------------------------------------------------------------------- shares
def rule(close: pd.Series, window: int = 200, target: float = 0.15, trend: bool = True) -> pd.Series:
    """The gold strategy's position (0 to 1) in one asset, decided at each close. Without
    ``trend`` only the volatility target is left. No value before ``window`` closes exist."""
    c = close.dropna()
    up = trend_signal(c, window)
    size = vol_target_weights(c.pct_change(), target=target)
    return (size * up if trend else size.where(up.notna())).reindex(close.index)


def wanted_shares(closes: pd.DataFrame, version: str = "equal_shares", window: int = 200, target: float = 0.15) -> pd.DataFrame:
    """Share of the money wanted in each asset at each close. An asset joins once it has
    ``window`` closes; the assets that have joined divide the money equally."""
    if version not in VERSIONS:
        raise ValueError(f"unknown version {version!r}")
    pos = pd.DataFrame({k: rule(c, window, target, trend=version != "no_trend") for k, c in closes.items()})
    joined = pos.notna().sum(axis=1)
    if version == "equal_risk":  # the same risk per asset: no limit per asset, 100% for the sum
        up = pd.DataFrame({k: trend_signal(c.dropna(), window).reindex(c.index) for k, c in closes.items()})
        pos = up * pd.DataFrame({k: vol_target_weights(c.dropna().pct_change(), target=target, cap=np.inf).reindex(c.index)
                                 for k, c in closes.items()})
    shares = pos.fillna(0.0).div(joined.where(joined > 0), axis=0)
    if version == "equal_risk":
        shares = shares.div(shares.sum(axis=1).clip(lower=1.0), axis=0)
    return shares


def month_ends(days: pd.DatetimeIndex) -> pd.Series:
    """True on the last trading day of each month. Exchange holidays are published years ahead,
    so this uses nothing unknown; after the last day the next weekday is assumed to trade."""
    following = days[1:].append(pd.DatetimeIndex([days[-1] + pd.offsets.BDay()]))
    return pd.Series(following.month != days.month, index=days)


# ------------------------------------------------------------------ simulation
def simulate(shares: pd.DataFrame, closes: pd.DataFrame, rf: pd.Series, start, end=None, monthly: bool = False,
             cost_bps: float = 2.0, lag: int = 1) -> pd.DataFrame:
    """Daily result of trading towards ``shares``, with the rest of the money in T-bills.

    Shares wanted at the close of day t are traded at that close (``lag=1``) or one close
    later (``lag=2``) and earn from then on. Between trades prices move the shares; with
    ``monthly`` trades happen only on the first day and at the last close of each month. A
    trade costs ``cost_bps`` of the amount bought or sold, charged on the next day."""
    days = closes.loc[pd.Timestamp(start):end].index
    want = shares.shift(lag - 1).reindex(days).to_numpy(float)
    if np.isnan(want).any():
        raise ValueError("no wanted shares on some days")
    r = closes.pct_change(fill_method=None).reindex(days).fillna(0.0).to_numpy(float)
    cash = rf.reindex(days).fillna(0.0).to_numpy(float)
    trade = month_ends(days).to_numpy() if monthly else np.ones(len(days), dtype=bool)
    out = np.zeros((len(days) - 1, 3))
    held, due = want[0], want[0].sum()
    for t in range(1, len(days)):
        gross = held @ r[t] + (1.0 - held.sum()) * cash[t]
        out[t - 1] = held.sum(), due, gross - due * cost_bps / 1e4
        held, due = held * (1.0 + r[t]) / (1.0 + gross), 0.0
        if trade[t]:
            held, due = want[t], np.abs(want[t] - held).sum()
    bt = pd.DataFrame(out, index=days[1:], columns=["position", "turnover", "ret"])
    bt["excess"], bt["asset_ret"], bt["rf"] = bt["ret"] - cash[1:], r[1:].mean(axis=1), cash[1:]
    return bt


def run_version(closes: pd.DataFrame, rf: pd.Series, version: str, start, end=None, window: int = 200, target: float = 0.15,
                cost_bps: float = 2.0, lag: int = 1) -> pd.DataFrame:
    """Daily result of one registered version."""
    shares = wanted_shares(closes, "equal_shares" if version == "month_end" else version, window, target)
    return simulate(shares, closes, rf, start, end, monthly=version == "month_end", cost_bps=cost_bps, lag=lag)


def buy_and_hold_all(closes: pd.DataFrame, rf: pd.Series, start, end=None, window: int = 200, cost_bps: float = 2.0,
                     lag: int = 1) -> pd.DataFrame:
    """Equal shares of every asset that has joined, restored at the end of each month."""
    joined = pd.DataFrame({k: rule(c, window, trend=False).notna() for k, c in closes.items()}).astype(float)
    shares = joined.div(joined.sum(axis=1).replace(0.0, np.nan), axis=0)
    return simulate(shares, closes, rf, start, end, monthly=True, cost_bps=cost_bps, lag=lag)


def fixed_mix(closes: pd.DataFrame, rf: pd.Series, mix: dict[str, float], start, end=None, cost_bps: float = 2.0) -> pd.DataFrame:
    """Buy and hold of a mix whose shares are restored at the end of each month."""
    c = closes[list(mix)]
    return simulate(pd.DataFrame(mix, index=c.index), c, rf, start, end, monthly=True, cost_bps=cost_bps)


def at_risk_of(bt: pd.DataFrame, other: pd.DataFrame, spread: float = 0.01) -> tuple[pd.DataFrame, float]:
    """``bt`` scaled to the volatility of ``other`` over the whole period (known only
    afterwards, so for comparison only). Money beyond 100% is borrowed at the T-bill rate
    plus ``spread``. Returns the result and the factor."""
    k = float(other["excess"].std() / bt["excess"].std())
    out = bt.copy()
    out["position"], out["turnover"] = k * bt["position"], k * bt["turnover"]
    out["excess"] = k * bt["excess"] - (out["position"] - 1.0).clip(lower=0.0) * spread / 252
    out["ret"] = out["excess"] + bt["rf"]
    return out, k
