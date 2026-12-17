"""Long/cash backtest with realistic timing, costs and a cash yield.

Timing convention: a signal formed with information up to the close of day t sets
the position held from the close of t to the close of t + 1 (``execution_lag=1``).
The original notebook multiplied the day-t signal by the day-t return, i.e. it was
paid for the move that had already happened by the time the signal was known.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS = 252


def signal_from_probs(p: pd.Series, threshold: float | pd.Series = 0.5) -> pd.Series:
    """1 = hold GLD, 0 = hold cash. NaN where there is no prediction."""
    if isinstance(threshold, pd.Series):
        threshold = threshold.reindex(p.index)
    sig = (p > threshold).astype("float64")
    return sig.where(p.notna())


def rebalance(signal: pd.Series, every: int = 1) -> pd.Series:
    """Act on the signal only every ``every`` days (from its first value) and hold the
    position in between: monthly rebalancing with ``every=21``."""
    if every <= 1:
        return signal
    valid = signal.dropna()
    keep = valid.iloc[::every]
    return keep.reindex(signal.index).ffill().where(signal.index >= valid.index[0])


def run_backtest(
    signal: pd.Series,
    asset_ret: pd.Series,
    rf: pd.Series,
    cost_bps: float = 2.0,
    execution_lag: int = 1,
) -> pd.DataFrame:
    """Daily P&L of holding ``signal`` (0..1, decided at each close) in the asset and
    the rest in cash. Days before the first signal are excluded."""
    idx = asset_ret.index
    pos = signal.reindex(idx).shift(execution_lag)
    first = pos.first_valid_index()
    if first is None:
        raise ValueError("signal has no overlap with the return series")
    pos = pos.loc[first:].ffill().fillna(0.0)
    r = asset_ret.loc[first:].fillna(0.0)
    cash = rf.reindex(idx).loc[first:].fillna(0.0)
    turnover = pos.diff().abs()
    turnover.iloc[0] = abs(pos.iloc[0])  # entering the first position costs too
    ret = pos * r + (1 - pos) * cash - turnover * cost_bps / 1e4
    return pd.DataFrame(
        {"position": pos, "turnover": turnover, "ret": ret, "excess": ret - cash, "asset_ret": r, "rf": cash}
    )


def run_backtest_open(
    signal: pd.Series,
    open_: pd.Series,
    close: pd.Series,
    rf: pd.Series,
    cost_bps: float = 2.0,
) -> pd.DataFrame:
    """Like ``run_backtest``, but a signal formed at the close of day t is traded at the
    *open* of day t + 1. Day t's return splits into the overnight gap (close t-1 to
    open t), earned by the position held before the open, and the session (open t to
    close t), earned by the position taken at the open."""
    idx = close.index
    pos = signal.reindex(idx).shift(1)  # position held from the open of each day
    first = pos.first_valid_index()
    if first is None:
        raise ValueError("signal has no overlap with the price series")
    pos = pos.loc[first:].ffill().fillna(0.0)
    prev = pos.shift(1).fillna(0.0)  # position held over the overnight gap
    o, c = open_.reindex(idx).loc[first:], close.loc[first:]
    overnight = (o / c.shift(1).reindex(o.index) - 1).fillna(0.0)
    session = (c / o - 1).fillna(0.0)
    cash = rf.reindex(idx).loc[first:].fillna(0.0)
    turnover = (pos - prev).abs()
    ret = (1 + prev * overnight) * (1 + pos * session) - 1 + (1 - pos) * cash - turnover * cost_bps / 1e4
    r = close.pct_change().loc[first:].fillna(0.0)
    return pd.DataFrame(
        {"position": pos, "turnover": turnover, "ret": ret, "excess": ret - cash, "asset_ret": r, "rf": cash}
    )


def performance(bt: pd.DataFrame, periods: int = PERIODS) -> dict:
    ret, ex = bt["ret"], bt["excess"]
    n = len(ret)
    years = n / periods
    equity = (1 + ret).cumprod()
    dd = equity / equity.cummax() - 1
    sd = ex.std(ddof=1)
    downside = np.sqrt((np.minimum(ex, 0.0) ** 2).mean())
    cagr = equity.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan
    long_days = bt["position"] > 0
    return {
        "start": str(ret.index[0].date()),
        "end": str(ret.index[-1].date()),
        "years": round(years, 2),
        "total_return": equity.iloc[-1] - 1,
        "cagr": cagr,
        "vol": ret.std(ddof=1) * np.sqrt(periods),
        "sharpe": ex.mean() / sd * np.sqrt(periods) if sd > 0 else np.nan,
        "sortino": ex.mean() * periods / (downside * np.sqrt(periods)) if downside > 0 else np.nan,
        "max_drawdown": dd.min(),
        "calmar": cagr / abs(dd.min()) if dd.min() < 0 else np.nan,
        "exposure": bt["position"].mean(),
        "turnover_per_year": bt["turnover"].sum() / years if years > 0 else np.nan,
        "hit_rate_when_long": (bt.loc[long_days, "asset_ret"] > bt.loc[long_days, "rf"]).mean()
        if long_days.any()
        else np.nan,
    }


def buy_and_hold(asset_ret: pd.Series, rf: pd.Series, start=None, cost_bps: float = 0.0) -> pd.DataFrame:
    sig = pd.Series(1.0, index=asset_ret.index)
    bt = run_backtest(sig, asset_ret, rf, cost_bps=cost_bps, execution_lag=0)
    return bt.loc[start:] if start is not None else bt


def vol_target_weights(
    asset_ret: pd.Series, target: float = 0.15, lam: float = 0.94, cap: float = 1.0, warmup: int = 63
) -> pd.Series:
    """Exposure that scales a position to a target annual volatility.

    Uses a RiskMetrics EWMA of past squared returns, so the weight on day t only uses
    returns up to the close of t. ``cap=1`` means no leverage: the overlay can only
    reduce exposure when gold is more volatile than the target.
    """
    r2 = asset_ret.fillna(0.0) ** 2
    var = r2.ewm(alpha=1 - lam, adjust=False).mean()
    vol = np.sqrt(var * PERIODS)
    w = (target / vol).clip(upper=cap)
    w.iloc[:warmup] = np.nan
    return w


def trend_signal(price: pd.Series, window: int = 200) -> pd.Series:
    """Classic trend filter: hold the asset while it trades above its moving average."""
    ma = price.rolling(window).mean()
    return (price > ma).astype("float64").where(ma.notna())
