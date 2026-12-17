"""Volatility forecasting: forecast risk instead of direction.

Gold's daily direction is close to a coin flip, but its volatility clusters, so the
size of future moves is forecastable. This module compares three forecasts of the
average daily variance over the next ``horizon`` trading days:

* EWMA: the RiskMetrics estimate (decay 0.94) used by the round-1 overlay.
* HAR: Corsi's (2009) heterogeneous autoregression on the log of daily, weekly and
  monthly realised variance, where daily variance is the Garman-Klass range estimator
  plus the squared overnight gap (more precise than a squared close-to-close return).
* HAR + GVZ: the same, plus the variance implied by the CBOE gold volatility index.

HAR models are refitted walk-forward (expanding window, monthly refits) and training
stops ``horizon + 1`` days before each forecast, so every training target was known.
Forecasts are scored with QLIKE, the loss that ranks variance forecasts consistently
when the realised target is noisy (Patton 2011), and compared with a Diebold-Mariano
test using Newey-West standard errors (targets overlap).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .validation import purged_walk_forward

PERIODS = 252
_FLOOR = 1e-8  # variance floor (daily), avoids log(0) on a day with no range


def daily_variance(ohlc: pd.DataFrame) -> pd.Series:
    """Garman-Klass intraday variance plus the squared overnight log gap, per day."""
    o, h, l, c = (np.log(ohlc[k]) for k in ("Open", "High", "Low", "Close"))
    overnight = o - c.shift(1)
    gk = 0.5 * (h - l) ** 2 - (2 * np.log(2) - 1) * (c - o) ** 2
    return (overnight**2 + gk).clip(lower=_FLOOR).rename("daily_var")


def forward_variance(ret: pd.Series, horizon: int = 21) -> pd.Series:
    """Mean squared daily return over the next ``horizon`` days (t+1 .. t+horizon):
    the realised quantity a volatility target is exposed to. NaN where not yet known."""
    r2 = ret**2
    return r2.rolling(horizon).mean().shift(-horizon).rename("fwd_var")


def ewma_variance(ret: pd.Series, lam: float = 0.94) -> pd.Series:
    """RiskMetrics daily variance from returns up to and including day t."""
    return (ret.fillna(0.0) ** 2).ewm(alpha=1 - lam, adjust=False).mean().rename("ewma")


def har_design(dvar: pd.Series, implied_vol: pd.Series | None = None) -> pd.DataFrame:
    """Log daily, weekly and monthly realised variance (and log implied daily variance)."""
    X = pd.DataFrame({
        "log_rv_d": np.log(dvar),
        "log_rv_w": np.log(dvar.rolling(5).mean()),
        "log_rv_m": np.log(dvar.rolling(22).mean()),
    })
    if implied_vol is not None:
        X["log_iv"] = np.log((implied_vol / 100) ** 2 / PERIODS)
    return X


def walk_forward_har(
    X: pd.DataFrame,
    target: pd.Series,
    horizon: int = 21,
    min_train: int = 756,
    refit_every: int = 21,
    embargo: int = 1,
) -> pd.Series:
    """Out-of-sample HAR forecasts of the mean daily variance over the next ``horizon``
    days. OLS on log variance; forecasts are exp(fit + residual variance / 2)."""
    X = X.dropna()
    y = np.log(target.reindex(X.index))
    A = np.column_stack([np.ones(len(X)), X.to_numpy()])
    out = np.full(len(X), np.nan)
    for fold in purged_walk_forward(len(X), horizon, min_train, refit_every, None, embargo):
        tr = fold.train[np.isfinite(y.to_numpy()[fold.train])]
        beta, *_ = np.linalg.lstsq(A[tr], y.to_numpy()[tr], rcond=None)
        resid = y.to_numpy()[tr] - A[tr] @ beta
        out[fold.test] = np.exp(A[fold.test] @ beta + resid.var(ddof=A.shape[1]) / 2)
    return pd.Series(out, index=X.index, name="har")


def qlike(realised: pd.Series, forecast: pd.Series) -> pd.Series:
    """QLIKE loss: zero for a perfect forecast, penalises under-prediction most."""
    ratio = realised / forecast
    return ratio - np.log(ratio) - 1


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, lags: int = 21) -> dict:
    """Test of equal accuracy. A negative ``mean_diff`` means forecast a is better.
    Newey-West (Bartlett) standard error with ``lags`` lags for overlapping targets."""
    d = (loss_a - loss_b).dropna().to_numpy()
    n = len(d)
    dc = d - d.mean()
    lrv = dc @ dc / n
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (dc[k:] @ dc[:-k]) / n
    t = d.mean() / np.sqrt(lrv / n)
    return {"mean_diff": float(d.mean()), "t_stat": float(t), "p_value": float(2 * stats.norm.sf(abs(t))), "n": n}


def target_weights(daily_var_forecast: pd.Series, target: float = 0.15, cap: float = 1.0) -> pd.Series:
    """Exposure that scales a position to ``target`` annual volatility, never levered."""
    return (target / np.sqrt(daily_var_forecast * PERIODS)).clip(upper=cap)
