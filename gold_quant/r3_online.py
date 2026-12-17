"""Round 3 (r3_online): online learners and expert aggregation. All updates use only
samples whose label is realised (s <= t - horizon - embargo)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def online_linear(X: pd.DataFrame, y: pd.Series, start: int, horizon=10, embargo=1,
                  kind="sgd", lr=0.01, forget=0.001, q=1e-5, prior_var=1e-3, warm=756):
    """Daily online logistic model. At day t the newly matured sample s=t-horizon-embargo
    is learned, then t is predicted. Standardisation uses the first `warm` rows only
    (all matured by the first prediction day). kind: 'sgd' (ridge-forgetting SGD) or
    'ekf' (extended Kalman filter, random-walk weights)."""
    Xv, yv = X.to_numpy(float), y.to_numpy(float)
    n, d = Xv.shape
    mu, sd = np.nanmean(Xv[:warm], 0), np.nanstd(Xv[:warm], 0) + 1e-9
    Z = np.column_stack([np.ones(n), np.nan_to_num(np.clip((Xv - mu) / sd, -4, 4), nan=0.0)])
    w = np.zeros(d + 1)
    P = np.eye(d + 1) * prior_var
    out = np.full(n, np.nan)
    gap = horizon + embargo
    for t in range(n):
        s = t - gap
        if s >= 0 and not np.isnan(yv[s]):
            z, tgt = Z[s], yv[s]
            p = _sig(z @ w)
            if kind == "sgd":
                w = (1 - forget) * w + lr * (tgt - p) * z
            else:
                P = P + q * np.eye(d + 1)
                Pz = P @ z
                v = p * (1 - p) + 1e-6
                k = Pz * v / (1 + v * (z @ Pz))
                w = w + k * (tgt - p)
                P = P - np.outer(k, Pz)
        if t >= start:
            out[t] = _sig(Z[t] @ w)
    return out


def expert_signals(ds, X: pd.DataFrame) -> pd.DataFrame:
    """0/1 'hold gold' calls from information at the close of t."""
    gl = ds.gld
    e = {}
    for n in (50, 100, 200):
        ma = gl.rolling(n).mean()
        e[f"trend_{n}d"] = (gl > ma).astype(float).where(ma.notna())
    for n in (21, 63, 126, 252):
        m = gl / gl.shift(n) - 1
        e[f"mom_{n}d"] = (m > 0).astype(float).where(m.notna())
    e = pd.DataFrame(e).reindex(X.index)
    e["real_yield_down"] = (X["real10_chg_21"] < 0).astype(float).where(X["real10_chg_21"].notna())
    e["dxy_down"] = (X["dxy_ret_21"] < 0).astype(float).where(X["dxy_ret_21"].notna())
    e["always_long"] = 1.0
    return e.fillna(0.5)


def hedge(E: pd.DataFrame, y: pd.Series, fwd_excess: pd.Series, vol63: pd.Series, start: int,
          loss="label", eta=0.1, discount=0.995, horizon=10, embargo=1) -> np.ndarray:
    """Hedge forecaster; weights at t use losses of samples s <= t-horizon-embargo only.
    Output = weighted mean of the experts' 0/1 calls (a score in [0,1])."""
    Ev = E.to_numpy(float)
    n, k = Ev.shape
    L = np.zeros(k)
    out = np.full(n, np.nan)
    gap = horizon + embargo
    yv, fx, vv = y.to_numpy(float), fwd_excess.to_numpy(float), vol63.to_numpy(float)
    for t in range(n):
        s = t - gap
        if s >= 0 and not np.isnan(yv[s]):
            if loss == "label":
                l = np.abs(yv[s] - Ev[s])
            else:
                z = fx[s] / (vv[s] * np.sqrt(horizon) + 1e-9)
                l = 0.5 * (1 - np.tanh(Ev[s] * z))
            L = discount * L + l
        if t >= start:
            w = np.exp(-eta * (L - L.min()))
            out[t] = (w / w.sum()) @ Ev[t]
    return out
