"""Multi-asset test: the gold rule applied to a diversified set of assets.

The rules and constants here were committed, with ``reports/multi/PREREG.md``, before
any return was computed. Timing follows ``backtest.py``: weights decided at the close
of day t earn the return from the close of t to the close of t + 1.

ETFs are used rather than Yahoo's continuous futures: those are stitched front-month
prices without roll adjustment, so their "returns" contain gaps nobody could earn.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .backtest import PERIODS, trend_signal
from .data import DEFAULT_CACHE, load_yahoo, research_end
from .features import make_labels
from .models import make_model
from .validation import purged_walk_forward

UNIVERSE: dict[str, list[str]] = {
    "equities": ["SPY", "IWM", "EFA", "EEM", "EWJ", "VNQ"],
    "bonds": ["TLT", "IEF", "TIP", "LQD", "HYG", "EMB"],
    "metals": ["GLD", "SLV", "PPLT", "DBB"],
    "energy_agriculture": ["USO", "UNG", "DBA"],
    "currencies": ["FXE", "FXY", "FXB", "FXA", "FXC", "FXF"],
}
ASSETS = [a for members in UNIVERSE.values() for a in members]
LIQUID = {"SPY", "IWM", "EFA", "EEM", "TLT", "IEF", "LQD", "HYG", "GLD"}
COST_BPS = pd.Series({a: 2.0 if a in LIQUID else 5.0 for a in ASSETS})  # one way

EVAL_START = "2008-12-05"  # the first out-of-sample day of rounds 1-3
TARGET_VOL = 0.10
VOL_LAMBDA = 0.94  # per-asset volatility, as in the gold rule
COV_LAMBDA = 0.97  # portfolio covariance
WARMUP = 200  # days of own history before an asset is held (the trend window)
REBALANCE = 5
SPREAD = 0.005  # annual: paid over T-bills on borrowed cash, and on short positions


def load_universe(cache_dir: Path = DEFAULT_CACHE, refresh: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """Adjusted closes on the SPY calendar and the daily T-bill return (holdout excluded)."""
    raw = load_yahoo("2004-01-01", research_end(None), {**{a: a for a in ASSETS}, "IRX": "^IRX"}, cache_dir, refresh)
    missing = [a for a in ASSETS + ["IRX"] if a not in raw]
    if missing:
        raise RuntimeError(f"universe incomplete, missing {missing}")
    raw = raw.ffill(limit=5).loc[raw["SPY"].dropna().index]
    rf = (raw["IRX"] / 100 / PERIODS).shift(1).fillna(0.0).clip(lower=0.0).rename("rf")
    return raw[ASSETS], rf


# ------------------------------------------------------------------ signals
def trend(prices: pd.DataFrame, short: bool = False) -> pd.DataFrame:
    """1 above the 200-day average, otherwise 0 (or -1 with ``short``)."""
    s = prices.apply(trend_signal)
    return 2 * s - 1 if short else s


def momentum(prices: pd.DataFrame, windows=(21, 63, 252)) -> pd.DataFrame:
    """Share of the 1-, 3- and 12-month price changes that are positive (0 to 1)."""
    votes = [(prices > prices.shift(w)).astype(float).where(prices.shift(w).notna()) for w in windows]
    return sum(votes) / len(windows)


# ------------------------------------------------------------------- sizing
def size(
    returns: pd.DataFrame,
    signal: pd.DataFrame | None = None,
    classes: dict[str, list[str]] = UNIVERSE,
    target: float = TARGET_VOL,
    gross_cap: float = 1.0,
    scale_on_signal: bool = False,
) -> pd.DataFrame:
    """Target weights at each close, using returns up to that close only.

    Asset classes get equal risk budgets, split equally among the class's available
    assets, and each asset is held inversely to its volatility. The book is scaled to
    ``target`` volatility with an EWMA covariance, then to ``gross_cap``. The scale is
    set on the book with every signal on, so an asset switched off goes to cash instead
    of levering the others; ``scale_on_signal`` (long/short) uses the signed book.
    """
    r = returns.fillna(0.0)
    ready = returns.notna().cumsum() >= WARMUP
    vol = np.sqrt((returns**2).ewm(alpha=1 - VOL_LAMBDA, adjust=False, ignore_na=True).mean() * PERIODS)
    base = pd.DataFrame(0.0, index=returns.index, columns=returns.columns)
    n_classes = sum(ready[m].any(axis=1).astype(int) for m in classes.values())
    for members in classes.values():
        n = ready[members].sum(axis=1)
        base[members] = (1 / vol[members]).where(ready[members], 0.0).div((n * n_classes).where(n > 0), axis=0).fillna(0.0)
    sig = pd.DataFrame(1.0, index=base.index, columns=base.columns) if signal is None else signal.reindex_like(base).fillna(0.0)
    signed = base * sig
    ref = (signed if scale_on_signal else base).to_numpy()

    R, S, out = r.to_numpy(), signed.to_numpy(), np.zeros(base.shape)
    cov = np.zeros((R.shape[1],) * 2)
    for t in range(len(R)):
        cov = COV_LAMBDA * cov + (1 - COV_LAMBDA) * np.outer(R[t], R[t])
        sd = np.sqrt(ref[t] @ cov @ ref[t] * PERIODS)
        gross = np.abs(ref[t]).sum()
        if sd > 0 and gross > 0:
            out[t] = S[t] * min(target / sd, gross_cap / gross)
    return pd.DataFrame(out, index=base.index, columns=base.columns)


# ----------------------------------------------------------------- backtest
def run_portfolio(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    rf: pd.Series,
    cost_bps: pd.Series | float = COST_BPS,
    start: str | None = EVAL_START,
    every: int = REBALANCE,
    lag: int = 1,
    offset: int = 0,
    spread: float = SPREAD,
) -> pd.DataFrame:
    """Daily P&L. ``weights[t]`` is decided at the close of t and traded ``lag - 1`` days
    later at the close. Weights drift with prices between rebalances. Uninvested cash
    earns T-bills; borrowed cash and short positions cost ``spread`` a year on top."""
    if lag < 1:
        raise ValueError("lag must be at least 1: weights cannot earn the day they are decided on")
    W = weights.shift(lag).loc[start:]
    R = returns.reindex(W.index)[W.columns].fillna(0.0).to_numpy()
    cash = rf.reindex(W.index).fillna(0.0).to_numpy()
    c = np.broadcast_to(np.asarray(cost_bps if np.isscalar(cost_bps) else cost_bps[W.columns], float), R.shape[1:]) / 1e4
    T = W.fillna(0.0).to_numpy()
    held, rows, book = np.zeros(R.shape[1]), [], []
    for t in range(len(R)):
        trade = np.zeros_like(held)
        if t == 0 or (t - offset) % every == 0:
            trade, held = np.abs(T[t] - held), T[t].copy()
        net, gross = held.sum(), np.abs(held).sum()
        fee = spread / PERIODS * (max(net - 1, 0.0) + np.abs(held[held < 0]).sum())
        ret = held @ R[t] + (1 - net) * cash[t] - fee - trade @ c
        rows.append((net, gross, trade.sum(), ret, ret - cash[t], cash[t]))
        book.append(held)
        held = held * (1 + R[t]) / (1 + ret)
    out = pd.DataFrame(rows, index=W.index, columns=["position", "gross", "turnover", "ret", "excess", "rf"])
    out.attrs["held"] = pd.DataFrame(book, index=W.index, columns=W.columns)
    return out


# ---------------------------------------------------------- pooled forecast
def panel_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Price-only features, scaled by each asset's own volatility so that one model can be
    shared by all assets. Index: (date, asset)."""
    lr = np.log(prices).diff()
    vol = lr.rolling(63).std()
    f = {f"mom_{n}": np.log(prices / prices.shift(n)) / (vol * np.sqrt(n)) for n in (5, 21, 63, 252)}
    f["dist_ma200"] = np.log(prices / prices.rolling(200).mean()) / (vol * np.sqrt(200))
    f["vol_ratio"] = np.log(lr.rolling(21).std() / lr.rolling(252).std())
    return pd.concat({k: v.stack() for k, v in f.items()}, axis=1).dropna().sort_index()


def pooled_probs(prices: pd.DataFrame, rf: pd.Series, horizon: int = 10, min_train: int = 756, refit_every: int = 21, embargo: int = 1):
    """Purged walk-forward logit shared by all assets. Folds are cut by date, so no asset's
    future can reach another asset's forecast. Returns (probabilities, labels), date x asset."""
    X = panel_features(prices)
    labels = pd.DataFrame({a: make_labels(prices[a], rf, horizon)["label"] for a in prices})
    y = labels.stack().reindex(X.index)
    dates = X.index.get_level_values(0).unique()
    code = dates.get_indexer(X.index.get_level_values(0))
    parts = []
    for fold in purged_walk_forward(len(dates), horizon, min_train, refit_every, None, embargo):
        tr = (code >= fold.train[0]) & (code <= fold.train[-1]) & y.notna().to_numpy()
        te = (code >= fold.test[0]) & (code <= fold.test[-1])
        model = make_model("logit").fit(X[tr], y[tr].astype(int))
        parts.append(pd.Series(model.predict_proba(X[te])[:, 1], index=X.index[te]))
    return pd.concat(parts).unstack().reindex(columns=prices.columns), labels


def _auc(p: np.ndarray, y: np.ndarray) -> float:
    n1 = y.sum()
    n0 = len(y) - n1
    return (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def mean_within_asset_auc(p: pd.DataFrame, y: pd.DataFrame, block: int = 21, n_boot: int = 500, seed: int = 0) -> dict:
    """Average of each asset's own AUC, so differences in assets' average returns do not
    count as skill. The interval resamples blocks of dates jointly across assets."""
    y = y.reindex_like(p)
    P, Y = p.to_numpy(), y.to_numpy()

    def stat(idx):
        out = []
        for j in range(P.shape[1]):
            a, b = P[idx, j], Y[idx, j]
            ok = np.isfinite(a) & np.isfinite(b)
            out.append(_auc(a[ok], b[ok]))
        return np.array(out)

    n, rng = len(P), np.random.default_rng(seed)
    point = stat(np.arange(n))
    boots = []
    for _ in range(n_boot):
        s = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        boots.append(np.nanmean(stat((s[:, None] + np.arange(block)).ravel()[:n])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"auc": float(np.nanmean(point)), "ci_low": float(lo), "ci_high": float(hi),
            "per_asset": dict(zip(p.columns, np.round(point, 4).tolist()))}


# --------------------------------------------------------------- statistics
def alpha(excess: pd.Series, bench: pd.Series | pd.DataFrame, lags: int = 21) -> dict:
    """OLS alpha over benchmark excess returns, with a Newey-West t-statistic."""
    b = bench.to_frame("b") if isinstance(bench, pd.Series) else bench
    df = pd.concat([excess.rename("_x"), b], axis=1).dropna()
    A = np.column_stack([np.ones(len(df)), df[b.columns].to_numpy()])
    x = df["_x"].to_numpy()
    beta = np.linalg.lstsq(A, x, rcond=None)[0]
    e = x - A @ beta
    u = A * e[:, None]
    M = u.T @ u
    for k in range(1, lags + 1):
        G = u[k:].T @ u[:-k]
        M += (1 - k / (lags + 1)) * (G + G.T)
    inv = np.linalg.inv(A.T @ A)
    return {"alpha_annual": float(beta[0] * PERIODS), "t": float(beta[0] / np.sqrt((inv @ M @ inv)[0, 0])),
            "beta": dict(zip(b.columns, beta[1:].tolist())),
            "appraisal_ratio": float(beta[0] / e.std(ddof=A.shape[1]) * np.sqrt(PERIODS))}
