"""Out-of-sample evaluation and significance tests.

A backtest is one draw from a noisy process, so every headline number gets a
benchmark and an uncertainty estimate: overlapping labels and autocorrelated
returns are handled with block bootstraps, and the Sharpe ratio is deflated for the
number of configurations tried (Bailey and Lopez de Prado, 2014).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from .backtest import run_backtest

EULER_GAMMA = 0.5772156649015329


# ---------------------------------------------------------------- forecasts
def classification_report(p: pd.Series, y: pd.Series, fwd: pd.Series, base_rate: pd.Series) -> dict:
    """Skill of probabilities ``p`` against labels ``y``, relative to a naive forecast
    that always predicts the training base rate."""
    df = pd.concat({"p": p, "y": y, "fwd": fwd, "base": base_rate}, axis=1, sort=True).dropna()
    yv, pv, bv = df["y"].to_numpy(), df["p"].clip(1e-6, 1 - 1e-6).to_numpy(), df["base"].clip(1e-6, 1 - 1e-6).to_numpy()
    ll, ll0 = log_loss(yv, pv, labels=[0, 1]), log_loss(yv, bv, labels=[0, 1])
    br, br0 = brier_score_loss(yv, pv), brier_score_loss(yv, bv)
    majority = max(yv.mean(), 1 - yv.mean())
    return {
        "n": len(df),
        "base_rate": yv.mean(),
        "auc": roc_auc_score(yv, pv),
        "log_loss": ll,
        "log_loss_skill": 1 - ll / ll0,
        "brier_skill": 1 - br / br0,
        "accuracy": ((pv > 0.5) == yv).mean(),
        "majority_accuracy": majority,
        "ic_spearman": stats.spearmanr(df["p"], df["fwd"]).statistic,
    }


def auc_by_year(probs: pd.DataFrame, labels: pd.Series, min_obs: int = 100) -> pd.DataFrame:
    """Out-of-sample AUC of each column of ``probs`` per calendar year."""
    df = pd.concat({**{c: probs[c] for c in probs.columns}, "_y": labels}, axis=1, sort=True).dropna()
    rows = {}
    for year, g in df.groupby(df.index.year):
        if g["_y"].nunique() == 2 and len(g) >= min_obs:
            rows[year] = {c: roc_auc_score(g["_y"], g[c]) for c in probs.columns} | {"n": len(g), "base_rate": g["_y"].mean()}
    return pd.DataFrame(rows).T


def block_bootstrap_auc(p: pd.Series, y: pd.Series, block: int = 21, n_boot: int = 1000, seed: int = 0):
    """95% interval for AUC using a moving-block bootstrap (labels overlap in time)."""
    df = pd.concat({"p": p, "y": y}, axis=1, sort=True).dropna()
    pv, yv = df["p"].to_numpy(), df["y"].to_numpy()
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        idx = _moving_block_indices(len(df), block, rng)
        if 0 < yv[idx].mean() < 1:
            aucs.append(roc_auc_score(yv[idx], pv[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def _moving_block_indices(n: int, block: int, rng) -> np.ndarray:
    starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]


def _stationary_indices(n: int, mean_block: float, rng) -> np.ndarray:
    """Politis-Romano stationary bootstrap (random block lengths, wrap-around)."""
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(n)
    new_block = rng.random(n) < 1.0 / mean_block
    jumps = rng.integers(n, size=n)
    for t in range(1, n):
        idx[t] = jumps[t] if new_block[t] else (idx[t - 1] + 1) % n
    return idx


# ------------------------------------------------------------------ Sharpe
def sharpe(x: np.ndarray, periods: int = 252) -> float:
    sd = np.std(x, ddof=1)
    return float(np.mean(x) / sd * np.sqrt(periods)) if sd > 0 else np.nan


def bootstrap_sharpe_diff(ex_a: pd.Series, ex_b: pd.Series, n_boot: int = 2000, mean_block: float = 21, seed: int = 0) -> dict:
    """Paired stationary bootstrap of Sharpe(a) - Sharpe(b) on the same days."""
    df = pd.concat({"a": ex_a, "b": ex_b}, axis=1, sort=True).dropna()
    a, b = df["a"].to_numpy(), df["b"].to_numpy()
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = _stationary_indices(len(df), mean_block, rng)
        diffs[i] = sharpe(a[idx]) - sharpe(b[idx])
    return {
        "diff": sharpe(a) - sharpe(b),
        "ci_low": np.percentile(diffs, 2.5),
        "ci_high": np.percentile(diffs, 97.5),
        "p_value_a_not_better": float((diffs <= 0).mean()),
    }


def probabilistic_sharpe(ex: pd.Series, sr_benchmark_annual: float = 0.0, periods: int = 252) -> float:
    """P(true Sharpe > benchmark) given sample length, skew and kurtosis (Bailey & LdP 2012)."""
    x = np.asarray(ex.dropna())
    sr = np.mean(x) / np.std(x, ddof=1)
    sr0 = sr_benchmark_annual / np.sqrt(periods)
    g3, g4 = stats.skew(x), stats.kurtosis(x, fisher=False)
    denom = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(len(x) - 1) / denom))


def deflated_sharpe(ex: pd.Series, trial_sharpes_annual, periods: int = 252) -> float:
    """Probabilistic Sharpe against the best Sharpe expected from `len(trials)` unskilled
    trials with the observed dispersion of trial Sharpes (Bailey & LdP 2014)."""
    trials = np.asarray(trial_sharpes_annual, dtype=float) / np.sqrt(periods)
    n = len(trials)
    if n < 2:
        return probabilistic_sharpe(ex, 0.0, periods)
    sd = np.std(trials, ddof=1)
    z = (1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n) + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n * np.e))
    return probabilistic_sharpe(ex, sd * z * np.sqrt(periods), periods)


def circular_shift_test(
    signal: pd.Series,
    asset_ret: pd.Series,
    rf: pd.Series,
    cost_bps: float = 2.0,
    n: int = 500,
    min_shift: int = 252,
    seed: int = 0,
) -> dict:
    """Timing-skill test: rotate the signal against the returns by random offsets.
    The rotations keep exposure, persistence and turnover but destroy any timing
    information, giving a null distribution for the Sharpe ratio."""
    sig = signal.dropna()
    r, cash = asset_ret.reindex(sig.index), rf.reindex(sig.index)
    actual = sharpe(run_backtest(sig, r, cash, cost_bps)["excess"].to_numpy())
    rng = np.random.default_rng(seed)
    vals = sig.to_numpy()
    null = []
    for shift in rng.integers(min_shift, len(sig) - min_shift, size=n):
        rotated = pd.Series(np.roll(vals, shift), index=sig.index)
        null.append(sharpe(run_backtest(rotated, r, cash, cost_bps)["excess"].to_numpy()))
    null = np.asarray(null)
    return {"sharpe": actual, "null_mean": null.mean(), "null_p95": np.percentile(null, 95), "p_value": float((null >= actual).mean())}


def paired_auc_diff(p_a: pd.Series, p_b: pd.Series, y: pd.Series, block: int = 21, n_boot: int = 1000, seed: int = 0) -> dict:
    """AUC(a) - AUC(b) on the same days, with a moving-block bootstrap 95% interval."""
    df = pd.concat({"a": p_a, "b": p_b, "y": y}, axis=1, sort=True).dropna()
    a, b, yv = df["a"].to_numpy(), df["b"].to_numpy(), df["y"].to_numpy()
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = _moving_block_indices(len(df), block, rng)
        if 0 < yv[idx].mean() < 1:
            diffs.append(roc_auc_score(yv[idx], a[idx]) - roc_auc_score(yv[idx], b[idx]))
    return {
        "diff": roc_auc_score(yv, a) - roc_auc_score(yv, b),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "n": len(df),
        "start": str(df.index[0].date()),
    }
