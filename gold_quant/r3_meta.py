"""Round 3 (r3_meta): meta-labeling the 200-day trend signal.

The primary model is the 200-day trend filter. A secondary classifier, trained only on
days when the primary signal was long, predicts whether that long will beat cash over
the next ``horizon`` days. Its out-of-sample probability then filters or sizes the
trend position. The pre-registration is in ``reports/round3/r3_meta.md``.

No look-ahead: the walk-forward uses ``purged_walk_forward`` (expanding window, monthly
refit, purge = horizon + embargo). Every sizing rule uses only predictions and data
available at the close of the decision day.
"""
from __future__ import annotations

import bisect

import numpy as np
import pandas as pd
from scipy import stats

from .backtest import PERIODS, trend_signal
from .data import Dataset
from .models import make_model
from .validation import purged_walk_forward

EXTRA_FEATURES = ["trend_age", "trend_strength", "gld_vol_63", "vol_pct_252", "ewma_vol", "gvz_rel"]


def regime_features(ds: Dataset, cross_asset_lag: int = 1) -> pd.DataFrame:
    """The 6 pre-registered vol/regime features. Each value on day t uses data up to t only."""
    g = ds.gld
    lr = np.log(g).diff()
    ma200 = g.rolling(200).mean()
    above = (g > ma200) & ma200.notna()
    # length of the current above-MA spell (0 when below)
    spell = above.groupby((~above).cumsum()).cumsum().astype(float)
    vol21 = lr.rolling(21).std() * np.sqrt(PERIODS)
    out = pd.DataFrame(index=ds.calendar)
    out["trend_age"] = np.log1p(spell).where(ma200.notna())
    out["trend_strength"] = np.log(g / ma200) / vol21
    out["gld_vol_63"] = lr.rolling(63).std() * np.sqrt(PERIODS)
    out["vol_pct_252"] = vol21.rolling(252).rank(pct=True)
    out["ewma_vol"] = np.sqrt((lr.fillna(0.0) ** 2).ewm(alpha=0.06, adjust=False).mean() * PERIODS)
    if "GVZ" in ds.market:
        gvz = ds.market["GVZ"]
        out["gvz_rel"] = np.log(gvz / gvz.rolling(252, min_periods=126).mean()).shift(cross_asset_lag)
    else:
        out["gvz_rel"] = np.nan
    return out.replace([np.inf, -np.inf], np.nan)


def meta_walk_forward(
    X: pd.DataFrame,
    label: pd.Series,
    primary: pd.Series,
    models=("logit", "xgb"),
    horizon: int = 10,
    min_train: int = 756,
    refit_every: int = 21,
    embargo: int = 1,
    seed: int = 42,
    n_jobs: int = 1,
):
    """Out-of-sample secondary probabilities on every test day (use them where primary = 1).

    Returns (probs DataFrame incl. "ensemble", training base rate of the meta label,
    list of folds). Training rows: purged training window ∩ primary == 1 ∩ label known.
    """
    prim = primary.reindex(X.index)
    lab = label.reindex(X.index)
    folds = purged_walk_forward(len(X), horizon, min_train, refit_every, None, embargo)
    probs = {m: np.full(len(X), np.nan) for m in models}
    base = np.full(len(X), np.nan)
    for fold in folds:
        tr = fold.train
        ok = (prim.iloc[tr] == 1).to_numpy() & lab.iloc[tr].notna().to_numpy()
        ytr = lab.iloc[tr][ok].astype(int)
        if len(ytr) < 100 or ytr.nunique() < 2:
            continue
        Xtr, Xte = X.iloc[tr][ok], X.iloc[fold.test]
        base[fold.test] = ytr.mean()
        for m in models:
            model = make_model(m, seed=seed, n_jobs=n_jobs)
            model.fit(Xtr, ytr)
            probs[m][fold.test] = model.predict_proba(Xte)[:, 1]
    probs = pd.DataFrame(probs, index=X.index)
    if len(models) > 1:
        probs["ensemble"] = probs[list(models)].mean(axis=1)
    return probs, pd.Series(base, index=X.index, name="base_rate"), folds


def expanding_rank(p: pd.Series, mask: pd.Series, min_obs: int = 252) -> pd.Series:
    """Percentile of p_t among the *earlier* values of p on days where ``mask`` is true
    (an ECDF built only from past out-of-sample predictions). NaN until ``min_obs``
    earlier values exist."""
    vals = p.where(mask.reindex(p.index).fillna(False).astype(bool)).to_numpy()
    out = np.full(len(p), np.nan)
    hist: list[float] = []  # kept sorted
    pv = p.to_numpy()
    for i in range(len(p)):
        if len(hist) >= min_obs and not np.isnan(pv[i]):
            lo, hi = bisect.bisect_left(hist, pv[i]), bisect.bisect_right(hist, pv[i])
            out[i] = (lo + 0.5 * (hi - lo)) / len(hist)
        if not np.isnan(vals[i]):
            bisect.insort(hist, float(vals[i]))
    return pd.Series(out, index=p.index)


def ldp_bet_size(p: pd.Series) -> pd.Series:
    """Lopez de Prado (2018, ch. 10) single-classifier bet size, long-only: max(0, 2Φ(z)-1)."""
    pc = p.clip(1e-6, 1 - 1e-6)
    z = (pc - 0.5) / np.sqrt(pc * (1 - pc))
    return pd.Series(np.maximum(0.0, 2 * stats.norm.cdf(z) - 1), index=p.index).where(p.notna())


def sizing(rule: str, p: pd.Series, base_rate: pd.Series, primary: pd.Series, rank: pd.Series | None = None) -> pd.Series:
    """Position multiplier in [0, 1] applied to the primary trend position (before vol targeting)."""
    prim = primary.reindex(p.index)
    if rule == "F":
        m = (p > base_rate.reindex(p.index)).astype(float).where(p.notna() & base_rate.reindex(p.index).notna())
    elif rule == "S":
        if rank is None:
            raise ValueError("rule S needs the expanding rank")
        m = rank
    elif rule == "L":
        m = ldp_bet_size(p)
    else:
        raise ValueError(rule)
    # flat whenever the primary is flat; otherwise the primary scaled by the multiplier.
    # Undefined (NaN) wherever the multiplier is not yet available out of sample.
    return pd.Series(np.where(prim == 0, 0.0, prim * m), index=p.index).where(prim.notna() & m.notna())


def trend(ds: Dataset) -> pd.Series:
    return trend_signal(ds.gld, 200)
