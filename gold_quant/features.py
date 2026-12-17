"""Feature and label construction on the GLD trading calendar.

A small, fixed set of economically motivated features replaces the original
brute-force search over ~2,300 lag/ratio/product combinations. Every feature on day t
uses only information public at the close of day t, and ``tests/test_point_in_time.py``
checks this by recomputing features on truncated data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Dataset

FEATURE_GROUPS: dict[str, list[str]] = {
    "gold trend / momentum": [
        "gld_ret_5", "gld_ret_21", "gld_ret_63", "gld_ret_252",
        "gld_dist_ma50", "gld_dist_ma200", "gld_ma50_ma200", "gld_drawdown_252",
    ],
    "gold volatility": ["gld_vol_21", "gld_vol_ratio"],
    "dollar": ["dxy_ret_21", "dxy_dist_ma200"],
    "rates": ["real10", "real10_chg_21", "bei10_chg_21", "policy_exp_2y", "curve_10y_3m"],
    "stress": ["vix_rel", "move_rel"],
    "other assets": ["silver_gold_63", "copper_gold_63", "spy_ret_21", "spy_dist_ma200"],
    "macro (release-dated)": ["cpi_yoy", "cpi_accel", "payrolls_6m_ann", "fed_bs_13w"],
}


def _logret(s: pd.Series, n: int) -> pd.Series:
    return np.log(s / s.shift(n))


def _log_ratio_to_mean(s: pd.Series, n: int) -> pd.Series:
    return np.log(s / s.rolling(n).mean())


def make_features(ds: Dataset, cross_asset_lag: int = 1) -> pd.DataFrame:
    g = ds.gld
    lr = np.log(g).diff()

    own = {f"gld_ret_{n}": _logret(g, n) for n in (5, 21, 63, 252)}
    ma50, ma200 = g.rolling(50).mean(), g.rolling(200).mean()
    own["gld_dist_ma50"] = np.log(g / ma50)
    own["gld_dist_ma200"] = np.log(g / ma200)
    own["gld_ma50_ma200"] = np.log(ma50 / ma200)
    own["gld_drawdown_252"] = np.log(g / g.rolling(252).max())
    vol21 = lr.rolling(21).std() * np.sqrt(252)
    own["gld_vol_21"] = vol21
    own["gld_vol_ratio"] = np.log(vol21 / (lr.rolling(252).std() * np.sqrt(252)))
    own = pd.DataFrame(own, index=ds.calendar)

    m = ds.market
    x = {}
    if "DXY" in m:
        x["dxy_ret_21"] = _logret(m["DXY"], 21)
        x["dxy_dist_ma200"] = np.log(m["DXY"] / m["DXY"].rolling(200).mean())
    if {"TNX", "IRX"} <= set(m.columns):
        x["curve_10y_3m"] = m["TNX"] - m["IRX"]
    if "VIX" in m:
        x["vix_rel"] = _log_ratio_to_mean(m["VIX"], 252)
    if "MOVE" in m:
        x["move_rel"] = _log_ratio_to_mean(m["MOVE"], 252)
    if "SILVER" in m:
        x["silver_gold_63"] = _logret(m["SILVER"], 63) - _logret(g, 63)
    if "COPPER" in m:
        x["copper_gold_63"] = _logret(m["COPPER"], 63) - _logret(g, 63)
    if "SPY" in m:
        x["spy_ret_21"] = _logret(m["SPY"], 21)
        x["spy_dist_ma200"] = np.log(m["SPY"] / m["SPY"].rolling(200).mean())
    cross = pd.DataFrame(x, index=ds.calendar).shift(cross_asset_lag)

    # FRED daily series are already lagged to their publication date in data.py.
    fr = ds.fred
    y = {}
    if "REAL10" in fr:
        y["real10"] = fr["REAL10"]
        y["real10_chg_21"] = fr["REAL10"] - fr["REAL10"].shift(21)
    if "BEI10" in fr:
        y["bei10_chg_21"] = fr["BEI10"] - fr["BEI10"].shift(21)
    if {"Y2", "FFR"} <= set(fr.columns):
        y["policy_exp_2y"] = fr["Y2"] - fr["FFR"]  # expected policy path over two years
    rates = pd.DataFrame(y, index=ds.calendar)

    feats = pd.concat([own, cross, rates, ds.macro], axis=1)
    order = [c for group in FEATURE_GROUPS.values() for c in group if c in feats.columns]
    feats = feats[order + [c for c in feats.columns if c not in order]]
    return feats.replace([np.inf, -np.inf], np.nan)


def make_labels(gld: pd.Series, rf: pd.Series, horizon: int) -> pd.DataFrame:
    """Forward log return of GLD from close t to close t+horizon, its excess over cash,
    and the binary label "GLD beats cash". The last ``horizon`` rows are NaN, not 0."""
    logp = np.log(gld)
    fwd = logp.shift(-horizon) - logp
    fwd_rf = np.log1p(rf).rolling(horizon).sum().shift(-horizon)
    excess = fwd - fwd_rf
    label = (excess > 0).astype("float64").where(excess.notna())
    return pd.DataFrame({"fwd_ret": fwd, "fwd_excess": excess, "label": label})


def modelling_frame(
    features: pd.DataFrame, labels: pd.DataFrame, max_start_delay: int = 252
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Trim the warm-up period. Starts on the first day every kept feature has a value;
    a feature that starts more than ``max_start_delay`` days after the others is
    dropped rather than allowed to shorten the whole sample. Later gaps are left as
    NaN for the models' imputers."""
    first = features.apply(lambda c: c.first_valid_index())
    first = first.dropna()
    pos = pd.Series(features.index.get_indexer(pd.DatetimeIndex(first.values)), index=first.index)
    base = pos.quantile(0.5)
    keep = pos[pos <= base + max_start_delay].index.tolist()
    dropped = [c for c in features.columns if c not in keep]
    start = features.index[int(pos[keep].max())]
    X = features.loc[start:, keep]
    return X, labels.loc[start:], dropped
