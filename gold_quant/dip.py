"""Round 6: the gold strategy plus buying dips (rules: reports/round6/PROTOCOL.md)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .backtest import trend_signal, vol_target_weights
from .r4.core import forward_targets, trainable

CONDITIONS = ("mac_real10_chg_63", "mac_usd_broad_63", "gld_cot_spec_net_z")  # each counts when below zero
HIGH_DAYS, HOLD_DAYS, DEPTH = 63, 63, 0.05
PENALTY, MIN_TRAIN = 1000.0, 250


def dips(close: pd.Series, depth: float = DEPTH) -> pd.Series:
    """True where the close is at least ``depth`` below the highest close of the last 63 days."""
    return close <= (1 - depth) * close.rolling(HIGH_DAYS).max()


def confirmed(features: pd.DataFrame) -> pd.Series:
    """At least two of the three conditions; a missing value counts as not met."""
    return (features[list(CONDITIONS)] < 0).sum(axis=1) >= 2


def model_says_buy(features: pd.DataFrame, close: pd.Series, rf: pd.Series, depth: float = DEPTH) -> pd.Series:
    """Ridge on all features, refitted on each 1 January from the dip days whose outcome was known."""
    y = forward_targets(close, HOLD_DAYS, rf)
    X = features.reindex(close.index)
    dip = dips(close, depth)
    out = pd.Series(False, index=close.index)
    for year in sorted(set(close.index.year)):
        test = (close.index.year == year) & dip.to_numpy()
        train = dip & trainable(y["end"], pd.Timestamp(year, 1, 1)) & y["fwd"].notna()
        if train.sum() < MIN_TRAIN or not test.any():
            continue
        mean, sd = X[train].mean(), X[train].std().replace(0.0, np.nan)
        z = ((X - mean) / sd).clip(-5, 5).fillna(0.0)
        model = Ridge(alpha=PENALTY).fit(z[train], y.loc[train, "fwd"])
        out[test] = model.predict(z[test]) > 0
    return out


def dip_trade(close: pd.Series, buy: pd.Series, depth: float = DEPTH) -> pd.Series:
    """1 while a dip trade is open. It opens at a close that is a dip with ``buy`` true and ends
    when the close is back at the high it fell from, or after 63 trading days."""
    high = close.rolling(HIGH_DAYS).max().to_numpy()
    price, ok = close.to_numpy(), (dips(close, depth) & buy.reindex(close.index, fill_value=False)).to_numpy()
    out, target, age = np.zeros(len(close)), None, 0
    for t in range(len(close)):
        if target is not None:
            age += 1
            if price[t] >= target or age >= HOLD_DAYS:
                target = None
        if target is None and ok[t]:
            target, age = high[t], 0
        out[t] = target is not None
    return pd.Series(out, index=close.index)


def positions(close: pd.Series, rf: pd.Series, features: pd.DataFrame, version: str, depth: float = DEPTH) -> pd.Series:
    """Position in gold (0 to 1) decided at each close; NaN until the gold strategy has a value."""
    size = vol_target_weights(close.pct_change())
    trend = trend_signal(close)
    gold = trend * size
    if version == "gold strategy":
        return gold
    feats = features.reindex(close.index)
    if version in ("dip_features", "dip trades alone"):
        buy = confirmed(feats)
    elif version == "dip_all":
        buy = pd.Series(True, index=close.index)
    elif version == "dip_model":
        buy = model_says_buy(feats, close, rf, depth)
    else:
        raise ValueError(f"unknown version {version!r}")
    dip = dip_trade(close, buy, depth) * size
    if version == "dip trades alone":
        return dip.where(gold.notna())
    return np.maximum(gold, dip)
