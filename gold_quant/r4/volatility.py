"""Round-4 risk module: volatility and stress features, and the volatility forecast.

Features are chosen for economic reasons only. The forecast is of gold's average daily
variance over the next 21 trading days; ``vol_forecast`` returns it annualised.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

from ..data import load_yahoo
from ..r3_feat_data import load_cboe
from ..risk import daily_variance, ewma_variance, forward_variance, har_design
from .core import AS_OF, TEST_START, FeatureSpec, RawStore, RawTable, refit_schedule, trainable

PERIODS = 252
MIN_TRAIN = 756
RIDGE = 0.01  # penalty per training row on standardised columns
HORIZON = 21
FORECASTS = ("ewma", "har", "har_gvz", "shar", "har_iv_ridge", "gjr", "average")
CHOSEN = "har_gvz"  # fixed after scoring by the rule in the report; see scripts/r4_vol.py
YAHOO = {"vol_vix": "^VIX", "vol_move": "^MOVE", "vol_gvz": "^GVZ", "vol_skew": "^SKEW", "vol_ovx": "^OVX"}


# ------------------------------------------------------------------------ data
def load(calendar: pd.DatetimeIndex, refresh: bool = False) -> dict[str, RawTable]:
    """CBOE and ICE volatility indices, all usable from the next business day."""
    from .store import CACHE

    out = {}
    for table, symbol in YAHOO.items():
        s = load_yahoo("1999-01-01", tickers={table: symbol}, cache_dir=CACHE / "vol", refresh=refresh)[table]
        out[table] = RawTable.daily(s.dropna().loc[:AS_OF].rename("close"), 1, f"Yahoo {symbol}")
    v3m = load_cboe("VIX3M").dropna().loc[:AS_OF]
    out["vol_vix3m"] = RawTable.daily(v3m.rename("close"), 1, "CBOE VIX3M history file")
    return out


# -------------------------------------------------------------------- features
def semivariance(ret: pd.Series, n: int) -> tuple[pd.Series, pd.Series]:
    """Mean squared positive and negative returns over ``n`` days; they sum to the mean
    squared return (Patton and Sheppard 2015)."""
    r2 = ret**2
    pos = r2.where(ret > 0, 0.0).where(ret.notna()).rolling(n).mean()
    neg = r2.where(ret <= 0, 0.0).where(ret.notna()).rolling(n).mean()
    return pos, neg


def _log_vol(var: pd.Series) -> pd.Series:
    return 0.5 * np.log(var.clip(lower=1e-8) * PERIODS)


def _spec(name, group, why, sign=0, source="Gold daily closes", lag="same day"):
    return FeatureSpec(name, group, source, lag, why, sign)


def _ext(name, why, source, sign=0, group="implied"):
    return _spec(name, group, why, sign, source, "next business day")


SPECS = [
    _spec("vol_rv_5", "realised", "Volatility of the last week is the fastest measure of current risk."),
    _spec("vol_rv_21", "realised", "Monthly volatility drives how much volatility-targeting holders can own."),
    _spec("vol_rv_63", "realised", "Quarterly volatility describes the prevailing risk regime."),
    _spec("vol_rv_252", "realised", "The yearly level is the anchor that volatility reverts to."),
    _spec("vol_ratio_5_21", "term", "A week that is loud against the month signals a fresh shock."),
    _spec("vol_ratio_21_63", "term", "A month that is loud against the quarter signals a changing regime."),
    _spec("vol_ratio_63_252", "term", "A quiet quarter against the year signals complacency that tends to end."),
    _spec("vol_of_vol_63", "realised", "Unstable volatility makes risk harder to hold and widens required premia."),
    _spec("vol_down_21", "semivariance", "Downside volatility is what forces leveraged holders to sell."),
    _spec("vol_up_21", "semivariance", "Upside volatility marks buying panics and momentum crowding."),
    _spec("vol_signed_21", "semivariance", "The balance of good and bad volatility predicts later volatility."),
    _spec("vol_signed_63", "semivariance", "The same balance over a quarter is less noisy."),
    _spec("vol_jump_63", "shape", "A large share of jumps points to news-driven rather than diffusive risk."),
    _spec("vol_overnight_share_63", "shape", "Variance arriving overnight reflects Asian and European demand and news.",
          source="GLD open and close (from November 2004)"),
    _spec("vol_range_compression", "shape", "A narrow recent close range often precedes a breakout."),
    _spec("vol_skew_63", "shape", "Negative skewness marks liquidation-driven markets."),
    _spec("vol_kurt_63", "shape", "Fat tails raise the risk of holding and the chance of forced selling."),
    _spec("vol_max_fall_21", "stress", "A large recent fall can trigger further de-risking or a rebound."),
    _ext("vol_gvz_level", "Option-implied gold volatility is the market's own risk forecast.", "Yahoo ^GVZ"),
    _ext("vol_gvz_rel_252", "Implied volatility far above its year signals gold-specific stress.", "Yahoo ^GVZ"),
    _ext("vol_gvz_chg_5", "A jump in implied volatility shows that option buyers are repricing gold risk.", "Yahoo ^GVZ"),
    _ext("vol_vrp", "Implied minus realised volatility is the premium paid to insure against gold moves.", "Yahoo ^GVZ"),
    _ext("vol_vix_rel_252", "Equity fear raises demand for gold as a safe haven.", "Yahoo ^VIX", 1, "stress"),
    _ext("vol_vix_chg_5", "A sudden equity shock can bring both haven buying and forced selling.", "Yahoo ^VIX", 0, "stress"),
    _ext("vol_move_rel_252", "Rate uncertainty moves the opportunity cost of holding gold.", "Yahoo ^MOVE"),
    _ext("vol_move_chg_21", "Rising bond volatility tightens funding conditions for leveraged holders.", "Yahoo ^MOVE"),
    _ext("vol_vix_term", "An inverted VIX curve (negative value) marks acute stress.", "Yahoo ^VIX, CBOE VIX3M"),
    _ext("vol_skew_rel_252", "Expensive equity tail protection shows worry about crashes.", "Yahoo ^SKEW"),
    _ext("vol_gvz_vix", "Gold volatility high against equity volatility marks a gold-specific episode.", "Yahoo ^GVZ, ^VIX"),
    _ext("vol_ovx_rel_252", "Oil stress proxies supply and geopolitical shocks that feed inflation risk.", "Yahoo ^OVX", 0,
         "stress"),
]


def _max_fall(window: np.ndarray) -> float:
    return float(np.min(window - np.maximum.accumulate(window)))


def build(store: RawStore) -> pd.DataFrame:
    gold = store["gold"]
    close = gold["close"]
    lp = np.log(close)
    r = lp.diff()
    r2 = r**2
    var = {n: r2.rolling(n).mean() for n in (5, 21, 63, 252)}
    g = {f"vol_rv_{n}": _log_vol(v) for n, v in var.items()}
    for a, b in ((5, 21), (21, 63), (63, 252)):
        g[f"vol_ratio_{a}_{b}"] = g[f"vol_rv_{a}"] - g[f"vol_rv_{b}"]
    g["vol_of_vol_63"] = g["vol_rv_5"].diff().rolling(63).std()
    pos, neg = semivariance(r, 21)
    g["vol_down_21"], g["vol_up_21"] = _log_vol(neg), _log_vol(pos)
    g["vol_signed_21"] = (pos - neg) / (pos + neg)
    pos, neg = semivariance(r, 63)
    g["vol_signed_63"] = (pos - neg) / (pos + neg)
    bipower = np.pi / 2 * (r.abs() * r.abs().shift(1)).rolling(63).mean()
    g["vol_jump_63"] = (1 - bipower / var[63]).clip(lower=0.0)
    # futures opens are unreliable, so this needs a full window of GLD days
    on = np.log(gold["open"] / close.shift(1)).where(gold["is_gld"] == 1) ** 2
    day = np.log(close / gold["open"]).where(gold["is_gld"] == 1) ** 2
    g["vol_overnight_share_63"] = on.rolling(63).sum() / (on + day).rolling(63).sum()
    span = lp.rolling(10).max() - lp.rolling(10).min()
    scaled = np.log(span.clip(lower=1e-4))
    g["vol_range_compression"] = scaled - scaled.rolling(252).mean()
    g["vol_skew_63"] = r.rolling(63).skew()
    g["vol_kurt_63"] = r.rolling(63).kurt()
    g["vol_max_fall_21"] = lp.rolling(22).apply(_max_fall, raw=True)
    X = pd.DataFrame({k: store.align(v, "gold") for k, v in g.items()}, index=store.calendar)

    def add(name, values, table):
        X[name] = store.align(values, table, max_stale_days=10)

    level = {t: store[t]["close"] for t in (*YAHOO, "vol_vix3m")}
    rel = lambda s: np.log(s / s.rolling(252).mean())
    add("vol_gvz_level", np.log(level["vol_gvz"] / 100), "vol_gvz")
    add("vol_gvz_rel_252", rel(level["vol_gvz"]), "vol_gvz")
    add("vol_gvz_chg_5", np.log(level["vol_gvz"]).diff(5), "vol_gvz")
    add("vol_vix_rel_252", rel(level["vol_vix"]), "vol_vix")
    add("vol_vix_chg_5", np.log(level["vol_vix"]).diff(5), "vol_vix")
    add("vol_move_rel_252", rel(level["vol_move"]), "vol_move")
    add("vol_move_chg_21", np.log(level["vol_move"]).diff(21), "vol_move")
    add("vol_skew_rel_252", rel(level["vol_skew"]), "vol_skew")
    add("vol_ovx_rel_252", rel(level["vol_ovx"]), "vol_ovx")
    known = {t: store.align(np.log(level[t]), t, max_stale_days=10) for t in ("vol_vix", "vol_vix3m", "vol_gvz")}
    X["vol_vrp"] = X["vol_gvz_level"] - X["vol_rv_21"]
    X["vol_vix_term"] = known["vol_vix3m"] - known["vol_vix"]
    X["vol_gvz_vix"] = known["vol_gvz"] - known["vol_vix"]
    return X[[s.name for s in SPECS]].replace([np.inf, -np.inf], np.nan)


# -------------------------------------------------------------------- forecast
def gold_daily_variance(gold: pd.DataFrame) -> pd.Series:
    """Range-based variance on GLD days; squared close-to-close return (floored) before."""
    cc = np.log(gold["close"]).diff() ** 2
    cc = np.maximum(cc, 0.05 * cc.rolling(22, min_periods=5).mean())
    gk = daily_variance(gold.rename(columns=str.capitalize))
    return gk.where(gold["is_gld"] == 1, cc).clip(lower=1e-8)


def designs(store: RawStore) -> dict[str, pd.DataFrame]:
    gold = store["gold"].reindex(store.calendar)
    r = np.log(gold["close"]).diff()
    dvar = gold_daily_variance(gold)
    har = har_design(dvar)
    implied = {t: np.log((store.align(store[t]["close"], t, max_stale_days=10) / 100) ** 2 / PERIODS)
               for t in ("vol_gvz", "vol_vix")}
    move = np.log(store.align(store["vol_move"]["close"], "vol_move", max_stale_days=10))
    shar = har.copy()
    for n, tag in ((5, "w"), (22, "m")):
        pos, neg = semivariance(r, n)
        shar[f"signed_{tag}"] = (pos - neg) / (pos + neg)
    shar["neg_d"] = r.clip(upper=0.0) * 100
    shar["neg_w"] = r.rolling(5).mean().clip(upper=0.0) * 100
    ridge = har.assign(log_vix=implied["vol_vix"], log_move=move)
    return {"har": har, "gvz": har.assign(log_iv=implied["vol_gvz"]), "shar": shar, "ridge": ridge,
            "ridge_gvz": ridge.assign(log_iv=implied["vol_gvz"])}


def _fit_predict(A, y, train, test, ridge):
    Xtr = A[train]
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    Z = np.column_stack([np.ones(len(Xtr)), (Xtr - mu) / sd])
    pen = np.eye(Z.shape[1]) * ridge * len(Xtr)
    pen[0, 0] = 0.0
    beta = np.linalg.solve(Z.T @ Z + pen, Z.T @ y[train])
    resid = y[train] - Z @ beta
    smear = resid.var(ddof=Z.shape[1]) / 2
    return np.exp(np.column_stack([np.ones(len(test)), (A[test] - mu) / sd]) @ beta + smear)


def walk_log_ols(tiers, target: pd.Series, horizon: int, ridge: float = 0.0) -> pd.Series:
    """Walk-forward log-variance regression. ``tiers`` are designs from the smallest to the
    richest; each replaces the one before once it has ``MIN_TRAIN`` realised training rows
    and the day's row is complete."""
    cal = target.index
    y = np.log(target.clip(lower=1e-8)).to_numpy()
    label_end = pd.Series(cal, index=cal).shift(-horizon)
    arrays = [t.reindex(cal).to_numpy(float) for t in tiers]
    complete = [np.isfinite(a).all(1) for a in arrays]
    out = np.full(len(cal), np.nan)
    for split in refit_schedule(cal, TEST_START):
        known = trainable(label_end, split.refit).to_numpy() & np.isfinite(y)
        test = cal.get_indexer(split.test)
        for A, ok in zip(arrays, complete):
            train = np.flatnonzero(known & ok)
            use = test[ok[test]]
            if len(train) >= MIN_TRAIN and len(use):
                out[use] = _fit_predict(A, y, train, use, ridge)
    return pd.Series(out, index=cal)


def _garch_filter(p, r2, neg, h0):
    """h[t] = variance forecast for day t + 1 made at the close of t."""
    omega, alpha, gamma, beta = p
    u = omega + (alpha + gamma * neg) * r2
    return lfilter([1.0], [1.0, -beta], u, zi=[beta * h0])[0]


def fit_gjr(ret: np.ndarray, start=None) -> np.ndarray:
    """Gaussian quasi-likelihood GJR-GARCH(1,1) on returns in per cent."""
    r2, neg, h0 = ret**2, (ret < 0).astype(float), float(np.mean(ret**2))

    def loss(p):
        if p[1] + p[2] < 0 or p[1] + p[2] / 2 + p[3] >= 0.999:
            return 1e6
        h = np.r_[h0, _garch_filter(p, r2, neg, h0)[:-1]]
        return float(np.mean(np.log(h) + r2 / h))

    bounds = [(1e-4, 1.0), (0.0, 0.3), (-0.2, 0.3), (0.5, 0.998)]
    x0 = np.array([0.02, 0.05, 0.0, 0.93]) if start is None else start
    res = minimize(loss, x0, method="Nelder-Mead", bounds=bounds,
                   options={"maxiter": 600, "xatol": 1e-5, "fatol": 1e-9})
    return res.x


def walk_gjr(close: pd.Series, horizon: int) -> pd.Series:
    cal = close.index
    ret = (np.log(close).diff() * 100).fillna(0.0).to_numpy()
    out = np.full(len(cal), np.nan)
    params = None
    for split in refit_schedule(cal, TEST_START):
        n_train = int(cal.searchsorted(split.refit - pd.offsets.BDay(1), side="right"))
        if n_train < MIN_TRAIN:
            continue
        train = ret[1:n_train]
        params = fit_gjr(train, params)
        test = cal.get_indexer(split.test)
        upto = ret[: test[-1] + 1]
        h1 = _garch_filter(params, upto**2, (upto < 0).astype(float), float(np.mean(train**2)))[test]
        omega, alpha, gamma, beta = params
        phi = alpha + gamma / 2 + beta
        uncond = omega / (1 - phi)
        decay = np.mean(phi ** np.arange(horizon))
        out[test] = (uncond + decay * (h1 - uncond)) / 1e4
    return pd.Series(out, index=cal)


def forecasts(store: RawStore, horizon: int = HORIZON) -> pd.DataFrame:
    """Walk-forward forecasts of mean daily variance over the next ``horizon`` days, one
    column per entry of ``FORECASTS``, on the calendar from ``TEST_START``."""
    close = store["gold"]["close"].reindex(store.calendar)
    ret = np.log(close).diff()
    target = forward_variance(ret, horizon)
    d = designs(store)
    out = pd.DataFrame({
        "ewma": ewma_variance(ret),
        "har": walk_log_ols([d["har"]], target, horizon),
        "har_gvz": walk_log_ols([d["har"], d["gvz"]], target, horizon),
        "shar": walk_log_ols([d["shar"]], target, horizon),
        "har_iv_ridge": walk_log_ols([d["har"], d["ridge"], d["ridge_gvz"]], target, horizon, RIDGE),
        "gjr": walk_gjr(close, horizon),
    })
    out = out.where(out > 0)  # EWMA is zero before the first return
    out["average"] = np.exp(np.log(out).mean(axis=1, skipna=False))
    return out.loc[TEST_START:, list(FORECASTS)]


def vol_forecast(store: RawStore) -> pd.Series:
    """Annualised walk-forward volatility forecast for position sizing, from 2008-12-04."""
    return np.sqrt(forecasts(store)[CHOSEN] * PERIODS).rename("vol_forecast")
