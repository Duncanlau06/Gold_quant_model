"""Faithful port of the original ``assets.ipynb`` pipeline, used to measure its biases.

The code follows the notebook cell by cell, with the same features, thresholds,
models and random seeds. With every switch at its default, ``run_legacy`` reproduces
the notebook. Each switch removes one flaw, so its effect on the reported numbers
can be measured in isolation:

* ``true_dates``      keep the real dates instead of the "tail match" re-dating (cell 25)
* ``pnl_lag``         1 = a signal formed at the close of day t earns day t+1's return
                      (the notebook paid it day t's return, which was already known)
* ``cost_bps``        transaction cost per unit of turnover
* ``clean_selection`` every data-driven choice (feature screening, correlation filter,
                      clustering, early stopping, threshold) uses only data before the
                      test period; the notebook used the full sample, test period included
* ``permute_target_seed`` break the link between target and features before any
                      selection; under this null hypothesis an unbiased procedure
                      scores a test AUC of 0.5 on average
* ``null_mode``       how the link is broken: "shuffle" permutes the target day by day;
                      "shift" rotates it by a random offset of at least a year, which
                      keeps its autocorrelation (3-day labels overlap) and so gives a
                      realistic spread of AUCs under the null

Where a screening step keeps no feature at all (possible on pure noise), the notebook
would stop with an error; the port keeps the single best-scoring feature instead.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from xgboost import XGBClassifier

from .data import DEFAULT_CACHE, load_fred, load_yahoo

LEGACY_START = "2015-01-01"
LEGACY_YAHOO = ["GLD", "UUP", "^TNX", "^VIX", "^MOVE", "ZQ=F"]
LEGACY_FRED = {"WALCL": "Fed_Balance", "CPIAUCSL": "CPI", "PAYEMS": "NFP", "GDP": "GDP", "DFF": "DFF"}
BASE_FEATURES = [
    "USD_Ret", "Gold_Ret", "Real_Yield", "Liquidity_Impulse", "NFP_Change", "Growth_Score",
    "Expected_Rate_Change", "VIX_Level", "Stress_Source", "Trend_Strength", "Price_vs_MA200",
]


def load_legacy_inputs(start: str = LEGACY_START, end: str | None = None, cache_dir: Path = DEFAULT_CACHE, refresh: bool = False):
    data = load_yahoo(start, end, tickers={s: s for s in LEGACY_YAHOO}, cache_dir=cache_dir, refresh=refresh)
    fred = {}
    for sid in LEGACY_FRED:
        s = load_fred(sid, start, cache_dir, refresh).loc[pd.Timestamp(start):]
        fred[sid] = s.loc[: pd.Timestamp(end)] if end else s
    return data, fred


def break_link(target: np.ndarray, seed: int, mode: str = "shuffle", min_shift: int = 252) -> np.ndarray:
    """Target with no link to the features: permuted day by day ("shuffle"), or rotated by
    a random offset of at least ``min_shift`` rows ("shift"), which keeps its autocorrelation."""
    rng = np.random.default_rng(seed)
    if mode == "shuffle":
        return rng.permutation(target)
    if mode == "shift":
        return np.roll(target, int(rng.integers(min_shift, len(target) - min_shift)))
    raise ValueError(f"unknown null mode {mode!r}")


def legacy_frame(data: pd.DataFrame, fred: dict[str, pd.Series]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cells 1 and 3: the merged frame ``df`` and the ``features`` table."""
    macro = [fred[sid].rename(col).to_frame() for sid, col in LEGACY_FRED.items()]
    df = pd.concat([data] + macro, axis=1, sort=True)  # the notebook relied on the (old) default sort
    # Row shifts on a frame that, because DFF is a 7-day series, has one row per
    # *calendar* day: 25/32/85 calendar days, shorter than the real publication lags.
    df["NFP"] = df["NFP"].shift(25)
    df["CPI"] = df["CPI"].shift(32)
    df["GDP"] = df["GDP"].shift(85)
    df["Fed_Balance"] = df["Fed_Balance"].shift(2)
    df["DFF"] = df["DFF"].shift(1)
    df = df.ffill().dropna()

    f = pd.DataFrame(index=df.index)
    f["Gold_Ret"] = df["GLD"].pct_change()
    f["USD_Ret"] = df["UUP"].pct_change()
    f["Real_Yield"] = df["^TNX"] - (df["CPI"].pct_change(252) * 100)
    f["Liquidity_Impulse"] = np.log(df["Fed_Balance"] / df["Fed_Balance"].shift(20))
    f["Growth_Score"] = df["GDP"].pct_change(252) + df["NFP"].pct_change(252)
    f["Expected_Rate_Change"] = (100 - df["ZQ=F"]) - df["DFF"]
    nfp_change = df["NFP"].pct_change().replace(0, np.nan)
    f["NFP_Change"] = nfp_change.ffill()
    f["VIX_Level"] = df["^VIX"].pct_change()
    vix_norm = df["^VIX"] / df["^VIX"].rolling(252).mean()
    move_norm = df["^MOVE"] / df["^MOVE"].rolling(252).mean()
    f["Stress_Source"] = move_norm - vix_norm
    gld = data["GLD"].dropna()
    ma50, ma200 = gld.rolling(50).mean(), gld.rolling(200).mean()
    f["Trend_Strength"] = ma50 / ma200
    f["Price_vs_MA200"] = gld / ma200
    # 3 *calendar* days ahead (1 to 3 trading days); NaN > x is False, so the last
    # rows get a label of 0 instead of being dropped.
    f["Target"] = (df["GLD"].pct_change(3).shift(-3) > 0.005).astype(int)
    f = f.dropna()
    return df, f


def _interactions(df: pd.DataFrame, selected: list[str], target: str, thr: float, fit: np.ndarray):
    """Cell 11's create_interaction_features; correlations measured on rows ``fit``."""
    base = df[selected + [target]].copy()
    yfit = base.loc[fit, target]
    eps = 1e-9
    out = []
    for f1, f2 in itertools.combinations(selected, 2):
        cands = [
            (f"{f1}_x_{f2}", base[f1] * base[f2]),
            (f"{f1}_div_{f2}", (base[f1] / (base[f2] + eps)).replace([np.inf, -np.inf], 0)),
            (f"{f2}_div_{f1}", (base[f2] / (base[f1] + eps)).replace([np.inf, -np.inf], 0)),
        ]
        for name, s in cands:
            if abs(s.loc[fit].corr(yfit)) >= thr:
                out.append(s.rename(name))
    return pd.concat([base] + out, axis=1) if out else base


@dataclass
class LegacyResult:
    options: dict
    selected_features: list[str]
    n_interactions: int
    n_after_clustering: int
    test: dict
    backtest: pd.DataFrame | None = None
    metrics: dict = field(default_factory=dict)
    date_shift: dict = field(default_factory=dict)


def run_legacy(
    data: pd.DataFrame,
    fred: dict[str, pd.Series],
    true_dates: bool = False,
    pnl_lag: int = 0,
    cost_bps: float = 0.0,
    clean_selection: bool = False,
    permute_target_seed: int | None = None,
    null_mode: str = "shuffle",
    backtest: bool = True,
    backtest_from: str | None = None,
    n_jobs: int = -1,
) -> LegacyResult:
    opts = dict(true_dates=true_dates, pnl_lag=pnl_lag, cost_bps=cost_bps, clean_selection=clean_selection,
                permute_target_seed=permute_target_seed, null_mode=null_mode)
    df, features = legacy_frame(data, fred)
    if permute_target_seed is not None:
        features["Target"] = break_link(features["Target"].to_numpy(), permute_target_seed, null_mode)

    # ---- cell 5
    clean = pd.concat([features[BASE_FEATURES], features["Target"]], axis=1).dropna()
    X, y = clean[BASE_FEATURES], clean["Target"]
    cut = X.index[int(0.8 * len(X))]  # clean mode: everything before `cut` is "the past"
    pre = X.index < cut if clean_selection else np.ones(len(X), dtype=bool)

    # ---- cell 7: RF on the first half, permutation importance on the second half
    Xs, ys = X[pre], y[pre]
    half = int(0.5 * len(Xs))
    rf1 = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    rf1.fit(Xs.iloc[:half], ys.iloc[:half])
    pi = permutation_importance(rf1, Xs.iloc[half:], ys.iloc[half:], n_repeats=10, random_state=42, n_jobs=n_jobs)
    perm_df = pd.DataFrame({"Feature": X.columns, "Importance_Mean": pi.importances_mean}).sort_values(
        "Importance_Mean", ascending=False
    )
    feature_list = perm_df.loc[perm_df["Importance_Mean"] > 0, "Feature"].tolist()
    if not feature_list:  # possible on noise; the notebook would crash, keep the best feature instead
        feature_list = perm_df["Feature"].iloc[:1].tolist()

    # ---- cell 9: lags and 3-period rate of change of the surviving features
    dte = X[feature_list].copy()
    new = []
    for col in feature_list:
        new += [dte[col].shift(1).rename(f"{col}_lag1"), dte[col].shift(3).rename(f"{col}_lag3"),
                dte[col].pct_change(3).rename(f"{col}_roc")]
    dte = pd.concat([dte] + new, axis=1).dropna()
    dates = dte.index  # the real date of every remaining row

    # ---- cell 13: sanitise, then pairwise products and ratios screened by |corr| >= 0.02
    y_al = y.loc[dates]
    tf = dte.reset_index(drop=True).copy()
    tf["target"] = y_al.reset_index(drop=True)
    tf = tf.replace([np.inf, -np.inf], 0).fillna(0)
    tf = tf[tf.loc[:, (tf != tf.iloc[0]).any()].columns]
    fit = np.asarray(dates < cut) if clean_selection else np.ones(len(tf), dtype=bool)
    expanded = [c for c in dte.columns if c != "target"]
    df_final = _interactions(tf, expanded, "target", 0.02, fit)
    Xf = df_final.drop(columns=["target"])
    n_inter = Xf.shape[1] - len(expanded)

    # ---- cell 15: Spearman/Ward clustering, keep the member most correlated with the target
    Y = y_al.to_numpy()
    corr = spearmanr(Xf[fit]).correlation
    corr = (corr + corr.T) / 2
    np.fill_diagonal(corr, 1)
    link = hierarchy.ward(squareform(1 - np.abs(corr)))
    cids = hierarchy.fcluster(link, t=1, criterion="distance")
    groups: dict[int, list[int]] = {}
    for i, c in enumerate(cids):
        groups.setdefault(c, []).append(i)
    Xfit = Xf[fit]
    kept = [max(idx, key=lambda i: abs(spearmanr(Xfit.iloc[:, i], Y[fit])[0])) for idx in groups.values()]
    X_cluster = Xf.iloc[:, kept]

    # ---- cell 17: RF permutation importance measured on its own training data
    rf = RandomForestClassifier(n_estimators=100, n_jobs=n_jobs, random_state=42)
    rf.fit(X_cluster[fit], Y[fit])
    pi2 = permutation_importance(rf, X_cluster[fit], Y[fit], n_repeats=5, random_state=42, n_jobs=n_jobs)
    selected = [c for c, v in zip(X_cluster.columns, pi2.importances_mean) if v > 0]
    if not selected:  # the notebook would crash on an empty matrix; keep the best feature instead
        selected = [X_cluster.columns[int(np.argmax(pi2.importances_mean))]]
    X_final = X_cluster[selected]

    # ---- cells 19-23: 80/20 split, XGBoost, threshold, AUC
    if clean_selection:
        split = int(np.searchsorted(np.asarray(dates), np.datetime64(cut)))
    else:
        split = int(len(X_final) * 0.80)
    Xtr, ytr, Xte, yte = X_final.iloc[:split], Y[:split], X_final.iloc[split:], Y[split:]
    scale_ratio = (len(ytr) - ytr.sum()) / ytr.sum()
    params = dict(n_estimators=1000, learning_rate=0.01, max_depth=3, subsample=0.7, colsample_bytree=0.7,
                  n_jobs=n_jobs, random_state=42, objective="binary:logistic", eval_metric="logloss")
    if clean_selection:  # early stopping on the last 20% of the training period, not on the test set
        v = int(0.8 * split)
        model = XGBClassifier(**params, early_stopping_rounds=50, scale_pos_weight=scale_ratio)
        model.fit(Xtr.iloc[:v], ytr[:v], eval_set=[(Xtr.iloc[v:], ytr[v:])], verbose=False)
        thr = np.percentile(model.predict_proba(Xtr.iloc[v:])[:, 1], 85)
    else:
        model = XGBClassifier(**params, early_stopping_rounds=50, scale_pos_weight=scale_ratio)
        model.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xte, yte)], verbose=False)
        thr = None
    proba = model.predict_proba(Xte)[:, 1]
    if thr is None:
        thr = np.percentile(proba, 85)  # threshold taken from the test predictions themselves
    hard = (proba > thr).astype(int)
    cm = confusion_matrix(yte, hard, labels=[0, 1])
    test = {
        "n_test": len(yte),
        "test_start": str(dates[split].date()),
        "auc": roc_auc_score(yte, proba),
        "accuracy": accuracy_score(yte, hard),
        "majority_accuracy": max(yte.mean(), 1 - yte.mean()),
        "precision": cm[1, 1] / max(cm[:, 1].sum(), 1),
        "base_rate": yte.mean(),
        "threshold": thr,
        "best_iteration": getattr(model, "best_iteration", None),
        "confusion": cm.tolist(),
    }
    res = LegacyResult(opts, selected, n_inter, X_cluster.shape[1], test)
    if not backtest:
        return res

    # ---- cell 25: re-date the rows ("tail match") and fetch returns
    tail = features.index[-len(X_final):]
    shift = pd.Series(features.index.get_indexer(tail) - features.index.get_indexer(dates))
    res.date_shift = {"rows_misdated": int((shift != 0).sum()), "max_shift_rows": int(shift.max()), "rows": len(shift)}
    use = dates if true_dates else tail
    X_roll = X_final.set_axis(use)
    y_roll = pd.Series(Y, index=use)
    market_returns = features.loc[use, "Gold_Ret"].fillna(0.0)

    # ---- cell 27: 500-day rolling window, refit every 5 days, top-40% threshold
    window, step, pct = 500, 5, 60
    purge = 3 if clean_selection else 0  # labels look 3 calendar days ahead
    start_i = window + purge
    if backtest_from == "test":  # only the test period of the 80/20 split
        start_i = max(start_i, split)
    elif backtest_from is not None:
        start_i = max(start_i, int(np.searchsorted(np.asarray(use), np.datetime64(pd.Timestamp(backtest_from)))))
    roll = XGBClassifier(**{**params, "n_jobs": n_jobs}, scale_pos_weight=scale_ratio)
    sig, rets, when = [], [], []
    for i in range(start_i, len(X_roll), step):
        a, b = i - window - purge, i - purge
        ytrain = y_roll.iloc[a:b]
        if clean_selection:
            roll.set_params(scale_pos_weight=(len(ytrain) - ytrain.sum()) / max(ytrain.sum(), 1))
        roll.fit(X_roll.iloc[a:b], ytrain, verbose=False)
        cutoff = np.percentile(roll.predict_proba(X_roll.iloc[a:b])[:, 1], pct)
        p = roll.predict_proba(X_roll.iloc[i : i + step])[:, 1]
        sig.extend((p > cutoff).astype(int))
        rets.extend(market_returns.iloc[i : i + step])
        when.extend(X_roll.index[i : i + step])
    bt = pd.DataFrame({"Signal": sig, "Gold_Return": rets}, index=pd.DatetimeIndex(when))

    res.backtest = legacy_pnl(bt, pnl_lag, cost_bps)
    res.metrics = legacy_metrics(res.backtest)
    return res


def legacy_pnl(bt: pd.DataFrame, pnl_lag: int = 0, cost_bps: float = 0.0) -> pd.DataFrame:
    """Cell 29's P&L (no cash yield), optionally with next-day execution and costs."""
    out = bt[["Signal", "Gold_Return"]].copy()
    pos = out["Signal"].astype(float).shift(pnl_lag).fillna(0.0) if pnl_lag else out["Signal"].astype(float)
    turnover = pos.diff().abs().fillna(pos.abs())
    out["Position"] = pos
    out["Strategy_Return"] = pos * out["Gold_Return"] - turnover * cost_bps / 1e4
    return out


def legacy_metrics(bt: pd.DataFrame) -> dict:
    s, m = bt["Strategy_Return"], bt["Gold_Return"]
    long = bt[bt["Position"] > 0]
    return {
        "start": str(bt.index[0].date()),
        "end": str(bt.index[-1].date()),
        "market_return": (1 + m).prod() - 1,
        "strategy_return": (1 + s).prod() - 1,
        "market_sharpe": m.mean() / m.std() * np.sqrt(252),
        "strategy_sharpe": s.mean() / s.std() * np.sqrt(252) if s.std() > 0 else 0.0,
        "time_in_market": bt["Position"].mean(),
        "win_rate": (long["Gold_Return"] > 0).mean() if len(long) else np.nan,
    }
