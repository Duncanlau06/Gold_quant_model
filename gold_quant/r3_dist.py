"""Round 3 (r3_dist): distributional forecasts of the forward excess return.

Instead of the binary "GLD beats cash" label, predict quantiles (0.1, 0.5, 0.9) of the
h-day forward log excess return with a linear quantile regression and gradient-boosted
quantile trees, walk-forward with the same purged, expanding-window, monthly-refit
convention as ``pipeline.walk_forward_predict``. Forecasts are scored with the pinball
loss against the unconditional training-window quantile and turned into position sizes.
Pre-registration: reports/round3/r3_dist.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .models import _clip
from .validation import purged_walk_forward

QUANTILES = (0.1, 0.5, 0.9)
Z90 = 1.2815515655446004  # standard normal 90% quantile

LINQR_ALPHA = 0.01  # L1 penalty on the std-scaled target
LINQR_STRIDE = 2  # thin training samples for speed
HGB_PARAMS = dict(
    max_iter=100,
    learning_rate=0.03,
    max_leaf_nodes=4,
    min_samples_leaf=200,
    l2_regularization=10.0,
    early_stopping=False,
)


def pinball(y: pd.Series | np.ndarray, q: pd.Series | np.ndarray, tau: float):
    """Pinball (check) loss of quantile forecast ``q`` at level ``tau``."""
    u = y - q
    return np.maximum(tau * u, (tau - 1) * u)


def _linqr(tau: float) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clip", FunctionTransformer(_clip)),
        ("qr", QuantileRegressor(quantile=tau, alpha=LINQR_ALPHA, solver="highs")),
    ])


def _hgb(tau: float, seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss="quantile", quantile=tau, random_state=seed, **HGB_PARAMS)


def walk_forward_quantiles(
    X: pd.DataFrame,
    y: pd.Series,
    models=("uncond", "linqr", "hgbqr"),
    quantiles=QUANTILES,
    horizon: int = 10,
    min_train: int = 756,
    refit_every: int = 21,
    embargo: int = 1,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Out-of-sample quantile forecasts, one DataFrame (columns = quantiles) per model.
    Training uses only samples whose label is realised by the decision day (purged).
    Crossing quantiles are sorted per day (monotone rearrangement)."""
    folds = purged_walk_forward(len(X), horizon, min_train, refit_every, None, embargo)
    out = {m: np.full((len(X), len(quantiles)), np.nan) for m in models}
    for fold in folds:
        ytr = y.iloc[fold.train]
        ok = ytr.notna().to_numpy()
        Xtr, ytr = X.iloc[fold.train][ok], ytr[ok].to_numpy()
        if len(ytr) < 100:
            continue
        Xte = X.iloc[fold.test]
        scale = ytr.std(ddof=1)
        for m in models:
            preds = []
            for tau in quantiles:
                if m == "uncond":
                    preds.append(np.full(len(Xte), np.quantile(ytr, tau)))
                elif m == "linqr":
                    mdl = _linqr(tau).fit(Xtr.iloc[::-1].iloc[::LINQR_STRIDE], ytr[::-1][::LINQR_STRIDE] / scale)
                    preds.append(mdl.predict(Xte) * scale)
                elif m == "hgbqr":
                    preds.append(_hgb(tau, seed).fit(Xtr, ytr).predict(Xte))
                else:
                    raise ValueError(m)
            out[m][fold.test] = np.sort(np.column_stack(preds), axis=1)
    return {m: pd.DataFrame(v, index=X.index, columns=list(quantiles)) for m, v in out.items()}


# ------------------------------------------------------------------ sizing rules
def sigma_from_quantiles(qf: pd.DataFrame) -> pd.Series:
    """Normal-equivalent h-day std from the 10-90 interquantile range."""
    return ((qf[0.9] - qf[0.1]) / (2 * Z90)).clip(lower=1e-6)


def half_kelly(qf: pd.DataFrame, mean: pd.Series | None = None, fraction: float = 0.5) -> pd.Series:
    """w = clip(fraction * mu / sigma^2, 0, 1); mu = forecast median unless ``mean`` given."""
    mu = qf[0.5] if mean is None else mean.reindex(qf.index)
    w = (fraction * mu / sigma_from_quantiles(qf) ** 2).clip(0.0, 1.0)
    return w.where(qf[0.5].notna())


def tail_target(qf: pd.DataFrame, horizon: int, target_vol: float = 0.15) -> pd.Series:
    """Scale exposure so the forecast 10% quantile is no worse than that of a position
    with ``target_vol`` annual volatility: w = clip(L / q10, 0, 1)."""
    L = -Z90 * target_vol * np.sqrt(horizon / 252)
    q10 = qf[0.1]
    w = pd.Series(np.where(q10 >= L, 1.0, L / q10.where(q10 < L)), index=qf.index).clip(0.0, 1.0)
    return w.where(q10.notna())


# ------------------------------------------------------------------ evaluation
def pinball_table(qfs: dict[str, pd.DataFrame], y: pd.Series, horizon: int, bench: str = "uncond") -> pd.DataFrame:
    """Mean pinball loss per quantile and averaged, skill vs ``bench`` and DM tests,
    all on days where every model and the realised target exist."""
    from .risk import diebold_mariano

    idx = y.dropna().index
    for qf in qfs.values():
        idx = idx.intersection(qf.dropna().index)
    yv = y.loc[idx]
    losses = {}
    for m, qf in qfs.items():
        L = pd.DataFrame({tau: pinball(yv, qf.loc[idx, tau], tau) for tau in qf.columns}, index=idx)
        L["avg"] = L.mean(axis=1)
        L["tails"] = L[[0.1, 0.9]].mean(axis=1)
        losses[m] = L
    rows = []
    for m in qfs:
        for col in [0.1, 0.5, 0.9, "tails", "avg"]:
            r = {"model": m, "quantile": str(col), "loss": losses[m][col].mean()}
            if m != bench:
                r["skill"] = 1 - r["loss"] / losses[bench][col].mean()
                dm = diebold_mariano(losses[m][col], losses[bench][col], lags=horizon)
                r.update(dm_t=dm["t_stat"], dm_p=dm["p_value"])
            rows.append(r)
    out = pd.DataFrame(rows)
    out.attrs["n"] = len(idx)
    out.attrs["start"] = str(idx[0].date())
    out.attrs["end"] = str(idx[-1].date())
    return out


def coverage(qf: pd.DataFrame, y: pd.Series) -> dict:
    df = pd.concat([qf, y.rename("y")], axis=1).dropna()
    return {
        "below_q10": float((df["y"] < df[0.1]).mean()),
        "below_q50": float((df["y"] < df[0.5]).mean()),
        "above_q90": float((df["y"] > df[0.9]).mean()),
        "ic_q50": float(df[0.5].corr(df["y"], method="spearman")),
        "corr_width_absret": float((df[0.9] - df[0.1]).corr(df["y"].abs(), method="spearman")),
    }
