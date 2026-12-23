"""Round 3 (r3_hmm): regime-switching signals from Gaussian hidden Markov models.

Pre-registration: reports/round3/r3_hmm.md.

Leak control
------------
* HMM parameters at a refit day k are estimated with observations dated <= k only.
* The state probabilities used on day t are *filtered*: the forward (Hamilton)
  recursion over observations <= t, with the parameters of the latest refit <= t.
  Smoothed (forward-backward) probabilities use future observations and are never used.
* After every refit the states are re-ordered by a fixed risk key, so that state 0 is
  always the calmest and state K-1 the riskiest (no label switching across refits).
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from .data import Dataset

log = logging.getLogger(__name__)

OBS_SETS = ("O1", "O2", "O3")


# ------------------------------------------------------------------ observations
def observations(ds: Dataset, kind: str, cross_asset_lag: int = 1) -> pd.DataFrame:
    """Daily HMM observations, each known at the close of its date.

    O1: GLD log return (x100) and log 10-day realised volatility.
    O2: O1 + 5-day log change of GVZ (lagged ``cross_asset_lag`` days, it settles after
        the equity close) + 5-day change of the 10-year real yield (FRED, already on its
        publication date).
    O3: EWMA (half-life 10) of the log return (x100) and log EWMA downside deviation,
        the smoothed features of statistical jump models (Shu, Yu & Mulvey 2024).
    The first column is always the return dimension.
    """
    lr = np.log(ds.gld).diff()
    if kind in ("O1", "O2"):
        out = pd.DataFrame({
            "ret": lr * 100,
            "log_rv10": np.log(lr.rolling(10).std() * np.sqrt(252)),
        })
        if kind == "O2":
            gvz = ds.market["GVZ"].shift(cross_asset_lag)
            out["gvz_chg5"] = np.log(gvz / gvz.shift(5))
            out["real10_chg5"] = ds.fred["REAL10"] - ds.fred["REAL10"].shift(5)
    elif kind == "O3":
        hl = 10
        down = np.minimum(lr, 0.0) ** 2
        out = pd.DataFrame({
            "ewm_ret": lr.ewm(halflife=hl, adjust=False).mean() * 100,
            "log_ewm_dd": 0.5 * np.log(down.ewm(halflife=hl, adjust=False).mean() * 252 + 1e-8),
        })
        out.iloc[:21] = np.nan  # EWMA warm-up
    else:
        raise ValueError(kind)
    out = out.replace([np.inf, -np.inf], np.nan).ffill(limit=5)
    first = out.dropna().index[0]
    return out.loc[first:]


def risk_key(kind: str, means: np.ndarray, covars: np.ndarray) -> np.ndarray:
    """Number that orders states from calmest to riskiest."""
    if kind == "O3":
        return means[:, 1]  # level of the downside deviation
    return covars[:, 0, 0]  # variance of the daily return


# --------------------------------------------------------------------- the model
@dataclass
class HMMParams:
    startprob: np.ndarray  # (K,)
    transmat: np.ndarray  # (K, K)
    means: np.ndarray  # (K, d)
    covars: np.ndarray  # (K, d, d)
    loglik: float = np.nan

    def permuted(self, order: np.ndarray) -> "HMMParams":
        return HMMParams(self.startprob[order], self.transmat[np.ix_(order, order)], self.means[order],
                         self.covars[order], self.loglik)


def _to_params(m) -> HMMParams:
    return HMMParams(m.startprob_.copy(), m.transmat_.copy(), m.means_.copy(), m.covars_.copy())


def fit_hmm(X: np.ndarray, k: int, kind: str, prev: HMMParams | None = None, n_random: int = 2,
            seed: int = 0, n_iter: int = 100) -> HMMParams:
    """Best of a warm start (``prev``) and ``n_random`` fresh initialisations, by
    log-likelihood; states sorted calm -> risky."""
    from hmmlearn.hmm import GaussianHMM

    cands = []
    starts = ([prev] if prev is not None else []) + [None] * n_random
    for i, p in enumerate(starts):
        m = GaussianHMM(n_components=k, covariance_type="full", n_iter=n_iter, tol=1e-4,
                        random_state=seed + i, init_params="" if p is not None else "stmc",
                        min_covar=1e-4)
        if p is not None:
            m.startprob_, m.transmat_, m.means_, m.covars_ = p.startprob, p.transmat, p.means, p.covars
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                m.fit(X)
                ll = m.score(X)
            except Exception as exc:  # pragma: no cover - numerical failure of one start
                log.debug("HMM start %d failed: %s", i, exc)
                continue
        if np.isfinite(ll):
            par = _to_params(m)
            par.loglik = ll
            cands.append(par)
    if not cands:
        raise RuntimeError("every HMM initialisation failed")
    best = max(cands, key=lambda c: c.loglik)
    order = np.argsort(risk_key(kind, best.means, best.covars))
    return best.permuted(order)


def log_emissions(X: np.ndarray, par: HMMParams) -> np.ndarray:
    return np.column_stack([
        multivariate_normal(par.means[j], par.covars[j], allow_singular=True).logpdf(X)
        for j in range(len(par.startprob))
    ]).reshape(len(X), -1)


def forward_filter(X: np.ndarray, par: HMMParams) -> np.ndarray:
    """Filtered probabilities P(state_t | x_1..x_t): row t uses rows <= t only."""
    le = log_emissions(X, par)
    b = np.exp(le - le.max(axis=1, keepdims=True))  # per-row rescaling cancels on normalising
    b = np.maximum(b, 1e-300)
    A = par.transmat
    out = np.empty_like(b)
    prior = par.startprob
    for t in range(len(b)):
        a = prior * b[t]
        a = a / a.sum()
        out[t] = a
        prior = a @ A
    return out


def smoothed_probs(X: np.ndarray, par: HMMParams) -> np.ndarray:
    """Forward-backward probabilities. Used only in tests, to show they differ from the
    filtered ones (they use future observations)."""
    le = log_emissions(X, par)
    T, K = le.shape
    logA = np.log(np.maximum(par.transmat, 1e-300))
    la = np.empty((T, K))
    la[0] = np.log(np.maximum(par.startprob, 1e-300)) + le[0]
    for t in range(1, T):
        la[t] = logsumexp(la[t - 1][:, None] + logA, axis=0) + le[t]
    lb = np.zeros((T, K))
    for t in range(T - 2, -1, -1):
        lb[t] = logsumexp(logA + (le[t + 1] + lb[t + 1])[None, :], axis=1)
    g = la + lb
    return np.exp(g - logsumexp(g, axis=1, keepdims=True))


# --------------------------------------------------------------- walk-forward run
@dataclass
class RegimeRun:
    name: str
    probs: pd.DataFrame  # out-of-sample filtered state probabilities (p0 calm .. p{K-1} risky)
    exp_ret: pd.Series  # filtered mixture of state mean returns (daily log %, from the HMM)
    logit_probs: pd.Series  # round-1 logit + regime features, out of sample
    params: dict  # refit date -> HMMParams


def walk_forward_regimes(
    name: str,
    obs: pd.DataFrame,
    kind: str,
    k: int,
    X: pd.DataFrame,
    y: pd.Series,
    folds,
    min_obs: int = 756,
    seed: int = 0,
    logit_l2: float | None = None,
) -> RegimeRun:
    """Refit the HMM at every fold's decision day (``folds`` from purged_walk_forward
    on ``X``), filter the test days, and fit the round-1 logit with the filtered
    probabilities (all states but the calmest) as extra features.

    At refit day k the HMM sees ``obs`` up to k; the regime features of every row of X
    up to the fold's last test day come from the forward filter with those parameters,
    so training rows only ever see filtered probabilities computed from their own past.
    """
    from .models import make_model  # here so that filtering alone (paper.py) needs no scikit-learn/xgboost

    cols = [f"p{j}" for j in range(k)]
    probs = pd.DataFrame(np.nan, index=X.index, columns=cols)
    exp_ret = pd.Series(np.nan, index=X.index)
    logit = pd.Series(np.nan, index=X.index)
    params, prev = {}, None
    for fold in folds:
        refit_date = X.index[fold.refit]
        last_test = X.index[fold.test[-1]]
        hist = obs.loc[:refit_date]
        if len(hist) < min_obs:
            continue
        par = fit_hmm(hist.to_numpy(), k, kind, prev=prev, seed=seed)
        prev, params[refit_date] = par, par
        # filter from the first observation up to the last test day; parameters are fixed
        upto = obs.loc[:last_test]
        filt = pd.DataFrame(forward_filter(upto.to_numpy(), par), index=upto.index, columns=cols)
        test_idx = X.index[fold.test]
        f_test = filt.reindex(test_idx)
        probs.loc[test_idx] = f_test.to_numpy()
        exp_ret.loc[test_idx] = f_test.to_numpy() @ par.means[:, 0]

        # (b) logit with regime features (all but the calmest state)
        feat = filt[cols[1:]].reindex(X.index[: fold.test[-1] + 1])
        Xa = pd.concat([X.iloc[: fold.test[-1] + 1], feat.add_prefix("hmm_")], axis=1)
        ytr = y.iloc[fold.train]
        ok = ytr.notna().to_numpy()
        Xtr, ytr = Xa.iloc[fold.train][ok], ytr[ok].astype(int)
        if ytr.nunique() < 2:
            continue
        kw = {} if logit_l2 is None else {"l2": logit_l2}
        model = make_model("logit", **kw)
        model.fit(Xtr, ytr)
        logit.loc[test_idx] = model.predict_proba(Xa.loc[test_idx])[:, 1]
    return RegimeRun(name, probs.dropna(how="all"), exp_ret.dropna(), logit.dropna(), params)


# ------------------------------------------------------------------ exposure rules
def derisk_exposure(probs: pd.DataFrame) -> pd.Series:
    """A1: 1 - P(riskiest state)."""
    return 1.0 - probs.iloc[:, -1]


def expected_return_signal(exp_ret: pd.Series, rf: pd.Series) -> pd.Series:
    """A3: long when the filtered mixture of state means (daily log return, %) beats the
    daily T-bill return. Uses rf of day t (a rate known at the close of t - 1)."""
    cash_next = (np.log1p(rf) * 100).reindex(exp_ret.index).ffill()
    return (exp_ret > cash_next).astype(float).where(exp_ret.notna())


def regime_stats(probs: pd.DataFrame, fwd_excess: pd.Series) -> dict:
    """Descriptive: time in the risky state, switches, and next-10-day excess return
    by filtered state (argmax)."""
    risky = probs.iloc[:, -1]
    state = probs.to_numpy().argmax(axis=1)
    s = pd.Series(state, index=probs.index)
    switches = int((s.diff().fillna(0) != 0).sum())
    years = len(s) / 252
    fe = fwd_excess.reindex(probs.index)
    by_state = {f"state{j}": {"share": float((s == j).mean()), "mean_fwd10_excess": float(fe[s == j].mean())}
                for j in range(probs.shape[1])}
    return {"mean_p_risky": float(risky.mean()), "switches_per_year": switches / years,
            "avg_spell_days": len(s) / max(switches + 1, 1), "by_state": by_state}
