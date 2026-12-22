"""The round-4 final model, written down before any round-4 result existed.

Five signal families, each a *score* (forecast relative to the model's own usual forecast,
in standard deviations), are averaged with equal weights and traded with the harness's
fixed sizing rule. Equal weights are deliberate: estimated combination weights usually do
worse out of sample than the plain average (the "forecast combination puzzle", Stock and
Watson 2004), and with 18 years of one asset there is no room to estimate them.

    trend     multi-speed time-series momentum, no fitted parameters (this module)
    panel     pooled model trained on many markets              (agent opus_panel)
    sparse    sparse-autoencoder features                       (agent opus_sparse)
    macro     fundamental and event forecast combination        (agent opus_macro)
    sequence  sequence model trained on risk-adjusted return    (agent opus_sequence)

A family contributes the configuration its author registered as "primary". No family is
dropped because of its test result. Two secondary versions are reported as well:
``shrunk_weights`` (weights that learn slowly from realised forecasts) and the long/short
version that the harness computes for every score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core import ewma_vol, forward_targets

FAMILIES = ("trend", "panel", "sparse", "macro", "sequence")
TREND_DAYS = (63, 126, 252)
PRIOR_SPREAD = 0.63  # sd of an average of 5 unit-variance scores with pairwise correlation 0.25
PRIOR_DAYS = 252  # weight of that prior, in days
HORIZON = 21  # horizon at which the combined score is judged


def trend_score(close: pd.Series, days=TREND_DAYS, clip: float = 2.0) -> pd.Series:
    """Average of vol-scaled past returns over 3, 6 and 12 months, each clipped: the
    standard time-series momentum signal (Moskowitz, Ooi and Pedersen 2012)."""
    lp = np.log(close)
    vol = ewma_vol(lp.diff())
    parts = [((lp - lp.shift(n)) / (vol * np.sqrt(n))).clip(-clip, clip) for n in days]
    return pd.concat(parts, axis=1).mean(axis=1, skipna=False)


def rescale(raw: pd.Series) -> pd.Series:
    """Bring a combined score back to unit spread using its own past only: the variance is
    an expanding average that starts from ``PRIOR_SPREAD``."""
    x = raw.fillna(0.0)
    ss = (x**2).cumsum()
    n = pd.Series(np.arange(1, len(x) + 1), index=x.index)
    sd = np.sqrt((PRIOR_DAYS * PRIOR_SPREAD**2 + ss) / (PRIOR_DAYS + n))
    return (raw / sd).clip(-3, 3)


def equal_weight(scores: pd.DataFrame) -> pd.Series:
    """The primary final model: the average of the family scores, rescaled."""
    return rescale(scores.clip(-3, 3).fillna(0.0).mean(axis=1))


def shrunk_weights(
    scores: pd.DataFrame, close: pd.Series, rf: pd.Series, horizon: int = HORIZON, prior_ic: float = 0.03,
    prior_months: float = 60.0, every: int = 21,
) -> tuple[pd.Series, pd.DataFrame]:
    """Secondary version: weights proportional to each family's information coefficient,
    shrunk towards the same small positive prior. ``prior_months`` is the weight of the
    prior in independent months. Weights are updated monthly from outcomes already known."""
    s = scores.clip(-3, 3).fillna(0.0)
    t = forward_targets(close, horizon, rf).reindex(s.index)
    w = pd.DataFrame(np.nan, index=s.index, columns=s.columns)
    for i in range(0, len(s), every):
        day = s.index[i]
        known = (t["end"] < day).to_numpy()
        months = known.sum() / horizon
        if months >= 12:
            ic = s[known].rank().corrwith(t["y"][known].rank()).fillna(0.0)
            post = (months * ic + prior_months * prior_ic) / (months + prior_months)
        else:
            post = pd.Series(prior_ic, index=s.columns)
        post = post.clip(lower=0.0)
        w.iloc[i] = post / post.sum() if post.sum() > 0 else 1.0 / len(post)
    w = w.ffill()
    return rescale((s * w).sum(axis=1)), w
