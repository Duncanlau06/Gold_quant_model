"""Round-4 PANEL family: one forecasting model learned from about 100 markets at once.

Gold alone has some 200 independent months since 2008. Pooled over markets there are
several thousand, enough to estimate small effects and, just as important, enough to test
them on markets that were not used for gold.

The model starts from a formula that needs no data, multi-speed time-series momentum
(``ensemble.trend_score``), and has to earn every departure from it:

* ``linear``: a Bayesian linear model with partial pooling. All markets share one set of
  coefficients; six market groups may deviate from it. The prior is centred on the
  momentum formula (not on zero), and all departures and deviations are shrunk. What the
  markets of a class share and what sets one market apart get separate coefficients.
* ``trees``: small gradient-boosted trees fitted to what the momentum formula leaves
  unexplained, bagged over blocks of time.
* ``average``: the mean of the two forecasts, each in units of its own spread.
* ``momentum``: the formula itself, through the same walk-forward and standardisation.

Every market's features use its own history on its own trading days, scaled by volatility
so that they mean the same thing everywhere. Class averages and context (equities, bonds,
dollar, commodities, VIX) are brought over with ``Panel.known``, so only closes that were
public count. Labels of similar markets are correlated: the fits use generalised least
squares, so 34 equity markets count as the few independent ones they are. Rows from pegs,
penny stocks and data holes are not trained on.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .core import DEV_END, TEST_START, Panel, ewma_vol, forward_targets, refit_schedule, to_score, trainable
from .ensemble import trend_score

# Groups that may deviate from the pooled coefficients. Classes with few markets are merged.
GROUPS = {"equity": "equity", "fx": "fx", "bond": "bond", "energy": "commodity", "grain": "commodity",
          "soft": "commodity", "livestock": "commodity", "metal": "metal", "miner": "miner"}
COMMODITY_CLASSES = ("energy", "grain", "soft", "livestock", "metal")
NEVER_TARGET = "vol"  # VIX, MOVE and GVZ cannot be held; they are context only

OWN = ["z5", "z21", "z63", "z126", "z252", "z252_21", "ma50", "ma200", "hi252", "lo252", "accel", "trend_abs",
       "trend_x_volr", "trend_x_vratio", "z504_252", "z1260_252", "volr_21_252", "volr_60_long", "semi63", "semi252",
       "skew252", "vratio"]
CLASS = ["c_trend"] + [f"c_{f}" for f in OWN]  # the same numbers averaged over the market's class
CONTEXT = ["eq_trend", "bond_trend", "usd_trend", "cmd_trend", "vix_rel", "eq_volr"]
FEATURES = OWN + CLASS + CONTEXT


# --------------------------------------------------------------------- features
def _roll_z(z: pd.Series, n: int, lag: int = 0, need: float = 0.8) -> pd.Series:
    """Sum of daily standardised returns over ``n`` days, scaled to unit variance under no drift."""
    x = z.shift(lag) if lag else z
    roll = x.rolling(n, min_periods=max(2, int(need * n)))
    return roll.sum() / np.sqrt(roll.count())


def asset_features(close: pd.Series) -> pd.DataFrame:
    """Features of one market from its own closes up to each day, plus ``trend`` (the momentum
    formula) and ``ok`` (the row may be trained on).

    Same-calendar-month seasonality was tried and removed: in the development period it only
    'worked' in livestock, energy and grains, where it learns the calendar of contract rolls in
    unadjusted futures prices. Nobody earns those jumps."""
    lp = np.log(close)
    r = lp.diff()
    vol = ewma_vol(r)
    z = (r / vol.shift(1)).clip(-5, 5)  # one roll gap or devaluation cannot dominate a window
    rw = z * vol.shift(1)
    f = pd.DataFrame(index=close.index)
    f["trend"] = trend_score(close)
    for n in (5, 21, 63, 126, 252):
        f[f"z{n}"] = _roll_z(z, n).clip(-3, 3)
    f["z252_21"] = _roll_z(z, 231, 21).clip(-3, 3)  # momentum without the last month
    f["z504_252"] = _roll_z(z, 252, 252, 0.5).clip(-3, 3)  # the year before
    f["z1260_252"] = _roll_z(z, 1008, 252, 0.5).clip(-3, 3)  # long-term reversal
    for n in (50, 200):
        f[f"ma{n}"] = ((lp - np.log(close.rolling(n).mean())) / (vol * np.sqrt(n / 3))).clip(-3, 3)
    year = vol * np.sqrt(252)
    f["hi252"] = ((lp - lp.rolling(252).max()) / year).clip(-3, 0)
    f["lo252"] = ((lp - lp.rolling(252).min()) / year).clip(0, 3)
    f["accel"] = ((f["z63"] - _roll_z(z, 63, 63)) / np.sqrt(2)).clip(-3, 3)
    sd = {n: rw.rolling(n, min_periods=int(0.8 * n)).std() for n in (21, 252)}
    f["volr_21_252"] = np.log(sd[21] / sd[252]).clip(-1.5, 1.5)
    f["volr_60_long"] = np.log(vol / rw.rolling(1260, min_periods=252).std()).clip(-1.5, 1.5)
    up, down = rw.clip(lower=0) ** 2, rw.clip(upper=0) ** 2
    for n in (63, 252):
        u, d = (x.rolling(n, min_periods=int(0.8 * n)).sum() for x in (up, down))
        f[f"semi{n}"] = (u - d) / (u + d)
    f["skew252"] = z.rolling(252, min_periods=200).skew().clip(-2, 2)
    month = _roll_z(z, 21) ** 2
    ratio = month.rolling(504, min_periods=252).mean() / (z**2).rolling(504, min_periods=252).mean()
    f["vratio"] = np.log(ratio).clip(-1.5, 1.5)  # above zero: this market has been trending
    f["trend_x_volr"] = f["trend"] * f["volr_21_252"]
    f["trend_x_vratio"] = f["trend"] * f["vratio"]
    f["trend_abs"] = f["trend"] * f["trend"].abs()
    zero = (r == 0).rolling(63, min_periods=63).mean()
    stamp = pd.Series(close.index.asi8 / {"ns": 8.64e13, "us": 8.64e10, "ms": 8.64e7, "s": 86400}[close.index.unit], close.index)
    f["ok"] = (zero <= 0.25) & (stamp.diff(63) <= 130) & f["trend"].notna()  # and a year of history
    return f.replace([np.inf, -np.inf], np.nan)


@dataclass
class Data:
    """All markets below each other: one row per market and trading day with a momentum score."""

    asset: np.ndarray  # code into ``assets``
    day: np.ndarray  # datetime64[ns]
    X: np.ndarray  # float32, columns ``FEATURES``
    trend: np.ndarray
    y: np.ndarray  # winsorised label, NaN if not realised
    end: pd.Series  # day the label was realised
    ok: np.ndarray  # may be trained on
    assets: list[str]
    cls: np.ndarray  # class of each asset
    group: np.ndarray  # group of each asset
    calendar: pd.DatetimeIndex
    slot: np.ndarray = field(default=None)  # position of ``day`` in the calendar

    def __post_init__(self):
        self.slot = self.calendar.searchsorted(pd.DatetimeIndex(self.day))


def build_data(panel: Panel, horizon: int = 21, skip: int = 1, label_clip: float = 3.0) -> Data:
    cal, cls = panel.close.index, panel.meta["cls"]
    own = {a: asset_features(panel.series(a)) for a in panel.assets if len(panel.series(a)) > 252}
    members = [a for a in own if cls[a] != NEVER_TARGET]

    # row of each market's own table that was known at each 16:00 New York close
    row = {a: panel.known(pd.Series(np.arange(len(own[a]), dtype=float), own[a].index), a, cal).to_numpy() for a in own}

    def known(a: str, columns: list[str]) -> np.ndarray:
        k = row[a]
        out = np.full((len(cal), len(columns)), np.nan)
        have = np.isfinite(k)
        out[have] = own[a][columns].to_numpy(float)[k[have].astype(int)]
        return out

    shared = ["trend", *OWN]
    total = {c: np.zeros((len(cal), len(shared))) for c in set(cls[members])}
    count = {c: np.zeros((len(cal), len(shared))) for c in total}
    mine = {}
    for a in members:  # pegs and holes do not enter class averages
        v = np.where(known(a, ["ok"]) == 1.0, known(a, shared), np.nan)
        mine[a] = v
        total[cls[a]] += np.nan_to_num(v)
        count[cls[a]] += np.isfinite(v)

    def trend_of(classes, drop_precious=False) -> np.ndarray:
        """Average momentum of the markets of some classes, all markets equal."""
        t, n = np.zeros(len(cal)), np.zeros(len(cal))
        for a in members:
            if cls[a] in classes and not (drop_precious and panel.meta.at[a, "precious"]):
                t += np.nan_to_num(mine[a][:, 0])
                n += np.isfinite(mine[a][:, 0])
        return np.where(n > 0, t / np.maximum(n, 1), np.nan)

    ctx = pd.DataFrame(np.nan, index=cal, columns=CONTEXT)
    ctx["eq_trend"], ctx["bond_trend"] = trend_of(["equity"]), trend_of(["bond"])
    ctx["cmd_trend"] = trend_of(COMMODITY_CLASSES, drop_precious=True)
    if "DXY" in mine:
        ctx["usd_trend"] = mine["DXY"][:, 0]
    if "SPX" in own:
        ctx["eq_volr"] = known("SPX", ["volr_21_252"])[:, 0]
    if "VIX" in own:
        vix = np.log(panel.series("VIX"))
        own["VIX"]["rel"] = (vix - vix.rolling(252, min_periods=126).mean()).clip(-1.5, 1.5)
        ctx["vix_rel"] = known("VIX", ["rel"])[:, 0]

    parts = []
    for k, a in enumerate(members):
        f = own[a]
        at = cal.get_indexer(f.index)
        self_now = f[shared].to_numpy(float)
        # class average with this market at its latest value and the others as they were known
        others, n = total[cls[a]][at] - np.nan_to_num(mine[a][at]), count[cls[a]][at] - np.isfinite(mine[a][at])
        have = np.isfinite(self_now)
        avg = (others + np.nan_to_num(self_now)) / np.maximum(n + have, 1)
        avg = pd.DataFrame(np.where(n + have > 0, avg, np.nan), f.index, CLASS)
        t = forward_targets(panel.series(a), horizon, skip=skip)
        gap = (t["end"] - t.index.to_series()).dt.days
        f = pd.concat([f, avg, ctx.reindex(f.index)], axis=1)
        f["y"], f["end"] = t["y"].clip(-label_clip, label_clip), t["end"]
        f["ok"] = f["ok"] & ~(gap > 2.2 * (horizon + skip) + 12)  # the label must not span a data hole
        f = f[f["trend"].notna()]
        parts.append((np.full(len(f), k), f))
    long = pd.concat([f for _, f in parts])
    return Data(
        asset=np.concatenate([k for k, _ in parts]), day=long.index.to_numpy(), X=long[FEATURES].to_numpy("float32"),
        trend=long["trend"].to_numpy(float), y=long["y"].to_numpy(float), end=long["end"].reset_index(drop=True),
        ok=long["ok"].to_numpy(bool), assets=members, cls=cls.reindex(members).to_numpy(str),
        group=np.array([GROUPS.get(c, "other") for c in cls.reindex(members)]), calendar=cal)


# --------------------------------------------------------------------- settings
@dataclass(frozen=True)
class Config:
    """Every modelling choice; the defaults are the final model. Prior widths are in units of
    information coefficient: 0.01 says that a one-standard-deviation move of a feature shifts
    the vol-scaled monthly return by something like 0.01 standard deviations."""

    horizon: int = 21
    skip: int = 1  # labels start a day late, because markets close at different times
    label_clip: float = 3.0
    thin: int = 5  # train on every fifth weekday: 21-day labels overlap
    gls: bool = True  # False: only down-weight crowded classes instead of whitening them
    rho: float = 0.4  # prior (gls) or fixed value of the correlation between markets of one class
    deff: bool = True  # correct the information in departures from the class average
    effects: str = "market"  # averages removed before fitting: each "market" or only each "class"
    split: bool = True  # linear model: class average and departure from it get their own coefficients
    halflife: float = 10.0  # years after which a training row counts half; 0 = never
    features: tuple = tuple(OWN)
    # linear model
    learn: bool = True  # prior widths by marginal likelihood on the training rows; False: as given
    anchor: float = 0.05  # prior mean of the coefficient on the momentum formula ...
    anchor_sd: float = 0.03  # ... and how far the data may easily move it
    tau: float = 0.01  # prior sd of every other pooled coefficient
    tau_group: float = 0.005  # prior sd of a group's deviation from the pooled coefficient
    # boosted trees
    bags: int = 10
    trees: int = 150
    depth: int = 3
    rate: float = 0.03
    leaf: float = 0.02  # smallest leaf, as a share of the total training weight
    l2: float = 0.02  # leaf shrinkage, as a share of the total training weight
    columns: float = 0.4  # share of features each tree sees
    block_share: float = 0.6  # share of quarters each bag sees
    # refits and standardisation
    every: int = 261  # weekdays between refits: about a year
    min_own: int = 100  # training rows a market needs to be standardised with its own forecasts
    seed: int = 0


MODELS = ("momentum", "linear", "trees", "average")


# ----------------------------------------------------------------- error model
@dataclass
class Clusters:
    """Markets of one class on one day form a cluster with equally correlated labels."""

    idx: np.ndarray  # cluster of each row
    n: np.ndarray  # rows in each cluster
    rho: np.ndarray  # correlation within each cluster
    v: np.ndarray  # weight of each cluster (recency)
    cls: np.ndarray  # class code of each row
    gls: bool
    deff: np.ndarray  # design effect of departures from the cluster mean

    @property
    def weight(self) -> np.ndarray:
        """Row weights for means: a cluster counts as its number of independent markets."""
        return (self.v / (1.0 + (self.n - 1.0) * self.rho))[self.idx]

    def whiten(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Independent rows with the same information, and the class each belongs to. Least
        squares on them is generalised least squares: one row per cluster for what its markets
        share, and one row per market for its departure from the others. ``deff`` corrects the
        second part: some markets of a class are closer to each other than to the rest."""
        if not self.gls:
            return x * np.sqrt(self.weight)[:, None], self.cls
        mean = np.column_stack([np.bincount(self.idx, x[:, j], len(self.n)) / self.n for j in range(x.shape[1])])
        between = mean * np.sqrt(self.v * self.n / (1.0 + (self.n - 1.0) * self.rho))[:, None]
        within = (x - mean[self.idx]) * np.sqrt(self.v / ((1.0 - self.rho) * self.deff))[self.idx][:, None]
        many = self.n[self.idx] > 1
        first = np.zeros(len(self.n), int)
        first[self.idx] = self.cls
        return np.vstack([between, within[many]]), np.concatenate([first, self.cls[many]])

    def loss(self, target: np.ndarray, balance: float = 0.5):
        """Gradient and Hessian of the same criterion for boosting. ``balance`` damps classes
        with many markets, which the linear model does through its group deviations."""
        scale = self.v / self.n**balance
        if self.gls:
            within = 1.0 / ((1.0 - self.rho) * self.deff)
            between = 1.0 / (1.0 + (self.n - 1.0) * self.rho)
            hess = (scale * (within * (1.0 - 1.0 / self.n) + between / self.n))[self.idx]

            def fobj(pred, _):
                r = pred - target
                mean = np.bincount(self.idx, r, len(self.n)) / self.n
                return (scale * within)[self.idx] * (r - mean[self.idx]) + (scale * between * mean)[self.idx], hess
        else:
            hess = self.weight

            def fobj(pred, _):
                return hess * (pred - target), hess
        return fobj, hess


def make_clusters(data: Data, rows: np.ndarray, refit: pd.Timestamp, cfg: Config) -> Clusters:
    classes, code = np.unique(data.cls, return_inverse=True)
    cls = code[data.asset[rows]]
    key, idx, n = np.unique(data.slot[rows].astype(np.int64) * len(classes) + cls, return_inverse=True, return_counts=True)
    slot, kcls = key // len(classes), key % len(classes)
    v = np.ones(len(key))
    if cfg.halflife > 0:
        age = (pd.Timestamp(refit) - data.calendar[slot]).days.to_numpy() / 365.25
        v = 0.5 ** (age / cfg.halflife)
    rho, deff = np.full(len(key), cfg.rho), np.ones(len(key))
    if cfg.gls:  # moment estimates for each class, shrunk with 50 months of weight
        m = data.trend[rows]
        d, e = (v - (np.bincount(idx, v) / n)[idx] for v in (m, data.y[rows]))
        inner, outer = np.bincount(idx, (d * e) ** 2), np.bincount(idx, d * e) ** 2
        y = data.y[rows] - (np.bincount(cls, data.y[rows]) / np.maximum(np.bincount(cls), 1))[cls]
        total, square = np.bincount(idx, y), np.bincount(idx, y**2)
        for c in np.unique(cls):
            i = (kcls == c) & (n > 1)
            months = i.sum() * cfg.thin / cfg.horizon
            raw = np.mean((total[i] ** 2 - square[i]) / (n[i] * (n[i] - 1.0))) / np.mean(y[cls == c] ** 2) if i.any() else 0.0
            rho[kcls == c] = np.clip((months * raw + 50 * cfg.rho) / (months + 50), 0.0, 0.9)
            if cfg.deff and i.any():  # variance of cluster sums against what independence implies
                raw = (outer[i] * (1 - 1 / n[i])).sum() / inner[i].sum()
                deff[kcls == c] = max(1.0, (months * raw + 50 * 1.5) / (months + 50))
    return Clusters(idx, n.astype(float), rho, v, cls, cfg.gls, deff)


def _demean(x: np.ndarray, data: Data, rows: np.ndarray, cl: Clusters, cfg: Config) -> np.ndarray:
    """Remove each market's own average (``cfg.effects`` = "market"), shrunk towards the average
    of its class with 60 months of weight, or only the class average ("class").

    Without this, permanent differences pass for predictability: a short-term bond fund always
    trends up and always earns a positive return. Scores are relative to a market's own usual
    forecast, so only variation over time counts."""
    w, k = cl.weight, cl.cls.max() + 1
    den = np.maximum(np.bincount(cl.cls, w, k), 1e-12)
    by_class = np.column_stack([np.bincount(cl.cls, w * x[:, j], k) / den for j in range(x.shape[1])])
    if cfg.effects == "class":
        return x - by_class[cl.cls]
    who, m = data.asset[rows], len(data.assets)
    months = np.bincount(who, minlength=m) * cfg.thin / cfg.horizon
    of = np.zeros(m, int)
    of[who] = cl.cls
    total = np.column_stack([np.bincount(who, x[:, j], m) for j in range(x.shape[1])]) * cfg.thin / cfg.horizon
    mean = (total + 60.0 * by_class[of]) / (months + 60.0)[:, None]
    return x - mean[who]


# ---------------------------------------------------------------- linear model
MOMENTUM = {"trend", "z5", "z21", "z63", "z126", "z252", "z252_21", "ma50", "ma200", "hi252", "lo252", "accel",
            "trend_abs", "trend_x_volr", "trend_x_vratio"}


@dataclass
class Linear:
    """Posterior mean of a linear model with partial pooling."""

    columns: list[tuple[str, str]]  # (feature, part), part in own / class / relative / context
    mean: np.ndarray
    sd: np.ndarray
    pooled: np.ndarray
    group: dict[str, np.ndarray]  # deviations
    formula: tuple  # mean, sd and coefficient of the momentum formula when it is the only input
    tau: dict[str, dict]  # prior sd of pooled coefficients and of group deviations, by block

    def predict(self, data: Data, rows: np.ndarray) -> np.ndarray:
        x = (design(data, rows, self.columns) - self.mean) / self.sd
        x = np.where(np.isfinite(x), x, 0.0)  # an unknown feature counts as usual
        out, g = x @ self.pooled, data.group[data.asset[rows]]
        for name, dev in self.group.items():
            out += np.where(g == name, x @ dev, 0.0)
        return out

    def momentum(self, data: Data, rows: np.ndarray) -> np.ndarray:
        m, sd, kappa = self.formula
        return kappa * (data.trend[rows] - m) / sd


def column_list(cfg: Config) -> list[tuple[str, str]]:
    own = ["trend", *[f for f in cfg.features if f in OWN]]
    parts = ("class", "relative") if cfg.split else ("own",)
    return [(f, k) for k in parts for f in own] + [(f, "context") for f in cfg.features if f in CONTEXT]


def design(data: Data, rows: np.ndarray, columns) -> np.ndarray:
    where = {f: i for i, f in enumerate(FEATURES)}
    X = data.X[rows]
    out = np.empty((len(rows), len(columns)))
    for j, (f, part) in enumerate(columns):
        own = data.trend[rows] if f == "trend" else X[:, where[f]].astype(float)
        avg = X[:, where[f"c_{f}"]].astype(float) if part in ("class", "relative") else 0.0
        out[:, j] = avg if part == "class" else own - avg
    return out


def block_of(column: tuple[str, str]) -> str:
    f, part = column
    return part if part == "context" else f"{'momentum' if f in MOMENTUM else 'shape'}-{part}"


class _Posterior:
    """``y = x (b + d_group) + e`` with ``b ~ N(prior, tau^2)`` and ``d ~ N(0, tau_group^2)``.
    The solution, the marginal likelihood and its gradient all come from the normal equations."""

    def __init__(self, G: list, b: list, prior: np.ndarray):
        p, k = len(prior), len(G)
        A, rhs = np.zeros((p * (k + 1), p * (k + 1))), np.zeros(p * (k + 1))
        for i, (Gi, bi) in enumerate(zip(G, b)):
            s = slice(p * (i + 1), p * (i + 2))
            A[:p, :p] += Gi
            A[:p, s] = A[s, :p] = A[s, s] = Gi
            rhs[s] = bi - Gi @ prior
            rhs[:p] += rhs[s]
        self.A, self.rhs, self.p, self.k = A, rhs, p, k

    def solve(self, tau: np.ndarray, tau_group: np.ndarray, gradient: bool = False):
        """(theta - prior, log evidence, d evidence / d log sd of each coefficient)"""
        from scipy.linalg import cho_factor, cho_solve

        sd = np.concatenate([tau, tau_group])
        M = self.A * sd[:, None] * sd[None, :]  # scaled, so that a prior sd of zero is harmless
        M[np.diag_indices_from(M)] += 1.0
        L = cho_factor(M, lower=True)
        phi = cho_solve(L, self.rhs * sd)
        evidence = 0.5 * (self.rhs * sd) @ phi - np.log(np.diag(L[0])).sum()
        grad = phi**2 + np.diag(cho_solve(L, np.eye(len(M)))) - 1.0 if gradient else None
        return sd * phi, evidence, grad


def fit_linear(data: Data, rows: np.ndarray, cl: Clusters, cfg: Config) -> Linear:
    columns = column_list(cfg)
    raw = design(data, rows, columns)
    fin = np.isfinite(raw)
    raw[~fin] = 0.0
    w = cl.weight
    den = np.maximum(w @ fin, 1e-12)
    mean = (w @ raw) / den
    sd = np.sqrt(np.maximum((w @ raw**2) / den - mean**2, 1e-12))
    trend = data.trend[rows]
    m0 = float(np.average(trend, weights=w))
    s0 = float(np.sqrt(np.average((trend - m0) ** 2, weights=w)))
    x = _demean(np.column_stack([np.where(fin, (raw - mean) / sd, 0.0), (trend - m0) / s0]), data, rows, cl, cfg)
    y = _demean(data.y[rows][:, None], data, rows, cl, cfg)
    noise = float(w @ y[:, 0] ** 2 / w.sum())
    z, code = cl.whiten(np.column_stack([x, y]))
    z *= np.sqrt(cfg.thin / cfg.horizon / noise)  # overlapping labels count once
    p = len(columns)
    m, target, z = z[:, p], z[:, p + 1], z[:, :p]
    lam = 1.0 / cfg.anchor_sd**2
    kappa = float((m @ target + lam * cfg.anchor) / (m @ m + lam))

    present = [g for g in np.unique(data.group) if g != "other"]
    who = np.array([GROUPS.get(c, "other") for c in np.unique(data.cls)])[code]
    G = [z[who == g].T @ z[who == g] for g in present]
    b = [z[who == g].T @ target[who == g] for g in present]
    names = np.array([block_of(c) for c in columns])
    is_trend = np.array([c[0] == "trend" for c in columns])
    prior = np.where(is_trend, cfg.anchor * sd / s0, 0.0)  # the formula itself, written in these columns
    blocks = list(dict.fromkeys(names))
    post = _Posterior(G, b, prior)

    ng, nb = len(present), len(blocks)

    def widths(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pooled widths by block, then deviation widths by group and block."""
        t, tg = np.where(is_trend, cfg.anchor_sd * sd / s0, 0.0), np.empty((ng, p))
        for i, k in enumerate(blocks):
            t[(names == k) & ~is_trend] = np.exp(h[i])
            tg[:, names == k] = np.exp(h[nb + i :: nb])[:, None]
        return t, tg.ravel()

    h0 = np.log(np.concatenate([np.full(nb, max(cfg.tau, 1e-6)), np.full(nb * ng, max(cfg.tau_group, 1e-6))]))
    h = h0
    if cfg.learn:
        from scipy.optimize import minimize

        free = [np.flatnonzero((names == k) & ~is_trend) for k in blocks]
        free += [p * (j + 1) + np.flatnonzero(names == k) for j in range(ng) for k in blocks]

        def objective(h):  # a wide prior (a factor of e either way) keeps the widths off the boundary
            _, evidence, g = post.solve(*widths(h), gradient=True)
            return 0.5 * ((h - h0) ** 2).sum() - evidence, (h - h0) - np.array([g[i].sum() for i in free])

        h = minimize(objective, h0, jac=True, method="L-BFGS-B", options=dict(maxiter=100, ftol=1e-10, gtol=1e-4)).x
    theta = post.solve(*widths(h))[0]
    group = {g: theta[p * (i + 1) : p * (i + 2)] for i, g in enumerate(present)}
    tau = {str(k): {"pooled": float(np.exp(h[i])), **dict(zip(present, np.exp(h[nb + i :: nb]).round(5).tolist()))}
           for i, k in enumerate(blocks)}
    return Linear(columns, mean, sd, theta[:p] + prior, group, (m0, s0, kappa), tau)


# --------------------------------------------------------------- boosted trees
TREE_GROUPS = ("equity", "fx", "bond", "commodity", "metal", "miner")


@dataclass
class Trees:
    """Boosted trees on top of the momentum formula."""

    base: Linear
    boosters: list
    features: tuple

    @property
    def names(self) -> list[str]:
        return ["trend", *self.features, *TREE_GROUPS]

    def predict(self, data: Data, rows: np.ndarray) -> np.ndarray:
        X = tree_inputs(data, rows, self.features)
        return self.base.momentum(data, rows) + np.mean([b.predict(X, num_threads=1) for b in self.boosters], axis=0)


def tree_inputs(data: Data, rows: np.ndarray, features) -> np.ndarray:
    g = data.group[data.asset[rows]]
    return np.column_stack([data.trend[rows].astype("float32"), data.X[rows][:, [FEATURES.index(c) for c in features]],
                            *[(g == k).astype("float32") for k in TREE_GROUPS]])


def fit_trees(data: Data, rows: np.ndarray, refit: pd.Timestamp, cl: Clusters, cfg: Config, base: Linear) -> Trees:
    """Trees explain what the momentum formula leaves over. Bags differ in the quarters they
    see: labels overlap, so whole blocks are drawn, not rows. The draw for a quarter depends
    on that quarter alone, not on how many there are."""
    import lightgbm as lgb

    left = _demean((data.y[rows] - base.momentum(data, rows))[:, None], data, rows, cl, cfg)[:, 0]
    day = pd.DatetimeIndex(data.day[rows])
    q, inv = np.unique((day.year * 4 + day.quarter).to_numpy(), return_inverse=True)
    X = tree_inputs(data, rows, cfg.features)
    out = []
    for bag in range(cfg.bags):
        pick = np.array([np.random.default_rng([cfg.seed, bag, int(k)]).random() < cfg.block_share for k in q])[inv]
        fobj, hess = make_clusters(data, rows[pick], refit, cfg).loss(left[pick])
        total = float(hess.sum())
        params = dict(objective=fobj, learning_rate=cfg.rate, max_depth=cfg.depth, num_leaves=2**cfg.depth,
                      min_data_in_leaf=50, min_sum_hessian_in_leaf=cfg.leaf * total, lambda_l2=cfg.l2 * total,
                      feature_fraction=cfg.columns, feature_fraction_bynode=0.7, max_bin=63, seed=cfg.seed * 100 + bag,
                      deterministic=True, force_row_wise=True, num_threads=1, verbosity=-1)
        out.append(lgb.train(params, lgb.Dataset(X[pick], left[pick]), num_boost_round=cfg.trees))
    return Trees(base, out, cfg.features)


# ---------------------------------------------------------------- walk-forward
def training_rows(data: Data, refit: pd.Timestamp, cfg: Config) -> np.ndarray:
    use = data.ok & np.isfinite(data.y) & (data.slot % cfg.thin == 0) & trainable(data.end, refit).to_numpy()
    return np.flatnonzero(use)


def _standardise(data: Data, rows, pred, test, pred_test, cfg: Config) -> np.ndarray:
    """``to_score`` market by market. A market with little history of its own is compared with
    the forecasts for its class (or for all markets if the class is new as well)."""
    out = np.full(len(test), np.nan)
    who, who_test = data.asset[rows], data.asset[test]
    cls, cls_rows = data.cls, data.cls[who]
    for a in np.unique(who_test):
        i = who_test == a
        ref = pred[who == a]
        if len(ref) < cfg.min_own:
            ref = pred[cls_rows == cls[a]]
        if len(ref) < cfg.min_own:
            ref = pred
        out[i] = to_score(pred_test[i], ref)
    return out


def walk_forward(data: Data, cfg: Config = Config(), first=TEST_START, last=None, models=MODELS, keep: list | None = None,
                 ) -> dict[str, pd.DataFrame]:
    """Scores by day and market for each model. At each refit everything is estimated on rows
    whose label was realised by the day before. ``keep`` collects the fitted models."""
    cal = data.calendar if last is None else data.calendar[data.calendar <= pd.Timestamp(last)]
    out = {m: np.full(len(data.asset), np.nan) for m in models}
    want_trees = bool({"trees", "average"} & set(models))
    for split in refit_schedule(cal, first, cfg.every):
        rows = training_rows(data, split.refit, cfg)
        lo, hi = data.calendar.get_loc(split.test[0]), data.calendar.get_loc(split.test[-1])
        test = np.flatnonzero((data.slot >= lo) & (data.slot <= hi))
        cl = make_clusters(data, rows, split.refit, cfg)
        lin = fit_linear(data, rows, cl, cfg)
        fitted = {"linear": lin}
        pred = {"momentum": (data.trend[rows], data.trend[test]), "linear": (lin.predict(data, rows), lin.predict(data, test))}
        if want_trees:
            fitted["trees"] = fit_trees(data, rows, split.refit, cl, cfg, lin)
            pred["trees"] = fitted["trees"].predict(data, rows), fitted["trees"].predict(data, test)
        if "average" in models:  # each forecast in units of its own spread over all training rows
            s = {k: _spread(pred[k][0], cl.weight) for k in ("linear", "trees")}
            pred["average"] = tuple((pred["linear"][j] / s["linear"] + pred["trees"][j] / s["trees"]) / 2 for j in (0, 1))
        for m in models:
            out[m][test] = _standardise(data, rows, pred[m][0], test, pred[m][1], cfg)
        if keep is not None:
            keep.append({"refit": split.refit, "rows": len(rows), "clusters": cl, **fitted})
    return {m: to_frame(data, v) for m, v in out.items()}


def _spread(x: np.ndarray, w: np.ndarray) -> float:
    return float(np.sqrt(np.average((x - np.average(x, weights=w)) ** 2, weights=w)))


def to_frame(data: Data, values: np.ndarray) -> pd.DataFrame:
    have = np.isfinite(values)
    s = pd.Series(values[have], index=[data.slot[have], data.asset[have]])
    df = s.unstack()
    df.index = data.calendar[df.index.to_numpy()]
    df.columns = [data.assets[k] for k in df.columns]
    return df.sort_index()


def when_known(scores: pd.DataFrame, panel: Panel) -> pd.DataFrame:
    """The same scores filed under the first 16:00 New York close at which they could be
    computed: the next business day for markets that settle later. Used for the look-ahead
    test, because ``Panel.truncate`` removes a late market's last close."""
    out = {}
    for a in scores.columns:
        s = scores[a].dropna()
        if not bool(panel.meta.at[a, "same_close"]):
            s.index = s.index + pd.offsets.BDay(1)
            s = s[~s.index.duplicated(keep="last")]
        out[a] = s
    return pd.DataFrame(out).sort_index()


def dev_walk_forward(data: Data, cfg: Config = Config(), first="1990-01-02", models=MODELS, keep=None) -> dict[str, pd.DataFrame]:
    return walk_forward(data, cfg, first, DEV_END, models, keep)


def variant(cfg: Config, **changes) -> Config:
    return replace(cfg, **changes)
