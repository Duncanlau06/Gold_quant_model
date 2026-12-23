"""Forecasts from sparse-autoencoder features.

Labels are scarce and unlabelled market history is not. An encoder (``sparse.TopKSAE``)
therefore learns a dictionary of recurring market situations from every market and day, and
only a small ridge regression on the active entries needs outcomes.

* **Encoder A, "chart patterns"**: one row is one market's own recent history
  (``chart_features``). Encoder and head are shared by all markets.
* **Encoder B, "themes"**: one row is the cross-section of all markets' returns over one
  horizon (``world_features``), so a latent is a set of markets that move together. The head
  is shared within a group of related markets (``GROUPS``); gold's group is precious metals
  and miners.

``walk_forward`` refits everything about once a year from what was known at the previous
close. A latent has no identity across refits or seeds, so each refit encodes the whole
history again and fits its own head. ``Branch.encoder`` swaps the encoder (sparse, principal
components, raw inputs, untrained dictionary) while rows, labels and head stay the same,
which is the fair test of whether sparsity helps.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import sparse as S
from .core import Panel, RawStore, RawTable, Split, ewma_vol, forward_targets, to_score, trainable

HORIZON = 21
LABEL_CLIP = 3.0
MIN_HISTORY = 252  # own trading days a market needs before it is used
THIN = 5  # training rows: every 5th weekday
MAX_ZERO = 0.3  # training skips rows where more than this share of 63 daily returns is zero
MIN_ROWS = 100  # training rows a market needs for its own score scale
MIN_LABELS = 500  # training rows a head needs
LAMBDAS = tuple(float(x) for x in 10 ** np.arange(-3.0, 2.01, 0.5))


# --------------------------------------------------------------- encoder A inputs
LAGS = (0, 1, 3, 5, 10, 21, 42, 63, 126, 189, 252, 378, 504)


def chart_features(close: pd.Series) -> pd.DataFrame:
    """One market's recent history as about 45 scale-free numbers, on its own trading days,
    using closes up to and including each day. Everything is in units of the market's own
    volatility, with a spread near one for a random walk."""
    lp = np.log(close)
    r = lp.diff()
    vol = ewma_vol(r)
    z = (r / vol.shift(1)).clip(-10, 10)
    n_obs = pd.Series(np.arange(len(lp)), index=lp.index)
    f = {}
    for a, b in zip(LAGS[:-1], LAGS[1:]):  # returns over separate stretches of the past
        f[f"ret_{a}_{b}"] = (lp.shift(a) - lp.shift(b)) / (vol * np.sqrt(b - a))
    for n in (21, 63, 126, 252, 504):  # returns up to today
        f[f"trend_{n}"] = (lp - lp.shift(n)) / (vol * np.sqrt(n))
    for n in (63, 252):  # t-statistic of the drift: how steady the move was
        f[f"steady_{n}"] = r.rolling(n).mean() / r.rolling(n).std().clip(lower=1e-5) * np.sqrt(n)
    for n in (20, 50, 200):  # distance from moving averages
        f[f"ma_{n}"] = (lp - lp.rolling(n).mean()) / (vol * np.sqrt(n / 3))
    for n in (63, 252):  # position in the recent range
        f[f"below_high_{n}"] = (lp - lp.rolling(n).max()) / (vol * np.sqrt(n))
        f[f"above_low_{n}"] = (lp - lp.rolling(n).min()) / (vol * np.sqrt(n))
    f["high_age_252"], f["low_age_252"] = (3 * a for a in _extreme_age(lp, 252))
    sd = {n: r.rolling(n).std().clip(lower=1e-5) for n in (5, 21, 63, 252)}
    sd[1260] = r.rolling(1260, min_periods=504).std().clip(lower=1e-5)
    for a, b in ((5, 21), (21, 63), (63, 252), (252, 1260)):  # is volatility rising or falling
        f[f"vol_{a}_{b}"] = 2 * np.log(sd[a] / sd[b])
    f["vol_unrest"] = 5 * np.log(sd[21]).diff().rolling(63).std()
    up, down = r.clip(lower=0).pow(2).rolling(63).mean(), r.clip(upper=0).pow(2).rolling(63).mean()
    f["up_vs_down_vol_63"] = np.log((up + 1e-10) / (down + 1e-10))
    for n in (63, 252):
        f[f"skew_{n}"] = z.rolling(n).skew()
        f[f"up_days_{n}"] = (np.sign(r).rolling(n).mean()) * np.sqrt(n)
        f[f"autocorr_{n}"] = (z * z.shift(1)).rolling(n).mean() / z.pow(2).rolling(n).mean().clip(lower=1e-6) * np.sqrt(n)
    f["best_day_21"], f["worst_day_21"] = z.rolling(21).max() - 2, z.rolling(21).min() + 2
    out = pd.DataFrame(f)
    out = out[(n_obs >= MIN_HISTORY) & vol.notna()]
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)  # lags beyond the history: neutral


def _extreme_age(lp: pd.Series, n: int) -> tuple[pd.Series, pd.Series]:
    """Days since the highest and lowest close of the last ``n`` days, as a share of ``n``."""
    v = lp.to_numpy()
    out = np.full((2, len(v)), np.nan)
    if len(v) >= n:
        win = np.lib.stride_tricks.sliding_window_view(v[::-1], n)[::-1]  # most recent day first
        out[0, n - 1 :], out[1, n - 1 :] = win.argmax(1) / n, win.argmin(1) / n
    return pd.Series(out[0], index=lp.index), pd.Series(out[1], index=lp.index)


# --------------------------------------------------------------- encoder B inputs
WORLD_FIELDS = ("r5", "r21", "r63", "r252", "dvol")


@dataclass
class Inputs:
    """Rows an encoder can learn from. ``fit`` marks the rows it may be trained on."""

    X: np.ndarray
    date: np.ndarray
    fit: np.ndarray
    names: list
    per_day: bool = False  # one row per weekday (encoder B) instead of one per market and day
    info: list = field(default_factory=list)


def world_features(panel: Panel) -> Inputs:
    """The cross-section of markets on every weekday, as known at 16:00 New York: vol-scaled
    returns over 1 week, 1, 3 and 12 months, and the change in volatility. Columns come in
    blocks, one per field, with the markets in the same order. A market without a recent
    price, or with many unchanged ones, is NaN and never filled in."""
    cal = panel.close.index
    out = {}
    for a in panel.assets:
        close = panel.series(a)
        lp = np.log(close)
        r = lp.diff()
        vol = ewma_vol(r)
        f = {name: (lp - lp.shift(int(name[1:]))) / (vol * np.sqrt(int(name[1:]))) for name in WORLD_FIELDS[:-1]}
        f["dvol"] = 2 * np.log(r.rolling(21).std().clip(lower=1e-5) / r.rolling(252).std().clip(lower=1e-5))
        moving = ((r == 0).rolling(63).mean() <= MAX_ZERO).to_numpy()
        store = RawStore(cal, {a: RawTable(close.to_frame(), panel.available(a))})
        for name, v in f.items():
            v = v[moving].replace([np.inf, -np.inf], np.nan).dropna()
            out[a, name] = store.align(v, a, max_stale_days=10).to_numpy("float32") if len(v) else np.full(len(cal), np.nan, "float32")
    names = [(a, name) for name in WORLD_FIELDS for a in panel.assets]
    return Inputs(np.column_stack([out[n] for n in names]), cal.to_numpy("datetime64[ns]"), np.ones(len(cal), bool), names, per_day=True)


PEER_FIELDS = ("r21", "r63", "r252", "dvol")


def peer_features(world: Inputs, s: "Samples") -> np.ndarray:
    """For every market and day: the average move (1, 3 and 12 months) and change in
    volatility of the *other* markets in its group, as known at 16:00 New York that day."""
    fields = PEER_FIELDS
    column = {name: j for j, name in enumerate(world.names)}
    group = s.group_of[pd.Series(s.cls).groupby(s.asset).first().to_numpy()]
    out = np.zeros((len(s.asset), len(fields)), "float32")
    order = np.argsort(s.asset, kind="stable")
    bounds = np.searchsorted(s.asset[order], np.arange(len(s.assets) + 1))
    for g in range(len(s.groups)):
        members = np.flatnonzero(group == g)
        for j, name in enumerate(fields):
            V = np.clip(world.X[:, [column[s.assets[i], name] for i in members]], -6, 6)
            seen = np.isfinite(V)
            V = np.where(seen, V, 0.0)
            total, count = V.sum(1), seen.sum(1)
            for k, i in enumerate(members):
                rows = order[bounds[i] : bounds[i + 1]]
                d = s.day[rows]
                out[rows, j] = (total[d] - V[d, k]) / np.maximum(count[d] - seen[d, k], 1)
    return out


# ------------------------------------------------------------------- sample table
GROUPS = {"equity": "equity", "crypto": "equity", "bond": "bond", "fx": "fx", "miner": "precious", "precious metal": "precious",
          "metal": "commodity", "energy": "commodity", "grain": "commodity", "soft": "commodity", "livestock": "commodity"}


@dataclass
class Samples:
    """One line per market and day: what is forecast, and what it may be used for."""

    assets: list[str]
    classes: list[str]
    groups: list[str]  # markets that may share a head
    group_of: np.ndarray  # group code of each class
    asset: np.ndarray  # code into ``assets``
    cls: np.ndarray  # code into ``classes``
    date: np.ndarray
    day: np.ndarray  # position in the weekday calendar
    y: np.ndarray  # winsorised label, NaN while unknown
    end: np.ndarray  # day the label is realised, NaT while unknown
    fit: np.ndarray  # may be used for training


def build_samples(panel: Panel, horizon: int = HORIZON) -> tuple[Samples, Inputs]:
    """Every market except the volatility indices, with encoder A's inputs. Training uses
    every fifth weekday and leaves out stretches with many unchanged prices (currency pegs,
    penny stocks, fund prices rounded to a cent)."""
    cal = panel.close.index
    meta = panel.meta
    kind = {a: "precious metal" if meta.at[a, "precious"] and meta.at[a, "cls"] == "metal" else meta.at[a, "cls"]
            for a in panel.assets if meta.at[a, "cls"] != "vol"}
    assets, classes = list(kind), sorted(set(kind.values()))
    groups = sorted({GROUPS[c] for c in classes})
    parts, names = [], []
    for i, a in enumerate(assets):
        close = panel.series(a)
        f = chart_features(close)
        names = list(f.columns)
        t = forward_targets(close, horizon, skip=1).reindex(f.index)
        zero = (np.log(close).diff() == 0).rolling(63).mean().reindex(f.index)
        day = cal.get_indexer(f.index)
        parts.append({
            "X": f.to_numpy("float32"), "asset": np.full(len(f), i), "cls": np.full(len(f), classes.index(kind[a])),
            "date": f.index.to_numpy("datetime64[ns]"), "day": day, "y": t["y"].clip(-LABEL_CLIP, LABEL_CLIP).to_numpy("float64"),
            "end": t["end"].to_numpy("datetime64[ns]"), "fit": (day % THIN == 0) & (zero <= MAX_ZERO).to_numpy(),
        })
    m = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    X = m.pop("X")
    s = Samples(assets, classes, groups, np.array([groups.index(GROUPS[c]) for c in classes]), **m)
    return s, Inputs(X, s.date, s.fit, names)


def balance(cls: np.ndarray, day: np.ndarray) -> np.ndarray:
    """Row weights 1 / sqrt(markets of the same class on the same day): 34 equity markets
    count about 6 times as much as a single one, not 34 times."""
    _, inv, n = np.unique(cls.astype("int64") * 1_000_000 + day, return_inverse=True, return_counts=True)
    return 1.0 / np.sqrt(n[inv])


# ------------------------------------------------------------------- ridge head
class Head:
    """Ridge regression of the label on an encoder's output, with a free intercept per asset
    class and coefficients ``common + group``. ``pooling`` is the share of the coefficients'
    prior variance that is common to all groups: 1 = one head for every market, 0 = a
    separate head per group.

    The penalty is the one that forecasts best on ``folds`` consecutive stretches of the
    training period, each left out in turn. A label that reaches into the next stretch is
    ignored for this choice. Every representation gets its penalty by the same rule."""

    def __init__(self, pooling: float = 1.0, folds: int = 5, lambdas: tuple = LAMBDAS):
        self.pooling, self.folds, self.lambdas = pooling, folds, lambdas

    def fit(self, Z, y, w, cls, group_of, date, end) -> "Head":
        self.group_of = np.asarray(group_of)
        Z = np.asarray(Z, dtype="float64")
        order = np.argsort(date, kind="stable")
        used = np.cumsum(w[order]) / w.sum()
        cuts = np.array([date[order[np.searchsorted(used, q / self.folds)]] for q in range(1, self.folds)])
        fold = np.searchsorted(cuts, date, side="right")
        fold = np.where(np.searchsorted(cuts, end, side="right") == fold, fold, self.folds)  # last slot: final fit only
        cells = {}
        for f in range(self.folds + 1):
            for c in np.unique(cls):
                i = np.flatnonzero((fold == f) & (cls == c))
                if len(i):
                    cells[f, int(c)] = Moments.of(Z[i], y[i], w[i])
        null, sse = 0.0, np.zeros(len(self.lambdas))
        for f in range(self.folds):
            train = Moments.by_class(cells, skip=(f, self.folds))
            held = {c: m for (g, c), m in cells.items() if g == f}
            zero = np.zeros(Z.shape[1])
            null += sum(m.sse(zero, train.get(c, m)) for c, m in held.items())
            for j, lam in enumerate(self.lambdas):
                B = self._solve(train, lam)
                sse[j] += sum(m.sse(B[self.group_of[c]], train.get(c, m)) for c, m in held.items())
        self.cv_r2 = 1 - sse / null
        self.lam = self.lambdas[int(np.argmax(self.cv_r2))]
        self.beta = self._solve(Moments.by_class(cells), self.lam)
        return self

    def _solve(self, by_class: dict, lam: float) -> np.ndarray:
        """Coefficients per group (rows). With common part b and group part d_g, minimises
        error + lam * (|b|^2 / pooling + sum |d_g|^2 / (1 - pooling))."""
        total = sum(m.w for m in by_class.values())
        d = len(next(iter(by_class.values())).z)
        G, h = np.zeros((self.group_of.max() + 1, d, d)), np.zeros((self.group_of.max() + 1, d))
        for c, m in by_class.items():
            g = self.group_of[c]
            G[g] += (m.zz - np.outer(m.z, m.z) / m.w) / total
            h[g] += (m.zy - m.z * m.y / m.w) / total
        eye = np.eye(d)
        if self.pooling >= 1:
            return np.repeat(np.linalg.solve(G.sum(0) + lam * eye, h.sum(0))[None], len(G), axis=0)
        own = lam / (1 - self.pooling)
        if self.pooling <= 0:
            return np.linalg.solve(G + own * eye, h[..., None])[..., 0]
        A = own * np.linalg.inv(G + own * eye)
        common = np.linalg.solve((A @ G).sum(0) + lam / self.pooling * eye, (A @ h[..., None]).sum(0)[:, 0])
        return common + np.linalg.solve(G + own * eye, (h - G @ common)[..., None])[..., 0]

    def predict(self, Z, cls) -> np.ndarray:
        return np.einsum("ij,ij->i", np.asarray(Z, "float64"), self.beta[self.group_of[cls]])


@dataclass
class Moments:
    """Weighted sums that a ridge regression and its squared error need."""

    w: float
    z: np.ndarray
    y: float
    zz: np.ndarray
    zy: np.ndarray
    yy: float

    @classmethod
    def of(cls, Z, y, w) -> "Moments":
        wz = Z * w[:, None]
        return cls(float(w.sum()), wz.sum(0), float(w @ y), wz.T @ Z, wz.T @ y, float(w @ y**2))

    @staticmethod
    def by_class(cells: dict, skip: tuple = ()) -> dict:
        out: dict = {}
        for (f, c), m in cells.items():
            if f not in skip:
                o = out.get(c)
                out[c] = m if o is None else Moments(*(a + b for a, b in zip(vars(o).values(), vars(m).values())))
        return out

    def sse(self, beta, train: "Moments") -> float:
        """Squared error of ``a + z beta`` on these rows, with the intercept from ``train``."""
        a = (train.y - train.z @ beta) / train.w
        return float(self.yy - 2 * a * self.y - 2 * beta @ self.zy + a * a * self.w + 2 * a * (beta @ self.z) + beta @ self.zz @ beta)


# ---------------------------------------------------------------- configurations
@dataclass(frozen=True)
class Branch:
    """One encoder and its head.

    ``inputs``: "chart" (encoder A), "chart+peers" (A plus the average move of the other
    markets in the group), "themes" (encoder B: one dictionary of market combinations,
    learned from 1-week to 3-month cross-sections and applied to the last 1, 3 and 12
    months; the head sees the active themes), "split" (the same dictionary, but the head sees
    each market's own returns split into the part the active themes explain and the rest, see
    ``theme_split``) or "world" (a first version of B that encodes all of a day's numbers at
    once)."""

    inputs: str = "chart"
    encoder: str = "sae"  # sae, pca, raw, random, exemplar, or two joined by "+"
    n: int = 128  # latents or components
    k: int = 8  # active latents
    steps: int = 1500
    pooling: float = 1.0

    def make(self):
        cfg = S.SAEConfig(n_latents=self.n, k=self.k, steps=self.steps)
        kinds = {"sae": lambda: S.TopKSAE(cfg), "pca": lambda: S.PCAEncoder(self.n), "raw": S.RawInputs,
                 "random": lambda: S.RandomTopK(cfg), "exemplar": lambda: S.RandomTopK(cfg, exemplars=True)}
        parts = [kinds[e]() for e in self.encoder.split("+")]
        enc = parts[0] if len(parts) == 1 else S.Joined(*parts)
        return S.SharedViews(enc, 4, learn=(0, 1, 2), use=(1, 2, 3)) if self.fields == WORLD_FIELDS[:4] else enc

    @property
    def fields(self) -> tuple[str, ...]:
        return WORLD_FIELDS[:4] if self.inputs in ("themes", "split") else WORLD_FIELDS[1:]

    @property
    def table(self) -> str:
        return "world" if self.inputs == "themes" else self.inputs if self.inputs != "split" else f"split {self}"

    @property
    def seeded(self) -> bool:
        return any(e in self.encoder.split("+") for e in ("sae", "random", "exemplar"))


@dataclass(frozen=True)
class Config:
    """Forecasts of several branches are added up in return units: a branch whose head finds
    little is shrunk towards zero and so counts for little."""

    branches: tuple[Branch, ...] = (Branch(),)
    seeds: int = 5
    every: int = 252


@dataclass
class Result:
    scores: pd.DataFrame  # date x market, each market on its own days
    raw: pd.DataFrame  # the forecasts before standardising
    info: list[dict] = field(default_factory=list)  # one entry per refit and branch
    last: dict = field(default_factory=dict)  # what the last refit learned, for interpretation


# ----------------------------------------------------------------- walk-forward
WORLD_MIN_DAYS = 1260  # days of 12-month returns a market needs to describe the state of the world
WORLD_MIN_SEEN = 0.25  # share of those markets that must be observed on a training day


def load_inputs(panel: Panel, cfg: Config, cache: Path | None = None) -> tuple[Samples, dict[str, Inputs]]:
    s, chart = build_samples(panel)
    inputs = {"chart": chart}
    if any(b.table != "chart" for b in cfg.branches):
        inputs["world"] = world_features(panel)
        peers = peer_features(inputs["world"], s)
        inputs["chart+peers"] = Inputs(np.hstack([chart.X, peers]), chart.date, chart.fit, chart.names + [f"peers_{n}" for n in PEER_FIELDS])
    for b in cfg.branches:
        if b.inputs == "split" and b.table not in inputs:
            inputs[b.table] = theme_split(panel, inputs["world"], s, b, cfg.seeds if b.seeded else 1, cache)
    return s, inputs


SPLIT_FROM = 1978  # first year with a theme encoder: exchange rates and a few indices have 5 years of data
SPLIT_NAMES = [f"{part}_{f}" for part in ("theme", "own") for f in WORLD_FIELDS[1:4]]


def theme_split(panel: Panel, world: Inputs, s: "Samples", br: Branch, seeds: int, cache: Path | None = None) -> Inputs:
    """Every market's past returns (1, 3 and 12 months), split into the part that the themes
    active on that day explain and the rest. The rows of each calendar year come from
    encoders trained on earlier years only. That matters for the head and not only for the
    test: an encoder splits the rows it was trained on more neatly than new ones, so a head
    fitted on them would learn from features that it never meets again."""
    X = np.full((len(s.asset), len(SPLIT_NAMES)), np.nan, "float32")
    info = []
    for year in range(max(SPLIT_FROM, pd.Timestamp(world.date[0]).year), pd.Timestamp(world.date[-1]).year + 1):
        start = np.datetime64(f"{year}-01-01", "ns")
        rows = np.flatnonzero((s.date >= start) & (s.date < np.datetime64(f"{year + 1}-01-01", "ns")))
        q = _prepare(br, world, s, panel, start - np.timedelta64(1, "D"), np.unique(s.day[rows]))
        if len(rows) == 0 or len(q.names) < 40 or len(q.rows) < 1000:  # at least 10 markets and 4 years
            continue
        encs = [fit_encoder(br, q.X[q.rows], q.w, seed, cache) for seed in range(seeds)]
        X[rows] = np.mean([_split(e, q, world, s, rows) for e in encs], axis=0)
        new = np.concatenate(encs[0].split(q.X[np.unique(s.day[rows])], encs[0].use))
        info.append({"year": year, "markets": len(q.names) // 4, "explained_next": float(np.mean([S.explained_variance(e.enc, new) for e in encs]))})
    out = Inputs(X, s.date, s.fit & np.isfinite(X).all(1), SPLIT_NAMES)
    out.info = info
    return out


@dataclass
class Prepared:
    """An encoder's inputs at one refit, standardised with the training rows. Rows that are
    neither used for training nor needed for a forecast stay NaN."""

    X: np.ndarray
    rows: np.ndarray  # training rows of the encoder
    w: np.ndarray  # and their sampling weights
    names: list
    seen: np.ndarray | None = None  # per day: enough markets observed (encoder B)
    col_weight: np.ndarray | None = None


def _prepare(br: Branch, inp: Inputs, s: Samples, panel: Panel, limit: np.datetime64, need: np.ndarray) -> Prepared:
    rows = np.flatnonzero(inp.fit & (inp.date <= limit))
    seen = None
    if inp.per_day:
        at = {n: j for j, n in enumerate(inp.names)}
        history = np.isfinite(inp.X[rows]).sum(0)
        markets = [a for a in panel.assets if history[at[a, "r252"]] >= WORLD_MIN_DAYS]
        names = [(a, f) for f in br.fields for a in markets]
        raw = inp.X[:, [at[n] for n in names]]
        if not markets:
            return Prepared(raw, rows[:0], np.ones(0), names, np.zeros(len(raw), bool))
        seen = np.isfinite(raw).mean(1) >= WORLD_MIN_SEEN
        rows = rows[seen[rows]]
        cls = panel.meta["cls"].reindex([a for a, _ in names])
        weight = cls.map(cls.value_counts()).to_numpy(float) ** -0.25  # a class counts by the square root of its size
        w, scaler = np.ones(len(rows)), S.Scaler(col_weight=weight / np.sqrt((weight**2).mean()))
    else:
        names, raw = inp.names, inp.X
        w, scaler = balance(s.cls[rows], s.day[rows]), S.Scaler()
    scaler.fit(raw[rows], w)
    X = np.full(raw.shape, np.nan, "float32")
    for i in (rows, need):
        X[i] = scaler(raw[i])
    return Prepared(X, rows, w, names, seen, scaler.col_weight)


def fit_encoder(br: Branch, X: np.ndarray, w: np.ndarray, seed: int, cache: Path | None):
    """Train an encoder, or read it from ``cache``. The file name is a hash of the training
    data and the settings, so a cached encoder can never come from other data."""
    enc = br.make()
    inner = enc
    if isinstance(enc, S.SharedViews):
        inner = enc.enc
        X, w = enc.training_rows(X, w)
    if cache is None or type(inner) is not S.TopKSAE:
        inner.fit(X, w, seed)
        return enc
    key = hashlib.sha256()
    for part in (X.tobytes(), np.asarray(w, "float64").tobytes(), repr((X.shape, inner.cfg, seed)).encode()):
        key.update(part)
    path = cache / f"sae_{key.hexdigest()[:24]}.npz"
    if path.exists():
        saved = np.load(path)
        inner.E, inner.D, inner.b, inner.c = (S.torch.from_numpy(saved[k]) for k in "EDbc")
        return enc
    inner.fit(X, w, seed)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(path, E=inner.E.numpy(), D=inner.D.numpy(), b=inner.b.numpy(), c=inner.c.numpy())
    return enc


def walk_forward(panel: Panel, cfg: Config, splits: list[Split], data=None, cache: Path | None = None, log=None) -> Result:
    """Scores for every market on the days of ``splits``. At each refit the scaler, the
    encoders and the heads see only days and labels known at the previous close."""
    s, inputs = data or load_inputs(panel, cfg, cache)
    ends = pd.Series(s.end)
    last_day = splits[-1].test[-1]
    out_rows, out_raw, out_score, info, last = [], [], [], [], {}
    for n, sp in enumerate(splits):
        limit = (sp.refit - pd.offsets.BDay(1)).to_datetime64()
        train = np.flatnonzero(s.fit & (s.date <= limit) & np.isfinite(s.y) & trainable(ends, sp.refit).to_numpy())
        until = splits[n + 1].refit if n + 1 < len(splits) else last_day + pd.Timedelta(days=1)
        test = np.flatnonzero((s.date >= sp.refit.to_datetime64()) & (s.date < until.to_datetime64()))
        p_train, p_test = np.zeros(len(train)), np.zeros(len(test))
        for b, br in enumerate(cfg.branches):
            inp = inputs[br.table]
            both = np.concatenate([train, test])
            q = _prepare(br, inp, s, panel, limit, np.unique(s.day[both]) if inp.per_day else both)
            ok = inp.fit[train] if q.seen is None else q.seen[s.day[train]]
            t = train[ok]
            if len(t) < MIN_LABELS:  # nothing to learn from yet: this branch has no opinion
                continue
            w = balance(s.cls[t], s.day[t])
            seeds = range(cfg.seeds if br.seeded and br.inputs != "split" else 1)
            fits = []
            for seed in seeds:
                enc = S.RawInputs() if br.inputs == "split" else fit_encoder(br, q.X[q.rows], q.w, seed, cache)
                Ztr, Zte = (_encode(enc, q.X, inp, s, i) for i in (t, test))
                head = Head(br.pooling).fit(Ztr, s.y[t], w, s.cls[t], s.group_of, s.date[t], s.end[t])
                a = head.predict(Ztr, s.cls[t])
                p_train[ok] += a / len(seeds)
                p_test += head.predict(Zte, s.cls[test]) / len(seeds)
                fits.append((enc, head, a))
            info.append({"refit": str(sp.refit.date()), "branch": b, "rows": len(q.rows), "labels": len(t), "inputs": len(q.names),
                         **_diagnose(br, fits, q, inp, test, s)})
            if log:
                log("  ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in info[-1].items()))
            if n + 1 == len(splits):
                last[b] = {"fits": fits, "prepared": q}
        out_rows.append(test)
        out_raw.append(p_test)
        out_score.append(_standardise(p_test, p_train, s, test, train))
    rows = np.concatenate(out_rows)
    frame = lambda v: pd.DataFrame({"d": s.date[rows], "a": np.array(s.assets)[s.asset[rows]], "v": np.concatenate(v)}).pivot(  # noqa: E731
        index="d", columns="a", values="v").rename_axis(index=None, columns=None)
    last["samples"] = s
    return Result(frame(out_score), frame(out_raw), info, last)


def _encode(enc, X, inp: Inputs, s: Samples, rows: np.ndarray) -> np.ndarray:
    if not inp.per_day:
        return enc.encode(X[rows])
    days, back = np.unique(s.day[rows], return_inverse=True)
    return enc.encode(X[days])[back]


def _split(enc: S.SharedViews, q: Prepared, inp: Inputs, s: Samples, rows: np.ndarray) -> np.ndarray:
    """Past returns of each row's own market (1, 3 and 12 months, standardised), split into
    the part that the active themes reconstruct and the rest. A market with too short a
    history to be in the dictionary has no theme part."""
    days, back = np.unique(s.day[rows], return_inverse=True)
    markets = list(dict.fromkeys(a for a, _ in q.names))
    column = np.array([markets.index(a) if a in markets else -1 for a in s.assets])[s.asset[rows]]
    known = column >= 0
    weight = q.col_weight[: len(markets)]
    at = {n: j for j, n in enumerate(inp.names)}
    theme, own = [], []
    for i, x in zip(enc.use, enc.split(q.X[days], enc.use)):
        fit = enc.enc.decode(enc.enc.encode(x)) / weight
        x = np.nan_to_num(x / weight)
        t, o = np.zeros(len(rows)), np.zeros(len(rows))
        t[known] = fit[back[known], column[known]]
        o[known] = x[back[known], column[known]] - t[known]
        other = np.array([at[a, WORLD_FIELDS[i]] for a in s.assets])[s.asset[rows[~known]]]
        o[~known] = np.nan_to_num(np.clip(inp.X[s.day[rows[~known]], other], -4, 4))
        theme.append(t)
        own.append(o)
    return np.column_stack(theme + own)


def _standardise(pred, train_pred, s: Samples, test, train) -> np.ndarray:
    """``to_score`` per market. A market with little history borrows the scale of its group."""
    out = np.full(len(test), np.nan)
    for a in np.unique(s.asset[test]):
        i, own = s.asset[test] == a, s.asset[train] == a
        if own.sum() < MIN_ROWS:
            own = s.group_of[s.cls[train]] == s.group_of[s.cls[test[i][0]]]
        out[i] = to_score(pred[i], train_pred[own] if own.any() else train_pred)
    return out


def _diagnose(br: Branch, fits, q: Prepared, inp: Inputs, test, s: Samples) -> dict:
    out = {"lambda": float(np.median([h.lam for _, h, _ in fits])), "cv_r2": float(np.mean([h.cv_r2.max() for _, h, _ in fits]))}
    if len(fits) > 1:
        out["seed_corr"] = float(np.corrcoef([p for _, _, p in fits])[np.triu_indices(len(fits), 1)].mean())
    if br.inputs == "split":
        return out | {"beta": dict(zip(inp.names, fits[0][1].beta[0].round(4).tolist()))}
    if br.encoder not in ("sae", "random", "exemplar", "pca"):
        return out
    new = np.unique(s.day[test]) if inp.per_day else test[:: max(1, len(test) // 20000)]
    old, w = q.X[q.rows], q.w
    new = q.X[new]
    encs = [e for e, _, _ in fits]
    if isinstance(encs[0], S.SharedViews):  # every horizon is a row of its own
        old, new = (np.concatenate(encs[0].split(x, encs[0].use)) for x in (old, new))
        w, encs = np.tile(w, len(encs[0].use)), [e.enc for e in encs]
    out["explained"] = float(np.mean([S.explained_variance(e, old, w) for e in encs]))
    out["explained_next"] = float(np.mean([S.explained_variance(e, new) for e in encs]))
    if br.encoder == "sae":
        f = np.array([S.activity(e.encode(old), w) for e in encs])
        out["dead"] = float((f < 1e-4).mean())
        out["max_activity"] = float(f.max())
        if len(encs) > 1:
            live = [e.directions[a >= 1e-4] for e, a in zip(encs, f)]
            pairs = [S.dictionary_overlap(live[i], live[j]) for i in range(len(live)) for j in range(i)]
            out["seed_cosine"] = float(np.mean([p["mean_max_cosine"] for p in pairs]))
            out["seed_shared"] = float(np.mean([p["share_above_0.7"] for p in pairs]))
    return out
