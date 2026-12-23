"""Round 4, sequence family: one small recurrent network trained on about 100 markets.

The network reads the last 63 days of a market's own price history and answers with a
position between -1 and +1, in units of risk. It is not trained to forecast returns: it is
trained to maximise the Sharpe ratio of its own positions after costs (the idea of the "deep
momentum network" of Lim, Zohren and Roberts 2019). The same network is then applied to gold.
Results and the registered configurations: ``reports/round4/r4_sequence.md``.

* **Inputs** (``market_inputs``): vol-scaled returns over 1 day to 1 year, three moving
  average crossovers, a volatility ratio and the place in the 1-year range. All of them are
  scaled by constants known in advance, so there is no fitted scaler that could leak.
* **Training return**: the position formed at the close of day t earns the return from the
  close of t + 1 to the close of t + 1 + ``hold`` (markets close at different times).
* **Loss**: the registered models use the Sharpe ratio over all market-days (``pooled``);
  ``book`` is that of the daily portfolio. On each date a class of n markets weighs
  n / (1 + 0.5 (n - 1)), so 34 equity markets count about twice as much as one.
* **Refit**: at each refit the network sees labels known one business day earlier. Early
  stopping uses a fifth of the half-year blocks *inside* that window, chosen by the seed
  (seeds five apart share one), with labels that cross a block border removed.
* **Score**: outputs are averaged over seeds and standardised with the same networks'
  outputs on the market's own training days (``core.to_score``), so a permanent long
  position drops out and only timing is left.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .core import TEST_START, Panel, ewma_vol, refit_schedule, to_score, trainable

EPOCH0 = np.datetime64("1950-01-02")  # a Monday; days are counted in weekdays from here
BLOCK = 63  # weekdays per training window
FOLD = 126  # weekdays per validation block
N_FOLDS = 5
WITHIN = 0.5  # assumed correlation between markets of one class, for the book weights
MAX_ZERO = 0.2  # train only where at most this share of the last 63 returns is exactly zero
MAX_GAP = 6  # weekdays between two closes; longer ones are holes in the data, not returns
MIN_VOL = 0.002  # floor on daily volatility when converting risk units into turnover
MIN_OWN = 252  # training days a market needs before its own outputs standardise its score
MIN_DATES = 21  # a batch with fewer dates has no meaningful Sharpe ratio and is skipped

INPUTS = ["ret1", "ret5", "ret21", "ret63", "ret126", "ret252", "macd8", "macd16", "macd32", "vol_ratio", "range_1y"]


@dataclass(frozen=True)
class SeqConfig:
    arch: str = "lstm"  # lstm, cnn, mlp (no memory) or linear
    hidden: int = 16
    dropout: float = 0.2
    skip: bool = True  # add a linear path from today's inputs to the output
    holds: tuple = (1,)  # days a position is held in training; seed s uses holds[s % len(holds)]
    demean: bool = True  # remove each class's average training return: being long always earns nothing
    loss: str = "book"  # "book": Sharpe of the daily book; "pooled": Sharpe over all market-days
    cost_bps: float = 2.0
    class_inputs: bool = False  # tell the network which class a market belongs to
    mirror: bool = False  # turn random windows upside down: a price and its inverse need opposite positions
    average: float = 0.98  # per-step decay of the running average of the weights that is validated and kept
    lr: float = 0.005
    weight_decay: float = 1e-3
    blocks_per_batch: int = 8
    max_epochs: int = 40
    patience: int = 8
    seeds: tuple = (0, 1, 2)

    @property
    def context(self) -> int:
        """Days of history behind each output."""
        return {"lstm": 63, "cnn": 64}.get(self.arch, 1)

    @property
    def warmup(self) -> int:
        """Days in front of each training window that feed the memory but not the loss."""
        return {"lstm": 21, "cnn": 63}.get(self.arch, 1)

    def hold(self, seed: int) -> int:
        return self.holds[seed % len(self.holds)]

    def key(self) -> str:
        """Name of the cache folder: a hash of everything but the seeds that is not at its default."""
        d = {k: v for k, v in asdict(self).items() if k != "seeds" and v != asdict(SeqConfig())[k]}
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]


# --------------------------------------------------------------------- samples
def _macd_sd(short: int, long: int) -> float:
    """Spread of EWMA(short) - EWMA(long) of a random walk with unit daily volatility."""
    a, b = 1 - 1 / long, 1 - 1 / short
    return float(np.sqrt(a * a / (1 - a * a) - 2 * a * b / (1 - a * b) + b * b / (1 - b * b)))


def market_inputs(close: pd.Series) -> pd.DataFrame:
    """The network's inputs for one market, from its closes up to and including each day."""
    lp = np.log(close)
    r = lp.diff()
    vol = ewma_vol(r)
    X = {f"ret{n}": (lp - lp.shift(n)) / (vol * np.sqrt(n)) for n in (1, 5, 21, 63, 126, 252)}
    for s, l in ((8, 24), (16, 48), (32, 96)):
        X[f"macd{s}"] = (lp.ewm(alpha=1 / s).mean() - lp.ewm(alpha=1 / l).mean()) / (vol * _macd_sd(s, l))
    X["vol_ratio"] = np.log(ewma_vol(r, 20, 20) / ewma_vol(r, 250, 126)) / 0.35
    lo, hi = lp.rolling(252).min(), lp.rolling(252).max()
    X["range_1y"] = (2 * (lp - lo) / (hi - lo).where(hi > lo) - 1).where(hi > lo, 0.0).where(hi.notna())
    X = pd.DataFrame(X)[INPUTS].clip(-4, 4)
    return X.where(X.notna().all(axis=1))


@dataclass
class Samples:
    """One row per market and day, sorted by market and then by day."""

    assets: list
    classes: list
    X: np.ndarray  # inputs
    y: np.ndarray  # winsorised vol-scaled return of the holding period; NaN while unknown
    cost: np.ndarray  # cost, in risk units, of changing the position by one unit
    ok: np.ndarray  # good enough to train on
    asset: np.ndarray
    cls: np.ndarray
    date: np.ndarray
    day: np.ndarray  # weekday number of the date
    end: np.ndarray  # weekday number of the last day of the holding period
    known: np.ndarray  # date at whose close y is public
    first: np.ndarray  # row at which the market starts
    nth: np.ndarray  # how many rows the market has before this one


def build_samples(panel: Panel, cfg: SeqConfig, hold: int = 1) -> Samples:
    classes = sorted(set(panel.meta["cls"]) - {"vol"})
    parts, n = [], 0
    for i, a in enumerate(panel.assets):
        close = panel.series(a)
        if panel.meta.at[a, "cls"] == "vol" or len(close) < 300:  # volatility indices cannot be held
            continue
        X = market_inputs(close)
        start = int(np.argmax(X["ret1"].notna().to_numpy())) if X["ret1"].notna().any() else len(X)
        if len(X) - start < 2:
            continue
        lp = np.log(close)
        r, vol = lp.diff(), ewma_vol(lp.diff())
        y = ((lp.shift(-1 - hold) - lp.shift(-1)) / (vol * np.sqrt(hold))).clip(-5, 5)
        day = np.busday_count(EPOCH0, close.index.values.astype("datetime64[D]"))
        gap = pd.Series(np.diff(day, prepend=day[0]), index=close.index)
        hole = (gap > MAX_GAP).astype(float)[::-1].rolling(hold + 1, min_periods=1).max()[::-1].shift(-1)  # t+1 .. t+1+hold
        zeros = (r == 0).astype(float).rolling(63).mean()
        late = 0 if bool(panel.meta.at[a, "same_close"]) else 1
        end = pd.Series(close.index, index=close.index).shift(-1 - hold)
        known = end if late == 0 else end + pd.offsets.BDay(1)
        k = len(X) - start
        xi = X.to_numpy(np.float32)[start:]
        c = classes.index(panel.meta.at[a, "cls"])
        if cfg.class_inputs:
            xi = np.hstack([xi, np.eye(len(classes), dtype=np.float32)[np.full(k, c)]])
        end_day = np.where(end.notna(), np.busday_count(EPOCH0, end.fillna(close.index[0]).values.astype("datetime64[D]")), -1)
        parts.append(dict(
            X=xi, y=y.to_numpy(np.float32)[start:], cost=(cfg.cost_bps / 1e4 / vol.clip(lower=MIN_VOL)).to_numpy(np.float32)[start:],
            ok=(y.notna() & (zeros <= MAX_ZERO) & (hole.fillna(0) == 0)).to_numpy()[start:],
            asset=np.full(k, i), cls=np.full(k, c), date=close.index.values.astype("datetime64[ns]")[start:], day=day[start:],
            end=end_day[start:], known=known.values.astype("datetime64[ns]")[start:], first=np.full(k, n), nth=np.arange(k)))
        n += k
    if not parts:
        raise ValueError("no market has a year of history")
    S = Samples(list(panel.assets), classes, **{f: np.concatenate([p[f] for p in parts]) for f in parts[0]})
    if not np.isfinite(S.X).all():
        raise ValueError("inputs have gaps after their first complete day")
    return S


# --------------------------------------------------------------------- network
class Net(nn.Module):
    """Positions for every step of a batch of windows (windows x days x inputs)."""

    def __init__(self, n_in: int, cfg: SeqConfig):
        super().__init__()
        self.arch, self.p, h = cfg.arch, cfg.dropout, cfg.hidden
        if cfg.arch == "lstm":
            self.core = nn.LSTM(n_in, h, batch_first=True)
        elif cfg.arch == "cnn":  # causal, dilations 1, 4, 16 with 4 taps: each output sees 64 days
            self.core = nn.ModuleList(nn.Conv1d(n_in if i == 0 else h, h, 4, dilation=4**i) for i in range(3))
        elif cfg.arch == "mlp":
            self.core = nn.Sequential(nn.Linear(n_in, h), nn.Tanh())
        elif cfg.arch != "linear":
            raise ValueError(cfg.arch)
        self.linear = nn.Linear(n_in, 1) if cfg.skip or cfg.arch == "linear" else None
        self.head = nn.Linear(h, 1) if cfg.arch != "linear" else None
        with torch.no_grad():
            for m in (self.linear, self.head):
                if m is not None:
                    m.weight.mul_(0.1)
                    m.bias.zero_()
            if cfg.arch == "lstm":
                self.core.bias_hh_l0[h : 2 * h].fill_(1.0)  # start with a memory that forgets slowly

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = 0.0 if self.linear is None else self.linear(x)
        if self.head is not None:
            if self.arch == "lstm":
                h = self.core(x)[0]
            elif self.arch == "cnn":
                h = x.transpose(1, 2)
                for conv in self.core:
                    h = torch.relu(conv(nn.functional.pad(h, (3 * conv.dilation[0], 0))))
                h = h.transpose(1, 2)
            else:
                h = self.core(x)
            if self.training and self.p > 0:  # one mask per window, so positions do not jitter from day to day
                h = h * torch.bernoulli(torch.full((h.shape[0], 1, h.shape[2]), 1 - self.p)) / (1 - self.p)
            z = z + self.head(h)
        return torch.tanh(z).squeeze(-1)


# -------------------------------------------------------------------- training
@dataclass
class Batch:
    x: torch.Tensor  # windows x days x inputs
    y: torch.Tensor  # training return, 0 where masked
    c: torch.Tensor  # cost factor
    w: torch.Tensor  # weight in the book, 0 where masked
    d: torch.Tensor  # date slot
    n_dates: int


def _windows(S: Samples, use: np.ndarray, blocks: np.ndarray, cfg: SeqConfig) -> tuple[np.ndarray, np.ndarray]:
    """Row numbers (window x day) and window -> block, for the calendar blocks that start on
    the weekday numbers ``blocks``. A window is one market's days in the block plus its warm-up."""
    key = S.asset.astype(np.int64) * 10**6 + S.day
    usable = np.flatnonzero(use)
    assets, where = np.unique(S.asset[usable][::-1], return_index=True)
    final = usable[::-1][where]  # last usable row of each market: a window never reaches past it
    a, b = (g.ravel() for g in np.meshgrid(np.arange(len(assets)), np.arange(len(blocks)), indexing="ij"))
    last = np.minimum(np.searchsorted(key, assets[a] * 10**6 + blocks[b] + BLOCK) - 1, final[a])
    good = (last >= S.first[final[a]]) & (S.day[last] >= blocks[b])
    last, b = last[good], b[good]
    rows = last[:, None] + np.arange(-(cfg.warmup + BLOCK) + 1, 1)[None, :]
    return np.maximum(rows, S.first[last][:, None]), b


def _batch(S: Samples, X: torch.Tensor, y: np.ndarray, use: np.ndarray, rows: np.ndarray, b: np.ndarray,
           blocks: np.ndarray) -> Batch | None:
    """Tensors of one batch. A row counts once: only on days inside its window's block, and
    not where the start of a market's history was padded by repeating its first row."""
    slot = S.day[rows] - blocks[b][:, None]
    mask = use[rows] & (slot >= 0)
    mask[:, :-1] &= rows[:, :-1] != rows[:, 1:]
    keep = mask.any(axis=1)
    if not keep.any():
        return None
    rows, b, slot, mask = rows[keep], b[keep], slot[keep], mask[keep]
    d = np.where(mask, b[:, None] * BLOCK + slot, 0)
    if len(np.unique(d[mask])) < MIN_DATES:
        return None
    group = d * len(S.classes) + S.cls[rows]
    n = np.bincount(group[mask], minlength=1)
    w = np.where(mask, 1.0 / (1.0 + WITHIN * (n[np.where(mask, group, group[mask][0])] - 1)), 0.0)
    t = lambda v: torch.from_numpy(v.astype(np.float32))  # noqa: E731
    return Batch(X[torch.from_numpy(rows)], t(np.where(mask, y[rows], 0.0)), t(S.cost[rows]), t(w), torch.from_numpy(d),
                 len(blocks) * BLOCK)


def _flip(x: torch.Tensor, sign: torch.Tensor | float) -> torch.Tensor:
    """The same windows for the inverse price: every input changes sign except the volatility ratio."""
    n = len(INPUTS)
    even = INPUTS.index("vol_ratio")
    out = x.clone()
    out[..., :n] = x[..., :n] * sign
    out[..., even] = x[..., even]
    return out


def positions(net: nn.Module, x: torch.Tensor, cfg: SeqConfig) -> torch.Tensor:
    """Positions outside training. With ``mirror`` the inverse price gets exactly the opposite one."""
    return (net(x) - net(_flip(x, -1.0))) / 2 if cfg.mirror else net(x)


def _pnl(p: torch.Tensor, b: Batch) -> torch.Tensor:
    """Vol-scaled return of every position after trading costs."""
    e = p * b.c
    turnover = torch.cat([torch.zeros_like(e[:, :1]), (e[:, 1:] - e[:, :-1]).abs()], dim=1)
    return p * b.y - turnover


def _book(q: torch.Tensor, b: Batch) -> torch.Tensor:
    """Return of the whole book on each date of the batch that has any market."""
    m = b.w > 0
    total = torch.zeros(b.n_dates).index_add_(0, b.d[m], (q * b.w)[m])
    active = torch.zeros(b.n_dates).index_add_(0, b.d[m], b.w[m]) > 0
    return total[active]


def _sharpe(q: torch.Tensor, b: Batch, loss: str) -> torch.Tensor:
    if loss == "book":
        r = _book(q, b)
        return r.mean() / (r.std() + 1e-6) * 252**0.5
    mean = (q * b.w).sum() / b.w.sum()
    return mean / ((q * q * b.w).sum() / b.w.sum() - mean**2 + 1e-8).sqrt() * 252**0.5


def fit(S: Samples, refit: pd.Timestamp, cfg: SeqConfig, seed: int, X: torch.Tensor | None = None) -> tuple[Net, dict]:
    """Train one network on what was known before ``refit``."""
    torch.set_num_threads(1)
    torch.manual_seed(1000 + seed)
    rng = np.random.default_rng(seed)
    X = torch.from_numpy(S.X) if X is None else X
    use = S.ok & trainable(pd.Series(S.known), refit).to_numpy()
    inside = S.day // FOLD == S.end // FOLD  # purge: the holding period does not cross a block border
    held_out = (S.day // FOLD) % N_FOLDS == seed % N_FOLDS
    train, valid = use & inside & ~held_out, use & inside & held_out
    if train.sum() < 1000 or valid.sum() < 100:
        raise ValueError(f"not enough training data before {refit.date()}")
    y = S.y.copy()
    if cfg.demean:
        k = len(S.classes)
        n = np.bincount(S.cls[train], minlength=k)
        mean = np.bincount(S.cls[train], weights=S.y[train], minlength=k) / np.maximum(n, 1)
        y -= mean[S.cls].astype(np.float32)

    lo, hi = int(S.day[use].min()), int(S.day[use].max())
    v_blocks = np.arange(lo // BLOCK, hi // BLOCK + 1) * BLOCK
    v_blocks = v_blocks[(v_blocks // FOLD) % N_FOLDS == seed % N_FOLDS]
    v_rows, v_b = _windows(S, valid, v_blocks, cfg)
    v = _batch(S, X, y, valid, v_rows, v_b, v_blocks)

    net = Net(S.X.shape[1], cfg)
    decay = [p for p in net.parameters() if p.dim() > 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": [p for p in net.parameters() if p.dim() <= 1], "weight_decay": 0.0}], lr=cfg.lr)
    slow = copy.deepcopy(net).eval()  # running average of the weights
    best, state, bad, curve, step = -np.inf, None, 0, [], 0
    for epoch in range(cfg.max_epochs):
        net.train()
        blocks = np.arange(lo - int(rng.integers(BLOCK)), hi + 1, BLOCK)  # another cut of the calendar in every epoch
        rng.shuffle(blocks)
        rows, b = _windows(S, train, blocks, cfg)
        order = np.argsort(b, kind="stable")
        rows, b = rows[order], b[order]
        edges = np.searchsorted(b, np.arange(0, len(blocks) + cfg.blocks_per_batch, cfg.blocks_per_batch))
        total, steps = 0.0, 0
        for i, (u, z) in enumerate(zip(edges[:-1], edges[1:])):
            first = i * cfg.blocks_per_batch
            bt = _batch(S, X, y, train, rows[u:z], b[u:z] - first, blocks[first : first + cfg.blocks_per_batch]) if z > u else None
            if bt is None:
                continue
            if cfg.mirror:
                sign = torch.from_numpy(rng.choice(np.array([-1.0, 1.0], np.float32), size=(len(bt.x), 1)))
                bt.x, bt.y = _flip(bt.x, sign[..., None]), bt.y * sign
            loss = -_sharpe(_pnl(net(bt.x), bt), bt, cfg.loss)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total, steps, step = total - loss.item(), steps + 1, step + 1
            with torch.no_grad():
                keep = min(cfg.average, step / (step + 10))
                for s_, p_ in zip(slow.parameters(), net.parameters()):
                    s_.mul_(keep).add_(p_, alpha=1 - keep)
        with torch.no_grad():
            sr = float(_sharpe(_pnl(positions(slow, v.x, cfg), v), v, cfg.loss))
        curve.append((total / max(steps, 1), sr))
        if sr > best + 1e-4:
            best, state, bad = sr, copy.deepcopy(slow.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if state is None:
        raise FloatingPointError(f"training diverged before {refit.date()} with seed {seed}")
    net.load_state_dict(state)
    net.eval()
    return net, {"best_epoch": int(np.argmax([c[1] for c in curve])) + 1, "epochs": len(curve), "valid_sharpe": best,
                 "n_train": int(train.sum()), "curve": curve}


def outputs(net: Net, S: Samples, rows: np.ndarray, cfg: SeqConfig, X: torch.Tensor | None = None, chunk: int = 4096) -> np.ndarray:
    """Position at each of ``rows``, from the ``cfg.context`` days that end there."""
    X = torch.from_numpy(S.X) if X is None else X
    back = np.arange(-cfg.context + 1, 1)[None, :]
    out = np.empty(len(rows), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(rows), chunk):
            r = rows[i : i + chunk]
            idx = np.maximum(r[:, None] + back, S.first[r][:, None])
            out[i : i + chunk] = positions(net, X[torch.from_numpy(idx)], cfg)[:, -1].numpy()
    return out


# ---------------------------------------------------------------- walk-forward
def _splits(calendar: pd.DatetimeIndex, first, every: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(refit day, next refit day) pairs; markets are scored from one up to the other."""
    days = [s.refit for s in refit_schedule(calendar, first, every)]
    return list(zip(days, days[1:] + [pd.Timestamp.max]))


def walk_forward(panel: Panel, cfg: SeqConfig, calendar: pd.DatetimeIndex, first, every: int = 252, cache: Path | None = None,
                 log=None, gold: str = "GOLD", last=None) -> dict:
    """Refit every ``every`` days of ``calendar``, from ``first`` on (and not after ``last``),
    and score all markets out of sample.

    Returns ``scores`` (date x market, averaged over seeds before standardising), ``by_seed``
    (the same for every single seed) and ``info`` (one row per fitted network). Finished
    networks are kept under ``cache``, so an interrupted run continues where it stopped."""
    by_hold = {h: build_samples(panel, cfg, h) for h in sorted(set(cfg.holds))}
    S = by_hold[max(cfg.holds)]  # rows and inputs are the same for all; this one's labels are known last
    X = torch.from_numpy(S.X)
    pieces, info = [], []
    sample = (S.nth % 5 == 0) | (S.asset == (S.assets.index(gold) if gold in S.assets else -1))
    for refit, nxt in _splits(calendar, first, every):
        if last is not None and refit > pd.Timestamp(last):
            break
        r64, n64 = np.datetime64(refit), np.datetime64(nxt)
        test = np.flatnonzero((S.date >= r64) & (S.date < n64))
        seen = np.flatnonzero(trainable(pd.Series(S.known), refit).to_numpy() & sample)
        raw, usual = [], []
        for seed in cfg.seeds:
            path = None if cache is None else Path(cache) / cfg.key() / f"{refit.date()}_s{seed}.npz"
            if path is not None and path.exists():
                z = np.load(path, allow_pickle=False)
                raw.append(z["test"]), usual.append(z["seen"])
                info.append(json.loads(str(z["info"])))
                if len(z["test"]) != len(test) or len(z["seen"]) != len(seen):
                    raise ValueError(f"{path} belongs to other data: delete it")
                continue
            net, i = fit(by_hold[cfg.hold(seed)], refit, cfg, seed, X)
            raw.append(outputs(net, S, test, cfg, X)), usual.append(outputs(net, S, seen, cfg, X))
            hide = {"curve"} | ({"valid_sharpe"} if refit >= TEST_START else set())  # no losses on test-period returns, not even in a log
            info.append({"refit": str(refit.date()), "seed": seed, "hold": cfg.hold(seed), **{k: v for k, v in i.items() if k not in hide}})
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp.npz")
                weights = {f"w:{k}": v.numpy() for k, v in net.state_dict().items()}
                np.savez(tmp, test=raw[-1], seen=usual[-1], info=json.dumps(info[-1]), **weights)
                tmp.replace(path)
            if log:
                log(info[-1])
        pieces.append((test, seen, np.array(raw), np.array(usual)))
    scores = {"mean": _standardise(S, pieces, lambda v: v.mean(axis=0))}
    scores |= {s: _standardise(S, pieces, lambda v, j=j: v[j]) for j, s in enumerate(cfg.seeds)}
    return {"scores": scores.pop("mean"), "by_seed": scores, "info": pd.DataFrame(info)}


def _standardise(S: Samples, pieces: list, pick) -> pd.DataFrame:
    """Turn raw positions into scores, market by market, with the outputs on the market's own
    training days (or on all markets' while it has less than a year of them)."""
    rows, vals = [], []
    for test, seen, raw, usual in pieces:
        p, u = pick(raw), pick(usual)
        out = np.empty(len(test))
        for a in np.unique(S.asset[test]):
            j, own = S.asset[test] == a, S.asset[seen] == a
            enough = own.any() and S.nth[seen[own]].max() + 1 >= MIN_OWN
            out[j] = to_score(p[j], u[own] if enough else u)
        rows.append(test), vals.append(out)
    rows, vals = np.concatenate(rows), np.concatenate(vals)
    df = pd.DataFrame({"date": S.date[rows], "asset": np.array(S.assets, dtype=object)[S.asset[rows]], "v": vals})
    return df.pivot(index="date", columns="asset", values="v")


def by_availability(scores: pd.DataFrame, panel: Panel) -> pd.DataFrame:
    """Move the scores of markets that close late to the day at whose New York close they are
    known. ``core.check_prefix_invariance`` needs this; the harness wants the market's own days."""
    out = {}
    for a in scores.columns:
        s = scores[a].dropna()
        if not bool(panel.meta.at[a, "same_close"]):
            s.index = s.index + pd.offsets.BDay(1)
            s = s[~s.index.duplicated(keep="last")]
        out[a] = s
    return pd.DataFrame(out).sort_index()
