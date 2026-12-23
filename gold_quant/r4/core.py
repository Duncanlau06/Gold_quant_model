"""Round-4 data contract: point-in-time tables, the asset panel, targets and splits.

Rounds 1-3 trained on one asset (GLD) from 2004 and left every module to handle its own
publication lags. Round 4 changes both:

* **Every raw number carries the date it became public.** A ``RawTable`` stores values by
  reference date together with an ``available`` date. ``RawStore.truncate(day)`` returns
  exactly what was known at that day's close, so one generic test
  (``check_point_in_time``) can detect look-ahead in *any* feature, whoever wrote it.
* **Models may learn from many assets.** A ``Panel`` holds a wide set of markets on their
  own trading days, with vol-scaled forward returns that are comparable across assets.

Conventions: "known at day t" means public by the 16:00 New York close of day t. A score
formed at the close of t is traded at that close and earns the return from t to t + 1.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from ..data import asof_align

# ------------------------------------------------------------------ fixed dates
AS_OF = pd.Timestamp("2026-12-21")  # last complete session used in round 4
TEST_START = pd.Timestamp("2008-12-04")  # first signal day of rounds 1-3, kept identical
DEV_END = pd.Timestamp("2008-11-28")  # tuning may only use labels realised by this date
PERIODS = 252


# ------------------------------------------------------------------- raw tables
@dataclass(frozen=True)
class RawTable:
    """Values by reference date, and the first day at whose close each row may be used."""

    data: pd.DataFrame
    available: pd.Series
    source: str = ""

    def __post_init__(self):
        idx = self.data.index
        if not isinstance(idx, pd.DatetimeIndex) or not idx.is_monotonic_increasing or idx.has_duplicates:
            raise ValueError("a raw table needs a sorted, unique DatetimeIndex of reference dates")
        if not self.available.index.equals(idx):
            raise ValueError("`available` must share the table's index")
        if self.available.isna().any() or (self.available.to_numpy() < idx.to_numpy()).any():
            raise ValueError("a value cannot be public before the date it refers to")

    @classmethod
    def daily(cls, data: pd.DataFrame | pd.Series, lag_bdays: int, source: str = "") -> "RawTable":
        """Daily series that become usable ``lag_bdays`` business days after their date."""
        df = data.to_frame() if isinstance(data, pd.Series) else data
        df = df[~df.index.duplicated(keep="last")].sort_index().astype("float64")
        when = df.index if lag_bdays == 0 else df.index + pd.offsets.BDay(lag_bdays)
        return cls(df, pd.Series(when, index=df.index), source)

    def truncate(self, cutoff) -> "RawTable":
        keep = (self.available <= pd.Timestamp(cutoff)).to_numpy()
        return replace(self, data=self.data[keep], available=self.available[keep])


@dataclass
class RawStore:
    """Named raw tables plus the gold trading calendar they are aligned to."""

    calendar: pd.DatetimeIndex
    tables: dict[str, RawTable]

    def __getitem__(self, name: str) -> pd.DataFrame:
        return self.tables[name].data

    def __contains__(self, name: str) -> bool:
        return name in self.tables

    def align(self, values: pd.Series, table: str, max_stale_days: int | None = None) -> pd.Series:
        """Value known at each calendar close, for ``values`` computed on (a subset of) the
        reference dates of ``table``. Transform at the native frequency first, then align.
        ``max_stale_days`` blanks a value that is older than that many calendar days, so a
        series that stops updating does not live on as a constant."""
        avail = self.tables[table].available.reindex(values.index)
        if avail.isna().any():
            raise ValueError(f"values contain reference dates that table {table!r} does not have")
        out = asof_align(values, avail, self.calendar)
        if max_stale_days is not None:
            valid = values.notna()
            stamp = pd.Series(avail.to_numpy().astype("datetime64[ns]").astype("int64"), index=values.index)[valid]
            last = asof_align(stamp.astype("float64"), avail[valid], self.calendar)
            age = (self.calendar.as_unit("ns").asi8 - last.to_numpy()) / 8.64e13
            out = out.where(age <= max_stale_days)
        return out

    def truncate(self, cutoff) -> "RawStore":
        cutoff = pd.Timestamp(cutoff)
        return RawStore(self.calendar[self.calendar <= cutoff], {k: t.truncate(cutoff) for k, t in self.tables.items()})

    def merged(self, tables: dict[str, RawTable]) -> "RawStore":
        clash = set(self.tables) & set(tables)
        if clash:
            raise ValueError(f"table names already used: {sorted(clash)}")
        return RawStore(self.calendar, {**self.tables, **tables})


# --------------------------------------------------------------------- features
@dataclass(frozen=True)
class FeatureSpec:
    """Documentation every feature must carry."""

    name: str
    group: str  # an economic family; models may average or select by group
    source: str  # where the raw data comes from
    lag: str  # when it becomes public, in words
    why: str  # one sentence: why it might move gold over the next weeks
    sign: int = 0  # expected effect on gold's next-month return: +1, -1, or 0 for no prior


def check_point_in_time(
    build: Callable[[RawStore], pd.DataFrame],
    store: RawStore,
    cutoffs: Iterable | None = None,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> None:
    """Raise if any past feature value changes when the future is removed.

    Rebuilds the features from ``store.truncate(day)`` for several days and compares them
    with the full-sample build. Catches full-sample scaling, centred windows, revised or
    early data, back-filling, and off-by-one lags in one go."""
    full = build(store)
    if not full.index.equals(store.calendar):
        raise AssertionError("features must be indexed by store.calendar")
    if cutoffs is None:
        n = len(store.calendar)
        cutoffs = [store.calendar[int(n * q)] for q in (0.35, 0.52, 0.68, 0.81, 0.93, 0.995)]
    for c in map(pd.Timestamp, cutoffs):
        past = build(store.truncate(c))
        days = store.calendar[store.calendar <= c]
        a, b = full.loc[days], past.reindex(index=days, columns=full.columns)
        same_nan = a.isna().to_numpy() == b.isna().to_numpy()
        close = np.isclose(a.to_numpy(float), b.to_numpy(float), rtol=rtol, atol=atol, equal_nan=True)
        bad = ~(same_nan & close)
        if bad.any():
            cols = [f"{full.columns[j]} (first on {days[np.argmax(bad[:, j])].date()})" for j in np.flatnonzero(bad.any(0))]
            raise AssertionError(f"look-ahead: removing data after {c.date()} changes past values of {cols}")


def check_prefix_invariance(run: Callable, data, cutoff, rtol: float = 1e-6, atol: float = 1e-8) -> None:
    """Same idea for a whole model: ``run(data)`` returns walk-forward scores (Series or
    DataFrame by date); scores up to ``cutoff`` must not depend on anything later."""
    cutoff = pd.Timestamp(cutoff)
    full, past = run(data), run(data.truncate(cutoff))
    full, past = (x.to_frame("score") if isinstance(x, pd.Series) else x for x in (full, past))
    a = full.loc[:cutoff]
    b = past.loc[:cutoff].reindex(index=a.index, columns=a.columns)
    if not a.notna().any().any():
        raise AssertionError("no scores before the cutoff: choose a later one")
    ok = np.isclose(a.to_numpy(float), b.to_numpy(float), rtol=rtol, atol=atol, equal_nan=True)
    if not ok.all():
        first = a.index[np.argmax(~ok.all(axis=1))]
        raise AssertionError(f"scores up to {cutoff.date()} change when later data is removed (first on {first.date()})")


# ------------------------------------------------------------------ asset panel
META_COLUMNS = ["ticker", "cls", "kind", "precious", "same_close", "funded"]


@dataclass
class Panel:
    """Many markets, each on its own trading days (rows without a trade are NaN).

    ``meta`` (index = asset id) has: ``ticker``; ``cls`` (asset class: metal, energy, grain,
    soft, livestock, equity, bond, fx, vol, miner, crypto); ``kind`` (future, etf, index, fx,
    fund, stock, yield_based); ``precious`` (gold, silver, platinum, palladium and miners:
    never used for tuning or for the panel skill test); ``same_close`` (the close is known by
    16:00 New York; otherwise it is usable from the next business day); ``funded`` (holding it
    ties up cash, so its excess return is net of T-bills)."""

    close: pd.DataFrame
    meta: pd.DataFrame
    open: pd.DataFrame | None = None
    high: pd.DataFrame | None = None
    low: pd.DataFrame | None = None
    volume: pd.DataFrame | None = None

    def __post_init__(self):
        missing = [c for c in META_COLUMNS if c not in self.meta.columns]
        if missing or list(self.meta.index) != list(self.close.columns):
            raise ValueError(f"meta must be indexed like close.columns and have {META_COLUMNS}; missing {missing}")

    @property
    def assets(self) -> list[str]:
        return list(self.close.columns)

    def series(self, asset: str, field: str = "close") -> pd.Series:
        return getattr(self, field)[asset].dropna()

    def available(self, asset: str) -> pd.Series:
        idx = self.series(asset).index
        when = idx if bool(self.meta.at[asset, "same_close"]) else idx + pd.offsets.BDay(1)
        return pd.Series(when, index=idx)

    def known(self, values: pd.Series, asset: str, calendar: pd.DatetimeIndex, max_stale_days: int = 10) -> pd.Series:
        """``values`` (on the asset's own days) as known at each close of ``calendar``."""
        store = RawStore(calendar, {asset: RawTable(self.series(asset).to_frame(), self.available(asset))})
        return store.align(values, asset, max_stale_days)

    def truncate(self, cutoff) -> "Panel":
        """What was known at the close of ``cutoff``."""
        cutoff = pd.Timestamp(cutoff)
        same = self.meta["same_close"].astype(bool).to_numpy()
        idx = self.close.index
        late_ok = np.asarray((idx + pd.offsets.BDay(1)) <= cutoff)
        ok = np.where(same[None, :], np.asarray(idx <= cutoff)[:, None], late_ok[:, None])

        def cut(df):
            return None if df is None else df.where(ok).loc[idx <= cutoff]

        return Panel(cut(self.close), self.meta, cut(self.open), cut(self.high), cut(self.low), cut(self.volume))


# ---------------------------------------------------------------------- targets
def ewma_vol(ret: pd.Series, span: int = 60, min_periods: int = 40) -> pd.Series:
    """Daily volatility from returns up to and including day t."""
    return ret.ewm(span=span, min_periods=min_periods).std().clip(lower=1e-5)


def forward_targets(
    close: pd.Series, horizon: int, rf: pd.Series | None = None, span: int = 60, skip: int = 0
) -> pd.DataFrame:
    """Vol-scaled forward return of one asset on its own trading days.

    ``y`` = log return over (t + skip, t + skip + horizon], net of cash if ``rf`` (simple
    daily rate) is given, divided by vol(t) * sqrt(horizon). ``end`` is the day the label is
    realised. Unknown outcomes are NaN / NaT, never zero."""
    p = close.dropna()
    lp = np.log(p)
    lr = lp.diff()
    vol = ewma_vol(lr, span)
    fwd = lp.shift(-(skip + horizon)) - lp.shift(-skip)
    if rf is not None:
        cash = np.log1p(rf.reindex(p.index.union(rf.index)).ffill().reindex(p.index).fillna(0.0)).cumsum()
        fwd = fwd - (cash.shift(-(skip + horizon)) - cash.shift(-skip))
    end = pd.Series(p.index, index=p.index).shift(-(skip + horizon))
    return pd.DataFrame({"y": fwd / (vol * np.sqrt(horizon)), "fwd": fwd, "vol": vol, "end": end})


# ------------------------------------------------------------ walk-forward splits
@dataclass(frozen=True)
class Split:
    refit: pd.Timestamp  # decision day: the model may use what was public at the previous close
    test: pd.DatetimeIndex  # days scored with this model; the first one is ``refit``


def refit_schedule(calendar: pd.DatetimeIndex, first_test=TEST_START, every: int = 21) -> list[Split]:
    """Refit every ``every`` days of ``calendar``, starting on the first day >= ``first_test``.
    The schedule only depends on the calendar's past, so truncating the data keeps it."""
    days = calendar[calendar >= pd.Timestamp(first_test)]
    return [Split(days[i], days[i : i + every]) for i in range(0, len(days), every)]


def trainable(label_end: pd.Series, refit: pd.Timestamp, embargo_bdays: int = 1) -> pd.Series:
    """Boolean mask of samples whose outcome was known ``embargo_bdays`` business days
    before the decision day. Use it for every model; it is the purge of rounds 1-3 stated in
    dates, so it also works for assets with other trading calendars."""
    limit = pd.Timestamp(refit) - pd.offsets.BDay(embargo_bdays)
    return label_end.notna() & (label_end <= limit)


def to_score(pred, train_pred, clip: float = 3.0) -> np.ndarray:
    """Standardise test-period predictions with the mean and spread of the same model's
    predictions on its training window. 0 = "as usual", +1 = one standard deviation more
    bullish than usual."""
    pred, train_pred = np.asarray(pred, float), np.asarray(train_pred, float)
    sd = np.nanstd(train_pred)
    if not np.isfinite(sd) or sd < 1e-12:
        return np.zeros_like(pred)
    return np.clip((pred - np.nanmean(train_pred)) / sd, -clip, clip)


# -------------------------------------------------------------- synthetic panel
def synthetic_panel(
    n_assets: int = 12, start: str = "1998-01-01", end: str = "2014-12-31", seed: int = 0, momentum: float = 0.0
) -> Panel:
    """Random-walk markets with one common factor. ``momentum`` > 0 plants a drift in the
    direction of the past 63-day return, so tests can check that a model finds a real signal
    and finds nothing when there is none."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range(start, end)
    n = len(cal)
    factor = rng.normal(0, 1, n)
    out, meta = {}, {}
    for i in range(n_assets):
        vol = rng.uniform(0.005, 0.02)
        eps = 0.4 * factor + 0.92 * rng.normal(0, 1, n)
        r = np.zeros(n)
        csum = np.zeros(n + 1)
        for t in range(n):
            past = csum[t] - csum[max(0, t - 63)]
            r[t] = vol * (eps[t] + momentum * np.tanh(past / (vol * np.sqrt(63))))
            csum[t + 1] = csum[t] + r[t]
        s = pd.Series(100 * np.exp(np.cumsum(r)), index=cal)
        s[rng.random(n) < 0.01] = np.nan  # different holiday calendars
        if i % 4 == 3:
            s.iloc[: n // 5] = np.nan  # some markets start later
        name = "GOLD" if i == 0 else f"A{i:02d}"
        out[name] = s
        meta[name] = {"ticker": name, "cls": ["metal", "equity", "bond", "fx"][i % 4], "kind": "future", "precious": i == 0,
                      "same_close": i % 2 == 0, "funded": False}
    return Panel(pd.DataFrame(out, index=cal), pd.DataFrame(meta).T)
