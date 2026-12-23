"""Round-4 evaluation: one sizing rule, one set of metrics, and a ledger that counts.

In round 3 every experiment wrote its own evaluation and its own trial count, and the
counts had to be reconciled afterwards. Here there is one way to look at gold's test
period, and looking is recorded:

1. ``register`` writes a configuration, its hypothesis and its success criterion to
   ``reports/round4/prereg.csv``. An agent has a small budget of configurations.
2. ``evaluate_gold`` refuses a configuration that was not registered, computes the same
   metrics for everyone, and appends the result to ``reports/round4/ledger.csv``.

A model supplies a *score*: its forecast for gold relative to its own usual forecast, in
standard deviations (0 = as usual). ``size_position`` turns any score into an unlevered
long/cash position in the same fixed way, so differences between models come from their
forecasts and not from how each of them was traded.
"""
from __future__ import annotations

import csv
import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ..backtest import buy_and_hold, performance, run_backtest, trend_signal, vol_target_weights
from ..evaluation import _moving_block_indices
from .core import AS_OF, DEV_END, PERIODS, TEST_START, Panel, forward_targets

ROOT = Path(__file__).resolve().parent.parent.parent
REPORTS = ROOT / "reports" / "round4"
MAX_CONFIGS_PER_AGENT = 4

# The fixed sizing rule (see reports/round4/PROTOCOL.md for the reasoning).
RISK_BUDGET = 0.10  # annual volatility at a neutral score
SLOPE = 0.5  # a score of -2 closes the position, +2 doubles the risk budget
BAND = 0.10  # trade only when the wanted position moves by more than this
COST_BPS = 2.0

# Currencies a central bank held in a narrow band or a crawl: their spot rates trend by
# decree, and the forward discount that pays for it is missing from the data.
MANAGED = ("CNY", "INR", "TWD", "THB", "SGD", "KRW", "DKK")


# ---------------------------------------------------------------------- market
@dataclass(frozen=True)
class Market:
    close: pd.Series  # GLD adjusted close on its trading days
    rf: pd.Series  # simple cash return of each day


@lru_cache(maxsize=1)
def gold_market() -> Market:
    from ..data import build_dataset

    ds = build_dataset()
    return Market(ds.gld.loc[:AS_OF], ds.rf.loc[:AS_OF])


@lru_cache(maxsize=1)
def extended_market() -> Market:
    """Gold since August 2000 (COMEX futures before GLD): for development, with ``dev_metrics``."""
    from .store import base_store, cash_return, gold_close

    st = base_store()
    return Market(gold_close(st), cash_return(st))


@lru_cache(maxsize=1)
def cash_returns() -> pd.Series:
    """Simple daily T-bill return since 1960, from the yield known the day before (Yahoo ^IRX)."""
    from ..data import load_yahoo

    y = load_yahoo("1960-01-01", tickers={"IRX": "^IRX"}, cache_dir=ROOT / "data" / "r4" / "cash")["IRX"].dropna()
    return (y.loc[:AS_OF] / 100 / 252).shift(1).fillna(0.0).clip(lower=0.0)


def sizing_vol(close: pd.Series, lam: float = 0.94) -> pd.Series:
    """Annualised RiskMetrics volatility from returns up to and including each day."""
    r2 = close.pct_change().fillna(0.0) ** 2
    vol = np.sqrt(r2.ewm(alpha=1 - lam, adjust=False).mean() * PERIODS)
    vol.iloc[:63] = np.nan
    return vol


# ---------------------------------------------------------------------- sizing
def size_position(
    score: pd.Series,
    vol: pd.Series,
    target: float = RISK_BUDGET,
    slope: float = SLOPE,
    cap: float = 1.0,
    band: float = BAND,
    floor: float = 0.0,
) -> pd.Series:
    """Exposure to gold decided at each close.

    ``target / vol`` is the neutral position; the score scales it linearly between zero
    (score <= -2) and double (score >= +2); the result is capped at ``cap`` (1 = unlevered).
    A position is kept until the wanted one differs by more than ``band``, except that a
    wanted position of zero is always taken. ``floor`` = -1 allows shorts."""
    pos = _positions(score.to_numpy(float), vol.reindex(score.index).to_numpy(float), target, slope, cap, band, floor)
    return pd.Series(pos, index=score.index)


def _positions(score: np.ndarray, vol: np.ndarray, target=RISK_BUDGET, slope=SLOPE, cap=1.0, band=BAND, floor=0.0) -> np.ndarray:
    tilt = np.clip(1.0 + slope * score, 0.0 if floor >= 0 else -1.0, 2.0)
    want = np.clip(target / vol * tilt, floor, cap)
    out, held = [], float("nan")
    for w in want.tolist():
        if w == w and (held != held or abs(w - held) > band or (w == 0.0 and held != 0.0)):  # x != x: x is NaN
            held = w
        out.append(held)
    return np.array(out)


# ------------------------------------------------------------------ statistics
def stationary_indices(n: int, mean_block: float, rng) -> np.ndarray:
    """Vectorised Politis-Romano stationary bootstrap indices (wrap-around)."""
    new = rng.random(n) < 1.0 / mean_block
    new[0] = True
    pos = np.arange(n)
    last = np.maximum.accumulate(np.where(new, pos, 0))
    return (rng.integers(n, size=n)[last] + pos - last) % n


def _sr(x: np.ndarray) -> float:
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(PERIODS)) if sd > 0 else np.nan


def sharpe_diff(a: pd.Series, b: pd.Series, n_boot: int = 2000, mean_block: float = 21, seed: int = 0) -> dict:
    """Paired stationary bootstrap of Sharpe(a) - Sharpe(b) on their common days."""
    df = pd.concat({"a": a, "b": b}, axis=1).dropna()
    x, y = df["a"].to_numpy(), df["b"].to_numpy()
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for i in range(n_boot):
        j = stationary_indices(len(x), mean_block, rng)
        d[i] = _sr(x[j]) - _sr(y[j])
    return {"diff": _sr(x) - _sr(y), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
            "p": float((d <= 0).mean())}


def rank_ic(score: pd.Series, y: pd.Series, block: int, n_boot: int = 1000, seed: int = 0) -> dict:
    """Spearman correlation of a score with the realised outcome, with a moving-block
    bootstrap interval (labels overlap) and a one-sided p-value for IC > 0."""
    df = pd.concat({"s": score, "y": y}, axis=1).dropna()
    n = len(df)
    if n < 4 * block:
        return {"ic": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan, "n": n}
    a, b = (stats.rankdata(df[c]) for c in ("s", "y"))
    rng = np.random.default_rng(seed)
    k = int(np.ceil(n / block))
    draws = np.empty(n_boot)
    for i in range(n_boot):
        j = (rng.integers(0, n - block + 1, size=k)[:, None] + np.arange(block)).ravel()[:n]
        draws[i] = np.corrcoef(a[j], b[j])[0, 1]
    return {"ic": float(np.corrcoef(a, b)[0, 1]), "lo": float(np.nanpercentile(draws, 2.5)),
            "hi": float(np.nanpercentile(draws, 97.5)), "p": float((draws <= 0).mean()), "n": n}


def auc(score: np.ndarray, label: np.ndarray) -> float:
    n1 = label.sum()
    n0 = len(label) - n1
    return float((stats.rankdata(score)[label > 0].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def auc_interval(score: pd.Series, label: pd.Series, block: int = 21, n_boot: int = 1000, seed: int = 0) -> dict:
    """AUC with the moving-block interval of ``evaluation.block_bootstrap_auc`` (same draws, faster)."""
    df = pd.concat({"s": score, "y": label}, axis=1).dropna()
    a, y = df["s"].to_numpy(), df["y"].to_numpy()
    rng = np.random.default_rng(seed)
    draws = [auc(a[j], y[j]) for j in (_moving_block_indices(len(df), block, rng) for _ in range(n_boot))]
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return {"auc": auc(a, y), "lo": float(lo), "hi": float(hi)}


def rotation_test(score: pd.Series, close: pd.Series, rf: pd.Series, vol: pd.Series, n: int = 300,
                  min_shift: int = 252, seed: int = 0) -> dict:
    """Timing test: rotate the score in time. Rotations keep its distribution, persistence
    and turnover but destroy its alignment with returns. ``p`` is the share of copies, the
    real one included, whose Sharpe ratio is at least as high as the real one's."""
    vals, v_ = score.to_numpy(float), vol.reindex(score.index).to_numpy(float)
    over_cash = (close.pct_change() - rf).reindex(score.index).fillna(0.0).to_numpy()[1:]

    def run(v):  # the same arithmetic as run_backtest, without the pandas overhead
        held = _positions(v, v_)[:-1]
        turnover = np.abs(np.diff(held, prepend=0.0))
        return _sr(held * over_cash - turnover * COST_BPS / 1e4)

    real = run(vals)
    if len(vals) <= 2 * min_shift + 1:
        return {"sharpe": real, "null_mean": np.nan, "p": np.nan}
    rng = np.random.default_rng(seed)
    null = np.array([run(np.roll(vals, s)) for s in rng.integers(min_shift, len(vals) - min_shift, size=n)])
    return {"sharpe": real, "null_mean": float(null.mean()), "p": float((1 + (null >= real).sum()) / (n + 1))}


# ---------------------------------------------------------------- score metrics
def score_metrics(score: pd.Series, horizon: int, market: Market, start=TEST_START, end=AS_OF, rotations: int = 300,
                  vol: pd.Series | None = None) -> dict:
    """All metrics of a gold score between two dates. Missing days are treated as neutral
    and counted in ``coverage``. ``vol`` (annualised) replaces the standard EWMA volatility
    in the sizing rule of the model and of the neutral strategy."""
    days = market.close.index[(market.close.index >= pd.Timestamp(start)) & (market.close.index <= pd.Timestamp(end))]
    s = score.reindex(days)
    coverage = float(s.notna().mean())
    s = s.fillna(0.0).clip(-3, 3)
    close, rf = market.close.loc[: days[-1]], market.rf.loc[: days[-1]]
    ret = close.pct_change()
    vol = sizing_vol(close) if vol is None else vol.reindex(close.index).fillna(sizing_vol(close))

    out = {"start": str(days[0].date()), "end": str(days[-1].date()), "n": len(days), "coverage": coverage, "horizon": horizon}
    for h in sorted({horizon, 10, 21}):
        y = forward_targets(close, h, rf)["y"].reindex(days)
        out[f"ic_{h}"] = rank_ic(s, y, block=3 * h)  # labels overlap for h days: shorter blocks are too optimistic
        if h == 10:
            out["auc_10"] = auc_interval(s, (y > 0).astype(float).where(y.notna()), block=3 * h)

    def bt(pos):
        return run_backtest(pos.reindex(days), ret, rf, COST_BPS).loc[days[1] :]

    runs = {
        "model": bt(size_position(s, vol)),
        "model long/short": bt(size_position(s, vol, floor=-1.0)),
        "neutral": bt(size_position(s * 0.0, vol)),
        "trend + vol target": bt(trend_signal(close).reindex(days) * vol_target_weights(ret).reindex(days)),
        "buy & hold": buy_and_hold(ret, rf).loc[days[1] :],
    }
    keep = ("cagr", "vol", "sharpe", "sortino", "max_drawdown", "calmar", "exposure", "turnover_per_year")
    out["performance"] = {k: {m: float(v) for m, v in performance(b).items() if m in keep} for k, b in runs.items()}
    for ref in ("neutral", "trend + vol target", "buy & hold"):
        out[f"vs {ref}"] = sharpe_diff(runs["model"]["excess"], runs[ref]["excess"])
    if rotations:
        out["timing"] = rotation_test(s, close, rf, vol, rotations)
    out["_backtests"] = runs
    return out


# ------------------------------------------------------- registration and ledger
def _hash(obj) -> str:
    return hashlib.sha256(obj.encode() if isinstance(obj, str) else obj).hexdigest()[:12]


def _score_hash(score: pd.Series, names: bool = False) -> str:
    """Hash of the test-period values. ``names=True`` also hashes the names of the series and
    of its index, as the first ledger rows (macro family) did; a score read back from disk then
    looked like a new one."""
    s = score.loc[(score.index >= TEST_START) & (score.index <= AS_OF)].round(6)
    return _hash(s.to_csv() if names else (s + 0.0).rename("score").rename_axis("date").to_csv())


@contextmanager
def _locked(path: Path, mode: str):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode, newline="") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield fh


def _append(path: Path, row: dict) -> None:
    with _locked(path, "a+") as fh:
        fh.seek(0)
        header = next(csv.reader(fh), None)
        fh.seek(0, 2)
        w = csv.DictWriter(fh, fieldnames=header or list(row), extrasaction="raise")
        if header is None:
            w.writeheader()
        w.writerow(row)


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else pd.DataFrame()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def register(agent: str, name: str, horizon: int, params: dict, hypothesis: str, success: str, role: str = "secondary",
             reports: Path = REPORTS) -> None:
    """Write a configuration down before its test result exists. ``role``: "primary" (one
    per agent: the score that enters the final ensemble) or "secondary"."""
    if role not in ("primary", "secondary"):
        raise ValueError("role must be 'primary' or 'secondary'")
    path = reports / "prereg.csv"
    old = _read(path)
    mine = old[old["agent"] == agent] if len(old) else old
    if len(mine):
        if name in set(mine["name"]):
            raise ValueError(f"{agent}/{name} is already registered; configurations cannot be edited afterwards")
        if len(mine) >= MAX_CONFIGS_PER_AGENT:
            raise ValueError(f"{agent} has used its budget of {MAX_CONFIGS_PER_AGENT} configurations")
        if role == "primary" and (mine["role"] == "primary").any():
            raise ValueError(f"{agent} already has a primary configuration")
    _append(path, {"time": _now(), "agent": agent, "name": name, "role": role, "horizon": horizon,
                   "params": json.dumps(params, sort_keys=True, default=str), "hypothesis": hypothesis, "success": success})


def evaluate_gold(score: pd.Series, agent: str, name: str, bugfix: str | None = None, market: Market | None = None,
                  reports: Path = REPORTS, vol: pd.Series | None = None) -> dict:
    """Evaluate a registered score on gold's test period and record it.

    Evaluating the same numbers again is free. New numbers under an old name need
    ``bugfix`` = what was wrong; they are recorded as a further trial."""
    pre = _read(reports / "prereg.csv")
    row = pre[(pre["agent"] == agent) & (pre["name"] == name)] if len(pre) else pre
    if not len(row):
        raise PermissionError(f"{agent}/{name} is not registered: call register(...) before looking at test results")
    horizon, role = int(row["horizon"].iloc[0]), row["role"].iloc[0]
    digest, old_style = (_score_hash(score, n) if vol is None else _hash(_score_hash(score, n) + _score_hash(vol, n)) for n in (False, True))
    ledger = _read(reports / "ledger.csv")
    seen = ledger[(ledger["agent"] == agent) & (ledger["name"] == name)] if len(ledger) else ledger
    known = len(seen) > 0 and bool({digest, old_style} & set(seen["score_hash"]))
    if len(seen) and not known and not bugfix:
        raise PermissionError(f"{agent}/{name} was already evaluated with other numbers; pass bugfix='what was wrong'")
    m = score_metrics(score, horizon, market or gold_market(), vol=vol)
    if not known:
        p = m["performance"]
        ic = m[f"ic_{horizon}"]
        _append(reports / "ledger.csv", {
            "time": _now(), "agent": agent, "name": name, "role": role, "horizon": horizon, "score_hash": digest,
            "bugfix": bugfix or "", "coverage": round(m["coverage"], 4), "n": m["n"],
            "ic": round(ic["ic"], 4), "ic_lo": round(ic["lo"], 4), "ic_hi": round(ic["hi"], 4), "ic_p": round(ic["p"], 4),
            "auc_10": round(m["auc_10"]["auc"], 4), "auc_lo": round(m["auc_10"]["lo"], 4), "auc_hi": round(m["auc_10"]["hi"], 4),
            "sharpe": round(p["model"]["sharpe"], 4), "sharpe_long_short": round(p["model long/short"]["sharpe"], 4),
            "sharpe_neutral": round(p["neutral"]["sharpe"], 4), "sharpe_trend_vt": round(p["trend + vol target"]["sharpe"], 4),
            "sharpe_bh": round(p["buy & hold"]["sharpe"], 4),
            "gain_vs_neutral": round(m["vs neutral"]["diff"], 4), "gain_lo": round(m["vs neutral"]["lo"], 4),
            "gain_hi": round(m["vs neutral"]["hi"], 4), "gain_p": round(m["vs neutral"]["p"], 4),
            "timing_p": round(m["timing"]["p"], 4) if "timing" in m else "",
            "cagr": round(p["model"]["cagr"], 4), "max_drawdown": round(p["model"]["max_drawdown"], 4),
            "exposure": round(p["model"]["exposure"], 4), "turnover": round(p["model"]["turnover_per_year"], 3),
        })
    return m


def save_score(score: pd.Series, agent: str, name: str, meta: dict | None = None) -> Path:
    """Store a score where the ensemble and the audit expect it."""
    d = ROOT / "reports" / "cache" / "r4" / "scores"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{agent}__{name}.csv"
    score.rename("score").to_csv(path, index_label="date")
    (d / f"{agent}__{name}.json").write_text(json.dumps(meta or {}, indent=1, default=str))
    return path


def load_score(agent: str, name: str) -> pd.Series:
    path = ROOT / "reports" / "cache" / "r4" / "scores" / f"{agent}__{name}.csv"
    return pd.read_csv(path, parse_dates=["date"], index_col="date")["score"].astype("float64")


# ------------------------------------------------------------------ panel skill
def skill_markets(panel: Panel, precious: bool = False) -> list[str]:
    """Markets on which a forecast counts as skill: things that could be bought at the price
    in the data. Not among them: volatility indices (nobody can hold them, and they revert to
    their mean by construction), mutual funds (stale prices) and managed currencies."""
    m = panel.meta
    keep = (m["precious"].astype(bool) == precious) & (m["cls"] != "vol") & (m["kind"] != "fund") & ~m.index.isin(MANAGED)
    return m.index[keep].tolist()


def _panel_hash(scores: pd.DataFrame) -> str:
    x = scores.sort_index().sort_index(axis=1).rename_axis(index="date", columns=None)
    return _hash((x.loc[(x.index >= TEST_START) & (x.index <= AS_OF)].dropna(how="all").round(6) + 0.0).to_csv())


def evaluate_panel(scores: pd.DataFrame, panel: Panel, horizon: int, start=TEST_START, end=AS_OF, precious: bool = False,
                   skip: int = 1, n_boot: int = 4000, seed: int = 0, agent: str | None = None, name: str | None = None,
                   synthetic: bool = False, reports: Path = REPORTS, bugfix: str | None = None, version: int = 2) -> dict:
    """Skill of a model across many markets: the high-power test gold alone cannot give.

    In the development period (``end`` <= DEV_END) it is free to use. Any later period is a
    test: pass the ``agent`` and ``name`` of a registered configuration, and the result is
    appended to ``panel_ledger.csv``. It uses the registered horizon, and at least nine out of
    ten markets and trading days must have a score. The same scores can be evaluated again for free, other
    scores under the same name need ``bugfix`` = what was wrong. (``synthetic=True`` is for
    made-up data in tests.)

    ``scores`` is date x asset, each asset on its own trading days. Only ``skill_markets``
    count, and precious metals and miners only with ``precious=True``, which is refused in the
    test period because it would show gold. Returns are measured from one day after the score
    (``skip``) because these markets close at different times, and over T-bills for markets
    that have to be paid for, so that earning interest does not pass for skill.

    * ``mean_ic``: Spearman IC averaged over assets; interval from resampling blocks of
      *dates*, so correlation between assets is respected.
    * ``timing_sharpe``: Sharpe ratio, before costs, of holding clip(score, -2, 2) units of
      risk in every asset each day. Scores are centred on each model's usual forecast, so
      this rewards timing, not a permanent long position.

    Skill needs both: ranks over a fixed period favour reversal scores a little even when
    nothing can be predicted, and the timing Sharpe ratio does not have that bias. ``ic_lo_4``
    and ``sharpe_lo_4`` are the lower ends of 98.75% intervals, for four models tested at once.

    ``version=1`` is the measure used before the audit of 23 December 2026 (total returns, all
    markets but volatility indices, shorter blocks). It is kept so that development runs stay
    comparable, and is refused in the test period."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    is_test = end > DEV_END and not synthetic
    if is_test:
        pre = _read(reports / "prereg.csv")
        mine = pre[(pre["agent"] == agent) & (pre["name"] == name)] if len(pre) else pre
        if not len(mine):
            raise PermissionError("this period is a test: register the configuration, then pass agent= and name=")
        if skip != 1 or horizon != int(mine["horizon"].iloc[-1]):
            raise PermissionError(f"the test uses skip=1 and the registered horizon of {int(mine['horizon'].iloc[-1])} days")
        whole = (start, end) == (pd.Timestamp(TEST_START), pd.Timestamp(AS_OF))
        if precious or version != 2 or (reports == REPORTS and not whole):
            raise PermissionError("the test is one fixed measure: all non-precious skill markets, the whole test period")
        log = _read(reports / "panel_ledger.csv")
        seen = log[(log["agent"] == agent) & (log["name"] == name)] if len(log) else log
        digest = _panel_hash(scores)
        known = len(seen) > 0 and digest in set(seen["score_hash"])
        if len(seen) and not known and not bugfix:
            raise PermissionError(f"{agent}/{name} was already evaluated with other numbers; pass bugfix='what was wrong'")
    m = panel.meta
    if version == 1:
        allowed = m.index[(m["precious"].astype(bool) == precious) & (m["cls"] != "vol")].tolist()
    else:
        allowed = skill_markets(panel, precious)
    contrib, pnl, rows = {}, {}, {}
    for a in [c for c in scores.columns if c in set(allowed)]:
        close = panel.series(a).loc[:end]
        s = scores[a].reindex(close.index).loc[start:end]
        if s.notna().sum() < 252:
            continue
        cash = None
        if version != 1 and bool(m.at[a, "funded"]):
            rf = cash_returns()
            cash = rf.reindex(rf.index.union(close.index)).ffill().reindex(close.index).fillna(0.0)
        t = forward_targets(close, horizon, cash, skip=skip).reindex(s.index)
        d = pd.concat({"s": s, "y": t["y"]}, axis=1).dropna()
        if len(d) < 252 or d["s"].nunique() < 2:
            continue
        z = [(r - r.mean()) / r.std() for r in (d["s"].rank(), d["y"].rank())]
        contrib[a] = z[0] * z[1]
        daily = np.log(close).diff() if cash is None else np.log(close).diff() - np.log1p(cash)
        pnl[a] = s.clip(-2, 2) * daily.shift(-(skip + 1)).reindex(s.index) / t["vol"]
        rows[a] = {"cls": m.at[a, "cls"], "ic": float(contrib[a].mean()), "n": len(d), "sharpe": _sr(pnl[a].dropna().to_numpy())}
    if not rows:
        raise ValueError("no asset has enough scores in this period")
    eligible = [a for a in allowed if panel.series(a).loc[start:end].shape[0] >= 2 * 252]
    missing = sorted(set(eligible) - set(rows))
    if is_test and len(missing) > 0.1 * len(eligible):
        raise ValueError(f"scores are missing for {len(missing)} of {len(eligible)} markets: {missing}")
    possible = sum(panel.series(a).loc[start:end].shape[0] - horizon - skip for a in eligible)
    scored = sum(rows[a]["n"] for a in eligible if a in rows)
    if is_test and scored < 0.9 * possible:
        raise ValueError(f"scores cover only {scored / possible:.0%} of the markets' trading days")
    table = pd.DataFrame(rows).T
    c = pd.DataFrame(contrib).sort_index()
    total, count = c.sum(axis=1).to_numpy(), c.notna().sum(axis=1).to_numpy()
    book = pd.DataFrame(pnl).sort_index().mean(axis=1).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    ics, srs = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        j = stationary_indices(len(total), max(21, horizon if version == 1 else 3 * horizon), rng)
        ics[i] = total[j].sum() / count[j].sum()
        srs[i] = _sr(book[stationary_indices(len(book), 21, rng)])
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))  # noqa: E731
    out = {
        "start": str(c.index[0].date()), "end": str(c.index[-1].date()), "horizon": horizon, "n_assets": len(rows),
        "n_eligible": len(eligible), "n_obs": int(count.sum()), "mean_ic": float(total.sum() / count.sum()), "ic_ci": q(ics),
        "ic_p": float((ics <= 0).mean()), "ic_lo_4": float(np.percentile(ics, 0.625)),
        "share_positive_ic": float((table["ic"].astype(float) > 0).mean()),
        "timing_sharpe": _sr(book), "sharpe_ci": q(srs), "sharpe_p": float((srs <= 0).mean()),
        "sharpe_lo_4": float(np.percentile(srs, 0.625)), "by_asset": table,
    }
    if is_test and not known:
        flat = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items() if not isinstance(v, (tuple, pd.DataFrame))}
        _append(reports / "panel_ledger.csv", {
            "time": _now(), "agent": agent, "name": name, "score_hash": digest, "bugfix": bugfix or "", **flat,
            "ic_lo": round(out["ic_ci"][0], 4), "ic_hi": round(out["ic_ci"][1], 4),
            "sharpe_lo": round(out["sharpe_ci"][0], 4), "sharpe_hi": round(out["sharpe_ci"][1], 4)})
    return out


# --------------------------------------------------------------------- printing
def describe(m: dict) -> str:
    """Compact text version of ``evaluate_gold``'s result."""
    h = m["horizon"]
    ic, au = m[f"ic_{h}"], m["auc_10"]
    lines = [
        f"{m['start']} to {m['end']} ({m['n']} days, coverage {m['coverage']:.1%})",
        f"IC({h}d) {ic['ic']:+.3f} [{ic['lo']:+.3f}, {ic['hi']:+.3f}] p={ic['p']:.3f} | AUC(10d) {au['auc']:.3f} [{au['lo']:.3f}, {au['hi']:.3f}]",
    ]
    for k, p in m["performance"].items():
        lines.append(f"{k:20s} Sharpe {p['sharpe']:.2f}  CAGR {p['cagr']:.1%}  vol {p['vol']:.1%}  maxDD {p['max_drawdown']:.1%}  "
                     f"exposure {p['exposure']:.0%}  turnover {p['turnover_per_year']:.1f}")
    for ref in ("neutral", "trend + vol target", "buy & hold"):
        d = m[f"vs {ref}"]
        lines.append(f"Sharpe gain vs {ref}: {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] p={d['p']:.3f}")
    if "timing" in m:
        lines.append(f"timing test (rotated scores): p={m['timing']['p']:.3f}")
    return "\n".join(lines)


def describe_panel(r: dict) -> str:
    return (f"{r['start']} to {r['end']}, {r['n_assets']} markets, {r['n_obs']:,} asset-days, {r['horizon']}-day horizon: "
            f"mean IC {r['mean_ic']:+.4f} [{r['ic_ci'][0]:+.4f}, {r['ic_ci'][1]:+.4f}] p={r['ic_p']:.3f}, "
            f"{r['share_positive_ic']:.0%} of markets positive; timing Sharpe {r['timing_sharpe']:.2f} "
            f"[{r['sharpe_ci'][0]:.2f}, {r['sharpe_ci'][1]:.2f}]")


def dev_metrics(score: pd.Series, horizon: int, market: Market, start=None) -> dict:
    """Metrics before the test period. Free to use while developing; nothing is recorded."""
    first = score.dropna().index[0] if start is None else pd.Timestamp(start)
    return score_metrics(score, horizon, market, start=first, end=DEV_END, rotations=0)
