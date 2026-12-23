"""Red-team audit of round 4: data layer, harness arithmetic, size of the tests, and the registered models.

Re-runs the checks behind reports/round4/r4_audit.md and writes reports/round4/r4_audit.json.
Only random scores, the three public strategies (neutral, champion, buy and hold) and configurations
that already stand in the ledger meet returns of the test period. Signals made from real prices or yields
are used before 28 November 2008, or on prices made unpredictable by random signs.

    python scripts/r4_audit.py                    # about 4 minutes
    python scripts/r4_audit.py --scale 8          # replicate counts of the report (about 40 minutes)
    python scripts/r4_audit.py --only dsr,targets # some checks; results are merged into the .json
    python scripts/r4_audit.py --only model_leaks # evaluated models under wrong futures (4 minutes; needs the saved scores)
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import time
import warnings
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries import holiday as hol
from scipy import stats
from scipy.signal import lfilter
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gold_quant.evaluation import _moving_block_indices, deflated_sharpe  # noqa: E402
from gold_quant.r4 import harness as H  # noqa: E402
from gold_quant.r4.core import (AS_OF, DEV_END, TEST_START, Panel, RawStore, ewma_vol, forward_targets,  # noqa: E402
                                refit_schedule, trainable)

OUT = ROOT / "reports" / "round4" / "r4_audit.json"
YEAR = np.sqrt(252)
MANAGED_FX = ["CNY", "INR", "TWD", "THB", "SGD", "KRW", "DKK"]


# ------------------------------------------------------------------ calendar
class _Holidays(hol.AbstractHolidayCalendar):
    rules = [
        hol.Holiday("New Year", month=1, day=1, observance=hol.sunday_to_monday), hol.USMartinLutherKingJr, hol.USPresidentsDay,
        hol.GoodFriday, hol.USMemorialDay,
        hol.Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=hol.nearest_workday),
        hol.Holiday("Independence Day", month=7, day=4, observance=hol.nearest_workday), hol.USLaborDay, hol.USThanksgivingDay,
        hol.Holiday("Christmas", month=12, day=25, observance=hol.nearest_workday)]


SPECIAL_CLOSINGS = pd.to_datetime([
    "2001-09-11", "2001-09-12", "2001-09-13", "2001-09-14", "2004-06-11", "2007-01-02", "2012-10-29", "2012-10-30",
    "2018-12-05", "2025-01-09"])


def nyse_days(a, b) -> pd.DatetimeIndex:
    """Trading days of the New York Stock Exchange from its holiday rules (2000 onwards)."""
    return pd.bdate_range(a, b).difference(_Holidays().holidays(a, b)).difference(SPECIAL_CLOSINGS)


def check_calendar(scale: float) -> dict:
    from gold_quant.r4.store import base_store

    gold = base_store()["gold"]
    out = {}
    for name, a, b in (("GLD", "2004-11-18", AS_OF), ("GC=F", "2000-08-30", "2004-11-17")):
        have, want = gold.loc[a:b].index, nyse_days(a, b)
        out[name] = {"days": len(have), "missing": [str(d.date()) for d in want.difference(have)],
                     "extra": [str(d.date()) for d in have.difference(want)]}
    arch = pd.read_csv(ROOT / "data" / "r4" / "gld_trust.csv", parse_dates=[0], index_col=0)["close"]
    j = pd.concat({"y": gold["close"], "a": arch}, axis=1).dropna()
    off = (np.log(j["y"] / j["a"])).abs()
    test = off.loc[TEST_START:]
    out["archive_vs_yahoo"] = {"test_days": len(test), "over_0.2pct": {str(d.date()): round(float(v), 4) for d, v in test[test > 0.002].items()}}
    r, q = np.log(j["y"]).diff(), np.log(j["a"]).diff()
    w = slice("2004-11-22", "2005-02-15")
    out["archive_close_one_day_early"] = {"corr_same_day": float(r.loc[w].corr(q.loc[w])),
                                          "corr_with_next_day": float(r.shift(-1).loc[w].corr(q.loc[w])),
                                          "corr_same_day_2006_on": float(r.loc["2006":].corr(q.loc["2006":]))}
    return out


# --------------------------------------------------------------- availability
# First publication of a reference month, found by search in the statistics agencies' own releases (see the report).
ACTUAL_RELEASES = [
    ("mac_cpi", "2005-01-01", "2005-02-23", "CPI"), ("mac_cpi", "2005-02-01", "2005-03-23", "CPI"),
    ("mac_cpi", "2007-01-01", "2007-02-21", "CPI"), ("mac_cpi", "2014-06-01", "2014-07-22", "CPI"),
    ("mac_cpi", "2014-09-01", "2014-10-22", "CPI"), ("mac_cpi", "2015-01-01", "2015-02-26", "CPI"),
    ("mac_cpi", "2015-02-01", "2015-03-24", "CPI"), ("mac_cpi", "2015-04-01", "2015-05-22", "CPI"),
    ("mac_cpi", "2004-01-01", "2004-03-18", "PPI"), ("mac_cpi", "2004-02-01", "2004-04-01", "PPI"),
    ("mac_cpi", "2004-03-01", "2004-04-22", "PPI"), ("mac_cpi", "2008-01-01", "2008-02-26", "PPI"),
    ("mac_cpi", "2010-03-01", "2010-04-22", "PPI"),
    ("mac_deficit", "2019-09-01", "2019-10-25", "MTS"), ("mac_deficit", "2021-09-01", "2021-10-22", "MTS"),
    ("mac_deficit", "2022-09-01", "2022-10-21", "MTS"),
]


def early_releases() -> pd.DataFrame:
    """Rows usable at one or more closes before the day their number was published."""
    from gold_quant.r4.macro import release_dates

    rows = []
    for table, ref, actual, what in ACTUAL_RELEASES:
        rule = release_dates(table, pd.DatetimeIndex([ref]))[0]
        early = nyse_days(rule, pd.Timestamp(actual) - pd.Timedelta(days=1)) if rule < pd.Timestamp(actual) else []
        rows.append({"series": what, "month": ref[:7], "published": actual, "rule": str(rule.date()), "closes_too_early": len(early)})
    df = pd.DataFrame(rows)
    return df[df["closes_too_early"] > 0].reset_index(drop=True)


def inversions(available: pd.Series) -> list[str]:
    """Reference dates that become usable before an older row does. Any statistic of the last k
    rows then shows a number that was still held back."""
    return [str(d.date()) for d in available.index[(available.cummax() > available).to_numpy()]]


def check_availability(scale: float) -> dict:
    from gold_quant.r4 import store as st

    store = st.raw_store()
    inv = {k: inversions(t.available) for k, t in store.tables.items()}
    cot = store.tables["gld_cot_gold"]
    a, first = cot.available, pd.Timestamp("2008-12-04")
    ahead = pd.Series(False, index=store.calendar)
    for d in a.index[(a.cummax() > a).to_numpy()]:
        ahead |= (store.calendar >= a[d]) & (store.calendar < a.loc[:d].max())
    weekday = cot.data.loc["2026-11-01":].index
    return {"tables": len(inv), "tables_with_inversions": {k: v for k, v in inv.items() if v},
            "cot_days_ahead_in_test": [str(d.date()) for d in ahead.index[ahead & (ahead.index >= first)]],
            "cot_reports_since_nov_2026": [f"{d.date()} {d.day_name()[:3]}" for d in weekday],
            "early_releases": early_releases().to_dict("records")}


# ----------------------------------------------------------------- corruption
def corrupt(store: RawStore, cutoff, seed: int = 0) -> RawStore:
    """Replace every raw value that becomes public after ``cutoff`` by a wrong one (lognormal
    noise of 100%, or three standard deviations for series that can be negative)."""
    rng, out = np.random.default_rng(seed), {}
    for name, t in store.tables.items():
        late, d = (t.available > pd.Timestamp(cutoff)).to_numpy(), t.data.copy()
        for c in d.columns.difference(["is_gld"]):
            x = d[c].to_numpy(float).copy()
            v = x[late]
            x[late] = v * np.exp(rng.normal(size=len(v))) if np.nanmin(x) > 0 else v + 3 * np.nanstd(x) * rng.normal(size=len(v))
            d[c] = x
        out[name] = replace(t, data=d)
    return RawStore(store.calendar, out)


def moved(full: pd.DataFrame, new: pd.DataFrame, cutoff) -> dict[str, str]:
    """Columns that changed up to ``cutoff`` and the first day on which they did."""
    a, b = full.loc[:cutoff], new.loc[:cutoff]
    bad = ~np.isclose(a.to_numpy(float), b.to_numpy(float), rtol=1e-8, atol=1e-10, equal_nan=True)
    return {full.columns[j]: str(a.index[np.argmax(bad[:, j])].date()) for j in np.flatnonzero(bad.any(0))}


AWKWARD = ["2013-11-20", "2004-11-18", "2020-03-16", "2025-11-20", "2008-12-04", "2004-11-17", "2012-10-31", "2019-02-01",
           "2023-03-22", "2006-07-05", "2010-04-05", "2015-03-31", "2018-12-06", "2020-12-31", "2026-12-18", "2001-09-17",
           "2003-01-02", "2007-07-05", "2009-01-02", "2022-06-21", "2026-07-06", "2016-11-25", "2011-08-09", "2005-01-03"]


def check_corruption(scale: float) -> dict:
    from gold_quant.r4 import store as st

    store, mods = st.raw_store(), st.available_modules()
    build = {m: importlib.import_module(f"gold_quant.r4.{m}").build for m in mods}
    full = {m: f(store) for m, f in build.items()}
    saved = pd.read_pickle(st.CACHE / "features.pkl")
    fresh = pd.concat(full.values(), axis=1)[saved.columns].replace([np.inf, -np.inf], np.nan)
    stale = moved(saved, fresh, AS_OF)
    cuts = [pd.Timestamp(c) for c in AWKWARD[: max(4, int(4 * scale))]]
    leaks, power = {}, {m: 0 for m in mods}
    for i, c in enumerate(cuts):
        wrong = corrupt(store, c, i)
        for m, f in build.items():
            new = f(wrong)
            hit = moved(full[m], new, c)
            if hit:
                leaks[f"{c.date()} {m}"] = hit
            power[m] = max(power[m], len(moved(full[m].loc[c:].iloc[1:], new.loc[c:].iloc[1:], AS_OF)))
    return {"cutoffs": [str(c.date()) for c in cuts], "features": int(fresh.shape[1]), "leaks": leaks,
            "columns_moved_after_cutoff": power, "features_pkl_differs_from_rebuild": stale}


# ------------------------------------------------------- independent backtest
def loop_vol(px: list[float], lam: float = 0.94) -> list[float]:
    """Annualised RiskMetrics volatility known at each close, from the 64th price on."""
    out, v = [], 0.0
    for i, p in enumerate(px):
        r = 0.0 if i == 0 else p / px[i - 1] - 1
        v = r * r if i == 0 else lam * v + (1 - lam) * r * r
        out.append(math.sqrt(252 * v) if i >= 63 else float("nan"))
    return out


def scored_rule(score: pd.Series, floor: float = 0.0):
    """Protocol section 4 in words: 10% / vol x (1 + 0.5 x score), between ``floor`` and 1, changed
    only when it moves by more than 0.10 (a wanted zero is always taken). No score = neutral."""
    s_ = score.to_dict()

    def rule(day, i, px, vol, held):
        s = s_.get(day, float("nan"))
        s = 0.0 if s != s else max(-3.0, min(3.0, s))
        tilt = max(0.0 if floor >= 0 else -1.0, min(2.0, 1 + 0.5 * s))
        want = max(floor, min(1.0, 0.10 / vol * tilt))
        if held is None or (want == 0.0 and held != 0.0) or abs(want - held) > 0.10:
            return want
        return held

    return rule


def champion_rule(day, i, px, vol, held):
    """200-day trend filter with a 15% volatility target, unlevered."""
    return min(1.0, 0.15 / vol) if px[i] > sum(px[i - 199 : i + 1]) / 200 else 0.0


def hold_rule(day, i, px, vol, held):
    return 1.0


def loop_backtest(close: pd.Series, rf: pd.Series, rule, start, end, bps: float = 2.0, equity: float = 1e6, delay: int = 0,
                  drift: bool = False) -> pd.Series:
    """Equity curve in dollars, one day after the other: the weight decided at a close earns the
    next day's return, cash earns T-bills, turnover costs 2 bp. ``delay`` executes a decision that many
    closes later; ``drift`` lets the weight move with the price between trades (the harness resets it daily, free)."""
    px, cash, days = [float(x) for x in close], [float(x) for x in rf], list(close.index)
    vol = loop_vol(px)
    held, cost, out = None, 0.0, {}
    for i, day in enumerate(days):
        if day < pd.Timestamp(start) or day > pd.Timestamp(end):
            continue
        if held is not None:
            r = px[i] / px[i - 1] - 1
            growth = 1 + held * r + (1 - held) * cash[i]
            equity *= growth - cost
            out[day] = equity
            held = held * (1 + r) / growth if drift else held
        want = rule(days[i - delay], i - delay, px, vol[i - delay], held)
        cost = abs(want - (held or 0.0)) * bps / 1e4
        held = want
    return pd.Series(out)


def loop_stats(eq: pd.Series, rf: pd.Series, start_equity: float = 1e6) -> dict:
    """Annual Sharpe ratio over cash and worst drawdown of an equity curve."""
    e = [start_equity, *eq]
    x = [e[i + 1] / e[i] - 1 - float(rf[d]) for i, d in enumerate(eq.index)]
    m = sum(x) / len(x)
    sd = math.sqrt(sum((a - m) ** 2 for a in x) / (len(x) - 1))
    peak, dd = 0.0, 0.0
    for v in e[1:]:
        peak = max(peak, v)
        dd = min(dd, v / peak - 1)
    return {"sharpe": m / sd * math.sqrt(252), "max_drawdown": dd}


def compare_backtests(market: H.Market, score: pd.Series, start, end) -> dict:
    """Largest gap in dollars (on one million), in Sharpe ratio and in drawdown between
    ``harness.score_metrics`` and the loop, for all five strategies."""
    m = H.score_metrics(score, 21, market, start=start, end=end, rotations=0)
    cost_free = {"buy & hold"}
    rules = {"model": scored_rule(score), "model long/short": scored_rule(score, -1.0), "neutral": scored_rule(score * 0),
             "trend + vol target": champion_rule, "buy & hold": hold_rule}
    gap = {"dollars": 0.0, "sharpe": 0.0, "max_drawdown": 0.0}
    for name, rule in rules.items():
        eq = loop_backtest(market.close, market.rf, rule, start, end, bps=0.0 if name in cost_free else 2.0)
        hq = 1e6 * (1 + m["_backtests"][name]["ret"]).cumprod()
        if not eq.index.equals(hq.index):
            raise AssertionError(f"{name}: the two backtests cover different days")
        mine = loop_stats(eq, market.rf)
        gap["dollars"] = max(gap["dollars"], float((eq - hq).abs().max()))
        for k in ("sharpe", "max_drawdown"):
            gap[k] = max(gap[k], abs(mine[k] - m["performance"][name][k]))
    return gap | {"model_sharpe": m["performance"]["model"]["sharpe"]}


def check_backtest(scale: float) -> dict:
    mk, rng = H.gold_market(), np.random.default_rng(3)
    days, out = mk.close.index, {}
    v = pd.Series(loop_vol([float(x) for x in mk.close]), index=days)
    out["sizing_vol_max_gap"] = float((v - H.sizing_vol(mk.close)).abs().max())
    cases = {"half-life 5, 3% of days missing": (5, "holes"), "half-life 21, a quarter missing": (21, "gap"),
             "half-life 126, late start and early end": (126, "short")}
    for label, (hl, kind) in cases.items():
        s = pd.Series(ar_scores(hl, len(days), 1, rng)[:, 0], index=days)
        if kind == "holes":
            s[rng.random(len(s)) < 0.03] = np.nan
        elif kind == "gap":
            s.loc["2015-03-02":"2015-05-29"] = np.nan
        else:
            s = s.loc["2009-02-02":"2026-06-30"]
        out[label] = compare_backtests(mk, s, TEST_START, AS_OF)
    m = H.score_metrics(pd.Series(0.0, index=days), 21, mk, rotations=0)["performance"]
    out["public strategies"] = {k: {q: m[k][q] for q in ("sharpe", "max_drawdown", "cagr", "exposure")}
                                for k in ("neutral", "trend + vol target", "buy & hold")}
    neutral, args = scored_rule(pd.Series(dtype=float)), (TEST_START, AS_OF)
    run = lambda rule, **kw: loop_stats(loop_backtest(mk.close, mk.rf, rule, *args, **kw), mk.rf)["sharpe"]  # noqa: E731
    out["sharpe under other assumptions"] = {
        "neutral, traded at the next close": run(neutral, delay=1), "champion, traded at the next close": run(champion_rule, delay=1),
        "neutral, weights drift between trades": run(neutral, drift=True)}
    return out


# -------------------------------------------------------------------- targets
def loop_target(px: list[float], cash: list[float], t: int, horizon: int, skip: int, span: int = 60) -> float:
    """Return over (t + skip, t + skip + horizon] net of cash, divided by vol(t) x sqrt(horizon)."""
    if t + skip + horizon >= len(px):
        return float("nan")
    f = math.log(px[t + skip + horizon] / px[t + skip]) - sum(math.log1p(cash[k]) for k in range(t + skip + 1, t + skip + horizon + 1))
    r = [math.log(px[i] / px[i - 1]) for i in range(1, t + 1)]
    w = [(1 - 2 / (span + 1)) ** (len(r) - 1 - i) for i in range(len(r))]
    sw, s2 = sum(w), sum(a * a for a in w)
    mu = sum(a * b for a, b in zip(w, r)) / sw
    var = sum(a * (b - mu) ** 2 for a, b in zip(w, r)) / sw * sw * sw / (sw * sw - s2)
    return f / (math.sqrt(var) * math.sqrt(horizon))


def check_targets(scale: float) -> dict:
    from gold_quant.r4.panel import load_panel

    mk = H.gold_market()
    px, cash, days = [float(x) for x in mk.close], [float(x) for x in mk.rf], mk.close.index
    out, rng = {}, np.random.default_rng(0)
    for h, skip in ((21, 0), (10, 0), (21, 1)):
        t_ = forward_targets(mk.close, h, mk.rf, skip=skip)
        pick = [*rng.integers(60, len(px) - h - skip, 12), len(px) - h - skip - 1, len(px) - h - skip, len(px) - 1]
        gaps = [(loop_target(px, cash, t, h, skip), t_["y"].iloc[t]) for t in pick]
        ends = all((pd.isna(t_["end"].iloc[t]) if t + h + skip >= len(px) else t_["end"].iloc[t] == days[t + h + skip]) for t in pick)
        out[f"forward_targets h={h} skip={skip}"] = {"max_gap": float(np.nanmax([abs(a - b) for a, b in gaps])),
                                                     "nan_agree": all((a != a) == (b != b) for a, b in gaps), "end_ok": bool(ends)}
    panel, worst = load_panel(), []
    for a in ("GOLD", "SPX", "N225", "EUR", "CNY", "VWEHX", "BTC", "WTI", "SENSEX"):
        end = forward_targets(panel.series(a), 21, skip=1)["end"]
        for sp in refit_schedule(days)[::9]:
            ok = trainable(end, sp.refit)
            if ok.any():
                public = end[ok].max() if panel.meta.at[a, "same_close"] else end[ok].max() + pd.offsets.BDay(1)
                worst.append((sp.refit - public).days)
    s = refit_schedule(days)
    out["trainable"] = {"min_days_between_public_label_and_decision": int(min(worst))}  # >= 0: never after the close of the refit day
    out["refit_schedule"] = {"first": str(s[0].refit.date()), "days_covered": sum(len(x.test) for x in s), "days": int((days >= TEST_START).sum())}
    return out


# -------------------------------------------------------------- random scores
def ar_scores(half_life: float, n: int, k: int, rng) -> np.ndarray:
    """``k`` independent AR(1) scores with unit variance and the given half-life in days."""
    phi = 0.5 ** (1 / half_life)
    e = rng.normal(size=(n + 1500, k)) * np.sqrt(1 - phi * phi)
    e[0] /= np.sqrt(1 - phi * phi)
    return lfilter([1], [1, -phi], e, axis=0)[1500:]


def switching_scores(dwell: float, n: int, k: int, rng) -> np.ndarray:
    """Scores that jump between -1 and +1 after ``dwell`` days on average."""
    flips = np.cumsum(rng.random((n, k)) < 1 / dwell, axis=0) % 2
    return np.where(flips, 1.0, -1.0) * rng.choice([-1, 1], size=k) + 0.05 * rng.normal(size=(n, k))


KINDS = {"half-life 5": (ar_scores, 5), "half-life 21": (ar_scores, 21), "half-life 63": (ar_scores, 63),
         "half-life 126": (ar_scores, 126), "half-life 252": (ar_scores, 252),
         "switches every 63": (switching_scores, 63), "switches every 126": (switching_scores, 126)}


# ----------------------------------------- the harness tests for many scores at once
def positions_many(S: np.ndarray, vol: np.ndarray, floor: float = 0.0) -> np.ndarray:
    """``harness._positions`` for every column of ``S``."""
    want = np.clip(H.RISK_BUDGET / vol[:, None] * np.clip(1 + H.SLOPE * S, 0.0 if floor >= 0 else -1.0, 2.0), floor, 1.0)
    out, held = np.empty_like(want), want[0]
    out[0] = held
    for t in range(1, len(want)):
        w = want[t]
        held = np.where((np.abs(w - held) > H.BAND) | ((w == 0) & (held != 0)), w, held)
        out[t] = held
    return out


def excess_many(P: np.ndarray, over_cash: np.ndarray) -> np.ndarray:
    held = P[:-1]
    return held * over_cash[1:, None] - np.abs(np.diff(held, axis=0, prepend=0.0)) * H.COST_BPS / 1e4


def _sr(X: np.ndarray) -> np.ndarray:
    return X.mean(0) / X.std(0, ddof=1) * YEAR


def _counts(draw, n: int, n_boot: int) -> np.ndarray:
    return np.stack([np.bincount(draw(), minlength=n) for _ in range(n_boot)]).astype(np.float32)


class SharpeTest:
    """``harness.sharpe_diff`` with the resampled days written as counts, so that one matrix
    product serves thousands of strategies."""

    def __init__(self, n: int, n_boot: int = 1000, block: float = 21, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n, self.W = n, _counts(lambda: H.stationary_indices(n, block, rng), n, n_boot)

    def sharpe(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, np.float32).reshape(self.n, -1)
        m1, m2 = self.W @ X / self.n, self.W @ (X * X) / self.n
        return m1 / np.sqrt((m2 - m1**2) * self.n / (self.n - 1)) * YEAR

    def p(self, X: np.ndarray, ref: np.ndarray) -> np.ndarray:
        return (self.sharpe(X) - self.sharpe(ref) <= 0).mean(0)


class RankICTest:
    """``harness.rank_ic`` for every column of a score matrix."""

    def __init__(self, y: np.ndarray, block: int, n_boot: int = 500, seed: int = 0):
        self.ok = np.isfinite(y)
        self.n = n = int(self.ok.sum())
        self.b = (rankdata(y[self.ok]) / n - 0.5).astype(np.float32)
        rng, k = np.random.default_rng(seed), int(np.ceil(n / block))
        self.W = _counts(lambda: (rng.integers(0, n - block + 1, size=k)[:, None] + np.arange(block)).ravel()[:n], n, n_boot)

    def __call__(self, S: np.ndarray) -> dict[str, np.ndarray]:
        n, W, b = self.n, self.W, self.b[:, None]
        a = (np.apply_along_axis(rankdata, 0, S[self.ok]) / n - 0.5).astype(np.float32)
        sa, sb = W @ a / n, W @ b / n
        d = (W @ (a * b) / n - sa * sb) / np.sqrt((W @ (a * a) / n - sa**2) * (W @ (b * b) / n - sb**2))
        ic = ((a - a.mean(0)) * (b - b.mean())).mean(0) / (a.std(0) * b.std())
        lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
        return {"ic": ic, "p": (d <= 0).mean(0), "lo": lo, "hi": hi, "sd": d.std(0)}


class AUCTest:
    """``harness.auc_interval`` (scores without ties)."""

    def __init__(self, label: np.ndarray, block: int = 21, n_boot: int = 300, seed: int = 0):
        self.ok = np.isfinite(label)
        self.y, n = label[self.ok].astype(np.float32), int(self.ok.sum())
        rng = np.random.default_rng(seed)
        self.W = _counts(lambda: _moving_block_indices(n, block, rng), n, n_boot)

    def __call__(self, s: np.ndarray) -> tuple[float, float]:
        o = np.argsort(s[self.ok], kind="stable")
        W, y = self.W[:, o], self.y[o]
        neg, pos = W * (1 - y), W * y
        below = np.cumsum(neg, axis=1, dtype=np.float64) - 0.5 * neg
        a = (pos * below).sum(1) / (pos.sum(1, dtype=np.float64) * neg.sum(1, dtype=np.float64))
        return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def check_size_gold(scale: float) -> dict:
    """Share of random scores that the gold tests call significant, on gold's real test-period returns."""
    from gold_quant.backtest import trend_signal, vol_target_weights

    mk = H.gold_market()
    days = mk.close.loc[TEST_START:AS_OF].index
    n, ret = len(days), mk.close.pct_change()
    vol = H.sizing_vol(mk.close)
    v, ex, rf = vol.reindex(days).to_numpy(), (ret - mk.rf).reindex(days).to_numpy(), mk.rf.reindex(days).to_numpy()
    neutral = excess_many(positions_many(np.zeros((n, 1)), v), ex)
    champion = excess_many((trend_signal(mk.close) * vol_target_weights(ret)).reindex(days).to_numpy()[:, None], ex)

    def drawdown(X):
        q = np.cumsum(np.log1p(X + rf[1:, None]), axis=0)
        return np.exp((q - np.maximum.accumulate(q, axis=0)).min(0)) - 1

    y = {h: forward_targets(mk.close, h, mk.rf)["y"].reindex(days).to_numpy() for h in (10, 21)}
    tests = {b: SharpeTest(n - 1, 1000, b) for b in (21, 63)}
    ics = {(h, b): RankICTest(y[h], b) for h, b in ((21, 21), (21, 63), (21, 126), (10, 21), (10, 42))}
    aucs = AUCTest(np.where(np.isfinite(y[10]), (y[10] > 0) * 1.0, np.nan))
    R, n_rot = int(250 * scale), 200
    few = max(40, R // 4)
    # agreement of the fast versions with the harness on three scores
    S = np.clip(ar_scores(21, n, 3, np.random.default_rng(1)), -3, 3)
    X, ic, gap = excess_many(positions_many(S, v), ex), ics[(21, 21)](S), 0.0
    p = tests[21].p(X, neutral)
    for j in range(3):
        s = pd.Series(S[:, j], index=days)
        a = H.sharpe_diff(pd.Series(X[:, j]), pd.Series(neutral[:, 0]), n_boot=1000)
        b = H.rank_ic(s, pd.Series(y[21], index=days), block=21, n_boot=500)
        gap = max(gap, abs(a["p"] - p[j]), abs(b["p"] - ic["p"][j]), abs(b["lo"] - ic["lo"][j]))
    out = {"replicates": R, "replicates_auc_and_rotation": few, "max_gap_to_harness": gap, "champion_sharpe": float(_sr(champion)[0]),
           "neutral_sharpe": float(_sr(neutral)[0]), "rates": {}}
    sn, sc, ddc = float(_sr(neutral)[0]), float(_sr(champion)[0]), float(drawdown(champion)[0])
    shifts = np.random.default_rng(0).integers(252, n - 252, size=n_rot)
    turn = (np.arange(n)[:, None] - shifts[None, :]) % n
    for label, (make, hl) in KINDS.items():
        S = np.clip(make(hl, n, R, np.random.default_rng([R, hl, len(label)])), -3, 3)
        X = excess_many(positions_many(S, v), ex)
        sr, dd = _sr(X), drawdown(X)
        pn = tests[21].p(X, neutral)
        beats = (sr >= sc) & (dd >= ddc - 0.05)
        row = {"mean gain over neutral": float((sr - sn).mean()), "sd of gain": float((sr - sn).std()),
               "sharpe_diff vs neutral p<.05": float((pn < 0.05).mean()), "sharpe_diff vs neutral p<.10": float((pn < 0.10).mean()),
               "sharpe_diff vs neutral p<.05, block 63": float((tests[63].p(X, neutral) < 0.05).mean()),
               "sharpe_diff vs champion p<.05": float((tests[21].p(X, champion) < 0.05).mean()),
               "sharpe and drawdown conditions of the adoption rule": float(beats.mean()),
               "adoption rule via question 2": float((beats & (pn < 0.10)).mean())}
        for (h, b), f in ics.items():
            r = f(S)
            if (h, b) == (21, 21):
                row["IC(21) that 5% of random scores exceed"] = float(np.percentile(r["ic"], 95))
            row |= {f"rank_ic h={h} block {b} p<.05": float((r["p"] < 0.05).mean()), f"rank_ic h={h} block {b} lo>0": float((r["lo"] > 0).mean())}
            if b == 21:
                row |= {f"rank_ic h={h} true sd": float(r["ic"].std()), f"rank_ic h={h} bootstrap sd": float(r["sd"].mean())}
        a = np.array([aucs(S[:, j]) for j in range(few)])
        row |= {"auc interval above 0.5": float((a[:, 0] > 0.5).mean()), "auc interval below 0.5": float((a[:, 1] < 0.5).mean())}
        rot = []
        for j0 in range(0, few, 20):
            copies = np.concatenate([S[:, j][turn] for j in range(j0, min(few, j0 + 20))], axis=1)
            z = _sr(excess_many(positions_many(copies, v), ex)).reshape(-1, n_rot)
            rot += list((1 + (z >= sr[j0 : j0 + len(z)][:, None]).sum(1)) / (n_rot + 1))
        row["rotation_test p<.05"] = float((np.array(rot) < 0.05).mean())
        out["rates"][label] = row
    return out


# ----------------------------------------------------------------- panel test
@lru_cache(maxsize=4)
def _panel_draws(m: int, m1: int, block: int, n_boot: int, seed: int, blocks: tuple) -> tuple[dict, np.ndarray]:
    """How often each resample takes each day; the order of the draws is the harness's."""
    rng, w, w1 = np.random.default_rng(seed), [], []
    for _ in range(n_boot):
        w.append(np.bincount(H.stationary_indices(m, block, rng), minlength=m).astype(np.float32))
        w1.append(np.bincount(H.stationary_indices(m1, 21, rng), minlength=m1).astype(np.float32))
    W = {"": np.stack(w)}
    for b in blocks:
        r = np.random.default_rng([seed, b])
        W[f"_{b}"] = _counts(lambda: H.stationary_indices(m, b, r), m, n_boot)  # noqa: B023
    return W, np.stack(w1)


class PanelTest:
    """``harness.evaluate_panel`` for score matrices (days x assets), with the labels and the resampled days
    computed once. ``version=1`` is the measure this audit examined first; there, ``rf`` (annual yield in percent
    by day) turns the total returns of funded assets into returns over cash, which version 2 always does.
    ``blocks`` are further mean block lengths at which the IC test is repeated."""

    def __init__(self, panel: Panel, horizon: int = 21, skip: int = 1, start=TEST_START, end=AS_OF, n_boot: int = 1000, seed: int = 0,
                 blocks=(), rf: pd.Series | None = None, drop=(), version: int = 2):
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        idx = panel.close.index
        self.days = idx[(idx >= start) & (idx <= end)]
        n = len(self.days)
        meta = panel.meta
        simple = H.cash_returns() if version == 2 and meta["funded"].astype(bool).any() else None
        allowed = H.skill_markets(panel) if version == 2 else [a for a in panel.assets if not meta.at[a, "precious"] and meta.at[a, "cls"] != "vol"]
        self.items, self.assets = [], []
        self.count, self.live = np.zeros(n), np.zeros(n)
        for a in allowed:
            if a in drop:
                continue
            c = panel.series(a).loc[:end]
            own = c.loc[start:].index
            if len(own) < 273:
                continue
            cash = None
            if bool(meta.at[a, "funded"]) and version == 2:
                cash = simple.reindex(simple.index.union(c.index)).ffill().reindex(c.index).fillna(0.0)
            elif bool(meta.at[a, "funded"]) and rf is not None:
                cash = _daily_cash(rf, c.index)
            t = forward_targets(c, horizon, cash, skip=skip)
            r1 = np.log(c).diff() - (0.0 if cash is None else np.log1p(cash))
            y, one = t["y"].reindex(own).to_numpy(), (r1.shift(-(skip + 1)) / t["vol"]).reindex(own).to_numpy()
            pos, ok, ok1 = self.days.get_indexer(own), np.isfinite(y), np.isfinite(one)
            z = rankdata(y[ok])
            self.items.append((pos[ok], (z - z.mean()) / z.std(ddof=1), pos[ok1], one[ok1]))
            self.assets.append(a)
            self.count[pos[ok]] += 1
            self.live[pos[ok1]] += 1
        self.keep, self.keep1 = self.count > 0, self.live > 0
        m, m1 = int(self.keep.sum()), int(self.keep1.sum())
        self.W, self.W1 = _panel_draws(m, m1, max(21, horizon if version == 1 else 3 * horizon), n_boot, seed, tuple(blocks))
        self.wc = {b: W @ self.count[self.keep] for b, W in self.W.items()}

    def __call__(self, S: np.ndarray) -> dict:
        if not np.isfinite(S).all():
            raise ValueError("scores must be finite")
        total, pnl, ics = np.zeros(len(self.days)), np.zeros(len(self.days)), []
        for k, (p, z, p1, one) in enumerate(self.items):
            r = rankdata(S[p, k])
            c = (r - r.mean()) / max(r.std(ddof=1), 1e-12) * z
            total[p] += c
            ics.append(c.mean())
            pnl[p1] += np.clip(S[p1, k], -2, 2) * one
        draws = {b: W @ total[self.keep] / self.wc[b] for b, W in self.W.items()}
        book = pnl[self.keep1] / self.live[self.keep1]
        m1, m2 = self.W1 @ book / len(book), self.W1 @ (book * book) / len(book)
        sr = m1 / np.sqrt((m2 - m1**2) * len(book) / (len(book) - 1)) * YEAR
        out = {"mean_ic": total.sum() / self.count.sum(), "ic_boot_sd": draws[""].std(), "sharpe": H._sr(book),
               "sharpe_p": (sr <= 0).mean(), "ics": np.array(ics), "ic_lo_4": np.percentile(draws[""], 0.625),
               "sharpe_lo_4": np.percentile(sr, 0.625)}
        for b, d in draws.items():
            out |= {f"ic_p{b}": (d <= 0).mean(), f"ic_lo{b}": np.percentile(d, 2.5)}
        return out


def _daily_cash(annual_percent: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    y = annual_percent.reindex(annual_percent.index.union(days)).ffill().reindex(days)
    gap = pd.Series(days, index=days).diff().dt.days.clip(upper=5)
    return (y.shift(1) / 100 * gap / 365).fillna(0.0).clip(lower=0.0)


def tbill_yield() -> pd.Series:
    from gold_quant.data import load_yahoo

    return load_yahoo("1960-01-01", tickers={"IRX": "^IRX"})["IRX"].dropna().loc[:AS_OF]


def panel_scores(kind: str, half_life: float, n: int, k: int, rng) -> np.ndarray:
    """Independent scores per market, one common score, or an even mixture (a pooled model's
    forecasts share inputs, so the truth lies between the first two)."""
    if kind == "independent":
        return ar_scores(half_life, n, k, rng)
    common = np.repeat(ar_scores(half_life, n, 1, rng), k, axis=1)
    return common if kind == "common" else np.sqrt(0.5) * (common + ar_scores(half_life, n, k, rng))


def _rate(d: pd.DataFrame) -> dict:
    out = {"mean IC": float(d["mean_ic"].mean()), "true sd of mean IC": float(d["mean_ic"].std()), "bootstrap sd": float(d["ic_boot_sd"].mean()),
           "mean IC that 2.5% exceed": float(np.percentile(d["mean_ic"], 97.5)),
           "IC p<.05": float((d["ic_p"] < 0.05).mean()), "IC interval above 0": float((d["ic_lo"] > 0).mean())}
    for c in d.columns:
        if c.startswith("ic_p_"):
            b = c.removeprefix("ic_p_")
            out |= {f"IC p<.05, block {b}": float((d[c] < 0.05).mean()), f"IC interval above 0, block {b}": float((d[f"ic_lo_{b}"] > 0).mean())}
    return out | {"mean timing Sharpe": float(d["sharpe"].mean()), "Sharpe p<.05": float((d["sharpe_p"] < 0.05).mean())}


def check_size_panel(scale: float) -> dict:
    """The same question for the first version of ``evaluate_panel`` on the real panel."""
    from gold_quant.r4.panel import load_panel

    panel, R = load_panel(), max(20, int(50 * scale))
    F = PanelTest(panel, blocks=(63, 126), version=1)
    n, k = len(F.days), len(F.assets)
    S = panel_scores("mixed", 21, n, k, np.random.default_rng(5))
    a, b = F(S), H.evaluate_panel(pd.DataFrame(S, index=F.days, columns=F.assets), panel, 21, synthetic=True, version=1, n_boot=1000)
    out = {"replicates": R, "markets": k, "rates": {},
           "max_gap_to_harness": max(abs(a["mean_ic"] - b["mean_ic"]), abs(a["ic_lo"] - b["ic_ci"][0]), abs(a["ic_p"] - b["ic_p"]),
                                     abs(a["sharpe"] - b["timing_sharpe"]), abs(a["sharpe_p"] - b["sharpe_p"]))}
    for kind in ("independent", "mixed", "common"):
        for hl in (5, 21, 126):
            rows = [F(panel_scores(kind, hl, n, k, np.random.default_rng([i, hl, len(kind)]))) for i in range(R)]
            out["rates"][f"{kind}, half-life {hl}"] = _rate(pd.DataFrame(rows))
    return out


# ------------------------------------------- scores made from past prices, and cash
def without_predictability(panel: Panel, rng, start="2002-06-01", cash: pd.Series | None = None, premium: float = 0.0) -> Panel:
    """The panel with every day's cross-section of demeaned returns multiplied by one random sign.
    Volatility clustering and the correlation between markets survive; no return is predictable.
    ``cash`` (annual yield in percent) is added back to the funded markets as a drift, and ``premium``
    (an annual Sharpe ratio) to every market."""
    keep = [a for a in panel.assets if not panel.meta.at[a, "precious"] and panel.meta.at[a, "cls"] != "vol"]
    px = panel.close.loc[start:AS_OF, keep]
    sign = pd.Series(rng.choice([-1.0, 1.0], size=len(px)), index=px.index)
    out = {}
    for a in keep:
        r = np.log(px[a].dropna()).diff().iloc[1:]
        r = (r - r.mean()).clip(-10 * r.std(), 10 * r.std()) * sign.reindex(r.index) + premium * r.std() / YEAR
        if cash is not None and bool(panel.meta.at[a, "funded"]):
            r = r + np.log1p(_daily_cash(cash, r.index))
        out[a] = np.exp(r.cumsum())
    return Panel(pd.DataFrame(out).reindex(px.index), panel.meta.loc[keep])


def past_return_scores(panel: Panel, days: pd.DatetimeIndex, assets: list[str], window: int) -> np.ndarray:
    """Return over the past ``window`` days in units of its standard deviation, clipped to [-3, 3]."""
    S = np.zeros((len(days), len(assets)))
    for j, a in enumerate(assets):
        x = np.log(panel.series(a))
        S[:, j] = ((x - x.shift(window)) / (ewma_vol(x.diff()) * np.sqrt(window))).reindex(days).fillna(0.0).clip(-3, 3)
    return S


def check_panel_bias(scale: float) -> dict:
    """Mean IC of rules based on past prices, and of the T-bill yield, when nothing is predictable (first version)."""
    from gold_quant.r4.panel import load_panel

    panel, y, R = load_panel(), tbill_yield(), max(8, int(12 * scale))
    rows: dict[str, list] = {}
    for i in range(R):
        rng = np.random.default_rng([77, i])
        q = without_predictability(panel, rng)
        F = PanelTest(q, n_boot=300, seed=i, version=1)
        for w in (21, 63, 252, 756):
            S = past_return_scores(q, F.days, F.assets, w)
            rows.setdefault(f"momentum {w}", []).append(F(S))
            rows.setdefault(f"reversal {w}", []).append(F(-S))
        q = without_predictability(panel, np.random.default_rng([77, i]), cash=y)
        level = y.reindex(y.index.union(F.days)).ffill().reindex(F.days).to_numpy()
        level = np.repeat(((level - level.mean()) / level.std())[:, None], len(F.assets), axis=1)
        for label, rf in (("total returns", None), ("returns over cash", y)):
            F = PanelTest(q, n_boot=300, seed=i, rf=rf, version=1)
            rows.setdefault(f"T-bill yield as score, {label}", []).append(F(level))
            rows.setdefault(f"momentum 252 with cash, {label}", []).append(F(past_return_scores(q, F.days, F.assets, 252)))
    return {"replicates": R, "rates": {k: _rate(pd.DataFrame(v)) for k, v in rows.items()}}


def _rate_q3(d: pd.DataFrame) -> dict:
    ic, sr = d["ic_lo_4"] > 0, d["sharpe_lo_4"] > 0
    return {"mean IC": float(d["mean_ic"].mean()), "mean timing Sharpe": float(d["sharpe"].mean()), "IC p<.05": float((d["ic_p"] < 0.05).mean()),
            "Sharpe p<.05": float((d["sharpe_p"] < 0.05).mean()), "IC above 0 at 98.75%": float(ic.mean()),
            "Sharpe above 0 at 98.75%": float(sr.mean()), "question 3 says yes": float((ic & sr).mean())}


def check_question_3(scale: float) -> dict:
    """How often the present measure (version 2) says yes to question 3 without any skill, that is, how often the
    98.75% intervals of the mean IC and of the timing Sharpe ratio both lie above zero. Random scores meet the
    real panel; past prices, the T-bill yield and scores that are long on average meet panels without
    predictability, with interest and (where stated) a constant premium of Sharpe 0.3 per market."""
    from gold_quant.r4.panel import load_panel

    panel, y, R, Q = load_panel(), tbill_yield(), max(20, int(50 * scale)), max(8, int(12 * scale))
    F = PanelTest(panel, n_boot=4000)
    n, k = len(F.days), len(F.assets)
    S = panel_scores("mixed", 21, n, k, np.random.default_rng(5))
    a, b = F(S), H.evaluate_panel(pd.DataFrame(S, index=F.days, columns=F.assets), panel, 21, synthetic=True)
    out = {"replicates, random scores": R, "replicates, made-up panels": Q, "markets": k,
           "max_gap_to_harness": max(abs(a["mean_ic"] - b["mean_ic"]), abs(a["sharpe"] - b["timing_sharpe"]), abs(a["ic_p"] - b["ic_p"]),
                                     abs(a["ic_lo_4"] - b["ic_lo_4"]), abs(a["sharpe_lo_4"] - b["sharpe_lo_4"])), "rates": {}}
    for kind in ("independent", "mixed", "common"):
        for hl in (5, 21, 126):
            rows = [F(panel_scores(kind, hl, n, k, np.random.default_rng([i, hl, len(kind), 2]))) for i in range(R)]
            out["rates"][f"random, {kind}, half-life {hl}"] = _rate_q3(pd.DataFrame(rows))
    rows: dict[str, list] = {}
    for i in range(Q):
        q = without_predictability(panel, np.random.default_rng([78, i]), cash=y)
        F = PanelTest(q, n_boot=4000)
        level = y.reindex(y.index.union(F.days)).ffill().reindex(F.days).to_numpy()
        rows.setdefault("T-bill yield", []).append(F(np.repeat(((level - level.mean()) / level.std())[:, None], len(F.assets), axis=1)))
        for w in (21, 63, 252, 756):
            S = past_return_scores(q, F.days, F.assets, w)
            rows.setdefault(f"momentum {w}", []).append(F(S))
            rows.setdefault(f"reversal {w}", []).append(F(-S))
        q = without_predictability(panel, np.random.default_rng([78, i]), cash=y, premium=0.3)
        F = PanelTest(q, n_boot=4000)
        S = past_return_scores(q, F.days, F.assets, 756)
        rows.setdefault("premium: reversal 756", []).append(F(-S))
        rows.setdefault("premium: 1 + reversal 756", []).append(F(1 - S))
        rows.setdefault("premium: 1 + random, half-life 63", []).append(F(1 + ar_scores(63, len(F.days), len(F.assets), np.random.default_rng([79, i]))))
    out["rates"] |= {k: _rate_q3(pd.DataFrame(v)) for k, v in rows.items()}
    return out


def reversing_jumps(close: pd.Series) -> list[str]:
    """Days with a move above 3% and eight robust standard deviations that is taken back the next day:
    the signature of a bad print (and of a panic). Data quality only; no signal is involved."""
    r = np.log(close).diff()
    z = r / (1.4826 * r.abs().rolling(250, min_periods=60).median().shift(1))
    hit = (z.abs() > 8) & (r.abs() > 0.03) & ((r + r.shift(-1)).abs() < 0.35 * r.abs())
    return [str(d.date()) for d in close.index[hit.to_numpy()]]


def check_panel_markets(scale: float) -> dict:
    """Development period only: where simple rules show 'skill' that cannot be traded."""
    from gold_quant.r4.panel import load_panel

    panel, y = load_panel(), tbill_yield()
    kw = {"start": "1999-02-01", "end": DEV_END, "n_boot": 300, "version": 1}
    F, G = PanelTest(panel, **kw), PanelTest(panel, rf=y, **kw)
    m21, m252 = (past_return_scores(panel, F.days, F.assets, w) for w in (21, 252))
    level = np.repeat(y.reindex(y.index.union(F.days)).ffill().reindex(F.days).to_numpy()[:, None], len(F.assets), axis=1)
    kind, funded = panel.meta["kind"], panel.meta["funded"].astype(bool)
    managed = np.array([a in MANAGED_FX for a in F.assets])
    funds = np.array([kind[a] == "fund" for a in F.assets])
    cash = np.array([bool(funded[a]) for a in F.assets])
    out = {"markets": len(F.assets)}
    for label, S in (("momentum 21", m21), ("momentum 252", m252)):
        ic = G(S)["ics"]
        out[label] = {"mean IC": float(ic.mean()), "without managed currencies": float(ic[~managed].mean()),
                      "managed currencies alone": float(ic[managed].mean()), "mutual funds alone": float(ic[funds].mean())}
    a, b = F(level)["ics"], G(level)["ics"]
    out["T-bill yield as score"] = {"funded markets, total returns": float(a[cash].mean()), "funded markets, over cash": float(b[cash].mean()),
                                    "added to the mean IC": float((a - b).sum() / len(a)),
                                    "largest": {F.assets[j]: round(float(a[j]), 3) for j in np.argsort(-(a - b))[:4]}}
    # What a score known at 16:00 on day t can still pick up: SPX's return of t against each market's own later days.
    spx, lead, lag2 = np.log(panel.series("SPX")).diff(), {}, {}
    for a in F.assets:
        r = np.log(panel.series(a).loc["1999-02-01":DEV_END]).diff()
        s = spx.reindex(spx.index.union(r.index)).ffill().reindex(r.index)
        lead[a] = [float(s.corr(r.shift(-d))) for d in (1, 2)]
        lag2[a] = float(r.autocorr(2))
    asia = [a for a in ("N225", "HSI", "KOSPI", "TAIEX", "STI", "ASX", "SENSEX") if a in lead]
    out["correlation of SPX's return with later returns"] = {
        "Asian indices, day t+1 (left out by skip=1)": float(np.mean([lead[a][0] for a in asia])),
        "Asian indices, day t+2 (first day counted)": float(np.mean([lead[a][1] for a in asia])),
        "all markets, day t+2": float(np.mean([v[1] for v in lead.values()])),
        "largest at t+2": {a: round(lead[a][1], 2) for a in sorted(lead, key=lambda a: -abs(lead[a][1]))[:4]}}
    out["autocorrelation at two days above 0.10"] = {k: round(v, 2) for k, v in lag2.items() if v > 0.10}
    jumps = {a: reversing_jumps(panel.series(a).loc["2007-01-01":]) for a in panel.assets}
    out["reversing jumps in the test period"] = {a: d for a, v in jumps.items() if (d := [x for x in v if x >= "2008-12-04"])}
    return out


# ------------------------------------------------------------------------ DSR
def own_dsr(x: np.ndarray, trials_annual) -> float:
    """Deflated Sharpe ratio written out from its definition: the probability that the true Sharpe
    ratio exceeds the maximum expected from as many unskilled trials."""
    x, t = np.asarray(x, float), np.asarray(trials_annual, float) / math.sqrt(252)
    n, g = len(t), 0.5772156649015329
    z = (1 - g) * stats.norm.ppf(1 - 1 / n) + g * stats.norm.ppf(1 - 1 / (n * math.e))
    s0, c, sd = t.std(ddof=1) * z, x - x.mean(), x.std()
    sr, skew, kurt = x.mean() / x.std(ddof=1), (c**3).mean() / sd**3, (c**4).mean() / sd**4
    return float(stats.norm.cdf((sr - s0) * math.sqrt(len(x) - 1) / math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr * sr)))


def hurdle(trials) -> float:
    n, g = len(trials), 0.5772156649015329
    return float(np.std(trials, ddof=1) * ((1 - g) * stats.norm.ppf(1 - 1 / n) + g * stats.norm.ppf(1 - 1 / (n * math.e))))


def check_dsr(scale: float) -> dict:
    import r3_summary

    trials = pd.read_csv(ROOT / "reports" / "trials.csv")["sharpe"].tolist()
    for f in sorted((ROOT / "reports" / "round3").glob("r3_*.json")):
        trials += list(r3_summary.strategy_sharpes(f).values())
    mk = H.gold_market()
    runs = H.score_metrics(pd.Series(0.0, index=mk.close.index), 21, mk, rotations=0)["_backtests"]
    out = {"trials": len(trials), "mean": float(np.mean(trials)), "sd": float(np.std(trials, ddof=1)), "hurdle": hurdle(trials), "dsr": {}}
    for k in ("neutral", "trend + vol target", "buy & hold"):
        x = runs[k]["excess"].to_numpy()
        out["dsr"][k] = {"sharpe": H._sr(x), "repository": deflated_sharpe(pd.Series(x), trials), "own": own_dsr(x, trials)}
    n = len(runs["neutral"])
    out["sharpe_needed_for_0.95"] = out["hurdle"] + 1.645 * math.sqrt(252 / n)  # normal returns
    # The hurdle measures distance from zero, but 207 unskilled long-only gold rules average 0.39.
    out["hurdle_around_mean_of_trials"] = out["mean"] + out["hurdle"]
    rng = np.random.default_rng(0)
    longs, shorts = rng.normal(0.50, 0.08, 20), rng.normal(0.35, 0.15, 20)
    out["hurdle_with_20_long_cash_trials"] = hurdle([*trials, *longs])
    out["hurdle_with_their_long_short_twins"] = hurdle([*trials, *longs, *shorts])
    return out


# ------------------------------------------------------------ phase 2: the registered models
def last_rows(file: str = "ledger.csv") -> pd.DataFrame:
    """The row that counts for every registered configuration."""
    path = H.REPORTS / file
    return pd.read_csv(path).drop_duplicates(["agent", "name"], keep="last") if path.exists() else pd.DataFrame()


def same_persistence(s: np.ndarray, k: int, rng) -> np.ndarray:
    """``k`` random series with the values and (nearly) the autocorrelation of ``s``: the Fourier phases of
    its normal scores are drawn at random, then the values of ``s`` are put back in the new order."""
    n = len(s)
    size = np.abs(np.fft.rfft(stats.norm.ppf((rankdata(s) - 0.5) / n)))[:, None]
    x = np.fft.irfft(size * np.exp(2j * np.pi * rng.random((len(size), k))), n, axis=0)
    return np.sort(s)[np.argsort(np.argsort(x, axis=0), axis=0)]


def own_ics(S: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Rank correlation of every column of ``S`` with ``y`` over the days with an outcome."""
    ok = np.isfinite(y)
    a, b = rankdata(S[ok], axis=0), rankdata(y[ok])
    a, b = a - a.mean(0), b - b.mean()
    return (a * b[:, None]).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum())


def own_auc(s: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(y)
    r, up = rankdata(s[ok]), y[ok] > 0
    return float((r[up].sum() - up.sum() * (up.sum() + 1) / 2) / (up.sum() * (~up).sum()))


def best_of_all(null: pd.DataFrame, real: pd.Series) -> dict:
    """Several related scores, all rotated together (one column of ``null`` each): how often the best of them does as
    well as the best real one, judged by the smallest p-value or by the largest distance from the mean."""
    p, q = (null >= real).mean(), null.rank(ascending=False) / len(null)
    z, z_real = (null - null.mean()) / null.std(), (real - null.mean()) / null.std()
    return {"smallest p": float(p.min()), "p as small by chance": float((q.min(axis=1) <= p.min()).mean()),
            "distance as large by chance": float((z.max(axis=1) >= z_real.max()).mean())}


def check_ledger(scale: float) -> dict:
    """The last gold row of every configuration again: loop backtest at the same close and one close later, IC and AUC.
    The IC against random scores with the same persistence (random phases). IC and Sharpe ratio against the same score
    rotated in time by at least 252 or 63 days, for each score and for the best of all."""
    mk, days = H.gold_market(), H.gold_market().close.loc[TEST_START:AS_OF].index
    v, ex = H.sizing_vol(mk.close).reindex(days).to_numpy(), (mk.close.pct_change() - mk.rf).reindex(days).to_numpy()
    y21, y10 = (forward_targets(mk.close, h, mk.rf)["y"].reindex(days).to_numpy() for h in (21, 10))
    n, K, rng = len(days), int(500 * scale), np.random.default_rng(0)
    turns = {lo: (np.arange(n)[:, None] - np.arange(lo, n - lo, 3)[None, :]) % n for lo in (252, 63)}
    neutral = scored_rule(pd.Series(dtype=float))
    base = {d: loop_stats(loop_backtest(mk.close, mk.rf, neutral, TEST_START, AS_OF, delay=d), mk.rf)["sharpe"] for d in (0, 1)}
    out, null, real = {"neutral": {"same close": base[0], "next close": base[1]}, "random scores": K}, {}, {"ic": {}, "sharpe": {}}
    for _, row in last_rows().iterrows():
        name = row["name"]
        try:
            s = H.load_score(row["agent"], name)
        except FileNotFoundError:
            out[name] = "scores not saved here"
            continue
        eq = [loop_backtest(mk.close, mk.rf, scored_rule(s), TEST_START, AS_OF, delay=d) for d in (0, 1)]
        same, later = (loop_stats(e, mk.rf) for e in eq)
        x = s.reindex(days).fillna(0.0).clip(-3, 3).to_numpy()
        ic, ghosts = own_ics(x[:, None], y21)[0], own_ics(same_persistence(x, K, rng), y21)
        real["ic"][name], real["sharpe"][name] = ic, same["sharpe"]
        out[name] = {
            "saved score is the evaluated one": row["score_hash"] == H._score_hash(s), "days": len(eq[0]) + 1,
            "gap to the ledger": max(abs(same["sharpe"] - row["sharpe"]), abs(same["max_drawdown"] - row["max_drawdown"]),
                                     abs(ic - row["ic"]), abs(own_auc(x, y10) - row["auc_10"])),
            "sharpe": same["sharpe"], "sharpe, next close": later["sharpe"], "gain, next close": later["sharpe"] - base[1], "ic": float(ic),
            "ic that 5% of random scores exceed": float(np.percentile(ghosts, 95)), "p of the ic, random phases": float((1 + (ghosts >= ic).sum()) / (K + 1)),
            "p of the ic, ledger": row["ic_p"], "p of the sharpe, ledger": row["timing_p"]}
        for lo, turn in turns.items():
            for what, sample in (("ic", own_ics(x[turn], y21)), ("sharpe", _sr(excess_many(positions_many(x[turn], v), ex)))):
                null.setdefault((what, lo), {})[name] = sample
                out[name][f"p of the {what}, rotated by {lo} days or more"] = float((1 + (sample >= real[what][name]).sum()) / (len(sample) + 1))
        out[name]["autocorrelation at 1, 5, 21, 63, 126, 252 days"] = [np.corrcoef(x[k:], x[:-k])[0, 1] for k in (1, 5, 21, 63, 126, 252)]
    out["best of all"] = {f"{what}, rotated by {lo} days or more": best_of_all(pd.DataFrame(d), pd.Series(real[what])) for (what, lo), d in null.items()}
    return out


def own_panel_row(scores: pd.DataFrame, panel: Panel, horizon: int = 21, skip: int = 1) -> dict:
    """The panel test written out market by market, without the harness."""
    bill = np.log1p((tbill_yield() / 100 / 252).shift(1).clip(lower=0.0))
    top, n, books = 0.0, 0, {}
    for a in panel.assets:
        m = panel.meta.loc[a]
        if bool(m["precious"]) or m["cls"] == "vol" or m["kind"] == "fund" or a in MANAGED_FX or a not in scores:
            continue
        c = panel.series(a).loc[:AS_OF]
        r = np.log(c).diff()
        e = (r - bill.reindex(bill.index.union(c.index)).ffill().reindex(c.index).fillna(0.0)) if bool(m["funded"]) else r
        level, vol = e.fillna(0.0).cumsum().to_numpy(), ewma_vol(r).to_numpy()
        s, T = scores[a].reindex(c.index).to_numpy(), len(c)
        t = np.flatnonzero((c.index >= TEST_START) & np.isfinite(s) & np.isfinite(vol))
        k = t[t + skip + horizon < T]
        y = (level[k + skip + horizon] - level[k + skip]) / vol[k]
        top, n = top + (len(k) - 1) * stats.spearmanr(s[k], y)[0], n + len(k)
        k = t[t + skip + 1 < T]
        books[a] = pd.Series(np.clip(s[k], -2, 2) * e.to_numpy()[k + skip + 1] / vol[k], c.index[k])
    book = pd.DataFrame(books).mean(axis=1)
    return {"markets": len(books), "n_obs": n, "mean_ic": float(top / n), "timing_sharpe": float(book.mean() / book.std() * YEAR)}


def check_panel_ledger(scale: float) -> dict:
    """The last panel row of every configuration, recomputed without the harness."""
    from gold_quant.r4.panel import load_panel

    panel, out = load_panel(), {}
    for _, row in last_rows("panel_ledger.csv").iterrows():
        path = ROOT / "reports" / "cache" / "r4" / "panel_scores" / f"{row['agent']}__{row['name']}.pkl"
        if not path.exists():
            out[row["name"]] = "scores not saved here"
            continue
        S = pd.read_pickle(path)
        mine = own_panel_row(S, panel)
        out[row["name"]] = mine | {"saved scores are the evaluated ones": row["score_hash"] == H._panel_hash(S), "n_obs in the ledger": int(row["n_obs"]),
                                   "gap to the ledger": max(abs(mine[k] - row[k]) for k in ("mean_ic", "timing_sharpe"))}
    return out


def check_formula_null(scale: float) -> dict:
    """What the unfitted momentum formula (3, 6 and 12 months) scores when nothing can be predicted: on gold prices
    and on panels whose daily returns got random signs. Compared with ``momentum_formula`` in the two ledgers."""
    from gold_quant.r4.ensemble import trend_score
    from gold_quant.r4.panel import load_panel

    mk, panel, y, rng = H.extended_market(), load_panel(), tbill_yield(), np.random.default_rng(12)
    days, r = mk.close.loc[TEST_START:AS_OF].index, np.log(mk.close).diff().iloc[1:]
    gold, rows = [], []
    for _ in range(int(250 * scale)):
        p = np.exp(((r - r.mean()) * rng.choice([-1.0, 1.0], len(r)) + r.mean()).cumsum())
        target = forward_targets(p, 21, mk.rf)["y"].reindex(days).to_numpy()
        gold.append(own_ics(trend_score(p).reindex(days).fillna(0.0).to_numpy()[:, None], target)[0])
    for i in range(int(15 * scale)):
        q = without_predictability(panel, np.random.default_rng([81, i]), cash=y)
        F = PanelTest(q, n_boot=200)
        z = F(np.column_stack([trend_score(q.series(a)).reindex(F.days).ffill().fillna(0.0) for a in F.assets]))
        rows.append((z["mean_ic"], z["sharpe"]))
    gold, (ics, srs) = np.array(gold), np.array(rows).T
    real = [d[d["name"] == "momentum_formula"].iloc[0] for d in (last_rows(), last_rows("panel_ledger.csv"))]
    return {"gold": {"paths": len(gold), "mean IC": gold.mean(), "sd": gold.std(), "ledger": real[0]["ic"], "share at least as high": (gold >= real[0]["ic"]).mean()},
            "panel": {"panels": len(ics), "mean IC": ics.mean(), "sd": ics.std(), "ledger": real[1]["mean_ic"],
                      "share at least as low": (ics <= real[1]["mean_ic"]).mean(), "mean timing Sharpe": srs.mean(), "sd of timing Sharpe": srs.std(),
                      "Sharpe in the ledger": real[1]["timing_sharpe"], "share with a Sharpe as low": (srs <= real[1]["timing_sharpe"]).mean()}}


def wrong_futures(panel: Panel, cut, seed: int = 0) -> Panel:
    """Every close that became public after ``cut`` replaced by a random walk with three times the volatility.
    A late market's close of the day itself is public only on the next business day."""
    rng, close = np.random.default_rng(seed), panel.close.copy()
    for a in panel.assets:
        c = panel.series(a)
        late = np.asarray(panel.available(a) > pd.Timestamp(cut))
        if late.any():
            start = c[~late].iloc[-1] if (~late).any() else c.iloc[0]
            close.loc[c.index[late], a] = start * np.exp(np.cumsum(rng.normal(0, 3 * np.log(c).diff().std(), late.sum())))
    return Panel(close, panel.meta)


def _change(full: pd.DataFrame, wrong: pd.DataFrame, cut) -> dict:
    a, b = full.align(wrong)
    before = a.index <= pd.Timestamp(cut)
    gap = (a - b).abs()
    return {"scores before": int(a[before].notna().sum().sum()), "largest change before": float(gap[before].max().max()),
            "same gaps before": bool((a[before].isna() == b[before].isna()).all().all()), "mean change after": float(gap[~before].stack().mean())}


def panel_leaks(cuts=("2012-10-30", "2016-12-15")) -> dict:
    """Final panel configuration, real panel: the refit before each cut and its scores until 15 business days later,
    with the true and with wrong futures. Also compares the scores with the evaluated ones."""
    import r4_panel as RP

    from gold_quant.r4 import models_panel as M
    from gold_quant.r4.panel import load_panel

    panel, out = load_panel(), {}
    refits = [s.refit for s in refit_schedule(panel.close.index, TEST_START, RP.FINAL.every)]
    for cut in map(pd.Timestamp, cuts):
        first = max(r for r in refits if r <= cut)
        full, bad = (M.walk_forward(M.build_data(p), RP.FINAL, first, cut + pd.offsets.BDay(15)) for p in (panel, wrong_futures(panel, cut)))
        res = {"refit": str(first.date())}
        for name, m in RP.NAMES.items():
            saved = pd.read_pickle(RP.PANEL_SCORES / f"{RP.AGENT}__{name}.pkl").reindex(index=full[m].index, columns=full[m].columns)
            res[name] = _change(M.when_known(full[m], panel), M.when_known(bad[m], panel), cut) | {
                "gap to the evaluated scores": float((full[m] - saved).abs().max().max())}
        out[str(cut.date())] = res
    return out


def macro_leaks(cuts=("2009-10-19", "2012-10-30", "2013-11-20", "2018-12-05", "2023-03-22")) -> dict:
    """The three macro configurations from the raw tables to the scores, with the true and with wrong futures."""
    from gold_quant.r4 import models_macro as M
    from gold_quant.r4 import store as st

    store, base, docs = st.raw_store(), M.load_data(), pd.read_pickle(st.CACHE / "specs.pkl")
    table, early = M.feature_table(docs), M.early_features()

    def run(raw: RawStore) -> pd.DataFrame:
        X = pd.concat([importlib.import_module(f"gold_quant.r4.{m}").build(raw) for m in st.available_modules()], axis=1)
        X = X.replace([np.inf, -np.inf], np.nan)[table.index].combine_first(early.reindex(columns=table.index))
        close, rf = st.gold_close(raw).combine_first(base.close), st.cash_return(raw).combine_first(base.rf)
        data = replace(base, X=X.loc[X.index.isin(close.index) | (X.index < close.index[0]), table.index], close=close, rf=rf, table=table)
        return pd.DataFrame({k: M.walk_forward(data, v) for k, v in M.CONFIGS.items()})

    full = run(store)
    out = {"gap to the evaluated scores": max(float((full[k] - H.load_score("opus_macro", k)).abs().max()) for k in full)}
    return out | {c: _change(full, run(corrupt(store, c, 500 + i)), c) for i, c in enumerate(cuts)}


def check_model_leaks(scale: float) -> dict:
    """Scores of the evaluated models when everything published after a cut is wrong (4 minutes; only on request)."""
    return {"panel": panel_leaks(), "macro": macro_leaks()}


# ----------------------------------------------------------------------- main
CHECKS = {"calendar": check_calendar, "availability": check_availability, "corruption": check_corruption, "backtest": check_backtest,
          "targets": check_targets, "dsr": check_dsr, "panel_markets": check_panel_markets, "size_gold": check_size_gold,
          "size_panel": check_size_panel, "panel_bias": check_panel_bias, "question_3": check_question_3,
          "ledger": check_ledger, "panel_ledger": check_panel_ledger, "formula_null": check_formula_null,
          "model_leaks": check_model_leaks}
ON_REQUEST = ("question_3", "model_leaks")  # too slow for the default run


def _round(x):
    if isinstance(x, dict):
        return {str(k): _round(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(f"{x:.5g}")
    return x.item() if isinstance(x, np.generic) else x


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the number of replicates and cutoffs")
    ap.add_argument("--only", default="", help="comma-separated names: " + ", ".join(CHECKS))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    names = [s for s in args.only.split(",") if s] or [k for k in CHECKS if k not in ON_REQUEST]
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name in names:
        t0 = time.time()
        res = _round(CHECKS[name](args.scale))
        out[name] = {"scale": args.scale, "seconds": round(time.time() - t0, 1), **res}
        print(f"\n=== {name} ({out[name]['seconds']} s)")
        if "rates" in res:
            print({k: v for k, v in res.items() if k != "rates"})
            print(pd.DataFrame(res["rates"]).round(3).to_string())
        else:
            for k, v in res.items():
                print(f"{k}: {v}")
        sys.stdout.flush()
        OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
