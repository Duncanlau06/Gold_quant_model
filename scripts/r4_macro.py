"""Develop, register and evaluate the round-4 macro family.

    python scripts/r4_macro.py dev        # development period only: compare the designs on gold
    python scripts/r4_macro.py signs      # expected signs without inputs that were defined later (before December 2008 only)
    python scripts/r4_macro.py panel      # development period only: the same designs on other markets (8 minutes)
    python scripts/r4_macro.py null       # the primary on simulated random-walk prices: bias and sampling error
    python scripts/r4_macro.py check      # scores up to June 2015 must not depend on later data
    python scripts/r4_macro.py register   # write the chosen configurations to prereg.csv (once)
    python scripts/r4_macro.py evaluate   # one recorded look per configuration, saves the scores
    python scripts/r4_macro.py describe   # learned weights, after the evaluation
    python scripts/r4_macro.py calibrate  # how often would a random walk have given the recorded ICs?

Results go to reports/round4/r4_macro.json.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from gold_quant.r4 import ensemble as E  # noqa: E402
from gold_quant.r4 import harness as H  # noqa: E402
from gold_quant.r4 import models_macro as M  # noqa: E402
from gold_quant.data import load_fred  # noqa: E402
from gold_quant.r4.core import DEV_END, check_prefix_invariance, ewma_vol, forward_targets, refit_schedule, to_score  # noqa: E402
from gold_quant.r4.panel import load_panel  # noqa: E402

AGENT = "opus_macro"
OUT = ROOT / "reports" / "round4" / "r4_macro.json"
DEV_FIRST = "1990-01-02"  # six years of stand-in labels before the first forecast
WINDOWS = {"stand-in 1990-2000": (DEV_FIRST, "2000-08-29"), "gold 2000-2008": ("2000-08-30", str(DEV_END.date()))}

# Declared before any of them was run.
S = M.Spec
VARIANTS: dict[str, M.Spec] = {
    # expected signs only
    "signed": S("signed"),
    "signed, all past": S("signed", window=None),
    "signed, themes": S("signed", levels=("group", "theme")),
    # shrunken univariate forecasts: how strong a prior?
    "shrunk 60": S(prior_months=60),
    "shrunk 400": S(prior_months=400),
    "shrunk 1100": S(prior_months=1100),
    # one change at a time from "shrunk 400"
    "shrunk 400, all past": S(window=None),
    "shrunk 400, signed only": S(unsigned=False),
    "shrunk 400, no groups": S(levels=()),
    "shrunk 400, themes": S(levels=("group", "theme")),
    # one slope per group of signed features
    "group 400": S("group"),
    # no priors
    "vote": S("vote"),
    "ridge 400": S("ridge"),
    "pls 1": S("pls"),
    "pls 2": S("pls", components=2),
    # added after the first run on gold and the study on other markets (stage "panel")
    "bayes": S("bayes"),
    "bayes, no theory": S("bayes", theory_ic=0.0),
}
DEFAULT = "shrunk 400"
RULE = ("Primary = 'shrunk 400' (5-year z-scores, groups, prior spread of 0.05 for true slopes), chosen from theory. It is replaced "
        "only by a variant whose IC is higher in both development windows and higher in the pooled one by more than one "
        "bootstrap standard error of the paired difference.")


# ----------------------------------------------------------------- development
def paired_ic(a: pd.Series, b: pd.Series, y: pd.Series, block: int = 63, n_boot: int = 1000, seed: int = 0) -> dict:
    """Difference of two rank correlations with the same outcomes, resampled together."""
    d = pd.concat({"a": a, "b": b, "y": y}, axis=1).dropna()
    r = np.column_stack([stats.rankdata(d[c]) for c in d])
    rng = np.random.default_rng(seed)
    n, k = len(r), int(np.ceil(len(r) / block))
    gap = lambda x: np.corrcoef(x[:, 0], x[:, 2])[0, 1] - np.corrcoef(x[:, 1], x[:, 2])[0, 1]  # noqa: E731
    draws = [gap(r[(rng.integers(0, n - block + 1, k)[:, None] + np.arange(block)).ravel()[:n]]) for _ in range(n_boot)]
    return {"diff": float(gap(r)), "se": float(np.std(draws))}


def development(data: M.MacroData) -> dict:
    data = data.truncate(DEV_END)
    market = H.Market(data.close, data.rf)
    y = forward_targets(data.close, M.HORIZON, data.rf)["y"]
    trend = E.trend_score(data.close)
    Z = {w: M.zscores(data.X, w) for w in {v.window for v in VARIANTS.values()}}
    scores = {k: M.walk_forward(data, v, DEV_FIRST, Z[v.window]) for k, v in VARIANTS.items()}
    scores["committee"] = sum(scores[k] for k in ("shrunk 400", "ridge 400", "pls 2")) / 3
    # Does the stand-in history help? Same model trained on gold alone, compared where that is possible.
    late = "2003-09-02"
    scores["shrunk 400, gold rows only"] = M.walk_forward(data, S(proxy_weight=0.0), late, Z[1260])
    rows = {}
    for name, s in scores.items():
        row = {}
        for label, (a, b) in WINDOWS.items():
            a = max(pd.Timestamp(a), s.index[0])
            if a >= pd.Timestamp(b):
                continue
            m = H.score_metrics(s, M.HORIZON, market, a, b, rotations=0)
            row[label] = {"ic": m["ic_21"]["ic"], "lo": m["ic_21"]["lo"], "hi": m["ic_21"]["hi"],
                          "gain": m["vs neutral"]["diff"], "sharpe": m["performance"]["model"]["sharpe"],
                          "neutral": m["performance"]["neutral"]["sharpe"],
                          "turnover": m["performance"]["model"]["turnover_per_year"]}
        row["pooled ic"] = H.rank_ic(s, y.reindex(s.index), 21)["ic"]
        row["vs default"] = paired_ic(s, scores[DEFAULT].reindex(s.index), y.reindex(s.index))
        row["corr default"] = float(s.corr(scores[DEFAULT]))
        row["corr trend"] = float(s.corr(trend.reindex(s.index)))
        row["corr trend, gold"] = float(s.loc["2000-08-30":].corr(trend.loc["2000-08-30":]))
        rows[name] = row
    late_ic = {k: H.rank_ic(scores[k].loc[late:], y.loc[late:], 21) for k in ("shrunk 400", "shrunk 400, gold rows only", "signed")}
    scores = pd.DataFrame(scores)
    return {"variants": rows, "n_variants": len(rows), "rule": RULE, "gold rows only from": late, "late ic": late_ic,
            "survey ic": survey_ic(scores), "_scores": scores}


def survey_ic(scores: pd.DataFrame) -> dict:
    """The same scores against the monthly BLS gold-ore price, which owes nothing to mining shares.
    It is collected about ten days into the month, so the score of the 10th meets the change to the next month."""
    change = np.log(load_fred("WPU10210501", M.FRED_START, M.CACHE).loc[: str(DEV_END.date())].dropna()).diff().shift(-1).dropna()
    at = scores.index.searchsorted(change.index + pd.Timedelta(days=9), side="right") - 1
    monthly = scores.iloc[np.maximum(at, 0)].set_axis(change.index).loc[lambda d: d.index >= scores.index[0]]
    spans = {"1990-2000": ("1990-01-01", "2000-07-31"), "2000-2008": ("2000-09-01", "2008-10-31")}
    return {k: monthly.loc[a:b].corrwith(change.loc[a:b], method="spearman").round(4).dropna().to_dict() for k, (a, b) in spans.items()}


def strict_signs(data: M.MacroData) -> dict:
    """Descriptive, before December 2008 only: ``expected_signs`` without the inputs that were defined or
    first published later. Uses ``harness.score_metrics``; the registered configuration does not change."""
    data, out = data.truncate(DEV_END), {}
    market, y = H.Market(data.close, data.rf), forward_targets(data.close, M.HORIZON, data.rf)["y"]
    strict = data.table.assign(sign=data.table["sign"].where(~data.table.index.isin(M.DEFINED_LATER), 0))
    for name, table in {"38 signs, as registered": data.table, "33 signs, strict reading": strict}.items():
        s = M.walk_forward(replace(data, table=table), M.CONFIGS["expected_signs"], DEV_FIRST)
        row = {"signs": int((table["sign"] != 0).sum()), "pooled ic": H.rank_ic(s, y.reindex(s.index), 63)["ic"]}
        for w, (a, b) in WINDOWS.items():
            m = H.score_metrics(s, M.HORIZON, market, a, b, rotations=0)
            row[w] = {"ic": m["ic_21"]["ic"], "lo": m["ic_21"]["lo"], "hi": m["ic_21"]["hi"], "gain vs neutral": m["vs neutral"]["diff"]}
        out[name] = row
    return out


def late_report(data: M.MacroData, public: str = "2009-10-20") -> dict:
    """How much the scores move if the disaggregated positioning report does not exist until its history
    was published. Scores only: nothing is compared with a return."""
    Z, out = M.zscores(data.X), {}
    blank = Z.copy()
    blank.loc[blank.index < public, ["gld_cot_mm_net_z", "gld_cot_mm_net_chg4", "gld_cot_producer_net_z"]] = np.nan
    for name, spec in M.CONFIGS.items():
        a, b = M.walk_forward(data, spec, Z=Z), M.walk_forward(data, spec, Z=blank)
        early = a.index < public
        gap = (a - b).abs()
        out[name] = {"test days before it was public": int(early.sum()), "largest change then": float(gap[early].max()),
                     "mean change then": float(gap[early].mean()), "largest change later": float(gap[~early].max()), "correlation": float(a.corr(b))}
    return out


def show_development(d: dict) -> None:
    lines = []
    for k, r in d["variants"].items():
        cells = [k]
        for w in WINDOWS:
            x = r.get(w)
            cells += [f"{x['ic']:+.3f} [{x['lo']:+.2f},{x['hi']:+.2f}]", f"{x['gain']:+.2f}", f"{x['turnover']:.1f}"] if x else ["", "", ""]
        cells += [f"{r['pooled ic']:+.3f}", f"{r['vs default']['diff']:+.3f} ({r['vs default']['se']:.3f})",
                  f"{r['corr default']:.2f}", f"{r['corr trend']:.2f}", f"{r['corr trend, gold']:.2f}"]
        lines.append(cells)
    head = ["variant", "IC stand-in", "gain", "turn", "IC gold", "gain", "turn", "pooled IC", "vs default (se)", "corr def", "corr trend", "(gold)"]
    print(pd.DataFrame(lines, columns=head).to_string(index=False))
    for k, v in d["late ic"].items():
        print(f"from {d['gold rows only from']}: {k:28s} IC {v['ic']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]")
    print("IC against monthly survey prices\n", pd.DataFrame(d["survey ic"]).reindex(d["variants"]).round(3).to_string())


# ------------------------------------------------- other markets, development only
# Gold's development period is short and one-sided. Which way of combining many macro features works can
# also be judged on markets that are not precious metals. No expected signs here: they are about gold.
FLAT = dict(prior_ic=0.0, theory_ic=0.0, proxy_weight=1.0)
PANEL_DESIGNS = {
    "shrunk 400": S(**FLAT),
    "shrunk 400, all past": S(window=None, **FLAT),
    "shrunk 400, no groups": S(levels=(), **FLAT),
    "shrunk 400, themes": S(levels=("group", "theme"), **FLAT),
    "vote": S("vote", **FLAT),
    "ridge 400": S("ridge", **FLAT),
    "ridge 4000": S("ridge", prior_months=4000, **FLAT),
    "pls 2": S("pls", components=2, **FLAT),
    "bayes, no theory": S("bayes", **FLAT),
    "bayes, no theory, 5%": S("bayes", prior_r2=0.05, **FLAT),
}
PANEL_FIRST = "1993-01-04"
PANEL_WINDOWS = {"1993-2008": (PANEL_FIRST, DEV_END), "1993-2000": (PANEL_FIRST, "2000-12-29"), "2001-2008": ("2001-01-02", DEV_END)}


def implied_move(Z: np.ndarray, move: np.ndarray, days: pd.DatetimeIndex, first, n0: float = 400.0, every: int = 21):
    """Walk-forward ridge of a market's own past 63-day move on the same day's macro features. Returns the
    move the features imply, and that move minus the actual one, both as scores."""
    fitted = pd.Series(np.nan, index=days[days >= first])
    gap = fitted.copy()
    Z, ok = np.nan_to_num(Z), np.isfinite(move)
    for split in refit_schedule(days, first, every):
        r = np.flatnonzero(ok[: days.searchsorted(split.refit)])
        rows, mean, mu = days.get_indexer(split.test), Z[r].mean(0), move[r].mean()
        C = Z[r] - mean
        b = np.linalg.solve(C.T @ C / 21 + n0 * np.eye(C.shape[1]), C.T @ (move[r] - mu) / 21)
        train, test = C @ b, (Z[rows] - mean) @ b
        fitted.loc[split.test] = to_score(test, train)
        gap.loc[split.test] = to_score(test - (move[rows] - mu), train - (move[r] - mu))
    return fitted, gap


def panel_scores(data: M.MacroData, panel) -> dict[str, dict[str, pd.Series]]:
    """Scores of every design for every tradable non-precious market with enough history before the test period."""
    data = data.truncate(DEV_END)
    cols = [c for c in M.early_features().columns if c in data.table.index]  # features that owe nothing to gold's price
    X, table = data.X[cols], data.table.loc[cols].assign(sign=0)
    Z = {w: M.zscores(X, w) for w in {v.window for v in PANEL_DESIGNS.values()}}
    out: dict[str, dict] = {k: {} for k in [*PANEL_DESIGNS, "implied move", "gap to implied move", "own 63-day move"]}
    for a in panel.assets:
        if bool(panel.meta.at[a, "precious"]) or panel.meta.at[a, "cls"] in ("vol", "crypto"):
            continue
        s = panel.series(a)
        s = s[s.index.isin(X.index)].loc["1984-01-03":]
        if len(s) < 756 + 504:
            continue
        first, lp = max(pd.Timestamp(PANEL_FIRST), s.index[756]), np.log(s)
        F = X.reindex(s.index)  # leave out the market's own return under another name, as for gold
        own = pd.DataFrame({h: F.corrwith(lp.diff(h), method="spearman") for h in (21, 63, 126, 252)}).abs().max(axis=1)
        keep = own.index[~(own >= 0.60)]
        d = M.MacroData(X[keep], s, pd.Series(0.0, s.index), pd.Series(False, s.index), table.loc[keep])
        for k, v in PANEL_DESIGNS.items():
            out[k][a] = M.walk_forward(d, v, first, Z[v.window][keep])
        move = (lp.diff(63) / (ewma_vol(lp.diff()) * np.sqrt(63))).clip(-3, 3)
        z = Z[1260][keep].reindex(s.index).to_numpy(float)
        out["implied move"][a], out["gap to implied move"][a] = implied_move(z, move.to_numpy(), s.index, first)
        out["own 63-day move"][a] = move.loc[first:]
    mean = lambda names: {a: sum(out[k][a] for k in names) / len(names) for a in out["vote"]}  # noqa: E731
    out["committee"] = mean(["shrunk 400", "ridge 4000", "pls 2"])
    out["bayes, no theory + implied move"] = mean(["bayes, no theory", "implied move"])
    return out


def compare_on_panel(scores: dict, panel, start, end, ref: str = DEFAULT, n_boot: int = 600) -> dict:
    """Mean rank IC over the harness's skill markets, on its returns (over T-bills where a market has to be paid
    for), the paired difference from ``ref`` with a standard error from resampling dates, and the IC that is
    left once the market's own trend is held fixed."""
    rank = lambda s: (s.rank() - s.rank().mean()) / s.rank().std()  # noqa: E731
    plain, partial = ({k: {} for k in scores} for _ in range(2))
    for a in [m for m in H.skill_markets(panel) if m in scores[ref]]:
        close, rf = panel.series(a).loc[: pd.Timestamp(end)], H.cash_returns() if panel.meta.at[a, "funded"] else None
        d = pd.DataFrame({k: v[a] for k, v in scores.items()}).loc[start:end]
        d["y"], d["trend"] = forward_targets(close, 21, rf, skip=1)["y"].reindex(d.index), E.trend_score(close).reindex(d.index)
        r = d.dropna().apply(rank)
        if len(r) < 252:
            continue
        rest = r.sub(np.outer(r["trend"], r.corrwith(r["trend"])))
        for k in scores:
            plain[k][a] = r[k] * r["y"]
            partial[k][a] = rest[k] * rest["y"] / (rest[k].std() * rest["y"].std())
    day = lambda x: pd.DataFrame(x).sort_index()  # noqa: E731
    count = day(plain[ref]).notna().sum(axis=1).to_numpy()
    P, Q = ({k: day(v).sum(axis=1).to_numpy() for k, v in x.items()} for x in (plain, partial))
    rng = np.random.default_rng(0)
    draws = [H.stationary_indices(len(count), 63, rng) for _ in range(n_boot)]
    se = lambda x: float(np.std([x[j].sum() / count[j].sum() for j in draws]))  # noqa: E731
    ic = lambda x: float(x.sum() / count.sum())  # noqa: E731
    return {k: {"ic": ic(P[k]), "se": se(P[k]), "vs reference": ic(P[k] - P[ref]), "vs reference se": se(P[k] - P[ref]),
                "given trend": ic(Q[k]), "given trend se": se(Q[k])} for k in scores}


def panel_study(data: M.MacroData) -> dict:
    panel = load_panel().truncate(DEV_END)
    scores = panel_scores(data, panel)
    pd.to_pickle(scores, M.CACHE / "panel_dev_scores.pkl")
    out = {w: compare_on_panel(scores, panel, *span) for w, span in PANEL_WINDOWS.items()}
    full = {k: H.evaluate_panel(pd.DataFrame(v).sort_index(), panel, 21, start=PANEL_FIRST, end=DEV_END, n_boot=1000) for k, v in scores.items()}
    out["harness"] = {k: {"ic": r["mean_ic"], "lo": r["ic_ci"][0], "hi": r["ic_ci"][1], "p": r["ic_p"], "share positive": r["share_positive_ic"],
                          "timing sharpe": r["timing_sharpe"], "sharpe lo": r["sharpe_ci"][0], "sharpe hi": r["sharpe_ci"][1]}
                      for k, r in full.items()}
    return {"n_markets": full[DEFAULT]["n_assets"], "n_designs": len(scores), **out}


def show_panel(d: dict) -> None:
    for w in PANEL_WINDOWS:
        t = pd.DataFrame(d[w]).T
        cell = lambda a, b: [f"{x:+.4f} ({y:.4f})" for x, y in zip(t[a], t[b])]  # noqa: E731
        print(f"\n{d['n_markets']} other markets, {w}\n", pd.DataFrame({
            "IC (se)": cell("ic", "se"), "minus reference (se)": cell("vs reference", "vs reference se"),
            "given own trend (se)": cell("given trend", "given trend se")}, index=t.index).to_string())
    print("\nharness, 1993-2008\n", pd.DataFrame(d["harness"]).T.astype(float).round(4).to_string())


# ---------------------------------------------------------- no predictability at all
def null_study(data: M.MacroData, n: int = 100, seed: int = 0) -> dict:
    """The primary with the real features and prices that are random walks. No return of gold is used. The
    mean shows whether the procedure is biased, the spread how far luck alone moves an IC in each window."""
    rng, spec, Z = np.random.default_rng(seed), M.CONFIGS[M.PRIMARY], M.zscores(data.X)
    windows = {**WINDOWS, "test 2008-2026": (str(H.TEST_START.date()), str(H.AS_OF.date()))}
    ics = []
    for _ in range(n):
        walk = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, len(data.close)))), data.close.index)
        fake = replace(data, close=walk, rf=data.rf * 0.0)
        s = M.walk_forward(fake, spec, DEV_FIRST, Z)
        y = forward_targets(walk, M.HORIZON)["y"]
        ics.append({k: s.loc[a:b].corr(y.loc[a:b], method="spearman") for k, (a, b) in windows.items()})
    t = pd.DataFrame(ics)
    return {k: {"mean": float(v.mean()), "sd": float(v.std()), "q05": float(v.quantile(0.05)), "q95": float(v.quantile(0.95)), "n": n}
            for k, v in t.items()}


# --------------------------------------------------- registration and the test period
REGISTER = {
    "bayes_groups": (
        "primary",
        "The state of rates, the dollar, money, credit, positioning, flows, events and volatility says something about gold's next "
        "month that gold's own trend does not. A regression with little and equal room for each economic group learns it from 1984 on "
        "without being told any sign.",
        "Rank IC at 21 days above zero and Sharpe above neutral, both one-sided p < 0.05. Development gives little hope: IC +0.04 on the "
        "1990-2000 stand-in, -0.09 on gold 2000-2008, neither distinguishable from zero."),
    "expected_signs": (
        "secondary",
        "Economic theory alone, 38 expected signs averaged within and across groups with nothing fitted, forecasts gold's next month.",
        "Rank IC above zero, one-sided p < 0.05. Development points the other way: -0.05 on the stand-in, -0.13 on gold."),
    "shrunk_slopes": (
        "secondary",
        "Slopes that start at the expected signs and move with the data beat both theory alone and the regression without signs.",
        "Rank IC above zero with p < 0.05, and above that of both other configurations. Development: -0.03 and -0.13."),
}


# Why the numbers of 23 December, 00:06 UTC, were replaced. The settings are the registered ones.
# Reason of the third evaluation. The second one, at 04:22 UTC on 23 December 2026: "positioning reports,
# CPI, PPI and Treasury statement were used before publication on 35 test days".
BUGFIX = "three features used the disaggregated positioning report before its first publication (220 test days)"

USED = {  # the fields of ``Spec`` that each registered kind reads, besides those all of them read
    "bayes": ("prior_r2", "theory_ic", "proxy_weight"),
    "signed": ("levels",),
    "shrunk": ("prior_ic", "prior_months", "levels", "unsigned", "proxy_weight"),
}


def parameters(name: str, table: pd.DataFrame) -> dict:
    spec = asdict(M.CONFIGS[name])
    t = table[table["sign"] != 0] if spec["kind"] == "signed" else table
    return {k: spec[k] for k in ("kind", "window", "horizon", "every", *USED[spec["kind"]])} | {
        "features": len(t), "groups": int(t["group"].nunique()), "expected signs": int((t["sign"] != 0).sum()),
        "history": "from December 1983, stand-in for gold until August 2000"}


def register(data: M.MacroData) -> None:
    for name, (role, hypothesis, success) in REGISTER.items():
        params = parameters(name, data.table)
        H.register(AGENT, name, M.HORIZON, params, hypothesis, success, role)
        print("registered", name, role, params)


def check(data: M.MacroData, cutoff: str = "2015-06-30") -> dict:
    run = lambda d: pd.DataFrame({k: M.walk_forward(d, v) for k, v in M.CONFIGS.items()})  # noqa: E731
    check_prefix_invariance(run, data, cutoff)
    s = run(data)
    days = H.gold_market().close.loc[H.TEST_START:].index
    missing = s.reindex(days).isna().sum()
    print(f"scores up to {cutoff} do not depend on later data; test days without a score: {missing.to_dict()}")
    return {"prefix invariance": f"passed at {cutoff}", "missing test days": missing.to_dict()}


def evaluate(data: M.MacroData) -> dict:
    out = {}
    for name, spec in M.CONFIGS.items():
        score = M.walk_forward(data, spec)
        H.save_score(score, AGENT, name, {"role": REGISTER[name][0], **parameters(name, data.table)})
        m = H.evaluate_gold(score, AGENT, name, bugfix=BUGFIX)
        print(f"\n=== {name}\n{H.describe(m)}")
        out[name] = {k: v for k, v in m.items() if not k.startswith("_")}
    return out


# --------------------------------------------- the recorded ICs against random walks
def null_p_values(n: int = 4000, seed: int = 5) -> dict:
    """Share of random-walk prices on which a saved score would have reached its latest IC in the ledger."""
    ledger = pd.read_csv(H.REPORTS / "ledger.csv").query("agent == @AGENT").drop_duplicates("name", keep="last").set_index("name")["ic"]
    S = pd.DataFrame({k: H.load_score(AGENT, k).clip(-3, 3) for k in ledger.index}).iloc[: -M.HORIZON]
    z = S.rank()
    z = ((z - z.mean()) / z.std(ddof=0) / len(z)).to_numpy()
    days, rng, ics = pd.bdate_range("2000-01-03", periods=len(S) + 120 + M.HORIZON), np.random.default_rng(seed), []
    for _ in range(n):
        y = forward_targets(pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, len(days)))), days), M.HORIZON)["y"]
        r = stats.rankdata(y.to_numpy()[120 : -M.HORIZON])
        ics.append((r - r.mean()) / r.std() @ z)
    ics = np.array(ics)
    t = ics / ics.std(0)
    best = (ledger.to_numpy() / ics.std(0)).max()
    return {"sd": dict(zip(ledger.index, ics.std(0).tolist())), "p": dict(zip(ledger.index, (ics >= ledger.to_numpy()).mean(0).tolist())),
            "p of the best of all": float((t.max(1) >= best).mean()), "n": n}


# ------------------------------------------------------ what was learned (descriptive)
def learned(data: M.MacroData) -> dict:
    """Weights of the primary, read only after every registered evaluation is in the ledger."""
    ledger = pd.read_csv(H.REPORTS / "ledger.csv")
    missing = set(M.CONFIGS) - set(ledger.loc[ledger["agent"] == AGENT, "name"])
    if missing:
        raise SystemExit(f"not evaluated yet: {sorted(missing)}")
    Z, trace = M.zscores(data.X).reindex(data.close.index), []
    M.walk_forward(data, M.CONFIGS[M.PRIMARY], Z=Z, trace=trace)
    B = pd.DataFrame({d: b for d, b in trace}).T
    sign, out = data.table["sign"], {}
    for day in (B.index[0], *(B.index[B.index.searchsorted(pd.Timestamp(d))] for d in ("2014-12-31", "2020-12-31")), B.index[-1]):
        part = (Z.loc[:day].fillna(0.0) * B.loc[day]).T.groupby(data.table["theme"]).sum().T
        size = part.std() / part.std().sum()
        on = sign != 0
        out[str(day.date())] = {
            "forecast sd": float(part.sum(axis=1).std()), "share by theme": size.sort_values(ascending=False).round(3).to_dict(),
            "expected signs confirmed": float((np.sign(B.loc[day][on]) == sign[on]).mean()),
            "largest": B.loc[day].reindex(B.loc[day].abs().sort_values(ascending=False).index[:12]).round(4).to_dict()}
    out["rank correlation of first and last weights"] = float(B.iloc[0].corr(B.iloc[-1], method="spearman"))
    return out


# --------------------------------------------------------------------- results
def update_json(**parts) -> None:
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    old.update(parts)
    OUT.write_text(json.dumps(old, indent=1, default=lambda x: float(x) if isinstance(x, np.floating) else str(x)))


def main(stage: str) -> None:
    t = time.time()
    data = M.load_data()
    if stage == "dev":
        d = development(data)
        show_development(d)
        d.pop("_scores").to_pickle(M.CACHE / "dev_scores.pkl")
        update_json(development=d)
    elif stage == "signs":
        d = {"strict reading of amendment 2, before December 2008 only": strict_signs(data),
             "late positioning report, scores only": late_report(data)}
        print(json.dumps(d, indent=1))
        update_json(signs=d)
    elif stage == "panel":
        d = panel_study(data)
        show_panel(d)
        update_json(other_markets=d)
    elif stage == "null":
        d = null_study(data)
        print(pd.DataFrame(d).T.round(3).to_string())
        update_json(simulated_prices=d)
    elif stage == "check":
        update_json(checks=check(data))
    elif stage == "register":
        register(data)
    elif stage == "evaluate":
        update_json(test=evaluate(data))
    elif stage == "describe":
        d = learned(data)
        print(json.dumps(d, indent=1))
        update_json(learned_weights_descriptive=d)
    elif stage == "calibrate":
        d = null_p_values()
        print(json.dumps(d, indent=1))
        update_json(p_against_random_walks=d)
    else:
        raise SystemExit(__doc__)
    print(f"{stage}: {time.time() - t:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
