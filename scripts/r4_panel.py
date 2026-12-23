"""Round 4, PANEL family: development, checks, registration and the single test evaluation.

    python scripts/r4_panel.py dev        # walk-forward 1990-2008 for every design variant (about 20 minutes)
    python scripts/r4_panel.py remeasure  # final configurations in development with the revised panel test
    python scripts/r4_panel.py check      # look-ahead test of the final configuration on the real panel
    python scripts/r4_panel.py scores     # scores from 4 December 2008 on, saved but not evaluated
    python scripts/r4_panel.py register   # writes the four configurations to prereg.csv (once)
    python scripts/r4_panel.py test       # one evaluation of each registered configuration

``dev`` only uses labels realised by 28 November 2008. The design was chosen with the first version of
the panel test (``version=1``), so ``dev`` keeps using it; ``remeasure`` and ``test`` use the revised one.
Results go to reports/round4/r4_panel.json.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from gold_quant.r4 import ensemble as E  # noqa: E402
from gold_quant.r4 import harness as H  # noqa: E402
from gold_quant.r4 import models_panel as M  # noqa: E402
from gold_quant.r4.core import DEV_END, TEST_START, Panel, check_prefix_invariance, ewma_vol, refit_schedule  # noqa: E402
from gold_quant.r4.panel import load_panel  # noqa: E402

AGENT = "opus_panel"
CACHE = ROOT / "data" / "r4" / "panel_model"
PANEL_SCORES = ROOT / "reports" / "cache" / "r4" / "panel_scores"
OUT = H.REPORTS / "r4_panel.json"
FINAL = M.Config()
DEV_START = "1990-01-02"
PERIODS = {"1990-94": (DEV_START, "1994-12-31"), "1995-99": ("1995-01-01", "1999-12-31"),
           "2000-04": ("2000-01-01", "2004-12-31"), "2005-08": ("2005-01-01", str(DEV_END.date()))}
CLASSES = {"equity": ["equity"], "fx": ["fx"], "bond": ["bond"],
           "commodity": ["energy", "grain", "soft", "livestock", "metal"]}

# name -> (changes to the final configuration, models scored)
EVERY = ("linear", "trees", "average")
VARIANTS = {
    "final": ({}, M.MODELS),
    "no recency weighting": (dict(halflife=0.0), EVERY),
    "fixed prior widths": (dict(halflife=0.0, learn=False), EVERY),
    "plus class and context inputs": (dict(halflife=0.0, features=tuple(M.FEATURES)), EVERY),
    "larger trees": (dict(halflife=0.0, depth=4, trees=300, columns=0.3, leaf=0.01, l2=0.01), ("trees", "average")),
    "same coefficient for class and relative part": (dict(halflife=0.0, split=False), ("linear",)),
    "first design (class weights only, no GLS)": (
        dict(halflife=0.0, gls=False, deff=False, split=False, effects="class", learn=False), EVERY),
    "first design, prior centred on zero": (
        dict(halflife=0.0, gls=False, deff=False, split=False, effects="class", learn=False, anchor=0.0, anchor_sd=0.01), ("linear",)),
    "formula only, class and relative part reweighted": (dict(features=()), ("linear",)),
    "momentum-type features only": (dict(features=tuple(f for f in M.OWN if f in M.MOMENTUM)), ("linear",)),
    "shape features only": (dict(features=tuple(f for f in M.OWN if f not in M.MOMENTUM)), ("linear",)),
}


def write(**parts) -> None:
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    OUT.write_text(json.dumps({**old, **parts}, indent=1, default=float))


def winsorised(panel: Panel, k: float = 4.0) -> Panel:
    """Development closes with daily returns cut at ``k`` volatilities: shows how much a result
    hangs on a few days on which a currency peg broke or a contract rolled."""
    out = {}
    for a in panel.assets:
        s = panel.series(a).loc[:DEV_END]
        if len(s) > 60:
            r = np.log(s).diff()
            cap = (k * ewma_vol(r).shift(1)).fillna(1.0)
            s = np.exp(r.clip(-cap, cap).fillna(0.0).cumsum())
        out[a] = s
    return Panel(pd.DataFrame(out).reindex(columns=panel.assets), panel.meta)


def dev_row(scores: pd.DataFrame, panel: Panel, calm: Panel) -> dict:
    def ev(s, a=DEV_START, b=DEV_END, p=panel, n_boot=2):
        return H.evaluate_panel(s, p, FINAL.horizon, start=a, end=b, n_boot=n_boot, version=1)

    r = ev(scores, n_boot=1000)
    row = {"ic": r["mean_ic"], "ic_lo": r["ic_ci"][0], "ic_hi": r["ic_ci"][1], "share_positive": r["share_positive_ic"],
           "sharpe": r["timing_sharpe"], "sharpe_winsorised": ev(scores, p=calm)["timing_sharpe"]}
    for k, (a, b) in PERIODS.items():
        row[f"ic {k}"] = ev(scores, a, b)["mean_ic"]
    for k, c in CLASSES.items():
        row[f"ic {k}"] = ev(scores[[x for x in scores.columns if panel.meta.at[x, "cls"] in c]])["mean_ic"]
    return row


def departure(score: pd.DataFrame, formula: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """What a fitted score adds: the part not explained by the formula's score."""
    score = score.reindex_like(formula)
    a, b = formula.to_numpy().ravel(), score.to_numpy().ravel()
    k = np.isfinite(a) & np.isfinite(b)
    return score - (a[k] @ b[k]) / (a[k] @ a[k]) * formula, float(np.corrcoef(a[k], b[k])[0, 1])


def static_tilt(data: M.Data, cfg: M.Config) -> pd.DataFrame:
    """No timing at all: each market held at the average of its past formula values."""
    out = np.full(len(data.asset), np.nan)
    for s in refit_schedule(data.calendar[data.calendar <= DEV_END], DEV_START, cfg.every):
        rows = M.training_rows(data, s.refit, cfg)
        lo, hi = data.calendar.get_loc(s.test[0]), data.calendar.get_loc(s.test[-1])
        test = np.flatnonzero((data.slot >= lo) & (data.slot <= hi))
        n = np.bincount(data.asset[rows], minlength=len(data.assets))
        mean = np.bincount(data.asset[rows], data.trend[rows], len(data.assets)) / np.maximum(n, 1)
        out[test] = np.where(n >= cfg.min_own, mean, np.nan)[data.asset[test]]
    return M.to_frame(data, out)


def dev() -> None:
    panel = load_panel()
    data, calm = M.build_data(panel), winsorised(panel)
    raw = pd.DataFrame({a: E.trend_score(panel.series(a)) for a in panel.assets}).loc[DEV_START:DEV_END]
    table = {"formula as it is (the lead's bar)": dev_row(raw, panel, calm)}
    tilt = H.evaluate_panel(static_tilt(data, FINAL), panel, 21, start=DEV_START, end=DEV_END, n_boot=1000, version=1)
    extra = {"static_tilt": {"ic": tilt["mean_ic"], "sharpe": tilt["timing_sharpe"], "sharpe_ci": tilt["sharpe_ci"]}}
    adds, importance = {}, {}
    for name, (changes, models) in VARIANTS.items():
        t, keep = time.time(), []
        S = M.dev_walk_forward(data, M.variant(FINAL, **changes), DEV_START, models, keep)
        for k, s in S.items():
            table["formula, standardised" if k == "momentum" else f"{name}: {k}"] = dev_row(s, panel, calm)
        if name == "final":
            for k in EVERY:
                d, rho = departure(S[k], S["momentum"])
                r = H.evaluate_panel(d, panel, 21, start=DEV_START, end=DEV_END, n_boot=1000, version=1)
                adds[k] = {"ic": r["mean_ic"], "ic_lo": r["ic_ci"][0], "ic_hi": r["ic_ci"][1], "correlation_with_formula": rho}
            importance = explain(keep[-1])
        print(f"{name}: {time.time() - t:.0f} s", flush=True)
        write(development={"table": table, "what_fitting_adds": adds, "importance_2008": importance, **extra})
    print(pd.DataFrame(table).T.round(3).to_string())
    print(pd.DataFrame(adds).T.round(3).to_string())


def remeasure() -> None:
    """The final configurations once more, in development, with ``evaluate_panel`` as revised after
    the audit (returns over cash, no mutual funds or managed currencies, longer blocks). The design
    was chosen before this version existed and was not changed afterwards."""
    panel, path, out = load_panel(), CACHE / "final_dev.pkl", {}
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(M.dev_walk_forward(M.build_data(panel), FINAL, DEV_START), path)
    S = pd.read_pickle(path)
    raw = pd.DataFrame({a: E.trend_score(panel.series(a)) for a in panel.assets}).loc[DEV_START:DEV_END]
    sets = {"formula as it is (the lead's bar)": raw, **{name: S[model] for name, model in NAMES.items()}}
    sets |= {f"{name}: added to the formula": departure(S[model], S["momentum"])[0] for name, model in NAMES.items() if model != "momentum"}
    for name, s in sets.items():
        r = H.evaluate_panel(s, panel, FINAL.horizon, start=DEV_START, end=DEV_END)
        by = r.pop("by_asset").astype({"ic": float, "sharpe": float})
        out[name] = {**r, "ic_by_class": by.groupby("cls")["ic"].mean().to_dict()}
        print(f"{name:40s} {H.describe_panel(r)}", flush=True)
    write(development_revised_test=out)


def explain(fit: dict) -> dict:
    """Coefficients per standard deviation, learned prior widths and tree importance."""
    lin, trees = fit["linear"], fit["trees"]
    coef = {f"{f} ({part})": float(c) for (f, part), c in zip(lin.columns, lin.pooled)}
    metal = {f"{f} ({part})": float(c) for (f, part), c in zip(lin.columns, lin.pooled + lin.group["metal"])}
    gain = sum(pd.Series(b.feature_importance("gain"), index=trees.names) for b in trees.boosters)
    top = lambda d: dict(sorted(d.items(), key=lambda kv: -abs(kv[1]))[:12])  # noqa: E731
    return {"refit": str(fit["refit"].date()), "rows": fit["rows"], "formula_coefficient": lin.formula[2],
            "linear_pooled": top(coef), "linear_metals": top(metal), "prior_widths": lin.tau,
            "tree_gain_share": (gain / gain.sum()).sort_values(ascending=False).head(12).round(4).to_dict()}


def check() -> None:
    """Scores up to a date must not change when later data is removed. The second cut falls
    days after a refit, when some labels of the training window are not realised yet."""
    panel = load_panel()
    late = [s.refit for s in refit_schedule(panel.close.index, TEST_START, FINAL.every) if s.refit <= pd.Timestamp("2019-12-31")][-1]
    done = {}
    full = {}

    def run(p: Panel) -> pd.DataFrame:
        key = len(p.close)
        if key not in full:
            data = M.build_data(p)
            S = M.walk_forward(data, FINAL, last=min(p.close.index[-1], pd.Timestamp("2020-03-31")))
            full[key] = pd.concat({k: M.when_known(s, p) for k, s in S.items()}, axis=1)
        return full[key]

    for cut in (pd.Timestamp("2015-06-30"), late + pd.offsets.BDay(8)):
        t = time.time()
        check_prefix_invariance(run, panel, cut)
        done[str(cut.date())] = "passed"
        print(f"prefix invariance, data cut at {cut.date()}: passed ({time.time() - t:.0f} s)", flush=True)
    write(look_ahead_check=done)


def scores() -> None:
    """Walk-forward over the test period. Nothing is compared with returns here."""
    panel = load_panel()
    data, keep = M.build_data(panel), []
    S = M.walk_forward(data, FINAL, keep=keep)
    PANEL_SCORES.mkdir(parents=True, exist_ok=True)
    days = H.gold_market().close.loc[TEST_START:].index
    for name, model in NAMES.items():
        S[model].to_pickle(PANEL_SCORES / f"{AGENT}__{name}.pkl")
        g = S[model]["GOLD"].reindex(days)
        H.save_score(g, AGENT, name, {"model": model, "config": vars(FINAL), "refits": len(keep), "horizon": FINAL.horizon})
        print(f"{name:18s} gold: {g.index[0].date()} to {g.index[-1].date()}, {g.isna().sum()} missing, mean {g.mean():+.2f}, "
              f"sd {g.std():.2f}, panel {S[model].shape}")
    gold = pd.DataFrame({k: S[m]["GOLD"] for k, m in NAMES.items()})
    print("correlation of the gold scores\n", gold.corr().round(2).to_string())
    write(gold_score_correlation=gold.corr().to_dict())
    CACHE.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(keep[-1], LAST_FIT)  # explained by ``test``, because its coefficients reflect returns after 2008


LAST_FIT = CACHE / "last_fit.pkl"
NAMES = {"pooled_average": "average", "momentum_formula": "momentum", "pooled_linear": "linear", "pooled_trees": "trees"}


def register() -> None:
    base = {k: v for k, v in vars(FINAL).items()}
    success = ("Panel (question 3): 98.75% intervals of the mean IC and of the timing Sharpe above zero in the revised evaluate_panel; "
               "fitting adds something if the mean IC is above momentum_formula. Gold: Sharpe above neutral, p < 0.05.")
    H.register(AGENT, "pooled_average", 21, {"model": "average", **base},
               "Many markets share a small amount of predictability in their own price history. A model that starts from "
               "time-series momentum and learns shrunken departures from about 100 markets (average of a partially pooled "
               "linear model and boosted trees) forecasts non-precious markets and times gold better than the formula alone.",
               success, "primary")
    H.register(AGENT, "momentum_formula", 21, {"model": "momentum", "every": FINAL.every, "min_own": FINAL.min_own},
               "Reference: the unfitted 3, 6 and 12-month momentum formula through the same walk-forward standardisation. "
               "The gap to the other three is what fitting adds.",
               "Panel (question 3): 98.75% intervals of the mean IC and of the timing Sharpe above zero.")
    H.register(AGENT, "pooled_linear", 21, {"model": "linear", **base},
               "The partially pooled linear component alone carries the gain over the formula.", success)
    H.register(AGENT, "pooled_trees", 21, {"model": "trees", **base},
               "Non-linear effects that boosted trees find beyond the formula add to the linear component.", success)


def test() -> None:
    panel, out = load_panel(), {}
    for name in NAMES:
        g = H.evaluate_gold(H.load_score(AGENT, name), AGENT, name)
        r = H.evaluate_panel(pd.read_pickle(PANEL_SCORES / f"{AGENT}__{name}.pkl"), panel, 21, agent=AGENT, name=name)
        print(f"\n=== {name}\n{H.describe(g)}\n{H.describe_panel(r)}", flush=True)
        by = r.pop("by_asset").astype({"ic": float, "sharpe": float, "n": int})
        cls = by.groupby("cls").agg(markets=("ic", "size"), ic=("ic", "mean"), positive=("ic", lambda x: (x > 0).mean()), sharpe=("sharpe", "mean"))
        print(cls.round(3).to_string())
        out[name] = {"gold": {k: v for k, v in g.items() if not k.startswith("_")}, "panel": r, "panel_by_class": cls.to_dict("index"),
                     "panel_by_market": by["ic"].round(4).to_dict()}
        write(test=out)
    if LAST_FIT.exists():
        write(importance_last_refit=explain(pd.read_pickle(LAST_FIT)))


if __name__ == "__main__":
    jobs = {f.__name__: f for f in (dev, remeasure, check, scores, register, test)}
    if len(sys.argv) != 2 or sys.argv[1] not in jobs:
        sys.exit(__doc__)
    jobs[sys.argv[1]]()
