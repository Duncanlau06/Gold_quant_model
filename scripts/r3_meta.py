"""Round 3, r3_meta: meta-labeling the 200-day trend (pre-registered in reports/round3/r3_meta.md).

    python scripts/r3_meta.py

Writes reports/round3/r3_meta.json and appends a results section to reports/round3/r3_meta.md.
"""
from __future__ import annotations

import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sklearn.metrics import roc_auc_score  # noqa: E402

from gold_quant.backtest import buy_and_hold, performance, run_backtest, vol_target_weights  # noqa: E402
from gold_quant.config import HOLDOUT_START, Config  # noqa: E402
from gold_quant.data import build_dataset  # noqa: E402
from gold_quant.evaluation import (  # noqa: E402
    block_bootstrap_auc,
    bootstrap_sharpe_diff,
    deflated_sharpe,
    probabilistic_sharpe,
    sharpe,
)
from gold_quant.features import make_features, make_labels, modelling_frame  # noqa: E402
from gold_quant.r3_meta import expanding_rank, meta_walk_forward, regime_features, sizing, trend  # noqa: E402

OUT = ROOT / "reports" / "round3"
log = logging.getLogger("r3_meta")
MODELS = ["logit", "xgb", "ensemble"]
PRIMARY = "ensemble S"


def perf(bt: pd.DataFrame) -> dict:
    p = performance(bt)
    return {k: p[k] for k in ("start", "end", "cagr", "vol", "sharpe", "sortino", "max_drawdown", "calmar", "exposure", "turnover_per_year")}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    warnings.filterwarnings("ignore")
    t0 = time.time()
    cfg = Config()
    ds = build_dataset()
    assert ds.calendar[-1] < pd.Timestamp(HOLDOUT_START)

    feats = make_features(ds, cross_asset_lag=cfg.cross_asset_lag)
    labels = make_labels(ds.gld, ds.rf, cfg.horizon)
    X, lab, dropped = modelling_frame(feats, labels)
    X = X.join(regime_features(ds, cfg.cross_asset_lag).reindex(X.index))
    primary = trend(ds)
    log.info("X %s from %s, %d features, dropped %s", X.shape, X.index[0].date(), X.shape[1], dropped)

    probs, base, folds = meta_walk_forward(
        X, lab["label"], primary, models=("logit", "xgb"), horizon=cfg.horizon,
        min_train=cfg.min_train, refit_every=cfg.refit_every, embargo=cfg.embargo, seed=cfg.seed, n_jobs=1,
    )
    log.info("walk-forward done: %d folds, %.0fs", len(folds), time.time() - t0)

    prim = primary.reindex(X.index)
    long_mask = (prim == 1) & probs["ensemble"].notna()

    # ------------------------------------------------ secondary-model skill
    forecasts = {}
    y_long = lab["label"][long_mask].dropna()
    for m in MODELS:
        p = probs[m][y_long.index]
        lo, hi = block_bootstrap_auc(p, y_long, block=21, n_boot=1000)
        forecasts[m] = {"auc": roc_auc_score(y_long, p), "ci_low": lo, "ci_high": hi, "n": len(y_long),
                        "base_rate": float(y_long.mean())}
    # hit rate by rank quintile (ensemble), on days with an expanding rank
    ranks = {m: expanding_rank(probs[m], long_mask) for m in MODELS}
    q = pd.concat({"rank": ranks["ensemble"], "y": lab["label"], "fx": lab["fwd_excess"]}, axis=1)[long_mask].dropna()
    q["quint"] = np.minimum((q["rank"] * 5).astype(int), 4) + 1
    quint = q.groupby("quint").agg(n=("y", "size"), hit=("y", "mean"), mean_fwd_excess=("fx", "mean"))
    auc_year = {}
    dfy = pd.concat({"p": probs["ensemble"], "y": lab["label"]}, axis=1)[long_mask].dropna()
    for yr, g in dfy.groupby(dfy.index.year):
        if g["y"].nunique() == 2 and len(g) >= 60:
            auc_year[int(yr)] = {"auc": roc_auc_score(g["y"], g["p"]), "n": len(g), "base_rate": g["y"].mean()}

    # ------------------------------------------------ strategies
    asset_ret = ds.gld.pct_change()
    vt = vol_target_weights(asset_ret, target=0.15)
    sigs = {}
    for m in MODELS:
        for rule in ("F", "S"):
            sigs[f"{m} {rule}"] = sizing(rule, probs[m], base, prim, ranks[m]) * vt.reindex(X.index)
    sigs["ensemble L"] = sizing("L", probs["ensemble"], base, prim) * vt.reindex(X.index)
    trials = list(sigs)
    bench = {
        "trend_200d": primary.reindex(X.index),
        "trend_200d + vol target": primary.reindex(X.index) * vt.reindex(X.index),
        "buy_and_hold + vol target": vt.reindex(X.index),
    }
    start = max(s.first_valid_index() for s in sigs.values())
    log.info("common start %s", start.date())
    bts = {k: run_backtest(s.loc[start:], asset_ret, ds.rf, cfg.cost_bps, cfg.execution_lag) for k, s in {**sigs, **bench}.items()}
    bts["buy_and_hold"] = buy_and_hold(asset_ret, ds.rf)
    s0 = bts["trend_200d"].index[0]
    end = min(b.index[-1] for b in bts.values())
    bts = {k: v.loc[s0:end] for k, v in bts.items()}
    performance_tbl = {k: perf(v) for k, v in bts.items()}

    ledger = pd.read_csv(ROOT / "reports" / "trials.csv")
    trial_sharpes = ledger["sharpe"].dropna().tolist() + [performance_tbl[t]["sharpe"] for t in trials]
    n_trials = len(trial_sharpes)
    sig_tbl = {}
    for k in trials + ["trend_200d", "trend_200d + vol target", "buy_and_hold + vol target"]:
        ex = bts[k]["excess"]
        sig_tbl[k] = {
            "vs_buy_and_hold": bootstrap_sharpe_diff(ex, bts["buy_and_hold"]["excess"]),
            "vs_trend_vt": bootstrap_sharpe_diff(ex, bts["trend_200d + vol target"]["excess"]) if k != "trend_200d + vol target" else None,
            "psr": probabilistic_sharpe(ex),
            "deflated_sharpe": deflated_sharpe(ex, trial_sharpes) if k in trials else None,
        }

    # ------------------------------------------------ placebo: rotate the ensemble probabilities
    rng = np.random.default_rng(0)
    p_oos = probs["ensemble"].dropna()
    vals = p_oos.to_numpy()
    placebo = []
    real = performance_tbl[PRIMARY]["sharpe"]
    for sh in rng.integers(252, len(vals) - 252, size=200):
        pr = pd.Series(np.roll(vals, sh), index=p_oos.index).reindex(X.index)
        rk = expanding_rank(pr, (prim == 1) & pr.notna())
        s = (sizing("S", pr, base, prim, rk) * vt.reindex(X.index)).loc[start:]
        placebo.append(sharpe(run_backtest(s, asset_ret, ds.rf, cfg.cost_bps, cfg.execution_lag).loc[s0:end]["excess"].to_numpy()))
    placebo = np.asarray(placebo)
    placebo_res = {"real": real, "mean": float(placebo.mean()), "p95": float(np.percentile(placebo, 95)),
                   "p_value": float((placebo >= real).mean()), "n": len(placebo)}

    # ------------------------------------------------ sub-periods
    periods = {"2009-2012": ("2009", "2012"), "2013-2018": ("2013", "2018"), "2019-2026": ("2019", "2026")}
    sub = {}
    for name, (a, b) in periods.items():
        sub[name] = {k: perf(bts[k].loc[a:b]) for k in [PRIMARY, "ensemble F", "trend_200d + vol target", "trend_200d", "buy_and_hold"]}

    pc = sig_tbl[PRIMARY]
    crit = {
        "1_auc_ci_low_gt_0.5": forecasts["ensemble"]["ci_low"] > 0.5,
        "2_sharpe_gain_ci_low_gt_0": pc["vs_trend_vt"]["ci_low"] > 0,
        "3_deflated_sharpe_ge_0.95": pc["deflated_sharpe"] >= 0.95,
    }
    crit["success"] = all(crit.values())
    res = {
        "period": [str(s0.date()), str(end.date())], "n_trials": n_trials, "trials": trials,
        "forecasts": forecasts, "auc_by_year": auc_year, "rank_quintiles": quint.reset_index().to_dict("records"),
        "performance": performance_tbl, "significance": sig_tbl, "placebo": placebo_res, "subperiods": sub,
        "criterion": crit, "runtime_sec": time.time() - t0,
    }
    (OUT / "r3_meta.json").write_text(json.dumps(res, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    md = OUT / "r3_meta.md"
    text = md.read_text()
    marker = "\n## Results (generated by scripts/r3_meta.py)"
    keep = "\n### Interpretation (written after the results)"  # hand-written from here on
    head, _, rest = text.partition(marker)
    tail = keep + rest.split(keep, 1)[1] if keep in rest else ""
    md.write_text(head + render(res).rstrip("\n") + "\n" + tail)
    log.info("done in %.0fs; criterion %s", time.time() - t0, crit)


def render(r) -> str:
    L = ["\n## Results (generated by scripts/r3_meta.py)", "",
         f"Out-of-sample comparison window {r['period'][0]} to {r['period'][1]} (identical days for every strategy). "
         f"Trials for deflation: {r['n_trials']}.", "",
         "### Secondary model: does it separate good from bad trend longs?", "",
         "| model | AUC on trend-long days | 95% block CI | n | base rate |", "|---|---|---|---|---|"]
    for m, f in r["forecasts"].items():
        L.append(f"| {m} | {f['auc']:.3f} | {f['ci_low']:.3f} to {f['ci_high']:.3f} | {f['n']} | {f['base_rate']:.3f} |")
    L += ["", "Ensemble expanding-rank quintile vs realised outcome (trend-long days):", "",
          "| quintile | n | hit rate | mean 10d excess log return |", "|---|---|---|---|"]
    for q in r["rank_quintiles"]:
        L.append(f"| {q['quint']} | {q['n']} | {q['hit']:.3f} | {q['mean_fwd_excess']:+.4f} |")
    L += ["", "AUC by year (ensemble, trend-long days): " + ", ".join(f"{y}: {v['auc']:.2f}" for y, v in r["auc_by_year"].items()), "",
          "### Backtests (2 bp, next-close execution, T-bill cash, vol target 15% cap 1 on all meta strategies)", "",
          "| strategy | CAGR | vol | Sharpe | Sortino | max DD | Calmar | exposure | turnover/yr |", "|---|---|---|---|---|---|---|---|---|"]
    for k, p in r["performance"].items():
        L.append(f"| {k} | {p['cagr']:.1%} | {p['vol']:.1%} | {p['sharpe']:.2f} | {p['sortino']:.2f} | {p['max_drawdown']:.1%} | "
                 f"{p['calmar']:.2f} | {p['exposure']:.0%} | {p['turnover_per_year']:.1f} |")
    L += ["", "| strategy | Sharpe − buy & hold [95% CI] | Sharpe − trend+vol target [95% CI] | p (not better than trend+VT) | PSR | deflated Sharpe |",
          "|---|---|---|---|---|---|"]
    for k, s in r["significance"].items():
        a = s["vs_buy_and_hold"]
        b = s["vs_trend_vt"]
        bt = f"{b['diff']:+.3f} [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]" if b else "n/a"
        bp = f"{b['p_value_a_not_better']:.2f}" if b else "n/a"
        d = f"{s['deflated_sharpe']:.2f}" if s["deflated_sharpe"] is not None else "n/a"
        L.append(f"| {k} | {a['diff']:+.3f} [{a['ci_low']:+.3f}, {a['ci_high']:+.3f}] | {bt} | {bp} | {s['psr']:.2f} | {d} |")
    pl = r["placebo"]
    L += ["", f"Placebo (ensemble S with probabilities rotated ≥1 year, {pl['n']} runs): mean Sharpe {pl['mean']:.2f}, "
          f"95th pct {pl['p95']:.2f}; real {pl['real']:.2f}; share of placebo ≥ real {pl['p_value']:.2f}.", "",
          "### Sub-periods (Sharpe / max DD)", "", "| period | " + " | ".join(next(iter(r["subperiods"].values())).keys()) + " |",
          "|---|" + "---|" * len(next(iter(r["subperiods"].values())))]
    for name, d in r["subperiods"].items():
        L.append(f"| {name} | " + " | ".join(f"{p['sharpe']:.2f} / {p['max_drawdown']:.0%}" for p in d.values()) + " |")
    c = r["criterion"]
    L += ["", "### Pre-registered criterion (primary: ensemble S)", "",
          f"1. AUC CI lower bound > 0.5: **{c['1_auc_ci_low_gt_0.5']}**",
          f"2. Sharpe gain vs trend + vol target, CI lower bound > 0: **{c['2_sharpe_gain_ci_low_gt_0']}**",
          f"3. Deflated Sharpe ≥ 0.95: **{c['3_deflated_sharpe_ge_0.95']}**",
          f"\n**Overall: {'SUCCESS' if c['success'] else 'NOT MET'}**", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
