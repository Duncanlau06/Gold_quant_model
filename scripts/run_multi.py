"""Multi-asset test: run every trial of reports/multi/PREREG.md.

    python scripts/run_multi.py [--refresh]

Writes reports/multi/results.json, and tables.md.
"""
import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gold_quant import multi as m  # noqa: E402
from gold_quant.backtest import buy_and_hold, performance, run_backtest, trend_signal, vol_target_weights  # noqa: E402
from gold_quant.evaluation import EULER_GAMMA, bootstrap_sharpe_diff, sharpe  # noqa: E402

OUT = ROOT / "reports" / "multi"
KEEP = ["cagr", "vol", "sharpe", "max_drawdown", "calmar", "turnover_per_year"]
PERIODS_ = [("2008-12", "2012"), ("2013", "2018"), ("2019", "2022"), ("2023", "2026")]


def table(rows: dict, digits=3) -> str:
    df = pd.DataFrame(rows).T
    head = "| |" + "|".join(map(str, df.columns)) + "|\n|---|" + "---|" * df.shape[1] + "\n"
    fmt = lambda v: f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    return head + "\n".join(f"| {i} |" + "|".join(fmt(v) for v in r) + "|" for i, r in zip(df.index, df.to_numpy()))


def pooled_auc(prices, rf):
    p, y = m.pooled_probs(prices, rf)
    return m.mean_within_asset_auc(p.loc[m.EVAL_START:], y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    prices, rf = m.load_universe(refresh=ap.parse_args().refresh)
    R = prices.pct_change(fill_method=None)
    ones, tr = None, m.trend(prices)
    W = {
        "M0": m.size(R, ones),
        "M1": m.size(R, tr),
        "M2": m.size(R, m.trend(prices, short=True), scale_on_signal=True),
        "M3": m.size(R, tr, gross_cap=2.0),
        "M4": m.size(R, m.momentum(prices)),
    }
    bt = {k: m.run_portfolio(w, R, rf) for k, w in W.items()}
    gold = prices["GLD"].dropna()
    gr = gold.pct_change()
    bt["gold trend+VT"] = run_backtest(trend_signal(gold) * vol_target_weights(gr), gr, rf).loc[m.EVAL_START:]
    bt["gold buy & hold"] = buy_and_hold(gr, rf, start=m.EVAL_START)
    bt["SPY buy & hold"] = buy_and_hold(R["SPY"], rf, start=m.EVAL_START)
    ex = pd.DataFrame({k: b["excess"] for k, b in bt.items()})

    perf = {k: {c: performance(b.assign(asset_ret=b["ret"]))[c] for c in KEEP} | {"avg_net": b["position"].mean()} for k, b in bt.items()}
    res = {"data": {"start": str(ex.index[0].date()), "end": str(ex.index[-1].date()), "days": len(ex),
                    "sha256": hashlib.sha256(prices.round(6).to_csv().encode()).hexdigest()},
           "performance": perf}

    g = "gold trend+VT"
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:  # the slow parts, side by side
        auc = pool.submit(pooled_auc, prices, rf)
        vs_gold = {k: pool.submit(bootstrap_sharpe_diff, ex[k], ex[g]) for k in W}
        vs_m0 = pool.submit(bootstrap_sharpe_diff, ex["M1"], ex["M0"])
        res["A_vs_gold"] = {k: f.result() for k, f in vs_gold.items()}
        res["M1_vs_M0"] = vs_m0.result()
        res["C_pooled_auc"] = auc.result()
    res["B_alpha_over_M0"] = {k: m.alpha(ex[k], ex["M0"]) for k in ("M1", "M2", "M3", "M4")}
    static = pd.DataFrame({a: R[a] - rf for a in ("SPY", "IEF", "GLD")}).loc[m.EVAL_START:]
    res["alpha_over_SPY_IEF_GLD"] = {k: m.alpha(ex[k], static) for k in W}
    n = 4
    z = (1 - EULER_GAMMA) * norm.ppf(1 - 1 / n) + EULER_GAMMA * norm.ppf(1 - 1 / (n * np.e))
    res["luck_hurdle_appraisal_ratio"] = z * np.sqrt(252 / len(ex))

    rob = {"base": bt["M1"], "3x costs": m.run_portfolio(W["M1"], R, rf, m.COST_BPS * 3),
           "one day later": m.run_portfolio(W["M1"], R, rf, lag=2)}
    rob |= {f"rebalance day {o}": m.run_portfolio(W["M1"], R, rf, offset=o) for o in range(1, 5)}
    sharpes = {k: {"M1": sharpe(b["excess"])} for k, b in rob.items()}
    for c in m.UNIVERSE:
        cl = {k: v for k, v in m.UNIVERSE.items() if k != c}
        cols = [a for v in cl.values() for a in v]
        sharpes[f"without {c}"] = {
            k: sharpe(m.run_portfolio(m.size(R[cols], s, cl), R[cols], rf)["excess"])
            for k, s in (("M1", tr[cols]), ("M0", None))}
    res["robustness_sharpe"] = sharpes
    res["subperiod_sharpe"] = {f"{a} to {b}": {k: sharpe(ex[k].loc[a:b]) for k in ex} for a, b in PERIODS_}
    res["correlation_with_M1"] = ex.corr()["M1"].to_dict()
    held = bt["M1"].attrs["held"]
    res["M1_avg_weight_by_class"] = {c: float(held[a].sum(axis=1).mean()) for c, a in m.UNIVERSE.items()}

    # Post hoc, not in PREREG.md: the exact gold rule on each asset held alone.
    single = {}
    for a in m.ASSETS:
        r = prices[a].dropna().pct_change()
        s = run_backtest(trend_signal(prices[a].dropna()) * vol_target_weights(r), r, rf, m.COST_BPS[a]).loc[m.EVAL_START:]
        h = buy_and_hold(r, rf).loc[s.index[0]:]
        single[a] = {"buy & hold": sharpe(h["excess"]), "gold rule": sharpe(s["excess"]),
                     "max DD held": performance(h)["max_drawdown"], "max DD rule": performance(s)["max_drawdown"]}
    res["posthoc_gold_rule_per_asset"] = single

    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=float))
    diff = {k: {"diff": v["diff"], "low": v["ci_low"], "high": v["ci_high"]} for k, v in res["A_vs_gold"].items()}
    al = {k: {"alpha/yr": v["alpha_annual"], "t": v["t"], "appraisal": v["appraisal_ratio"]} for k, v in res["B_alpha_over_M0"].items()}
    rows = {k: {"M1": v["M1"], "M0": v.get("M0", "")} for k, v in sharpes.items()}
    md = [f"# Multi-asset test: tables\n\nGenerated by `scripts/run_multi.py`. {res['data']['start']} to {res['data']['end']}.",
          "## Performance", table(perf), "## Sharpe minus gold trend + vol target (95% interval)", table(diff),
          "## Alpha over M0", table(al), "## M1 Sharpe, robustness", table(rows),
          "## Sharpe by period", table(res["subperiod_sharpe"], 2),
          "## Pooled forecast: within-asset AUC",
          "{auc:.3f} [{ci_low:.3f}, {ci_high:.3f}]".format(**res["C_pooled_auc"]), table({"AUC": res["C_pooled_auc"]["per_asset"]}),
          "## Post hoc: the gold rule on each asset alone (Sharpe, worst drawdown)", table(single, 2)]
    (OUT / "tables.md").write_text("\n\n".join(md) + "\n")
    print("\n\n".join(md))
    print({k: res[k] for k in ("M1_vs_M0", "luck_hurdle_appraisal_ratio", "alpha_over_SPY_IEF_GLD", "correlation_with_M1", "M1_avg_weight_by_class")})
    ex.to_csv(ROOT / "data" / "multi_excess.csv")


if __name__ == "__main__":
    main()
