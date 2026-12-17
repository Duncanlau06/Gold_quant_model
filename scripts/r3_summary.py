"""Round 3: put every agent's strategy Sharpe ratios on one deflation basis.

Each round-3 experiment deflated its Sharpe ratios against its own trial count, and the
counts differ (13 to 66). Selection bias depends on how many configurations were tried in
total, so this script pools every trial from rounds 1-3 and recomputes, for each
experiment's best strategy, the probability that its true Sharpe beats the best Sharpe
expected from that many unskilled trials (Bailey & Lopez de Prado 2014).

The per-strategy daily return series are not stored, so returns are treated as normal
(skew 0, kurtosis 3) over the experiment's out-of-sample length. Fat tails would lower
these numbers further, so they are an upper bound.

    python scripts/r3_summary.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
R3 = ROOT / "reports" / "round3"
EULER_GAMMA = 0.5772156649015329
DAYS = 4500  # ~2009-2026 out of sample; the meta (2010+) and H3 HMM (2011+) runs are a little shorter

# Benchmarks and re-runs of the round-1 baseline that several files repeat: not new trials.
BENCH = {"buy_and_hold", "bh", "trend_vt", "trend_200d", "trend_200d + vol target", "logit", "xgb",
         "baseline logit", "logit_baseline", "buy_and_hold + vol target", "trend+vt", "trend_vt_scaled"}

DIRECTIONS = {
    "r3_meta": "Meta-labelling the 200-day trend",
    "r3_hmm": "Regime-switching HMMs",
    "r3_dist": "Quantile forecasts + sizing",
    "r3_gbm": "LightGBM / CatBoost",
    "r3_forest": "Random forest / extra trees",
    "r3_kernel": "SVM / k-NN / LDA / naive Bayes",
    "r3_nn": "MLP / LSTM / 1-D CNN",
    "r3_sparse": "L1 / elastic net, 21-63 day horizons",
    "r3_online": "Online learning + expert weighting",
    "r3_feat": "New cross-asset features",
    "r3_feat_data": "More data sources",
    "r3_feat_data2": "ETF flows, SKEW, VIX term structure",
}


def _walk(o, path=()):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _walk(v, path + (str(k),))
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield path, float(o)


def strategy_sharpes(fname: str) -> dict[str, float]:
    """Strategy name -> annual Sharpe, for every new strategy in a round-3 results file."""
    out = {}
    for path, v in _walk(json.loads(fname.read_text())):
        if path[-1] != "sharpe" or not np.isfinite(v):
            continue
        if any(p in ("significance", "benchmarks", "buy_and_hold", "trend_vt", "subperiods", "baseline") for p in path[:-1]):
            continue
        name = " / ".join(p for p in path[:-1] if p not in ("performance", "perf", "results", "models", "bt", "rr_bt", "exposure_rules"))
        if name in BENCH:  # whole name only: "G6 / logit" is a new trial, a bare "logit" is the baseline
            continue
        out[name] = v
    return out


def deflated(sr_annual: float, hurdle_annual: float, n_days: int = DAYS) -> float:
    sr, sr0 = sr_annual / np.sqrt(252), hurdle_annual / np.sqrt(252)
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(n_days - 1) / np.sqrt(1 + 0.5 * sr**2)))


def main():
    prior = pd.read_csv(ROOT / "reports" / "trials.csv")["sharpe"].tolist()
    per_file = {}
    for f in sorted(R3.glob("r3_*.json")):
        tag = f.stem.replace("_lit", "").replace("_fix", "")
        per_file.setdefault(tag, {}).update({f"{f.stem}: {k}": v for k, v in strategy_sharpes(f).items()})
    r3 = [v for d in per_file.values() for v in d.values()]
    all_trials = np.array(prior + r3)
    n, sd = len(all_trials), np.std(all_trials, ddof=1)
    z = (1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n) + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n * np.e))
    hurdle = sd * z  # best annual Sharpe expected by luck alone, given n trials of this dispersion

    rows = []
    for tag, d in per_file.items():
        if not d:
            continue
        best = max(d, key=d.get)
        rows.append({"experiment": tag, "direction": DIRECTIONS.get(tag, ""), "strategies": len(d),
                     "best strategy": best.split(": ", 1)[1], "best Sharpe": round(d[best], 3),
                     "pooled deflated Sharpe": round(deflated(d[best], hurdle), 3)})
    table = pd.DataFrame(rows).sort_values("best Sharpe", ascending=False)
    out = {"n_trials_total": n, "n_trials_rounds_1_2": len(prior), "n_trials_round_3": len(r3),
           "trial_sharpe_sd": sd, "luck_hurdle_sharpe": hurdle, "assumed_days": DAYS,
           "experiments": table.to_dict("records")}
    (R3 / "summary_pooled_dsr.json").write_text(json.dumps(out, indent=2))
    print(f"{n} trials ({len(prior)} from rounds 1-2, {len(r3)} new); Sharpe sd {sd:.3f}; "
          f"best Sharpe expected from luck alone {hurdle:.3f}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
