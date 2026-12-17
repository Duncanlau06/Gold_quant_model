"""Round 3 / r3_hmm: run the regime-switching experiments pre-registered in
reports/round3/r3_hmm.md and append the results to it (plus reports/round3/r3_hmm.json).

    python scripts/r3_hmm.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # the machine is shared; BLAS threads slow hmmlearn badly

import json  # noqa: E402
import logging  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gold_quant import r3_hmm as R  # noqa: E402
from gold_quant.backtest import buy_and_hold, performance, run_backtest, trend_signal, vol_target_weights  # noqa: E402
from gold_quant.config import HOLDOUT_START, Config  # noqa: E402
from gold_quant.data import build_dataset  # noqa: E402
from gold_quant.evaluation import (  # noqa: E402
    block_bootstrap_auc,
    bootstrap_sharpe_diff,
    classification_report,
    deflated_sharpe,
    paired_auc_diff,
)
from gold_quant.features import make_features, make_labels, modelling_frame  # noqa: E402
from gold_quant.validation import purged_walk_forward  # noqa: E402

OUT = ROOT / "reports" / "round3"
REPORT = OUT / "r3_hmm.md"
SCRATCH = Path(os.environ.get("R3_HMM_CACHE", ROOT / "reports" / "cache")) / "r3_hmm_runs.pkl"
log = logging.getLogger("r3_hmm")

HMMS = {  # name: (observation set, number of states)
    "H1": ("O1", 2),
    "H2": ("O1", 3),
    "H3": ("O2", 2),
    "H4": ("O3", 2),
}
N_NEW_TRIALS = 16


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def perf(bt) -> dict:
    p = performance(bt)
    return {k: p[k] for k in ("start", "end", "cagr", "vol", "sharpe", "max_drawdown", "exposure", "turnover_per_year")}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    t0 = time.time()
    cfg = Config()
    ds = build_dataset()
    assert ds.calendar[-1] < pd.Timestamp(HOLDOUT_START)
    feats = make_features(ds, cross_asset_lag=cfg.cross_asset_lag)
    labels = make_labels(ds.gld, ds.rf, cfg.horizon)
    X, lab, _ = modelling_frame(feats, labels)
    y = lab["label"]
    folds = purged_walk_forward(len(X), cfg.horizon, cfg.min_train, cfg.refit_every, cfg.max_train, cfg.embargo)

    round1 = pickle.load(open(ROOT / "reports" / "cache" / "model.pkl", "rb"))["res"]
    assert list(round1.X.columns) == list(X.columns) and round1.X.index.equals(X.index)
    r1_logit = round1.probs["logit"]

    # ------------------------------------------------------------ walk-forward HMMs
    runs = {}
    if SCRATCH.exists():
        runs = pickle.load(open(SCRATCH, "rb"))
    for name, (kind, k) in HMMS.items():
        if name in runs:
            continue
        obs = R.observations(ds, kind, cfg.cross_asset_lag)
        runs[name] = R.walk_forward_regimes(name, obs, kind, k, X, y, folds)
        log.info("%s done (%.0fs)", name, time.time() - t0)
        SCRATCH.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(runs, open(SCRATCH, "wb"))

    # ------------------------------------------------------------------ backtests
    asset_ret = ds.gld.pct_change()
    vt = vol_target_weights(asset_ret, target=0.15)
    trend = trend_signal(ds.gld)
    bh_full = buy_and_hold(asset_ret, ds.rf)

    def bt(sig):
        return run_backtest(sig.dropna(), asset_ret, ds.rf, cfg.cost_bps, cfg.execution_lag)

    strategies, trial_bts = {}, {}
    for name, run in runs.items():
        p_risky = 1.0 - R.derisk_exposure(run.probs)
        strategies[f"{name}-A1 de-risk"] = (R.derisk_exposure(run.probs), "buy_and_hold")
        strategies[f"{name}-A2 trend+VT x (1-P risky)"] = ((trend * vt).reindex(run.probs.index) * (1 - p_risky),
                                                          "trend_200d + vol target")
        strategies[f"{name}-A3 expected-return switch"] = (R.expected_return_signal(run.exp_ret, ds.rf), "buy_and_hold")
    results = {}
    pvals = {}
    for sname, (sig, bench_name) in strategies.items():
        b = bt(sig)
        start, end = b.index[0], b.index[-1]
        bench_tvt = bt((trend * vt).loc[sig.dropna().index[0]:]).loc[start:end]
        bh = bh_full.loc[start:end]
        bench = bh if bench_name == "buy_and_hold" else bench_tvt
        d_bh = bootstrap_sharpe_diff(b["excess"], bh["excess"])
        d_tvt = bootstrap_sharpe_diff(b["excess"], bench_tvt["excess"])
        trial_bts[sname] = b
        results[sname] = {
            "benchmark": bench_name,
            "performance": perf(b),
            "buy_and_hold": perf(bh),
            "trend_vt": perf(bench_tvt),
            "vs_buy_and_hold": d_bh,
            "vs_trend_vt": d_tvt,
        }
        pvals[sname] = (d_bh if bench_name == "buy_and_hold" else d_tvt)["p_value_a_not_better"]
    holm_p = holm(pvals)

    # ----------------------------------------------------------- (b) logit + regimes
    logit_res = {}
    for name, run in runs.items():
        p = run.logit_probs
        rep = classification_report(p, y, lab["fwd_excess"], round1.base_rate)
        lo, hi = block_bootstrap_auc(p, y, block=21)
        diff = paired_auc_diff(p, r1_logit.reindex(p.index), y)
        r1_same = classification_report(r1_logit.reindex(p.index).dropna(), y, lab["fwd_excess"], round1.base_rate)
        sig = (p > 0.5).astype(float)
        b = bt(sig)
        bh = bh_full.loc[b.index[0]:b.index[-1]]
        tvt = bt((trend * vt).loc[p.index[0]:]).loc[b.index[0]:b.index[-1]]
        sname = f"{name}-B logit + regime features"
        trial_bts[sname] = b
        logit_res[sname] = {
            "auc": rep["auc"], "auc_ci": [float(lo), float(hi)], "log_loss_skill": rep["log_loss_skill"],
            "ic": rep["ic_spearman"], "n": rep["n"], "round1_logit_auc_same_days": r1_same["auc"],
            "auc_diff_vs_round1": diff, "performance": perf(b), "buy_and_hold": perf(bh), "trend_vt": perf(tvt),
            "vs_buy_and_hold": bootstrap_sharpe_diff(b["excess"], bh["excess"]),
            "vs_trend_vt": bootstrap_sharpe_diff(b["excess"], tvt["excess"]),
        }

    # ------------------------------------------------------------ deflated Sharpe
    assert len(trial_bts) == N_NEW_TRIALS, len(trial_bts)
    ledger = pd.read_csv(ROOT / "reports" / "trials.csv")
    my_sharpes = {k: performance(v)["sharpe"] for k, v in trial_bts.items()}
    all_sharpes = ledger["sharpe"].dropna().tolist() + list(my_sharpes.values())
    dsr = {k: deflated_sharpe(v["excess"], all_sharpes) for k, v in trial_bts.items()}
    for k in results:
        results[k]["deflated_sharpe"] = dsr[k]
        results[k]["holm_p"] = holm_p[k]
    for k in logit_res:
        logit_res[k]["deflated_sharpe"] = dsr[k]

    # ------------------------------------------------------------ descriptives
    desc = {}
    for name, run in runs.items():
        d = R.regime_stats(run.probs, lab["fwd_excess"])
        last = list(run.params.values())[-1]
        d["last_fit"] = {"means": last.means.round(4).tolist(), "persistence": np.diag(last.transmat).round(4).tolist(),
                         "return_vol_by_state_annual": (np.sqrt(last.covars[:, 0, 0] * 252)).round(2).tolist()}
        d["first_oos"] = str(run.probs.index[0].date())
        d["n_refits"] = len(run.params)
        desc[name] = d

    primary = results["H1-A2 trend+VT x (1-P risky)"]
    verdict = {
        "primary_pass": bool(primary["vs_trend_vt"]["p_value_a_not_better"] < 0.05 and primary["deflated_sharpe"] >= 0.95),
        "secondary_passes": [k for k, v in results.items()
                             if k != "H1-A2 trend+VT x (1-P risky)" and v["holm_p"] < 0.05 and v["deflated_sharpe"] >= 0.95],
        "logit_passes": [k for k, v in logit_res.items()
                         if v["auc_ci"][0] > 0.5 and v["auc_diff_vs_round1"]["ci_low"] > 0],
        "n_trials_total": len(all_sharpes),
        "n_trials_new": N_NEW_TRIALS,
    }
    out = {"exposure_rules": results, "logit": logit_res, "regimes": desc, "verdict": verdict,
           "trial_sharpes": my_sharpes, "runtime_s": time.time() - t0}
    json.dump(out, open(OUT / "r3_hmm.json", "w"), indent=1, default=float)
    write_report(out)
    log.info("done in %.0fs", time.time() - t0)


def f(x, d=2, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x * 100:.1f}%" if pct else f"{x:.{d}f}"


def write_report(out):
    text = REPORT.read_text()
    marker = "\n## Results (generated by scripts/r3_hmm.py)"
    text = text.split(marker)[0].rstrip() + "\n"
    L = [marker, ""]
    v = out["verdict"]
    L += [f"Trials: {v['n_trials_new']} new, {v['n_trials_total']} in the deflated Sharpe ratio "
          f"(50 from reports/trials.csv + these). Runtime {out['runtime_s'] / 60:.1f} min.", ""]
    L += ["### Regimes (descriptive, out-of-sample filtered probabilities)", "",
          "| HMM | first OOS day | refits | mean P(risky) | switches/yr | avg spell (days) | state shares | mean next-10d excess by state | last fit: ann. vol by state | persistence |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for n, d in out["regimes"].items():
        shares = " / ".join(f"{s['share']:.0%}" for s in d["by_state"].values())
        fwd = " / ".join(f"{s['mean_fwd10_excess'] * 100:+.2f}%" for s in d["by_state"].values())
        L.append(f"| {n} | {d['first_oos']} | {d['n_refits']} | {d['mean_p_risky']:.2f} | {d['switches_per_year']:.1f} | "
                 f"{d['avg_spell_days']:.0f} | {shares} | {fwd} | {d['last_fit']['return_vol_by_state_annual']} | "
                 f"{d['last_fit']['persistence']} |")
    L += ["", "### (a) Exposure rules", "",
          "| strategy | period | CAGR | vol | Sharpe | max DD | exposure | turnover/yr | B&H Sharpe | trend+VT Sharpe | "
          "Sharpe - B&H [95% CI] | Sharpe - trend+VT [95% CI] | p vs own benchmark | Holm p | deflated Sharpe |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in out["exposure_rules"].items():
        p, a, b = r["performance"], r["vs_buy_and_hold"], r["vs_trend_vt"]
        own = a if r["benchmark"] == "buy_and_hold" else b
        L.append(f"| {n} | {p['start']} to {p['end']} | {f(p['cagr'], pct=True)} | {f(p['vol'], pct=True)} | {f(p['sharpe'])} | "
                 f"{f(p['max_drawdown'], pct=True)} | {p['exposure']:.0%} | {f(p['turnover_per_year'], 1)} | "
                 f"{f(r['buy_and_hold']['sharpe'])} | {f(r['trend_vt']['sharpe'])} | "
                 f"{a['diff']:+.3f} [{a['ci_low']:+.3f}, {a['ci_high']:+.3f}] | {b['diff']:+.3f} [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}] | "
                 f"{own['p_value_a_not_better']:.3f} ({r['benchmark']}) | {r['holm_p']:.3f} | {f(r['deflated_sharpe'])} |")
    L += ["", "### (b) Round-1 logit + filtered regime probabilities", "",
          "| model | AUC [95% CI] | round-1 logit AUC, same days | AUC diff [95% CI] | log-loss skill | IC | Sharpe | B&H Sharpe | "
          "Sharpe - B&H [95% CI] | Sharpe - trend+VT [95% CI] | deflated Sharpe |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in out["logit"].items():
        d, a, b = r["auc_diff_vs_round1"], r["vs_buy_and_hold"], r["vs_trend_vt"]
        L.append(f"| {n} | {r['auc']:.3f} [{r['auc_ci'][0]:.3f}, {r['auc_ci'][1]:.3f}] | {r['round1_logit_auc_same_days']:.3f} | "
                 f"{d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] | {r['log_loss_skill']:+.4f} | {r['ic']:+.3f} | "
                 f"{f(r['performance']['sharpe'])} | {f(r['buy_and_hold']['sharpe'])} | "
                 f"{a['diff']:+.3f} [{a['ci_low']:+.3f}, {a['ci_high']:+.3f}] | {b['diff']:+.3f} [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}] | "
                 f"{f(r['deflated_sharpe'])} |")
    L += ["", "### Verdict against the pre-registered criteria", "",
          f"- Primary (H1-A2 beats trend+VT, p < 0.05, deflated Sharpe >= 0.95): **{'PASS' if v['primary_pass'] else 'FAIL'}**",
          f"- Secondary exposure rules passing (Holm p < 0.05 and DSR >= 0.95): {v['secondary_passes'] or 'none'}",
          f"- Logit + regime features passing (AUC CI > 0.5 and AUC gain CI > 0): {v['logit_passes'] or 'none'}", ""]
    REPORT.write_text(text + "\n".join(L) + "\n")


if __name__ == "__main__":
    main()
