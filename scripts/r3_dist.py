"""Round 3 (r3_dist): quantile forecasts of GLD excess returns and quantile-based sizing.

Pre-registration: top of reports/round3/r3_dist.md. Writes reports/round3/r3_dist.json
and appends the results section to reports/round3/r3_dist.md.

    python scripts/r3_dist.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # shared machine: one thread

import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gold_quant.backtest import performance, run_backtest, trend_signal, vol_target_weights  # noqa: E402
from gold_quant.config import HOLDOUT_START, Config  # noqa: E402
from gold_quant.data import build_dataset  # noqa: E402
from gold_quant.evaluation import bootstrap_sharpe_diff, deflated_sharpe  # noqa: E402
from gold_quant.features import make_features, make_labels, modelling_frame  # noqa: E402
from gold_quant.r3_dist import coverage, half_kelly, pinball_table, tail_target, walk_forward_quantiles  # noqa: E402

OUT = ROOT / "reports" / "round3"
CACHE = ROOT / "reports" / "cache" / "r3_dist_forecasts.pkl"  # gitignored
log = logging.getLogger("r3_dist")
HORIZONS = (10, 21)
MODELS = ("linqr", "hgbqr")


def forecasts(ds, cfg):
    if CACHE.exists():
        return pd.read_pickle(CACHE)
    feats = make_features(ds, cross_asset_lag=cfg.cross_asset_lag)
    res = {}
    for h in HORIZONS:
        lab = make_labels(ds.gld, ds.rf, h)
        X, lab, _ = modelling_frame(feats, lab)
        t = time.time()
        qfs = walk_forward_quantiles(X, lab["fwd_excess"], horizon=h, min_train=cfg.min_train,
                                     refit_every=cfg.refit_every, embargo=cfg.embargo, seed=cfg.seed)
        log.info("h=%d forecasts in %.0fs", h, time.time() - t)
        res[h] = {"qfs": qfs, "y": lab["fwd_excess"]}
    pd.to_pickle(res, CACHE)
    return res


def _perf(bt):
    p = performance(bt)
    return {k: (round(float(p[k]), 4) if not isinstance(p[k], str) else p[k])
            for k in ("start", "end", "cagr", "vol", "sharpe", "sortino", "max_drawdown", "calmar", "exposure", "turnover_per_year")}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    warnings.filterwarnings("ignore")
    cfg = Config()
    ds = build_dataset()
    assert ds.gld.index.max() < pd.Timestamp(HOLDOUT_START)
    fc = forecasts(ds, cfg)
    results = {"forecast": {}, "coverage": {}}

    # ---------------------------------------------------------- forecast skill
    for h in HORIZONS:
        tab = pinball_table(fc[h]["qfs"], fc[h]["y"], h)
        results["forecast"][h] = {"n": tab.attrs["n"], "start": tab.attrs["start"], "end": tab.attrs["end"],
                                  "rows": tab.round(6).to_dict(orient="records")}
        results["coverage"][h] = {m: coverage(qf, fc[h]["y"]) for m, qf in fc[h]["qfs"].items()}

    # ---------------------------------------------------------- strategies
    asset_ret = ds.gld.pct_change()
    trend = trend_signal(ds.gld)
    vt = vol_target_weights(asset_ret, target=0.15)
    weights = {}
    for h in HORIZONS:
        qfs = fc[h]["qfs"]
        unc_med = qfs["uncond"][0.5]
        for m in MODELS + ("uncond",):
            qf = qfs[m].dropna()
            s2 = tail_target(qf, h)
            ws = {
                "S1 half-Kelly": half_kelly(qf),
                "S2 tail target": s2,
                "S3 trend x tail target": trend.reindex(s2.index) * s2,
                "S4 var-only half-Kelly": half_kelly(qf, mean=unc_med),
            }
            for rule, w in ws.items():
                if m == "uncond" and rule == "S4 var-only half-Kelly":
                    continue  # identical to S1 for the unconditional forecast
                weights[f"{rule} / {m} / h{h}"] = w
    benchmarks = {
        "buy_and_hold": pd.Series(1.0, index=ds.calendar),
        "buy_and_hold + vol target": vt,
        "trend_200d": trend,
        "trend_200d + vol target": trend * vt,
    }
    start = max(w.first_valid_index() for w in weights.values())
    end = ds.calendar[-1]
    bts = {}
    for name, w in {**weights, **benchmarks}.items():
        bts[name] = run_backtest(w.loc[:end].dropna(), asset_ret, ds.rf, cfg.cost_bps, cfg.execution_lag).loc[start:end]
    perf = {k: _perf(v) for k, v in bts.items()}

    trial_names = [k for k in weights if "/ uncond /" not in k]
    assert len(trial_names) == 16
    prior = pd.read_csv(ROOT / "reports" / "trials.csv")["sharpe"].tolist()
    all_trials = prior + [perf[k]["sharpe"] for k in trial_names]
    sig = {}
    for k in list(weights) + ["buy_and_hold + vol target", "trend_200d", "trend_200d + vol target"]:
        ex = bts[k]["excess"]
        sig[k] = {
            "vs_buy_and_hold": bootstrap_sharpe_diff(ex, bts["buy_and_hold"]["excess"]),
            "vs_trend_vt": bootstrap_sharpe_diff(ex, bts["trend_200d + vol target"]["excess"]),
            "vs_bh_vt": bootstrap_sharpe_diff(ex, bts["buy_and_hold + vol target"]["excess"]),
            "deflated_sharpe": deflated_sharpe(ex, all_trials) if k in trial_names else None,
        }
    # Overlay-to-overlay comparisons of matching rules
    pairs = {}
    for h in HORIZONS:
        for m in MODELS + ("uncond",):
            pairs[f"S2 / {m} / h{h} vs B&H + vol target"] = bootstrap_sharpe_diff(
                bts[f"S2 tail target / {m} / h{h}"]["excess"], bts["buy_and_hold + vol target"]["excess"])
            pairs[f"S3 / {m} / h{h} vs trend + vol target"] = bootstrap_sharpe_diff(
                bts[f"S3 trend x tail target / {m} / h{h}"]["excess"], bts["trend_200d + vol target"]["excess"])

    # ---------------------------------------------------------- verdicts
    primary = [k for k in trial_names
               if sig[k]["vs_trend_vt"]["p_value_a_not_better"] < 0.05 and sig[k]["deflated_sharpe"] > 0.95]
    secondary = []
    for h in HORIZONS:
        for r in results["forecast"][h]["rows"]:
            if r["model"] in MODELS and r["quantile"] == "avg" and r["skill"] > 0 and r["dm_p"] < 0.0125:
                secondary.append(f"{r['model']} h{h}")
    tertiary = [m + f" h{h}" for h in HORIZONS for m in MODELS
                if sig[f"S2 tail target / {m} / h{h}"]["vs_bh_vt"]["p_value_a_not_better"] < 0.05]
    results.update(
        period={"start": str(start.date()), "end": str(end.date())},
        performance=perf,
        significance=sig,
        overlay_pairs=pairs,
        n_trials=len(all_trials),
        trial_names=trial_names,
        verdict={"primary_pass": primary, "secondary_pass": secondary, "tertiary_pass": tertiary},
        mean_weight={k: float(w.loc[start:end].mean()) for k, w in weights.items()},
    )
    (OUT / "r3_dist.json").write_text(json.dumps(results, indent=1, default=float))
    write_report(results)


def _f(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{d}f}" if d else str(x)


def write_report(r):
    path = OUT / "r3_dist.md"
    text = path.read_text()
    marker, keep = "## Results", "## Discussion"
    tail = text[text.index(keep):] if keep in text else ""
    if marker in text:
        text = text[: text.index(marker)]
    L = [marker, "", "Generated by `python scripts/r3_dist.py`.", ""]
    L += ["### Forecast skill: pinball loss vs the unconditional training-window quantile", ""]
    for h, fr in r["forecast"].items():
        L += [f"**h = {h} days**, {fr['n']} out-of-sample days, {fr['start']} to {fr['end']}. "
              "Negative DM t = better than unconditional.", "",
              "| model | quantile | mean loss | skill | DM t | DM p |", "|---|---|---|---|---|---|"]
        for row in fr["rows"]:
            L.append(f"| {row['model']} | {row['quantile']} | {row['loss']:.5f} | {_f(row.get('skill'), 4)} | "
                     f"{_f(row.get('dm_t'), 2)} | {('%.3f' % row['dm_p']) if 'dm_p' in row else ''} |")
        L += ["", "| model | share below q10 | below q50 | above q90 | IC(q50, y) | corr(q90-q10, abs y) |",
              "|---|---|---|---|---|---|"]
        for m, c in r["coverage"][h].items():
            L.append(f"| {m} | {c['below_q10']:.3f} | {c['below_q50']:.3f} | {c['above_q90']:.3f} | "
                     f"{c['ic_q50']:+.3f} | {c['corr_width_absret']:+.3f} |")
        L.append("")
    p = r["period"]
    L += [f"### Strategies ({p['start']} to {p['end']}, 2 bp costs, next-close execution)", "",
          "| strategy | CAGR | vol | Sharpe | max DD | exposure | turnover/yr | vs B&H [95% CI] | vs trend+VT [95% CI] | p (not better than trend+VT) | deflated SR |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, pf in r["performance"].items():
        s = r["significance"].get(k)
        if s:
            a, b = s["vs_buy_and_hold"], s["vs_trend_vt"]
            extra = (f"{a['diff']:+.2f} [{a['ci_low']:+.2f}, {a['ci_high']:+.2f}] | {b['diff']:+.2f} "
                     f"[{b['ci_low']:+.2f}, {b['ci_high']:+.2f}] | {b['p_value_a_not_better']:.2f} | "
                     f"{'%.2f' % s['deflated_sharpe'] if s['deflated_sharpe'] is not None else 'benchmark'}")
        else:
            extra = " | | | benchmark"
        L.append(f"| {k} | {pf['cagr']:.1%} | {pf['vol']:.1%} | {pf['sharpe']:.2f} | {pf['max_drawdown']:.1%} | "
                 f"{pf['exposure']:.0%} | {pf['turnover_per_year']:.1f} | {extra} |")
    L += ["", "### Quantile overlays vs the EWMA vol-target overlay (paired bootstrap)", "",
          "| comparison | Sharpe diff | 95% CI | p (not better) |", "|---|---|---|---|"]
    for k, d in r["overlay_pairs"].items():
        L.append(f"| {k} | {d['diff']:+.3f} | [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] | {d['p_value_a_not_better']:.2f} |")
    v = r["verdict"]
    L += ["", f"Deflated Sharpe uses {r['n_trials']} trials (50 from rounds 1-2 + 16 here; uncond-forecast "
          "rows are benchmarks, not trials).", "",
          "### Verdict against the pre-registered criteria", "",
          f"- Primary (trading): {'PASS: ' + ', '.join(v['primary_pass']) if v['primary_pass'] else 'FAIL'}",
          f"- Secondary (3-quantile pinball skill, DM p < 0.0125): {'PASS: ' + ', '.join(v['secondary_pass']) if v['secondary_pass'] else 'FAIL'}",
          f"- Tertiary (S2 beats B&H + EWMA vol target, p < 0.05): {'PASS: ' + ', '.join(v['tertiary_pass']) if v['tertiary_pass'] else 'FAIL'}",
          ""]
    path.write_text(text + "\n".join(L) + "\n" + ("\n" + tail if tail else ""))


if __name__ == "__main__":
    main()
