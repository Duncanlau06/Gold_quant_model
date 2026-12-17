"""Reproduce every number and figure in ANALYSIS.md.

    python scripts/run_analysis.py                  # all stages, cached data in data/raw
    python scripts/run_analysis.py --stage model    # a single stage
    python scripts/run_analysis.py --refresh        # re-download market data first
    python scripts/run_analysis.py --force          # recompute cached stages

Stages cache their output in reports/cache/ (git-ignored). The final stage writes
reports/results.json and reports/summary.md, and the figures in reports/figures/.
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from gold_quant.backtest import performance, run_backtest, signal_from_probs, trend_signal, vol_target_weights  # noqa: E402
from gold_quant.config import Config  # noqa: E402
from gold_quant.data import build_dataset  # noqa: E402
from gold_quant.evaluation import (  # noqa: E402
    auc_by_year,
    block_bootstrap_auc,
    bootstrap_sharpe_diff,
    circular_shift_test,
    deflated_sharpe,
    probabilistic_sharpe,
)
from gold_quant.legacy import legacy_metrics, legacy_pnl, load_legacy_inputs, run_legacy  # noqa: E402
from gold_quant.pipeline import evaluate, run_experiment  # noqa: E402

REPORTS = ROOT / "reports"
CACHE = REPORTS / "cache"
FIGURES = REPORTS / "figures"
PUBLISHED_END = "2025-01-09"  # last trading date behind the notebook's saved outputs
N_NULL = 100  # runs per procedure and null type in the null test
PUBLISHED_AUC = 0.5806  # test AUC printed by assets.ipynb
MODELS = ["logit", "xgb", "ensemble"]
STAGES = ["model", "significance", "robustness", "overlay", "legacy", "null", "null_shift", "report"]

log = logging.getLogger("analysis")


def cached(name: str, fn, force: bool):
    path = CACHE / f"{name}.pkl"
    if path.exists() and not force:
        with open(path, "rb") as fh:
            return pickle.load(fh)
    t = time.time()
    out = fn()
    log.info("stage %s finished in %.0fs", name, time.time() - t)
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(out, fh)
    return out


# --------------------------------------------------------------- new model
def stage_model(ds):
    res = run_experiment(ds, Config())
    return {"res": res, "ev": evaluate(res, ds)}


def stage_significance(ds, model):
    res, ev = model["res"], model["ev"]
    cfg = res.config
    bts = ev["backtests"]
    asset_ret = ds.gld.pct_change()
    start, end = bts["buy_and_hold"].index[[0, -1]]
    out = {"auc_ci": {}, "strategies": {}}
    for m in MODELS:
        out["auc_ci"][m] = block_bootstrap_auc(res.probs[m], res.labels["label"], block=21, n_boot=1000).tolist()
    signals = {m: signal_from_probs(res.probs[m].dropna(), cfg.threshold) for m in MODELS}
    signals["trend_200d"] = trend_signal(ds.gld).loc[res.probs[MODELS[0]].first_valid_index():].dropna()
    for name, sig in signals.items():
        bt = bts[name]
        shift = circular_shift_test(sig.loc[:end], asset_ret, ds.rf, cfg.cost_bps, n=500)
        out["strategies"][name] = {
            "sharpe_vs_buy_and_hold": bootstrap_sharpe_diff(bt["excess"], bts["buy_and_hold"]["excess"], n_boot=2000),
            "timing_test": shift,
            "psr_vs_zero": probabilistic_sharpe(bt["excess"], 0.0),
            "psr_vs_buy_and_hold": probabilistic_sharpe(bt["excess"], float(ev["performance"].loc["buy_and_hold", "sharpe"])),
        }
    return out


def _summary(ev) -> dict:
    perf, fc = ev["performance"], ev["forecasts"]
    out = {"period": f'{perf.loc["buy_and_hold", "start"]} to {perf.loc["buy_and_hold", "end"]}',
           "buy_and_hold_sharpe": float(perf.loc["buy_and_hold", "sharpe"])}
    for m in MODELS:
        out[m] = {"auc": float(fc.loc[m, "auc"]), "log_loss_skill": float(fc.loc[m, "log_loss_skill"]),
                  "sharpe": float(perf.loc[m, "sharpe"]), "cagr": float(perf.loc[m, "cagr"]),
                  "max_drawdown": float(perf.loc[m, "max_drawdown"]), "exposure": float(perf.loc[m, "exposure"]),
                  "turnover_per_year": float(perf.loc[m, "turnover_per_year"])}
    return out


def stage_robustness(ds, model):
    base = model["res"]
    out = {}
    retrained = {
        "horizon 5 days": Config(horizon=5),
        "horizon 21 days": Config(horizon=21),
        "rolling 5-year window": Config(max_train=1260),
        "no extra cross-asset lag": Config(cross_asset_lag=0),
    }
    for name, cfg in retrained.items():
        r = run_experiment(ds, cfg)
        out[name] = _summary(evaluate(r, ds))
    evaluated = {
        "trade one day later": dict(execution_lag=2),
        "costs 5 bp": dict(cost_bps=5.0),
        "costs 10 bp": dict(cost_bps=10.0),
        "long only above training base rate": dict(threshold=base.base_rate),
    }
    for name, kw in evaluated.items():
        out[name] = _summary(evaluate(base, ds, **kw))
    return out


def stage_overlay(ds, model) -> pd.DataFrame:
    """Volatility targeting (15% a year, RiskMetrics EWMA, never levered) applied
    identically to every strategy; parameters fixed in advance, not tuned."""
    res, ev = model["res"], model["ev"]
    cfg = res.config
    asset_ret = ds.gld.pct_change()
    w = vol_target_weights(asset_ret, target=0.15)
    start, end = ev["backtests"]["buy_and_hold"].index[[0, -1]]
    signals = {
        "buy_and_hold": pd.Series(1.0, index=ds.calendar),
        "trend_200d": trend_signal(ds.gld),
        "ensemble": signal_from_probs(res.probs["ensemble"].dropna(), cfg.threshold),
    }
    rows, curves = {}, {}
    for name, sig in signals.items():
        for overlay in (False, True):
            s = (sig * w) if overlay else sig
            label = f"{name} + vol target" if overlay else name
            bt = run_backtest(s.loc[:end].dropna(), asset_ret, ds.rf, cfg.cost_bps, cfg.execution_lag).loc[start:end]
            rows[label], curves[label] = performance(bt), bt
    return {"table": pd.DataFrame(rows).T, "backtests": curves}


# -------------------------------------------------------------- legacy audit
def _legacy_inputs(end):
    data, fred = load_legacy_inputs()
    if end is None:
        return data, fred
    return data.loc[:end], {k: v.loc[:end] for k, v in fred.items()}


def stage_legacy():
    out = {}
    for tag, end in {"published_period": PUBLISHED_END, "latest": None}.items():
        d, f = _legacy_inputs(end)
        tail = run_legacy(d, f, true_dates=False)
        true = run_legacy(d, f, true_dates=True)
        clean = run_legacy(d, f, true_dates=True, clean_selection=True, pnl_lag=1, cost_bps=2.0, backtest_from="test")
        steps = {
            "as published": legacy_pnl(tail.backtest, 0, 0),
            "+ real dates": legacy_pnl(true.backtest, 0, 0),
            "+ next-day execution": legacy_pnl(true.backtest, 1, 0),
            "+ 2 bp costs": legacy_pnl(true.backtest, 1, 2.0),
        }
        test_start = clean.test["test_start"]
        out[tag] = {
            "selected_features": tail.selected_features,
            "n_interactions": tail.n_interactions,
            "n_after_clustering": tail.n_after_clustering,
            "date_shift": tail.date_shift,
            "test_original": tail.test,
            "test_clean": clean.test,
            "selected_features_clean": clean.selected_features,
            "ablation": {k: legacy_metrics(v) for k, v in steps.items()},
            "test_period_backtest": {
                "original selection": legacy_metrics(steps["+ 2 bp costs"].loc[test_start:]),
                "clean selection": clean.metrics,
            },
            "backtests": {**steps, "clean selection": clean.backtest},
        }
    return out


def _null_one(d, f, seed, clean, mode):
    warnings.filterwarnings("ignore")
    row = {"seed": seed, "procedure": "clean" if clean else "original", "null": mode}
    try:
        r = run_legacy(d, f, clean_selection=clean, permute_target_seed=seed, null_mode=mode, backtest=False, n_jobs=1)
    except Exception as e:  # one failed draw is reported, not allowed to sink the other 79
        return {**row, "auc": np.nan, "n_selected": 0, "error": repr(e)[:200]}
    return {**row, "auc": r.test["auc"], "n_selected": len(r.selected_features), "error": None}


def stage_null(mode: str = "shuffle"):
    """Rerun the notebook's selection and model on a target with no link to the features
    (shuffled day by day, or rotated in time), N_NULL times per procedure."""
    d, f = _legacy_inputs(PUBLISHED_END)
    jobs = [(s, c) for c in (False, True) for s in range(N_NULL)]
    rows = Parallel(n_jobs=4, verbose=0)(delayed(_null_one)(d, f, s, c, mode) for s, c in jobs)
    return pd.DataFrame(rows)


def null_summary(null: pd.DataFrame, legacy: dict) -> dict:
    """Distribution of null AUCs per (null, procedure), and where the real-target AUCs
    of the published-period runs fall in it."""
    real = {"original": legacy["published_period"]["test_original"]["auc"],
            "clean": legacy["published_period"]["test_clean"]["auc"]}
    out = {}
    for (mode, proc), g in null.groupby(["null", "procedure"]):
        v = g["auc"].dropna()
        out.setdefault(mode, {})[proc] = {
            **v.describe().to_dict(),
            "p05": float(v.quantile(0.05)),
            "p95": float(v.quantile(0.95)),
            "failed_runs": int(g["auc"].isna().sum()),
            "real_target_auc": float(real[proc]),
            "share_at_least_real": float((v >= real[proc]).mean()),
            "share_at_least_published": float((v >= PUBLISHED_AUC).mean()),
        }
    return out


# -------------------------------------------------------------------- report
def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items() if not isinstance(v, pd.DataFrame)}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 6)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, pd.Timestamp):
        return str(x.date())
    return x


def _fmt(v, kind):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return {"pct": f"{v:.1%}", "x2": f"{v:.2f}", "x3": f"{v:.3f}", "int": f"{int(v)}"}[kind]


def _md(df: pd.DataFrame, index: bool = True) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    df = df.reset_index() if index else df
    cells = [[f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v) for v in row] for row in df.to_numpy()]
    head = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in cells])


def yearly_auc(res) -> pd.DataFrame:
    return auc_by_year(res.probs[MODELS], res.labels["label"])


def period_performance(ev) -> pd.DataFrame:
    periods = {"2008-2012": ("2008", "2012"), "2013-2018": ("2013", "2018"), "2019-2022": ("2019", "2022"),
               "2023-2026": ("2023", "2026")}
    rows = []
    for label, (a, b) in periods.items():
        for name in ["ensemble", "logit", "xgb", "trend_200d", "buy_and_hold"]:
            bt = ev["backtests"][name].loc[a:b]
            if len(bt) > 100:
                p = performance(bt)
                rows.append({"period": label, "strategy": name, "sharpe": p["sharpe"], "cagr": p["cagr"],
                             "max_drawdown": p["max_drawdown"], "exposure": p["exposure"]})
    return pd.DataFrame(rows)


def feature_summary(res) -> pd.DataFrame:
    coef = res.importances["logit"]
    gain = res.importances["xgb"]
    return pd.DataFrame({
        "logit_mean_coef": coef.mean(),
        "logit_share_positive": (coef > 0).mean(),
        "xgb_mean_gain": gain.mean(),
    }).sort_values("xgb_mean_gain", ascending=False)


def _overlay_significance(overlay) -> dict:
    """Paired bootstrap of each strategy's Sharpe against buy & hold and against the
    same strategy without the overlay."""
    bts = overlay["backtests"]
    bh = bts["buy_and_hold"]["excess"]
    out = {}
    for name, bt in bts.items():
        if name == "buy_and_hold":
            continue
        row = {"vs_buy_and_hold": bootstrap_sharpe_diff(bt["excess"], bh, n_boot=2000)}
        if name.endswith(" + vol target"):
            row["vs_without_overlay"] = bootstrap_sharpe_diff(bt["excess"], bts[name.replace(" + vol target", "")]["excess"], n_boot=2000)
        out[name] = row
    return out


def stage_report(ds, model, sig, robust, legacy, null, overlay=None):
    res, ev = model["res"], model["ev"]
    trials = [v[m]["sharpe"] for v in robust.values() for m in MODELS]
    trials += [float(ev["performance"].loc[m, "sharpe"]) for m in MODELS]
    if overlay is not None:
        trials += [float(overlay["table"].loc["ensemble + vol target", "sharpe"])]
    dsr = {m: deflated_sharpe(ev["backtests"][m]["excess"], trials) for m in MODELS}
    results = {
        "data": {"start": str(ds.calendar[0].date()), "end": str(ds.calendar[-1].date()), "info": ds.info,
                 "n_features": res.X.shape[1], "dropped_features": res.dropped_features,
                 "modelling_start": str(res.X.index[0].date()), "n_refits": len(res.folds)},
        "config": res.config.__dict__,
        "forecasts": ev["forecasts"].to_dict(orient="index"),
        "performance": ev["performance"].to_dict(orient="index"),
        "significance": sig,
        "deflated_sharpe": dsr,
        "n_trials": len(trials),
        "robustness": robust,
        "legacy": {k: {kk: vv for kk, vv in v.items() if kk != "backtests"} for k, v in legacy.items()},
        "null_test": null_summary(null, legacy),
        "yearly_auc": yearly_auc(res).to_dict(orient="index"),
        "periods": period_performance(ev).to_dict(orient="records"),
        "features": feature_summary(res).to_dict(orient="index"),
        "overlay": overlay["table"].to_dict(orient="index") if overlay is not None else None,
        "overlay_significance": _overlay_significance(overlay) if overlay is not None else None,
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "results.json").write_text(json.dumps(_jsonable(results), indent=1, default=str))
    (REPORTS / "summary.md").write_text(render_summary(results, res, ev, null))
    from report_figures import make_figures  # local module next to this script

    make_figures(ds, res, ev, legacy, null, FIGURES, overlay)
    return results


def render_summary(r, res, ev, null) -> str:
    L = ["# Results summary (generated by scripts/run_analysis.py)", ""]
    d = r["data"]
    L += [f"Data {d['start']} to {d['end']}; modelling from {d['modelling_start']}; {d['n_features']} features; "
          f"{d['n_refits']} refits. Macro release handling: {d['info'].get('macro_mode')}", ""]
    L += ["## Out-of-sample forecasts", "", "| model | AUC | 95% CI | log-loss skill | Brier skill | IC | accuracy | majority-class accuracy |",
          "|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        f = r["forecasts"][m]
        ci = r["significance"]["auc_ci"][m]
        L.append(f"| {m} | {_fmt(f['auc'], 'x3')} | {ci[0]:.3f} to {ci[1]:.3f} | {_fmt(f['log_loss_skill'], 'x3')} | "
                 f"{_fmt(f['brier_skill'], 'x3')} | {_fmt(f['ic_spearman'], 'x3')} | {_fmt(f['accuracy'], 'pct')} | "
                 f"{_fmt(f['majority_accuracy'], 'pct')} |")
    L += ["", "## Out-of-sample backtests (2 bp costs, cash earns T-bills)", "",
          "| strategy | CAGR | vol | Sharpe | Sortino | max DD | exposure | turnover/yr |", "|---|---|---|---|---|---|---|---|"]
    for name, p in r["performance"].items():
        L.append(f"| {name} | {_fmt(p['cagr'], 'pct')} | {_fmt(p['vol'], 'pct')} | {_fmt(p['sharpe'], 'x2')} | "
                 f"{_fmt(p['sortino'], 'x2')} | {_fmt(p['max_drawdown'], 'pct')} | {_fmt(p['exposure'], 'pct')} | "
                 f"{_fmt(p['turnover_per_year'], 'x2')} |")
    L += ["", "## Significance", "", "| strategy | Sharpe minus buy & hold [95% CI] | p (not better) | timing test p | PSR vs 0 | deflated Sharpe |",
          "|---|---|---|---|---|---|"]
    for name, s in r["significance"]["strategies"].items():
        b = s["sharpe_vs_buy_and_hold"]
        dsr = r["deflated_sharpe"].get(name)
        L.append(f"| {name} | {b['diff']:+.2f} [{b['ci_low']:+.2f}, {b['ci_high']:+.2f}] | {b['p_value_a_not_better']:.2f} | "
                 f"{s['timing_test']['p_value']:.2f} | {s['psr_vs_zero']:.2f} | {_fmt(dsr, 'x2')} |")
    L += ["", f"Deflated Sharpe uses {r['n_trials']} model configurations as trials.", ""]
    L += ["## Robustness (ensemble unless noted)", "", "| variant | period | AUC | Sharpe | B&H Sharpe | CAGR | max DD | exposure |",
          "|---|---|---|---|---|---|---|---|"]
    for name, v in r["robustness"].items():
        e = v["ensemble"]
        L.append(f"| {name} | {v['period']} | {e['auc']:.3f} | {e['sharpe']:.2f} | {v['buy_and_hold_sharpe']:.2f} | "
                 f"{e['cagr']:.1%} | {e['max_drawdown']:.1%} | {e['exposure']:.0%} |")
    if r.get("overlay"):
        L += ["", "## Risk overlay: volatility targeting (15% a year, never levered)", "",
              "| strategy | CAGR | vol | Sharpe | max DD | Calmar | avg exposure | turnover/yr |", "|---|---|---|---|---|---|---|---|"]
        for name, p in r["overlay"].items():
            L.append(f"| {name} | {_fmt(p['cagr'], 'pct')} | {_fmt(p['vol'], 'pct')} | {_fmt(p['sharpe'], 'x2')} | "
                     f"{_fmt(p['max_drawdown'], 'pct')} | {_fmt(p['calmar'], 'x2')} | {_fmt(p['exposure'], 'pct')} | "
                     f"{_fmt(p['turnover_per_year'], 'x2')} |")
        L += ["", "| strategy | Sharpe minus buy & hold [95% CI] | p (not better) | Sharpe gain from overlay [95% CI] | p (no gain) |",
              "|---|---|---|---|---|"]
        for name, v in r["overlay_significance"].items():
            a, b = v["vs_buy_and_hold"], v.get("vs_without_overlay")
            gain = f"{b['diff']:+.2f} [{b['ci_low']:+.2f}, {b['ci_high']:+.2f}] | {b['p_value_a_not_better']:.2f}" if b else "n/a | n/a"
            L.append(f"| {name} | {a['diff']:+.2f} [{a['ci_low']:+.2f}, {a['ci_high']:+.2f}] | {a['p_value_a_not_better']:.2f} | {gain} |")
    L += ["", "## Legacy notebook audit", ""]
    for tag, v in r["legacy"].items():
        t0, t1 = v["test_original"], v["test_clean"]
        L += [f"### {tag}", "",
              f"Selected features: {v['selected_features']} (from {v['n_interactions']} interactions, "
              f"{v['n_after_clustering']} after clustering). Rows re-dated by the tail match: "
              f"{v['date_shift'].get('rows_misdated')} of {v['date_shift'].get('rows')} (max shift {v['date_shift'].get('max_shift_rows')} rows).", "",
              "| 80/20 test | AUC | accuracy | majority accuracy | precision | base rate | features |", "|---|---|---|---|---|---|---|",
              f"| original procedure | {t0['auc']:.3f} | {t0['accuracy']:.1%} | {t0['majority_accuracy']:.1%} | {t0['precision']:.1%} | {t0['base_rate']:.1%} | {len(v['selected_features'])} |",
              f"| clean selection | {t1['auc']:.3f} | {t1['accuracy']:.1%} | {t1['majority_accuracy']:.1%} | {t1['precision']:.1%} | {t1['base_rate']:.1%} | {len(v['selected_features_clean'])} |",
              "", "| rolling backtest | period | strategy return | market return | strategy Sharpe | market Sharpe | time in market |",
              "|---|---|---|---|---|---|---|"]
        for step, m in {**v["ablation"], **{f"test period, {k}": vv for k, vv in v["test_period_backtest"].items()}}.items():
            L.append(f"| {step} | {m['start']} to {m['end']} | {m['strategy_return']:.1%} | {m['market_return']:.1%} | "
                     f"{m['strategy_sharpe']:.2f} | {m['market_sharpe']:.2f} | {m['time_in_market']:.0%} |")
        L.append("")
    L += ["## Null test: test AUC when the target has no link to the features", "",
          "shuffle = target permuted day by day; shift = target rotated by a random offset of at least a year "
          "(keeps its autocorrelation). Real-target AUC: the same procedure on the real target, published period.", "",
          "| null | procedure | runs | failed | mean AUC | std | 5th pct | 95th pct | real-target AUC | share of null runs >= real | share >= published 0.581 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for mode, procs in r["null_test"].items():
        for proc, s in procs.items():
            L.append(f"| {mode} | {proc} | {int(s['count'])} | {s['failed_runs']} | {s['mean']:.3f} | {s['std']:.3f} | "
                     f"{s['p05']:.3f} | {s['p95']:.3f} | {s['real_target_auc']:.3f} | {s['share_at_least_real']:.0%} | "
                     f"{s['share_at_least_published']:.0%} |")
    L.append("")
    L += ["## AUC by year", "", _md(yearly_auc(res).rename_axis("year")), ""]
    L += ["## Performance by period", "", _md(period_performance(ev), index=False), ""]
    L += ["## Features", "", _md(feature_summary(res).rename_axis("feature")), ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=STAGES + ["all"], default="all")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    ds = build_dataset(start=Config().start, refresh=a.refresh)
    run = (lambda s: a.stage in (s, "all"))
    force = (lambda s: a.force and a.stage in (s, "all"))
    model = cached("model", lambda: stage_model(ds), force("model")) if run("model") or a.stage == "all" else None
    if a.stage in ("significance", "robustness", "overlay", "report") and model is None:
        model = cached("model", lambda: stage_model(ds), False)
    sig = cached("significance", lambda: stage_significance(ds, model), force("significance")) if run("significance") or run("report") else None
    robust = cached("robustness", lambda: stage_robustness(ds, model), force("robustness")) if run("robustness") or run("report") else None
    overlay = cached("overlay", lambda: stage_overlay(ds, model), force("overlay")) if run("overlay") or run("report") else None
    legacy = cached("legacy", stage_legacy, force("legacy")) if run("legacy") or run("report") else None
    null = cached("null", stage_null, force("null")) if run("null") or run("report") else None
    null_shift = cached("null_shift", lambda: stage_null("shift"), force("null_shift")) if run("null_shift") or run("report") else None
    if null is not None and null_shift is not None:
        null = pd.concat([null.assign(null="shuffle"), null_shift.assign(null="shift")], ignore_index=True)
    if run("report"):
        stage_report(ds, model, sig, robust, legacy, null, overlay)
        log.info("wrote %s and %s", REPORTS / "summary.md", REPORTS / "results.json")
    elif model is not None and a.stage == "model":
        print(model["ev"]["forecasts"].round(3).to_string())
        print(model["ev"]["performance"].drop(columns=["start", "end"]).astype(float).round(3).to_string())


if __name__ == "__main__":
    main()
