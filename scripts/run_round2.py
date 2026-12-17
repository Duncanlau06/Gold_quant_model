"""Round 2: run the experiments pre-registered in gold_quant/experiments.py.

Writes reports/round2_results.json, reports/round2_summary.md, reports/trials.csv
and reports/figures/vol_forecast_by_year.png. Needs the round-1 cache
(reports/cache/model.pkl, overlay.pkl), so run scripts/run_analysis.py first.

    python scripts/run_round2.py
"""
from __future__ import annotations

import json
import logging
import pickle
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gold_quant import experiments as E  # noqa: E402
from gold_quant.backtest import (  # noqa: E402
    buy_and_hold,
    performance,
    run_backtest,
    run_backtest_open,
    signal_from_probs,
    trend_signal,
    vol_target_weights,
)
from gold_quant.config import Config  # noqa: E402
from gold_quant.data import build_dataset, cot_features, load_cot  # noqa: E402
from gold_quant.evaluation import (  # noqa: E402
    block_bootstrap_auc,
    bootstrap_sharpe_diff,
    deflated_sharpe,
    paired_auc_diff,
)
from gold_quant.pipeline import evaluate, run_experiment  # noqa: E402
from gold_quant.plots import relative_loss_figure, style  # noqa: E402
from gold_quant.risk import (  # noqa: E402
    daily_variance,
    diebold_mariano,
    ewma_variance,
    forward_variance,
    har_design,
    qlike,
    target_weights,
    walk_forward_har,
)

REPORTS = ROOT / "reports"
CACHE = REPORTS / "cache"
log = logging.getLogger("round2")
MODELS = ["logit", "xgb", "ensemble"]
BACKTESTS: dict[str, pd.DataFrame] = {}  # every round-2 trial's backtest, by ledger name


def _bt(sig, ds, cfg, start=None, end=None):
    bt = run_backtest(sig.dropna(), ds.gld.pct_change(), ds.rf, cfg.cost_bps, cfg.execution_lag)
    return bt.loc[start:end]


def _perf(bt) -> dict:
    p = performance(bt)
    return {k: p[k] for k in ("start", "end", "cagr", "vol", "sharpe", "max_drawdown", "exposure", "turnover_per_year")}


# ------------------------------------------------------------------ volatility
def volatility(ds, cfg) -> dict:
    ret = np.log(ds.gld).diff()
    horizon = E.VOLATILITY[0].params["horizon"]
    target = forward_variance(ret, horizon)
    dvar = daily_variance(ds.gld_ohlc)
    gvz = ds.market["GVZ"].shift(cfg.cross_asset_lag)  # settles after the equity close
    fc = pd.DataFrame({
        "EWMA": ewma_variance(ret),
        "HAR": walk_forward_har(har_design(dvar), target, horizon),
        "HAR + GVZ": walk_forward_har(har_design(dvar, gvz), target, horizon),
    })
    df = pd.concat([fc, target.rename("realised")], axis=1).dropna()
    loss = pd.DataFrame({c: qlike(df["realised"], df[c]) for c in fc.columns})
    mse = pd.DataFrame({c: (df["realised"] - df[c]) ** 2 for c in fc.columns})
    yearly = loss.groupby(loss.index.year).mean()
    rel = yearly[["HAR", "HAR + GVZ"]].div(yearly["EWMA"], axis=0) - 1
    out = {
        "period": f"{df.index[0].date()} to {df.index[-1].date()}",
        "n": len(df),
        "qlike": loss.mean().to_dict(),
        "mse_relative_to_ewma": (mse.mean() / mse["EWMA"].mean() - 1).to_dict(),
        "dm_har_vs_ewma": diebold_mariano(loss["HAR"], loss["EWMA"], horizon),
        "dm_gvz_vs_har": diebold_mariano(loss["HAR + GVZ"], loss["HAR"], horizon),
        "dm_gvz_vs_ewma": diebold_mariano(loss["HAR + GVZ"], loss["EWMA"], horizon),
        "yearly_relative": rel,
        "forecasts": fc,
    }
    best = "HAR + GVZ" if out["qlike"]["HAR + GVZ"] < out["qlike"]["HAR"] else "HAR"
    out["best"] = best

    # V3: the same 15% overlay, driven by the best forecast instead of EWMA
    w_ewma = vol_target_weights(ds.gld.pct_change(), target=0.15)
    w_best = target_weights(fc[best], target=0.15)
    start = fc[best].first_valid_index()
    strategies = {"buy_and_hold": pd.Series(1.0, index=ds.calendar), "trend_200d": trend_signal(ds.gld)}
    bts, rows, sig = {}, {}, {}
    for name, s in strategies.items():
        bts[f"{name} + EWMA target"] = _bt(s * w_ewma, ds, cfg)
        bts[f"{name} + {best} target"] = _bt(s * w_best, ds, cfg)
    bts["buy_and_hold"] = buy_and_hold(ds.gld.pct_change(), ds.rf)
    first = max(bt.index[0] for bt in bts.values()) if start is None else max(start, *(bt.index[0] for bt in bts.values()))
    bts = {k: v.loc[first:] for k, v in bts.items()}
    rows = {k: _perf(v) for k, v in bts.items()}
    for name in strategies:
        a, b = bts[f"{name} + {best} target"], bts[f"{name} + EWMA target"]
        sig[name] = bootstrap_sharpe_diff(a["excess"], b["excess"])
    for k in rows:
        if best in k:
            BACKTESTS[f"V3 {k}"] = bts[k]
    out["overlay"] = rows
    out["overlay_gain"] = sig
    out["overlay_backtests"] = bts
    return out


# ------------------------------------------------------------------- direction
def _direction_summary(res, ds, block) -> dict:
    ev = evaluate(res, ds)
    bh = ev["backtests"]["buy_and_hold"]["excess"]
    out = {"forecasts": {}, "performance": {}, "vs_buy_and_hold": {}}
    for m in MODELS:
        f = ev["forecasts"].loc[m]
        lo, hi = block_bootstrap_auc(res.probs[m], res.labels["label"], block=block)
        out["forecasts"][m] = {"auc": f["auc"], "auc_ci": [lo, hi], "log_loss_skill": f["log_loss_skill"],
                               "ic": f["ic_spearman"], "n": f["n"], "base_rate": f["base_rate"]}
        out["performance"][m] = _perf(ev["backtests"][m])
        out["vs_buy_and_hold"][m] = bootstrap_sharpe_diff(ev["backtests"][m]["excess"], bh)
    out["performance"]["buy_and_hold"] = _perf(ev["backtests"]["buy_and_hold"])
    return out, ev


def direction(ds, cfg, main) -> dict:
    out = {}
    main_res = main["res"]
    for exp in E.DIRECTION[:2]:  # D1, D2: longer horizons, monthly trading
        p = exp.params
        res = run_experiment(ds, Config(horizon=p["horizon"], rebalance_every=p["rebalance_every"]))
        out[exp.name], ev = _direction_summary(res, ds, block=max(21, p["horizon"]))
        BACKTESTS.update({f"{exp.name} / {m}": ev["backtests"][m] for m in MODELS})
        log.info("%s done", exp.name)

    d3 = E.DIRECTION[2]
    res = run_experiment(ds, Config(sample_halflife=d3.params["sample_halflife"]))
    s, ev = _direction_summary(res, ds, block=21)
    BACKTESTS.update({f"{d3.name} / {m}": ev["backtests"][m] for m in MODELS})
    s["vs_round1_auc"] = {m: paired_auc_diff(res.probs[m], main_res.probs[m], main_res.labels["label"]) for m in MODELS}
    out[d3.name] = s
    log.info("%s done", d3.name)

    d4 = E.DIRECTION[3]
    gvz = ds.market["GVZ"].shift(cfg.cross_asset_lag)
    rv21 = np.log(ds.gld).diff().rolling(21).std() * np.sqrt(252)
    extra = pd.DataFrame({"gvz_rel": np.log(gvz / gvz.rolling(252).mean()), "gvz_vrp": gvz / 100 - rv21})
    res = run_experiment(ds, Config(), extra_features=extra)
    s, ev = _direction_summary(res, ds, block=21)
    BACKTESTS.update({f"{d4.name} / {m}": ev["backtests"][m] for m in MODELS})
    s["vs_round1_auc"] = {m: paired_auc_diff(res.probs[m], main_res.probs[m], main_res.labels["label"]) for m in MODELS}
    out[d4.name] = s
    log.info("%s done", d4.name)

    d7 = E.POSITIONING[0]
    cot = cot_features(load_cot(), ds.gld.index, lag_days=d7.params["lag_days"],
                       z_window=d7.params["z_window_weeks"])
    res = run_experiment(ds, Config(), extra_features=cot)
    s, ev = _direction_summary(res, ds, block=21)
    BACKTESTS.update({f"{d7.name} / {m}": ev["backtests"][m] for m in MODELS})
    s["vs_round1_auc"] = {m: paired_auc_diff(res.probs[m], main_res.probs[m], main_res.labels["label"]) for m in MODELS}
    out[d7.name] = s
    log.info("%s done", d7.name)

    d6 = E.DIRECTION[5]
    h = d6.params["horizon"]
    rel = np.log(ds.gld) - np.log(ds.market["SILVER"])
    fwd = rel.shift(-h) - rel
    labels = pd.DataFrame({"fwd_ret": fwd, "fwd_excess": fwd, "label": (fwd > 0).astype(float).where(fwd.notna())})
    res = run_experiment(ds, Config(horizon=h), labels=labels)
    fc = {}
    for m in MODELS:
        lo, hi = block_bootstrap_auc(res.probs[m], res.labels["label"], block=h)
        from gold_quant.evaluation import classification_report

        f = classification_report(res.probs[m].dropna(), res.labels["label"], res.labels["fwd_excess"], res.base_rate)
        fc[m] = {"auc": f["auc"], "auc_ci": [lo, hi], "log_loss_skill": f["log_loss_skill"], "ic": f["ic_spearman"],
                 "n": f["n"], "base_rate": f["base_rate"]}
    out[d6.name] = {"forecasts": fc}
    log.info("%s done", d6.name)
    return out


def trend_filter(ds, cfg, main, overlay) -> dict:
    """D5: halve the trend + volatility-target position when the ensemble is bearish."""
    scale = E.DIRECTION[4].params["scale_when_bearish"]
    p = main["res"].probs["ensemble"].dropna()
    base = trend_signal(ds.gld) * vol_target_weights(ds.gld.pct_change(), target=0.15)
    filt = base * signal_from_probs(p, cfg.threshold).map({1.0: 1.0, 0.0: scale})
    ref = overlay["backtests"]["trend_200d + vol target"]
    a = _bt(filt.loc[: ref.index[-1]], ds, cfg).loc[ref.index[0] : ref.index[-1]]
    b = ref.loc[a.index[0] :]
    BACKTESTS["D5 trend + vol target, filtered"] = a
    return {"filtered": _perf(a), "trend + vol target": _perf(b),
            "gain": bootstrap_sharpe_diff(a["excess"], b["excess"]), "backtest": a}


def execution(ds, cfg, main) -> dict:
    """E1: the same signals traded at the next open instead of the close."""
    ev = main["ev"]
    start, end = ev["backtests"]["buy_and_hold"].index[[0, -1]]
    w = vol_target_weights(ds.gld.pct_change(), target=0.15)
    sigs = {
        "buy_and_hold": pd.Series(1.0, index=ds.calendar),
        "trend_200d": trend_signal(ds.gld),
        "trend_200d + vol target": trend_signal(ds.gld) * w,
        "ensemble": signal_from_probs(main["res"].probs["ensemble"].dropna(), cfg.threshold),
    }
    o = ds.gld_ohlc["Open"]
    out = {}
    for name, s in sigs.items():
        s = s.loc[:end].dropna()
        c = _bt(s, ds, cfg).loc[start:end]
        op = run_backtest_open(s, o, ds.gld, ds.rf, cfg.cost_bps).loc[c.index[0] : end]
        c = c.loc[op.index[0] :]
        BACKTESTS[f"E1 {name} at next open"] = op
        out[name] = {"close": _perf(c), "next_open": _perf(op), "diff": bootstrap_sharpe_diff(op["excess"], c["excess"])}
    return out


# -------------------------------------------------------------------- ledger
def trial_ledger(round1: dict, vol: dict, dirn: dict, filt: dict, exe: dict) -> pd.DataFrame:
    rows = []
    for variant, v in round1["robustness"].items():
        for m in MODELS:
            rows.append(("1", f"{variant} / {m}", v[m]["sharpe"]))
    for m in MODELS:
        rows.append(("1", f"main / {m}", round1["performance"][m]["sharpe"]))
    rows.append(("1", "ensemble + vol target", round1["overlay"]["ensemble + vol target"]["sharpe"]))
    for k, v in vol["overlay"].items():
        if vol["best"] in k:
            rows.append(("2", f"V3 {k}", v["sharpe"]))
    for name, s in dirn.items():
        for m, p in s.get("performance", {}).items():
            if m in MODELS:
                rows.append(("2", f"{name} / {m}", p["sharpe"]))
    rows.append(("2", "D5 trend + vol target, filtered", filt["filtered"]["sharpe"]))
    for k, v in exe.items():
        rows.append(("2", f"E1 {k} at next open", v["next_open"]["sharpe"]))
    return pd.DataFrame(rows, columns=["round", "trial", "sharpe"])


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items() if not isinstance(v, (pd.DataFrame, pd.Series))}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 6)
    if isinstance(x, np.integer):
        return int(x)
    return x


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    warnings.filterwarnings("ignore")
    cfg = Config()
    ds = build_dataset(start=cfg.start)
    if ds.gld_ohlc is None or "GVZ" not in ds.market:
        raise RuntimeError("round 2 needs GLD open/high/low and GVZ from Yahoo")
    main_model = pickle.load(open(CACHE / "model.pkl", "rb"))
    overlay = pickle.load(open(CACHE / "overlay.pkl", "rb"))
    round1 = json.loads((REPORTS / "results.json").read_text())

    vol = volatility(ds, cfg)
    log.info("volatility done")
    dirn = direction(ds, cfg, main_model)
    filt = trend_filter(ds, cfg, main_model, overlay)
    exe = execution(ds, cfg, main_model)
    log.info("trend filter and execution done")

    ledger = trial_ledger(round1, vol, dirn, filt, exe)
    ledger.to_csv(REPORTS / "trials.csv", index=False)
    best = ledger[ledger["round"] == "2"].sort_values("sharpe").iloc[-1]
    dsr = deflated_sharpe(BACKTESTS[best["trial"]]["excess"], ledger["sharpe"].dropna().tolist())

    results = {
        "data_end": str(ds.calendar[-1].date()),
        "experiments": [e.__dict__ for e in E.ALL],
        "volatility": vol,
        "direction": dirn,
        "trend_filter": filt,
        "execution": exe,
        "trials": {"n": len(ledger), "best_round2": best["trial"], "best_sharpe": best["sharpe"], "deflated_sharpe": dsr},
    }
    (REPORTS / "round2_results.json").write_text(json.dumps(_jsonable(results), indent=1, default=str))
    (REPORTS / "round2_summary.md").write_text(render(results, vol))
    style()
    relative_loss_figure(vol["yearly_relative"], REPORTS / "figures" / "vol_forecast_by_year.png")
    log.info("wrote reports/round2_summary.md, round2_results.json, trials.csv")


# --------------------------------------------------------------------- report
def _ci(d, k="diff"):
    return f"{d[k]:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"


def render(r, vol) -> str:
    L = ["# Round 2 results (generated by scripts/run_round2.py)", "",
         f"Data through {r['data_end']}. Experiments as pre-registered in `gold_quant/experiments.py`.", ""]
    v = r["volatility"]
    L += ["## Volatility forecasts (next 21 trading days)", "", f"Out-of-sample {v['period']}, {v['n']} days.", "",
          "| forecast | mean QLIKE | QLIKE vs EWMA | MSE vs EWMA |", "|---|---|---|---|"]
    for k, q in v["qlike"].items():
        L.append(f"| {k} | {q:.4f} | {q / v['qlike']['EWMA'] - 1:+.1%} | {v['mse_relative_to_ewma'][k]:+.1%} |")
    L += ["", "| comparison | mean loss difference | t | p |", "|---|---|---|---|"]
    for k, lab in (("dm_har_vs_ewma", "HAR vs EWMA"), ("dm_gvz_vs_har", "HAR + GVZ vs HAR"), ("dm_gvz_vs_ewma", "HAR + GVZ vs EWMA")):
        d = v[k]
        L.append(f"| {lab} | {d['mean_diff']:+.4f} | {d['t_stat']:.2f} | {d['p_value']:.3f} |")
    L += ["", f"Best forecast: {v['best']}.", "", "### Overlay driven by the best forecast", "",
          "| strategy | start | CAGR | vol | Sharpe | max DD | exposure |", "|---|---|---|---|---|---|---|"]
    for k, p in v["overlay"].items():
        L.append(f"| {k} | {p['start']} | {p['cagr']:.1%} | {p['vol']:.1%} | {p['sharpe']:.2f} | {p['max_drawdown']:.1%} | {p['exposure']:.0%} |")
    L += ["", "| strategy | Sharpe gain vs EWMA overlay [95% CI] | p (no gain) |", "|---|---|---|"]
    for k, d in v["overlay_gain"].items():
        L.append(f"| {k} | {_ci(d)} | {d['p_value_a_not_better']:.2f} |")

    L += ["", "## Direction", ""]
    for name, s in r["direction"].items():
        L += [f"### {name}", "", "| model | AUC [95% CI] | log-loss skill | IC | n |", "|---|---|---|---|---|"]
        for m, f in s["forecasts"].items():
            L.append(f"| {m} | {f['auc']:.3f} [{f['auc_ci'][0]:.3f}, {f['auc_ci'][1]:.3f}] | {f['log_loss_skill']:+.3f} | {f['ic']:+.3f} | {int(f['n'])} |")
        if "performance" in s:
            L += ["", "| strategy | period | CAGR | Sharpe | max DD | exposure | Sharpe vs buy & hold [95% CI] |", "|---|---|---|---|---|---|---|"]
            for m, p in s["performance"].items():
                vs = _ci(s["vs_buy_and_hold"][m]) if m in s["vs_buy_and_hold"] else ""
                L.append(f"| {m} | {p['start']} to {p['end']} | {p['cagr']:.1%} | {p['sharpe']:.2f} | {p['max_drawdown']:.1%} | {p['exposure']:.0%} | {vs} |")
        if "vs_round1_auc" in s:
            L += ["", "| model | AUC minus round-1 main [95% CI] | from |", "|---|---|---|"]
            for m, d in s["vs_round1_auc"].items():
                L.append(f"| {m} | {_ci(d)} | {d['start']} |")
        L.append("")
    t = r["trend_filter"]
    L += ["## D5 model as a filter on trend + volatility target", "",
          "| strategy | CAGR | Sharpe | max DD | exposure |", "|---|---|---|---|---|"]
    for k in ("filtered", "trend + vol target"):
        p = t[k]
        L.append(f"| {k} | {p['cagr']:.1%} | {p['sharpe']:.2f} | {p['max_drawdown']:.1%} | {p['exposure']:.0%} |")
    L += ["", f"Sharpe gain: {_ci(t['gain'])}, p (no gain) {t['gain']['p_value_a_not_better']:.2f}", ""]
    L += ["## E1 next-open execution", "", "| strategy | Sharpe at close | Sharpe at next open | difference [95% CI] |",
          "|---|---|---|---|"]
    for k, e in r["execution"].items():
        L.append(f"| {k} | {e['close']['sharpe']:.2f} | {e['next_open']['sharpe']:.2f} | {_ci(e['diff'])} |")
    tr = r["trials"]
    dsr = f"{tr['deflated_sharpe']:.2f}" if tr["deflated_sharpe"] is not None else "n/a"
    L += ["", "## Trials", "", f"{tr['n']} strategy configurations across both rounds (reports/trials.csv). "
          f"Best round-2 Sharpe: {tr['best_round2']} ({tr['best_sharpe']:.2f}); deflated Sharpe {dsr}.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
