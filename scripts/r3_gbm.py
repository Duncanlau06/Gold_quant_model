"""Round 3 r3_gbm: python scripts/r3_gbm.py"""
import json, sys, time, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from gold_quant.backtest import buy_and_hold, performance, rebalance, run_backtest, signal_from_probs
from gold_quant.config import Config
from gold_quant.data import build_dataset
from gold_quant.evaluation import (block_bootstrap_auc, bootstrap_sharpe_diff, classification_report,
                                   deflated_sharpe, paired_auc_diff)
from gold_quant import r3_gbm as R

cfg = Config()
ds = build_dataset()
X, lab = R.build(ds, cfg)
t = time.time()
LIT = len(sys.argv) > 1 and sys.argv[1] == "lit"
names = list(R.LIT_CONFIGS) if LIT else [k for k in R.CONFIGS if k not in R.LIT_CONFIGS]
suffix = "_lit" if LIT else ""
probs, base, folds = R.walk_forward(X, lab["label"], names, cfg.horizon, cfg.min_train, cfg.refit_every, cfg.embargo)
if not LIT:
    probs["lgb_cat_ens"] = probs[["lgb_base", "cat_ordered"]].mean(axis=1)
print("fit time", time.time() - t)
oos = probs.dropna(how="all")
asset_ret = ds.gld.pct_change()
y, fx = lab["label"], lab["fwd_excess"]
fc, bts = {}, {}
for m in oos.columns:
    r = classification_report(oos[m], y, fx, base)
    r["auc_ci"] = list(map(float, block_bootstrap_auc(oos[m], y)))
    if m != "logit":
        r["auc_diff_vs_logit"] = paired_auc_diff(oos[m], oos["logit"], y)
    fc[m] = r
    bts[m] = run_backtest(rebalance(signal_from_probs(oos[m], cfg.threshold), cfg.rebalance_every), asset_ret, ds.rf, cfg.cost_bps, cfg.execution_lag)
bts["buy_and_hold"] = buy_and_hold(asset_ret, ds.rf)
start = max(b.index[0] for b in bts.values()); end = min(b.index[-1] for b in bts.values())
bts = {k: v.loc[start:end] for k, v in bts.items()}
perf = pd.DataFrame({k: performance(v) for k, v in bts.items()}).T
trials = [float(perf.loc[m, "sharpe"]) for m in oos.columns]
n_trials = len(trials)
sig = {}
for m in oos.columns:
    sig[m] = {"sharpe_vs_bh": bootstrap_sharpe_diff(bts[m]["excess"], bts["buy_and_hold"]["excess"]),
              "deflated_sharpe": float(deflated_sharpe(bts[m]["excess"], trials))}
out = {"forecasts": fc, "performance": perf.to_dict(orient="index"), "significance": sig,
       "n_configs_tried": len(names), "n_trials_for_dsr": n_trials, "n_refits": len(folds),
       "oos_start": str(oos.index[0].date()), "oos_end": str(oos.index[-1].date()),
       "mean_exposure_note": "see performance.exposure"}
(ROOT / f"reports/round3/r3_gbm{suffix}.json").write_text(json.dumps(out, indent=1, default=float))
f = pd.DataFrame({m: {"AUC": fc[m]["auc"], "CI": f"{fc[m]['auc_ci'][0]:.3f}-{fc[m]['auc_ci'][1]:.3f}",
                      "dAUC vs logit": (f"{fc[m]['auc_diff_vs_logit']['diff']:+.3f} [{fc[m]['auc_diff_vs_logit']['ci_low']:+.3f},{fc[m]['auc_diff_vs_logit']['ci_high']:+.3f}]" if m != 'logit' else '-'),
                      "LL skill": fc[m]["log_loss_skill"], "IC": fc[m]["ic_spearman"]} for m in oos.columns}).T
print(f.to_string()); print(perf[["cagr", "vol", "sharpe", "max_dd", "exposure", "turnover"]].to_string() if "turnover" in perf else perf.to_string())
for m in oos.columns:
    s = sig[m]["sharpe_vs_bh"]; print(m, f"dSharpe {s['diff']:+.2f} [{s['ci_low']:+.2f},{s['ci_high']:+.2f}] p={s['p_value_a_not_better']:.2f} DSR={sig[m]['deflated_sharpe']:.2f}")
