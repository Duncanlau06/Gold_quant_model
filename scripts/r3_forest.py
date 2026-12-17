"""Round 3 r3_forest: run bagged-tree experiments. python scripts/r3_forest.py"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
from gold_quant.backtest import buy_and_hold, performance, rebalance, run_backtest, signal_from_probs
from gold_quant.config import Config
from gold_quant.data import build_dataset
from gold_quant.evaluation import (block_bootstrap_auc, bootstrap_sharpe_diff, classification_report,
                                   deflated_sharpe, paired_auc_diff)
from gold_quant.features import make_features, make_labels, modelling_frame
from gold_quant.r3_forest import CONFIGS, CONFIGS_LIT, walk_forward_forest
LIT = len(sys.argv) > 1 and sys.argv[1] == 'lit'
CONFIGS = CONFIGS_LIT if LIT else CONFIGS

cfg = Config()
ds = build_dataset(start=cfg.start)
feats = make_features(ds, cross_asset_lag=cfg.cross_asset_lag)
labels = make_labels(ds.gld, ds.rf, cfg.horizon)
X, lab, _ = modelling_frame(feats, labels)
t = time.time()
probs, base, perm, impur, folds = walk_forward_forest(X, lab["label"], cfgs=CONFIGS, perm_config=list(CONFIGS)[1], horizon=cfg.horizon, min_train=cfg.min_train,
                                                     refit_every=cfg.refit_every, embargo=cfg.embargo, seed=cfg.seed)
print("fit time", time.time() - t, "folds", len(folds))
oos = probs.dropna(how="all")
y = lab["label"]
ret = ds.gld.pct_change()
bts, out = {}, {}
for m in oos.columns:
    sig = signal_from_probs(oos[m], cfg.threshold)
    bts[m] = run_backtest(sig, ret, ds.rf, cfg.cost_bps, cfg.execution_lag)
bts["buy_and_hold"] = buy_and_hold(ret, ds.rf)
start, end = max(b.index[0] for b in bts.values()), min(b.index[-1] for b in bts.values())
bts = {k: v.loc[start:end] for k, v in bts.items()}
perf = pd.DataFrame({k: performance(v) for k, v in bts.items()}).T
trial_sh = [float(perf.loc[m, "sharpe"]) for m in oos.columns]
for m in oos.columns:
    r = classification_report(oos[m], y, lab["fwd_excess"], base)
    lo, hi = block_bootstrap_auc(oos[m], y)
    d = {"auc": r["auc"], "auc_ci": [lo, hi], "log_loss_skill": r["log_loss_skill"], "ic": r["ic_spearman"],
         "perf": {k: (float(v) if not isinstance(v, str) else v) for k, v in perf.loc[m].items()}}
    if m != "logit":
        d["auc_diff_vs_logit"] = paired_auc_diff(oos[m], oos["logit"], y)
    d["sharpe_vs_bh"] = bootstrap_sharpe_diff(bts[m]["excess"], bts["buy_and_hold"]["excess"])
    d["deflated_sharpe"] = deflated_sharpe(bts[m]["excess"], trial_sh)
    out[m] = d
# importance stability
def stab(df):
    z = df.rank(axis=1)
    cons = z.iloc[:-1].reset_index(drop=True).corrwith(z.iloc[1:].reset_index(drop=True), axis=1)
    cons = [z.iloc[i].corr(z.iloc[i + 1]) for i in range(len(z) - 1)]
    top = df.apply(lambda r: set(r.nlargest(5).index), axis=1)
    freq = pd.Series([f for s in top for f in s]).value_counts() / len(df)
    return {"mean_consecutive_rank_corr": float(np.nanmean(cons)), "n_refits": len(df),
            "top5_frequency": freq.head(8).round(2).to_dict(),
            "mean_importance_top8": df.mean().nlargest(8).round(4).to_dict()}
stability = {"permutation_auc_insample": stab(perm), "impurity": stab(impur)}
res = {"n_trials": len(oos.columns), "configs": CONFIGS, "results": out, "stability": stability, "fit_seconds": time.time() - t,
       "period": f"{start.date()} to {end.date()}"}
(ROOT / ("reports/round3/r3_forest_lit.json" if LIT else "reports/round3/r3_forest.json")).write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float))
print(perf[["cagr", "vol", "sharpe", "max_drawdown", "exposure", "turnover_per_year"]])
