"""Round 3 kernel / k-NN experiment. Pre-registration is in reports/round3/r3_kernel.md."""
from __future__ import annotations
import json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gold_quant.backtest import buy_and_hold, performance, run_backtest, signal_from_probs
from gold_quant.config import Config
from gold_quant.data import build_dataset
from gold_quant.evaluation import block_bootstrap_auc, bootstrap_sharpe_diff, classification_report, deflated_sharpe, paired_auc_diff
from gold_quant.features import make_features, make_labels, modelling_frame
import os
from gold_quant.r3_kernel import LIT_MODELS, MODELS as _M, walk_forward_r3
LIT = False
MODELS = list(dict.fromkeys(_M + LIT_MODELS))
TAG = "_lit" if LIT else ""
# Re-run a subset, e.g. R3_KERNEL_MODELS=logit,nys_a_std,nys_b_std R3_KERNEL_TAG=_fix (post-hoc fix run)
if os.environ.get("R3_KERNEL_MODELS"):
    MODELS = os.environ["R3_KERNEL_MODELS"].split(",")
    TAG = os.environ.get("R3_KERNEL_TAG", "_subset")

cfg = Config()
ds = build_dataset(start=cfg.start)
feats = make_features(ds, cross_asset_lag=cfg.cross_asset_lag)
labels = make_labels(ds.gld, ds.rf, cfg.horizon)
X, lab, _ = modelling_frame(feats, labels)
assert X.index.max() < pd.Timestamp("2027-01-01")
t = time.time()
probs, base, folds = walk_forward_r3(X, lab["label"], MODELS, cfg.horizon, cfg.min_train, cfg.refit_every, cfg.embargo, cfg.seed)
print("walk-forward secs", round(time.time() - t))
oos = probs.dropna(how="all")
ret = ds.gld.pct_change()
bts = {}
for m in MODELS:
    bts[m] = run_backtest(signal_from_probs(oos[m], cfg.threshold), ret, ds.rf, cfg.cost_bps, cfg.execution_lag)
start = max(b.index[0] for b in bts.values()); end = min(b.index[-1] for b in bts.values())
bh = buy_and_hold(ret, ds.rf)
bts = {k: v.loc[start:end] for k, v in {**bts, "buy_and_hold": bh}.items()}
y = lab["label"]
rows = {}
trial_sharpes = []
for m in MODELS:
    f = classification_report(oos[m], y, lab["fwd_excess"], base)
    lo, hi = block_bootstrap_auc(oos[m], y)
    perf = performance(bts[m])
    trial_sharpes.append(perf["sharpe"])
    r = dict(auc=f["auc"], auc_lo=lo, auc_hi=hi, logloss_skill=f["log_loss_skill"], ic=f["ic_spearman"],
             sharpe=perf["sharpe"], cagr=perf["cagr"], maxdd=perf["max_drawdown"], exposure=perf["exposure"], turnover=perf["turnover_per_year"])
    if m != "logit":
        d = paired_auc_diff(oos[m], oos["logit"], y)
        r.update(dauc=d["diff"], dauc_lo=d["ci_low"], dauc_hi=d["ci_high"])
    sd = bootstrap_sharpe_diff(bts[m]["excess"], bts["buy_and_hold"]["excess"])
    r.update(sh_diff_bh=sd["diff"], sh_diff_lo=sd["ci_low"], sh_diff_hi=sd["ci_high"], sh_p=sd["p_value_a_not_better"])
    rows[m] = r
for m in MODELS:
    rows[m]["dsr"] = deflated_sharpe(bts[m]["excess"], trial_sharpes)
bhp = performance(bts["buy_and_hold"])
out = dict(n_trials=len(MODELS), start=str(start.date()), end=str(end.date()), models=rows, buy_and_hold=bhp)
json.dump(out, open(ROOT / f"reports/round3/r3_kernel{TAG}.json", "w"), indent=1, default=float)
df = pd.DataFrame(rows).T
pd.set_option("display.width", 250)
print(df.round(3).to_string()); print(bhp)
