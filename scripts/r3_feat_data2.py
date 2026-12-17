"""Round 3, feature addendum 3: ETF flows (G6), CBOE SKEW (G7), VIX term structure (G8).

Pre-registered in reports/round3/r3_feat_prereg.md (addendum 3). Same method and success
criterion as scripts/r3_feat_data.py. Writes reports/round3/r3_feat_data2.json.

    python scripts/r3_feat_data2.py
"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
from gold_quant.config import Config
from gold_quant.data import build_dataset
from gold_quant.evaluation import block_bootstrap_auc, bootstrap_sharpe_diff, paired_auc_diff
from gold_quant.pipeline import evaluate, run_experiment
from gold_quant.r3_feat_data import make_addendum3_features

MODELS = ["logit", "xgb", "ensemble"]
ds = build_dataset()
G = make_addendum3_features(ds)
runs = {}
for name, ex in {"baseline": None, **G}.items():
    res = run_experiment(ds, Config(), extra_features=ex)
    runs[name] = (res, evaluate(res, ds))
    print(name, res.X.shape, flush=True)

y = runs["baseline"][0].labels["label"]
out = {}
for name, (res, ev) in runs.items():
    out[name] = {}
    for m in MODELS:
        p = res.probs[m].dropna()
        lo, hi = block_bootstrap_auc(p, y)
        perf = ev["performance"].loc[m]
        d = {"n": len(p), "start": str(p.index[0].date()), "auc": float(ev["forecasts"].loc[m, "auc"]),
             "auc_ci": [float(lo), float(hi)],
             "perf": {k: (str(v) if k in ("start", "end") else float(v)) for k, v in perf.items()}}
        bt = ev["backtests"]
        d["sharpe_diff_vs_bh"] = bootstrap_sharpe_diff(bt[m]["excess"], bt["buy_and_hold"]["excess"])
        if name != "baseline":
            pd_ = paired_auc_diff(p, runs["baseline"][0].probs[m], y)
            d["paired_vs_base"] = pd_
            d["success"] = bool(pd_["ci_low"] > 0 and lo > 0.5)
        out[name][m] = d
        print(f"{name:9s} {m:8s} AUC {d['auc']:.3f} [{lo:.3f},{hi:.3f}] Sharpe {perf['sharpe']:.2f}"
              + (f"  paired {pd_['diff']:+.3f} [{pd_['ci_low']:+.3f},{pd_['ci_high']:+.3f}]" if name != "baseline" else ""), flush=True)
    out[name]["buy_and_hold"] = {k: (str(v) if k in ("start", "end") else float(v))
                                 for k, v in ev["performance"].loc["buy_and_hold"].items()}
out["trials"] = 9
(ROOT / "reports/round3/r3_feat_data2.json").write_text(json.dumps(out, indent=1, default=float))
