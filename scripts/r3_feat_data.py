"""Run r3_feat experiments. python scripts/r3_feat.py"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
from gold_quant.config import Config
from gold_quant.data import build_dataset
from gold_quant.evaluation import block_bootstrap_auc, bootstrap_sharpe_diff, deflated_sharpe, paired_auc_diff
from gold_quant.pipeline import evaluate, run_experiment
from gold_quant.r3_feat_data import make_group_features

ds = build_dataset()
G = make_group_features(ds)
configs = {"baseline": None, **{k: G[k] for k in ["G1", "G2", "G3", "G4", "G5", "ALL"]}}
runs = {}
for name, ex in configs.items():
    # common sample start: use the same modelling window for all so comparisons are paired on shared days
    res = run_experiment(ds, Config(), extra_features=ex)
    runs[name] = (res, evaluate(res, ds))
    print(name, res.X.shape, flush=True)
# per-config rows
out, sharpes = {}, []
for name, (res, ev) in runs.items():
    for m in ["logit", "xgb", "ensemble"]:
        sharpes.append(float(ev["performance"].loc[m, "sharpe"]) if "sharpe" in ev["performance"].columns else np.nan)
print(runs["baseline"][1]["performance"].columns.tolist())
y = runs["baseline"][0].labels["label"]
for name, (res, ev) in runs.items():
    out[name] = {}
    for m in ["logit", "xgb", "ensemble"]:
        p = res.probs[m].dropna()
        ci = block_bootstrap_auc(p, y)
        auc = float(ev["forecasts"].loc[m, "auc"])
        d = {"n": len(p), "start": str(p.index[0].date()), "auc": auc, "auc_ci": [float(ci[0]), float(ci[1])]}
        bp = runs["baseline"][0].probs[m]
        if name != "baseline":
            d["paired_vs_base"] = paired_auc_diff(p, bp, y)
        bt = ev["backtests"]
        d["perf"] = {k: (float(v) if k not in ("start","end") else str(v)) for k, v in ev["performance"].loc[m].items()}
        d["sharpe_diff_vs_bh"] = bootstrap_sharpe_diff(bt[m]["excess"], bt["buy_and_hold"]["excess"])
        out[name][m] = d
        print(name, m, round(auc, 4), d.get("paired_vs_base", {}).get("diff"), flush=True)
    out[name]["buy_and_hold"] = {k: (float(v) if k not in ("start","end") else str(v)) for k, v in ev["performance"].loc["buy_and_hold"].items()}
# deflated sharpe with 30 trials
scol = [c for c in runs["baseline"][1]["performance"].columns if "sharpe" in c.lower()][0]
trial = [float(ev["performance"].loc[m, scol]) for _, (_, ev) in runs.items() for m in ["logit", "xgb", "ensemble"]]
prev = json.loads((ROOT / "reports/round3/r3_feat.json").read_text())
trial += [prev[c][m]["perf"]["sharpe"] for c in ["baseline", "A", "B", "A+B"] for m in ["logit", "xgb", "ensemble"]]
for name, (res, ev) in runs.items():
    for m in ["logit", "xgb", "ensemble"]:
        out[name][m]["deflated_sharpe_30trials"] = deflated_sharpe(ev["backtests"][m]["excess"], trial)
# feature importance for A (xgb mean gain, logit |coef|)
imp = {}
for name in ["G1", "G2", "G3", "G4", "G5", "ALL"]:
    res = runs[name][0]
    newc = list(configs[name].columns)
    imp[name] = {m: res.importances[m][newc].abs().mean().round(4).to_dict() for m in ["xgb", "logit"]}
out["importances_new_features"] = imp
out["trials"] = 30
Path(ROOT / "reports/round3/r3_feat_data.json").write_text(json.dumps(out, indent=1, default=float))
