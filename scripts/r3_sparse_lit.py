"""Literature variants (pre-registered L-a, L-b in reports/round3/r3_sparse.md)."""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gold_quant.backtest import buy_and_hold, performance, rebalance, run_backtest, signal_from_probs
from gold_quant.data import build_dataset
from gold_quant.evaluation import block_bootstrap_auc, bootstrap_sharpe_diff, deflated_sharpe
from gold_quant.features import make_features, make_labels, modelling_frame
from gold_quant.models import make_model
from gold_quant.r3_sparse import walk_forward_sparse
from gold_quant.pipeline import walk_forward_predict
warnings.filterwarnings("ignore")
ds = build_dataset(); asset = ds.gld.pct_change(); feats = make_features(ds)
RR = ["real10", "real10_chg_21", "bei10_chg_21", "dxy_ret_21"]

def nonoverlap_auc(p, y, h):
    df = pd.concat({"p": p, "y": y}, axis=1).dropna()
    a = [roc_auc_score(df.y.iloc[o::h], df.p.iloc[o::h]) for o in range(h)]
    return float(np.mean(a)), len(df) // h

main = json.load(open(ROOT / "reports/round3/r3_sparse.json"))
out = {"rr_only": {}, "nonoverlap": {}}
bts = {}
for h in (21, 42, 63):
    lab = make_labels(ds.gld, ds.rf, h)
    X, L, _ = modelling_frame(feats, lab)
    # non-overlap AUC for all main configs
    probs, base, sel, _ = walk_forward_sparse(X, L["label"], h)
    oos = probs.dropna(how="all")
    for k in probs.columns:
        a, n = nonoverlap_auc(oos[k], L["label"], h)
        # CI: block bootstrap on the h-subsampled series (offset 0), block of 3 obs
        lo, hi = block_bootstrap_auc(oos[k].iloc[::h], L["label"], block=3)
        out["nonoverlap"][f"h{h}_{k}"] = {"auc_mean_over_offsets": a, "n_eff": n, "ci_offset0": [float(lo), float(hi)]}
    # rr_only
    pr, bs, _, _ = walk_forward_predict(X[RR], L["label"], models=("logit",), horizon=h)
    p = pr["logit"].dropna()
    p = p[L["label"].reindex(p.index).notna()]
    r = L["label"].reindex(p.index)
    lo, hi = block_bootstrap_auc(p, L["label"], block=max(21, h))
    a, n = nonoverlap_auc(p, L["label"], h)
    out["rr_only"][f"h{h}"] = {"auc": float(roc_auc_score(r, p)), "ci": [float(lo), float(hi)], "nonoverlap_auc": a, "n_eff": n}
    s = signal_from_probs(pr["logit"], bs)
    bts[(f"h{h}_rr_only", "rebal")] = run_backtest(rebalance(s, h).dropna(), asset, ds.rf, 2.0, 1)
    bts[(f"h{h}_rr_only", "tranche")] = run_backtest(s.rolling(h, min_periods=1).mean().where(s.notna()).dropna(), asset, ds.rf, 2.0, 1)
    print(h, "done", flush=True)
# deflated Sharpe pool: 24 main Sharpes (from json, same window not guaranteed) + 6 new
pool = [v["sharpe"] for v in main["bt"].values()] + [performance(b)["sharpe"] for b in bts.values()]
start = pd.Timestamp(main["bh"]["start"]); end = pd.Timestamp(main["bh"]["end"])
bh = buy_and_hold(asset, ds.rf).loc[start:end]
out["rr_bt"] = {}
for (k, m), bt in bts.items():
    bt = bt.loc[start:end]; pf = performance(bt); d = bootstrap_sharpe_diff(bt["excess"], bh["excess"])
    out["rr_bt"][f"{k}_{m}"] = {"sharpe": float(pf["sharpe"]), "cagr": float(pf["cagr"]), "exposure": float(pf["exposure"]),
        "diff_vs_bh": float(d["diff"]), "ci": [float(d["ci_low"]), float(d["ci_high"])], "p_not_better": d["p_value_a_not_better"],
        "dsr_30trials": float(deflated_sharpe(bt["excess"], pool))}
json.dump(out, open(ROOT / "reports/round3/r3_sparse_lit.json", "w"), indent=1)
print(json.dumps(out, indent=1))
