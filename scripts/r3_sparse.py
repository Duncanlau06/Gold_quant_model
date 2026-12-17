"""Round 3 sparse-model experiment. Pre-registration is in reports/round3/r3_sparse.md.
    python scripts/r3_sparse.py
"""
from __future__ import annotations
import json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gold_quant.backtest import buy_and_hold, performance, rebalance, run_backtest, signal_from_probs
from gold_quant.data import build_dataset
from gold_quant.evaluation import block_bootstrap_auc, bootstrap_sharpe_diff, classification_report, deflated_sharpe, paired_auc_diff
from gold_quant.features import make_features, make_labels, modelling_frame
from gold_quant.r3_sparse import walk_forward_sparse

warnings.filterwarnings("ignore")
HORIZONS = (21, 42, 63)
KINDS = ("logit_l2", "l1", "enet", "l1_cv")
ds = build_dataset()
asset = ds.gld.pct_change()
feats = make_features(ds)
out = {"auc": {}, "paired_vs_logit": {}, "bt": {}, "stability": {}, "chosenC": {}}
trial_sharpes, bts = [], {}
for h in HORIZONS:
    t0 = time.time()
    lab = make_labels(ds.gld, ds.rf, h)
    X, L, _ = modelling_frame(feats, lab)
    probs, base, sel, cc = walk_forward_sparse(X, L["label"], h)
    oos = probs.dropna(how="all")
    bh = buy_and_hold(asset, ds.rf).loc[oos.index[0]:]
    for k in KINDS:
        key = f"h{h}_{k}"
        r = classification_report(oos[k], L["label"], L["fwd_excess"], base)
        lo, hi = block_bootstrap_auc(oos[k], L["label"], block=max(21, h))
        r.update(auc_lo=lo, auc_hi=hi)
        if k != "logit_l2":
            d = paired_auc_diff(oos[k], oos["logit_l2"], L["label"], block=max(21, h))
            out["paired_vs_logit"][key] = {kk: (v if isinstance(v, str) else float(v)) for kk, v in d.items()}
        out["auc"][key] = {a: float(b) for a, b in r.items()}
        s = signal_from_probs(oos[k], base)  # long when p > training base rate
        s = s.where(oos[k].notna())
        for mode, sig in (("rebal", rebalance(s, h)), ("tranche", s.rolling(h, min_periods=1).mean().where(s.notna()))):
            bt = run_backtest(sig.dropna(), asset, ds.rf, 2.0, 1)
            bts[(key, mode)] = bt
        # selection stability
        nz = (sel[k].abs() > 1e-12).mean() if k != "logit_l2" else None
        if nz is not None:
            out["stability"][key] = {"mean_n_selected": float((sel[k].abs() > 1e-12).sum(axis=1).mean()),
                                     "freq": nz.sort_values(ascending=False).round(3).to_dict()}
    out["chosenC"][f"h{h}"] = cc.value_counts().sort_index().to_dict()
    print(h, "done", round(time.time() - t0), "s", flush=True)
# common window for backtests
start = max(b.index[0] for b in bts.values()); end = min(b.index[-1] for b in bts.values())
bh = buy_and_hold(asset, ds.rf).loc[start:end]
perf_bh = performance(bh)
for (key, mode), bt in bts.items():
    bt = bt.loc[start:end]
    trial_sharpes.append(performance(bt)["sharpe"])
for (key, mode), bt in bts.items():
    bt = bt.loc[start:end]
    p = performance(bt)
    d = bootstrap_sharpe_diff(bt["excess"], bh["excess"])
    out["bt"][f"{key}_{mode}"] = {**{k: (float(v) if not isinstance(v, str) else v) for k, v in p.items()},
        "sharpe_diff_vs_bh": float(d["diff"]), "diff_ci": [float(d["ci_low"]), float(d["ci_high"])], "p_not_better": d["p_value_a_not_better"],
        "dsr": float(deflated_sharpe(bt["excess"], trial_sharpes))}
out["bh"] = {k: (float(v) if not isinstance(v, str) else v) for k, v in perf_bh.items()}
out["n_trials_models_horizons"] = len(HORIZONS) * len(KINDS)
out["n_backtests"] = len(trial_sharpes)
json.dump(out, open(ROOT / "reports/round3/r3_sparse.json", "w"), indent=1, default=str)
print(pd.DataFrame(out["auc"]).T[["auc", "auc_lo", "auc_hi", "log_loss_skill"]].round(3))
print(pd.DataFrame(out["paired_vs_logit"]).T.round(3))
print(pd.DataFrame(out["bt"]).T[["cagr", "sharpe", "max_drawdown", "exposure", "turnover_per_year", "sharpe_diff_vs_bh", "p_not_better", "dsr"]].round(3))
print(out["bh"])
