"""Round 3 neural-net experiment. Run: python scripts/r3_nn.py"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gold_quant.config import Config
from gold_quant.data import build_dataset
from gold_quant.evaluation import block_bootstrap_auc, bootstrap_sharpe_diff, deflated_sharpe, paired_auc_diff
from gold_quant.features import make_features, make_labels, modelling_frame
from gold_quant.pipeline import ExperimentResult, evaluate, walk_forward_predict
from gold_quant.r3_nn import CONFIGS, nn_walk_forward, sequence_panel

REFIT = 63
SEEDS = (0, 1, 2)
cfg = Config(refit_every=REFIT, models=("logit",))
ds = build_dataset()
X, lab, dropped = modelling_frame(make_features(ds, cfg.cross_asset_lag), make_labels(ds.gld, ds.rf, cfg.horizon))
panel = sequence_panel(ds, cfg.cross_asset_lag)
y = lab["label"]

base_p, base_rate, imps, folds = walk_forward_predict(X, y, models=("logit",), horizon=cfg.horizon, min_train=cfg.min_train,
                                                       refit_every=REFIT, embargo=cfg.embargo)
probs = base_p.rename(columns={"logit": "logit_baseline"})
for name in CONFIGS:
    t = time.time()
    probs[name] = nn_walk_forward(X, y, panel, name, SEEDS, cfg.horizon, cfg.min_train, REFIT, cfg.embargo)
    print(name, round(time.time() - t), "s", flush=True)
nn_cols = list(CONFIGS)
probs["nn_ensemble"] = probs[nn_cols].mean(axis=1)
probs = probs.where(probs["logit_baseline"].notna())
res = ExperimentResult(cfg, X, lab, probs, base_rate, imps, folds, dropped)
ev = evaluate(res, ds)
bts, perf = ev["backtests"], ev["performance"]
bh = bts["buy_and_hold"]["excess"]
trial_sh = [float(perf.loc[c, "sharpe"]) for c in nn_cols + ["nn_ensemble"]]
rows, out = [], {}
for c in nn_cols + ["nn_ensemble", "logit_baseline"]:
    lo, hi = block_bootstrap_auc(probs[c], y)
    pd_ = paired_auc_diff(probs[c], probs["logit_baseline"], y) if c != "logit_baseline" else None
    sd = bootstrap_sharpe_diff(bts[c]["excess"], bh)
    dsr = deflated_sharpe(bts[c]["excess"], trial_sh)
    f = ev["forecasts"].loc[c]
    out[c] = dict(auc=f["auc"], auc_ci=[lo, hi], log_loss_skill=f["log_loss_skill"], ic=f["ic_spearman"], paired_vs_logit=pd_,
                  sharpe_diff_vs_bh=sd, deflated_sharpe=dsr, perf=perf.loc[c].to_dict())
    rows.append(f"| {c} | {f['auc']:.3f} | {lo:.3f} to {hi:.3f} | " +
                (f"{pd_['diff']:+.3f} [{pd_['ci_low']:+.3f}, {pd_['ci_high']:+.3f}]" if pd_ else "-") +
                f" | {f['log_loss_skill']:+.3f} | {perf.loc[c,'cagr']:.1%} | {perf.loc[c,'sharpe']:.2f} | {perf.loc[c,'max_drawdown']:.1%} | "
                f"{perf.loc[c,'exposure']:.0%} | {sd['diff']:+.2f} [{sd['ci_low']:+.2f}, {sd['ci_high']:+.2f}] | {dsr:.2f} |")
bhp = perf.loc["buy_and_hold"]
rows.append(f"| buy_and_hold | - | - | - | - | {bhp['cagr']:.1%} | {bhp['sharpe']:.2f} | {bhp['max_drawdown']:.1%} | 100% | - | - |")
out["_meta"] = dict(n_trials=len(trial_sh), refit_every=REFIT, seeds=list(SEEDS), oos_start=str(probs.dropna().index[0].date()),
                    oos_end=str(probs.dropna().index[-1].date()), n_features=X.shape[1], seq_channels=list(panel.columns))
json.dump(out, open(ROOT / "reports/round3/r3_nn.json", "w"), indent=1, default=float)
table = ("| model | AUC | 95% CI | AUC diff vs logit [CI] | log-loss skill | CAGR | Sharpe | max DD | exposure | Sharpe - B&H [CI] | deflated Sharpe |\n"
         "|---|---|---|---|---|---|---|---|---|---|---|\n" + "\n".join(rows))
(ROOT / "reports/round3/r3_nn_table.md").write_text(table)
print(table)
