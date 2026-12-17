"""Round 3 r3_online: run the pre-registered trials. python scripts/r3_online.py"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
from gold_quant.backtest import buy_and_hold, performance, run_backtest, signal_from_probs, trend_signal
from gold_quant.config import Config
from gold_quant.data import build_dataset
from gold_quant.evaluation import block_bootstrap_auc, bootstrap_sharpe_diff, deflated_sharpe, paired_auc_diff
from gold_quant.pipeline import run_experiment
from gold_quant import r3_online as R
from sklearn.metrics import roc_auc_score

ds = build_dataset()
cfg = Config(models=("logit",))
res = run_experiment(ds, cfg)
X, y, fx = res.X, res.labels["label"], res.labels["fwd_excess"]
base = res.probs["logit"]
start = int(np.argmax(base.notna().to_numpy()))
E = R.expert_signals(ds, X)
E9 = E.drop(columns="mom_252d")
vol63 = np.log(ds.gld).diff().rolling(63).std().reindex(X.index)
P = {}
P["O1 sgd lr.002"] = pd.Series(R.online_linear(X, y, start, kind="sgd", lr=0.002), X.index)
P["O2 sgd lr.01"] = pd.Series(R.online_linear(X, y, start, kind="sgd", lr=0.01), X.index)
P["O3 ekf q1e-5"] = pd.Series(R.online_linear(X, y, start, kind="ekf", q=1e-5), X.index)
P["O4 ekf q1e-4"] = pd.Series(R.online_linear(X, y, start, kind="ekf", q=1e-4), X.index)
H = lambda e, **k: pd.Series(R.hedge(e, y, fx, vol63, start, **k), X.index)
P["H1 hedge label d.995"] = H(E9, loss="label", discount=0.995)
P["H2 hedge label d1"] = H(E9, loss="label", discount=1.0)
P["H3 hedge ret d.995"] = H(E9, loss="ret", discount=0.995)
P["H4 hedge ret d1"] = H(E9, loss="ret", discount=1.0)
P["L1 hedge label d.98"] = H(E9, loss="label", discount=0.98)
P["L2 equal-weight experts"] = pd.Series(E9.mean(axis=1).to_numpy(), X.index).where(base.notna())
P["L3 hedge +mom252"] = H(E, loss="label", discount=0.995)
NTRIAL = len(P)

ret = ds.gld.pct_change()
oos = base.dropna().index
def bt(sig): return run_backtest(sig, ret, ds.rf, cfg.cost_bps, cfg.execution_lag).loc[oos[0]:]
BT = {"baseline logit": bt(signal_from_probs(base, 0.5)),
      "trend_200d": bt(trend_signal(ds.gld)), "buy_and_hold": buy_and_hold(ret, ds.rf).loc[oos[0]:]}
for name, e in E.items():
    BT[f"expert {name}"] = bt(e.where(base.notna()))
for k, p in P.items():
    BT[k] = bt(signal_from_probs(p.where(base.notna()), 0.5))
bh = BT["buy_and_hold"]["excess"]
prior = pd.read_csv(ROOT / "reports/trials.csv")["sharpe"].dropna().tolist()
mine = [performance(BT[k])["sharpe"] for k in P]
alltr = prior + mine
rows = {}
for k in ["baseline logit"] + list(P):
    p = base if k == "baseline logit" else P[k]
    r = {"auc": roc_auc_score(y[oos].dropna(), p[y[oos].dropna().index])}
    r["auc_ci"] = [float(v) for v in block_bootstrap_auc(p, y)]
    if k != "baseline logit":
        pd_ = paired_auc_diff(p, base, y); r["paired_auc_vs_logit"] = pd_
    perf = performance(BT[k]); r.update({kk: perf[kk] for kk in ("cagr", "vol", "sharpe", "max_drawdown", "exposure", "turnover_per_year")})
    sd = bootstrap_sharpe_diff(BT[k]["excess"], bh); r["sharpe_diff_vs_bh"] = sd
    if k != "baseline logit":
        r["deflated_sharpe"] = deflated_sharpe(BT[k]["excess"], alltr)
    rows[k] = r
bench = {k: {kk: performance(BT[k])[kk] for kk in ("cagr", "vol", "sharpe", "max_drawdown", "exposure")}
         for k in BT if k.startswith("expert") or k in ("trend_200d", "buy_and_hold")}
out = {"oos_start": str(oos[0].date()), "oos_end": str(oos[-1].date()), "n_oos": len(oos),
       "n_trials_new": NTRIAL, "n_trials_total": len(alltr), "results": rows, "benchmarks": bench}
(ROOT / "reports/round3/r3_online.json").write_text(json.dumps(out, indent=1, default=float))
f = lambda x: f"{x:.3f}"
L = ["| model | AUC [95% CI] | AUC diff vs logit [CI] | CAGR | Sharpe | maxDD | expo | Sharpe-BH [CI] | DSR |", "|---|---|---|---|---|---|---|---|---|"]
for k, r in rows.items():
    pa = r.get("paired_auc_vs_logit"); sd = r["sharpe_diff_vs_bh"]
    L.append(f"| {k} | {f(r['auc'])} [{f(r['auc_ci'][0])}, {f(r['auc_ci'][1])}] | " +
             (f"{pa['diff']:+.3f} [{pa['ci_low']:+.3f}, {pa['ci_high']:+.3f}]" if pa else "-") +
             f" | {r['cagr']:.1%} | {r['sharpe']:.2f} | {r['max_drawdown']:.0%} | {r['exposure']:.0%} | {sd['diff']:+.2f} [{sd['ci_low']:+.2f}, {sd['ci_high']:+.2f}] | {f(r['deflated_sharpe']) if 'deflated_sharpe' in r else '-'} |")
L += ["", "| benchmark | CAGR | Sharpe | maxDD | expo |", "|---|---|---|---|---|"]
for k, r in bench.items():
    L.append(f"| {k} | {r['cagr']:.1%} | {r['sharpe']:.2f} | {r['max_drawdown']:.0%} | {r['exposure']:.0%} |")
(ROOT / "reports/round3/_r3_online_table.md").write_text("\n".join(L))
print("\n".join(L)); print(out["oos_start"], out["oos_end"], out["n_oos"], out["n_trials_total"])
