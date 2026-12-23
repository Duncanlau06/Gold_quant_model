"""Wrote paper/rule.json once, on data to the end of 2026. Refuses to overwrite it."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gold_quant.data import load_yahoo, research_end  # noqa: E402
from gold_quant.paper import RULE_PATH, rule_id  # noqa: E402
from gold_quant.r3_hmm import fit_hmm, observations  # noqa: E402

if RULE_PATH.exists():
    sys.exit(f"{RULE_PATH} exists; the rule is frozen")
gld = load_yahoo("2004-01-01", research_end(None), {"GLD": "GLD"})["GLD"].dropna()
obs = observations(SimpleNamespace(gld=gld), "O3")
par = fit_hmm(obs.to_numpy(), 2, "O3", n_random=10, seed=0)
rule = {
    "name": "gold trend + volatility target",
    "asset": "GLD, rest in 13-week T-bills",
    "primary": {"trend_window": 200, "target_vol": 0.15, "ewma_lambda": 0.94, "max_weight": 1.0, "cost_bps": 2.0},
    "shadow": {
        "description": "primary weight x (1 - filtered probability of the riskier HMM state); round 3, H4-A2",
        "hmm": {"observations": "O3", "fitted_on": f"{obs.index[0].date()} to {obs.index[-1].date()}",
                **{k: getattr(par, k).tolist() for k in ("startprob", "transmat", "means", "covars")}},
    },
    "evaluation": {"start": "2027-01-01", "end": "2027-12-31", "execution": "next open"},
}
RULE_PATH.parent.mkdir(exist_ok=True)
RULE_PATH.write_text(json.dumps(rule, indent=2) + "\n")
print("rule", rule_id(rule))
