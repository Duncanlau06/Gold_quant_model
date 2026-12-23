"""Round 4: combine the five signal families, evaluate the final model, count every trial.

Needs the scores saved by the modelling scripts (reports/cache/r4/scores/). The four
configurations below were registered in reports/round4/prereg.csv before any of those
scores existed. Writes reports/round4/final.json and prints the tables of the summary.

    python scripts/r4_final.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from gold_quant.evaluation import deflated_sharpe  # noqa: E402
from gold_quant.r4 import ensemble as E  # noqa: E402
from gold_quant.r4 import harness as H  # noqa: E402
from gold_quant.r4.core import TEST_START  # noqa: E402

FITTED = {"panel": "opus_panel", "sparse": "opus_sparse", "macro": "opus_macro", "sequence": "opus_sequence"}
PERIODS = {"2008-2012": ("2008-12-05", "2012-12-31"), "2013-2018": ("2013-01-01", "2018-12-31"),
           "2019-2022": ("2019-01-01", "2022-12-31"), "2023-2026": ("2023-01-01", "2026-12-31")}


def primary(agent: str) -> str:
    pre = pd.read_csv(H.REPORTS / "prereg.csv")
    return pre.loc[(pre["agent"] == agent) & (pre["role"] == "primary"), "name"].item()


def family_scores() -> pd.DataFrame:
    """One column per family: the configuration its author registered as primary."""
    days = H.gold_market().close.loc[TEST_START:].index
    out = {"trend": E.trend_score(H.extended_market().close)}
    out |= {fam: H.load_score(agent, primary(agent)) for fam, agent in FITTED.items()}
    df = pd.DataFrame({k: out[k].reindex(days) for k in E.FAMILIES})
    missing = df.isna().mean()
    if (missing > 0.01).any():
        raise ValueError(f"families with more than 1% missing days: {missing[missing > 0.01].to_dict()}")
    return df


def all_trials() -> list[float]:
    """Annual Sharpe ratios of every strategy configuration of rounds 1-4."""
    import r3_summary

    trials = pd.read_csv(ROOT / "reports" / "trials.csv")["sharpe"].tolist()
    for f in sorted((ROOT / "reports" / "round3").glob("r3_*.json")):
        trials += list(r3_summary.strategy_sharpes(f).values())
    led = pd.read_csv(H.REPORTS / "ledger.csv")
    return trials + led["sharpe"].tolist() + led["sharpe_long_short"].tolist()


def by_period(runs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = {}
    for label, (a, b) in PERIODS.items():
        for k, bt in runs.items():
            x = bt.loc[a:b]
            eq = (1 + x["ret"]).cumprod()
            rows[(label, k)] = {"sharpe": H._sr(x["excess"].to_numpy()), "cagr": eq.iloc[-1] ** (252 / len(x)) - 1,
                                "max_drawdown": (eq / eq.cummax() - 1).min(), "exposure": x["position"].mean()}
    return pd.DataFrame(rows).T


def leave_one_out(S: pd.DataFrame) -> pd.DataFrame:
    """Descriptive only: the final model without each family. Computed after the primary
    evaluation, never used to choose anything."""
    mk = H.gold_market()
    rows = {}
    for drop in [None, *S.columns]:
        m = H.score_metrics(E.equal_weight(S.drop(columns=drop) if drop else S), E.HORIZON, mk, rotations=0)
        rows[f"without {drop}" if drop else "all five"] = {
            "sharpe": m["performance"]["model"]["sharpe"], "max_drawdown": m["performance"]["model"]["max_drawdown"],
            "ic_21": m["ic_21"]["ic"]}
    return pd.DataFrame(rows).T


def one_close_later(runs: dict[str, pd.DataFrame]) -> dict[str, float]:
    """Descriptive: Sharpe ratios if every trade is made one close after its signal."""
    out = {}
    for k, bt in runs.items():
        held = bt["position"].shift(1).fillna(0.0)
        cost = held.diff().abs().fillna(held.iloc[0]) * H.COST_BPS / 1e4
        out[k] = H._sr((held * (bt["asset_ret"] - bt["rf"]) - cost).to_numpy()[1:])
    return out


def panel_skill() -> dict[str, dict]:
    """Question 3 per pooled model (its primary): are the 98.75% intervals of the mean IC and
    of the timing Sharpe ratio both above zero? A later row can only be a recorded bug fix."""
    path = H.REPORTS / "panel_ledger.csv"
    if not path.exists():
        return {}
    pre = pd.read_csv(H.REPORTS / "prereg.csv").query("role == 'primary'")[["agent", "name"]]
    rows = pd.read_csv(path).merge(pre, on=["agent", "name"]).drop_duplicates("agent", keep="last")
    keep = ["name", "n_assets", "mean_ic", "ic_lo", "ic_hi", "ic_lo_4", "timing_sharpe", "sharpe_lo", "sharpe_hi", "sharpe_lo_4"]
    return {r["agent"]: {**{k: r[k] for k in keep}, "skill": bool(r["ic_lo_4"] > 0 and r["sharpe_lo_4"] > 0)} for _, r in rows.iterrows()}


def main() -> None:
    mk = H.gold_market()
    S = family_scores()
    equal = E.equal_weight(S)
    shrunk, weights = E.shrunk_weights(S, mk.close, mk.rf)
    vol = H.load_score("sonnet_vol", "vol_forecast")

    results = {
        "equal_weight": H.evaluate_gold(equal, "lead", "equal_weight"),
        "equal_weight_vol_forecast": H.evaluate_gold(equal, "lead", "equal_weight_vol_forecast", vol=vol),
        "shrunk_weights": H.evaluate_gold(shrunk, "lead", "shrunk_weights"),
        "trend": H.evaluate_gold(S["trend"], "lead", "trend"),
    }
    H.save_score(equal, "lead", "equal_weight")
    final = results["equal_weight"]
    runs = final["_backtests"]
    for name, m in results.items():
        print(f"\n=== {name}\n{H.describe(m)}")

    versus = {k: H.sharpe_diff(results[k]["_backtests"]["model"]["excess"], runs["model"]["excess"])
              for k in ("equal_weight_vol_forecast", "shrunk_weights")}
    trials = all_trials()
    dsr = {k: deflated_sharpe(runs[k]["excess"], trials) for k in ("model", "trend + vol target", "neutral")}
    periods, loo = by_period({k: runs[k] for k in ("model", "neutral", "trend + vol target", "buy & hold")}), leave_one_out(S)
    corr = S.corr()

    champion, model = final["performance"]["trend + vol target"], final["performance"]["model"]
    q1 = final["vs trend + vol target"]["diff"] > 0 and final["vs trend + vol target"]["p"] < 0.05 and dsr["model"] >= 0.95
    q2 = final["vs neutral"]["p"]
    skill = panel_skill()
    q3 = {agent: r["skill"] for agent, r in skill.items()}
    later = one_close_later(runs)
    checks = {
        "Sharpe at least the champion's": model["sharpe"] >= champion["sharpe"],
        "drawdown at most 5 points deeper": model["max_drawdown"] >= champion["max_drawdown"] - 0.05,
        "forecast adds value (p < 0.10) or panel skill": bool(q2 < 0.10 or any(q3.values())),
    }
    print(f"\n{len(trials)} trials in rounds 1-4; deflated Sharpe: " + ", ".join(f"{k} {v:.3f}" for k, v in dsr.items()))
    print(f"question 1 (beats the champion): {q1}; question 2 p = {q2:.3f}; question 3 (panel skill): {q3}")
    print("adoption checks before the audit:", checks)
    print("\nfamily correlations\n", corr.round(2).to_string())
    print("\nleave one out (descriptive)\n", loo.round(3).to_string())
    print("\nby period\n", periods.round(3).to_string())
    print("\nSharpe ratios with every trade one close later:", {k: round(v, 3) for k, v in later.items()})

    out = {
        "as_of": str(S.index[-1].date()), "n_trials": len(trials), "deflated_sharpe": dsr,
        "questions": {"beats_champion": bool(q1), "p_vs_neutral": q2, "panel_skill": q3}, "adoption_checks": checks,
        "results": {k: {a: b for a, b in m.items() if not a.startswith("_")} for k, m in results.items()},
        "panel_test": skill, "one_close_later": later, "versus_primary": versus, "family_correlation": corr.to_dict(), "leave_one_out": loo.to_dict("index"),
        "by_period": {" | ".join(k): v for k, v in periods.to_dict("index").items()},
        "final_shrunk_weights": weights.iloc[-1].to_dict(),
        "latest": {"scores": S.iloc[-1].to_dict(), "combined_score": float(equal.iloc[-1]),
                   "position": float(H.size_position(equal, H.sizing_vol(mk.close)).iloc[-1])},
    }
    (H.REPORTS / "final.json").write_text(json.dumps(out, indent=1, default=float))
    cache = ROOT / "reports" / "cache" / "r4"
    pd.to_pickle({"scores": S, "equal": equal, "shrunk": shrunk, "weights": weights, "runs": runs,
                  "runs_vol": results["equal_weight_vol_forecast"]["_backtests"]}, cache / "final.pkl")


if __name__ == "__main__":
    main()
