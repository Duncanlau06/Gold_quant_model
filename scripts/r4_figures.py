"""Figures of the round-4 report, from the recorded results.

    python scripts/r4_figures.py    # after scripts/r4_final.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gold_quant.plots import equity_figure, style  # noqa: E402
from gold_quant.r4 import figures as F  # noqa: E402

R4, OUT = ROOT / "reports" / "round4", ROOT / "reports" / "figures"

# (agent, name) -> (group, label, part of the final model), in display order
CONFIGS = {
    ("lead", "equal_weight"): ("final", "FINAL MODEL: average of five", True),
    ("lead", "equal_weight_vol_forecast"): ("final", "sized with the volatility forecast", False),
    ("lead", "shrunk_weights"): ("final", "weights learned over time", False),
    ("lead", "trend"): ("trend", "Trend: momentum, nothing fitted", True),
    ("opus_panel", "pooled_average"): ("panel", "Many markets: linear + trees", True),
    ("opus_panel", "pooled_linear"): ("panel", "linear only", False),
    ("opus_panel", "pooled_trees"): ("panel", "trees only", False),
    ("opus_panel", "momentum_formula"): ("panel", "momentum formula, standardised", False),
    ("opus_macro", "bayes_groups"): ("macro", "Macro: Bayesian regression", True),
    ("opus_macro", "expected_signs"): ("macro", "expected signs, nothing fitted", False),
    ("opus_macro", "shrunk_slopes"): ("macro", "shrunk slopes", False),
    ("opus_sequence", "lstm_ensemble"): ("sequence", "Sequence: recurrent network", True),
    ("opus_sequence", "linear_ensemble"): ("sequence", "linear, without memory", False),
    ("opus_sparse", "chart_themes_sparse"): ("sparse", "Sparse encoder: charts + themes", True),
    ("opus_sparse", "chart_themes_dense"): ("sparse", "principal components instead", False),
    ("opus_sparse", "chart_themes_untrained"): ("sparse", "untrained encoder instead", False),
    ("opus_sparse", "chart_sparse"): ("sparse", "sparse encoder, charts only", False),
}


def latest(path: Path) -> pd.DataFrame:
    """The last row of each configuration: later rows are recorded bug fixes."""
    d = pd.read_csv(path).drop_duplicates(["agent", "name"], keep="last")
    d["key"] = list(zip(d["agent"], d["name"]))
    return d.set_index("key")


def gains(path: Path) -> None:
    led = latest(R4 / "ledger.csv")
    rows = [{"group": g, "label": label, "value": led.at[k, "gain_vs_neutral"], "lo": led.at[k, "gain_lo"], "hi": led.at[k, "gain_hi"],
             "accent": accent} for k, (g, label, accent) in CONFIGS.items() if k in led.index]
    F.interval_figure(pd.DataFrame(rows), "What each forecast adds to gold's Sharpe ratio",
                      "Sharpe ratio minus that of the same rule without a forecast, December 2008 to December 2026 (95% interval)", path=path)


def development_sharpe() -> dict[tuple, float]:
    """Timing Sharpe ratio of each pooled model before the test, by the measure used in the test."""
    found = {}
    for agent, key, names in (("opus_panel", "development_revised_test", {}),
                              ("opus_sequence", "development_panel_test", {"ensemble": "lstm_ensemble", "ensemble_linear": "linear_ensemble"})):
        for k, v in json.loads((R4 / f"r4_{agent.removeprefix('opus_')}.json").read_text())[key].items():
            found[agent, names.get(k, k)] = v["timing_sharpe"]
    sparse = json.loads((R4 / "r4_sparse.json").read_text())["final_configurations_in_development"]["scores"]
    names = {"chart+themes sae": "chart_themes_sparse", "chart+themes pca": "chart_themes_dense",
             "chart+themes random": "chart_themes_untrained", "chart sae": "chart_sparse"}
    return found | {("opus_sparse", names[k]): v["measure 2"]["timing_sharpe"] for k, v in sparse.items() if k in names}


def skill(path: Path) -> None:
    led, before, names = latest(R4 / "panel_ledger.csv"), development_sharpe(), CONFIGS
    rows = [{"group": names[k][0], "label": names[k][1], "before": before[k], "after": led.at[k, "timing_sharpe"], "lo": led.at[k, "sharpe_lo"],
             "hi": led.at[k, "sharpe_hi"]} for k in names if k in led.index]
    F.before_after_figure(pd.DataFrame(rows), "Trading the forecasts on 80 other markets: good before 2009, nothing since",
                          "Sharpe ratio of the forecasts' timing across all markets, before costs",
                          ("development: 1990s to 2008", "test: 2008 to 2026, with 95% interval"), fmt="{:+.2f}", path=path)


def equity(path: Path) -> None:
    runs = pd.read_pickle(ROOT / "reports" / "cache" / "r4" / "final.pkl")["runs"]
    equity_figure({"Final model": runs["model"], "Champion: trend + vol target": runs["trend + vol target"], "Buy & hold": runs["buy & hold"],
                   "Same rule, no forecast": runs["neutral"]}, path)


def main() -> None:
    style()
    OUT.mkdir(parents=True, exist_ok=True)
    gains(OUT / "r4_gains.png")
    equity(OUT / "r4_equity.png")
    skill(OUT / "r4_panel_skill.png")


if __name__ == "__main__":
    main()
