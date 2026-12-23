"""Charts of round 5, drawn from reports/round5/results.json and returns.csv.gz (no download needed).

    python scripts/r5_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gold_quant.plots import AXIS, INK, _finish, equity_figure, style  # noqa: E402
from gold_quant.r4.figures import ACCENT, CONTEXT, _rows_axis  # noqa: E402

REPORT, OUT = ROOT / "reports" / "round5", ROOT / "reports" / "figures"


def growth(path: Path) -> None:
    r = pd.read_csv(REPORT / "returns.csv.gz", index_col="date", parse_dates=True)
    names = {"equal_shares": "Six assets, same rule", "gold strategy": "Gold strategy", "buy and hold of the six": "Buy and hold of the six"}
    equity_figure({label: r[[k]].rename(columns={k: "ret"}) for k, label in names.items()}, path)


def rule_by_asset(path: Path) -> None:
    """What the rule did to each asset: Sharpe ratio and worst loss, against buy and hold."""
    res = json.loads((REPORT / "results.json").read_text())
    alone = dict(res["described only"]["each asset alone"])
    perf = res["test"]["performance"]
    alone["all six together"] = {"rule": perf["equal_shares"], "buy and hold": perf["buy and hold of the six"]}
    order = ["gold", "US stocks", "Treasuries", "commodities", "foreign stocks", "real estate", "all six together"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True, gridspec_kw={"wspace": 0.24})
    panels = [("sharpe", "Sharpe ratio", lambda v, _: f"{v:.1f}", lambda d: f"{d:+.2f}"),
              ("max_drawdown", "Worst loss from a peak", lambda v, _: f"{v:.0%}", lambda d: f"{100 * d:.0f} points less")]
    for ax, (key, label, ticks, change) in zip(axes, panels):
        y = _rows_axis(ax, order, ["one"] * 6 + ["all"])
        for yi, name in zip(y, order):
            hold, rule = alone[name]["buy and hold"][key], alone[name]["rule"][key]
            ax.plot([hold, rule], [yi, yi], color=AXIS, linewidth=2, zorder=2)
            ax.plot([hold], [yi], marker="o", markersize=9, color=CONTEXT, markeredgecolor="#ffffff", markeredgewidth=2, zorder=3)
            ax.plot([rule], [yi], marker="o", markersize=9, color=ACCENT, markeredgecolor="#ffffff", markeredgewidth=2, zorder=4)
            ax.annotate(change(rule - hold), (1.0, yi), xycoords=("axes fraction", "data"), xytext=(6, 0), textcoords="offset points",
                        va="center", ha="left", color=INK, fontsize=10)
        ax.xaxis.set_major_formatter(FuncFormatter(ticks))
        ax.set_xlabel(label)
    axes[0].set_xlim(left=0)
    axes[1].set_xlim(right=0)
    axes[0].set_title("Since 2008 the rule limited losses everywhere, but beat buy and hold only on gold", pad=30)
    handles = [Line2D([], [], color=c, marker="o", markersize=8, markeredgecolor="#ffffff", linewidth=0) for c in (CONTEXT, ACCENT)]
    axes[0].legend(handles, ["buy and hold", "with the rule (change on the right)"], loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2,
                   borderaxespad=0.3, handlelength=1.2)
    _finish(fig, path)


if __name__ == "__main__":
    style()
    growth(OUT / "r5_growth.png")
    rule_by_asset(OUT / "r5_rule_by_asset.png")
