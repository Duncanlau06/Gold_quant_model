"""Round-3 overview chart: accuracy (AUC) and best-strategy Sharpe for each experiment.

Numbers are copied from reports/round3/SUMMARY.md (best configuration per experiment,
chosen by AUC in the left panel and by Sharpe in the right, so they can differ).
    python scripts/r3_chart.py   ->  reports/figures/round3_overview.png
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
# name, best AUC, CI low, CI high, best Sharpe
ROWS = [
    ("Sparse linear, 21-63 day", 0.538, 0.449, 0.634, 0.48),
    ("SVM / k-NN", 0.522, 0.483, 0.560, 0.56),
    ("Neural nets", 0.513, 0.474, 0.549, 0.51),
    ("Online learning", 0.512, 0.473, 0.552, 0.60),
    ("LightGBM / CatBoost", 0.495, 0.451, 0.535, 0.48),
    ("Meta-labelling", 0.498, 0.453, 0.541, 0.47),
    ("Random forests", 0.489, 0.453, 0.524, 0.48),
    ("Regime HMMs", 0.488, 0.447, 0.530, 0.67),
    ("More data sources", 0.484, 0.445, 0.527, 0.52),
]
BH_SHARPE, BLUE, INK, MUTED, GRID = 0.484, "#257de0", "#191919", "#666666", "#e6e6e6"

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5), sharey=True, dpi=200)
y = list(range(len(ROWS)))[::-1]
for ax in (a, b):
    ax.set_facecolor("white"); ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(colors=MUTED, length=0)
a.set_yticks(y); a.set_yticklabels([r[0] for r in ROWS], color=INK, fontsize=10)

for yi, (n, auc, lo, hi, sh) in zip(y, ROWS):
    a.plot([lo, hi], [yi, yi], color=BLUE, lw=2, solid_capstyle="round", alpha=0.45)
    a.plot(auc, yi, "o", ms=8, color=BLUE, mec="white", mew=1.5)
    a.text(0.655, yi, f"{auc:.3f}", va="center", ha="left", color=MUTED, fontsize=9)
    b.plot(sh, yi, "o", ms=8, color=BLUE, mec="white", mew=1.5)
    b.text(max(sh, BH_SHARPE) + 0.018, yi, f"{sh:.2f}", va="center", ha="left", color=MUTED, fontsize=9)

a.axvline(0.5, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
a.text(0.5, len(ROWS) - 0.15, "0.5 = coin flip", color=MUTED, fontsize=9, ha="center", va="bottom",
       bbox=dict(fc="white", ec="none", pad=1.5))
a.set_xlim(0.42, 0.70); a.set_ylim(-0.7, len(ROWS) + 0.3)
a.set_title("Direction accuracy (AUC), 95% interval", loc="left", color=INK, fontsize=11, pad=22)
b.axvline(BH_SHARPE, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
b.text(BH_SHARPE, len(ROWS) - 0.15, "buy & hold 0.48", color=MUTED, fontsize=9, ha="center", va="bottom",
       bbox=dict(fc="white", ec="none", pad=1.5))
b.set_xlim(0.30, 0.75)
b.set_title("Best strategy Sharpe ratio", loc="left", color=INK, fontsize=11, pad=22)
fig.suptitle("Round 3: no model family predicts gold's direction, and none clearly beats buy & hold",
             x=0.01, ha="left", fontsize=13, color=INK, fontweight="bold")
fig.text(0.01, 0.01, "Out of sample 2008-2026, 2 bp costs. Every AUC interval includes 0.5; every Sharpe gain over buy & hold is within noise.\n"
         "The quantile-forecast experiment has no AUC and is omitted. Evaluation windows differ slightly by experiment.",
         color=MUTED, fontsize=8, ha="left")
fig.tight_layout(rect=(0, 0.07, 1, 0.94))
out = ROOT / "reports/figures/round3_overview.png"
fig.savefig(out, facecolor="white"); print(out)
