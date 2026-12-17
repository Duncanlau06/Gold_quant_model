"""Static charts for the notebook and ANALYSIS.md.

Style: light surface, hairline solid grid, 2px lines, categorical colours in a fixed
(colour-blind-validated) order, every line named at its end in ink colours, reference
lines dashed and labelled with their value, no dual axes.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4, fixed order
POS, NEG = "#257de0", "#ec4647"  # diverging poles
INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff", "savefig.facecolor": "#ffffff",
        "axes.edgecolor": AXIS, "axes.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1.0, "grid.linestyle": "-",
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
        "font.size": 10.5, "legend.frameon": False, "lines.linewidth": 2.0, "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round", "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def _finish(fig, path):
    if path is None:
        return fig
    fig.savefig(path)
    plt.close(fig)
    return None


def _ref_line(ax, value, label, axis="x"):
    """Reference line: 1.5px dashed, secondary ink, named with its number."""
    kw = dict(color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    if axis == "x":
        ax.axvline(value, **kw)
        ax.annotate(label, (value, 1.0), xycoords=("data", "axes fraction"), xytext=(4, -2),
                    textcoords="offset points", va="top", ha="left", color=INK2, fontsize=9.5)
    else:
        ax.axhline(value, **kw)
        ax.annotate(label, (1.0, value), xycoords=("axes fraction", "data"), xytext=(-2, 4),
                    textcoords="offset points", va="bottom", ha="right", color=INK2, fontsize=9.5)


def _spread(values: list[float], gap: float) -> list[float]:
    """Positions as close as possible to the sorted ``values``, at least ``gap`` apart:
    overlapping labels merge into a group centred on its members' mean."""
    groups = [[v] for v in values]

    def place(g):
        return [np.mean(g) + (k - (len(g) - 1) / 2) * gap for k in range(len(g))]

    merged = True
    while merged:
        merged = False
        for i in range(len(groups) - 1):
            if place(groups[i])[-1] + gap > place(groups[i + 1])[0] + 1e-12:
                groups[i] += groups.pop(i + 1)
                merged = True
                break
    return [p for g in groups for p in place(g)]


def _end_labels(ax, series: dict[str, pd.Series], colors: dict[str, str], fmt, log=False, min_gap=0.06):
    """Name each line at its end; labels that would collide are spread around their mean."""
    ends = sorted(((np.log10(float(s.iloc[-1])) if log else float(s.iloc[-1]), float(s.iloc[-1]), name)
                   for name, s in series.items()), key=lambda e: e[0])
    lo, hi = ax.get_ylim()
    span = (np.log10(hi) - np.log10(lo)) if log else (hi - lo)
    positions = _spread([e[0] for e in ends], min_gap * span)
    x = list(series.values())[0].index[-1]
    for pos, (_, y, name) in zip(positions, ends):
        ypos = 10 ** pos if log else pos
        ax.plot([x], [y], marker="o", markersize=8, color=colors[name], markeredgecolor="#ffffff", markeredgewidth=2,
                zorder=5, clip_on=False)
        ax.annotate(f"{name}  {fmt(y)}", (x, ypos), xytext=(10, 0), textcoords="offset points", va="center",
                    ha="left", color=INK, fontsize=10)


def null_test_figure(null: pd.DataFrame, published_auc: float, real_auc: dict[str, float] | None = None,
                     path: Path | None = None) -> "plt.Figure | None":
    """Null-test AUCs per procedure and null type, with the real-target AUC marked.

    ``null`` has columns procedure ("original"/"clean"), auc and optionally null
    ("shuffle"/"shift"); ``real_auc`` maps procedure to its AUC on the real target."""
    null = null.assign(null=null["null"] if "null" in null else "shuffle")
    names = {"original": "Original procedure", "clean": "Selection on training data only"}
    kinds = {"shuffle": "shuffled target", "shift": "time-shifted target"}
    rows = [(p, k) for p in names for k in kinds if ((null["procedure"] == p) & (null["null"] == k)).any()]
    fig, ax = plt.subplots(figsize=(9.5, 1.1 * len(rows) + 1.6))
    rng = np.random.default_rng(0)
    for i, (proc, kind) in enumerate(rows):
        y = len(rows) - 1 - i
        v = null.loc[(null["procedure"] == proc) & (null["null"] == kind), "auc"].dropna().to_numpy()
        ax.scatter(v, y + rng.uniform(-0.13, 0.13, len(v)), s=56, color=SERIES[0], alpha=0.85,
                   edgecolor="#ffffff", linewidth=1.5, zorder=3, label="one run, no link to the target" if i == 0 else None)
        ax.plot([v.mean()] * 2, [y - 0.24, y + 0.24], color=INK, linewidth=2, zorder=4)
        ax.annotate(f"mean {v.mean():.3f}", (v.mean(), y + 0.27), ha="center", va="bottom", color=INK, fontsize=9.5,
                    bbox=dict(boxstyle="square,pad=0.1", fc="#ffffff", ec="none"), zorder=6)
        if real_auc and proc in real_auc:
            ax.scatter([real_auc[proc]], [y], s=110, marker="D", color=SERIES[1], edgecolor="#ffffff", linewidth=1.5,
                       zorder=5, label="same procedure, real target" if i == 0 else None)
    ax.set_yticks(range(len(rows))[::-1], [f"{names[p]}\n{kinds[k]}" for p, k in rows])
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.grid(axis="y", visible=False)
    _ref_line(ax, 0.5, "no skill 0.500")
    _ref_line(ax, published_auc, f"notebook's reported AUC {published_auc:.3f}")
    ax.set_xlabel("Test-set AUC (published period, data to January 2025)")
    ax.set_title("The original selection procedure finds \"signal\" in pure noise", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.5,
              borderaxespad=0.2, fontsize=9.5)
    return _finish(fig, path)


def ablation_figure(ablation: dict, path: Path | None = None) -> "plt.Figure | None":
    steps = list(ablation)
    sharpe = [ablation[s]["strategy_sharpe"] for s in steps]
    market = ablation[steps[-1]]["market_sharpe"]  # real dates, as in every row but the first
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    y = np.arange(len(steps))[::-1]
    ax.barh(y, sharpe, height=0.45, color=SERIES[0], zorder=3)
    for yi, v in zip(y, sharpe):
        ax.annotate(f"{v:.2f}", (v, yi), xytext=(6 if v >= 0 else -6, 0), textcoords="offset points",
                    ha="left" if v >= 0 else "right", va="center", color=INK, fontsize=10)
    ax.set_yticks(y, steps)
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=AXIS, linewidth=1)
    _ref_line(ax, market, f"buy & hold {market:.2f}")
    lo = min(0, min(sharpe)) - 0.15
    ax.set_xlim(lo, max(max(sharpe), market) + 0.35)
    ax.set_xlabel("Sharpe ratio of the notebook's rolling backtest (each row adds one fix to the one above)")
    ax.set_title("Fixing the backtest's timing removes most of the reported edge")
    return _finish(fig, path)


def equity_figure(curves: dict[str, pd.DataFrame], path: Path | None = None) -> "plt.Figure | None":
    """``curves`` maps a display name to a backtest frame (same days for all)."""
    colors = dict(zip(curves, SERIES))
    eq = {k: (1 + bt["ret"]).cumprod() for k, bt in curves.items()}
    dd = {k: v / v.cummax() - 1 for k, v in eq.items()}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.12})
    for k, s in eq.items():
        a1.plot(s.index, s, color=colors[k], label=k)
    a1.set_yscale("log")
    top = max(float(v.max()) for v in eq.values())
    a1.yaxis.set_major_locator(FixedLocator([t for t in (0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16) if t <= top * 1.1]))
    a1.yaxis.set_minor_locator(NullLocator())
    a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    a1.set_ylabel("Growth of $1 (log scale)")
    _end_labels(a1, eq, colors, lambda v: f"${v:.2f}", log=True)
    a1.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=len(eq), borderaxespad=0.3, handlelength=1.6)
    for k, s in dd.items():
        a2.plot(s.index, s, color=colors[k], linewidth=1.6)
    a2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    a2.set_ylabel("Drawdown")
    a1.set_title("Out-of-sample, after 2 bp costs, cash earns T-bills", pad=30)
    return _finish(fig, path)


def auc_by_year_figure(yearly: pd.DataFrame, path: Path | None = None, model: str = "ensemble") -> "plt.Figure | None":
    v = yearly[model] - 0.5
    fig, ax = plt.subplots(figsize=(10, 3.8))
    colors = [POS if x >= 0 else NEG for x in v]
    ax.bar(v.index.astype(int), v, bottom=0.5, width=0.6, color=colors, zorder=3)
    ax.axhline(0.5, color=AXIS, linewidth=1)
    ax.set_ylabel("Out-of-sample AUC")
    ax.set_xticks(v.index.astype(int), [str(int(y)) if int(y) % 2 == 0 else "" for y in v.index], )
    worst, best = v.idxmin(), v.idxmax()
    for yr in (worst, best):
        ax.annotate(f"{yearly.loc[yr, model]:.2f}", (yr, 0.5 + v[yr]), xytext=(0, 4 if v[yr] >= 0 else -4),
                    textcoords="offset points", ha="center", va="bottom" if v[yr] >= 0 else "top", color=INK, fontsize=9.5)
    ax.set_ylim(min(0.45, 0.5 + v.min() - 0.03), max(0.55, 0.5 + v.max() + 0.03))
    ax.set_title(f"No year-to-year consistency: {model} AUC by calendar year (0.50 = coin flip)")
    ax.grid(axis="x", visible=False)
    return _finish(fig, path)


def relative_loss_figure(rel: pd.DataFrame, path: Path | None = None) -> "plt.Figure | None":
    """Yearly forecast loss of each column relative to the EWMA baseline (negative = better)."""
    fig, ax = plt.subplots(figsize=(10, 4.2))
    colors = dict(zip(rel.columns, SERIES))
    years = rel.index.astype(int)
    for c in rel.columns:
        ax.plot(years, rel[c], color=colors[c], marker="o", markersize=6, markeredgecolor="#ffffff",
                markeredgewidth=1.5, label=c)
    # name the baseline over the latest three years whose lines all stay below it
    ax.axhline(0.0, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    clear = (rel.max(axis=1) < 0).astype(int).rolling(3).sum().shift(-2) == 3
    x0 = int(clear[clear].index[-1]) if clear.any() else int(years[0])
    ax.annotate("EWMA baseline 0%", (x0, 0.0), xytext=(4, 4), textcoords="offset points",
                va="bottom", ha="left", color=INK2, fontsize=9.5)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0%}"))
    ax.set_ylabel("QLIKE loss relative to EWMA")
    ax.set_xticks(years, [str(y) if y % 2 == 0 else "" for y in years])
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=len(rel.columns), borderaxespad=0.3)
    ax.set_title("Volatility forecast error by year, next 21 trading days (lower is better)", pad=28)
    return _finish(fig, path)
