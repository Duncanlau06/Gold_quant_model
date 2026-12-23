"""Round-4 charts, in the style of ``gold_quant.plots``: one accent hue, context in gray,
intervals always shown, reference lines named with their value."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from ..plots import AXIS, INK, INK2, SERIES, _finish, _ref_line

ACCENT, CONTEXT = SERIES[0], "#a3a3a3"
# one-hue ramp, light to dark: "near zero" recedes into the surface
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])


def _rows_axis(ax, labels: list[str], groups: list[str] | None = None) -> np.ndarray:
    """Row positions from top to bottom, with a little extra air between groups."""
    y, pos = [], 0.0
    for i in range(len(labels)):
        if groups is not None and i and groups[i] != groups[i - 1]:
            pos -= 0.55
        y.append(pos)
        pos -= 1.0
    y = np.array(y)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_ylim(y.min() - 0.7, y.max() + 0.7)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    return y


def interval_figure(rows: pd.DataFrame, title: str, xlabel: str, reference: str = "no gain 0.00", fmt: str = "{:+.2f}",
                    path: Path | None = None) -> "plt.Figure | None":
    """Point and 95% interval per row. ``rows`` has label, group, value, lo, hi and accent
    (True for the rows the story is about; the others are drawn in gray)."""
    fig, ax = plt.subplots(figsize=(10, 0.36 * len(rows) + 0.2 * rows["group"].nunique() + 1.5))
    y = _rows_axis(ax, rows["label"].tolist(), rows["group"].tolist())
    for yi, r in zip(y, rows.itertuples()):
        c = ACCENT if r.accent else CONTEXT
        ax.plot([r.lo, r.hi], [yi, yi], color=c, linewidth=2, zorder=3)
        ax.plot([r.value], [yi], marker="o", markersize=9, color=c, markeredgecolor="#ffffff", markeredgewidth=2, zorder=4)
        ax.annotate(fmt.format(r.value), (1.0, yi), xycoords=("axes fraction", "data"), xytext=(8, 0),
                    textcoords="offset points", va="center", ha="left", color=INK, fontsize=10)
    _ref_line(ax, 0.0, reference)
    ax.set_xlabel(xlabel)
    ax.set_title(title, pad=30)
    handles = [Line2D([], [], color=c, marker="o", markersize=8, markeredgecolor="#ffffff", linewidth=2) for c in (ACCENT, CONTEXT)]
    ax.legend(handles, ["part of the final model", "other registered configuration"], loc="lower left",
              bbox_to_anchor=(0, 1.0), ncols=2, borderaxespad=0.3, handlelength=2.2)
    return _finish(fig, path)


def before_after_figure(rows: pd.DataFrame, title: str, xlabel: str, names: tuple[str, str], fmt: str = "{:+.3f}",
                        path: Path | None = None) -> "plt.Figure | None":
    """One row per model: its value in the first period (gray) and, with a 95% interval,
    in the second (blue). ``rows`` has label, group, before, after, lo and hi."""
    fig, ax = plt.subplots(figsize=(10, 0.46 * len(rows) + 0.2 * rows["group"].nunique() + 1.5))
    y = _rows_axis(ax, rows["label"].tolist(), rows["group"].tolist())
    for yi, r in zip(y, rows.itertuples()):
        ax.plot([r.lo, r.hi], [yi, yi], color=ACCENT, linewidth=2, zorder=3)
        if np.isfinite(r.before):
            ax.plot([r.before], [yi], marker="o", markersize=9, color=CONTEXT, markeredgecolor="#ffffff", markeredgewidth=2, zorder=4)
        ax.plot([r.after], [yi], marker="o", markersize=9, color=ACCENT, markeredgecolor="#ffffff", markeredgewidth=2, zorder=5)
        ax.annotate(fmt.format(r.after), (1.0, yi), xycoords=("axes fraction", "data"), xytext=(8, 0),
                    textcoords="offset points", va="center", ha="left", color=INK, fontsize=10)
    _ref_line(ax, 0.0, "no skill " + fmt.replace("+", "").format(0.0))
    ax.set_xlabel(xlabel)
    ax.set_title(title, pad=30)
    handles = [Line2D([], [], color=CONTEXT, marker="o", markersize=8, markeredgecolor="#ffffff", linewidth=0),
               Line2D([], [], color=ACCENT, marker="o", markersize=8, markeredgecolor="#ffffff", linewidth=2)]
    ax.legend(handles, list(names), loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, borderaxespad=0.3, handlelength=1.6)
    return _finish(fig, path)


def activity_figure(activity: pd.DataFrame, title: str, note: str, path: Path | None = None) -> "plt.Figure | None":
    """How strongly each named feature (column) is active over time (rows): one strip per
    feature on a single-hue scale, each scaled to its own 99th percentile."""
    a = activity.resample("QS").mean()
    a = (a / activity.quantile(0.99).replace(0, 1.0)).clip(0, 1)
    fig, axes = plt.subplots(a.shape[1], 1, figsize=(10, 0.46 * a.shape[1] + 1.4), sharex=True, gridspec_kw={"hspace": 0.28})
    edges = np.append(a.index.to_numpy(), a.index[-1] + pd.offsets.QuarterBegin(startingMonth=1))
    for ax, name in zip(np.atleast_1d(axes), a.columns):
        mesh = ax.pcolormesh(edges, [0, 1], a[[name]].T.to_numpy(), cmap=BLUES, vmin=0, vmax=1, shading="flat")
        ax.set_yticks([0.5], [name])
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.grid(visible=False)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", length=0)
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, edgecolor=AXIS, linewidth=0.6))
    np.atleast_1d(axes)[0].set_title(title, pad=12)
    np.atleast_1d(axes)[-1].annotate(note, (0, 0), xycoords="axes fraction", xytext=(0, -26), textcoords="offset points",
                                     color=INK2, fontsize=9.5, ha="left", va="top")
    bar = fig.colorbar(mesh, ax=axes, fraction=0.018, pad=0.02, ticks=[0, 1])
    bar.ax.set_yticklabels(["inactive", "strong"], color=INK2, fontsize=9.5)
    bar.outline.set_visible(False)
    return _finish(fig, path)
