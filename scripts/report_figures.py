"""Figures for ANALYSIS.md, drawn with gold_quant.plots."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no windows

from gold_quant.plots import ablation_figure, auc_by_year_figure, equity_figure, null_test_figure, style  # noqa: E402


def make_figures(ds, res, ev, legacy, null, out_dir: Path, overlay=None) -> None:
    from run_analysis import yearly_auc

    style()
    out_dir.mkdir(parents=True, exist_ok=True)
    pub = legacy["published_period"]
    real = {"original": pub["test_original"]["auc"], "clean": pub["test_clean"]["auc"]}
    null_test_figure(null, 0.5806, real, out_dir / "null_test.png")
    ablation_figure(legacy["published_period"]["ablation"], out_dir / "legacy_ablation.png")
    curves = {"ML ensemble": ev["backtests"]["ensemble"], "Buy & hold": ev["backtests"]["buy_and_hold"],
              "200-day trend": ev["backtests"]["trend_200d"]}
    if overlay is not None:
        curves["Buy & hold, vol-targeted"] = overlay["backtests"]["buy_and_hold + vol target"]
    equity_figure(curves, out_dir / "equity_curves.png")
    auc_by_year_figure(yearly_auc(res), out_dir / "auc_by_year.png")
