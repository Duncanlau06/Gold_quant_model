"""Leak-free research pipeline for a long/cash gold (GLD) timing model.

Modules
-------
config      pre-registered settings and data sources
data        downloads, caching, point-in-time alignment on the GLD calendar
features    economically motivated features and forward-return labels
validation  purged walk-forward splits
models      regularised logistic regression and XGBoost
backtest    next-day execution, costs, cash yield, performance statistics
evaluation  forecast skill, bootstrap confidence intervals, deflated Sharpe
pipeline    end-to-end experiment
legacy      faithful port of the original notebook, used to measure its biases
"""
from .config import Config

__all__ = ["Config"]
