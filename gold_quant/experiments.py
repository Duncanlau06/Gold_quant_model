"""Round-2 experiments, fixed before any of them was run.

ANALYSIS.md section 6 listed what could make the model better. This module writes
down, before looking at any result, exactly which versions of those ideas are tested
and what would count as success. Each entry is one *trial*: every trial is reported,
whether it works or not, and the deflated Sharpe ratio counts all of them together
with the 28 configurations of round 1.

The committed git history shows this file before the results in
``reports/round2_summary.md``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

ROUND1_TRIALS = 28  # strategy configurations evaluated in round 1 (reports/results.json)

from .config import HOLDOUT_START  # noqa: F401  (data from here on is never used for research)


@dataclass(frozen=True)
class Experiment:
    name: str
    idea: str  # which item of ANALYSIS.md section 6
    hypothesis: str
    success: str  # the pre-stated criterion
    params: dict = field(default_factory=dict)


VOLATILITY = [
    Experiment(
        "V1 HAR",
        "forecast risk, not direction",
        "A HAR model (Corsi 2009) of daily, weekly and monthly realised variance, measured with "
        "the Garman-Klass range estimator plus the overnight gap, forecasts the next 21 days' "
        "variance better than the RiskMetrics EWMA used in round 1.",
        "Lower out-of-sample QLIKE loss than EWMA, Diebold-Mariano p < 0.05 (HAC, 21 lags).",
        {"horizon": 21, "min_train": 756, "refit_every": 21},
    ),
    Experiment(
        "V2 HAR + GVZ",
        "gold-specific information (implied volatility)",
        "Adding the CBOE gold volatility index (GVZ) as a regressor improves the HAR forecast.",
        "Lower QLIKE than V1 HAR, Diebold-Mariano p < 0.05.",
        {"horizon": 21, "min_train": 756, "refit_every": 21},
    ),
    Experiment(
        "V3 overlay with the best forecast",
        "forecast risk, not direction",
        "Volatility targeting (15%, no leverage) with the better of V1/V2 instead of EWMA improves "
        "the Sharpe ratio of buy and hold and of the 200-day trend strategy.",
        "Positive Sharpe gain against the same strategy with the EWMA overlay; reported with a "
        "paired bootstrap interval.",
        {"target": 0.15, "cap": 1.0},
    ),
]

DIRECTION = [
    Experiment(
        "D1 monthly, 21-day horizon",
        "longer horizons and slower rebalancing",
        "Predicting the next 21 trading days and trading only once a month shows skill.",
        "Ensemble AUC 95% CI above 0.5, and Sharpe above buy and hold.",
        {"horizon": 21, "rebalance_every": 21},
    ),
    Experiment(
        "D2 monthly, 63-day horizon",
        "longer horizons and slower rebalancing",
        "Predicting the next quarter, trading monthly, shows skill.",
        "Ensemble AUC 95% CI above 0.5, and Sharpe above buy and hold.",
        {"horizon": 63, "rebalance_every": 21},
    ),
    Experiment(
        "D3 recency-weighted training",
        "model regime change",
        "Weighting training samples with a 3-year half-life lets the model adapt to regime "
        "change (e.g. gold rising with real yields after 2022) better than equal weights.",
        "Ensemble AUC above the round-1 main model's on the same days.",
        {"horizon": 10, "sample_halflife": 756},
    ),
    Experiment(
        "D4 implied-volatility features",
        "gold-specific information",
        "GVZ relative to its 1-year mean, and the gap between implied and realised volatility "
        "(a variance risk premium), add information about gold's direction.",
        "Ensemble AUC above the round-1 main model's on the same days.",
        {"horizon": 10, "features": ["gvz_rel", "gvz_vrp"]},
    ),
    Experiment(
        "D5 model as a filter on the trend position",
        "beat the right benchmark",
        "Halving the trend + volatility-target position when the round-1 ensemble predicts "
        "under 0.5 improves on the trend + volatility-target strategy alone.",
        "Positive Sharpe gain against trend + volatility target; paired bootstrap interval.",
        {"scale_when_bearish": 0.5},
    ),
    Experiment(
        "D6 relative value: gold against silver",
        "relative value",
        "The same inputs predict whether gold beats silver over the next 21 days.",
        "Ensemble AUC 95% CI above 0.5 (forecast skill only; a long/short backtest needs "
        "futures and is out of scope).",
        {"horizon": 21},
    ),
]

EXECUTION = [
    Experiment(
        "E1 next-open execution",
        "realistic execution",
        "Trading at the next day's open instead of the signal day's close changes the results "
        "of the main strategies by less than their uncertainty.",
        "Report the Sharpe change for buy and hold, trend, trend + volatility target and the "
        "round-1 ensemble.",
        {},
    ),
]

# Added after the rest of round 2 had run, once the CFTC's data host became reachable,
# and committed before this experiment was run. It is a new trial and counts as one.
POSITIONING = [
    Experiment(
        "D7 CFTC positioning",
        "gold-specific information (Commitments of Traders)",
        "Weekly COMEX gold positioning adds information about gold's direction: crowding "
        "(managed-money net long relative to open interest, as a z-score against its "
        "trailing 3 years), its 4-week change, and producer/merchant hedging pressure "
        "(their net position relative to open interest, z-scored the same way). Each "
        "Tuesday report is used only from the following Tuesday's close, a week after "
        "the reference date and after the Friday publication; reports delayed by the "
        "2013, 2018-19 and 2025 government shutdowns are used only from a conservative "
        "date after the backlog was cleared.",
        "Ensemble AUC above the round-1 main model's on the same days (paired block "
        "bootstrap), and Sharpe above buy and hold.",
        {"horizon": 10, "features": ["cot_mm_net_z", "cot_mm_net_chg4", "cot_pm_net_z"],
         "lag_days": 7, "z_window_weeks": 156},
    ),
]

ALL = VOLATILITY + DIRECTION + EXECUTION + POSITIONING
