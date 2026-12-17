"""Central configuration.

Every modelling choice that could be tuned lives here and was fixed *before* looking
at out-of-sample results. Keeping them in one place (instead of scattered through a
notebook) makes it obvious how many degrees of freedom the research process used,
which matters when judging whether a backtest is real or the product of trial and
error.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------- data
# Name used in the code -> Yahoo Finance symbol.
YAHOO_TICKERS: dict[str, str] = {
    "GLD": "GLD",  # SPDR Gold Shares: the traded asset and the target
    "DXY": "DX-Y.NYB",  # ICE US Dollar Index (longer history than the UUP ETF)
    "TNX": "^TNX",  # 10-year Treasury yield, in percent
    "IRX": "^IRX",  # 13-week T-bill yield, in percent: the cash rate
    "VIX": "^VIX",  # S&P 500 implied volatility (equity stress)
    "MOVE": "^MOVE",  # Treasury implied volatility (rates stress)
    "SILVER": "SI=F",  # silver futures, continuous front month
    "COPPER": "HG=F",  # copper futures, continuous front month (growth proxy)
    "SPY": "SPY",  # US equities (risk appetite)
    "GVZ": "^GVZ",  # CBOE gold ETF implied volatility, from 2008 (round 2)
}

# Data from this date on is never used for research: it is reserved for one final
# evaluation of the chosen model. build_dataset() cuts it off unless asked not to.
HOLDOUT_START = "2027-01-01"

# FRED daily *market* series. Published with about one business day of delay and
# never revised, so they are point-in-time once lagged by a day.
FRED_DAILY: dict[str, str] = {
    "REAL10": "DFII10",  # 10-year TIPS yield: the market real yield, gold's main macro driver
    "BEI10": "T10YIE",  # 10-year breakeven inflation
    "Y2": "DGS2",  # 2-year Treasury yield
    "FFR": "DFF",  # effective fed funds rate
}

# FRED *macro* series. Published weeks after the period they describe and revised
# later, so they must be placed on their release date (see data.py).
FRED_MACRO: dict[str, str] = {
    "CPI": "CPIAUCSL",  # consumer prices, monthly
    "PAYROLLS": "PAYEMS",  # non-farm payrolls, monthly
    "FED_BS": "WALCL",  # Federal Reserve total assets, weekly (Wednesday level)
}


# -------------------------------------------------------------------------- model
@dataclass(frozen=True)
class Config:
    """Settings for one walk-forward experiment. Defaults are the pre-registered run."""

    # data
    start: str = "2004-01-01"
    end: str | None = None

    # target: does GLD beat cash over the next `horizon` trading days?
    horizon: int = 10

    # walk-forward: expanding window, refit monthly, at least 3 years of training.
    min_train: int = 756
    refit_every: int = 21
    max_train: int | None = None  # set e.g. 1260 for a rolling 5-year window
    # Extra days dropped between the last training label and the decision day, so the
    # model can be fitted overnight with data that was final at the previous close.
    embargo: int = 1

    # Inputs from markets that close after the 16:00 ET equity close (futures, DXY,
    # VIX) are lagged this many extra days, so no feature carries after-hours news.
    cross_asset_lag: int = 1

    # trading
    execution_lag: int = 1  # signal at close t -> position over the day t -> t+1
    threshold: float = 0.5  # long when P(beat cash) > threshold, else hold cash
    cost_bps: float = 2.0  # cost per unit of turnover, one way (GLD spread + slippage)

    # Round 2: weight training samples by recency (half-life in trading days; None =
    # equal weights) and hold each position until the next rebalance (1 = daily).
    sample_halflife: int | None = None
    rebalance_every: int = 1

    models: tuple[str, ...] = ("logit", "xgb")
    seed: int = 42
    n_jobs: int = 1

    extra: dict = field(default_factory=dict)
