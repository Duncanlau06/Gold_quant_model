# Gold Quantitative Model

Research code for timing a long/cash position in gold (the GLD ETF) with machine
learning on market and macroeconomic data: logistic regression and XGBoost, trained
walk-forward without look-ahead, backtested with realistic execution.

> **Start with [ANALYSIS.md](ANALYSIS.md).** It audits the original notebook
> (`assets.ipynb`), measures how much of its reported performance came from
> look-ahead and selection bias, and reports what a leak-free version of the model
> can and cannot do. In short: gold's 2-week direction is not reliably predictable
> from these inputs (out-of-sample AUC 0.48 over 2008-2026), while risk control (a
> trend filter and volatility targeting) improved risk-adjusted returns and drawdowns
> modestly, though not by a statistically significant margin over buy and hold.

## Project structure

| Path | What it is |
|---|---|
| `gold_model_v2.ipynb` | Research notebook for the rebuilt, leak-free pipeline |
| `assets.ipynb` | The original notebook, kept unchanged for reference (see ANALYSIS.md for its issues) |
| `gold_quant/config.py` | Every modelling choice, fixed in advance, plus the data sources |
| `gold_quant/data.py` | Downloads, caching, point-in-time alignment (macro data placed on its release date) |
| `gold_quant/features.py` | Economically motivated features and forward-return labels |
| `gold_quant/validation.py` | Purged walk-forward splits |
| `gold_quant/models.py` | Regularised logistic regression and XGBoost |
| `gold_quant/backtest.py` | Next-day execution, transaction costs, cash yield, volatility targeting, statistics |
| `gold_quant/evaluation.py` | Forecast skill, block-bootstrap confidence intervals, deflated Sharpe ratio, timing test |
| `gold_quant/pipeline.py` | End-to-end experiment |
| `gold_quant/risk.py` | Volatility forecasts (EWMA, HAR, HAR + GVZ), QLIKE loss, Diebold-Mariano test |
| `gold_quant/experiments.py` | Round-2 experiments, pre-registered with their success criteria |
| `gold_quant/legacy.py` | Faithful port of `assets.ipynb`, with switches that remove one flaw at a time |
| `gold_quant/plots.py` | Charts used by the notebook and the report |
| `gold_quant/synthetic.py` | Synthetic data for tests and offline runs |
| `scripts/run_analysis.py` | Reproduces every number and figure in ANALYSIS.md |
| `scripts/run_round2.py` | Runs the round-2 experiments (ANALYSIS.md section 7) |
| `gold_quant/multi.py`, `scripts/run_multi.py` | Multi-asset test: the gold rules on 25 ETFs, results in `reports/multi/REPORT.md` (no criterion met) |
| `paper/`, `gold_quant/paper.py`, `scripts/paper_log.py` | Daily paper-trading log of the frozen gold rule for the 2027 holdout (see `paper/README.md`) |
| `scripts/calibrate_regularisation.py` | Chooses regularisation strength on synthetic data only |
| `tests/` | Look-ahead, alignment, purging, timing and cost tests |
| `reports/` | Generated summary tables, results JSON and figures |

## Setup

```bash
pip install -r requirements.txt
```

### Optional: FRED API key (recommended)

Price data comes from Yahoo Finance and market series from FRED's public CSV endpoint,
neither of which needs a key. With a FRED API key, macro series (CPI, payrolls, Fed
balance sheet) use ALFRED **first-release vintages**: the number as it was first
published, on the day it was published. Without a key, a conservative fixed
publication lag is used with today's revised numbers, which is an approximation.

1. Get a free key from [FRED](https://fred.stlouisfed.org/docs/api/api_key.html).
2. Create a `.env` file in the project root (see `.env_example`):
   ```text
   FRED_API_KEY=your_actual_api_key_here
   ```

## Usage

Run the tests (they need no network access):

```bash
python -m pytest -q
```

Reproduce the analysis. The first run downloads data into `data/raw/`; later runs use the cache.

```bash
python scripts/run_analysis.py
```

Re-download fresh data:

```bash
python scripts/run_analysis.py --refresh --force
```

Run the round-2 experiments (after `run_analysis.py`, whose caches they reuse):

```bash
python scripts/run_round2.py
```

Data from 2027 onward is held out by default (`HOLDOUT_START` in
`gold_quant/config.py`), so that a final model can be tested on it once.

Then open `gold_model_v2.ipynb` to explore the model interactively.

## Method in one paragraph

All data is aligned to the GLD trading calendar and a value enters on a given day
only if it was public at that day's close (macro releases on their release date,
cross-asset closes lagged a day). The target is whether GLD beats cash over the next
10 trading days. Models are refitted every month on an expanding window, and training
samples whose outcome is not yet known are purged. The strategy holds GLD from the
close after a bullish signal, pays 2 bp per unit of turnover and earns T-bill
interest when in cash. Results come with block-bootstrap confidence intervals, a
timing test against randomly shifted signals, and a Sharpe ratio deflated for the
number of configurations tried.
