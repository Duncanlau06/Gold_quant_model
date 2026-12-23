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
>
> **Five rounds later that is still the answer.** Ten model families on gold ([round 3](reports/round3/SUMMARY.md)),
> then models trained on 120 markets with 191 features, sparse encoders and a neural network
> ([round 4](reports/round4/SUMMARY.md)) did not beat the 200-day trend filter with a 15% volatility target.
> The same rule on six asset classes is calmer, but not better ([round 5](reports/round5/SUMMARY.md)). Buying dips with the
> help of the other features did not help either ([round 6](reports/round6/SUMMARY.md)).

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
| `scripts/calibrate_regularisation.py` | Chooses regularisation strength on synthetic data only |
| `scripts/r3_*.py` | Round 3: ten model families on gold alone ([summary](reports/round3/SUMMARY.md)) |
| `gold_quant/r4/` | Round 4, see the table below ([summary](reports/round4/SUMMARY.md)) |
| `gold_quant/dip.py`, `scripts/r6_dip.py` | Round 6: buying dips ([summary](reports/round6/SUMMARY.md)) |
| `gold_quant/multi_asset.py`, `scripts/r5_*.py` | Round 5: the gold strategy's rule on six asset classes ([summary](reports/round5/SUMMARY.md)) |
| `scripts/r4_*.py` | Runs each round-4 model family, the audit, the final model and its figures |
| `tests/` | Look-ahead, alignment, purging, timing and cost tests |
| `reports/` | Generated summary tables, results JSON and figures |

### Round 4 (`gold_quant/r4/`)

| Module | What it is |
|---|---|
| `core.py` | Data contract: every table carries the date each row became public; look-ahead tests for features and models |
| `panel.py` | 120 markets with daily prices, some back to 1950, cleaned with rules that only look at the past |
| `macro.py`, `market_state.py`, `gold_specific.py`, `events.py`, `volatility.py` | 191 features; `store.py` assembles them |
| `harness.py` | One sizing rule, one set of tests, and ledgers that record every look at the test period |
| `models_panel.py` | One model trained on all markets |
| `sparse.py`, `models_sparse.py` | Sparse autoencoder features, and the plain encoders they have to beat |
| `models_macro.py` | Rates, the dollar, positioning, flows and events |
| `models_sequence.py` | A small recurrent network trained on risk-adjusted returns |
| `ensemble.py` | The final model: the average of five families, fixed before any result existed |

## Setup

```bash
pip install -r requirements.txt
```

Round 4 also needs PyTorch and LightGBM (last section of `requirements.txt`). On Linux the default PyTorch download is
several gigabytes, because it includes GPU libraries. The CPU build is enough:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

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

Run round 4. The first command downloads the 120 markets, the second builds the features and checks them for look-ahead:

```bash
python -c "from gold_quant.r4.panel import load_panel; load_panel()"
python -c "from gold_quant.r4.store import build_feature_store; build_feature_store()"
python scripts/r4_vol.py        # volatility forecast
```

Then train the four model families. Each report in `reports/round4/` (`r4_panel.md`, `r4_sparse.md`, `r4_macro.md`,
`r4_sequence.md`) lists its steps and running times, about two hours in total on one core. To skip the training, use the saved scores:

```bash
mkdir -p reports/cache/r4/scores && cp reports/round4/handoff/scores/* reports/cache/r4/scores/
gunzip -f reports/cache/r4/scores/*.csv.gz
python scripts/r4_final.py && python scripts/r4_figures.py
```

Results on the test period (December 2008 to December 2026) are recorded once. Scoring a registered model again with other
numbers, for example after a new download, is refused unless you state what changed (`bugfix="..."`).

Run round 5, which needs no training and takes seconds once the prices are downloaded. The last command recomputes the results with separate code:

```bash
python scripts/r5_multi_asset.py && python scripts/r5_figures.py && python scripts/r5_check.py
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
