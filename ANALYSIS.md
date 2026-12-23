# Gold timing model: audit and rebuild

Data through 16 December 2026. Every number in this document is produced by
`python scripts/run_analysis.py`; the full tables are in `reports/summary.md` and
`reports/results.json`, the charts in `reports/figures/`.

## Summary

**The original notebook's results do not survive a leak-free test.** `assets.ipynb`
reports a test AUC of 0.58 and a backtest Sharpe ratio of 0.89 against 0.63 for
holding gold. Four things inflate those numbers. The backtest pays each signal the
return of the day it was computed on, a return that was already known when the signal
was formed. Features, the early-stopping point and the buy threshold were chosen with
the test period in view. Macro data enters up to a month before it was published. And
there are no trading costs. In a faithful re-run on data through January 2025, the
backtest (December 2017 to January 2025) has a Sharpe ratio of 0.92 with correct
dates. Trading the day after the signal instead of on the day cuts it to 0.22, against
0.76 for holding gold, and a 2 bp cost per trade takes it to -0.04, because the
strategy makes about 58 round trips a year. Rerun on targets that have no link to the
features, the same selection procedure averages a test AUC of 0.53 rather than 0.5,
and when that noise keeps the target's real autocorrelation, 12% of runs reach the
notebook's 0.58.

**A rebuilt, leak-free model finds no reliable signal in gold's direction.** The new
pipeline places every data point on the day it became public, refits monthly on past
data only, trades the day after the signal and pays costs. With 27 economically
motivated inputs, it predicts whether GLD beats cash over the next 10 trading days
with an out-of-sample AUC of 0.48 (95% CI 0.44 to 0.52) over 4,526 days from December
2008 to December 2026, no better than a coin. Its long-or-cash strategy has a Sharpe
ratio of 0.44 against 0.48 for buy and hold; the difference (-0.04, 95% CI -0.19 to
+0.11) is noise. None of eight variants (other horizons, a rolling window, other lags,
costs and thresholds) changes that.

**Risk control helps more than prediction.** Scaling exposure to a 15% volatility
target, with textbook parameters fixed in advance, raises buy and hold's Sharpe ratio
from 0.48 to 0.55; combined with a 200-day trend filter it reaches 0.58 and the worst
drawdown shrinks from -46% to -29%. The gains are consistent but small next to their
uncertainty: no strategy, with or without the overlay, beats buy and hold by a
statistically significant margin. These overlays are the baseline any gold-timing
model should have to beat.

**What would improve the model most** (section 6): first-release macro data (ALFRED
vintages, which need a free FRED key), gold-specific inputs (positioning, ETF flows,
central-bank demand, implied volatility), forecasting risk or longer horizons instead
of the next few days' direction, and strict statistical hygiene: an untouched
holdout, every trial counted, a null test for every selection procedure.

**Round 2 tested those ideas** (section 7), each pre-registered with its success
criterion before it ran.
- **Volatility:** a HAR model with gold implied volatility forecasts the next month's
  volatility 26% better than the round-1 EWMA (Diebold-Mariano p < 0.001), but
  using it in the volatility target does not raise the Sharpe ratio.
- **Direction:** none of seven experiments meets its criterion. These were longer
  horizons with monthly trading, recency-weighted training, implied-volatility
  features, the model as a filter on the trend position, gold against silver, and
  CFTC positioning. Positioning came closest: +0.017 AUC, not significant.
- **Execution:** trading at the next open instead of the close changes nothing.
- **Trials:** across all 50 configurations of both rounds, the best one is still the
  unfitted trend filter with a volatility target. Its deflated Sharpe ratio is 0.92.

**Round 3** ran ten model families, from regime models to neural networks, and about 40
more inputs on the same target. None met its pre-registered criterion
([summary](reports/round3/SUMMARY.md)).

**Round 4** changed the structure: models that learn from 120 markets at once, 191
features, sparse autoencoders, and a final model fixed before any result existed
([summary](reports/round4/SUMMARY.md)).
- **Gold:** the final model has a Sharpe ratio of 0.55, against 0.58 for the trend
  filter with a volatility target and 0.53 for its own sizing rule without a forecast.
  By the adoption rule set in advance, it does not replace the trend filter.
- **Other markets:** models that timed 76 markets well before 2009 show no skill on 80
  markets since. Plain momentum, which they rely on, faded in the same way.

**Round 5** ran the trend filter with a volatility target on six asset classes instead of
gold alone, with nothing fitted ([summary](reports/round5/SUMMARY.md)).
- **Result:** a Sharpe ratio of 0.59 against 0.58, and a worst loss of 7% against 29%, but at
  half the risk and a smaller return. It fails its criterion, because the result needs US
  stocks and gold.
- **What it says about the rule:** since 2008 it cut the worst loss of all six assets, but
  beat buy and hold in Sharpe ratio only on gold. It is a protection, not a source of return.

## 1. What the original notebook does

`assets.ipynb` is kept unchanged. Cell numbers count from 0 and include the markdown
cells, so each code cell follows the heading named in the second column.

| Cells | Notebook sections | Step |
|---|---|---|
| 0-1 | Preparing all the data needed | Downloads GLD, UUP (dollar ETF), the 10-year yield, VIX, MOVE and fed funds futures from Yahoo, and the Fed balance sheet, CPI, payrolls, GDP and the fed funds rate from FRED, from 2015. Delays the macro series by 2 to 85 rows to mimic publication lags. |
| 2-3 | Features and target | Builds 11 features (gold and dollar returns, a real-yield proxy, balance-sheet growth, a growth score, the expected rate change, payroll growth, the VIX change, MOVE relative to VIX, 50/200-day trend, price relative to the 200-day average). Target: GLD rises more than 0.5% three rows ahead. |
| 4-17 | Features and sets, through Noise Reduction via Permutation Importance | Feature selection: random-forest permutation importance; lags and rates of change of the survivors; every pairwise product and ratio, kept if its correlation with the target is at least 0.02 in absolute value; hierarchical clustering to drop near-duplicates; a second permutation-importance screen. |
| 18-23 | Data Splitting and Class Balancing, through Dynamic Evaluation | 80/20 chronological split, XGBoost with early stopping, buy threshold at the 85th percentile of the predicted probabilities, AUC and accuracy. |
| 24-29 | Robust Data Restoration, through Performance Attribution | Walk-forward backtest: a 500-day window refitted every 5 days, long when the probability is in the top 40% of the training window's predictions, equity curve and Sharpe ratio. |

Saved outputs (data to 8 January 2025): test AUC 0.581, accuracy 65.1%, strategy return
60.6% against 65.3% for GLD, Sharpe ratio 0.89 against 0.63, invested 40.9% of days.

## 2. Problems found

Ranked by how much they distort the reported results. Section 3 measures problems 1,
2, 3 and 5; the macro timing (4) is not isolated there, but the rebuilt pipeline
removes it.

| # | Problem | Where | Consequence |
|---|---|---|---|
| 1 | The backtest pays each signal the return of the day it was computed on | cell 29: `Signal * Gold_Return` on the same row; `Gold_Return` is that day's close-to-close return (cell 25) | The return being "earned" ended at the close that produced the signal. This is look-ahead, and it is the largest single effect measured. |
| 2 | The test period was used to choose the model | cells 5-17 select features on the full sample; cell 21 passes the test set as the last `eval_set`, which XGBoost uses for early stopping; cell 23 sets the threshold from the test predictions | The "test" results are in-sample. The rolling backtest (cell 27) inherits features chosen with 2015-2025 hindsight, so it is not a walk-forward test either. |
| 3 | No trading costs, no interest on cash, Sharpe ratio without the risk-free rate | cell 29 | The strategy holds for 1.7 days on average and turns over about 58 round trips a year, so costs matter. Ignoring interest on cash understates a strategy that is out of the market 60% of the time, and leaving the risk-free rate out of the Sharpe ratio flatters both sides. |
| 4 | Macro data visible before it was published, and revised | cell 1 | DFF has a value for every calendar day, so `pd.concat` creates one row per calendar day and `shift(25)`, `shift(32)` and `shift(85)` are calendar days: payrolls appear about a week before their release, CPI about 10 days, GDP about a month. FRED also returns today's revised values, not what was known then. |
| 5 | Rows re-dated by position ("tail match") | cell 25 | After rows with missing values are dropped, dates are re-attached by counting from the end. In the published-period run, 1,167 of 2,279 rows got a date up to 6 trading days off, pairing features with the wrong returns. |
| 6 | The forecast horizon depends on the weekday, and unknown outcomes are labelled 0 | cell 3 | `pct_change(3).shift(-3)` on calendar rows looks 1 to 3 trading days ahead (Thursday and Friday 1 day, Monday and Tuesday 3). The last rows have no future price; `NaN > 0.005` is False, so they are labelled "do not buy". |
| 7 | "Year-on-year" changes span about 8 months | cell 3 | `pct_change(252)` on calendar rows is 252 calendar days. |
| 8 | Accuracy is below a constant forecast | cell 23 | 65.1% against 67.5% for always predicting "no rise" (confusion matrix [[246, 35], [110, 25]]). A single 416-day split is also a noisy test: an AUC's standard error there is about 0.03 even before accounting for overlapping labels. |
| 9 | The rolling backtest's threshold comes from in-sample predictions | cell 27 | The cutoff is a percentile of the model's predictions on its own training window, where it is overfitted. |
| 10 | Saved outputs are stale | cell 3 | Cell 3 was edited after the last run (it has no execution count), so the notebook does not reproduce its own printed numbers. |
| 11 | Housekeeping | cell 1, README | The FRED API key is loaded but unused (`pandas_datareader` is used instead); the README's FRED link points to `fred.stlouisof.org`; there was no requirements file. |

The feature screen in cells 11-13 deserves a note. At this sample size, the standard
error of a correlation is about 0.02, so the 0.02 threshold is roughly one standard
error and around a third of pure-noise candidates pass it. In the notebook, 1,135 of
2,340 candidates passed. The later screens then pick from those survivors on the same
data, test period included.

## 3. How much each problem matters

`gold_quant/legacy.py` ports the notebook cell by cell: same features, thresholds,
models and random seeds. Switches remove one flaw at a time.

### 3.1 The reproduction

Run on data downloaded now and cut at the notebook's last date (9 January 2025), the
port does not reproduce the printed numbers exactly: the saved outputs predate the
last edit of cell 3, and Yahoo and FRED have revised history since. It selects a
single feature, `Gold_Ret_lag3_div_VIX_Level_lag1` (gold's return three days earlier
divided by the previous day's VIX change), where the notebook selected two others.
Test AUC is 0.538 and accuracy 62.5%, against 65.4% for a constant forecast. On data
through December 2026 the same procedure selects four different features, all built
from the fed funds futures spread, with a test AUC of 0.519. A selection that changes
completely when a few more months of data arrive is fitting noise.

### 3.2 Removing one flaw at a time

Each row adds one fix to the row above it. Sharpe ratios use the notebook's own
definition (no risk-free rate), so they can be compared with its printed 0.89.

| Step | Sharpe, Dec 2017 to Jan 2025 | Total return | Sharpe, Dec 2017 to Dec 2026 | Total return |
|---|---|---|---|---|
| As published | 0.78 | 56% | 0.84 | 117% |
| + real dates instead of the tail match | 0.92 | 70% | 0.84 | 117% |
| + trade the day after the signal | 0.22 | 12% | 0.39 | 39% |
| + 2 bp per trade | -0.04 | -5% | 0.23 | 19% |
| Holding GLD | 0.76 | 100% | 0.74 | 176% |

Holding GLD is measured on the real dates; on the misdated rows of the first line it
returned 108% with a Sharpe ratio of 0.80.

![Ablation](reports/figures/legacy_ablation.png)

Paying the signal the same day's return is the largest inflation in both periods.
Once the position is taken after the signal, the earliest it could be, the strategy
earns a fraction of buy and hold at a lower Sharpe ratio. A cost of 2 bp per trade,
modest for GLD once slippage is included, then removes most of what is left, because
the signal flips every two days or so. The tail-match re-dating happened to cost
performance in the published period and misdated nothing in the latest data, so it
is a correctness bug rather than a source of inflation.

### 3.3 Null test: what the selection finds in pure noise

If the target has no link to the features, a procedure without look-ahead scores a
test AUC of 0.5 on average. The test breaks the link in two ways and reruns cells
5-23 from scratch 100 times for each: shuffling the target day by day, and rotating
it in time by a random offset of at least a year. Rotation keeps the target's own
autocorrelation (consecutive 3-day labels overlap), so it gives a realistic spread
of outcomes; shuffling gives a less noisy estimate of the bias. Both are also run for
a clean version of the procedure in which every choice (screens, clustering, early
stopping, threshold) uses only data before the test period. The real-target AUC is
each procedure's score on the actual target over the same test period.

| Procedure | Target | Mean AUC | Middle 90% of runs | Real-target AUC | Noise runs at least as high | Noise runs at 0.581 or above |
|---|---|---|---|---|---|---|
| Original | shuffled | 0.526 | 0.482 to 0.570 | 0.538 | 34% | 2% |
| Original | time-shifted | 0.529 | 0.463 to 0.594 | 0.538 | 39% | 12% |
| Training data only | shuffled | 0.496 | 0.457 to 0.540 | 0.557 | 1% | 0% |
| Training data only | time-shifted | 0.500 | 0.454 to 0.553 | 0.557 | 4% | 0% |

![Null test](reports/figures/null_test.png)

Three conclusions:

- **The original procedure is biased.** On noise it averages an AUC of 0.53, not 0.5,
  so about 0.03 of any AUC it reports is manufactured by choosing features, the
  stopping point and the threshold with the test period in view. The clean version
  averages 0.50, as it should.
- **The notebook's 0.581 is not evidence of skill.** Once the noise keeps the
  target's real autocorrelation, 12% of pure-noise runs reach it, and 39% reach the
  0.538 the procedure scores on today's data.
- **The one result that beats its null does not hold up.** The clean procedure's
  0.557 on the real target beats 96% of its time-shifted noise runs. But on the later
  window (October 2024 to December 2026) the same clean procedure scores 0.472. One
  standout in two windows is roughly a 1-in-13 event by chance, and its trades
  trailed holding gold by a wide margin in both windows (section 3.4). The rebuilt
  model's 18-year walk-forward test in section 5, a far larger sample, finds no
  signal.

### 3.4 The clean procedure on the real target

With selection, early stopping and threshold restricted to pre-test data, plus a
3-day purge, next-day execution and 2 bp costs, the procedure scores a test AUC of
0.557 for the published period and 0.472 for the latest data. The test-period
strategy earned a Sharpe ratio of 0.07 against 1.36 for holding gold (March 2023 to
January 2025), and 0.45 against 0.74 (October 2024 to December 2026). Two samples
that disagree on which side of 0.5 the AUC falls, and a strategy far behind buy and
hold in both, show no hidden skill once the leaks are removed.

## 4. The rebuilt pipeline

The package `gold_quant/` replaces the notebook. Every modelling choice sits in
`gold_quant/config.py`, set before the first real-data run and not changed afterwards.

| Concern | Original | Rebuild |
|---|---|---|
| Data timing | Macro series shifted by calendar days; revised values | Each value enters on the day it became public. With a FRED API key, CPI, payrolls and the Fed balance sheet use ALFRED first-release vintages. Without one, fixed conservative release dates: CPI on the 20th of the following month, payrolls on the 12th, the Fed balance sheet two days after its Wednesday reference date. FRED daily series enter the next business day; other markets' closes are lagged a day. A test truncates the data at several dates and checks that no past feature changes. |
| Inputs | 2,340 brute-force interactions screened on the full sample | 27 features in five groups chosen for an economic reason, with no screening on the target: gold trend and volatility, the dollar, rates and inflation (real yield, breakevens, policy expectations, curve), risk and cross-asset (VIX, MOVE, silver and copper relative to gold, equities), macro (CPI level and acceleration, payroll growth, balance-sheet growth) |
| Target | 1 to 3 trading days ahead, 0.5% hurdle | Whether GLD's 10-trading-day return beats the T-bill return over the same days |
| Validation | One 80/20 split, test set used for early stopping and the threshold | Expanding-window walk-forward from three years of history, refitted every 21 trading days. Training stops 11 days before the first prediction, so the newest training example's 10-day outcome was known a day before the model is used (purging plus a 1-day embargo) |
| Models | XGBoost, 1,000 trees of depth 3 | L2-regularised logistic regression, shallow XGBoost (100 trees of depth 2), and their average. Regularisation strength was chosen on synthetic data only (`scripts/calibrate_regularisation.py`) |
| Decision | Top 15% / top 40% of predictions | Long GLD when the predicted probability of beating cash exceeds 0.5, otherwise T-bills |
| Execution | Same-day return, no costs, no cash yield | A signal from day t's close earns the return from t's close to t+1's close; 2 bp per unit of turnover; cash earns the 13-week T-bill rate; Sharpe ratio on excess returns |
| Statistics | Point estimates | Moving-block bootstrap CIs for AUC, a paired stationary bootstrap for Sharpe differences, a timing test against randomly shifted positions, probabilistic and deflated Sharpe ratios, the null test above |

30 unit tests (`python -m pytest`) cover point-in-time features, release-date
alignment, label horizons, purging, execution timing, costs, the cash yield and the
null-test targets. One of
them shows that a "signal" which merely knows the day's own return scores a Sharpe
ratio above 10 when credited with that day's return, and nothing with next-day
execution.

## 5. Results of the rebuilt model

Out-of-sample period: 5 December 2008 to 16 December 2026, 4,526 trading days and 216
monthly refits. The macro inputs use the fixed-release-date fallback, because no FRED
API key was available for this run.

### 5.1 Forecast skill

The base rate is 54%: GLD beat cash over 54% of 10-day windows.

| Model | AUC [95% CI] | Log-loss skill | Brier skill | Accuracy | Rank IC |
|---|---|---|---|---|---|
| Logistic | 0.486 [0.447, 0.527] | -0.6% | -0.8% | 52.8% | -0.023 |
| XGBoost | 0.479 [0.439, 0.522] | -1.2% | -1.6% | 52.4% | -0.033 |
| Ensemble | 0.481 [0.441, 0.523] | -0.8% | -1.0% | 52.6% | -0.030 |

A constant forecast of the base rate would score 54.0% accuracy and zero skill; all
three models are slightly worse. The intervals include 0.5.

![AUC by year](reports/figures/auc_by_year.png)

Yearly AUCs swing between 0.36 and 0.62 with no trend, which is what noise looks
like at this sample size.

### 5.2 Strategy backtest

| Strategy | CAGR | Volatility | Sharpe | Max drawdown | Invested | Turnover a year |
|---|---|---|---|---|---|---|
| Logistic | 8.4% | 16.0% | 0.50 | -45.4% | 89% | 6.7 |
| XGBoost | 6.6% | 16.0% | 0.39 | -51.0% | 80% | 8.9 |
| Ensemble | 7.6% | 16.4% | 0.44 | -43.1% | 86% | 6.4 |
| 200-day trend | 7.4% | 14.0% | 0.48 | -34.1% | 65% | 8.0 |
| Buy and hold | 8.6% | 17.3% | 0.48 | -45.6% | 100% | 0 |

![Equity curves](reports/figures/equity_curves.png)

The models are invested most of the time because the base rate is above 0.5, so they
track buy and hold with a few exits that neither help nor hurt reliably.

### 5.3 Is any of it significant?

| Strategy | Sharpe minus buy and hold [95% CI] | Timing test p | P(Sharpe > 0) |
|---|---|---|---|
| Logistic | +0.01 [-0.15, +0.18] | 0.29 | 0.98 |
| XGBoost | -0.09 [-0.28, +0.10] | 0.62 | 0.95 |
| Ensemble | -0.04 [-0.19, +0.11] | 0.51 | 0.97 |
| 200-day trend | -0.01 [-0.27, +0.27] | 0.13 | 0.98 |

The timing test shifts a strategy's own positions by a random offset of at least a
year, 500 times. That keeps its exposure and holding periods but breaks their
alignment with returns; p is the share of shifted copies that did at least as well.
P(Sharpe > 0) is the probabilistic Sharpe ratio, which accounts for sample length,
skew and fat tails. Every strategy beats cash, because gold rose; none beats holding
gold. The deflated Sharpe ratio, which asks whether
a Sharpe ratio exceeds what the luckiest of 28 unskilled configurations would show,
is 0.82 to 0.92 for the models; but its benchmark is cash, and all of these strategies
are mostly long an asset that rose.

### 5.4 Robustness

Each variant changes one setting. The last four only change the trading rule, so
their AUCs are the main model's. Sharpe ratios are for the same days as the
buy-and-hold figure in the last column.

| Variant | Logistic AUC | XGBoost AUC | Ensemble AUC | Logistic Sharpe | XGBoost Sharpe | Ensemble Sharpe | Buy and hold Sharpe |
|---|---|---|---|---|---|---|---|
| Main (10-day horizon) | 0.486 | 0.479 | 0.481 | 0.50 | 0.39 | 0.44 | 0.48 |
| 5-day horizon | 0.493 | 0.503 | 0.502 | 0.49 | 0.44 | 0.45 | 0.46 |
| 21-day horizon | 0.495 | 0.527 | 0.516 | 0.41 | 0.53 | 0.51 | 0.46 |
| Rolling 5-year window | 0.466 | 0.463 | 0.461 | 0.36 | 0.31 | 0.29 | 0.48 |
| No extra lag on other markets | 0.485 | 0.477 | 0.479 | 0.54 | 0.38 | 0.42 | 0.48 |
| Trade one day later | 0.486 | 0.479 | 0.481 | 0.51 | 0.41 | 0.46 | 0.49 |
| Costs 5 bp | 0.486 | 0.479 | 0.481 | 0.49 | 0.38 | 0.43 | 0.48 |
| Costs 10 bp | 0.486 | 0.479 | 0.481 | 0.46 | 0.35 | 0.41 | 0.48 |
| Long only above the training base rate | 0.486 | 0.479 | 0.481 | 0.17 | 0.44 | 0.31 | 0.48 |

The highest AUC of the 15 model fits, XGBoost at a 21-day horizon (0.527, with a
Sharpe ratio of 0.53 against 0.46), sits inside the main model's confidence band, and
the highest Sharpe ratio of the 27 strategies (logistic without the extra lag, 0.54
against 0.48) is well inside the bootstrap band of section 5.3. Trading a day later
does not hurt, which is consistent with there being no short-lived signal to lose.

### 5.5 By period

Sharpe ratio and worst drawdown in each period:

| Period | Buy and hold | Ensemble | Logistic | 200-day trend | Drawdown, buy and hold | Drawdown, trend |
|---|---|---|---|---|---|---|
| Dec 2008-2012 | 1.10 | 1.10 | 1.12 | 0.84 | -19% | -17% |
| 2013-2018 | -0.28 | -0.33 | -0.36 | -0.38 | -39% | -21% |
| 2019-2022 | 0.55 | 0.65 | 0.79 | 0.19 | -22% | -29% |
| 2023-2026 | 0.73 | 0.52 | 0.71 | 0.99 | -35% | -20% |

Gold's drivers changed over these 18 years: falling real yields and quantitative
easing through 2012, a bear market and then a flat one in 2013-2018, and from 2022
record central-bank buying while real yields rose, breaking the relationship that
most of these inputs rely on. The models track buy and hold in every period. The
trend filter earned its keep by cutting drawdowns when gold fell (2013-2018 and
2023-2026) and lagged in the choppy 2019-2022 market.

### 5.6 Volatility targeting

Positions are scaled to a 15% annualised volatility target using a RiskMetrics
exponentially weighted estimate (decay 0.94) from past returns only, never above
100% invested. The parameters are textbook defaults, not tuned.

| Strategy | CAGR | Volatility | Sharpe | Max drawdown | Average exposure |
|---|---|---|---|---|---|
| Buy and hold | 8.6% | 17.3% | 0.48 | -45.6% | 100% |
| Buy and hold, vol-targeted | 8.4% | 13.9% | 0.55 | -41.2% | 89% |
| 200-day trend | 7.4% | 14.0% | 0.48 | -34.1% | 65% |
| 200-day trend, vol-targeted | 7.6% | 11.3% | 0.58 | -29.0% | 57% |
| Ensemble | 7.6% | 16.4% | 0.44 | -43.1% | 86% |
| Ensemble, vol-targeted | 7.3% | 12.9% | 0.50 | -39.3% | 76% |

| Strategy | Sharpe minus buy and hold [95% CI] | Sharpe gain from the overlay [95% CI] |
|---|---|---|
| Buy and hold, vol-targeted | +0.06 [-0.05, +0.17] | +0.06 [-0.05, +0.17] |
| 200-day trend, vol-targeted | +0.09 [-0.20, +0.39] | +0.10 [-0.00, +0.21] |
| Ensemble, vol-targeted | +0.01 [-0.17, +0.20] | +0.06 [-0.06, +0.17] |

The overlay cut volatility by about a fifth for every strategy and raised each Sharpe
ratio by 0.06 to 0.10, with little change in return. The gains are consistent, as
expected: volatility clusters, so cutting exposure after volatile days avoids part of
the next volatile stretch. But each gain is small next to its uncertainty; only the
trend strategy's comes close to significance, and no strategy, overlaid or not,
beats buy and hold by a significant margin.

### 5.7 What the models use

The logistic model's largest coefficients keep the same sign across nearly all 216
refits (averages of standardised coefficients; share of refits with a positive sign):

| Input | Mean coefficient | Positive in |
|---|---|---|
| Real 10-year yield, level | +0.060 | 90% of refits |
| Distance from the 50-day average | -0.048 | none |
| Change in the real yield over 21 days | -0.044 | none |
| Gold's 21-day return | -0.043 | none |
| Gold's 21-day volatility | -0.031 | none |
| CPI inflation, year on year | -0.030 | none |

In every training window the model learned short-term mean reversion (after a rise,
expect less), caution when volatility is high, the familiar dislike of rising real
yields and, less intuitively, a liking for high real-yield levels. Those patterns were stable in-sample and still failed out of sample: the rank
IC of -0.03 is slightly anti-predictive (within noise), which is what in-sample mean
reversion produces in a trending market. XGBoost spreads its splits almost evenly:
the largest share of total gain, CPI acceleration's, is 5.7% against 3.7% for an even
split across 27 inputs, another sign there was nothing strong to find.

## 6. What can be done better

In order of expected value. Section 7 tests every item the available data allows;
the status after that round is noted under each.

1. **Use first-release macro data.** Set `FRED_API_KEY` (see the README) so CPI,
   payrolls and the Fed balance sheet come from ALFRED first-release vintages. This run
   used the fallback: correct release dates but today's revised numbers. Expect the
   macro inputs to get slightly worse, not better, which is the point.
   *Status: still needs the key.*
2. **Forecast risk, not direction.** Gold's daily direction is close to a coin flip,
   but its volatility clusters and is forecastable; the volatility overlay improved
   risk-adjusted returns with no fitted parameters. Next steps: forecast 1-4 week
   realised volatility (a HAR model, the CBOE gold volatility index GVZ) or the
   probability of a large drawdown, size positions from it, and score it against the
   EWMA baseline with QLIKE or mean squared error.
   *Status: done (7.1, 7.2). HAR with GVZ cuts forecast loss by 26%, significantly,
   but does not improve the overlay.*
3. **Add gold-specific information.** The current inputs are generic macro and market
   series that every participant watches. Candidates with an economic story and
   point-in-time history:
   - CFTC Commitments of Traders: managed-money net positioning in COMEX gold, weekly
     (Tuesday positions published Friday), for crowding.
   - Gold ETF holdings and flows (GLD and IAU shares outstanding): investment demand.
   - Central-bank purchases (World Gold Council, IMF): the dominant buyer since 2022,
     quarterly with long lags.
   - Implied volatility and option skew (GVZ): the price of insurance.
   - Futures term structure and lease rates; the Shanghai-London premium for Chinese
     demand.

   *Status: implied volatility tested (7.3, D4), no direction signal. CFTC
   positioning tested (D7): the nearest miss, +0.017 AUC, not significant. ETF and
   central-bank data have no free point-in-time source.*
4. **Use longer horizons and slower rebalancing.** The only hint of skill came at a
   21-day horizon. Macro and valuation signals are more plausible at one to three
   months. Test monthly rebalancing with a one- to three-month target; there are
   fewer independent observations, but more signal in each.
   *Status: done (7.3, D1 and D2). The best AUCs so far (0.54 at 63 days), but not
   significant, and the strategies trail buy and hold.*
5. **Model regime change.** Gold's best-known driver, the real yield, stopped
   working after 2022, when gold rose with real yields while central banks bought
   record amounts. Options: regime features (central-bank demand), time-varying
   coefficients, or exponentially weighted training. A plain rolling 5-year window did
   worse here, so any such change needs the same out-of-sample test.
   *Status: recency weighting tested (7.3, D3); it made things worse.*
6. **Beat the right benchmark.** A 200-day trend filter with volatility targeting had a
   Sharpe ratio of 0.58 and a -29% worst drawdown with nothing fitted. A model should
   have to add to that, for example as an overlay on the trend position, not just
   beat buy and hold.
   *Status: done (7.3, D5). The model as a filter on the trend position adds nothing.*
7. **Keep statistical hygiene.**
   - Hold out all data from 2027 onward and evaluate the final model on it once.
   - Count every configuration tried and report the deflated Sharpe ratio
     (`evaluation.deflated_sharpe`).
   - Run the null test (shuffled and time-shifted targets) on any new selection
     procedure.
   - Report confidence intervals, not point estimates.
   - Commit configuration changes to `config.py` before running them.

   *Status: done. 2027 onward is held out by default, round 2 was pre-registered,
   and all 50 trials are in `reports/trials.csv` (7.5).*
8. **Make execution realistic.** Trade at the next open or by VWAP rather than the
   same close; for futures, add roll costs and margin; for a taxable account, add
   taxes (US investors pay the collectibles rate on GLD gains).
   *Status: next-open execution done (7.4); it changes nothing.*
9. **Try relative value.** Gold against silver or miners, or gold priced in other
   currencies, removes the common dollar and rates driver, so a model has to explain
   a smaller, more specific part of the move.
   *Status: gold against silver tested (7.3, D6); no skill.*

## 7. Round 2: testing the roadmap

Every idea from section 6 that the available data allows was written down as an
experiment, with its hypothesis and its success criterion, in
`gold_quant/experiments.py`. That file was committed (b41a5f2) before any of the
experiments ran. `scripts/run_round2.py` runs them all and writes
`reports/round2_summary.md`, `reports/round2_results.json` and `reports/trials.csv`.
Data from 2027 onward is excluded by default (`config.HOLDOUT_START`), so the final
model can be tested on it once.

**Outcome:** risk forecasts can be improved significantly. That improvement does not
make the volatility overlay better. None of the six direction ideas meets its
pre-stated criterion, and neither does CFTC positioning, which was added once its
data host became reachable (D7, pre-registered in commit c74cbec before it ran).

### 7.1 Forecasting volatility (V1, V2)

The target is the next 21 trading days' mean squared daily return of GLD. Each model
is refitted monthly on the past only, with the same purged walk-forward as the
direction models, and scored out of sample over 3,866 days (July 2011 to November
2026).

The forecasts compared:

- **EWMA:** the round-1 RiskMetrics forecast, λ = 0.94.
- **HAR:** daily, weekly and monthly averages of realised variance. Variance is
  measured with the Garman-Klass range estimator plus the squared overnight gap,
  and fitted in logs.
- **HAR + GVZ:** HAR plus the CBOE gold volatility index.

| forecast | QLIKE loss | vs EWMA | MSE vs EWMA | Diebold-Mariano p (vs EWMA) |
|---|---|---|---|---|
| EWMA | 0.287 | | | |
| HAR | 0.229 | -20% | -19% | 0.007 |
| HAR + GVZ | 0.214 | -26% | -24% | < 0.001 |

- **V1 passes.** HAR beats EWMA with p = 0.007 (HAC, 21 lags).
- **V2 fails.** GVZ lowers the loss a further 7% against HAR, but p = 0.25 misses
  the p < 0.05 criterion.

HAR + GVZ beats EWMA in 14 of the 16 calendar years:

![Volatility forecast error by year](reports/figures/vol_forecast_by_year.png)

HAR alone had one bad year: 2017, when gold's volatility collapsed to multi-year lows
and the model, fitted on a more volatile history, kept forecasting more. Implied
volatility followed the change, which cut HAR + GVZ's excess loss that year from
+137% to +24%.

### 7.2 A better forecast does not make a better overlay (V3)

The 15% volatility target was run with the HAR + GVZ forecast in place of EWMA.
Both versions start in July 2011.

| strategy | Sharpe with EWMA | Sharpe with HAR + GVZ | gain [95% CI] |
|---|---|---|---|
| buy and hold + volatility target | 0.36 | 0.35 | -0.020 [-0.066, +0.028] |
| 200-day trend + volatility target | 0.40 | 0.38 | -0.012 [-0.060, +0.037] |

Buy and hold alone had a Sharpe ratio of 0.30 over the same period.

V3 fails. A likely reason is that the two forecasts move together: both rise in
the same turbulent months, so the positions they imply differ little, and the
accuracy that QLIKE rewards is mostly about the size of the variance forecast in
calm periods, when the position is at its cap either way. A better risk model is
still worth having for sizing and for risk limits. As a way to raise the Sharpe
ratio, the cheap EWMA already captures nearly all of the benefit.

### 7.3 Direction experiments (D1-D7)

| experiment | criterion | result | verdict |
|---|---|---|---|
| D1: 21-day horizon, monthly trading | ensemble AUC CI above 0.5, and Sharpe above buy and hold | AUC 0.516 [0.466, 0.572]; Sharpe 0.42 vs 0.46 | fail |
| D2: 63-day horizon, monthly trading | same | AUC 0.541 [0.452, 0.651]; Sharpe 0.29 vs 0.41 | fail |
| D3: recency-weighted training (3-year half-life) | AUC above round 1 on the same days | -0.008 [-0.034, +0.020] | fail |
| D4: GVZ level and implied minus realised volatility as features | AUC above round 1 on the same days | +0.002 [-0.020, +0.025] | fail |
| D5: halve the trend + volatility-target position when the model is bearish | Sharpe gain | -0.007 [-0.090, +0.084] | fail |
| D6: gold against silver, 21 days | AUC CI above 0.5 | 0.507 [0.458, 0.559] | fail |
| D7: CFTC positioning (crowding, its change, producer hedging) | AUC above round 1 on the same days, and Sharpe above buy and hold | +0.017 [-0.002, +0.035]; Sharpe 0.29 vs 0.33 | fail |

Points of interest:

- **Longer horizons look better but stay inside the noise.**
  - At 63 days the ensemble's AUC (0.54) and rank correlation with the return (0.12)
    are the best of either round, and the XGBoost model alone reaches 0.548.
  - But 18 years hold only about 70 independent quarters, so the interval spans
    0.45 to 0.65.
  - The strategy built on it earned less than holding gold: in a strongly rising
    market, any time out of it costs more than a modest edge recovers.
  - D1's XGBoost model alone beat buy and hold (Sharpe 0.50 against 0.46, gain
    +0.05 [-0.12, +0.23]). It was one of three models tried, so this is noise until
    the holdout says otherwise.
- **Recency weighting hurt.** D3's strategy Sharpe fell to 0.23 (ensemble) against
  0.48 for buy and hold, a significant shortfall. Down-weighting history leaves
  fewer effective observations, and the model chases the latest regime.
- **Positioning is the nearest miss.**
  - D7 adds three features from the CFTC's weekly Commitments of Traders report for
    COMEX gold:
    - managed-money net long as a share of open interest, as a z-score against its
      trailing three years;
    - its 4-week change;
    - producer and merchant net positioning.
  - Each report is used from the Tuesday after its reference date, after its Friday
    publication. Reports held up by government shutdowns wait for a conservative
    backlog date (`data.cot_available`, with a test).
  - All three models improve on round 1 over the same days, by 0.010 to 0.017 AUC.
    No interval excludes zero, and the AUC itself is still below 0.5 (0.485).
  - A larger history or a cleaner contrarian rule might make this significant, but
    as tested it is not.
  - Correction (round 4): the numbers above used six reports a few weeks before they were
    published, because the outage at the clearing vendor ION in February 2023 was missing
    from the backlog table. With the right dates the ensemble's gain is +0.016
    [-0.003, +0.035] and its Sharpe ratio 0.27 instead of 0.29. The verdict is unchanged.
- **Implied volatility carries no direction signal.** D4 adds GVZ relative to its
  1-year mean and the variance risk premium; neither changes the AUC. GVZ helps with
  *how much* gold will move (V2), not *which way*.

### 7.4 Trading at the next open (E1)

The backtest now has a second mode, in which a signal formed at day *t*'s close is
traded at day *t+1*'s open. The overnight gap is then earned on the old position and
the session return on the new one.

| strategy | Sharpe trading at the next close | Sharpe trading at the next open | difference [95% CI] |
|---|---|---|---|
| buy and hold | 0.48 | 0.48 | 0.000 |
| 200-day trend | 0.48 | 0.47 | -0.008 [-0.084, +0.063] |
| trend + volatility target | 0.58 | 0.59 | +0.008 [-0.065, +0.084] |
| round-1 ensemble | 0.44 | 0.46 | +0.019 [-0.038, +0.070] |

None of the conclusions depends on the execution time.

### 7.5 Every trial counted

`reports/trials.csv` lists all 50 strategy configurations of both rounds: 28 from
round 1 and 22 from round 2. The best round-2 Sharpe ratio, 0.59, is the trend +
volatility target traded at the open, a configuration that was not fitted to
anything. Its deflated Sharpe ratio (Bailey and López de Prado), the probability
that its true Sharpe ratio exceeds zero after allowing for the 50 trials and fat
tails, is 0.92: suggestive, below the usual 0.95 bar.

### 7.6 What could not be done here

- **ALFRED first-release vintages.** These need a free `FRED_API_KEY` in `.env`.
- **Gold ETF flows and central-bank purchases.** No free source with point-in-time
  history was reachable. World Gold Council data is also quarterly, published with
  a long lag, and revised.
- **The 2027 holdout.** It is untouched, and should be used once, on a single model
  chosen in advance. On this evidence that model is the trend filter with a
  volatility target, with or without a direction model.

## 8. Limitations of this analysis

- Macro inputs use fixed release dates with revised values (no FRED API key here).
  Release-date alignment removes the timing leak but not revisions.
- The fixed release date is slightly too early for five CPI reports (June 2014 to April
  2015), which came out one to four trading days after the 20th. Rounds 1-3 used them
  on about 11 days before publication. They were not rerun: the leak is tiny, it could
  only have helped the models, and their results are null anyway. Round 4 uses the 27th.
- Yahoo prices are adjusted after the fact, and other markets' series are aligned to
  GLD's trading days with gaps of up to five days (holidays that differ between
  exchanges) forward-filled.
- 4,526 days contain only about 450 non-overlapping 10-day periods. The AUC interval
  is about ±0.04 wide, so a small but economically useful edge (an AUC of 0.52) cannot
  be ruled out; it just is not demonstrated.
- The volatility target and the 200-day window are standard choices rather than
  tuned ones, but choosing them still draws on knowing that such overlays have tended
  to work.
- The notebook port cannot match the saved outputs exactly (section 3.1). The
  conclusions rest on the ablation and the null test, which compare the procedure
  with itself, not on matching its printed numbers.
- One asset, long or cash, daily closes.

## 9. Reproducing

```bash
pip install -r requirements.txt
python -m pytest -q
python scripts/run_analysis.py
python scripts/run_round2.py   # about 3 minutes; needs the round-1 caches
```

The first run downloads data into `data/raw/` and caches each stage in
`reports/cache/`; the legacy audit and the 400 null-test runs take most of the time
(about half an hour on 4 cores). `--refresh --force` re-downloads everything and recomputes every
stage. `gold_model_v2.ipynb` walks through the rebuilt pipeline interactively.
