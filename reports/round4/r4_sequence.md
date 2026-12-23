# Round 4: sequence family

One small recurrent network, trained on 113 to 117 markets at once to maximise the Sharpe ratio of its own positions, then applied to
gold. Code: `gold_quant/r4/models_sequence.py`, `scripts/r4_sequence.py`; tests: `tests/test_r4_models_sequence.py`; all numbers:
`r4_sequence.json`. Agent name in the ledgers: `opus_sequence`.

## Result in short

**No skill on new data.** In development the network's timing Sharpe ratio was 1.32, against 0.95 for a linear model and 1.02 for the
trend formula. From December 2008 to December 2026 that edge is gone: on 80 other markets the timing Sharpe ratio is -0.03
[-0.48, +0.41] and the mean IC -0.026 [-0.058, +0.010]. Question 3 is answered with no for this family.

On gold the score changes little: Sharpe 0.56 against 0.53 for the neutral strategy (p = 0.42) and 0.58 for the champion. Its IC of +0.086
[-0.027, +0.196] is not significant. The linear model has the same one, and the panel shows nothing, so it should not be read as skill.

## What was built

- **Inputs**, 11 per market and day, from the market's own closes: vol-scaled returns over 1, 5, 21, 63, 126 and 252 days, three
  moving average crossovers (8/24, 16/48, 32/96 days), short over long volatility, and the place in the 1-year range. Every input is
  divided by its spread under a random walk, a constant known in advance, so no scaler is fitted. All are clipped at 4.
- **Network**: an LSTM with 16 units that reads 63 days, plus a direct linear path from today's inputs; output between -1 and +1
  in units of risk; dropout 0.3 with one mask per window. 63 days, because the inputs already look back a year and the memory only
  has to add the recent path. About 1,900 weights.
- **Training return**: the position formed at the close of day t earns the return from t + 1 to t + 2 (half of the networks) or to
  t + 6 (the other half), divided by volatility, clipped at 5.
- **Loss**: minus the Sharpe ratio over all market-days of a batch, after 2 bp per unit of turnover. On each date a class of n
  markets weighs n / (1 + 0.5 (n - 1)), its effective number of independent markets: 34 equity markets count about twice as much
  as one. Each class's average training return is removed, so a permanently long position earns nothing.
- **Mirrored markets**: random windows are turned upside down in training and the output is made exactly odd. Dollars per yen and yen
  per dollar need opposite positions; the same holds for gold in dollars and dollars in gold.
- **Rows left out of training**: windows where more than 20% of the returns are exactly zero (pegs, penny stocks, rounded fund
  prices), returns across holes of more than 6 weekdays, volatility indices.
- **Refits**: yearly, expanding window from 1950, labels public one business day before the refit. Early stopping uses a fifth of the
  half-year blocks inside the training window, chosen by the seed (seeds 0 and 5 share one), without labels that cross a block border.
- **Score**: outputs of 6 networks averaged, then standardised with the same networks' outputs on the market's own training days.

## Development (1995 to November 2008, 7 two-yearly refits, 91 non-precious markets)

IC at 21 days, timing Sharpe before costs, 3 networks averaged unless stated, measured as before the audit of 23 December.

| variant | IC [95%] | Sharpe | 1995-01 / 2002-08 | single networks |
|---|---|---|---|---|
| trend formula, raw | +.068 [+.016, +.120] | 1.96 | 2.40 / 1.52 | |
| **trend formula, standardised like the models** | +.078 [+.028, +.131] | 1.22 | 1.34 / 1.16 | |
| linear | +.078 [+.028, +.128] | 1.32 | 1.28 / 1.35 | 1.28 to 1.32 |
| one hidden layer, no memory | +.073 [+.027, +.117] | 1.54 | 1.49 / 1.56 | 1.35 to 1.47 |
| LSTM, Sharpe of the daily book as loss | +.052 [+.017, +.087] | 1.75 | 2.18 / 1.37 | 1.27 to 1.65 |
| ... mirrored | +.057 [+.022, +.087] | 1.67 | 1.93 / 1.41 | 1.26 to 1.63 |
| ... 5 days holding | +.064 [+.028, +.098] | 1.58 | 1.65 / 1.48 | 0.76 to 1.45 |
| ... 21 days holding | +.077 [+.034, +.116] | 1.06 | 0.98 / 1.13 | 0.72 to 1.07 |
| ... class averages left in | +.063 [+.023, +.099] | 1.65 | 2.04 / 1.27 | 0.57 to 1.61 |
| ... class identity as input | +.062 [+.028, +.094] | 1.43 | 2.10 / 1.18 | 1.10 to 1.70 |
| ... Sharpe over all market-days as loss | +.069 [+.029, +.108] | 2.07 | 2.12 / 1.94 | 1.49 to 2.02 |
| **candidate**: last one, mirrored, 1 and 5 days, 6 networks | +.070 [+.029, +.111] | **1.75** | 1.60 / 1.85 | 1.21 to 2.03 |
| **its linear counterpart**, 6 networks | +.074 [+.024, +.125] | 1.26 | 1.28 / 1.26 | 1.19 to 1.29 |

11 variants were run this way. Before that, 9 network settings were compared on data before 1995 only (Sharpe after costs on held-out
half-years, best epoch): linear 1.06, one hidden layer 1.27, LSTM 1.32 to 1.40 over five settings, LSTM with 8 units 1.18, causal
convolutions 1.02 and falling to 0.7. The convolutions were dropped there. The rule for the primary was written down before the
candidate's result existed: keep it if it beats the linear model's 1.32 and its IC interval is above zero.

- **The benchmark is mostly a long tilt.** The raw trend score is not centred. Centred like every fitted score, its timing Sharpe
  falls from 1.96 to 1.22 (from 1.24 to 1.02 with returns over T-bills). The network beats the second number, not the first.
- **The network trades better, it does not rank better.** Its gain over the linear model is in the daily Sharpe ratio, not in the 21-day IC.
  After 2 bp costs: 1.52 against 1.11, difference +0.42 [+0.20, +0.62]; against trend +0.40 [+0.07, +0.68]. At 10 bp it is gone
  (0.61 against 0.76 for trend).
- **The edge is short and broad.** Earning the return of day t + 2, 6, 11 or 21: network 1.75, 1.42, 1.14, 0.83; linear 1.26, 1.19, 1.08,
  0.74. Equities 1.09 against 0.75; without equities, funds and managed currencies 0.96 against 0.69.
- **Seeds matter as much as the design.** Single networks of the candidate score 1.21 to 2.03 with the same data and settings; averages of 3
  score 1.46 to 1.97, averages of 5 score 1.65 to 1.83. Differences of 0.3 between variants in the table are within this noise.
- **Next to trend.** Averaging the network with the standardised trend score gives 1.52 and IC +.080, against 1.22 and +.078 for trend alone.
- **With the final panel test** (fixed on 23 December: 76 markets in this period, returns over T-bills, longer blocks): network IC +.054
  [+.005, +.108], Sharpe 1.32 [0.79, 1.83]; linear +.056 [-.003, +.121], 0.95 [0.42, 1.47]; standardised trend +.064
  [+.007, +.130], 1.02 [0.45, 1.57].

## What the network does

A linear function of today's inputs explains 78% of the variance of its position, 80% with the inputs of 5, 21 and 42 days ago; its
correlation with the linear model is 0.87. So most of it is trend following, and memory and curvature are the smaller part. Position after a made-up price
path (networks of January 2007, in units of the position's usual spread; trend and week in standard deviations):

| 1-year trend | last week -2 | 0 | +2 | linear: -2 | 0 | +2 |
|---|---|---|---|---|---|---|
| 0 | -0.30 | 0.00 | +0.30 | -0.60 | 0.00 | +0.60 |
| +2 | +0.32 | +0.97 | +1.26 | +0.40 | +1.06 | +1.58 |

The network reacts less to a sharp week (half as much when there is no trend) and levels off after large moves.

## Registered configurations and test results

Registered on 23 December 2026 at 04:15 UTC, before any test result: `lstm_ensemble` (primary, the candidate above) and `linear_ensemble`
(secondary, same inputs, loss, seeds and refits, no hidden layer, no memory). 19 yearly refits from 4 December 2008, 6 networks each.
One evaluation per configuration, no bug fixes afterwards. Brackets are 95% intervals.

| gold, 4,539 days | `lstm_ensemble` | `linear_ensemble` | neutral | champion | holding gold |
|---|---|---|---|---|---|
| IC, 21 days | +.086 [-.027, +.196], p = .07 | +.084 [-.036, +.185], p = .10 | | | |
| AUC, 10 days | .510 [.466, .550] | .503 [.458, .545] | | | |
| Sharpe ratio (long/short) | 0.56 (0.55) | 0.56 (0.54) | 0.53 | 0.58 | 0.48 |
| gain over neutral | +0.03 [-0.20, +0.24], p = .42 | +0.03 [-0.19, +0.26], p = .41 | | | |
| timing test, p | .15 | .12 | | | |
| worst drawdown | -28.3% | -28.8% | -35.2% | -29.0% | -45.6% |
| turnover per year | 8.4 | 5.0 | 1.7 | 9.4 | 0 |

| 80 non-precious markets | `lstm_ensemble` | `linear_ensemble` |
|---|---|---|
| mean IC, 21 days | -.026 [-.058, +.010] | -.038 [-.072, -.002] |
| timing Sharpe ratio | -0.03 [-0.48, +0.41] | -0.22 [-0.69, +0.20] |
| markets with a positive IC | 31% | 31% |

IC / Sharpe ratio by class (average over single markets, number of markets in brackets):

| | bond (11) | equity (34) | fx (13) | grain (8) | energy (5) | soft (4) | livestock (3) | copper | bitcoin |
|---|---|---|---|---|---|---|---|---|---|
| network | +.03 / 0.25 | -.06 / -0.10 | -.02 / -0.05 | -.06 / -0.20 | -.04 / 0.00 | -.01 / -0.32 | +.10 / 0.33 | -.01 / 0.04 | +.18 / 1.08 |
| linear | +.04 / 0.19 | -.08 / -0.23 | -.02 / -0.07 | -.07 / -0.32 | -.00 / 0.08 | -.01 / -0.22 | +.06 / 0.20 | -.01 / 0.00 | +.15 / 0.84 |

- **No registered criterion for skill was met.** The network's panel Sharpe is above the linear model's, as in development, but
  no paired test of the two was made, and neither is shown to be above zero.
- **The drop is not mainly overfitting.** The momentum formula registered by the panel family fits nothing and lost its edge as well
  (IC -0.030, timing Sharpe -0.22, `panel_ledger.csv`). All of them learned from decades in which trends persisted. That trends
  stopped paying in these markets is the likely reason, but it was not tested: every test would be another look at the test period.
- **Little that is new for the final model.** The gold score has a correlation of 0.78 with the trend family (linear: 0.90). The gold scores
  of single networks correlate at 0.73 with each other (linear: 0.95).

## Weaknesses

- **Optimistic development numbers.** 11 variants were compared on the same 14 years, and most differences are within seed noise.
- **Slow adaptation.** With an expanding window from 1950 the years before 2008 dominate for a long time. A shorter window or a
  decay of old data was not tried, and should not be tried on this test period now.
- **Cap on training.** 23 of the 114 networks, 22 of them with 1-day holding, stopped at the limit of 40 epochs and might have improved
  further on their held-out blocks. Left as registered.
- **Hindsight in the method.** The idea was published in 2019, inside the test period. The weights never see the future, but the
  choice of method does. That should have favoured the network, and it shows no skill all the same.
- **Data.** Markets that exist today, unadjusted futures prices with roll gaps, closes up to a day apart.
- **Gold alone decides little.** The interval of the Sharpe gain is 0.44 wide.

## Checks

`check`: networks trained again on the panel cut at 30 June 2015 (two seeds, one per holding period) give the delivered scores of all
markets up to that day. 11 tests (15 s), among them: prefix invariance, a planted leak is caught, label dates and purge, the loss
against a separate calculation, planted momentum is found and noise is not, same seed same numbers.

## Reproduce

`python scripts/r4_sequence.py` with, in this order, `inner`, `dev`, `candidate`, `paneltest`, `learned`, `register`, `train`, `check`,
`evaluate`. One core, `OMP_NUM_THREADS=1`: development about 45 min, `train` about 60 min. Finished networks are kept under
`data/r4/sequence/`, so an interrupted run continues. The same seed gives the same numbers.

The idea and the kind of inputs follow Lim, Zohren and Roberts (2019, arXiv 1904.04912); only the abstract was read.
