# Round 4, panel family: one model trained on 117 markets

**Result: no skill on other markets in the test period.** From December 2008 to November 2026 the primary model's scores have a mean
information coefficient (IC, the rank correlation between a score and the return of the next 21 days) of 0.004 [-0.031, 0.043] over
80 markets, and a timing Sharpe ratio of 0.07 [-0.39, 0.52]. Question 3 of the protocol needs both intervals above zero, so the answer
is **no**, for this model and for the other three configurations I registered.

On gold the model has a Sharpe ratio of 0.60, against 0.53 for the neutral position. That gain of 0.07 [-0.13, 0.27] can be luck
(p = 0.26), and the momentum formula without any fitting does as well (0.59).

Brackets are 95% intervals. All numbers are in `r4_panel.json`.

## 1. What was built

- **Rows:** one per market and day, for 117 markets (all but the volatility indices).
- **Target:** the return over 21 trading days, starting one day after the score, divided by volatility and cut at ±3.
- **Inputs:** 22 numbers from the market's own prices: returns over one week to one year, distance to moving averages and to the yearly
  high and low, acceleration, momentum combined with volatility, returns of years 2 to 5 back, volatility ratios, downside share,
  skewness and variance ratio. Each enters as the average of the market's class and as the market's deviation from it.
- **Starting point:** the unfitted momentum formula (3, 6 and 12 months). The models learn only departures from it, shrunk towards zero.
- **Linear model:** one coefficient per input for all markets, plus deviations for six groups (equities, currencies, bonds, commodities,
  metals, miners). The data decide how large these may be. Markets of one class move together, so they count as fewer than they are.
- **Trees:** small boosted trees, fitted to what the formula leaves over.
- **Primary:** the average of the two.
- **Walk-forward:** 19 yearly refits in the test period, on every fifth day and only on targets already realised. Rows lose half their
  weight every ten years. A score compares a forecast with the same model's forecasts for that market in training.

## 2. Test results

All four configurations were registered on 23 December 2026 before any was evaluated, and each was evaluated once.

**Gold**, 4 December 2008 to 21 December 2026:

| configuration | IC, 21 days | Sharpe | gain over neutral | p | timing p | largest loss |
|---|---|---|---|---|---|---|
| **pooled_average** (primary) | 0.070 [-0.065, 0.180] | 0.60 | +0.07 [-0.13, 0.27] | 0.26 | 0.056 | -31% |
| momentum_formula (not fitted) | 0.084 [-0.041, 0.194] | 0.59 | +0.06 [-0.20, 0.31] | 0.34 | 0.043 | -28% |
| pooled_linear | 0.052 [-0.073, 0.163] | 0.55 | +0.02 [-0.20, 0.24] | 0.46 | 0.133 | -31% |
| pooled_trees | 0.078 [-0.060, 0.191] | 0.60 | +0.07 [-0.11, 0.26] | 0.22 | 0.073 | -33% |

For comparison: neutral 0.53 (-35%), 200-day trend filter with volatility target 0.58 (-29%), buy and hold 0.48 (-46%).

**Other markets**, 80 of them, 358,900 market-days. The last column gives the lower ends of the 98.75% intervals that decide question 3:

| configuration | mean IC | markets above zero | timing Sharpe | lower ends, IC / Sharpe |
|---|---|---|---|---|
| **pooled_average** | 0.004 [-0.031, 0.043] | 52% | 0.07 [-0.39, 0.52] | -0.041 / -0.50 |
| momentum_formula | -0.030 [-0.069, 0.011] | 36% | -0.22 [-0.69, 0.23] | -0.079 / -0.81 |
| pooled_linear | -0.004 [-0.044, 0.039] | 45% | 0.03 [-0.44, 0.49] | -0.055 / -0.56 |
| pooled_trees | 0.004 [-0.027, 0.034] | 52% | -0.04 [-0.49, 0.41] | -0.034 / -0.61 |

- **Worse than I expected.** Before the look I wrote down an IC of 0.02 to 0.04 and a timing Sharpe ratio of 0.3 to 0.5 for the primary.
- **The core failed.** The momentum formula did not work across these markets after 2008, and the fitted models are built on it. Its IC of
  -0.030 means "no skill" rather than "bet against it": with nothing to predict, the formula already gets about -0.021 in this
  measure, and one made-up panel in three is as low (audit).
- **Fitting is not shown to help.** The primary beats the formula by 0.034 in IC and on 57 of 80 markets, which meets the criterion I had
  registered for "fitting adds something". I would not rely on it. This IC favours models with reversal inputs, which the formula
  lacks. And 71% of the gap comes from 21 commodity futures, whose prices jump when the contract rolls; nobody earns those jumps. I
  give no interval for the gap, because computing one would be a further look at the test period.
- **The timing p of 0.043** on gold is the best of four related tests. Chance alone gives one that low in up to one case in six.

## 3. By class

Mean IC. The development column uses the revised panel test (section 4).

| class | markets | development, primary | test, primary | formula | linear | trees |
|---|---|---|---|---|---|---|
| equities | 34 | 0.101 | -0.031 | -0.060 | -0.053 | -0.008 |
| currencies | 13 | 0.097 | -0.029 | -0.013 | -0.028 | -0.015 |
| bonds | 11 | -0.089 | 0.049 | 0.047 | 0.048 | 0.036 |
| grains | 8 | 0.081 | 0.021 | -0.079 | 0.035 | -0.012 |
| energy | 5 | -0.020 | 0.050 | -0.028 | 0.053 | 0.002 |
| softs | 4 | 0.117 | 0.083 | 0.010 | 0.080 | 0.043 |
| livestock | 3 | -0.071 | 0.118 | -0.005 | 0.109 | 0.067 |
| copper | 1 | 0.048 | 0.038 | -0.030 | -0.001 | 0.043 |
| bitcoin | 1 | no data | 0.124 | 0.150 | 0.148 | 0.057 |

Equities and currencies, 47 of the 80 markets, carried the development result and turned negative. Bonds, energy and livestock went the
other way. The positive classes were picked out after the fact and are small, so they are not findings.

## 4. Development, January 1990 to November 2008

I tried **24 distinct designs**: 22 while designing and 2 ablations for the final table. Two re-runs after a bug fix come on top. Every
one is in the JSON (`design_log`, `development`).

The design was chosen with the first version of the panel test. The audit then showed that this version counts T-bill interest and
managed currencies as skill. I measured the final four again with the revised version and changed nothing in the design:

| score | first version: IC | Sharpe | revised version: IC | Sharpe |
|---|---|---|---|---|
| formula as it is (the bar I was given) | 0.073 [0.025, 0.119] | 1.89 | 0.049 [-0.003, 0.105] | 1.03 |
| formula, standardised (the fair bar) | 0.087 [0.040, 0.131] | 1.27 | 0.064 [0.012, 0.121] | 0.91 |
| **primary, average** | 0.091 [0.044, 0.138] | 1.20 | 0.074 [0.017, 0.138] | 0.97 |
| linear | 0.090 [0.044, 0.138] | 1.06 | 0.073 [0.017, 0.136] | 0.88 |
| trees | 0.086 [0.041, 0.131] | 1.29 | 0.071 [0.016, 0.132] | 1.00 |
| what the average adds to the formula | 0.027 [-0.005, 0.057] | | 0.033 [-0.006, 0.075] | 0.40 |

So even in development the gain from fitting was not clearly different from zero. In the first version, holding every market at its past
average score, without any timing, already gave a Sharpe ratio of 1.15; that explains much of the 1.89.

All variants, first version, IC / timing Sharpe:

| variant | linear | trees | average |
|---|---|---|---|
| final | 0.090 / 1.06 | 0.086 / 1.29 | 0.091 / 1.20 |
| A: all years weighted equally | 0.089 / 0.99 | 0.086 / 1.28 | 0.091 / 1.16 |
| A, with fixed instead of learned shrinkage | 0.089 / 1.19 | as A | 0.089 / 1.24 |
| A, plus class averages, dollar, VIX, stock and bond trends | 0.088 / 0.92 | 0.078 / 1.16 | 0.085 / 1.05 |
| A, with larger trees | as A | 0.083 / 1.20 | 0.091 / 1.14 |
| A, one coefficient for class average and deviation | 0.073 / 0.92 | | |
| first design: correlation between markets ignored | 0.089 / 1.21 | 0.081 / 1.08 | 0.089 / 1.18 |
| first design, shrunk towards zero instead of the formula | 0.090 / 1.19 | | |
| only the formula, class average and deviation reweighted | 0.084 / 1.19 | | |
| only the momentum inputs / only the other inputs | 0.088 / 1.01, 0.086 / 1.25 | | |

- **Most choices made no difference.** Two random seeds differ by 0.001 in IC and 0.04 in Sharpe ratio for the average, and by 0.004 and
  0.12 for the trees alone, so larger trees (0.083 against 0.086) made no difference either. The weighting by age was chosen because the
  test lasts 18 years, not because it scored better.
- **What failed:** market-wide inputs in the trees (worse in all three comparisons), one coefficient for class average and deviation,
  weaker shrinkage (0.080 against 0.088).
- **Seasonality was removed although it "worked".** The same month of earlier years predicted livestock, energy and grains, but the large
  moves fall on the days when contracts roll. In these unadjusted prices the model would learn the calendar, not a return.

## 5. Which inputs matter

- **The linear model stays close to its starting point.** The weight of a class's average momentum is 0.037 (units of a market's monthly
  volatility per standard deviation). It was set to 0.038 in advance, and the data have hardly moved it. What the model did learn is a
  smaller weight for a market's deviation from its class, 0.012 instead of 0.032. The next input, the return of the year before last,
  has -0.004.
- **Momentum faded.** The slope on the formula alone, learned from all markets, was 0.055 at the refit of January 2008 and 0.008 in
  December 2026.
- **The trees use slow inputs:** the return of the year before last (12% of the gain), distance to the yearly low (10%), returns of
  years 2 to 5 (9%), variance ratio (7%).
- **Gold gets the common model.** In 2026 only commodities have clearly different coefficients; those of metals are almost the common ones.

## 6. Weaknesses

1. The model rests on one idea, momentum. On gold its scores have a correlation of 0.76 with the formula, so in the final model it is partly
   a second trend family.
2. Futures prices are not adjusted for contract rolls, so results on commodities, in both periods, may contain moves nobody can earn.
3. Gold's own result says little: the interval of the Sharpe gain is 0.4 wide.
4. The markets were chosen today, so failed ones are missing, and 34 of the 80 are equities, which move together.
5. In development the currency result hangs on a few days on which a peg broke (Mexico 1994, Asia 1997, Brazil 1999).

## 7. How to reproduce

`OMP_NUM_THREADS=1`, one at a time: `python scripts/r4_panel.py` with `dev` (20 minutes), `remeasure`, `check`, `scores` (6 minutes) and
`test` (1 minute; free with the saved scores). `register` was run once and must not be repeated. Prices are downloaded and not in git, and
vendors revise them: compare with `scripts/r4_fingerprint.py` first. Code: `gold_quant/r4/models_panel.py`.

Look-ahead: scores do not change when all data after 30 June 2015 or after 23 December 2019 are removed (final configuration, all four
score sets, real panel). `tests/test_r4_models_panel.py` repeats this on made-up data, and checks that planted momentum is found and that
nothing is found in noise. The check caught one small leak, in the class averages. It was fixed before the final development table; rows
before `F0` in `design_log` were computed with it.
