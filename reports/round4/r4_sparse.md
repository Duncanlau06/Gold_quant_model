# Round 4, sparse family: features from sparse autoencoders

**Result: no skill on other markets in the test period, and no advantage of sparse features over dense ones.**

- **Other markets.** From December 2008 to November 2026 the primary model's scores have a mean information coefficient (IC, the rank
  correlation between a score and the return of the next 21 days) of -0.029 [-0.068, 0.013] over 80 markets, and a timing Sharpe ratio
  of -0.16 [-0.65, 0.30]. Question 3 of the protocol needs both intervals above zero, so the answer is **no**, for this model and for
  the other three configurations I registered.
- **Gold.** Sharpe ratio 0.57, against 0.53 for the neutral position (same rule, no forecast). The gain, 0.04 [-0.16, 0.24], can be luck (p = 0.35).
- **Sparse against dense.** Sparse encoders describe new data much better than principal components with equally many active parts, but
  their forecasts are not shown to be better, in development or in the test.
- **For the final model.** The primary's gold score has a correlation of 0.88 with the unfitted momentum formula: largely a second trend family.

Brackets are 95% intervals. All numbers are in `r4_sparse.json`. Of the three papers cited I have read only search summaries.

## 1. What was built

A sparse autoencoder learns a dictionary of recurring patterns, called latents, from inputs alone, and describes every row with only a few
of them, here at most 8. Rows without outcomes are plentiful and outcomes are scarce, so the dictionary is learned from all markets, and only
a small regression on the active latents needs outcomes.

- **Chart encoder** (128 latents): one row is one market on one day, described by 42 numbers from its own prices, such as returns over separate
  stretches of the last two years, distance to highs and lows, volatility ratios and skewness. 117 markets share it and its regression.
- **Themes encoder** (64 latents): one row is one day, described by the returns of up to 120 markets over one horizon, so a latent is a set
  of markets that move together. It covers the last 1, 3 and 12 months. Its regression is shared by precious metals and miners only.
- **Training:** the 8 strongest latents are kept, and an extra loss revives unused ones (Gao et al., arXiv 2406.04093). 5 seeds are averaged.
- **Regression:** ridge, on the return over 21 trading days starting one day after the score, divided by volatility and cut at ±3. The two
  forecasts are added. A score compares a forecast with the same model's forecasts for that market in training.
- **Walk-forward:** encoders and regressions are refitted every 252 trading days, 19 times in the test period, on what was public by then.

## 2. Test results

All four configurations were registered on 23 December 2026 before any was evaluated, and each was evaluated once.

**Gold**, 4 December 2008 to 21 December 2026:

| configuration | IC, 21 days | Sharpe | gain over neutral | p | timing p | largest loss |
|---|---|---|---|---|---|---|
| **chart_themes_sparse** (primary) | 0.069 [-0.049, 0.167] | 0.57 | +0.04 [-0.16, 0.24] | 0.35 | 0.093 | -33% |
| chart_themes_dense (8 principal components per encoder) | 0.066 [-0.065, 0.163] | 0.52 | -0.01 [-0.22, 0.20] | 0.53 | 0.219 | -34% |
| chart_themes_untrained (random dictionaries) | 0.041 [-0.073, 0.137] | 0.52 | -0.01 [-0.20, 0.17] | 0.57 | 0.239 | -34% |
| chart_sparse (chart encoder alone) | 0.070 [-0.044, 0.174] | 0.60 | +0.07 [-0.14, 0.28] | 0.28 | 0.037 | -28% |

For comparison: neutral 0.53 (-35%), 200-day trend filter with volatility target 0.58 (-29%), buy and hold 0.48 (-46%). The timing p is the
share of time-shifted copies of the score that do at least as well.

**Other markets**, 80 of them, 358,900 market-days. The last column gives the lower ends of the 98.75% intervals that decide question 3:

| configuration | mean IC | markets above zero | timing Sharpe | lower ends, IC / Sharpe |
|---|---|---|---|---|
| **chart_themes_sparse** | -0.029 [-0.068, 0.013] | 31% | -0.16 [-0.65, 0.30] | -0.078 / -0.78 |
| chart_themes_dense | -0.036 [-0.076, 0.005] | 28% | -0.22 [-0.70, 0.22] | -0.087 / -0.82 |
| chart_themes_untrained | -0.025 [-0.066, 0.019] | 32% | -0.18 [-0.65, 0.29] | -0.076 / -0.79 |
| chart_sparse | -0.033 [-0.069, 0.005] | 30% | -0.20 [-0.70, 0.27] | -0.078 / -0.82 |

- **Slightly negative means "no skill", not "bet against it".** With nothing to predict, the momentum formula already gets about -0.021 in this
  measure (audit), and these scores resemble it: the correlation is 0.89 in the average market.
- **Development did not carry over.** Equities and currencies, 47 of the 80 markets, carried it (IC 0.099 and 0.120) and turned negative
  (-0.071 and -0.013). The formula, which has no fitted parameters, fell about as far (0.064 to -0.030). That points to momentum fading rather than
  to the encoders, but I cannot separate the two.
- **The timing p of 0.037** on gold is the best of four related tests, belongs to a secondary configuration and has no support elsewhere.

## 3. Does sparsity help?

Rows, outcomes, regression and refits stay the same; only the encoder changes. Development period, differences on identical rows. I developed
with the first measure; the revised one is that of the test:

| sparse primary minus ... | IC, first measure | timing Sharpe | IC, revised measure | timing Sharpe |
|---|---|---|---|---|
| dense, 8 principal components | -0.004 [-0.015, 0.007] | -0.16 [-0.34, 0.01] | -0.005 [-0.021, 0.009] | -0.12 [-0.29, 0.05] |
| untrained dictionaries | -0.005 [-0.015, 0.005] | -0.01 [-0.16, 0.13] | -0.007 [-0.021, 0.007] | -0.07 [-0.24, 0.09] |
| chart encoder alone | +0.011 [-0.007, 0.027] | +0.07 [-0.19, 0.31] | +0.004 [-0.020, 0.026] | -0.11 [-0.34, 0.11] |
| momentum formula, standardised (the fair bar) | +0.022 [-0.001, 0.043] | -0.03 [-0.35, 0.26] | +0.016 [-0.014, 0.044] | -0.12 [-0.43, 0.19] |

- **No.** Over all designs I compared sparse with raw, dense or untrained inputs 16 times. No IC interval favours sparse; two exclude zero
  against it (-0.003 and -0.005), and so does one Sharpe interval (themes against 8 principal components, -0.37 [-0.69, -0.07]).
- **In the test, sparse is ahead of dense** on gold and on the panel, in IC and in Sharpe ratio. That meets the criterion I had registered, but
  the criterion was too weak: it has no allowance for chance. The two gold scores have a correlation of 0.97, both panel results are below
  zero, and in development the order was the reverse. I do not count it as evidence, and an interval would need another look at the test.
- **Learned against random directions, and themes against none:** neither criterion is met.
- **My reading, not proven:** any encoder that keeps the main directions of the inputs leads this regression to nearly the same forecast. Random
  dictionaries came close to learned ones in image recognition too (Coates and Ng, ICML 2011).

## 4. What the encoders learn

| share of variance described, test period | chart: training rows | following year | themes: training rows | following year |
|---|---|---|---|---|
| sparse | 87% | 85% | 79% | 53% |
| dense, 8 components | 66% | 60% | 58% | 38% |
| untrained | 24% | 19% | 22% | below zero |

- **It works where a dictionary exists:** 48 latents recover 32 patterns planted in made-up data (mean cosine above 0.95, untrained below 0.6; see the tests).
- **Latents are not unique.** Two seeds agree with a mean cosine of 0.60 (chart) and 0.49 (themes), as is known for this type of encoder (Paulo and
  Belrose, arXiv 2501.16615). Their forecasts agree better (correlations 0.95 and 0.88). Only 0.1% of the latents are unused.

## 5. Readable latents

From the encoders fitted before 17 December 2026, first of five seeds. Names say what a latent responds to, not what happened next, and use only
inputs that stand out both in its weights and on the rows where it is active. `r4_sparse_latents.json` has the evidence for all 39 examined.

| latent | responds to | active on | strongest in |
|---|---|---|---|
| chart 95 | falling: below its 50-day average and far below its 3-month high | 40% | Korean won 1990, high-yield bond fund October 2008 |
| chart 8 | rising: above its 50-day average and far above its 3-month low | 38% | Taiwan dollar 1987, Korean won 1988 |
| chart 15 | long rise over one to two years | 30% | Korean won 1988-89, Taiwan dollar 1987 |
| chart 53 | one-year low in recent weeks | 17% | high-yield bond fund, winter 2008-09 |
| chart 79 | sharp fall two to four weeks ago, calm since | 16% | Nasdaq November 1979, hogs September 2013 |
| themes 22 / 50 | gold and gold miners down / up | 29% / 28% | early 2013 / August 2019 |
| themes 32 / 56 | metals and oil down / up | 29% / 28% | October 2008 / autumn 2010 |
| themes 49 / 31 | bond prices down, bond volatility and oil up / bond prices up, oil down | 27% / 23% | 2022 / autumn 1993 |

Ten of the 39 have **no clear meaning**. **Gold on 21 December 2026** is described mainly as falling (chart 95, by far the strongest), with a one-year low
in recent weeks. The strongest theme is "metals and oil down", over three months. The primary's score is -1.48, well below its usual forecast.

## 6. Development: every variant

I tried **32 variants**; I had planned about 20. IC / timing Sharpe ratio, January 1990 to November 2008, 91 markets, first measure:

| inputs | raw | dense (8) | untrained | sparse |
|---|---|---|---|---|
| chart | 0.098 / 1.14 | 0.096 / 1.21 | 0.099 / 1.14 | 0.096 / 1.05 |
| chart, other settings | | 24 components: 0.098 / 1.13 | real rows as dictionary: 0.097 / 0.99 | registered: 0.098 / 1.07 |
| chart and related markets; plus group regressions | 0.098 / 1.14; 0.090 / 1.03 | | | |
| first cross-market encoder | 0.073 / 0.85 | 0.073 / 0.81 | 0.053 / 0.67 | 0.070 / 0.53 |
| chart + first cross-market encoder | 0.118 / 1.33 | 0.104 / 1.31 | 0.109 / 1.17 | 0.106 / 1.17 |
| themes | 0.068 / 0.66 | 0.078 / 0.82 | 0.075 / 0.53 | 0.061 / 0.45 |
| theme part and own part of each return, flawed; repaired | none; 0.085 / 0.81 | 0.081 / 1.22; 0.082 / 0.86 | 0.083 / 1.28; 0.087 / 0.84 | 0.065 / 0.72; 0.082 / 0.84 |
| chart + theme part and own part | | | | 0.094 / 0.98 |
| **chart + themes (registered)** | | 0.112 / 1.31 | 0.113 / 1.15 | **0.109 / 1.14** |

The bar, the standardised momentum formula, has 0.088 / 1.18, and 0.064 / 0.85 on the revised measure, where the registered four have 0.079 / 0.74 (primary),
0.084 / 0.86 (dense), 0.086 / 0.80 (untrained) and 0.075 / 0.84 (chart alone). The best variant, 0.118 / 1.33, uses no encoder at all.
**What failed:** the first cross-market encoder memorised episodes (81-90% of the variance in training, on average below zero the next year). The flawed variant
trained its regression on rows its encoder had already seen; encoders from earlier years only repaired that.

## 7. Weaknesses

1. The score is mostly momentum, so the final model holds less variety than its five families suggest.
2. Several chart latents respond most to managed currencies, whose smooth prices are unlike gold's. Some themes of the 1980s
   carry a weight on Bitcoin, which did not exist then: inputs with a short history are learned from few rows.
3. Outcomes in training are total returns, while the revised test uses returns over T-bills. Development had closed, so I left this as it was.
4. Scores were computed before registration, with configurations fixed by then; the registered parameters equal those stored with the scores.
   The log of that run also printed the cross-validated fit of every refit up to 2026, which reflects test-period returns. Nothing was changed after it.
5. The themes regressions learn from days their encoder has already seen. The audit found that it describes 79% of those days but 53% of new ones, which
   can cost skill. It was found after the test, so it is not repaired and tested again on the same years.

## 8. How to reproduce

`OMP_NUM_THREADS=1 python scripts/r4_sparse.py` with `dev NAME`, `final-dev`, `scores` (23 minutes), `check` (5 minutes), `evaluate` (free with the saved
scores), `latents` or `collect`. `register` was run once and must not be repeated. Compare the data with `scripts/r4_fingerprint.py` first.

**Look-ahead:** scores up to 30 June 2015 are identical when the primary is trained from scratch on data that ends there (real panel; also the dense
version). `tests/test_r4_models_sparse.py` repeats this on made-up data, and checks that planted patterns and signals are found and noise is not.
