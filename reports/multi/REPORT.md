# Multi-asset test: from one asset to 25

**No success criterion was met. Spreading the gold rules over 25 ETFs did worse than using them on gold
alone, and the pooled model could not forecast direction either.** The plan was committed first
([PREREG.md](PREREG.md), which calls this round 4; it is separate from the round 4 that
trains models on 120 markets); every number is in [tables.md](tables.md) and `results.json`.

Out of sample 2008-12-05 to 2026-12-21, after costs. The 2027 holdout is untouched.

| book | Sharpe | return/yr | worst drawdown |
|---|---|---|---|
| M0 long-only risk parity, no signal | 0.22 | 2.6% | -20% |
| **M1 with the 200-day trend (primary)** | **0.26** | 2.4% | -7% |
| M2 long/short trend | 0.07 | 1.7% | -10% |
| M3 M1 with up to 200% exposure | 0.17 | 2.3% | -13% |
| M4 1/3/12-month momentum | 0.17 | 2.0% | -9% |
| Gold trend + vol target (rounds 1-3) | 0.58 | 7.6% | -29% |
| Gold buy and hold | 0.48 | 8.6% | -46% |

## Against the criteria

| criterion | result | met? |
|---|---|---|
| A. M1 beats gold trend + vol target | Sharpe difference -0.31 [-0.78, +0.14] | no |
| B. Trend adds to diversification | alpha over M0 0.4% a year, t = 0.69 | no |
| C. Pooled forecast has skill | within-asset AUC 0.492 [0.475, 0.510] | no |

- **C is the most informative result.** Its interval is less than half as wide as the gold-only
  one (about +/-0.04) and its top is 0.51. For price-only features and a linear model at 10 days, an average
  edge of 0.52 is now unlikely, where the gold test alone could not rule it out.
- **The best trend book is within luck.** M1's appraisal ratio over M0 is 0.15; the best of four
  unskilled books would be expected to reach 0.25.
- **Robustness does not rescue it.** M1 scores 0.15 to 0.45 across every variation. The 0.45 comes from
  leaving out currencies, a choice visible only in hindsight.

## Why

- Several classes earned little or nothing over cash: five of six currency funds had a Sharpe of
  0.02 or less, and funds that roll futures (oil, natural gas) lost heavily. Equal risk budgets gave them weight.
- Without leverage the book ran at about 4% volatility. Allowing 200% exposure did not help after financing costs.
- Gold and US equities were among the best assets of these 18 years. Gold's 0.58 therefore
  partly reflects having picked gold, not a rule that works in general.

## Post hoc: does the gold rule work on other assets?

This was not pre-registered. The trend + 15% volatility rule, applied to each asset alone, raised the
Sharpe ratio for only 7 of 25 (average change -0.09), but made the worst drawdown smaller for 23 of 25. Part of
the smaller drawdown is simply holding less. **The rule is drawdown control, not a source of extra
return, and gold's gain in Sharpe (0.48 to 0.58) should not be expected to repeat.**

## Limits

- Only 25 ETFs, chosen from funds that exist today; no futures data with proper roll adjustment.
- Diversified trend funds trade 50-100 futures long and short with leverage. This does not test them.
- An independent, simpler version of M0 and M1 (60-day volatility, daily rebalancing, no costs) gives
  0.31 and 0.40: higher, but the same conclusion.

Reproduce with `python scripts/run_multi.py`.
