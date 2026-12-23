# Round 5 summary: the gold strategy's rule on six asset classes

Rounds 1 to 4 found no forecast that times gold better than a simple rule: hold gold while it is above its 200-day average, in a size that aims at 15%
volatility. Round 5 asked whether the same rule does better when the money is spread over US stocks, foreign stocks, real estate, Treasuries, commodities and
gold. The assets, the versions and the decision rule were fixed before any result existed ([PROTOCOL.md](PROTOCOL.md)).

**Verdict: calmer, but not better. It does not replace the gold strategy.** Since 2008 the six-asset version has a Sharpe ratio of 0.59, the gold strategy 0.58.
Its worst loss is 7% instead of 29%, but it also takes only half the risk, and it earned 4.8% a year instead of 7.6%.

| December 2008 to December 2026, after costs | Sharpe ratio | yearly return | volatility | worst loss | 2001-2008: Sharpe ratio, worst loss |
|---|---|---|---|---|---|
| **six assets, one sixth each** (`equal_shares`) | 0.59 | 4.8% | 5.8% | -7.2% | 1.05, -7.7% |
| the same, trading once a month (`month_end`) | 0.60 | 5.2% | 6.4% | -8.7% | 1.12, -7.4% |
| the same risk for each asset (`equal_risk`) | 0.57 | 4.8% | 6.1% | -8.7% | 1.15, -8.0% |
| without the trend filter (`no_trend`) | 0.64 | 6.4% | 8.0% | -17.6% | 0.80, -17.2% |
| **gold strategy** | 0.58 | 7.6% | 11.3% | -29.0% | 0.61, -16.7% |
| buy and hold of the six funds | 0.61 | 8.3% | 12.0% | -24.3% | 0.26, -41.4% |
| 60% US stocks, 40% Treasuries | 0.83 | 9.9% | 10.3% | -21.3% | -0.04, -29.8% |

![Growth of one dollar](../figures/r5_growth.png)

## The questions

1. **Is the Sharpe ratio higher than that of the gold strategy? Not shown.** The gain is +0.01 [-0.43, +0.49], p = 0.47. From 2001 to 2008 it is +0.44
   [-0.16, +1.10], p = 0.08.
2. **Is the trend filter worth keeping? For limiting losses, yes.** It did not raise the Sharpe ratio (-0.04 [-0.31, +0.21]), but the worst loss is 7%
   instead of 18%. From 2001 to 2008 it helped with both.
3. **Does the answer hang on one asset, one fund or these years? Yes.** The Sharpe ratio is 0.44 without US stocks, 0.46 without gold, 0.56 with other funds, and
   0.53 when trades are made one close later (gold strategy: 0.57).

| decision rule, fixed in advance | result |
|---|---|
| 1. since 2008: higher Sharpe ratio, worst loss not deeper | yes, by 0.01 |
| 2. 2001 to 2008: the same | yes |
| 3. still higher without any one asset, with other funds, one close later | **no**, in 4 of 8 cases |
| 4. no look-ahead | yes |

All four were needed. By the same rules the trend filter stays, and trading once a month is as good as trading every day.

## What is worth knowing

- **The rule is a protection, not a source of return.** Since 2008 it cut the worst loss of all six assets, but only on gold did it also beat buy and hold in
  Sharpe ratio. Before 2009, with two crashes in stocks, it did so on four of the six. This also speaks against reading much into gold's 0.58.

![Effect of the rule on each asset](../figures/r5_rule_by_asset.png)

- **The smaller loss comes with a smaller return.** Borrowing up to 93% to reach the risk of the gold strategy would have given 7.4% a year, no more than
  gold alone. The worst loss would then have been 14%, but from 2001 to 2008 it was no smaller than gold's (18% against 17%).
- **Spreading helps if you do not know the best asset.** One asset with the rule had a Sharpe ratio of 0.31 on average, all six together 0.59. Gold was the second best of
  the six, which nobody could know in 2008. I noticed this after seeing the results, so it is an observation and not a tested claim.
- **Trading once a month is enough** for the six-asset version: the same Sharpe ratio with a quarter of the trading. This was not tested for gold alone.
- **A plain mix of stocks and bonds did best since 2008** and worst from 2001 to 2008. It depends on what US stocks do.

## What to keep in mind

- **Wide intervals.** 18 years cannot show a gain below about 0.6 reliably. The protocol says 0.4, which was too optimistic.
- **Costs.** 0.02% per trade is assumed, no commissions or taxes. At 0.10% the six-asset version falls to 0.47 and the gold strategy to 0.51.
- **Settings.** With averages of 100 to 300 days the six-asset version has Sharpe ratios of 0.49 to 0.66, the gold strategy 0.58 to 0.68.
- **2001 to 2008** uses mutual funds and gold futures, with all trades one close late. Commodities join in April 2003.
- **Added after the results:** the comparisons of 2001 to 2008 for single assets and at equal risk, and the monthly holdings below. They had no influence on the decision.

## What the strategies say now

On 21 December 2026 only real estate is above its 200-day average; US stocks are just below it, gold is 16% below.

| strategy | holdings | T-bills |
|---|---|---|
| gold strategy | none | 100% |
| six assets, traded daily | real estate 17% | 83% |
| six assets, decided on 30 November | real estate 14%, US stocks 9% | 77% |

These are the outputs of the rules, not forecasts.

## Reproducing

`python scripts/r5_multi_asset.py` downloads the funds and writes `results.json` and `returns.csv.gz`; `python scripts/r5_figures.py` draws the charts. A new download can
change the numbers slightly, and the script then asks for a reason before it replaces the record. `python scripts/r5_check.py` recomputes the results since 2008
with separate code that shares nothing with the project: they agree. The main versions for 2001 to 2008 were checked the same way.
