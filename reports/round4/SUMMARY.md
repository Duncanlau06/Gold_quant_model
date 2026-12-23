# Round 4 summary: 120 markets, 191 features, sparse encoders

Round 4 rebuilt the project around one question: can gold be timed better if the models learn from many markets instead of one?
Ten agents built the data, four model families and an audit. The rules, the tests and the final model were written down before any
result existed ([PROTOCOL.md](PROTOCOL.md)).

**Verdict: the new model is not better, so the champion stays.** The final model has a Sharpe ratio of 0.55. The champion, a 200-day trend
filter with a 15% volatility target that fits nothing, has 0.58 and a smaller worst loss. And no model could forecast 80 other markets after 2008.

## The final model on gold

The average of five signal families, traded with one fixed rule. 4 December 2008 to 21 December 2026, after costs:

| strategy | Sharpe ratio | yearly return | worst drawdown | average position |
|---|---|---|---|---|
| **final model** | 0.55 | 7.0% | -34.7% | 62% |
| **champion**: 200-day trend, 15% volatility target | 0.58 | 7.6% | -29.0% | 57% |
| neutral: the final model's rule without a forecast | 0.53 | 6.5% | -35.2% | 67% |
| buy and hold | 0.48 | 8.6% | -45.6% | 100% |

![Growth of one dollar](../figures/r4_equity.png)

## The three questions

1. **Does it beat the champion? No.** The Sharpe ratio is 0.02 lower [-0.23, +0.17]. The deflated Sharpe ratio, which allows for all 253 strategy
   results of four rounds, is 0.79 and would have to be 0.95.
2. **Does the forecast add anything? Not shown.** The gain over neutral is +0.02 [-0.16, +0.21], p = 0.42. All of it comes from 2023 to 2026. By
   the end of 2022 the final model had earned less than the same rule without a forecast.
3. **Is there skill on other markets? No.** Not one of the ten configurations tested on 80 other markets has an interval above zero.

The adoption rule was fixed in advance, and the final model fails all three of its conditions: its Sharpe ratio is below the champion's, its worst
drawdown is 5.7 points deeper (5 were allowed), and questions 2 and 3 are answered with no.

## What each family found

| family | idea | IC on gold | Sharpe on gold (neutral 0.53) | timing Sharpe on other markets: before 2009, since | report |
|---|---|---|---|---|---|
| trend | 3, 6 and 12-month momentum, nothing fitted | 0.08 [-0.05, 0.18] | 0.55 | 0.91, -0.22 [-0.69, 0.23] (standardised version) | |
| panel | one model for 117 markets: linear + trees | 0.07 [-0.06, 0.18] | 0.60 | 0.97, 0.07 [-0.39, 0.52] | [r4_panel](r4_panel.md) |
| sparse | sparse autoencoders on charts and market themes | 0.07 [-0.05, 0.17] | 0.57 | 0.74, -0.16 [-0.65, 0.30] | [r4_sparse](r4_sparse.md) |
| sequence | recurrent network trained on risk-adjusted returns | 0.09 [-0.03, 0.20] | 0.56 | 1.32, -0.03 [-0.48, 0.41] | [r4_sequence](r4_sequence.md) |
| macro | rates, dollar, positioning, flows, events, stress | 0.03 [-0.10, 0.13] | 0.49 | | [r4_macro](r4_macro.md) |

IC is the rank correlation between a score and the return of the next month; 0 is no skill, 0.05 would be useful. Brackets are 95% intervals.
"Timing Sharpe" is the Sharpe ratio, before costs, of trading the scores on all other markets; "before 2009" starts in 1990 (sequence: 1995).

![Gain over the same rule without a forecast](../figures/r4_gains.png)

## What is worth knowing

- **Momentum worked on other markets until 2008 and has not since.** The momentum formula, standardised like the fitted models, went from a timing
  Sharpe ratio of 0.91 to -0.22 [-0.69, 0.23], a fall of about three standard errors. The fitted models learned mostly momentum, so they faded with it:
  even the upper ends of their new intervals, 0.30 to 0.52 for the three main models, are far below their old values.
- **Others report something similar.** In about 100 futures, the profits of trend following collapsed after 2008 on contracts with small tick sizes
  and held up on the rest ([Kurth, Eisler, Rej and Bouchaud 2026](https://arxiv.org/abs/2607.01550), preprint). An earlier study found the evidence
  for momentum weak market by market ([Huang, Li, Wang and Zhou 2020](https://econpapers.repec.org/RePEc:eee:jfinec:v:135:y:2020:i:3:p:774-794)). Only
  abstracts and summaries were read.
- **Sparse encoders describe markets well but do not forecast better.** With 8 active features they capture 85% of the variation of the following year's
  chart patterns, against 60% for 8 principal components, and many features can be named ("gold and gold miners down", "one-year low in recent weeks").
  But their forecasts are not shown to be better than those from principal components, from the raw inputs or from an untrained random encoder.
- **More data did not help.** 167 features in 40 economic groups gave an IC of 0.03 on gold.
- **Testing on many markets was worth the effort.** On gold alone the panel model looks promising (0.60). The other markets show no skill behind it.
- **The five families are not five views.** Their scores have an average correlation of 0.59 (trend and sparse 0.90), so the final model is mostly one
  trend model in several versions. Without the trend family it has a Sharpe ratio of 0.57.
- **A better volatility forecast still does not help.** Its error is 25% lower than that of the simple one ([r4_vol](r4_vol.md)), but it changes the final
  model's Sharpe ratio by +0.01 [-0.06, +0.07]. It was picked by its accuracy on the test period, so even that is flattering.
  Family weights that learn over time change it by -0.01 [-0.06, +0.03].

![Timing on other markets before and after 2008](../figures/r4_panel_skill.png)

## What the audit found

An independent agent tried to break the data, the tests and the models.

- **Scoring code.** It could report skill on other markets where there was none, mainly because interest on cash counted as skill. This was repaired
  before any model was tested that way. Since then random scores pass in 0 of 900 cases.
- **Data.** A few positioning, inflation and Treasury figures were used some days before publication (35 test days), and one positioning report before
  it existed (220 test days). Both were repaired, and the macro family was scored again: its Sharpe ratio went from 0.50 to 0.49.
- **Models: no leak found.** Replacing all data after a cut-off with wrong numbers changed no earlier forecast in any of the four families. Every
  result that counts, the final model included, was reproduced with separate code.
- **The code does not hide this kind of skill.** In made-up markets with a weak trend planted in them, all nine models that learn from many markets found it. That proves the
  machinery for trends, not for every pattern a market may hold.
- **One flaw stays.** Part of the sparse family learns from days its encoder has already seen, which can cost skill. It was found after the test, so
  repairing it and testing again on the same years would prove nothing.

Details: [r4_audit.md](r4_audit.md).

## What to keep in mind

- **Power.** With 18 years of one asset, a forecast that truly adds 0.2 to the Sharpe ratio would have been noticed in about four cases of five, one that
  adds 0.1 in only two of five. A small edge may exist; it is not shown.
- **One early look.** A trial run of `r4_final.py` showed the trend family's test result before the other models were finished. It has nothing to fit and was
  already registered, and no choice was made from it. Trend rules had also done well on these years in rounds 1-3.
- **Trading at the same close.** Signals trade at the close they are computed from. One close later the Sharpe ratios are 0.51 (final model), 0.57 (champion) and
  0.49 (neutral).
- **Data.** Macro series are today's revised values. Some release dates come from memory, because the BLS and ALFRED sites could not be reached. Futures prices
  contain the jumps between contracts. The markets are those that still exist today, and 34 of the 80 are equities.
- **Three runs of the macro family.** They followed two repairs of the data; all rows are in `ledger.csv`.
- **Momentum in the final model.** The trend score enters without centring, as registered, so it leans slightly long.

## What the strategies say now

On 21 December 2026 GLD closed at $331.29, 16% below its 200-day average and 33% below its high of January 2026.

| strategy | position in gold |
|---|---|
| champion | 0%, in cash since the end of August 2026 |
| final model | 13% |
| neutral | 38% |

These are the outputs of the rules, not forecasts with proven skill.

## What this suggests

- **Keep the champion, for risk control.** It is simple, was not fitted, and nothing in four rounds beat it reliably. But its own edge is not proven
  either: it also follows a trend, which has not paid on other markets since 2008, and its lead over buy and hold is not statistically significant.
  What it did do is cut the worst loss from 46% to 29%.
- **Stop searching for a direction signal in these 18 years.** Every further attempt raises the bar for the next one. The data from 2027 on are untouched
  and should be used once, for the champion.
- **Spread the risk rule over several assets instead.** Combining weakly related assets can raise a Sharpe ratio without any forecast. Tested since in
  [round 5](../round5/SUMMARY.md): calmer, but not better than gold alone.

## Who did what

| agent | task |
|---|---|
| `sonnet_panel` | daily prices of 120 markets |
| `sonnet_macro`, `sonnet_gold`, `sonnet_events` | macro, market-state, gold-specific and event features |
| `sonnet_vol` | volatility features and forecast |
| `opus_panel`, `opus_sparse`, `opus_macro`, `opus_sequence` | one model family each |
| `opus_audit` | tried to break the data, the tests and the models |

## Reproducing

`python scripts/r4_final.py` and `python scripts/r4_figures.py` rebuild this page's numbers and charts from the saved scores (copies in `handoff/scores/`).
Each family's report lists its own steps. Test results are recorded once in `ledger.csv` and `panel_ledger.csv`: scoring a registered model again with other
numbers, for example after a new download, is refused unless the reason is given.
