# Progress of rounds 4 and 5

Final state, 23 December 2026. Both rounds are finished. Branch `claude/beautiful-babbage-1plahn`, pull request #5.
How to rebuild it or go on from here: [RESUME.md](RESUME.md).

**Goal of round 4.** A better gold (GLD) timing model than rounds 1-3, with more data, more features, a new structure and sparse encoders,
built by ten agents. The strategy to beat is the 200-day trend filter with a 15% volatility target (Sharpe ratio 0.58,
worst drawdown -29%).

## Round 5: the same rule on six asset classes

**Done.** Rules fixed and pushed first (commit 1546706), then the code (f92ffd9), then one evaluation at 09:40 UTC. The six-asset version has a Sharpe ratio of
0.59 against 0.58 for gold alone and fails the decision rule, so the gold strategy stays. All results since 2008 were reproduced with separate code
(`scripts/r5_check.py`). Report: [reports/round5/SUMMARY.md](reports/round5/SUMMARY.md). Nothing is left to do.

## Round 4: where things stand

| step | status |
|---|---|
| 1. Rules, scoring code, look-ahead tests, final model fixed in advance | **done** |
| 2. Data and features: 120 markets, 191 features, volatility forecast | **done**, corrected after the audit |
| 3. Audit, phase 1: data and scoring code | **done**, nothing critical, 7 fixes applied and verified |
| 4. Four model families | **done**, each registered before its one evaluation |
| 5. Final model: average of the five families (`scripts/r4_final.py`) | **done**: no better than the champion, not adopted |
| 6. Audit, phase 2: models and claims | **done**: no leak, every result that counts reproduced with separate code |
| 7. Report, figures, README, full test run | **done** |

**Result in one line:** the new model has a Sharpe ratio of 0.55, the 200-day trend filter with a volatility target 0.58. Everything else is in
[reports/round4/SUMMARY.md](reports/round4/SUMMARY.md).

## The five model and audit agents

Each keeps its own note with details, numbers and exact commands in `reports/round4/handoff/`.

| agent | task | finished | left | blocked by |
|---|---|---|---|---|
| `opus_panel` | one model trained on 117 markets | **everything**: evaluated once, report `r4_panel.md` | nothing | |
| `opus_macro` | macro, positioning, flow and event forecasts | **everything**: evaluated on the corrected features, report `r4_macro.md` | nothing | |
| `opus_sparse` | sparse-encoder features | **everything**: evaluated once, report `r4_sparse.md` | nothing | |
| `opus_sequence` | small recurrent network trained on risk-adjusted returns | **everything**: evaluated once, report `r4_sequence.md` | nothing | |
| `opus_audit` | red team | **everything**: data, scoring code, all models, final model, report `r4_audit.md` | nothing | |

The five data agents (`sonnet_panel`, `sonnet_macro`, `sonnet_gold`, `sonnet_events`, `sonnet_vol`) are finished: see
`reports/round4/data_*.md` and `r4_vol.md`. Nothing is left for them.

## Results

Test period, December 2008 to December 2026. All rows are in `reports/round4/ledger.csv` (gold) and `panel_ledger.csv` (other markets).

| | Sharpe ratio on gold | gain over neutral | timing Sharpe on 80 other markets: before 2009, since |
|---|---|---|---|
| **final model** (average of the five below) | **0.55** | +0.02, p = 0.42 | |
| trend | 0.55 | +0.02, p = 0.40 | 0.91, -0.22 (standardised) |
| panel | 0.60 | +0.07, p = 0.26 | 0.97, 0.07 |
| sparse | 0.57 | +0.04, p = 0.35 | 0.74, -0.16 |
| sequence | 0.56 | +0.03, p = 0.42 | 1.32, -0.03 |
| macro | 0.49 | -0.04, p = 0.71 | |
| champion: 200-day trend, 15% volatility target | 0.58 | | |

## Decisions that must not be reopened

- The final model is the equal-weight average of trend, panel, sparse, macro and sequence, whatever each scores.
- Every agent has one primary configuration, registered before its test result; no swapping afterwards.
- The protocol (`reports/round4/PROTOCOL.md`) has seven amendments in section 8, each with its reason and time.
- The panel test was tightened on 23 December before anyone had used it; the measure used before stays for development (`version=1`).

## Tests

| what | when | result |
|---|---|---|
| whole suite on a clean copy of commit 20de6a4, with the downloaded data | 23 December, 09:45 UTC | 251 passed |
| `scripts/r4_final.py` on that clean copy with the saved scores | 23 December, 09:31 UTC | the same `final.json`, no new ledger rows |
| round 5 on that clean copy: evaluation and separate recomputation | 23 December, 09:45 UTC | the same files byte for byte, all results agree |
| look-ahead check of all 191 features | 23 December, 04:34 UTC | passed |
| look-ahead checks of all four model families on real data | in their reports | passed |

## Disclosed in the final report

- A trial run of `r4_final.py` showed the trend family's test result early (Sharpe ratio 0.55 against 0.53 without a forecast). It has nothing
  to fit and was already registered; no choice was made from it.
- The volatility forecast was picked by its accuracy on the test period.
- FRED data are today's revised values; some release dates come from memory; miners and indices are survivors; policy-uncertainty and
  geopolitical-risk indices were built after the fact.
- Trend rules on gold had already done well on these 18 years in rounds 1-3, so show the final model without the trend family too.
- Rounds 1-3 used five CPI reports of 2014-2015 one to four days early. Not rerun, because their results were null.
