# Progress of round 4

State of 23 December 2026, 04:45 UTC. Branch `claude/beautiful-babbage-1plahn`, pull request #5.
How to continue after an interruption: [RESUME.md](RESUME.md).

**Goal.** A better gold (GLD) timing model than rounds 1-3, with more data, more features, a new structure and sparse encoders,
built by ten agents. The strategy to beat is the 200-day trend filter with a 15% volatility target (Sharpe ratio 0.58,
worst drawdown -29%).

## Where things stand

| step | status |
|---|---|
| 1. Rules, scoring code, look-ahead tests, final model fixed in advance | **done** |
| 2. Data and features: 120 markets, 191 features, volatility forecast | **done**, corrected after the audit |
| 3. Audit, phase 1: data and scoring code | **done**, nothing critical, 7 fixes applied and verified |
| 4. Four model families | **2 of 4 done** (panel, macro), see below |
| 5. Final model: average of the five families (`scripts/r4_final.py`) | waits for step 4; script tested on noise |
| 6. Audit, phase 2: models and claims | part A (panel, macro) **running**; part B (sparse, sequence, final model) waits for step 5 |
| 7. Report, figures, README, full test run | waits for step 6 |

## The five active agents

Each keeps its own note with details, numbers and exact commands in `reports/round4/handoff/`.

| agent | task | finished | left | blocked by |
|---|---|---|---|---|
| `opus_panel` | one model trained on 117 markets | **everything**: evaluated once, report `r4_panel.md` | nothing | |
| `opus_macro` | macro, positioning, flow and event forecasts | **everything**: evaluated on the corrected features, report `r4_macro.md` | nothing | |
| `opus_sparse` | sparse-encoder features | encoders, development, choice of the final configurations | scores (running), look-ahead check, registration, one evaluation, naming the features, report | nothing |
| `opus_sequence` | small recurrent network trained on risk-adjusted returns | design, development, registration, draft of the report | training (running, until about 05:10), look-ahead check, one evaluation, report | nothing |
| `opus_audit` | red team | phase 1, fixes verified | phase 2 part A (running), part B | part B needs sparse, sequence and step 5 |

The five data agents (`sonnet_panel`, `sonnet_macro`, `sonnet_gold`, `sonnet_events`, `sonnet_vol`) are finished: see
`reports/round4/data_*.md` and `r4_vol.md`. Nothing is left for them.

## Results so far

Test period, December 2008 to December 2026. Neutral (the same rule without a forecast) has a Sharpe ratio of 0.53, the strategy to beat 0.58.
All rows are in `reports/round4/ledger.csv` (gold) and `panel_ledger.csv` (other markets).

| family, registered main configuration | Sharpe ratio on gold | gain over neutral | timing Sharpe on 80 other markets: before 2009 / since |
|---|---|---|---|
| panel: `pooled_average` | 0.60 | +0.07, p = 0.26 | 0.97 / 0.07 [-0.39, 0.52] |
| macro: `bayes_groups` | 0.49 | -0.04, p = 0.71 | |

**No forecasting skill so far.** Simple momentum worked on other markets before 2009 (0.91) and has not since (-0.22 [-0.69, 0.23]); the
fitted models are built on it. The macro configuration `expected_signs` looks best on gold (0.63) but was worst in development and does not
replace the registered one.

## Decisions that must not be reopened

- The final model is the equal-weight average of trend, panel, sparse, macro and sequence, whatever each scores.
- Every agent has one primary configuration, registered before its test result; no swapping afterwards.
- The protocol (`reports/round4/PROTOCOL.md`) has seven amendments in section 8, each with its reason and time.
- The panel test was tightened on 23 December before anyone had used it; the measure used before stays for development (`version=1`).

## Tests

| what | when | result |
|---|---|---|
| whole suite, after all fixes | 23 December, 04:41 UTC | 228 passed |
| look-ahead check of all 191 features | 23 December, 04:34 UTC | passed |
| look-ahead check of the panel and macro models on real data | in their reports | passed |
| `scripts/r4_final.py` on random scores in a separate copy | 23 December, 04:25 UTC | runs, reports no skill |

Still to run: look-ahead checks of the sparse and sequence models on real data, and the whole suite at the end.

## To disclose in the final report

- A trial run of `r4_final.py` showed the trend family's test result early (Sharpe ratio 0.55 against 0.53 without a forecast). It has nothing
  to fit and was already registered; no choice was made from it.
- The volatility forecast was picked by its accuracy on the test period.
- FRED data are today's revised values; some release dates come from memory; miners and indices are survivors; policy-uncertainty and
  geopolitical-risk indices were built after the fact.
- Trend rules on gold had already done well on these 18 years in rounds 1-3, so show the final model without the trend family too.
- Rounds 1-3 used five CPI reports of 2014-2015 one to four days early. Not rerun, because their results were null.
