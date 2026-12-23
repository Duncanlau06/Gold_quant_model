# Progress of round 4

State of 23 December 2026, 04:30 UTC. Branch `claude/beautiful-babbage-1plahn`, pull request #5.
How to continue after an interruption: [RESUME.md](RESUME.md).

**Goal.** A better gold (GLD) timing model than rounds 1-3, with more data, more features, a new structure and sparse encoders,
built by ten agents. The strategy to beat is the 200-day trend filter with a 15% volatility target (Sharpe ratio 0.58,
worst drawdown -29%).

## Where things stand

| step | status |
|---|---|
| 1. Rules, scoring code, look-ahead tests, final model fixed in advance | **done** |
| 2. Data and features: 120 markets, 191 features, volatility forecast | **done**, corrected after the audit |
| 3. Audit, phase 1: data and scoring code | **done**, nothing critical, 7 fixes applied; the auditor is verifying them |
| 4. Four model families | **in progress**, see below |
| 5. Final model: average of the five families (`scripts/r4_final.py`) | waits for step 4; script tested on noise |
| 6. Audit, phase 2: models and claims | waits for step 5 |
| 7. Report, figures, README, full test run | waits for step 6 |

## The five active agents

Each keeps its own note with details, numbers and exact commands in `reports/round4/handoff/`.

| agent | task | finished | left | blocked by |
|---|---|---|---|---|
| `opus_panel` | one model trained on about 100 markets | design, development, tests | look-ahead check (running), scores, registration, one evaluation, report | nothing |
| `opus_sparse` | sparse-encoder features | encoders, 27 development runs | choice of the second encoder (running), look-ahead check, registration, one evaluation, naming the features, report | nothing |
| `opus_macro` | macro, positioning, flow and event forecasts | everything, evaluated once | fit and evaluate again on the corrected features (running), full report | nothing |
| `opus_sequence` | small recurrent network trained on risk-adjusted returns | design, development, registration | training (running, about 50 minutes), look-ahead check, one evaluation, report | nothing |
| `opus_audit` | red team | phase 1 | verify the fixes (running); phase 2 | phase 2 needs steps 4 and 5 |

The five data agents (`sonnet_panel`, `sonnet_macro`, `sonnet_gold`, `sonnet_events`, `sonnet_vol`) are finished: see
`reports/round4/data_*.md` and `r4_vol.md`. Nothing is left for them.

## Results so far

Test period, December 2008 to December 2026. Only the macro family has been evaluated, on features that still had two small leaks
(fixed since; the second evaluation is running and the first rows stay in `reports/round4/ledger.csv`):

| macro configuration | Sharpe ratio | gain over the same rule without a forecast | worst drawdown |
|---|---|---|---|
| `bayes_groups` (the one that counts) | 0.50 | -0.03, p = 0.65 | -39% |
| `expected_signs` | 0.64 | +0.11, p = 0.13 | -29% |
| `shrunk_slopes` | 0.55 | +0.02, p = 0.40 | -38% |

No forecasting skill. `expected_signs` looks best but was worst in development, and the best of three is that good by chance about one time in
six. It does not replace the registered one.

Development period only (before December 2008, 91 other markets, mean information coefficient at one month; plain momentum has 0.087
when standardised like the models): panel model 0.091, sequence model 0.070, sparse encoder on chart patterns 0.096, and the same head on raw
inputs 0.098. So far, fitting adds little to momentum, and sparse features do not beat dense ones.

## Decisions that must not be reopened

- The final model is the equal-weight average of trend, panel, sparse, macro and sequence, whatever each scores.
- Every agent has one primary configuration, registered before its test result; no swapping afterwards.
- The protocol (`reports/round4/PROTOCOL.md`) has five amendments in section 8, each with its reason and time.
- The panel test was tightened on 23 December before anyone had used it; the measure used before stays for development (`version=1`).

## Tests

| what | when | result |
|---|---|---|
| whole suite on a clean copy of commit 99fb749 | 22 December, 23:30 UTC | 147 passed, 1 skipped (needs downloaded data) |
| harness, gold features, macro features, round 2 after the fixes | 23 December, 04:20 UTC | 60 passed |
| audit tests after the fixes | 23 December, 04:18 UTC | the 4 known bugs are fixed; 1 test compares with the older panel measure and is being updated |
| look-ahead check of all 191 features after the fixes | 23 December, 04:20 UTC | passed |
| panel model, sequence model, macro model | in their notes | 9, 11 and 16 passed |
| `scripts/r4_final.py` on random scores in a separate copy | 23 December, 04:25 UTC | runs, reports no skill |

Still to run: the sparse-encoder tests, look-ahead checks of the panel, sparse and sequence models on real data, and the whole suite at the end.

## To disclose in the final report

- A trial run of `r4_final.py` showed the trend family's test result early (Sharpe ratio 0.55 against 0.53 without a forecast). It has nothing
  to fit and was already registered; no choice was made from it.
- The volatility forecast was picked by its accuracy on the test period.
- FRED data are today's revised values; some release dates come from memory; miners and indices are survivors; policy-uncertainty and
  geopolitical-risk indices were built after the fact.
- Trend rules on gold had already done well on these 18 years in rounds 1-3, so show the final model without the trend family too.
- Rounds 1-3 used five CPI reports of 2014-2015 one to four days early. Not rerun, because their results were null.
