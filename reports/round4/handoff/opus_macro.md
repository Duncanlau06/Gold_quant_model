# Handoff: macro family (agent `opus_macro`), 23 December 2026, 00:12 UTC

## Assignment
Build the MACRO family of the round-4 gold model: a forecast of gold's next month (21 trading days) from
fundamental, positioning, flow, event and stress features. Its primary configuration is one of the five equal-weight
families of the final model, whatever it scores. Files: `gold_quant/r4/models_macro.py`, `scripts/r4_macro.py`,
`tests/test_r4_models_macro.py`, `reports/round4/r4_macro.md`, `reports/round4/r4_macro.json`. Caches: `data/r4/macro_model/`.

## Status
Model, script, tests, registration, evaluation and saved scores are **done**. The final model can use the primary now.
Still open: the descriptive weights (`describe`), one calibration check of the harness, the full report.

## Completed (do not redo)
- Development on gold (19 variants), on 90 other markets (15 rows) and on simulated prices. All in `r4_macro.json`.
- Look-ahead check on real data (`check`, cutoff 2015-06-30): passed for all three configurations, no test day missing.
- Registration (3 of 4 possible configurations) and one recorded evaluation each. **Do not register or evaluate again.**

## Findings and decisions
Development period (before December 2008):
- Primary `bayes_groups`: Bayesian regression on 167 features, prior mean zero, prior R2 2% a month shared equally by 40
  groups, 5-year z-scores, trained from December 1983 with a stand-in for gold before August 2000 (weight 0.6).
- Rank IC (21 days), 1990-2000 stand-in / 2000-2008 gold: `bayes_groups` +0.043 / -0.086; `expected_signs` -0.050 / -0.129;
  `shrunk_slopes` -0.029 / -0.134. No design was positive on gold 2000-2008. None differs from zero.
- Why this primary: the rule declared before any run kept `shrunk_slopes` unless a variant was better in both windows and by
  more than one standard error overall. Three passed ("all past" z-scores, "vote", "bayes, no theory"). The rule had no
  tie-break. I chose afterwards by the study on 90 other markets, where only the last beat the default (+0.006, se 0.0024).
  "bayes, no theory" itself was added after the first run. The report must say both.
- Monthly BLS gold-ore prices instead of the stand-in rank the designs the same way (correlation 0.91).
- An error found and fixed before registration: cross-products of features that start at different dates were wrong in all joint
  fits (ridge, PLS, bayes). Numbers moved little (ridge pooled IC +0.019 to +0.002); all tables are from the corrected run.
- Simulated random-walk prices with the real features: mean IC 0.00 (no bias), sd 0.09 in each development window, 0.066 in
  the test period. An IC below about 0.11 there cannot be told from luck.

Test period (recorded evaluations): see the table below. The primary shows no skill. The baseline that fits nothing did best.
Do not swap them. Reasons not to trust the baseline: both development windows were negative; best of three; feature list and signs
were written in 2026, so hindsight is possible.
- **The harness's IC interval is too narrow.** `rank_ic` resamples 21-day blocks while labels overlap by 21 days. With the saved scores
  and 400 simulated random walks: bootstrap se 0.051, true 0.064; "p < 0.05" occurs in 7-8% of cases; the 95% interval lies
  above zero in 5-6% (should be 2.5%). Blocks of 63 days bring it to 5.5%. Against 4,000 random walks the p-values are
  `expected_signs` 0.087 (harness 0.038), `shrunk_slopes` 0.23, `bayes_groups` 0.34; a best-of-three that good has a chance of 17%.
- `evaluate_panel` (question 3 of the protocol) uses a mean block of 21 days too. Theory says about 14% too narrow. **Not verified**:
  I stopped that simulation unfinished.

## Unfinished, in order
1. `OMP_NUM_THREADS=1 python scripts/r4_macro.py describe` (about 1 minute): learned weights of the primary, allowed now that all
   evaluations are recorded. Never run so far. Label the result descriptive.
2. Panel calibration: `OMP_NUM_THREADS=1 python scripts/r4_macro.py calibrate` (about 10 minutes, made-up prices only).
3. Full report `reports/round4/r4_macro.md` (at most 150 lines): sections in the short version, numbers in `r4_macro.json`.
4. Run the tests once more, then the final message to the lead.

## Files and their state
- `gold_quant/r4/models_macro.py`, `tests/test_r4_models_macro.py`: complete.
- `scripts/r4_macro.py`: complete, except that `describe` and `calibrate` have not been run in full.
- `reports/round4/r4_macro.json`: development, other markets, simulated prices, checks, test. Missing: learned weights, calibration.
- `reports/round4/r4_macro.md`: short version (if present), not the full report.
- `reports/cache/r4/scores/opus_macro__{bayes_groups,expected_signs,shrunk_slopes}.csv`: saved scores, ignored by git.
- `data/r4/macro_model/`: FRED and Yahoo caches from 1970, early features, development scores; ignored by git, rebuilt when missing.

## Running jobs
None.

## Registered and evaluated configurations
From `ledger.csv`, 23 December 2026, 00:06 UTC, 4,539 days, coverage 100%. Neutral has a Sharpe ratio of 0.530, the champion 0.578.

| name | role | IC [95%] p | Sharpe | gain vs neutral [95%] p | timing p | max. drawdown |
|---|---|---|---|---|---|---|
| **`bayes_groups`** | **primary** | +0.028 [-0.062, +0.121] 0.28 | 0.500 | -0.030 [-0.182, +0.116] 0.65 | 0.45 | -39.2% |
| `expected_signs` | secondary | +0.088 [-0.007, +0.187] 0.038 | 0.638 | +0.108 [-0.083, +0.295] 0.13 | 0.10 | -29.4% |
| `shrunk_slopes` | secondary | +0.050 [-0.044, +0.149] 0.15 | 0.551 | +0.021 [-0.114, +0.155] 0.40 | 0.28 | -38.1% |

Recreate the saved scores (same numbers, so nothing new is recorded; under 1 minute with caches):
`OMP_NUM_THREADS=1 python scripts/r4_macro.py evaluate`

## Tests
- `python -m pytest -q tests/test_r4_models_macro.py`: 16 passed (12 to 21 seconds, no network), before registration.
- Nine deliberate errors put into a copy of the module: all caught (one only after the sign test was tightened).
- To run: the same file once more after the last edits, then the whole suite.

## Depends on and needed by
- Depends on `data/r4/features.pkl` (feature store), `data/r4/panel.pkl` and the harness. The cached positioning features match the code.
- Needed by `scripts/r4_final.py`, which reads the primary's name from `prereg.csv` and its saved score.

## Blockers and open questions
- No blocker. For the lead: whether to add an amendment on the block length (63 instead of 21 days) for IC intervals. The macro results are
  already recorded, so for them it is a remark, not a change.
- `gld_skew_63d` and `vol_skew_63` are the same number. Twelve features outside the trend groups repeat gold's own past return.
  The policy-uncertainty and geopolitical-risk indices did not exist in real time for most of the sample.
