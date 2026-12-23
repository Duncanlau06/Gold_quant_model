# Handoff: macro family (agent `opus_macro`), 23 December 2026, after the audit's corrections

## Assignment
Build the MACRO family of the round-4 gold model: a forecast of gold's next month (21 trading days) from
fundamental, positioning, flow, event and stress features. Its primary configuration is one of the five equal-weight
families of the final model, whatever it scores. Files: `gold_quant/r4/models_macro.py`, `scripts/r4_macro.py`,
`tests/test_r4_models_macro.py`, `reports/round4/r4_macro.md`, `reports/round4/r4_macro.json`. Caches: `data/r4/macro_model/`.

## Status
**Finished.** The report is `reports/round4/r4_macro.md`. Nothing is running.

## Completed (do not redo)
- Development on gold (19 variants), on other markets (15 rows) and on simulated prices.
- Registration of three configurations. Two recorded evaluations each: the first run, and the second with corrected features
  (`bugfix` text in the ledger). **Do not register or evaluate again.** A rerun with the same numbers records nothing.
- Early features (1979 to 2002) rebuilt with the new release rules. They are now computed on every load (3 seconds) instead of cached.
  Look-ahead test passed at six dates; same values as the official store in the last quarter of 2002 (gaps below one millionth).
- Scores of the two evaluations: correlation 0.999 or higher, largest change on a day 0.72 (primary).
- The 38 expected signs checked against amendment 2; learned weights; p-values against 4,000 random walks.

## Findings and decisions
Development period (before December 2008):
- Primary `bayes_groups`: Bayesian regression on 167 features, prior mean zero, prior R2 2% a month shared equally by 40
  groups, 5-year z-scores, trained from December 1983 with a stand-in for gold before August 2000 (weight 0.6).
- Rank IC (21 days), 1990-2000 stand-in / 2000-2008 gold: `bayes_groups` +0.045 / -0.083; `expected_signs` -0.049 / -0.128;
  `shrunk_slopes` -0.030 / -0.131. No design was positive on gold 2000-2008. None differs from zero.
- Three variants passed the rule declared before the first run. It had no tie-break; the evidence from other markets decided, after
  the gold numbers were known. The report says so.

Test period: see the table. The primary shows no skill. The baseline that fits nothing did best, but misses its criterion. Do not swap them.

## Unfinished
Nothing that this family needs. Open for the lead: the disaggregated positioning report was first published on 4 September 2009 (history on
20 October 2009), but three `gld_*` features use it from 2006 or 2008. Effect on the macro scores: at most 0.006 for the primary.

## Files and their state
- `gold_quant/r4/models_macro.py`, `scripts/r4_macro.py`, `tests/test_r4_models_macro.py`, `reports/round4/r4_macro.{md,json}`: complete.
- `reports/cache/r4/scores/opus_macro__{bayes_groups,expected_signs,shrunk_slopes}.csv`: scores of the second evaluation, ignored by git.
  The copies in `reports/round4/handoff/scores/` date from 00:11 UTC and are still those of the **first**: replace them.

## Running jobs
None.

## Registered and evaluated configurations
From `ledger.csv`, second evaluation (23 December 2026, 04:22 UTC), 4,539 days, coverage 100%. Neutral 0.530, champion 0.578.

| name | role | IC [95%] p | Sharpe | gain vs neutral [95%] p | timing p | max. drawdown |
|---|---|---|---|---|---|---|
| **`bayes_groups`** | **primary** | +0.027 [-0.095, +0.134] 0.37 | 0.494 | -0.036 [-0.182, +0.110] 0.69 | 0.48 | -39.6% |
| `expected_signs` | secondary | +0.088 [-0.036, +0.194] 0.085 | 0.631 | +0.101 [-0.088, +0.287] 0.14 | 0.10 | -29.9% |
| `shrunk_slopes` | secondary | +0.049 [-0.080, +0.149] 0.26 | 0.551 | +0.021 [-0.113, +0.152] 0.39 | 0.27 | -37.8% |

Recreate the saved scores (under 1 minute, records nothing new): `OMP_NUM_THREADS=1 python scripts/r4_macro.py evaluate`

## Tests
`python -m pytest -q tests/test_r4_models_macro.py`: 16 passed after the last change (about 15 seconds, no network). Look-ahead check on
real data: passed for all three (`check`, cutoff 2015-06-30).

## Depends on and needed by
- Depends on `data/r4/features.pkl` as rebuilt on 23 December at 04:19 UTC, `data/r4/panel.pkl` and the harness.
- Needed by `scripts/r4_final.py`, which reads the primary's name from `prereg.csv` and its saved score.

## Blockers and open questions
No blocker. `harness._score_hash` includes the index name: a score read back with `load_score` has another hash than its own ledger row,
although the numbers are the same (checked for all three, largest gap 4e-16). Compare numbers, or rename the index to `None` first.
