# Handoff: audit of round 4 (red team)

## Assignment
Find what is wrong in round 4 instead of confirming it. Phase 1: data layer, features, harness, protocol. Phase 2: the registered models,
in part A (panel, macro), part B (sparse, sequence) and the final model. The auditor edits only the files listed below and describes bugs; the
lead applies the fixes. Rules: only registered rows and random scores meet test-period returns; no git changes; `OMP_NUM_THREADS=1`; one heavy
job at a time.

## Status
State of 23 December 2026, 05:00 UTC. Phase 1 and the check of its repairs are finished, phase 2 part A is finished. Part B and the final model
have not started: the lead wakes the auditor when their rows stand in the ledgers.

## Completed (do not redo)
Details and evidence in `reports/round4/r4_audit.md`.

- Phase 1: exchange calendar, gold prices and splice; 180 corrupted futures; release rules; independent loop backtest; label, volatility and
  training-mask loops; deflated Sharpe formula; false-positive rates of all tests; panel prices, cash, closing times; protocol review.
- Repairs of findings 1 to 7, the two later guards of `evaluate_panel` (horizon, 90% of the days) and the disaggregated positioning report.
- Phase 2, part A, panel and macro family:
  - leaks: none. Final configurations with everything after a cut replaced by wrong numbers: panel at 30 October 2012 and 15 December 2016, macro at
    five dates from 2009 to 2023, from the raw tables to the scores;
  - discipline: registration first, settings equal to the code, no unrecorded look in scripts or temporary files;
  - numbers: last rows of all 7 gold and 4 panel evaluations reproduced, also one close later; ICs against random and rotated scores;
  - claims: both reports against JSON files and ledgers.

## Findings and decisions
Phase 1: 1 to 7 repaired and verified. Decided by the lead: finding 8 (volatility model chosen on the test period) is stated next to
`equal_weight_vol_forecast`; the duplicate feature `gld_skew_63d` = `vol_skew_63` stays, because it belongs to a registered configuration.

Phase 2 part A: neither family shows skill, and no new evaluation is needed. Small points for the lead or the authors, none affects a result:

- `scripts/r4_panel.py`, `scores`: writes the coefficients of the December 2026 refit before anything is registered. Move `explain(...)` to `test`. The scripts
  of the other families should print nothing learned from the test period before their evaluation either;
- `scripts/r4_macro.py`, `BUGFIX`: set it to `None` after the third run, so that other scores are refused again;
- wording in `r4_panel.md` (sections 2, 4 and 5) and `r4_macro.md` (second check, weaknesses): see "Claims" in the audit report;
- `handoff/opus_macro.md` still describes the second evaluation; the third one counts.

When reading results: neither half of question 3 means anything alone (reversal rules push up the IC, a long position the Sharpe ratio); the IC
test on gold still rejects 6 to 9% instead of 5%; `synthetic=True` and another `reports` folder bypass the record, so search the scripts for them.

## Unfinished, in order
1. Part B, sparse and sequence family, the same four questions:
   - leaks: write `sparse_leaks` and `sequence_leaks` after the pattern of `panel_leaks` and `macro_leaks` in `scripts/r4_audit.py` (`wrong_futures` for the panel,
     `corrupt` for the raw store). Dates used so far: 30 October 2012 and 15 December 2016 (panel); 19 October 2009, 30 October 2012, 20 November 2013,
     5 December 2018, 22 March 2023 (macro); the authors used 30 June 2015 and 23 December 2019. Networks: early stopping, seeds and input scaling;
   - discipline: times in `prereg.csv` against `ledger.csv` and `panel_ledger.csv`; settings against the code; scripts and temporary files;
   - numbers: `python scripts/r4_audit.py --only ledger,panel_ledger --scale 4` covers new rows by itself (needs the saved scores);
   - claims: reports against JSON files.
2. Final model: weights and scaling fixed before the look; `ic_lo_4` and `sharpe_lo_4` in the adoption rule; `n_obs` and number of markets; number of trials in
   the deflated Sharpe ratio; both closes; result without the trend family; what README and ANALYSIS claim.

`r4_audit.md` has 174 of at most 200 lines, so part B and the final model have about 25 lines.

## Files and their state
- `scripts/r4_audit.py`: complete for part A. New checks: `ledger`, `panel_ledger`, `formula_null`, `model_leaks`. The default run takes about 4 minutes, leaves
  out `question_3` and `model_leaks`, and overwrites its parts of the .json with fewer replicates. Rows whose scores are not saved locally are skipped.
- `tests/test_r4_audit.py`: complete for part A, no network.
- `reports/round4/r4_audit.md`, `reports/round4/r4_audit.json` (phase 1 `--scale 8`, question 3 `--scale 2`, ledgers and `formula_null` `--scale 4`): complete for part A.
- All four and this note have changes that are not committed yet (the lead commits).

## Running jobs
None.

## Tests
- `python -m pytest tests/test_r4_audit.py -q`: 32 passed (8 seconds), with the harness as of commit 4a3e3cf.
- Still to run: the whole suite (`python -m pytest -q`), which the audit has not run.

## Depends on and needed by
- Part B needs `reports/cache/r4/scores/` and `panel_scores/` (not in git) and the last rows of both ledgers. The final model needs `final.json`.
- The adoption rule needs the audit's word that there is no leak: none is known in the features, the panel family or the macro family.

## Blockers and open questions
- The sites of BLS and ALFRED cannot be reached from the environment: other late CPI or PPI months may exist, revisions cannot be measured.
- For the lead: keep or drop the trend family's headline role.
