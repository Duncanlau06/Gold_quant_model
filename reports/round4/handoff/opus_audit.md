# Handoff: audit of round 4 (red team)

## Assignment
Find what is wrong in round 4 instead of confirming it. Phase 1: data layer, features, harness, protocol. Phase 2: the registered models, in
part A (panel, macro), part B (sparse, sequence) and the final model. The auditor edits only the files listed below and describes bugs; the lead
applies the fixes. Rules: only registered rows and random scores meet test-period returns; no git changes; `OMP_NUM_THREADS=1`; one heavy job at a time.

## Status
**Finished** on 23 December 2026: both phases, both parts and the final model. Nothing is running. Evidence: `reports/round4/r4_audit.md`.

## Result
- No leak is known in the features, the four fitted families, the volatility forecast or the final model. This is the audit's word for the adoption rule.
- Every ledger row that counts was recomputed from the saved scores with separate code (not the two replaced runs of the macro family), and so was
  `final.json`, from the family scores to the adoption rule.
- The final model fails all three conditions of the adoption rule. The champion stays.
- A bug that hides skill is unlikely: all nine fitted models that learn from many markets find a momentum planted in made-up markets.
- Small skill is not ruled out: the tests find a true gain of 0.2 on gold in four cases of five, and one of 0.1 in two of five.

## Completed (do not redo)
- Phase 1: exchange calendar, gold prices and splice; 180 corrupted futures; release rules; loop backtest; label, volatility and training-mask loops;
  deflated Sharpe formula; false-positive rates of all tests; panel prices, cash, closing times; protocol. Findings 1 to 7 are repaired and verified.
- Phase 2, leaks. Dates used, for whoever adds another: panel 30 October 2012, 15 December 2016; macro 19 October 2009, 30 October 2012, 20 November 2013,
  5 December 2018, 22 March 2023; networks and encoders 5 and 6 December 2012 (training), 15 April 2013 (scores); volatility forecast 30 October 2012, 5 December 2018.
  The authors used 30 June 2015 and 23 December 2019.
- Phase 2, the rest: registration times and settings, scripts and temporary files, ledger rows, claims of the four family reports, final model.

## Findings and decisions
None of them changes a result.

- Decided by the lead: the volatility model was chosen on the test period, and the summary says so; the duplicate feature `gld_skew_63d` = `vol_skew_63` stays.
- Repaired by the lead: what `r4_panel.py scores` stored, `BUGFIX` in `r4_macro.py`, the wording of all four family reports.
- The themes regressions of the sparse family learn from days their encoder has already seen (79% described, 53% on new days). This can cost skill. It must not be
  repaired and tested again on these 18 years.
- The five leave-one-out runs of the final model are not in the ledger. They must not be used to drop a family.

When reading results: neither half of question 3 means anything alone (reversal rules push up the IC, a long position the Sharpe ratio); the IC test on gold
rejects 6 to 9% instead of 5%; `synthetic=True` and another `reports` folder bypass the record, so search the scripts for them.

## Files and their state
- `scripts/r4_audit.py`: complete. The default run takes about 4 minutes and overwrites its parts of the .json with fewer replicates. Only on request:
  `question_3`, `model_leaks` (panel, macro), `network_leaks`, `network_days` (sequence, sparse) and `planted`, together about 25 minutes.
- `tests/test_r4_audit.py`: complete, no network.
- `reports/round4/r4_audit.md` and `r4_audit.json` (phase 1 `--scale 8`, question 3 `--scale 2`, ledgers and `formula_null` `--scale 4`, the rest 1): complete.
- The model checks need the saved scores and networks (`reports/cache/r4/`, `data/r4/`, not in git). Without them they are skipped or fail.

## Tests
- `python -m pytest tests/test_r4_audit.py -q`: 37 passed (9 seconds)
- The whole suite is run by the lead.

## If new data or models come
1. A new download changes the scores: compare `scripts/r4_fingerprint.py` first, and do not evaluate a registered model again without a stated reason.
2. A new model: `python scripts/r4_audit.py --only ledger,panel_ledger --scale 4` covers its rows by itself. Its leak test follows the pattern of `panel_leaks`
   (`wrong_futures` for the panel, `corrupt` for the raw store), at a date nobody has used.
3. The data from 2027 on are untouched. Use them once.

## Not checked, open questions
- The sites of BLS and ALFRED cannot be reached from the environment: other late CPI or PPI months may exist, and the effect of revisions is unknown.
- Hindsight in the choice of methods and of markets that still exist today cannot be tested with these data.
