# Handoff: audit of round 4 (red team)

## Assignment
Find what is wrong in round 4 instead of confirming it. Phase 1: data layer, features, harness, protocol. Phase 2 (when the lead asks): the
fitted models and the final claims. The auditor edits only the files listed below and describes bugs; the lead applies the fixes.
Rules: no real signal against test-period returns, random scores only; no git changes; `OMP_NUM_THREADS=1`; one heavy job at a time.

## Status
State of 23 December 2026, 04:45 UTC. Phase 1 is finished, the lead has applied findings 1 to 7, and the audit has verified the repairs.
Phase 2 has not started: the lead wakes the auditor when all models are evaluated and the final numbers exist.

## Completed (do not redo)
Details and evidence in `reports/round4/r4_audit.md`. In short: exchange calendar and gold prices; splice; 180 corrupted futures; release
rules (by web search, some months); independent loop backtest (equal to the cent); label, volatility and training-mask loops; deflated
Sharpe formula; false-positive rates of all gold and panel tests; panel prices, cash, managed currencies, closing times; protocol review.
After the repairs: the new `evaluate_panel` against a plain loop; its guard; how often question 3 says yes without skill (0 of 900 random
score matrices, 1 of 192 momentum and reversal rules on made-up panels); 24 + 73 corrupted futures (no leak); release dates; `features.pkl`.

## Findings and decisions
Repaired and verified: 1 (interest), 2 (biased panel IC, short blocks), 3 (positioning backlog), 4 (CPI, PPI, Treasury statement), 5 (two
positioning reports a week), 6 (untradable markets), 7 (panel looks), and of the minor ones the archive's closing price and `rotation_test`.
Decided by the lead: finding 8 (volatility model chosen on the test period) is stated next to `equal_weight_vol_forecast`; the duplicate
feature `gld_skew_63d` = `vol_skew_63` stays, because it belongs to a registered configuration.
Consequence of 3 and 4: the three macro rows of 00:06 UTC are superseded by rows with `bugfix=`.

Open, minor, in the branch `is_test` of `evaluate_panel` (`gold_quant/r4/harness.py`):

- `horizon` and `skip` are not compared with the registration (known scores can be evaluated at another horizon without a new row);
- missing days are not noticed (scores for every second day were accepted). Full scores give `n_obs` = 359,122; the first four rows have 358,900;
- `synthetic=True` and another `reports` folder bypass the record.

When reading results: neither half of question 3 means anything alone (reversal rules push up the IC, a long position the Sharpe ratio); the IC
test on gold still rejects 6 to 9% instead of 5%.

## Unfinished, in order
Phase 2, first things first:
- unrecorded looks: `grep -n "synthetic=True\|score_metrics(\|TEST_START" scripts/r4_*.py gold_quant/r4/models_*.py`; test-period numbers in `r4_*.json`;
- did any choice (features, horizon, seeds, primary) depend on test results; are signs of papers after 2008 used (`docs["sign"]`, `expected_signs`);
- whole models under corrupted futures (`r4_audit.corrupt` on the store or panel, then compare scores up to the cutoff): scalers, encoders, `to_score`;
- every ledger row again with `r4_audit.loop_backtest`, also with `delay=1`; IC against random scores of the same persistence;
- final claims: number of trials, adoption rule, result without the trend family.

## Files and their state
- `scripts/r4_audit.py`: complete; new check `question_3`, and `PanelTest` knows both versions of the panel measure. A default run (about 5
  minutes) overwrites the .json with fewer replicates; `--only` merges.
- `tests/test_r4_audit.py`: complete, no expected failures left, no network.
- `reports/round4/r4_audit.md` (new section "Fixes verified") and `reports/round4/r4_audit.json` (`--scale 8`, question 3 `--scale 2`): complete.
- Committed by the lead at 04:40 UTC on 23 December.

## Running jobs
None.

## Tests
- `python -m pytest tests/test_r4_audit.py tests/test_r4_harness.py -q`: 41 passed.
- Still to run: the whole suite (`python -m pytest -q`), which the audit has not run.

## Depends on and needed by
- Phase 2 needs all registered scores, `ledger.csv`, `panel_ledger.csv` and `final.json`.
- The adoption rule needs the audit's word that there is no leak: none is known in the features today; the models are not yet audited.

## Blockers and open questions
- The sites of BLS and ALFRED cannot be reached from the environment: other late CPI or PPI months may exist, revisions cannot be measured.
- For the lead: keep or drop the trend family's headline role.
