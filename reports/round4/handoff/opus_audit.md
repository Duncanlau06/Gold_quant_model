# Handoff: audit of round 4 (red team)

## Assignment
Find what is wrong in round 4 instead of confirming it. Phase 1: data layer, features, harness, protocol. Phase 2 (when the lead asks): the
fitted models and the final claims. The auditor edits only the files listed below and describes bugs; the lead applies the fixes.
Rules: no real signal against test-period returns, random scores only; no git changes; `OMP_NUM_THREADS=1`; one heavy job at a time.

## Status
Phase 1 is finished. State of 23 December 2026, 00:15 UTC. No fix has been applied by the lead yet.
Phase 2 has not started.

## Completed (do not redo)
Details and evidence in `reports/round4/r4_audit.md`. In short: exchange calendar and gold prices; splice; 180 corrupted futures; release
rules (by web search, some months); independent loop backtest (equal to the cent); label, volatility and training-mask loops; deflated
Sharpe formula; false-positive rates of all gold and panel tests; panel prices, cash, managed currencies, closing times; protocol review.

## Findings and decisions
None of these has been applied by the lead. "Before gold" / "before panel" = fix before the next `evaluate_gold` / the first `evaluate_panel` on the
test period. "Macro rows" = the three rows the macro family wrote to `ledger.csv` at 00:06 UTC.

1. **Moderate, before panel.** T-bill interest counts as skill: `gold_quant/r4/harness.py:380, 386`. Macro rows: not affected.
2. **Moderate, before panel.** Panel IC biased for scores made of past prices; bootstrap blocks too short: `harness.py:384, 398` (gold: 210, 212).
   Fix: blocks of `3 * horizon`; question 3 is a yes only if the intervals of the mean IC and of the timing Sharpe ratio are both above zero.
   Macro rows: Sharpe figures unaffected, but `ic_p` is too small. The 0.038 of `expected_signs` is not significant: random scores with
   half-lives of 21 to 126 days exceed an IC of 0.10 to 0.125 in 5% of the cases, and its IC is 0.088.
3. **Moderate, before gold.** Held-back positioning reports are used early: `gold_quant/r4/gold_specific.py:231`. Fix: `return avail.cummax()`
   (tested: 105 of 105 cutoffs pass). `gold_quant/data.py:481` has the same flaw (changing it alters rounds 1-3 slightly).
   Macro rows: affected. 16 COT features on 15 test days (12-27 Nov 2013, 21-23 Mar 2023). Expected effect tiny.
4. **Moderate, before gold.** CPI, PPI and Treasury statement used before publication: `gold_quant/r4/macro.py:97-98, 105-106`. Fix: `ref + months(months=1,
   days=26)` for `mac_cpi` and `mac_deficit`, and in `SHUTDOWN_DELAYS["mac_cpi"]` the rows ("2004-01-01", "2004-01-01", "2004-03-18") and
   ("2004-02-01", "2004-02-01", "2004-04-01"). Tested: no known release is early any more. Macro rows: affected, 6 features on 20 test days;
   the new rule moves about 1,000 test days of those features by up to a week.
   After 3 and 4: rebuild `data/r4/features.pkl` (`store.build_feature_store()`), rerun the models that read it, evaluate again with `bugfix=`.
5. **Moderate, before the 2027 holdout.** Two positioning reports a week since 16 December 2026, windows count rows: `gold_specific.py:238-240, 333-350`.
   Fix in `cot_table`: `df = df[~df.index.to_period("W").duplicated()]`. Macro rows: not affected. Best done together with 3.
6. **Moderate, before panel.** Untradable "skill": leave the 8 mutual funds (`kind == "fund"`) and CNY, INR, TWD, THB, SGD, KRW, DKK out of
   `evaluate_panel` (`harness.py:373-375`); they may stay in training. Macro rows: not affected.
7. **Moderate, before panel.** Panel looks are not guarded: `harness.py:367-371`, `scripts/r4_final.py:115-122`. Fix: score hash and `bugfix` as in `evaluate_gold`,
   use the first row, refuse `precious=True` on the test period, 98.75% intervals for four agents, check `n_assets`. Macro rows: not affected.
8. **Moderate, no rush.** Volatility model selected on the test period: `gold_quant/r4/volatility.py:23`. Fix: say so next to `equal_weight_vol_forecast`.
9. **Minor.** Duplicate feature `gld_skew_63d` = `vol_skew_63`; four `gld_*` features use the archive's close, wrong until February 2005
   (`gold_specific.py:268-281`); signs from papers after 2008; series built with hindsight; live inputs later than the backtest assumes;
   same-close execution; `rotation_test` p = 0 (`harness.py:190`). Macro rows: the duplicate and the post-2008 signs may matter (phase 2).

Code for 1, 2 (blocks) in `evaluate_panel`, tried on a scratch copy (new parameter `rf: pd.Series | None = None`, daily simple T-bill return,
for example `extended_market().rf`):

    cash = None
    if rf is not None and bool(panel.meta.at[a, "funded"]):
        cash = rf.reindex(rf.index.union(close.index)).ffill().reindex(close.index).fillna(0.0)
    t = forward_targets(close, horizon, cash, skip=skip).reindex(s.index)
    daily = np.log(close).diff() if cash is None else np.log(close).diff() - np.log1p(cash)
    one = daily.shift(-(skip + 1)).reindex(s.index) / t["vol"]
    ...
    j = stationary_indices(len(total), max(21, 3 * horizon), rng)

## Unfinished, in order
1. After the lead's fixes: delete the four `xfail` marks in `tests/test_r4_audit.py`; run the tests; run `--only corruption,availability --scale 8` (3 minutes).
2. Phase 2, first things first:
   - unrecorded looks: `grep -n "synthetic=True\|score_metrics(\|TEST_START" scripts/r4_*.py gold_quant/r4/models_*.py`; test-period numbers in `r4_*.json`;
   - did any choice (features, horizon, seeds, primary) depend on test results; are signs of papers after 2008 used (`docs["sign"]`, `expected_signs`);
   - whole models under corrupted futures (`r4_audit.corrupt` on the store or panel, then compare scores up to the cutoff): scalers, encoders, `to_score`;
   - every ledger row again with `r4_audit.loop_backtest`, also with `delay=1`; IC against random scores of the same persistence;
   - final claims: number of trials, adoption rule, result without the trend family.

## Files and their state
- `scripts/r4_audit.py`: complete. Default run about 4 minutes (not yet timed as a whole); it overwrites the .json with fewer replicates.
- `tests/test_r4_audit.py`: complete.
- `reports/round4/r4_audit.md` and `reports/round4/r4_audit.json` (from `--scale 8`): complete.
- All new and not committed. The scratchpad holds nothing that is still needed.

## Running jobs
None. The full run (`OMP_NUM_THREADS=1 python scripts/r4_audit.py --scale 8`, 22 minutes) has ended and wrote the .json.

## Tests
- Run: `python -m pytest tests/test_r4_audit.py -q`: 22 passed, 4 xfailed (findings 3, 3, 4, 5) in 7 seconds.
- Still to run: the same after the fixes, and the whole suite (`python -m pytest -q`), which the audit has not run.

## Depends on and needed by
- Phase 2 needs: fixes 1 to 4, 6 and 7, the rebuilt features, all registered scores, `ledger.csv`, `panel_ledger.csv`, `final.json`.
- The adoption rule needs the audit's word that there is no leak: today findings 3 and 4 are (tiny) leaks.

## Blockers and open questions
- The sites of BLS and ALFRED cannot be reached from the environment: other late CPI or PPI months may exist, revisions cannot be measured.
- For the lead: amend protocol section 8 (question 3) before the first panel test; keep or drop the trend family's headline role.
