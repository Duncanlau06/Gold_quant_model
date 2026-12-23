# Handoff: PANEL family (`opus_panel`), saved 23 December 2026, 00:15 UTC

## Assignment
One model that learns from about 100 markets at once and is then applied to gold. Its primary configuration is one of the
five equal-weight families of the final model, whatever it scores. Own files only: `gold_quant/r4/models_panel.py`,
`scripts/r4_panel.py`, `tests/test_r4_models_panel.py`, `reports/round4/r4_panel.md`, `reports/round4/r4_panel.json`, this note.
Rules: `reports/round4/PROTOCOL.md`. Tune on development data only, register at most 4 configurations, one look each.

## Status
Design finished, final configuration chosen (the defaults of `models_panel.Config`). **Nothing is registered and nothing has
been evaluated on the test period.** Left: look-ahead check on the real panel, test-period scores, registration, one evaluation, report.

## Completed (do not redo)
- Model code with tests. Features, linear model, boosted trees, walk-forward, market-by-market `to_score`.
- Tuning: 22 distinct designs, plus 2 re-runs of the chosen one after a bug fix (24 logged configurations, 35 fitted score sets).
- The final development table (11 variants, final code) is in `r4_panel.json` under `development`; see Running jobs.

## Findings and decisions (development period only, 91 non-precious markets, 21 days, 1990-01-02 to 2008-11-28)
| score | mean IC [95%] | markets > 0 | timing Sharpe | Sharpe, daily returns cut at 4 sd |
|---|---|---|---|---|
| formula as it is (the lead's bar) | 0.073 [0.025, 0.119] | 77% | 1.89 | 2.06 |
| formula through `to_score` (the fair bar) | 0.087 [0.040, 0.131] | 77% | 1.27 | 1.26 |
| **final: average** | 0.091 [0.044, 0.138] | 84% | 1.20 | 1.43 |
| final: linear | 0.090 [0.044, 0.138] | 84% | 1.06 | 1.26 |
| final: trees | 0.086 [0.041, 0.131] | 80% | 1.29 | 1.48 |

- IC by period 1990-94 / 95-99 / 2000-04 / 05-08: average 0.056 / 0.027 / 0.068 / 0.067, formula 0.042 / 0.027 / 0.039 / 0.037.
- IC by class equity / fx / bond / commodity: average 0.104 / 0.117 / 0.042 / 0.046, formula 0.096 / 0.128 / 0.041 / 0.014.
- What fitting adds (IC of the score after removing its projection on the formula): average +0.027 [-0.005, 0.057], linear +0.040
  [0.005, 0.077], trees +0.016 [-0.015, 0.046]. **A small gain that is not clearly different from zero. Do not oversell it.**
- The 1.89 is not mostly timing: holding every market at its past average formula value (no timing, IC -0.104) already has a
  timing Sharpe of 1.15 [0.72, 1.67]. Compare fitted models with 1.27.
- Fitted variants of the final design lie between 0.083 and 0.091. Two seeds gave 0.090 / 0.089 and Sharpe 1.20 / 1.16: smaller gaps are noise.
- FX Sharpe hangs on a few days when a peg broke (MXN 1994, THB and KRW 1997, BRL 1999); that is why the cut version is shown.
- Decisions: (1) what a class shares and what sets one market apart get separate coefficients (one shared coefficient: 0.073);
  (2) generalised least squares with within-class correlation (bonds 0.65, equity 0.55, fx 0.25) and a design effect;
  (3) averages removed per market, otherwise permanent drifts pass for skill; (4) prior widths per group from the marginal
  likelihood: real deviations only in fx, bonds and commodities, none in equities or metals; (5) no class or context inputs in the
  trees (dollar, VIX, bonds, equities): worse in all three designs; (6) training rows lose half their weight every 10 years:
  neutral here, chosen because the test lasts 18 years; (7) larger trees do not help.
- **Seasonality was removed.** The slope of same-calendar-month returns was 0.40 (t 6.3) in livestock, 0.24 (t 3.3) in energy and
  0.09 (t 2.6) in grains, about 0 in equities and bonds, -0.04 in fx, -0.14 in metals. The large moves fall on contract rolls (HOGS on the
  15th to 17th, CATTLE on the 1st, CORN on the 15th). In unadjusted futures this is not a return anyone earns.
- Bugs found and fixed: a market entered its class average only if it later reached a year of history (look-ahead, tiny effect); the
  formula used the wrong prior width for group deviations.

## Unfinished, in order (from the repository root, `OMP_NUM_THREADS=1`, one at a time; times assume a busy machine)
1. `tail data/r4/panel_model/dev_final.log`: finished if it ends with a table. If not: `python scripts/r4_panel.py dev` (20 min).
2. `python -m pytest -q tests/test_r4_models_panel.py` (10 s).
3. `python scripts/r4_panel.py check` (about 10 to 15 min): look-ahead check on the real panel, cuts 2015-06-30 and 8 business days after
   the refit of 2019-12-11. If it fails, fix the cause and repeat step 1 before going on.
4. `python scripts/r4_panel.py scores` (about 6 to 8 min): saves gold and panel scores. Expect 4,539 gold days, 0 missing.
5. `python scripts/r4_panel.py register` (seconds, once, cannot be undone).
6. `python scripts/r4_panel.py test` (about 1 min): the only look at the test period.
7. Write `reports/round4/r4_panel.md` (at most 150 lines) from this note and `r4_panel.json`; report every configuration.

## Files and their state
- `gold_quant/r4/models_panel.py`: complete, runs.
- `tests/test_r4_models_panel.py`: complete, 9 tests pass.
- `scripts/r4_panel.py`: `dev` works. **`check`, `scores`, `register` and `test` are written but have never been run.**
- `reports/round4/r4_panel.json`: `development` (from `dev`) and `design_log` (every variant tried while designing). No test results.
- `reports/round4/r4_panel.md`: not started.
- `data/r4/panel_model/` (not in git): log and caches. Nothing there is needed; `dev` rebuilds it.

## Running jobs
`OMP_NUM_THREADS=1 python scripts/r4_panel.py dev`, started 22 December 23:57 UTC, 6 of 11 variants done at 00:10 UTC, log
`data/r4/panel_model/dev_final.log`. It writes `r4_panel.json` itself after every variant. Losing it costs only the last ablation rows.

## Configurations planned for registration (texts and settings are in `register()`; horizon 21, all with the `Config` defaults)
1. `pooled_average` (**primary**): average of the linear model and the trees, each in units of its own spread.
2. `momentum_formula`: the unfitted 3, 6 and 12-month formula through the same standardisation; the gap to it is what fitting adds.
3. `pooled_linear` and 4. `pooled_trees`: the two components.
Main settings: own-history features (22 plus the formula), yearly refits (261 weekdays) from 2008-12-04, half-life 10 years, every 5th day, prior mean 0.05 and
sd 0.03 on the formula, 10 bags of 150 trees, depth 3, rate 0.03, seed 0. No development result is still open: the choice is made.
Only a failed look-ahead check may change it.

## Tests
- Run: 9 of 9 pass in 6 s (look-ahead, planted momentum found, noise not, planted reversal overrules the prior, algebra, pegs and holes).
  Four leaks put back on purpose were all caught. Real panel cut at 2007-02-28 and 2008-03-31: passed with a reduced model (1 bag, 30 trees).
- Still to run: step 3 with the full configuration, and the whole test suite.

## Depends on and needed by
- Needs `data/r4/panel.pkl` (rebuild: see `data_panel.md`; a new download can move numbers slightly), `core.py`, `harness.py`, `ensemble.py`.
- `scripts/r4_final.py` needs the primary row in `prereg.csv` and `reports/cache/r4/scores/opus_panel__pooled_average.csv`. The audit needs
  `reports/cache/r4/panel_scores/`. Both folders are not in git: rerun step 4 if they are lost. Question 3 needs step 6.

## Blockers and open questions
No blockers. For the lead:
- `evaluate_panel` does not centre scores, so its timing Sharpe rewards a permanent tilt when a raw formula is passed in.
- `r4_final.py` feeds the trend family in uncentred, although section 4 of the protocol defines a score as relative to its usual level.
- Any other model with calendar features will show false skill on the commodity futures of the panel test (see seasonality).
- In a look-ahead check on panel scores, file late-closing markets under the day they are known (`models_panel.when_known`).
