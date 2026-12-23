# Handoff: sequence family (finished 23 December 2026, 05:30 UTC)

**Everything is done; nothing is left to run.** Both configurations are registered, trained, checked for look-ahead and evaluated once.
Primary `lstm_ensemble`: gold Sharpe 0.56 against 0.53 neutral (p = .42), IC +.086 [-.027, +.196]; 80 other markets: IC -.026
[-.058, +.010], timing Sharpe -0.03 [-0.48, +0.41]: no skill. Details: `reports/round4/r4_sequence.md`. The scores for the final model are
in `reports/cache/r4/scores/`, those for the audit in `reports/cache/r4/panel_scores/`. Do not evaluate again with other scores.

## Assignment
Own the SEQUENCE family of round 4: a small recurrent network trained on about 100 markets at once, directly on the Sharpe
ratio of its own positions, then applied to gold. Its primary configuration is one of the five equal-weight families of the
final model, whatever it scores. Rules: `reports/round4/PROTOCOL.md`. Agent name in all harness calls: `opus_sequence`.

## Status
Finished: development, registration, training, look-ahead check, evaluation, report.

## Completed (do not redo)
- `gold_quant/r4/models_sequence.py`: inputs, samples, network, training, walk-forward with checkpoints, scores.
- `tests/test_r4_models_sequence.py`: 11 tests pass (17 to 26 s).
- `scripts/r4_sequence.py`: stages `dev`, `candidate`, `register`, `train`, `check`, `evaluate`.
- 11 development variants, each 7 two-yearly refits from 1995; results in `r4_sequence.json`, key `development`.
- Literature found by search (abstract or record only): Lim, Zohren, Roberts 2019 (arXiv 1904.04912, deep momentum networks);
  Wood, Roberts, Zohren 2022 (arXiv 2105.13727); Moskowitz, Ooi, Pedersen 2012 (JFE 104, 228-250). The Baz et al. 2015 paper on
  moving-average signals was NOT found directly, only described in other papers: do not cite it as read.

## Findings and decisions (development period only)
Out-of-sample 1995-01 to 2008-11, 91 non-precious markets, average of 3 seeds, 21-day IC, timing Sharpe before costs:

| variant | IC [95%] | Sharpe | Sharpe 95-01 / 02-08 | single seeds (Sharpe) |
|---|---|---|---|---|
| trend formula, raw | .068 [.016, .120] | 1.96 | 2.40 / 1.52 | - |
| trend formula, standardised like the models | .078 [.028, .131] | 1.22 | 1.34 / 1.16 | - |
| linear, book loss | .078 [.028, .128] | 1.32 | 1.28 / 1.35 | 1.32 1.30 1.28 |
| mlp (no memory) | .073 [.027, .117] | 1.54 | 1.49 / 1.56 | 1.47 1.35 1.44 |
| lstm, book loss, 1-day holding | .052 [.017, .087] | 1.75 | 2.18 / 1.37 | 1.65 1.27 1.57 |
| lstm_mirror | .057 [.022, .087] | 1.67 | 1.93 / 1.41 | 1.60 1.63 1.26 |
| lstm_hold5 | .064 [.028, .098] | 1.58 | 1.65 / 1.48 | 1.45 1.28 0.76 |
| lstm_hold21 | .077 [.034, .116] | 1.06 | 0.98 / 1.13 | 1.07 0.93 0.72 |
| lstm_with_drift | .063 [.023, .099] | 1.65 | 2.04 / 1.27 | 1.61 1.39 0.57 |
| lstm_class_inputs | .062 [.028, .094] | 1.43 | 2.10 / 1.18 | 1.32 1.10 1.70 |
| lstm_pooled_loss | .069 [.029, .108] | 2.07 | 2.12 / 1.94 | 1.94 1.49 2.02 |
| ensemble_linear (6 seeds, pooled, mirrored, 1 and 5 days) | .074 [.024, .125] | 1.26 | 1.28 / 1.26 | 1.19 to 1.29 |

- **The bar is mostly a permanent long tilt.** The raw trend score is not centred. Centred like every fitted score, its timing
  Sharpe is 1.22, not 1.96 (1.89 from 1990). Compare networks with 1.22 and with the linear model. Tell the lead.
- The network beats linear and trend on timing Sharpe, not on 21-day IC. Its gain sits in equity indices (1.52 against 0.82 for
  linear) and energy, not in stale fund prices or managed currencies, and it fades: book Sharpe on liquid markets when the
  return of day t+k is earned, k = 2, 3, 4, 6, 11, 21: lstm 1.58 1.24 1.14 1.19 0.84 0.58; linear 1.03 0.92 0.97 0.90 0.94 0.53.
  Whether that carries over to gold is the main doubt. Grains are worse than linear.
- Seeds matter as much as the design (single seeds 0.57 to 2.02), and averages beat single networks: lstm + mirror + hold5 gives
  1.99, IC .062. Averaged with the standardised trend score: 1.67, IC .081 (trend alone 1.21).
- 9 settings were compared before that by inner validation on data before 1995 (Sharpe after costs, mean of 5 purged folds, best
  epoch shown): linear 1.06, mlp 1.27, lstm16 1.40, lstm16 with learning rate .002 1.32, dropout .5 1.32, weight decay .1 1.37,
  mirrored 1.38, lstm8 1.18, cnn8 1.02 after 3 epochs and 0.7 later (dropped, never run in walk-forward).
- Two bugs found and fixed: windows of the last block before a refit reached past it (no label leak, but it changed results with
  later data), and batches with one active date gave a NaN loss.
- Cost of one network: 0.9 s per epoch at the 2008 refit, 1.3 s at 2025, about 20 epochs, plus 2 to 6 s of scoring.

## Unfinished
Nothing. The steps below were run in this order and are listed for anyone who repeats the work.

Always with `OMP_NUM_THREADS=1`, from the repository root, long runs in the background with a log file.
1. `python scripts/r4_sequence.py dev linear ensemble_linear ensemble` until the `ensemble` row is in the json (continues from
   `data/r4/sequence/dev`; 10 to 15 min from nothing).
2. `python scripts/r4_sequence.py candidate`: number of averaged networks, holding periods, costs, market groups (about 3 min).
3. Decide with the rule below, set `FINAL` in the script accordingly, then `python scripts/r4_sequence.py register` (once, final).
4. `python scripts/r4_sequence.py train`: 19 refits x 6 networks, about 50 min, linear about 10 min; restarts from checkpoints.
5. `python scripts/r4_sequence.py check`: look-ahead test on the real panel, cutoff 2015-06-30, needs `train` first, about 5 min.
6. `python scripts/r4_sequence.py evaluate`: one look per configuration. Never repeat it with changed scores.
7. Write `reports/round4/r4_sequence.md` (at most 150 lines) and complete the json; rerun the tests.

## Files and their state
Module, script, tests, `r4_sequence.md` and `r4_sequence.json` are complete. Trained networks (not in git): `data/r4/sequence/dev/` and
`data/r4/sequence/final/`; if lost, `dev` (45 min) and `train` (60 min) recreate them with the same numbers.

## Running jobs
None.

## Registered configurations
- **Primary `lstm_ensemble`** = variant `ensemble`: LSTM with 16 units and a linear path, 63 days of 11 inputs, dropout 0.3, weight
  decay 0.01, learning rate 0.005, pooled class-balanced Sharpe loss after 2 bp, class mean return removed, mirrored markets,
  holding 1 and 5 days, 6 seeds averaged, yearly expanding refits.
- **Secondary `linear_ensemble`** = variant `ensemble_linear`: same inputs, loss, seeds and refits without hidden layer or memory.
- Rule: keep this primary if `ensemble` has a timing Sharpe above 1.32 (linear) and an IC interval above zero. If it is clearly
  worse than `lstm_pooled_loss` (Sharpe below 1.6), register `lstm_pooled_loss` with 6 seeds instead and say so.

## Tests
Run: `python -m pytest tests/test_r4_models_sequence.py -q` (11 passed: prefix invariance for two networks, a planted leak is caught, purge
and label dates, book weights, loss against pandas, planted momentum found, noise not, same seed same numbers, restart from
cache, mirrored network is odd). `check` on the real panel passed (two seeds, cutoff 30 June 2015). Nothing left to run.

## Depends on and needed by
Needs `core.py`, `harness.py`, `panel.py` and `data/r4/panel.pkl` only; no other agent. Needed by `scripts/r4_final.py` (reads
`reports/cache/r4/scores/opus_sequence__<primary>.csv`) and by the audit (`reports/cache/r4/panel_scores/`).

## Blockers and open questions
None.
