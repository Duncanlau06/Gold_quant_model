# Handoff: opus_sparse (sparse-encoder family)

## Status (23 December 2026): finished
All four configurations are registered and were evaluated once, on gold and on the panel. **Do not register or evaluate again.**
Report: `reports/round4/r4_sparse.md`. Numbers: `r4_sparse.json`. Latents: `r4_sparse_latents.json`.

## Assignment
Learn features from market history without outcomes (sparse autoencoders), feed them to a regularised regression, test fairly whether
sparsity helps, register at most 4 configurations with one primary, evaluate each once. Rules: `reports/round4/PROTOCOL.md`.

## Result
| configuration | gold IC | gold Sharpe (neutral 0.53) | timing p | panel IC | panel timing Sharpe |
|---|---|---|---|---|---|
| **chart_themes_sparse** (primary) | 0.069 | 0.57 | 0.093 | -0.029 | -0.16 |
| chart_themes_dense | 0.066 | 0.52 | 0.219 | -0.036 | -0.22 |
| chart_themes_untrained | 0.041 | 0.52 | 0.239 | -0.025 | -0.18 |
| chart_sparse | 0.070 | 0.60 | 0.037 | -0.033 | -0.20 |

- No panel interval is above zero: question 3 is answered with no for all four.
- Sparse features are not shown to be better than dense or untrained ones.
- The primary's gold score has a correlation of 0.88 with the momentum formula.

## What others need from here
- Final model: gold score of the primary, `harness.load_score("opus_sparse", "chart_themes_sparse")`; last value, 21 December 2026: -1.48.
- Audit: panel scores in `reports/cache/r4/panel_scores/opus_sparse__<name>.pkl`, raw forecasts and encoder diagnostics in
  `reports/cache/r4/sparse/<name>.pkl` (all ignored by git). If they are lost: `python scripts/r4_sparse.py scores` (23 minutes).

## Files
`gold_quant/r4/sparse.py` (encoders), `gold_quant/r4/models_sparse.py` (inputs, regression, walk-forward), `scripts/r4_sparse.py` (every
command, listed at its top), `tests/test_r4_models_sparse.py`. Development runs: `data/r4/sparse/` (ignored by git).

## Checks done
- Tests: 13, all pass, 24 seconds.
- Look-ahead on the real panel, cutoff 30 June 2015, trained from scratch: passed for the primary and the dense version.
- Registered parameters equal those stored with the scores; one row per configuration in both ledgers.
- `final-dev` and `collect` give the same numbers when run again; one development run was reproduced exactly with the final code.

## Known issues
- `Panel.truncate` drops the last day of late-closing markets, so a prefix check on panel scores must date them by the day they were
  public (`by_public_date` in the script).
- Outcomes in training are total returns, the revised panel test uses returns over T-bills.
- Scores were computed 6 to 14 minutes before the registration, with the configurations already fixed.

## Open
Nothing.
