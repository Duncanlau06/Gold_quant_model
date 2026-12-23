# Handoff: opus_sparse (sparse-encoder family)

## Assignment
Own the sparse-autoencoder (SAE) family of the final model: learn features from unlabelled market data, feed them to a
regularised head, test fairly whether sparsity helps, register at most 4 configurations (exactly one primary), then
evaluate each once. Rules: `reports/round4/PROTOCOL.md`. Files I may edit: `gold_quant/r4/sparse.py`,
`gold_quant/r4/models_sparse.py`, `scripts/r4_sparse.py`, `tests/test_r4_models_sparse.py`, `reports/round4/r4_sparse.{md,json}`,
`reports/round4/r4_sparse_latents.json`, this note.

## Status
Development about 80% done. **Nothing registered, nothing evaluated on the test period.**

## Completed (do not redo)
- `sparse.py`: TopK SAE, untrained dictionary (random or exemplar), PCA, raw inputs, shared-views wrapper, diagnostics. On a planted
  dictionary: cosine 1.000 (untrained 0.42), deterministic.
- `models_sparse.py`: inputs, sample table, ridge head (checked against brute force to 1e-15), walk-forward, encoder cache.
- 23 development runs plus 4 reruns of "split" (see Running jobs). Numbers: `reports/round4/r4_sparse.json`.

## Findings and decisions (development period only: 1990-01-02 to 2008-11-28, 91 non-precious markets, 21 days)
| run | IC | timing Sharpe |
|---|---|---|
| trend formula (the bar) | +0.073 | 1.89 |
| same formula centred on its own past mean | +0.088 | 1.18 |
| A chart: raw / PCA 8 / PCA 24 | +0.098 / +0.096 / +0.098 | 1.14 / 1.21 / 1.13 |
| A chart: untrained / exemplar / **SAE 128, k 8** | +0.099 / +0.097 / **+0.096** | 1.14 / 0.99 / **1.05** |
| B themes: raw / PCA 8 / untrained / **SAE 64, k 8** | +0.068 / +0.078 / +0.075 / **+0.061** | 0.66 / 0.82 / 0.53 / **0.45** |
| A + B(world): raw / PCA 8 / untrained / **SAE** | +0.118 / +0.104 / +0.109 / **+0.106** | 1.33 / 1.31 / 1.17 / **1.17** |

- The bar's Sharpe of 1.89 is mostly a slow tilt to markets that drift up (bond funds). Scores here are centred, so 1.18 is the fair bar.
- Sparse against dense: no gain. A: SAE minus raw -0.0015 [-0.006, +0.003]. B themes: SAE minus PCA 8 -0.017 [-0.038, +0.005].
  Adding B helps the SAE: A + B minus A +0.010 [+0.002, +0.018], p = 0.007.
- SAE codes reconstruct *new* data better than PCA with equally many active parts (chart, next year: 0.85 against 0.59).
- First B ("world") memorised episodes: 81-90% explained in training, negative the next year. "Themes" (one dictionary shared by
  1-week, 1-month and 3-month cross-sections) fixes that: 55-71% the next year.
- "Split" (each market's return = theme part + own part, 6 pooled coefficients), encoder trained on the head's own rows: best
  in-window fit (0.0128) but worst result (SAE +0.065, PCA 8 +0.081, untrained +0.083). My reading, not proven: the encoder splits rows
  it has seen too neatly. The rerun encodes each year with encoders trained on earlier years only.
- Peers' average moves and partly pooled heads (0.7) did not help.

## Unfinished, in order
Prefix every command with `OMP_NUM_THREADS=1`; one heavy process at a time.
1. Read the real-time split rerun (`data/r4/sparse/dev_log.jsonl`, last 4 lines). If `data/` was lost, rerun (about 6 min):
   `python scripts/r4_sparse.py dev "split sae" "split pca8" "split random" "split raw"`
2. Choose B: themes or split. Add combined variants (chart + B; sae, pca8, random) to `VARIANTS` and run them (5-10 min each for sae).
3. Finish and run the tests, then prefix invariance on real data with the final configuration, cutoff 2015-06-30 (not written yet).
4. Write the `register`, `test` and `latents` commands of the script (not written yet). Register; evaluate each configuration once with
   `harness.evaluate_gold` and `harness.evaluate_panel` (horizon 21). Save gold scores with `harness.save_score` and panel scores to
   `reports/cache/r4/panel_scores/opus_sparse__<name>.pkl`. Expect 20-35 min for the SAE walk-forward, 19 yearly refits.
5. Name about 10 latents per encoder in `r4_sparse_latents.json`; write `r4_sparse.md` (at most 150 lines).

## Files and their state
- `gold_quant/r4/sparse.py`: complete. `gold_quant/r4/models_sparse.py`: runs; the split branch is new and has only been used by the rerun.
- `scripts/r4_sparse.py`: `dev` and `compare` work; `register`, `test`, `latents` missing.
- `tests/test_r4_models_sparse.py`: written, **never run**; may need fixes (it predates the last changes to `models_sparse.py`).
- `reports/round4/r4_sparse.json`: development numbers only. `r4_sparse.md`, `r4_sparse_latents.json`: do not exist.
- "world" runs were made before the module was reorganised: a rerun may differ slightly. Early split pickles are overwritten by the rerun.

## Running jobs
`python scripts/r4_sparse.py dev "split sae" "split pca8" "split random" "split raw"`; log in the session's scratch directory; results go to
`data/r4/sparse/dev_log.jsonl` and `data/r4/sparse/dev/<name>.pkl` (ignored by git). Encoders are cached in `data/r4/sparse/enc/`.

## Configurations planned for registration (names free to change, horizon 21, yearly refits)
1. Primary: chart SAE (128 latents, 8 active, 1500 steps, one pooled head) + B with SAE (64 latents, 8 active, 1000 steps); 5 seeds
   averaged; forecasts added in return units, then `to_score`. B = themes (group heads) or split (pooled head): step 2 decides.
2. Dense counterpart: the same with 8 principal components in both branches.
3. The same with the untrained dictionary: does learning the directions matter?
4. Chart SAE alone: does the world branch matter?

## Tests
Run: planted dictionary, determinism, head against brute force, peer and closing-time checks by hand (all passed, as one-off checks).
Still to run: `python -m pytest tests/test_r4_models_sparse.py -q` (must take under 40 s), prefix invariance on real data.

## Depends on and needed by
Needs `core.py`, `harness.py`, `panel.py` and `data/r4/panel.pkl` (rebuilt by `load_panel(refresh=True)`, needs network). The final
ensemble needs my primary gold score; the audit needs my panel scores.

## Blockers and open questions
- None blocking. Expect the honest answer to be "sparse is no better than dense"; the primary enters the ensemble regardless.
- Count of variants so far: 27 runs including the reruns (planned: about 20). Report the final number.
