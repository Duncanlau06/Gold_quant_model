# r3_nn: small neural nets for the GLD-beats-cash label

## Pre-registration (written before any NN result was seen)

**Hypothesis.** Small, strongly regularised neural nets (MLP on the 27 standard features; LSTM / 1-D CNN on the last 40 days of
5 daily channels: GLD return, |GLD return|, DXY return, real-yield change, VIX log change) can extract non-linear structure that the
logit/XGBoost cannot, giving out-of-sample AUC > 0.5 for "GLD beats cash over 10 days".

**Success criterion (all required, for the 3-seed-mean NN ensemble `nn_ensemble`):** (a) block-bootstrap 95% AUC CI lower bound > 0.50;
(b) paired AUC diff vs baseline logit has CI excluding 0 on the positive side; (c) Sharpe minus buy & hold CI excludes 0 on the positive side.
Anything less = null. My prior: null (~85%).

**Configs (fixed before running; 5 NN + 1 ensemble = 6 trials; the DSR trial count is 6):** mlp16 (1x16, dropout .3, AdamW wd 1e-2);
mlp32x16 (2 layers, same regularisation); lstm8 (hidden 8, L=40); cnn8 (2 conv layers, 8 ch, L=40);
gkx_mlp8 (literature-inspired variant added after the literature review, pre-registered before results: 1x8, batch-norm, L1 1e-3, no dropout).
Early stopping on the last 20% of the purged training window (10-day gap), max 30 epochs, patience 5, lr 2e-3; 3 seeds averaged; scalers fit in-fold.
Refit every 63 days (not 21) for compute; the baseline logit is re-run with the same 63-day refit so comparisons are like-for-like.

## Setup
Same purged walk-forward (min_train 756, horizon 10, embargo 1), next-close execution, 2 bp costs, T-bill cash; OOS 2008-12-04 to 2026-12-16; no data from 2027+.
Refit every 63 days (not 21) for compute; 3 seeds averaged. Install note: `pip install torch` (default index; the CPU-wheel host was blocked) gave torch 2.15.0; requirements.txt untouched.
Code: `gold_quant/r3_nn.py`, `scripts/r3_nn.py`; numbers in `r3_nn.json`, `r3_nn_table.md`. Trials counted: 5 NN configs + 1 ensemble = 6 (nothing else was run apart from a one-fold smoke test of speed, with no OOS evaluation).

## Results
| model | AUC | 95% CI | AUC diff vs logit [CI] | log-loss skill | CAGR | Sharpe | max DD | exposure | Sharpe - B&H [CI] | deflated Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|
| mlp16 | 0.494 | 0.452 to 0.532 | +0.004 [-0.034, +0.036] | -0.006 | 6.7% | 0.40 | -45.2% | 87% | -0.08 [-0.27, +0.09] | 0.92 |
| mlp32x16 | 0.474 | 0.436 to 0.508 | -0.016 [-0.048, +0.012] | -0.008 | 6.8% | 0.40 | -45.6% | 96% | -0.08 [-0.23, +0.03] | 0.92 |
| lstm8 | 0.479 | 0.437 to 0.514 | -0.011 [-0.047, +0.020] | -0.003 | 8.9% | 0.50 | -45.6% | 100% | +0.01 [-0.00, +0.04] | 0.96 |
| cnn8 | 0.492 | 0.451 to 0.531 | +0.002 [-0.033, +0.031] | -0.003 | 9.1% | 0.51 | -42.6% | 98% | +0.03 [-0.04, +0.12] | 0.97 |
| gkx_mlp8 | 0.513 | 0.474 to 0.549 | +0.024 [-0.012, +0.054] | -0.004 | 6.2% | 0.37 | -47.6% | 92% | -0.12 [-0.28, +0.03] | 0.89 |
| nn_ensemble | 0.495 | 0.453 to 0.534 | +0.006 [-0.023, +0.027] | -0.003 | 7.3% | 0.42 | -45.1% | 97% | -0.06 [-0.16, +0.03] | 0.93 |
| logit_baseline | 0.490 | 0.452 to 0.531 | - | -0.006 | 7.6% | 0.46 | -45.9% | 87% | -0.03 [-0.19, +0.13] | 0.95 |
| buy_and_hold | - | - | - | - | 8.6% | 0.48 | -45.6% | 100% | - | - |
## Verdict: null
No criterion met. nn_ensemble AUC 0.495 (CI 0.453-0.534), paired diff vs logit +0.006 [-0.023, +0.027], Sharpe 0.42 vs B&H 0.48 (diff -0.06, CI includes 0). Best single AUC (gkx_mlp8, 0.513) has a CI straddling 0.5 and is one of 5 tried, so is consistent with luck; its Sharpe is the worst (0.37). LSTM/CNN backtests look ok (Sharpe 0.50/0.51) only because they are ~100% long, i.e. they replicate buy & hold (diff +0.01/+0.03, CIs include 0). No log-loss skill > 0 for any net. Deflated Sharpe values (0.89-0.97) are close to those of buy & hold-like exposure, not evidence of skill.
Caveats: tiny nets only, 3 seeds, 63-day refit; larger/longer-trained nets might differ but with this signal-to-noise there is no reason to expect it.

## Literature (found via web search; only abstract-level information read, papers not read in full)
- Gu, Kelly, Xiu (2020), "Empirical Asset Pricing via Machine Learning", Review of Financial Studies 33(5):2223-2273. https://www.nber.org/papers/w25398 , https://papers.ssrn.com/abstract=3159577 . Took: shallow nets, ensembling across seeds, early stopping, L1/batch-norm -> `gkx_mlp8`. Differs: they predict stock returns in a ~30k-stock cross-section (huge sample) and report an S&P500 NN timing Sharpe 0.77 vs 0.51 B&H; I have a single asset with ~5,300 overlapping daily labels (effective n ~ 500) and find no skill.
- Gold LSTM papers, e.g. "Gold Price Prediction Using LSTM and MLP with Gray Wolf Optimizer", arXiv:2512.22606 https://arxiv.org/abs/2512.22606 ; "Gold price prediction by a CNN-Bi-LSTM model along with automatic parameter tuning", PLoS ONE (PMC10919698) https://pmc.ncbi.nlm.nih.gov/articles/PMC10919698 . Took: motivation for LSTM/CNN configs. Differs: they forecast price levels (MAE), where a lagged price is almost a perfect predictor; they do not test direction against cash, costs or purged OOS (from the abstracts; I did not verify split details).
- "How do standard time series forecasting benchmarks translate to finance?" (title of the PDF; abstract page: "Deep Learning for Financial Time Series: A Large-Scale Benchmark of Risk-Adjusted Performance"), arXiv:2603.01820 https://arxiv.org/abs/2603.01820 . Took: justification for keeping nets tiny and benchmarking against a simple linear baseline; reports generic deep models underperforming AR(1) on futures. Consistent with my null.
- "Forecasting Market Prices using DL with Data Augmentation and Meta-learning: ARIMA still wins!", arXiv:2110.10233 https://arxiv.org/abs/2110.10233 . Took: same cautionary evidence for deep nets vs simple baselines.
