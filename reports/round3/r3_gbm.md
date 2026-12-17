# r3_gbm: LightGBM and CatBoost vs logit/XGBoost

## Pre-registration
Written down as fixed hyperparameters in `gold_quant/r3_gbm.py` before the first run. This text file was written after the runs, so the pre-registration here is a transcription of those config choices.
- **Hypothesis:** strongly regularised LightGBM (shallow, large leaves, extra_trees, monotone constraints) or CatBoost (ordered boosting, which reduces prediction shift) beats the baseline logit's OOS AUC on "GLD beats cash over 10 days".
- **Success criterion:** paired AUC difference vs logit with a 95% block-bootstrap CI excluding 0 (> 0), AND Sharpe above buy & hold with a CI excluding 0. Anything less is a null result.
- **Main configs (5), fixed a priori:**
  - `lgb_base`: 4 leaves, depth 2, min_child 200, lr 0.02, 100 trees, l2 20, 0.7/0.7 sampling.
  - `lgb_extra`: extra_trees, 6 leaves, depth 3, min_child 300, 150 trees.
  - `lgb_mono`: `lgb_base` plus monotone constraints. Real yield, real-yield change, DXY return and DXY distance from MA200 are negative. GLD 63d and 252d momentum, distance from MA200 and breakeven change are positive.
  - `cat_ordered`: depth 3, 150 iterations, lr 0.03, l2 30, rsm 0.7, Ordered boosting.
  - `cat_plain`: the same with Plain boosting.
- **Literature-inspired variants, added after the main run was launched, with the main configs untouched:**
  - `lgb_stumps`: depth 1, 200 trees, min_child 300.
  - `cat_depth2`: Ordered boosting, depth 2.
  - Both come from Gu-Kelly-Xiu's finding that shallow trees and heavy shrinkage work best.
- **Trial count:** 7 configs + 1 ensemble (`lgb_base` + `cat_ordered`) = 8 GBM trials, plus the logit and xgb baselines. The deflated Sharpe in the main run uses 8 trials (logit, xgb, 5 configs, ensemble). The `_lit` run uses 4.
- **Setup:** identical to the baseline: purged walk-forward, monthly refit, expanding window, horizon 10, embargo 1, 2 bp costs, next-close execution, T-bill cash, threshold 0.5, 27 features, 216 refits. OOS 2008-12-05 to 2026-12-16. All models are scored on the same days. No data from 2027+ was used. Single-threaded.

## Results (AUC, block-bootstrap 95% CI, paired AUC difference vs logit)
| model | AUC | CI | ΔAUC vs logit [CI] | log-loss skill | IC |
|---|---|---|---|---|---|
| logit | 0.486 | 0.447-0.527 | - | -0.006 | -0.023 |
| xgb | 0.479 | 0.439-0.522 | -0.007 [-0.040,+0.026] | -0.012 | -0.033 |
| lgb_base | 0.489 | 0.447-0.530 | +0.003 [-0.030,+0.033] | -0.013 | -0.020 |
| lgb_extra | 0.492 | 0.450-0.535 | +0.006 [-0.026,+0.037] | -0.008 | -0.008 |
| lgb_mono | 0.495 | 0.451-0.535 | +0.009 [-0.027,+0.043] | -0.010 | -0.005 |
| cat_ordered | 0.467 | 0.429-0.509 | -0.019 [-0.053,+0.018] | -0.035 | -0.060 |
| cat_plain | 0.482 | 0.443-0.524 | -0.004 [-0.041,+0.031] | -0.031 | -0.032 |
| lgb+cat ens | 0.475 | 0.435-0.515 | -0.011 [-0.043,+0.023] | -0.022 | -0.045 |
| lgb_stumps (lit) | 0.484 | 0.443-0.524 | -0.002 [-0.035,+0.032] | -0.015 | -0.025 |
| cat_depth2 (lit) | 0.477 | 0.437-0.519 | -0.009 [-0.043,+0.026] | -0.023 | -0.040 |

## Backtest (2 bp costs)
| model | CAGR | Sharpe | max DD | exposure | turnover/yr | ΔSharpe vs B&H [95% CI] | p (not better) | deflated Sharpe |
|---|---|---|---|---|---|---|---|---|
| logit | 8.4% | 0.50 | -45% | 89% | 6.7 | +0.01 [-0.15,+0.18] | 0.44 | 0.95 |
| xgb | 6.6% | 0.39 | -51% | 80% | 8.9 | -0.09 [-0.28,+0.10] | 0.84 | 0.88 |
| lgb_base | 6.0% | 0.36 | -53% | 78% | 10.9 | -0.13 [-0.32,+0.07] | 0.90 | 0.85 |
| lgb_extra | 7.5% | 0.44 | -48% | 84% | 8.3 | -0.05 [-0.20,+0.11] | 0.72 | 0.91 |
| lgb_mono | 8.0% | 0.48 | -48% | 79% | 7.9 | -0.01 [-0.18,+0.17] | 0.56 | 0.94 |
| cat_ordered | 5.1% | 0.32 | -44% | 67% | 19.5 | -0.17 [-0.47,+0.13] | 0.86 | 0.81 |
| cat_plain | 5.3% | 0.34 | -47% | 68% | 19.6 | -0.15 [-0.41,+0.14] | 0.85 | 0.83 |
| lgb+cat ens | 4.7% | 0.29 | -47% | 73% | 14.4 | -0.20 [-0.43,+0.04] | 0.95 | 0.77 |
| lgb_stumps (lit) | 6.6% | 0.39 | -54% | 79% | 9.9 | -0.09 [-0.27,+0.09] | 0.85 | 0.90 |
| cat_depth2 (lit) | 5.0% | 0.31 | -49% | 73% | 15.7 | -0.18 [-0.42,+0.08] | 0.92 | 0.83 |
| buy & hold | 8.6% | 0.48 | -46% | 100% | 0 | - | - | - |

The `lgb_stumps` and `cat_depth2` deflated Sharpe values come from the separate `_lit` run, which has a smaller trial set (4), so they are not strictly comparable with the others.

## Verdict
**Null result.** No config meets the success criterion. All AUCs are at or below 0.5, with CIs spanning 0.43-0.53. The paired AUC differences vs logit are all within ±0.02 and all CIs include 0. The best AUC (`lgb_mono`, 0.495) is still below 0.5, and picking the best of 8 would be selection bias anyway. No variant beats buy & hold, and all have negative Sharpe differences except the logit. CatBoost, including ordered boosting, is worse than logit. Its probabilities are noisy, so turnover is about 20/yr and costs eat the return. Monotone constraints and extra_trees help LightGBM slightly relative to its unconstrained version. That is consistent with regularisation reducing noise, not with any real signal.

## Literature
- Gu, Kelly & Xiu (2020), "Empirical Asset Pricing via Machine Learning", Review of Financial Studies 33(5), 2223-2273. https://www.nber.org/papers/w25398, https://papers.ssrn.com/abstract=3306110. Took the finding that trees do best when shallow and heavily shrunk, which gave the `lgb_stumps` and `cat_depth2` variants. They report large gains from trees and neural nets, but on a cross-section of about 30,000 stocks with a monthly horizon and R² measures. The effect needs a very wide panel. We forecast one asset, with an effective sample of about 500 independent 10-day windows, which is the likely reason we see nothing.
- Prokhorenkova et al. (2018), "CatBoost: unbiased boosting with categorical features", NeurIPS 2018 (arXiv:1706.09516). https://arxiv.org/abs/1706.09516. Took ordered boosting as a remedy for target leakage and prediction shift. It fixes a bias inside training, not the lack of signal. It gave no AUC improvement here (0.467 ordered vs 0.482 plain).
- Gold literature: the web search surfaced a Computational Economics (2024) paper comparing XGBoost, LightGBM and CatBoost for gold price level forecasting (reported XGBoost best), and Sadorsky (2021) on gold and silver direction with tree-based classifiers, reported via a secondary source (85-90% accuracy for trees vs 55-60% for logit). I did not open the full text of either, so I cite them only as search findings and took nothing from them. Accuracy figures like these are far above ours (52-53%). They are very likely produced by random train/test splits or by contemporaneous or price-level targets, not by purged walk-forward on forward 10-day excess returns with costs, and I did not verify this.

## Reproduction
`python scripts/r3_gbm.py` (main, ~9 min) and `python scripts/r3_gbm.py lit` (literature variants, ~8 min). Both write `reports/round3/r3_gbm.json` and `r3_gbm_lit.json`. Install with `pip install lightgbm catboost` (lightgbm 4.7.0, catboost 1.2.10; requirements.txt not edited).
