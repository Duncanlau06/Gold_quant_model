# Round 3 — kernel and nearest-neighbour methods (`r3_kernel`)

## Pre-registration (written before any result was seen)

**Hypothesis.** The 27 features may relate to gold's 10-day excess return non-linearly or locally
(analogue days), which the linear logit and shallow XGBoost miss.

**Configs (10, fixed a priori; all features standardised, clipped at 4 sd, fit inside each training fold):**
logit (baseline), nys_a / nys_b (Nystroem RBF, 100 comps (reduced from 200 for CPU load before any result), gamma = 0.5/p and 0.1/p, + logit C=1e-3),
svc_rbf (RBF SVC C=0.1, gamma='scale', trained on first 80% of window, Platt scaling on last 20%),
knn300, knn500, pca5_knn300, pca5_knn500 (PCA fit in-fold), gnb, lda (shrinkage).
**Literature-inspired additions (3, registered after the main run had started but before seeing its results):**
knn50, pca5_knn50, svc_rbf_C1. Total trials = 13 (logit counted once).

**Protocol.** Same purged walk-forward (min_train 756, refit 21, embargo 1, horizon 10), threshold 0.5,
next-close execution, 2 bp costs, T-bill cash. Deflated Sharpe uses all trial Sharpes.

**Success criterion.** A model counts as skilful only if (a) AUC 95% block-bootstrap CI excludes 0.5 on the upside
AND paired AUC diff vs logit CI excludes 0, AND (b) Sharpe diff vs buy & hold CI excludes 0 with deflated Sharpe > 0.95.
Anything less = null result.

## Results (13 trials, OOS 2008-12-05 to 2026-12-16, 2 bp costs; B&H Sharpe 0.484, CAGR 8.6%, max DD -45.6%)

| model | AUC [95% block-boot CI] | ΔAUC vs logit [CI] | Sharpe | Sharpe − B&H [CI] | exposure | turnover/yr | deflated Sharpe (13 trials) |
|---|---|---|---|---|---|---|---|
| logit (baseline) | 0.486 [0.447, 0.527] | – | 0.50 | +0.01 [-0.16, 0.19] | 89% | 6.7 | 0.81 |
| nys_a (Nystroem RBF) | 0.469 [0.430, 0.510] | -0.017 [-0.050, 0.015] | 0.48 | 0.00 (always long) | 100% | 0.1 | 0.79 |
| nys_b | 0.468 [0.429, 0.509] | -0.018 [-0.052, 0.015] | 0.48 | 0.00 (always long) | 100% | 0.1 | 0.79 |
| svc_rbf (C=0.1) | 0.478 [0.441, 0.523] | -0.008 [-0.057, 0.046] | 0.49 | +0.00 [-0.24, 0.26] | 76% | 2.3 | 0.80 |
| knn300 | 0.522 [0.483, 0.560] | +0.036 [-0.006, 0.073] | 0.56 | +0.08 [-0.18, 0.35] | 61% | 16.7 | 0.87 |
| knn500 | 0.514 [0.474, 0.553] | +0.028 [-0.011, 0.060] | 0.42 | -0.07 [-0.29, 0.18] | 66% | 15.4 | 0.70 |
| pca5_knn300 | 0.506 [0.465, 0.545] | +0.020 [-0.023, 0.060] | 0.44 | -0.04 [-0.27, 0.19] | 71% | 18.1 | 0.74 |
| pca5_knn500 | 0.501 [0.462, 0.540] | +0.015 [-0.026, 0.049] | 0.45 | -0.04 [-0.21, 0.15] | 74% | 15.9 | 0.75 |
| gnb | 0.460 [0.425, 0.499] | -0.026 [-0.056, 0.003] | -0.12 | -0.61 [-0.94, -0.27] | 42% | 15.7 | 0.04 |
| lda | 0.491 [0.456, 0.533] | +0.005 [-0.025, 0.039] | 0.36 | -0.12 [-0.39, 0.16] | 67% | 15.6 | 0.62 |
| knn50 (lit.) | 0.504 [0.466, 0.543] | +0.018 [-0.031, 0.067] | 0.32 | -0.16 [-0.49, 0.17] | 55% | 29.5 | 0.55 |
| pca5_knn50 (lit.) | 0.479 [0.443, 0.517] | -0.007 [-0.057, 0.042] | 0.31 | -0.18 [-0.51, 0.15] | 57% | 37.3 | 0.53 |
| svc_rbf_C1 (lit.) | 0.495 [0.458, 0.536] | +0.009 [-0.040, 0.061] | 0.45 | -0.04 [-0.25, 0.18] | 77% | 5.3 | 0.74 |

Notes: Nystroem + logit with C=1e-3 shrank to the base rate, so it is always above 0.5 and degenerates to buy & hold
(my a-priori regularisation was too strong; not re-tuned, to avoid more trials). Calibration of GNB/LDA/small-k kNN is poor
(log-loss skill -0.08 to -0.29), which also drives their high turnover.

## Verdict: null
No model meets the success criterion. The best, knn300, has AUC 0.522 (CI 0.483–0.560, includes 0.5), ΔAUC vs logit +0.036
(CI includes 0), Sharpe 0.56 vs 0.48 B&H (CI includes 0), deflated Sharpe 0.87 < 0.95 — and it is the maximum of 13 trials,
so its edge is consistent with selection noise. It trades 17x/yr with 61% exposure. Kernel SVM/Nystroem do no better than the logit.
Slight positive AUC for large-k kNN on raw standardised features (not PCA) is the only hint; it is not significant.

## Literature (found via web search; I saw abstracts/snippets only, not full texts)
- Fernández-Rodríguez, Sosvilla-Rivero, Andrada-Félix (2002), "Nearest-Neighbour Predictions in Foreign Exchange Markets", FEDEA DT 2002-05. https://documentos.fedea.net/documento/dt-2002-05/texto — took: NN analogue forecasting as a trading signal; motivated small-k variants (knn50, pca5_knn50). They report NN rules beating buy & hold in FX (earlier 1999 IJF paper, EMS currencies 1978–94); I find small-k kNN on gold has the worst Sharpe (0.31–0.32) once 2 bp costs and a 10-day purged walk-forward are imposed (turnover 30–37/yr). Differences: FX not gold, different sample, and their gross-vs-net handling (the snippet only says net returns of technical rules dominate B&H) — I cannot verify their cost model.
- Fernández-Rodríguez, Sosvilla-Rivero, Andrada-Félix (1999), "Exchange-rate forecasts with simultaneous nearest-neighbour methods: Evidence from the EMS", Int. J. Forecasting 15, 383–392. https://ideas.repec.org/p/fda/fdaddt/9817.html (working-paper version) — took: multivariate (simultaneous) NN predictors, i.e. kNN on a multi-feature vector.
- Huang, Nakamori, Wang (2005), "Forecasting stock market movement direction with support vector machine", Computers & Operations Research 32, 2513–2522. https://dblp.uni-trier.de/rec/journals/cor/HuangNW05.html — took: RBF SVM for direction classification, motivating svc_rbf_C1 (larger C). They report SVM beating LDA/QDA/NN (Nikkei weekly direction); here SVC AUC 0.478–0.495 and no better than LDA/logit. Likely reasons: different market, hit-rate rather than AUC on a possibly tuned/ random split, no costs, no purging of overlapping labels.
- Malliaris, "Are Gold Prices Moved by Oil and the S&P?" (book chapter, O'Reilly) https://www.oreilly.com/library/view/the-best-thinking/9780134073019/ch04.html — SVM for next-day gold direction; reported Up-direction hit 84% but Down only 21%, i.e. mostly predicting the majority class; consistent with no skill under a base-rate-aware metric. (Snippet only; details unverified.)

## Post-review fix: Nystroem models (post hoc, exploratory; added after review)
The Nystroem collapse above was a bug, not a finding: the kernel features (values in 0..1, mostly near 0) went into
the logit unscaled, so C=1e-3 shrank every coefficient to about zero and the model predicted the base rate (always long).
`nys_a_std` / `nys_b_std` add a StandardScaler after the kernel map and change nothing else. Run with
`R3_KERNEL_MODELS=logit,nys_a_std,nys_b_std R3_KERNEL_TAG=_fix python scripts/r3_kernel.py` (results in `r3_kernel_fix.json`).
These are 2 extra trials, chosen after seeing results, and count in the pooled deflation (`summary_pooled_dsr.json`).

| model | AUC [95% CI] | paired AUC vs logit | Sharpe | Sharpe minus B&H [95% CI] | exposure | turnover/yr |
|---|---|---|---|---|---|---|
| nys_a_std | 0.462 [0.425, 0.503] | -0.024 [-0.051, +0.003] | 0.24 | -0.25 [-0.48, -0.03] | 74% | 14.4 |
| nys_b_std | 0.470 [0.433, 0.510] | -0.016 [-0.033, +0.001] | 0.25 | -0.23 [-0.44, -0.02] | 74% | 11.5 |

With the bug fixed the kernel models take real positions, and they are significantly *worse* than buy & hold. The
"always long" result had hidden a bad model, not a good one. The verdict (null) is unchanged.
