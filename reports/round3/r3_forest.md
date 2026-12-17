# r3_forest: bagged trees (RF / ExtraTrees) with overlap-aware subsampling

## Pre-registration (written before results)
- **H:** RF/ET with large `min_samples_leaf` (200, 400), `max_features=sqrt`, bootstrap with `max_samples=0.1` (~1/horizon, approximating average uniqueness of 10-day overlapping labels), 200 trees, extract nonlinear signal the logit/XGB miss.
- **Success:** OOS AUC > 0.52 with block-bootstrap CI excluding 0.5 AND paired AUC diff vs logit CI excluding 0 AND Sharpe diff vs buy&hold CI excluding 0. Otherwise null.
- Same purged walk-forward (756 min train, refit 21d, embargo 1), threshold 0.5, 1-day execution lag, 2 bp, T-bill cash. Period 2008-12-04 to 2026-12-16.

## Trials: 8 forest configs (4 pre-registered + 3 literature-inspired added after seeing results) + logit baseline = 8 trials for deflated Sharpe (+1 logit; DSR pool = 4 forest/logit in main run, 4 in lit run, computed per run).

## Results
| config | AUC [95% CI] | AUC diff vs logit [CI] | Sharpe | exposure | Sharpe - B&H [CI] | DSR |
|---|---|---|---|---|---|---|
| logit (baseline) | 0.486 [0.447, 0.527] | - | 0.50 | 89% | +0.01 [-0.16, 0.19] | 0.95-0.98 |
| rf_leaf200 | 0.481 [0.439, 0.525] | -0.005 | 0.48 | 100% | 0.00 | 0.98 |
| rf_leaf400 | 0.466 [0.426, 0.508] | -0.020 | 0.48 | 100% | 0.00 | 0.98 |
| et_leaf200 | 0.466 [0.426, 0.508] | -0.020 | 0.48 | 100% | 0.00 | 0.98 |
| et_leaf400 | 0.466 [0.426, 0.508] | -0.020 | 0.48 | 100% | 0.00 | 0.98 |
| *(post-hoc)* rf_sadorsky_leaf5 (full bootstrap, leaf 5) | 0.489 [0.453, 0.524] | +0.003 [-0.038, 0.041] | 0.29 | 59% | -0.19 [-0.49, 0.13] | 0.79 |
| *(post-hoc)* rf_leaf20_ms10 | 0.480 [0.437, 0.523] | -0.006 [-0.039, 0.021] | 0.47 | 81% | -0.02 [-0.21, 0.17] | 0.94 |
| *(post-hoc)* et_leaf20_ms10 | 0.484 [0.444, 0.523] | -0.002 [-0.033, 0.025] | 0.47 | 99% | -0.02 [-0.05, 0.02] | 0.94 |

(Buy & hold Sharpe 0.48.) Raw numbers: `r3_forest.json` (pre-registered), `r3_forest_lit.json` (post-hoc).

**Pre-registered configs failed mechanically:** with 10% subsamples (~100-500 rows early on) a 200/400-row leaf means trees are near-stumps, so every probability is ~the base rate (>0.5) and the signal is always long (exposure 100%, = buy & hold). Their AUCs are therefore noise around ~0.47. This was a design flaw (leaf size not scaled to the subsample), not evidence about forests. The post-hoc variants fix this and are exploratory only.

## Verdict: NULL
No variant reaches AUC 0.52 or beats logit/buy-and-hold; all AUCs are 0.47-0.49 (below 0.5, CIs include 0.5 except possibly the lowest). Sadorsky-style full-depth RF has the best AUC but a worse backtest (Sharpe 0.29).

## Importance stability (rf_leaf200 pre-reg; rf_leaf20_ms10 for lit run)
- Impurity importance: mean consecutive-refit rank correlation 0.93 (pre-reg), 0.90 (lit); very stable but dominated by the noisy continuous features: gld_ret_21/5/63/252, gld_dist_ma50 appear in top-5 in 74-93% of refits.
- Permutation AUC importance (in-sample on last 504 training rows, every 4th refit, 54 refits): rank correlation 0.52 (pre-reg), 0.60 (lit); top-5 frequency similar (price momentum features). In-sample, so reflects fit, not skill: stable importance coexists with AUC<0.5 OOS.

## Literature (found via web search; only abstracts/snippets read, not full papers)
- Lopez de Prado, *Advances in Financial Machine Learning* (Wiley 2018), ch. 4.5 sequential bootstrap / ch. 6.4 RF (TOC: https://toc.uni.li/FLMF049641.pdf; summary https://hudsonthames.org/?p=3574). Took: subsample ~ average uniqueness (~1/horizon). I used `max_samples=0.1` rather than a true sequential bootstrap (not implemented). An independent EURUSD test (https://www.mql5.com/en/forum/513058) reports most of the benefit comes from throttling max_samples, supporting this simplification (unverified blog/forum claim).
- Sadorsky (2021), "Predicting Gold and Silver Price Direction Using Tree-Based Classifiers", J. Risk Financial Manag. 14(5):198, https://mdpi.com/1911-8074/14/5/198. Took: default-style RF as post-hoc variant `rf_sadorsky_leaf5`. Per search summary it reports RF much more accurate than logit and beating buy & hold; I do NOT replicate (AUC 0.489, Sharpe 0.29 vs 0.48). Likely reasons: different sample/period and features (technical indicators), shorter horizons, possibly non-purged random CV or in-sample splits; I did not read the paper to verify.
- Gu, Kelly, Xiu (2020), "Empirical Asset Pricing via Machine Learning", Rev. Financial Studies 33(5):2223-2273, https://papers.ssrn.com/abstract=3159577. Took: motivation that trees capture nonlinear interactions; their results are cross-sectional on thousands of stocks (huge n), unlike one asset with effective n ~ 450 independent 10-day windows, which explains the difference.
- Also seen (not used): Basher & Sadorsky (2022) RF for Bitcoin/gold direction, https://mpra.ub.uni-muenchen.de/113293/1/MPRA_paper_113293.pdf.

Files: gold_quant/r3_forest.py, scripts/r3_forest.py, reports/round3/r3_forest.md, r3_forest.json, r3_forest_lit.json.
