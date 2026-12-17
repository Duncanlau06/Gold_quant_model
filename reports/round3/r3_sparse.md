# Round 3 — sparse / robust linear models, long horizons (tag r3_sparse)

## Pre-registration (written before any result was read)
**H1.** L1 / elastic-net logistic regression (strong a-priori or nested-CV penalty) predicts "GLD beats cash" at 21/42/63 trading days better than the heavily-L2 baseline logit, with out-of-sample AUC > 0.52.
**Success criterion (all required):** a config's AUC 95% block-bootstrap CI (block = max(21,h)) excludes 0.5 AND its paired AUC diff vs baseline logit at the same horizon excludes 0 AND its backtest Sharpe beats buy&hold with bootstrap p<0.05 AND deflated Sharpe > 0.95 using the full trial count. Otherwise: null.
**Design.** Walk-forward: purged_walk_forward(purge=h, embargo 1, min_train 756, refit 21, expanding). Models per horizon: `logit_l2` (baseline, repo default), `l1` (saga, C=0.005 fixed), `enet` (saga, l1_ratio 0.5, C=0.01 fixed), `l1_cv` (C from {.001,.003,.01,.03,.1} by 4-fold expanding purged CV on log loss inside training window). Config count: 3 horizons x 4 models = 12. Backtests: long if p > training base rate; (a) rebalance every h days, (b) overlapping tranches (mean of last h daily signals); next-close execution, 2 bp, T-bill cash => 24 backtests in the deflated-Sharpe trial pool. Multiple testing: 12 AUC tests, no correction hidden — Bonferroni threshold reported alongside.
Selection stability: share of refits in which each feature has non-zero coefficient.

### Literature-inspired variants (added after the literature search, still before results were read; counted as trials)
- **L-a** (Erb & Harvey; real-yield story): `rr_only` = baseline L2 logit on 4 features [real10, real10_chg_21, bei10_chg_21, dxy_ret_21], h = 21/42/63 -> 3 extra configs (6 extra backtests).
- **L-b** (Boudoukh-Richardson-Whitelaw: overlap inflates apparent long-horizon significance): for every config also report AUC on a *non-overlapping* subsample (every h-th OOS day, all h offsets averaged), and its block-bootstrap CI. Inference claims rest on these, not on the overlapping point estimate. No extra configs.
Total: 15 configs, 30 backtests.

## Results (OOS 2009-02 → 2026-12; B&H Sharpe 0.41, CAGR 7.2%, maxDD -45.6%)
Trials: 15 configs (12 + 3 rr_only), 30 backtests in the DSR pool. Block-bootstrap 95% CI for AUC, block=max(21,h).

| config | AUC [95% CI] | paired ΔAUC vs L2 logit [CI] | non-overlap AUC |
|---|---|---|---|
| h21 logit_l2 | 0.495 [.448,.552] | – | 0.494 |
| h21 l1 | 0.505 [.454,.565] | +.009 [-.025,.036] | 0.504 |
| h21 enet | 0.515 [.466,.571] | +.020 [.001,.039] | 0.514 |
| h21 l1_cv | 0.468 [.415,.527] | -.027 [-.063,.003] | 0.468 |
| h42 logit_l2 | 0.510 [.440,.593] | – | 0.510 |
| h42 l1 / enet / l1_cv | 0.527 / 0.528 / 0.529 (all CIs ≈ [.45,.62]) | +.017/+.019/+.019, all CIs include 0 | 0.527/0.529/0.530 |
| h63 logit_l2 | 0.511 [.422,.613] | – | 0.508 |
| h63 l1 / enet / l1_cv | 0.530 / 0.538 / 0.512 (CIs ≈ [.44,.64]) | +.020/+.028/+.002, all include 0 | 0.531/0.536/0.514 |
| **rr_only** h21/h42/h63 (Erb-Harvey 4 real-yield/USD features, L2 logit) | 0.528 [.476,.588] / 0.549 [.477,.633] / 0.556 [.474,.659] | not tested vs logit (pre-reg: AUC only) | 0.528 / 0.550 / 0.556 (n_eff 214/106/70) |

Every AUC CI includes 0.5. One paired test (h21 enet vs logit, lower bound 0.0007) is nominally significant: 1 of 9 at 5% is within chance and fails Bonferroni (α=0.0056). Log-loss skill ≤ +1% everywhere (mostly negative): probabilities are no better than the base rate.

Backtests (long if p>training base rate; best rows). Sharpe, p = P(Sharpe not better than B&H), DSR with 30 trials:
- h21 l1 tranche: Sharpe 0.47, exposure 43%, maxDD -35%, ΔSharpe vs B&H +0.07, p=0.33, DSR 0.89
- h42 l1 rebal/tranche: 0.47/0.48, p=0.34/0.31, DSR 0.89/0.90
- baseline L2 logit: Sharpe 0.19–0.41 (h21 → h63), p 0.49–0.90
- rr_only: 0.34–0.42, p 0.48–0.62, DSR 0.74–0.83
No config beats B&H Sharpe with p<0.05, none reaches DSR 0.95. Sparse variants earn their Sharpe mostly via ~40% exposure (lower drawdown, lower CAGR), not timing skill; they are within noise of B&H.

Feature selection: L1 (C=.005) keeps only 0.9–1.5 features on average, `real10` dominant (69–77% of refits; ~54% for l1_cv at h63), then gld_dist_ma50 (h21), fed_bs_13w, gld_vol_21. Elastic net keeps 9–12 (gld_vol_21, cpi_yoy, real10, bei10_chg_21 in ≥88% of refits). Nested CV chose the strongest-allowed penalties (C=.001–.003 in ~85% of refits; never the weakest), i.e. CV itself says "almost no signal"; l1_cv does not improve on fixed L1. The stable selection of real10 agrees with the Erb-Harvey narrative but its sign/magnitude does not translate into a significant OOS AUC.

## Verdict
**Null.** Success criterion failed (no AUC CI excludes 0.5; no Sharpe significantly above B&H; DSR < 0.95). A weak, consistent hint: AUC rises monotonically with horizon (0.50 → 0.53 → 0.54 for sparse; rr_only 0.53 → 0.55 → 0.56), but with n_eff of 70–200 non-overlapping observations the CIs span ±0.09, and this is exactly the pattern BRW warn is expected from sampling error with persistent predictors (e.g. real10 is nearly a unit-root regressor, estimates across horizons are highly correlated). Not evidence of skill. Worth re-testing only on a future out-of-sample period (2027+ holdout, once).

## Literature
- Erb, C. B. & Harvey, C. R. (2013), "The Golden Dilemma", Financial Analysts Journal 69(4), 10–42; NBER WP 18706. https://www.nber.org/papers/w18706 — motivated variant L-a (real-yield/inflation/dollar-only model). Only the abstract/secondary summaries were read, not the full text. Their conclusion that real yields explain gold's real level is a long-run *level* relationship; I find no significant OOS *direction* skill at 21–63 days (rr_only AUC CIs include 0.5), consistent with level relations not being tradeable timing signals.
- Boudoukh, J., Richardson, M. & Whitelaw, R. (2008), "The Myth of Long-Horizon Predictability", Review of Financial Studies 21(4), 1577–1605; NBER WP 11841. https://www.nber.org/papers/w11841 — justified evaluating long horizons with non-overlapping subsamples and block bootstraps and treating rising AUC with horizon sceptically (abstract-level read). Their finding: persistent-predictor long-horizon estimates are highly correlated across horizons, so the apparent strengthening at longer horizons seen here is not independent evidence.
- Gu, S., Kelly, B. & Xiu, D. (2020), "Empirical Asset Pricing via Machine Learning", Review of Financial Studies 33(5), 2223–2273; NBER WP 25398. https://www.nber.org/papers/w25398 — supports penalised linear models (elastic net) as a return-prediction benchmark. They report positive OOS R² on monthly *cross-sectional* stock returns with thousands of stock-months and hundreds of features; my setting is one asset, ~4,500 days, 27 features, so far less power — hence the different outcome. (Only search-result summaries read.)

## Caveats / honesty
Penalties C=0.005/0.01 were fixed a priori but not calibrated on synthetic data; the CV grid is my choice. Baseline p_not_better values are from a single common window (2009-02+). rr_only feature set was chosen from Erb-Harvey before results. Overlapping tranche backtests reuse the same signals as rebalancing ones, so the 30 backtests are not independent (DSR is therefore conservative-ish in count, but trial dispersion is small).

Files: gold_quant/r3_sparse.py, scripts/r3_sparse.py, scripts/r3_sparse_lit.py, reports/round3/r3_sparse.{md,json}, reports/round3/r3_sparse_lit.json.
