# Round 3 — online / adaptive learning (tag r3_online)

## Pre-registration (written before any result was seen)

Round 2 D3 already tried *batch refits with recency weights* (half-life 756d; AUC 0.473). This
direction is different: models updated **daily** on each newly matured label, and an
**expert-aggregation** layer that learns only from realised outcomes. Not tested before.

**Hypothesis.** The static logit's lack of skill comes from drifting relationships; learners that
adapt continuously (forgetting) or that re-weight simple experts by recent realised performance
beat the static expanding-window logit on the same days.

**Protocol.** Same data/features/labels/OOS days as the baseline logit (`run_experiment`, Config
default, models=("logit",)). On decision day t a learner may only use samples s <= t-horizon-1
(label realised, embargo 1 = same as `purged_walk_forward`). Signal at close t, next-close
execution, 2bp costs, T-bill cash, daily rebalance, threshold 0.5. No data from 2027+.

**Fixed trials (first batch, 8):**
- O1/O2 online logistic SGD, lr 0.002 / 0.01, per-step ridge forgetting 0.001
- O3/O4 extended-Kalman logistic (random-walk weights), process noise q = 1e-5 / 1e-4
- H1/H2 Hedge over 9 experts (trend 50/100/200d, momentum 21/63/126d, real-yield-change<0, DXY
  momentum<0, always-long), 0/1 label loss, eta 0.1, loss discount 0.995 (H1) / 1.0 (H2)
- H3/H4 Hedge, same experts, loss = 0.5(1-tanh(pos*z)), z = realised 10d excess return /
  (63d vol*sqrt(10)), discount 0.995 (H3) / 1.0 (H4)

**Literature-inspired additions (added after the literature search, before any result; 3 more trials):**
- L1 Hedge as H1 but discount 0.98 (Koop-Korobilis DMA grid 0.95-1.00 for forgetting)
- L2 equal-weight average of the 9 experts, no learning (Timmermann: simple average is hard to beat under instability)
- L3 Hedge as H1 plus 12-month momentum expert (252d lookback, Moskowitz-Ooi-Pedersen)
Total 11 new trials; deflated Sharpe uses 50 prior + 11 = 61. Single experts are benchmarks, not trials.
Online learners warm up on matured samples from day 0 (scaler fixed on first 756 rows); prediction starts on the baseline's first OOS day.

**Success criterion (all required, for the best of the 11):** (a) block-bootstrap 95% CI of AUC
excludes 0.5 from below; (b) paired AUC diff vs baseline logit has CI > 0; (c) bootstrap Sharpe
diff vs buy & hold has CI > 0 *and* deflated Sharpe > 0.95. Otherwise: null result.

## Results (OOS 2008-12-04 to 2026-12-16, 4536 days; 61 trials total for DSR)

| model | AUC [95% CI] | AUC diff vs logit [CI] | CAGR | Sharpe | maxDD | expo | Sharpe-BH [CI] | DSR |
|---|---|---|---|---|---|---|---|---|
| baseline logit | 0.486 [0.447, 0.527] | - | 8.4% | 0.50 | -45% | 89% | +0.01 [-0.15, +0.18] | - |
| O1 sgd lr.002 | 0.487 [0.450, 0.528] | +0.000 [-0.048, +0.048] | 9.0% | 0.60 | -29% | 62% | +0.11 [-0.17, +0.41] | 0.917 |
| O2 sgd lr.01 | 0.499 [0.465, 0.536] | +0.013 [-0.037, +0.061] | 7.9% | 0.53 | -30% | 56% | +0.05 [-0.24, +0.36] | 0.868 |
| O3 ekf q1e-5 | 0.460 [0.428, 0.499] | -0.026 [-0.057, +0.009] | 3.5% | 0.21 | -44% | 70% | -0.27 [-0.52, -0.03] | 0.414 |
| O4 ekf q1e-4 | 0.476 [0.442, 0.515] | -0.010 [-0.049, +0.034] | 5.9% | 0.38 | -37% | 63% | -0.11 [-0.39, +0.16] | 0.682 |
| H1 hedge label d.995 | 0.505 [0.467, 0.545] | +0.019 [-0.042, +0.082] | 8.0% | 0.51 | -45% | 68% | +0.03 [-0.23, +0.28] | 0.847 |
| H2 hedge label d1 | 0.483 [0.448, 0.528] | -0.003 [-0.063, +0.064] | 8.6% | 0.48 | -46% | 100% | -0.00 [-0.00, +0.00] | 0.820 |
| H3 hedge ret d.995 | 0.508 [0.469, 0.548] | +0.022 [-0.039, +0.086] | 7.7% | 0.50 | -37% | 65% | +0.01 [-0.25, +0.30] | 0.833 |
| H4 hedge ret d1 | 0.489 [0.452, 0.532] | +0.003 [-0.057, +0.069] | 7.1% | 0.41 | -54% | 95% | -0.08 [-0.16, -0.00] | 0.725 |
| L1 hedge label d.98 | 0.505 [0.466, 0.545] | +0.019 [-0.044, +0.083] | 7.5% | 0.48 | -40% | 65% | -0.00 [-0.25, +0.29] | 0.815 |
| L2 equal-weight experts | 0.512 [0.473, 0.552] | +0.026 [-0.035, +0.090] | 7.5% | 0.48 | -39% | 64% | +0.00 [-0.26, +0.30] | 0.820 |
| L3 hedge +mom252 | 0.503 [0.466, 0.543] | +0.017 [-0.043, +0.080] | 7.6% | 0.48 | -43% | 68% | -0.00 [-0.26, +0.26] | 0.817 |

| benchmark | CAGR | Sharpe | maxDD | expo |
|---|---|---|---|---|
| trend_200d | 7.4% | 0.48 | -34% | 64% |
| buy_and_hold | 8.6% | 0.48 | -46% | 100% |
| expert trend_50d | 6.8% | 0.46 | -40% | 55% |
| expert trend_100d | 6.6% | 0.43 | -39% | 61% |
| expert trend_200d | 7.4% | 0.48 | -34% | 64% |
| expert mom_21d | 4.7% | 0.31 | -45% | 55% |
| expert mom_63d | 7.6% | 0.50 | -33% | 61% |
| expert mom_126d | 8.6% | 0.56 | -27% | 65% |
| expert mom_252d | 6.0% | 0.38 | -37% | 65% |
| expert real_yield_down | 5.4% | 0.37 | -38% | 52% |
| expert dxy_down | 5.4% | 0.38 | -33% | 48% |
| expert always_long | 8.6% | 0.48 | -46% | 100% |

Benchmarks use the same days, 2bp costs, next-close execution. Reproduce: `python scripts/r3_online.py` (~4 min, 1 core).

## Verdict: NULL
No trial meets the pre-registered criterion. No AUC CI excludes 0.5 from above (best: L2 equal-weight experts 0.512 [0.473, 0.552]; the static logit is 0.486); every paired AUC diff vs the logit has a CI containing 0 (largest +0.026, [-0.035, +0.090]); no Sharpe-vs-buy&hold CI is above 0 (best O1 +0.11 [-0.17, +0.41]); best deflated Sharpe 0.92 (O1) < 0.95. EKF logits were worse than static (O3 significantly below buy & hold).
Observations: adaptive/forgetting variants are nudged towards AUC ~0.50 (H1 0.505, H3 0.508 vs Hedge without forgetting 0.483-0.489), consistent with drift, but the gain is within noise. The learned Hedge weights add nothing over a plain equal-weight average of the experts (L2) — consistent with Timmermann. Risk-adjusted improvements (O1: lower exposure 62%, maxDD -29% vs -45%) come from de-risking, not forecast skill (AUC 0.487); the best single expert (mom_126d, Sharpe 0.56) was picked ex post and is not a trial.
Caveats: eta, lr, q set a priori and untuned; only 0/1 expert calls were used (no continuous scores); one 10-day horizon.

## Literature (searched; abstracts/search summaries only — full texts not read)
- Raftery, Kárný & Ettler (2010), "Online prediction under model uncertainty via dynamic model averaging", Technometrics 52(1). https://sites.stat.washington.edu/raftery/Research/PDF/Karny2010.pdf — forgetting factors as a substitute for an explicit model-switching matrix, motivates discounting expert losses (H1, L1) and the EKF/SGD forgetting. Their application is an industrial rolling mill with a strong, real signal; ours has ~none to adapt to.
- Koop & Korobilis (2012), "Forecasting inflation using dynamic model averaging", International Economic Review 53(3), 867-886. https://www.strath.ac.uk/media/1newwebsite/departmentsubject/economics/research/researchdiscussionpapers/2011/11-19Final.pdf — forgetting factors close to one (grid 0.95-1.00); used for discount 0.98/0.995/1.0. They report substantial gains in inflation forecasts; we find none for gold direction (low signal-to-noise, binary 10-day label, overlapping samples).
- Timmermann (2006), "Forecast Combinations", Handbook of Economic Forecasting vol. 1, 135-196. https://econpapers.repec.org/RePEc:eee:ecofch:1-04 — simple averages often beat estimated weights, especially under instability; motivated L2. Our result agrees (equal weight >= Hedge).
- Moskowitz, Ooi & Pedersen (2012), "Time series momentum", Journal of Financial Economics 104(2), 228-250. https://papers.ssrn.com/abstract=2089463 — 1-12 month own-return momentum; expert set (mom 21/63/126) and L3 (252d). They find strong TSMOM in a 58-instrument diversified portfolio over 1985-2009; for a single asset (GLD) the 12m expert had Sharpe 0.38 vs 0.48 for buy & hold.
- Cesa-Bianchi, N. & Lugosi, G. (2006), *Prediction, Learning, and Games*, Cambridge University Press, ISBN 978-0-521-84108-5 (https://cesa-bianchi.di.unimi.it/predbook/) — the standard reference for prediction with expert advice and the Hedge / exponentially weighted forecaster used here. Bibliographic details verified against the authors' page and library catalogues; the text itself was not read in this session.
