# Round 3 summary: ten model families, more data, one verdict

Round 3 tested whether a different learning algorithm, a different target, or more data could find the skill that
rounds 1-2 did not (out-of-sample AUC 0.48 for gold's 10-day direction). Ten experiments ran in parallel, each with its
own pre-registered hypothesis and success criterion, on the same leak-free setup: purged walk-forward with monthly
expanding-window refits, next-close execution, 2 bp costs, T-bill cash, out of sample 2008-12 to 2026-12. Nothing
from 2027 on (the holdout) was touched. Each experiment also looked up the published research behind its method.

**Verdict: no experiment met its pre-registered success criterion.** Gold's short-horizon direction is not
predictable from these inputs with any of the algorithms tried. The few strategies with higher Sharpe ratios than
buy & hold get there by holding less gold in turbulent periods, which volatility targeting already does more simply.

## Results

| experiment | what was tried | best AUC [95% CI] | best strategy Sharpe (B&H 0.48) | pooled deflated Sharpe | report |
|---|---|---|---|---|---|
| Regime HMMs | 2-3 state Gaussian HMMs, filtered probabilities, as exposure scaler and as features | 0.488 [0.447, 0.530] | 0.67 (trend + vol target x calm-regime probability) | 0.92 | [r3_hmm](r3_hmm.md) |
| Online learning | SGD / Kalman logits updated daily; Hedge over trend and momentum rules | 0.512 [0.473, 0.552] | 0.60 (SGD, AUC 0.487: de-risking, not forecasting) | 0.87 | [r3_online](r3_online.md) |
| Quantile forecasts | linear and boosted quantile regression, Kelly and tail-risk sizing | no pinball-loss skill on any quantile set | 0.57 (trend x tail target) | 0.84 | [r3_dist](r3_dist.md) |
| SVM / k-NN | RBF SVM, Nystroem, k-NN analogues, LDA, naive Bayes | 0.522 [0.483, 0.560] (k-NN, k=300) | 0.56 (k-NN, k=300) | 0.84 | [r3_kernel](r3_kernel.md) |
| More data (2nd fix) | GLD ETF flows, CBOE SKEW, VIX term structure | 0.484 [0.445, 0.527] | 0.52 (ETF flows, logit) | 0.79 | [r3_feat](r3_feat.md) |
| Neural nets | small MLP, LSTM, 1-D CNN, 3 seeds each | 0.513 [0.474, 0.549] | 0.51 (CNN, ~100% long) | 0.78 | [r3_nn](r3_nn.md) |
| More data | geopolitical risk, policy uncertainty, financial stress, broad dollar, M2, silver, EM, TIPS, BTC, junior miners | 0.45-0.50 | 0.51 (stress indices, logit) | 0.77 | [r3_feat](r3_feat.md) |
| Random forests | random forest and extra trees, overlap-aware subsampling | 0.489 [0.453, 0.524] | 0.48 (always long, so buy & hold) | 0.75 | [r3_forest](r3_forest.md) |
| Sparse linear, long horizons | L1 / elastic-net logit at 21, 42, 63 days | 0.538 [0.449, 0.634] (63 days) | 0.48 (42-day L1) | 0.74 | [r3_sparse](r3_sparse.md) |
| LightGBM / CatBoost | regularised, extra-trees, monotone constraints, ordered boosting | 0.495 (monotone LightGBM) | 0.48 (monotone LightGBM) | 0.73 | [r3_gbm](r3_gbm.md) |
| Meta-labelling | ML filter and bet sizing on top of the 200-day trend | 0.498 [0.453, 0.541] on trend-long days | 0.47 (vs 0.50 for trend + vol target) | 0.73 | [r3_meta](r3_meta.md) |
| New cross-asset features | gold/silver, copper/gold, miners, oil, AUD/JPY, VIX-GVZ, real-yield features | 0.45-0.50 | 0.31 | 0.47 | [r3_feat](r3_feat.md) |

The best AUC and best Sharpe in a row can come from different configurations. "Pooled deflated Sharpe" is the
probability that the best strategy's true Sharpe beats what luck alone would produce from all 207 configurations tried
in rounds 1-3 (expected best by luck: Sharpe 0.33). It assumes normal returns, so it is an upper bound; 0.95 is the
usual bar. It comes from `python scripts/r3_summary.py` (`summary_pooled_dsr.json`); each report also gives a deflated
Sharpe against its own, smaller trial count, which is why those numbers are higher.

## What is worth knowing

- **Direction is not predictable; scale is.** Every direction model sits at AUC 0.46-0.54 with confidence intervals
  spanning 0.5. The quantile models found a little information about the size of moves (tail forecasts +2.6% better
  than unconditional), which EWMA/HAR volatility forecasts and volatility targeting already capture.
- **Risk control remains the only robust improvement.** Trend filter + volatility targeting (Sharpe 0.58 on the HMM
  window, 0.50 on the meta window) is matched or beaten by nothing more complex. The best single result, an HMM regime
  overlay at Sharpe 0.67, is the best of 16 configurations and not significant against trend + vol target
  (+0.09 [-0.21, +0.37]). It is a candidate to test once on the 2027+ holdout, not a finding.
- **Real yields are the most consistent input.** The sparsest models keep only the 10-year real yield, and a
  4-feature real-yield model reaches AUC 0.53-0.56 at 21-63 days. Longer horizons have few independent observations
  (about 70 at 63 days), and persistent predictors inflate long-horizon fit (Boudoukh, Richardson & Whitelaw), so this
  is not evidence of skill either.
- **Published gold-ML results did not replicate.** Papers reporting 85-90% direction accuracy for gold (e.g. Sadorsky
  2021) were not reproduced. Common causes are overlapping labels without purging, random train/test splits, forecasting
  price levels rather than excess returns, and ignoring costs. The experiments could read only abstracts (arxiv.org and
  several journal hosts are blocked from this environment), so the exact protocols could not be checked.

## Process notes and fixes made after review

- **Kernel models:** the Nystroem models collapsed to "always long" because kernel features entered the logit
  unscaled. Fixed and re-run (`nys_*_std`, post hoc): the models now trade and are significantly *worse* than buy & hold.
- **Random forests:** the pre-registered forests used leaf sizes too large for 10% subsamples, so they never split and
  were always long. Three corrected variants (post hoc, counted as trials) did no better than the logit.
- **Missing data sources:** GLD holdings and CBOE files first failed because they redirect to hosts that were not
  allowed. After allowing them, ETF flows, SKEW and the VIX term structure were pre-registered and tested (null).
  LBMA refuses requests itself (HTTP 403) and remains untested. FRED's high-yield spread now has only about 3 years of
  history and was left out.
- **LightGBM / CatBoost:** its pre-registration was written down after the runs, as a transcription of hyperparameters
  fixed in code beforehand. Its result is null, so this changes no conclusion.
- **Deflated Sharpe:** each experiment originally deflated against a different trial count (13 to 66);
  `scripts/r3_summary.py` now pools all 207.
- **Smaller fixes:** the meta-labelling script no longer deletes the hand-written sections of its report when re-run;
  caches moved to the gitignored `reports/cache/`; an unverified citation (Cesa-Bianchi & Lugosi 2006) was checked
  against the publisher record; the optional packages (hmmlearn, lightgbm, catboost, torch) are listed in
  `requirements.txt`.
- **Approximations to keep in mind:** the new FRED series use latest-vintage data, not first releases; the
  geopolitical-risk index lag (2 business days) is an assumption; the neural nets refit every 63 days instead of 21
  (the baseline was re-run the same way for comparison).

## Reproducing

Run `python scripts/run_analysis.py` first (downloads and caches data), then any `python scripts/r3_<name>.py`,
then `python scripts/r3_summary.py`. Extra packages: see the optional section of `requirements.txt`.
