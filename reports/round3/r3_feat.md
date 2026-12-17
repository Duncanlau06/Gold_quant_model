# r3_feat — new inputs for the GLD timing model

# r3_feat — PRE-REGISTRATION (written before any model was run)

**Hypothesis.** Inputs not yet in the 27-feature set carry information about GLD's 10-day excess return.
**Success criterion.** For logit, xgb or ensemble: paired AUC diff vs baseline (same days) with 95% block-bootstrap CI > 0 AND
absolute AUC CI lower bound > 0.5. Backtest gains without that are not counted as success. Trials counted: 3 feature configs x 3 models.

## Set A (pre-registered first; 11 features, each with a rationale)
| feature | rationale |
|---|---|
| gdx_gld_21, gdx_gld_63 | miners (GDX) vs gold relative momentum: equity-market view of gold's margin/leverage; miners may lead metal |
| gsr_rel_252 | gold/silver ratio vs its 1y mean: silver's risk-on/industrial component; mean reversion of the ratio |
| cu_au_rel_252 | copper/gold ratio vs 1y mean: growth vs fear (level; existing feature is 63d momentum) |
| oil_ret_21 | oil, inflation-impulse proxy |
| audjpy_ret_21 | AUD/JPY carry, global risk appetite proxy |
| em_usd_ret_21 | Fed EM broad dollar index (DTWEXEMEGS): EM currency stress / EM gold demand |
| real_slope_10_5, real_slope_chg_21 | 10y minus 5y TIPS real yield (DFII10-DFII5) and its change: expected real-rate path |
| fwd_bei_chg_21 | 21d change of 5y5y forward breakeven (T5YIFR): long-run inflation expectations |
| gvz_vix_rel | log(GVZ/VIX) vs 1y mean: gold-specific vs equity fear |
Central-bank-demand proxy: no daily/timely free series found (WGC data is quarterly, licensed) -> not included.

## Set B (literature-motivated, separately pre-registered; 3 features; see report "Literature")
| gld_real_dist_1260 | Erb-Harvey: real gold price far above its long-run level mean-reverts (5y mean distance) |
| spy_shock_15 | Baur-Lucey: gold is a safe haven only ~15 days after extreme equity shocks (# SPY days below trailing 5% quantile in last 15d) |
| gld_spy_corr_63 | Baur-Lucey: time-varying gold-equity correlation (hedge regime) |

Configs: baseline(27) | +A | +B | (+A+B counted as a 4th config). Total 4 configs x 3 models = 12 trials.
Lags: Yahoo-derived features shift(1) (cross_asset_lag); FRED daily available BDay+1. Data < 2027.

---
# ADDENDUM 2 — PRE-REGISTERED BEFORE TESTING (new data sources; sets A and B above are unchanged)
Same success criterion as above. Groups tested separately and all together (ALL = G1+G2+G3+G4; G5 late-starters tested only alone).
| group | features | rationale / citation |
|---|---|---|
| G1 geopolitical | gpr_rel_252 = log(21d mean GPRD / 252d mean); gpr_spike_63 = log(GPRD / 63d mean) | Caldara & Iacoviello (2022, AER) Geopolitical Risk index; gold as geopolitical hedge |
| G2 stress/uncertainty | epu_rel_252 (log 21d mean EPU daily / 252d mean), stlfsi4 level, stlfsi4_chg_4 (4 weeks), nfci level | Policy uncertainty & financial stress -> safe-haven demand (Baur & Lucey 2010) |
| G3 USD/EM/liquidity | usd_broad_ret_21 (DTWEXBGS), cny_ret_21 (CNY=X), m2_yoy (M2SL) | broad dollar, China FX (largest physical buyer), monetary liquidity (Erb & Harvey: gold vs money/real rates) |
| G4 ETF cross-section | slv_gld_21 (SLV vs GLD 21d), eem_spy_21 (EM vs US equities 21d), tip_gld_21 (TIP vs GLD 21d, inflation-linked bonds vs gold) | metals cross-section; global risk appetite; real-rate-sensitive assets |
| G5 late starters | btc_ret_21 (BTC-USD, from 2014: "digital gold" substitute), gdxj_gdx_21 (junior vs senior miners, from 2009: miners' risk appetite) | sample shrinks to the later start; reported with its n |
Lags: Yahoo shift(1); FRED daily BDay+1 (EPU +2 BD, DTWEXBGS +7 days since H.10 is weekly); STLFSI4/NFCI +7 days; M2SL ref+2 months; GPR +2 BD (file update timing not documented -> conservative).
NOT TESTED because source unavailable: GLD tonnes (api.spdrgoldshares.com blocked after redirect), LBMA PM prices (403 twice, 30s apart), CBOE VIX3M/SKEW (cdn-api.cboe.com blocked), HY OAS (FRED now only serves 3 years, 2023-12+: too short).
Trials this addendum: 6 configs (G1..G5, ALL) x 3 models = 18. Cumulative with earlier 12 = 30.


---
# RESULTS
Pipeline: `run_experiment(ds, Config(), extra_features=...)`, standard purged walk-forward (10d horizon, 756 min train, monthly refit), logit/xgb/ensemble, n_jobs=1. Baseline = 27 existing features (buy & hold Sharpe on baseline sample 0.48).
**Caveat on samples:** adding features that start late (GDX 2006, GVZ 2008, BTC 2014 ...) delays the first prediction, so AUC and Sharpe levels are computed on different periods; paired AUC diff is computed on the common days only (baseline sees the same days, but was trained on a longer history). Sharpe columns are therefore not comparable across configs with different start dates.

## Round A/B (first pre-registration, 4 configs x 3 models = 12 trials; deflated Sharpe uses 12)
| config | model | OOS start | n | AUC [95% block CI] | paired AUC diff vs baseline [CI] | Sharpe | Sharpe diff vs B&H [CI] | deflated Sharpe |
|---|---|---|---|---|---|---|---|---|
| baseline | logit | 2008-12-04 | 4536 | 0.486 [0.447,0.527] | +0.000 [+0.000,+0.000] | 0.50 | +0.01 [-0.15,+0.18] | 0.87 |
| baseline | xgb | 2008-12-04 | 4536 | 0.479 [0.439,0.522] | +0.000 [+0.000,+0.000] | 0.39 | -0.09 [-0.28,+0.10] | 0.76 |
| baseline | ensemble | 2008-12-04 | 4536 | 0.481 [0.441,0.523] | +0.000 [+0.000,+0.000] | 0.44 | -0.04 [-0.19,+0.11] | 0.82 |
| A | logit | 2012-06-15 | 3647 | 0.459 [0.418,0.502] | -0.006 [-0.036,+0.025] | 0.12 | -0.18 [-0.44,+0.07] | 0.34 |
| A | xgb | 2012-06-15 | 3647 | 0.471 [0.425,0.516] | -0.002 [-0.029,+0.026] | 0.16 | -0.13 [-0.39,+0.10] | 0.40 |
| A | ensemble | 2012-06-15 | 3647 | 0.463 [0.418,0.505] | -0.002 [-0.029,+0.023] | 0.15 | -0.14 [-0.37,+0.07] | 0.38 |
| B | logit | 2010-12-06 | 4032 | 0.481 [0.437,0.525] | +0.008 [-0.009,+0.025] | 0.31 | -0.01 [-0.22,+0.22] | 0.63 |
| B | xgb | 2010-12-06 | 4032 | 0.492 [0.447,0.540] | +0.024 [-0.001,+0.047] | 0.20 | -0.12 [-0.32,+0.07] | 0.45 |
| B | ensemble | 2010-12-06 | 4032 | 0.489 [0.446,0.534] | +0.022 [+0.004,+0.040] | 0.22 | -0.09 [-0.29,+0.10] | 0.49 |
| A+B | logit | 2012-06-15 | 3647 | 0.462 [0.421,0.504] | -0.003 [-0.034,+0.029] | 0.09 | -0.20 [-0.47,+0.06] | 0.31 |
| A+B | xgb | 2012-06-15 | 3647 | 0.466 [0.420,0.511] | -0.008 [-0.034,+0.017] | 0.19 | -0.10 [-0.34,+0.12] | 0.45 |
| A+B | ensemble | 2012-06-15 | 3647 | 0.461 [0.417,0.503] | -0.004 [-0.031,+0.021] | 0.13 | -0.16 [-0.40,+0.06] | 0.35 |

## Addendum (data sources G1-G5, 7 configs x 3 models; deflated Sharpe uses all 30 trial Sharpes)
| config | model | OOS start | n | AUC [95% block CI] | paired AUC diff vs baseline [CI] | Sharpe | Sharpe diff vs B&H [CI] | deflated Sharpe |
|---|---|---|---|---|---|---|---|---|
| baseline | logit | 2008-12-04 | 4536 | 0.486 [0.447,0.527] | +0.000 [+0.000,+0.000] | 0.50 | +0.01 [-0.15,+0.18] | 0.84 |
| baseline | xgb | 2008-12-04 | 4536 | 0.479 [0.439,0.522] | +0.000 [+0.000,+0.000] | 0.39 | -0.09 [-0.28,+0.10] | 0.71 |
| baseline | ensemble | 2008-12-04 | 4536 | 0.481 [0.441,0.523] | +0.000 [+0.000,+0.000] | 0.44 | -0.04 [-0.19,+0.11] | 0.77 |
| G1 | logit | 2008-12-04 | 4536 | 0.488 [0.449,0.530] | +0.002 [-0.011,+0.015] | 0.46 | -0.02 [-0.17,+0.12] | 0.80 |
| G1 | xgb | 2008-12-04 | 4536 | 0.477 [0.437,0.518] | -0.002 [-0.016,+0.010] | 0.49 | +0.01 [-0.17,+0.19] | 0.83 |
| G1 | ensemble | 2008-12-04 | 4536 | 0.481 [0.440,0.522] | +0.000 [-0.015,+0.013] | 0.40 | -0.08 [-0.23,+0.06] | 0.72 |
| G2 | logit | 2008-12-04 | 4536 | 0.493 [0.454,0.536] | +0.007 [-0.003,+0.018] | 0.51 | +0.02 [-0.13,+0.17] | 0.85 |
| G2 | xgb | 2008-12-04 | 4536 | 0.472 [0.433,0.513] | -0.007 [-0.017,+0.003] | 0.39 | -0.10 [-0.24,+0.06] | 0.70 |
| G2 | ensemble | 2008-12-04 | 4536 | 0.481 [0.441,0.524] | +0.000 [-0.010,+0.011] | 0.43 | -0.06 [-0.21,+0.10] | 0.75 |
| G3 | logit | 2009-02-25 | 4481 | 0.476 [0.440,0.519] | -0.007 [-0.019,+0.005] | 0.40 | -0.03 [-0.19,+0.14] | 0.71 |
| G3 | xgb | 2009-02-25 | 4481 | 0.483 [0.444,0.522] | +0.004 [-0.011,+0.018] | 0.34 | -0.08 [-0.25,+0.09] | 0.63 |
| G3 | ensemble | 2009-02-25 | 4481 | 0.478 [0.441,0.519] | -0.001 [-0.013,+0.012] | 0.44 | +0.02 [-0.14,+0.18] | 0.78 |
| G4 | logit | 2009-06-16 | 4404 | 0.494 [0.455,0.533] | +0.009 [-0.003,+0.021] | 0.37 | -0.06 [-0.26,+0.13] | 0.68 |
| G4 | xgb | 2009-06-16 | 4404 | 0.498 [0.457,0.540] | +0.019 [+0.003,+0.035] | 0.28 | -0.16 [-0.37,+0.06] | 0.53 |
| G4 | ensemble | 2009-06-16 | 4404 | 0.496 [0.456,0.538] | +0.017 [+0.003,+0.030] | 0.44 | +0.00 [-0.22,+0.23] | 0.76 |
| G5 | logit | 2017-11-01 | 2293 | 0.454 [0.404,0.510] | -0.028 [-0.083,+0.027] | 0.23 | -0.35 [-0.75,+0.01] | 0.46 |
| G5 | xgb | 2017-11-01 | 2293 | 0.490 [0.437,0.548] | +0.019 [-0.041,+0.078] | 0.34 | -0.24 [-0.52,+0.04] | 0.59 |
| G5 | ensemble | 2017-11-01 | 2293 | 0.468 [0.417,0.525] | -0.007 [-0.059,+0.043] | 0.29 | -0.30 [-0.66,+0.05] | 0.53 |
| ALL | logit | 2009-06-16 | 4404 | 0.491 [0.452,0.530] | +0.006 [-0.013,+0.024] | 0.40 | -0.04 [-0.24,+0.17] | 0.71 |
| ALL | xgb | 2009-06-16 | 4404 | 0.483 [0.444,0.523] | +0.005 [-0.014,+0.023] | 0.41 | -0.03 [-0.23,+0.18] | 0.72 |
| ALL | ensemble | 2009-06-16 | 4404 | 0.486 [0.448,0.527] | +0.007 [-0.011,+0.025] | 0.41 | -0.03 [-0.24,+0.20] | 0.73 |

Total trials counted: 12 + 18 = 30 (baseline re-run in addendum counted again, conservative). Features were never selected by test results; all groups reported.

## Verdict against the pre-registered criterion (paired AUC CI > 0 AND absolute AUC CI lower bound > 0.5)
**No config succeeds.** Every absolute AUC is <= 0.498 and every absolute CI includes 0.5 (nothing is above chance; point estimates are mostly slightly below). Nominal paired-diff CIs excluding 0: B ensemble (+0.022 [+0.004,+0.040]), G4 xgb (+0.019 [+0.003,+0.035]), G4 ensemble (+0.017 [+0.003,+0.030]). With 21 config x model comparisons these are the expected number of nominal 5% hits (~1), they lift AUC only from ~0.48 to ~0.49-0.50, and none beat buy & hold in Sharpe (G4 xgb Sharpe diff -0.16; B ensemble -0.09). Deflated Sharpe ratios (0.3-0.85) show no strategy distinguishable from luck. Features with the biggest xgb gain (audjpy_ret_21, spy_shock_15, gpr_rel_252) are not evidence of skill given AUC does not improve. Central-bank-demand proxy: none available at daily/free level.

## Data sources
| source | URL | series | freq | lag used | start | downloaded? |
|---|---|---|---|---|---|---|
| Yahoo | query1/2.finance.yahoo.com | GDX, CL=F, AUDJPY=X, SLV, TIP, EEM, ^GSPC, CNY=X, BTC-USD, GDXJ, ^GVZ | daily | +1 day (cross_asset_lag) | GDX 2006-05, SLV 2006-04, GDXJ 2009-11, BTC 2014-09, rest 2004 | yes |
| FRED | fred.stlouisfed.org | DFII5, T5YIFR, DTWEXEMEGS, USEPUINDXD, STLFSI4, NFCI, DTWEXBGS, M2SL | daily/weekly/monthly | daily BDay+1 (EPU +2BD); weekly +7d; DTWEXEMEGS BDay+1, DTWEXBGS +7d; M2 +2 months | 2004-2006 | yes (latest vintage, not first release: approximation for revised series STLFSI4/NFCI/M2) |
| FRED | same | BAMLH0A0HYM2 (HY OAS) | daily | - | 2023-12 only | downloads but only 3 years -> not used |
| Caldara-Iacoviello GPR | www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls | GPRD | daily | +2 BD (assumed; file revision timing undocumented, so mild look-ahead risk from later revisions) | 1985 | yes |
| SPDR Gold Shares | www.spdrgoldshares.com (redirects to api.spdrgoldshares.com) | GLD tonnes | daily | - | - | NO: redirect target host blocked (403 from proxy) |
| LBMA | prices.lbma.org.uk/json/gold_pm.json, silver.json | PM auction prices | daily | - | - | NO: HTTP 403, retried after ~30 s, same |
| CBOE | cdn.cboe.com/api/global/us_indices/daily_prices/ | VIX3M, SKEW | daily | - | - | NO: 307 to cdn-api.cboe.com, blocked (403) |

## Literature (all found via search this session; abstracts/summaries only, full texts not read)
- Erb, C. & Harvey, C. (2013) "The Golden Dilemma", Financial Analysts Journal 69(4), 10-42; NBER WP 18706. https://www.nber.org/papers/w18706 — real gold price far above its long-run level and gold's weak inflation-hedge record; motivated `gld_real_dist_1260` (Set B).
- Baur, D. & Lucey, B. (2010) "Is Gold a Hedge or a Safe Haven? An Analysis of Stocks, Bonds and Gold", Financial Review 45(2), 217-229. https://econpapers.repec.org/RePEc:bla:finrev:v:45:y:2010:i:2:p:217-229 — gold is a stock hedge on average and a safe haven only for ~15 days after extreme equity shocks; motivated `spy_shock_15`, `gld_spy_corr_63`, stress group G2.
- Caldara, D. & Iacoviello, M. (2022) "Measuring Geopolitical Risk", American Economic Review 112(4) — from the data page https://www.matteoiacoviello.com/gpr.htm (the paper itself was not fetched; cited from my knowledge and the data page); motivated G1.
- Escribano & Granger (1998) "Investigating the relationship between gold and silver prices", Journal of Forecasting; and Hassani, Silva, Gupta & Segnon, "Forecasting the price of gold" (Applied Economics, 2015) — seen only as search snippets (https://e-archivo.uc3m.es/bitstream/10016/2558/2/investigating_escribano_JF_1998_ps.pdf): gold-silver error-correction can beat a random walk in sample, while many models fail to beat the random walk out of sample. Motivated the gold/silver ratio level (A).
Difference from my results: these papers document contemporaneous or in-sample relations (hedge/safe-haven correlations, cointegration, real-price mean reversion over decades). Here, with purged out-of-sample 10-day direction, none of the corresponding features adds reliable skill (AUC <= 0.50); a safe-haven effect lasting ~15 days is also too short/rare to show at monthly refits.

## Files
gold_quant/r3_feat.py, gold_quant/r3_feat_data.py, scripts/r3_feat.py (Set A/B run), scripts/r3_feat_data.py, reports/round3/r3_feat.md, r3_feat.json, r3_feat_data.json, r3_feat_prereg.md.

## Addendum 3 (post-review): sources that failed to download the first time
Pre-registered in `r3_feat_prereg.md` (addendum 3) before running. The SPDR archive and CBOE files had redirected to hosts
that were not allowed; once allowed, G6-G8 were built (`make_addendum3_features` in `gold_quant/r3_feat_data.py`) and run
with `python scripts/r3_feat_data2.py` (results in `r3_feat_data2.json`). 9 more trials. LBMA still refuses (HTTP 403 from
the site itself) and stays untested.

| group | model | first prediction | AUC [95% CI] | paired AUC vs baseline | Sharpe | Sharpe minus B&H [95% CI] | criterion met |
|---|---|---|---|---|---|---|---|
| G6 | logit | 2008-12-04 | 0.484 [0.445, 0.527] | -0.002 [-0.004, +0.001] | 0.52 | +0.03 [-0.14, +0.20] | no |
| G6 | xgb | 2008-12-04 | 0.476 [0.436, 0.518] | -0.003 [-0.007, +0.001] | 0.39 | -0.10 [-0.28, +0.08] | no |
| G6 | ensemble | 2008-12-04 | 0.478 [0.439, 0.521] | -0.003 [-0.005, -0.000] | 0.42 | -0.06 [-0.22, +0.09] | no |
| G7 | logit | 2008-12-04 | 0.483 [0.444, 0.525] | -0.003 [-0.008, +0.001] | 0.48 | -0.00 [-0.17, +0.17] | no |
| G7 | xgb | 2008-12-04 | 0.483 [0.443, 0.526] | +0.004 [-0.002, +0.011] | 0.40 | -0.08 [-0.26, +0.10] | no |
| G7 | ensemble | 2008-12-04 | 0.481 [0.442, 0.523] | +0.000 [-0.004, +0.004] | 0.43 | -0.06 [-0.20, +0.10] | no |
| G8 | logit | 2012-10-03 | 0.460 [0.418, 0.506] | +0.004 [-0.022, +0.029] | 0.11 | -0.14 [-0.37, +0.09] | no |
| G8 | xgb | 2012-10-03 | 0.468 [0.427, 0.512] | +0.004 [-0.018, +0.028] | 0.15 | -0.10 [-0.36, +0.16] | no |
| G8 | ensemble | 2012-10-03 | 0.462 [0.422, 0.508] | +0.008 [-0.013, +0.029] | 0.10 | -0.16 [-0.38, +0.05] | no |

Verdict: null. ETF flows (G6) and SKEW (G7) move AUC by less than 0.005 against the baseline on the same days. The VIX
term structure (G8) only starts predicting in 2012-10; its low Sharpe reflects that shorter, weaker window (the paired AUC
against the baseline on the same days is +0.004 to +0.008, CI spanning 0), not a harmful feature.

| source | URL | series | frequency | lag used | start | downloaded |
|---|---|---|---|---|---|---|
| SPDR Gold Trust archive | api.spdrgoldshares.com/api/v1/historical-archive?product=gld&exchange=NYSE&lang=en | tonnes of gold in GLD | daily | 1 trading day | 2004-11-18 | yes |
| CBOE | cdn.cboe.com/api/global/us_indices/daily_prices/SKEW_History.csv | SKEW | daily | 1 trading day | 1990-01-02 | yes |
| CBOE | same path, VIX and VIX3M | VIX, VIX3M | daily | 1 trading day | 1990 / 2009-09-18 | yes |
| LBMA | prices.lbma.org.uk/json/gold_pm.json | gold PM auction | daily | - | - | no (HTTP 403 from the site) |
