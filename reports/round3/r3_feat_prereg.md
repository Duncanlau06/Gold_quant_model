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

# ADDENDUM 3 — PRE-REGISTERED BEFORE TESTING (sources that failed to download in addendum 2; written 2026-12-17 before any model with them was run)
The two redirect hosts (api.spdrgoldshares.com, cdn-api.cboe.com) were allowed afterwards, so three sources that failed
before are now available. LBMA still refuses (HTTP 403 from the site itself, also with a browser user agent) and stays untested.
Same success criterion as above. Each group is tested on its own against the baseline, with logit, xgb and ensemble (9 trials).

- **G6 ETF flows** (SPDR Gold Trust historical archive, tonnes of gold in the trust, daily since 2004-11): `gld_flow_5`,
  `gld_flow_21` = log change in tonnes over 5 / 21 days. Rationale: investment demand through the largest gold ETF; flows are
  a widely cited gold driver (WGC). Published after the US close, so lagged one trading day.
- **G7 equity tail risk** (CBOE SKEW, daily since 1990): `skew_rel_252` = log(SKEW / its 252-day mean). Rationale: priced
  equity crash risk as a safe-haven demand proxy. CBOE closes at 4:15 pm, after GLD's close, so lagged one trading day.
- **G8 volatility term structure** (CBOE VIX and VIX3M, VIX3M since 2009-09): `vix_term` = log(VIX3M / VIX). Rationale:
  inverted term structure (stress) vs contango (calm). Lagged one trading day. Its late start moves the first prediction
  to about 2012-10, so it is compared with the baseline only on shared days.
