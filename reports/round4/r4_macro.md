# Round 4: macro family (agent `opus_macro`)

## Verdict
- **The primary shows no skill.** `bayes_groups` has a rank IC of +0.027 [-0.095, +0.134] with gold's next 21 days and a Sharpe
  ratio of 0.49, against 0.53 for the same sizing without any forecast. It enters the final model anyway, as registered.
- **The baseline that fits nothing did best**: `expected_signs`, IC +0.090, p = 0.084, Sharpe ratio 0.63. It misses its own criterion
  (p < 0.05) and I would not switch to it: it was negative in both development windows (-0.05 and -0.13), so its IC averages zero over the
  37 years since 1990; it is the best of three; and its inputs and signs were chosen in 2026.
- This was foreseeable: no design had a positive IC on gold in 2000-2008, and the registration says so.

## Results in the test period (4 December 2008 to 21 December 2026, 4,539 days, nothing missing)
Each configuration was recorded three times, always with the same settings. Run 1 used positioning, CPI, PPI and Treasury figures before their
publication on 35 test days (found by the audit) and intervals that were too narrow. Run 2 corrected both (blocks of 63 days). Run 3 also keeps the
disaggregated positioning report out until its first publication (220 test days). **Run 3 counts.**

| configuration | run | IC(21) [95%] p | Sharpe | gain vs neutral [95%] p | timing p | max. drawdown |
|---|---|---|---|---|---|---|
| **`bayes_groups` (primary)** | 1 | +0.028 [-0.062, +0.121] 0.28 | 0.500 | -0.030 [-0.182, +0.116] 0.65 | 0.45 | -39.2% |
| | 2 | +0.027 [-0.095, +0.134] 0.37 | 0.494 | -0.036 [-0.182, +0.110] 0.69 | 0.48 | -39.6% |
| | **3** | **+0.027 [-0.095, +0.134] 0.36** | **0.489** | **-0.041, 0.71** | **0.50** | **-40.0%** |
| `expected_signs` | 1 | +0.088 [-0.007, +0.187] 0.038 | 0.638 | +0.108 [-0.083, +0.295] 0.13 | 0.10 | -29.4% |
| | 2 | +0.088 [-0.036, +0.194] 0.085 | 0.631 | +0.101 [-0.088, +0.287] 0.14 | 0.10 | -29.9% |
| | **3** | **+0.090 [-0.034, +0.195] 0.084** | **0.633** | **+0.103, 0.14** | **0.09** | **-29.8%** |
| `shrunk_slopes` | 1 | +0.050 [-0.044, +0.149] 0.15 | 0.551 | +0.021 [-0.114, +0.155] 0.40 | 0.28 | -38.1% |
| | 2 | +0.049 [-0.080, +0.149] 0.26 | 0.551 | +0.021 [-0.113, +0.152] 0.39 | 0.27 | -37.8% |
| | **3** | **+0.054 [-0.077, +0.154] 0.23** | **0.547** | **+0.017, 0.42** | **0.30** | **-37.8%** |

Same days: neutral 0.530 (drawdown -35.2%), champion 0.578 (-29.0%), buy and hold 0.480 (-45.6%). In runs 2 and 3 all three miss
their registered criteria; in run 1 `expected_signs` met its own on paper (p = 0.038).
A second check without any bootstrap: on 4,000 random-walk prices the scores of run 2 reach their recorded IC in 35%, 8.9% and 24%
of the cases. (The audit compared run 3 with random scores of the same persistence: 35%, 13% and 26%.) The best of three looks as good as `expected_signs` in 18%. An IC below 0.11 cannot be told from luck here.

## What was built
- **Inputs:** 167 of the 191 features in 40 economic groups. Left out: 11 in the two groups on gold's own trend (the trend family covers it), 12
  that repeat gold's past return under another name (rank correlation of at least 0.60 before December 2008), and one duplicate.
- **Transformation:** z-score against the feature's own past five years, clipped at 3. The spread may not fall below half its usual value, or a
  policy rate held at zero would turn tiny moves into large scores.
- **`bayes_groups`:** Bayesian linear regression. Prior: every coefficient is zero on average, all features together explain 2% of a month's
  variance, and each group has the same share of that, however many versions of one idea it contains. No expected sign is used.
- **`expected_signs`:** average of sign x z within 13 groups, then across them. Nothing is fitted.
- **`shrunk_slopes`:** the version in the brief. One slope per feature, shrunk towards sign x 0.03 with a prior worth 400 months, zero where
  the data contradict a sign, then averaged within and across groups.
- All forecast 21 days, refit every 21 days on an expanding window, and train only on outcomes known a business day earlier.
- **Longer history:** training starts in December 1983. Before 30 August 2000 gold's return is replaced by 0.20 x mining index (XAU) - 0.10 x
  S&P 500 + 0.37 x bullion fund CEF (0.43 and -0.28 without CEF before 1986). In 2000-2008 it has a correlation of 0.85 with gold's 21-day
  returns (0.78 without CEF). Its drift is set by the BLS export price of gold. These rows count 0.6. It fails in October 1987.

## Expected signs and amendment 2
The store has 54 signs. Ten belong to the excluded trend groups (the `ms_gold_*` and `ms_goldfx_*` features). I set six to zero before registration:

| feature | reason |
|---|---|
| `evt_season_autumn` | rests on Baur (2013) |
| `gld_cot_oi_growth_13w` | rests on Hong and Yogo (2012, working paper 2011) |
| `gld_skew_63d` | rests on Fernandez-Perez et al. (2018) |
| `mac_ffr_chg_126`, `mac_ffr_chg_252` | opportunity cost says -1, Jensen, Johnson and Mercer (2000) found the opposite for commodities |
| `mac_policy_path_2y_ffr` | a level that is already in prices; the term premium argues the other way |

**The audit's question.** All four names it lists were out before registration. I went through the remaining 38 one by one. None takes its sign from
a paper published after December 2008:

| features | source of the sign |
|---|---|
| dollar (6), currencies of buyers and havens (3) | Capie, Mills and Wood (2005); Ghosh et al. (2004) |
| real yields (3), Treasury returns (2), 2-year yield (1), money and central-bank assets (5) | Frankel (2006); Ghosh et al. (2004) |
| inflation and expected inflation (5) | Ghosh et al. (2004); Chaudhry, Christie-David and Koch (2000) |
| claims, unemployment, Sahm indicator, payrolls (4) | Chaudhry, Christie-David and Koch (2000): good news on the economy lowers gold |
| stock-market fear (1), policy uncertainty, geopolitical risk (2) | haven: Baur and Lucey (working paper 2006); Hillier, Draper and Faff (2006) |
| hedgers' positions (2); season (1) | De Roon, Nijman and Veld (2000); Heston and Sadka (2008, for stocks) |
| yield gaps to Germany and Japan (2), deficit (1) | textbook reasoning only (dollar; debasement), no paper |

A stricter reading also bars inputs that did not exist yet. Five would go: `mac_epu_rel_1y` (index from about 2012), `mac_gpr_rel_1y` (2018), `mac_sahm`
(2019), `mac_netliq_13w` (in use since the Fed's asset purchases) and `gld_cot_producer_net_z` (report published from September 2009).
**Descriptive, before December 2008 only:** without them the IC is -0.059 instead of -0.049 (1990-2000) and -0.125 instead of -0.128 (2000-2008).
The registered result stays as it is.

## Development on gold (19 variants)
IC(21) on the stand-in (January 1990 to August 2000), on gold (to November 2008) and pooled; the difference from the default with its bootstrap
standard error; and the IC against monthly BLS gold-ore prices, which owe nothing to mining shares. Corrected features.

| variant | stand-in | gold | pooled | minus default (se) | BLS 1990-2000 | BLS 2000-2008 |
|---|---|---|---|---|---|---|
| `expected_signs` | -0.049 | -0.128 | -0.087 | -0.057 (0.035) | -0.08 | -0.21 |
| ... z-scores on all past data | -0.022 | -0.117 | -0.030 | +0.000 (0.036) | -0.02 | -0.21 |
| ... averaged over 10 themes as well | -0.131 | -0.121 | -0.115 | -0.085 (0.038) | -0.11 | -0.22 |
| shrunk slopes, prior of 60 months | +0.034 | -0.132 | +0.010 | +0.040 (0.023) | -0.01 | -0.20 |
| **`shrunk_slopes`, 400 months (default)** | -0.030 | -0.131 | -0.030 | | -0.07 | -0.21 |
| ... 1,100 months | -0.047 | -0.128 | -0.059 | -0.029 (0.020) | -0.08 | -0.21 |
| ... z-scores on all past data (passes) | +0.012 | -0.114 | +0.014 | +0.044 (0.017) | -0.02 | -0.18 |
| ... only features with a sign | -0.026 | -0.136 | -0.065 | -0.035 (0.019) | -0.07 | -0.20 |
| ... no groups | -0.039 | -0.132 | -0.028 | +0.002 (0.015) | -0.04 | -0.19 |
| ... themes | -0.078 | -0.106 | -0.049 | -0.019 (0.023) | -0.04 | -0.17 |
| ... trained on gold only (from 2003) | | -0.135 | | -0.031 (0.050) | | -0.27 |
| one slope per group | -0.029 | -0.147 | -0.068 | -0.038 (0.021) | -0.06 | -0.21 |
| equal weights, only the direction learned (passes) | +0.003 | -0.058 | +0.028 | +0.058 (0.023) | -0.05 | -0.13 |
| ridge | +0.060 | -0.080 | +0.003 | +0.033 (0.051) | +0.03 | -0.10 |
| partial least squares, 1 component | +0.020 | -0.033 | +0.020 | +0.050 (0.052) | -0.01 | -0.03 |
| partial least squares, 2 components | +0.099 | -0.023 | +0.025 | +0.055 (0.060) | +0.06 | -0.02 |
| Bayesian regression around the expected signs | -0.013 | -0.113 | -0.045 | -0.015 (0.028) | -0.04 | -0.19 |
| **`bayes_groups`: the same without signs (passes)** | +0.045 | -0.083 | +0.028 | +0.058 (0.044) | 0.00 | -0.10 |
| average of slopes, ridge and 2 components | +0.048 | -0.098 | -0.009 | +0.021 (0.040) | +0.03 | -0.13 |

- **Nothing here is evidence of skill.** On 100 random-walk prices with the real features (run before the corrections) the primary's IC averages 0.00,
  so the method is not biased, and its spread is 0.09 in either window. On gold 2000-2008 all 19 had a lower Sharpe ratio than neutral.
- **How the primary was chosen.** Rule written before the first run: keep the default unless a variant is better in both windows and by more than one
  standard error in the pooled one. Three passed. The rule had no tie-break. I took the evidence from other markets, below, *after* seeing
  these numbers, and the last three variants were added after the first run. So the choice is partly data-driven, on data before 2008.

## Development on other markets
The same designs without expected signs, on the 75 tradable non-precious markets with enough history, returns over T-bills. 15 rows were run (10 designs,
2 averages, 3 built on a market's own 63-day move); the others are in the `.json`.

| design | mean IC 1993-2008 (se) | minus default (se) | 1993-2000 | 2001-2008 | timing Sharpe [95%] |
|---|---|---|---|---|---|
| shrunk slopes, 400 months (default) | +0.044 (0.021) | | -0.019 | +0.060 | 0.33 [-0.18, 0.84] |
| ... z-scores on all past data (passed on gold) | +0.040 (0.018) | -0.004 (0.015) | +0.002 | +0.041 | 0.25 [-0.21, 0.75] |
| equal weights, only the direction learned (passed on gold) | +0.042 (0.018) | -0.002 (0.007) | -0.017 | +0.060 | 0.37 [-0.13, 0.84] |
| **`bayes_groups` (passed on gold)** | +0.048 (0.020) | +0.004 (0.003) | -0.009 | +0.060 | 0.37 [-0.15, 0.88] |
| ridge | +0.048 (0.018) | +0.004 (0.013) | -0.001 | +0.052 | 0.37 [-0.11, 0.85] |
| partial least squares, 2 components | +0.046 (0.017) | +0.002 (0.017) | +0.013 | +0.045 | 0.36 [-0.10, 0.87] |
| the market's own past move as implied by the macro features | +0.066 (0.034) | +0.022 (0.025) | -0.019 | +0.077 | 0.55 [0.01, 1.04] |

- **The tie-break is thin.** I chose on the measure used before the audit (90 markets, total returns): `bayes_groups` +0.006 (se 0.0024) over the default,
  the other two that had passed -0.003 and -0.005. The corrected measure keeps the order, but the margin falls from 2.5 to 1.6 standard errors.
- Macro features said something about other markets only in 2001-2008, when most moved with one cycle. The interval of the timing Sharpe ratio
  of `bayes_groups` includes zero, so by the standard of the protocol's question 3 this is not skill.

## What the primary learned (descriptive, read after the evaluation)
- Its forecasts are small: their spread is 0.02 to 0.04 of a month's standard deviation, so the model itself expects an IC of 2 to 4%.
- Largest shares: growth, dollar and volatility in 2008; money, debt and rates since 2015 (deficit, foreign custody holdings, funds rate).
- Its coefficients agree with the expected sign for 26% of the 38 features in December 2008 and 47% in December 2026: no better than a coin.
  The rank correlation of its first and last weights is 0.52.

## Problems found
- **Mine, before registration:** cross-products of features that start at different dates were wrong in all joint fits. All tables use the corrected
  code, and a brute-force test covers it. The tests caught nine deliberate errors put into a copy of the module, one only after I tightened a test.
- **In the feature store, fixed after run 2:** the CFTC published the disaggregated positioning report from [4 September 2009](https://www.cftc.gov/PressRoom/PressReleases/5710-09) and
  its history on [20 October 2009](https://www.cftc.gov/PressRoom/PressReleases/5737-09). `gld_cot_mm_net_z`, `gld_cot_mm_net_chg4` and `gld_cot_producer_net_z` had used it from December 2008.

## Weaknesses
- **Power.** With 216 independent months, a true IC of 0.05 would be missed four times out of five.
- **Hindsight.** Features and signs were written in 2026 by people who know what moved gold after 2008. This favours `expected_signs` most, but it
  reaches the primary too: its largest weight in December 2008 is on `evt_season_autumn`, whose months come from a paper of 2013, and policy
  uncertainty, an index first published around 2012, is among its five largest.
- **Score scale.** `to_score` gives every forecast the same spread. A model that expects an IC of 2% trades as boldly as a good one, and it
  has a fifth of the final model. A fixed rule, so not changed, but it is why a family without skill costs something.
- Data are today's vintages, not first releases. GLD flows, managed money and implied volatility have few training rows.

## Reproduce
`OMP_NUM_THREADS=1 python scripts/r4_macro.py <stage>`: `dev`, `signs`, `check`, `evaluate`, `calibrate`, `describe` (1 minute each), `panel`, `null` (7 each);
`register` ran once. Numbers: `r4_macro.json`. Tests: `python -m pytest -q tests/test_r4_models_macro.py` (16, about 15 seconds, no network).

## Sources (found by search; records, abstracts or summaries only, no full text read)
Signs: [Baur 2013](https://econpapers.repec.org/RePEc:eee:riibaf:v:27:y:2013:i:1:p:1-11); [Baur and Lucey 2006](https://econpapers.repec.org/RePEc:iis:dispap:iiisdp198); [Capie, Mills and Wood 2005](https://econpapers.repec.org/RePEc:eee:intfin:v:15:y:2005:i:4:p:343-352); [Chaudhry, Christie-David and Koch 2000](https://ideas.repec.org/a/eee/jebusi/v52y2000i5p405-421.html); [De Roon, Nijman and Veld 2000](https://econpapers.repec.org/RePEc:bla:jfinan:v:55:y:2000:i:3:p:1437-1456); [Fernandez-Perez, Frijns, Fuertes and Miffre 2018](https://econpapers.repec.org/RePEc:eee:jbfina:v:86:y:2018:i:c:p:143-158); [Frankel 2006](https://www.nber.org/papers/w12713); [Ghosh, Levin, Macmillan and Wright 2004](https://econpapers.repec.org/RePEc:eme:sefpps:eb043380); [Heston and Sadka 2008](https://econpapers.repec.org/RePEc:eee:jfinec:v:87:y:2008:i:2:p:418-445); [Hillier, Draper and Faff 2006](https://ideas.repec.org/a/taf/ufajxx/v62y2006i2p98-106.html); [Hong and Yogo 2012](https://econpapers.repec.org/RePEc:eee:jfinec:v:105:y:2012:i:3:p:473-490); [Jensen, Johnson and Mercer 2000](https://ideas.repec.org/a/wly/jfutmk/v20y2000i5p489-506.html).
Why persistent inputs mislead: [Ferson, Sarkissian and Simin 2003](https://econpapers.repec.org/RePEc:bla:jfinan:v:58:y:2003:i:4:p:1393-1413). Shrinking and averaging forecasts: [Campbell and Thompson 2008](https://econpapers.repec.org/RePEc:oup:rfinst:v:21:y:2008:i:4:p:1509-1531); [Rapach, Strauss and Zhou 2010](https://econpapers.repec.org/RePEc:oup:rfinst:v:23:y:2010:i:2:p:821-862). Positioning report: CFTC [explanatory notes](https://www.cftc.gov/MarketReports/CommitmentsofTraders/DisaggregatedExplanatoryNotes/index.htm) and [release 5737-09](https://www.cftc.gov/PressRoom/PressReleases/5737-09).
