# Round 4: volatility features and the sizing forecast (agent `sonnet_vol`)

## Forecasts compared (declared before any of them was scored)
Target: mean squared daily log return of gold over the next 21 days (5 days as a robustness check).
All refit every 21 days on an expanding window of realised labels, first forecast 2008-12-04.
Daily variance in HAR terms: Garman-Klass plus overnight gap on GLD days; squared close-to-close
return (floored at 5% of its 22-day mean) on the futures days before 2004-11-18.

1. `ewma`: RiskMetrics, 0.94.
2. `har`: daily, weekly, monthly log realised variance.
3. `har_gvz`: plus log GVZ variance; plain HAR until 756 training rows have GVZ.
4. `shar`: HAR plus signed variation (5 and 22 days) and negative returns (1 and 5 days).
5. `har_iv_ridge`: HAR plus log GVZ, VIX and MOVE, ridge on standardised columns with penalty
   0.01 x training rows (fixed, not tuned); columns enter once they have 756 training rows.
6. `gjr`: GJR-GARCH(1,1), Gaussian quasi-likelihood (scipy).
7. `average`: equal-weight mean of the log forecasts of 1-6.

The pooled HAR is not run: data/r4/panel.pkl did not exist when this list was written. Rule for `vol_forecast` (from the brief): lowest full-period QLIKE among those that beat EWMA with
Diebold-Mariano p < 0.05. That choice is made on test-period accuracy, so its margin is optimistic.

## Verdict
- `vol_forecast` uses **`har_gvz`** (HAR plus GVZ, extended history), the lowest QLIKE under the rule.
- **Round 2's best is not beaten.** On July 2011 to November 2026, QLIKE is 0.2135 against 0.2137 for
  round 2's HAR+GVZ rebuilt on the same days (Diebold-Mariano p = 0.48; round 2 reported 0.214). This
  is the same model with more training history, and the difference is noise.
- None of `shar`, `har_iv_ridge`, `gjr` or `average` beats HAR+GVZ; ridge and GJR are significantly worse.
- All six non-EWMA forecasts beat EWMA significantly. For sizing, the gain over EWMA is the real one.
  It is a gain in forecast accuracy; round 2 (7.2) found that a better forecast did not improve the
  overlay. No strategy return was computed here.

## Scores (QLIKE, lower is better; p from Diebold-Mariano, lags = horizon)
Full period, signals 2008-12-04 to 2026-11-19, n = 4518, 21 days:

| forecast | QLIKE | p vs EWMA | p vs HAR+GVZ |
|---|---|---|---|
| ewma | 0.2668 | | <0.001 |
| har | 0.2098 | 0.008 | 0.45 |
| har_gvz | **0.1997** | <0.001 | |
| shar | 0.2014 | 0.002 | 0.89 |
| har_iv_ridge | 0.2092 | <0.001 | 0.010 (worse) |
| gjr | 0.2183 | 0.005 | 0.042 (worse) |
| average | 0.2032 | <0.001 | 0.56 |

Round 2's period, 2011-07-05 to 2026-11-19, n = 3869, 21 days:

| forecast | QLIKE | p vs EWMA | p vs HAR+GVZ | p vs round 2 |
|---|---|---|---|---|
| ewma | 0.2869 | | <0.001 | <0.001 |
| har | 0.2253 | 0.013 | 0.45 | 0.46 |
| har_gvz | 0.2135 | <0.001 | | 0.48 |
| shar | 0.2174 | 0.004 | 0.78 | 0.79 |
| har_iv_ridge | 0.2231 | <0.001 | 0.024 | 0.027 |
| gjr | 0.2350 | 0.009 | 0.041 | 0.046 |
| average | 0.2182 | <0.001 | 0.50 | 0.53 |
| round 2 HAR+GVZ (rebuilt) | 0.2137 | <0.001 | 0.48 | |

5-day horizon (robustness), 2008-12-04 to 2026-12-14, n = 4534:

| forecast | QLIKE | p vs EWMA | p vs HAR+GVZ |
|---|---|---|---|
| ewma | 0.4078 | | <0.001 |
| har | 0.3820 | 0.002 | 0.08 |
| har_gvz | **0.3610** | <0.001 | |
| shar | 0.3755 | <0.001 | 0.17 |
| har_iv_ridge | 0.3649 | <0.001 | 0.08 |
| gjr | 0.3868 | 0.002 | 0.030 |
| average | 0.3660 | <0.001 | 0.53 |

By calendar year (21 days; 2008 is December only, 2026 ends 19 November). `har_gvz` (gvz) beats
EWMA in 17 of 19 years (not 2017 or 2026):

| year | ewma | har | gvz | shar | ridge | gjr | avg | year | ewma | har | gvz | shar | ridge | gjr | avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2008 | .187 | .048 | .048 | .071 | .116 | .238 | .101 | 2018 | .116 | .153 | .091 | .157 | .085 | .161 | .109 |
| 2009 | .090 | .086 | .086 | .072 | .101 | .086 | .080 | 2019 | .165 | .146 | .136 | .126 | .145 | .150 | .125 |
| 2010 | .191 | .131 | .131 | .121 | .137 | .137 | .133 | 2020 | .789 | .505 | .474 | .473 | .494 | .550 | .524 |
| 2011 | .319 | .230 | .242 | .189 | .304 | .221 | .238 | 2021 | .115 | .123 | .088 | .102 | .085 | .097 | .094 |
| 2012 | .179 | .190 | .146 | .186 | .155 | .171 | .162 | 2022 | .148 | .113 | .088 | .111 | .092 | .103 | .097 |
| 2013 | .909 | .538 | .773 | .579 | .768 | .627 | .670 | 2023 | .248 | .160 | .164 | .182 | .171 | .191 | .173 |
| 2014 | .211 | .163 | .115 | .160 | .114 | .154 | .136 | 2024 | .140 | .108 | .089 | .101 | .084 | .093 | .088 |
| 2015 | .097 | .094 | .075 | .096 | .085 | .095 | .080 | 2025 | .480 | .355 | .299 | .282 | .303 | .373 | .335 |
| 2016 | .176 | .144 | .126 | .141 | .149 | .143 | .138 | 2026 | .383 | .395 | .429 | .408 | .443 | .417 | .395 |
| 2017 | .063 | .174 | .078 | .172 | .083 | .182 | .108 |  |  |  |  |  |  |  |   |

## Features: 30, in `gold_quant/r4/volatility.py`
Chosen for economic reasons; none was compared with gold's return direction. Sign is +1 only for
`vol_vix_rel_252` (safe haven, from theory, no paper checked in this session) and 0 for the rest.

| features | first value |
|---|---|
| realised volatility 5, 21, 63, 252 and their three ratios; vol of vol | 2000-09 to 2001-08 |
| up and down semivolatility 21; signed variation 21 and 63 | 2000-09 to 2000-11 |
| jump share 63, skew 63, kurtosis 63, largest fall 21, range compression | 2000-09 to 2001-09 |
| overnight share of variance (GLD days only) | 2005-02 |
| VIX and SKEW against 1-year means, VIX 5-day change | 2000-08 |
| MOVE 21-day change; MOVE against 1-year mean | 2002-12; 2003-11 |
| OVX against 1-year mean | 2008-05 |
| GVZ level, 5-day change, implied minus realised, GVZ against VIX | 2008-06 |
| GVZ against 1-year mean | 2009-06 |
| VIX term structure (VIX3M / VIX) | 2009-09 |

External indices are usable from the next business day. Look-ahead check (`build_module`): passed. `vol_forecast` prefix invariance (2015-06-30,
2022-03-15): passed. The saved series runs 2008-12-04 to 2026-12-21 (4539 days, no gaps; mean 16.2%,
range 8.2% to 37.6%), in `reports/cache/r4/scores/sonnet_vol__vol_forecast.csv`.

## Weaknesses
- The forecast was picked on test-period accuracy (the brief's rule); six candidates were compared.
  It is a benchmark named in advance by the brief, so the selection effect is probably small.
- Until mid-2011 `har_gvz` is plain HAR (fewer than 756 training rows with GVZ).
- Before November 2004 the daily variance term is a squared close return, a much noisier measure; the
  floor on it (5% of the 22-day mean) is my choice and was not varied.
- The target uses close-to-close returns, so it is noisy. Yahoo's index histories and the CBOE VIX3M file are today's vintage. VIX3M is read through
  `load_cboe`, which has no refresh option.
- The pooled HAR was not tried; ridge penalty and GARCH bounds were fixed without tuning; the GARCH
  fit uses Nelder-Mead, which can stop short of the optimum.

## Reproduce
`OMP_NUM_THREADS=1 python scripts/r4_vol.py` (seconds with cached data; writes the json and score
file). Tests: `python -m pytest tests/test_r4_volatility.py`.
