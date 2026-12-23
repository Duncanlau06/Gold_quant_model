# Round 4 audit

## Phase 1: data layer, features, harness (22-23 December 2026)

The audit met the test period with random scores and the three public strategies only. The first fitted models were evaluated on gold
(macro family, 00:06 UTC on the 23rd) while this was being written; nothing here uses them, and findings 3 and 4 touch their inputs.
Numbers: `r4_audit.json` (`python scripts/r4_audit.py --scale 8`; the default run takes about 5 minutes). Regression tests:
`tests/test_r4_audit.py`. File and line numbers refer to the code before the repairs.

**Verdict.** Nothing critical. The harness's arithmetic is right to the cent, and the 191 features survive 180 corrupted futures
with one exception (finding 3). The weak spot was `evaluate_panel`: it could answer question 3, and with it the adoption rule,
with yes for reasons that are not skill. Findings 1 to 7 were repaired before any panel test was run; see "Fixes verified".

### Moderate

1. **T-bill interest counts as skill** (`harness.py:380, 386`). `Panel.funded` is never used: funds, ETFs and indices are scored on
   total returns. On panels made unpredictable by random signs, plus real T-bill interest, a score that only knows the T-bill
   yield gets a mean IC of 0.029 and a timing Sharpe ratio of 0.24 (significant in 41% and 29% of the panels); over cash 0.002 and 0.01. In the real
   development data interest adds 0.028 to that score's mean IC (SHY 0.35, VFISX 0.25). *Fix:* a parameter `rf` (daily T-bill return): pass it
   to `forward_targets` when `funded`, and subtract `log1p(rf)` from the daily return in line 386. Tried on a scratch copy.
2. **The panel IC is biased for scores made of past prices** (`harness.py:384`). Ranks are demeaned over the whole test period, which
   links past and future returns negatively (compare Stambaugh 1999). With nothing predictable, 252-day momentum has a mean IC of
   -0.024 and reversal +0.024; reversal passes the 95% interval in 32% of the cases (69% at 756 days). The timing Sharpe ratio has no such bias:
   reversal passes in 5%.
   Also, blocks of 21 days are too short (table). *Fix:* blocks of `3 * horizon` in lines 210, 212 and 398, and a yes to question 3 only if the intervals
   of the mean IC **and** the timing Sharpe ratio are above zero.
3. **Positioning reports overtake a backlog** (`gold_specific.py:220-231`). Reports held back until 29 November 2013 (shutdown) and
   24 March 2023 (ION) lie inside the 4 to 156-week windows of later reports that are usable earlier. So 16 COT features use held-back
   rows on 15 test days (12-27 November 2013, 21-23 March 2023). `check_point_in_time` misses it: its six default cutoffs lie elsewhere.
   *Fix:* `return avail.cummax()`, as in `macro.release_dates`; then all 105 cutoffs in the delay windows pass. `data.py:481` has the same flaw.
4. **CPI, PPI and the Treasury statement can come after the 20th** (`macro.py:97-98, 105-106`). Closes at which the number was used too
   early: CPI of June 2014 (1), September 2014 (2), January 2015 (4), February 2015 (2), April 2015 (2); PPI of March 2010 (2); Treasury
   statement of September 2019 (4), 2021 (2), 2022 (1). Before the test period also CPI of January and February 2005 and January 2007, PPI
   of January 2008 and of January to March 2004 (up to 19). A true leak in 6 features, but tiny: 20 test days. *Fix:* the 27th
   (`months=1, days=26`) for `mac_cpi` and `mac_deficit`, and `SHUTDOWN_DELAYS` rows for the PPI of early 2004.
5. **Two positioning reports a week since 16 December 2026** (`gold_specific.py:238-240, 333-350`). Monday's positions now come on Wednesday
   and Wednesday's on Friday; both are in our files. Features count rows, so a "4-week change" becomes two weeks. The test period is
   unaffected, the 2027 holdout is not. *Fix:* keep the first report of a week in `cot_table`: `df[~df.index.to_period("W").duplicated()]`.
6. **Panel "skill" nobody can trade** (`harness.py:373-375`). In 1999-2008 seven managed or pegged currencies (CNY, INR, TWD, THB, SGD, KRW,
   DKK) have an IC of 0.16 for one-month momentum, the other markets 0.025: a third of the mean IC. Spot rates omit the forward discount.
   VWEHX's stale NAV follows the S&P 500 even two days later (correlation 0.18), beyond the reach of `skip=1`. *Fix:* leave the 8 mutual funds and
   these 7 currencies out of the skill test (80 markets remain; they may stay in training).
7. **Looks at the panel are not guarded** (`harness.py:367-371`, `r4_final.py:115-122`). `evaluate_panel` takes any numbers under a registered name,
   any number of times; `r4_final` keeps the last row; `precious=True` shows gold itself. `any()` over up to four agents turns the measured
   error of 5% per test into about 20%. *Fix:* the hash and `bugfix` rule of `evaluate_gold`, the first row, 98.75% intervals, and a check of `n_assets`.
8. **The volatility model was chosen on the test period** (`volatility.py:23`; rule in `r4_vol.md`: lowest QLIKE over the full sample), against section 2.
   Only the secondary `equal_weight_vol_forecast` uses it. *Fix:* say so next to its result.

### Minor

- `gld_skew_63d` and `vol_skew_63` are the same series, one with sign -1, one with 0. Drop one.
- The SPDR archive's closing price runs one day ahead until February 2005 (correlation with Yahoo's return 0.04, with the next day's 0.90). The
  one-day lag prevents a leak, but four `gld_*` features are wrong there. Take the close from the gold table (`gold_specific.py:268-281`).
- Signs from papers after 2008 (amendment 2): `evt_season_autumn`, `gld_skew_63d`, `gld_cot_oi_growth_13w`, `ms_gold_ret*`. For momentum an older source
  exists (Miffre and Rallis 2007; Erb and Harvey 2006).
- Built with hindsight and used from 2000: GPR (2018), EPU (2012), the Sahm rule, the re-estimated term premium.
- Live use cannot match the backtest: H.15 yields appear at 16:15 on the next business day, H.10 currencies on the following Monday at 16:15. The
  market rates were known, so no leak, but live inputs need another source (the Treasury posts its yields by 18:00 the same day).
- Signals trade at the close they are computed from. One close later, neutral has a Sharpe ratio of 0.49 instead of 0.53 and the champion 0.57
  instead of 0.58. Report the final model both ways. Letting weights drift between trades costs 0.01.
- `rotation_test` can return p = 0 (`harness.py:190`; use (1 + count) / (n + 1)). `feature_store` does not notice a stale `features.pkl`.
- `score_metrics` and `synthetic=True` allow unrecorded looks. Phase 2 will search the scripts for them.

### How often random scores look significant

Gold: real returns, 4,539 test days, 2,000 AR(1) scores per half-life in days, 2,000 that switch sign every 63 or 126 days (last two rows 500; sampling error up to 1.3 points).

| test | should be | 5 | 21 | 63 | 126 | 252 | switching |
|---|---|---|---|---|---|---|---|
| `sharpe_diff` against neutral, p < 0.05 | 5% | 0.4% | 1.3% | 2.4% | 2.7% | 3.1% | 1.7% / 1.8% |
| `sharpe_diff` against the champion, p < 0.05 | 5% | 0.0% | 0.0% | 0.0% | 0.1% | 0.2% | 0.1% / 0.0% |
| `rank_ic`, 21 days, p < 0.05 | 5% | 7.2% | 9.6% | 11.8% | 13.6% | 12.7% | 8.1% / 10.2% |
| the same with blocks of 63 days | 5% | 5.9% | 7.0% | 8.2% | 8.3% | 9.3% | 5.9% / 6.5% |
| `auc_interval` excludes 0.5 | 5% | 7.4% | 7.4% | 7.0% | 8.8% | 5.2% | 6.2% / 7.2% |
| `rotation_test`, p < 0.05 | 5% | 3.6% | 6.2% | 7.6% | 8.6% | 3.0% | 6.4% / 6.6% |

Panel: 95 real markets, 400 score matrices per number (independent across markets / half common / fully common).

| `evaluate_panel` | should be | half-life 5 | half-life 21 | half-life 126 |
|---|---|---|---|---|
| mean IC, p < 0.05 | 5% | 6.0% / 8.0% / 9.0% | 11.8% / 9.5% / 6.8% | 7.0% / 12.8% / 10.0% |
| mean IC, 95% interval above zero | 2.5% | 3.8% / 4.2% / 6.5% | 6.8% / 5.8% / 3.8% | 4.2% / 7.2% / 6.0% |
| the same with blocks of 63 days | 2.5% | 3.5% / 4.8% / 5.8% | 5.2% / 4.0% / 2.8% | 2.8% / 4.8% / 5.2% |
| timing Sharpe ratio, p < 0.05 | 5% | 4.8% / 4.0% / 4.8% | 7.5% / 4.8% / 4.8% | 6.5% / 6.5% / 8.0% |

- To beat 95% of random scores, an IC(21) on gold must exceed 0.075, 0.10, 0.12 and 0.125 at half-lives of 5, 21, 63 and 126 days.
- `sharpe_diff` is conservative: random timing loses 0.04 to 0.08 of Sharpe ratio to neutral, through costs and the cap.
- Adoption of a useless model: 1 to 5% through question 2. Its Sharpe and drawdown conditions alone are met by 6 to 16% of random scores, so
  if question 3 says yes, a model that knows nothing about gold is adopted about one time in seven.
- The protocol's standard error of 0.15 against the champion is right (0.15 to 0.17); against neutral it is 0.09.

### Checked and sound

- **Backtest.** A plain loop written from the protocol equals `score_metrics` for all five strategies, with missing days, a gap, a late start and an
  early end (gap below 0.0001 cents on one million dollars). Sharpe ratios: neutral 0.530, champion 0.578, buy and hold 0.480.
- **Off by one.** `forward_targets` (first missing label included), `sizing_vol`, `trainable` and `refit_schedule` agree with loops.
- **Look-ahead.** All raw values published after a cutoff were replaced by wrong ones: 75 cutoffs for all modules, 105 more in the delay windows for
  macro, positioning and events. Only finding 3 moved, while 173 of 191 columns did move after the cutoff.
- **Gold series.** GLD's 5,557 days are exactly the exchange's calendar, the last one is complete, the splice day carries the futures' return. Three closes
  since 2008 differ from the SPDR archive by more than 0.2%; in the largest (9 December 2013) the archive's own midpoint agrees with ours.
- **Panel prices.** 61 large jumps in the test period reverse the next day; all are known market events except RICE on 11 June 2020 (one bad print).
- **Closing times.** The S&P 500's correlation with Asian indices is 0.37 on the day `skip=1` leaves out and 0.01 on the first day counted.
- **Other release rules** (COT, H.4.1, claims, jobs, PCE, GDP, M2, GPR, EPU, term premium, VIX, MOVE, GVZ, SPDR archive) are late enough.
- **Deflated Sharpe ratio** equals the published formula. Pooling the long/short twins hardly moves the hurdle (0.331 to 0.333).

### What a sceptical referee can still object to

- *Trend family:* trend rules on gold ran on these 18 years in rounds 1-3 and did well. Show the result without it next to the headline.
- *Champion:* the best of 207 on the same days (deflated Sharpe ratio 0.85). That makes question 1 strict rather than lenient.
- *Deflated Sharpe ratio:* measures luck around zero, but the 207 trials average 0.39 because gold rose. Neutral, without a forecast, gets 0.80.
- *Sizing constants* (10%, slope 0.5) were set knowing gold's volatility and earlier rounds.
- *Panel universe:* chosen today from survivors, a third equities. If scores move together, 95 markets are worth about five independent ones.

### Not checked

Release dates only through search results and for some months (the BLS and ALFRED sites are not reachable from here); the effect of revised
instead of first-released values (needs vintages); FOMC and jobs dates only from memory; model files (phase 2).

Sources found by search: BLS releases for the months above and its note on the 2004 PPI delay; Treasury statements sm806, jy0428, jy1043; CFTC 9316-26,
9336-26, 6745-13; Federal Reserve H.15 and H.10 pages; Treasury yield curve methodology; matteoiacoviello.com/gpr.htm. Papers (record or abstract only): Bailey
and Lopez de Prado 2014, Stambaugh 1999, Miffre and Rallis 2007, Erb and Harvey 2006.

## Fixes verified (23 December 2026, 04:35 UTC)

Findings 1 to 7 are repaired, and the repairs hold. Finding 8 will be stated next to the result it concerns. The rates for question 3 were
measured (04:31 UTC) before the first panel test was recorded (04:33 UTC).

- **New panel measure.** A plain loop over days gives the same IC (8 digits) and Sharpe ratio (6 digits) for SHY, SPX, N225, SENSEX, EUR, CORN and HYG.
  `cash_returns()` is yesterday's T-bill yield / 252 on all 16,728 days since 1960, without gaps.
- **Question 3 without skill** (`--only question_3 --scale 2`; both 98.75% intervals above zero):

| scores without skill | cases | IC above 0 | timing Sharpe above 0 | question 3 says yes |
|---|---|---|---|---|
| random, real panel (three kinds, half-lives 5, 21, 126) | 900 | 1.0% | 0.6% | **0 of 900** |
| momentum and reversal over 21 to 756 days, made-up panels | 192 | 6.3% | 1.6% | **1 of 192** |
| reversal over 756 days alone | 24 | 29% | 0% | 0 of 24 |
| T-bill yield, made-up panels with interest | 24 | 0% | 0% | 0 of 24 |
| random + 1 (always long), panels with a premium of Sharpe 0.3 per market | 24 | 0% | 92% | 0 of 24 |
| reversal 756 + 1, the same panels | 24 | 25% | 4% | 1 of 24 |

  Neither half means anything alone: old losers push up the IC, a long position pushes up the Sharpe ratio. Quote both or none.
  The lower rows rest on 24 made-up panels, so their shares are rough (up to 9 points of standard error), and the 192 cases are not independent.
- **Guard.** Refused as intended: unregistered names, other scores without `bugfix`, precious metals, `version=1`, nine missing markets.
- **Features.** No leak at 24 cutoffs for all modules and at 73 more around the backlogs for the two repaired ones; no table runs backwards; no known
  release is used early; one positioning report a week; `features.pkl` equals a rebuild. The four tests that were expected to fail now pass.
- **Minor findings.** The archive's closing price and the p-value of `rotation_test` are repaired. The duplicate feature stays: it belongs to a
  registered configuration.
- **Gold.** Blocks of 63 days lower the error of the IC test from 7-14% to 6-9%, not to 5%. Read a p-value between 0.02 and 0.05 as weak.

Still open, all minor (`harness.py`, branch `is_test` of `evaluate_panel`):

- `horizon` and `skip` are not compared with the registration. Known scores can be evaluated at another horizon without a new ledger row.
  *Fix:* refuse unless `skip == 1` and `horizon` equals the registered one.
- Missing days are not noticed: scores for every second day were accepted. *Fix:* refuse if `n_obs` is below 90% of the days the eligible markets
  offer (full scores give 359,122). Until then, compare `n_obs` in the ledger.
- `synthetic=True` and another `reports` folder still allow unrecorded looks. Phase 2 will search the scripts for them.
