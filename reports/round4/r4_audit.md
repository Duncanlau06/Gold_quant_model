# Round 4 audit

Numbers: `r4_audit.json`, written by `python scripts/r4_audit.py` (`--scale 8` for phase 1). Regression tests: `tests/test_r4_audit.py`.

## Phase 1: data layer, features, harness (22-23 December 2026)

Only random scores and the three public strategies met the test period. **Verdict:** nothing critical. The harness's arithmetic is right to the
cent, and the 191 features survived 180 corrupted futures with one exception (finding 3). The weak spot was `evaluate_panel`: it could answer
question 3 with yes for reasons that are not skill. Findings 1 to 7 were repaired and checked before any panel test was recorded.

### Moderate

1. **T-bill interest counted as skill** in `evaluate_panel`. On panels made unpredictable by random signs, plus real interest, a score that only knows
   the T-bill yield had a mean IC of 0.029 and a timing Sharpe ratio of 0.24, significant in 41% and 29% of the panels. *Now:* returns over T-bills.
2. **The panel IC favours reversal.** Ranks over a fixed period link past and future returns negatively (compare Stambaugh 1999). With nothing to
   predict, 252-day reversal had a mean IC of +0.024 and passed the 95% interval in 32% of the cases (69% at 756 days), its timing Sharpe
   ratio in 5%. Blocks of 21 days were too short as well. *Now:* blocks of 63 days, and question 3 needs both measures.
3. **Positioning reports overtook a backlog.** Reports held back until 29 November 2013 and 24 March 2023 entered the windows of later reports that
   were usable earlier: 16 features on 15 test days. *Now:* no report counts before an older one.
4. **CPI, PPI and the Treasury statement were used too early** in nine months of the test period: 6 features, 20 test days, at most 4 closes (19 closes
   in early 2004). *Now:* the 27th of the next month.
5. **Two positioning reports a week since 16 December 2026.** Windows count reports, so a "4-week change" would have become two weeks in the 2027
   holdout. *Now:* the first report of a week counts.
6. **Panel "skill" nobody can trade.** In 1999-2008 seven managed currencies had an IC of 0.16 for one-month momentum, the other markets 0.025; spot
   rates omit the forward discount. A bond fund's stale price followed the S&P 500 two days later. *Now:* these 7 and the 8 mutual funds do not count.
7. **Looks at the panel were not guarded.** Any scores, any number of times, gold included; four tests at 5% make 20%. *Now:* one set of scores per
   name, the registered horizon, at least 90% of the days and markets, no precious metals, 98.75% intervals.
8. **The volatility model was chosen on the test period** (`r4_vol.md`: lowest QLIKE over the full sample), against section 2 of the protocol. Only the
   secondary `equal_weight_vol_forecast` uses it. *Open:* say so next to its result.

### Minor

- Repaired: the SPDR archive's closing price ran a day ahead until February 2005; `rotation_test` could return p = 0.
- `gld_skew_63d` and `vol_skew_63` are the same series. It stays, because a registered configuration contains it; the macro family leaves one out.
- Signs from papers after 2008 (amendment 2): `evt_season_autumn`, `gld_skew_63d`, `gld_cot_oi_growth_13w`, `ms_gold_ret*`. For momentum an older source
  exists (Miffre and Rallis 2007; Erb and Harvey 2006).
- Built with hindsight and used from 2000: GPR (2018), EPU (2012), the Sahm rule, the re-estimated term premium.
- Live use cannot match the backtest: H.15 yields appear at 16:15 on the next business day, H.10 currencies on the following Monday. The market rates were
  known, so no leak, but live inputs need another source (the Treasury posts its yields by 18:00 the same day).
- Signals trade at the close they are computed from. Report the final model also one close later. Weights that drift between trades cost 0.01.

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

### Question 3 without skill

The repaired test, both 98.75% intervals above zero (`--only question_3 --scale 2`, measured before the first panel test was recorded):

| scores without skill | cases | IC above 0 | timing Sharpe above 0 | question 3 says yes |
|---|---|---|---|---|
| random, real panel (three kinds, half-lives 5, 21, 126) | 900 | 1.0% | 0.6% | **0 of 900** |
| momentum and reversal over 21 to 756 days, made-up panels | 192 | 6.3% | 1.6% | **1 of 192** |
| reversal over 756 days alone | 24 | 29% | 0% | 0 of 24 |
| T-bill yield, made-up panels with interest | 24 | 0% | 0% | 0 of 24 |
| random + 1 (always long), panels with a premium of Sharpe 0.3 per market | 24 | 0% | 92% | 0 of 24 |
| reversal 756 + 1, the same panels | 24 | 25% | 4% | 1 of 24 |

Neither half means anything alone: old losers push up the IC, a long position pushes up the Sharpe ratio. Quote both or none. The lower rows rest on 24
made-up panels, so their shares are rough. On gold, blocks of 63 days lower the error of the IC test from 7-14% to 6-9%, not to 5%.

### Checked and sound

- **Backtest.** A plain loop written from the protocol equals `score_metrics` for all five strategies, with missing days, a gap, a late start and an
  early end (gap below 0.0001 cents on one million dollars). Sharpe ratios: neutral 0.530, champion 0.578, buy and hold 0.480.
- **Off by one.** `forward_targets` (first missing label included), `sizing_vol`, `trainable` and `refit_schedule` agree with loops.
- **Look-ahead.** All raw values published after a cutoff were replaced by wrong ones: 75 cutoffs for all modules, 105 more in the delay windows for
  macro, positioning and events. Only finding 3 moved, while 173 of 191 columns did move after the cutoff.
- **Gold series.** GLD's 5,557 days are exactly the exchange's calendar, the last one is complete, the splice day carries the futures' return. Three closes
  since 2008 differ from the SPDR archive by more than 0.2%; in the largest (9 December 2013) the archive's own midpoint agrees with ours.
- **After the repairs.** No leak at 24 cutoffs for all modules and 73 more around the backlogs; no known release is used early; `features.pkl` equals a
  rebuild; a plain loop gives the new panel measure for 7 markets; the guard refuses what it should.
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

## Phase 2: the registered models

### Part A: panel and macro family (23 December 2026)

**Verdict.** No leak and no unrecorded look at returns found; every ledger row that counts is reproduced. Neither family shows skill, and both reports say so. A few
sentences claim more than the numbers support. Nothing calls for another evaluation.

**Leaks: none** (`--only model_leaks`). Everything that became public after a cut was replaced by wrong numbers, then the final configurations ran again.

- *Panel, real panel, full configuration.* Cuts: 30 October 2012 (New York closed, other markets open) and 15 December 2016 (four business days after a
  refit). Of 26,517 scores per configuration before the cuts none changed; later ones moved by 0.5 to 1.1 on average.
- *Macro, from raw tables to scores.* Cuts: 19 October 2009, 30 October 2012, 20 November 2013, 5 December 2018, 22 March 2023. None of 25,707 scores changed.
- The runs with true data reproduce the evaluated scores to 1e-15. In the code, averages, spreads, clusters and prior widths come from the training rows of
  each refit, z-scores from the past, class averages from closes that were public.

**Discipline: sound, with three remarks.** All seven configurations were registered before their evaluation, with exactly the settings in the code.
`models_panel.py` has not changed since 00:10 UTC, four hours before its evaluation; in `models_macro.py` only the loading of data changed between the runs.
Neither script uses `synthetic=True` or another report folder on real data, or compares anything with returns after November 2008 outside the harness.

- `r4_panel.py scores` stores the coefficients learned up to December 2026, which reflect test-period returns, and it ran 22 seconds before the registration.
  The settings had been fixed for hours, so it had no effect. The macro script refuses this before the evaluation; the other families should too.
- `r4_macro.py` always passes its `bugfix` text, so other scores would be accepted with a wrong explanation. *Fix:* `BUGFIX = None` from now on.
- No version committed before the test contains the expectation that the panel report quotes. Readers have to take its date on trust.

**Numbers: all reproduced** (`--only ledger,panel_ledger --scale 4`). My loop backtest, IC and AUC match the last gold row of each configuration, and code
written without the harness the four panel rows, to every digit in the ledgers. "Random" are 2,000 series with the values and autocorrelation of the score;
"rotated" is the score itself, shifted in time by at least 252 or 63 days (two p-values).

| gold, 21 days | Sharpe, same close | next close | gain over neutral, next close | IC | 5% of random exceed | p of IC: random; rotated; ledger | p of Sharpe: rotated; ledger |
|---|---|---|---|---|---|---|---|
| neutral | 0.530 | 0.490 | | | | | |
| `pooled_average` (primary) | 0.599 | 0.568 | +0.08 | 0.070 | 0.12 | 0.18; 0.06, 0.13; 0.18 | 0.06, 0.08; 0.06 |
| `momentum_formula` | 0.588 | 0.555 | +0.07 | 0.084 | 0.16 | 0.20; 0.01, 0.09; 0.10 | 0.05, 0.11; 0.04 |
| `pooled_linear` | 0.547 | 0.518 | +0.03 | 0.052 | 0.14 | 0.27; 0.09, 0.15; 0.25 | 0.14, 0.19; 0.13 |
| `pooled_trees` | 0.599 | 0.549 | +0.06 | 0.078 | 0.11 | 0.12; 0.08, 0.11; 0.14 | 0.08, 0.08; 0.07 |
| `bayes_groups` (primary) | 0.489 | 0.461 | -0.03 | 0.027 | 0.11 | 0.35; 0.29, 0.32; 0.36 | 0.48, 0.50; 0.50 |
| `expected_signs` | 0.633 | 0.587 | +0.10 | 0.090 | 0.13 | 0.13; 0.10, 0.11; 0.08 | 0.09, 0.09; 0.09 |
| `shrunk_slopes` | 0.547 | 0.505 | +0.02 | 0.054 | 0.13 | 0.26; 0.20, 0.22; 0.23 | 0.29, 0.30; 0.30 |

- **No evidence of skill on gold.** No IC reaches the level that 5% of random scores exceed. The lowest p-values (0.01 and 0.04) belong to the best of seven related
  scores, and 18 years hold few independent rotations. If all seven rotate together, the best is matched in 7 to 27% of the cases by IC and in 20 to 30%
  by Sharpe ratio, depending on the shortest shift and on how "best" is defined.
- When nothing is predictable, the momentum formula has a negative IC: -0.012 on gold and -0.021 on the panel (`--only formula_null --scale 4`). Against that,
  its 0.084 on gold has p = 0.08, and its -0.030 on the panel is ordinary: one made-up panel in three is as low.
- One close later everybody loses 0.03 to 0.05, neutral included. No conclusion changes.

**Claims.** The result and development tables of both reports agree with their JSON files and the ledgers. To reword:

- *Panel, section 5:* "Momentum dominates the linear model" (0.037 for the class average). That is the prior, not a finding. The prior mean of this coefficient is
  0.038; the data have hardly moved it. Learned is only the smaller weight of a market's deviation: 0.012, prior 0.032.
- *Panel, section 4:* larger trees did not "fail". 0.083 against 0.086 is less than two seeds of the trees differ (0.086 and 0.082, Sharpe ratios 1.29 and 1.17). The
  quoted seed gap of 0.001 holds for the average of both models only.
- *Panel, section 2:* the comparison with -0.024 is right in substance, but that is 12-month momentum in the old measure. The formula itself gets -0.021 in the new one.
- *Macro, second check:* it uses run 2, although run 3 counts. The table above has the values for run 3; the conclusion is the same.
- *Macro, weaknesses (says too little):* hindsight reaches the primary too, not only `expected_signs`. Its largest weight in December 2008 is on `evt_season_autumn`, whose
  months come from a paper of 2013, and an index first published around 2012 (policy uncertainty) is among its five largest.
