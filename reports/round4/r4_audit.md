# Round 4 audit

Numbers: `r4_audit.json`, written by `python scripts/r4_audit.py` (`--scale 8` for phase 1). Regression tests: `tests/test_r4_audit.py`.

## Overall verdict (23 December 2026)

**The audit finds no leak in any family, in the volatility forecast or in the final model, and every result that counts was recomputed with separate code. The
final model fails all three conditions of the adoption rule, so the champion stays.** How sure is that?

- *Is any leak known? No.* A value used before it was public would change scores when later data are replaced, and no score changed, at two to five dates per
  family. Such tests cannot see hindsight in the choice of methods and markets, revised data, or a release date that is itself wrong. But such errors normally
  flatter a model, and the models show no skill even so.
- *Was real skill hidden by a bug? Unlikely.* On made-up markets with a weak planted momentum, all nine fitted models that learn from many markets found it. The
  macro family learns from gold alone; only its author's own test with a planted signal covers it.
- *Was real skill missed for lack of data? Possible.* With a true timing Sharpe ratio of 0.5 on other markets, question 3 would say yes in about one case in three
  at best. On gold, a true gain of 0.2 is found in four cases of five, one of 0.1 in two of five. So skill is not shown, and small skill is not ruled out.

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
   secondary `equal_weight_vol_forecast` uses it. *Now:* the summary says so.

### Minor

- Repaired: the SPDR archive's closing price ran a day ahead until February 2005; `rotation_test` could return p = 0. `gld_skew_63d` and `vol_skew_63` are the
  same series; it stays, because a registered configuration contains it.
- Signs from papers after 2008 (amendment 2): `evt_season_autumn`, `gld_skew_63d`, `gld_cot_oi_growth_13w`, `ms_gold_ret*`. For momentum an older source
  exists (Miffre and Rallis 2007; Erb and Harvey 2006).
- Built with hindsight and used from 2000: GPR (2018), EPU (2012), the Sahm rule, the re-estimated term premium.
- Live use cannot match the backtest: H.15 yields appear at 16:15 on the next business day, H.10 currencies on the following Monday. The market rates themselves
  were known, so no leak, but live inputs need another source, such as the yields the Treasury posts by 18:00.
- Weights that drift between trades, instead of being reset every day for free, cost 0.01 of Sharpe ratio.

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
| T-bill yield, made-up panels with interest | 24 | 0% | 0% | 0 of 24 |
| random + 1 (always long), panels with a premium of Sharpe 0.3 per market | 24 | 0% | 92% | 0 of 24 |

Neither half means anything alone: old losers push up the IC (reversal over 756 days: 29% above zero), a long position pushes up the Sharpe ratio. Quote both or none. The lower rows rest on 24
made-up panels, so their shares are rough. On gold, blocks of 63 days lower the error of the IC test from 7-14% to 6-9%, not to 5%.

### Checked and sound

- **Backtest.** A plain loop written from the protocol equals `score_metrics` for all five strategies, with missing days, a gap, a late start and an
  early end (gap below 0.0001 cents on one million dollars). Sharpe ratios: neutral 0.530, champion 0.578, buy and hold 0.480.
- **Off by one.** `forward_targets`, `sizing_vol`, `trainable` and `refit_schedule` agree with loops. The deflated Sharpe ratio equals the published formula.
- **Look-ahead.** All raw values published after a cutoff were replaced by wrong ones: 75 cutoffs for all modules, 105 more in the delay windows for
  macro, positioning and events. Only finding 3 moved, while 173 of 191 columns did move after the cutoff.
- **Gold series.** GLD's 5,557 days are exactly the exchange's calendar, the last one is complete, the splice day carries the futures' return. Three closes
  since 2008 differ from the SPDR archive by more than 0.2%; in the largest (9 December 2013) the archive's own midpoint agrees with ours.
- **After the repairs.** No leak at 24 cutoffs for all modules and 73 more around the backlogs; no known release is used early; `features.pkl` equals a
  rebuild; a plain loop gives the new panel measure for 7 markets; the guard refuses what it should.
- **Panel.** 61 large jumps in the test period reverse the next day; all are known market events except RICE on 11 June 2020 (one bad print). The S&P 500's
  correlation with Asian indices is 0.37 on the day `skip=1` leaves out and 0.01 on the first day counted.
- **Other release rules** (COT, H.4.1, claims, jobs, PCE, GDP, M2, GPR, EPU, term premium, VIX, MOVE, GVZ, SPDR archive) are late enough.

### What a sceptical referee can still object to

- *Trend family:* trend rules on gold ran on these 18 years in rounds 1-3 and did well. *Champion:* the best of 207 on the same days (deflated Sharpe ratio
  0.85 then), which makes question 1 strict rather than lenient.
- *Deflated Sharpe ratio:* measures luck around zero, but the 207 trials average 0.39 because gold rose. Neutral, without a forecast, gets 0.80.
- *Sizing constants* (10%, slope 0.5) were set knowing gold's volatility and earlier rounds. *Panel universe:* chosen today from survivors, a third equities;
  if scores move together, 95 markets are worth about five independent ones.
- *Not checked:* release dates only through search results and for some months (the BLS and ALFRED sites are not reachable from here); the effect of revised instead of
  first-released values (needs vintages); FOMC and jobs dates only from memory.

Sources found by search: BLS releases for the months above and its note on the 2004 PPI delay; Treasury statements sm806, jy0428, jy1043; CFTC 9316-26,
9336-26, 6745-13; Federal Reserve H.15 and H.10 pages; Treasury yield curve methodology; matteoiacoviello.com/gpr.htm. Papers (record or abstract only): Bailey
and Lopez de Prado 2014, Stambaugh 1999, Miffre and Rallis 2007, Erb and Harvey 2006.

## Phase 2: the registered models

### Part A: panel and macro family (23 December 2026)

**Verdict.** No leak and no unrecorded look at returns found; every ledger row that counts is reproduced (not the two earlier runs of the macro family, which later
runs replaced). Neither family shows skill, and both reports say so.

**Leaks: none** (`--only model_leaks`). Everything that became public after a cut was replaced by wrong numbers, then the final configurations ran again.

- *Panel.* Cuts: 30 October 2012 (New York closed, other markets open) and 15 December 2016. None of 26,517 earlier scores per configuration changed; later ones
  moved by 0.5 to 1.1 on average.
- *Macro, from raw tables to scores.* Cuts: 19 October 2009, 30 October 2012, 20 November 2013, 5 December 2018, 22 March 2023. None of 25,707 scores changed.
- With true data the runs reproduce the evaluated scores to 1e-15. In the code, averages, clusters and prior widths come from the training rows of each refit.

**Discipline: sound.** All seven configurations were registered before their evaluation, with exactly the settings in the code. `models_panel.py` had not changed
for four hours before its evaluation; in `models_macro.py` only the loading of data changed between the runs. Neither script compares anything with returns after
November 2008 outside the harness. Two gaps are *repaired*: `r4_panel.py scores` stored coefficients learned up to 2026 just before the registration (no effect,
the settings were fixed), and `r4_macro.py` always passed its `bugfix` text. No version committed before the test contains the expectation that the panel
report quotes; readers have to take its date on trust.

**Numbers: all reproduced** (`--only ledger,panel_ledger --scale 4`). My loop backtest, IC and AUC match the last gold row of each configuration, and code
written without the harness the ten panel rows, to every digit in the ledgers. "Random" are 2,000 series with the values and autocorrelation of the score;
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
| *Part B:* `chart_themes_sparse` (primary) | 0.572 | 0.534 | +0.04 | 0.069 | 0.14 | 0.21; 0.05, 0.11; 0.14 | 0.08, 0.14; 0.09 |
| `chart_themes_dense` | 0.523 | 0.485 | 0.00 | 0.066 | 0.14 | 0.23; 0.05, 0.11; 0.18 | 0.20, 0.25; 0.22 |
| `chart_themes_untrained` | 0.517 | 0.513 | +0.02 | 0.041 | 0.13 | 0.30; 0.14, 0.21; 0.29 | 0.25, 0.30; 0.24 |
| `chart_sparse` | 0.600 | 0.577 | +0.09 | 0.070 | 0.14 | 0.21; 0.04, 0.11; 0.12 | 0.03, 0.08; 0.04 |
| `lstm_ensemble` (primary) | 0.557 | 0.495 | 0.00 | 0.086 | 0.12 | 0.13; 0.01, 0.08; 0.07 | 0.13, 0.19; 0.15 |
| `linear_ensemble` | 0.562 | 0.563 | +0.07 | 0.084 | 0.14 | 0.18; 0.03, 0.10; 0.10 | 0.12, 0.18; 0.12 |
| `equal_weight` (final model) | 0.554 | 0.509 | +0.02 | 0.078 | 0.14 | 0.19; 0.03, 0.09; 0.12 | 0.14, 0.20; 0.14 |

- **No evidence of skill on gold.** No IC reaches the level that 5% of random scores exceed. The lowest p-values (0.01 and 0.03) are the best of 14 related scores, and
  18 years hold few independent rotations. If all 14 rotate together, the best is matched in 9 to 26% of the cases by IC and in 19 to 33% by Sharpe ratio,
  depending on the shortest shift and on how "best" is defined.
- When nothing is predictable, the momentum formula has a negative IC: -0.012 on gold and -0.021 on the panel (`--only formula_null --scale 4`). Against that,
  its 0.084 on gold has p = 0.08, and its -0.030 on the panel is ordinary: one made-up panel in three is as low.
- One close later neutral loses 0.04 and the models up to 0.06. The network's gain over neutral is then zero. No conclusion changes.

**Claims.** The tables of both reports agree with their JSON files and the ledgers. Five statements that were stronger or weaker than the numbers are reworded.

### Part B: sparse and sequence family (23 December 2026)

**Verdict.** No leak, no sign of a bug that hides skill, every row reproduced. Neither family shows skill, and both reports say so.

**Leaks: none** (`--only network_leaks`). Real panel, registered settings, all seeds, the refit of 6 December 2012; the authors had tested 30 June 2015.

- *Training.* With everything public after the last training day wrong, all networks, encoders and regressions were trained again. No weight changed.
- *Scores.* With everything after 15 April 2013 wrong, none of 10,131 earlier scores per configuration changed. Later ones moved by 0.9 to 1.1 on average.
- *Right day, market and sign* (`--only network_days`, both primaries). When all closes of one market are 10% higher from 13 March 2013 on, its own score rises from
  that day on, not earlier or later. In the network no other market moves. In the sparse family the others move through the themes: on the same day for gold and
  the Nikkei, one business day later for the euro, whose close is public only after 16:00 in New York.
- *Own code.* The recurrent network written out by hand, from closing prices and stored weights, gives the evaluated scores of gold (three refits), the Nikkei
  and the euro to 4e-7 (`--only network_scores`). 1,800 random labels and their dates equal plain loops (one-off check).
- *Read in the code.* Scalers, encoders, class averages and weights, penalties, early stopping and the running average of the weights use training rows only.
  Sparse training includes the last close of late markets, which is public on the refit day and not the day before, as the protocol words it. The first score
  trades at that day's close, so this is no look-ahead.

**Could a bug hide real skill?** (`--only planted`) I trained all models once on made-up markets: real volatility and cross-correlation, random signs, and a weak
planted momentum (a drift of at most 0.03 daily standard deviations). Then I scored the next ten years. A shifted, sign-flipped or misfiled score would show.

| | planted drift itself | momentum formula | panel (3 models) | sequence (2) | sparse (4) |
|---|---|---|---|---|---|
| correlation of the score with tomorrow's drift | 1 | 0.80 | 0.78 to 0.82 | 0.95 | 0.86 to 0.90 |
| timing Sharpe ratio, other markets | 1.01 | 0.82 | 0.92 to 1.02 | 0.77 to 0.79 | 0.74 to 0.86 |

- **All nine find it.** This proves the machinery for momentum, not for every pattern a market may hold.
- **One weakness of the sparse family can cost skill.** The themes regressions (one per group of markets) learn from days their encoder has already seen. It
  describes 79% of those days, but 53% of new ones. The report now lists it. It must not be repaired and tested again on these 18 years.

**Discipline: sound, with two remarks.** All six configurations were registered with exactly the settings in the code and evaluated once. Apart
from the log below, no script of either family, finished or temporary, shows anything about real returns after November 2008 outside the harness.

- *Sequence:* registered at 04:15 UTC, trained until 05:15, evaluated at 05:19. Networks and logs keep no validation result of a refit after 2008.
- *Sparse:* scores were computed from 04:39 to 05:02, registered at 05:08:51 and evaluated four seconds later. The log of that run printed the
  cross-validated fit of every refit up to 2026, which reflects test-period returns. It had no effect: the four configurations stand in the note committed at
  04:13, and the one open choice (themes or "split") was settled by development runs at 04:31.

**Claims.** All tables of both reports agree with their JSON files, the ledgers and the stored networks. *Reworded or added on request; no conclusion changes:* that
the network and the linear model "cannot be told apart" (no paired test was made), which blocks early stopping uses, one Sharpe interval that excludes zero
against sparse, and two weaknesses of the sparse family (the themes regressions and the log).

### The final model (23 December 2026)

**Verdict: `final.json` is right, and nothing in it argues for adoption** (`--only final`, own code from the family scores to the adoption rule).

- *Same results.* The combined score agrees to 1e-15, the Sharpe ratios and drawdowns of all four configurations, neutral and champion to 1e-14, and so do the deflated
  Sharpe ratios (0.788, 0.759 and 0.817). The 253 trials are 207 from rounds 1-3 and two for each of 23 ledger rows.
- *Adoption rule.* Sharpe ratio 0.554 against 0.578: no. Drawdown 5.7 points deeper, 5 allowed: no. Question 2, p = 0.41, or question 3: no.
- *Registration.* The combination was registered on 22 December, before any fitted score existed; `ensemble.py` has not changed since. It uses the evaluated
  scores. The volatility forecast has no leak at two cuts (30 October 2012, 5 December 2018).
- *Five families, about two views.* By the spread of their correlations they are worth 1.9 independent scores. Sparse has 0.90 with trend, sequence 0.78, panel 0.76, macro 0.37.
- *The gain over neutral is recent.* To the end of 2022 the Sharpe ratio is 0.32 against 0.36 for neutral; from 2023 it is 1.21 against 1.11.
- *Uncounted looks.* The five leave-one-out runs are not in the ledger; with them the deflated Sharpe ratio is 0.786 instead of 0.788. Do not use them to drop a family.
- *`SUMMARY.md`:* its numbers on the final model, the positions and gold's price agree with mine.
