# Round 4 pre-registration: from one asset to 25

Committed before any return, Sharpe ratio or AUC was computed. Only the date coverage of the
price files had been checked. The constants are in `gold_quant/multi.py`.

## Question

Rounds 1-3 (207 configurations) found no direction skill in gold. A single asset holds few
independent bets. Does applying the same simple rules to many assets give a better result?

## Setup

- **Universe:** 25 US-listed ETFs in five classes (equities 6, bonds 6, metals 4, energy and
  agriculture 3, currencies 6). An asset is held only after 200 days of its own history.
- **Period:** 2008-12-05 to the latest data, as in rounds 1-3. 2027 onward stays held out.
- **Sizing:** equal risk budget per class, split equally within it; inverse EWMA volatility;
  book scaled to 10% volatility, gross exposure at most 100%; rebalanced every 5 days.
- **Execution:** next-day return, 2 bp one way (9 most liquid ETFs) or 5 bp (the rest), T-bill
  return on cash, 0.5% a year on short positions and over T-bills on borrowing.

## Trials (all are reported)

| id | book |
|---|---|
| M0 | long-only risk parity, no signal: the diversification benchmark |
| M1 | **primary**: M0, each asset held only above its 200-day average |
| M2 | long above, short below the 200-day average |
| M3 | M1 with gross exposure up to 200% |
| M4 | M0 with 1-, 3- and 12-month momentum votes instead of the 200-day average |
| P1 | one logit shared by all assets, price features only, 10-day label (a forecast, not a book) |

## Success criteria

- **A. Better than gold alone:** Sharpe(M1) minus Sharpe(gold trend + 15% vol target) has a paired
  bootstrap 95% interval above 0.
- **B. The trend signal adds to diversification:** M1's alpha over M0 has a Newey-West t above 2.
  This is the test of skill. If A passes and B fails, the gain is diversification, not timing.
- **C. Direction is forecastable in a pooled panel:** the mean within-asset AUC of P1 has a 95%
  interval above 0.5. Pooled AUC is not used: it rewards knowing that some assets rise more often.

M2-M4 are secondary; the best of them is not a finding without fresh data. As a yardstick
that does not reward merely owning assets, each trend book's appraisal ratio over M0 is compared with
the best that luck would give across the four trend books.

Robustness of M1, reported but not selected on: 3x costs, one extra day of delay, each of the
five rebalance days, each class left out, four sub-periods.

## Known weaknesses

- The ETFs were chosen in 2026 from funds that still exist (survivorship).
- Trend following across assets is a published effect, so the hypothesis is not independent of
  the data.
- The interval on a Sharpe difference over 18 years is about +/-0.4, so A can only confirm a large gain.
