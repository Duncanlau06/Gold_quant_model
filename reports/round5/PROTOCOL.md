# Round 5: the gold strategy's rule on six asset classes

Written on 23 December 2026, 09:36 UTC, before any of the results below was computed. Only the first and last dates of the price histories had been looked at.

Rounds 1 to 4 found no forecast that times gold better than a simple rule: hold gold while it is above its 200-day average, in a size that aims at 15%
volatility. Round 5 changes what is held, not how it is forecast: the same rule runs on six asset classes at once. Nothing is fitted.

## Assets

Five asset classes come from Faber, "A Quantitative Approach to Tactical Asset Allocation" (2007). The list was published before the test years, so it cannot
have been chosen for what happened in them. Gold is the sixth. For each class I take the oldest US-listed fund that tracks the index in the paper, or the
nearest one.

| asset class | fund | other fund, as a check | mutual fund for the earlier years |
|---|---|---|---|
| US stocks | SPY | VTI | VFINX |
| foreign stocks | EFA | VEA | VGTSX |
| real estate | IYR | VNQ | VGSIX |
| US Treasuries, 7 to 10 years | IEF | TLT | VFITX |
| commodities | GSG | DBC | PCRIX (from July 2002) |
| gold | GLD | IAU | futures, then GLD (as in round 4) |

## Versions

The **rule** for one asset is the current gold strategy: if the close is above the average of the last 200 closes, hold min(1, 15% / volatility), otherwise
nothing. Volatility is the exponentially weighted one used before. Money that is not invested earns the T-bill rate.

| name | role | what it does |
|---|---|---|
| `equal_shares` | **primary** | one sixth of the money for each asset, and the rule within each sixth |
| `month_end` | secondary | the same, but trades only at the last close of each month |
| `equal_risk` | secondary | the same amount of risk per asset: trend x 15% / volatility / 6, scaled down if the sum exceeds 100% |
| `no_trend` | secondary | `equal_shares` without the trend filter |

For comparison: the gold strategy, buy and hold of the six funds (one sixth each, restored every month), and 60% SPY with 40% IEF (the same way).

**Costs and timing** are those of rounds 1 to 4: 0.02% of every trade, and trades at the close that gives the signal.

## Questions

1. **Is the Sharpe ratio of `equal_shares` higher than that of the gold strategy?** 4 December 2008 to 21 December 2026, the test years of all rounds. Paired
   bootstrap, one-sided p.
2. **Is the trend filter worth keeping?** `equal_shares` against `no_trend`, tested the same way.
3. **Does the answer hang on one asset, one fund or these years?**
   - without each of the six assets in turn, and with the other funds;
   - June 2001 to 3 December 2008 with mutual funds. Their prices are only known after the close, so everything there trades one close later, the gold
     strategy included. An asset joins once it has 200 days of prices.

## Decision rule

`equal_shares` is recommended over the gold strategy if **all** of these hold:

1. In the test years its Sharpe ratio is higher and its worst loss is not deeper.
2. The same is true from 2001 to 2008.
3. In the test years its Sharpe ratio stays higher without any one of the six assets, with the other funds, and with trades one close later.
4. Replacing all later prices with wrong ones does not change any earlier position.

If p < 0.05 in question 1, the gain counts as shown. Otherwise it counts as likely but not shown, whatever the size.

- The trend filter stays unless `no_trend` has a higher Sharpe ratio and a worst loss that is no deeper, in both periods.
- `month_end` may be used in place of `equal_shares` if its Sharpe ratio is at most 0.05 lower and its worst loss at most 3 points deeper.
- No other version replaces the primary, however well it does.

## Also reported, without any influence on the decision

Averages of 100 to 300 days and volatility targets of 10% and 20%; costs of 0.05% and 0.10%; results by period; each asset alone; the return at the same risk as
the gold strategy, with borrowing at the T-bill rate plus 1%; the positions of today.

## What I knew when writing this

- The gold strategy has a Sharpe ratio of 0.58 in the test years and a worst loss of 29%. It was the best of many gold strategies tried, so 0.58 is
  probably flattering.
- Trend signals had no skill on 80 other markets after 2008 (round 4). A gain should therefore come from spreading the risk and from the assets' own returns, not
  from better timing.
- Others report similar portfolios. One with a 200-day filter had a Sharpe ratio of 0.68 up to March 2025, according to a search summary of
  [Concretum's study](https://concretumgroup.com/global-tactical-asset-allocation/).
- US stocks did very well after 2009 and commodities badly. That is why the list comes from 2007 and why each asset is left out in turn.
- Power is limited: with 18 years, only a gain of about 0.4 or more would be likely to reach p < 0.05.

## Counting

Each version is evaluated once on the test years. The four versions are added to the 253 results counted so far. Data from 2027 on stay untouched.

## Notes added before the results

- 23 December 2026: the prices were checked without computing any strategy. No trading day is missing, and each fund moves like its twin. Yahoo
  has not yet recorded VEA's dividend of 18 December 2026 (about 2%). VEA is used only in the check with other funds, so the price stays as it is.
