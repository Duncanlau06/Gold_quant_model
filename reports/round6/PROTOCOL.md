# Round 6: buying dips in gold, using the other features

Written on 23 December 2026, 10:24 UTC, before any result below was computed. Only feature names and start dates had been looked at.

## The idea

The gold strategy (hold while above the 200-day average, size 15% / volatility, at most 100%) leaves gold after large falls. These versions also buy such a fall.

- **Dip:** the close is at least 5% below the highest close of the last 63 days.
- **Trade:** buy at that close. Sell when the close is back at that high, or after 63 trading days.
- **Position:** the larger of the gold strategy's and the dip trade's (size 15% / volatility, at most 100%).

| version | role | a dip is bought when |
|---|---|---|
| `dip_features` | **primary** | at least 2 of 3 are true: the 10-year real yield fell over 63 days; the broad dollar index fell over 63 days; speculators' net position in gold futures is below its usual level |
| `dip_all` | secondary | always: it shows whether the features add anything |
| `dip_model` | secondary | a ridge regression on all 191 features, trained each year only on earlier dips, expects a gain over T-bills in the next 63 days (penalty 1000, at least 250 training days) |

The three conditions follow the usual economics of gold. They are not chosen from any test. Costs are 0.02% per trade, and trades are at the close that gives the signal.

## Decision rule

`dip_features` is recommended over the gold strategy only if **all** of these hold:

1. 4 December 2008 to 21 December 2026: higher Sharpe ratio, worst loss not deeper.
2. 2001 to 3 December 2008 (trades one close later): the same.
3. In both periods its Sharpe ratio is above that of `dip_all`, so the features add something.
4. Since 2008 it stays above the gold strategy with dips of 3% and of 8%, and with trades one close later.
5. Replacing all later prices and features with wrong ones changes no earlier position.

A gain counts as shown only if p < 0.05 (paired bootstrap, one-sided). No other version replaces the primary.

## Also reported

The dip trades alone, without the gold strategy; how often each version buys; the position today.

## What I knew when writing this

Gold fell for years after 2012 and is 33% below its January 2026 high, so buying dips had bad episodes. Rounds 3 and 4 found no skill in forecasts built from these features.
These years have been tested often: 257 results so far, and these three are added. 2027 and later stay untouched.
