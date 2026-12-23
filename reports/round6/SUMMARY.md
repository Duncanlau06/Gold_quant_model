# Round 6 summary: buying dips in gold with the other features

The gold strategy leaves gold after big falls. This round also bought them: when gold is at least 5% below its 63-day high, and at least two of three
conditions hold (real yields falling, dollar falling, speculators holding less than usual). The rules were fixed before any result ([PROTOCOL.md](PROTOCOL.md)).

**Verdict: not recommended.** Since 2008 buying dips lowered the Sharpe ratio and made the worst loss deeper. The difference in Sharpe ratio is small enough to be chance, so this shows no gain rather than proven harm. Compared with buying every
dip, the features made the worst loss smaller, but not the Sharpe ratio better.

| December 2008 to December 2026, after costs | Sharpe ratio | yearly return | worst loss | 2001-2008: Sharpe ratio, worst loss |
|---|---|---|---|---|
| **gold strategy** | 0.58 | 7.6% | -29.0% | 0.62, -16.7% |
| **+ dips confirmed by features** (primary) | 0.53 | 7.8% | -34.5% | 0.85, -15.3% |
| + every dip | 0.54 | 8.2% | -41.3% | 0.85, -19.0% |
| + dips chosen by a model on 191 features | 0.45 | 6.8% | -42.3% | too little training data |
| dips alone, confirmed by features | 0.21 | 2.9% | -25.3% | 0.59, -9.4% |
| buy and hold | 0.48 | 8.6% | -45.6% | |

![Growth of one dollar](../figures/r6_dips.png)

| decision rule | result |
|---|---|
| 1. since 2008: higher Sharpe ratio, worst loss not deeper | **no**: 0.53 against 0.58 (difference -0.05 [-0.27, +0.17]) |
| 2. 2001 to 2008: the same | yes |
| 3. better than buying every dip, in both periods | **no** since 2008 |
| 4. with dips of 3% and 8%, one close later | **no**: 0.49 with 3%, 0.53 against 0.57 one close later; 8% passes by 0.003 |
| 5. no look-ahead | yes |

**What it means.** In a steady bull market such as 2001 to 2008, dips come back quickly. After 2012 gold fell for years, and dips were often followed by further falls.
Nothing tested here told the two apart well enough in advance. The features the models had were no help in choosing, as in rounds 3 and 4.

**Notes.** Three results are added to the count (260). On 21 December 2026 the primary version holds nothing: gold is 16% below its 63-day high, but real yields and the
dollar are rising. Reproduce with `python scripts/r6_dip.py`.
