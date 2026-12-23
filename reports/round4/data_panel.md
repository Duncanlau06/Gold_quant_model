# Round 4: market panel and market-state features

Code: `gold_quant/r4/panel.py`, `gold_quant/r4/market_state.py`; tests: `tests/test_r4_panel.py`.
Reproduce: `python -c "from gold_quant.r4.panel import load_panel; load_panel(refresh=True)"` (Yahoo + FRED CSV), then
`build_module("market_state", store)`. `data/r4/panel.pkl`: 19,908 weekdays x 120 assets, 1950-01-03 to 2026-12-21.

## Universe

| class | assets | first day: earliest / median / latest | members |
|---|---|---|---|
| equity | 34 | 1950 / 1992 / 2003 | 22 country indices, EEM, EFA, 9 sector ETFs, IYR |
| fx | 20 | 1971 / 1972 / 1999 | 19 FRED H.10 rates (US dollars per foreign unit), DXY |
| bond | 19 | 1980 / 2000 / 2007 | 8 mutual funds, 4 futures, 7 ETFs |
| miner* | 17 | 1973 / 1985 / 2009 | XAU, HUI, 13 stocks, GDX, GDXJ |
| grain | 8 | 1999 / 2000 / 2000 | CBOT/KC futures |
| metal | 6 | 1997 / 2000 / 2006 | GOLD*, SILVER*, PLATINUM*, PALLADIUM*, SLV*, COPPER |
| energy | 5 | 2000 / 2000 / 2007 | WTI, BRENT, NATGAS, HEATOIL, GASOLINE |
| soft | 4 | 2000 / 2000 / 2001 | COFFEE, SUGAR, COTTON, OJ |
| livestock | 3 | 2000 / 2001 / 2001 | CATTLE, HOGS, FEEDER |
| vol (context only) | 3 | 1990 / 2002 / 2008 | VIX, MOVE, GVZ |
| crypto | 1 | 2014 | BTC |

\* `precious=True` (22 assets). Added to the brief's list: NDX, DOW, STI, IYR, VFISX, VIPSX, FNMIX, SHY, OATS, RICE, DKK, TWD, THB.

Dropped: **CC=F** (cocoa; Yahoo returned no history) and **LBS=F** (lumber; delisted). No other ticker failed or was shorter
than 756 days. Yahoo's `^DJI` starts only in 1992; FX files end 2026-12-18 (H.10 publication).

## Timing

`same_close=True` (58 assets): US stocks and ETFs, equity indices closing by 16:00 New York, gold. `False`: futures, FX,
DXY, vol indices, mutual fund NAVs, BTC (midnight UTC close), Bovespa and IPC (can close at or after 16:00 New York).
FRED rates are treated as known the next business day (the market rate was observable; only the table comes later).
`funded=True` for stocks, ETFs, funds, equity indices, BTC and gold; `False` for futures, FX, DXY and vol.

## Quality control (all rules look only at the past)

| rule | rows affected |
|---|---|
| duplicate dates (keep last) | 1 |
| weekend rows dropped (mostly BTC) | 1,280 |
| zero or negative price set to NaN (CL=F, 2020-04-20) | 1 |
| 10th and later identical close in a row | 4,796: CNY peg 1606, THB 787, VWEHX 753, KGC 446, INR 301, AUD 270, others |
| open/high/low not bracketing the close set to NaN (close kept) | not counted |

Manual corrections (`CORRECTIONS`, the only step chosen with hindsight; found by reading moves above 8% and 8 median
absolute deviations):

| asset | days blanked | reason |
|---|---|---|
| PLATINUM | 2000-04-24, 25 | 565 and 775 between 498 and 438 |
| HMY | 1995-09-27, 28 | 30% lower for two days, then back |
| SUGAR | 2000-04-28 | zero-volume 5.16 between 6.18 and 6.53 |
| RICE | 2000-05-17, 25 | another contract's price, 12% below both neighbours |
| SOYBEAN | 2008-09-12 | close 1490 above the day's high of 1379 |
| GVZ | 2009-03-17, 18, 23 | 23 to 30 while the index traded near 35 to 40 |

Checked: for a 2009-06-30 cut, `load_panel().truncate(day)` equals cleaning the truncated raw files, for every asset.

## Weaknesses

- **Survivorship.** Miners, indices and ETFs are those that exist and are well known today.
- **Roll gaps.** Yahoo futures are unadjusted front-month prices. Grains, natural gas, gasoline and hogs have large
  roll jumps (corn and oats in mid-July, gasoline in March). Left as they are.
- **Holes.** PL=F and PA=F miss up to about 3 months at a time between 2002 and 2010. Do not treat a return across a hole as daily.
- **Thin early data.** OATS and RICE futures before about 2008 trade little; smaller vendor errors surely remain.
- **Latest vintage.** Downloaded once in December 2026. Dividend adjustment rescales past levels (returns unaffected).
  GOLD before 2004-11-18 is GC=F scaled to GLD, so its level uses GLD's first price.
- **Closing times** differ by up to a day across regions, which understates same-day correlations.

## Market-state features (`ms_*`, 40)

Groups: gold trend 9, gold in other currencies 2, dollar and FX 6, metals 4, miners 2, rates and credit 3, equities 7,
commodities 2, cross-asset structure 5 (incl. turbulence, absorption level and change). Signs are from theory and the
literature, 0 where unsure (rates, dollar and trend features carry signs); none was tested against gold.

- All start between 2000-08 and 2003-07; the latest is `ms_em_us63` (2003-07-03, EEM starts 2003-04).
- `ms_platinum_gold63` covers 93% of test days and 82% of days since 2003 (PL=F holes).
- Left out to stay at 40: gold's distance from its 50-day average and the S&P 500's from its 200-day average.
- Turbulence and absorption use up to 35 markets on trailing 500-day windows (minimum 250), same-day closes lagged
  one day to line up with next-day series. Markets with under 90% coverage in a window are left out of it.
- `check_point_in_time` passes on the real data and on a made-up store. About 5 s per build.
