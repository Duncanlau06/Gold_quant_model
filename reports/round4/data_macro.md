# Round 4: macro, rates, liquidity and credit data

Code: `gold_quant/r4/macro.py` (47 features), tests `tests/test_r4_macro.py`, caches `data/r4/macro/`.
No FRED API key: **all values are today's vintage, not first releases.** Nothing was compared with gold's returns.

## Series and release rules
"Visible" = first close at which a row may be used. Within a table, a later period never becomes visible before an earlier one.

| series (FRED unless said) | first used | freq. | visible |
|---|---|---|---|
| DGS2, DGS5, DGS10, DGS30, DTB3, DFF, BAA10Y, AAA10Y | 1990 | daily | next business day |
| DFII5, DFII10, T10YIE, T5YIFR | 2003 | daily | next business day |
| THREEFYTP10 | 1990 | daily | date + 10 days |
| WALCL, WDTGAL (millions), RRPONTSYD (billions, x1000) | Dec 2002 | Wed. | 2 business days later, federal holidays skipped |
| WMTSEC (billions, ends 2012), WMTSECL1 (millions, from Jul 2007) | 1990 | Wed. | same as above |
| CPIAUCSL, CPILFESL, PPIACO | 1990 | monthly | 20th of next month |
| PCEPILFE | 1990 | monthly | 5th of the second month |
| PAYEMS, UNRATE, SAHMREALTIME | 1990 | monthly | 12th of next month |
| ICSA | 1990 | weekly | reference Saturday + 6 days |
| INDPRO, MTSDS133FMS, IRLTLT01DEM156N, IRLTLT01JPM156N | 1990 | monthly | 20th of next month |
| MICH, UMCSENT | 1990 | monthly | 5th of next month |
| M2SL | 1990 | monthly | reference month + 2 months |
| GDP (deficit ratio only) | 1990 | quarterly | quarter start + 4 months + 4 days |
| DTWEXB (ends 2019), DTWEXBGS (from 2006) | 1995 | daily | Wednesday of the following week |
| USEPUINDXD | 1990 | daily | 3 business days |
| Caldara-Iacoviello daily GPR (`.dta`; the `.xls` needs xlrd, not installed) | 1990 | daily | date + 8 days |
| ECBASSETSW | 1999 | weekly | Friday date + 5 days |
| JPNASSETS | 1998 | monthly | 15th of next month |

Shutdown delays (2013, 2018-19, 2025-26) are hard-coded in `SHUTDOWN_DELAYS`, with dates set on or after the actual
release as recalled, **not checked against an archive** (no access to BLS/BEA calendars).

## Splices
- Real yield before 2003: 10-year yield minus the latest published 12-month CPI inflation. 21 and 63-day changes are taken
  inside one source, so there is no jump. The **level** is not adjusted: over 2003-2007 the proxy averaged 0.5 points below
  the TIPS yield (sd 0.7, correlation of levels 0.37), so pre-2003 level values are only roughly comparable.
- Custody: log changes of the old Treasury series until the new one has enough history. WMTSECL1 is zero (missing) before July
  2007, not "from 2002". The two differed by 2.5% in level in July 2007.
- Broad dollar: log changes of DTWEXBGS, else of DTWEXB (different currency coverage).
- Deficit: 12-month sum over the latest published nominal GDP.

## Dropped
- NFCI, STLFSI, CFNAI: the whole history is re-estimated at every release, so today's values contain the future.
- WTREGEN (week average): replaced by WDTGAL, the Wednesday level, to match WALCL.
- WSEFINTL1 and WSEFINT (total custody): Treasuries are the question asked; WSEFINTL1 is also zero before 2007.
- GFDEBTN: slow, and overlaps the deficit ratio. DGS30: loaded, no feature built from it.
- Funds-rate "cycle" dummy: repeats the 6-month change.

## Revision and construction risk
| series | risk |
|---|---|
| THREEFYTP10 | **high**: a model estimate; re-estimation can rewrite history (only its 63-day change is used) |
| PAYEMS, INDPRO, GDP | annual and comprehensive benchmarks |
| M2SL | redefinitions and seasonal revisions |
| ICSA, CPI (seasonally adjusted), core PCE | seasonal factors and revisions; PCE also methodology |
| PPIACO | revised for four months after release |
| DTWEXBGS | published only from 2019 and reweighted yearly |
| GPR, EPU | built after the fact from news archives; GPR did not exist in real time for most of the sample |
| UNRATE | small seasonal revisions (SAHMREALTIME is built from real-time vintages) |
| Daily yields, H.4.1, MICH, UMCSENT, ECB, BoJ, German/Japanese yields | small |

## Starts
42 features start on 30 August 2000 (first calendar day). Late: `real5_chg_63`, `breakeven_chg_63`, `fwd5y5y_chg_63`
(April 2003); `netliq_13w`, `fed_assets_13w` (March 2003). None starts after 2003.

## Signs
`sign` comes from theory, set before any look at returns; 0 where channels oppose. Weakest priors: the two funds-rate
changes (-1 from opportunity cost; some studies find precious metals helpful in tightening periods), the inflation and
liquidity signs at a one-month horizon, and the uncertainty signs (safe-haven effects are reported as short-lived).
No paper search was run, so no paper is cited.

## Checks
Look-ahead test passed on real data at the default cutoffs and at 33 extra ones (25 random days, splices, shutdowns).
It cannot catch a wrong release rule; the unit tests give known answers for those.
