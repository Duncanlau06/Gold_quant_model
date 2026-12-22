# Round 4: gold-specific data (`gold_quant/r4/gold_specific.py`)

40 features. None was compared with gold's returns; they were chosen on economic grounds only.

## Sources
| table | source | first row | usable |
|---|---|---|---|
| `gld_trust` | SPDR archive, `api.spdrgoldshares.com/api/v1/historical-archive?product=gld&exchange=NYSE&lang=en` | 2004-11-18 | next business day |
| `gld_cot_gold`, `_silver`, `_copper`, `_dxy`, `_t10` | CFTC legacy, futures only, `publicreporting.cftc.gov/resource/6dca-aqww.json` (088691, 084691, 085692, 098662, 043602) | 1993-01-05 (kept from) | see below |
| `gld_cot_disagg` | CFTC disaggregated, `.../72hh-3qpy.json` (088691) | 2006-06-13 | see below |
| `gold` (base store) | Yahoo GLD; COMEX before 2004-11-18 | 2000-08-30 | same day |

COT availability (`cot_release`): report date + 7 days (`data.cot_available`, with its shutdown table); + 21 days
for reports before November 2000; reports 2023-01-31 to 2023-03-07 (ION cyber incident) not before 2023-03-24.
Codes were checked by query. 098662 has gaps in the 1990s (up to 154 days). Caches: `data/r4/gld_*.csv`.

## Archive columns, as verified
Sheet "US GLD Historical Archive": Date (`18-Nov-2004`); Closing Price (USD); Ounces of Gold per Share (falls from 0.1
to 0.0916 with fees); NAV/Share at 10:30am NYT; Indicative Price per Share at 4:15pm NYT; Mid point of bid/ask at 4:15pm;
Premium/Discount (**percent**: checked as mid / indicative - 1); Daily Share Volume (shares); Total Ounces; Tonnes;
Total Net Asset Value (USD). Missing values are "US Holiday" (206 rows) and "AWAITED" (3 premiums).

## Data problems
- **The LBMA price is no longer in the file** (removed at the administrator's request). The fix-to-close move is
  log(indicative 16:15 / NAV 10:30): NAV is struck on the day's PM fix. It ends at 16:15, not 16:00.
- On London holidays NAV repeats the previous fix (the file's note says "next available", but the rows checked carry
  the previous one). Days where NAV per ounce is unchanged are dropped from the fix-to-close sums.
- The first weeks are the seeding of the fund (8 to 100 tonnes in six sessions): tonnes and shares are used from 2005.
- Before 2004-11-18 futures open/high/low are unreliable: session and close-location features are NaN there.
- COT and the archive are today's vintage; later corrections or trader reclassifications cannot be undone.

## Features and first dates
| group | n | first value | notes |
|---|---|---|---|
| gld_flows | 6 | 2005-01 to 2005-10 | tonnes changes, flow/volume, acceleration, price-flow divergence |
| gld_premium | 3 | 2004-11 to 2005-05 | 5 and 21-day mean, z-score |
| gld_activity | 3 | 2004-12 to 2005-05 | dollar volume, signed volume, illiquidity |
| gld_sessions | 7 | 2004-12 to 2005-02 | overnight, New York, their gap, fix to close |
| gld_speculators | 8 | 2000-08; managed money 2006-07 (change), 2008-06 (z) | |
| gld_hedgers | 2 | 2000-08; producers 2008-06 | |
| gld_structure | 4 | 2000-08 | top-4 net concentration long/short, traders, open-interest growth |
| gld_related_positioning | 4 | 2000-08 | silver, copper, dollar index, 10-year note |
| gld_price_shape | 3 | 2000-11; close location 2004-12 | skew, up-day share, close location |

**Late starters:** everything from the archive has under 4 years in the development period; `gld_cot_mm_net_z` and
`gld_cot_producer_net_z` have about six months. A model tuned on development data barely sees them.
COT features are NaN when the last report is over 45 days old (shutdowns of 2013, 2019, 2025; 98% test coverage).

## Signs
Non-zero only for: hedgers' net position z (-1, hedging pressure; De Roon, Nijman and Veld 2000), open-interest
growth (+1; Hong and Yogo 2012), 63-day skewness (-1; Fernandez-Perez, Frijns, Fuertes and Miffre 2018, which is
cross-sectional evidence). Records and summaries of these were seen through a search, not the full texts. Speculator
positions are 0 on purpose: crowding and hedging-pressure arguments disagree. Flows, premium and sessions: no clear prior.

## Left out
LBMA's site (refuses automated requests); TFF report (no gold; legacy covers the other markets); platinum, euro and
yen positioning; IAU and GDX volume (no holdings for IAU; miners add little that is gold-specific).

## Least certain
Release timing before 2001 (21 days is a margin, not a verified calendar); the ION and shutdown dates are from
memory and `data.py`; whether the archive was ever posted more than one business day late.

Tests: `python -m pytest tests/test_r4_gold_specific.py`.
