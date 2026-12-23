# Round 4: event and calendar data (`events` module)

Files: `gold_quant/r4/event_dates.py` (static tables), `gold_quant/r4/events.py`, `tests/test_r4_events.py`.
34 features, August 2000 to 21 December 2026. No feature was compared with gold's returns, and no harness
evaluation or configuration was registered.

## Features
| group | n | content |
|---|---|---|
| event_proximity | 8 | days to/since the scheduled FOMC decision, next 1/5/10 flags, events in 10 days, even FOMC-cycle week, days to jobs report |
| event_reaction | 10 | for FOMC and jobs: day return, next-two-days return, 2-year change, mean of last 3, "defied yields" (+1/-1/0) |
| shock | 5 | gold: last 3-sigma move (signed, fading), age, count in 63 days; S&P 500: last move, count |
| seasonality | 2 | past-years mean of the coming month(s), shrunk (n/(n+10)); September/November share of next 21 days |
| demand_calendar | 4 | closeness before and after Lunar New Year and Diwali (45 calendar days) |
| market_calendar | 5 | turn of month, option-expiry week, COMEX first-notice window, index-roll days 5-9, January |

Signs: +1 for the two seasonality features, 0 for all others (no published evidence for gold at this horizon that I found).
Fixed choices, not tuned: half-life 10 days (reactions), 21 days (shocks), 3 sigma on a 63-day standard
deviation, caps of 40 days, season prior of 10 years.

## Point in time
- Distances are Monday-to-Friday counts from the date alone, so truncating the data cannot change them.
  Exchange holidays therefore count as days.
- Every scheduled row has `known_from` / `hidden_from`: March 2020 stays scheduled until 15 March; postponed
  jobs reports keep the old date until the shutdown and the new one from its announcement; the revised 2027
  FOMC calendar appears on 12 November 2026. Unscheduled moves are never visible in advance.
- Reactions use returns up to t. DGS2 is usable the next business day; ^GSPC the same day.
- Before GLD (to November 2004) the close is the 13:30 COMEX settlement, so FOMC afternoon news is
  attributed to the following day.

## Tables and how they were verified
The web-search tool returns summaries of pages, not the pages; a summary can echo the query. "Verified" below
means a summary citing the official or a secondary page agreed.
- **FOMC scheduled, 2000-2027 (28 years).** Written from memory, then searched year by year on
  federalreserve.gov: all 28 years agree. Individual dates not seen in a result: a few (e.g. December 2023).
  Cross-check (also a test): each of the 76 target changes 2000-2026 in DFEDTAR / DFEDTARU falls on a listed
  date or one day after. Search also showed a revision I did not know: on 12 November 2026 the 2027 October
  meeting became strategy-only (no decision) and December moved to 16-17 November.
- **Unscheduled.** Rate decisions only: 2001-01-03, 04-18, 09-17, 2008-01-22, 10-08, 2020-03-03, 03-15.
  Balance-sheet and discount-rate announcements (e.g. 2007-08-17, 2020-03-23) are left out.
- **Jobs report.** BLS rule (third Friday after the week containing the 12th), plus two exceptions I infer from
  known releases: a Friday of 1-3 January moves a week later, and 3/4 July moves to the Thursday before.
  Verified against BLS calendar entries: all dates for reference months December 2025 to December 2026, the
  2013 delays (22 October, 8 November) and the 2025 delays (20 November, 16 December, October not published).
  2000-2025 otherwise rest on the rule and memory. Sanity check without gold: mean absolute 2-year change is
  6.0 bp on rule dates against 3.7 and 3.6 bp a week before and after. Some individual dates may still be off.
- **Announcement days of new dates:** 2013-10-17 matches a dated news result; 2025-11-14,
  2025-11-21 and 2026-02-05 are from memory (the last two set late on purpose).
- **CPI: not verified, so not listed.** The 9th business day stands for the days 7-11 window. Shutdown delays
  are ignored.
- **Lunar New Year.** Search agreed for 2000-05, 2008, 2010, 2012, 2014, 2015, 2018, 2020-23, 2025-27.
  Memory only: 2006, 2007, 2009, 2011, 2013, 2016, 2017, 2019, 2024.
- **Diwali.** Search agreed for 2000-12, 2014, 2015, 2018, 2019, 2022-27 (sources differ by a day in places,
  notably 2024). Memory only: 2013, 2016, 2017, 2020, 2021.
- **Market calendar.** Rules. First-notice day = last business day before the contract month (a CME notice as
  summarised by search; not read in the rulebook). US holidays are ignored in all business-day rules.

## What is uncertain or could still leak
- Two schedule revisions are not modelled: September 2011 (20 became 21) and May 2012 (several meetings moved
  by a day). Before those announcements, distances to the meetings concerned use the final date (1 day).
- Static tables cannot be checked by `check_point_in_time`; the tests cover the cases listed above only.
- Research-design hindsight: the autumn dummy comes from a paper published in 2013 on 1980-2010 data, and the
  FOMC-cycle result was published in 2019. Both overlap the test period. A 2024 study found by search says the
  autumn effect has since reversed; the feature was not changed.
- Many features are sparse or slow (about eight FOMC days a year); expect little power from any one.

## Papers (records found by search in this session)
- Cieslak, Morse, Vissing-Jorgensen (2019), Stock returns over the FOMC cycle, J. Finance 74(5). Read: summary
  of the abstract. About stocks, not gold.
- Baur (2013), The autumn effect of gold, Research in International Business and Finance 27(1). Abstract only;
  the months come from a later paper's description.
- Keloharju, Linnainmaa, Nyberg (2016), Return seasonalities, J. Finance 71(4). Citation and working-paper
  summary only.
- Elder, Miao, Ramchander (2012), Impact of macroeconomic news on metal futures, J. Banking & Finance 36(1).
  Abstract only: payrolls among the largest movers of gold futures within the day.

## Reproduce
`python -m pytest tests/test_r4_events.py -q` (25 tests, offline, about 3 s).
`build_module("events", raw_store(["events"]))` downloads DGS2 and ^GSPC to `data/r4/events/` and runs the
look-ahead test.
