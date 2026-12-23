# Paper-trading log

A live, untouchable record of one frozen rule, for the 2027 holdout. No orders are placed.

- **Primary:** hold GLD above its 200-day average, scaled down to 15% volatility, otherwise T-bills.
- **Shadow:** the same, multiplied by the probability of the calm regime (round 3's best single result).
  It never replaces the primary. Its model was fitted once, on data to 21 December 2026. In round 3 it was
  refitted monthly; today's refit gives the same parameters, but refits during 2027 could have moved.

`rule.json` holds every parameter. Do not edit it or `log.csv`: both are checked on every run. A new
rule needs a new file and a new log.

## How it runs

`.github/workflows/paper-log.yml` runs after each US close and again before the next open, appends one row to
`log.csv` and commits it. It starts once it is on the default branch.

Overnight, Yahoo sometimes leaves the newest daily close blank. The job then takes the last regular-session price
from the quote, which is the same close. If a finished session still has no price, the run fails and GitHub emails
you. One failed run is harmless as long as the next one succeeds before the open.

| column | meaning |
|---|---|
| `weight`, `shadow_weight` | share of the portfolio in GLD, decided at that day's close |
| `on_time` | written before 09:30 New York on the next weekday; late rows are never traded |
| `drift` | largest change in the last 20 logged weights when recomputed; should stay near 0 |
| `prev_hash`, `hash` | each row is chained to the one before, so edits show |

The hashes catch accidents. The proof against a deliberate rewrite is the commit history on GitHub.

```bash
python scripts/paper_log.py --status
```

## Evaluation, fixed in advance

Rows before 2027 are a dry run. Once, after 31 December 2027:

```bash
python scripts/paper_log.py --evaluate
```

Trades are at the next open with 2 bp costs, compared with buying and holding GLD. The command refuses to run
earlier. The process passes if at least 98% of rows are on time and drift stays below 0.005. There is
no pass mark for return: one year cannot tell these rules apart, so the result is reported with its
interval and not used to pick a winner.
