"""Log today's decision of the frozen gold rule (paper/rule.json).

    python scripts/paper_log.py            append any final day not yet logged
    python scripts/paper_log.py --status   health of the log; shows no performance
    python scripts/paper_log.py --evaluate the one planned evaluation, after 2027
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gold_quant import paper  # noqa: E402
from gold_quant.data import download_yahoo, download_yahoo_ohlc  # noqa: E402

START = "2004-01-01"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--status", action="store_true")
    g.add_argument("--evaluate", action="store_true")
    args = ap.parse_args()
    rule, now = paper.load_rule(), datetime.now(timezone.utc)

    if args.status:
        log = paper.read_log()
        paper.verify(log, rule)
        if log.empty:
            print("log is empty")
            return
        last = log.iloc[-1]
        print(f"{len(log)} rows, {log['date'].iloc[0]} to {last['date']}; hashes intact; rule {last['rule']}")
        print(f"on time: {(log['on_time'] == 'True').mean():.1%}; largest drift {log['drift'].astype(float).max():.4f}")
        print(f"latest: hold {float(last['weight']):.1%} GLD (shadow {float(last['shadow_weight']):.1%}), rest in T-bills")
    elif args.evaluate:
        if now.astimezone(paper.NY).date().isoformat() <= rule["evaluation"]["end"]:
            sys.exit(f"The holdout is evaluated once, after {rule['evaluation']['end']}. Use --status until then.")
        ohlc = download_yahoo_ohlc("GLD", START)
        rf = (download_yahoo("^IRX", START) / 100 / 252).reindex(ohlc.index).ffill().shift(1).fillna(0).clip(lower=0)
        print(json.dumps(paper.evaluate(paper.read_log(), ohlc["Open"], ohlc["Close"], rf, rule, now), indent=2, default=float))
    else:
        # Bypasses the research cache and its 2026 cut-off on purpose: decisions need today's price.
        try:
            quote = paper.fetch_quote("GLD")
        except Exception as exc:  # the daily history alone is usually enough
            print(f"quote unavailable: {exc}")
            quote = None
        rows, problem = paper.run(download_yahoo("GLD", START), quote, rule, now)
        for r in rows:
            print(f"{r['date']}: hold {float(r['weight']):.1%} GLD (shadow {float(r['shadow_weight']):.1%}), on time: {r['on_time']}")
        if problem:
            sys.exit(problem)
        if not rows:
            print("nothing new to log")


if __name__ == "__main__":
    main()
