"""Recompute the round-5 results since December 2008 without any code of this project.

Reads the downloaded price files with the standard library, applies the rules of
reports/round5/PROTOCOL.md in plain loops and compares with reports/round5/results.json.

    python scripts/r5_check.py
"""
import csv
import datetime as dt
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START, END, COST = dt.date(2008, 12, 4), dt.date(2026, 12, 21), 0.0002
FUNDS = {"US stocks": "r5/yahoo_SPY", "foreign stocks": "r5/yahoo_EFA", "real estate": "r5/yahoo_IYR", "Treasuries": "r5/yahoo_IEF",
         "commodities": "r5/yahoo_GSG", "gold": "raw/yahoo_GLD"}
OTHERS = {"US stocks": "VTI", "foreign stocks": "VEA", "real estate": "VNQ", "Treasuries": "TLT", "commodities": "DBC", "gold": "IAU"}


def read(name):
    with open(ROOT / "data" / f"{name}.csv") as f:
        return {dt.date.fromisoformat(d[:10]): float(v) for d, v in list(csv.reader(f))[1:] if v}


class Market:
    def __init__(self, files):
        self.prices = {k: read(f) for k, f in files.items()}
        self.days = sorted(d for d in read("raw/yahoo_GLD") if d <= END)
        self.start = self.days.index(START)
        bill, known, last, j = read("raw/yahoo_IRX"), [], 0.0, 0
        dates = sorted(bill)
        for d in self.days:
            while j < len(dates) and dates[j] <= d:
                last, j = bill[dates[j]], j + 1
            known.append(last)
        self.cash = [0.0] + [max(y / 100 / 252, 0.0) for y in known[:-1]]  # the yield known the day before
        self.moves = {k: [0.0] + [p[b] / p[a] - 1 if a in p and b in p else 0.0 for a, b in zip(self.days, self.days[1:])]
                      for k, p in self.prices.items()}
        self.last_of_month = [i + 1 < len(self.days) and self.days[i + 1].month != d.month for i, d in enumerate(self.days)]
        self.signals = {k: self.signal(p) for k, p in self.prices.items()}

    def signal(self, price):
        """Per day: position by the rule, by the volatility target alone, and 15% / volatility in an uptrend."""
        out, variance, last200, before = [], 0.0, [], None
        for d in self.days:
            if d not in price:
                out.append((None, None, None))
                continue
            move = 0.0 if before is None else price[d] / before - 1
            variance = 0.94 * variance + 0.06 * move * move if before is not None else 0.0
            before = price[d]
            last200 = (last200 + [before])[-200:]
            if len(last200) < 200 or variance == 0:
                out.append((None, None, None))
                continue
            size = 0.15 / math.sqrt(variance * 252)
            up = before > sum(last200) / 200
            out.append((min(1.0, size) if up else 0.0, min(1.0, size), size if up else 0.0))
        return out

    def run(self, want, monthly=False, late=0):
        """Sharpe ratio, worst loss and yearly return of holding the shares ``want(day)``."""
        held, money, peak, worst, due, excess = {}, 1.0, 1.0, 0.0, 0.0, []
        for i in range(self.start, len(self.days)):
            if i > self.start:
                gain = sum(h * self.moves[k][i] for k, h in held.items()) + (1 - sum(held.values())) * self.cash[i]
                net = gain - due * COST
                money, due = money * (1 + net), 0.0
                peak = max(peak, money)
                worst = min(worst, money / peak - 1)
                excess.append(net - self.cash[i])
                held = {k: h * (1 + self.moves[k][i]) / (1 + gain) for k, h in held.items()}
            if i == self.start or not monthly or self.last_of_month[i]:
                new = want(i - late)
                due = sum(abs(new[k] - held.get(k, 0.0)) for k in new)
                held = new
        mean = sum(excess) / len(excess)
        sd = math.sqrt(sum((x - mean) ** 2 for x in excess) / (len(excess) - 1))
        return {"sharpe": mean / sd * math.sqrt(252), "max_drawdown": worst, "cagr": money ** (252 / len(excess)) - 1}


def equal(m, column=0, without=None):
    names = [k for k in m.signals if k != without]
    return lambda i: {k: m.signals[k][i][column] / len(names) for k in names}


def equal_risk(m):
    def want(i):
        w = {k: s[i][2] / 6 for k, s in m.signals.items()}
        return {k: v / max(1.0, sum(w.values())) for k, v in w.items()}
    return want


def main():
    m, o = Market(FUNDS), Market({k: f"r5/yahoo_{t}" for k, t in OTHERS.items()})
    gold = lambda i: {"gold": m.signals["gold"][i][0]}  # noqa: E731
    record = json.loads((ROOT / "reports" / "round5" / "results.json").read_text())
    perf, var = record["test"]["performance"], record["variants"]
    pairs = {
        "equal_shares": (m.run(equal(m)), perf["equal_shares"]),
        "month_end": (m.run(equal(m), monthly=True), perf["month_end"]),
        "equal_risk": (m.run(equal_risk(m)), perf["equal_risk"]),
        "no_trend": (m.run(equal(m, 1)), perf["no_trend"]),
        "gold strategy": (m.run(gold), perf["gold strategy"]),
        "buy and hold of the six": (m.run(lambda i: {k: 1 / 6 for k in FUNDS}, monthly=True), perf["buy and hold of the six"]),
        "60% stocks, 40% Treasuries": (m.run(lambda i: {"US stocks": 0.6, "Treasuries": 0.4}, monthly=True), perf["60% stocks, 40% Treasuries"]),
        "other funds": (o.run(equal(o)), var["other funds"]),
        "one close later": (m.run(equal(m), late=1), var["one close later"]),
        "gold strategy, one close later": (m.run(gold, late=1), {"sharpe": var["one close later"]["gold strategy"]}),
        **{f"without {k}": (m.run(equal(m, without=k)), var[f"without {k}"]) for k in FUNDS},
    }
    worst = 0.0
    for name, (mine, theirs) in pairs.items():
        gap = max(abs(mine[k] - theirs[k]) for k in mine if k in theirs)
        worst = max(worst, gap)
        print(f"{name:32s} Sharpe ratio {mine['sharpe']:.4f}, recorded {theirs['sharpe']:.4f}, largest gap {gap:.1e}")
    print("all results agree" if worst < 1e-6 else "RESULTS DIFFER")
    return int(worst >= 1e-6)


if __name__ == "__main__":
    sys.exit(main())
