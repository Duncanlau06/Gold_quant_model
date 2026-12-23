"""Round 5: evaluate the gold strategy's rule on six asset classes, once (reports/round5/PROTOCOL.md).

Writes reports/round5/results.json and returns.csv.gz, and prints the tables of the summary. A later
run with other numbers, for example after a new download, is refused unless --reason says why.

    python scripts/r5_multi_asset.py
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from gold_quant import multi_asset as M  # noqa: E402
from gold_quant.backtest import performance  # noqa: E402
from gold_quant.evaluation import deflated_sharpe  # noqa: E402
from gold_quant.r4 import harness as H  # noqa: E402
from gold_quant.r4.core import AS_OF, TEST_START  # noqa: E402

OUT = ROOT / "reports" / "round5"
EARLY_END = pd.Timestamp("2008-12-03")
PERIODS = {"2008-2012": ("2008-12-05", "2012-12-31"), "2013-2018": ("2013-01-01", "2018-12-31"),
           "2019-2022": ("2019-01-01", "2022-12-31"), "2023-2026": ("2023-01-01", "2026-12-31")}
KEEP = ("cagr", "vol", "sharpe", "max_drawdown", "exposure", "turnover_per_year")
GOLD, MULTI = "gold strategy", "equal_shares"


def perf(bt: pd.DataFrame) -> dict[str, float]:
    return {k: float(v) for k, v in performance(bt).items() if k in KEEP}


def all_runs(closes: pd.DataFrame, rf: pd.Series, start, end, lag: int = 1) -> dict[str, pd.DataFrame]:
    """Every version, the gold strategy and the two mixes on the same days."""
    runs = {v: M.run_version(closes, rf, v, start, end, lag=lag) for v in M.VERSIONS}
    runs[GOLD] = M.run_version(closes[["gold"]], rf, "equal_shares", start, end, lag=lag)
    runs["buy and hold of the six"] = M.buy_and_hold_all(closes, rf, start, end, lag=lag)
    runs["60% stocks, 40% Treasuries"] = M.fixed_mix(closes, rf, {"US stocks": 0.6, "Treasuries": 0.4}, start, end)
    return runs


def compare(runs: dict[str, pd.DataFrame]) -> dict:
    d = {f"{a} - {b}": H.sharpe_diff(runs[a]["excess"], runs[b]["excess"], n_boot=5000)
         for a, b in [(MULTI, GOLD), (MULTI, "no_trend"), (MULTI, "buy and hold of the six"), ("month_end", GOLD), ("equal_risk", GOLD),
                      ("no_trend", GOLD), (MULTI, "60% stocks, 40% Treasuries")]}
    return {"performance": {k: perf(b) for k, b in runs.items()}, "differences": d}


def looks_ahead(closes: pd.DataFrame, cuts, seed: int = 0) -> bool:
    """Do wrong prices after a cut change any share wanted up to it?"""
    rng = np.random.default_rng(seed)
    for cut in cuts:
        wrong = closes.copy()
        after = wrong.index > pd.Timestamp(cut)
        wrong.loc[after] = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, (after.sum(), closes.shape[1])), axis=0))
        for v in ("equal_shares", "equal_risk", "no_trend"):
            a, b = M.wanted_shares(closes, v).loc[:cut], M.wanted_shares(wrong, v).loc[:cut]
            if not a.equals(b):
                return True
    return False


def decide(test: dict, early: dict, variants: dict[str, dict], leak: bool) -> dict:
    """The decision rule of the protocol. ``variants`` holds the Sharpe ratio of each variant and
    that of the gold strategy it has to beat."""
    def better(perfs: dict, a: str, b: str) -> bool:
        return perfs[a]["sharpe"] > perfs[b]["sharpe"] and perfs[a]["max_drawdown"] >= perfs[b]["max_drawdown"]

    t, e = test["performance"], early["performance"]
    checks = {
        "1. test years: higher Sharpe ratio, worst loss not deeper": better(t, MULTI, GOLD),
        "2. 2001 to 2008: the same": better(e, MULTI, GOLD),
        "3. without any one asset, with other funds, one close later": all(v["sharpe"] > v["gold strategy"] for v in variants.values()),
        "4. no look-ahead": not leak,
    }
    return {"checks": checks, "recommended": all(checks.values()),
            "gain shown (p < 0.05)": test["differences"][f"{MULTI} - {GOLD}"]["p"] < 0.05,
            "trend filter stays": not (better(t, "no_trend", MULTI) and better(e, "no_trend", MULTI)),
            "month_end may be used": t["month_end"]["sharpe"] >= t[MULTI]["sharpe"] - 0.05
            and t["month_end"]["max_drawdown"] >= t[MULTI]["max_drawdown"] - 0.03}


def evaluate(closes: pd.DataFrame, others: pd.DataFrame, early: pd.DataFrame, rf: pd.Series, rf_early: pd.Series,
             start=TEST_START, end=AS_OF, early_end=EARLY_END) -> tuple[dict, dict[str, pd.DataFrame]]:
    runs, late = all_runs(closes, rf, start, end), all_runs(closes, rf, start, end, lag=2)
    early_start = M.rule(early["gold"]).first_valid_index() + pd.offsets.BDay(0)
    early_start = early.index[early.index > early_start][0]  # trades are one close late, so one more day
    early_runs = all_runs(early, rf_early, early_start, early_end, lag=2)
    test, before = compare(runs), compare(early_runs)

    base = perf(runs[GOLD])["sharpe"]
    variants = {f"without {a}": {"sharpe": perf(M.run_version(closes.drop(columns=a), rf, MULTI, start, end))["sharpe"], GOLD: base}
                for a in closes}
    variants["other funds"] = {"sharpe": perf(M.run_version(others, rf, MULTI, start, end))["sharpe"], GOLD: base}
    variants["one close later"] = {"sharpe": perf(late[MULTI])["sharpe"], GOLD: perf(late[GOLD])["sharpe"]}
    days = closes.loc[start:end].index
    leak = looks_ahead(closes.loc[:end], [days[int(len(days) * q)] for q in (0.2, 0.5, 0.8)])

    def sharpe(**kw) -> dict[str, float]:
        return {MULTI: perf(M.run_version(closes, rf, MULTI, start, end, **kw))["sharpe"],
                GOLD: perf(M.run_version(closes[["gold"]], rf, MULTI, start, end, **kw))["sharpe"]}

    alone = {a: M.run_version(closes[[a]], rf, MULTI, start, end) for a in closes}
    held = {a: M.fixed_mix(closes, rf, {a: 1.0}, start, end) for a in closes}
    corr = pd.DataFrame({a: b["excess"] for a, b in alone.items()}).corr().to_numpy()
    before_alone = {}
    for a in early:
        first = max(early_start, early.index[early.index > M.rule(early[a]).first_valid_index()][0])
        before_alone[a] = {"from": str(first.date()), "rule": perf(M.run_version(early[[a]], rf_early, MULTI, first, early_end, lag=2)),
                           "buy and hold": perf(M.fixed_mix(early, rf_early, {a: 1.0}, first, early_end))}
    before_risk, before_k = M.at_risk_of(early_runs[MULTI], early_runs[GOLD])
    same_risk, k = M.at_risk_of(runs[MULTI], runs[GOLD])
    shares = {v: M.wanted_shares(closes.loc[:end], v).iloc[-1] for v in (MULTI, "equal_risk", "no_trend")}
    c = closes.loc[:end]
    decided = M.month_ends(c.index)[lambda x: x].index[-1]
    results = {
        "test": {"start": str(runs[MULTI].index[0].date()), "end": str(runs[MULTI].index[-1].date()), "days": len(runs[MULTI]), **test},
        "early": {"start": str(early_runs[MULTI].index[0].date()), "end": str(early_runs[MULTI].index[-1].date()),
                  "days": len(early_runs[MULTI]), **before},
        "variants": variants,
        "decision": decide(test, before, variants, leak),
        "described only": {
            "one close later": {k_: perf(b)["sharpe"] for k_, b in late.items()},
            "average of days": {n: sharpe(window=n) for n in (100, 150, 200, 250, 300)},
            "volatility target": {t: sharpe(target=t) for t in (0.10, 0.15, 0.20)},
            "cost in percent": {b / 100: sharpe(cost_bps=b) for b in (2.0, 5.0, 10.0)},
            "by period": {p: {k_: perf(b.loc[a:z]) for k_, b in runs.items()} for p, (a, z) in PERIODS.items() if len(runs[MULTI].loc[a:z]) > 20},
            "each asset alone": {a: {"rule": perf(alone[a]), "buy and hold": perf(held[a])} for a in closes},
            "average correlation of the six": float(corr[np.triu_indices_from(corr, 1)].mean()),
            "at the risk of the gold strategy": {"factor": k, "largest position": float(same_risk["position"].max()), **perf(same_risk)},
            "today": {"date": str(c.index[-1].date()), "shares": {v: s.to_dict() for v, s in shares.items()},
                      "close against its 200-day average": (c.iloc[-1] / c.tail(200).mean() - 1).to_dict()},
        },
        "added after the results": {
            "2001-2008, each asset alone": before_alone,
            "2001-2008, at the risk of the gold strategy": {"factor": before_k, **perf(before_risk)},
            "month_end, shares decided on": {str(decided.date()): M.wanted_shares(c).loc[decided].to_dict()},
        },
    }
    return results, runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reason", help="why the recorded numbers may change")
    args = ap.parse_args()
    mk, long = H.gold_market(), H.extended_market()
    closes = M.load_closes(M.FUNDS, mk.close.index, gold=mk.close)
    others = M.load_closes(M.OTHER_FUNDS, mk.close.index)
    early = M.load_closes(M.MUTUAL_FUNDS, long.close.index, gold=long.close)
    results, runs = evaluate(closes, others, early, mk.rf, long.rf)

    import r4_final
    earlier = r4_final.all_trials()
    trials = earlier + [results["test"]["performance"][v]["sharpe"] for v in M.VERSIONS]
    results["trials counted"] = len(trials)
    results["deflated Sharpe ratio"] = {k: deflated_sharpe(runs[k]["excess"], trials) for k in (*M.VERSIONS, GOLD)}
    results["evaluated"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if args.reason:
        results["changed because"] = args.reason

    path = OUT / "results.json"
    if path.exists():
        old = json.loads(path.read_text())
        moved = {v: (old["test"]["performance"][v]["sharpe"], results["test"]["performance"][v]["sharpe"]) for v in M.VERSIONS}
        if any(abs(a - b) > 1e-9 for a, b in moved.values()):
            if not args.reason:
                raise SystemExit(f"the recorded Sharpe ratios would change: {moved}. Say why with --reason, or keep the record.")
        else:
            results["evaluated"] = old["evaluated"]
    path.write_text(json.dumps(results, indent=1, default=float) + "\n")
    frame = pd.DataFrame({k: b["ret"] for k, b in runs.items()} | {"T-bills": runs[MULTI]["rf"]})
    frame.round(8).to_csv(OUT / "returns.csv.gz", index_label="date", compression={"method": "gzip", "mtime": 0})
    show(results)


def show(r: dict) -> None:
    pd.set_option("display.width", 170)
    for part in ("test", "early"):
        print(f"\n{part}: {r[part]['start']} to {r[part]['end']}, {r[part]['days']} days")
        print(pd.DataFrame(r[part]["performance"]).T.round(3).to_string())
        print(pd.DataFrame(r[part]["differences"]).T.round(3).to_string())
    print("\nvariants\n", pd.DataFrame(r["variants"]).T.round(3).to_string())
    print("\ndecision", json.dumps(r["decision"], indent=1, default=str))
    for k, v in r["described only"].items():
        print(f"\n{k}")
        if k in ("by period", "each asset alone"):
            print(pd.DataFrame({(a, b): c for a, d in v.items() for b, c in d.items()}).T[["sharpe", "cagr", "max_drawdown"]].round(3).to_string())
        elif isinstance(v, dict) and all(isinstance(x, dict) for x in v.values()):
            print(pd.DataFrame(v).round(3).to_string())
        else:
            print(v)
    extra = r["added after the results"]
    print("\n2001-2008, each asset alone\n", pd.DataFrame({(a, b): d[b] for a, d in extra["2001-2008, each asset alone"].items() for b in ("rule", "buy and hold")})
          .T[["sharpe", "cagr", "max_drawdown"]].round(3).to_string())
    print({k: v for k, v in extra.items() if k != "2001-2008, each asset alone"})
    print("\ntrials", r.get("trials counted"), "deflated Sharpe ratio", {k: round(v, 3) for k, v in r.get("deflated Sharpe ratio", {}).items()})


if __name__ == "__main__":
    main()
