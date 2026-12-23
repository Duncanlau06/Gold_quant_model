"""Round 6: evaluate dip buying once (reports/round6/PROTOCOL.md). Writes reports/round6/results.json.

    python scripts/r6_dip.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from gold_quant import dip as D  # noqa: E402
from gold_quant.backtest import buy_and_hold, performance, run_backtest  # noqa: E402
from gold_quant.evaluation import deflated_sharpe  # noqa: E402
from gold_quant.r4 import harness as H  # noqa: E402
from gold_quant.r4.core import AS_OF, TEST_START  # noqa: E402

VERSIONS = ("dip_features", "dip_all", "dip_model")
EARLY_END = pd.Timestamp("2008-12-03")
KEEP = ("cagr", "vol", "sharpe", "max_drawdown", "exposure", "turnover_per_year")
GOLD = "gold strategy"


def run(close, rf, X, version, start, end, depth=D.DEPTH, lag=1):
    pos = D.positions(close, rf, X, version, depth)
    return run_backtest(pos.loc[:end], close.pct_change().loc[:end], rf, 2.0, lag).loc[start:end].iloc[1:]


def perf(bt):
    return {k: float(v) for k, v in performance(bt).items() if k in KEEP}


def looks_ahead(close, rf, X) -> bool:
    rng = np.random.default_rng(0)
    days = close.loc[TEST_START:].index
    for q in (0.2, 0.5, 0.8):
        cut = days[int(len(days) * q)]
        c2, X2 = close.copy(), X.copy()
        after = c2.index > cut
        c2[after] = c2[~after].iloc[-1] * np.exp(np.cumsum(rng.normal(0, 0.02, after.sum())))
        X2.loc[X2.index > cut] = rng.normal(size=(int((X2.index > cut).sum()), X2.shape[1]))
        for v in VERSIONS:
            if not D.positions(close, rf, X, v).loc[:cut].equals(D.positions(c2, rf, X2, v).loc[:cut]):
                return True
    return False


def main() -> None:
    mk, long = H.gold_market(), H.extended_market()
    X = pd.read_pickle(ROOT / "data" / "r4" / "features.pkl")
    close, rf = long.close.dropna().loc[:AS_OF], long.rf
    # Test years on GLD (features are on GLD's days); gold's longer history trains the model and covers 2001-2008.
    gld = mk.close.loc[:AS_OF]
    full = pd.concat([close.loc[: gld.index[0]].iloc[:-1] * gld.iloc[0] / close.loc[gld.index[0]], gld])
    cash = mk.rf.reindex(full.index).fillna(long.rf.reindex(full.index)).fillna(0.0)
    feats = X.reindex(full.index)
    names = (GOLD, *VERSIONS, "dip trades alone")
    test = {v: run(full, cash, feats, v, TEST_START, AS_OF) for v in names}
    test["buy and hold"] = buy_and_hold(full.pct_change(), cash).loc[test[GOLD].index]
    first = D.positions(full, cash, feats, GOLD).first_valid_index()
    early = {v: run(full, cash, feats, v, first, EARLY_END, lag=2) for v in names if v != "dip_model"}

    def sharpe(v, **kw):
        return perf(run(full, cash, feats, v, TEST_START, AS_OF, **kw))["sharpe"]

    variants = {"dips of 3%": {v: sharpe(v, depth=0.03) for v in ("dip_features", GOLD)},
                "dips of 8%": {v: sharpe(v, depth=0.08) for v in ("dip_features", GOLD)},
                "one close later": {v: sharpe(v, lag=2) for v in ("dip_features", GOLD)}}
    t = {k: perf(b) for k, b in test.items()}
    e = {k: perf(b) for k, b in early.items()}
    diff = {f"{a} - {b}": H.sharpe_diff(test[a]["excess"], test[b]["excess"], n_boot=5000)
            for a, b in [("dip_features", GOLD), ("dip_features", "dip_all"), ("dip_all", GOLD), ("dip_model", GOLD)]}
    better = lambda p: p["dip_features"]["sharpe"] > p[GOLD]["sharpe"] and p["dip_features"]["max_drawdown"] >= p[GOLD]["max_drawdown"]
    checks = {
        "1. since 2008: higher Sharpe ratio, worst loss not deeper": better(t),
        "2. 2001 to 2008: the same": better(e),
        "3. features add something in both periods": all(p["dip_features"]["sharpe"] > p["dip_all"]["sharpe"] for p in (t, e)),
        "4. dips of 3% and 8%, one close later": all(v["dip_features"] > v[GOLD] for v in variants.values()),
        "5. no look-ahead": not looks_ahead(full, cash, feats),
    }
    import r4_final
    r5 = json.loads((ROOT / "reports" / "round5" / "results.json").read_text())
    trials = r4_final.all_trials() + [v["sharpe"] for k, v in r5["test"]["performance"].items() if k in ("equal_shares", "month_end", "equal_risk", "no_trend")]
    trials += [t[v]["sharpe"] for v in VERSIONS]
    trend = D.positions(full, cash, feats, GOLD)
    buys = {}
    for v in ("dip_features", "dip_all", "dip_model"):
        if v == "dip_model":
            ok = D.model_says_buy(feats, full, cash)
        else:
            ok = D.confirmed(feats) if v == "dip_features" else pd.Series(True, full.index)
        held = D.dip_trade(full, ok).loc[TEST_START:AS_OF]
        buys[v] = {"dips bought": int(((held == 1) & (held.shift() != 1)).sum()), "share of days in a dip trade": float(held.mean())}
    last = full.index[-1]
    results = {
        "test": {"start": str(test[GOLD].index[0].date()), "end": str(last.date()), "days": len(test[GOLD]), "performance": t, "differences": diff},
        "early": {"start": str(early[GOLD].index[0].date()), "end": str(early[GOLD].index[-1].date()), "performance": e},
        "variants": variants, "checks": checks, "recommended": all(checks.values()),
        "buys since 2008": buys,
        "today": {"date": str(last.date()), "below 63-day high": float(full.iloc[-1] / full.tail(63).max() - 1),
                  "conditions": {c: float(feats[c].iloc[-1]) for c in D.CONDITIONS},
                  "positions": {v: float(D.positions(full, cash, feats, v).iloc[-1]) for v in names}},
        "trials counted": len(trials),
        "deflated Sharpe ratio": {k: deflated_sharpe(test[k]["excess"], trials) for k in (GOLD, *VERSIONS)},
    }
    (ROOT / "reports" / "round6" / "results.json").write_text(json.dumps(results, indent=1, default=float) + "\n")
    pd.DataFrame({k: b["ret"] for k, b in test.items()}).round(8).to_csv(
        ROOT / "reports" / "round6" / "returns.csv.gz", index_label="date", compression={"method": "gzip", "mtime": 0})
    print(pd.DataFrame(t).T.round(3).to_string()); print(pd.DataFrame(e).T.round(3).to_string())
    print(pd.DataFrame(diff).T.round(3).to_string())
    print(json.dumps({k: results[k] for k in ("variants", "checks", "recommended", "buys since 2008", "today", "trials counted", "deflated Sharpe ratio")}, indent=1))


if __name__ == "__main__":
    main()
