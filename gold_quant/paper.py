"""Paper-trading log of the frozen gold rule and its shadow.

The rule lives in ``paper/rule.json`` and is not to be changed: a different rule needs a
new file and a new log. Each row of ``paper/log.csv`` is written once, after the close it
describes, and carries a hash of the row before it, so later edits are detectable.

Nothing here computes performance except ``evaluate``, which refuses to run before the
date fixed in the rule. Looking at results early and then deciding when to stop would
spend the holdout.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, time, timedelta
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .backtest import trend_signal, vol_target_weights
from .data import _YAHOO_CHART, _YAHOO_HEADERS, _get
from .r3_hmm import HMMParams, forward_filter, observations

ROOT = Path(__file__).resolve().parent.parent
RULE_PATH = ROOT / "paper" / "rule.json"
LOG_PATH = ROOT / "paper" / "log.csv"
NY = ZoneInfo("America/New_York")
BAR_FINAL = time(16, 30)  # treat a day's bar as final from this New York time
COLUMNS = ["date", "recorded_utc", "on_time", "close", "trend", "vol_weight", "weight", "shadow_weight",
           "drift", "rule", "prev_hash", "hash"]
MAX_MOVE = 0.15  # a larger daily move is treated as a data error


def load_rule(path: Path = RULE_PATH) -> dict:
    return json.loads(path.read_text())


def rule_id(rule: dict) -> str:
    return hashlib.sha256(json.dumps(rule, sort_keys=True).encode()).hexdigest()[:12]


# ------------------------------------------------------------------- the rule
def compute(close: pd.Series, rule: dict) -> pd.DataFrame:
    """Every day's decision from closes up to that day only."""
    r = rule["primary"]
    trend = trend_signal(close, r["trend_window"])
    vt = vol_target_weights(close.pct_change(), r["target_vol"], r["ewma_lambda"], r["max_weight"])
    out = pd.DataFrame({"close": close, "trend": trend, "vol_weight": vt, "weight": trend * vt})
    h = rule["shadow"]["hmm"]
    par = HMMParams(*(np.array(h[k]) for k in ("startprob", "transmat", "means", "covars")))
    obs = observations(SimpleNamespace(gld=close), h["observations"])
    risky = pd.Series(forward_filter(obs.to_numpy(), par)[:, -1], index=obs.index)
    out["shadow_weight"] = out["weight"] * (1 - risky)
    return out.dropna()


# ------------------------------------------------------------------- the clock
def last_final_day(now: datetime) -> pd.Timestamp:
    """Latest date whose session, if there was one, is over."""
    ny = now.astimezone(NY)
    return pd.Timestamp(ny.date() if ny.time() >= BAR_FINAL else ny.date() - timedelta(days=1))


def final_bars(close: pd.Series, now: datetime) -> pd.Series:
    """Drop today's bar while the New York session may still be running."""
    return close.loc[: last_final_day(now)]


def deadline(day: pd.Timestamp) -> datetime:
    """09:30 New York on the next weekday: the first moment the decision could be traded.
    Exchange holidays are ignored, which can only make the test stricter."""
    nxt = (pd.Timestamp(day) + pd.offsets.BDay(1)).date()
    return datetime.combine(nxt, time(9, 30), tzinfo=NY)


# -------------------------------------------------------------- the newest close
def parse_quote(meta: dict) -> dict:
    """Last regular-session price, its time, and the end of each recent session."""
    def ny(seconds):
        return datetime.fromtimestamp(seconds, NY)

    sessions = {pd.Timestamp(ny(p[0]["start"]).date()): ny(p[0]["end"]) for p in meta["tradingPeriods"]}
    return {"price": float(meta["regularMarketPrice"]), "time": ny(meta["regularMarketTime"]), "sessions": sessions}


def fetch_quote(symbol: str) -> dict:  # pragma: no cover - network
    """Asks for hourly data: only that lists the real end of every session, half days included."""
    params = {"interval": "1h", "range": "5d", "includePrePost": "false"}
    r = _get(_YAHOO_CHART.format(symbol=symbol), params, timeout=30, headers=_YAHOO_HEADERS)
    return parse_quote(r.json()["chart"]["result"][0]["meta"])


def fill_from_quote(close: pd.Series, quote: dict, now: datetime) -> tuple[pd.Series, list[pd.Timestamp]]:
    """Complete the daily closes, and list finished sessions that still have none.

    Overnight, Yahoo can leave the newest daily close blank. The quote then still holds the
    last regular-session price, which is that close; it is used only if the session is over
    and the quote is from its end. Closes after a missing session are dropped, because the
    rule needs every day.
    """
    day = pd.Timestamp(quote["time"].date())
    ended = [d for d in sorted(quote["sessions"]) if d <= last_final_day(now)]
    if day in ended and day not in close.index and quote["time"] >= quote["sessions"][day]:
        close = pd.concat([close, pd.Series([quote["price"]], index=[day])]).sort_index()
    missing = [d for d in ended if d not in close.index]
    if missing:
        close = close.loc[close.index < missing[0]]
    return close, missing


# --------------------------------------------------------------------- the log
def _hash(row: dict) -> str:
    return hashlib.sha256("|".join(str(row[c]) for c in COLUMNS[:-1]).encode()).hexdigest()[:16]


def read_log(path: Path = LOG_PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS, dtype=str)
    return pd.read_csv(path, dtype=str)


def verify(log: pd.DataFrame, rule: dict) -> None:
    """Raise if any row was edited, removed, reordered or written under another rule."""
    prev, rid = "start", rule_id(rule)
    for i, row in enumerate(log.to_dict("records")):
        if row["prev_hash"] != prev or row["hash"] != _hash(row):
            raise ValueError(f"log row {i + 1} ({row['date']}) does not match its hash: the log was altered")
        if row["rule"] != rid:
            raise ValueError(f"log row {i + 1} ({row['date']}) was written under rule {row['rule']}, not {rid}")
        prev = row["hash"]
    if not log["date"].is_monotonic_increasing or log["date"].duplicated().any():
        raise ValueError("log dates are not strictly increasing")


def check_prices(close: pd.Series, now: datetime, max_stale: int = 3) -> None:
    recent = close.pct_change().tail(30).abs()
    if (close <= 0).any() or recent.max() > MAX_MOVE:
        raise ValueError(f"implausible price data (largest recent daily move {recent.max():.1%})")
    stale = len(pd.bdate_range(close.index[-1], now.astimezone(NY).date())) - 1
    if stale > max_stale:
        raise ValueError(f"last price is from {close.index[-1].date()}, {stale} weekdays ago")


def update(close: pd.Series, rule: dict, now: datetime, path: Path = LOG_PATH) -> list[dict]:
    """Append a row for every final day not yet logged. The first run logs one day.
    ``on_time`` is False when the row was written after the trade could have been made;
    ``evaluate`` then keeps the previous position. ``drift`` is the largest difference
    between the last 20 logged weights and the same days recomputed now, so revised
    prices show up."""
    log = read_log(path)
    verify(log, rule)
    close = final_bars(close, now)
    check_prices(close, now)
    d = compute(close, rule)
    new = d.loc[d.index > log["date"].iloc[-1]] if len(log) else d.tail(1)
    past = log.tail(20)
    again = d.reindex(pd.DatetimeIndex(past["date"]))
    drift = max((float(np.nan_to_num(np.abs(again[c].to_numpy() - past[c].astype(float).to_numpy()), nan=1.0).max())
                 for c in ("weight", "shadow_weight")), default=0.0) if len(past) else 0.0
    prev, rows = (log["hash"].iloc[-1] if len(log) else "start"), []
    for day, x in new.iterrows():
        row = {"date": str(day.date()), "recorded_utc": now.astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "on_time": str(now < deadline(day)), "close": f"{x['close']:.4f}", "trend": str(int(x["trend"])),
               "vol_weight": f"{x['vol_weight']:.6f}", "weight": f"{x['weight']:.6f}",
               "shadow_weight": f"{x['shadow_weight']:.6f}", "drift": f"{drift:.6f}",
               "rule": rule_id(rule), "prev_hash": prev}
        prev = row["hash"] = _hash(row)
        rows.append(row)
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=COLUMNS).to_csv(path, mode="a", header=not path.exists(), index=False)
    return rows


def run(close: pd.Series, quote: dict | None, rule: dict, now: datetime, path: Path = LOG_PATH) -> tuple[list[dict], str | None]:
    """One scheduled run. Returns the new rows and, if a finished session could not be
    logged, a message: a day must never be skipped in silence."""
    missing = []
    if quote is not None:
        close, missing = fill_from_quote(close, quote, now)
    rows = update(close, rule, now, path)
    if missing:
        return rows, f"no final price yet for {', '.join(str(d.date()) for d in missing)}; the next run tries again"
    weekday = pd.bdate_range(end=last_final_day(now), periods=1)[0]
    if quote is None and read_log(path)["date"].iloc[-1] < str(weekday.date()):
        return rows, f"{weekday.date()} is not logged, and without a quote it is unclear whether it was a trading day"
    return rows, None


# ------------------------------------------------------------- final evaluation
def tradable(log: pd.DataFrame, column: str) -> pd.Series:
    """Logged weights that could have been traded; late rows carry the previous one."""
    s = pd.Series(log[column].astype(float).to_numpy(), index=pd.DatetimeIndex(log["date"]))
    return s.where((log["on_time"] == "True").to_numpy()).ffill()


def evaluate(log: pd.DataFrame, open_: pd.Series, close: pd.Series, rf: pd.Series, rule: dict, now: datetime) -> dict:
    """The one planned look at the holdout: trades at the next open, costs included."""
    from .backtest import performance, run_backtest_open
    from .evaluation import bootstrap_sharpe_diff

    ev = rule["evaluation"]
    start, end = pd.Timestamp(ev["start"]), pd.Timestamp(ev["end"])
    if now.astimezone(NY).date() <= end.date():
        raise PermissionError(f"the holdout is evaluated once, after {end.date()}; use --status until then")
    verify(log, rule)
    close, open_ = close.loc[:end], open_.loc[:end]
    signals = {"primary": tradable(log, "weight"), "shadow": tradable(log, "shadow_weight")}
    signals["buy_and_hold"] = signals["primary"] * 0 + 1
    bt = {k: run_backtest_open(s, open_, close, rf, rule["primary"]["cost_bps"]).loc[start:end] for k, s in signals.items()}
    days = close.loc[start:end].index
    rows = log.set_index(pd.DatetimeIndex(log["date"])).reindex(days)
    return {"performance": {k: performance(b) for k, b in bt.items()},
            "sharpe_vs_buy_and_hold": {k: bootstrap_sharpe_diff(bt[k]["excess"], bt["buy_and_hold"]["excess"]) for k in ("primary", "shadow")},
            "on_time_share": float((rows["on_time"] == "True").mean()),
            "max_drift": float(rows["drift"].astype(float).max())}
