"""Gold-specific features: the GLD trust's own records, CFTC positioning and the split of
gold's return by time of day.

Raw tables
----------
``gld_trust``      the SPDR daily archive; usable the next business day (published after the
                   close; the indicative value and midpoint are struck at 16:15).
``gld_cot_*``      weekly Commitments of Traders, futures only: legacy report for gold,
                   silver, copper, dollar index and 10-year notes; disaggregated for gold.
                   Positions are as of Tuesday; availability is in :func:`cot_release`.

Prices (sessions, price shape) come from the base store's ``gold`` table (same day).

The archive no longer contains the LBMA price. The move from the London PM fix to the New
York close is measured as log(indicative value at 16:15 / NAV per share at 10:30), where
the NAV is struck on that day's fix.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ..data import DEFAULT_CACHE, _get, cot_available
from ..r3_feat_data import GLD_ARCHIVE_URL
from .core import AS_OF, FeatureSpec, RawStore, RawTable

CACHE = Path(DEFAULT_CACHE).parent / "r4"
CFTC = "https://publicreporting.cftc.gov/resource/{}.json"
LEGACY, DISAGG = "6dca-aqww", "72hh-3qpy"

ARCHIVE_COLUMNS = {
    "Closing Price": "close",
    "Ounces of Gold per Share": "oz_per_share",
    "NAV/Share at 10:30am NYT": "nav",
    "Indicative Price per Share at 4:15pm NYT": "indicative",
    "Mid point of bid/ask spread at 4:15pm NYT": "mid",
    "Premium/Discount of GLD Mid Point vs Indicative Value of GLD at 4:15pm NYT": "premium",  # percent
    "Daily Share Volume": "volume",  # shares
    "Total Ounces of Gold in the Trust": "ounces",
    "Tonnes of Gold": "tonnes",
}

LEGACY_COLUMNS = {
    "open_interest_all": "oi",
    "noncomm_positions_long_all": "nc_long",
    "noncomm_positions_short_all": "nc_short",
    "comm_positions_long_all": "c_long",
    "comm_positions_short_all": "c_short",
    "traders_tot_all": "traders",
    "conc_net_le_4_tdr_long_all": "conc4_long",  # percent of open interest
    "conc_net_le_4_tdr_short_all": "conc4_short",
}
DISAGG_COLUMNS = {
    "open_interest_all": "oi",
    "m_money_positions_long_all": "mm_long",
    "m_money_positions_short_all": "mm_short",
    "prod_merc_positions_long": "pm_long",
    "prod_merc_positions_short": "pm_short",
}

# table name -> (dataset, contract code, columns, first report kept)
# The disaggregated report started on 4 September 2009; its history came out on 20 October 2009
# (CFTC releases 5710-09 and 5737-09).
DISAGG_HISTORY = "2009-10-21"
COT_TABLES = {
    "gld_cot_gold": (LEGACY, "088691", LEGACY_COLUMNS, "1993-01-01"),
    "gld_cot_disagg": (DISAGG, "088691", DISAGG_COLUMNS, "2006-01-01"),
    "gld_cot_silver": (LEGACY, "084691", LEGACY_COLUMNS, "1993-01-01"),
    "gld_cot_copper": (LEGACY, "085692", LEGACY_COLUMNS, "1993-01-01"),
    "gld_cot_dxy": (LEGACY, "098662", LEGACY_COLUMNS, "1993-01-01"),
    "gld_cot_t10": (LEGACY, "043602", LEGACY_COLUMNS, "1993-01-01"),
}

WEEKLY_RELEASE_FROM = pd.Timestamp("2000-11-01")
# January 2023 cyber incident at ION: the CFTC postponed several reports and worked through
# the backlog until mid-March. Upper bound, like the shutdown table in ``data.py``.
ION_DELAY = ("2023-01-31", "2023-03-07", "2023-03-24")

# Trust flows are blanked before this date: the first weeks are the seeding of a new fund.
FLOWS_FROM = pd.Timestamp("2005-01-03")

_ARCH = "SPDR Gold Trust daily archive"
_NEXT = "next business day"
_COT = "CFTC COT, futures only"
_WEEK = "Tuesday positions, usable 7 days later (longer before Nov 2000 and after delays)"
_PX = "Yahoo GLD (gold table)"
_SAME = "same day"


def _spec(name, group, source, lag, why, sign=0):
    return FeatureSpec(name, group, source, lag, why, sign)


SPECS = [
    # ETF flows
    *[_spec(f"gld_flow_{n}d", "gld_flows", _ARCH, _NEXT,
            f"Change in the trust's tonnes over {n} days measures net investment demand for gold.")
      for n in (5, 21, 63)],
    _spec("gld_flow_to_volume_21d", "gld_flows", _ARCH, _NEXT,
          "Shares created or redeemed relative to shares traded shows how much trading was one-way demand."),
    _spec("gld_flow_accel", "gld_flows", _ARCH, _NEXT,
          "Flows in the last month above the last quarter's monthly pace show demand picking up."),
    _spec("gld_flow_price_divergence", "gld_flows", _ARCH, _NEXT,
          "A price trend that ETF investors do not follow (or the reverse) may be fragile."),
    # premium
    _spec("gld_premium_5d", "gld_premium", _ARCH, _NEXT,
          "A share price above the trust's indicative value signals recent buying pressure."),
    _spec("gld_premium_21d", "gld_premium", _ARCH, _NEXT,
          "A premium that lasts a month signals persistent demand that creations have not met."),
    _spec("gld_premium_z", "gld_premium", _ARCH, _NEXT,
          "The premium against its own past year shows unusual buying or selling pressure."),
    # trading activity
    _spec("gld_dollar_volume_rel", "gld_activity", _ARCH, _NEXT,
          "Unusually heavy trading marks attention and disagreement about gold."),
    _spec("gld_signed_volume_21d", "gld_activity", _ARCH, _NEXT,
          "Volume on up days against down days shows which side has been pressing."),
    _spec("gld_illiquidity", "gld_activity", _ARCH, _NEXT,
          "A larger price move per dollar traded means liquidity is scarce and may carry a premium."),
    # sessions
    *[_spec(f"gld_{part}_{n}d", "gld_sessions", _PX, _SAME,
            f"Return earned {what} over {n} days separates the demand of different investor groups.")
      for part, what in (("overnight", "overnight, while Asia and London trade,"), ("ny_session", "in the New York session"))
      for n in (21, 63)],
    _spec("gld_tug_of_war_63d", "gld_sessions", _PX, _SAME,
          "A wide gap between overnight and New York returns shows two investor groups pulling apart."),
    *[_spec(f"gld_fix_to_close_{n}d", "gld_sessions", _ARCH, _NEXT,
            f"Drift from the London afternoon fix to the New York close over {n} days reflects US-hours demand.")
      for n in (21, 63)],
    # speculators
    _spec("gld_cot_spec_net_z", "gld_speculators", _COT, _WEEK,
          "Large speculative net longs can mean crowding, or a premium for taking over hedgers' risk."),
    _spec("gld_cot_spec_net_chg4", "gld_speculators", _COT, _WEEK,
          "A month of speculative buying shows fresh demand that may persist or be exhausted."),
    _spec("gld_cot_spec_net_chg13", "gld_speculators", _COT, _WEEK,
          "A quarter of speculative buying shows the direction of the slower positioning cycle."),
    _spec("gld_cot_spec_net_pct", "gld_speculators", _COT, _WEEK,
          "The percentile of net positions within three years marks extremes that may unwind."),
    _spec("gld_cot_spec_long_z", "gld_speculators", _COT, _WEEK,
          "Unusually many speculative longs are positions that could be liquidated."),
    _spec("gld_cot_spec_short_z", "gld_speculators", _COT, _WEEK,
          "Unusually many speculative shorts are positions that could be covered."),
    _spec("gld_cot_mm_net_z", "gld_speculators", _COT, _WEEK,
          "Managed money is the fast trend-following part of speculative positioning."),
    _spec("gld_cot_mm_net_chg4", "gld_speculators", _COT, _WEEK,
          "A month of managed-money buying shows short-term speculative momentum."),
    # hedgers: hedging-pressure theory says expected returns are high when hedgers are short
    _spec("gld_cot_comm_net_z", "gld_hedgers", _COT, _WEEK,
          "Hedging pressure: the more hedgers are net short, the larger the premium for holding futures.", -1),
    _spec("gld_cot_producer_net_z", "gld_hedgers", _COT, _WEEK,
          "Hedging pressure measured on producers and merchants alone, without swap dealers.", -1),
    # market structure
    _spec("gld_cot_conc4_long_z", "gld_structure", _COT, _WEEK,
          "A long side held by few traders is exposed to their exit."),
    _spec("gld_cot_conc4_short_z", "gld_structure", _COT, _WEEK,
          "A short side held by few traders can be squeezed or can absorb demand."),
    _spec("gld_cot_traders_z", "gld_structure", _COT, _WEEK,
          "The number of large traders measures how broad participation is."),
    _spec("gld_cot_oi_growth_13w", "gld_structure", _COT, _WEEK,
          "Growing open interest signals money entering the futures market, which tends to precede higher commodity prices.", 1),
    # related markets
    *[_spec(f"gld_cot_{m}_spec_net_z", "gld_related_positioning", _COT, _WEEK, why) for m, why in (
        ("silver", "Speculative positioning in silver shows appetite for precious metals."),
        ("copper", "Speculative positioning in copper shows the appetite for growth and inflation assets."),
        ("dxy", "Crowded dollar positions can unwind and move the price of gold in dollars."),
        ("t10", "Positioning in 10-year notes reflects the rate view that drives gold's opportunity cost."))],
    # price shape
    _spec("gld_skew_63d", "gld_price_shape", _PX, _SAME,
          "Investors overpay for positive skewness, so high skewness goes with lower later returns.", -1),
    _spec("gld_up_share_63d", "gld_price_shape", _PX, _SAME,
          "The share of up days shows how steady the recent trend has been."),
    _spec("gld_close_location_21d", "gld_price_shape", _PX, _SAME,
          "Closes near the day's high show buyers in control into the close."),
]


# ------------------------------------------------------------------- downloading
def parse_archive(raw: pd.DataFrame) -> pd.DataFrame:
    """The archive sheet as numbers. Holiday text ("US Holiday", "NYSE Closed", "HOLIDAY",
    "AWAITED") becomes NaN; rows with no number at all are dropped."""
    raw = raw.rename(columns=lambda c: " ".join(str(c).split()))
    missing = [c for c in ARCHIVE_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"archive columns missing: {missing}")
    out = raw[list(ARCHIVE_COLUMNS)].rename(columns=ARCHIVE_COLUMNS).apply(pd.to_numeric, errors="coerce")
    out.index = pd.DatetimeIndex(pd.to_datetime(raw["Date"], format="%d-%b-%Y"), name="date")
    positive = [c for c in out.columns if c != "premium"]
    out[positive] = out[positive].where(out[positive] > 0)
    return out.dropna(how="all").sort_index()


def _download_archive() -> pd.DataFrame:  # pragma: no cover - network
    r = requests.get(GLD_ARCHIVE_URL, timeout=120, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    return parse_archive(pd.read_excel(io.BytesIO(r.content), sheet_name="US GLD Historical Archive"))


def _download_cot(dataset: str, code: str, columns: dict) -> pd.DataFrame:  # pragma: no cover - network
    rows = _get(CFTC.format(dataset), {
        "$where": f"cftc_contract_market_code='{code}'",
        "$select": ",".join(["report_date_as_yyyy_mm_dd", *columns]),
        "$order": "report_date_as_yyyy_mm_dd",
        "$limit": 50000,
    }).json()
    df = pd.DataFrame(rows).rename(columns=columns)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("report_date_as_yyyy_mm_dd")), name="date").normalize()
    return df.reindex(columns=list(columns.values())).apply(pd.to_numeric, errors="coerce").sort_index()


def _cached(name: str, fetch, refresh: bool) -> pd.DataFrame:
    path = CACHE / f"{name}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=["date"], index_col="date")
    df = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index_label="date")
    return df


def cot_release(report_dates: pd.DatetimeIndex) -> pd.Series:
    """First day at whose close each report may be used: 7 days after the report date
    (``cot_available``, which also handles shutdowns); 21 days before November 2000, when
    reports came out every other week; after the 2023 ION backlog; and never before an older
    report, because the features look back over several of them."""
    dates = pd.DatetimeIndex(report_dates)
    avail = pd.Series(cot_available(dates, 7), index=dates)
    early = dates < WEEKLY_RELEASE_FROM
    avail[early] = dates[early] + pd.Timedelta(days=21)
    first, last, cleared = map(pd.Timestamp, ION_DELAY)
    hit = (dates >= first) & (dates <= last)
    avail[hit] = avail[hit].clip(lower=cleared)
    return avail.cummax()


def trust_table(df: pd.DataFrame) -> RawTable:
    return RawTable.daily(df, 1, _ARCH)


def cot_table(df: pd.DataFrame, not_before: str | None = None) -> RawTable:
    """``not_before``: day from which the whole history of a report could be used."""
    df = df[~df.index.duplicated(keep="last")].sort_index().astype("float64")
    # The features count weeks, but there are two reports a week since 16 December 2026 (and
    # there were in December 1997, December 2001 and February 2003): keep the first.
    df = df[~df.index.to_period("W").duplicated()]
    avail = cot_release(df.index)
    return RawTable(df, avail.clip(lower=pd.Timestamp(not_before)) if not_before else avail, _COT)


def load(calendar: pd.DatetimeIndex, refresh: bool = False) -> dict[str, RawTable]:
    trust = _cached("gld_trust", _download_archive, refresh)
    tables = {"gld_trust": trust_table(trust.loc[:AS_OF])}
    for name, (dataset, code, columns, first) in COT_TABLES.items():
        df = _cached(name, lambda: _download_cot(dataset, code, columns), refresh)
        tables[name] = cot_table(df.loc[first:AS_OF], DISAGG_HISTORY if name == "gld_cot_disagg" else None)
    return tables


# ---------------------------------------------------------------------- features
def _z(s: pd.Series, window: int, min_periods: int) -> pd.Series:
    roll = s.rolling(window, min_periods=min_periods)
    return (s - roll.mean()) / roll.std().where(lambda x: x > 1e-12)


def _trust_features(d: pd.DataFrame) -> dict[str, pd.Series]:
    d = d.dropna(subset=["close"])
    out = {}
    tonnes = np.log(d["tonnes"].where(d.index >= FLOWS_FROM))
    for n in (5, 21, 63):
        out[f"gld_flow_{n}d"] = tonnes.diff(n)
    shares = (d["ounces"] / d["oz_per_share"]).where(d.index >= FLOWS_FROM)
    out["gld_flow_to_volume_21d"] = shares.diff(21) / d["volume"].rolling(21, min_periods=15).sum()
    out["gld_flow_accel"] = out["gld_flow_21d"] - out["gld_flow_63d"] / 3

    ret = np.log(d["close"]).diff()
    flow = out["gld_flow_63d"]
    trend = np.log(d["close"]).diff(63)
    out["gld_flow_price_divergence"] = (
        trend / (ret.rolling(252, min_periods=126).std() * np.sqrt(63))
        - flow / np.sqrt((flow**2).rolling(252, min_periods=126).mean())
    )

    prem = d["premium"]
    out["gld_premium_5d"] = prem.rolling(5, min_periods=3).mean()
    out["gld_premium_21d"] = prem.rolling(21, min_periods=15).mean()
    out["gld_premium_z"] = _z(out["gld_premium_5d"], 252, 126)

    dollar = d["close"] * d["volume"]
    month = dollar.rolling(21, min_periods=15).mean()
    out["gld_dollar_volume_rel"] = np.log(month / dollar.rolling(252, min_periods=126).mean())
    signed = np.sign(ret) * d["volume"]
    out["gld_signed_volume_21d"] = (signed.rolling(21, min_periods=15).sum()
                                    / d["volume"].rolling(21, min_periods=15).sum())
    impact = ret.abs() / dollar
    out["gld_illiquidity"] = np.log(impact.rolling(21, min_periods=15).mean()
                                    / impact.rolling(252, min_periods=126).mean())

    # London fix to New York close, both per share of the same day
    move = np.log(d["indicative"] / d["nav"])
    # on London holidays the NAV repeats the previous fix, so the move would span two days
    fix = d["nav"] / d["oz_per_share"]
    move = move.where((fix / fix.ffill().shift(1) - 1).abs() > 2e-5)
    for n in (21, 63):
        out[f"gld_fix_to_close_{n}d"] = move.rolling(n, min_periods=int(0.75 * n)).mean() * n
    return out


def _price_features(g: pd.DataFrame) -> dict[str, pd.Series]:
    is_gld = g["is_gld"] == 1
    close = g["close"]
    overnight = np.log(g["open"] / close.shift(1)).where(is_gld & is_gld.shift(1, fill_value=False))
    day = np.log(close / g["open"]).where(is_gld)
    out = {}
    for n in (21, 63):
        out[f"gld_overnight_{n}d"] = overnight.rolling(n).sum()
        out[f"gld_ny_session_{n}d"] = day.rolling(n).sum()
    out["gld_tug_of_war_63d"] = out["gld_overnight_63d"] - out["gld_ny_session_63d"]

    ret = np.log(close).diff()
    out["gld_skew_63d"] = ret.rolling(63).skew()
    out["gld_up_share_63d"] = (ret > 0).astype(float).where(ret.notna()).rolling(63).mean()
    spread = (g["high"] - g["low"]).where(lambda x: x > 0)
    location = ((2 * close - g["high"] - g["low"]) / spread).where(is_gld)
    out["gld_close_location_21d"] = location.rolling(21, min_periods=15).mean()
    return out


def _net(d: pd.DataFrame, side: str) -> pd.Series:
    return (d[f"{side}_long"] - d[f"{side}_short"]) / d["oi"].where(d["oi"] > 0)


def _z3y(s: pd.Series) -> pd.Series:
    """Against the trailing three years of weekly reports (at least two years)."""
    return _z(s, 156, 104)


def _cot_features(table: str, d: pd.DataFrame) -> dict[str, pd.Series]:
    if table == "gld_cot_disagg":
        mm = _net(d, "mm")
        return {"gld_cot_mm_net_z": _z3y(mm), "gld_cot_mm_net_chg4": mm.diff(4),
                "gld_cot_producer_net_z": _z3y(_net(d, "pm"))}
    spec = _net(d, "nc")
    if table != "gld_cot_gold":
        return {f"gld_cot_{table.removeprefix('gld_cot_')}_spec_net_z": _z3y(spec)}
    oi = d["oi"].where(d["oi"] > 0)
    return {
        "gld_cot_spec_net_z": _z3y(spec),
        "gld_cot_spec_net_chg4": spec.diff(4),
        "gld_cot_spec_net_chg13": spec.diff(13),
        "gld_cot_spec_net_pct": spec.rolling(156, min_periods=104).rank(pct=True),
        "gld_cot_spec_long_z": _z3y(d["nc_long"] / oi),
        "gld_cot_spec_short_z": _z3y(d["nc_short"] / oi),
        "gld_cot_comm_net_z": _z3y(_net(d, "c")),
        "gld_cot_conc4_long_z": _z3y(d["conc4_long"]),
        "gld_cot_conc4_short_z": _z3y(d["conc4_short"]),
        "gld_cot_traders_z": _z3y(d["traders"]),
        "gld_cot_oi_growth_13w": np.log(oi).diff(13),
    }


def build(store: RawStore) -> pd.DataFrame:
    """Features on ``store.calendar``: computed at each table's own frequency, then aligned."""
    # The archive's closing price runs a day ahead until February 2005: take ours there.
    trust, gold = store["gld_trust"], store["gold"]
    ours = gold["close"].where(gold["is_gld"] == 1).reindex(trust.index).where(trust.index < "2005-03-01")
    trust = trust.assign(close=ours.fillna(trust["close"]))
    blocks = [("gld_trust", _trust_features(trust), 10),
              ("gold", _price_features(store["gold"]), 10)]
    blocks += [(t, _cot_features(t, store[t]), 45) for t in COT_TABLES]
    cols = {}
    for table, features, stale in blocks:
        for name, values in features.items():
            cols[name] = store.align(values.replace([np.inf, -np.inf], np.nan), table, max_stale_days=stale)
    return pd.DataFrame(cols, index=store.calendar)[[s.name for s in SPECS]]
