"""Round-4 macro, rates, liquidity and credit features (point-in-time).

Values are today's FRED vintage (no API key, so no first releases). Each row carries a
conservative publication date; features are changes or ratios where possible, so later
rebasing matters less. See reports/round4/data_macro.md.
"""
from __future__ import annotations

import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from pandas.tseries.holiday import USFederalHolidayCalendar

from ..data import DEFAULT_CACHE, _read_series, _write_series, asof_align, fixed_release_dates, load_fred
from .core import AS_OF, FeatureSpec, RawStore, RawTable

log = logging.getLogger(__name__)

CACHE = Path(DEFAULT_CACHE).parent / "r4" / "macro"
START = "1990-01-01"
GPR_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.dta"  # .xls needs xlrd

# table -> FRED series
SERIES: dict[str, tuple[str, ...]] = {
    "mac_rates": ("DGS2", "DGS5", "DGS10", "DGS30", "DTB3", "DFF", "DFII5", "DFII10", "T10YIE", "T5YIFR",
                  "BAA10Y", "AAA10Y"),
    "mac_tp": ("THREEFYTP10",),
    "mac_h41": ("WALCL", "WDTGAL"),
    "mac_custody": ("WMTSEC", "WMTSECL1"),
    "mac_cpi": ("CPIAUCSL", "CPILFESL", "PPIACO"),
    "mac_pce": ("PCEPILFE",),
    "mac_labor": ("PAYEMS", "UNRATE", "SAHMREALTIME"),
    "mac_claims": ("ICSA",),
    "mac_indpro": ("INDPRO",),
    "mac_umich": ("MICH", "UMCSENT"),
    "mac_m2": ("M2SL",),
    "mac_deficit": ("MTSDS133FMS",),
    "mac_gdp": ("GDP",),
    "mac_usd": ("DTWEXB", "DTWEXBGS"),
    "mac_epu": ("USEPUINDXD",),
    "mac_intl": ("IRLTLT01DEM156N", "IRLTLT01JPM156N"),
    "mac_ecb": ("ECBASSETSW",),
    "mac_boj": ("JPNASSETS",),
}

# Releases held up by government shutdowns: (first ref date, last ref date, not before).
SHUTDOWN_DELAYS: dict[str, list[tuple[str, str, str]]] = {
    "mac_cpi": [("2004-01-01", "2004-01-01", "2004-03-18"),  # PPI held up by new industry codes
                ("2004-02-01", "2004-02-01", "2004-04-01"),
                ("2013-09-01", "2013-09-01", "2013-11-01"),  # CPI came 30 Oct 2013
                ("2013-10-01", "2013-10-01", "2013-11-22"),  # PPI came 21 Nov
                ("2025-09-01", "2025-09-01", "2025-11-28"),  # CPI came 24 Oct, PPI 25 Nov
                ("2025-10-01", "2025-11-01", "2026-01-16"),  # PPI for Oct and Nov came 14 Jan
                ("2025-12-01", "2025-12-01", "2026-02-02"),
                ("2026-01-01", "2026-01-01", "2026-03-02")],
    "mac_labor": [("2013-09-01", "2013-09-01", "2013-10-23"),
                  ("2025-09-01", "2025-09-01", "2025-11-21"),
                  ("2025-10-01", "2025-11-01", "2025-12-17")],
    "mac_pce": [("2013-09-01", "2013-09-01", "2013-11-12"),
                ("2018-11-01", "2018-12-01", "2019-03-04"),
                ("2019-01-01", "2019-01-01", "2019-04-01"),
                ("2019-02-01", "2019-02-01", "2019-05-02"),
                ("2025-08-01", "2025-09-01", "2025-12-08"),
                ("2025-10-01", "2025-11-01", "2026-01-26"),
                ("2025-12-01", "2025-12-01", "2026-02-23"),
                ("2026-01-01", "2026-01-01", "2026-03-16"),
                ("2026-02-01", "2026-02-01", "2026-04-13")],
    "mac_claims": [("2025-09-27", "2025-11-08", "2025-11-24")],
    "mac_indpro": [("2013-09-01", "2013-09-01", "2013-10-29"),
                   ("2025-09-01", "2025-09-01", "2025-12-05"),
                   ("2025-10-01", "2025-11-01", "2025-12-29")],
    "mac_deficit": [("2013-09-01", "2013-09-01", "2013-11-01"),
                    ("2018-12-01", "2018-12-01", "2019-02-20"),
                    ("2019-01-01", "2019-01-01", "2019-03-10"),
                    ("2025-10-01", "2025-10-01", "2025-12-01")],
    "mac_gdp": [("2013-07-01", "2013-07-01", "2013-11-08"),
                ("2018-10-01", "2018-10-01", "2019-03-04"),
                ("2025-07-01", "2025-07-01", "2025-12-26"),
                ("2025-10-01", "2025-10-01", "2026-02-23")],
}


def release_dates(table: str, ref: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """First day at whose close a row dated ``ref`` may be used (before weekends roll on)."""
    ref = pd.DatetimeIndex(ref)
    bd, days, months = pd.offsets.BDay, pd.Timedelta, pd.DateOffset
    if table == "mac_rates":
        out = ref + bd(1)
    elif table == "mac_tp":
        out = ref + days(days=10)
    elif table in ("mac_h41", "mac_custody"):  # Wednesday; H.4.1 is out Thursday 16:30, after the close
        holidays = USFederalHolidayCalendar().holidays("1989-01-01", "2030-12-31")  # Thanksgiving week
        out = pd.DatetimeIndex(np.busday_offset(ref.values.astype("datetime64[D]"), 2, roll="backward",
                                                holidays=holidays.values.astype("datetime64[D]")))
    elif table in ("mac_cpi", "mac_deficit"):  # 27th of the next month: CPI came as late as the 26th in 2015
        out = ref + months(months=1, days=26)
    elif table == "mac_pce":  # end of the next month -> 5th of the month after
        out = ref + months(months=2, days=4)
    elif table == "mac_labor":  # 12th of the next month
        out = fixed_release_dates("PAYROLLS", ref)
    elif table == "mac_claims":  # week ending Saturday, out Thursday -> Friday
        out = ref + days(days=6)
    elif table in ("mac_indpro", "mac_intl"):
        out = ref + months(months=1, days=19)
    elif table == "mac_umich":  # final at the end of the month, on FRED a month later
        out = ref + months(months=1, days=4)
    elif table == "mac_m2":
        out = ref + months(months=2)
    elif table == "mac_gdp":  # quarter start -> a week after the advance estimate
        out = ref + months(months=4, days=4)
    elif table == "mac_usd":  # H.10: Monday 16:15 for the week before -> Wednesday
        out = ref + pd.to_timedelta(9 - ref.dayofweek, unit="D")
    elif table == "mac_epu":
        out = ref + bd(3)
    elif table == "mac_gpr":  # the daily file is refreshed about weekly
        out = ref + days(days=8)
    elif table == "mac_ecb":  # week ending Friday, published Tuesday -> Wednesday
        out = ref + days(days=5)
    elif table == "mac_boj":
        out = ref + months(months=1, days=14)
    else:
        raise KeyError(table)
    avail = pd.Series(out, index=ref)
    for first, last, not_before in SHUTDOWN_DELAYS.get(table, []):
        hit = (ref >= pd.Timestamp(first)) & (ref <= pd.Timestamp(last))
        avail[hit] = avail[hit].clip(lower=pd.Timestamp(not_before))
    # Never before an earlier period: features built from a history then use only public rows.
    return pd.DatetimeIndex(avail.cummax().to_numpy())


def make_table(table: str, data: pd.DataFrame, source: str = "") -> RawTable:
    data = data[~data.index.duplicated(keep="last")].sort_index().loc[:AS_OF].astype("float64")
    return RawTable(data, pd.Series(release_dates(table, data.index), index=data.index), source)


def _load_gpr(refresh: bool) -> pd.Series:
    path = CACHE / "gpr_daily.csv"
    if path.exists() and not refresh:
        return _read_series(path)
    r = requests.get(GPR_URL, timeout=90)
    r.raise_for_status()
    d = pd.read_stata(io.BytesIO(r.content))
    s = pd.Series(d["GPRD"].to_numpy(float), index=pd.to_datetime(d["DAY"].astype(int).astype(str), format="%Y%m%d"))
    s = s.dropna().sort_index()
    _write_series(s, path)
    return s


def load(calendar: pd.DatetimeIndex, refresh: bool = False) -> dict[str, RawTable]:
    out = {}
    for table, ids in SERIES.items():
        data = pd.DataFrame({i: load_fred(i, START, CACHE, refresh) for i in ids}).sort_index()
        if table == "mac_custody":  # the new series is zero before July 2007
            data["WMTSECL1"] = data["WMTSECL1"].where(data["WMTSECL1"] > 0)
        if table == "mac_h41":  # reverse repo on the same Wednesday; no operation = zero
            rrp = load_fred("RRPONTSYD", START, CACHE, refresh)
            grid = rrp.reindex(pd.bdate_range(rrp.index[0], data.index[-1])).ffill(limit=5)
            data["RRPONTSYD"] = grid.reindex(data.index).fillna(0.0)
        out[table] = make_table(table, data, "FRED " + ", ".join(data.columns))
    out["mac_gpr"] = make_table("mac_gpr", _load_gpr(refresh).loc[START:].to_frame("GPRD"),
                                "Caldara-Iacoviello daily geopolitical risk index")
    return out


# --------------------------------------------------------------------- features
def _spec(name, group, source, lag, sign, why):
    return FeatureSpec(name, group, source, lag, why, sign)


_D, _H = "next business day", "Wednesday data, Friday"
_CPI, _LAB, _USD = "20th of next month", "12th of next month", "Wednesday of next week"

SPECS = [
    _spec("mac_real10_level", "real_rates", "DFII10; DGS10 - CPI yoy before 2003", _D, 0,
          "The real yield is the opportunity cost of holding gold, but its level says little about next month."),
    _spec("mac_real10_chg_21", "real_rates", "DFII10; proxy before 2003", _D, -1,
          "Rising real yields raise the cost of holding a non-yielding asset."),
    _spec("mac_real10_chg_63", "real_rates", "DFII10; proxy before 2003", _D, -1,
          "A sustained rise in real yields lowers investment demand for gold."),
    _spec("mac_real5_chg_63", "real_rates", "DFII5", _D, -1,
          "The 5-year real yield reflects the expected policy path more than the 10-year."),
    _spec("mac_curve_2s10s", "curve", "DGS10 - DGS2", _D, 0, "The curve slope describes the cycle, with no clear gold sign."),
    _spec("mac_curve_3m10y", "curve", "DGS10 - DTB3", _D, 0, "Inversion signals recession risk and later easing, timing unclear."),
    _spec("mac_policy_path_2y_ffr", "curve", "DGS2 - DFF", _D, -1,
          "A 2-year yield above fed funds means expected tightening, which raises the cost of carry."),
    _spec("mac_y2_chg_63", "curve", "DGS2", _D, -1, "A rising 2-year yield is a hawkish repricing of policy."),
    _spec("mac_y10_chg_63", "curve", "DGS10", _D, 0,
          "Nominal yields mix real yields (bad for gold) and inflation expectations (good)."),
    _spec("mac_ffr_chg_126", "policy", "DFF", _D, -1, "A hiking cycle raises the return on cash relative to gold."),
    _spec("mac_ffr_chg_252", "policy", "DFF", _D, -1, "A year of easing or tightening sets the monetary regime."),
    _spec("mac_cpi_yoy", "inflation", "CPIAUCSL", _CPI, 0,
          "High inflation supports hedging demand but also invites tightening."),
    _spec("mac_cpi_accel_3m", "inflation", "CPIAUCSL", _CPI, 1, "Accelerating inflation raises demand for inflation hedges."),
    _spec("mac_core_cpi_accel", "inflation", "CPILFESL", _CPI, 1,
          "Core inflation running above its yearly rate points to persistent pressure."),
    _spec("mac_core_pce_yoy", "inflation", "PCEPILFE", "5th of second month", 0,
          "The Fed's target measure affects both hedging demand and policy."),
    _spec("mac_ppi_yoy", "inflation", "PPIACO", _CPI, 0, "Producer price inflation reflects commodity cost pressure."),
    _spec("mac_breakeven_chg_63", "inflation", "T10YIE", _D, 1, "Rising market inflation expectations favour real assets."),
    _spec("mac_fwd5y5y_chg_63", "inflation", "T5YIFR", _D, 1,
          "A rise in long-run expected inflation signals weaker policy credibility."),
    _spec("mac_mich_level", "inflation", "MICH", "5th of next month", 0, "Household inflation expectations level."),
    _spec("mac_mich_chg_6m", "inflation", "MICH", "5th of next month", 1,
          "Rising household inflation expectations raise retail hedging demand."),
    _spec("mac_netliq_13w", "liquidity", "WALCL - WDTGAL - RRPONTSYD", _H, 1,
          "More reserves in the private sector loosen financial conditions and lift assets such as gold."),
    _spec("mac_fed_assets_13w", "liquidity", "WALCL", _H, 1, "Balance-sheet expansion is monetary accommodation."),
    _spec("mac_m2_yoy", "liquidity", "M2SL", "two months later", 1, "Faster money growth raises debasement concern."),
    _spec("mac_real_m2_yoy", "liquidity", "M2SL, CPIAUCSL", "two months later", 1,
          "Real money growth measures excess liquidity."),
    _spec("mac_g2_cb_assets_yoy", "liquidity", "ECBASSETSW, JPNASSETS", "one to six weeks later", 1,
          "Foreign central-bank expansion adds global liquidity."),
    _spec("mac_custody_13w", "foreign_official", "WMTSEC, WMTSECL1", _H, 0,
          "Falling custody holdings may mean reserve diversification, or intervention sales that also hit gold."),
    _spec("mac_custody_52w", "foreign_official", "WMTSEC, WMTSECL1", _H, 0,
          "The yearly trend in official Treasury holdings tracks reserve managers' appetite for dollars."),
    _spec("mac_baa_spread", "credit", "BAA10Y", _D, 0, "Credit spreads measure stress; stress can help or hurt gold."),
    _spec("mac_baa_chg_63", "credit", "BAA10Y", _D, 0,
          "Widening spreads bring both safe-haven buying and forced liquidation."),
    _spec("mac_baa_aaa", "credit", "BAA10Y - AAA10Y", _D, 0, "The quality spread isolates default risk."),
    _spec("mac_claims_trend", "growth", "ICSA", "Friday after the week", 1,
          "Claims above their yearly average point to a weakening economy and easier policy."),
    _spec("mac_unrate_chg_6m", "growth", "UNRATE", _LAB, 1, "Rising unemployment brings easier policy."),
    _spec("mac_sahm", "growth", "SAHMREALTIME", _LAB, 1, "The Sahm indicator flags recessions, when the Fed cuts."),
    _spec("mac_payrolls_6m_ann", "growth", "PAYEMS", _LAB, -1, "Strong job growth supports tighter policy and risk assets."),
    _spec("mac_indpro_yoy", "growth", "INDPRO", _CPI, 0, "Industrial growth has opposing demand and policy effects."),
    _spec("mac_umcsent_chg_12m", "growth", "UMCSENT", "5th of next month", 0, "Falling confidence, no clear gold sign."),
    _spec("mac_deficit_gdp", "fiscal", "MTSDS133FMS, GDP", _CPI, 0, "The deficit level is slow and cyclical."),
    _spec("mac_deficit_gdp_chg_12m", "fiscal", "MTSDS133FMS, GDP", _CPI, 1,
          "A widening deficit raises concern about debt and debasement."),
    _spec("mac_term_premium_chg_63", "term_premium", "THREEFYTP10", "10 days", 0,
          "A rising term premium can reflect fiscal worry (good) or a higher hurdle rate (bad)."),
    _spec("mac_epu_rel_1y", "uncertainty", "USEPUINDXD", "3 business days", 1,
          "Policy uncertainty above its yearly norm raises safe-haven demand."),
    _spec("mac_gpr_rel_1y", "uncertainty", "Caldara-Iacoviello GPR", "8 days", 1,
          "Geopolitical risk above its yearly norm raises safe-haven demand."),
    _spec("mac_us_de_10y", "international", "DGS10, IRLTLT01DEM156N", _CPI, 0, "The US-German yield gap level."),
    _spec("mac_us_de_10y_chg_3m", "international", "DGS10, IRLTLT01DEM156N", _CPI, -1,
          "A rising US yield advantage strengthens the dollar."),
    _spec("mac_us_jp_10y_chg_3m", "international", "DGS10, IRLTLT01JPM156N", _CPI, -1,
          "A rising US yield advantage over Japan strengthens the dollar."),
    _spec("mac_usd_broad_21", "dollar", "DTWEXBGS, DTWEXB", _USD, -1, "A stronger dollar makes gold dearer abroad."),
    _spec("mac_usd_broad_63", "dollar", "DTWEXBGS, DTWEXB", _USD, -1, "Dollar trends weigh on the dollar price of gold."),
    _spec("mac_usd_broad_252", "dollar", "DTWEXBGS, DTWEXB", _USD, -1, "A year of dollar strength is a headwind."),
]


def _monthly(s: pd.Series) -> pd.Series:
    s = s.dropna()
    return s.reindex(pd.date_range(s.index[0], s.index[-1], freq="MS")) if len(s) else s


def _yoy(m: pd.Series) -> pd.Series:
    return 100 * (m / m.shift(12) - 1)


def _diff(s: pd.Series, n: int) -> pd.Series:
    s = s.dropna()
    return s - s.shift(n)


def _logchg(s: pd.Series, n: int) -> pd.Series:
    s = s.dropna()
    return np.log(s / s.shift(n))


def build(store: RawStore) -> pd.DataFrame:
    cal = store.calendar
    T = store.tables
    f: dict[str, pd.Series] = {}

    def put(name, values, table, stale):
        values = values.dropna()
        values = values[values.index.isin(T[table].data.index)]
        f[name] = store.align(values, table, stale)

    def known(values, table, when):
        """Latest ``values`` of ``table`` public at each date in ``when``."""
        v = values.dropna()
        return asof_align(v, T[table].available.reindex(v.index), when)

    # daily rates
    r = store["mac_rates"]
    days = r["DGS10"].dropna().index
    cpi = _monthly(store["mac_cpi"]["CPIAUCSL"])
    proxy = r["DGS10"].dropna() - known(_yoy(cpi), "mac_cpi", days)
    tips = r["DFII10"].dropna()
    put("mac_real10_level", tips.combine_first(proxy), "mac_rates", 10)
    for n in (21, 63):  # changes are taken within one source, so the splice adds no jump
        put(f"mac_real10_chg_{n}", _diff(tips, n).combine_first(_diff(proxy, n)), "mac_rates", 10)
    put("mac_real5_chg_63", _diff(r["DFII5"], 63), "mac_rates", 10)
    put("mac_curve_2s10s", r["DGS10"] - r["DGS2"], "mac_rates", 10)
    put("mac_curve_3m10y", r["DGS10"] - r["DTB3"], "mac_rates", 10)
    ffr = r["DFF"].reindex(days)
    put("mac_policy_path_2y_ffr", r["DGS2"].reindex(days) - ffr, "mac_rates", 10)
    put("mac_y2_chg_63", _diff(r["DGS2"], 63), "mac_rates", 10)
    put("mac_y10_chg_63", _diff(r["DGS10"], 63), "mac_rates", 10)
    put("mac_ffr_chg_126", _diff(ffr, 126), "mac_rates", 10)
    put("mac_ffr_chg_252", _diff(ffr, 252), "mac_rates", 10)
    put("mac_breakeven_chg_63", _diff(r["T10YIE"], 63), "mac_rates", 10)
    put("mac_fwd5y5y_chg_63", _diff(r["T5YIFR"], 63), "mac_rates", 10)
    put("mac_baa_spread", r["BAA10Y"], "mac_rates", 10)
    put("mac_baa_chg_63", _diff(r["BAA10Y"], 63), "mac_rates", 10)
    put("mac_baa_aaa", r["BAA10Y"] - r["AAA10Y"], "mac_rates", 10)
    put("mac_term_premium_chg_63", _diff(store["mac_tp"]["THREEFYTP10"], 63), "mac_tp", 20)

    # inflation
    yoy = _yoy(cpi)
    core = _monthly(store["mac_cpi"]["CPILFESL"])
    put("mac_cpi_yoy", yoy, "mac_cpi", 100)
    put("mac_cpi_accel_3m", yoy - yoy.shift(3), "mac_cpi", 100)
    put("mac_core_cpi_accel", 100 * ((core / core.shift(6)) ** 2 - 1) - _yoy(core), "mac_cpi", 100)
    put("mac_ppi_yoy", _yoy(_monthly(store["mac_cpi"]["PPIACO"])), "mac_cpi", 100)
    put("mac_core_pce_yoy", _yoy(_monthly(store["mac_pce"]["PCEPILFE"])), "mac_pce", 100)
    mich = _monthly(store["mac_umich"]["MICH"])
    put("mac_mich_level", mich, "mac_umich", 100)
    put("mac_mich_chg_6m", mich - mich.shift(6), "mac_umich", 100)

    # liquidity
    h = store["mac_h41"].dropna(subset=["WALCL", "WDTGAL"])
    weeks = pd.date_range(h.index[0], h.index[-1], freq="7D") if len(h) else h.index
    h = h.reindex(weeks)
    net = h["WALCL"] - h["WDTGAL"] - 1000 * h["RRPONTSYD"]  # millions; reverse repo is in billions
    net = net.where(net > 0)
    put("mac_netliq_13w", np.log(net / net.shift(13)), "mac_h41", 21)
    put("mac_fed_assets_13w", np.log(h["WALCL"] / h["WALCL"].shift(13)), "mac_h41", 21)
    m2yoy = _yoy(_monthly(store["mac_m2"]["M2SL"])).dropna()
    put("mac_m2_yoy", m2yoy, "mac_m2", 100)
    m2_when = pd.DatetimeIndex(T["mac_m2"].available.reindex(m2yoy.index))
    cpi_then = known(yoy, "mac_cpi", m2_when)
    put("mac_real_m2_yoy", m2yoy - cpi_then.to_numpy(), "mac_m2", 100)
    ecb = _logchg(store["mac_ecb"]["ECBASSETSW"], 52).dropna()
    boj = np.log(_monthly(store["mac_boj"]["JPNASSETS"]) / _monthly(store["mac_boj"]["JPNASSETS"]).shift(12)).dropna()
    f["mac_g2_cb_assets_yoy"] = (store.align(ecb, "mac_ecb", 30) + store.align(boj, "mac_boj", 100)) / 2

    # foreign official custody: Treasury holdings, old series (to 2012) and new (from mid-2007)
    c = store["mac_custody"]
    for n in (13, 52):
        chg = {}
        for col in ("WMTSEC", "WMTSECL1"):
            s = c[col].dropna()
            s = s.reindex(pd.date_range(s.index[0], s.index[-1], freq="7D")) if len(s) else s
            chg[col] = np.log(s / s.shift(n)).dropna()
        put(f"mac_custody_{n}w", chg["WMTSECL1"].combine_first(chg["WMTSEC"]), "mac_custody", 21)

    # growth and labour
    claims = store["mac_claims"]["ICSA"].dropna()
    put("mac_claims_trend", np.log(claims.rolling(4).mean() / claims.rolling(52).mean()), "mac_claims", 70)
    lab = store["mac_labor"]
    unrate = _monthly(lab["UNRATE"])
    pay = _monthly(lab["PAYEMS"])
    put("mac_unrate_chg_6m", unrate - unrate.shift(6), "mac_labor", 100)
    put("mac_sahm", lab["SAHMREALTIME"], "mac_labor", 100)
    put("mac_payrolls_6m_ann", 100 * ((pay / pay.shift(6)) ** 2 - 1), "mac_labor", 100)
    put("mac_indpro_yoy", _yoy(_monthly(store["mac_indpro"]["INDPRO"])), "mac_indpro", 100)
    sent = _monthly(store["mac_umich"]["UMCSENT"])
    put("mac_umcsent_chg_12m", sent - sent.shift(12), "mac_umich", 100)

    # fiscal: 12-month deficit (millions) over the latest published nominal GDP (billions)
    mts = _monthly(store["mac_deficit"]["MTSDS133FMS"])
    total = (-mts.rolling(12).sum() / 1000).dropna()
    gdp = known(store["mac_gdp"]["GDP"], "mac_gdp", pd.DatetimeIndex(T["mac_deficit"].available.reindex(total.index)))
    ratio = _monthly(pd.Series(100 * total.to_numpy() / gdp.to_numpy(), index=total.index))
    put("mac_deficit_gdp", ratio, "mac_deficit", 100)
    put("mac_deficit_gdp_chg_12m", ratio - ratio.shift(12), "mac_deficit", 100)

    # uncertainty: last month against last year (calendar-day series)
    for name, table, col, stale in (("mac_epu_rel_1y", "mac_epu", "USEPUINDXD", 14),
                                    ("mac_gpr_rel_1y", "mac_gpr", "GPRD", 30)):
        s = store[table][col].dropna()
        put(name, np.log(s.rolling(30).mean() / s.rolling(365).mean()), table, stale)

    # foreign 10-year yields: same reference month on both sides
    us = r["DGS10"].dropna().resample("MS").mean()
    for code, col in (("de", "IRLTLT01DEM156N"), ("jp", "IRLTLT01JPM156N")):
        foreign = _monthly(store["mac_intl"][col])
        gap = us.reindex(foreign.index) - foreign
        if code == "de":
            put("mac_us_de_10y", gap, "mac_intl", 100)
        put(f"mac_us_{code}_10y_chg_3m", gap - gap.shift(3), "mac_intl", 100)

    # broad dollar: changes within each index, the current one preferred
    u = store["mac_usd"]
    for n in (21, 63, 252):
        put(f"mac_usd_broad_{n}", _logchg(u["DTWEXBGS"], n).combine_first(_logchg(u["DTWEXB"], n)), "mac_usd", 21)

    return pd.DataFrame(f, index=cal)[[s.name for s in SPECS]]
