"""Loaders and point-in-time features for the r3_feat extra data sources (cache: data/raw/r3feat_*)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .data import DEFAULT_CACHE, _read_series, _write_series, asof_align, download_fred, download_yahoo

YAHOO = {"SLV": "SLV", "TIP": "TIP", "EEM": "EEM", "SPX": "^GSPC", "CNY": "CNY=X", "BTC": "BTC-USD", "GDX": "GDX", "GDXJ": "GDXJ"}
FRED = {"EPU": "USEPUINDXD", "STLFSI": "STLFSI4", "NFCI": "NFCI", "USD_BROAD": "DTWEXBGS", "M2": "M2SL"}
GPR_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"
CAP = pd.Timestamp("2026-12-31")  # research data only; HOLDOUT (2027+) is never touched


def _cached(name, fetch):
    p = Path(DEFAULT_CACHE) / f"r3feat_{name}.csv"
    if p.exists():
        return _read_series(p)
    s = fetch()
    _write_series(s, p)
    return s


def load_gpr() -> pd.Series:
    def fetch():
        r = requests.get(GPR_URL, timeout=120)
        r.raise_for_status()
        import io
        d = pd.read_excel(io.BytesIO(r.content), usecols=["DAY", "GPRD"])
        d.index = pd.to_datetime(d["DAY"].astype(str), format="%Y%m%d")
        return d["GPRD"].astype(float).dropna()
    return _cached("gpr_daily", fetch)


def _on_cal(s, cal):
    s = s.dropna()
    return s.reindex(s.index.union(cal)).ffill(limit=5).reindex(cal)


def make_group_features(ds, lag: int = 1, start: str = "2004-01-01") -> dict[str, pd.DataFrame]:
    cal, g = ds.calendar, ds.gld
    y = {k: _on_cal(_cached(f"yahoo2_{k}", lambda v=v: download_yahoo(v, start)).loc[:CAP], cal) for k, v in YAHOO.items()}
    f = {k: _cached(f"fred2_{k}", lambda v=v: download_fred(v, start)).loc[:CAP] for k, v in FRED.items()}
    gpr = load_gpr().loc[:CAP]
    lr = lambda s, n: np.log(s / s.shift(n))
    rel = lambda s, n: np.log(s / s.rolling(n).mean())
    bd = pd.offsets.BDay

    gprc = asof_align(gpr, gpr.index + bd(2), cal)
    epu = asof_align(f["EPU"], f["EPU"].index + bd(2), cal)
    stl = asof_align(f["STLFSI"], f["STLFSI"].index + pd.Timedelta(days=7), cal)
    nfci = asof_align(f["NFCI"], f["NFCI"].index + pd.Timedelta(days=7), cal)
    usd = asof_align(f["USD_BROAD"], f["USD_BROAD"].index + pd.Timedelta(days=7), cal)
    m2 = f["M2"]
    m2yoy = 100 * (m2 / m2.shift(12) - 1)
    m2c = asof_align(m2yoy.dropna(), m2yoy.dropna().index + pd.DateOffset(months=2), cal)

    unlagged = {  # market closes: get the extra cross-asset lag
        "G3": {"cny_ret_21": lr(y["CNY"], 21)},
        "G4": {"slv_gld_21": lr(y["SLV"], 21) - lr(g, 21), "eem_spy_21": lr(y["EEM"], 21) - lr(ds.market["SPY"], 21),
               "tip_gld_21": lr(y["TIP"], 21) - lr(g, 21)},
        "G5": {"btc_ret_21": lr(y["BTC"], 21), "gdxj_gdx_21": lr(y["GDXJ"], 21) - lr(y["GDX"], 21)},
    }
    out = {k: pd.DataFrame(v, index=cal).shift(lag) for k, v in unlagged.items()}
    out["G1"] = pd.DataFrame({"gpr_rel_252": np.log(gprc.rolling(21).mean() / gprc.rolling(252).mean()),
                              "gpr_spike_63": np.log(gprc / gprc.rolling(63).mean())}, index=cal)
    out["G2"] = pd.DataFrame({"epu_rel_252": np.log(epu.rolling(21).mean() / epu.rolling(252).mean()),
                              "stlfsi4": stl, "stlfsi4_chg_4": stl - stl.shift(20), "nfci": nfci}, index=cal)
    out["G3"]["usd_broad_ret_21"] = lr(usd, 21)
    out["G3"]["m2_yoy"] = m2c
    out["ALL"] = pd.concat([out[k] for k in ("G1", "G2", "G3", "G4")], axis=1)
    return {k: v.replace([np.inf, -np.inf], np.nan) for k, v in out.items()}


# --- Addendum 3: sources whose hosts were allowed after the first run ---------------------------------
GLD_ARCHIVE_URL = "https://api.spdrgoldshares.com/api/v1/historical-archive?product=gld&exchange=NYSE&lang=en"
CBOE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"


def load_gld_tonnes() -> pd.Series:
    """Tonnes of gold held by the SPDR Gold Trust, by date (from the trust's daily archive)."""
    def fetch():
        import io
        r = requests.get(GLD_ARCHIVE_URL, timeout=120, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        d = pd.read_excel(io.BytesIO(r.content), sheet_name="US GLD Historical Archive")
        d.columns = [str(c).strip() for c in d.columns]
        d = d[pd.to_numeric(d["Tonnes of Gold"], errors="coerce").notna()]
        s = pd.Series(d["Tonnes of Gold"].astype(float).to_numpy(), index=pd.to_datetime(d["Date"], format="%d-%b-%Y"))
        return s[s > 0].sort_index()
    return _cached("gld_tonnes", fetch)


def load_cboe(symbol: str) -> pd.Series:
    """Daily close of a CBOE index (VIX, VIX3M, SKEW)."""
    def fetch():
        import io
        r = requests.get(CBOE_URL.format(symbol), timeout=120)
        r.raise_for_status()
        d = pd.read_csv(io.StringIO(r.text))
        col = "CLOSE" if "CLOSE" in d.columns else symbol
        return pd.Series(d[col].astype(float).to_numpy(), index=pd.to_datetime(d["DATE"], format="%m/%d/%Y")).sort_index()
    return _cached(f"cboe_{symbol}", fetch)


def make_addendum3_features(ds, lag: int = 1) -> dict[str, pd.DataFrame]:
    """G6 ETF flows, G7 SKEW, G8 VIX term structure; every input lagged ``lag`` trading days."""
    cal = ds.calendar
    tonnes = _on_cal(load_gld_tonnes().loc[:CAP], cal)
    skew = _on_cal(load_cboe("SKEW").loc[:CAP], cal)
    vix, vix3m = (_on_cal(load_cboe(s).loc[:CAP], cal) for s in ("VIX", "VIX3M"))
    lr = lambda s, n: np.log(s / s.shift(n))
    out = {
        "G6": pd.DataFrame({"gld_flow_5": lr(tonnes, 5), "gld_flow_21": lr(tonnes, 21)}, index=cal),
        "G7": pd.DataFrame({"skew_rel_252": np.log(skew / skew.rolling(252).mean())}, index=cal),
        "G8": pd.DataFrame({"vix_term": np.log(vix3m / vix)}, index=cal),
    }
    return {k: v.shift(lag).replace([np.inf, -np.inf], np.nan) for k, v in out.items()}
