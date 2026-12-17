"""Round 3 (r3_feat): new, previously unused inputs. Feature sets are pre-registered in
reports/round3/r3_feat.md. All cross-asset closes are lagged cross_asset_lag days; FRED
daily series become usable one business day after their observation date."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import DEFAULT_CACHE, _read_series, _write_series, asof_align, download_fred, download_yahoo, load_fred, load_yahoo

YAHOO_NEW = {"GDX": "GDX", "OIL": "CL=F", "AUDJPY": "AUDJPY=X"}
FRED_NEW = {"REAL5": "DFII5", "FWD_BEI": "T5YIFR", "EM_USD": "DTWEXEMEGS"}

SET_A = ["gdx_gld_21", "gdx_gld_63", "gsr_rel_252", "cu_au_rel_252", "oil_ret_21", "audjpy_ret_21",
         "em_usd_ret_21", "real_slope_10_5", "real_slope_chg_21", "fwd_bei_chg_21", "gvz_vix_rel"]
SET_B = ["gld_real_dist_1260", "spy_shock_15", "gld_spy_corr_63"]


def _cached(name: str, fetch, start: str) -> pd.Series:
    path = Path(DEFAULT_CACHE) / f"r3feat_{name}.csv"
    if path.exists():
        return _read_series(path)
    s = fetch(start)
    _write_series(s, path)
    return s


def load_new(start: str = "2004-01-01", end: str = "2026-12-31"):
    ys = {k: _cached(f"yahoo_{k}", lambda st, v=v: download_yahoo(v, st), start) for k, v in YAHOO_NEW.items()}
    fs = {k: _cached(f"fred_{k}", lambda st, v=v: download_fred(v, st), start) for k, v in FRED_NEW.items()}
    cap = pd.Timestamp("2026-12-31")
    return {k: v.loc[:cap] for k, v in ys.items()}, {k: v.loc[:cap] for k, v in fs.items()}


def make_r3_features(ds, cross_asset_lag: int = 1, start: str = "2004-01-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    cal, g, m = ds.calendar, ds.gld, ds.market
    ys, fs = load_new(start)
    gvz = load_yahoo(start, tickers={"GVZ": "^GVZ"})["GVZ"].dropna()
    ys["GVZ"] = gvz
    mk = {}
    for k, s in ys.items():
        s = s.dropna()
        mk[k] = s.reindex(s.index.union(cal)).ffill(limit=5).reindex(cal)
    mk = pd.DataFrame(mk, index=cal)
    lr = lambda s, n: np.log(s / s.shift(n))
    rel = lambda s, n: np.log(s / s.rolling(n).mean())
    x = {
        "gdx_gld_21": lr(mk["GDX"], 21) - lr(g, 21),
        "gdx_gld_63": lr(mk["GDX"], 63) - lr(g, 63),
        "gsr_rel_252": rel(g / m["SILVER"], 252),
        "cu_au_rel_252": rel(m["COPPER"] / g, 252),
        "oil_ret_21": lr(mk["OIL"], 21),
        "audjpy_ret_21": lr(mk["AUDJPY"], 21),
        "gvz_vix_rel": rel(mk["GVZ"] / m["VIX"], 252),
    }
    bset = {}
    spy = m["SPY"]
    r = np.log(spy).diff()
    thr = r.rolling(252).quantile(0.05).shift(1)  # threshold known before the day
    bset["spy_shock_15"] = (r < thr).astype(float).where(thr.notna()).rolling(15).sum()
    bset["gld_real_dist_1260"] = np.log(g / g.rolling(1260, min_periods=756).mean())
    lg = np.log(g).diff()
    bset["gld_spy_corr_63"] = lg.rolling(63).corr(r)
    # market-derived inputs lag one extra day (settle after the equity close); gld/spy ones
    # are same-close but are lagged too for uniformity with the existing cross-asset block.
    cross = pd.DataFrame(x, index=cal).shift(cross_asset_lag)
    bdf = pd.DataFrame(bset, index=cal).shift(cross_asset_lag)
    fr = {}
    for k, s in fs.items():
        fr[k] = asof_align(s, s.index + pd.offsets.BDay(1), cal)
    fr = pd.DataFrame(fr, index=cal)
    y = pd.DataFrame({
        "em_usd_ret_21": lr(fr["EM_USD"], 21),
        "real_slope_10_5": ds.fred["REAL10"] - fr["REAL5"],
        "fwd_bei_chg_21": fr["FWD_BEI"] - fr["FWD_BEI"].shift(21),
    }, index=cal)
    y["real_slope_chg_21"] = y["real_slope_10_5"] - y["real_slope_10_5"].shift(21)
    A = pd.concat([cross, y], axis=1)[SET_A].replace([np.inf, -np.inf], np.nan)
    B = bdf[SET_B].replace([np.inf, -np.inf], np.nan)
    return A, B
