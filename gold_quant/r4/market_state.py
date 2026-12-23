"""Round-4 features describing the state of the markets around gold.

Raw prices come from the market panel (``panel.py``) in two tables: ``mkt_same`` (closes
known by 16:00 New York on their date) and ``mkt_next`` (futures, FX, DXY and mutual fund
NAVs, usable from the next business day). Wherever gold is set against a ``mkt_next``
series, gold is lagged one day too, so both sides of a ratio or correlation refer to the
same date.

Signs come from the literature or theory and are 0 where there is no clear prior. None was
chosen by looking at gold's returns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core import FeatureSpec, RawStore, RawTable, ewma_vol

# assets read by ``build``
BASKET = "EUR JPY GBP CHF AUD CAD SEK NOK".split()
EM_FX = "MXN ZAR KRW BRL SGD THB TWD".split()
CYCLICAL = "XLY XLI XLB XLK".split()
DEFENSIVE = "XLP XLU XLV".split()
COMMODITIES = ("COPPER WTI BRENT NATGAS HEATOIL GASOLINE CORN WHEAT SOYBEAN SOYOIL SOYMEAL KCWHEAT OATS RICE "
               "COFFEE SUGAR COTTON OJ CATTLE HOGS FEEDER").split()
STRUCTURE = ("GOLD SILVER SPX RUT N225 FTSE DAX HSI XLE XLU XLP XLK XLF XLV XLI XLB XLY VUSTX VFITX VWESX VWEHX "
             "JPY GBP CHF AUD CAD DXY WTI NATGAS COPPER CORN WHEAT SOYBEAN SUGAR COFFEE").split()
ASSETS = sorted(set(BASKET + EM_FX + CYCLICAL + DEFENSIVE + COMMODITIES + STRUCTURE
                    + "CNY INR PLATINUM HUI EEM".split()) - {"GOLD"})

FIRST = "1995-01-01"
_SAME = "same day"
_NEXT = "next business day"


def _s(name, group, source, lag, why, sign=0):
    return FeatureSpec(name, group, source, lag, why, sign)


_G = "Yahoo GLD / GC=F"
_TSMOM = "time-series momentum (Moskowitz, Ooi and Pedersen 2012)"
SPECS = [
    _s("ms_gold_ret5", "gold_trend", _G, _SAME, "One-week move, which may continue or reverse."),
    _s("ms_gold_ret21", "gold_trend", _G, _SAME, f"One-month {_TSMOM}.", 1),
    _s("ms_gold_ret63", "gold_trend", _G, _SAME, f"Three-month {_TSMOM}.", 1),
    _s("ms_gold_ret126", "gold_trend", _G, _SAME, f"Six-month {_TSMOM}.", 1),
    _s("ms_gold_ret252", "gold_trend", _G, _SAME, f"Twelve-month {_TSMOM}.", 1),
    _s("ms_gold_ma200", "gold_trend", _G, _SAME, "Distance above the 200-day average, a standard trend filter.", 1),
    _s("ms_gold_ma50_200", "gold_trend", _G, _SAME, "50-day against 200-day average: the slow trend.", 1),
    _s("ms_gold_drawdown", "gold_trend", _G, _SAME, "Distance below the one-year high; near the high means an intact trend.", 1),
    _s("ms_gold_macd", "gold_trend", _G, _SAME, "Smoothed medium-term trend (MACD type).", 1),
    _s("ms_goldfx_ret63", "gold_fx", "gold and FRED H.10", _NEXT, "Gold rising in other currencies is not just a dollar move.", 1),
    _s("ms_goldfx_breadth", "gold_fx", "gold and FRED H.10", _NEXT, "Share of currencies in which gold trends up.", 1),
    _s("ms_dxy_ret21", "dollar", "Yahoo DX-Y.NYB", _NEXT, "A stronger dollar makes gold dearer for other buyers.", -1),
    _s("ms_dxy_ret63", "dollar", "Yahoo DX-Y.NYB", _NEXT, "Medium-term dollar trend.", -1),
    _s("ms_dxy_ma200", "dollar", "Yahoo DX-Y.NYB", _NEXT, "Dollar above or below its long trend.", -1),
    _s("ms_emfx_ret63", "dollar", "FRED H.10", _NEXT, "Stronger emerging currencies raise local purchasing power for gold.", 1),
    _s("ms_cny_inr_ret63", "dollar", "FRED H.10", _NEXT, "Currencies of the two largest physical buyers.", 1),
    _s("ms_chf_jpy_ret63", "dollar", "FRED H.10", _NEXT, "Safe-haven currencies, which share gold's demand.", 1),
    _s("ms_silver_gold63", "metals", "Yahoo SI=F", _NEXT, "Silver leading gold shows speculative and industrial demand."),
    _s("ms_platinum_gold63", "metals", "Yahoo PL=F", _NEXT, "Platinum against gold, a gauge of industrial demand against fear."),
    _s("ms_copper_gold63", "metals", "Yahoo HG=F", _NEXT, "Copper against gold, a gauge of growth expectations."),
    _s("ms_gold_silver_z", "metals", "Yahoo SI=F", _NEXT, "Gold/silver ratio against its one-year mean."),
    _s("ms_miners_gold21", "miners", "Yahoo ^HUI", _SAME, "Gold shares may anticipate the metal."),
    _s("ms_miners_gold63", "miners", "Yahoo ^HUI", _SAME, "Medium-term miner leadership."),
    _s("ms_tbond_ret21", "rates", "Yahoo VUSTX", _NEXT, "Falling long yields lower the cost of holding gold.", 1),
    _s("ms_tbond_ret63", "rates", "Yahoo VUSTX", _NEXT, "Medium-term yield trend.", 1),
    _s("ms_hy_treasury63", "credit", "Yahoo VWEHX, VFITX", _NEXT, "High yield against Treasuries: credit stress or risk appetite."),
    _s("ms_spx_ret21", "equity", "Yahoo ^GSPC", _SAME, "Equity momentum, the competing asset."),
    _s("ms_spx_ret63", "equity", "Yahoo ^GSPC", _SAME, "Medium-term equity trend."),
    _s("ms_spx_drawdown", "equity", "Yahoo ^GSPC", _SAME, "Depth of the equity drawdown."),
    _s("ms_em_us63", "equity", "Yahoo EEM, ^GSPC", _SAME, "Emerging against US equities: wealth of physical buyers, weak dollar."),
    _s("ms_cyc_def63", "equity", "Yahoo sector ETFs", _SAME, "Cyclical against defensive sectors: growth expectations."),
    _s("ms_spx_crash15", "equity", "Yahoo ^GSPC", _SAME, "Gold is a short-lived haven after extreme equity falls (Baur and Lucey 2010)."),
    _s("ms_oil_ret63", "commodity", "Yahoo CL=F", _NEXT, "Oil feeds inflation expectations."),
    _s("ms_comm_breadth", "commodity", "Yahoo futures", _NEXT, "Share of non-precious commodities in an uptrend."),
    _s("ms_corr_spx", "structure", "gold, ^GSPC", _SAME, "Whether gold currently trades as a hedge or a risk asset."),
    _s("ms_corr_dxy", "structure", "gold, DXY", _NEXT, "How tightly gold follows the dollar."),
    _s("ms_corr_bond", "structure", "gold, VUSTX", _NEXT, "How tightly gold follows long bonds."),
    _s("ms_absorption", "structure", "35 markets", _NEXT, "Market coupling: absorption ratio (Kritzman et al. 2011)."),
    _s("ms_absorption_shift", "structure", "35 markets", _NEXT, "A jump in coupling precedes fragile markets."),
    _s("ms_turbulence", "structure", "35 markets", _NEXT, "Unusual joint moves (Kritzman and Li 2010)."),
]


def load(calendar: pd.DatetimeIndex, refresh: bool = False) -> dict[str, RawTable]:
    from .panel import load_panel

    panel = load_panel(refresh)
    close = panel.close.loc[FIRST : calendar[-1]]
    same = panel.meta["same_close"].astype(bool)
    out = {}
    for table, lag, flag in (("mkt_same", 0, True), ("mkt_next", 1, False)):
        cols = [a for a in ASSETS if a in close and bool(same[a]) is flag]
        out[table] = RawTable.daily(close[cols].dropna(how="all"), lag, "market panel (Yahoo, FRED H.10)")
    return out


def structure_measures(returns: pd.DataFrame, window: int = 500, min_periods: int = 250) -> pd.DataFrame:
    """Absorption ratio and turbulence, day by day, from trailing returns only.

    Absorption: share of total variance explained by the first fifth of the eigenvectors of
    the covariance of the last ``window`` days, half-life 250 days. Turbulence: squared
    Mahalanobis distance of today's returns from the previous ``window`` days, per asset."""
    r = returns.to_numpy(float)
    ar, turb = np.full(len(r), np.nan), np.full(len(r), np.nan)
    weight = 0.5 ** (np.arange(window)[::-1] / 250)
    for t in range(min_periods, len(r)):
        past = r[max(0, t - window + 1) : t + 1]
        use = (np.isfinite(past).mean(0) >= 0.9) & np.isfinite(past[-1])
        if use.sum() < 10:
            continue
        x = np.nan_to_num(past[:, use])
        w = weight[-len(x) :] / weight[-len(x) :].sum()
        d = x - w @ x
        eig = np.linalg.eigvalsh((d * w[:, None]).T @ d)
        k = max(1, round(use.sum() / 5))
        ar[t] = eig[-k:].sum() / eig.sum()
        hist = x[:-1]
        cov = np.cov(hist, rowvar=False)
        cov = 0.95 * cov + 0.05 * np.diag(np.diag(cov)) + 1e-12 * np.eye(len(cov))
        diff = x[-1] - hist.mean(0)
        turb[t] = diff @ np.linalg.solve(cov, diff) / use.sum()
    return pd.DataFrame({"absorption": ar, "turbulence": turb}, index=returns.index)


def build(store: RawStore) -> pd.DataFrame:
    cal = store.calendar
    gold = store["gold"]["close"].reindex(cal)

    def known(asset: str, stale: int | None = 10) -> pd.Series:
        for table in ("mkt_same", "mkt_next"):
            if asset in store[table]:
                s = store[table][asset].dropna()
                return store.align(s, table, stale)
        return pd.Series(np.nan, index=cal)

    def ret(p: pd.Series) -> pd.Series:
        return np.log(p).diff()

    def scaled(daily: pd.Series, h: int) -> pd.Series:
        """h-day sum of daily returns in units of its own trailing volatility."""
        return daily.rolling(h, min_periods=int(0.9 * h)).sum() / (ewma_vol(daily) * np.sqrt(h))

    def ma(p: pd.Series, n: int) -> pd.Series:
        return p.rolling(n, min_periods=int(0.9 * n)).mean()

    out = {}
    lg = np.log(gold)
    rg = lg.diff()
    vg = ewma_vol(rg)
    for h in (5, 21, 63, 126, 252):
        out[f"ms_gold_ret{h}"] = (lg - lg.shift(h)) / (vg * np.sqrt(h))
    out["ms_gold_ma200"] = np.log(gold / ma(gold, 200)) / (vg * np.sqrt(200))
    out["ms_gold_ma50_200"] = np.log(ma(gold, 50) / ma(gold, 200)) / (vg * np.sqrt(200))
    out["ms_gold_drawdown"] = np.log(gold / gold.rolling(252).max()) / (vg * np.sqrt(252))
    macd = lg.ewm(span=16, min_periods=48).mean() - lg.ewm(span=48, min_periods=48).mean()
    out["ms_gold_macd"] = macd / (vg * np.sqrt(32))

    # gold in other currencies (FX is US dollars per unit, so divide), on matching dates
    lag_gold = gold.shift(1)
    local = pd.DataFrame({c: lag_gold / known(c) for c in BASKET})
    basket = np.log(local).diff().mean(axis=1, skipna=False)
    out["ms_goldfx_ret63"] = scaled(basket, 63)
    avg = local.rolling(200, min_periods=180).mean()
    out["ms_goldfx_breadth"] = (local > avg).astype(float).where(avg.notna() & local.notna()).mean(axis=1)

    dxy = known("DXY")
    for h in (21, 63):
        out[f"ms_dxy_ret{h}"] = scaled(ret(dxy), h)
    out["ms_dxy_ma200"] = np.log(dxy / ma(dxy, 200)) / (ewma_vol(ret(dxy)) * np.sqrt(200))

    def fx_group(names, stale=10):
        r = pd.DataFrame({c: ret(known(c, stale)) for c in names})
        return r.mean(axis=1).where(r.count(axis=1) >= max(2, len(names) - 2))

    out["ms_emfx_ret63"] = scaled(fx_group(EM_FX), 63)
    # a pegged rate has no new prints (the panel blanks them), so keep the last one
    out["ms_cny_inr_ret63"] = scaled(fx_group(["CNY", "INR"], None), 63)
    out["ms_chf_jpy_ret63"] = scaled(fx_group(["CHF", "JPY"]), 63)

    rg_lag = rg.shift(1)
    silver = known("SILVER")
    for name, asset in (("silver", "SILVER"), ("platinum", "PLATINUM"), ("copper", "COPPER")):
        out[f"ms_{name}_gold63"] = scaled(ret(known(asset)) - rg_lag, 63)
    ratio = np.log(lag_gold / silver)
    year = ratio.rolling(252, min_periods=200)
    out["ms_gold_silver_z"] = (ratio - year.mean()) / year.std()

    miners = ret(known("HUI")) - rg
    for h in (21, 63):
        out[f"ms_miners_gold{h}"] = scaled(miners, h)

    bond = ret(known("VUSTX"))
    for h in (21, 63):
        out[f"ms_tbond_ret{h}"] = scaled(bond, h)
    out["ms_hy_treasury63"] = scaled(ret(known("VWEHX")) - ret(known("VFITX")), 63)

    spx = known("SPX")
    rs = ret(spx)
    for h in (21, 63):
        out[f"ms_spx_ret{h}"] = scaled(rs, h)
    out["ms_spx_drawdown"] = np.log(spx / spx.rolling(252, min_periods=227).max()) / (ewma_vol(rs) * np.sqrt(252))
    out["ms_em_us63"] = scaled(ret(known("EEM")) - rs, 63)
    cyc = pd.DataFrame({c: ret(known(c)) for c in CYCLICAL}).mean(axis=1, skipna=False)
    dfn = pd.DataFrame({c: ret(known(c)) for c in DEFENSIVE}).mean(axis=1, skipna=False)
    out["ms_cyc_def63"] = scaled(cyc - dfn, 63)
    # extreme fall: below the 2.5% quantile of the previous five years, on the index's own history
    own = store["mkt_same"]["SPX"].dropna()
    r_own = np.log(own).diff()
    limit = r_own.shift(1).rolling(1260, min_periods=500).quantile(0.025)
    crash = (r_own < limit).astype(float).where(limit.notna())
    out["ms_spx_crash15"] = store.align(crash.rolling(15).max(), "mkt_same", 10)

    out["ms_oil_ret63"] = scaled(ret(known("WTI")), 63)
    above = {}
    for c in COMMODITIES:
        p = store["mkt_next"][c].dropna() if c in store["mkt_next"] else pd.Series(dtype=float)
        if len(p):
            m = p.rolling(200, min_periods=180).mean()
            above[c] = store.align((p > m).astype(float).where(m.notna()), "mkt_next", 10)
    above = pd.DataFrame(above, index=cal)
    out["ms_comm_breadth"] = above.mean(axis=1).where(above.count(axis=1) >= 10)

    def corr(a, b):
        return a.rolling(63, min_periods=50).corr(b)

    out["ms_corr_spx"] = corr(rg, rs)
    out["ms_corr_dxy"] = corr(rg_lag, ret(dxy))
    out["ms_corr_bond"] = corr(rg_lag, bond)

    # all markets on matching dates: same-day closes are lagged to line up with the others
    rets = {}
    for a in STRUCTURE:
        if a == "GOLD":
            rets[a] = rg_lag
        else:
            r = ret(known(a))
            rets[a] = r.shift(1) if a in store["mkt_same"] else r
    m = structure_measures(pd.DataFrame(rets, index=cal))
    out["ms_absorption"] = m["absorption"]
    short, long_ = m["absorption"].rolling(15).mean(), m["absorption"].rolling(252, min_periods=200)
    out["ms_absorption_shift"] = (short - long_.mean()) / long_.std()
    out["ms_turbulence"] = np.log1p(m["turbulence"].rolling(10, min_periods=8).mean())

    X = pd.DataFrame(out, index=cal)
    return X[[s.name for s in SPECS]].replace([np.inf, -np.inf], np.nan)
