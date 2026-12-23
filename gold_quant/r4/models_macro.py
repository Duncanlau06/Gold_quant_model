"""Round-4 macro family: gold's next month from fundamentals, positioning, flows, events and stress.

The problem is a small one with a large trap. There are about 100 independent months of gold
before the test period and 300 at the end of it, against 167 features, most of them very
persistent. Any flexible fit finds "predictors" in that. So the models here learn little:

* every feature becomes a z-score against its own past five years (``zscores``);
* ``bayes_groups``, the primary, is a Bayesian linear regression on all of them. Its prior says
  that each coefficient is zero on average, that all features together explain about 2% of the
  variance of a month's return, and that every economic group has an equal share of that, so ten
  versions of one idea have no more room than a single one;
* ``expected_signs`` fits nothing: the average of sign x z within groups, then across groups;
* ``shrunk_slopes`` lies in between: one slope per feature, shrunk towards its expected sign, set
  to zero where the data contradict the sign, averaged in the same way.

The other kinds in ``Spec`` are alternatives that were compared before December 2008.

Training rows before August 2000 use a stand-in for gold's price (``gold_history``) built from
gold shares, a bullion fund and the S&P 500, at a lower weight, because gold's own free daily
history starts in the bull market and contains no long decline.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import pandas as pd

from ..data import load_fred, load_yahoo
from . import events, gold_specific, macro, market_state
from .core import DEV_END, TEST_START, RawStore, RawTable, forward_targets, refit_schedule, to_score, trainable
from .store import CACHE as R4_CACHE
from .store import START, base_store, cash_return, feature_store, gold_close

log = logging.getLogger(__name__)

CACHE = R4_CACHE / "macro_model"
HORIZON = 21

# ------------------------------------------------------------------- 1. history
EARLY_START = "1979-01-02"  # five years before the first label, to warm up the z-scores
EARLY_END = "2002-12-31"  # after this every rolling window of the feature store is full
FRED_START = "1970-01-01"
COT_WEEKLY_FROM = "1992-10-06"  # reports were twice a month before

# Weights of the stand-in's daily log return, from regressions of gold's 21-day returns on data
# from August 2000 to November 2008 (correlation 0.78 with two inputs, 0.85 with the fund).
PROXY_TWO = {"XAU": 0.43, "SPX": -0.28}
PROXY_THREE = {"XAU": 0.20, "SPX": -0.10, "CEF": 0.37}
# BLS export price index for gold, end use 12260 (FRED IQ12260): 13.0 for December 1984 and 10.6
# for September 2000, priced about two weeks before the month. Fixes the stand-in's drift only.
SURVEY = (("1984-11-16", 13.0), ("2000-08-16", 10.6))

# Features that need no gold price, so they mean the same thing before August 2000.
EARLY_MARKET = ("ms_dxy_ret21 ms_dxy_ret63 ms_dxy_ma200 ms_emfx_ret63 ms_cny_inr_ret63 ms_chf_jpy_ret63 ms_tbond_ret21 "
                "ms_tbond_ret63 ms_hy_treasury63 ms_spx_ret21 ms_spx_ret63 ms_spx_drawdown ms_cyc_def63 "
                "ms_spx_crash15").split()
EARLY_COT = ("gld_cot_gold", "gld_cot_silver", "gld_cot_copper", "gld_cot_dxy", "gld_cot_t10")
EARLY_FLAGS = ["evt_season_autumn", "evt_turn_of_month", "evt_opex_week", "evt_index_roll", "evt_january"]


def _early_macro_tables(refresh: bool = False) -> dict[str, RawTable]:
    """``macro.load`` with a longer history, in this module's own cache."""
    out = {}
    for table, ids in macro.SERIES.items():
        data = pd.DataFrame({i: load_fred(i, FRED_START, CACHE, refresh) for i in ids}).sort_index()
        if table == "mac_custody":
            data["WMTSECL1"] = data["WMTSECL1"].where(data["WMTSECL1"] > 0)
        elif table == "mac_h41":
            data["RRPONTSYD"] = 0.0  # the facility did not exist before 2003
        elif table == "mac_usd":  # the broad index starts in 1995; the major-currency index before
            old = load_fred("DTWEXM", FRED_START, CACHE, refresh)
            first = data["DTWEXB"].first_valid_index()
            old = old.loc[:first] * (data["DTWEXB"][first] / old.loc[:first].iloc[-1])
            data = data.reindex(data.index.union(old.index))
            data["DTWEXB"] = data["DTWEXB"].combine_first(old)
        out[table] = macro.make_table(table, data.loc[:EARLY_END])
    out["mac_gpr"] = macro.make_table("mac_gpr", macro._load_gpr(False).loc[:EARLY_END].to_frame("GPRD"))
    return out


def early_store(refresh: bool = False) -> RawStore:
    """Raw tables for the features that can be computed before August 2000."""
    from .panel import load_panel

    base, panel = base_store(), load_panel()
    old = panel.series("SPX").loc[EARLY_START:START].index
    cal = old[old < pd.Timestamp(START)].append(base.calendar[base.calendar <= pd.Timestamp(EARLY_END)])
    close = panel.close.loc[EARLY_START:EARLY_END]
    same = panel.meta["same_close"].astype(bool)
    tables = _early_macro_tables(refresh)
    for table, lag, flag in (("mkt_same", 0, True), ("mkt_next", 1, False)):
        cols = [a for a in market_state.ASSETS if a in close and bool(same[a]) is flag]
        tables[table] = RawTable.daily(close[cols].dropna(how="all"), lag)
    gold = gold_history()["close"].reindex(cal)  # only read by features that are dropped below
    tables["gold"] = RawTable.daily(gold.dropna().rename("close"), 0)
    tables["vix"] = RawTable.daily(close["VIX"].dropna().rename("close"), 1)
    for name in EARLY_COT:
        dataset, code, columns, _ = gold_specific.COT_TABLES[name]
        raw = gold_specific._cached(name, lambda: gold_specific._download_cot(dataset, code, columns), False)
        tables[name] = gold_specific.cot_table(raw.loc[COT_WEEKLY_FROM:EARLY_END])
    return RawStore(cal, tables)


def build_early(store: RawStore) -> pd.DataFrame:
    """The features of the source modules that need no gold price, on an earlier calendar."""
    cal = store.calendar
    parts = [macro.build(store), market_state.build(store)[EARLY_MARKET]]
    cot = {}
    for table in EARLY_COT:
        for name, v in gold_specific._cot_features(table, store[table]).items():
            cot[name] = store.align(v.replace([np.inf, -np.inf], np.nan), table, 45)
    parts.append(pd.DataFrame(cot, index=cal))
    vix = store["vix"]["close"]
    spx = events.shock_features(store["mkt_same"]["SPX"].dropna())
    parts.append(pd.DataFrame({
        "vol_vix_rel_252": store.align(np.log(vix / vix.rolling(252).mean()), "vix", 10),
        "vol_vix_chg_5": store.align(np.log(vix).diff(5), "vix", 10),
        "evt_spx_shock": store.align(spx["shock"], "mkt_same", 10),
        "evt_spx_shock_n63": store.align(spx["n63"], "mkt_same", 10),
    }, index=cal))
    parts.append(events.calendar_flags(cal)[EARLY_FLAGS])
    return pd.concat(parts, axis=1)


@lru_cache(maxsize=1)
def early_features() -> pd.DataFrame:
    """Built from the cached raw tables each time (3 seconds), so no file can go stale."""
    return build_early(early_store())


def gold_history() -> pd.DataFrame:
    """``close`` (gold, continued backwards with the stand-in), ``rf`` and ``is_proxy``."""
    from .panel import load_panel

    base, panel = base_store(), load_panel()
    gold = gold_close(base)
    cef = load_yahoo("1970-01-01", tickers={"CEF": "CEF"}, cache_dir=CACHE)["CEF"].dropna()
    days = panel.series("SPX").loc[panel.series("XAU").index[0]:START].index
    lp = np.log(pd.DataFrame({"XAU": panel.series("XAU"), "SPX": panel.series("SPX"), "CEF": cef}).reindex(days).ffill(limit=5))
    r = lp.diff()
    three = sum(w * r[k] for k, w in PROXY_THREE.items())
    two = sum(w * r[k] for k, w in PROXY_TWO.items())
    path = three.fillna(two).fillna(0.0).cumsum()
    (d0, s0), (d1, s1) = SURVEY
    years = np.asarray((days - days[0]).days) / 365.25
    at = lambda d: days.searchsorted(pd.Timestamp(d), side="right") - 1  # noqa: E731
    i, j = at(d0), at(d1)
    drift = (np.log(s1 / s0) - (path.iloc[j] - path.iloc[i])) / (years[j] - years[i])
    path = path + drift * years
    old = np.exp(path - path.iloc[-1]) * gold.iloc[0]
    close = pd.concat([old.iloc[:-1], gold])
    bill = load_fred("DTB3", FRED_START, CACHE)
    bill = bill.reindex(bill.index.union(days)).ffill().reindex(days)
    rf = pd.concat([(bill / 100 / 252).shift(1).fillna(0.0).iloc[:-1], cash_return(base)])
    return pd.DataFrame({"close": close, "rf": rf, "is_proxy": close.index < pd.Timestamp(START)})


# ------------------------------------------------------------------ 2. features
# Gold's own trend belongs to the trend family of the final model.
TREND_GROUPS = ("gold_trend", "gold_fx")
# Gold's own recent return under another name: rank correlation of at least 0.60 with its 1, 3, 6
# or 12-month return or with the trend family's score, on at least three years of data before
# December 2008 (``trend_lookalikes`` reproduces the list).
TREND_LOOKALIKES = ("vol_signed_21 vol_signed_63 vol_max_fall_21 gld_ny_session_21d gld_ny_session_63d gld_overnight_21d "
                    "gld_overnight_63d gld_fix_to_close_21d gld_fix_to_close_63d gld_signed_volume_21d "
                    "gld_flow_price_divergence gld_up_share_63d").split()
DUPLICATES = ["vol_skew_63"]  # the same number as gld_skew_63d

# Expected signs set to zero: only later work supports them, or earlier theory and evidence
# disagree. Sources in reports/round4/r4_macro.md.
SIGN_REMOVED = {
    "evt_season_autumn": "rests on Baur (2013)",
    "gld_cot_oi_growth_13w": "rests on Hong and Yogo (2012; working paper 2011)",
    "gld_skew_63d": "rests on Fernandez-Perez et al. (2018)",
    "mac_ffr_chg_126": "opportunity cost says -1, but commodities earned their returns in restrictive "
                       "periods in Jensen, Johnson and Mercer (2000)",
    "mac_ffr_chg_252": "as mac_ffr_chg_126",
    "mac_policy_path_2y_ffr": "a level that is already in prices; the term premium in it argues the other way",
}

# Inputs that keep their sign, because the reason for it is older, but that nobody could have used in
# December 2008. Counted by a strict reading of the protocol's second amendment, they do not belong in
# ``expected_signs``. The registered models use them; scripts/r4_macro.py shows the effect before the test period.
DEFINED_LATER = {
    "mac_epu_rel_1y": "policy-uncertainty index, first published around 2012",
    "mac_gpr_rel_1y": "geopolitical-risk index, first published in 2018",
    "mac_sahm": "recession indicator, 2019",
    "mac_netliq_13w": "a measure that came into use with the Fed's asset purchases",
    "gld_cot_producer_net_z": "report published from 4 September 2009, its history from 20 October 2009",
}

THEMES = {
    "rates": "real_rates curve policy rates term_premium international",
    "dollar": "dollar",
    "inflation": "inflation commodity",
    "money and debt": "liquidity fiscal foreign_official",
    "growth and risk appetite": "growth credit equity structure metals miners",
    "fear": "uncertainty stress shock",
    "positioning": "gld_speculators gld_hedgers gld_structure gld_related_positioning",
    "flows": "gld_flows gld_premium gld_activity gld_sessions",
    "calendar and events": "event_proximity event_reaction seasonality demand_calendar market_calendar",
    "volatility": "realised term semivariance shape implied gld_price_shape",
}
THEME_OF = {g: t for t, groups in THEMES.items() for g in groups.split()}


def trend_lookalikes(X: pd.DataFrame, docs: pd.DataFrame, close: pd.Series, limit: float = 0.60) -> list[str]:
    """Features that repeat gold's own past return, judged before the test period."""
    from .ensemble import trend_score

    own = pd.DataFrame({"trend": trend_score(close), **{h: X[f"ms_gold_ret{h}"] for h in (21, 63, 126, 252)}}).loc[:DEV_END]
    rest = [c for c in X.columns if docs.at[c, "group"] not in TREND_GROUPS]
    F = X.loc[:DEV_END, rest]
    F = F.loc[:, F.notna().sum() >= 756]
    corr = pd.DataFrame({k: F.corrwith(own[k], method="spearman") for k in own})
    return sorted(corr.index[corr.abs().max(axis=1) >= limit])


def feature_table(docs: pd.DataFrame) -> pd.DataFrame:
    """Features of this family with their ``group``, ``theme`` and prior ``sign``."""
    drop = set(TREND_LOOKALIKES) | set(DUPLICATES)
    t = docs.loc[[c for c in docs.index if c not in drop and docs.at[c, "group"] not in TREND_GROUPS], ["group", "sign"]].copy()
    t.loc[t.index.isin(SIGN_REMOVED), "sign"] = 0
    t["theme"] = t["group"].map(THEME_OF)
    if t["theme"].isna().any():
        raise ValueError(f"groups without a theme: {sorted(t.loc[t['theme'].isna(), 'group'].unique())}")
    return t


# ---------------------------------------------------------------------- 3. data
@dataclass
class MacroData:
    """Everything a run needs. ``truncate`` returns what was known at the close of a day."""

    X: pd.DataFrame  # features by day, from before the first label
    close: pd.Series  # gold, continued backwards with the stand-in
    rf: pd.Series
    is_proxy: pd.Series
    table: pd.DataFrame  # group, theme and sign of each feature

    def truncate(self, cutoff) -> "MacroData":
        c = pd.Timestamp(cutoff)
        return replace(self, X=self.X.loc[:c], close=self.close.loc[:c], rf=self.rf.loc[:c], is_proxy=self.is_proxy.loc[:c])


def load_data() -> MacroData:
    X, docs = feature_store()
    table = feature_table(docs)
    early = early_features().reindex(columns=table.index)
    X = X[table.index].combine_first(early)  # the store wins; ``early`` fills 1979 to 2000 and the warm-up gaps
    g = gold_history()
    X = X.loc[X.index.isin(g.index) | (X.index < g.index[0]), table.index]
    return MacroData(X, g["close"], g["rf"], g["is_proxy"], table)


def zscores(X: pd.DataFrame, window: int | None = 1260, min_periods: int = 252, clip: float = 3.0,
            floor: float = 0.5) -> pd.DataFrame:
    """Each feature against its own past ``window`` days (None = all of its past).

    The spread may not fall below ``floor`` times its usual value (the median so far):
    otherwise a quiet stretch, such as a policy rate held at zero for years, would turn moves
    of a few basis points into large scores."""
    past = X.expanding(min_periods) if window is None else X.rolling(window, min_periods=min_periods)
    mean, sd = past.mean(), past.std()
    sd = sd.where(sd > 1e-10)
    least = floor * sd.expanding().median()
    return ((X - mean) / sd.where(sd >= least, least)).clip(-clip, clip)


# -------------------------------------------------------------------- 4. models
@dataclass(frozen=True)
class Spec:
    """One configuration. ``kind``: "signed" (expected signs, nothing fitted), "bayes" (joint
    fit around the expected-signs composite), "shrunk" (univariate slopes shrunk to the prior),
    "group" (one shrunk slope per signed group), "vote" (sign of the estimate only), "ridge" or
    "pls" (joint fits without a prior mean)."""

    kind: str = "shrunk"
    prior_r2: float = 0.02  # "bayes": share of monthly variance all features together may explain
    theory_ic: float = 0.05  # "bayes": prior information coefficient of the expected-signs composite
    prior_ic: float = 0.03  # expected slope of a feature with a sign, per standard deviation
    prior_months: float = 400.0  # weight of the prior: 1 / 0.05^2, a prior spread of 0.05 for true slopes
    window: int | None = 1260
    levels: tuple[str, ...] = ("group",)  # average within these, innermost first, then across
    unsigned: bool = True  # also use features without an expected sign
    proxy_weight: float = 0.6  # weight of a stand-in month: its squared correlation with gold
    components: int = 1  # for "pls"
    horizon: int = HORIZON
    every: int = 21


# The registered configurations.
CONFIGS = {
    "bayes_groups": Spec("bayes", theory_ic=0.0),
    "expected_signs": Spec("signed"),
    "shrunk_slopes": Spec("shrunk"),
}
PRIMARY = "bayes_groups"


def averaging_weights(available: np.ndarray, table: pd.DataFrame, levels: tuple[str, ...]) -> np.ndarray:
    """Weight of every feature on every day when averages are taken within ``levels`` and then
    across, over the features that exist on that day. Rows sum to one."""
    w = available.astype(float)
    unit = np.arange(w.shape[1])  # the features themselves
    keys = [table[k].to_numpy() for k in levels] + [np.zeros(w.shape[1], dtype=int)]
    for key in keys:
        _, codes = np.unique(key, return_inverse=True)
        members = np.zeros((len(w), codes.max() + 1))
        for u in np.unique(unit):  # each inner unit counts once in its outer one
            cols = np.flatnonzero(unit == u)
            members[:, codes[cols[0]]] += available[:, cols].any(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(available, w / members[:, codes], 0.0)
        unit = codes
    return w


class _Moments:
    """Weighted cross-products of the training rows, updated as the window grows. Means are
    removed separately for stand-in rows and gold rows, so that a difference in level between
    the two sources cannot pass for a predictive relation."""

    def __init__(self, Z: np.ndarray, y: np.ndarray, w: np.ndarray, source: np.ndarray, joint: bool):
        self.ok = np.isfinite(Z) & np.isfinite(y)[:, None]
        self.Z = np.where(self.ok, Z, 0.0)
        self.y = np.where(np.isfinite(y), y, 0.0)
        self.w, self.source, self.joint = w, source, joint
        p, s = Z.shape[1], int(source.max()) + 1
        self.n = 0
        self.sw, self.sz, self.sy = np.zeros((s, p)), np.zeros((s, p)), np.zeros((s, p))
        self.szz, self.szy = np.zeros(p), np.zeros(p)
        if joint:  # per source: sums of z_i z_j, of z_i and of 1 over the rows where both features exist
            self.pzz, self.pz, self.pn = (np.zeros((s, p, p)) for _ in range(3))

    def extend(self, m: int) -> None:
        a, b = self.n, m
        if b <= a:
            return
        Z, ok, y, w, src = self.Z[a:b], self.ok[a:b], self.y[a:b, None], self.w[a:b, None], self.source[a:b]
        for s in np.unique(src):
            r = src == s
            self.sw[s] += (w[r] * ok[r]).sum(0)
            self.sz[s] += (w[r] * Z[r]).sum(0)
            self.sy[s] += (w[r] * y[r] * ok[r]).sum(0)
            if self.joint:
                have = ok[r].astype(float)
                self.pzz[s] += Z[r].T @ (w[r] * Z[r])
                self.pz[s] += Z[r].T @ (w[r] * have)
                self.pn[s] += have.T @ (w[r] * have)
        self.szz += (w * Z**2).sum(0)
        self.szy += (w * Z * y).sum(0)
        self.n = b

    def centred(self):
        """(Szy, Szz, mean of z) with source means removed, in days."""
        sw = np.where(self.sw > 0, self.sw, np.inf)
        zy = self.szy - (self.sz * self.sy / sw).sum(0)
        zz = self.szz - (self.sz**2 / sw).sum(0)
        total = self.sw.sum(0)
        return zy, np.maximum(zz, 0.0), self.sz.sum(0) / np.where(total > 0, total, np.inf)

    def gram(self) -> np.ndarray:
        """Cross-products of the centred features. A missing value counts as the feature's mean."""
        G = np.zeros(self.pzz.shape[1:])
        for sw, sz, zz, z, n in zip(self.sw, self.sz, self.pzz, self.pz, self.pn):
            mean = sz / np.where(sw > 0, sw, np.inf)
            cross = z.T * mean[:, None]  # mean of i times the sum of j over their common rows
            G += zz - cross - cross.T + np.outer(mean, mean) * n
        return G


def slopes(spec: Spec, m: _Moments, sign: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """One coefficient per feature from the training rows seen so far."""
    if spec.kind == "signed":
        return sign.astype(float)
    h, n0 = spec.horizon, spec.prior_months
    zy, zz, _ = m.centred()
    if spec.kind == "shrunk":
        b = (zy / h + n0 * spec.prior_ic * sign) / (zz / h + n0)
        return np.where(b * sign < 0, 0.0, b)
    if spec.kind == "vote":  # theory decides where it speaks, the estimate's sign elsewhere
        return np.where(sign != 0, sign, np.sign(zy))
    S = m.gram() / h
    if spec.kind == "bayes":
        _, code, size = np.unique(groups, return_inverse=True, return_counts=True)
        precision = size[code] * len(size) / spec.prior_r2  # prior variances sum to prior_r2, equally over groups
        mean = np.zeros(len(sign))
        if spec.theory_ic and (sign != 0).any():  # prior mean: the expected-signs composite
            on = sign != 0
            _, code, size = np.unique(groups[on], return_inverse=True, return_counts=True)
            mean[on] = sign[on] / (size[code] * len(size))
            months = max(np.diag(S).max(), 1e-9)
            mean *= spec.theory_ic / np.sqrt(max(mean @ S @ mean / months, 1e-9))
        return mean + np.linalg.solve(S + np.diag(precision), zy / h - S @ mean)
    if spec.kind == "ridge":
        return np.linalg.solve(S + n0 * np.eye(len(S)), zy / h)
    if spec.kind == "pls":  # k components = least squares on the first k Krylov directions
        K = [zy / (np.linalg.norm(zy) + 1e-300)]
        for _ in range(1, spec.components):
            v = S @ K[-1]
            for k in K:
                v = v - (v @ k) * k
            K.append(v / (np.linalg.norm(v) + 1e-300))
        K = np.column_stack(K)
        return K @ np.linalg.solve(K.T @ S @ K + 1e-9 * np.eye(K.shape[1]), K.T @ zy / h)
    raise ValueError(f"unknown kind {spec.kind!r}")


def group_composites(Z: pd.DataFrame, table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One series per group with expected signs: the average of sign x z. All have sign +1."""
    t = table[table["sign"] != 0]
    G = {g: (Z[idx] * t.loc[idx, "sign"]).mean(axis=1) for g, idx in t.groupby("group").groups.items()}
    G = pd.DataFrame(G)
    meta = pd.DataFrame({"group": G.columns, "theme": [THEME_OF.get(g, g) for g in G.columns], "sign": 1}, index=G.columns)
    return G, meta


# -------------------------------------------------------------- 5. walk-forward
def walk_forward(data: MacroData, spec: Spec, first_test=TEST_START, Z: pd.DataFrame | None = None,
                 trace: list | None = None) -> pd.Series:
    """Scores from ``first_test`` on, refitted every ``spec.every`` days on an expanding window
    of rows whose outcome was known. ``trace`` collects (refit day, coefficients)."""
    Z = zscores(data.X, spec.window) if Z is None else Z
    table = data.table
    if spec.kind == "group":
        Z, table = group_composites(Z, table)
        spec = replace(spec, kind="shrunk")
    elif spec.kind == "signed" or not spec.unsigned:
        table = table[table["sign"] != 0]
    target = forward_targets(data.close, spec.horizon, data.rf)
    cal = data.close.index
    Zv = Z.reindex(index=cal, columns=table.index).to_numpy(float)
    y = target["y"].clip(-3, 3).to_numpy(float)
    proxy = data.is_proxy.reindex(cal).to_numpy(bool)
    w = np.where(proxy, spec.proxy_weight, 1.0)
    sign = table["sign"].to_numpy(float)
    have = np.isfinite(Zv)
    joint = spec.kind in ("bayes", "ridge", "pls")
    W = np.where(have, 1.0, 0.0) if joint else averaging_weights(have, table, spec.levels)
    A = np.where(have, Zv, 0.0) * W
    m = _Moments(Zv, y, w, (~proxy).astype(int), joint)
    usable = np.flatnonzero(np.isfinite(y) & (w > 0) & have.any(axis=1))
    start = usable[0] if len(usable) else 0
    ends = target["end"]
    out = pd.Series(np.nan, index=cal[cal >= pd.Timestamp(first_test)], name="score")
    for split in refit_schedule(cal, first_test, spec.every):
        known = int(trainable(ends, split.refit).to_numpy().sum())  # label ends increase, so this is a prefix
        m.extend(known)
        b = slopes(spec, m, sign, table["group"].to_numpy())
        mean = 0.0 if spec.kind == "signed" else m.centred()[2]
        offset = W @ (b * mean) if spec.kind != "signed" else np.zeros(len(cal))
        rows = cal.get_indexer(split.test)
        keep = np.arange(start, known)[w[start:known] > 0]
        out.loc[split.test] = to_score(A[rows] @ b - offset[rows], A[keep] @ b - offset[keep])
        if trace is not None:
            trace.append((split.refit, pd.Series(b, index=table.index)))
    return out
