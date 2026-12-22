import numpy as np
import pandas as pd
import pytest

from gold_quant.r4 import market_state as ms
from gold_quant.r4 import panel as pn
from gold_quant.r4.core import RawStore, RawTable
from gold_quant.r4.store import build_module


def test_universe_is_consistent():
    u = pn.UNIVERSE
    assert u.index.is_unique and u.ticker.is_unique and len(u) >= 100
    assert set(u.cls) <= {"metal", "energy", "grain", "soft", "livestock", "equity", "bond", "fx", "vol", "miner",
                          "crypto"}
    assert set(u.kind) <= {"future", "etf", "index", "fx", "fund", "stock", "yield_based"}
    assert u.loc["GOLD", ["precious", "same_close", "funded"]].all()
    assert u[u.cls == "miner"].precious.all()
    assert not u[u.kind.isin(["future", "fund", "fx"]) | (u.cls == "vol")].same_close.any()
    assert set(ms.ASSETS) <= set(u.index)
    assert {c[0] for c in pn.CORRECTIONS} <= set(u.index)


def test_fx_is_dollars_per_unit_of_foreign_currency():
    fx = pn.UNIVERSE[(pn.UNIVERSE.cls == "fx") & (pn.UNIVERSE.source == "fred")]
    for ticker in fx.ticker:
        # FRED names DEXUSxx are already dollars per unit; DEXxxUS are foreign units per dollar
        assert (ticker in pn.INVERT) == (not ticker.startswith("DEXUS"))
    raw = pd.DataFrame({"close": [100.0, 125.0]}, index=pd.bdate_range("2020-01-01", periods=2))
    assert pn.to_usd(raw, "DEXJPUS").close.tolist() == [0.01, 0.008]
    assert pn.to_usd(raw, "DEXUSEU").close.tolist() == [100.0, 125.0]


def _raw(n=300, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n)  # includes weekends
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    close[50] = -3.0
    close[100:130] = close[99]  # stale run
    return pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                         "volume": 1.0}, index=idx)


def test_cleaning_rules():
    raw = _raw()
    out = pn.clean(raw, "X", corrections=[("X", "2020-03-02", "2020-03-02", "made up")])
    assert (out.index.dayofweek < 5).all() and (out.close > 0).all()
    assert pd.Timestamp("2020-03-02") not in out.index
    stale = out.close[out.close == raw.close.iloc[99]]
    assert len(stale) == pn.STALE_RUN - 1


@pytest.mark.parametrize("cut", ["2020-04-14", "2020-04-22", "2020-07-01"])
def test_cleaning_only_uses_the_past(cut):
    raw = _raw()
    pd.testing.assert_frame_equal(pn.clean(raw, "X", corrections=[]).loc[:cut],
                                  pn.clean(raw.loc[:cut], "X", corrections=[]))


def _store(n=1700, seed=1):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2000-01-03", periods=n)

    def walk(names):
        x = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, len(names))), axis=0))
        df = pd.DataFrame(x, index=cal, columns=names)
        return df.mask(rng.random(df.shape) < 0.01)

    same = pn.UNIVERSE.same_close
    gold = walk(["close"]).ffill().bfill()
    return RawStore(cal, {
        "gold": RawTable.daily(gold, 0),
        "mkt_same": RawTable.daily(walk([a for a in ms.ASSETS if same[a]]), 0),
        "mkt_next": RawTable.daily(walk([a for a in ms.ASSETS if not same[a]]), 1),
    })


def test_market_state_builds_without_look_ahead():
    X, specs = build_module("market_state", _store())  # runs check_point_in_time
    assert 30 <= len(specs) <= 40
    assert all(s.name.startswith("ms_") and s.sign in (-1, 0, 1) and s.why for s in specs)
    assert X.iloc[-200:].notna().mean().min() > 0.8
