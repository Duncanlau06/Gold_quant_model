"""Score the round-4 volatility forecasts and save the one used for sizing.

    python scripts/r4_vol.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gold_quant.r4 import harness, store as st  # noqa: E402
from gold_quant.r4 import volatility as vol  # noqa: E402
from gold_quant.r4.core import check_prefix_invariance  # noqa: E402
from gold_quant.risk import (daily_variance, diebold_mariano, forward_variance, har_design,  # noqa: E402
                             qlike, walk_forward_har)


def round2(store) -> pd.DataFrame:
    """Round 2's HAR + GVZ rebuilt as it was: GLD days only, GVZ one trading day late."""
    gold = store["gold"]
    gld = gold[gold["is_gld"] == 1]
    ret = np.log(gld["close"]).diff()
    gvz = store["vol_gvz"]["close"]
    gvz = gvz.reindex(gld.index.union(gvz.index)).ffill(limit=5).reindex(gld.index).shift(1)
    target = forward_variance(ret, 21)
    dvar = daily_variance(gld.rename(columns=str.capitalize))
    return pd.DataFrame({"round2": walk_forward_har(har_design(dvar, gvz), target, 21)}).dropna()


def score(fc: pd.DataFrame, real: pd.Series) -> pd.DataFrame:
    """Daily QLIKE of every forecast on the days where all of them and the outcome exist."""
    df = fc.join(real.rename("real"), how="inner").dropna()
    return pd.DataFrame({c: qlike(df["real"].clip(lower=1e-8), df[c]) for c in fc.columns})


def table(loss: pd.DataFrame, horizon: int, refs=("ewma", "har_gvz", "round2")) -> dict:
    out = {"first": str(loss.index[0].date()), "last": str(loss.index[-1].date()), "n": len(loss), "rows": {}}
    for c in loss.columns:
        row = {"qlike": float(loss[c].mean())}
        for ref in refs:
            if ref in loss and ref != c:
                row[f"p_vs_{ref}"] = diebold_mariano(loss[c], loss[ref], horizon)["p_value"]
        out["rows"][c] = row
    return out


def show(title, t):
    print(f"\n{title}: {t['first']} to {t['last']}, n={t['n']}")
    print(pd.DataFrame(t["rows"]).T.round(4).to_string())


def main():
    store = st.base_store().merged(vol.load(st.base_store().calendar))
    X, specs = st.build_module("volatility", store)  # includes the look-ahead check
    starts = {c: str(X[c].first_valid_index().date()) for c in X.columns}
    ret = np.log(store["gold"]["close"]).diff()
    r2 = round2(store)
    res = {"n_features": len(specs), "starts": starts, "look_ahead_check": "passed"}

    fc = {h: vol.forecasts(store, h) for h in (21, 5)}
    assert not fc[21].isna().any().any(), "gaps in the forecasts"
    real = {h: forward_variance(ret, h) for h in (21, 5)}
    full = score(fc[21], real[21])
    res["full"] = table(full, 21)
    both = score(fc[21].join(r2, how="inner"), real[21]).loc[:"2026-11-30"]
    res["round2_period"] = table(both, 21)
    res["horizon5"] = table(score(fc[5], real[5]), 5)
    res["by_year"] = full.groupby(full.index.year).mean().round(4).to_dict("index")
    for k in ("full", "round2_period", "horizon5"):
        show(k, res[k])
    print("\nQLIKE by year\n", full.groupby(full.index.year).mean().round(3).to_string())

    rows = res["full"]["rows"]
    eligible = [c for c in rows if c != "ewma" and rows[c]["qlike"] < rows["ewma"]["qlike"] and rows[c]["p_vs_ewma"] < 0.05]
    res["selected"] = min(eligible, key=lambda c: rows[c]["qlike"]) if eligible else "ewma"
    print("\nselected by the rule:", res["selected"], "| used by vol_forecast:", vol.CHOSEN)
    assert res["selected"] == vol.CHOSEN, "set CHOSEN in gold_quant/r4/volatility.py to the selected forecast"

    series = vol.vol_forecast(store)
    for cut in ("2015-06-30", "2022-03-15"):
        check_prefix_invariance(vol.vol_forecast, store, cut)
    res["prefix_invariance"] = "passed (2015-06-30, 2022-03-15)"
    harness.save_score(series, "sonnet_vol", "vol_forecast",
                       {"forecast": vol.CHOSEN, "units": "annualised volatility", "horizon_days": 21,
                        "selection": "lowest full-period QLIKE among significant improvements on EWMA"})
    res["series"] = {"first": str(series.index[0].date()), "last": str(series.index[-1].date()),
                     "n": len(series), "mean": float(series.mean()), "min": float(series.min()), "max": float(series.max())}
    print(res["series"])
    (ROOT / "reports" / "round4" / "r4_vol.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
