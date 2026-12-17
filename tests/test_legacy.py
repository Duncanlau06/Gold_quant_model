"""Characterisation tests: they pin down flaws of the original notebook (ported in
gold_quant.legacy) so the analysis rests on executable facts, not on reading code."""
import numpy as np
import pandas as pd

from gold_quant.legacy import break_link, legacy_frame


def _legacy_inputs(seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2015-01-02", "2024-06-28")
    n = len(days)

    def walk(s0, sigma):
        return s0 * np.exp(np.cumsum(rng.normal(0, sigma, n)))

    data = pd.DataFrame({"GLD": walk(120, 0.01), "UUP": walk(25, 0.004), "^TNX": walk(2.5, 0.01),
                         "^VIX": walk(15, 0.03), "^MOVE": walk(80, 0.02), "ZQ=F": 99 - walk(1, 0.001)}, index=days)
    months = pd.date_range("2015-01-01", "2024-06-01", freq="MS")
    fred = {
        "WALCL": pd.Series(walk(4e6, 0.001)[: len(pd.date_range("2015-01-07", "2024-06-26", freq="W-WED"))],
                           index=pd.date_range("2015-01-07", "2024-06-26", freq="W-WED")),
        "CPIAUCSL": pd.Series(np.linspace(230, 310, len(months)), index=months),
        "PAYEMS": pd.Series(140000 + np.arange(len(months)) * 100.0, index=months),
        "GDP": pd.Series(np.linspace(18000, 28000, len(months[::3])), index=months[::3]),
        "DFF": pd.Series(1.0, index=pd.date_range("2015-01-01", "2024-06-30", freq="D")),  # a 7-day series
    }
    return data, fred


def test_nfp_is_visible_before_it_was_published():
    data, fred = _legacy_inputs()
    df, _ = legacy_frame(data, fred)
    jan_2024 = fred["PAYEMS"].loc["2024-01-01"]
    first_seen = df.index[df["NFP"] == jan_2024][0]
    # shift(25) on a calendar-day frame: 25 days after the reference date ...
    assert first_seen == pd.Timestamp("2024-01-26")
    # ... a week before the January 2024 report came out (2024-02-02)
    assert first_seen < pd.Timestamp("2024-02-02")


def test_target_horizon_depends_on_weekday():
    data, fred = _legacy_inputs()
    _, feats = legacy_frame(data, fred)
    gld = data["GLD"]
    fri, mon = pd.Timestamp("2023-03-03"), pd.Timestamp("2023-03-06")
    # Friday: "3 days ahead" is Monday, a single trading day
    assert feats.loc[fri, "Target"] == int(gld.loc[mon] / gld.loc[fri] - 1 > 0.005)
    # Monday: Thursday, three trading days
    thu = pd.Timestamp("2023-03-09")
    assert feats.loc[mon, "Target"] == int(gld.loc[thu] / gld.loc[mon] - 1 > 0.005)


def test_null_targets_keep_the_label_mix_and_shift_keeps_autocorrelation():
    rng = np.random.default_rng(1)
    target = (np.convolve(rng.normal(size=2000), np.ones(10), "same") > 0).astype(int)  # persistent labels
    lag1 = lambda x: np.corrcoef(x[1:], x[:-1])[0, 1]  # noqa: E731
    for mode in ("shuffle", "shift"):
        out = break_link(target, seed=3, mode=mode)
        assert out.sum() == target.sum() and not np.array_equal(out, target)
    shifted = break_link(target, seed=3, mode="shift")
    assert abs(lag1(shifted) - lag1(target)) < 0.01  # rotation keeps the autocorrelation
    assert abs(lag1(break_link(target, seed=3, mode="shuffle"))) < 0.1  # shuffling destroys it
    assert any(np.array_equal(shifted, np.roll(target, k)) for k in range(252, len(target) - 251))

