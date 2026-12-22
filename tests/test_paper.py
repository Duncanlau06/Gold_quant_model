from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from gold_quant import paper

RULE = paper.load_rule()


@pytest.fixture(scope="module")
def close():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2024-01-01", "2026-06-30")
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0008, 0.01, len(idx)))), idx)


def at(s):
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def test_rule_is_frozen(close):
    """Fails if the rule file or any code it relies on changes what the rule does."""
    assert paper.rule_id(RULE) == "49f06d443bcf"
    d = paper.compute(close, RULE)
    got = d.loc[["2025-06-30", "2026-06-30"], ["weight", "shadow_weight"]].to_numpy().ravel()
    np.testing.assert_allclose(got, GOLDEN, atol=1e-6)


GOLDEN = [0.97393269, 0.96771746, 1.0, 0.99957111]


def test_decisions_use_no_future_prices(close):
    full = paper.compute(close, RULE)
    pd.testing.assert_frame_equal(paper.compute(close.iloc[:400], RULE), full.loc[: close.index[399]])


def test_unfinished_bar_is_ignored(close):
    # 30 June 2026: 15:00 New York is 19:00 UTC, 17:00 New York is 21:00 UTC
    assert paper.final_bars(close, at("2026-06-30T19:00:00")).index[-1] == pd.Timestamp("2026-06-29")
    assert paper.final_bars(close, at("2026-06-30T21:00:00")).index[-1] == pd.Timestamp("2026-06-30")
    # after midnight UTC it is still the 30th in New York
    assert paper.final_bars(close, at("2026-07-01T02:00:00")).index[-1] == pd.Timestamp("2026-06-30")


def test_log_appends_once_and_flags_late_rows(close, tmp_path):
    path = tmp_path / "log.csv"
    first = paper.update(close, RULE, at("2026-06-23T22:00:00"), path)
    assert [r["date"] for r in first] == ["2026-06-23"] and first[0]["on_time"] == "True"
    assert paper.update(close, RULE, at("2026-06-24T10:00:00"), path) == []
    # three missed days, then a run on Friday evening: only Friday was decided in time
    rows = paper.update(close, RULE, at("2026-06-26T22:00:00"), path)
    assert [(r["date"], r["on_time"]) for r in rows] == [("2026-06-24", "False"), ("2026-06-25", "False"), ("2026-06-26", "True")]
    log = paper.read_log(path)
    paper.verify(log, RULE)
    s = paper.tradable(log, "weight")
    assert s.iloc[1] == s.iloc[2] == s.iloc[0]
    # Friday's decision is still on time on Monday before the open, not after
    assert at("2026-06-29T13:00:00") < paper.deadline(pd.Timestamp("2026-06-26")) < at("2026-06-29T14:00:00")


@pytest.mark.parametrize("damage", ["edit", "delete", "reorder"])
def test_tampering_is_detected(close, tmp_path, damage):
    path = tmp_path / "log.csv"
    for d in ("23", "24", "25"):
        paper.update(close, RULE, at(f"2026-06-{d}T22:00:00"), path)
    log = paper.read_log(path)
    if damage == "edit":
        log.loc[1, "weight"] = "0.999999"
    elif damage == "delete":
        log = log.drop(index=1)
    else:
        log = log.iloc[[1, 0, 2]]
    log.to_csv(path, index=False)
    with pytest.raises(ValueError, match="hash"):
        paper.update(close, RULE, at("2026-06-26T22:00:00"), path)


def test_revised_prices_show_as_drift(close, tmp_path):
    path = tmp_path / "log.csv"
    paper.update(close, RULE, at("2026-06-23T22:00:00"), path)
    clean = paper.update(close, RULE, at("2026-06-24T22:00:00"), path)
    assert float(clean[0]["drift"]) < 1e-5
    bad = close.copy()
    bad.loc["2026-06-22"] *= 1.05
    assert float(paper.update(bad, RULE, at("2026-06-25T22:00:00"), path)[0]["drift"]) > 0.01


def test_bad_or_stale_prices_are_refused(close, tmp_path):
    path = tmp_path / "log.csv"
    spike = close.copy()
    spike.iloc[-1] *= 2
    with pytest.raises(ValueError, match="implausible"):
        paper.update(spike, RULE, at("2026-06-30T22:00:00"), path)
    with pytest.raises(ValueError, match="weekdays ago"):
        paper.update(close, RULE, at("2026-07-10T22:00:00"), path)
    assert not path.exists()


def test_evaluation_waits_then_runs(tmp_path):
    rng = np.random.default_rng(4)
    idx = pd.bdate_range("2025-01-01", "2028-01-14")
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0008, 0.01, len(idx)))), idx)
    d = paper.compute(close, RULE).loc["2026-12-28":]
    rows, prev = [], "start"
    for day, x in d.iterrows():
        row = {"date": str(day.date()), "recorded_utc": "x", "on_time": "True", "close": "1", "trend": "1", "vol_weight": "1",
               "weight": f"{x['weight']:.6f}", "shadow_weight": f"{x['shadow_weight']:.6f}", "drift": "0",
               "rule": paper.rule_id(RULE), "prev_hash": prev}
        prev = row["hash"] = paper._hash(row)
        rows.append(row)
    log, rf = pd.DataFrame(rows), close * 0 + 1e-4
    with pytest.raises(PermissionError):
        paper.evaluate(log, close, close, rf, RULE, at("2027-12-31T23:00:00"))
    res = paper.evaluate(log, close.shift(1).fillna(100), close, rf, RULE, at("2028-01-05T12:00:00"))
    p = res["performance"]["primary"]
    assert p["start"] == "2027-01-01" and p["end"] == "2027-12-31" and res["on_time_share"] == 1.0
