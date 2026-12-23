"""Round-4 sequence model: no look-ahead, finds a planted signal, finds nothing in noise."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from gold_quant.r4 import harness as H
from gold_quant.r4 import models_sequence as M
from gold_quant.r4.core import check_prefix_invariance, synthetic_panel, trainable

TINY = M.SeqConfig(hidden=4, max_epochs=5, patience=5, lr=0.01, blocks_per_batch=3, seeds=(0,))


def scores(panel, cfg=TINY, first="2008-12-04", every=504, **kw):
    return M.walk_forward(panel, cfg, panel.close.index, first, every, **kw)


@pytest.fixture(scope="module")
def noise():
    return synthetic_panel(8, end="2012-12-31", seed=2)


@pytest.fixture(scope="module")
def strong():
    return synthetic_panel(8, end="2012-12-31", seed=1, momentum=0.2)


def test_inputs_use_only_the_past(noise):
    close = noise.series("A01")
    full = M.market_inputs(close)
    cut = close.index[1500]
    pd.testing.assert_frame_equal(full.loc[:cut], M.market_inputs(close.loc[:cut]))
    ready = full.dropna()
    assert len(full) - len(ready) == 252 and ready.abs().max().max() <= 4
    assert ready["ret63"].std() == pytest.approx(1.0, abs=0.35) and ready["macd16"].std() == pytest.approx(1.0, abs=0.35)


def test_inverse_price_gives_mirrored_inputs(noise):
    close = noise.series("A02")
    a, b = M.market_inputs(close).dropna(), M.market_inputs(1 / close).dropna()
    np.testing.assert_allclose(M._flip(torch.tensor(a.to_numpy()), -1.0).numpy(), b.to_numpy(), atol=1e-8)


@pytest.mark.parametrize("cfg", [TINY, replace(TINY, arch="cnn", holds=(5,), mirror=True, class_inputs=True)])
def test_scores_do_not_change_when_later_data_is_removed(noise, cfg):
    def run(panel):
        return M.by_availability(scores(panel, cfg)["scores"], panel)

    check_prefix_invariance(run, noise, "2011-03-16")


def test_the_check_catches_a_leak(noise, monkeypatch):
    """The same check fails if training labels are used before they are public."""
    monkeypatch.setattr(M, "trainable", lambda known, refit, embargo_bdays=1: known <= refit + pd.offsets.BDay(120))
    with pytest.raises(AssertionError, match="change when later data is removed"):
        check_prefix_invariance(lambda p: M.by_availability(scores(p)["scores"], p), noise, "2011-03-16")


def test_training_rows_are_public_and_split_cleanly(noise):
    S = M.build_samples(noise, TINY, hold=5)
    refit = pd.Timestamp("2008-12-04")
    use = S.ok & trainable(pd.Series(S.known), refit).to_numpy()
    late = np.array([not noise.meta.at[a, "same_close"] for a in S.assets])[S.asset]
    gap = np.busday_count(S.date[use & late].astype("datetime64[D]"), S.known[use & late].astype("datetime64[D]"))
    assert S.known[use].max() <= np.datetime64("2008-12-03") and gap.min() >= 7  # skip 1 + hold 5 + 1 day late
    inside = S.day // M.FOLD == S.end // M.FOLD
    assert not (use & ~inside & (S.end - S.day <= 0)).any()
    row = np.flatnonzero(use)[100]
    close = np.log(noise.series(S.assets[S.asset[row]]))
    i = close.index.get_loc(pd.Timestamp(S.date[row]))
    assert S.y[row] * M.ewma_vol(close.diff()).iloc[i] * np.sqrt(5) == pytest.approx(close.iloc[i + 6] - close.iloc[i + 1], rel=1e-4)


def test_every_training_row_counts_once_and_classes_are_balanced(noise):
    S = M.build_samples(noise, TINY)
    use = S.ok & trainable(pd.Series(S.known), pd.Timestamp("2005-01-03")).to_numpy()
    blocks = np.arange(S.day[use].min() - 17, S.day[use].max() + 1, M.BLOCK)
    rows, b = M._windows(S, use, blocks, TINY)
    bt = M._batch(S, torch.from_numpy(S.X), S.y, use, rows, b, blocks)
    assert int((bt.w > 0).sum()) == use.sum()
    np.testing.assert_allclose(float(bt.y[bt.w > 0].double().sum()), S.y[use].astype(float).sum(), rtol=1e-5)
    # two markets of one class on a date: each weighs 1 / (1 + 0.5) and the class 4/3 of a single market
    np.testing.assert_allclose(np.unique(bt.w.numpy()), [0.0, 1 / 1.5, 1.0], rtol=1e-6)


def test_loss_is_the_sharpe_ratio_of_the_book_after_costs(noise):
    S = M.build_samples(noise, TINY)
    use = S.ok & (S.day > 2000 + 252 * 52) & (S.day < 2000 + 252 * 52 + 300)
    blocks = np.arange(S.day[use].min(), S.day[use].max() + 1, M.BLOCK)
    rows, b = M._windows(S, use, blocks, TINY)
    bt = M._batch(S, torch.from_numpy(S.X), S.y, use, rows, b, blocks)
    p = torch.tanh(bt.x[..., 3])
    keep = bt.w.numpy() > 0
    df = pd.DataFrame({"d": bt.d.numpy()[keep], "g": (p * bt.y * bt.w).numpy()[keep]})
    book = df.groupby("d")["g"].sum()
    free = replace(bt, c=bt.c * 0)
    assert float(M._sharpe(M._pnl(p, free), free, "book")) == pytest.approx(book.mean() / book.std() * np.sqrt(252), rel=1e-4)
    assert float(M._sharpe(M._pnl(p, bt), bt, "book")) < float(M._sharpe(M._pnl(p, free), free, "book"))


def test_planted_momentum_is_found_and_noise_is_not(strong, noise):
    cfg = replace(TINY, max_epochs=10)
    r = H.evaluate_panel(scores(strong, cfg)["scores"], strong, 21, end="2012-12-31", synthetic=True)
    assert r["ic_ci"][0] > 0.05 and r["timing_sharpe"] > 0.7 and r["n_assets"] == 7  # GOLD is not part of the test
    r0 = H.evaluate_panel(scores(noise, cfg)["scores"], noise, 21, end="2012-12-31", synthetic=True)
    assert r0["ic_ci"][0] < 0.0 and abs(r0["timing_sharpe"]) < 1.0


def test_same_seed_same_numbers_and_restart_from_cache(noise, tmp_path):
    cfg = replace(TINY, seeds=(0, 1), max_epochs=2)
    a = scores(noise, cfg, every=2000, cache=tmp_path)
    b = scores(noise, cfg, every=2000)
    pd.testing.assert_frame_equal(a["scores"], b["scores"])
    c = scores(noise, cfg, every=2000, cache=tmp_path)  # read back, nothing is trained
    pd.testing.assert_frame_equal(a["scores"], c["scores"])
    assert not np.allclose(a["by_seed"][0]["GOLD"].dropna(), a["by_seed"][1]["GOLD"].dropna())


def test_mirrored_network_is_odd_and_volatility_indices_are_left_out(noise):
    cfg = replace(TINY, mirror=True)
    torch.manual_seed(0)
    net = M.Net(len(M.INPUTS), cfg).eval()
    x = torch.randn(5, 63, len(M.INPUTS))
    with torch.no_grad():
        np.testing.assert_allclose(M.positions(net, x, cfg), -M.positions(net, M._flip(x, -1.0), cfg), atol=1e-6)
    p = synthetic_panel(4, end="2004-12-31", seed=5)
    p.meta.loc["A02", "cls"] = "vol"
    S = M.build_samples(p, TINY)
    assert S.assets.index("A02") not in set(S.asset) and "vol" not in S.classes
