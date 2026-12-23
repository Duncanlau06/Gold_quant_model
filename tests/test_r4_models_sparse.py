"""Sparse-encoder family: the encoder finds what is there, the pipeline finds a planted signal,
finds nothing in noise, and never looks ahead."""
import numpy as np
import pandas as pd
import pytest

from gold_quant.r4 import harness as H
from gold_quant.r4 import models_sparse as M
from gold_quant.r4 import sparse as S
from gold_quant.r4.core import check_prefix_invariance, refit_schedule, synthetic_panel

SMALL = dict(n=32, k=4, steps=250)


def _planted(n=20000, d=24, latents=32, active=3, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    D = rng.normal(size=(latents, d))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    Z = np.zeros((n, latents))
    for _ in range(active):
        Z[np.arange(n), rng.integers(0, latents, n)] = 1 + rng.exponential(1.0, n)
    return (Z @ D + noise * rng.normal(size=(n, d))).astype("float32"), D


# --------------------------------------------------------------------- encoder
def test_the_encoder_recovers_a_planted_sparse_dictionary():
    X, D = _planted()
    cfg = S.SAEConfig(n_latents=48, k=3, steps=1000)
    enc = S.TopKSAE(cfg).fit(X, seed=1)
    best = (D @ enc.directions.T).max(1)
    assert best.mean() > 0.95 and (best > 0.9).mean() > 0.9
    untrained = S.RandomTopK(cfg).fit(X, seed=1)
    assert (D @ untrained.directions.T).max(1).mean() < 0.6
    dense = S.PCAEncoder(3).fit(X)
    assert S.explained_variance(enc, X) > 0.9 > S.explained_variance(dense, X) + 0.4  # 3 active latents against 3 components
    Z = enc.encode(X[:1000])
    assert (Z >= 0).all() and ((Z > 0).sum(1) <= 3).all()
    np.testing.assert_allclose(np.linalg.norm(enc.directions, axis=1), 1.0, atol=1e-5)


def test_training_is_deterministic_and_the_seed_matters():
    X, _ = _planted(4000)
    cfg = S.SAEConfig(n_latents=32, k=3, steps=100)
    a, b, c = (S.TopKSAE(cfg).fit(X, seed=s).directions for s in (1, 1, 2))
    assert np.array_equal(a, b) and not np.allclose(a, c)
    assert S.dictionary_overlap(a, b)["mean_max_cosine"] == pytest.approx(1.0, abs=1e-5)


def test_the_auxiliary_loss_revives_dead_latents():
    """Half of the latents start so weak that they lose every TopK contest."""

    class WeakStart(S.TopKSAE):
        def _init(self, d, seed):
            super()._init(d, seed)
            self.E[::2] *= 0.02

    X, _ = _planted(8000, latents=96)
    dead = {}
    for aux in (0.0, 1 / 32):
        enc = WeakStart(S.SAEConfig(n_latents=64, k=3, steps=500, aux_weight=aux, dead_after=30)).fit(X, seed=0)
        dead[aux] = (S.activity(enc.encode(X)) < 1e-4).mean()
    assert dead[0.0] > 0.3 and dead[1 / 32] < 0.05


def test_missing_inputs_are_ignored():
    X, D = _planted(12000)
    holes = np.where(np.random.default_rng(0).random(X.shape) < 0.15, np.nan, X)
    enc = S.TopKSAE(S.SAEConfig(n_latents=48, k=3, steps=800)).fit(holes, seed=0)
    assert np.isfinite(enc.encode(holes)).all()
    assert (D @ enc.directions.T).max(1).mean() > 0.85


def test_scaler_uses_training_rows_and_clips():
    X = np.array([[0.0, 1.0], [2.0, 1.0], [4.0, 1.0], [1e6, 1.0]])
    sc = S.Scaler(limit=6.0, clip=1.0).fit(X[:3], np.ones(3))
    out = sc(X)
    assert out[1, 0] == pytest.approx(0.0) and out[3, 0] == pytest.approx(1.0)  # the outlier is winsorised
    assert (out[:, 1] == 0).all()  # a constant input carries nothing


# ------------------------------------------------------------------------ head
def test_head_equals_brute_force_ridge():
    rng = np.random.default_rng(0)
    n, d = 3000, 6
    date = np.sort(rng.integers(0, 1500, n)).astype("datetime64[D]").astype("datetime64[ns]")
    end = date + np.timedelta64(30, "D")
    cls, group_of = rng.integers(0, 3, n), np.array([0, 0, 1])
    Z, w = rng.normal(size=(n, d)), rng.uniform(0.5, 1, n)
    truth = rng.normal(size=(2, d)) * 0.2
    y = (Z * truth[group_of[cls]]).sum(1) + np.array([0.3, -0.2, 0.5])[cls] + rng.normal(size=n)
    for pooling in (1.0, 0.5, 0.0):
        head = M.Head(pooling).fit(Z, y, w, cls, group_of, date, end)
        A, pen = [np.eye(3)[cls]], [np.zeros(3)]
        if pooling > 0:
            A, pen = A + [Z], pen + [np.full(d, head.lam / pooling)]
        if pooling < 1:
            for g in range(2):
                A, pen = A + [Z * (group_of[cls] == g)[:, None]], pen + [np.full(d, head.lam / (1 - pooling))]
        A, P = np.hstack(A), np.diag(np.concatenate(pen)) * w.sum()
        coef = np.linalg.solve(A.T @ (A * w[:, None]) + P + 1e-10 * np.eye(len(P)), A.T @ (w * y))[3:]
        common, rest = (coef[:d], coef[d:]) if pooling > 0 else (np.zeros(d), coef)
        want = common + (rest.reshape(2, d) if pooling < 1 else 0.0)
        np.testing.assert_allclose(head.beta, np.broadcast_to(want, (2, d)), atol=1e-6)
        assert head.cv_r2.max() > 0.02  # the signal is there


def test_balance_counts_markets_of_a_class_by_the_square_root():
    w = M.balance(np.array([0, 0, 0, 0, 1]), np.array([7, 7, 7, 7, 7]))
    np.testing.assert_allclose(w, [0.5, 0.5, 0.5, 0.5, 1.0])


# ------------------------------------------------------------------- pipeline
def _config(inputs="chart", encoder="sae", pooling=1.0, seeds=1, **kw):
    return M.Config((M.Branch(inputs=inputs, encoder=encoder, pooling=pooling, **{**SMALL, **kw}),), seeds=seeds)


def _run(panel, cfg, first="2006-01-02", every=756):
    return M.walk_forward(panel, cfg, refit_schedule(panel.close.index, first, every))


def test_a_planted_signal_is_found_and_noise_is_not():
    strong = synthetic_panel(12, end="2012-12-31", seed=1, momentum=0.10)
    r = H.evaluate_panel(_run(strong, _config()).scores, strong, 21, start="2006-01-02", end="2012-12-31", synthetic=True)
    assert r["ic_ci"][0] > 0 and r["timing_sharpe"] > 0.5
    ics = []
    for seed in (2, 3, 4):
        none = synthetic_panel(12, end="2012-12-31", seed=seed)
        r0 = H.evaluate_panel(_run(none, _config()).scores, none, 21, start="2006-01-02", end="2012-12-31", synthetic=True)
        ics.append(r0["mean_ic"])
        assert r0["ic_ci"][0] < 0.02
    assert abs(np.mean(ics)) < 0.05


def _by_public_date(scores, panel):
    """Date every score by the day its inputs were public: a market that settles after
    16:00 is known on the next business day, which is how ``Panel.truncate`` cuts it."""
    out = {}
    for a in scores:
        s = scores[a].dropna()
        if len(s):
            out[a] = pd.Series(s.to_numpy(), index=pd.DatetimeIndex(panel.available(a).reindex(s.index)))
    return pd.DataFrame(out)


@pytest.mark.parametrize("inputs", ["chart", "themes", "split"])
def test_scores_do_not_change_when_the_future_is_removed(inputs):
    cfg = _config(inputs, pooling=0.0 if inputs == "themes" else 1.0, n=16, steps=60)
    panel = synthetic_panel(11, start="1997-01-01", end="2010-12-31", seed=5, momentum=0.05)
    check_prefix_invariance(lambda p: _by_public_date(_run(p, cfg, "2008-12-04", 252).scores, p), panel, "2010-06-30")
    if inputs == "split":  # its encoders need ten markets with five years of data, so check that some exist
        s, tables = M.load_inputs(panel, cfg)
        assert tables[cfg.branches[0].table].fit.sum() > M.MIN_LABELS


def test_scores_cover_gold_and_are_standardised():
    panel = synthetic_panel(8, end="2010-12-31", seed=6)
    res = _run(panel, _config(encoder="raw"), "2008-12-04", 252)
    days = panel.series("GOLD").loc["2008-12-04":].index
    s = res.scores["GOLD"].reindex(days)
    assert s.notna().all() and s.abs().max() <= 3
    assert [i["refit"] for i in res.info][0] == "2008-12-04"


def test_peers_leave_out_the_market_itself_and_respect_closing_times():
    panel = synthetic_panel(8, end="2004-12-31", seed=7)
    s, inputs = M.load_inputs(panel, _config("chart+peers"))
    world, joined = inputs["world"], inputs["chart+peers"]
    i = s.assets.index("A05")  # equity; its only peer is A01
    row = np.flatnonzero(s.asset == i)[600]
    peer = world.X[s.day[row], world.names.index(("A01", "r63"))]
    assert joined.X[row, joined.names.index("peers_r63")] == pytest.approx(float(np.clip(peer, -6, 6)), abs=1e-5)
    late = next(a for a in panel.assets if not panel.meta.at[a, "same_close"])
    own = panel.series(late)
    lp = np.log(own)
    r21 = (lp - lp.shift(21)) / (M.ewma_vol(lp.diff()) * np.sqrt(21))
    day = own.index[700]
    j = world.names.index((late, "r21"))
    k = panel.close.index.get_loc(day)
    known = r21.loc[r21.index + pd.offsets.BDay(1) <= day].iloc[-1]
    assert world.X[k, j] == pytest.approx(known, abs=1e-5)  # not today's close, which settles later
