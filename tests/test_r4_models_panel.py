"""Round-4 panel model: no look-ahead, finds a planted signal, finds nothing in noise."""
import numpy as np
import pandas as pd
import pytest

from gold_quant.r4 import harness as H
from gold_quant.r4 import models_panel as M
from gold_quant.r4.core import check_prefix_invariance, refit_schedule, synthetic_panel

FAST = M.variant(M.Config(), bags=1, trees=20, every=522)


@pytest.fixture(scope="module")
def trending():
    return synthetic_panel(12, seed=1, momentum=0.08)


@pytest.fixture(scope="module")
def data(trending):
    return M.build_data(trending)


@pytest.fixture(scope="module")
def noise():
    p = synthetic_panel(12, seed=2)
    return p, M.build_data(p)


def _skill(scores, panel):
    return H.evaluate_panel(scores, panel, 21, end="2014-12-31", synthetic=True)


def test_no_look_ahead(trending):
    """The cut is chosen to hurt: eleven days after a refit, when some labels of the training
    window are not realised yet, and while one market has less than a year of history."""
    p = type(trending)(trending.close.copy(), trending.meta.copy())
    p.close.loc[:"2010-04-30", "A05"] = np.nan

    def run(panel):
        scores = M.walk_forward(M.build_data(panel), FAST, "2008-12-04", models=("average",))["average"]
        return M.when_known(scores, panel)

    cut = pd.Timestamp("2010-12-17")
    refit = [s.refit for s in refit_schedule(p.close.index, "2008-12-04", FAST.every) if s.refit <= cut][-1]
    assert (cut - refit).days < 21 and 63 < p.close["A05"].loc[:cut].notna().sum() < 252
    check_prefix_invariance(run, p, cut)


def test_planted_momentum_is_found(trending, data):
    s = M.walk_forward(data, FAST)
    for name in ("linear", "trees", "average"):
        r = _skill(s[name], trending)
        assert r["ic_ci"][0] > 0.02 and r["timing_sharpe"] > 0.5, name
    assert s["average"]["GOLD"].notna().sum() > 1500 and s["average"].abs().max().max() <= 3


def test_noise_shows_no_skill(noise):
    p, d = noise
    r = _skill(M.walk_forward(d, FAST, models=("average",))["average"], p)
    assert r["ic_ci"][0] < 0 < r["ic_ci"][1] and abs(r["mean_ic"]) < 0.06


def test_prior_can_be_overruled():
    """Where past winners lose, the data must move the model away from its momentum prior."""
    d = M.build_data(synthetic_panel(12, seed=3, momentum=-0.10))
    rows = M.training_rows(d, pd.Timestamp("2014-12-01"), FAST)
    lin = M.fit_linear(d, rows, M.make_clusters(d, rows, pd.Timestamp("2014-12-01"), FAST), FAST)
    assert lin.formula[2] < 0
    assert np.corrcoef(lin.predict(d, rows), d.trend[rows])[0, 1] < 0


def test_without_evidence_the_model_is_the_formula(data):
    tight = M.variant(FAST, learn=False, tau=1e-9, tau_group=1e-9, anchor_sd=1e-9)
    s = M.walk_forward(data, tight, models=("momentum", "linear"))
    pd.testing.assert_frame_equal(s["momentum"], s["linear"], atol=1e-5)


def test_class_average_uses_only_public_closes(trending):
    p = type(trending)(trending.close.copy(), trending.meta.copy())
    p.meta.loc["A04", "same_close"] = False  # settles late; GOLD and A08 of the same class do not
    d = M.build_data(p)
    day = pd.Timestamp("2009-06-10")
    own = {a: M.asset_features(p.series(a))["z21"] for a in ("GOLD", "A04", "A08")}
    want = np.mean([own["GOLD"].loc[:day].iloc[-1], own["A04"].loc[: day - pd.offsets.BDay(1)].iloc[-1], own["A08"].loc[:day].iloc[-1]])
    i = np.flatnonzero((d.asset == d.assets.index("GOLD")) & (pd.DatetimeIndex(d.day) == day))[0]
    assert d.X[i, M.FEATURES.index("c_z21")] == pytest.approx(want, abs=1e-5)


def test_error_model_algebra():
    """Whitening and the boosting gradient are both the inverse of the assumed covariance."""
    idx = np.array([0, 0, 0, 1, 2, 2])
    n, rho = np.array([3.0, 1.0, 2.0]), np.array([0.5, 0.5, 0.2])
    cl = M.Clusters(idx, n, rho, np.array([1.0, 0.7, 0.4]), np.zeros(6, int), True, np.ones(3))
    omega = np.zeros((6, 6))
    for k in range(3):
        i = np.flatnonzero(idx == k)
        omega[np.ix_(i, i)] = (rho[k] + (1 - rho[k]) * np.eye(len(i))) / cl.v[k]
    inverse = np.linalg.inv(omega)
    x = np.random.default_rng(0).normal(size=(6, 2))
    z, _ = cl.whiten(x)
    np.testing.assert_allclose(z.T @ z, x.T @ inverse @ x)
    fobj, _ = cl.loss(np.zeros(6), balance=0.0)
    grad, hess = fobj(x[:, 0], None)
    np.testing.assert_allclose(grad, inverse @ x[:, 0])
    np.testing.assert_allclose(hess, np.diag(inverse))


def test_gradient_of_the_marginal_likelihood():
    rng = np.random.default_rng(0)
    G, b = [], []
    for _ in range(2):
        x = rng.normal(size=(200, 3))
        G.append(x.T @ x)
        b.append(x.T @ (x @ [0.1, 0.0, -0.2] + rng.normal(size=200)))
    post = M._Posterior(G, b, np.array([0.05, 0.0, 0.0]))
    sd = np.full(9, 0.1)
    _, base, grad = post.solve(sd[:3], sd[3:], gradient=True)
    for j in (0, 4, 8):
        up = sd.copy()
        up[j] *= np.exp(1e-5)
        assert (post.solve(up[:3], up[3:])[1] - base) / 1e-5 == pytest.approx(grad[j], abs=1e-3)


def test_pegs_and_holes_are_not_trained_on():
    idx = pd.bdate_range("2000-01-03", periods=900)
    px = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 900))), index=idx)
    px.iloc[400:480:2] = px.iloc[399:479:2].to_numpy()  # every other day unchanged
    f = M.asset_features(px)
    assert not f["ok"].iloc[470] and f["ok"].iloc[390] and f["ok"].iloc[600]
    holed = M.asset_features(px.drop(px.index[600:660]))
    assert not holed["ok"].iloc[605] and holed["ok"].iloc[700]
