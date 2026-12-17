import numpy as np
import pandas as pd

from gold_quant.r3_dist import half_kelly, pinball, tail_target, walk_forward_quantiles


def test_pinball_minimised_at_true_quantile():
    rng = np.random.default_rng(0)
    y = rng.normal(size=20000)
    grid = np.linspace(-2, 2, 81)
    best = grid[np.argmin([pinball(y, g, 0.1).mean() for g in grid])]
    assert abs(best - np.quantile(y, 0.1)) < 0.06


def test_walk_forward_quantiles_no_lookahead_and_sorted():
    rng = np.random.default_rng(1)
    n, h = 600, 10
    idx = pd.bdate_range("2010-01-01", periods=n)
    X = pd.DataFrame(rng.normal(size=(n, 3)), index=idx, columns=list("abc"))
    y = pd.Series(rng.normal(size=n) * (1 + X["a"].abs()), index=idx)
    full = walk_forward_quantiles(X, y, horizon=h, min_train=300, refit_every=21)
    # Changing targets that are not yet realised at a decision day must not change its forecast.
    k = 400
    y2 = y.copy()
    y2.iloc[k - h:] = 99.0
    cut = walk_forward_quantiles(X, y2, horizon=h, min_train=300, refit_every=21)
    first_test = 300 + h + 1 - 1  # first decision day
    fold_start = first_test + ((k - first_test) // 21) * 21
    for m in full:
        a, b = full[m].iloc[:fold_start + 1].dropna(), cut[m].iloc[:fold_start + 1].dropna()
        pd.testing.assert_frame_equal(a, b)
        v = full[m].dropna().to_numpy()
        assert (np.diff(v, axis=1) >= 0).all()


def test_sizing_rules_bounds():
    qf = pd.DataFrame({0.1: [-0.10, -0.02, -0.05], 0.5: [0.01, -0.01, 0.003], 0.9: [0.1, 0.02, 0.05]})
    w1, w2 = half_kelly(qf), tail_target(qf, 10)
    assert ((w1 >= 0) & (w1 <= 1)).all() and w1.iloc[1] == 0
    assert ((w2 >= 0) & (w2 <= 1)).all() and w2.iloc[1] == 1 and w2.iloc[0] < 0.5
