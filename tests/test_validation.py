"""Purged walk-forward splits never train on labels that are still in the future."""
import numpy as np
import pytest

from gold_quant.validation import purged_walk_forward


@pytest.mark.parametrize("max_train", [None, 1260])
@pytest.mark.parametrize("embargo", [0, 1, 5])
def test_purged_walk_forward(max_train, embargo):
    n, h = 3000, 10
    folds = purged_walk_forward(n, horizon=h, min_train=756, refit_every=21, max_train=max_train, embargo=embargo)
    assert folds, "expected at least one fold"
    covered = np.concatenate([f.test for f in folds])
    assert np.array_equal(covered, np.arange(folds[0].refit, n))  # contiguous, no overlap
    for f in folds:
        # a training label covers days s+1..s+h, all realised by the decision day
        assert f.train.max() + h + embargo <= f.refit
        assert f.test.min() == f.refit
        assert len(f.train) >= 756
        if max_train is not None:
            assert len(f.train) <= max_train
    assert len(folds[0].train) == 756


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        purged_walk_forward(100, horizon=0, min_train=10, refit_every=5)
