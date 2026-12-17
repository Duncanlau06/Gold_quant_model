"""Purged walk-forward splits.

The label of sample s is only known at the close of day s + horizon. A model refitted
at the close of day k may therefore train on samples s <= k - horizon (minus an
optional embargo), never on samples whose outcome lies in the future. The original
notebook's rolling loop trained on rows right up to the prediction day, so its last
training labels overlapped the days being predicted.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Fold:
    refit: int  # position of the decision day; the model only uses information up to its close
    train: np.ndarray  # positions of training samples (all labels realised by `refit`)
    test: np.ndarray  # positions predicted with this model


def purged_walk_forward(
    n: int,
    horizon: int,
    min_train: int,
    refit_every: int,
    max_train: int | None = None,
    embargo: int = 0,
) -> list[Fold]:
    if min(horizon, min_train, refit_every) < 1 or embargo < 0:
        raise ValueError("horizon, min_train and refit_every must be positive; embargo >= 0")
    gap = horizon + embargo
    folds = []
    k = min_train + gap - 1  # first decision day with `min_train` usable samples
    while k < n:
        train_end = k - gap + 1  # exclusive
        train_start = 0 if max_train is None else max(0, train_end - max_train)
        test = np.arange(k, min(k + refit_every, n))
        folds.append(Fold(k, np.arange(train_start, train_end), test))
        k += refit_every
    return folds
