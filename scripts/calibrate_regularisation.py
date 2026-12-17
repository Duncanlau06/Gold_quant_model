"""Choose regularisation strengths on SYNTHETIC data only.

Criterion: with no signal, out-of-sample log loss must be no worse than always
predicting the base rate (log-loss skill ~ 0), and a weak planted signal must still
be found. Real market data is never used here, so the choice cannot overfit it.

    python scripts/calibrate_regularisation.py
"""
from __future__ import annotations

import itertools
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from gold_quant.config import Config  # noqa: E402
from gold_quant.evaluation import classification_report  # noqa: E402
from gold_quant.pipeline import run_experiment  # noqa: E402
from gold_quant.synthetic import synthetic_dataset  # noqa: E402

SETTINGS = {
    "weak (l2=100, 300 trees)": {
        "logit": {"l2": 100.0},
        "xgb": dict(n_estimators=300, learning_rate=0.03, min_child_weight=25, reg_lambda=5.0),
    },
    "medium (l2=1000, 150 trees)": {
        "logit": {"l2": 1000.0},
        "xgb": dict(n_estimators=150, learning_rate=0.02, min_child_weight=50, reg_lambda=10.0),
    },
    "strong (l2=3000, 100 trees)": {
        "logit": {"l2": 3000.0},
        "xgb": dict(n_estimators=100, learning_rate=0.02, min_child_weight=100, reg_lambda=20.0),
    },
}


def main() -> None:
    rows = []
    for signal, seed in itertools.product((0.0, 0.3), (1, 2, 3)):
        ds = synthetic_dataset(signal=signal, seed=seed)
        for name, params in SETTINGS.items():
            res = run_experiment(ds, Config(refit_every=63), model_params=params)
            for m in ("logit", "xgb"):
                r = classification_report(res.probs[m], res.labels["label"], res.labels["fwd_excess"], res.base_rate)
                rows.append({"signal": signal, "seed": seed, "setting": name, "model": m,
                             "auc": r["auc"], "log_loss_skill": r["log_loss_skill"]})
    df = pd.DataFrame(rows)
    print(df.groupby(["signal", "model", "setting"])[["auc", "log_loss_skill"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
