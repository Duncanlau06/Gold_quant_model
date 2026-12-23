"""Round 4, sparse-encoder family (agent opus_sparse): development, registration, test.

    python scripts/r4_sparse.py dev NAME...     walk-forward inside the development period
    python scripts/r4_sparse.py compare A B...  paired differences of development runs
    python scripts/r4_sparse.py encoders        how well encoders describe the next year (no labels)

Not written yet: register, test, latents (see reports/round4/handoff/opus_sparse.md).

Development runs are stored under data/r4/sparse/ and every run adds a line to
data/r4/sparse/dev_log.jsonl, so that the number of variants tried can be counted.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gold_quant.r4 import harness as H
from gold_quant.r4 import models_sparse as M
from gold_quant.r4.core import DEV_END, forward_targets, refit_schedule
from gold_quant.r4.ensemble import trend_score
from gold_quant.r4.panel import load_panel

AGENT = "opus_sparse"
CACHE = H.ROOT / "data" / "r4" / "sparse"
DEV_START = pd.Timestamp("1990-01-02")

B = M.Branch
VARIANTS: dict[str, M.Config] = {
    "raw": M.Config((B(encoder="raw"),)),
    "pca8": M.Config((B(encoder="pca", n=8),)),
    "pca24": M.Config((B(encoder="pca", n=24),)),
    "sae128k8": M.Config((B(encoder="sae", steps=3000),), seeds=3),
    "random128k8": M.Config((B(encoder="random"),), seeds=3),
    "exemplar128k8": M.Config((B(encoder="exemplar"),), seeds=3),
    "raw+peers": M.Config((B("chart+peers", "raw"),)),
    "sae+peers": M.Config((B("chart+peers", "sae", steps=3000),), seeds=3),
    "raw+peers,groups": M.Config((B("chart+peers", "raw", pooling=0.7),)),
    "world raw": M.Config((B("world", "raw", pooling=0.0),)),
    "world pca8": M.Config((B("world", "pca", n=8, pooling=0.0),)),
    "world random": M.Config((B("world", "random", n=64, k=8, pooling=0.0),), seeds=3),
    "world sae": M.Config((B("world", "sae", n=64, k=8, steps=2000, pooling=0.0),), seeds=3),
    "themes raw": M.Config((B("themes", "raw", pooling=0.0),)),
    "themes pca8": M.Config((B("themes", "pca", n=8, pooling=0.0),)),
    "themes random": M.Config((B("themes", "random", n=64, k=8, pooling=0.0),), seeds=3),
    "themes sae": M.Config((B("themes", "sae", n=64, k=8, steps=1000, pooling=0.0),), seeds=3),
    "split sae": M.Config((B("split", "sae", n=64, k=8, steps=1000),), seeds=3),
    "split pca8": M.Config((B("split", "pca", n=8),)),
    "split random": M.Config((B("split", "random", n=64, k=8),), seeds=3),
    "split raw": M.Config((B("split", "raw"),)),
    "both raw": M.Config((B(encoder="raw"), B("world", "raw", pooling=0.0))),
    "both pca8": M.Config((B(encoder="pca", n=8), B("world", "pca", n=8, pooling=0.0))),
    "both random": M.Config((B(encoder="random"), B("world", "random", n=64, k=8, pooling=0.0)), seeds=3),
    "both sae": M.Config((B(encoder="sae", steps=3000), B("world", "sae", n=64, k=8, steps=2000, pooling=0.0)), seeds=3),
}


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------- development
def dev_splits(panel):
    """Yearly refits on the S&P 500's trading days, all inside the development period."""
    days = panel.series("SPX").loc[:DEV_END].index
    return refit_schedule(days, DEV_START, every=252)


def dev_eval(scores: pd.DataFrame, panel) -> dict:
    return H.evaluate_panel(scores, panel, M.HORIZON, start=DEV_START, end=DEV_END)


def run_dev(name: str, panel, data=None) -> dict:
    cfg = VARIANTS[name]
    t0 = time.time()
    res = M.walk_forward(panel, cfg, dev_splits(panel), data=data, cache=CACHE / "enc")
    out = CACHE / "dev"
    out.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({"config": cfg, "scores": res.scores, "raw": res.raw, "info": res.info}, out / f"{name}.pkl")
    r = dev_eval(res.scores, panel)
    row = {"name": name, "config": asdict(cfg), "seconds": round(time.time() - t0), "mean_ic": r["mean_ic"], "ic_ci": r["ic_ci"],
           "timing_sharpe": r["timing_sharpe"], "sharpe_ci": r["sharpe_ci"], "share_positive": r["share_positive_ic"],
           "by_class": r["by_asset"].assign(ic=lambda d: d["ic"].astype(float)).groupby("cls")["ic"].mean().round(4).to_dict(),
           "cv_r2": float(np.mean([i["cv_r2"] for i in res.info])), "lambda": [i["lambda"] for i in res.info]}
    with open(CACHE / "dev_log.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    log(f"{name:14s} {row['seconds']:5d}s  IC {r['mean_ic']:+.4f} [{r['ic_ci'][0]:+.4f}, {r['ic_ci'][1]:+.4f}]  "
        f"Sharpe {r['timing_sharpe']:.2f} [{r['sharpe_ci'][0]:.2f}, {r['sharpe_ci'][1]:.2f}]  cv_r2 {row['cv_r2']:.4f}  {row['by_class']}")
    return row


def paired(a: pd.DataFrame, b: pd.DataFrame, panel, n_boot: int = 2000, seed: int = 0) -> dict:
    """Difference in mean IC and timing Sharpe between two development runs on identical
    rows, with the harness's definitions and block bootstrap. Refuses the test period."""
    start, end = DEV_START, DEV_END
    ic, pnl = {}, {}
    for m in a.columns.intersection(b.columns):
        if bool(panel.meta.at[m, "precious"]):
            continue
        close = panel.series(m).loc[:end]
        t = forward_targets(close, M.HORIZON, skip=1)
        d = pd.concat({"a": a[m], "b": b[m], "y": t["y"]}, axis=1, sort=True).loc[start:end].dropna()
        if len(d) < 252:
            continue
        z = d.rank().apply(lambda c: (c - c.mean()) / c.std())
        ic[m] = (z["a"] - z["b"]) * z["y"]
        one = (np.log(close).diff().shift(-2) / t["vol"]).reindex(d.index)
        pnl[m, "a"], pnl[m, "b"] = d["a"].clip(-2, 2) * one, d["b"].clip(-2, 2) * one
    c = pd.DataFrame(ic).sort_index()
    total, count = c.sum(axis=1).to_numpy(), c.notna().sum(axis=1).to_numpy()
    book = pd.DataFrame(pnl).sort_index().T.groupby(level=1).mean().T.dropna()
    x, y = book["a"].to_numpy(), book["b"].to_numpy()
    rng = np.random.default_rng(seed)
    di, ds = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        j = H.stationary_indices(len(total), 21, rng)
        di[i] = total[j].sum() / count[j].sum()
        j = H.stationary_indices(len(x), 21, rng)
        ds[i] = H._sr(x[j]) - H._sr(y[j])
    q = lambda v: [round(float(np.percentile(v, p)), 4) for p in (2.5, 97.5)]  # noqa: E731
    return {"d_ic": float(total.sum() / count.sum()), "d_ic_ci": q(di), "p_ic": float((di <= 0).mean()),
            "d_sharpe": H._sr(x) - H._sr(y), "d_sharpe_ci": q(ds), "p_sharpe": float((ds <= 0).mean()), "markets": len(ic)}


def load_dev(name: str, panel) -> pd.DataFrame:
    if name == "trend":
        return pd.DataFrame({m: trend_score(panel.series(m)) for m in panel.assets if panel.meta.at[m, "cls"] != "vol"})
    return pd.read_pickle(CACHE / "dev" / f"{name}.pkl")["scores"]


def compare(names: list[str], panel) -> None:
    first = load_dev(names[0], panel)
    for other in names[1:]:
        b = load_dev(other, panel)
        r = paired(first, b, panel)
        log(f"{names[0]} - {other}: IC {r['d_ic']:+.4f} {r['d_ic_ci']} p={r['p_ic']:.3f}; "
            f"Sharpe {r['d_sharpe']:+.2f} {r['d_sharpe_ci']} p={r['p_sharpe']:.3f} ({r['markets']} markets)")


def encoders(panel, day: str = "2004-01-02") -> None:
    """Size and training length of the encoders, judged without any label: share of the
    variance explained in the training rows and in the year after ``day``, and agreement of
    two seeds. Encoder B is shown per horizon (1 week, 1, 3 and 12 months)."""
    from gold_quant.r4 import sparse as S

    d0 = np.datetime64(day, "ns")
    limit, d1 = d0 - np.timedelta64(1, "D"), d0 + np.timedelta64(365, "D")
    s, inputs = M.load_inputs(panel, M.Config((B("themes"),)))
    for inp, grid in (("chart", [(128, 8, 1000), (128, 8, 1500), (128, 8, 3000), (64, 4, 1500), (256, 8, 1500), (128, 16, 1500)]),
                      ("themes", [(32, 5, 1000), (64, 5, 1000), (64, 8, 1000), (64, 8, 3000), (128, 8, 1000)])):
        table = inputs[B(inp).table]
        new = np.flatnonzero((table.date >= d0) & (table.date < d1) & table.fit)
        q = M._prepare(B(inp), table, s, panel, limit, new)
        for br in [B(inp, "pca", n=n) for n in (4, 8, 16)] + [B(inp, "sae", n=n, k=k, steps=t) for n, k, t in grid]:
            encs = [M.fit_encoder(br, q.X[q.rows], q.w, seed, CACHE / "enc") for seed in range(2 if br.seeded else 1)]
            if isinstance(encs[0], S.SharedViews):
                rows, nxt = encs[0].split(q.X[q.rows], (0, 1, 2, 3)), encs[0].split(q.X[new], (0, 1, 2, 3))
                encs, w = [e.enc for e in encs], q.w
            else:
                rows, nxt, w = [q.X[q.rows]], [q.X[new]], q.w
            fit = [[round(S.explained_variance(encs[0], x, v), 2) for x in xs] for xs, v in ((rows, w), (nxt, None))]
            pair = S.dictionary_overlap(encs[0].directions, encs[1].directions) if len(encs) > 1 else {}
            log(f"{inp:7s} {br.encoder} {br.n} k{br.k} {br.steps} training {fit[0]} next year {fit[1]}", {k: round(v, 2) for k, v in pair.items()})


def main(argv: list[str]) -> None:
    what, args = argv[0], argv[1:]
    panel = load_panel()
    if what == "dev":
        cfgs = [VARIANTS[n] for n in args]
        data = M.load_inputs(panel, M.Config(tuple(b for c in cfgs for b in c.branches), seeds=cfgs[0].seeds), cache=CACHE / "enc")
        for name in args:
            run_dev(name, panel, data)
    elif what == "compare":
        compare(args, panel)
    elif what == "encoders":
        encoders(panel, *args)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
