"""Round 4, sparse-encoder family: development, registration, test.

    python scripts/r4_sparse.py dev NAME...       walk-forward inside the development period
    python scripts/r4_sparse.py compare A B...    paired differences of development runs
    python scripts/r4_sparse.py final-dev         the final configurations in development, old and new measure
    python scripts/r4_sparse.py encoders          how well encoders describe the next year (no labels)
    python scripts/r4_sparse.py collect           all runs and diagnostics from the stored files into the JSON report
    python scripts/r4_sparse.py register          write down the final configurations, before any test result
    python scripts/r4_sparse.py scores [NAME...]  their scores for the test period, stored without a look at returns
    python scripts/r4_sparse.py check             scores up to June 2015 from data that ends there: must be identical
    python scripts/r4_sparse.py evaluate          the one look per configuration, through the harness
    python scripts/r4_sparse.py latents           what the last encoders respond to

Development runs are stored under data/r4/sparse/ and every run adds a line to
data/r4/sparse/dev_log.jsonl, so that the number of variants tried can be counted.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gold_quant.r4 import harness as H
from gold_quant.r4 import models_sparse as M
from gold_quant.r4.core import AS_OF, DEV_END, TEST_START, check_prefix_invariance, forward_targets, refit_schedule
from gold_quant.r4.ensemble import trend_score
from gold_quant.r4.panel import load_panel

AGENT = "opus_sparse"
CACHE = H.ROOT / "data" / "r4" / "sparse"
FINAL = H.ROOT / "reports" / "cache" / "r4" / "sparse"  # full results of the registered configurations
PANEL_SCORES = H.ROOT / "reports" / "cache" / "r4" / "panel_scores"
REPORT = H.REPORTS / "r4_sparse.json"
DEV_START = pd.Timestamp("1990-01-02")

B = M.Branch


def both(encoder: str, b_inputs: str, seeds: int = 5) -> M.Config:
    """Chart branch with one head for all markets, plus encoder B. ``pca`` uses as many
    components as the sparse encoders have active latents."""
    n = {"chart": 128, "b": 64} if encoder != "pca" else {"chart": 8, "b": 8}
    return M.Config((B("chart", encoder, n=n["chart"], steps=1500),
                     B(b_inputs, encoder, n=n["b"], steps=1000, pooling=0.0 if b_inputs == "themes" else 1.0)), seeds=seeds)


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
    **{f"chart+{b} {e}": both(e, b) for b in ("themes", "split") for e in ("sae", "pca", "random")},
    "chart sae": M.Config((B("chart", "sae", n=128, steps=1500),), seeds=5),
    "both raw": M.Config((B(encoder="raw"), B("world", "raw", pooling=0.0))),
    "both pca8": M.Config((B(encoder="pca", n=8), B("world", "pca", n=8, pooling=0.0))),
    "both random": M.Config((B(encoder="random"), B("world", "random", n=64, k=8, pooling=0.0)), seeds=3),
    "both sae": M.Config((B(encoder="sae", steps=3000), B("world", "sae", n=64, k=8, steps=2000, pooling=0.0)), seeds=3),
}


# name -> (role, configuration, hypothesis, success criterion); one look each
REGISTERED = {
    "chart_themes_sparse": (
        "primary", VARIANTS["chart+themes sae"],
        "Sparse features of a market's own chart (one head for 117 markets) plus sparse cross-market themes (one head for precious metals "
        "and miners) time gold better than the neutral position, and time other markets as well.",
        "Panel: 98.75% intervals of mean IC and timing Sharpe both above zero. Gold: Sharpe above neutral, p < 0.05."),
    "chart_themes_dense": (
        "secondary", VARIANTS["chart+themes pca"],
        "Dense counterpart: 8 principal components per encoder instead of 8 active latents, same rows, labels and head. Expected to do "
        "as well as the primary (development: sparse minus dense IC -0.004 [-0.015, +0.007]).",
        "Sparsity helps if the primary has the higher IC and Sharpe ratio, on gold and on the panel."),
    "chart_themes_untrained": (
        "secondary", VARIANTS["chart+themes random"],
        "The same sparse encoders before training (random directions, same TopK rule) do as well: the inputs and the pooled head matter, "
        "the learned directions do not (development: -0.005 [-0.015, +0.005]).",
        "Learned directions help if the primary has the higher IC and Sharpe ratio, on gold and on the panel."),
    "chart_sparse": (
        "secondary", VARIANTS["chart sae"],
        "The chart encoder alone: the themes branch adds information that a market's own chart does not have (development: +0.011 "
        "[-0.007, +0.027]).",
        "Themes help if the primary has the higher IC and Sharpe ratio, on gold and on the panel."),
}


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------- development
def dev_splits(panel):
    """Yearly refits on the S&P 500's trading days, all inside the development period."""
    days = panel.series("SPX").loc[:DEV_END].index
    return refit_schedule(days, DEV_START, every=252)


def _round(x, digits: int = 4):
    if isinstance(x, dict):
        return {str(k): _round(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, digits) for v in x]
    return round(float(x), digits) if isinstance(x, (float, np.floating)) else x


def save_report(report: dict) -> None:
    REPORT.write_text(json.dumps(_round(report), indent=1, default=float))


def dev_eval(scores: pd.DataFrame, panel, version: int = 1) -> dict:
    """``version`` 1 is the measure all development runs were compared on; the harness
    replaced it by version 2 (excess returns, 80 markets) on 23 December 2026."""
    return H.evaluate_panel(scores, panel, M.HORIZON, start=DEV_START, end=DEV_END, version=version)


def run_dev(name: str, panel, data=None) -> dict:
    cfg = VARIANTS[name]
    t0 = time.time()
    res = M.walk_forward(panel, cfg, dev_splits(panel), data=data, cache=CACHE / "enc")
    out = CACHE / "dev"
    out.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({"config": cfg, "scores": res.scores, "raw": res.raw, "info": res.info}, out / f"{name}.pkl")
    r = dev_eval(res.scores, panel)
    row = {"name": name, "measure": 1, "config": asdict(cfg), "seconds": round(time.time() - t0), "mean_ic": r["mean_ic"], "ic_ci": r["ic_ci"],
           "timing_sharpe": r["timing_sharpe"], "sharpe_ci": r["sharpe_ci"], "share_positive": r["share_positive_ic"],
           "by_class": r["by_asset"].assign(ic=lambda d: d["ic"].astype(float)).groupby("cls")["ic"].mean().round(4).to_dict(),
           "cv_r2": float(np.mean([i["cv_r2"] for i in res.info])), "lambda": [i["lambda"] for i in res.info]}
    with open(CACHE / "dev_log.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    log(f"{name:14s} {row['seconds']:5d}s  IC {r['mean_ic']:+.4f} [{r['ic_ci'][0]:+.4f}, {r['ic_ci'][1]:+.4f}]  "
        f"Sharpe {r['timing_sharpe']:.2f} [{r['sharpe_ci'][0]:.2f}, {r['sharpe_ci'][1]:.2f}]  cv_r2 {row['cv_r2']:.4f}  {row['by_class']}")
    return row


def paired(a: pd.DataFrame, b: pd.DataFrame, panel, version: int = 1, n_boot: int = 2000, seed: int = 0) -> dict:
    """Difference in mean IC and timing Sharpe between two development runs on identical
    rows, with the harness's definitions and block bootstrap. Never sees the test period."""
    start, end = DEV_START, DEV_END
    ic, pnl = {}, {}
    markets = H.skill_markets(panel) if version != 1 else [m for m in panel.assets if not panel.meta.at[m, "precious"] and panel.meta.at[m, "cls"] != "vol"]
    for m in a.columns.intersection(b.columns).intersection(markets):
        close = panel.series(m).loc[:end]
        cash = None
        if version != 1 and bool(panel.meta.at[m, "funded"]):
            rf = H.cash_returns()
            cash = rf.reindex(rf.index.union(close.index)).ffill().reindex(close.index).fillna(0.0)
        t = forward_targets(close, M.HORIZON, cash, skip=1)
        d = pd.concat({"a": a[m], "b": b[m], "y": t["y"]}, axis=1, sort=True).loc[start:end].dropna()
        if len(d) < 252:
            continue
        z = d.rank().apply(lambda c: (c - c.mean()) / c.std())
        ic[m] = (z["a"] - z["b"]) * z["y"]
        daily = np.log(close).diff() if cash is None else np.log(close).diff() - np.log1p(cash)
        one = (daily.shift(-2) / t["vol"]).reindex(d.index)
        pnl[m, "a"], pnl[m, "b"] = d["a"].clip(-2, 2) * one, d["b"].clip(-2, 2) * one
    c = pd.DataFrame(ic).sort_index()
    total, count = c.sum(axis=1).to_numpy(), c.notna().sum(axis=1).to_numpy()
    book = pd.DataFrame(pnl).sort_index().T.groupby(level=1).mean().T.dropna()
    x, y = book["a"].to_numpy(), book["b"].to_numpy()
    rng = np.random.default_rng(seed)
    di, ds = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        j = H.stationary_indices(len(total), 21 if version == 1 else 63, rng)
        di[i] = total[j].sum() / count[j].sum()
        j = H.stationary_indices(len(x), 21, rng)
        ds[i] = H._sr(x[j]) - H._sr(y[j])
    q = lambda v: [round(float(np.percentile(v, p)), 4) for p in (2.5, 97.5)]  # noqa: E731
    return {"d_ic": float(total.sum() / count.sum()), "d_ic_ci": q(di), "p_ic": float((di <= 0).mean()),
            "d_sharpe": H._sr(x) - H._sr(y), "d_sharpe_ci": q(ds), "p_sharpe": float((ds <= 0).mean()), "markets": len(ic)}


def describe_pair(a: str, b: str, r: dict) -> str:
    return (f"{a} - {b}: IC {r['d_ic']:+.4f} {r['d_ic_ci']} p={r['p_ic']:.3f}; "
            f"Sharpe {r['d_sharpe']:+.2f} {r['d_sharpe_ci']} p={r['p_sharpe']:.3f} ({r['markets']} markets)")


def load_dev(name: str, panel) -> pd.DataFrame:
    if name == "trend":
        return pd.DataFrame({m: trend_score(panel.series(m)) for m in panel.assets if panel.meta.at[m, "cls"] != "vol"})
    return pd.read_pickle(CACHE / "dev" / f"{name}.pkl")["scores"]


def final_dev(panel) -> None:
    """The final configurations and the bar on both measures, from the stored runs."""
    names = ["chart+themes sae", "chart+themes pca", "chart+themes random", "chart sae"]
    runs = {n: load_dev(n, panel) for n in names}
    trend = load_dev("trend", panel)
    runs["trend formula"] = trend
    runs["trend formula, centred"] = trend.apply(lambda c: (c - c.expanding(252).mean()) / c.expanding(252).std())
    out = {"scores": {}, "paired": {}}
    for v in (1, 2):
        for n, x in runs.items():
            r = dev_eval(x, panel, v)
            keep = {k: r[k] for k in ("n_assets", "mean_ic", "ic_ci", "timing_sharpe", "sharpe_ci", "share_positive_ic")}
            by = r["by_asset"].assign(ic=lambda d: d["ic"].astype(float)).groupby("cls")["ic"].mean().round(4).to_dict()
            out["scores"].setdefault(n, {})[f"measure {v}"] = keep | {"by_class": by}
            log(f"v{v} {n:24s} {H.describe_panel(r)}")
        for x, y in [(names[0], n) for n in names[1:]] + [(n, "trend formula, centred") for n in names]:
            r = paired(runs[x], runs[y], panel, v)
            out["paired"].setdefault(f"{x} - {y}", {})[f"measure {v}"] = r
            log(f"v{v} {describe_pair(x, y, r)}")
    report = json.loads(REPORT.read_text())
    report["final_configurations_in_development"] = out
    save_report(report)


def compare(names: list[str], panel) -> None:
    first = load_dev(names[0], panel)
    for other in names[1:]:
        b = load_dev(other, panel)
        log(describe_pair(names[0], other, paired(first, b, panel)))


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


# ------------------------------------------------- registered configurations
def test_splits(panel):
    """Yearly refits on gold's trading days from the first test day."""
    return refit_schedule(panel.series("GOLD").index, TEST_START, every=252)


def register() -> None:
    for name, (role, cfg, hypothesis, success) in REGISTERED.items():
        H.register(AGENT, name, M.HORIZON, asdict(cfg), hypothesis, success, role)
        log(f"registered {name} ({role})")


def compute_scores(names: list[str], panel) -> None:
    """Scores for every market from December 2008 on. No return is looked at here."""
    data = M.load_inputs(panel, M.Config(tuple(b for n in names for b in REGISTERED[n][1].branches), seeds=REGISTERED[names[0]][1].seeds), CACHE / "enc")
    FINAL.mkdir(parents=True, exist_ok=True)
    PANEL_SCORES.mkdir(parents=True, exist_ok=True)
    for name in names:
        role, cfg, *_ = REGISTERED[name]
        t0 = time.time()
        res = M.walk_forward(panel, cfg, test_splits(panel), data=data, cache=CACHE / "enc", log=lambda x: log(f"{name}: {x}"))
        gold = res.scores["GOLD"].dropna()
        meta = {"role": role, "horizon": M.HORIZON, "config": asdict(cfg), "refits": [i["refit"] for i in res.info if i["branch"] == 0]}
        H.save_score(gold, AGENT, name, meta)
        res.scores.to_pickle(PANEL_SCORES / f"{AGENT}__{name}.pkl")
        pd.to_pickle({"config": cfg, "scores": res.scores, "raw": res.raw, "info": res.info}, FINAL / f"{name}.pkl")
        log(f"{name}: {len(gold)} gold days from {gold.index[0].date()} to {gold.index[-1].date()}, {res.scores.shape[1]} markets, {time.time() - t0:.0f}s")


def by_public_date(scores: pd.DataFrame, panel) -> pd.DataFrame:
    """Date each score by the day its inputs were public. A market that settles after 16:00
    is known on the next business day, which is where ``Panel.truncate`` cuts it."""
    out = {}
    for m in scores:
        v = scores[m].dropna()
        out[m] = pd.Series(v.to_numpy(), index=pd.DatetimeIndex(panel.available(m).reindex(v.index)))
    return pd.DataFrame({k: v for k, v in out.items() if len(v)})


def check(panel, name: str, cutoff: str = "2015-06-30") -> None:
    """The stored scores against a fresh run on data that ends at ``cutoff``. The fresh run
    does not read the encoder cache, so this also tests that training is reproducible."""
    stored = pd.read_pickle(FINAL / f"{name}.pkl")["scores"]

    def run(p):
        scores = stored if p is panel else M.walk_forward(p, REGISTERED[name][1], test_splits(p)).scores
        return by_public_date(scores, p)

    t0 = time.time()
    check_prefix_invariance(run, panel, cutoff)
    log(f"{name}: scores up to {cutoff} do not depend on later data ({time.time() - t0:.0f}s)")


def evaluate(panel) -> None:
    """One look per configuration, on gold and on the other markets."""
    out = {}
    for name in REGISTERED:
        g = H.evaluate_gold(H.load_score(AGENT, name), AGENT, name)
        print(f"== {name}\n{H.describe(g)}")
        r = H.evaluate_panel(pd.read_pickle(PANEL_SCORES / f"{AGENT}__{name}.pkl"), panel, M.HORIZON, agent=AGENT, name=name)
        print(H.describe_panel(r), flush=True)
        by = r["by_asset"].assign(ic=lambda d: d["ic"].astype(float))
        out[name] = {"role": REGISTERED[name][0], "gold": {k: v for k, v in g.items() if not k.startswith("_")},
                     "panel": {**{k: v for k, v in r.items() if k != "by_asset"}, "ic_by_class": by.groupby("cls")["ic"].mean().round(4).to_dict()}}
    report = json.loads(REPORT.read_text())
    report["test"] = out
    save_report(report)


def collect() -> None:
    """Every development run, what the encoders retain, and how alike the gold scores of
    the families are, from the stored files. No return is looked at."""
    runs = [json.loads(line) for line in (CACHE / "dev_log.jsonl").read_text().splitlines()]
    keep = ("name", "note", "measure", "mean_ic", "ic_ci", "timing_sharpe", "sharpe_ci", "cv_r2", "by_class", "config")
    report = json.loads(REPORT.read_text())
    report["development_runs"] = [{"run": i + 1} | {k: r[k] for k in keep if r.get(k) != ""} for i, r in enumerate(runs)]
    distinct = sum("same scores" not in r["note"] for r in runs)
    report["number_of_development_runs"] = {"lines": len(runs), "distinct": distinct, "planned": "about 20"}

    def diagnostics(path: Path, branches: tuple = ("chart", "themes")) -> dict:
        info = pd.DataFrame(pd.read_pickle(path)["info"])
        info = info[info["refit"].astype(str) < "2026-01-01"]  # the last refit has only three days to describe
        out = {}
        for b, g in info.groupby("branch"):
            num = g.select_dtypes("number").drop(columns="branch").dropna(axis=1, how="all")
            rng = [g["explained_next"].min(), g["explained_next"].max()]
            out[branches[b]] = {"refits": len(g), **num.mean().round(3).to_dict(), "explained_next_range": rng}
        return out

    pairs = {"chart_themes_sparse": "chart+themes sae", "chart_themes_dense": "chart+themes pca", "chart_themes_untrained": "chart+themes random",
             "chart_sparse": "chart sae"}
    report["encoder_diagnostics"] = {
        "note": "means over yearly refits; 'explained' and 'explained_next' are shares of variance in the training rows and in the following year",
        **{new: {"development": diagnostics(CACHE / "dev" / f"{old}.pkl"), "test period": diagnostics(FINAL / f"{new}.pkl")} for new, old in pairs.items()},
        "first cross-market encoder, sparse": {"development": diagnostics(CACHE / "dev" / "world sae.pkl", ("cross-market",))}}
    mine = {n: H.load_score(AGENT, n) for n in REGISTERED}
    others = {"momentum formula": ("opus_panel", "momentum_formula"), "panel family": ("opus_panel", "pooled_average"),
              "sequence family": ("opus_sequence", "lstm_ensemble"), "macro family": ("opus_macro", "bayes_groups")}
    everyone = pd.DataFrame(mine | {k: H.load_score(*v) for k, v in others.items()})
    report["correlation_of_gold_scores"] = everyone.corr().round(2).loc[list(mine)].T.to_dict()
    report["last_gold_score"] = {n: {"day": str(s.index[-1].date()), "score": float(s.iloc[-1])} for n, s in mine.items()}
    panel = load_panel()
    scores = pd.read_pickle(PANEL_SCORES / f"{AGENT}__chart_themes_sparse.pkl")
    like = [scores[m].corr(trend_score(panel.series(m)).reindex(scores.index)) for m in H.skill_markets(panel)]
    report["correlation_of_panel_scores_with_the_momentum_formula"] = {"markets": len(like), "mean": np.mean(like), "min": min(like), "max": max(like)}
    save_report(report)


# -------------------------------------------------------------- interpretation
# Written by hand after reading the latents of the encoders fitted before 17 December 2026,
# seed 0; other fits have other latents. A name uses only inputs that stand out both in the
# weights and in the rows where the latent fires.
NAMES = {
    "chart 95": "falling: below its 50-day average and far below its 3-month high",
    "chart 8": "rising: above its 50-day average and far above its 3-month low",
    "chart 15": "long rise over one to two years",
    "chart 125": "moves carry over from one day to the next, in a calmer year than usual",
    "chart 110": "fell 12 to 18 months ago, rose in the three months after",
    "chart 53": "one-year low in recent weeks",
    "chart 85": "rose in the week before last, after falling in the two weeks before that",
    "chart 79": "sharp fall two to four weeks ago, calm since",
    "chart 119": "fell 18 to 24 months ago, rose in the half-year after",
    "chart 64": "sharp fall three to five days ago, bounce since",
    "chart 12": "a year with a few very large falls",
    "chart 38": "fell one to two months ago, to a one-year low",
    "chart 74": "no clear meaning (weights: a rise two to four weeks ago; typical row: a falling year)",
    "chart 84": "days that reverse each other, after a fall one to two months ago",
    "chart 94": "fell two to three months ago, calm in the last week",
    "chart 100": "fell 9 to 12 months ago, one-year high long past",
    "themes 22": "gold and gold miners down",
    "themes 32": "metals and oil down",
    "themes 50": "gold and gold miners up",
    "themes 56": "metals and oil up",
    "themes 49": "bond prices down, bond volatility and oil up",
    "themes 31": "bond prices up, oil down",
    "themes 57": "cattle up",
    "themes 6": "oil and natural gas down",
    "themes 11": "sugar and hogs up",
    "themes 13": "Bitcoin and hogs down",
    "themes 17": "bond and gold volatility up, hogs and cattle down",
    "themes 40": "rice up",
    "themes 43": "cattle and hogs down",
    "themes 48": "market stress: stock and bond volatility up, cattle down",
    "themes 19": "no clear meaning (utilities and hogs down)",
    "themes 3": "no clear meaning (hogs and coffee up)",
    "themes 1": "no clear meaning (Bitcoin and natural gas down)",
    "themes 18": "no clear meaning (cattle down, orange juice up)",
    "themes 27": "no clear meaning (cattle, natural gas and coffee up)",
    "themes 30": "no clear meaning (stock volatility and feeder cattle up)",
    "themes 42": "no clear meaning (hogs, natural gas and corn up, feeder cattle down)",
    "themes 44": "no clear meaning (Bitcoin up, orange juice down)",
}


def _top(values, labels, n: int, digits: int = 2) -> dict:
    order = np.argsort(-np.abs(values))[:n]
    return {str(labels[i]): round(float(values[i]), digits) for i in order}


def latents(panel, n: int = 10) -> None:
    """The most used latents of the last encoders (seed 0): largest decoder weights, how
    often and where they fire, and which of them describe gold on the last day. ``fires_in``
    compares a class's share of the activations with its share of all rows. ``when_active``
    is the mean input on rows where a latent fires minus the mean on the others, in standard
    deviations; ``agreement`` is its correlation with the weights."""
    name, (_, cfg, *_) = next((k, v) for k, v in REGISTERED.items() if v[0] == "primary")
    split = test_splits(panel)[-1]
    res = M.walk_forward(panel, replace(cfg, seeds=1), [split], cache=CACHE / "enc")
    s, out = res.last["samples"], {"configuration": name, "encoder_trained_before": str(split.refit.date()), "day": str(AS_OF.date())}
    month = lambda d: str(pd.Timestamp(d).to_period("M"))  # noqa: E731
    for b, br in enumerate(cfg.branches):
        (enc, head, _), q = res.last[b]["fits"][0], res.last[b]["prepared"]
        if br.inputs == "chart":
            views, labels, D = {"": q.X}, q.names, enc.directions
            coder, today = enc, np.flatnonzero((s.asset == s.assets.index("GOLD")) & (s.date == AS_OF.to_datetime64()))[0]
        else:
            coder, D = enc.enc, enc.enc.directions
            views = dict(zip(("1 month", "3 months", "12 months"), enc.split(q.X, enc.use)))
            labels, today = [a for a, _ in q.names[: D.shape[1]]], int(s.day[s.date == AS_OF.to_datetime64()][0])
        Z = {v: coder.encode(x[q.rows]) for v, x in views.items()}
        rows, fired = np.vstack([x[q.rows] for x in views.values()]), np.vstack(list(Z.values())) > 0
        freq = {v: np.average(z > 0, axis=0, weights=q.w) for v, z in Z.items()}
        use = np.mean(list(freq.values()), axis=0)
        now = {v: coder.encode(x[[today]])[0] for v, x in views.items()}
        shown = list(np.argsort(-use)[:n])
        entries = []
        for j in shown + [j for j in np.flatnonzero(np.any([z > 0 for z in now.values()], axis=0)) if j not in shown]:
            key = f"{br.inputs} {j}"
            typical = np.nan_to_num(np.nanmean(rows[fired[:, j]], axis=0) - np.nanmean(rows[~fired[:, j]], axis=0))
            e = {"latent": key, "name": NAMES.get(key, "no clear meaning"), "weights": _top(D[j], labels, 6), "when_active": _top(typical, labels, 6),
                 "agreement": round(float(np.corrcoef(D[j], typical)[0, 1]), 2), "active_share": round(float(use[j]), 3)}
            if br.inputs == "chart":
                z = Z[""][:, j]
                fires = z > 0
                share = {c: float((q.w * fires)[s.cls[q.rows] == i].sum() / (q.w * fires).sum() / (q.w[s.cls[q.rows] == i].sum() / q.w.sum()))
                         for i, c in enumerate(s.classes)}
                strongest = q.rows[np.argsort(-z)[:400]]
                seen = list(dict.fromkeys(f"{s.assets[s.asset[r]]} {month(s.date[r])}" for r in strongest))[:6]
                e |= {"fires_in": {c: round(v, 2) for c, v in sorted(share.items(), key=lambda t: -t[1])[:3]}, "strongest": seen}
            else:
                e["active_share_by_horizon"] = {v: round(float(f[j]), 3) for v, f in freq.items()}
                e["strongest"] = {v: list(dict.fromkeys(month(d) for d in panel.close.index[q.rows[np.argsort(-z[:, j])[:150]]]))[:5] for v, z in Z.items()}
            e["gold_today" if br.inputs == "chart" else "world_today"] = {v or "activation": round(float(z[j]), 2) for v, z in now.items()}
            entries.append(e)
        out[br.inputs] = {"latents_in_total": len(use), "active_per_row": br.k,
                          "shown": f"the {n} most used, then others active on the last day", "latents": entries}
    path = H.REPORTS / "r4_sparse_latents.json"
    path.write_text(json.dumps(out, indent=1))
    log(f"wrote {path}")


def main(argv: list[str]) -> None:
    what, args = argv[0], argv[1:]
    if what in ("register", "collect"):
        return {"register": register, "collect": collect}[what]()
    panel = load_panel()
    if what == "dev":
        cfgs = [VARIANTS[n] for n in args]
        data = M.load_inputs(panel, M.Config(tuple(b for c in cfgs for b in c.branches), seeds=cfgs[0].seeds), cache=CACHE / "enc")
        for name in args:
            run_dev(name, panel, data)
    elif what == "compare":
        compare(args, panel)
    elif what == "final-dev":
        final_dev(panel)
    elif what == "encoders":
        encoders(panel, *args)
    elif what == "scores":
        compute_scores(args or list(REGISTERED), panel)
    elif what == "check":
        check(panel, *(args or [next(n for n, r in REGISTERED.items() if r[0] == "primary")]))
    elif what == "evaluate":
        evaluate(panel)
    elif what == "latents":
        latents(panel)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
