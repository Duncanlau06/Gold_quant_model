"""Round 4, sequence family: development runs, final walk-forward, registration, evaluation.

    python scripts/r4_sequence.py inner               # settings compared on data before 1995 only
    python scripts/r4_sequence.py dev [variant ...]   # 1995 to November 2008, every variant
    python scripts/r4_sequence.py candidate           # the final candidate in detail, same period
    python scripts/r4_sequence.py paneltest           # final configurations, same period, panel test of 23 December 2026
    python scripts/r4_sequence.py learned             # what the networks do, from inputs and outputs alone
    python scripts/r4_sequence.py register            # before any test result exists
    python scripts/r4_sequence.py train               # final networks, 2008 to 2026 (checkpoints)
    python scripts/r4_sequence.py check               # look-ahead test on the real panel
    python scripts/r4_sequence.py evaluate            # one look per registered configuration
"""
from __future__ import annotations

import itertools
import json
import sys
import time
import warnings
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from gold_quant.r4 import ensemble as E  # noqa: E402
from gold_quant.r4 import harness as H  # noqa: E402
from gold_quant.r4 import models_sequence as M  # noqa: E402
from gold_quant.r4.core import DEV_END, TEST_START, check_prefix_invariance, ewma_vol, to_score  # noqa: E402
from gold_quant.r4.panel import load_panel  # noqa: E402

AGENT = "opus_sequence"
CACHE = ROOT / "data" / "r4" / "sequence"
OUT = ROOT / "reports" / "round4" / "r4_sequence.json"
DEV_START = "1995-01-03"
DEV_EVERY = 504  # development refits every two years, to save time
HALVES = {"1995-2001": (DEV_START, "2001-12-31"), "2002-2008": ("2002-01-02", DEV_END)}

BASE = M.SeqConfig(dropout=0.3, weight_decay=0.01)
VARIANTS = {
    "linear": replace(BASE, arch="linear"),
    "lstm": BASE,
    "lstm_mirror": replace(BASE, mirror=True),
    "lstm_hold5": replace(BASE, holds=(5,)),
    "lstm_hold21": replace(BASE, holds=(21,)),
    "mlp": replace(BASE, arch="mlp"),
    "lstm_with_drift": replace(BASE, demean=False),
    "lstm_class_inputs": replace(BASE, class_inputs=True),
    "lstm_pooled_loss": replace(BASE, loss="pooled"),
    # the candidate for the final model: what worked above, spread over two holding periods and six networks
    "ensemble": replace(BASE, loss="pooled", mirror=True, holds=(1, 5), seeds=tuple(range(6))),
    "ensemble_linear": replace(BASE, arch="linear", loss="pooled", mirror=True, holds=(1, 5), seeds=tuple(range(6))),
}


def say(x) -> None:
    print(x if isinstance(x, str) else json.dumps(x, default=str), flush=True)


def save(**new) -> dict:
    """Merge results into the report's json file."""
    d = json.loads(OUT.read_text()) if OUT.exists() else {}
    for k, v in new.items():
        d[k] = {**d.get(k, {}), **v} if isinstance(v, dict) else v
    OUT.write_text(json.dumps(d, indent=1, default=float))
    return d


# ----------------------------------------------------------------- development
def dev_panel():
    return load_panel().truncate(DEV_END)


def trend_scores(panel, first=None) -> pd.DataFrame:
    """The unfitted benchmark. With ``first``, standardised with its own past like the networks."""
    raw = {a: E.trend_score(panel.series(a)) for a in panel.assets if len(panel.series(a)) > 300}
    if first is None:
        return pd.DataFrame(raw)
    out = {}
    for a, s in raw.items():
        parts = []
        for r, n in M._splits(panel.series("SPX").index, first, DEV_EVERY):
            new = s[(s.index >= r) & (s.index < n)]
            old = s[s.index < r].dropna()
            old = old if len(old) >= M.MIN_OWN else pd.concat([v[v.index < r].iloc[::5] for v in raw.values()])
            parts.append(pd.Series(to_score(new, old), index=new.index))
        out[a] = pd.concat(parts)
    return pd.DataFrame(out)


def book(scores: pd.DataFrame, panel, bps: float = 0.0, delay: int = 2) -> pd.Series:
    """Daily return of the harness's equal-weight timing book, development period only: needed
    for paired comparisons between variants with ``harness.sharpe_diff``. ``bps`` charges every
    change of a position; ``delay`` = k earns the return of day t + k (the harness uses 2)."""
    out = {}
    for a in scores.columns:
        if panel.meta.at[a, "precious"] or panel.meta.at[a, "cls"] == "vol":
            continue
        lp = np.log(panel.series(a).loc[:DEV_END])
        s = scores[a].reindex(lp.index).loc[DEV_START:].clip(-2, 2)
        if s.notna().sum() >= 252:
            vol = ewma_vol(lp.diff()).reindex(s.index)
            out[a] = s * lp.diff().shift(-delay).reindex(s.index) / vol - bps / 1e4 * (s / vol.clip(lower=M.MIN_VOL)).diff().abs()
    return pd.DataFrame(out).sort_index().mean(axis=1).dropna()


def panel_row(scores: pd.DataFrame, panel) -> dict:
    r = H.evaluate_panel(scores, panel, 21, start=DEV_START, end=DEV_END, version=1, n_boot=1000)
    row = {"ic": r["mean_ic"], "ic_lo": r["ic_ci"][0], "ic_hi": r["ic_ci"][1], "sharpe": r["timing_sharpe"],
           "sharpe_lo": r["sharpe_ci"][0], "sharpe_hi": r["sharpe_ci"][1], "n_assets": r["n_assets"]}
    for k, (a, b) in HALVES.items():
        h = H.evaluate_panel(scores, panel, 21, start=a, end=b, n_boot=50, version=1)
        row |= {f"ic {k}": h["mean_ic"], f"sharpe {k}": h["timing_sharpe"]}
    t = r["by_asset"].astype({"ic": float, "sharpe": float})
    row["by_class"] = {c: {"ic": g["ic"].mean(), "sharpe": g["sharpe"].mean(), "n": len(g)} for c, g in t.groupby("cls")}
    row["turnover"] = float(scores.clip(-2, 2).diff().abs().mean().mean())
    return row


def run_dev(name: str, cfg: M.SeqConfig, panel) -> dict:
    cal = panel.series("SPX").index
    return M.walk_forward(panel, cfg, cal, DEV_START, DEV_EVERY, CACHE / "dev")


def dev(names: list[str]) -> None:
    panel = dev_panel()
    ref = {"trend": trend_scores(panel), "trend_standardised": trend_scores(panel, DEV_START)}
    books = {k: book(s, panel) for k, s in ref.items()}
    rows = {k: panel_row(s, panel) for k, s in ref.items()}
    for k in ref:
        say(f"{k:20s} IC {rows[k]['ic']:+.4f} [{rows[k]['ic_lo']:+.3f}, {rows[k]['ic_hi']:+.3f}] Sharpe {rows[k]['sharpe']:.2f} "
            f"| halves IC {rows[k]['ic 1995-2001']:+.3f} {rows[k]['ic 2002-2008']:+.3f} Sharpe {rows[k]['sharpe 1995-2001']:.2f} {rows[k]['sharpe 2002-2008']:.2f}")
    for name in names or VARIANTS:
        t = time.time()
        res = run_dev(name, VARIANTS[name], panel)
        books[name] = book(res["scores"], panel)
        r = panel_row(res["scores"], panel)
        single = [H.evaluate_panel(s, panel, 21, start=DEV_START, end=DEV_END, n_boot=2, version=1) for s in res["by_seed"].values()]
        r["seeds_ic"], r["seeds_sharpe"] = [x["mean_ic"] for x in single], [x["timing_sharpe"] for x in single]
        r["vs_trend"] = H.sharpe_diff(books[name], books["trend_standardised"])
        if "linear" in books and name != "linear":
            r["vs_linear"] = H.sharpe_diff(books[name], books["linear"])
        a, b = (x.to_numpy(float).ravel() for x in res["scores"].align(ref["trend_standardised"], join="inner"))
        both = np.isfinite(a) & np.isfinite(b)
        r["corr_trend"] = float(np.corrcoef(a[both], b[both])[0, 1])
        r["mean_epoch"] = float(res["info"]["best_epoch"].mean())
        r["valid_sharpe"] = float(res["info"]["valid_sharpe"].mean())
        r["config"] = asdict(VARIANTS[name])
        rows[name] = r
        say(f"{name:20s} IC {r['ic']:+.4f} [{r['ic_lo']:+.3f}, {r['ic_hi']:+.3f}] Sharpe {r['sharpe']:.2f} "
            f"| halves IC {r['ic 1995-2001']:+.3f} {r['ic 2002-2008']:+.3f} Sharpe {r['sharpe 1995-2001']:.2f} {r['sharpe 2002-2008']:.2f} "
            f"| vs trend {r['vs_trend']['diff']:+.2f} p={r['vs_trend']['p']:.2f} "
            f"| vs linear {r.get('vs_linear', {}).get('diff', 0):+.2f} | seeds IC {np.round(r['seeds_ic'], 3)} Sharpe {np.round(r['seeds_sharpe'], 2)} "
            f"| corr trend {r['corr_trend']:.2f} turnover {r['turnover']:.3f} epoch {r['mean_epoch']:.0f} valid {r['valid_sharpe']:.2f} | {time.time() - t:.0f}s")
        save(development=rows)


def inner() -> None:
    """Network settings compared on data before 1995 only: Sharpe ratio after costs on the
    held-out half-years, averaged over the five folds, by epoch."""
    panel = load_panel().truncate("1995-01-02")
    base = M.SeqConfig(patience=100, max_epochs=30)
    S = M.build_samples(panel, base)
    out = {}
    for name, kw in {"linear": {"arch": "linear"}, "mlp16": {"arch": "mlp"}, "lstm16": {}, "lstm16, learning rate 0.002": {"lr": 0.002},
                     "lstm16, dropout 0.5": {"dropout": 0.5}, "lstm8": {"hidden": 8}, "lstm16, weight decay 0.1": {"weight_decay": 0.1},
                     "lstm16, mirrored": {"mirror": True}, "cnn8": {"arch": "cnn", "hidden": 8}}.items():
        curves = [M.fit(S, pd.Timestamp(DEV_START), replace(base, **kw), seed)[1]["curve"] for seed in range(M.N_FOLDS)]
        c = np.array(curves)[:, :, 1].mean(axis=0)
        out[name] = {f"epoch {e}": float(c[e - 1]) for e in (1, 3, 6, 10, 15, 20, 30)}
        say(f"{name:30s} " + " ".join(f"{v:.2f}" for v in out[name].values()))
    save(inner_validation_before_1995=out)


def candidate(names: list[str]) -> None:
    """The final candidate against its linear counterpart and the trend score: how many networks
    to average, which holding period, what costs do, and in which markets the gain sits."""
    lstm, linear = names or ["ensemble", "ensemble_linear"]
    panel, meta = dev_panel(), load_panel().meta
    A, L = (run_dev(n, VARIANTS[n], panel) for n in (lstm, linear))
    S = {"trend": trend_scores(panel, DEV_START), "linear": L["scores"], "network": A["scores"]}

    def row(s, a=DEV_START, b=DEV_END) -> dict:
        r = H.evaluate_panel(s, panel, 21, start=a, end=b, n_boot=20, version=1)
        return {"ic": r["mean_ic"], "sharpe": r["timing_sharpe"], "n": r["n_assets"]}

    seeds, holds, out = A["by_seed"], VARIANTS[lstm].holds, {}
    first = seeds[next(iter(seeds))]
    mean = lambda ks: sum(seeds[k].fillna(0.0) for k in ks).where(first.notna()) / len(ks)  # noqa: E731
    out["by_holding_period"] = {f"{h} days": row(mean([k for k in seeds if VARIANTS[lstm].hold(k) == h])) for h in holds}
    out["networks_averaged"] = {}
    for n in range(1, len(seeds) + 1):
        v = [row(m / np.nanstd(m.to_numpy())) for m in map(mean, itertools.combinations(seeds, n))]
        sr, ic = [x["sharpe"] for x in v], [x["ic"] for x in v]
        out["networks_averaged"][n] = {"sharpe": np.mean(sr), "sharpe_min": min(sr), "sharpe_max": max(sr), "ic": np.mean(ic), "ic_sd": np.std(ic)}
    out["sharpe_after_costs"] = {f"{c} bp": {k: H._sr(book(s, panel, c).to_numpy()) for k, s in S.items()} for c in (0, 2, 5, 10)}
    out["sharpe_by_delay"] = {f"t+{d}": {k: H._sr(book(s, panel, 0, d).to_numpy()) for k, s in S.items()} for d in (2, 3, 4, 6, 11, 21, 42)}
    net = {k: book(s, panel, 2) for k, s in S.items()}
    out["network_minus_linear_after_2bp"] = H.sharpe_diff(net["network"], net["linear"])
    out["network_minus_trend_after_2bp"] = H.sharpe_diff(net["network"], net["trend"])
    fund = meta.index[meta["kind"] == "fund"].tolist()
    managed = ["CNY", "INR", "TWD", "THB", "KRW", "BRL", "SGD", "MXN"]
    groups = {"without funds and managed currencies": [a for a in meta.index if a not in fund + managed],
              "the same without equities": [a for a in meta.index if a not in fund + managed and meta.at[a, "cls"] != "equity"],
              "equities": meta.index[meta["cls"] == "equity"].tolist(),
              "futures on commodities": [a for a in meta.index if meta.at[a, "kind"] == "future" and meta.at[a, "cls"] != "bond"]}
    out["market_groups"] = {g: {k: row(s[[a for a in A_ if a in s]]) for k, s in S.items()} for g, A_ in groups.items()}
    half = lambda s: (S["trend"].reindex(index=s.index, columns=s.columns).fillna(0.0) + s.fillna(0.0) / np.nanstd(s.to_numpy())).where(s.notna()) / 2  # noqa: E731
    out["averaged_with_trend"] = {k: row(half(S[k])) for k in ("linear", "network")}
    save(candidate=out)
    say(json.dumps(out, indent=1, default=lambda v: round(float(v), 4)))


def panel_test_in_development() -> None:
    """The panel test as it was fixed on 23 December 2026 (80 markets, returns over T-bills, longer
    blocks), for the final configurations only. Everything above uses the older measure."""
    panel, out = dev_panel(), {}
    S = {"trend": trend_scores(panel), "trend_standardised": trend_scores(panel, DEV_START)}
    S |= {k: run_dev(k, VARIANTS[k], panel)["scores"] for k in ("ensemble_linear", "ensemble")}
    for k, s in S.items():
        r = H.evaluate_panel(s, panel, 21, start=DEV_START, end=DEV_END)
        t = r.pop("by_asset").astype({"ic": float, "sharpe": float})
        out[k] = {**r, "by_class": {c: {"ic": g["ic"].mean(), "sharpe": g["sharpe"].mean(), "n": len(g)} for c, g in t.groupby("cls")}}
        say(f"{k:20s} {H.describe_panel(r)}")
    save(development_panel_test=out)


def learned() -> None:
    """What the networks of the last development refit do, from inputs and outputs alone: how much
    of it a linear rule explains, and the position after made-up price paths."""
    panel = dev_panel()
    S = M.build_samples(panel, VARIANTS["ensemble"], 5)
    rows = np.sort(np.random.default_rng(0).choice(np.flatnonzero(S.nth > 70), 20000, replace=False))
    out, pos = {}, {}
    for name in ("ensemble", "ensemble_linear"):
        cfg = VARIANTS[name]
        last = sorted((CACHE / "dev" / cfg.key()).glob("*_s0.npz"))[-1].name.split("_")[0]
        nets = []
        for seed in cfg.seeds:
            z = np.load(CACHE / "dev" / cfg.key() / f"{last}_s{seed}.npz")
            net = M.Net(S.X.shape[1], cfg).eval()
            net.load_state_dict({k[2:]: M.torch.from_numpy(z[k]) for k in z.files if k.startswith("w:")})
            nets.append(net)
        pos[name] = np.mean([M.outputs(n, S, rows, cfg) for n in nets], axis=0)

        def answer(year: float, week: float) -> float:
            """Mean position, in units of its usual spread, after a year's trend and a last week of the
            given sizes (in standard deviations), over 40 noise paths and their mirror images."""
            x = []
            for seed, sign in itertools.product(range(40), (1, -1)):
                g = sign * np.random.default_rng(seed).normal(0, 1, 600)
                r = 0.01 * (g + year / np.sqrt(252))
                r[-5:] = 0.01 * (week / np.sqrt(5) + 0.5 * (g[-5:] - g[-5:].mean()))
                p = pd.Series(100 * np.exp(np.cumsum(r)), index=pd.bdate_range("2000-01-03", periods=600))
                x.append(M.market_inputs(p).to_numpy(np.float32)[-cfg.context :])
            with M.torch.no_grad():
                x = M.torch.from_numpy(np.stack(x))
                return float(np.mean([M.positions(n, x, cfg)[:, -1].mean().item() for n in nets]) / pos[name].std())

        out[name] = {f"year {y:+d}": {f"week {w:+d}": answer(y, w) for w in (-2, -1, 0, 1, 2)} for y in (-2, -1, 0, 1, 2)}
        say(f"{name}, networks of {last}\n{pd.DataFrame(out[name]).T.round(2).to_string()}")
    today, y = S.X[rows], pos["ensemble"]

    def r2(A) -> float:
        A = np.c_[np.ones(len(A)), A]
        return float(1 - (y - A @ np.linalg.lstsq(A, y, rcond=None)[0]).var() / y.var())

    out["share_explained"] = {"today's inputs": r2(today), "plus inputs 5, 21 and 42 days ago": r2(np.c_[today, S.X[rows - 5], S.X[rows - 21], S.X[rows - 42]]),
                              "correlation with the linear model": float(np.corrcoef(y, pos["ensemble_linear"])[0, 1])}
    say(out["share_explained"])
    save(learned=out)


# ----------------------------------------------------------- final walk-forward
# Registered on 23 December 2026, before any test result existed. Do not edit.
FINAL: dict[str, dict] = {
    "lstm_ensemble": {
        "role": "primary", "config": VARIANTS["ensemble"],
        "hypothesis": "One small recurrent network, trained on about 100 markets on the Sharpe ratio of its own positions after "
                      "costs, learns when trends pay and when to fade them, and the same rule times gold.",
        "success": "Gold: 21-day rank IC above zero and Sharpe above neutral, both one-sided p < 0.05. Panel, non-precious markets: "
                   "95% intervals of the mean IC and of the timing Sharpe both above zero, and a timing Sharpe above that of "
                   "linear_ensemble. Development 1995-2008: timing Sharpe 1.75 against 1.26, IC +0.070 against +0.074."},
    "linear_ensemble": {
        "role": "secondary", "config": VARIANTS["ensemble_linear"],
        "hypothesis": "The same inputs, loss, markets and averaging without hidden layer or memory: the reference that shows "
                      "whether the network adds anything.",
        "success": "Descriptive: the network should beat it on the panel."},
}


def final_scores(name: str, panel, log=None) -> dict:
    return M.walk_forward(panel, FINAL[name]["config"], panel.series("GOLD").index, TEST_START, 252, CACHE / "final", log)


def check() -> None:
    """Scores up to the cutoff must not change when the data after it is removed. The networks
    delivered by ``train`` are compared with networks trained from scratch on the truncated panel,
    for two seeds: one per holding period."""
    panel, cut = load_panel(), pd.Timestamp("2015-06-30")
    cfg = replace(FINAL["lstm_ensemble"]["config"], seeds=(0, 1))

    def run(p):
        r = M.walk_forward(p, cfg, p.series("GOLD").index, TEST_START, 252, CACHE / "final" if p is panel else None, say, last=cut)
        return M.by_availability(r["scores"], p)

    check_prefix_invariance(run, panel, cut)
    save(prefix_invariance=f"passed on the real panel: lstm_ensemble, seeds 0 and 1, cutoff {cut.date()}, all markets")
    say("prefix invariance: passed")


def train() -> None:
    """Fit the registered configurations and store their scores. Looks at no test returns."""
    panel = load_panel()
    for name in FINAL:
        t = time.time()
        res = final_scores(name, panel, say)
        gold = res["scores"]["GOLD"].loc[TEST_START:].dropna()
        H.save_score(gold, AGENT, name, {"config": asdict(FINAL[name]["config"]), "refit": "yearly, expanding window", "first": gold.index[0]})
        d = ROOT / "reports" / "cache" / "r4" / "panel_scores"
        d.mkdir(parents=True, exist_ok=True)
        res["scores"].to_pickle(d / f"{AGENT}__{name}.pkl")
        seeds = pd.DataFrame({k: v["GOLD"] for k, v in res["by_seed"].items()}).loc[TEST_START:]
        trend = E.trend_score(H.extended_market().close).reindex(gold.index)
        c = seeds.corr().to_numpy()
        save(final_training={name: {
            "refits": int(res["info"]["refit"].nunique()), "networks": len(res["info"]), "days": len(gold),
            "mean_best_epoch": float(res["info"]["best_epoch"].mean()), "score_mean": float(gold.mean()), "score_sd": float(gold.std()),
            "seed_correlation_gold": float(c[np.triu_indices(len(c), 1)].mean()) if len(c) > 1 else 1.0,
            "correlation_with_trend_gold": float(gold.corr(trend)), "seconds": round(time.time() - t)}})
        say(f"{name}: {len(gold)} gold days from {gold.index[0].date()}, {time.time() - t:.0f}s")


def register() -> None:
    for name, f in FINAL.items():
        cfg = f["config"]
        H.register(AGENT, name, 21, {**asdict(cfg), "inputs": M.INPUTS, "context_days": cfg.context, "refit": "every 252 gold trading days, expanding"},
                   f["hypothesis"], f["success"], f["role"])
        say(f"registered {name} ({f['role']})")


def evaluate() -> None:
    panel = load_panel()
    for name in FINAL:
        scores = pd.read_pickle(ROOT / "reports" / "cache" / "r4" / "panel_scores" / f"{AGENT}__{name}.pkl")
        g = H.evaluate_gold(H.load_score(AGENT, name), AGENT, name)
        p = H.evaluate_panel(scores, panel, 21, agent=AGENT, name=name)
        say(f"\n=== {name}\n{H.describe(g)}\n{H.describe_panel(p)}")
        t = p.pop("by_asset").astype({"ic": float, "sharpe": float})
        by_class = {c: {"ic": x["ic"].mean(), "sharpe": x["sharpe"].mean(), "n": len(x)} for c, x in t.groupby("cls")}
        say(pd.DataFrame(by_class).T.round(3).to_string())
        save(gold={name: {k: v for k, v in g.items() if not k.startswith("_")}}, panel={name: {**p, "by_class": by_class}})


if __name__ == "__main__":
    what, args = (sys.argv[1] if len(sys.argv) > 1 else "dev"), sys.argv[2:]
    {"inner": inner, "dev": lambda: dev(args), "candidate": lambda: candidate(args),
     "paneltest": panel_test_in_development, "learned": learned, "check": check, "train": train, "register": register, "evaluate": evaluate}[what]()
