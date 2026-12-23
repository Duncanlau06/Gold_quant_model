"""Round 4, sequence family: development runs, final walk-forward, registration, evaluation.

    python scripts/r4_sequence.py dev [variant ...]   # 1995 to November 2008, every variant
    python scripts/r4_sequence.py check               # look-ahead test on the real panel
    python scripts/r4_sequence.py register            # before any test result exists
    python scripts/r4_sequence.py train               # final networks, 2008 to 2026 (checkpoints)
    python scripts/r4_sequence.py evaluate            # one look per registered configuration
"""
from __future__ import annotations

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


def book(scores: pd.DataFrame, panel) -> pd.Series:
    """Daily return of the harness's equal-weight timing book, development period only: needed
    for paired comparisons between variants with ``harness.sharpe_diff``."""
    out = {}
    for a in scores.columns:
        if panel.meta.at[a, "precious"] or panel.meta.at[a, "cls"] == "vol":
            continue
        lp = np.log(panel.series(a).loc[:DEV_END])
        s = scores[a].reindex(lp.index).loc[DEV_START:]
        if s.notna().sum() >= 252:
            out[a] = s.clip(-2, 2) * lp.diff().shift(-2).reindex(s.index) / ewma_vol(lp.diff()).reindex(s.index)
    return pd.DataFrame(out).sort_index().mean(axis=1).dropna()


def panel_row(scores: pd.DataFrame, panel) -> dict:
    r = H.evaluate_panel(scores, panel, 21, start=DEV_START, end=DEV_END)
    row = {"ic": r["mean_ic"], "ic_lo": r["ic_ci"][0], "ic_hi": r["ic_ci"][1], "sharpe": r["timing_sharpe"],
           "sharpe_lo": r["sharpe_ci"][0], "sharpe_hi": r["sharpe_ci"][1], "n_assets": r["n_assets"]}
    for k, (a, b) in HALVES.items():
        h = H.evaluate_panel(scores, panel, 21, start=a, end=b, n_boot=50)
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
        single = [H.evaluate_panel(s, panel, 21, start=DEV_START, end=DEV_END, n_boot=2) for s in res["by_seed"].values()]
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


# ----------------------------------------------------------- final walk-forward
FINAL: dict[str, dict] = {}  # name -> role, config, hypothesis, success


def final_scores(name: str, panel, log=None) -> dict:
    return M.walk_forward(panel, FINAL[name]["config"], panel.series("GOLD").index, TEST_START, 252, CACHE / "final", log)


def check() -> None:
    """Scores up to the cutoff must not change when the data after it is removed."""
    panel, cut = load_panel(), pd.Timestamp("2015-06-30")
    name = next(k for k, v in FINAL.items() if v["role"] == "primary")
    cfg = replace(FINAL[name]["config"], seeds=(0,))

    def run(p):
        r = M.walk_forward(p, cfg, p.series("GOLD").index, TEST_START, 252, last=cut, log=say)
        return M.by_availability(r["scores"], p)

    check_prefix_invariance(run, panel, cut)
    save(prefix_invariance=f"passed on the real panel for {name}, one seed, cutoff {cut.date()}, all markets")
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
    {"dev": lambda: dev(args), "check": check, "train": train, "register": register, "evaluate": evaluate}[what]()
