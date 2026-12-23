"""Compare the rebuilt round-4 data with the data the models were developed on.

data/ is not in git, so a new machine has to download everything again, and vendors revise
history. This lists every market and feature whose values changed.

    python scripts/r4_fingerprint.py           # compare with reports/round4/handoff/data_fingerprint.json
    python scripts/r4_fingerprint.py --write   # store the fingerprint of the current files
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports" / "round4" / "handoff" / "data_fingerprint.json"


def digest(x: pd.Series) -> str:
    """Hash of the values to 6 significant digits, so that float noise does not count."""
    text = "\n".join("" if np.isnan(v) else f"{v:.5e}" for v in x.to_numpy(dtype=float))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def current() -> dict:
    out = {}
    for name, frame in {"panel": pd.read_pickle(ROOT / "data/r4/panel.pkl").close,
                        "features": pd.read_pickle(ROOT / "data/r4/features.pkl")}.items():
        out[name] = {"shape": list(frame.shape), "first": str(frame.index[0].date()), "last": str(frame.index[-1].date()),
                     "columns": {str(c): digest(frame[c]) for c in frame}}
    return out


def main() -> None:
    now = current()
    if "--write" in sys.argv:
        OUT.write_text(json.dumps(now, indent=1))
        print("written:", OUT.relative_to(ROOT))
        return
    then = json.loads(OUT.read_text())
    for name in then:
        a, b = then[name], now[name]
        changed = [c for c in a["columns"] if c in b["columns"] and a["columns"][c] != b["columns"][c]]
        print(f"{name}: shape {a['shape']} -> {b['shape']}, {len(changed)} of {len(a['columns'])} columns changed {changed}")
        print("  missing:", sorted(set(a["columns"]) - set(b["columns"])), "new:", sorted(set(b["columns"]) - set(a["columns"])))


if __name__ == "__main__":
    main()
