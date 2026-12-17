"""Round 3 (tag r3_nn): tiny neural nets (MLP, LSTM, 1-D CNN) in the purged walk-forward.

Scalers/imputers are fit inside each training fold only. Early stopping uses the LAST
20% of the (purged) training window as validation, separated from the core training
rows by `horizon` days so that overlapping labels cannot leak; test data never used.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

from .data import Dataset
from .validation import purged_walk_forward

torch.set_num_threads(1)

SEQ_CHANNELS = ["gld_ret", "gld_absret", "dxy_ret", "d_real10", "vix_chg"]


def sequence_panel(ds: Dataset, cross_asset_lag: int = 1) -> pd.DataFrame:
    """Daily channels on the GLD calendar. Cross-asset (post-close) series lagged like features.py."""
    lr = np.log(ds.gld).diff()
    m, fr = ds.market, ds.fred
    d = pd.DataFrame(index=ds.calendar)
    d["gld_ret"] = lr
    d["gld_absret"] = lr.abs()
    d["dxy_ret"] = np.log(m["DXY"]).diff().shift(cross_asset_lag)
    d["d_real10"] = fr["REAL10"].diff()
    d["vix_chg"] = np.log(m["VIX"]).diff().shift(cross_asset_lag)
    return d.replace([np.inf, -np.inf], np.nan)


def make_windows(panel: pd.DataFrame, index: pd.DatetimeIndex, L: int) -> np.ndarray:
    """(n, L, C) window ending on each date of `index` (inclusive), using only past rows."""
    arr = panel.to_numpy(dtype=np.float32)
    pos = panel.index.get_indexer(index)
    idx = pos[:, None] - np.arange(L - 1, -1, -1)[None, :]
    idx = np.clip(idx, 0, None)
    return arr[idx]


class MLP(nn.Module):
    def __init__(self, d, hidden, drop, bn=False):
        super().__init__()
        layers, k = [], d
        for h in hidden:
            layers += [nn.Linear(k, h)] + ([nn.BatchNorm1d(h)] if bn else []) + [nn.ReLU(), nn.Dropout(drop)]
            k = h
        layers.append(nn.Linear(k, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class LSTM(nn.Module):
    def __init__(self, c, hidden, drop):
        super().__init__()
        self.rnn = nn.LSTM(c, hidden, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        o, _ = self.rnn(x)
        return self.out(self.drop(o[:, -1])).squeeze(-1)


class CNN(nn.Module):
    def __init__(self, c, ch, drop):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(c, ch, 5), nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(ch, ch, 5), nn.ReLU())
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(ch, 1)

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).mean(-1)
        return self.out(self.drop(h)).squeeze(-1)


# name -> (kind, params). Fixed in advance (see pre-registration in the report).
CONFIGS = {
    "mlp16": ("tab", dict(hidden=[16], drop=0.3, wd=1e-2, l1=0.0, bn=False)),
    "mlp32x16": ("tab", dict(hidden=[32, 16], drop=0.3, wd=1e-2, l1=0.0, bn=False)),
    "lstm8": ("seq", dict(arch="lstm", hidden=8, drop=0.3, wd=1e-2, L=40)),
    "cnn8": ("seq", dict(arch="cnn", hidden=8, drop=0.3, wd=1e-2, L=40)),
    # literature-inspired (Gu-Kelly-Xiu 2020): shallow net, batch norm, L1 penalty, early stopping, seed ensemble
    "gkx_mlp8": ("tab", dict(hidden=[8], drop=0.0, wd=0.0, l1=1e-3, bn=True)),
}


def _prep_tab(Xtr, Xte):
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    f = lambda a: np.where(np.isnan(a), med, a)
    A, B = f(Xtr), f(Xte)
    mu, sd = A.mean(0), A.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return [np.clip((v - mu) / sd, -4, 4).astype(np.float32) for v in (A, B)]


def _prep_seq(Wtr, Wte):
    mu = np.nanmean(Wtr.reshape(-1, Wtr.shape[-1]), 0)
    sd = np.nanstd(Wtr.reshape(-1, Wtr.shape[-1]), 0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    f = lambda a: np.clip(np.nan_to_num((a - mu) / sd, nan=0.0), -4, 4).astype(np.float32)
    return f(Wtr), f(Wte)


def fit_predict(kind, p, Atr, ytr, Ate, seed, horizon=10, max_epochs=30, patience=5, bs=256):
    torch.manual_seed(seed)
    n = len(Atr)
    nv = int(0.2 * n)
    ncore = n - nv - horizon  # purge gap between core and validation labels
    A, y = torch.from_numpy(Atr), torch.from_numpy(ytr.astype(np.float32))
    Ac, yc, Av, yv = A[:ncore], y[:ncore], A[n - nv :], y[n - nv :]
    if kind == "tab":
        net = MLP(A.shape[1], p["hidden"], p["drop"], p["bn"])
    elif p["arch"] == "lstm":
        net = LSTM(A.shape[2], p["hidden"], p["drop"])
    else:
        net = CNN(A.shape[2], p["hidden"], p["drop"])
    with torch.no_grad():  # start from the training base rate
        last = [m for m in net.modules() if isinstance(m, nn.Linear)][-1]
        last.bias.fill_(float(np.log(yc.mean() / (1 - yc.mean()))))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=p["wd"])
    lossf = nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad = np.inf, None, 0
    for _ in range(max_epochs):
        net.train()
        perm = torch.randperm(ncore, generator=g)
        for i in range(0, ncore, bs):
            b = perm[i : i + bs]
            if len(b) < 2:
                continue
            loss = lossf(net(Ac[b]), yc[b])
            if p.get("l1", 0):
                loss = loss + p["l1"] * sum(w.abs().sum() for n_, w in net.named_parameters() if "weight" in n_ and w.dim() > 1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = lossf(net(Av), yv).item()
        if vl < best - 1e-5:
            best, best_state, bad = vl, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(torch.from_numpy(Ate))).numpy()


def nn_walk_forward(X, y, panel, name, seeds=(0, 1, 2), horizon=10, min_train=756, refit_every=63, embargo=1):
    kind, p = CONFIGS[name]
    folds = purged_walk_forward(len(X), horizon, min_train, refit_every, None, embargo)
    out = np.full(len(X), np.nan)
    Xv = X.to_numpy(dtype=np.float64)
    W = make_windows(panel, X.index, p["L"]) if kind == "seq" else None
    for fold in folds:
        ytr = y.iloc[fold.train].to_numpy()
        ok = ~np.isnan(ytr)
        tr = fold.train[ok]
        if kind == "tab":
            Atr, Ate = _prep_tab(Xv[tr], Xv[fold.test])
        else:
            Atr, Ate = _prep_seq(W[tr], W[fold.test])
        ps = [fit_predict(kind, p, Atr, ytr[ok], Ate, s, horizon) for s in seeds]
        out[fold.test] = np.mean(ps, axis=0)
    return pd.Series(out, index=X.index, name=name)
