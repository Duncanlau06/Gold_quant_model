"""A TopK sparse autoencoder (SAE) for small tables of market features, and the dense and
random encoders it has to beat. CPU only; the result depends only on the data, the settings
and the seed.

    z = TopK(ReLU((x - b) E' + c))        at most ``k`` latents are active, none is negative
    x_hat = z D + b                       every row of D (one latent's direction) has length 1

The recipe follows Gao et al., "Scaling and evaluating sparse autoencoders" (arXiv:2406.04093):
no L1 penalty (TopK sets the sparsity directly), encoder initialised as the decoder's
transpose, a bias shared by both sides, and an auxiliary loss in which latents that have not
fired for a while try to explain what the others left over, so that they come back to life.

All encoders have the same two methods, ``fit(X, w, seed)`` and ``encode(X)``, and take inputs
that a ``Scaler`` has already standardised. Their outputs are therefore in the same units
(input standard deviations along directions of length one), so one ridge penalty means the
same for all of them. Missing inputs are NaN: they count as the mean, are left out of the
reconstruction loss, and the observed ones are scaled up to compensate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

torch.set_num_threads(1)


# --------------------------------------------------------------------- scaling
class Scaler:
    """Weighted mean and spread of the training rows. Values are winsorised twice: at
    ``limit`` raw units (features are built to have a spread near one, so this only removes
    broken pegs and data errors) and at ``clip`` standard deviations."""

    def __init__(self, limit: float = 6.0, clip: float = 4.0, col_weight: np.ndarray | None = None):
        self.limit, self.clip, self.col_weight = limit, clip, col_weight

    def fit(self, X: np.ndarray, w: np.ndarray) -> "Scaler":
        x = np.clip(X, -self.limit, self.limit).astype("float64")
        seen = np.isfinite(x)
        ww = w[:, None] * seen
        total = np.maximum(ww.sum(0), 1e-12)
        x = np.where(seen, x, 0.0)
        self.mean = (ww * x).sum(0) / total
        self.sd = np.sqrt((ww * (x - self.mean) ** 2).sum(0) / total)
        self.sd = np.where(self.sd > 1e-8, self.sd, np.inf)  # a constant input carries nothing
        return self

    def __call__(self, X: np.ndarray) -> np.ndarray:
        x = np.clip((np.clip(X, -self.limit, self.limit) - self.mean) / self.sd, -self.clip, self.clip)
        return (x if self.col_weight is None else x * self.col_weight).astype("float32")


def _tensors(X: np.ndarray) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(inputs with zeros for missing values and the rest scaled up, mask or None)."""
    x = torch.from_numpy(np.ascontiguousarray(X, dtype="float32"))
    seen = torch.isfinite(x)
    if bool(seen.all()):
        return x, None
    m = seen.float()
    x = torch.nan_to_num(x) * torch.sqrt(m.shape[1] / m.sum(1, keepdim=True).clamp_min(1.0))
    return x, m


# --------------------------------------------------------- sparse autoencoder
@dataclass(frozen=True)
class SAEConfig:
    n_latents: int = 128
    k: int = 8
    steps: int = 3000
    batch: int = 512
    lr: float = 3e-3
    aux_weight: float = 1 / 32
    dead_after: int = 100  # batches without firing after which a latent counts as dead


class TopKSAE:
    def __init__(self, cfg: SAEConfig = SAEConfig()):
        self.cfg = cfg

    def _init(self, d: int, seed: int) -> None:
        g = torch.Generator().manual_seed(seed)
        D = torch.randn(self.cfg.n_latents, d, generator=g)
        self.D = D / D.norm(dim=1, keepdim=True)
        self.E, self.b, self.c = self.D.clone(), torch.zeros(d), torch.zeros(self.cfg.n_latents)

    def fit(self, X: np.ndarray, w: np.ndarray | None = None, seed: int = 0) -> "TopKSAE":
        """``w`` are sampling weights of the rows."""
        cfg = self.cfg
        x, mask = _tensors(X)
        n, d = x.shape
        self._init(d, seed)
        self.b = x.mean(0) if w is None else (torch.from_numpy(w / w.sum()).float() @ x)
        rng = np.random.default_rng([seed, n, d])
        p = None if w is None else w / w.sum()
        draws = torch.from_numpy(rng.choice(n, size=(cfg.steps, cfg.batch), p=p))
        params = [self.E, self.D, self.b, self.c]
        for t in params:
            t.requires_grad_(True)
        opt = torch.optim.Adam(params, lr=cfg.lr)
        silent = torch.zeros(cfg.n_latents)  # batches since a latent last fired
        for step in range(cfg.steps):
            # Short warm-up, then constant, then a linear decay over the last half.
            lr = cfg.lr * min(1.0, (step + 1) / 100, 2 * (cfg.steps - step) / cfg.steps)
            opt.param_groups[0]["lr"] = lr
            row = draws[step]
            xb = x[row]
            pre = (xb - self.b) @ self.E.T + self.c
            z = _topk(pre, cfg.k)
            err = xb - (z @ self.D + self.b)
            if mask is not None:
                err = err * mask[row]
            loss = (err**2).sum(1).mean() / d
            silent = torch.where((z.detach() > 0).any(0), 0.0, silent + 1)
            dead = silent > cfg.dead_after
            if bool(dead.any()):
                za = _topk(pre.masked_fill(~dead, -torch.inf), min(max(cfg.k, d // 2), int(dead.sum())))
                left = err.detach()
                miss = left - za @ self.D * (1.0 if mask is None else mask[row])
                loss = loss + cfg.aux_weight * (miss**2).sum() / (left**2).sum().clamp_min(1e-12)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():  # keep every direction at length one
                self.D.grad -= (self.D.grad * self.D).sum(1, keepdim=True) * self.D
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                self.D /= self.D.norm(dim=1, keepdim=True)
        for t in params:
            t.requires_grad_(False)
        self.E, self.D, self.b, self.c = (t.detach() for t in params)
        return self

    @torch.no_grad()
    def encode(self, X: np.ndarray, chunk: int = 65536) -> np.ndarray:
        x, _ = _tensors(X)
        return np.concatenate([_topk((part - self.b) @ self.E.T + self.c, self.cfg.k).numpy() for part in x.split(chunk)])

    def decode(self, Z: np.ndarray) -> np.ndarray:
        return Z @ self.D.numpy() + self.b.numpy()

    @property
    def directions(self) -> np.ndarray:
        """One latent per row, in standardised input units."""
        return self.D.numpy()


def _topk(pre: torch.Tensor, k: int) -> torch.Tensor:
    top, idx = torch.topk(pre, k, dim=1, sorted=False)
    return torch.zeros_like(pre).scatter(1, idx, top.clamp_min(0.0))


# ------------------------------------------------------- what it is compared with
class RandomTopK(TopKSAE):
    """The same network before any training: random directions of length one with the same
    TopK rule. Shows how much of a result comes from the nonlinearity alone. With
    ``exemplars`` the directions are randomly chosen training rows instead."""

    def __init__(self, cfg: SAEConfig = SAEConfig(), exemplars: bool = False):
        super().__init__(cfg)
        self.exemplars = exemplars

    def fit(self, X, w=None, seed=0):
        x, _ = _tensors(X)
        self._init(x.shape[1], seed)
        self.b = x.mean(0) if w is None else (torch.from_numpy(w / w.sum()).float() @ x)
        if self.exemplars:
            rows = np.random.default_rng(seed).choice(len(x), self.cfg.n_latents, replace=False, p=None if w is None else w / w.sum())
            D = x[torch.from_numpy(rows)] - self.b
            self.D = D / D.norm(dim=1, keepdim=True).clamp_min(1e-9)
            self.E = self.D.clone()
        return self


class PCAEncoder:
    """Dense counterpart: the first ``n`` principal components, not rescaled, so a ridge
    penalty shrinks weak components more."""

    def __init__(self, n: int):
        self.n = n

    def fit(self, X, w=None, seed=0):
        x = _tensors(X)[0].double()
        w = torch.ones(len(x), dtype=torch.float64) if w is None else torch.from_numpy(np.asarray(w, "float64"))
        w = w / w.sum()
        self.b = w @ x
        xc = x - self.b
        _, vec = torch.linalg.eigh((xc * w[:, None]).T @ xc)
        V = vec.flip(1)[:, : self.n].T
        big = V.abs().argmax(1, keepdim=True)
        self.D = (V * torch.sign(V.gather(1, big))).float()  # the largest loading is positive
        self.b = self.b.float()
        return self

    def encode(self, X):
        return ((_tensors(X)[0] - self.b) @ self.D.T).numpy()

    def decode(self, Z):
        return Z @ self.D.numpy() + self.b.numpy()

    @property
    def directions(self):
        return self.D.numpy()


class RawInputs:
    """No encoder: the head sees the standardised inputs."""

    def fit(self, X, w=None, seed=0):
        return self

    def encode(self, X):
        return _tensors(X)[0].numpy()

    def decode(self, Z):
        return Z


class Joined:
    """Two encoders side by side, for example the raw inputs plus sparse latents."""

    def __init__(self, *parts):
        self.parts = parts

    def fit(self, X, w=None, seed=0):
        for p in self.parts:
            p.fit(X, w, seed)
        return self

    def encode(self, X):
        return np.concatenate([p.encode(X) for p in self.parts], axis=1)


class SharedViews:
    """One dictionary for several views of the same columns. The inputs are blocks of equal
    width, for example the returns of every market over 1 week, 1 month and 3 months. Each
    block of ``learn`` is a training row of its own; encoding returns the latents of the
    blocks in ``use`` side by side. Returns add up over time, so a combination of markets
    that moves together over a week also describes a longer move, and short horizons offer
    far more independent examples."""

    def __init__(self, enc, blocks: int, learn: tuple[int, ...], use: tuple[int, ...]):
        self.enc, self.blocks, self.learn, self.use = enc, blocks, learn, use

    def split(self, X: np.ndarray, which: tuple[int, ...]) -> list[np.ndarray]:
        d = X.shape[1] // self.blocks
        return [X[:, i * d : (i + 1) * d] for i in which]

    def training_rows(self, X: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows, weight = np.concatenate(self.split(X, self.learn)), np.tile(w, len(self.learn))
        seen = np.isfinite(rows).mean(1) > 0
        return rows[seen], weight[seen]

    def fit(self, X, w=None, seed=0):
        self.enc.fit(*self.training_rows(X, np.ones(len(X)) if w is None else w), seed)
        return self

    def encode(self, X):
        return np.concatenate([self.enc.encode(b) for b in self.split(X, self.use)], axis=1)


# ----------------------------------------------------------------- diagnostics
def explained_variance(enc, X: np.ndarray, w: np.ndarray | None = None) -> float:
    """Share of the variance of ``X`` that the reconstruction explains."""
    x, mask = _tensors(X)
    x = x.numpy()
    m = 1.0 if mask is None else mask.numpy()
    w = np.ones(len(x)) if w is None else np.asarray(w, float)
    mean = np.average(x, axis=0, weights=w)
    err, tot = (((x - enc.decode(enc.encode(X))) ** 2 * m).sum(1), ((x - mean) ** 2 * m).sum(1))
    return float(1 - (w @ err) / (w @ tot))


def activity(Z: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """How often each latent is active (weighted share of rows)."""
    return np.average(Z > 0, axis=0, weights=w)


def dictionary_overlap(A: np.ndarray, B: np.ndarray) -> dict:
    """Do two dictionaries (rows of length one) contain the same directions? Mean over
    latents of the best cosine similarity in the other dictionary, both ways, and the share
    of latents that have a partner above 0.7."""
    c = A @ B.T
    best = np.concatenate([c.max(1), c.max(0)])
    return {"mean_max_cosine": float(best.mean()), "share_above_0.7": float((best > 0.7).mean())}
