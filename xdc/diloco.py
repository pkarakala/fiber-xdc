"""Minimal, dependency-free DiLoCo across K sites (NumPy only).

Each site runs H inner AdamW steps on its own (non-IID) data shard, then
sends its pseudo-gradient (start - end) over the inter-DC link. A coordinator
averages them, applies an outer Nesterov-momentum step, and broadcasts the new
global parameters back over the same link. Both directions go through
`transport.transmit`, so link bit errors hit the model exactly where they
would in a real deployment.

Task: teacher-student classification (a fixed random 2-layer teacher labels
32-d inputs into 10 classes). Each site sees a different input distribution.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .transport import LinkErrors, sanitize, transmit

D_IN, D_H, N_CLS = 32, 128, 10


def init_params(rng):
    def lin(i, o):
        return rng.normal(0, np.sqrt(2 / i), (i, o)).astype(np.float32), np.zeros(o, np.float32)
    w1, b1 = lin(D_IN, D_H)
    w2, b2 = lin(D_H, D_H)
    w3, b3 = lin(D_H, N_CLS)
    return [w1, b1, w2, b2, w3, b3]


def forward_backward(p, x, y):
    w1, b1, w2, b2, w3, b3 = p
    h1 = np.maximum(x @ w1 + b1, 0)
    h2 = np.maximum(h1 @ w2 + b2, 0)
    z = h2 @ w3 + b3
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    pr = e / e.sum(1, keepdims=True)
    n = x.shape[0]
    loss = -np.log(pr[np.arange(n), y] + 1e-12).mean()
    g = pr
    g[np.arange(n), y] -= 1
    g /= n
    gw3, gb3 = h2.T @ g, g.sum(0)
    d2 = (g @ w3.T) * (h2 > 0)
    gw2, gb2 = h1.T @ d2, d2.sum(0)
    d1 = (d2 @ w2.T) * (h1 > 0)
    gw1, gb1 = x.T @ d1, d1.sum(0)
    return loss, [gw1, gb1, gw2, gb2, gw3, gb3]


def evaluate(p, x, y):
    w1, b1, w2, b2, w3, b3 = p
    with np.errstate(all="ignore"):
        z = np.maximum(np.maximum(x @ w1 + b1, 0) @ w2 + b2, 0) @ w3 + b3
        if not np.all(np.isfinite(z)):
            return float("inf"), 0.0
        z = z - z.max(1, keepdims=True)
        pr = np.exp(z)
        pr /= pr.sum(1, keepdims=True)
    loss = float(-np.log(pr[np.arange(len(y)), y] + 1e-12).mean())
    acc = float((pr.argmax(1) == y).mean())
    return loss, acc


class Task:
    def __init__(self, k_sites: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.tw1 = rng.normal(0, 1, (D_IN, 64)) / np.sqrt(D_IN)
        self.tw2 = rng.normal(0, 1, (64, N_CLS)) / np.sqrt(64)
        self.shifts = rng.normal(0, 0.8, (k_sites, D_IN))  # non-IID sites
        xs = np.concatenate([self._x(rng, s, 2000) for s in range(k_sites)])
        self.eval = (xs.astype(np.float32), self.label(xs))

    def _x(self, rng, site, n):
        return rng.normal(0, 1, (n, D_IN)) + self.shifts[site]

    def label(self, x):
        return (np.tanh(x @ self.tw1) @ self.tw2).argmax(1)

    def batch(self, rng, site, n=64):
        x = self._x(rng, site, n)
        return x.astype(np.float32), self.label(x)


@dataclass
class DilocoConfig:
    k_sites: int = 4
    inner_steps: int = 50          # H
    outer_rounds: int = 40
    inner_lr: float = 3e-3
    weight_decay: float = 1e-4
    outer_lr: float = 0.7
    outer_momentum: float = 0.9
    seed: int = 0


@dataclass
class RunResult:
    loss_curve: list = field(default_factory=list)
    acc_curve: list = field(default_factory=list)
    diverged: bool = False

    @property
    def final_loss(self):
        return self.loss_curve[-1]

    @property
    def final_acc(self):
        return self.acc_curve[-1]


def make_sender(link, rng):
    """Map a link description to a function tensor -> received tensor."""
    from .transport import BlockLinkErrors, TieredBlockLink, transmit_block, transmit_tiered
    if link is None:
        return lambda t: t.copy()
    if callable(link):                      # an xdc.channels.Channel, or any tensor -> tensor
        return link
    if isinstance(link, TieredBlockLink):
        return lambda t: transmit_tiered(t, link, rng)
    if isinstance(link, BlockLinkErrors):
        return lambda t: transmit_block(t, link, rng)
    return lambda t: sanitize(transmit(t, link, rng))


def run_diloco(cfg: DilocoConfig, link=None, task: Task | None = None,
               resync_every: int = 0, track_downlink: bool = False) -> RunResult:
    """Hub-and-spoke DiLoCo with per-site replicas.

    The hub holds the authoritative parameters and outer optimizer. Sites send
    pseudo-gradients up; the hub sends the *outer update* down and each site
    applies it to its own replica, so downlink errors become replica drift.
    `resync_every` > 0 re-sends exact parameters on the protected lane every N
    rounds. `track_downlink` makes the hub apply the update it broadcast as the
    sites will decode it, not the update it meant to send. That removes replica
    drift entirely, but only a deterministic link (quantization on an error-free
    lane) lets the hub know what arrived; random link errors cannot be tracked.
    """
    rng = np.random.default_rng(cfg.seed)
    send = make_sender(link, np.random.default_rng(cfg.seed + 10_000))
    task = task or Task(cfg.k_sites, seed=cfg.seed)
    glob = init_params(np.random.default_rng(cfg.seed + 1))
    replicas = [[t.copy() for t in glob] for _ in range(cfg.k_sites)]
    mom = [np.zeros_like(t) for t in glob]
    adam = [[(np.zeros_like(t), np.zeros_like(t)) for t in glob] for _ in range(cfg.k_sites)]
    step = [0] * cfg.k_sites
    res = RunResult()
    res.drift = []
    for rnd in range(cfg.outer_rounds):
        deltas = []
        for s in range(cfg.k_sites):
            start = replicas[s]
            local = [t.copy() for t in start]
            for _ in range(cfg.inner_steps):
                x, y = task.batch(rng, s)
                _, g = forward_backward(local, x, y)
                step[s] += 1
                b1, b2 = 0.9, 0.999
                for i, gi in enumerate(g):
                    m, v = adam[s][i]
                    m = b1 * m + (1 - b1) * gi
                    v = b2 * v + (1 - b2) * gi * gi
                    adam[s][i] = (m, v)
                    mh = m / (1 - b1 ** step[s])
                    vh = v / (1 - b2 ** step[s])
                    local[i] -= cfg.inner_lr * (mh / (np.sqrt(vh) + 1e-8) + cfg.weight_decay * local[i])
            deltas.append([send(a - b) for a, b in zip(start, local)])            # uplink
        update = []
        for i in range(len(glob)):
            d = np.mean([dl[i] for dl in deltas], axis=0)
            mom[i] = cfg.outer_momentum * mom[i] + d
            update.append(-cfg.outer_lr * (d + cfg.outer_momentum * mom[i]))
        if track_downlink:
            update = [send(u) for u in update]
        glob = [g + u for g, u in zip(glob, update)]
        resync = resync_every and (rnd + 1) % resync_every == 0
        for s in range(cfg.k_sites):                                                # downlink
            if resync:
                replicas[s] = [t.copy() for t in glob]
            else:
                replicas[s] = [r + (u if track_downlink else send(u)) for r, u in zip(replicas[s], update)]
        num = sum(float(np.sum((replicas[s][i] - glob[i]) ** 2)) for s in range(cfg.k_sites) for i in range(len(glob)))
        den = cfg.k_sites * sum(float(np.sum(g ** 2)) for g in glob)
        res.drift.append((num / max(den, 1e-30)) ** 0.5)
        loss, acc = evaluate(glob, *task.eval)
        res.loss_curve.append(loss)
        res.acc_curve.append(acc)
        if not np.isfinite(loss) or loss > 50:
            res.diverged = True
            res.loss_curve += [float("nan")] * (cfg.outer_rounds - len(res.loss_curve))
            res.acc_curve += [res.acc_curve[-1]] * (cfg.outer_rounds - len(res.acc_curve))
            break
    return res
