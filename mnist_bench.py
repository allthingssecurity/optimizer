"""
MNIST comparison: AdamW vs Muon vs SOAP vs DAE vs K-DAE.
(P-DAE/PT-DAE are continual-only; with one task their projection is off and they
reduce to DAE/K-DAE, so they're not separately listed here.)

MLP 784-256-256-10, standardized pixels. Two settings:
  full   : 60k train, convergence speed + final test acc
  lowdata: 200 labels only, sample efficiency (DAE's hypothesized strength)
Each optimizer gets its own LR sweep; reported at its best LR.
"""
import time, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
from optimizers import Muon, SOAP
from optimizers2 import EditOpt
from bench2 import attach_AS_hooks

torch.set_num_threads(4)
DEV, DT = "cpu", torch.float32

d = np.load("mnist.npz")
Xtr = torch.tensor(d["x_train"].reshape(-1, 784), dtype=DT)
Xte = torch.tensor(d["x_test"].reshape(-1, 784), dtype=DT)
mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
Xtr = (Xtr - mu) / sd
Xte = (Xte - mu) / sd
ytr = torch.tensor(d["y_train"], dtype=torch.long)
yte = torch.tensor(d["y_test"], dtype=torch.long)


def model(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(784, 256), nn.Tanh(),
                         nn.Linear(256, 256), nn.Tanh(),
                         nn.Linear(256, 10))


def acc(m, X, y):
    with torch.no_grad():
        out = []
        for i in range(0, X.shape[0], 4096):
            out.append(m(X[i:i + 4096]).argmax(1))
        return (torch.cat(out) == y).float().mean().item()


def build(name, m, lr):
    w2 = [l.weight for l in m if isinstance(l, nn.Linear)]
    others = [b.bias for b in m if isinstance(b, nn.Linear)]
    if name == "AdamW":
        return torch.optim.AdamW(m.parameters(), lr=lr), None
    if name == "Muon":
        return Muon(w2, lr=lr), torch.optim.AdamW(others, lr=3e-3)
    if name == "SOAP":
        return SOAP(m.parameters(), lr=lr), None
    if name == "DAE":
        return EditOpt(w2, others, lr=lr, lam=1.0, two_sided=False,
                       trust=0.5, momentum=0.9), None
    if name == "K-DAE":
        return EditOpt(w2, others, lr=lr, lam=1.0, two_sided=True,
                       trust=0.5, precond_freq=10), None


def run(name, lr, Xt, yt, steps, bs, ckpts, seed=0):
    m = model(seed)
    need_hooks = name in ("DAE", "K-DAE")
    hs = attach_AS_hooks(m) if need_hooks else []
    opt, aux = build(name, m, lr)
    g = torch.Generator().manual_seed(123)
    n = Xt.shape[0]
    curve, t0 = {}, time.perf_counter()
    for s in range(1, steps + 1):
        idx = torch.randint(0, n, (bs,), generator=g)
        m.zero_grad(set_to_none=True)
        F.cross_entropy(m(Xt[idx]), yt[idx]).backward()
        opt.step()
        if aux:
            aux.step()
        if s in ckpts:
            curve[s] = acc(m, Xte, yte)
    dt = time.perf_counter() - t0
    for h in hs:
        h.remove()
    return curve, acc(m, Xte, yte), dt


def sweep(name, lrs, Xt, yt, steps, bs, ckpts):
    best = None
    for lr in lrs:
        curve, final, dt = run(name, lr, Xt, yt, steps, bs, ckpts)
        if best is None or final > best[1]:
            best = (lr, final, curve, dt)
    return best


GRID = {
    "AdamW": [1e-3, 3e-3],
    "Muon":  [0.02, 0.05, 0.1],
    "SOAP":  [1e-3, 3e-3],
    "DAE":   [0.02, 0.05, 0.15],
    "K-DAE": [0.05, 0.15, 0.4],
}

print("device cpu | torch", torch.__version__)

# -------------------------------------------------- full MNIST
ck = [200, 500, 1000, 2000, 3000]
print("\n=== Full MNIST (60k, MLP 784-256-256-10, 3000 steps, bs=128) ===")
print(f"{'opt':6} {'bestLR':>7} " + " ".join(f"@{c:<5}" for c in ck) + f"{'final':>7} {'sec':>6}")
for name, lrs in GRID.items():
    lr, final, curve, dt = sweep(name, lrs, Xtr, ytr, 3000, 128, ck)
    print(f"{name:6} {lr:>7} " + " ".join(f"{curve[c]:.4f}" for c in ck) + f" {final:.4f} {dt:>6.1f}")

# -------------------------------------------------- low-data MNIST (sample efficiency)
g = torch.Generator().manual_seed(0)
sel = torch.randperm(60000, generator=g)[:200]
Xsmall, ysmall = Xtr[sel], ytr[sel]
ck2 = [20, 50, 100, 200]
print("\n=== Low-data MNIST (200 labels, 200 steps, bs=64) — sample efficiency ===")
print(f"{'opt':6} {'bestLR':>7} " + " ".join(f"@{c:<4}" for c in ck2) + f"{'final':>7}")
for name, lrs in GRID.items():
    lr, final, curve, dt = sweep(name, lrs, Xsmall, ysmall, 200, 64, ck2)
    print(f"{name:6} {lr:>7} " + " ".join(f"{curve[c]:.4f}" for c in ck2) + f" {final:.4f}")
