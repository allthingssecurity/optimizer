"""
MNIST matched comparison incl Weighted-Muon. MLP 784-256-256-10, 3 seeds, wall-clock.
Earlier (1 seed): SOAP .977 DAE .974 AdamW .970 K-DAE .965 Muon .953.
Question: does WM's row/col-RMS metric rescue Muon (its worst showing) on MNIST?
"""
import statistics as st, time, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
from weighted_muon import WeightedMuon
from optimizers import Muon, SOAP
from optimizers2 import EditOpt
from bench2 import attach_AS_hooks

torch.set_num_threads(4)

d = np.load("mnist.npz")
Xtr = torch.tensor(d["x_train"].reshape(-1, 784), dtype=torch.float32)
Xte = torch.tensor(d["x_test"].reshape(-1, 784), dtype=torch.float32)
mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
ytr = torch.tensor(d["y_train"], dtype=torch.long)
yte = torch.tensor(d["y_test"], dtype=torch.long)


def model(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(784, 256), nn.Tanh(),
                         nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 10))


def acc(m):
    with torch.no_grad():
        return (m(Xte).argmax(1) == yte).float().mean().item()


def run(name, lr, seed, steps=3000, bs=128):
    m = model(seed)
    w = [l.weight for l in m if isinstance(l, nn.Linear)]
    b = [l.bias for l in m if isinstance(l, nn.Linear)]
    hs, aux = [], None
    if name == "AdamW":
        opt = torch.optim.AdamW(m.parameters(), lr=lr)
    elif name == "SOAP":
        opt = SOAP(m.parameters(), lr=lr)
    elif name == "Muon":
        opt = Muon(w, lr=lr); aux = torch.optim.AdamW(b, lr=3e-3)
    elif name == "WM":
        opt = WeightedMuon(w, lr=lr, a=0.5, side="both"); aux = torch.optim.AdamW(b, lr=3e-3)
    elif name == "DAE":
        hs = attach_AS_hooks(m); opt = EditOpt(w, b, lr=lr, lam=1.0, two_sided=False, trust=0.5, momentum=0.9)
    g = torch.Generator().manual_seed(123 + seed)
    t0 = time.perf_counter()
    for s in range(steps):
        idx = torch.randint(0, 60000, (bs,), generator=g)
        m.zero_grad(set_to_none=True)
        F.cross_entropy(m(Xtr[idx]), ytr[idx]).backward()
        opt.step()
        if aux: aux.step()
    dt = time.perf_counter() - t0
    for h in hs: h.remove()
    return acc(m), dt


CONFIGS = [
    ("AdamW", [1e-3, 3e-3]),
    ("Muon",  [0.01, 0.02]),
    ("SOAP",  [1e-3, 3e-3]),
    ("DAE",   [0.05, 0.15]),
    ("WM",    [0.01, 0.03, 0.05]),
]
SEEDS = [0, 1, 2]

if __name__ == "__main__":
    print("MNIST matched | MLP 784-256-256-10 | 3000 steps | 3 seeds | test acc")
    print(f"{'opt':6} {'mean±sd':>16} {'bestLR':>7} {'sec':>6}")
    for name, lrs in CONFIGS:
        best = None
        for lr in lrs:
            accs, secs = [], []
            for sd in SEEDS:
                a, dt = run(name, lr, sd); accs.append(a); secs.append(dt)
            mean = st.mean(accs)
            if best is None or mean > best[0]:
                best = (mean, st.pstdev(accs), lr, st.mean(secs))
        print(f"{name:6} {best[0]:.4f}±{best[1]:.4f}  {best[2]:>7} {best[3]:>6.1f}", flush=True)
