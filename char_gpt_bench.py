"""
Karpathy-style char-level nanoGPT on tinyshakespeare:
  AdamW vs Muon vs SOAP vs DAE vs K-DAE.

Fair hybrid setup (mirrors how Muon is actually used): Muon/DAE/K-DAE precondition
the transformer block weight matrices (attn qkv/proj, mlp fc/proj); embeddings,
lm_head, LayerNorms and biases go to an AdamW side-optimizer. AdamW and SOAP are
applied to all params directly.

Tiny model so it runs on CPU. Metric: val loss (nats/char), lower=better.
"""
import time, math, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
from optimizers import Muon, SOAP
from optimizers2 import EditOpt
from bench2 import attach_AS_hooks

torch.set_num_threads(4)
DEV, DT = "cpu", torch.float32

# ---------------- data
text = open("tinyshakespeare.txt").read()
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
n = int(0.9 * len(data)); train_d, val_d = data[:n], data[n:]
BLOCK = 64

def get_batch(split, bs, g):
    d = train_d if split == "train" else val_d
    ix = torch.randint(0, len(d) - BLOCK - 1, (bs,), generator=g)
    x = torch.stack([d[i:i + BLOCK] for i in ix])
    y = torch.stack([d[i + 1:i + 1 + BLOCK] for i in ix])
    return x, y

# ---------------- tiny GPT
class Block(nn.Module):
    def __init__(self, ne, nh):
        super().__init__()
        self.ln1 = nn.LayerNorm(ne); self.ln2 = nn.LayerNorm(ne)
        self.c_attn = nn.Linear(ne, 3 * ne, bias=False)
        self.c_proj = nn.Linear(ne, ne, bias=False)
        self.fc = nn.Linear(ne, 4 * ne, bias=False)
        self.proj = nn.Linear(4 * ne, ne, bias=False)
        self.nh, self.ne = nh, ne
    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(self.ln1(x)).split(C, dim=2)
        q = q.view(B, T, self.nh, C // self.nh).transpose(1, 2)
        k = k.view(B, T, self.nh, C // self.nh).transpose(1, 2)
        v = v.view(B, T, self.nh, C // self.nh).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.c_proj(a)
        x = x + self.proj(F.gelu(self.fc(self.ln2(x))))
        return x

class GPT(nn.Module):
    def __init__(self, V, ne=128, nh=4, nl=3, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.tok = nn.Embedding(V, ne); self.pos = nn.Embedding(BLOCK, ne)
        self.blocks = nn.ModuleList(Block(ne, nh) for _ in range(nl))
        self.lnf = nn.LayerNorm(ne); self.head = nn.Linear(ne, V, bias=False)
        self.apply(self._init)
    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0, 0.02)
    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T))
        for b in self.blocks: x = b(x)
        logits = self.head(self.lnf(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, V), targets.view(-1))
        return logits, loss
    def matrix_params(self):
        ps = []
        for b in self.blocks:
            ps += [b.c_attn.weight, b.c_proj.weight, b.fc.weight, b.proj.weight]
        return ps

@torch.no_grad()
def val_loss(model, g):
    model.eval(); tot = 0.0
    for _ in range(20):
        x, y = get_batch("val", 64, g)
        tot += model(x, y)[1].item()
    model.train(); return tot / 20

# ---------------- optimizer builder
def build(name, model, lr):
    mats = model.matrix_params()
    mids = {id(p) for p in mats}
    rest = [p for p in model.parameters() if id(p) not in mids]
    if name == "AdamW":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0), None
    if name == "SOAP":
        return SOAP(model.parameters(), lr=lr), None
    if name == "Muon":
        return Muon(mats, lr=lr), torch.optim.AdamW(rest, lr=3e-3)
    if name == "DAE":
        return EditOpt(mats, [], lr=lr, lam=1.0, two_sided=False,
                       trust=0.5, momentum=0.9), torch.optim.AdamW(rest, lr=3e-3)
    if name == "K-DAE":
        return EditOpt(mats, [], lr=lr, lam=1.0, two_sided=True,
                       trust=0.5, precond_freq=10), torch.optim.AdamW(rest, lr=3e-3)

def run(name, lr, steps, bs, ckpts, seed=0):
    model = GPT(V, seed=seed)
    hs = attach_AS_hooks(model) if name in ("DAE", "K-DAE") else []
    opt, aux = build(name, model, lr)
    gtr = torch.Generator().manual_seed(1); gev = torch.Generator().manual_seed(7)
    curve, t0 = {}, time.perf_counter()
    for s in range(1, steps + 1):
        x, y = get_batch("train", bs, gtr)
        model.zero_grad(set_to_none=True)
        model(x, y)[1].backward()
        opt.step()
        if aux: aux.step()
        if s in ckpts:
            curve[s] = val_loss(model, gev)
    dt = time.perf_counter() - t0
    for h in hs: h.remove()
    return curve, dt

GRID = {
    "AdamW": [1e-3, 3e-3],
    "Muon":  [0.01, 0.03],
    "SOAP":  [1e-3, 3e-3],
    "DAE":   [0.02, 0.05],
    "K-DAE": [0.05, 0.15],
}

def main():
    STEPS = 1500; BS = 32
    CK = [100, 300, 600, 1000, 1500]
    print(f"char-GPT | vocab {V} | block {BLOCK} | 3L-128d-4h | {STEPS} steps bs={BS}")
    print("val loss (nats/char), lower better\n")
    print(f"{'opt':6} {'bestLR':>7} " + " ".join(f"@{c:<5}" for c in CK) + f"{'final':>7} {'sec':>6}")
    for name, lrs in GRID.items():
        best = None
        for lr in lrs:
            curve, dt = run(name, lr, STEPS, BS, CK)
            if best is None or curve[STEPS] < best[1]:
                best = (lr, curve[STEPS], curve, dt)
        lr, fin, curve, dt = best
        print(f"{name:6} {lr:>7} " + " ".join(f"{curve[c]:.3f}" for c in CK) + f" {fin:.3f} {dt:>6.1f}", flush=True)

if __name__ == "__main__":
    main()
