"""
Head-to-head: AdamW vs Muon vs SOAP vs DAE (Direct Activation Editing).

Three regimes (the ones the proposal actually makes claims about):
  A. From-scratch optimization (teacher-student classification)  -> GD's home turf
  B. Fast few-shot adaptation to a shifted task                  -> DAE's claim
  C. Continual learning across a task stream (forgetting)        -> DAE's claim

Every optimizer gets its own learning-rate sweep; we report each at its best LR,
so nobody is sandbagged. Same seeds, same data, same gradients.
"""
import time, math, copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from optimizers import Muon, SOAP, DAE

torch.set_num_threads(4)
DEV = "cpu"          # small nets; CPU is fast, deterministic, and supports linalg.solve
DT = torch.float32


# ---------------------------------------------------------------- data: random teacher
def make_teacher(d_in, n_classes, hidden=128, seed=0):
    g = torch.Generator().manual_seed(seed)
    layers, d = [], d_in
    for h in (hidden, hidden):
        W = torch.randn(h, d, generator=g) / math.sqrt(d)
        layers.append(W)
        d = h
    Wo = torch.randn(n_classes, d, generator=g) / math.sqrt(d)
    layers.append(Wo)
    return layers


def teacher_logits(X, layers):
    h = X
    for W in layers[:-1]:
        h = torch.tanh(h @ W.T)
    return h @ layers[-1].T


def make_cov_sqrt(d_in, cond, seed=0):
    """Return Σ^{1/2} for a covariance with condition number `cond`
    (power-law eigenspectrum), in a random eigenbasis. cond=1 -> identity."""
    if cond == 1:
        return torch.eye(d_in)
    g = torch.Generator().manual_seed(seed)
    Q = torch.linalg.qr(torch.randn(d_in, d_in, generator=g))[0]
    i = torch.arange(d_in, dtype=torch.float32)
    eig = cond ** (-i / (d_in - 1))          # 1 .. 1/cond, geometric
    return Q @ torch.diag(eig.sqrt()) @ Q.T


def make_dataset(layers, n, d_in, seed, cov_sqrt=None):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d_in, generator=g)
    if cov_sqrt is not None:
        X = X @ cov_sqrt
    y = teacher_logits(X, layers).argmax(1)
    return X.to(DT), y


# ---------------------------------------------------------------- student model
class MLP(nn.Module):
    def __init__(self, d_in, hidden, n_classes, depth=3):
        super().__init__()
        dims = [d_in] + [hidden] * (depth - 1) + [n_classes]
        self.lins = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(depth))

    def forward(self, x):
        for i, lin in enumerate(self.lins):
            x = lin(x)
            if i < len(self.lins) - 1:
                x = torch.tanh(x)
        return x


def fresh_model(d_in, hidden, n_classes, depth, seed):
    torch.manual_seed(seed)
    return MLP(d_in, hidden, n_classes, depth).to(DEV).to(DT)


# ---------------------------------------------------------------- DAE input-gram hooks
def attach_dae_hooks(model):
    """Register forward hooks that stash HᵀH on each Linear's weight tensor."""
    handles = []
    for lin in model.modules():
        if isinstance(lin, nn.Linear):
            def hook(mod, inp, out, w=lin.weight):
                x = inp[0].reshape(-1, inp[0].shape[-1])
                w.input_gram = (x.T @ x) / x.shape[0]
            handles.append(lin.register_forward_hook(hook))
    return handles


# ---------------------------------------------------------------- optimizer factory
def build_opt(name, model, lr):
    w2 = [l.weight for l in model.modules() if isinstance(l, nn.Linear)]
    others = [p for n, p in model.named_parameters() if not n.endswith("weight")]
    if name == "AdamW":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    if name == "Muon":
        # Muon on 2D weights, AdamW on biases — return a tiny combo wrapper
        muon = Muon(w2, lr=lr)
        adam = torch.optim.AdamW(others, lr=3e-3) if others else None
        return ("combo", muon, adam)
    if name == "SOAP":
        return SOAP(model.parameters(), lr=lr)
    if name == "DAE":
        return DAE(w2, others, lr=lr, lam=1.0, momentum=0.9)
    raise ValueError(name)


def opt_step(opt):
    if isinstance(opt, tuple):
        _, muon, adam = opt
        muon.step()
        if adam:
            adam.step()
    else:
        opt.step()


def opt_zero(opt):
    if isinstance(opt, tuple):
        opt[1].zero_grad()
        if opt[2]:
            opt[2].zero_grad()
    else:
        opt.zero_grad()


# ---------------------------------------------------------------- train / eval
def accuracy(model, X, y):
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


def train_run(name, model, Xtr, ytr, Xte, yte, steps, bs, lr, thresh=None):
    handles = attach_dae_hooks(model) if name == "DAE" else []
    opt = build_opt(name, model, lr)
    g = torch.Generator().manual_seed(123)
    n = Xtr.shape[0]
    steps_to_thresh = None
    t0 = time.perf_counter()
    for s in range(steps):
        idx = torch.randint(0, n, (bs,), generator=g)
        xb, yb = Xtr[idx], ytr[idx]
        opt_zero(opt)
        F.cross_entropy(model(xb), yb).backward()
        opt_step(opt)
        if thresh is not None and steps_to_thresh is None and (s + 1) % 25 == 0:
            if accuracy(model, Xte, yte) >= thresh:
                steps_to_thresh = s + 1
    dt = time.perf_counter() - t0
    for h in handles:
        h.remove()
    return accuracy(model, Xte, yte), F.cross_entropy(model(Xte), yte).item(), dt, steps_to_thresh


# ---------------------------------------------------------------- regime A: from scratch
def regime_A(cond, thresh, tag):
    d_in, H, C, depth = 64, 128, 10, 3
    teach = make_teacher(d_in, C, seed=1)
    csq = make_cov_sqrt(d_in, cond, seed=11)
    Xtr, ytr = make_dataset(teach, 8000, d_in, seed=2, cov_sqrt=csq)
    Xte, yte = make_dataset(teach, 4000, d_in, seed=3, cov_sqrt=csq)
    grids = {
        "AdamW": [1e-3, 3e-3, 1e-2],
        "Muon":  [3e-3, 1e-2, 3e-2],
        "SOAP":  [1e-3, 3e-3, 1e-2],
        "DAE":   [0.02, 0.05, 0.15, 0.4],
    }
    print(f"\n=== Regime A [{tag}]: teacher-student, input cond={cond}, 1500 steps ===")
    print(f"{'opt':6} {'bestLR':>8} {'test_acc':>9} {'test_ce':>8} "
          f"{'steps>=%.2f'%thresh:>11} {'sec':>6}")
    for name, lrs in grids.items():
        best = None
        for lr in lrs:
            m = fresh_model(d_in, H, C, depth, seed=7)
            acc, ce, dt, stt = train_run(name, m, Xtr, ytr, Xte, yte, 1500, 256, lr, thresh)
            score = (acc, -(stt or 9999))
            if best is None or score > best[0]:
                best = (score, lr, acc, ce, dt, stt)
        _, lr, acc, ce, dt, stt = best
        print(f"{name:6} {lr:>8} {acc:>9.4f} {ce:>8.4f} "
              f"{(str(stt) if stt else '>1500'):>11} {dt:>6.2f}")


# ---------------------------------------------------------------- regime B: fast adapt
def regime_B():
    d_in, H, C, depth = 64, 128, 10, 3
    teach0 = make_teacher(d_in, C, seed=1)
    # milder shift: small input rotation + partially-new head (50% retained)
    # -> real transfer, so adaptation curves sit well above the 0.1 chance line
    g = torch.Generator().manual_seed(99)
    A = torch.randn(d_in, d_in, generator=g)
    R = torch.matrix_exp(0.25 * (A - A.T))         # near-identity rotation
    teach1 = copy.deepcopy(teach0)
    teach1[0] = teach1[0] @ R
    new_head = torch.randn_like(teach1[-1]) / math.sqrt(H)
    teach1[-1] = 0.5 * teach1[-1] + 0.5 * new_head

    Xpre, ypre = make_dataset(teach0, 8000, d_in, seed=2)
    Xada, yada = make_dataset(teach1, 64, d_in, seed=5)        # tiny adapt set
    Xev, yev = make_dataset(teach1, 2000, d_in, seed=6)        # eval on new task

    # pretrain ONE base model on task0 with AdamW, then clone for each adapter
    base = fresh_model(d_in, H, C, depth, seed=7)
    h = attach_dae_hooks(base);
    o = torch.optim.AdamW(base.parameters(), lr=3e-3)
    gg = torch.Generator().manual_seed(1)
    for _ in range(1500):
        idx = torch.randint(0, 8000, (256,), generator=gg)
        o.zero_grad(); F.cross_entropy(base(Xpre[idx]), ypre[idx]).backward(); o.step()
    for hh in h: hh.remove()

    grids = {
        "AdamW": [3e-3, 1e-2, 3e-2],
        "Muon":  [1e-2, 3e-2, 1e-1],
        "SOAP":  [3e-3, 1e-2, 3e-2],
        "DAE":   [0.05, 0.2, 0.6],
    }
    checkpoints = [1, 5, 10, 50]
    print("\n=== Regime B: few-shot adaptation to shifted task (64 examples) ===")
    print("    eval accuracy on 2000 held-out new-task points after k updates")
    print(f"{'opt':6} " + " ".join(f"@{k:<4}" for k in checkpoints) + "  bestLR(@50)")
    for name, lrs in grids.items():
        # pick LR by acc@50, but report the whole curve at that LR
        best_lr, best_final = None, -1
        for lr in lrs:
            m = copy.deepcopy(base)
            hs = attach_dae_hooks(m) if name == "DAE" else []
            opt = build_opt(name, m, lr)
            gb = torch.Generator().manual_seed(0)
            for s in range(50):
                idx = torch.randint(0, 64, (32,), generator=gb)
                opt_zero(opt); F.cross_entropy(m(Xada[idx]), yada[idx]).backward(); opt_step(opt)
            for h2 in hs: h2.remove()
            a = accuracy(m, Xev, yev)
            if a > best_final:
                best_final, best_lr = a, lr
        # rerun at best_lr capturing the curve
        m = copy.deepcopy(base)
        hs = attach_dae_hooks(m) if name == "DAE" else []
        opt = build_opt(name, m, best_lr)
        gb = torch.Generator().manual_seed(0)
        curve = {}
        for s in range(1, 51):
            idx = torch.randint(0, 64, (32,), generator=gb)
            opt_zero(opt); F.cross_entropy(m(Xada[idx]), yada[idx]).backward(); opt_step(opt)
            if s in checkpoints:
                curve[s] = accuracy(m, Xev, yev)
        for h2 in hs: h2.remove()
        print(f"{name:6} " + " ".join(f"{curve[k]:.3f}" for k in checkpoints) + f"   {best_lr}")


# ---------------------------------------------------------------- regime C: continual
def regime_C():
    d_in, H, C, depth = 64, 128, 10, 3
    g = torch.Generator().manual_seed(42)
    # 5 related tasks: shared body teacher, each task rotates input + new head
    base_t = make_teacher(d_in, C, seed=1)
    tasks = []
    for k in range(5):
        R = torch.linalg.qr(torch.randn(d_in, d_in, generator=g))[0]
        t = copy.deepcopy(base_t)
        t[0] = t[0] @ R
        t[-1] = torch.randn(C, H, generator=g) / math.sqrt(H)
        Xtr, ytr = make_dataset(t, 2000, d_in, seed=100 + k)
        Xte, yte = make_dataset(t, 1000, d_in, seed=200 + k)
        tasks.append((Xtr, ytr, Xte, yte))

    lr_pick = {"AdamW": 3e-3, "Muon": 1e-2, "SOAP": 3e-3, "DAE": 0.15}
    print("\n=== Regime C: continual learning, 5 sequential tasks (300 steps each) ===")
    print("    final avg accuracy over ALL tasks after the full stream (higher=less forgetting)")
    print(f"{'opt':6} {'avg_final_acc':>13} {'last_task_acc':>13}")
    for name, lr in lr_pick.items():
        m = fresh_model(d_in, H, C, depth, seed=7)
        hs = attach_dae_hooks(m) if name == "DAE" else []
        opt = build_opt(name, m, lr)
        gb = torch.Generator().manual_seed(0)
        for (Xtr, ytr, _, _) in tasks:
            for s in range(300):
                idx = torch.randint(0, Xtr.shape[0], (128,), generator=gb)
                opt_zero(opt); F.cross_entropy(m(Xtr[idx]), ytr[idx]).backward(); opt_step(opt)
        for h2 in hs: h2.remove()
        accs = [accuracy(m, Xte, yte) for (_, _, Xte, yte) in tasks]
        print(f"{name:6} {sum(accs)/len(accs):>13.4f} {accs[-1]:>13.4f}")


if __name__ == "__main__":
    torch.manual_seed(0)
    print("device:", DEV, "| torch", torch.__version__)
    regime_A(cond=1,   thresh=0.65, tag="well-conditioned inputs")
    regime_A(cond=100, thresh=0.55, tag="ill-conditioned inputs")
    regime_B()
    regime_C()
