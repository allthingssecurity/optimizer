"""
Round-2 head-to-head. New optimizers (K-DAE, P-DAE, PT-DAE, AdamW+DAE-burst)
with proper continual-learning metrics and two extra regimes (replay, noisy).

Metrics in continual regimes:
  final_avg : mean accuracy over ALL tasks at the end of the stream
  plastic   : mean acc on each task right after training it   (new-task plasticity)
  forget    : mean drop from each task's best acc to its final acc (lower=better)
  bwt       : backward transfer = mean(final_acc - just-learned acc)
"""
import copy, math, torch
import torch.nn as nn
import torch.nn.functional as F
from bench import (make_teacher, make_dataset, make_cov_sqrt, MLP, fresh_model, accuracy)
from optimizers import SOAP, Muon
from optimizers2 import EditOpt

torch.set_num_threads(4)
DEV, DT = "cpu", torch.float32
EDIT = {"DAE", "K-DAE", "P-DAE", "PT-DAE"}


# ---------------------------------------------------------------- hooks: capture _A and _S
def attach_AS_hooks(model):
    handles = []
    for lin in model.modules():
        if isinstance(lin, nn.Linear):
            def fwd(mod, inp, out, w=lin.weight):
                x = inp[0].reshape(-1, inp[0].shape[-1])
                w._A = (x.T @ x) / x.shape[0]
            def bwd(mod, gi, go, w=lin.weight):
                e = go[0].reshape(-1, go[0].shape[-1]) * go[0].shape[0]   # de-mean the 1/B
                w._S = (e.T @ e) / e.shape[0]
            handles.append(lin.register_forward_hook(fwd))
            handles.append(lin.register_full_backward_hook(bwd))
    return handles


def accumulate_input_cov(model, X):
    cov, handles = {}, []
    for lin in model.modules():
        if isinstance(lin, nn.Linear):
            def fwd(mod, inp, out, w=lin.weight):
                x = inp[0].reshape(-1, inp[0].shape[-1])
                cov[id(w)] = cov.get(id(w), 0) + (x.T @ x) / x.shape[0]
            handles.append(lin.register_forward_hook(fwd))
    with torch.no_grad():
        model(X)
    for h in handles:
        h.remove()
    return cov


def build_edit(method, model, lr, trust=0.5):
    w2 = [l.weight for l in model.modules() if isinstance(l, nn.Linear)]
    others = [p for n, p in model.named_parameters() if not n.endswith("weight")]
    two = method in ("K-DAE", "PT-DAE")
    return EditOpt(w2, others, lr=lr, lam=1.0, two_sided=two,
                   trust=trust, momentum=0.9 if not two else 0.0, precond_freq=10)


# ============================================================ Regime A: bulk + bursts
def regime_A():
    d_in, H, C, depth = 64, 128, 10, 3
    teach = make_teacher(d_in, C, seed=1)
    csq = make_cov_sqrt(d_in, 50, seed=11)
    Xtr, ytr = make_dataset(teach, 8000, d_in, seed=2, cov_sqrt=csq)
    Xte, yte = make_dataset(teach, 4000, d_in, seed=3, cov_sqrt=csq)
    steps, bs, thresh = 1200, 256, 0.60
    grids = {"AdamW": [1e-3, 3e-3], "DAE": [0.05, 0.15],
             "K-DAE": [0.05, 0.15, 0.4], "burst": [1e-3, 3e-3]}
    print(f"\n=== Regime A: bulk (input cond=50, {steps} steps) ===")
    print(f"{'opt':8} {'bestLR':>7} {'test_acc':>8} {'steps>=%.2f'%thresh:>11}")
    for name, lrs in grids.items():
        best = None
        for lr in lrs:
            m = fresh_model(d_in, H, C, depth, seed=7)
            hs = attach_AS_hooks(m)
            if name == "AdamW":
                opt = torch.optim.AdamW(m.parameters(), lr=lr); edit = None
            elif name == "burst":
                opt = torch.optim.AdamW(m.parameters(), lr=lr)
                edit = build_edit("DAE", m, 0.1)
            else:
                opt = build_edit(name, m, lr); edit = None
            g = torch.Generator().manual_seed(123); stt = None
            for s in range(steps):
                idx = torch.randint(0, 8000, (bs,), generator=g)
                m.zero_grad(set_to_none=True)
                F.cross_entropy(m(Xtr[idx]), ytr[idx]).backward()
                if name == "burst" and (s + 1) % 10 == 0:
                    edit.step()
                else:
                    opt.step()
                if stt is None and (s + 1) % 25 == 0 and accuracy(m, Xte, yte) >= thresh:
                    stt = s + 1
            for h in hs: h.remove()
            acc = accuracy(m, Xte, yte)
            if best is None or acc > best[1]:
                best = (lr, acc, stt)
        print(f"{name:8} {best[0]:>7} {best[1]:>8.4f} {(str(best[2]) if best[2] else '>'+str(steps)):>11}")


# ============================================================ continual core
def make_task_stream(n_tasks=5, d_in=64, H=128, C=10, seed=42):
    g = torch.Generator().manual_seed(seed)
    base_t = make_teacher(d_in, C, seed=1)
    tasks = []
    for k in range(n_tasks):
        R = torch.linalg.qr(torch.randn(d_in, d_in, generator=g))[0]
        t = copy.deepcopy(base_t); t[0] = t[0] @ R
        t[-1] = torch.randn(C, H, generator=g) / math.sqrt(H)
        Xtr, ytr = make_dataset(t, 2000, d_in, seed=100 + k)
        Xte, yte = make_dataset(t, 1000, d_in, seed=200 + k)
        tasks.append((Xtr, ytr, Xte, yte))
    return tasks


def run_continual(method, tasks, lr, tau=0.1, replay=0, steps=300, bs=128, noisy=0.0):
    d_in, H, C, depth = 64, 128, 10, 3
    m = fresh_model(d_in, H, C, depth, seed=7)
    lins = [l for l in m.modules() if isinstance(l, nn.Linear)]
    head_wid = id(lins[-1].weight)         # task-specific head: never protect it
    use_edit = method in EDIT
    hs = attach_AS_hooks(m) if use_edit else []
    if use_edit:
        opt = build_edit(method, m, lr)
    elif method == "AdamW":
        opt = torch.optim.AdamW(m.parameters(), lr=lr)
    cov_running = {}
    buf_X, buf_y = [], []
    K = len(tasks)
    accM = torch.zeros(K, K)
    g = torch.Generator().manual_seed(0)
    for k, (Xtr, ytr, _, _) in enumerate(tasks):
        Ytr = ytr.clone()
        if noisy > 0:                                  # label noise on the new task
            nf = int(noisy * len(Ytr)); ridx = torch.randperm(len(Ytr), generator=g)[:nf]
            Ytr[ridx] = torch.randint(0, C, (nf,), generator=g)
        for s in range(steps):
            idx = torch.randint(0, Xtr.shape[0], (bs,), generator=g)
            xb, yb = Xtr[idx], Ytr[idx]
            if replay and buf_X:                       # mix in replay samples
                rb = torch.cat(buf_X); ry = torch.cat(buf_y)
                ri = torch.randint(0, rb.shape[0], (bs // 2,), generator=g)
                xb = torch.cat([xb, rb[ri]]); yb = torch.cat([yb, ry[ri]])
            m.zero_grad(set_to_none=True)
            F.cross_entropy(m(xb), yb).backward()
            opt.step()
        # after task k: record acc on all tasks
        for j, (_, _, Xte, yte) in enumerate(tasks):
            accM[k, j] = accuracy(m, Xte, yte)
        # update anti-forget projection from accumulated activations
        if method in ("P-DAE", "PT-DAE"):
            cov = accumulate_input_cov(m, Xtr[:1000])
            for wid, Cv in cov.items():
                if wid == head_wid:                    # keep head fully plastic
                    continue
                cov_running[wid] = cov_running.get(wid, 0) + Cv
            opt.set_projection(cov_running, tau)
        if replay:
            ridx = torch.randperm(Xtr.shape[0], generator=g)[:replay]
            buf_X.append(Xtr[ridx]); buf_y.append(Ytr[ridx])
    for h in hs: h.remove()
    final_avg = accM[K - 1].mean().item()
    plastic = torch.tensor([accM[i, i] for i in range(K)]).mean().item()
    best_per = accM.max(0).values
    forget = torch.tensor([(best_per[j] - accM[K - 1, j]) for j in range(K - 1)]).mean().item()
    bwt = torch.tensor([(accM[K - 1, j] - accM[j, j]) for j in range(K - 1)]).mean().item()
    return dict(final_avg=final_avg, plastic=plastic, forget=forget, bwt=bwt,
                last=accM[K - 1, K - 1].item())


def regime_continual(tag, replay=0, noisy=0.0):
    tasks = make_task_stream()
    print(f"\n=== Regime {tag} (replay={replay}, label_noise={noisy}) ===")
    print(f"{'opt':14} {'final_avg':>9} {'plastic':>8} {'forget':>7} {'bwt':>7}")
    for name, kw in [("AdamW", dict(lr=3e-3)), ("DAE", dict(lr=0.15))]:
        r = run_continual(name, tasks, replay=replay, noisy=noisy, **kw)
        print(f"{name:14} {r['final_avg']:>9.4f} {r['plastic']:>8.4f} "
              f"{r['forget']:>7.4f} {r['bwt']:>7.4f}")
    for name in ("P-DAE", "PT-DAE"):
        for tau in (0.1, 0.5, 2.0):                    # tradeoff knob: low=protect hard
            r = run_continual(name, tasks, lr=0.15, tau=tau, replay=replay, noisy=noisy)
            print(f"{name+' τ='+str(tau):14} {r['final_avg']:>9.4f} {r['plastic']:>8.4f} "
                  f"{r['forget']:>7.4f} {r['bwt']:>7.4f}")


# ============================================================ Regime B/E: few-shot
def regime_fewshot(tag, label_noise=0.0):
    d_in, H, C, depth = 64, 128, 10, 3
    teach0 = make_teacher(d_in, C, seed=1)
    g = torch.Generator().manual_seed(99)
    A = torch.randn(d_in, d_in, generator=g); R = torch.matrix_exp(0.25 * (A - A.T))
    teach1 = copy.deepcopy(teach0); teach1[0] = teach1[0] @ R
    teach1[-1] = 0.5 * teach1[-1] + 0.5 * torch.randn_like(teach1[-1]) / math.sqrt(H)
    Xpre, ypre = make_dataset(teach0, 8000, d_in, seed=2)
    Xada, yada = make_dataset(teach1, 64, d_in, seed=5)
    Xev, yev = make_dataset(teach1, 2000, d_in, seed=6)
    if label_noise > 0:
        nf = int(label_noise * 64); ridx = torch.randperm(64, generator=g)[:nf]
        yada = yada.clone(); yada[ridx] = torch.randint(0, C, (nf,), generator=g)
    base = fresh_model(d_in, H, C, depth, seed=7)
    o = torch.optim.AdamW(base.parameters(), lr=3e-3); gg = torch.Generator().manual_seed(1)
    for _ in range(1500):
        idx = torch.randint(0, 8000, (256,), generator=gg)
        o.zero_grad(); F.cross_entropy(base(Xpre[idx]), ypre[idx]).backward(); o.step()

    grids = {"AdamW": [3e-3, 1e-2, 3e-2], "DAE": [0.05, 0.2, 0.6],
             "K-DAE": [0.05, 0.2, 0.6]}
    cps = [5, 10, 50]
    print(f"\n=== Regime {tag}: few-shot adaptation (label_noise={label_noise}) ===")
    print(f"{'opt':8} " + " ".join(f"@{k:<4}" for k in cps) + " bestLR")
    for name, lrs in grids.items():
        best_lr, best_final = None, -1
        for lr in lrs:
            m = copy.deepcopy(base); hs = attach_AS_hooks(m) if name in EDIT else []
            opt = (build_edit(name, m, lr) if name in EDIT
                   else torch.optim.AdamW(m.parameters(), lr=lr))
            gb = torch.Generator().manual_seed(0)
            for s in range(50):
                idx = torch.randint(0, 64, (32,), generator=gb)
                m.zero_grad(set_to_none=True); F.cross_entropy(m(Xada[idx]), yada[idx]).backward(); opt.step()
            for h in hs: h.remove()
            a = accuracy(m, Xev, yev)
            if a > best_final: best_final, best_lr = a, lr
        m = copy.deepcopy(base); hs = attach_AS_hooks(m) if name in EDIT else []
        opt = (build_edit(name, m, best_lr) if name in EDIT
               else torch.optim.AdamW(m.parameters(), lr=best_lr))
        gb = torch.Generator().manual_seed(0); curve = {}
        for s in range(1, 51):
            idx = torch.randint(0, 64, (32,), generator=gb)
            m.zero_grad(set_to_none=True); F.cross_entropy(m(Xada[idx]), yada[idx]).backward(); opt.step()
            if s in cps: curve[s] = accuracy(m, Xev, yev)
        for h in hs: h.remove()
        print(f"{name:8} " + " ".join(f"{curve[k]:.3f}" for k in cps) + f"  {best_lr}")


if __name__ == "__main__":
    torch.manual_seed(0)
    print("device:", DEV, "| torch", torch.__version__)
    regime_A()
    regime_fewshot("B", label_noise=0.0)
    regime_fewshot("E", label_noise=0.25)
    regime_continual("C", replay=0)
    regime_continual("D", replay=64)
