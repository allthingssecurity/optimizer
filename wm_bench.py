"""
Bulletproof matched table + graft ablation on nanoGPT, 3 seeds, with wall-clock.
Same model/data/harness for every optimizer.
"""
import statistics as st, time, torch
import char_gpt_bench as C
from weighted_muon import WeightedMuon
from optimizers import SOAP

STEPS = 1500
SEEDS = [0, 1, 2]


def make(model):
    mats = model.matrix_params(); mids = {id(p) for p in mats}
    rest = [p for p in model.parameters() if id(p) not in mids]
    return mats, rest


def run(name, cfg, lr, seed):
    model = C.GPT(C.V, seed=seed)
    mats, rest = make(model)
    aux = None
    if name == "AdamW":
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
    elif name == "SOAP":
        opt = SOAP(model.parameters(), lr=lr)
    else:  # weighted-muon family (incl Muon = a0)
        opt = WeightedMuon(mats, lr=lr, **cfg)
        aux = torch.optim.AdamW(rest, lr=3e-3)
    g = torch.Generator().manual_seed(1 + seed); ge = torch.Generator().manual_seed(7)
    t0 = time.perf_counter()
    for s in range(STEPS):
        x, y = C.get_batch("train", 32, g)
        model.zero_grad(set_to_none=True); model(x, y)[1].backward()
        opt.step()
        if aux: aux.step()
    return C.val_loss(model, ge), time.perf_counter() - t0


def best(name, cfg, lrs):
    bestv = None
    for lr in lrs:
        vals, secs = [], []
        for sd in SEEDS:
            v, dt = run(name, cfg, lr, sd); vals.append(v); secs.append(dt)
        mean = st.mean(vals)
        if bestv is None or mean < bestv[0]:
            bestv = (mean, st.pstdev(vals), lr, st.mean(secs))
    return bestv


CONFIGS = [
    ("AdamW",          None,                                          [1e-3]),
    ("Muon",           dict(a=0.0),                                   [0.005]),
    ("SOAP",           None,                                          [1e-3]),
    ("WM a0.5",        dict(a=0.5, side="both"),                      [0.01]),
    ("WM+graft-muon",  dict(a=0.5, side="both", graft="muon"),        [0.005, 0.01]),
    ("WM+graft-adam",  dict(a=0.5, side="both", graft="adam"),        [3e-4, 1e-3]),
    ("WM+warmup50",    dict(a=0.5, side="both", warmup_T=50),         [0.01, 0.02]),
]

if __name__ == "__main__":
    print(f"Matched nanoGPT table | {STEPS} steps | 3 seeds | val loss + wall-clock")
    print(f"{'config':16} {'mean±sd':>14} {'bestLR':>7} {'sec':>6}")
    for name, cfg, lrs in CONFIGS:
        mean, sd, lr, sec = best(name, cfg, lrs)
        print(f"{name:16} {mean:.4f}±{sd:.4f}  {lr:>7} {sec:>6.1f}", flush=True)
