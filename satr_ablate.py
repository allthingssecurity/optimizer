"""
Sharpen the Weighted-Muon claim: which normalization does the work, and what exponent?
  - exponent sweep a in {0, 0.125, 0.25, 0.5}, both-sided
  - side ablation at a=0.25: row-only (A), col-only (B), both
nanoGPT, 2-seed mean (the gap is ~1% so seeds matter). Ref: Muon 1.646±0.007.
"""
import statistics as st, torch
import char_gpt_bench as C
from satr import SATRMuon

STEPS = 1500
LRS = [0.005, 0.01]
SEEDS = [0, 1]


def run(flags, lr, seed):
    m = C.GPT(C.V, seed=seed); mats = m.matrix_params(); mids = {id(p) for p in mats}
    rest = [p for p in m.parameters() if id(p) not in mids]
    opt = SATRMuon(mats, lr=lr, **flags); aux = torch.optim.AdamW(rest, lr=3e-3)
    g = torch.Generator().manual_seed(1 + seed); ge = torch.Generator().manual_seed(7)
    for s in range(STEPS):
        x, y = C.get_batch("train", 32, g)
        m.zero_grad(set_to_none=True); m(x, y)[1].backward(); opt.step(); aux.step()
    return C.val_loss(m, ge)


def best(flags):
    """min over LR of the 2-seed mean."""
    bestv = None
    for lr in LRS:
        vals = [run(flags, lr, sd) for sd in SEEDS]
        mean = st.mean(vals)
        if bestv is None or mean < bestv[0]:
            bestv = (mean, st.pstdev(vals), lr)
    return bestv


CONFIGS = [
    ("a=0 (Muon)",     dict(a=0.0,   weighted=False, side="both")),
    ("a=0.125 both",   dict(a=0.125, weighted=True,  side="both")),
    ("a=0.25 both",    dict(a=0.25,  weighted=True,  side="both")),
    ("a=0.5 both",     dict(a=0.5,   weighted=True,  side="both")),
    ("a=0.25 row(A)",  dict(a=0.25,  weighted=True,  side="row")),
    ("a=0.25 col(B)",  dict(a=0.25,  weighted=True,  side="col")),
]

if __name__ == "__main__":
    print("Weighted-Muon exponent/side ablation | nanoGPT | 2-seed mean val loss")
    print(f"{'config':16} {'mean±sd':>14} {'bestLR':>7}")
    for name, flags in CONFIGS:
        mean, sd, lr = best(flags)
        print(f"{name:16} {mean:.4f}±{sd:.4f}  {lr:>7}", flush=True)
