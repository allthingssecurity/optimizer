"""Push the exponent past 0.5 (best at edge of last grid) and confirm row-side
dominance there. nanoGPT, 2-seed mean. Ref: Muon 1.642, a=0.5 both 1.602."""
import statistics as st, torch
import char_gpt_bench as C
from satr import SATRMuon

STEPS = 1500
LRS = [0.01, 0.02]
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
    bv = None
    for lr in LRS:
        vals = [run(flags, lr, sd) for sd in SEEDS]
        mean = st.mean(vals)
        if bv is None or mean < bv[0]:
            bv = (mean, st.pstdev(vals), lr)
    return bv


CONFIGS = [
    ("a=0.5 both",   dict(a=0.5,  weighted=True, side="both")),
    ("a=0.75 both",  dict(a=0.75, weighted=True, side="both")),
    ("a=1.0 both",   dict(a=1.0,  weighted=True, side="both")),
    ("a=0.5 row",    dict(a=0.5,  weighted=True, side="row")),
    ("a=0.75 row",   dict(a=0.75, weighted=True, side="row")),
    ("a=1.0 row",    dict(a=1.0,  weighted=True, side="row")),
]

if __name__ == "__main__":
    print("Exponent>=0.5 sweep | nanoGPT 2-seed mean | ref Muon 1.642")
    print(f"{'config':14} {'mean±sd':>14} {'bestLR':>7}")
    for name, flags in CONFIGS:
        mean, sd, lr = best(flags)
        print(f"{name:14} {mean:.4f}±{sd:.4f}  {lr:>7}", flush=True)
