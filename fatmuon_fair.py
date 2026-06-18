"""
Fair test: build FAT components ON TOP of canonical Muon scaling (√(rows/cols), wd=0),
so 'Muon-canon' reproduces real Muon (~1.654). Then ask: do trust / clip add anything
beyond a correctly-scaled Muon?
"""
import time, torch
import char_gpt_bench as C
from optimizers3 import FATMuon, attach_input_hooks

torch.set_num_threads(4)
STEPS, BS = 1500, 32
CK = [600, 1500]
VARIANTS = [
    ("Muon-canon",    dict(trust=False, clip=False)),
    ("+trust",        dict(trust=True,  clip=False)),
    ("+clip",         dict(trust=False, clip=True)),
    ("+trust+clip",   dict(trust=True,  clip=True)),
]
LRS = [0.005, 0.01, 0.02]


def run(flags, lr):
    model = C.GPT(C.V, seed=0)
    mats = model.matrix_params(); mids = {id(p) for p in mats}
    rest = [p for p in model.parameters() if id(p) not in mids]
    hs = attach_input_hooks(model) if flags["trust"] else []
    opt = FATMuon(mats, lr=lr, wd=0.0, base_scale="muon", rowcol=False, dae=False, **flags)
    aux = torch.optim.AdamW(rest, lr=3e-3)
    g = torch.Generator().manual_seed(1); ge = torch.Generator().manual_seed(7)
    curve, t0 = {}, time.perf_counter()
    for s in range(1, STEPS + 1):
        x, y = C.get_batch("train", BS, g)
        model.zero_grad(set_to_none=True); model(x, y)[1].backward()
        opt.step(); aux.step()
        if s in CK: curve[s] = C.val_loss(model, ge)
    for h in hs: h.remove()
    return curve, time.perf_counter() - t0


def main():
    print("FAT-on-canonical-Muon | ref: Muon 1.654 | SOAP 1.638 | AdamW 1.747\n")
    print(f"{'variant':14} {'bestLR':>7} {'@600':>6} {'final':>7} {'sec':>6}")
    for name, flags in VARIANTS:
        best = None
        for lr in LRS:
            curve, dt = run(flags, lr)
            if best is None or curve[STEPS] < best[1]:
                best = (lr, curve[STEPS], curve, dt)
        lr, fin, curve, dt = best
        print(f"{name:14} {lr:>7} {curve[600]:>6.3f} {fin:>7.3f} {dt:>6.1f}", flush=True)


if __name__ == "__main__":
    main()
