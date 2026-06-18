"""
FAT-Muon ablation ladder on the same char-level nanoGPT.
Reference (from char_gpt_bench): AdamW 1.747 | Muon 1.654 | SOAP 1.638.

Ladder (each rung adds one component), all with AdamW side-opt on embed/head/norm:
  Muon-base, +rowcol, +trust, +rowcol+trust, FAT-Muon-C (=+clip), FAT-C+DAEgate
"""
import time, torch
import char_gpt_bench as C
from optimizers3 import FATMuon, attach_input_hooks

torch.set_num_threads(4)

LADDER = [
    ("Muon-base",       dict(rowcol=False, trust=False, clip=False, dae=False)),
    ("+rowcol",         dict(rowcol=True,  trust=False, clip=False, dae=False)),
    ("+trust",          dict(rowcol=False, trust=True,  clip=False, dae=False)),
    ("+rowcol+trust",   dict(rowcol=True,  trust=True,  clip=False, dae=False)),
    ("FAT-Muon-C",      dict(rowcol=True,  trust=True,  clip=True,  dae=False)),
    ("FAT-C+DAEgate",   dict(rowcol=True,  trust=True,  clip=True,  dae=True)),
]
LRS = [0.01, 0.02, 0.04]
STEPS, BS = 1500, 32
CK = [300, 600, 1000, 1500]


def run(flags, lr, steps=STEPS):
    model = C.GPT(C.V, seed=0)
    mats = model.matrix_params(); mids = {id(p) for p in mats}
    rest = [p for p in model.parameters() if id(p) not in mids]
    need = flags["trust"] or flags["dae"]
    hs = attach_input_hooks(model) if need else []
    opt = FATMuon(mats, lr=lr, wd=0.1, **flags)
    aux = torch.optim.AdamW(rest, lr=3e-3)
    g = torch.Generator().manual_seed(1); ge = torch.Generator().manual_seed(7)
    curve, t0 = {}, time.perf_counter()
    for s in range(1, steps + 1):
        x, y = C.get_batch("train", BS, g)
        model.zero_grad(set_to_none=True)
        model(x, y)[1].backward()
        opt.step(); aux.step()
        if s in CK:
            curve[s] = C.val_loss(model, ge)
    dt = time.perf_counter() - t0
    for h in hs: h.remove()
    return curve, dt, opt.diag


def main():
    print(f"FAT-Muon ladder | char-GPT {STEPS} steps bs={BS}")
    print("ref: AdamW 1.747 | Muon 1.654 | SOAP 1.638 (lower val loss better)\n")
    print(f"{'variant':16} {'bestLR':>7} " + " ".join(f"@{c:<5}" for c in CK) + f"{'final':>7} {'sec':>6}  note")
    for name, flags in LADDER:
        best = None
        for lr in LRS:
            curve, dt, diag = run(flags, lr)
            if best is None or curve[STEPS] < best[1]:
                best = (lr, curve[STEPS], curve, dt, diag)
        lr, fin, curve, dt, diag = best
        note = ""
        if flags["dae"] and "dae_score" in diag:
            note = f"daeScore={diag['dae_score']:.2f} gamma={diag['dae_gamma']:.2f}"
        print(f"{name:16} {lr:>7} " + " ".join(f"{curve[c]:.3f}" for c in CK) +
              f" {fin:.3f} {dt:>6.1f}  {note}", flush=True)


if __name__ == "__main__":
    main()
