"""
SATR-Muon ablation ladder on char-level nanoGPT (clean Muon baseline = 1.645-1.654).
Gate: if Weighted-Muon doesn't beat Muon, the headline is "Muon's polar is the
dominant ingredient" and the rest is informational.
"""
import time, torch
import char_gpt_bench as C
from satr import SATRMuon
from optimizers3 import attach_input_hooks

torch.set_num_threads(4)
STEPS, BS = 1500, 32
CK = [600, 1500]
LRS = [0.005, 0.01, 0.02]

LADDER = [
    ("Muon(a=0)",        dict(a=0.0, weighted=False, tangent=False, radial=False, trust=False)),
    ("Weighted",         dict(a=0.25, weighted=True, tangent=False, radial=False, trust=False)),
    ("Tangent+Weighted", dict(a=0.25, weighted=True, tangent=True,  radial=True,  trust=False)),
    ("SATR-Muon",        dict(a=0.25, weighted=True, tangent=True,  radial=True,  trust=True)),
]


def run(flags, lr):
    model = C.GPT(C.V, seed=0)
    mats = model.matrix_params(); mids = {id(p) for p in mats}
    rest = [p for p in model.parameters() if id(p) not in mids]
    hs = attach_input_hooks(model) if flags["trust"] else []
    opt = SATRMuon(mats, lr=lr, wd=0.1 if flags["radial"] else 0.0, tau=0.05, **flags)
    aux = torch.optim.AdamW(rest, lr=3e-3)
    g = torch.Generator().manual_seed(1); ge = torch.Generator().manual_seed(7)
    curve, t0 = {}, time.perf_counter()
    for st in range(1, STEPS + 1):
        x, y = C.get_batch("train", BS, g)
        model.zero_grad(set_to_none=True); model(x, y)[1].backward()
        opt.step(); aux.step()
        if st in CK: curve[st] = C.val_loss(model, ge)
    for h in hs: h.remove()
    return curve, time.perf_counter() - t0


def main():
    print("SATR-Muon ladder | char-GPT | ref: AdamW 1.747 | Muon 1.654 | SOAP 1.638\n")
    print(f"{'variant':18} {'bestLR':>7} {'@600':>6} {'final':>7} {'sec':>6}")
    for name, flags in LADDER:
        best = None
        for lr in LRS:
            curve, dt = run(flags, lr)
            if best is None or curve[STEPS] < best[1]:
                best = (lr, curve[STEPS], curve, dt)
        lr, fin, curve, dt = best
        print(f"{name:18} {lr:>7} {curve[600]:>6.3f} {fin:>7.3f} {dt:>6.1f}", flush=True)


if __name__ == "__main__":
    main()
