"""
Fine-tune SmolLM2-135M (real pretrained) on a domain corpus — all on MPS.
Compare AdamW vs Muon vs DAE on adaptation speed (val loss vs steps).

Muon/DAE precondition the transformer block matrices (q/k/v/o/gate/up/down_proj);
embeddings, lm_head, norms go to an AdamW side-optimizer. AdamW is pure.
(SOAP omitted: its eigh is unimplemented on MPS and O(d^3) on a 49k-vocab head is
infeasible on this hardware.)

Hypothesis under test: DAE = fast behavioral edit -> faster early adaptation when
editing a pretrained model (the regime DAE won on synthetic + MNIST adaptation).
"""
import time, math, torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from optimizers import Muon
from optimizers2 import EditOpt

torch.manual_seed(0)
DEV = "mps"
NAME = "HuggingFaceTB/SmolLM2-135M"
BLOCK_KEYS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

tok = AutoTokenizer.from_pretrained(NAME)
_base = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32)
INIT_SD = {k: v.clone() for k, v in _base.state_dict().items()}   # pristine weights

# ---------------- data: tinyshakespeare as the fine-tune domain
text = open("tinyshakespeare.txt").read()
ids = tok(text, return_tensors="pt").input_ids[0]
n = int(0.9 * len(ids)); train_ids, val_ids = ids[:n], ids[n:]
SEQ = 256

def get_batch(split, bs, g):
    d = train_ids if split == "train" else val_ids
    ix = torch.randint(0, len(d) - SEQ - 1, (bs,), generator=g)
    x = torch.stack([d[i:i + SEQ] for i in ix])
    return x.to(DEV)

@torch.no_grad()
def val_loss(model, g):
    model.eval(); tot = 0.0
    for _ in range(12):
        x = get_batch("val", 8, g)
        tot += model(x, labels=x).loss.item()
    model.train(); return tot / 12

# ---------------- model + optimizer wiring
def fresh_model():
    m = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32)
    m.load_state_dict(INIT_SD)
    return m.to(DEV)

def block_linears(model):
    mods = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(k in name for k in BLOCK_KEYS):
            mods.append(mod)
    return mods

def attach_A_hooks(mods):
    handles = []
    for lin in mods:
        def hook(mod, inp, out, w=lin.weight):
            x = inp[0].reshape(-1, inp[0].shape[-1])
            w._A = (x.T @ x) / x.shape[0]
        handles.append(lin.register_forward_hook(hook))
    return handles

def build(name, model, lr):
    mods = block_linears(model)
    mats = [m.weight for m in mods]
    mids = {id(p) for p in mats}
    rest = [p for p in model.parameters() if id(p) not in mids and p.requires_grad]
    if name == "AdamW":
        return torch.optim.AdamW(model.parameters(), lr=lr), None, []
    if name == "Muon":
        return Muon(mats, lr=lr), torch.optim.AdamW(rest, lr=2e-5), []
    if name == "DAE":
        hs = attach_A_hooks(mods)
        opt = EditOpt(mats, [], lr=lr, lam=1.0, two_sided=False, trust=0.05, momentum=0.9)
        return opt, torch.optim.AdamW(rest, lr=2e-5), hs

def run(name, lr, steps, bs, ckpts):
    model = fresh_model()
    opt, aux, hs = build(name, model, lr)
    g = torch.Generator().manual_seed(1); gv = torch.Generator().manual_seed(7)
    curve = {0: val_loss(model, gv)}
    t0 = time.time()
    for s in range(1, steps + 1):
        x = get_batch("train", bs, g)
        model.zero_grad(set_to_none=True)
        model(x, labels=x).loss.backward()
        opt.step()
        if aux: aux.step()
        if s in ckpts:
            curve[s] = val_loss(model, gv)
    torch.mps.synchronize()
    dt = time.time() - t0
    for h in hs: h.remove()
    del model, opt
    torch.mps.empty_cache()
    return curve, dt

if __name__ == "__main__":
    STEPS, BS = 80, 4
    CK = [20, 40, 80]
    base_val = val_loss(_base.to(DEV), torch.Generator().manual_seed(7))
    print(f"SmolLM2-135M fine-tune on tinyshakespeare | MPS | seq{SEQ} bs{BS} {STEPS} steps")
    print(f"pretrained val loss (step 0): {base_val:.4f}\n")
    print(f"{'opt':6} {'lr':>7} " + "  ".join(f"@{c:<4}" for c in [0] + CK) + f"  {'sec':>5}")
    GRID = {"AdamW": [5e-5, 2e-4], "Muon": [1e-3, 4e-3], "DAE": [0.05, 0.2]}
    for name, lrs in GRID.items():
        for lr in lrs:
            curve, dt = run(name, lr, STEPS, BS, CK)
            print(f"{name:6} {lr:>7} " + "  ".join(f"{curve[c]:.3f}" for c in [0] + CK) +
                  f"  {dt:>5.0f}", flush=True)
