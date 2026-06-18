"""
FAT-Muon = Function-space Adaptive Trust Muon (+ optional clip + gated DAE).

One class, per-component toggles, so the ablation ladder is clean:
  rowcol : diag(r)^-a · O · diag(c)^-b   (NorMuon-style neuron/feature adaptive mag)
  trust  : scale so RMS(ΔW·H) ≈ τ·RMS(W·H)  (control behavioral change, not ||ΔW||)
  clip   : coordinate cap ρ/(√v+ε)         (Sophia/Adam-style outlier control)
  dae    : + γ·(G·(HHᵀ+λI)⁻¹), γ=σ(k(corr_score-thr))  (only fires on bad input cov)

Operates on 2D matrices only; embeddings/head/norms/biases go to an AdamW aux
optimizer (built in the bench). Needs forward hooks that stash H on each weight.
"""
import torch
from optimizers import zeropower_via_newtonschulz5


def attach_input_hooks(model):
    """Stash each Linear's input H (shape [in, N]) on its weight for trust/DAE."""
    import torch.nn as nn
    handles = []
    for lin in model.modules():
        if isinstance(lin, nn.Linear):
            def hook(mod, inp, out, w=lin.weight):
                w._H = inp[0].reshape(-1, inp[0].shape[-1]).T.detach()   # [in, N]
            handles.append(lin.register_forward_hook(hook))
    return handles


class FATMuon:
    def __init__(self, matrices, lr=0.02, beta1=0.95, beta2=0.95, eps=1e-8,
                 ns_steps=5, wd=0.1, rowcol=False, trust=False, clip=False, dae=False,
                 base_scale="rms", adapt_power=0.25, trust_tau=0.03, trust_min=0.05,
                 trust_max=2.0, clip_rho=1.0, dae_lam=1.0, dae_thr=0.3, dae_k=10.0):
        self.base_scale = base_scale       # "rms" or "muon" (canonical √(rows/cols))
        self.P = [p for p in matrices if p.requires_grad and p.ndim == 2]
        self.lr, self.b1, self.b2, self.eps, self.ns = lr, beta1, beta2, eps, ns_steps
        self.wd = wd
        self.rowcol, self.trust, self.clip, self.dae = rowcol, trust, clip, dae
        self.a, self.tau = adapt_power, trust_tau
        self.smin, self.smax, self.rho = trust_min, trust_max, clip_rho
        self.lam, self.thr, self.k = dae_lam, dae_thr, dae_k
        self.st = {id(p): dict(m=torch.zeros_like(p), v=torch.zeros_like(p),
                               r=torch.zeros(p.size(0)), c=torch.zeros(p.size(1)))
                   for p in self.P}
        self.diag = {}     # last-step diagnostics

    @torch.no_grad()
    def step(self):
        for p in self.P:
            if p.grad is None:
                continue
            g, s = p.grad, self.st[id(p)]
            s["m"].mul_(self.b1).add_(g, alpha=1 - self.b1)
            s["v"].mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            s["r"].mul_(self.b2).add_(g.pow(2).mean(1), alpha=1 - self.b2)
            s["c"].mul_(self.b2).add_(g.pow(2).mean(0), alpha=1 - self.b2)

            u = zeropower_via_newtonschulz5(s["m"], steps=self.ns)
            if self.rowcol and self.a > 0:
                u = u / s["r"].add(self.eps).pow(self.a).unsqueeze(1)
                u = u / s["c"].add(self.eps).pow(self.a).unsqueeze(0)
            if self.base_scale == "muon":                          # canonical Muon scale
                u = u * (max(1.0, p.size(0) / p.size(1)) ** 0.5)
            else:
                u = u / (u.pow(2).mean().sqrt() + self.eps)        # unit-RMS direction

            H = getattr(p, "_H", None)
            if self.trust and H is not None:
                Y, dY = p @ H, u @ H
                sc = self.tau * (Y.pow(2).mean().sqrt() / (dY.pow(2).mean().sqrt() + self.eps))
                sc = sc.clamp(self.smin, self.smax)
                u = u * sc

            if self.dae and H is not None:
                N = H.size(1)
                C = (H @ H.T) / N
                d = C.diagonal().clamp_min(self.eps).rsqrt()
                Corr = C * d.unsqueeze(0) * d.unsqueeze(1)
                score = (Corr - torch.eye(C.size(0))).norm() / (C.size(0) ** 0.5)
                gamma = torch.sigmoid(self.k * (score - self.thr))
                A = C + self.lam * torch.eye(C.size(0))
                ud = torch.linalg.solve(A, g.T).T
                ud = ud / (ud.pow(2).mean().sqrt() + self.eps)
                u = u + gamma * ud
                self.diag["dae_score"] = float(score); self.diag["dae_gamma"] = float(gamma)

            if self.clip:
                cap = self.rho / (s["v"].sqrt() + self.eps)
                u = u.clamp(-cap, cap)

            if self.wd:
                p.mul_(1 - self.lr * self.wd)
            p.add_(u, alpha=-self.lr)

    def zero_grad(self):
        for p in self.P:
            p.grad = None
