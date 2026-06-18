"""
Weighted-Muon (locked definition) + magnitude grafts + a-warmup.

Polar update in a row/col RMS metric:
    A = diag(row_RMS(g))^p,  B = diag(col_RMS(g))^p      (p = "RMS exponent")
    U = A^-1 · Polar(A^-1 · M · B^-1) · B^-1 · √(rows/cols)

IMPLEMENTATION NOTE on exponents (the footgun §3 warns about):
  state r,c accumulate EMA(g²) == row/col RMS squared.
  we divide by r**a  ->  divisor = row_RMS**(2a).
  So  self.a (exponent on the SECOND MOMENT) relates to the RMS exponent p by  p = 2a.
  a=0.25 -> p=0.5 ;  a=0.5 -> p=1.0 (full RMS normalize) ;  a=1.0 -> p=2.0.
  Empirical optimum on nanoGPT: a=0.5  (== p=1.0, normalize by RMS once per side).

graft: separate DIRECTION (weighted polar) from MAGNITUDE.
  None  : keep weighted-polar's own magnitude (orthogonal-preserving) × √(rows/cols)
  "muon": direction of WM, magnitude = RMS of canonical Muon update
  "adam": direction of WM, magnitude = RMS of Adam update m/(√v+eps)
"""
import torch
from optimizers import zeropower_via_newtonschulz5


def _rms(x, eps=1e-8):
    return x.square().mean().sqrt() + eps


class WeightedMuon:
    def __init__(self, matrices, lr=0.01, beta1=0.95, beta2=0.98, eps=1e-8, ns_steps=5,
                 a=0.5, side="both", graft=None, warmup_T=0):
        self.P = [p for p in matrices if p.requires_grad and p.ndim == 2]
        self.lr, self.b1, self.b2, self.eps, self.ns = lr, beta1, beta2, eps, ns_steps
        self.a, self.side, self.graft, self.warmup_T = a, side, graft, warmup_T
        self.t = 0
        self.st = {id(p): dict(m=torch.zeros_like(p),
                               r=torch.zeros(p.size(0), device=p.device, dtype=p.dtype),
                               c=torch.zeros(p.size(1), device=p.device, dtype=p.dtype),
                               v=torch.zeros_like(p) if graft == "adam" else None)
                   for p in self.P}

    @torch.no_grad()
    def step(self):
        self.t += 1
        for p in self.P:
            if p.grad is None:
                continue
            G, s = p.grad, self.st[id(p)]
            s["m"].mul_(self.b1).add_(G, alpha=1 - self.b1)
            s["r"].mul_(self.b2).add_(G.square().mean(1), alpha=1 - self.b2)
            s["c"].mul_(self.b2).add_(G.square().mean(0), alpha=1 - self.b2)
            M = s["m"]
            scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
            a_eff = self.a * (min(1.0, self.t / self.warmup_T) if self.warmup_T else 1.0)

            if a_eff > 0:
                ones_r, ones_c = torch.ones_like(s["r"]), torch.ones_like(s["c"])
                rs = s["r"].add(self.eps).pow(a_eff) if self.side in ("both", "row") else ones_r
                cs = s["c"].add(self.eps).pow(a_eff) if self.side in ("both", "col") else ones_c
                O = zeropower_via_newtonschulz5(M / rs[:, None] / cs[None, :], steps=self.ns)
                Uwm = O / rs[:, None] / cs[None, :]
            else:
                O = zeropower_via_newtonschulz5(M, steps=self.ns)
                Uwm = O

            if self.graft is None:
                U = Uwm * (O.norm() / (Uwm.norm() + self.eps)) * scale
            else:
                D = Uwm / _rms(Uwm, self.eps)
                if self.graft == "muon":
                    target = _rms(zeropower_via_newtonschulz5(M, steps=self.ns) * scale, self.eps)
                else:  # adam
                    s["v"].mul_(self.b2).addcmul_(G, G, value=1 - self.b2)
                    target = _rms(M / (s["v"].sqrt() + self.eps), self.eps)
                U = target * D

            p.add_(U, alpha=-self.lr)

    def zero_grad(self):
        for p in self.P:
            p.grad = None
