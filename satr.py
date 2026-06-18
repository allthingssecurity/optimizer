"""
SATR-Muon: adaptive-weighted spectral (polar) update, tangent/radial decoupling,
function-space trust. Built so that (a=0, tangent/radial/trust off) reduces EXACTLY
to canonical Muon — every rung keeps Muon's per-matrix √(rows/cols) scale, so the
ablation isolates the new ingredient, not a scaling artifact.

  weighted : U = A⁻¹·Polar(A⁻¹·M·B⁻¹)·B⁻¹, renormed to Muon magnitude  (A,B from row/col grad RMS)
  tangent  : M ← M - (<M,W>/‖W‖²)W   + scalar radial update of ‖W‖
  trust    : scale U so RMS(U·X) ≈ τ·RMS(W·X)
"""
import torch
from optimizers import zeropower_via_newtonschulz5


class SATRMuon:
    def __init__(self, matrices, lr=0.01, beta1=0.95, beta2=0.98, eps=1e-8, ns_steps=5,
                 a=0.0, weighted=False, tangent=False, radial=False, trust=False,
                 side="both", radial_lr=None, wd=0.0, tau=0.03, smin=0.1, smax=10.0):
        self.P = [p for p in matrices if p.requires_grad and p.ndim == 2]
        self.lr, self.b1, self.b2, self.eps, self.ns = lr, beta1, beta2, eps, ns_steps
        self.a, self.weighted, self.tangent, self.radial, self.trust = a, weighted, tangent, radial, trust
        self.side = side       # "both" | "row" (A only) | "col" (B only)
        self.rlr = radial_lr if radial_lr is not None else 0.1 * lr
        self.wd, self.tau, self.smin, self.smax = wd, tau, smin, smax
        self.st = {id(p): dict(m=torch.zeros_like(p),
                               r=torch.zeros(p.size(0), device=p.device, dtype=p.dtype),
                               c=torch.zeros(p.size(1), device=p.device, dtype=p.dtype),
                               vr=torch.zeros((), device=p.device, dtype=p.dtype))
                   for p in self.P}

    @torch.no_grad()
    def step(self):
        for p in self.P:
            if p.grad is None:
                continue
            G, s = p.grad, self.st[id(p)]
            s["m"].mul_(self.b1).add_(G, alpha=1 - self.b1)
            s["r"].mul_(self.b2).add_(G.square().mean(1), alpha=1 - self.b2)
            s["c"].mul_(self.b2).add_(G.square().mean(0), alpha=1 - self.b2)
            M = s["m"]
            if self.tangent:
                M = M - ((M * p).sum() / (p.square().sum() + self.eps)) * p

            if self.weighted and self.a > 0:
                ones_r = torch.ones_like(s["r"]); ones_c = torch.ones_like(s["c"])
                rs = s["r"].add(self.eps).pow(self.a) if self.side in ("both", "row") else ones_r
                cs = s["c"].add(self.eps).pow(self.a) if self.side in ("both", "col") else ones_c
                O = zeropower_via_newtonschulz5(M / rs[:, None] / cs[None, :], steps=self.ns)
                U = O / rs[:, None] / cs[None, :]
                U = U * (O.norm() / (U.norm() + self.eps))     # preserve orthogonal magnitude
            else:
                U = zeropower_via_newtonschulz5(M, steps=self.ns)

            U = U * (max(1.0, p.size(0) / p.size(1)) ** 0.5)   # canonical Muon per-matrix scale

            if self.trust:
                H = getattr(p, "_H", None)
                if H is not None:
                    Y, dY = p @ H, U @ H
                    sc = (self.tau * Y.norm() / (dY.norm() + self.eps)).clamp(self.smin, self.smax)
                    U = U * sc

            if self.radial:
                rho = p.norm()
                g_rad = (G * p).sum() / (rho + self.eps)
                s["vr"].mul_(self.b2).add_(g_rad.square(), alpha=1 - self.b2)
                rho_new = rho * torch.exp(-self.rlr * g_rad / (s["vr"].sqrt() + self.eps)
                                          - self.rlr * self.wd)
                Wtmp = p - self.lr * U
                p.copy_(rho_new * Wtmp / (Wtmp.norm() + self.eps))
            else:
                if self.wd:
                    p.mul_(1 - self.lr * self.wd)
                p.add_(U, alpha=-self.lr)

    def zero_grad(self):
        for p in self.P:
            p.grad = None
