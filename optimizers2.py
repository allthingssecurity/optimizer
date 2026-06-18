"""
Upgraded activation-editing optimizers (round 2):

  DAE     : right-precondition grad by (A=HᵀH+λI)⁻¹            [baseline, from round 1]
  K-DAE   : two-sided damped Kronecker solve  ΔW = Q_S[ G' /(s a + ρ) ]Q_Aᵀ
            (layerwise GGN/Fisher == tractable "curvature-aware target")
  P-DAE   : DAE + anti-forgetting projection  ΔW ← ΔW · R   (R from old-act subspace)
  PT-DAE  : K-DAE + projection
  + trust-region Frobenius cap  ||ΔW|| ≤ ε||W||   (mandatory for nonlinear nets)

All are one class `EditOpt` with flags. Per-step it consumes, stashed on each
weight tensor by hooks (see bench2):
    w._A   = HᵀH / B        (input covariance, always)
    w._S   = EᵀE / B        (preact-error covariance, two-sided only)
and p.grad for the ordinary gradient G. Projection matrices live in self.proj.
"""
import torch


class EditOpt:
    def __init__(self, weights, others, lr, lam=1.0, two_sided=False,
                 trust=None, precond_freq=10, momentum=0.0, rho=1e-2, wd=0.0):
        self.W = [p for p in weights if p.requires_grad]
        self.O = [p for p in others if p.requires_grad]
        self.lr, self.lam, self.two_sided = lr, lam, two_sided
        self.trust, self.pf, self.momentum = trust, precond_freq, momentum
        self.rho, self.wd = rho, wd
        self.proj = {}                                   # id(w) -> R (d_in×d_in) or absent
        self.buf = {id(p): torch.zeros_like(p) for p in self.W + self.O}
        self.eig = {}                                    # id(w) -> (a,Q_A,s,Q_S)
        self.t = 0

    @staticmethod
    def _eigh(M):
        M = 0.5 * (M + M.T)
        w, Q = torch.linalg.eigh(M)
        return w.clamp_min(0), Q

    @torch.no_grad()
    def step(self):
        self.t += 1
        for p in self.W:
            if p.grad is None:
                continue
            G = p.grad
            d_in = p.size(1)
            A = p._A + self.lam * torch.eye(d_in, device=p.device, dtype=p.dtype)
            if not self.two_sided:
                dW = torch.linalg.solve(A, G.T).T                  # G · A⁻¹
            else:
                d_out = p.size(0)
                S = p._S + self.lam * torch.eye(d_out, device=p.device, dtype=p.dtype)
                if id(p) not in self.eig or self.t % self.pf == 0:
                    a, QA = self._eigh(A)
                    s, QS = self._eigh(S)
                    self.eig[id(p)] = (a, QA, s, QS)
                a, QA, s, QS = self.eig[id(p)]
                Gp = QS.T @ G @ QA
                Up = Gp / (s[:, None] * a[None, :] + self.rho)     # damped Kron solve
                dW = QS @ Up @ QA.T
            R = self.proj.get(id(p))
            if R is not None:
                dW = dW @ R                                        # protect old subspace
            if self.trust is not None:
                fro = dW.norm()
                cap = self.trust * p.norm() + 1e-12
                if fro > cap:
                    dW = dW * (cap / fro)
            buf = self.buf[id(p)]
            buf.mul_(self.momentum).add_(dW)
            if self.wd:
                p.mul_(1 - self.lr * self.wd)
            p.add_(buf, alpha=-self.lr)
        for p in self.O:
            if p.grad is None:
                continue
            buf = self.buf[id(p)]
            buf.mul_(self.momentum).add_(p.grad)
            p.add_(buf, alpha=-self.lr)

    def zero_grad(self):
        for p in self.W + self.O:
            p.grad = None

    def set_projection(self, cov_by_wid, tau):
        """Build soft protection R = I - Q diag(σ/(σ+τ)) Qᵀ per weight from
        normalized old-activation covariance. tau is scale-free (cov pre-normalized)."""
        for wid, C in cov_by_wid.items():
            C = C / (C.diagonal().mean() + 1e-12)
            sig, Q = self._eigh(C)
            scale = sig / (sig + tau)
            R = torch.eye(C.size(0), device=C.device, dtype=C.dtype) - (Q * scale) @ Q.T
            self.proj[wid] = R
