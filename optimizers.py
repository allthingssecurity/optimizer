"""
Optimizer implementations for the head-to-head:
  - AdamW    (torch builtin, used via torch.optim)
  - Muon     (Newton-Schulz orthogonalized momentum; Keller Jordan formulation)
  - SOAP     (Shampoo eigenbasis + Adam; Vyas et al. 2024, faithful-ish)
  - DAE      (Direct Activation Editing = grad right-preconditioned by (HHᵀ+λI)⁻¹)

All operate on torch tensors. DAE additionally needs per-layer input grams,
captured by forward hooks in bench.py and handed in via `input_gram`.
"""
import torch


# ----------------------------------------------------------------------------- Muon
def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    """Orthogonalize G via 5 quintic Newton-Schulz iterations (bf16-safe coeffs)."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transpose = X.size(0) > X.size(1)
    if transpose:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transpose:
        X = X.T
    return X


class Muon:
    """Muon for 2D params; falls back to AdamW-style for the rest (handled in bench)."""
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5, wd=0.0):
        self.params = [p for p in params if p.requires_grad]
        self.lr, self.momentum, self.nesterov = lr, momentum, nesterov
        self.ns_steps, self.wd = ns_steps, wd
        self.buf = {id(p): torch.zeros_like(p) for p in self.params}

    @torch.no_grad()
    def step(self):
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad
            buf = self.buf[id(p)]
            buf.mul_(self.momentum).add_(g)
            g = g.add(buf, alpha=self.momentum) if self.nesterov else buf
            o = zeropower_via_newtonschulz5(g, self.ns_steps)
            scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
            if self.wd:
                p.mul_(1 - self.lr * self.wd)
            p.add_(o, alpha=-self.lr * scale)

    def zero_grad(self):
        for p in self.params:
            p.grad = None


# ----------------------------------------------------------------------------- SOAP
class SOAP:
    """Faithful-ish SOAP: run Adam in the slowly-rotating Shampoo eigenbasis.
    Stores Adam moments in the projected (eigen) coordinates and rotates them
    when the basis is refreshed, per Vyas et al. 2024."""
    def __init__(self, params, lr=3e-3, betas=(0.9, 0.95), eps=1e-8,
                 wd=0.0, precondition_frequency=5, shampoo_beta=0.95):
        self.params = [p for p in params if p.requires_grad]
        self.lr, self.b1, self.b2, self.eps = lr, betas[0], betas[1], eps
        self.wd, self.pf, self.sb = wd, precondition_frequency, shampoo_beta
        self.state = {}
        for p in self.params:
            st = {"step": 0}
            if p.ndim == 2:
                m, n = p.shape
                st["L"] = torch.zeros(m, m, device=p.device)
                st["R"] = torch.zeros(n, n, device=p.device)
                st["QL"] = None
                st["QR"] = None
            st["m"] = torch.zeros_like(p)
            st["v"] = torch.zeros_like(p)
            self.state[id(p)] = st

    @staticmethod
    def _eigvecs(M):
        # symmetric eigendecomposition; columns are eigenvectors
        M = 0.5 * (M + M.T)
        _, Q = torch.linalg.eigh(M)
        return Q

    @torch.no_grad()
    def step(self):
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad
            st = self.state[id(p)]
            st["step"] += 1
            t = st["step"]

            if p.ndim != 2:
                # plain Adam for 1D params
                st["m"].mul_(self.b1).add_(g, alpha=1 - self.b1)
                st["v"].mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
                mh = st["m"] / (1 - self.b1 ** t)
                vh = st["v"] / (1 - self.b2 ** t)
                if self.wd:
                    p.mul_(1 - self.lr * self.wd)
                p.addcdiv_(mh, vh.sqrt().add_(self.eps), value=-self.lr)
                continue

            # update Shampoo factors
            st["L"].mul_(self.sb).add_(g @ g.T, alpha=1 - self.sb)
            st["R"].mul_(self.sb).add_(g.T @ g, alpha=1 - self.sb)

            if st["QL"] is None:
                st["QL"] = self._eigvecs(st["L"])
                st["QR"] = self._eigvecs(st["R"])
            elif t % self.pf == 0:
                QL_old, QR_old = st["QL"], st["QR"]
                QL_new = self._eigvecs(st["L"])
                QR_new = self._eigvecs(st["R"])
                # rotate Adam moments into the new basis
                RL = QL_new.T @ QL_old
                RR = QR_old.T @ QR_new
                st["m"] = RL @ st["m"] @ RR
                st["v"] = (RL ** 2) @ st["v"] @ (RR ** 2)
                st["QL"], st["QR"] = QL_new, QR_new

            QL, QR = st["QL"], st["QR"]
            gp = QL.T @ g @ QR                       # project grad to eigenbasis
            st["m"].mul_(self.b1).add_(gp, alpha=1 - self.b1)
            st["v"].mul_(self.b2).addcmul_(gp, gp, value=1 - self.b2)
            mh = st["m"] / (1 - self.b1 ** t)
            vh = st["v"] / (1 - self.b2 ** t)
            up = mh / (vh.sqrt() + self.eps)
            up = QL @ up @ QR.T                       # project back
            if self.wd:
                p.mul_(1 - self.lr * self.wd)
            p.add_(up, alpha=-self.lr)

    def zero_grad(self):
        for p in self.params:
            p.grad = None


# ----------------------------------------------------------------------------- DAE
class DAE:
    """Direct Activation Editing.

    For each 2D weight W with grad ∇W = GᵀH (torch Linear convention), apply
        ΔW = -α · ∇W · (HᵀH + λI)⁻¹
    i.e. right-precondition the gradient by the inverse input covariance.
    This is the closed-form least-squares activation edit from the proposal,
    == one-sided K-FAC / input-whitened natural gradient.

    `input_gram[id(W)]` must hold the batch input covariance HᵀH (d_in×d_in),
    supplied by forward hooks. 1D params get a momentum-SGD step.
    Optional momentum on the preconditioned update.
    """
    def __init__(self, params_2d, params_other, lr=0.5, lam=1.0,
                 momentum=0.9, wd=0.0):
        self.p2 = [p for p in params_2d if p.requires_grad]
        self.po = [p for p in params_other if p.requires_grad]
        self.lr, self.lam, self.momentum, self.wd = lr, lam, momentum, wd
        self.input_gram = {}   # id(weight) -> HᵀH  (set each forward by hooks)
        self.buf = {id(p): torch.zeros_like(p) for p in self.p2 + self.po}

    @torch.no_grad()
    def step(self):
        for p in self.p2:
            if p.grad is None:
                continue
            G = p.input_gram if hasattr(p, "input_gram") else self.input_gram.get(id(p))
            d_in = p.size(1)
            A = G + self.lam * torch.eye(d_in, device=p.device, dtype=p.dtype)
            # ΔW = ∇W · A⁻¹   via solve:  X Aᵀ = ∇W  -> X = solve(Aᵀ? ) ; A symmetric
            upd = torch.linalg.solve(A, p.grad.T).T     # (∇W) A⁻¹  with A symmetric
            buf = self.buf[id(p)]
            buf.mul_(self.momentum).add_(upd)
            if self.wd:
                p.mul_(1 - self.lr * self.wd)
            p.add_(buf, alpha=-self.lr)
        for p in self.po:
            if p.grad is None:
                continue
            buf = self.buf[id(p)]
            buf.mul_(self.momentum).add_(p.grad)
            if self.wd:
                p.mul_(1 - self.lr * self.wd)
            p.add_(buf, alpha=-self.lr)

    def zero_grad(self):
        for p in self.p2 + self.po:
            p.grad = None
