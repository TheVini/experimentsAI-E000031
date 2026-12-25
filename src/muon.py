"""Muon for the head tensors of E000031. Newton-Schulz orthogonalized Nesterov momentum.

Which tensor shapes are handled (declared before the run, see README 2.2):
  2-D (out, in)        -> orthogonalized as a matrix (dense weight, max-plus weight, log-domain exponent matrix)
  3-D (4, out/4, in/4) -> each of the 4 quaternion component matrices orthogonalized separately
  1-D (n,)             -> treated as a 1 x n matrix; orthogonalizing a single row is a normalization, so the update is the
                          momentum direction scaled to unit norm (the degenerate case used for the WHT diagonals)
"""
import torch


@torch.no_grad()
def newton_schulz(g, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    x = x / (x.norm() + 1e-7)
    tr = x.shape[0] > x.shape[1]
    if tr:
        x = x.T
    for _ in range(steps):
        m = x @ x.T
        x = a * x + (b * m + c * m @ m) @ x
    return (x.T if tr else x).to(g.dtype)


def _orth(u, steps):
    if u.dim() == 1:
        u = u.unsqueeze(0)
        return (newton_schulz(u, steps) * max(1.0, u.shape[0] / u.shape[1]) ** 0.5).squeeze(0)
    if u.dim() == 3:
        return torch.stack([_orth(u[i], steps) for i in range(u.shape[0])])
    return newton_schulz(u, steps) * max(1.0, u.shape[0] / u.shape[1]) ** 0.5


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr, weight_decay, momentum=0.95, ns_steps=5):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault("m", torch.zeros_like(p))
                buf.mul_(g["momentum"]).add_(p.grad)
                upd = _orth(p.grad + g["momentum"] * buf, g["ns_steps"])        # Nesterov
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(upd, alpha=-g["lr"])
