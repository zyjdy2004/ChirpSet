"""Bounded residual-proposal front end: stop the deterministic loop at `count`.

The original loop appends candidate j then updates the residual for j+1, so the
first `count` candidates do not depend on the total budget. Stopping early
therefore removes coarse searches and ridge solves instead of computing 32 and
slicing. Only a model whose global context is deleted may use this prefix,
because the retained context block consumes all 32 proposals.
"""
import numpy as np
import torch

MAX = 32


@torch.no_grad()
def observation_queries(signal, count=10, solver=None):
    """First `count` ridge-residual proposals in the original exact order."""
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX:
        raise ValueError('count must be an integer in [1, 32]')
    if solver is None:
        from chirp_ls import ChirpLS
        solver = ChirpLS()
    x = signal.to(torch.complex64)
    x = x/x.abs().square().sum(-1, keepdim=True).sqrt().clamp_min(1e-8)
    t = (torch.arange(128, device=x.device)-64)/128
    residual = x
    parameters = []
    for step in range(count):
        candidate, _ = solver.coarse(residual)
        parameters.append(candidate.float())
        if step < count-1:
            # Original ridge re-fit and residual update, unchanged coefficient.
            p = torch.stack(parameters, 1)
            atoms = torch.exp(2j*torch.pi*(p[..., 0, None]*t+.5*p[..., 1, None]*t.square()))/np.sqrt(128)
            gram = atoms.conj()@atoms.transpose(-1, -2)
            rhs = (atoms.conj()*x[:, None]).sum(-1)
            amplitude = torch.linalg.solve(gram+.05*torch.eye(step+1, device=x.device), rhs[..., None])[..., 0]
            residual = x-(atoms*amplitude[..., None]).sum(1)
    p = torch.stack(parameters, 1)
    # Band index keeps the original j/32 normalisation, not j/count.
    rank = (torch.arange(count, device=x.device)/MAX).expand(len(x), -1)
    base = torch.cat((p/p.new_tensor([32., 64.]), rank[..., None]), -1)
    return p, base, torch.ones(p.shape[:2], device=x.device, dtype=torch.bool)
