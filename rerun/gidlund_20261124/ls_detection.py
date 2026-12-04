"""Unknown-count iterative LS with a prespecified BIC model-order rule.

The waveform likelihood is circular complex Gaussian with unknown variance.
Each chirp contributes four real parameters (frequency, rate, complex gain).
Dropping constants shared by all orders, BIC is
    2*N*log(RSS_K/RSS_0) + 4*K*log(2*N).
The FROC multiplier scales only this penalty. Neither fitting nor selection
accepts target labels. All model orders use the same frozen joint LS solver.
"""
import numpy as np
import torch
from chirp_ls import ChirpLS

MAX_COMPONENTS = 20
PENALTIES = np.unique(np.r_[0., np.geomspace(.001, 1000., 120), 1., 1e6])


class DetectionLS(ChirpLS):
    """Same variable-projection objective/Jacobian, using QR on full-rank blocks.

    QR avoids repeated tall-matrix SVDs in the unknown-order path. Nearly
    dependent columns retain the base solver's rank-truncated SVD inverse.
    This changes the linear algebra backend, not the objective or GN steps.
    """
    def evaluate(self, x, p, jacobian=False):
        A = self.atoms(p)
        Q, R = torch.linalg.qr(A, mode='reduced')
        diagonal = R.diagonal(dim1=-2, dim2=-1).abs()
        safe = diagonal.amin(1) > 1e-5 * diagonal.amax(1)
        inv = torch.empty((len(x), p.shape[1], 128), device=x.device, dtype=x.dtype)
        if bool(safe.any()):
            inv[safe] = torch.linalg.solve_triangular(R[safe], Q[safe].mH, upper=True)
        if bool((~safe).any()):
            inv[~safe] = torch.linalg.pinv(A[~safe], rtol=1e-10)
        a = (inv @ x[...,None])[...,0]
        r = x - (A @ a[...,None])[...,0]
        if not jacobian: return r, a
        factors = torch.stack((2j*torch.pi*self.t, 1j*torch.pi*self.t.square()), -1)
        D = (A[...,None]*factors[None,:,None,:]).flatten(2)
        projected = D - A @ (inv @ D)
        J = -projected * a.repeat_interleave(2,dim=-1)[:,None,:]
        J -= inv.mH.repeat_interleave(2,dim=-1) * (D.conj()*r[...,None]).sum(1)[:,None,:]
        return r, a, J


def select_order(rss, penalty=1.):
    rss = np.asarray(rss, float)
    k = np.arange(rss.shape[-1])
    cost = 256 * np.log(np.maximum(rss / rss[..., :1], 1e-300))
    return np.argmin(cost + np.asarray(penalty)[..., None] * (4*k*np.log(256)), axis=-1)


def fit_path(solver, signals, max_components=MAX_COMPONENTS):
    """Return the complete fitted path, independent of any stopping threshold."""
    x = signals.to(torch.complex128)
    batch = len(x)
    parameters = np.full((batch, max_components, max_components, 2), np.nan)
    rss = np.empty((batch, max_components + 1))
    rss[:, 0] = x.abs().square().sum(1).cpu().numpy()
    residual = x
    p = None
    for k in range(1, max_components+1):
        candidate, _ = solver.coarse(residual)
        p = candidate[:, None] if p is None else torch.cat((p, candidate[:, None]), 1)
        p, _, residual, _ = solver.fit(x, p)
        if k == 2:
            p, _, residual, _, _ = solver.refine_pair_multistart(x, p)
        parameters[:, k-1, :k] = p.cpu().numpy()
        rss[:, k] = residual.abs().square().sum(1).cpu().numpy()
        if not np.isfinite(rss[:, k]).all():
            raise FloatingPointError('Nonfinite LS objective')
        if np.any(rss[:, k] > rss[:, k-1] + 1e-8*np.maximum(1., rss[:, 0])):
            raise AssertionError('Joint LS increased the preceding residual')
    return parameters, rss


def predictions(parameters, rss, penalty=1.):
    orders = select_order(rss, penalty)
    return [parameters[i, k-1, :k].copy() if k else np.empty((0, 2))
            for i, k in enumerate(orders)]
