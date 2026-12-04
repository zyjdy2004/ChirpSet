"""Two-column QR backend for the unchanged raw variable-projection LS fit.

K=2 uses explicit modified Gram-Schmidt when its diagonal ratio exceeds 1e-3.
The fixed 1e-3 value is an engineering guard: closer columns use the parent's
entire evaluate path, including its unchanged strict 1e-5 rank decision and
pinv(rtol=1e-10) fallback. It is not a replacement rank threshold. Unguarded
MGS was observed to disagree at the rank boundary; see the CPU diagnostics.
The inherited atoms, full Jacobian, LM, damping, bounds and stopping rule are
retained. Floating-point differences can still alter fit trajectories.
"""
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / 'rerun/gidlund_20261124'):
    sys.path.insert(0, str(path))
from rerun.gidlund_20261124.ls_detection import DetectionLS


class PairQRLS(DetectionLS):
    """Use explicit well-conditioned K2 QR with the original QR/SVD guard."""

    @staticmethod
    def _mgs_columns(A):
        a0, a1 = A[..., 0], A[..., 1]
        r00 = torch.linalg.vector_norm(a0, dim=1)
        q0 = a0 / r00[:, None]
        r01 = (q0.conj() * a1).sum(1)
        u1 = a1 - q0 * r01[:, None]
        r11 = torch.linalg.vector_norm(u1, dim=1)
        diagonal = torch.stack((r00, r11), dim=1)
        # Numerical-stability guard, prespecified after the unguarded CPU test.
        guarded = diagonal.amin(1) <= 1e-3 * diagonal.amax(1)
        return q0, u1, r01, diagonal, guarded

    @staticmethod
    def _mgs_inverse(q0, u1, r01, diagonal):
        r00, r11 = diagonal[:, :1], diagonal[:, 1:]
        q0h = q0.conj()
        q1h = (u1 / r11).conj()
        row0 = q0h / r00 - (r01[:, None] / (r00 * r11)) * q1h
        row1 = q1h / r11
        return torch.stack((row0, row1), dim=1)

    @staticmethod
    def factorization(A):
        """Return ``(inverse, safe, diagonal)`` for shape ``(batch, 128, 2)``.

        Diagnostics describe the backend actually used. Blocks guarded at
        MGS min/max <= 1e-3 use the original QR and its strict rank decision
        min/max > 1e-5; only rank-unsafe QR blocks use pinv(rtol=1e-10).
        No mutable diagnostic state is retained during inherited fits.
        """
        q0, u1, r01, diagonal, guarded = PairQRLS._mgs_columns(A)
        safe = diagonal.amin(1) > 1e-5 * diagonal.amax(1)
        inv = torch.empty((len(A), 2, 128), device=A.device, dtype=A.dtype)
        fast = ~guarded
        if bool(fast.any()):
            inv[fast] = PairQRLS._mgs_inverse(q0[fast], u1[fast], r01[fast], diagonal[fast])
        if bool(guarded.any()):
            block = A[guarded]
            Q, R = torch.linalg.qr(block, mode='reduced')
            qr_diagonal = R.diagonal(dim1=-2, dim2=-1).abs()
            qr_safe = qr_diagonal.amin(1) > 1e-5 * qr_diagonal.amax(1)
            qr_inv = torch.empty((len(block), 2, 128), device=A.device, dtype=A.dtype)
            if bool(qr_safe.any()):
                qr_inv[qr_safe] = torch.linalg.solve_triangular(R[qr_safe], Q[qr_safe].mH, upper=True)
            if bool((~qr_safe).any()):
                qr_inv[~qr_safe] = torch.linalg.pinv(block[~qr_safe], rtol=1e-10)
            inv[guarded] = qr_inv
            safe[guarded] = qr_safe
            diagonal[guarded] = qr_diagonal
        return inv, safe, diagonal

    def _evaluate_mgs(self, x, A, q0, u1, r01, diagonal, jacobian):
        inv = self._mgs_inverse(q0, u1, r01, diagonal)
        a = (inv @ x[..., None])[..., 0]
        r = x - (A @ a[..., None])[..., 0]
        if not jacobian:
            return r, a
        factors = torch.stack((2j * torch.pi * self.t, 1j * torch.pi * self.t.square()), -1)
        D = (A[..., None] * factors[None, :, None, :]).flatten(2)
        projected = D - A @ (inv @ D)
        J = -projected * a.repeat_interleave(2, dim=-1)[:, None, :]
        J -= inv.mH.repeat_interleave(2, dim=-1) * (D.conj() * r[..., None]).sum(1)[:, None, :]
        return r, a, J

    def evaluate(self, x, p, jacobian=False):
        if p.shape[1] != 2:
            return super().evaluate(x, p, jacobian)
        A = self.atoms(p)
        q0, u1, r01, diagonal, guarded = self._mgs_columns(A)
        if not bool(guarded.any()):
            return self._evaluate_mgs(x, A, q0, u1, r01, diagonal, jacobian)
        fast = ~guarded
        if not bool(fast.any()):
            return super().evaluate(x, p, jacobian)
        fast_values = self._evaluate_mgs(x[fast], A[fast], q0[fast], u1[fast],
                                         r01[fast], diagonal[fast], jacobian)
        guarded_values = super().evaluate(x[guarded], p[guarded], jacobian)
        result = []
        for value, original in zip(fast_values, guarded_values):
            combined = value.new_empty((len(x),) + value.shape[1:])
            combined[fast], combined[guarded] = value, original
            result.append(combined)
        return tuple(result)
