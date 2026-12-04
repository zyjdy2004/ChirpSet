"""Reuse each accepted K2 linear state in the unchanged PairQRLS LM loop.

Only full batches above PairQRLS's existing 1e-3 MGS stability guard are
cached. An initially guarded batch uses the inherited fit. A guarded trial
uses the parent's evaluate for that trial and disables caching for the rest
of this fit, without restarting its damping or counts. All cache state is
local; the inherited evaluate and non-K2 fit paths are unchanged.
"""
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rerun.k2_initial_jump_20261202.pair_qr_solver import PairQRLS


class CachedPairQRLS(PairQRLS):
    """Delete repeated current-coordinate linear solves from K2 fit only."""

    def _linear_state(self, x, p):
        """Return (A, inverse, amplitude, residual), or None for any guard.

        The all-good arithmetic is copied from PairQRLS._evaluate_mgs. No
        subset factorization is used, preserving its full-batch operations.
        """
        A = self.atoms(p)
        q0, u1, r01, diagonal, guarded = self._mgs_columns(A)
        if bool(guarded.any()):
            return None
        inv = self._mgs_inverse(q0, u1, r01, diagonal)
        a = (inv @ x[..., None])[..., 0]
        r = x - (A @ a[..., None])[..., 0]
        return A, inv, a, r

    def _state_jacobian(self, state):
        """The parent's complete two-term variable-projection Jacobian."""
        A, inv, a, r = state
        factors = torch.stack((2j * torch.pi * self.t, 1j * torch.pi * self.t.square()), -1)
        D = (A[..., None] * factors[None, :, None, :]).flatten(2)
        projected = D - A @ (inv @ D)
        J = -projected * a.repeat_interleave(2, dim=-1)[:, None, :]
        J -= inv.mH.repeat_interleave(2, dim=-1) * (D.conj() * r[..., None]).sum(1)[:, None, :]
        return J

    def fit(self, x, initial, iterations=30):
        if initial.shape[1] != 2:
            return super().fit(x, initial, iterations)
        state = self._linear_state(x, initial)
        if state is None:
            return super().fit(x, initial, iterations)

        # The LM arithmetic, bounds, acceptance, damping and batch-wide stop
        # below are copied from ChirpLS.fit. Only evaluations use local state.
        p=initial.clone();lower=torch.tensor([-32.,-64.],device=x.device)
        upper=-lower;counts=torch.zeros(len(x),device=x.device,dtype=torch.int64)
        eye=torch.eye(2*p.shape[1],device=x.device,dtype=torch.float64)[None]
        damping=torch.full((len(x),),1e-3,device=x.device,dtype=torch.float64)
        for _ in range(iterations):
            if state is None:
                r,amp,J=self.evaluate(x,p,True)
            else:
                _,_,amp,r=state
                J=self._state_jacobian(state)
            obj=r.abs().square().sum(1)
            H=(J.mH@J).real;g=(J.conj()*r[...,None]).sum(1).real
            diag=H.diagonal(dim1=-2,dim2=-1).clamp_min(1e-12)
            dp=torch.linalg.solve(H+damping[:,None,None]*torch.diag_embed(diag)+eye*1e-12,-g)
            delta=dp.reshape_as(p)
            # Trust-region-sized step prevents crossing several correlation lobes.
            scale=torch.maximum((delta.abs()/torch.tensor([1.,4.],device=x.device)).flatten(1).amax(1),torch.ones_like(obj))
            delta=delta/scale[:,None,None]
            candidate=(p+delta).maximum(lower).minimum(upper)
            if state is None:
                nr,_=self.evaluate(x,candidate)
                candidate_state=None
            else:
                candidate_state=self._linear_state(x,candidate)
                if candidate_state is None:
                    nr,_=PairQRLS.evaluate(self,x,candidate)
                else:
                    nr=candidate_state[3]
            new=nr.abs().square().sum(1)
            ok=new<obj
            p=torch.where(ok[:,None,None],candidate,p)
            if state is not None:
                if candidate_state is None:
                    state=None
                else:
                    state=tuple(torch.where(ok.reshape((len(ok),)+(1,)*(old.ndim-1)),trial,old)
                                for old,trial in zip(state,candidate_state))
            damping=torch.where(ok,(damping/3).clamp_min(1e-9),(damping*10).clamp_max(1e9))
            counts+=1
            if bool(((delta.abs().flatten(1).amax(1)<1e-7)|(damping>=1e9)).all()):break
        if state is None:
            r,amp=self.evaluate(x,p)
        else:
            _,_,amp,r=state
        return p,amp,r,counts
