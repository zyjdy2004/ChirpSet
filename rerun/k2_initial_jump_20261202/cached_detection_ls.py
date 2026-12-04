"""Cache the exact DetectionLS linear state across LM steps at every order."""
import torch

from rerun.k2_initial_jump_20261202.cached_pair_qr import CachedPairQRLS
from rerun.k2_initial_jump_20261202.pair_qr_solver import DetectionLS


class CachedDetectionLS(DetectionLS):
    """Same QR/SVD, Jacobian, candidate path, acceptance and stopping rules."""

    _state_jacobian = CachedPairQRLS._state_jacobian

    def _linear_state(self,x,p):
        A=self.atoms(p)
        Q,R=torch.linalg.qr(A,mode="reduced")
        diagonal=R.diagonal(dim1=-2,dim2=-1).abs()
        safe=diagonal.amin(1)>1e-5*diagonal.amax(1)
        inverse=torch.empty((len(x),p.shape[1],128),device=x.device,dtype=x.dtype)
        if bool(safe.any()):
            inverse[safe]=torch.linalg.solve_triangular(R[safe],Q[safe].mH,upper=True)
        if bool((~safe).any()):
            inverse[~safe]=torch.linalg.pinv(A[~safe],rtol=1e-10)
        amplitude=(inverse@x[...,None])[...,0]
        residual=x-(A@amplitude[...,None])[...,0]
        return A,inverse,amplitude,residual

    def fit(self,x,initial,iterations=30):
        p=initial.clone()
        lower=torch.tensor([-32.,-64.],device=x.device)
        upper=-lower
        caps=torch.tensor([1.,4.],device=x.device)
        counts=torch.zeros(len(x),device=x.device,dtype=torch.int64)
        eye=torch.eye(2*p.shape[1],device=x.device,dtype=torch.float64)[None]
        damping=torch.full((len(x),),1e-3,device=x.device,dtype=torch.float64)
        state=self._linear_state(x,p)
        for _ in range(iterations):
            r=state[3]
            J=self._state_jacobian(state)
            objective=r.abs().square().sum(1)
            H=(J.mH@J).real
            g=(J.conj()*r[...,None]).sum(1).real
            diagonal=H.diagonal(dim1=-2,dim2=-1).clamp_min(1e-12)
            dp=torch.linalg.solve(H+damping[:,None,None]*torch.diag_embed(diagonal)+eye*1e-12,-g)
            delta=dp.reshape_as(p)
            scale=torch.maximum((delta.abs()/caps).flatten(1).amax(1),torch.ones_like(objective))
            delta=delta/scale[:,None,None]
            candidate=(p+delta).maximum(lower).minimum(upper)
            trial=self._linear_state(x,candidate)
            accepted=trial[3].abs().square().sum(1)<objective
            p=torch.where(accepted[:,None,None],candidate,p)
            state=tuple(torch.where(accepted.reshape((len(accepted),)+(1,)*(old.ndim-1)),new,old)
                        for old,new in zip(state,trial))
            damping=torch.where(accepted,(damping/3).clamp_min(1e-9),(damping*10).clamp_max(1e9))
            counts+=1
            if bool(((delta.abs().flatten(1).amax(1)<1e-7)|(damping>=1e9)).all()):
                break
        return p,state[2],state[3],counts
