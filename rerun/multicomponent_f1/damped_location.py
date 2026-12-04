"""Positive coordinate damping of the exact-profile GN direction."""
import torch
from profiled_location import profile


def damped_direction(geometry,damping,active):
    H=geometry['curvature'];g=geometry['gradient'];lam=damping.double().flatten(1)
    assert lam.shape==g.shape and bool((lam>0).all())
    diagonal=H.diagonal(dim1=-2,dim2=-1).clamp_min(1e-10)
    system=H+torch.diag_embed(lam*diagonal)+1e-10*torch.eye(H.shape[-1],device=H.device,dtype=H.dtype)
    raw=torch.linalg.solve(system,-g[...,None])[...,0]
    delta=raw.reshape(len(g),-1,2)*active[...,None]
    bounded=delta/delta.abs().flatten(1).amax(-1).clamp_min(1)[:,None,None]
    return bounded*bounded.new_tensor([1.,4.]),dict(raw=raw,system=system)


def damped_step(signal,parameters,active,geometry,damping,rate):
    direction,details=damped_direction(geometry,damping,active)
    delta=direction*rate.double()[:,None,None]
    p=parameters.double();scales=p.new_tensor([1.,.5,.25,0.])
    candidates=(p[:,None]+scales[None,:,None,None]*delta[:,None]).maximum(p.new_tensor([-32.,-68.])).minimum(p.new_tensor([32.,68.]))
    with torch.no_grad():
        x=signal[:,None].expand(-1,4,-1).reshape(len(p)*4,-1)
        mask=active[:,None].expand(-1,4,-1).reshape(len(p)*4,-1)
        costs=profile(x,candidates.reshape(len(p)*4,-1,2),mask,geometry=False)['cost'].reshape(len(p),4)
        choice=costs.argmin(-1)
    selected=candidates[torch.arange(len(p),device=p.device),choice]
    details.update(choice=choice,costs=costs)
    return selected,details
