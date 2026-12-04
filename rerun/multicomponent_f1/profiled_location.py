"""Differentiable regularized variable projection for active LFM sets.

Eliminate complex amplitudes exactly for positive ridge. The returned
Jacobian differentiates the augmented residual [x-Ac; -sqrt(ridge)c],
including the dependence of c on all real location parameters. Its
Gram matrix is a Gauss-Newton curvature, not the exact profile Hessian.
"""
import math
import torch


def profile(signal,parameters,active,ridge=1e-4,geometry=True):
    assert ridge>0
    # Close or duplicate atoms make float32 inverse derivatives unreliable.
    p=parameters.double();x=signal.to(torch.complex128)
    x=x/x.abs().square().sum(-1,keepdim=True).sqrt().clamp_min(1e-12)
    n=x.shape[-1];k=p.shape[1]
    t=(torch.arange(n,device=p.device,dtype=p.dtype)-n/2)/n
    A=torch.exp(2j*torch.pi*(t[None,:,None]*p[:,None,:,0]+.5*t.square()[None,:,None]*p[:,None,:,1]))/math.sqrt(n)
    A=A*active[:,None]
    inverse=torch.linalg.inv(A.mH@A+ridge*torch.eye(k,device=x.device,dtype=x.dtype))
    c=(inverse@(A.mH@x[...,None]))[...,0]
    residual=x-(A@c[...,None])[...,0]
    augmented=torch.cat((residual,-math.sqrt(ridge)*c),-1)
    result=dict(cost=augmented.abs().square().sum(-1),amplitude=c,residual=augmented,atoms=A)
    if not geometry:return result
    scale=p.new_tensor([1.,4.])
    factors=torch.stack((2j*torch.pi*t,1j*torch.pi*t.square()),-1)*scale
    D=(A[...,None]*factors[None,:,None,:]).flatten(2)
    correlation=(D.conj()*residual[...,None]).sum(1)
    dc=inverse.repeat_interleave(2,-1)*correlation[:,None]-(inverse@(A.mH@D))*c.repeat_interleave(2,-1)[:,None]
    Jdata=-D*c.repeat_interleave(2,-1)[:,None]-A@dc
    J=torch.cat((Jdata,-math.sqrt(ridge)*dc),1)
    gradient=2*(J.conj()*augmented[...,None]).sum(1).real
    curvature=2*(J.mH@J).real
    result.update(gradient=gradient,curvature=curvature,jacobian=J)
    return result


def direction(geometry,damping,active):
    H=geometry['curvature'];g=geometry['gradient']
    diagonal=H.diagonal(dim1=-2,dim2=-1).clamp_min(1e-10)
    system=H+damping.double()[:,None,None]*torch.diag_embed(diagonal)
    system=system+1e-10*torch.eye(H.shape[-1],device=H.device,dtype=H.dtype)
    delta=torch.linalg.solve(system,-g[...,None])[...,0].reshape(len(g),-1,2)*active[...,None]
    delta=delta/delta.abs().flatten(1).amax(-1).clamp_min(1)[:,None,None]
    return delta*delta.new_tensor([1.,4.])


def accepted_step(signal,parameters,active,geometry,damping,rate,ridge=1e-4):
    delta=direction(geometry,damping,active)*rate.double()[:,None,None]
    p=parameters.double();scales=p.new_tensor([1.,.5,.25,0.])
    candidates=p[:,None]+scales[None,:,None,None]*delta[:,None]
    candidates=candidates.maximum(p.new_tensor([-32.,-68.])).minimum(p.new_tensor([32.,68.]))
    # A discrete line search chooses among fixed trial scales. Differentiate
    # the selected continuous map, not the argmin decision itself.
    with torch.no_grad():
        x=signal[:,None].expand(-1,4,-1).reshape(len(p)*4,-1)
        mask=active[:,None].expand(-1,4,-1).reshape(len(p)*4,-1)
        costs=profile(x,candidates.reshape(len(p)*4,-1,2),mask,ridge,False)['cost'].reshape(len(p),4)
        choice=costs.argmin(-1)
    accepted=candidates[torch.arange(len(p),device=p.device),choice]-p
    return accepted*active[...,None],dict(choice=choice,costs=costs)


def geometry_features(geometry,step,active):
    g=geometry['gradient'].reshape(len(step),-1,2)
    H=geometry['curvature'];diagonal=H.diagonal(dim1=-2,dim2=-1).reshape_as(g).clamp_min(1e-10)
    idx=torch.arange(step.shape[1],device=step.device)*2
    cross=H[:,idx,idx+1]/(diagonal[...,0]*diagonal[...,1]).sqrt()
    values=torch.cat(((g/diagonal.sqrt()).tanh(),torch.log1p(diagonal),cross[...,None],
        step/step.new_tensor([1.,4.]),geometry['cost'][:,None,None].expand(-1,step.shape[1],1)),-1)
    return values.float()*active[...,None]
