"""Exact discrete symmetric-lag geometry, with no time-axis interpolation.

These are deterministic second-order features of the SAME observation.
Their algebra is not a claim of more information or improved detection.
"""
import torch


def sample_pair_products(x,lags):
    """x[n+d] conj(x[n]); center is n+d/2, including half-sample centers.

    Include odd d to connect both sample parities. No interpolation is used.
    """
    n=x.shape[-1];index=torch.arange(n,device=x.device)
    lags=torch.as_tensor(lags,device=x.device,dtype=torch.long)
    assert bool(((lags>0)&(lags<n)).all())
    upper=index[None]+lags[:,None];valid=upper<n
    product=x[...,upper.clamp_max(n-1)]*x[...,None,:].conj()
    return product*valid,valid


def sample_pair_coordinates(n,lags,device,dtype):
    lag=torch.as_tensor(lags,device=device,dtype=dtype)[:,None]
    center=(torch.arange(n,device=device,dtype=dtype)[None]+lag/2-n//2)/n
    return center,lag/n


def symmetric_products(x,lags):
    n=x.shape[-1];index=torch.arange(n,device=x.device)
    lags=torch.as_tensor(lags,device=x.device,dtype=torch.long)
    assert bool(((lags>0)&(lags<n//2)).all())
    upper=index[None]+lags[:,None];lower=index[None]-lags[:,None]
    valid=(upper<n)&(lower>=0)
    product=x[...,upper.clamp(0,n-1)]*x[...,lower.clamp(0,n-1)].conj()
    return product*valid,valid


def self_surface(parameters,amplitudes,n,lags):
    t=(torch.arange(n,device=parameters.device,dtype=parameters.dtype)-n//2)/n
    tau=2*torch.as_tensor(lags,device=parameters.device,dtype=parameters.dtype)/n
    phase=parameters[...,0,None,None]*tau[:,None]+parameters[...,1,None,None]*t*tau[:,None]
    return amplitudes.abs().square()[...,None,None]*torch.exp(2j*torch.pi*phase)/n


def pair_surface(p_i,p_j,c_i,c_j,n,lags):
    t=(torch.arange(n,device=p_i.device,dtype=p_i.dtype)-n//2)/n
    tau=2*torch.as_tensor(lags,device=p_i.device,dtype=p_i.dtype)/n
    df=p_i[...,0]-p_j[...,0];dg=p_i[...,1]-p_j[...,1]
    sf=p_i[...,0]+p_j[...,0];sg=p_i[...,1]+p_j[...,1]
    phase=df[...,None,None]*t+.5*dg[...,None,None]*t.square()+.5*sf[...,None,None]*tau[:,None]
    phase=phase+.5*sg[...,None,None]*t*tau[:,None]+.125*dg[...,None,None]*tau[:,None].square()
    return (c_i*c_j.conj())[...,None,None]*torch.exp(2j*torch.pi*phase)/n
