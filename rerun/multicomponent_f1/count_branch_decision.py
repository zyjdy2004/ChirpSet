"""Complete-hypothesis pooled-F1 decision from predicted matching events."""
import numpy as np


def moments(quality, cardinality):
    q=np.asarray(quality,float);pi=np.asarray(cardinality,float)
    k=np.arange(pi.shape[-1])
    capped=q*np.minimum(1,k[None,None,None,:]/np.maximum(q.sum(2,keepdims=True),1e-12))
    mu=(capped*pi[:,None,None,:]).sum((2,3))
    expected=(pi*k).sum(-1)
    return mu,expected


def decide(mu,expected,ratio=None,cutoff=0.):
    mu=np.asarray(mu,float);expected=np.asarray(expected,float)
    size=np.arange(1,mu.shape[1]+1)
    if ratio is None:
        low,high=0.,1.
        for _ in range(64):
            value=(low+high)/2
            balance=np.maximum((2*mu-value*size).max(1),0).sum()-value*expected.sum()
            if balance>0:low=value
            else:high=value
        ratio=(low+high)/2
    utility=2*mu-ratio*size
    score=utility.max(1)
    choice=np.where(score>cutoff,utility.argmax(1)+1,0)
    return choice,dict(ratio=float(ratio),cutoff=float(cutoff)),score
