"""Continuous set decoder with signal-conditioned interacting queries."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from pilot import Interaction, BASE_DIM


def cardinality_distribution(logits,valid):
    probability=logits.sigmoid()*valid
    distribution=torch.ones(len(logits),1,device=logits.device)
    for i in range(logits.shape[1]):
        p=probability[:,i,None]
        distribution=F.pad(distribution*(1-p),(0,1))+F.pad(distribution*p,(1,0))
    return distribution


def signal_features(signal,parameters,valid):
    """Global phase invariant features, differentiable in every query location."""
    x=signal.to(torch.complex64)
    x=x/x.abs().square().sum(-1,keepdim=True).sqrt().clamp_min(1e-8)
    t=(torch.arange(128,device=x.device)-64)/128
    phase=2*torch.pi*(parameters[...,0,None]*t+.5*parameters[...,1,None]*t.square())
    atoms=torch.exp(1j*phase)/np.sqrt(128)*valid[...,None]
    gram=atoms.conj()@atoms.transpose(-1,-2)
    c=(atoms.conj()*x[:,None]).sum(-1)
    inv=torch.linalg.inv(gram+.05*torch.eye(parameters.shape[1],device=x.device))
    amplitude=(inv@c[...,None])[...,0]
    residual=x-(atoms*amplitude[...,None]).sum(1)
    reference=c.conj()/c.abs().clamp_min(1e-6)
    features=[]
    for df in (-1.,0.,1.):
        for dg in (-4.,0.,4.):
            modulation=torch.exp(-2j*torch.pi*(df*t+.5*dg*t.square()))
            z=(atoms.conj()*modulation*x[:,None]).sum(-1)*reference
            features.extend([z.real,z.imag,z.abs()])
    for segment in (atoms.conj()*x[:,None]).chunk(4,-1):
        z=segment.sum(-1)*reference
        features.extend([z.real,z.imag,z.abs()])
    variance=inv.diagonal(dim1=-2,dim2=-1).real.clamp_min(1e-6)
    features.extend([amplitude.abs(),variance/20,amplitude.abs().square()/variance,
                     residual.abs().square().sum(-1,keepdim=True).expand_as(c.real),c.abs()])
    f=torch.stack(features,-1)*valid[...,None]
    return f,gram.abs()


class ContinuousSetDecoder(nn.Module):
    def __init__(self,move=True,stages=4):
        super().__init__();self.move=move;self.stages=stages
        self.base=nn.Sequential(nn.Linear(BASE_DIM+1,96),nn.GELU(),nn.LayerNorm(96))
        self.wave=nn.ModuleList([nn.Sequential(nn.Linear(44,96),nn.GELU(),nn.LayerNorm(96)) for _ in range(stages)])
        self.interaction=nn.ModuleList([Interaction() for _ in range(stages)])
        self.offset=nn.ModuleList([nn.Linear(96,2) for _ in range(stages)])
        self.existence=nn.ModuleList([nn.Linear(96,1) for _ in range(stages)])
        for layer in self.offset:
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        for layer in self.existence:nn.init.constant_(layer.bias,-1.)

    def forward(self,signal,initial,base,valid):
        p=initial.clone();hidden=self.base(base)*valid[...,None];outputs=[]
        for wave,interaction,offset,existence in zip(self.wave,self.interaction,self.offset,self.existence):
            f,gram=signal_features(signal,p,valid)
            pair=torch.cat(((p[:,:,None]-p[:,None,:])/p.new_tensor([8.,32.]),gram[...,None]),-1)
            hidden=interaction(hidden+wave(f),pair,valid)
            delta=offset(hidden).tanh()*p.new_tensor([1.,4.])
            if self.move:p=(p+delta).maximum(p.new_tensor([-32.,-68.])).minimum(p.new_tensor([32.,68.]))
            logits=existence(hidden)[...,0].masked_fill(~valid,-20.)
            outputs.append((p,logits))
        return outputs


def set_loss(outputs,valid,truth,k):
    """Permutation invariant matching, existence and induced count likelihood."""
    terms=[]
    # Auxiliary supervision gives every unfolded update a signal.
    for p,logits in outputs:
        labels=torch.zeros_like(logits);predicted=[];targets=[]
        cost=(p.detach()[:,:,None]-truth[:,None]).abs()/p.new_tensor([1.,4.])
        cost=cost.sum(-1).cpu().numpy()
        prob=logits.detach().sigmoid().cpu().numpy();mask=valid.cpu().numpy()
        for i,number in enumerate(k.cpu().tolist()):
            if not number:continue
            usable=np.flatnonzero(mask[i]);matrix=cost[i,usable,:number]-.5*prob[i,usable,None]
            row,col=linear_sum_assignment(matrix);row=usable[row]
            labels[i,row]=1;predicted.append(p[i,row]);targets.append(truth[i,col])
        bce=(F.binary_cross_entropy_with_logits(logits,labels,reduction='none')*valid).sum()/valid.sum().clamp_min(1)
        distribution=cardinality_distribution(logits,valid)
        nll=-distribution.gather(1,k[:,None]).clamp_min(1e-12).log().mean()
        loc=logits.sum()*0
        if predicted:
            error=(torch.cat(predicted)-torch.cat(targets))/p.new_tensor([1.,4.])
            loc=F.smooth_l1_loss(error,torch.zeros_like(error))
        terms.append(2*bce+.2*nll+.25*loc)
    return torch.stack(terms).mean()
