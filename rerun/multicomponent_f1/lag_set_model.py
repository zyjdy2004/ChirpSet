"""Jointly trained linear/FrFT and complex time-lag evidence for set updates."""
import torch
from torch import nn
from frft_set_model import FrFTSetNet
from conditional_residual import residual_features
from symmetric_lag_geometry import sample_pair_products,sample_pair_coordinates


class LagEvidence(nn.Module):
    def __init__(self,complex_phase=True):
        super().__init__();self.complex_phase=complex_phase
        self.register_buffer('lags',torch.tensor([1,2,3,5,8,13,21,31]))
        self.encoder=nn.Sequential(nn.Conv2d(6,12,3,padding=1),nn.GELU(),
            nn.Conv2d(12,16,3,padding=1,stride=(1,2)),nn.GELU(),
            nn.AdaptiveAvgPool2d((2,4)),nn.Flatten(),nn.Linear(128,96),nn.GELU(),nn.LayerNorm(96))

    def features(self,atoms,partial):
        n=atoms.shape[-1];z=n*atoms.conj()*partial
        product,valid=sample_pair_products(z,self.lags)
        real=product.real if self.complex_phase else product.abs()
        imag=product.imag if self.complex_phase else product.imag*0
        center,tau=sample_pair_coordinates(n,self.lags,z.device,z.real.dtype)
        shape=product.real.shape
        fields=(torch.asinh(real),torch.asinh(imag),torch.asinh(product.abs()),
                valid.expand(shape).to(real.dtype),center.expand(shape)*valid,(tau.expand(shape))*valid)
        return torch.stack(fields,-3)

    def forward(self,atoms,partial):
        f=self.features(atoms,partial);b,q=f.shape[:2]
        return self.encoder(f.reshape(b*q,*f.shape[2:])).reshape(b,q,96)


class LagSetNet(FrFTSetNet):
    def __init__(self,variant='complex'):
        super().__init__();assert variant in ('energy','complex')
        self.variant=variant;self.lag=LagEvidence(variant=='complex')
        self.lag_enabled=True

    def forward(self,signal,initial,base,valid):
        x=signal.to(torch.complex64);x=x/x.abs().square().sum(-1,keepdim=True).sqrt().clamp_min(1e-8)
        phase,order=self.frft.kernel();observed=self.frft.transform(x,phase)
        p=initial.clone();hidden=self.base(base)*valid[...,None];outputs=[]
        for stage in range(self.stages):
            wave,gram,partial,atoms,amplitude=residual_features(x,p,valid,return_partial=True)
            c=(atoms.conj()*partial).sum(-1);reference=c.conj()/c.abs().clamp_min(1e-6)
            fractional=self.frft.query_features(observed,atoms,amplitude,reference,phase,order)
            evidence=self.frft.pool(fractional)*valid[...,None]
            if self.lag_enabled:evidence=evidence+self.lag(atoms,partial)*valid[...,None]
            pair=torch.cat(((p[:,:,None]-p[:,None,:])/p.new_tensor([8.,32.]),gram[...,None]),-1)
            hidden=self.interaction[stage](hidden+self.wave[stage](wave)+evidence,pair,valid)
            p=p+self.offset[stage](hidden).tanh()*p.new_tensor([1.,4.])
            p=p.maximum(p.new_tensor([-32.,-68.])).minimum(p.new_tensor([32.,68.]))
            pooled=torch.cat(((hidden*valid[...,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1),
                hidden.masked_fill(~valid[...,None],-1e4).amax(1)),-1)
            q=self.quality[stage](hidden).sigmoid()*valid[...,None]
            q=q*(torch.arange(33,device=q.device)[None,None,:]>0)
            outputs.append((p,q,self.cardinality[stage](pooled)))
        return outputs
