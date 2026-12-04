"""Count-conditioned profile updates with an equal-capacity statistics control."""
import math
import numpy as np
import torch
from torch import nn
from count_branch_model import CountBranchNet,masked_fractional_features
from conditional_residual import residual_features
from profiled_location import profile,accepted_step,geometry_features


class ProfileCountNet(CountBranchNet):
    def __init__(self,variant='feedback'):
        super().__init__('conditional')
        assert variant in ('statistics','feedback')
        self.profile_variant=variant
        self.geometry_embedding=nn.Sequential(nn.Linear(8,96),nn.GELU(),nn.LayerNorm(96))
        self.profile_control=nn.ModuleList([nn.Linear(96,2) for _ in range(self.stages)])
        for layer in self.profile_control:
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def evidence(self,x,p,active,observed,phase,order,stage):
        wave,gram,partial,atoms,amplitude=residual_features(x,p,active,True)
        c=(atoms.conj()*partial).sum(-1)
        features=masked_fractional_features(self.frft,observed,atoms,amplitude,c.conj()/c.abs().clamp_min(1e-6),phase,order,active)
        encoded=(self.wave[stage](wave)+self.frft.pool(features))*active[...,None]
        return encoded,gram

    def forward(self,signal,initial,base,valid):
        assert bool(valid.all())
        x=signal.to(torch.complex64);x=x/x.abs().square().sum(-1,keepdim=True).sqrt().clamp_min(1e-8)
        b=len(x);rank=base[...,2].argsort(-1)
        initial=initial.gather(1,rank[...,None].expand(-1,-1,2));base=base.gather(1,rank[...,None].expand(-1,-1,3))
        t=(torch.arange(128,device=x.device)-64)/128
        atoms=torch.exp(2j*torch.pi*(initial[...,0,None]*t+.5*initial[...,1,None]*t.square()))/np.sqrt(128)
        raw=(atoms.conj()*x[:,None]).sum(-1).abs()
        context=self.context(torch.cat((base,raw[...,None],raw.square()[...,None]),-1)).mean(1)
        mask=torch.arange(10,device=x.device)[None]<torch.arange(1,11,device=x.device)[:,None]
        active=mask[None].expand(b,-1,-1).reshape(b*10,10)
        p=initial[:,None,:10].expand(-1,10,-1,-1).clone().reshape(b*10,10,2)
        hidden=self.base(base[:,None,:10].expand(-1,10,-1,-1).reshape(b*10,10,3))*active[...,None]
        xb=x[:,None].expand(-1,10,-1).reshape(b*10,128)
        phase,order=self.frft.kernel()
        observed=self.frft.transform(x,phase)[:,None].expand(-1,10,-1,-1).reshape(b*10,32,128)
        pi=x.real.new_full((b,11),1/11);outputs=[]
        for stage in range(self.stages):
            geometry=profile(xb,p,active)
            pooled_hidden=(hidden*active[...,None]).sum(1)/active.sum(1,keepdim=True)
            controls=self.profile_control[stage](pooled_hidden)
            damping=.01*torch.exp(math.log(100)*controls[:,0].tanh())
            rate=controls[:,1].sigmoid()
            step,_=accepted_step(xb,p,active,geometry,damping,rate)
            features=geometry_features(geometry,step,active)
            extra=self.geometry_embedding(features)*active[...,None]
            if self.profile_variant=='feedback':p=(p.double()+step).float()
            encoded,gram=self.evidence(xb,p,active,observed,phase,order,stage)
            number=torch.arange(1,11,device=x.device,dtype=p.dtype)[None].expand(b,-1)/10
            mean_k=(pi*torch.arange(11,device=x.device)).sum(-1,keepdim=True)/10
            cond=self.condition(torch.stack((number,pi[:,1:],mean_k.expand(-1,10)),-1))
            ctx=(cond+context[:,None]).reshape(b*10,1,96)
            pair=torch.cat(((p[:,:,None]-p[:,None,:])/p.new_tensor([8.,32.]),gram[...,None]),-1)
            hidden=self.interaction[stage](hidden+encoded+extra+ctx,pair,active)
            p=(p+self.offset[stage](hidden).tanh()*p.new_tensor([1.,4.])).maximum(p.new_tensor([-32.,-68.])).minimum(p.new_tensor([32.,68.]))
            # Both controls refresh waveform and FrFT evidence after the MLP
            # correction. Reuse existing encoders and replace their old local
            # contribution while retaining learned interaction memory.
            refreshed,_=self.evidence(xb,p,active,observed,phase,order,stage)
            hidden=hidden+(refreshed-encoded)
            pooled=torch.cat(((hidden*active[...,None]).sum(1)/active.sum(1,keepdim=True),hidden.masked_fill(~active[...,None],-1e4).amax(1)),-1).reshape(b,10,192)
            logits=self.cardinality[stage](pooled.mean(1));pi=logits.softmax(-1)
            q=self.quality[stage](hidden).sigmoid()*active[...,None]
            q=q*(torch.arange(11,device=x.device)[None,None]>0)
            outputs.append((p.reshape(b,10,10,2),q.reshape(b,10,10,11),logits))
        return outputs
