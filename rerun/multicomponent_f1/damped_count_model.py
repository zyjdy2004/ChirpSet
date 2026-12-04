"""Learned uniform or coordinate damping instead of free MLP displacement."""
import math
import numpy as np
import torch
from profile_count_model import ProfileCountNet
from profiled_location import profile,direction,geometry_features
from damped_location import damped_step


class DampedCountNet(ProfileCountNet):
    def __init__(self,variant='coordinate'):
        super().__init__('feedback')
        assert variant in ('uniform','coordinate')
        self.damping_variant=variant
        self.register_buffer('training_guard_counts',torch.zeros(4,dtype=torch.int64),persistent=False)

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
            preview=direction(geometry,damping,active)*rate.double()[:,None,None]
            extra=self.geometry_embedding(geometry_features(geometry,preview,active))*active[...,None]
            encoded,gram=self.evidence(xb,p,active,observed,phase,order,stage)
            number=torch.arange(1,11,device=x.device,dtype=p.dtype)[None].expand(b,-1)/10
            mean_k=(pi*torch.arange(11,device=x.device)).sum(-1,keepdim=True)/10
            cond=self.condition(torch.stack((number,pi[:,1:],mean_k.expand(-1,10)),-1))
            ctx=(cond+context[:,None]).reshape(b*10,1,96)
            pair=torch.cat(((p[:,:,None]-p[:,None,:])/p.new_tensor([8.,32.]),gram[...,None]),-1)
            hidden=self.interaction[stage](hidden+encoded+extra+ctx,pair,active)
            log_factor=math.log(10)*self.offset[stage](hidden).tanh()
            if self.damping_variant=='uniform':
                average=(log_factor*active[...,None]).sum((1,2))/(2*active.sum(1))
                log_factor=average[:,None,None].expand_as(log_factor)
            coordinate_damping=damping[:,None,None]*log_factor.exp()
            p,info=damped_step(xb,p,active,geometry,coordinate_damping,rate);p=p.float()
            if self.training and torch.is_grad_enabled():
                self.training_guard_counts.add_(torch.bincount(info['choice'],minlength=4))
            refreshed,_=self.evidence(xb,p,active,observed,phase,order,stage)
            hidden=hidden+(refreshed-encoded)
            pooled=torch.cat(((hidden*active[...,None]).sum(1)/active.sum(1,keepdim=True),hidden.masked_fill(~active[...,None],-1e4).amax(1)),-1).reshape(b,10,192)
            logits=self.cardinality[stage](pooled.mean(1));pi=logits.softmax(-1)
            q=self.quality[stage](hidden).sigmoid()*active[...,None]
            q=q*(torch.arange(11,device=x.device)[None,None]>0)
            outputs.append((p.reshape(b,10,10,2),q.reshape(b,10,10,11),logits))
        return outputs
