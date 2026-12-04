"""Actual compact modules, initialized from the original random initialization.

Fixed order buffers, one scalar damping head per branch/stage, and optionally
slotwise value updates with Q/K and pair-bias parameters physically removed.
"""
import copy
import math
import numpy as np
import torch
from torch import nn
import common
from common import DampedCountNet
from profiled_location import profile, direction, geometry_features
from damped_location import damped_step

VARIANTS = ('shared_fixed', 'compact_fixed')


class SlotUpdate(nn.Module):
    def __init__(self, original):
        super().__init__()
        width = original.width
        self.norm = copy.deepcopy(original.norm)
        self.value = nn.Linear(width, width, device=original.qkv.weight.device)
        with torch.no_grad():
            self.value.weight.copy_(original.qkv.weight[2*width:])
            self.value.bias.copy_(original.qkv.bias[2*width:])
        self.out = copy.deepcopy(original.out)
        self.ff = copy.deepcopy(original.ff)

    def forward(self, x, pair, valid):
        x = x+self.out(self.value(self.norm(x)))
        return (x+self.ff(x))*valid[..., None]


class CompactChirpSet(nn.Module):
    def __init__(self, variant='shared_fixed', original=None):
        super().__init__()
        assert variant in VARIANTS
        original = DampedCountNet('coordinate') if original is None else original
        self.variant = variant
        self.stages = original.stages
        for name in ('base','frft','wave','context','condition','geometry_embedding',
                     'profile_control','quality','cardinality'):
            setattr(self, name, copy.deepcopy(getattr(original, name)))
        device = self.frft.orders.device
        del self.frft.orders
        self.frft.register_buffer('orders', torch.linspace(.5,1.5,32,device=device))
        self.interaction = (nn.ModuleList([SlotUpdate(v) for v in original.interaction])
                            if variant == 'compact_fixed' else copy.deepcopy(original.interaction))
        self.shared_damping = nn.ModuleList([nn.Linear(96,1,device=device) for _ in range(self.stages)])
        # Zero initialization equals the original unit coordinate multiplier.
        for layer in self.shared_damping:
            nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
        self.register_buffer('training_guard_counts',torch.zeros(4,dtype=torch.int64,device=device),persistent=False)

    evidence = DampedCountNet.evidence

    def forward(self, signal, initial, base, valid):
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
            pair=None
            if self.variant=='shared_fixed':
                pair=torch.cat(((p[:,:,None]-p[:,None,:])/p.new_tensor([8.,32.]),gram[...,None]),-1)
            hidden=self.interaction[stage](hidden+encoded+extra+ctx,pair,active)
            pooled=(hidden*active[...,None]).sum(1)/active.sum(1,keepdim=True)
            factor=torch.exp(math.log(10)*self.shared_damping[stage](pooled).tanh())
            diagonal=(damping[:,None]*factor)[:,:,None].expand(-1,10,2)
            p,info=damped_step(xb,p,active,geometry,diagonal,rate);p=p.float()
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


def load_compact(folder, variant):
    import json
    record=torch.load(folder/'model.pth',map_location='cpu',weights_only=False)
    done=json.loads((folder/'done.json').read_text())
    assert done['status']=='complete' and common.digest(folder/'model.pth')==done['checkpoint_sha256']
    assert record['initialization']['variant']==variant
    assert record['initialization']['backbone_sources']==common.selected_sources()
    assert record['sources']['compact_model.py']==common.digest(__file__)
    model=CompactChirpSet(variant).cuda().eval();model.load_state_dict(record['model'])
    return model
