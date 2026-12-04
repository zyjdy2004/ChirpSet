"""Two deletions of compact_fixed: stage tying and fractional evidence removal.

One four-update R path, unchanged 32-query context, K=1..10 hypotheses and
quality/count outputs. Import by package name: legacy code imports root model.
"""
from pathlib import Path
import copy
import math
import sys
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'rerun/ojsp_selected_20261126'))
import common  # Sets up the unchanged legacy dependency paths.
from compact_model import CompactChirpSet
from conditional_residual import residual_features
from count_branch_model import masked_fractional_features
from profiled_location import profile, direction, geometry_features
from damped_location import damped_step

VARIANTS = ('untied_frft', 'untied_wave', 'shared_frft', 'shared_wave')
STAGE_MODULES = ('wave', 'interaction', 'profile_control', 'shared_damping',
                 'quality', 'cardinality')


class CoreChirpSet(nn.Module):
    def __init__(self, variant='untied_frft', original=None):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f'Unknown core variant: {variant}')
        original = CompactChirpSet('compact_fixed') if original is None else original
        if not isinstance(original, CompactChirpSet) or original.variant != 'compact_fixed':
            raise ValueError('original must be a compact_fixed CompactChirpSet')
        if original.stages != 4:
            raise ValueError('The core study fixes exactly four updates')
        self.variant = variant
        self.share_stage = variant.startswith('shared_')
        self.use_frft = variant.endswith('_frft')
        self.stages = 4
        # Preserve parent registration/parameter order as well as tensor values.
        for name in ('base', 'frft', 'wave', 'context', 'condition', 'geometry_embedding',
                     'profile_control', 'quality', 'cardinality', 'interaction', 'shared_damping'):
            if name == 'frft' and not self.use_frft:
                continue
            module = getattr(original, name)
            if name in STAGE_MODULES:
                if len(module) != 4:
                    raise ValueError(f'{name} must contain four parent stages')
                if self.share_stage:
                    module = nn.ModuleList([module[0]])
            setattr(self, name, copy.deepcopy(module))
        self.register_buffer('training_guard_counts', original.training_guard_counts.detach().clone(), persistent=False)

    def _evidence(self, x, p, active, observed, phase, order, s):
        wave, gram, partial, atoms, amplitude = residual_features(x, p, active, True)
        if self.use_frft:
            c = (atoms.conj()*partial).sum(-1)
            features = masked_fractional_features(self.frft, observed, atoms, amplitude,
                c.conj()/c.abs().clamp_min(1e-6), phase, order, active)
            encoded = (self.wave[s](wave)+self.frft.pool(features))*active[..., None]
        else:
            encoded = self.wave[s](wave)*active[..., None]
        return encoded, gram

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
        observed=phase=order=None
        if self.use_frft:
            phase,order=self.frft.kernel()
            observed=self.frft.transform(x,phase)[:,None].expand(-1,10,-1,-1).reshape(b*10,32,128)
        pi=x.real.new_full((b,11),1/11);outputs=[]
        for stage in range(self.stages):
            s=0 if self.share_stage else stage
            geometry=profile(xb,p,active)
            pooled_hidden=(hidden*active[...,None]).sum(1)/active.sum(1,keepdim=True)
            controls=self.profile_control[s](pooled_hidden)
            damping=.01*torch.exp(math.log(100)*controls[:,0].tanh())
            rate=controls[:,1].sigmoid()
            preview=direction(geometry,damping,active)*rate.double()[:,None,None]
            extra=self.geometry_embedding(geometry_features(geometry,preview,active))*active[...,None]
            encoded,_=self._evidence(xb,p,active,observed,phase,order,s)
            number=torch.arange(1,11,device=x.device,dtype=p.dtype)[None].expand(b,-1)/10
            mean_k=(pi*torch.arange(11,device=x.device)).sum(-1,keepdim=True)/10
            cond=self.condition(torch.stack((number,pi[:,1:],mean_k.expand(-1,10)),-1))
            ctx=(cond+context[:,None]).reshape(b*10,1,96)
            hidden=self.interaction[s](hidden+encoded+extra+ctx,None,active)
            pooled=(hidden*active[...,None]).sum(1)/active.sum(1,keepdim=True)
            factor=torch.exp(math.log(10)*self.shared_damping[s](pooled).tanh())
            diagonal=(damping[:,None]*factor)[:,:,None].expand(-1,10,2)
            p,info=damped_step(xb,p,active,geometry,diagonal,rate);p=p.float()
            if self.training and torch.is_grad_enabled():
                self.training_guard_counts.add_(torch.bincount(info['choice'],minlength=4))
            refreshed,_=self._evidence(xb,p,active,observed,phase,order,s)
            hidden=hidden+(refreshed-encoded)
            pooled=torch.cat(((hidden*active[...,None]).sum(1)/active.sum(1,keepdim=True),hidden.masked_fill(~active[...,None],-1e4).amax(1)),-1).reshape(b,10,192)
            logits=self.cardinality[s](pooled.mean(1));pi=logits.softmax(-1)
            q=self.quality[s](hidden).sigmoid()*active[...,None]
            q=q*(torch.arange(11,device=x.device)[None,None]>0)
            outputs.append((p.reshape(b,10,10,2),q.reshape(b,10,10,11),logits))
        return outputs
