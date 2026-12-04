"""Single functional deletions of the current 66,022-parameter ff48 core.

Every retained tensor is deep-copied, under its original name, from PROVIDED
WidthCore('ff48') weights (or the default fresh ff48 constructor). There are no
new learned values, random draws, masks over deleted parameters, or frozen
substitutes. Physical proposal inputs, fixed controls and damped updates stay
unchanged. Quality and cardinality heads deliberately remain intact.

Four stages are the training default. For the checkpoint's two-stage inference
prefix, construct from an intact four-stage parent, call eval(), then set
``model.stages = 2``. This module neither loads data nor runs training.
"""
import copy
import math

import numpy as np
import torch
from torch import nn

from rerun.f1_core_controls_20261130.model import _ZeroControl
from rerun.f1_core_search_20261130.model import (
    STAGE_MODULES, profile, direction, geometry_features, damped_step,
    residual_features,
)
from rerun.f1_core_width_20261130.model import WidthCore
from compact_model import SlotUpdate


VARIANTS = (
    'baseline', 'no_base', 'no_wave', 'no_context', 'no_condition',
    'no_geometry', 'no_value_out', 'no_ff', 'no_refresh', 'reset_hidden',
)
PARAMS = dict(zip(VARIANTS, (
    66022, 65446, 61510, 65254, 56326, 64966, 47206, 56470, 66022, 66022,
)))
REMOVED_MODULES = {
    'baseline': (),
    'no_base': ('base',),
    'no_wave': ('wave',),
    'no_context': ('context',),
    'no_condition': ('condition',),
    'no_geometry': ('geometry_embedding',),
    'no_value_out': ('interaction.0.norm', 'interaction.0.value', 'interaction.0.out'),
    'no_ff': ('interaction.0.ff',),
    'no_refresh': (),
    'reset_hidden': (),
}


def _parameter_shapes():
    """The frozen ff48 tensor schema, in its original registration order."""
    shapes = {}

    def linear(name, inputs, outputs):
        shapes[name+'.weight'] = (outputs, inputs)
        shapes[name+'.bias'] = (outputs,)

    def norm(name, width):
        shapes[name+'.weight'] = (width,)
        shapes[name+'.bias'] = (width,)

    for name, inputs in (('base', 3), ('wave.0', 44), ('context', 5)):
        linear(name+'.0', inputs, 96)
        norm(name+'.2', 96)
    linear('condition.0', 3, 96)
    linear('condition.2', 96, 96)
    linear('geometry_embedding.0', 8, 96)
    norm('geometry_embedding.2', 96)
    linear('quality.0', 96, 11)
    norm('cardinality.0.0', 192)
    linear('cardinality.0.1', 192, 96)
    linear('cardinality.0.3', 96, 11)
    norm('interaction.0.norm', 96)
    linear('interaction.0.value', 96, 96)
    linear('interaction.0.out', 96, 96)
    norm('interaction.0.ff.0', 96)
    linear('interaction.0.ff.1', 96, 48)
    linear('interaction.0.ff.3', 48, 96)
    return shapes


PARENT_PARAMETER_SHAPES = _parameter_shapes()
REMOVED_KEYS = {
    variant: tuple(name for name in PARENT_PARAMETER_SHAPES
                   if any(name.startswith(module+'.')
                          for module in REMOVED_MODULES[variant]))
    for variant in VARIANTS
}


def _validate_original(original):
    """Reject changed architectures without constructing another random model."""
    if (type(original) is not WidthCore or getattr(original, 'variant', None) != 'ff48'
            or type(getattr(original, 'stages', None)) is not int or original.stages != 4
            or getattr(original, 'share_stage', None) is not True
            or getattr(original, 'use_frft', None) is not False
            or hasattr(original, 'frft')
            or not getattr(original, 'carry_memory', True)
            or not getattr(original, 'use_condition', True)
            or 'forward' in original.__dict__ or '_evidence' in original.__dict__):
        raise ValueError('original must be an intact four-stage WidthCore(\'ff48\')')
    for name in STAGE_MODULES:
        family = getattr(original, name, None)
        if type(family) is not nn.ModuleList or len(family) != 1:
            raise ValueError(f'original {name} must contain exactly one shared block')
    for name, width in (('profile_control', 2), ('shared_damping', 1)):
        layer = getattr(original, name)[0]
        if (type(layer) is not _ZeroControl or layer.out_features != width
                or list(layer.parameters()) or list(layer.buffers())
                or 'forward' in layer.__dict__):
            raise ValueError(f'original {name}[0] must be a state-free zero control')
    interaction = original.interaction[0]
    if (type(interaction) is not SlotUpdate
            or type(getattr(interaction, 'norm', None)) is not nn.LayerNorm
            or type(getattr(interaction, 'value', None)) is not nn.Linear
            or type(getattr(interaction, 'out', None)) is not nn.Linear
            or type(original.quality[0]) is not nn.Linear):
        raise ValueError('original must retain the unchanged SlotUpdate and quality head')
    guard = getattr(original, 'training_guard_counts', None)
    if (not isinstance(guard, torch.Tensor) or guard.shape != (4,)
            or guard.dtype != torch.int64
            or 'training_guard_counts' not in original._non_persistent_buffers_set):
        raise ValueError('original must retain its four-choice nonpersistent guard buffer')
    sequences = (
        (getattr(original, 'base', None), (nn.Linear, nn.GELU, nn.LayerNorm)),
        (original.wave[0], (nn.Linear, nn.GELU, nn.LayerNorm)),
        (getattr(original, 'context', None), (nn.Linear, nn.GELU, nn.LayerNorm)),
        (getattr(original, 'condition', None), (nn.Linear, nn.GELU, nn.Linear)),
        (getattr(original, 'geometry_embedding', None), (nn.Linear, nn.GELU, nn.LayerNorm)),
        (original.cardinality[0], (nn.LayerNorm, nn.Linear, nn.GELU, nn.Linear)),
        (getattr(original.interaction[0], 'ff', None), (nn.LayerNorm, nn.Linear, nn.GELU, nn.Linear)),
    )
    for sequence, types in sequences:
        if (type(sequence) is not nn.Sequential
                or tuple(type(layer) for layer in sequence) != types):
            raise ValueError('original must retain all frozen ff48 layer types')
    parameters = dict(original.named_parameters())
    if (tuple(parameters) != tuple(PARENT_PARAMETER_SHAPES)
            or any(tuple(parameters[name].shape) != shape
                   for name, shape in PARENT_PARAMETER_SHAPES.items())
            or tuple(original.state_dict()) != tuple(PARENT_PARAMETER_SHAPES)):
        raise ValueError('original must retain the exact 40-tensor ff48 schema')
    for name, module in original.named_modules():
        if 'forward' in module.__dict__:
            raise ValueError(f'original module {name} must not override forward')
        if type(module) is nn.Linear:
            if (module.weight.shape != (module.out_features, module.in_features)
                    or module.bias is None or module.bias.shape != (module.out_features,)):
                raise ValueError(f'original {name} Linear metadata must match its tensors')
        elif type(module) is nn.LayerNorm:
            if (tuple(module.normalized_shape) != tuple(module.weight.shape)
                    or module.eps != 1e-5 or not module.elementwise_affine):
                raise ValueError(f'original {name} LayerNorm must be unchanged')
        elif type(module) is nn.GELU and module.approximate != 'none':
            raise ValueError(f'original {name} GELU must be unchanged')


class _FFOnly(nn.Module):
    """Keep only FF and its residual; no norm/value/out modules remain."""
    def __init__(self, copied):
        super().__init__()
        self.training = copied.training
        self.ff = copied.ff

    def forward(self, x, pair, valid):
        return (x+self.ff(x))*valid[..., None]


class _ValueOutOnly(nn.Module):
    """Keep only norm/value/out and its residual; no FF module remains."""
    def __init__(self, copied):
        super().__init__()
        self.training = copied.training
        self.norm, self.value, self.out = copied.norm, copied.value, copied.out

    def forward(self, x, pair, valid):
        x = x+self.out(self.value(self.norm(x)))
        return x*valid[..., None]


class ModuleDeletionCore(WidthCore):
    def __init__(self, variant='baseline', original=None):
        nn.Module.__init__(self)
        if variant not in VARIANTS:
            raise ValueError(f'Unknown module-deletion variant: {variant}')
        original = WidthCore('ff48') if original is None else original
        _validate_original(original)
        # Preserve modes, requires_grad, parameter order, and nonpersistent guards.
        # No parameter initializer or RNG call may occur after this parent copy.
        self.__dict__.update(copy.deepcopy(original).__dict__)
        self.variant = variant
        self.expected_parameters = PARAMS[variant]
        self.removed_keys = REMOVED_KEYS[variant]
        self.use_base = variant != 'no_base'
        self.use_wave = variant != 'no_wave'
        self.use_context = variant != 'no_context'
        self.use_condition = variant != 'no_condition'
        self.use_geometry = variant != 'no_geometry'
        self.use_refresh = variant != 'no_refresh'
        self.carry_memory = variant != 'reset_hidden'
        for name in REMOVED_MODULES[variant]:
            if '.' not in name:
                delattr(self, name)
        if variant == 'no_value_out':
            self.interaction[0] = _FFOnly(self.interaction[0])
        elif variant == 'no_ff':
            self.interaction[0] = _ValueOutOnly(self.interaction[0])

    def _evidence(self, x, p, active, observed, phase, order, s):
        # This helper is called only when wave exists; no_wave skips BOTH calls.
        wave, gram, partial, atoms, amplitude = residual_features(x, p, active, True)
        return self.wave[s](wave)*active[..., None], gram

    def forward(self, signal, initial, base, valid):
        if type(self.stages) is not int or not 1 <= self.stages <= 4:
            raise ValueError('stages must be an integer in [1, 4]')
        assert bool(valid.all())
        x=signal.to(torch.complex64);x=x/x.abs().square().sum(-1,keepdim=True).sqrt().clamp_min(1e-8)
        b=len(x);rank=base[...,2].argsort(-1)
        initial=initial.gather(1,rank[...,None].expand(-1,-1,2));base=base.gather(1,rank[...,None].expand(-1,-1,3))
        if self.use_context:
            t=(torch.arange(128,device=x.device)-64)/128
            atoms=torch.exp(2j*torch.pi*(initial[...,0,None]*t+.5*initial[...,1,None]*t.square()))/np.sqrt(128)
            raw=(atoms.conj()*x[:,None]).sum(-1).abs()
            context=self.context(torch.cat((base,raw[...,None],raw.square()[...,None]),-1)).mean(1)
        mask=torch.arange(10,device=x.device)[None]<torch.arange(1,11,device=x.device)[:,None]
        active=mask[None].expand(b,-1,-1).reshape(b*10,10)
        p=initial[:,None,:10].expand(-1,10,-1,-1).clone().reshape(b*10,10,2)
        if self.use_base:
            hidden0=self.base(base[:,None,:10].expand(-1,10,-1,-1).reshape(b*10,10,3))*active[...,None]
        else:
            hidden0=x.real.new_zeros((b*10,10,96))
        hidden=hidden0
        xb=x[:,None].expand(-1,10,-1).reshape(b*10,128)
        observed=phase=order=None
        pi=x.real.new_full((b,11),1/11);outputs=[]
        for stage in range(self.stages):
            input_hidden=hidden if self.carry_memory else hidden0
            geometry=profile(xb,p,active)
            pooled_hidden=(input_hidden*active[...,None]).sum(1)/active.sum(1,keepdim=True)
            controls=self.profile_control[0](pooled_hidden)
            damping=.01*torch.exp(math.log(100)*controls[:,0].tanh())
            rate=controls[:,1].sigmoid()
            if self.use_geometry:
                preview=direction(geometry,damping,active)*rate.double()[:,None,None]
                extra=self.geometry_embedding(geometry_features(geometry,preview,active))*active[...,None]
            if self.use_wave:
                encoded,_=self._evidence(xb,p,active,observed,phase,order,0)
            if self.use_condition:
                number=torch.arange(1,11,device=x.device,dtype=p.dtype)[None].expand(b,-1)/10
                mean_k=(pi*torch.arange(11,device=x.device)).sum(-1,keepdim=True)/10
                cond=self.condition(torch.stack((number,pi[:,1:],mean_k.expand(-1,10)),-1))
                if self.use_context:
                    ctx=(cond+context[:,None]).reshape(b*10,1,96)
                else:
                    ctx=cond.reshape(b*10,1,96)
            else:
                ctx=context[:,None].expand(-1,10,-1).reshape(b*10,1,96)
            # Preserve the parent's left-associated sum exactly when retained.
            neural_input=input_hidden
            if self.use_wave:
                neural_input=neural_input+encoded
            if self.use_geometry:
                neural_input=neural_input+extra
            hidden=self.interaction[0](neural_input+ctx,None,active)
            pooled=(hidden*active[...,None]).sum(1)/active.sum(1,keepdim=True)
            factor=torch.exp(math.log(10)*self.shared_damping[0](pooled).tanh())
            diagonal=(damping[:,None]*factor)[:,:,None].expand(-1,10,2)
            p,info=damped_step(xb,p,active,geometry,diagonal,rate);p=p.float()
            if self.training and torch.is_grad_enabled():
                self.training_guard_counts.add_(torch.bincount(info['choice'],minlength=4))
            if self.use_wave and self.use_refresh:
                refreshed,_=self._evidence(xb,p,active,observed,phase,order,0)
                hidden=hidden+(refreshed-encoded)
            pooled=torch.cat(((hidden*active[...,None]).sum(1)/active.sum(1,keepdim=True),hidden.masked_fill(~active[...,None],-1e4).amax(1)),-1).reshape(b,10,192)
            logits=self.cardinality[0](pooled.mean(1));pi=logits.softmax(-1)
            q=self.quality[0](hidden).sigmoid()*active[...,None]
            q=q*(torch.arange(11,device=x.device)[None,None]>0)
            outputs.append((p.reshape(b,10,10,2),q.reshape(b,10,10,11),logits))
        return outputs
