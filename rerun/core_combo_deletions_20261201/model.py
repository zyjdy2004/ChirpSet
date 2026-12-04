"""Cumulative deletions of the frozen 66,022-parameter ff48 core.
Nine blocks can be removed together: base, wave, context, condition, geometry,
value_out, ff, refresh, reset_hidden. Forward switches depend only on frozenset
membership; retained tensors are deep-copied in order from PROVIDED
WidthCore('ff48') weights without re-initialization, masks or RNG use. Geometry
removal keeps profile gradient and curvature for damped_step, so every physical
stage stays byte-identical under arbitrary neural weights; four stages train,
and a two-stage prefix needs only an intact four-stage parent and stages = 2.
"""
import copy
import math

import numpy as np
import torch
from torch import nn

from rerun.f1_core_controls_20261130.model import _ZeroControl
from rerun.f1_core_search_20261130.model import (
    STAGE_MODULES, profile, direction, geometry_features, damped_step, residual_features,
)
from rerun.f1_core_width_20261130.model import WidthCore
from compact_model import SlotUpdate


DELETABLE = frozenset(('base', 'wave', 'context', 'condition', 'geometry',
                       'value_out', 'ff', 'refresh', 'reset_hidden', 'cardinality'))
EXPECTED_PARAMS = {
    frozenset(('value_out', 'base')): 46630,
    frozenset(('value_out', 'base', 'refresh', 'reset_hidden')): 46630,
    frozenset(('base', 'geometry')): 64390,
    frozenset(('value_out', 'geometry')): 46150,
    frozenset(('value_out', 'base', 'geometry')): 45574,
    # Compute-first cumulative arms: wave carries both evidence calls, so it is
    # the largest measured latency reduction (−21.0% end-to-end as a single
    # deletion) and refresh is already subsumed once wave is absent.
    frozenset(('wave', 'base')): 60934,
    frozenset(('value_out', 'wave')): 42694,
    frozenset(('value_out', 'wave', 'base')): 42118,
    frozenset(('value_out', 'wave', 'geometry')): 41638,
    frozenset(('value_out', 'wave', 'base', 'geometry')): 41062,
    # Context-free arm: the only cumulative shape that may stop the front end
    # at 10 proposals, because the retained context block would consume all 32.
    frozenset(('value_out', 'wave', 'base', 'context')): 41350,
    # FF branch removed from the compute-first arm: the slot-wise feed-forward
    # is the remaining core cost because it runs on all 100 slots per branch.
    frozenset(('value_out', 'wave', 'base', 'context', 'ff')): 31798,
    # Cardinality head removed: the largest remaining parameter block. It is
    # time-irrelevant (measured 1.3% of end-to-end), so this is a parameter
    # experiment, and pi becomes a fixed uniform distribution.
    frozenset(('value_out', 'wave', 'base', 'context', 'cardinality')): 21371,
}
VARIANTS = ('baseline',) + tuple(
    'no_'+'_'.join(sorted(combo)) for combo in EXPECTED_PARAMS)
PARAMS = dict(zip(VARIANTS, (66022, *EXPECTED_PARAMS.values())))
MODULES = dict(zip(VARIANTS, (frozenset(), *EXPECTED_PARAMS)))
REMOVED_PREFIXES = {
    'base': ('base.',), 'wave': ('wave.',), 'context': ('context.',),
    'condition': ('condition.',), 'geometry': ('geometry_embedding.',),
    'value_out': ('interaction.0.norm.', 'interaction.0.value.', 'interaction.0.out.'),
    'ff': ('interaction.0.ff.',), 'refresh': (), 'reset_hidden': (),
'cardinality': ('cardinality.',),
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


def _validate_modules(modules):
    """Normalize a duplicate-safe iterable of known module names to a frozenset."""
    if isinstance(modules, (str, bytes)):
        raise ValueError('modules must be an iterable of deletable module names')
    try:
        names = tuple(modules)
    except TypeError:
        raise ValueError('modules must be an iterable of deletable module names') from None
    for name in names:
        if not isinstance(name, str) or name not in DELETABLE:
            raise ValueError(f'Unknown deletable module: {name!r}')
    return frozenset(names)


def removed_keys(modules):
    """Parent tensor names physically removed, in the parent's registration order."""
    deleted = _validate_modules(modules)
    prefixes = tuple(prefix for name in sorted(deleted)
                     for prefix in REMOVED_PREFIXES[name])
    return tuple(name for name in PARENT_PARAMETER_SHAPES
                 if any(name.startswith(prefix) for prefix in prefixes))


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
        (getattr(original.interaction[0], 'ff', None),
         (nn.LayerNorm, nn.Linear, nn.GELU, nn.Linear)),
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
                    or module.bias is None
                    or module.bias.shape != (module.out_features,)):
                raise ValueError(f'original {name} Linear metadata must match its tensors')
        elif type(module) is nn.LayerNorm:
            if (tuple(module.normalized_shape) != tuple(module.weight.shape)
                    or module.eps != 1e-5 or not module.elementwise_affine):
                raise ValueError(f'original {name} LayerNorm must be unchanged')
        elif type(module) is nn.GELU and module.approximate != 'none':
            raise ValueError(f'original {name} GELU must be unchanged')


class _SlotResidual(nn.Module):
    """SlotUpdate with a physical subset of its two residual branches."""
    def __init__(self, copied, value_out, ff):
        super().__init__()
        self.training = copied.training
        self.use_value_out, self.use_ff = value_out, ff
        if value_out:
            self.norm, self.value, self.out = copied.norm, copied.value, copied.out
        if ff:
            self.ff = copied.ff

    def forward(self, x, pair, valid):
        if self.use_value_out:
            x = x+self.out(self.value(self.norm(x)))
        if self.use_ff:
            x = x+self.ff(x)
        return x*valid[..., None]


class ComboDeletionCore(WidthCore):
    def __init__(self, modules, original=None):
        nn.Module.__init__(self)
        deleted = _validate_modules(modules)
        original = WidthCore('ff48') if original is None else original
        _validate_original(original)
        # Preserve modes, requires_grad, registration order and nonpersistent
        # guards. No parameter initializer or RNG call may occur after this copy.
        self.__dict__.update(copy.deepcopy(original).__dict__)
        self.deleted = deleted
        self.removed_keys = removed_keys(deleted)
        for name in ('base', 'wave', 'context', 'condition', 'geometry', 'refresh'):
            setattr(self, 'use_'+name, name not in deleted)
        self.carry_memory = 'reset_hidden' not in deleted
        self.use_cardinality = 'cardinality' not in deleted
        for name in deleted & {'base', 'wave', 'context', 'condition'}:
            delattr(self, name)
        if 'geometry' in deleted:
            delattr(self, 'geometry_embedding')
        if 'cardinality' in deleted:
            delattr(self, 'cardinality')
        if 'value_out' in deleted or 'ff' in deleted:
            self.interaction[0] = _SlotResidual(
                self.interaction[0], 'value_out' not in deleted, 'ff' not in deleted)
        count = sum(parameter.numel() for _, parameter in self.named_parameters())
        if deleted in EXPECTED_PARAMS:
            assert count == EXPECTED_PARAMS[deleted], (sorted(deleted), count)
        self.parameter_count = count

    def _evidence(self, x, p, active, observed, phase, order, s):
        # This helper runs only when wave exists; no_wave skips BOTH calls.
        wave, gram, partial, atoms, amplitude = residual_features(x, p, active, True)
        return self.wave[s](wave)*active[..., None], gram

    def forward(self, signal, initial, base, valid):
        if type(self.stages) is not int or not 1 <= self.stages <= 4:
            raise ValueError('stages must be an integer in [1, 4]')
        assert bool(valid.all())
        x=signal.to(torch.complex64);x=x/x.abs().square().sum(-1,keepdim=True).sqrt().clamp_min(1e-8)
        b=len(x);rank=base[...,2].argsort(-1)
        initial=initial.gather(1,rank[...,None].expand(-1,-1,2));base=base.gather(1,rank[...,None].expand(-1,-1,3))
        context=None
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
                if context is not None:
                    ctx=(cond+context[:,None]).reshape(b*10,1,96)
                else:
                    ctx=cond.reshape(b*10,1,96)
            elif context is not None:
                ctx=context[:,None].expand(-1,10,-1).reshape(b*10,1,96)
            else:
                ctx=x.real.new_zeros((b*10,1,96))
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
            if self.use_cardinality:
                pooled_cat=torch.cat(((hidden*active[...,None]).sum(1)/active.sum(1,keepdim=True),hidden.masked_fill(~active[...,None],-1e4).amax(1)),-1).reshape(b,10,192)
                logits=self.cardinality[0](pooled_cat.mean(1));pi=logits.softmax(-1)
            else:
                # Fixed uniform count distribution: no learned estimate, no supervision.
                logits=x.real.new_zeros((b,11));pi=logits.softmax(-1)
            q=self.quality[0](hidden).sigmoid()*active[...,None]
            q=q*(torch.arange(11,device=x.device)[None,None]>0)
            outputs.append((p.reshape(b,10,10,2),q.reshape(b,10,10,11),logits))
        return outputs
