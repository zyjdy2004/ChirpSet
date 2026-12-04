"""Remove only the shared core's 291 learned physical-control parameters.

The inherited four-update path retains its positive damping and four-choice
acceptance rule: zero controls give lambda=.01, rate=.5 and multiplier=1.
Import by package path; legacy dependencies still import the root ``model``.
"""
import copy
from torch import nn
from rerun.f1_core_search_20261130.model import (
    CoreChirpSet, CompactChirpSet, STAGE_MODULES, common,
)

VARIANTS = ('fixed', 'learned')
PARAMS = {'fixed': 93814, 'learned': 94105}
CONTROL_KEYS = ('profile_control.0.weight', 'profile_control.0.bias',
                'shared_damping.0.weight', 'shared_damping.0.bias')


class _ZeroControl(nn.Module):
    """A state-free replacement for a shared control Linear, not a frozen one."""
    def __init__(self, out_features):
        super().__init__()
        self.out_features = out_features

    def forward(self, x):
        return x.new_zeros((x.shape[0], self.out_features))


class SharedControlCore(CoreChirpSet):
    def __init__(self, variant='fixed', original=None):
        nn.Module.__init__(self)
        if variant not in VARIANTS:
            raise ValueError(f'Unknown shared-control variant: {variant}')
        if original is None:
            compact = CompactChirpSet('compact_fixed', common.DampedCountNet('coordinate'))
            original = CoreChirpSet('shared_wave', compact)
        if (not isinstance(original, CoreChirpSet) or original.variant != 'shared_wave'
                or original.stages != 4 or not original.share_stage or original.use_frft):
            raise ValueError('original must be a four-update shared_wave CoreChirpSet')
        if any(len(getattr(original, name)) != 1 for name in STAGE_MODULES):
            raise ValueError('original must have one shared block per stage family')
        for name, width in (('profile_control', 2), ('shared_damping', 1)):
            layer = getattr(original, name)[0]
            if (not isinstance(layer, nn.Linear) or layer.in_features != 96
                    or layer.out_features != width or layer.bias is None):
                raise ValueError(f'original {name}[0] must be Linear(96, {width})')
        # Copy registration order, buffers (including nonpersistent guards), mode
        # and all other parent state; never re-run the incompatible parent init.
        self.__dict__.update(copy.deepcopy(original).__dict__)
        self.variant = variant
        if variant == 'fixed':
            for name, width in (('profile_control', 2), ('shared_damping', 1)):
                getattr(self, name)[0] = _ZeroControl(width).train(getattr(original, name)[0].training)
