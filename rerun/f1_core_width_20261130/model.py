"""Shrink only the shared FF intermediate; retain the fixed four-update core.

Surviving initialization coordinates match the parent, not its full scoring
function: removing hidden channels changes the FF contribution and variance.
No masks, new random layers, rescaling, or changes to carry/condition/readout.
"""
import copy
from torch import nn
from rerun.f1_core_controls_20261130.model import SharedControlCore, _ZeroControl
from rerun.f1_core_search_20261130.model import STAGE_MODULES

VARIANTS = ('ff192', 'ff96', 'ff48')
WIDTHS = dict(zip(VARIANTS, (192, 96, 48)))
PARAMS = dict(zip(VARIANTS, (93814, 75286, 66022)))


def parent_slice(name, value, variant):
    """Map a parent tensor to surviving coordinates; unrelated keys are identity."""
    if variant not in VARIANTS:
        raise ValueError(f'Unknown FF-width variant: {variant}')
    h = WIDTHS[variant]
    if h < 192:
        if name in ('interaction.0.ff.1.weight', 'interaction.0.ff.1.bias'):
            return value[:h]
        if name == 'interaction.0.ff.3.weight':
            return value[:, :h]
    return value


class WidthCore(SharedControlCore):
    def __init__(self, variant='ff192', original=None):
        nn.Module.__init__(self)
        if variant not in VARIANTS:
            raise ValueError(f'Unknown FF-width variant: {variant}')
        original = SharedControlCore('fixed') if original is None else original
        if (not isinstance(original, SharedControlCore) or original.variant != 'fixed'
                or original.stages != 4 or not original.share_stage or original.use_frft
                or hasattr(original, 'frft') or not getattr(original, 'carry_memory', True)
                or not getattr(original, 'use_condition', True)
                or type(original).forward is not SharedControlCore.forward
                or type(original)._evidence is not SharedControlCore._evidence):
            raise ValueError('original must retain the fixed four-update carry/condition core')
        if any(not isinstance(getattr(original, n, None), nn.ModuleList)
               or len(getattr(original, n)) != 1 for n in STAGE_MODULES):
            raise ValueError('original must have one shared block per stage family')
        for name, width in (('profile_control', 2), ('shared_damping', 1)):
            layer = getattr(original, name)[0]
            if (type(layer) is not _ZeroControl or layer.out_features != width
                    or list(layer.parameters()) or list(layer.buffers())):
                raise ValueError(f'original {name}[0] must be a state-free zero control')
        condition = getattr(original, 'condition', None)
        if (not isinstance(condition, nn.Sequential) or len(condition) != 3
                or not isinstance(condition[1], nn.GELU)):
            raise ValueError('original must retain its 3-to-96-to-96 condition MLP')
        ff = getattr(original.interaction[0], 'ff', None)
        if (not isinstance(ff, nn.Sequential) or len(ff) != 4
                or not isinstance(ff[0], nn.LayerNorm) or ff[0].normalized_shape != (96,)
                or not isinstance(ff[2], nn.GELU)):
            raise ValueError('original FF must be LayerNorm(96), Linear, GELU, Linear')
        for layer, inputs, outputs in ((ff[1], 96, 192), (ff[3], 192, 96),
                                        (condition[0], 3, 96), (condition[2], 96, 96)):
            if (not isinstance(layer, nn.Linear) or layer.in_features != inputs
                    or layer.out_features != outputs or layer.weight.shape != (outputs, inputs)
                    or layer.bias is None or layer.bias.shape != (outputs,)):
                raise ValueError('original FF/condition Linear dimensions must be unchanged')
        # Preserve modes, nonpersistent buffers, registration order and all state.
        self.__dict__.update(copy.deepcopy(original).__dict__)
        self.variant = variant
        h = WIDTHS[variant]
        if h < 192:
            ff = self.interaction[0].ff
            first, last = copy.deepcopy(ff[1]), copy.deepcopy(ff[3])
            first.weight = nn.Parameter(first.weight[:h, :].detach().clone(), first.weight.requires_grad)
            first.bias = nn.Parameter(first.bias[:h].detach().clone(), first.bias.requires_grad)
            last.weight = nn.Parameter(last.weight[:, :h].detach().clone(), last.weight.requires_grad)
            first.in_features, first.out_features = 96, h
            last.in_features, last.out_features = h, 96
            ff[1], ff[3] = first, last
