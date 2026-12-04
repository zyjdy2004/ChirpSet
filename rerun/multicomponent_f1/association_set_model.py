"""Same FrFT/residual backbone, normalized conditional finite-set output."""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from frft_set_model import FrFTSetNet
from conditional_residual import residual_features
from association_likelihood import conditional_set_log_density, log_elementary


def location_log_density(means, scales, truth):
    """Product of two correctly normalized bounded normal densities.

    Conditional location coordinates are independent in this first controlled
    model. The slot-selection/count mixture induces set dependence, but is not
    an unrestricted joint position posterior.
    """
    bounds = means.new_tensor([32., 68.])
    lower = torch.special.ndtr((-bounds-means)/scales)
    upper = torch.special.ndtr((bounds-means)/scales)
    z = (truth[:, None]-means[:, :, None])/scales[:, :, None]
    log_pdf = -.5*z.square()-scales[:, :, None].log()-.5*math.log(2*math.pi)
    log_pdf -= (upper-lower).clamp_min(1e-12).log()[:, :, None]
    valid = (truth.abs() <= bounds).all(-1)
    return log_pdf.sum(-1).masked_fill(~valid[:, None], -1e12)


def set_objective(output, truth, count, variant='marginal'):
    means, scales, log_weights, cardinality = output
    component = location_log_density(means, scales, truth)
    if variant == 'marginal':
        density = conditional_set_log_density(log_weights, component, count)
    else:
        assert variant == 'maximum'
        scores = component+log_weights[..., None]
        chosen = []
        costs = -scores.detach().cpu().numpy()
        for i, k in enumerate(count.tolist()):
            if k:
                rows, columns = linear_sum_assignment(costs[i, :, :k])
                chosen.append(scores[i, rows, columns].sum())
            else:
                chosen.append(scores[i].sum()*0)
        normalizer = log_elementary(log_weights, truth.shape[1]).gather(1, count[:, None])[:, 0]
        density = torch.stack(chosen)-normalizer
    # This fixed scale changes gradient units, not the likelihood definition.
    return (F.cross_entropy(cardinality, count, reduction='none')-density).mean()/10


class AssociationSetNet(FrFTSetNet):
    def __init__(self):
        super().__init__()
        del self.quality, self.cardinality
        self.slot_weight = nn.Linear(96, 1)
        self.location_scale = nn.Linear(96, 2)
        self.count = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 96), nn.GELU(), nn.Linear(96, 11))
        nn.init.zeros_(self.slot_weight.weight); nn.init.zeros_(self.slot_weight.bias)
        nn.init.zeros_(self.location_scale.weight)
        probability = .95/32
        nn.init.constant_(self.location_scale.bias, math.log(probability/(1-probability)))

    def forward(self, signal, initial, base, valid):
        assert bool(valid.all()) and initial.shape[1] == 32
        x = signal.to(torch.complex64)
        x = x/torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-8)
        phase, order = self.frft.kernel()
        observed = self.frft.transform(x, phase)
        p = initial.clone(); hidden = self.base(base)
        for stage in range(self.stages):
            wave, gram, partial, atoms, amplitude = residual_features(x, p, valid, return_partial=True)
            c = (atoms.conj()*partial).sum(-1)
            reference = c.conj()/c.abs().clamp_min(1e-6)
            features = self.frft.query_features(observed, atoms, amplitude, reference, phase, order)
            evidence = self.frft.pool(features)
            pair = torch.cat(((p[:, :, None]-p[:, None, :])/p.new_tensor([8., 32.]), gram[..., None]), -1)
            hidden = self.interaction[stage](hidden+self.wave[stage](wave)+evidence, pair, valid)
            p = p+self.offset[stage](hidden).tanh()*p.new_tensor([1., 4.])
            p = p.maximum(p.new_tensor([-32., -68.])).minimum(p.new_tensor([32., 68.]))
        scales = (.05+32*self.location_scale(hidden).sigmoid())*p.new_tensor([1., 4.])
        weights = self.slot_weight(hidden)[..., 0]
        pooled = torch.cat((hidden.mean(1), hidden.amax(1)), -1)
        return p, scales, weights, self.count(pooled)
