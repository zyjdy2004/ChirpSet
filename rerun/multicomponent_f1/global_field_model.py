"""Full complex-field inference with conditional rate slices and set decoding.

Every trainable module is optimized jointly. The initial 32 query positions
are the frozen observation-only field proposals. This model additionally
keeps the complete complex field, unrolls physical data consistency and gives
each set query access to that field through cross attention.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from frft_set_model import FrFTSetNet
from conditional_residual import residual_features
from adaptive_chirp_frame import adjoint, synthesis, lipschitz


def shrink(z, threshold):
    return z*(1-threshold/z.abs().clamp_min(1e-8)).clamp_min(0)


class ConditionalRates(nn.Module):
    def __init__(self):
        super().__init__()
        self.mapping = nn.Sequential(nn.Conv1d(6, 32, 5, padding=2), nn.GELU(),
            nn.Conv1d(32, 32, 5, padding=2), nn.GELU(), nn.Conv1d(32, 1, 1))
        nn.init.zeros_(self.mapping[-1].weight); nn.init.zeros_(self.mapping[-1].bias)

    def forward(self, field, grid):
        power = field.abs().square()
        magnitude = field.abs()
        features = torch.stack((power.amax(-1), power.square().sum(-1), magnitude.mean(-1),
            (magnitude-.16).clamp_min(0).mean(-1), power.topk(8, dim=-1).values.mean(-1), grid/64), 1)
        logits = self.mapping(features)[:, 0]
        gaps = torch.exp(.5*torch.tanh(.5*(logits[:, :-1]+logits[:, 1:])))
        positions = torch.cat((gaps[:, :1]*0, gaps.cumsum(-1)), -1)
        return -64+128*positions/positions[:, -1:]


def invariant_features(raw, z, residual, rates):
    """Global-phase invariant, spatially resolved complex interactions."""
    # Coefficients after a finite number of iterations are small; the frame
    # bound puts their units on the scale of matched amplitudes for encoding.
    coefficient = z*lipschitz(rates)
    raw_scale = raw.abs().clamp_min(.03)
    cross = coefficient*raw.conj()/raw_scale
    data_cross = residual*raw.conj()/raw_scale
    f_neighbor = raw*torch.roll(raw.conj(), shifts=1, dims=-1)/raw_scale
    g_neighbor = raw*torch.cat((raw[:, :1].conj(), raw[:, :-1].conj()), 1)/raw_scale
    frequency = torch.arange(-128, 128, device=raw.device, dtype=rates.dtype)/128
    features = (raw.abs(), torch.log1p(128*raw.abs().square())/5,
        coefficient.abs(), torch.log1p(coefficient.abs())/3,
        cross.real, cross.imag, residual.abs(), data_cross.real, data_cross.imag,
        f_neighbor.real, f_neighbor.imag, g_neighbor.real, g_neighbor.imag,
        (rates/64)[..., None].expand_as(raw.real), frequency.expand_as(raw.real))
    return torch.stack(features, 1)


class FieldProximal(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(15, 24, 3, padding=1), nn.GELU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.GELU())
        self.update = nn.Conv2d(24, 2, 1)
        nn.init.zeros_(self.update.weight); nn.init.zeros_(self.update.bias)
        self.memory = nn.Conv2d(26, 96, 1)

    def forward(self, raw, z, residual, rates):
        latent = self.encoder(invariant_features(raw, z, residual, rates))
        control = self.update(latent)
        threshold = .16*torch.exp(math.log(4)*control[:, 0].tanh())
        coefficients = shrink(z, threshold/lipschitz(rates))
        coefficients = coefficients*(1+.1j*control[:, 1].tanh())
        support = torch.arange(-128, 128, device=z.device).abs() <= 64
        coefficients = coefficients*support
        extra = torch.stack((coefficients.abs()*lipschitz(rates), threshold), 1)
        memory = self.memory(torch.cat((latent, extra), 1))
        # Spatial pooling reduces attention cost. All raw field positions feed
        # the learned encoder before pooling, including outside target support.
        memory = F.avg_pool2d(memory, (2, 4), stride=(2, 4), ceil_mode=True)
        f = (torch.arange(-128, 128, device=z.device, dtype=rates.dtype)/2).expand(len(z), 65, -1)
        g = rates[..., None].expand_as(f)
        coordinate = F.avg_pool2d(torch.stack((f, g), 1), (2, 4), stride=(2, 4), ceil_mode=True)
        return coefficients, memory.flatten(2).transpose(1, 2), coordinate.flatten(2).transpose(1, 2)


class FieldAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(96, 48)
        self.key = nn.Linear(96, 48)
        self.value = nn.Linear(96, 96)
        self.output = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.LayerNorm(96))
        self.spatial_scale = nn.Parameter(torch.tensor(0.))

    def forward(self, hidden, parameters, memory, coordinate):
        score = self.query(hidden)@self.key(memory).transpose(-1, -2)/math.sqrt(48)
        distance = ((parameters[:, :, None]-coordinate[:, None])/parameters.new_tensor([8., 32.])).square().sum(-1)
        score = score-F.softplus(self.spatial_scale)*distance
        attended = score.softmax(-1)@self.value(memory)
        return self.output(attended)


class GlobalFieldSetNet(FrFTSetNet):
    def __init__(self, variant='fixed'):
        super().__init__(learn_orders=False)
        del self.frft
        assert variant in ('fixed', 'adaptive')
        self.variant = variant
        self.rates = ConditionalRates()
        self.proximal = FieldProximal()
        self.field_attention = nn.ModuleList([FieldAttention() for _ in range(self.stages)])
        self.register_buffer('uniform_rates', torch.linspace(-64, 64, 65))

    def forward(self, signal, initial, base, valid, details=False):
        assert bool(valid.all()), 'The development protocol uses exactly 32 queries'
        x = signal.to(torch.complex64)
        x = x/x.abs().square().sum(-1, keepdim=True).sqrt().clamp_min(1e-8)
        uniform = self.uniform_rates.expand(len(x), -1)
        predicted = self.rates(adjoint(x, uniform), uniform)
        rates = predicted if self.variant == 'adaptive' else uniform+predicted*0
        raw = adjoint(x, rates)
        coefficients = raw*0
        support = torch.arange(-128, 128, device=x.device).abs() <= 64
        p = initial.clone(); hidden = self.base(base)
        outputs = []
        for stage in range(self.stages):
            previous, momentum = coefficients, 1.
            # Three exact soft-threshold steps, then one learned phase-equivariant
            # proximal update. Step bound is valid for any per-record rates.
            for inner in range(4):
                residual = adjoint(x-synthesis(coefficients, rates), rates)
                z = coefficients+residual/lipschitz(rates)
                if inner < 3:
                    current = shrink(z, .16/lipschitz(rates))*support
                    next_momentum = (1+(1+4*momentum**2)**.5)/2
                    coefficients = current+(momentum-1)/next_momentum*(current-previous)
                    previous, momentum = current, next_momentum
                else:
                    coefficients, memory, coordinate = self.proximal(raw, z, residual, rates)
            wave, gram = residual_features(x, p, valid)
            evidence = self.field_attention[stage](hidden, p, memory, coordinate)
            pair = torch.cat(((p[:, :, None]-p[:, None, :])/p.new_tensor([8., 32.]), gram[..., None]), -1)
            hidden = self.interaction[stage](hidden+self.wave[stage](wave)+evidence, pair, valid)
            p = p+self.offset[stage](hidden).tanh()*p.new_tensor([1., 4.])
            p = p.maximum(p.new_tensor([-32., -68.])).minimum(p.new_tensor([32., 68.]))
            pooled = torch.cat((hidden.mean(1), hidden.amax(1)), -1)
            q = self.quality[stage](hidden).sigmoid()
            q = q*(torch.arange(33, device=q.device)[None, None, :] > 0)
            outputs.append((p, q, self.cardinality[stage](pooled)))
        if details:
            return outputs, dict(rates=rates, coefficients=coefficients)
        return outputs
