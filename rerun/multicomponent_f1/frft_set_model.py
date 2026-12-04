"""Raw complex input to continuous sets via learned fractional-domain evidence.

Observation-only query search initializes the parameter states. Every learned
module, including FrFT orders, is supervised by the same set objective. There
is no trained heatmap initializer or high-resolution image decoder.
"""
import numpy as np
import torch
from torch import nn
from conditional_residual import residual_features, ResidualSetDecoder
from model import _get_dfrft_evecs, _dfrft_index


class FractionalEvidence(nn.Module):
    def __init__(self, learn_orders=True, interval=(.5, 1.5), orders=32):
        super().__init__()
        self.register_buffer('U', _get_dfrft_evecs(128).float())
        self.register_buffer('index', _dfrft_index(128).float())
        self.orders = nn.Parameter(torch.linspace(*interval, orders), requires_grad=learn_orders)
        self.embedding = nn.Sequential(nn.Linear(13, 48), nn.GELU(), nn.Linear(48, 96))
        self.attention = nn.Linear(96, 1)

    def kernel(self):
        order = self.orders.sort().values
        phase = torch.exp(-.5j*torch.pi*order[:, None]*self.index[None])
        return phase, order

    def transform(self, x, phase):
        U = self.U.to(torch.complex64)
        coefficients = torch.fft.ifftshift(x, dim=-1).to(torch.complex64)@U
        result = (coefficients[..., None, :]*phase)@U.T
        return torch.fft.fftshift(result, dim=-1)

    def query_features(self, observed, atoms, amplitude, reference, phase, order):
        template = self.transform(atoms, phase)
        residual = observed-(template*amplitude[..., None, None]).sum(1)
        partial = residual[:, None]+template*amplitude[..., None, None]
        power = template.abs().square()
        cross = template.conj()*partial
        normalization1 = power.pow(3).sum(-1).sqrt().clamp_min(1e-8)
        normalization2 = power.pow(5).sum(-1).sqrt().clamp_min(1e-8)
        correlations = [cross.sum(-1), (cross*power).sum(-1)/normalization1,
                        (cross*power.square()).sum(-1)/normalization2]
        channels = []
        for z in correlations:
            z = z*reference[..., None]
            channels.extend([z.real, z.imag, z.abs()])
        channels.extend([power.square().sum(-1), power.square().sum(-1)/normalization1,
                         power.pow(3).sum(-1)/normalization2,
                         (order-1).expand_as(correlations[0].real)])
        return torch.stack(channels, -1)

    def pool(self, features):
        embedding = self.embedding(features)
        weight = self.attention(embedding).softmax(-2)
        return (weight*embedding).sum(-2)


class FrFTSetNet(ResidualSetDecoder):
    def __init__(self, learn_orders=True, interval=(.5, 1.5)):
        super().__init__()
        self.base = nn.Sequential(nn.Linear(3, 96), nn.GELU(), nn.LayerNorm(96))
        self.frft = FractionalEvidence(learn_orders=learn_orders, interval=interval)

    def forward(self, signal, initial, base, valid):
        x = signal.to(torch.complex64)
        x = x/x.abs().square().sum(-1, keepdim=True).sqrt().clamp_min(1e-8)
        phase, order = self.frft.kernel()
        observed = self.frft.transform(x, phase)
        p = initial.clone()
        hidden = self.base(base)*valid[..., None]
        outputs = []
        for stage in range(self.stages):
            wave, gram, partial, atoms, amplitude = residual_features(x, p, valid, return_partial=True)
            c = (atoms.conj()*partial).sum(-1)
            reference = c.conj()/c.abs().clamp_min(1e-6)
            fractional = self.frft.query_features(observed, atoms, amplitude, reference, phase, order)
            evidence = self.frft.pool(fractional)*valid[..., None]
            pair = torch.cat(((p[:, :, None]-p[:, None, :])/p.new_tensor([8., 32.]), gram[..., None]), -1)
            hidden = self.interaction[stage](hidden+self.wave[stage](wave)+evidence, pair, valid)
            p = p+self.offset[stage](hidden).tanh()*p.new_tensor([1., 4.])
            p = p.maximum(p.new_tensor([-32., -68.])).minimum(p.new_tensor([32., 68.]))
            pooled = torch.cat(((hidden*valid[..., None]).sum(1)/valid.sum(1, keepdim=True).clamp_min(1),
                               hidden.masked_fill(~valid[..., None], -1e4).amax(1)), -1)
            q = self.quality[stage](hidden).sigmoid()*valid[..., None]
            q = q*(torch.arange(33, device=q.device)[None, None, :] > 0)
            outputs.append((p, q, self.cardinality[stage](pooled)))
        return outputs


@torch.no_grad()
def observation_queries(signal):
    """32 ridge-residual proposals, without labels or pretrained networks."""
    from chirp_ls import ChirpLS
    solver = ChirpLS()
    x = signal.to(torch.complex64)
    x = x/x.abs().square().sum(-1, keepdim=True).sqrt().clamp_min(1e-8)
    t = (torch.arange(128, device=x.device)-64)/128
    residual = x
    parameters = []
    for step in range(32):
        candidate, _ = solver.coarse(residual)
        parameters.append(candidate.float())
        if step < 31:
            p = torch.stack(parameters, 1)
            atoms = torch.exp(2j*torch.pi*(p[..., 0, None]*t+.5*p[..., 1, None]*t.square()))/np.sqrt(128)
            gram = atoms.conj()@atoms.transpose(-1, -2)
            rhs = (atoms.conj()*x[:, None]).sum(-1)
            amplitude = torch.linalg.solve(gram+.05*torch.eye(step+1, device=x.device), rhs[..., None])[..., 0]
            residual = x-(atoms*amplitude[..., None]).sum(1)
    p = torch.stack(parameters, 1)
    rank = (torch.arange(32, device=x.device)/32).expand(len(x), -1)
    base = torch.cat((p/p.new_tensor([32., 64.]), rank[..., None]), -1)
    return p, base, torch.ones(p.shape[:2], device=x.device, dtype=torch.bool)
