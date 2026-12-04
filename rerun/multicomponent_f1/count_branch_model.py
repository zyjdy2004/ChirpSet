"""Count-conditioned continuous hypotheses with matched tied-state control.

Branch b fits exactly b active complex chirps. These are point hypotheses,
not a complete posterior over locations. Quality predicts localization events
conditional on true count, and count is always inferred from observations.
"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from frft_set_model import FrFTSetNet
from conditional_residual import residual_features


def masked_fractional_features(frft, observed, atoms, amplitude, reference, phase, order, active=None):
    """Same evidence with a finite derivative at a padded zero atom.

    Floor the squared norm before sqrt. A floor after sqrt has identical
    values but an infinite intermediate derivative at exactly zero.
    """
    if active is None:
        template=frft.transform(atoms,phase)
    else:
        template=atoms.new_zeros((*atoms.shape[:-1],len(order),atoms.shape[-1]))
        template[active]=frft.transform(atoms[active],phase)
    residual=observed-(template*amplitude[...,None,None]).sum(1)
    partial=residual[:,None]+template*amplitude[...,None,None]
    power=template.abs().square();cross=template.conj()*partial
    norm1=power.pow(3).sum(-1).clamp_min(1e-16).sqrt()
    norm2=power.pow(5).sum(-1).clamp_min(1e-16).sqrt()
    correlations=[cross.sum(-1),(cross*power).sum(-1)/norm1,(cross*power.square()).sum(-1)/norm2]
    channels=[]
    for z in correlations:
        z=z*reference[...,None];channels.extend([z.real,z.imag,z.abs()])
    channels.extend([power.square().sum(-1),power.square().sum(-1)/norm1,
        power.pow(3).sum(-1)/norm2,(order-1).expand_as(correlations[0].real)])
    return torch.stack(channels,-1)


class CountBranchNet(FrFTSetNet):
    def __init__(self, variant='conditional'):
        super().__init__()
        assert variant in ('shared', 'conditional')
        self.variant = variant
        self.quality = nn.ModuleList([nn.Linear(96, 11) for _ in range(self.stages)])
        self.cardinality = nn.ModuleList([nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 96),
            nn.GELU(), nn.Linear(96, 11)) for _ in range(self.stages)])
        self.condition = nn.Sequential(nn.Linear(3, 96), nn.GELU(), nn.Linear(96, 96))
        # All 32 observation-only proposals remain available as global context.
        self.context = nn.Sequential(nn.Linear(5, 96), nn.GELU(), nn.LayerNorm(96))
        for layer in self.quality:
            nn.init.constant_(layer.bias, -2.)

    def forward(self, signal, initial, base, valid):
        assert bool(valid.all()), 'This bounded protocol uses 32 valid observation-only queries'
        x = signal.to(torch.complex64)
        x = x/x.abs().square().sum(-1, keepdim=True).sqrt().clamp_min(1e-8)
        b = len(x)
        # Rank is observation-derived metadata, not array order or true count.
        rank = base[..., 2].argsort(-1)
        initial = initial.gather(1, rank[..., None].expand(-1, -1, 2))
        base = base.gather(1, rank[..., None].expand(-1, -1, 3))
        t = (torch.arange(128, device=x.device)-64)/128
        candidates = torch.exp(2j*torch.pi*(initial[..., 0, None]*t+
            .5*initial[..., 1, None]*t.square()))/np.sqrt(128)
        raw = (candidates.conj()*x[:, None]).sum(-1).abs()
        context = self.context(torch.cat((base, raw[..., None], raw.square()[..., None]), -1)).mean(1)
        mask = (torch.arange(10, device=x.device)[None] < torch.arange(1, 11, device=x.device)[:, None])
        active = mask[None].expand(b, -1, -1).reshape(b*10, 10)
        p = initial[:, None, :10].expand(-1, 10, -1, -1).clone().reshape(b*10, 10, 2)
        hidden = self.base(base[:, None, :10].expand(-1, 10, -1, -1).reshape(b*10, 10, 3))*active[..., None]
        xb = x[:, None].expand(-1, 10, -1).reshape(b*10, 128)
        phase, order = self.frft.kernel()
        observed = self.frft.transform(x, phase)[:, None].expand(-1, 10, -1, -1).reshape(b*10, 32, 128)
        pi = x.real.new_full((b, 11), 1/11)
        outputs = []
        for stage in range(self.stages):
            wave, gram, partial, atoms, amplitude = residual_features(xb, p, active, True)
            c = (atoms.conj()*partial).sum(-1)
            features = masked_fractional_features(self.frft, observed, atoms, amplitude,
                c.conj()/c.abs().clamp_min(1e-6), phase, order, active)
            evidence = self.frft.pool(features)*active[..., None]
            number = torch.arange(1, 11, device=x.device, dtype=p.dtype)[None].expand(b, -1)/10
            mean_k = (pi*torch.arange(11, device=x.device)).sum(-1, keepdim=True)/10
            cond = self.condition(torch.stack((number, pi[:, 1:], mean_k.expand(-1, 10)), -1))
            ctx = (cond+context[:, None]).reshape(b*10, 1, 96)
            pair = torch.cat(((p[:, :, None]-p[:, None, :])/p.new_tensor([8., 32.]), gram[..., None]), -1)
            hidden = self.interaction[stage](hidden+self.wave[stage](wave)+evidence+ctx, pair, active)
            moved = p+self.offset[stage](hidden).tanh()*p.new_tensor([1., 4.])
            moved = moved.maximum(p.new_tensor([-32., -68.])).minimum(p.new_tensor([32., 68.]))
            states = moved.reshape(b, 10, 10, 2)
            # Both controls evaluate every branch. Only continuous-state tying differs.
            weight = pi[:, 1:, None]*mask[None]
            shared = (states*weight[..., None]).sum(1)/weight.sum(1).clamp_min(1e-8)[..., None]
            p = (states if self.variant == 'conditional' else shared[:, None].expand(-1, 10, -1, -1)).reshape(b*10, 10, 2)
            pooled = torch.cat(((hidden*active[..., None]).sum(1)/active.sum(1, keepdim=True),
                hidden.masked_fill(~active[..., None], -1e4).amax(1)), -1).reshape(b, 10, 192)
            logits = self.cardinality[stage](pooled.mean(1))
            pi = logits.softmax(-1)
            q = self.quality[stage](hidden).sigmoid()*active[..., None]
            q = q*(torch.arange(11, device=x.device)[None, None] > 0)
            outputs.append((p.reshape(b, 10, 10, 2), q.reshape(b, 10, 10, 11), logits))
        return outputs


def branch_loss(outputs, truth, k):
    """True-count localization and all-hypothesis conditional matching quality."""
    terms = []
    truth_numpy=truth.detach().cpu().numpy()
    numbers=k.cpu().tolist()
    for p, q, logits in outputs:
        mask = (torch.arange(10, device=p.device)[None] < torch.arange(1, 11, device=p.device)[:, None])
        selected_q = q.gather(-1, k[:, None, None, None].expand(-1, 10, 10, 1))[..., 0]
        posterior_q = (q*logits.softmax(-1)[:, None, None]).sum(-1)
        cost = ((p.detach()[..., None, :]-truth[:, None, None]).abs()/p.new_tensor([1., 4.])).sum(-1).cpu().numpy()
        scores = posterior_q.detach().cpu().numpy()
        points=p.detach().cpu().numpy()
        labels=np.zeros(tuple(selected_q.shape),np.float32)
        sample_ids=[];branch_ids=[];prediction_ids=[];target_ids=[]
        for i, number in enumerate(numbers):
            if not number:
                continue
            for branch in range(10):
                row, col = linear_sum_assignment(cost[i, branch, :branch+1, :number]-.5*scores[i, branch, :branch+1, None])
                error=(points[i,branch,row]-truth_numpy[i,col])/np.array([64.,256.],np.float32)
                labels[i,branch,row]=(np.linalg.norm(error,axis=-1)<.05)
                if branch+1 == number:
                    sample_ids.extend([i]*len(row));branch_ids.extend([branch]*len(row))
                    prediction_ids.extend(row);target_ids.extend(col)
        label_tensor=torch.as_tensor(labels,device=p.device,dtype=q.dtype)
        bce = (F.binary_cross_entropy(selected_q.clamp(1e-7, 1-1e-7), label_tensor, reduction='none')*mask).sum()/(len(p)*mask.sum())
        loc = p.sum()*0
        if sample_ids:
            si,bi,ri,ci=[torch.as_tensor(v,device=p.device) for v in (sample_ids,branch_ids,prediction_ids,target_ids)]
            error = (p[si,bi,ri]-truth[si,ci])/p.new_tensor([1., 4.])
            loc = F.smooth_l1_loss(error, torch.zeros_like(error))
        terms.append(2*bce+.2*F.cross_entropy(logits, k)+.25*loc)
    return torch.stack(terms).mean()
