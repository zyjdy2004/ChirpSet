"""Select components by learned marginal support in a projected residual."""
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F


FEATURES = 13
STEPS = 10
FINE_WEIGHT = .4


class ResidualSetSelector(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(FEATURES, 64), nn.LayerNorm(64), nn.SiLU(),
                                   nn.Linear(64, 64), nn.SiLU())
        self.score = nn.Sequential(nn.Linear(192, 96), nn.LayerNorm(96), nn.SiLU(),
                                   nn.Linear(96, 2))

    def forward(self, x, valid):
        h = self.local(x)
        total = (h * valid[..., None]).sum(1, keepdim=True)
        mean = total / valid.sum(1)[:, None, None].clamp_min(1)
        maximum = h.masked_fill(~valid[..., None], -1e4).amax(1, keepdim=True)
        maximum = torch.where(valid.any(1)[:, None, None], maximum, 0.)
        return self.score(torch.cat((h, mean.expand_as(h), maximum.expand_as(h)), dim=2))


def marginal_matches(edges, prefix):
    """Return which candidate additions increase the maximum injective match count."""
    if not len(prefix):
        return edges.any(1)
    selected = edges[prefix]
    i, j = linear_sum_assignment(~selected)
    matched = selected[i, j]
    i, j = i[matched], j[matched]
    reachable = np.ones(edges.shape[1], dtype=bool)
    reachable[j] = False
    while True:
        gain = selected[i][:, reachable].any(1)
        new = reachable.copy()
        new[j[gain]] = True
        if np.array_equal(new, reachable):
            break
        reachable = new
    return edges[:, reachable].any(1)


class Projection:
    """Maintain the orthogonal complement of the committed chirp atoms."""

    def __init__(self, solver, signal, coords, native):
        self.positions = coords
        self.work = solver.atoms(coords)
        self.signal = signal
        self.residual = signal
        self.initial_norm = self.work.abs().square().sum(1).clamp_min(1e-16)
        self.raw = signal.abs().square().sum(1).clamp_min(1e-16)
        self.original = (self.work.mH @ signal[..., None]).abs().square().squeeze(-1) / self.initial_norm
        self.native = native.clamp(-16., 16.)
        self.used = torch.zeros(coords.shape[:2], dtype=torch.bool, device=signal.device)
        self.distance = torch.full_like(self.native, 4., dtype=signal.real.dtype)
        self.index = torch.arange(len(signal), device=signal.device)

    def features(self, depth):
        norm = self.work.abs().square().sum(1)
        energy = self.residual.abs().square().sum(1).clamp_min(1e-16)
        matched = (self.work.mH @ self.residual[..., None]).abs().square().squeeze(-1)
        reduction = matched / norm.clamp_min(1e-16)
        raw = self.raw[:, None]
        powers = energy[:, None]
        col = self.initial_norm
        row = torch.ones_like(col)
        features = torch.stack(
            (self.positions[..., 0] / 32, self.positions[..., 1] / 64,
             self.native / 8, (128 * self.original / raw).log1p(),
             (128 * reduction / powers).log1p(), (128 * reduction / raw).log1p(),
             (norm / col).clamp_min(1e-10).log() / 16, self.distance.log1p(),
             row * (powers / raw).log(), row * (raw / 128).log() / 6,
             row * depth / STEPS, row * (128 * reduction / powers).amax(1, keepdim=True).log1p(),
             (self.original / raw).clamp_max(1.)), dim=2)
        return features.float(), (norm > 1e-10 * col) & ~self.used, reduction

    def commit(self, j, valid):
        good = valid[self.index, j]
        work = self.work[self.index, :, j]
        denom = work.abs().square().sum(1).clamp_min(1e-16).sqrt()
        q = torch.where(good[:, None], work / denom[:, None], 0.)
        self.used[self.index[good], j[good]] = True
        self.residual = self.residual - q * (q.conj() * self.residual).sum(1, keepdim=True)
        for _ in range(2):
            self.work = self.work - q[..., None] * (q.conj()[:, None, :] @ self.work)
        p = self.positions[self.index, j]
        d = ((self.positions - p[:, None]) / p.new_tensor([1., 4.])).square().sum(2).sqrt()
        self.distance = torch.where(good[:, None], torch.minimum(self.distance, d), self.distance)
        return p.masked_fill(~good[:, None], 0.), good


def score(logits):
    probabilities = logits.sigmoid()
    return 2 * probabilities[..., 0] + FINE_WEIGHT * probabilities[..., 1]


def objective(model, features, valid, target):
    prediction = model(features, valid)
    metric = F.binary_cross_entropy_with_logits(prediction, target, reduction="none")
    weight = metric.new_tensor((1., .65))
    calibration = ((metric * weight).sum(2) * valid).sum(1) / valid.sum(1).clamp_min(1)
    desirability = (target[..., 0] * (1. + target[..., 1]) * valid)
    reward = desirability.sum(1)
    rank = score(prediction).masked_fill(~valid, -1e4)
    preference = -(rank.log_softmax(1) * desirability).sum(1) / reward.clamp_min(1.)
    return (calibration + .35 * preference).mean()


@torch.inference_mode()
def select(model, solver, x, coordinates, native, count, ratio):
    motion = Projection(solver, x, coordinates, native)
    out, confidence, available = [], [], []
    for depth in range(STEPS):
        f, valid, _ = motion.features(depth)
        predicted = model(f, valid)
        j = score(predicted).masked_fill(~valid, -torch.inf).argmax(1)
        point, good = motion.commit(j, valid)
        out.append(point)
        confidence.append(torch.where(good, predicted[motion.index, j, 0].sigmoid(), 0.))
        available.append(good)
    pos = torch.stack(out, dim=1)
    total = torch.stack(available, dim=1).sum(1)
    choices = torch.arange(1, STEPS + 1, device=x.device)
    utility = 2 * torch.stack(confidence, dim=1).cumsum(1) - ratio * choices
    best = utility.masked_fill(choices > total[:, None], -torch.inf).argmax(1) + 1
    return pos, torch.minimum(count, total), torch.minimum(best, total) * (count > 0)
