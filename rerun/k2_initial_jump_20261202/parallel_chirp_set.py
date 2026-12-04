"""Parallel variable-cardinality chirp estimation from the complex observation."""
import math

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F


MAX_ORDER = 10
SLOTS = 4
PROPOSALS = 64
F1_RATIO = 0.7797064578041168
MATCH_TOL = .05


class SpectralBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, width, 1),
        )

    def forward(self, x):
        return x + self.block(x)


class ParallelChirpSet(nn.Module):
    """Emit all component hypotheses together, then choose a complete prefix."""

    def __init__(self):
        super().__init__()
        t = (torch.arange(128) - 64) / 128
        rate = torch.arange(-64, 65, 2, dtype=torch.float32)
        index = torch.arange(-64, 65).remainder(256)
        g, f = torch.meshgrid(rate[::2], torch.arange(-32, 33, 2, dtype=torch.float32), indexing="ij")
        self.register_buffer("centers", torch.stack((f, g), -1).reshape(-1, 2))
        self.register_buffer("dechirp", torch.exp(-1j * math.pi * rate[:, None] * t.square()))
        self.register_buffer("bin_index", index)
        self.register_buffer("phase", torch.tensor([1., -1j, -1., 1j])[index % 4])
        self.register_buffer("limits", torch.tensor([32., 64.]))
        self.register_buffer("ranks", torch.arange(1, MAX_ORDER + 1))
        self.register_buffer("cell_radius", torch.tensor([1., 2.]))
        self.encoder = nn.Sequential(
            nn.Conv2d(5, 24, 3, padding=1), nn.GroupNorm(8, 24), nn.SiLU(),
            nn.Conv2d(24, 64, (5, 9), stride=(2, 4), padding=(2, 4)),
            *(SpectralBlock(64, d) for d in (1, 2, 4, 1)),
        )
        self.dense = nn.Conv2d(64, 3 * SLOTS, 1)
        self.slot = nn.Embedding(SLOTS, 12)
        self.token = nn.Linear(64 + 12 + 6, 96)
        self.interact = nn.ModuleList(
            nn.TransformerEncoderLayer(96, 4, 192, dropout=0., batch_first=True,
                                       activation="gelu", norm_first=True)
            for _ in range(3)
        )
        self.component = nn.Linear(96, 3)
        self.prefix = nn.Sequential(nn.Linear(96 * 2 + 2, 128), nn.LayerNorm(128), nn.SiLU(),
                                    nn.Linear(128, MAX_ORDER))
        nn.init.zeros_(self.dense.bias)
        nn.init.zeros_(self.component.bias)
        nn.init.normal_(self.component.weight, std=.002)

    def spectrum(self, x):
        power = x.abs().square().mean(1).clamp_min(1e-12)
        x = x / power.sqrt()[:, None]
        chirps = x[:, None] * self.dechirp
        first, second = chirps.split(64, dim=-1)
        left = torch.fft.fft(first, n=256).index_select(-1, self.bin_index) / 8
        right = torch.fft.fft(second, n=256).index_select(-1, self.bin_index) * self.phase / 8
        pl, pr = left.abs().square(), right.abs().square()
        full = ((left + right).abs().square() / 2).log1p()
        cross = left * right.conj() / (1 + pl + pr)
        return torch.stack((full, pl.log1p(), pr.log1p(), cross.real, cross.imag), 1), power.log()

    def forward(self, x):
        spectrum, log_power = self.spectrum(x)
        h = self.encoder(spectrum)
        batch = len(x)
        maps = self.dense(h).permute(0, 2, 3, 1).reshape(batch, -1, SLOTS, 3).float()
        peak = F.max_pool2d(spectrum[:, :1], kernel_size=(3, 5), stride=(2, 4), padding=(1, 2))
        # The coherent statistic supplies a coordinate-sensitive starting bias.
        dense_logit = (maps[..., 0] + peak.flatten(1)[..., None] - 3.).flatten(1)
        dense_offset = maps[..., 1:].tanh().flatten(1, 2)
        values, idx = dense_logit.topk(PROPOSALS, dim=1)
        rows = torch.arange(batch, device=x.device)[:, None]
        cells = idx // SLOTS
        center = self.centers[cells]
        local = dense_offset[rows, idx]
        pos = center + local * self.cell_radius
        token = torch.cat((h.flatten(2).transpose(1, 2)[rows, cells].float(), self.slot(idx % SLOTS),
                           center / self.limits, local, values[..., None].clamp(-12., 12.) / 6,
                           log_power[:, None, None].expand(-1, PROPOSALS, 1) / 6), -1)
        token = self.token(token)
        for layer in self.interact:
            token = layer(token)
        update = self.component(token).float()
        logit = values + update[..., 0]
        pos = (pos + update[..., 1:].tanh() * (2 * self.cell_radius)).clamp(-self.limits, self.limits)
        rank = logit.topk(MAX_ORDER, dim=1).indices
        ranked = token[rows, rank]
        aggregate = torch.cat((ranked.mean(1), ranked.amax(1), log_power[:, None] / 6,
                               logit.amax(1, keepdim=True) / 6), 1)
        expected_tp = self.prefix(aggregate).float().sigmoid().cumsum(1)
        return dense_logit, dense_offset, pos, logit, rank, expected_tp

    def estimate(self, x, cutoff):
        _, _, pos, _, rank, expected_tp = self(x)
        scores = 2 * expected_tp - F1_RATIO * self.ranks
        presence, order = scores.max(1)
        k = torch.where(presence > cutoff, order + 1, 0)
        p = pos.gather(1, rank[..., None].expand(-1, -1, 2))
        return p.masked_fill(self.ranks[None, :, None] > k[:, None, None], 0), k, presence


def dense_targets(truth, k):
    """Assign nearby components distinct dense slots in a fixed coordinate order."""
    f = ((truth[..., 0] + 32) / 2).round().long().clamp(0, 32)
    g = ((truth[..., 1] + 64) / 4).round().long().clamp(0, 32)
    cell = g * 33 + f
    valid = torch.arange(truth.shape[1], device=truth.device) < k[:, None]
    # Centroids that hit the same cell are ordered by frequency, then by index.
    order = truth[..., 0].argsort(dim=1, stable=True).argsort(dim=1)
    prior = order[:, :, None] > order[:, None, :]
    slot = ((cell[:, :, None] == cell[:, None, :]) & prior & valid[:, None]).sum(2)
    return cell * SLOTS + slot.clamp_max(SLOTS - 1), valid & (slot < SLOTS)


def assignment_labels(pos, logit, rank, truth, k):
    """Compute injective component labels and the official matching count for each prefix."""
    delta = (pos.detach()[:, :, None] - truth[:, None]) / truth.new_tensor([64., 256.])
    distance = delta.square().sum(-1).sqrt().cpu().numpy()
    rank = rank.detach().cpu().numpy()
    confidence = logit.detach().sigmoid().cpu().numpy()
    size = k.detach().cpu().numpy()
    target = np.zeros(distance.shape[:2], dtype=np.float32)
    assigned = np.zeros(target.shape, dtype=np.int64)
    prefixes = np.zeros((len(target), MAX_ORDER), dtype=np.float32)
    for i in np.flatnonzero(size):
        d = distance[i, :, :size[i]]
        # Dummy proposals avoid training toward an unrelated position.
        costs = np.concatenate((d - .004 * confidence[i, :, None],
                                np.full((size[i], size[i]), MATCH_TOL)), 0)
        row, col = linear_sum_assignment(costs)
        good = row < len(d)
        row, col = row[good], col[good]
        target[i, row] = d[row, col] < MATCH_TOL
        assigned[i, row] = col
        top = d[rank[i]]
        for j in range(MAX_ORDER):
            rr, cc = linear_sum_assignment(top[:j + 1])
            prefixes[i, j] = (top[rr, cc] < MATCH_TOL).sum()
    return (torch.from_numpy(target).to(pos.device), torch.from_numpy(assigned).to(pos.device),
            torch.from_numpy(prefixes).to(pos.device))


def objective(model, x, truth, k):
    dense_logit, dense_offset, pos, logit, rank, expected_tp = model(x)
    ids, valid = dense_targets(truth, k)
    rows = torch.arange(len(k), device=x.device)[:, None].expand_as(ids)[valid]
    positive = ids[valid]
    dense_y = torch.zeros_like(dense_logit)
    dense_y[rows, positive] = 1.
    negative = dense_logit.masked_fill(dense_y.bool(), -torch.inf).topk(128, dim=1).values
    hit = F.softplus(-dense_logit[rows, positive]).sum() / max(len(positive), 1)
    dense_loss = hit + .7 * F.softplus(negative).mean()
    truth_offset = (truth[valid] - model.centers[positive // SLOTS]) / model.cell_radius
    dense_location = F.smooth_l1_loss(dense_offset[rows, positive], truth_offset,
                                      beta=.25, reduction="sum") / max(len(positive), 1)
    y, target_id, tp = assignment_labels(pos, logit, rank, truth, k)
    positive_count = y.sum().clamp_min(1)
    component_loss = (F.softplus(-logit) * y).sum() / positive_count + (F.softplus(logit) * (1 - y)).mean()
    target = truth.gather(1, target_id[..., None].expand(-1, -1, 2))
    error = F.smooth_l1_loss((pos - target) / model.cell_radius, torch.zeros_like(pos),
                             beta=.25, reduction="none")
    location = (error.sum(-1) * y).sum() / positive_count
    prefix = F.smooth_l1_loss(expected_tp, tp, beta=.5)
    return dense_loss + 1.2 * dense_location + component_loss + location + 1.5 * prefix
