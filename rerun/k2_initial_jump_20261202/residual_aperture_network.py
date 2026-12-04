"""Estimate a chirp set by learned proposals on coherent residual spectra."""
import math

import torch
from torch import nn
from torch.nn import functional as F


MAX_ORDER = 10
REFINEMENT_STEPS = 6


class ResidualApertureNetwork(nn.Module):
    """Shared detector of the next unresolved component at every order."""

    def __init__(self):
        super().__init__()
        sample_time = (torch.arange(128, dtype=torch.float32) - 64) / 128
        rates = torch.arange(-64, 65, 2, dtype=torch.float32)
        frequency = torch.arange(-64, 65, dtype=torch.float32) / 2
        g, f = torch.meshgrid(rates, frequency, indexing="ij")
        self.register_buffer("centers", torch.stack((f, g), dim=-1))
        self.register_buffer("dechirp", torch.exp(-1j * math.pi * rates[:, None] * sample_time.square()))
        self.register_buffer("frequency_index", torch.arange(-64, 65).remainder(256))
        # A 64-sample offset in a 256-point DFT gives exact fourth roots of unity.
        self.register_buffer("right_phase", torch.tensor([1., -1j, -1., 1j])[self.frequency_index % 4])
        self.register_buffer("coordinate_scale", torch.tensor([64., 256.]))
        self.register_buffer("cell_width", torch.tensor([.5, 2.]))
        self.register_buffer("limit", torch.tensor([32., 64.]))
        self.enter = nn.Conv2d(9, 16, 3, padding=1)
        self.local = nn.Sequential(nn.GroupNorm(4, 16), nn.SiLU(),
                                   nn.Conv2d(16, 16, 3, padding=1))
        self.context = nn.Sequential(nn.GroupNorm(4, 16), nn.SiLU(),
                                     nn.Conv2d(16, 16, 3, padding=2, dilation=2))
        self.head = nn.Sequential(nn.GroupNorm(4, 16), nn.SiLU(), nn.Conv2d(16, 4, 1))

    def aperture(self, signal, left, stop):
        tapered = signal[:, None, left:stop] * self.dechirp[None, :, left:stop]
        field = torch.fft.fft(tapered, n=256, dim=-1).index_select(-1, self.frequency_index)
        if left:
            field = field * self.right_phase
        return field / math.sqrt(stop - left)

    def raw_field(self, observation):
        power = observation.abs().square().mean(1).clamp_min(1e-16)
        value = self.aperture(observation, 0, 128).abs().square() / power[:, None, None]
        return value.log1p(), power

    def forward(self, raw_field, observation_power, residual, prefix, order):
        noise_power = residual.abs().square().mean(1).clamp_min(1e-16)
        x = residual / noise_power.sqrt()[:, None]
        left = self.aperture(x, 0, 64)
        right = self.aperture(x, 64, 128)
        left_power = left.abs().square()
        right_power = right.abs().square()
        coherent = (left + right).abs().square() * .5
        cross = left * right.conj() / (1 + left_power + right_power)
        if prefix.shape[1]:
            delta = (self.centers[None, None] - prefix[:, :, None, None]) / (4 * self.cell_width)
            radius = delta.square().sum(-1)
            valid = torch.arange(prefix.shape[1], device=prefix.device) < order[:, None]
            proximity = torch.where(valid[:, :, None, None], (-radius * .5).exp(), 0.).amax(1)
        else:
            proximity = torch.zeros_like(coherent)
        scale = (noise_power / observation_power).log().clamp(-12., 1.)
        geometry = coherent.log1p()
        features = torch.stack((raw_field, geometry, left_power.log1p(), right_power.log1p(),
                                cross.real, cross.imag, proximity,
                                scale[:, None, None].expand_as(geometry),
                                (order / MAX_ORDER)[:, None, None].expand_as(geometry)), dim=1)
        encoded = self.enter(features)
        encoded = encoded + self.local(encoded)
        encoded = encoded + self.context(encoded)
        out = self.head(encoded).float().flatten(2).transpose(1, 2)
        # Analytic coherent evidence gives the proposal score a physical reference.
        evidence = geometry.flatten(1)
        return out[:, :, 0] + evidence, out[:, :, 1], .5 * out[:, :, 2:].tanh(), evidence

    def propose(self, raw_field, power, residual, prefix, order):
        logits, reliability, offset, _ = self(raw_field, power, residual, prefix, order)
        rank = logits + F.logsigmoid(reliability)
        where = rank.argmax(1)
        rows = torch.arange(len(where), device=where.device)
        seed = self.centers.flatten(0, 1)[where] + self.cell_width * offset[rows, where]
        return seed.clamp(-self.limit, self.limit), reliability[rows, where]

    def loss(self, observation, residual, prefix, order, truth, missing):
        raw, power = self.raw_field(observation)
        propose, reliability, offset, evidence = self(raw, power, residual, prefix, order)
        centers = self.centers.flatten(0, 1)
        delta = centers[None, :, None] - truth[:, None]
        normalized = (delta / self.coordinate_scale).square().sum(-1)
        distance = normalized.masked_fill(~missing[:, None], torch.inf).amin(2)
        label = (distance < .05 ** 2).float()
        ranked = propose.detach() + F.logsigmoid(reliability.detach())
        hard = ranked.topk(8, dim=1).indices
        reliability_loss = (
            F.binary_cross_entropy_with_logits(reliability, label)
            + F.binary_cross_entropy_with_logits(reliability.gather(1, hard), label.gather(1, hard))
        )
        nearest = normalized.argmin(1)
        # Use the most coherent unresolved truth as the next-component target.
        evidence = evidence.gather(1, nearest)
        visible = evidence.masked_fill(~missing, -torch.inf).argmax(1)
        active = missing.any(1)
        rows = torch.arange(len(visible), device=visible.device)
        cell = nearest[rows, visible]
        location = F.cross_entropy(propose, cell, reduction="none")
        target = ((truth[rows, visible] - centers[cell]) / self.cell_width).clamp(-.5, .5)
        continuous = F.smooth_l1_loss(offset[rows, cell], target, reduction="none", beta=.1).sum(1)
        local_loss = ((location + continuous) * active).sum() / active.sum().clamp_min(1)
        return local_loss + 2 * reliability_loss


@torch.inference_mode()
def estimate(model, solver, observation, first_cutoff, continuation_cutoff):
    """Run the same learned addition at each order until its evidence is too low."""
    n = len(observation)
    position = observation.real.new_zeros(n, MAX_ORDER, 2)
    count = torch.zeros(n, device=observation.device, dtype=torch.long)
    first = observation.real.new_zeros(n)
    active = torch.arange(n, device=observation.device)
    raw, power = model.raw_field(observation.to(torch.complex64))
    residual = observation
    for order in range(MAX_ORDER):
        order_field = torch.full((len(active),), order, device=observation.device, dtype=torch.long)
        seed, confidence = model.propose(raw[active], power[active], residual.to(torch.complex64),
                                         position[active, :order].float(), order_field)
        if order == 0:
            first.copy_(confidence)
        keep = confidence > (first_cutoff if order == 0 else continuation_cutoff)
        active = active[keep]
        if not len(active):
            break
        start = torch.cat((position[active, :order], seed[keep, None].to(position)), dim=1)
        fitted, _, residual, _ = solver.fit(observation[active], start, iterations=REFINEMENT_STEPS)
        position[active, :order + 1] = fitted
        count[active] = order + 1
    return position, count, first
