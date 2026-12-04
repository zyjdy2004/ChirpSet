"""Explicit inference path for the frozen model with shared intermediate results."""

from types import SimpleNamespace

import torch
from torch.nn import functional as F

from rerun.k2_initial_jump_20261202 import residual_path_readout as path
from rerun.k2_initial_jump_20261202 import set_transition_readout as transition
from rerun.k2_initial_jump_20261202.axis_consistency_readout import predict_batch as finish_batch


reference, subset = transition.reference, transition.base


class SharedProposals:
    """Supply the already computed network output to the low-order bank."""

    def __init__(self, network, output):
        self.centers = network.centers
        self.cell_width = network.cell_width
        self.limit = network.limit
        self.output = output

    def __call__(self, _raw, _power, _residual, _prefix, _order):
        return self.output


class LowOrderFit:
    """Keep the gains returned by the single batched fit in the low-order bank."""

    def __init__(self, solver):
        self.solver = solver
        self.atoms = solver.atoms
        self.amplitude = None

    def fit(self, x, points, *, iterations):
        result = self.solver.fit(x, points, iterations=iterations)
        self.amplitude = result[1]
        return result


def select_proposal(network, proposal):
    logits, reliability, offset, _ = proposal
    rank = logits + F.logsigmoid(reliability)
    where = rank.argmax(1)
    rows = torch.arange(len(where), device=where.device)
    seed = network.centers.flatten(0, 1)[where] + network.cell_width * offset[rows, where]
    return seed.clamp(-network.limit, network.limit), reliability[rows, where]


def complete_path(network, solver, x, cutoff):
    raw, power = network.raw_field(x.to(torch.complex64))
    first_seed, first = network.propose(raw, power, x.to(torch.complex64), x.real.new_empty(len(x), 0, 2),
                                        torch.zeros(len(x), device=x.device, dtype=torch.long))
    active = (first > cutoff).nonzero().flatten()
    if not len(active):
        return active, None, None

    x, raw, power, first, seed = x[active], raw[active], power[active], first[active], first_seed[active]
    n = len(active)
    rear = x
    prefix = x.real.new_empty((n, 0, 2))
    path_confidence = first
    features, alternatives, direct_points, extra_points = [], [], [], []
    for depth in range(path.base.MAX_ORDER):
        before = rear
        if depth:
            order = torch.full((n,), depth, device=x.device, dtype=torch.long)
            proposal = network(raw, power, rear.to(torch.complex64), prefix.float(), order)
            seed, confidence = select_proposal(network, proposal)
            path_confidence = torch.minimum(path_confidence, confidence)
        else:
            confidence = first

        if depth in (1, 2):
            fit = LowOrderFit(solver)
            pos, residual, side_context = path.short.bank(SharedProposals(network, proposal), fit,
                                                           x, raw, power, rear, prefix)
            count = pos.shape[1]
            expanded_x = x[:, None].expand(-1, count, -1).flatten(0, 1)
            repeated_confidence = confidence.repeat_interleave(count)
            terminal = path.evidence(solver, expanded_x, pos.flatten(0, 1), fit.amplitude, residual.flatten(0, 1),
                                     rear.repeat_interleave(count, 0), first.repeat_interleave(count),
                                     repeated_confidence, path_confidence.repeat_interleave(count),
                                     torch.ones_like(repeated_confidence))
            alternatives.append(torch.cat((terminal.reshape(n, count, -1), side_context), 2))
            extra_points.append(F.pad(pos, (0, 0, 0, path.base.MAX_ORDER - pos.shape[2])))

        start = torch.cat((prefix, seed[:, None].double()), 1)
        prefix, amplitude, rear, _ = solver.fit(x, start, iterations=path.base.REFINEMENT_STEPS)
        terminal = path.evidence(solver, x, prefix, amplitude, rear, before, first, confidence,
                                 path_confidence, torch.zeros_like(confidence))
        features.append(F.pad(terminal, (0, 34)))
        direct_points.append(F.pad(prefix, (0, 0, 0, path.base.MAX_ORDER - prefix.shape[1])))

    points = torch.cat((torch.stack(direct_points, 1), *extra_points), dim=1)
    fields = torch.cat((torch.stack(features, 1), *alternatives), dim=1)
    return active, points, fields


def reference_output(solver, reader, subset_reader, subset_norm, x, active, bank, fields, path_output):
    tp, strict, utility = path_output
    rows = torch.arange(len(active), device=x.device)
    chosen = utility.argmax(1)
    order = reader.orders[chosen]
    value = utility[rows, chosen]
    per_order = torch.stack([utility.masked_fill(reader.orders[None] != k, -torch.inf).amax(1)
                             for k in range(1, 11)], dim=1)
    pre = torch.cat((fields[rows, chosen], tp[rows, chosen].softmax(1), strict[rows, chosen, None].sigmoid(),
                     per_order - value[:, None], value[:, None], order[:, None] / 10), dim=1)
    position = x.real.new_zeros(len(x), path.base.MAX_ORDER, 2)
    count = torch.zeros(len(x), device=x.device, dtype=torch.long)
    position[active], count[active] = bank[rows, chosen], order
    use, coords, k = subset.eligible(position, count)
    if len(use):
        valid_pre = pre[(order >= 2) & (order <= subset.LIMIT)]
        candidates, _, features = subset.bank(solver, x[use], coords, k, valid_pre, evidence=True)
        proposals = subset_reader(transition.study.normalized(features, subset_norm))
        scores, proposal_order = subset.utility(proposals, k).max(1)
        size = torch.where(scores > 0, proposal_order + 1, k)
        drop = (size < k).nonzero().flatten()
        position[use[drop]] = candidates[drop, size[drop] - 1]
        count[use[drop]] = size[drop]
    return position, count


def proposal_bank(env, subset_reader, subset_norm, x):
    net, solver, reader, norm, settings = env
    active, bank, fields = complete_path(net, solver, x, settings["cutoff"])
    if not len(active):
        position = x.real.new_zeros(len(x), path.base.MAX_ORDER, 2)
        count = torch.zeros(len(x), device=x.device, dtype=torch.long)
        return position, count, active, None, None
    path_output = reader(transition.study.normalized(fields, norm))
    position, count = reference_output(solver, reader, subset_reader, subset_norm, x, active, bank, fields, path_output)
    y = x[active]
    _, _, utility = path_output
    pair = torch.as_tensor(path.ORDERS == 2, device=y.device)
    best = utility.masked_fill(~pair[None], -torch.inf).argmax(1)
    rows = torch.arange(len(y), device=y.device)
    start = bank[rows, best, :2]
    allow = (count[active] <= 4).nonzero().flatten()
    tied = y.real.new_zeros(len(y), 2, path.base.MAX_ORDER, 2)
    tied_order = torch.zeros(len(y), 2, dtype=torch.long, device=y.device)
    if len(allow):
        for axis in (0, 1):
            tied[allow, axis, :2] = reference.probe.tied_fit(solver, y[allow], start[allow], axis)[0]
        tied_order[allow] = 2
    coordinates = torch.cat((position[active, None], bank, tied), dim=1)
    known = torch.as_tensor(path.ORDERS, device=y.device).expand(len(y), -1)
    orders = torch.cat((count[active, None], known, tied_order), dim=1)
    return position, count, active, coordinates, orders


@torch.inference_mode()
def context(env, subset_reader, subset_norm, predictive_reader, predictive_norm, x):
    position, count, active, bank, order = proposal_bank(env, subset_reader, subset_norm, x)
    if not len(active):
        return position, count, active, bank, order, None, None
    original = reference.evidence(env[1], x[active], bank, order)
    logits, _, mean, strict, rank = predictive_reader(transition.study.normalized(original, predictive_norm), order)
    prob = logits.softmax(-1)
    buckets = torch.arange(prob.shape[2], device=x.device)
    std = (prob * (buckets - mean[..., None]).square()).sum(2).sqrt()
    confidence = torch.stack((mean / 10, strict, std / 4, (rank - rank[:, :1]) / 4), -1)
    f = torch.cat((original, prob, confidence, confidence[:, :1].expand_as(confidence)), dim=-1)
    return position, count, active, bank, order, f, rank


_TRANSITION = SimpleNamespace(context=context, study=transition.study, criteria=transition.criteria)


def predict_batch(model, waveforms):
    """Use the frozen weights and geometry decision with the explicit reused path."""
    return finish_batch(_TRANSITION, model, waveforms)
