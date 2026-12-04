"""Complete-set posterior sampling and matching-based action evaluation.

Matching is the existing minimum-total-distance assignment followed by the
published tolerance, not a sum of independently labeled query probabilities.
The action library is built greedily; risk minimization is only over that
library, not over every possible continuous output set.
"""
import torch


@torch.no_grad()
def rectangular_assignment(cost):
    """Batched shortest-augmenting-path Hungarian solver, rows <= columns."""
    batch, rows, columns = cost.shape
    assert rows <= columns and bool(torch.isfinite(cost).all())
    u = cost.new_zeros(batch, rows+1)
    v = cost.new_zeros(batch, columns+1)
    p = torch.zeros(batch, columns+1, dtype=torch.long, device=cost.device)
    way = torch.zeros_like(p)
    bi = torch.arange(batch, device=cost.device)
    for i in range(1, rows+1):
        p[:, 0] = i
        column = torch.zeros(batch, dtype=torch.long, device=cost.device)
        minimum = cost.new_full((batch, columns+1), 1e20)
        used = torch.zeros_like(p, dtype=torch.bool)
        active = torch.ones(batch, device=cost.device, dtype=torch.bool)
        for _ in range(i):
            used[bi, column] |= active
            row = p[bi, column]
            current = cost[bi, (row-1).clamp_min(0)]-u[bi, row, None]-v[:, 1:]
            better = (current < minimum[:, 1:])&~used[:, 1:]&active[:, None]
            minimum[:, 1:] = torch.where(better, current, minimum[:, 1:])
            way[:, 1:] = torch.where(better, column[:, None], way[:, 1:])
            delta, next_column = minimum[:, 1:].masked_fill(used[:, 1:], 1e20).min(-1)
            delta = torch.where(active, delta, torch.zeros_like(delta))
            u.scatter_add_(1, p, delta[:, None]*used)
            v -= delta[:, None]*used
            minimum -= delta[:, None]*(~used)
            column = torch.where(active, next_column+1, column)
            active &= p[bi, column] != 0
        assert not bool(active.any()), 'Augmenting path exceeded the row bound'
        for _ in range(i):
            active = column != 0
            previous = way[bi, column]
            p[bi, column] = torch.where(active, p[bi, previous], p[bi, column])
            column = torch.where(active, previous, column)
        assert not bool(column.any())
    assigned = torch.zeros(batch, rows+1, dtype=torch.long, device=cost.device)
    assigned.scatter_(1, p[:, 1:], torch.arange(columns, device=cost.device)[None].expand(batch, -1))
    return assigned[:, 1:]


@torch.no_grad()
def matching_tp(actions, targets, count):
    """actions [B,A,M,2], sampled sets [B,S,Kmax,2], counts [B,S]."""
    batch, actions_n, m, _ = actions.shape
    samples, maximum = targets.shape[1:3]
    if m == 0:
        return torch.zeros(batch, actions_n, samples, device=actions.device)
    distance = torch.linalg.vector_norm((actions[:, :, None, :, None]-targets[:, None, :, None])/
        actions.new_tensor([64., 256.]), dim=-1)
    active = torch.arange(maximum, device=actions.device)[None, None, None, None] < count[:, None, :, None, None]
    eligible = (distance < .05)&active
    if m <= maximum:
        cost = distance.masked_fill(~active, 1000.)
    else:
        cost = distance.masked_fill(~active, 0.).transpose(-1, -2)
        eligible = eligible.transpose(-1, -2)
    rows, columns = cost.shape[-2:]
    assignment = rectangular_assignment(cost.reshape(-1, rows, columns))
    matched = eligible.reshape(-1, rows, columns).gather(-1, assignment[..., None])[..., 0].sum(-1)
    return matched.reshape(batch, actions_n, samples)


def prefix_normalizers(log_weights, maximum):
    dp = torch.cat((log_weights.new_zeros(len(log_weights), 1),
        log_weights.new_full((len(log_weights), maximum), -1e30)), -1)
    values = [dp]
    for slot in range(log_weights.shape[1]):
        taken = torch.cat((dp.new_full((len(dp), 1), -1e30), dp[:, :-1]+log_weights[:, slot, None]), -1)
        dp = torch.logaddexp(dp, taken)
        values.append(dp)
    return torch.stack(values, 1)


@torch.no_grad()
def sample_subsets(log_weights, counts, uniforms, maximum):
    """Exact conditional Bernoulli inverse transform given independent uniforms."""
    prefixes = prefix_normalizers(log_weights.double(), maximum)
    remaining = counts.clone()
    selected = torch.zeros(*counts.shape, log_weights.shape[1], dtype=torch.bool, device=counts.device)
    for slot in range(log_weights.shape[1]-1, -1, -1):
        numerator = prefixes[:, slot].gather(1, (remaining-1).clamp_min(0))+log_weights[:, slot, None]
        denominator = prefixes[:, slot+1].gather(1, remaining)
        probability = (numerator-denominator).exp().clamp(0, 1)
        probability = torch.where(remaining == 0, 0., probability)
        probability = torch.where(remaining == slot+1, 1., probability)
        include = uniforms[None, :, slot] < probability
        selected[..., slot] = include
        remaining -= include.long()
    assert not bool(remaining.any())
    assert torch.equal(selected.sum(-1), counts)
    return selected


@torch.no_grad()
def sample_sets(means, scales, log_weights, cardinality, uniforms):
    """Bounded independent-normal locations within each selected support.

    uniforms [S,1+3Q] are fixed scrambled Sobol points for deterministic
    approximate integration. No truth or known per-record count is read.
    """
    q, maximum = means.shape[1], cardinality.shape[-1]-1
    cdf = cardinality.cumsum(-1)
    counts = (uniforms[None, :, 0, None] > cdf[:, None]).sum(-1).clamp_max(maximum)
    selected = sample_subsets(log_weights, counts, uniforms[:, 1:q+1], maximum)
    bounds = means.new_tensor([32., 68.])
    lower = torch.special.ndtr((-bounds-means)/scales)
    upper = torch.special.ndtr((bounds-means)/scales)
    location_uniforms = uniforms[:, q+1:].reshape(-1, q, 2)
    probability = lower[:, None]+location_uniforms[None]*(upper-lower)[:, None]
    locations = means[:, None]+scales[:, None]*torch.special.ndtri(probability.clamp(1e-7, 1-1e-7))
    locations = locations.maximum(-bounds).minimum(bounds)
    index = torch.arange(q, device=means.device)[None, None].expand_as(selected)
    packed = torch.where(selected, index, q+index).argsort(-1)[..., :maximum]
    points = locations.gather(2, packed[..., None].expand(-1, -1, -1, 2))
    return points, counts


@torch.no_grad()
def action_library(means, targets, counts, maximum_actions=16):
    """Greedy expected-TP paths, evaluated with complete sampled-set matching."""
    batch, q, _ = means.shape
    maximum_actions = min(maximum_actions, q)
    selected = torch.empty(batch, 0, dtype=torch.long, device=means.device)
    used = torch.zeros(batch, q, dtype=torch.bool, device=means.device)
    expectations = [means.new_zeros(batch)]
    bi = torch.arange(batch, device=means.device)
    for step in range(maximum_actions):
        old = means.gather(1, selected[..., None].expand(-1, -1, 2))
        actions = torch.cat((old[:, None].expand(-1, q, -1, -1), means[:, :, None]), 2)
        expected = matching_tp(actions, targets, counts).float().mean(-1)
        chosen = expected.masked_fill(used, -torch.inf).argmax(-1)
        expectations.append(expected[bi, chosen])
        selected = torch.cat((selected, chosen[:, None]), -1)
        used[bi, chosen] = True
    return selected, torch.stack(expectations, -1)


def ratio_policy(expected_tp, expected_count):
    """Dinkelbach ratio optimum over the frozen per-record action libraries."""
    sizes = torch.arange(expected_tp.shape[-1], device=expected_tp.device, dtype=expected_tp.dtype)
    ratio = expected_tp.new_tensor(.5)
    for _ in range(100):
        choice = (2*expected_tp-ratio*sizes).argmax(-1)
        tp = expected_tp.gather(1, choice[:, None]).sum()
        denominator = choice.sum()+expected_count.sum()
        updated = 2*tp/denominator.clamp_min(1e-12)
        if float((updated-ratio).abs()) < 1e-7:
            return float(updated), choice
        ratio = updated
    raise RuntimeError('Finite-action ratio iteration did not converge')
