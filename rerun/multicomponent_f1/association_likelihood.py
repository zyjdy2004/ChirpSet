"""Exact finite-set density of a conditional Bernoulli mixture.

For a specified K, choose K distinct slots with probability proportional to
the product of their positive weights, then independently draw one location
from each selected normalized component density. Sum every injective
association to the unordered observed set. This established mixture model
introduces no new observation information and is not a trained detector.
"""
import torch


def log_elementary(log_weights, maximum):
    """log e_k(w), k=0..maximum, without enumerating all slot subsets."""
    assert log_weights.ndim == 2 and 0 <= maximum <= log_weights.shape[1]
    negative = -1e30
    dp = torch.cat((log_weights.new_zeros(len(log_weights), 1),
                    log_weights.new_full((len(log_weights), maximum), negative)), -1)
    for q in range(log_weights.shape[1]):
        taken = torch.cat((dp.new_full((len(dp), 1), negative),
                           dp[:, :-1]+log_weights[:, q, None]), -1)
        dp = torch.logaddexp(dp, taken)
    return dp


def log_injective_sum(log_scores, count):
    """Rectangular permanent: sum products over distinct slot assignments.

    log_scores has [batch, slots, maximum_targets]. The first count[b]
    columns contain targets. A target-subset DP costs O(Q K 2^K), making
    Q=32, K<=10 feasible without a hard Hungarian assignment.
    """
    assert log_scores.ndim == 3 and count.shape == log_scores.shape[:1]
    assert bool(((count >= 0)&(count <= min(log_scores.shape[1:]))).all())
    output = log_scores.sum((1, 2))*0
    for number in torch.unique(count).tolist():
        if number == 0:
            continue
        ids = torch.nonzero(count == number)[:, 0]
        scores = log_scores[ids, :, :number]
        subsets = torch.arange(2**number, device=scores.device)
        bits = 2**torch.arange(number, device=scores.device)
        valid = (subsets[:, None]&bits[None]) != 0
        predecessor = subsets[:, None]^bits[None]
        dp = torch.cat((scores.new_zeros(len(ids), 1),
            scores.new_full((len(ids), 2**number-1), -1e30)), -1)
        for slot in range(scores.shape[1]):
            choices = dp[:, predecessor]+scores[:, slot, None]
            choices = choices.masked_fill(~valid, -1e30)
            dp = torch.logsumexp(torch.cat((dp[..., None], choices), -1), -1)
        output = output.index_copy(0, ids, dp[:, -1])
    return output


def conditional_set_log_density(log_weights, log_component_density, count):
    """Density w.r.t. finite-set measure, containing the 1/K! integration.

    The normalized density for an arbitrarily ordered K-tuple is this value
    minus log(K!). For training given true K this is a constant, but density
    conventions cannot be ignored in probabilistic normalization. Combine
    with an explicit p(K|x); do not compare raw densities across cardinalities.
    """
    assert log_weights.shape == log_component_density.shape[:2]
    maximum = log_component_density.shape[-1]
    normalizer = log_elementary(log_weights, maximum).gather(1, count[:, None])[:, 0]
    return log_injective_sum(log_component_density+log_weights[..., None], count)-normalizer
