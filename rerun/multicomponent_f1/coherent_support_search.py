"""Matched-budget complete-support searches on one fixed candidate dictionary.

All methods compute the same statistics at each expansion. Only path retention
differs: fixed-start greedy paths, evidence beam, or coherent LS beam.
"""
import math
import torch


def dictionary(signal, parameters):
    x = signal.to(torch.complex128)
    x = x/torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    t = (torch.arange(x.shape[-1], device=x.device, dtype=torch.float64)-x.shape[-1]/2)/x.shape[-1]
    p = parameters.double()
    atoms = torch.exp(2j*torch.pi*(p[..., 0, None]*t+.5*p[..., 1, None]*t.square()))/math.sqrt(x.shape[-1])
    return x, atoms


@torch.no_grad()
def support_statistics(x, atoms, indices, ratios):
    """Coherent Gaussian-scale evidence and ordinary LS on each valid support.

    indices [B,H,K] has unique candidate indices within each row. The ratios
    have a uniform discrete prior. Everything is evaluated in float64.
    """
    batch, states, k = indices.shape
    n, q = x.shape[-1], atoms.shape[1]
    if k == 0:
        energy = x.abs().square().sum(-1, keepdim=True).expand(-1, states)
        return dict(log_evidence=energy*0, rss=energy, rank_deficient=torch.zeros_like(energy, dtype=torch.bool))
    assert bool(((indices >= 0)&(indices < q)).all())
    chosen = atoms[torch.arange(batch, device=x.device)[:, None, None], indices]
    a = chosen.transpose(-1, -2).reshape(-1, n, k)
    repeated = x[:, None].expand(-1, states, -1).reshape(-1, n)
    gram = a.mH@a
    gram = (gram+gram.mH)/2
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    eigenvalues = eigenvalues.clamp_min(0)
    rhs = (a.conj()*repeated[..., None]).sum(1)
    z = (eigenvectors.mH@rhs[..., None])[..., 0]
    ratios = torch.as_tensor(ratios, device=x.device, dtype=torch.float64)
    weight = ratios[None, :, None]/(1+ratios[None, :, None]*eigenvalues[:, None])
    coefficient = (z[:, None]*weight)@eigenvectors.transpose(-1, -2)
    residual = repeated[:, None]-coefficient@a.transpose(-1, -2)
    quadratic = residual.abs().square().sum(-1)+coefficient.abs().square().sum(-1)/ratios
    energy = repeated.abs().square().sum(-1, keepdim=True)
    logdet = torch.log1p(ratios[None, :, None]*eigenvalues[:, None]).sum(-1)
    log_bf = -logdet-n*torch.log(quadratic/energy)
    evidence = torch.logsumexp(log_bf, -1)-math.log(len(ratios))
    # Same ordinary LS objective/rank fallback as the established baseline.
    orthogonal, triangular = torch.linalg.qr(a, mode='reduced')
    diagonal = triangular.diagonal(dim1=-2, dim2=-1).abs()
    safe = diagonal.amin(-1) > 1e-5*diagonal.amax(-1)
    fitted = orthogonal@(orthogonal.mH@repeated[..., None])
    if bool((~safe).any()):
        bad = a[~safe]
        fitted[~safe] = bad@(torch.linalg.pinv(bad, rtol=1e-10)@repeated[~safe, :, None])
    rss = (repeated-fitted[..., 0]).abs().square().sum(-1)
    assert bool(torch.isfinite(evidence).all()) and bool(torch.isfinite(rss).all())
    return dict(log_evidence=evidence.reshape(batch, states), rss=rss.reshape(batch, states),
        rank_deficient=(~safe).reshape(batch, states))


def distinct_top_indices(codes, scores, width):
    """Stable top distinct unordered supports per record, canonical bit codes."""
    order = codes.argsort(dim=-1, stable=True)
    sorted_codes = codes.gather(1, order)
    first = torch.cat((torch.ones_like(sorted_codes[:, :1], dtype=torch.bool), sorted_codes[:, 1:] != sorted_codes[:, :-1]), -1)
    keep = torch.zeros_like(first).scatter(1, order, first)
    rank = scores.masked_fill(~keep, -torch.inf).argsort(dim=-1, descending=True, stable=True)
    selected = rank[:, :width]
    assert bool(torch.isfinite(scores.masked_fill(~keep, -torch.inf).gather(1, selected)).all())
    return selected


@torch.no_grad()
def search(signal, parameters, variant, ratios, width=8, maximum=10):
    assert variant in ('evidence_multistart', 'evidence_beam', 'least_squares_beam')
    x, atoms = dictionary(signal, parameters)
    batch, q = parameters.shape[:2]
    assert 0 < maximum <= q and width <= q
    parents = torch.empty(batch, 1, 0, device=x.device, dtype=torch.long)
    stored_indices = torch.full((batch, maximum, width, maximum), -1, device=x.device, dtype=torch.long)
    evidence = torch.empty(batch, maximum, width, device=x.device, dtype=torch.float64)
    residuals = torch.empty_like(evidence)
    fallback = torch.zeros(batch, device=x.device, dtype=torch.long)
    evaluations = 0
    for number in range(1, maximum+1):
        parents_n = parents.shape[1]
        used = torch.zeros(batch, parents_n, q, device=x.device, dtype=torch.bool)
        used.scatter_(2, parents, True)
        available = torch.arange(q, device=x.device)[None, None].expand(batch, parents_n, -1)[~used].reshape(batch, parents_n, q-number+1)
        children = torch.cat((parents[:, :, None].expand(-1, -1, available.shape[2], -1), available[..., None]), -1)
        children = children.reshape(batch, -1, number).sort(-1).values
        scores = support_statistics(x, atoms, children, ratios)
        fallback += scores['rank_deficient'].sum(-1)
        evaluations += children.shape[1]
        criterion = (-x.shape[-1]*scores['rss'].clamp_min(1e-300).log()
            if variant == 'least_squares_beam' else scores['log_evidence'])
        codes = (1 << children).sum(-1)
        if variant == 'evidence_multistart' and number > 1:
            block = available.shape[2]
            picked = criterion.reshape(batch, width, block).argmax(-1)+torch.arange(width, device=x.device)[None]*block
        else:
            picked = distinct_top_indices(codes, criterion, width)
        parents = children.gather(1, picked[..., None].expand(-1, -1, number))
        stored_indices[:, number-1, :, :number] = parents
        evidence[:, number-1] = scores['log_evidence'].gather(1, picked)
        residuals[:, number-1] = scores['rss'].gather(1, picked)
    return dict(indices=stored_indices, log_evidence=evidence, rss=residuals,
        rank_deficient_evaluations=fallback, evaluations_per_record=evaluations)
