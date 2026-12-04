"""Frozen inference with both exactly reusable evidence calculations in one entry."""

from types import SimpleNamespace

import torch

from rerun.k2_initial_jump_20261202 import frozen_inference_reuse as reference
from rerun.k2_initial_jump_20261202.check_cached_evidence_atoms import EvidenceAtoms
from rerun.k2_initial_jump_20261202.check_shared_low_order_evidence import complete_path


def proposal_bank(env, subset_reader, subset_norm, waveforms):
    net, solver, reader, norm, settings = env
    active, bank, fields = complete_path(net, solver, waveforms, settings['cutoff'])
    if not len(active):
        position = waveforms.real.new_zeros(len(waveforms), reference.path.base.MAX_ORDER, 2)
        count = torch.zeros(len(waveforms), device=waveforms.device, dtype=torch.long)
        return position, count, active, None, None
    path_output = reader(reference.transition.study.normalized(fields, norm))
    position, count = reference.reference_output(solver, reader, subset_reader, subset_norm, waveforms,
                                                 active, bank, fields, path_output)
    samples = waveforms[active]
    _, _, utility = path_output
    pair = torch.as_tensor(reference.path.ORDERS == 2, device=samples.device)
    best = utility.masked_fill(~pair[None], -torch.inf).argmax(1)
    rows = torch.arange(len(samples), device=samples.device)
    start = bank[rows, best, :2]
    allow = (count[active] <= 4).nonzero().flatten()
    tied = samples.real.new_zeros(len(samples), 2, reference.path.base.MAX_ORDER, 2)
    tied_order = torch.zeros(len(samples), 2, dtype=torch.long, device=samples.device)
    if len(allow):
        for axis in (0, 1):
            tied[allow, axis, :2] = reference.reference.probe.tied_fit(solver, samples[allow], start[allow], axis)[0]
        tied_order[allow] = 2
    coordinates = torch.cat((position[active, None], bank, tied), dim=1)
    known = torch.as_tensor(reference.path.ORDERS, device=samples.device).expand(len(samples), -1)
    orders = torch.cat((count[active, None], known, tied_order), dim=1)
    return position, count, active, coordinates, orders


@torch.inference_mode()
def context(env, subset_reader, subset_norm, predictive_reader, predictive_norm, waveforms):
    position, count, active, bank, order = proposal_bank(env, subset_reader, subset_norm, waveforms)
    if not len(active):
        return position, count, active, bank, order, None, None
    solver = EvidenceAtoms(env[1])
    original = reference.reference.evidence(solver, waveforms[active], bank, order)
    logits, _, mean, strict, rank = predictive_reader(reference.transition.study.normalized(original, predictive_norm), order)
    prob = logits.softmax(-1)
    buckets = torch.arange(prob.shape[2], device=waveforms.device)
    std = (prob * (buckets - mean[..., None]).square()).sum(2).sqrt()
    confidence = torch.stack((mean / 10, strict, std / 4, (rank - rank[:, :1]) / 4), dim=-1)
    f = torch.cat((original, prob, confidence, confidence[:, :1].expand_as(confidence)), dim=-1)
    return position, count, active, bank, order, f, rank


TRANSITION = SimpleNamespace(context=context, study=reference.transition.study, criteria=reference.transition.criteria)


@torch.inference_mode()
def predict_batch(model, waveforms):
    return reference.finish_batch(TRANSITION, model, waveforms)
