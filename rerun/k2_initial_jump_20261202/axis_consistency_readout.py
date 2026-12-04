"""Compare conflicting two-component geometries using profiled fit evidence."""

import math

import torch


def resolve_axis_conflict(bank, orders, choice, log_rss, samples):
    """Keep the selected order and adjudicate disagreements about the shared axis."""
    rows = torch.arange(len(choice), device=choice.device)
    gap = (bank[:, :, 1] - bank[:, :, 0]).abs() / bank.new_tensor([1., 4.])
    shared_axis = gap.argmin(dim=-1)
    chosen_gap = gap[rows, choice]
    pair = orders[rows, choice] == 2
    axial = (chosen_gap.amin(dim=-1) <= .5) & (chosen_gap.amax(dim=-1) >= 1.)

    exactly_tied = (gap.amin(dim=-1) == 0.) & (gap.amax(dim=-1) > 0.)
    opposing = shared_axis != shared_axis[rows, choice, None]
    eligible = (orders == 2) & exactly_tied & opposing
    alternatives = log_rss.masked_fill(~eligible, torch.inf)
    best_rss, alternative = alternatives.min(dim=-1)

    # Both constrained geometries use three real location parameters. The
    # unknown-variance complex Gaussian likelihood gives N log(RSS ratio).
    evidence = samples * (log_rss[rows, choice] - best_rss)
    replace = pair & axial & (evidence > math.log(3.))
    return torch.where(replace, alternative, choice)


@torch.inference_mode()
def predict_batch(run, model, waveforms):
    env, old, head, norm = model
    position, count, active, bank, orders, features, _ = run.context(env, *old, waveforms)
    repaired = position.clone()
    selected = count.new_full(count.shape, -1)
    revised = selected.clone()
    if len(active):
        _, mean, harm = head(run.study.normalized(features, norm), orders)
        utility, _ = run.criteria(orders, mean, harm)
        picked = utility.argmax(1)
        # The first physical feature is log(RSS / observation energy).
        checked = resolve_axis_conflict(bank, orders, picked, features[..., 0], waveforms.shape[1])
        rows = torch.arange(len(picked), device=waveforms.device)
        position[active] = bank[rows, picked]
        repaired[active] = bank[rows, checked]
        count[active] = orders[rows, picked]
        selected[active], revised[active] = picked, checked
    return position, repaired, count, selected, revised
