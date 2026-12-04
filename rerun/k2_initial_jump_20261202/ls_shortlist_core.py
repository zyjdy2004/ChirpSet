"""State-preserving rawLS continuation for a fixed K2 search-budget diagnosis.

The original solver, objective, damping rule, bounds and batch-wide early-stop
condition are retained exactly. No trainable module, labels or threshold enters
any fit/shortlist decision. Do not call fit again with reset damping at step4.
"""
from dataclasses import dataclass
import torch


@dataclass
class FitState:
    parameters: torch.Tensor
    damping: torch.Tensor
    counts: torch.Tensor
    steps: int = 0
    stopped: bool = False

    def copy(self):
        return FitState(self.parameters.clone(), self.damping.clone(), self.counts.clone(),
                        self.steps, self.stopped)


def initial_state(initial):
    return FitState(initial.clone(),
        torch.full((len(initial),), 1e-3, device=initial.device, dtype=torch.float64),
        torch.zeros(len(initial), device=initial.device, dtype=torch.int64))


@torch.no_grad()
def advance(solver, signal, state, until):
    """Advance original fit state to total iteration count `until`, not +until."""
    if until < state.steps:
        raise ValueError('Cannot reverse a saved solver state')
    p, damping, counts = state.parameters, state.damping, state.counts
    lower = torch.tensor([-32., -64.], device=signal.device)
    upper = -lower
    eye = torch.eye(2 * p.shape[1], device=signal.device, dtype=torch.float64)[None]
    while state.steps < until and not state.stopped:
        r, amp, jacobian = solver.evaluate(signal, p, True)
        objective = r.abs().square().sum(1)
        H = (jacobian.mH @ jacobian).real
        g = (jacobian.conj() * r[..., None]).sum(1).real
        diagonal = H.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)
        dp = torch.linalg.solve(H + damping[:, None, None] * torch.diag_embed(diagonal)
                                + eye * 1e-12, -g)
        delta = dp.reshape_as(p)
        scale = torch.maximum((delta.abs() / torch.tensor([1., 4.], device=signal.device)).flatten(1).amax(1),
                              torch.ones_like(objective))
        delta = delta / scale[:, None, None]
        candidate = (p + delta).maximum(lower).minimum(upper)
        new_residual, _ = solver.evaluate(signal, candidate)
        new_objective = new_residual.abs().square().sum(1)
        accepted = new_objective < objective
        p = torch.where(accepted[:, None, None], candidate, p)
        damping = torch.where(accepted, (damping / 3).clamp_min(1e-9),
                              (damping * 10).clamp_max(1e9))
        counts += 1
        state.steps += 1
        state.stopped = bool(((delta.abs().flatten(1).amax(1) < 1e-7) | (damping >= 1e9)).all())
    state.parameters, state.damping, state.counts = p, damping, counts
    return state


def original_starts(initial):
    if initial.shape[1:] != (2, 2):
        raise ValueError('Expected complete K2 initial coordinates')
    midpoint = initial.mean(1, keepdim=True)
    lower = torch.tensor([-32., -64.], device=initial.device)
    upper = -lower
    splits = [[v, 0] for v in (.5, 1, 2, 4, 8)] + [[0, v] for v in (2, 4, 8, 16, 32)]
    starts = [initial]
    for split in splits:
        delta = torch.tensor(split, device=initial.device, dtype=torch.float64)[None, None, :]
        starts.append(torch.cat([midpoint - delta / 2, midpoint + delta / 2], 1).maximum(lower).minimum(upper))
    return torch.stack(starts, 1)


@torch.no_grad()
def fit_prefix(solver, x):
    first, _ = solver.coarse(x)
    k1, _, residual, _ = solver.fit(x, first[:, None], iterations=30)
    second, _ = solver.coarse(residual)
    k2initial = torch.cat((k1, second[:, None]), 1)
    k2, _, _, _ = solver.fit(x, k2initial, iterations=30)
    return k2, k2initial


def select_top2(solver, x, state4, batch):
    """Compact two whole starts per observation, retaining damping and counts."""
    residual, _ = solver.evaluate(x, state4.parameters)
    rss = residual.abs().square().sum(1).reshape(batch, 11)
    ids = torch.argsort(rss, dim=1, stable=True)[:, :2]
    # Preserve the original seed-index tie policy at the FINAL selection too.
    # Ranking at step4 decides membership, not the ordering of the compact bank.
    ids = torch.sort(ids, dim=1).values
    index = (torch.arange(batch, device=x.device)[:, None] * 11 + ids).flatten()
    compact = FitState(state4.parameters[index].clone(), state4.damping[index].clone(),
                       state4.counts[index].clone(), state4.steps, state4.stopped)
    return compact, ids, rss


@torch.no_grad()
def complete_search(solver, signal, k2initial=None):
    """Complete original11start trajectories plus actual4->top2->30 compact path."""
    x = signal.to(torch.complex128)
    if k2initial is None:
        k2, raw_seed = fit_prefix(solver, x)
    else:
        k2, raw_seed = k2initial, None
    batch = len(x)
    starts = original_starts(k2)
    repeated = x[:, None].expand(-1, 11, -1).reshape(batch * 11, 128)
    current = initial_state(starts.reshape(batch * 11, 2, 2))
    snapshots = {0: current.copy()}
    costs = {}
    prefix4 = None
    for checkpoint in (0, 1, 4, 8, 16, 30):
        advance(solver, repeated, current, checkpoint)
        snapshots[checkpoint] = current.copy()
        residual, _ = solver.evaluate(repeated, current.parameters)
        costs[checkpoint] = residual.abs().square().sum(1).reshape(batch, 11)
        if checkpoint == 4:
            prefix4 = current.copy()
    compact, ids, _ = select_top2(solver, repeated, prefix4, batch)
    compact_x = x[:, None].expand(-1, 2, -1).reshape(batch * 2, 128)
    advance(solver, compact_x, compact, 30)
    residual, _ = solver.evaluate(compact_x, compact.parameters)
    compact_rss = residual.abs().square().sum(1).reshape(batch, 2)
    compact_choice = compact_rss.argmin(1)
    compact_positions = compact.parameters.reshape(batch, 2, 2, 2)
    full_rss = costs[30]
    full_positions = snapshots[30].parameters.reshape(batch, 11, 2, 2)
    full_choice = full_rss.argmin(1)
    row = torch.arange(batch, device=x.device)
    return dict(starts=starts, k2=k2, raw_seed=raw_seed,
        snapshots=snapshots, costs=costs, shortlist=ids,
        shortlist_positions=compact_positions, shortlist_rss=compact_rss,
        shortlist_counts=compact.counts.reshape(batch, 2),
        shortlist_damping=compact.damping.reshape(batch, 2),
        shortlist_steps=compact.steps, shortlist_stopped=compact.stopped,
        full_steps=snapshots[30].steps, full_stopped=snapshots[30].stopped,
        shortlist_selected=compact_choice, shortlist_final=compact_positions[row, compact_choice],
        full_selected=full_choice, full_final=full_positions[row, full_choice])


@torch.no_grad()
def shortlist_only(solver, signal):
    """Deployment-shaped knownK2 shortlist path, without computing full reference."""
    x = signal.to(torch.complex128)
    batch = len(x)
    k2, _ = fit_prefix(solver, x)
    starts = original_starts(k2)
    repeated = x[:, None].expand(-1, 11, -1).reshape(batch * 11, 128)
    state = initial_state(starts.reshape(batch * 11, 2, 2))
    advance(solver, repeated, state, 4)
    compact, ids, _ = select_top2(solver, repeated, state, batch)
    compact_x = x[:, None].expand(-1, 2, -1).reshape(batch * 2, 128)
    advance(solver, compact_x, compact, 30)
    residual, _ = solver.evaluate(compact_x, compact.parameters)
    rss = residual.abs().square().sum(1).reshape(batch, 2)
    choice = rss.argmin(1)
    positions = compact.parameters.reshape(batch, 2, 2, 2)
    return positions[torch.arange(batch, device=x.device), choice]
