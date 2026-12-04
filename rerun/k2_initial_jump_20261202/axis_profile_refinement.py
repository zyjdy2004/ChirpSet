"""Resolve poorly initialized frequency and chirp-rate pair fits."""

import math

import torch

from rerun.k2_initial_jump_20261202.diagnose_tied_pair_refinement import tied_fit
from rerun.k2_initial_jump_20261202.tied_profile_grid import TiedProfileGrid


class AxisProfileRefinement:
    """Compare both shared-coordinate geometries from joint projection starts."""

    def __init__(self, solver):
        self.solver = solver
        shared = torch.arange(-5, 6, dtype=torch.float64, device=solver.device) * .5
        separate = torch.arange(-12, 13, dtype=torch.float64, device=solver.device) * .5
        self.grids = tuple(TiedProfileGrid(solver, axis, grid=(shared * 4**axis, separate * 4**(1 - axis)))
                           for axis in (0, 1))

    @torch.inference_mode()
    def __call__(self, signal, position, count):
        changed = torch.zeros_like(count, dtype=torch.bool)
        if position.shape[1] < 2:
            return position, count, changed
        scale = position.new_tensor([1., 4.])
        span = ((position[:, 1] - position[:, 0]).abs() / scale).amax(dim=1)
        eligible = (span >= 1.) & ((count == 2) | (count == 3))
        ids = eligible.nonzero().flatten()
        if not len(ids):
            return position, count, changed

        waveforms = signal[ids]
        points = position[ids]
        center = points[:, :2].mean(1)
        centered = waveforms * self.solver.atoms(center[:, None])[:, :, 0].conj()
        alternatives, residuals = [], []
        for axis, grid in enumerate(self.grids):
            start, _ = grid.search(centered)
            fit, rss = tied_fit(self.solver, waveforms, start + center[:, None], axis)
            alternatives.append(fit)
            residuals.append(rss)
        best_rss, choice = torch.stack(residuals, 1).min(1)
        rows = torch.arange(len(ids), device=ids.device)
        best = torch.stack(alternatives, 1)[rows, choice]
        best_span = ((best[:, 1] - best[:, 0]).abs() / scale).amax(dim=1)

        comparison = torch.empty_like(best_rss)
        for order in (2, 3):
            same = count[ids] == order
            if same.any():
                state = self.solver._linear_state(waveforms[same], points[same, :order])
                comparison[same] = state[3].abs().square().sum(dim=1)
        # The stricter residual is measured against the whole selected set,
        # including any third atom. The likelihood margin matches the axis check.
        log_gain = signal.shape[1] * (comparison.log() - best_rss.log())
        accept = (best_span >= 1.) & (log_gain > math.log(3.))
        keep_ids = ids[accept]
        changed[keep_ids] = True
        updated = position.clone()
        updated[keep_ids] = 0.
        updated[keep_ids, :2] = best[accept]
        revised_count = count.clone()
        revised_count[keep_ids] = 2
        return updated, revised_count, changed
