"""Check reuse of LM normal equations whenever a full batch rejects its trial."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import frozen_combined_evidence_reuse as inference
from rerun.k2_initial_jump_20261202 import replay_frozen_paper as replay
from rerun.k2_initial_jump_20261202.check_frozen_solver_constants import ConstantLMSolver
from rerun.k2_initial_jump_20261202.check_sparse_tied_lm import SparseTiedFits, summarize
from rerun.k2_initial_jump_20261202.diagnose_tied_pair_refinement import STEPS, tied_fit
from rerun.k2_initial_jump_20261202.qualify_frozen_inference_reuse import finish


def normal_terms(jacobian, residual):
    hessian = (jacobian.mH @ jacobian).real
    gradient = (jacobian.conj() * residual[..., None]).sum(1).real
    diagonal = hessian.diagonal(dim1=1, dim2=2).clamp_min(1e-12)
    return hessian, gradient, diagonal


def keep_state(state, trial, accepted):
    return tuple(torch.where(accepted.reshape((len(accepted),) + (1,) * (old.ndim - 1)), new, old)
                 for old, new in zip(state, trial))


class ReusedNormalSolver(ConstantLMSolver):
    """Retain normal equations across rejected steps without changing batch shape."""

    def __init__(self, device):
        super().__init__(device)
        self.used = 0
        self.skipped = 0

    def fit(self, x, initial, iterations=30):
        points = initial.clone()
        counts = torch.zeros(len(x), device=x.device, dtype=torch.int64)
        regularizer = self.regularizers[initial.shape[1]]
        damping = torch.full((len(x),), 1e-3, device=x.device, dtype=torch.float64)
        state = self._linear_state(x, points)
        refresh = True
        for _ in range(iterations):
            if refresh:
                residual = state[3]
                objective = residual.abs().square().sum(1)
                hessian, gradient, diagonal = normal_terms(self._state_jacobian(state), residual)
                self.used += 1
            else:
                self.skipped += 1
            system = hessian + damping[:, None, None] * torch.diag_embed(diagonal) + regularizer
            delta = torch.linalg.solve(system, -gradient).reshape_as(points)
            scale = torch.maximum((delta.abs() / self.caps).flatten(1).amax(1), torch.ones_like(objective))
            delta = delta / scale[:, None, None]
            candidate = (points + delta).maximum(self.lower).minimum(self.upper)
            trial = self._linear_state(x, candidate)
            accepted = trial[3].abs().square().sum(1) < objective
            damping = torch.where(accepted, (damping / 3).clamp_min(1e-9), (damping * 10).clamp_max(1e9))
            counts += 1
            terminal = ((delta.abs().flatten(1).amax(1) < 1e-7) | (damping >= 1e9)).all()
            # The original stopping test already transfers a scalar to the host.
            # Return both flags together to keep one synchronization per step.
            stopped, refresh = torch.stack((terminal, accepted.any())).tolist()
            if refresh:
                points = torch.where(accepted[:, None, None], candidate, points)
                state = keep_state(state, trial, accepted)
            if stopped:
                break
        return points, state[2], state[3], counts


class ReusedTiedFits(SparseTiedFits):
    """Apply the same reuse to the three-coordinate tied normal equations."""

    def __init__(self, device):
        super().__init__(device)
        self.used = 0
        self.skipped = 0

    @torch.inference_mode()
    def __call__(self, solver, x, initial, axis):
        p = initial.clone()
        p[:, :, axis] = p[:, :, axis].mean(1, keepdim=True)
        other = 1 - axis
        free = p[:, :, other]
        near = (free[:, 0] - free[:, 1]).abs() < 1e-3
        p[:, :, other] = torch.where(near[:, None], free.mean(1, keepdim=True) + self.offset[other], free)
        p = p.clamp(self.negative_limit, self.limit)
        state = solver._linear_state(x, p)
        objective = state[3].abs().square().sum(1)
        initial_objective = objective
        damping = p.new_full((len(p),), .001)
        refresh = True
        for _ in range(STEPS):
            if refresh:
                full = solver._state_jacobian(state)
                jacobian = torch.stack((full[..., axis] + full[..., axis + 2],
                                        full[..., other], full[..., other + 2]), dim=-1)
                hessian, gradient, diagonal = normal_terms(jacobian, state[3])
                self.used += 1
            else:
                self.skipped += 1
            step = torch.linalg.solve(hessian + damping[:, None, None] * torch.diag_embed(diagonal)
                                      + self.regularizer, -gradient)
            tied_step, first, second = step.unbind(-1)
            coordinates = (tied_step, first, tied_step, second) if axis == 0 else (first, tied_step, second, tied_step)
            step = torch.stack(coordinates, dim=-1).reshape_as(p)
            scale = (step.abs() / self.cap).flatten(1).amax(1).clamp_min(1.)
            candidate = (p + step / scale[:, None, None]).clamp(self.negative_limit, self.limit)
            proposal = solver._linear_state(x, candidate)
            rss = proposal[3].abs().square().sum(1)
            keep = rss < objective
            refresh = bool(keep.any())
            if refresh:
                p = torch.where(keep[:, None, None], candidate, p)
                objective = torch.where(keep, rss, objective)
                state = keep_state(state, proposal, keep)
            damping = torch.where(keep, damping / 3, damping * 10).clamp(1e-9, 1e9)
        assert torch.equal(p[:, 0, axis], p[:, 1, axis])
        assert bool((objective <= initial_objective).all())
        return p, objective


def snapshot(solver, fitter):
    return dict(fit_used=solver.used, fit_skipped=solver.skipped,
                tied_used=fitter.used, tied_skipped=fitter.skipped)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--timing-extra", type=int, default=0)
    parser.add_argument("--timing-reference", choices=("paper", "sparse"), default="sparse")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    root = Path(__file__).resolve().parents[2]
    area = root/"results/axis_consistency_fix_20261203"
    identity = area/"model.json"
    manifest = replay.load(root/"results/paper_state_20261127/manifest.json")
    archive = root/"results/ojsp_selected_20261126"
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    env, *heads = replay.frozen_model(identity, root)
    device = env[1].device
    original = ((env[0], ConstantLMSolver(device), *env[2:]), *heads)
    solver, fitter = ReusedNormalSolver(device), ReusedTiedFits(device)
    variant = ((env[0], solver, *env[2:]), *heads)
    probe = inference.reference.reference.probe
    assert probe.tied_fit is tied_fit
    details = {}
    if args.groups:
        tasks = {task["relative_path"]: task for task in manifest["tasks"]}
        for group in args.groups:
            path = archive/group
            task = tasks[group]
            assert replay.digest(path) == task["sha256"]
            start = snapshot(solver, fitter)
            with np.load(path, allow_pickle=False) as raw, np.load(area/"full"/group, allow_pickle=False) as saved:
                waves = raw["signals"]
                assert len(waves) == task["n"]
                for off in range(0, len(waves), 32):
                    rows = slice(off, off+32)
                    x = torch.as_tensor(waves[rows], device=device)
                    ref = inference.context(original[0], *original[1], x)
                    output = finish(ref, original, x)
                    with patch.object(probe, "tied_fit", fitter):
                        test = inference.context(variant[0], *variant[1], x)
                        changed = finish(test, variant, x)
                    for a, b in (*zip(ref, test), *zip(output, changed)):
                        assert (b is None if a is None else torch.equal(a, b)), (group, off)
                    np.testing.assert_array_equal(changed[1].cpu(), saved["position"][rows])
                    np.testing.assert_array_equal(changed[2].cpu(), saved["count"][rows])
            end = snapshot(solver, fitter)
            details[group] = dict(records=len(waves), candidate_intermediates_exact=True, outputs_exact=True,
                                  stats={key: end[key]-start[key] for key in start}, input_sha256=task["sha256"])
            print("VERIFIED", group, len(waves), flush=True)
    else:
        timing = replay.load(area/"full/timing.json")
        path = archive/"detection/mixed.npz"
        assert replay.digest(path) == timing["input_sha256"]
        warmup, n = timing["warmup"], timing["n"]
        with np.load(path, allow_pickle=False) as raw:
            waves = raw["signals"][:warmup+n+args.timing_extra]
        original_tied = SparseTiedFits(device) if args.timing_reference == "sparse" else tied_fit
        samples = []
        for row, wave in enumerate(waves):
            pair, expected = [[], []], None
            for method in (row % 2, 1-row % 2, 1-row % 2, row % 2):
                with patch.object(probe, "tied_fit", fitter if method else original_tied):
                    torch.cuda.synchronize()
                    begin = perf_counter_ns()
                    x = torch.as_tensor(wave[None], device=device)
                    out = tuple(p.cpu().numpy() for p in inference.predict_batch(variant if method else original, x))
                    torch.cuda.synchronize()
                    pair[method].append((perf_counter_ns()-begin)/1e6)
                expected = out if expected is None else expected
                for a, b in zip(expected, out):
                    np.testing.assert_array_equal(a, b, err_msg=f"timing row {row}")
            if row >= warmup:
                samples.append(pair)
            if (row+1) % 16 == 0:
                print("TIMED", row+1, flush=True)
        details = dict(milliseconds=samples, paper=summarize(samples[:n]), all=summarize(samples),
                       records=len(samples), exact_records=len(waves), warmup=warmup, input_sha256=timing["input_sha256"],
                       reference_tied=args.timing_reference)
    result = dict(result=details, totals=snapshot(solver, fitter), model_sha256=replay.digest(identity),
                  source_sha256=replay.digest(Path(__file__)), device_uuid=os.environ["CUDA_VISIBLE_DEVICES"])
    args.out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("COMPLETE", args.out, flush=True)


if __name__ == "__main__":
    main()
