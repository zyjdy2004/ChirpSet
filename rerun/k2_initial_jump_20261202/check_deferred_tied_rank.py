"""Check original tied-fit outputs after deferring rank and solve checks."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import check_sparse_tied_lm as sparse


paper_tied_fit = sparse.tied_original


class DeferredTiedFits(sparse.SparseTiedFits):
    """Keep full-rank arithmetic and replay the checked fit after any failure."""

    def __init__(self, device):
        super().__init__(device)
        self.safe_triangular = torch.eye(2, dtype=torch.complex128, device=device)
        self.calls = 0
        self.replays = 0

    def full_rank_state(self, solver, x, coordinates):
        atoms = solver.atoms(coordinates)
        q, r = torch.linalg.qr(atoms, mode="reduced")
        diagonal = r.diagonal(dim1=-2, dim2=-1).abs()
        safe = diagonal.amin(1) > 1e-5 * diagonal.amax(1)
        # A deficient row is provisional. Use a nonsingular triangular matrix
        # so that it cannot contaminate later batched operations before replay.
        r = torch.where(safe[:, None, None], r, self.safe_triangular)
        triangular = r.transpose(-2, -1).contiguous().transpose(-2, -1)
        rhs = q.transpose(-2, -1).contiguous().conj()
        inverse = torch.linalg.solve_triangular(triangular, rhs, upper=True).contiguous()
        amplitude = (inverse @ x[..., None])[..., 0]
        residual = x - (atoms @ amplitude[..., None])[..., 0]
        return (atoms, inverse, amplitude, residual), ~safe

    @torch.inference_mode()
    def __call__(self, solver, x, initial, axis):
        self.calls += 1
        points = initial.clone()
        points[:, :, axis] = points[:, :, axis].mean(1, keepdim=True)
        other = 1 - axis
        free = points[:, :, other]
        near = (free[:, 0] - free[:, 1]).abs() < 1e-3
        points[:, :, other] = torch.where(near[:, None], free.mean(1, keepdim=True) + self.offset[other], free)
        points = points.clamp(self.negative_limit, self.limit)
        state, rank_failed = self.full_rank_state(solver, x, points)
        objective = state[3].abs().square().sum(1)
        initial_objective = objective
        failures = [rank_failed]
        damping = points.new_full((len(points),), .001)
        for _ in range(sparse.tied.STEPS):
            full = solver._state_jacobian(state)
            jacobian = torch.stack((full[..., axis] + full[..., axis + 2], full[..., other],
                                    full[..., other + 2]), dim=-1)
            hessian = (jacobian.mH @ jacobian).real
            gradient = (jacobian.conj() * state[3][..., None]).sum(1).real
            diagonal = hessian.diagonal(dim1=1, dim2=2).clamp_min(1e-12)
            system = hessian + damping[:, None, None] * torch.diag_embed(diagonal) + self.regularizer
            step, info = torch.linalg.solve_ex(system, -gradient, check_errors=False)
            solve_failed = info != 0
            tied_step, first, second = torch.where(solve_failed[:, None], 0., step).unbind(-1)
            coordinates = (tied_step, first, tied_step, second) if axis == 0 else (first, tied_step, second, tied_step)
            step = torch.stack(coordinates, dim=-1).reshape_as(points)
            scale = (step.abs() / self.cap).flatten(1).amax(1).clamp_min(1.)
            candidate = (points + step / scale[:, None, None]).clamp(self.negative_limit, self.limit)
            proposal, rank_failed = self.full_rank_state(solver, x, candidate)
            failures.append(rank_failed | solve_failed)
            rss = proposal[3].abs().square().sum(1)
            keep = rss < objective
            points = torch.where(keep[:, None, None], candidate, points)
            objective = torch.where(keep, rss, objective)
            state = tuple(torch.where(keep.reshape((len(points),) + (1,) * (before.ndim - 1)), after, before)
                          for before, after in zip(state, proposal))
            damping = torch.where(keep, damping / 3, damping * 10).clamp(1e-9, 1e9)
        failures.append((objective > initial_objective) | ~torch.isfinite(objective)
                        | (points[:, 0, axis] != points[:, 1, axis]))
        if bool(torch.stack(failures).any()):
            self.replays += 1
            return paper_tied_fit(solver, x, initial, axis)
        return points, objective


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--timing-reference", choices=("paper", "sparse"), default="paper")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    replay = sparse.replay
    root = Path(__file__).resolve().parents[2]
    archive = root / "results/axis_consistency_fix_20261203"
    identity = archive / "model.json"
    published = replay.load(archive / "full/timing.json")
    assert replay.digest(identity) == published["model_sha256"]
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    env, *heads = replay.frozen_model(identity, root)
    solver = sparse.ConstantLMSolver(env[1].device)
    model = ((env[0], solver, *env[2:]), *heads)
    variant = DeferredTiedFits(solver.device)
    source = root / "results/ojsp_selected_20261126"
    if args.groups:
        tasks = {task["relative_path"]: task for task in
                 replay.load(root / "results/paper_state_20261127/manifest.json")["tasks"]}
        result = {}
        for name in args.groups:
            path = source / name
            task = tasks[name]
            assert replay.digest(path) == task["sha256"]
            previous_calls, previous_replays = variant.calls, variant.replays
            with np.load(path, allow_pickle=False) as data:
                assert len(data["signals"]) == task["n"]
                admitted = sparse.check_group(model, variant, data["signals"])
            result[name] = dict(records=task["n"], admitted=admitted, outputs_exact=True,
                                calls=variant.calls - previous_calls, replays=variant.replays - previous_replays,
                                input_sha256=task["sha256"])
            print("VERIFIED", name, result[name], flush=True)
    else:
        path = source / "detection/mixed.npz"
        assert replay.digest(path) == published["input_sha256"]
        warmup, n = published["warmup"], published["n"]
        with np.load(path, allow_pickle=False) as data:
            waves = data["signals"][:warmup + n + 64]
        # Supply the comparison fit to the existing timing harness without
        # changing the paper fit reached by the variant's rank fallback.
        reference = paper_tied_fit
        if args.timing_reference == "sparse":
            reference = sparse.SparseTiedFits(solver.device)
        with patch.object(sparse, "tied_original", reference):
            samples = sparse.run_timing(model, variant, waves, warmup)
        assert len(samples) == n + 64
        result = dict(milliseconds=samples, paper=sparse.summarize(samples[:n]),
                      combined=sparse.summarize(samples), exact_records=len(waves),
                      reference=args.timing_reference, input_sha256=published["input_sha256"],
                      warmup=warmup)
    report = dict(result=result, calls=variant.calls, replays=variant.replays,
                  model_sha256=published["model_sha256"], runner_sha256=replay.digest(Path(__file__)),
                  reference_sha256=replay.digest(Path(sparse.__file__)),
                  gpu=torch.cuda.get_device_name(), device_uuid=os.environ["CUDA_VISIBLE_DEVICES"])
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("COMPLETE", args.out, flush=True)


if __name__ == "__main__":
    main()
