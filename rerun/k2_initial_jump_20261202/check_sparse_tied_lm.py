"""Test sparse shared-coordinate LM maps against the frozen tied fits."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import diagnose_tied_pair_refinement as tied
from rerun.k2_initial_jump_20261202 import frozen_inference_reuse as inference
from rerun.k2_initial_jump_20261202 import replay_frozen_paper as replay
from rerun.k2_initial_jump_20261202.check_frozen_solver_constants import ConstantLMSolver
from rerun.k2_initial_jump_20261202.qualify_frozen_inference_reuse import finish


class SparseTiedFits:
    """Use the three nonzero constraint columns directly, without dense maps."""

    def __init__(self, device):
        self.limit = torch.tensor([32., 64.], dtype=torch.float64, device=device)
        self.negative_limit = -self.limit
        self.cap = torch.tensor([1., 4.], dtype=torch.float64, device=device)
        self.regularizer = torch.eye(3, dtype=torch.float64, device=device) * 1e-12
        self.offset = (self.limit.new_tensor([-.25, .25]), self.limit.new_tensor([-1., 1.]))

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
        for _ in range(tied.STEPS):
            full = solver._state_jacobian(state)
            jacobian = torch.stack((full[..., axis] + full[..., axis + 2], full[..., other],
                                    full[..., other + 2]), dim=-1)
            hessian = (jacobian.mH @ jacobian).real
            gradient = (jacobian.conj() * state[3][..., None]).sum(1).real
            diagonal = hessian.diagonal(dim1=1, dim2=2).clamp_min(1e-12)
            step = torch.linalg.solve(hessian + damping[:, None, None] * torch.diag_embed(diagonal)
                                      + self.regularizer, -gradient)
            tied_step, first, second = step.unbind(-1)
            if axis == 0:
                coordinates = (tied_step, first, tied_step, second)
            else:
                coordinates = (first, tied_step, second, tied_step)
            step = torch.stack(coordinates, dim=-1).reshape_as(p)
            scale = (step.abs() / self.cap).flatten(1).amax(1).clamp_min(1.)
            candidate = (p + step / scale[:, None, None]).clamp(self.negative_limit, self.limit)
            proposal = solver._linear_state(x, candidate)
            rss = proposal[3].abs().square().sum(1)
            keep = rss < objective
            p = torch.where(keep[:, None, None], candidate, p)
            objective = torch.where(keep, rss, objective)
            state = tuple(torch.where(keep.reshape((len(p),) + (1,) * (before.ndim - 1)), after, before)
                          for before, after in zip(state, proposal))
            damping = torch.where(keep, damping / 3, damping * 10).clamp(1e-9, 1e9)
        assert torch.equal(p[:, 0, axis], p[:, 1, axis])
        assert bool((objective <= initial_objective).all())
        return p, objective


def summarize(samples):
    a, b = np.asarray(samples).mean(axis=-1).T
    draws = np.random.default_rng(20261203).integers(0, len(a), (5000, len(a)))
    saved = a - b
    tail = np.quantile(b[draws], .95, axis=1) - np.quantile(a[draws], .95, axis=1)
    return dict(median=[float(np.median(x)) for x in (a, b)], p95=[float(np.quantile(x, .95)) for x in (a, b)],
                paired_median_saved=float(np.median(saved)),
                paired_median_saved_ci95=np.quantile(np.median(saved[draws], axis=1), [.025, .975]).tolist(),
                p95_change_ci95=np.quantile(tail, [.025, .975]).tolist(), faster_records=int((saved > 0).sum()))


@torch.inference_mode()
def run_timing(model, variant, signal, warmup):
    out = []
    device = model[0][1].device
    for i, wave in enumerate(signal):
        samples, reference = [[], []], None
        reversal = i % 2
        for method in (reversal, 1 - reversal, 1 - reversal, reversal):
            with patch.object(inference.reference.probe, "tied_fit", variant if method else tied_original):
                torch.cuda.synchronize()
                start = perf_counter_ns()
                x = torch.as_tensor(wave[None], dtype=torch.complex128, device=device)
                result = tuple(v.cpu().numpy() for v in inference.predict_batch(model, x))
                torch.cuda.synchronize()
                samples[method].append((perf_counter_ns() - start) / 1e6)
            if reference is None:
                reference = result
            for expected, observed in zip(reference, result):
                np.testing.assert_array_equal(expected, observed, err_msg=f"record {i}")
        if i >= warmup:
            out.append(samples)
        if (i + 1) % 16 == 0:
            print("TIMED", i + 1, flush=True)
    return out


tied_original = tied.tied_fit


@torch.inference_mode()
def check_group(model, variant, waves):
    env, readers, _, _ = model
    device = env[1].device
    n = 0
    for lo in range(0, len(waves), 32):
        x = torch.as_tensor(waves[lo:lo + 32], dtype=torch.complex128, device=device)
        original = inference.context(env, *readers, x)
        with patch.object(inference.reference.probe, "tied_fit", variant):
            test = inference.context(env, *readers, x)
        for expected, observed in zip(original, test):
            if expected is None:
                assert observed is None
            else:
                assert torch.equal(expected, observed), (lo, expected.shape, (expected - observed).abs().max().item())
        for expected, observed in zip(finish(original, model, x), finish(test, model, x)):
            assert torch.equal(expected, observed), lo
        n += len(original[2])
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--groups", nargs="+")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    archive = root / "results/axis_consistency_fix_20261203"
    manifest = replay.load(root / "results/paper_state_20261127/manifest.json")
    source = root / "results/ojsp_selected_20261126"
    identity = archive / "model.json"
    published = replay.load(archive / "full/timing.json")
    assert replay.digest(identity) == published["model_sha256"]
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    env, *heads = replay.frozen_model(identity, root)
    solver = ConstantLMSolver(env[1].device)
    model = ((env[0], solver, *env[2:]), *heads)
    variant = SparseTiedFits(solver.device)
    assert inference.reference.probe.tied_fit is tied_original
    if args.groups:
        tasks = {task["relative_path"]: task for task in manifest["tasks"]}
        result = {}
        for name in args.groups:
            path = source / name
            task = tasks[name]
            assert replay.digest(path) == task["sha256"]
            with np.load(path, allow_pickle=False) as dataset:
                assert len(dataset["signals"]) == task["n"]
                n = check_group(model, variant, dataset["signals"])
            result[name] = dict(records=task["n"], admitted=n, candidate_intermediates_exact=True,
                                input_sha256=task["sha256"], outputs_exact=True)
            print("VERIFIED", name, n, flush=True)
    else:
        path = source / "detection/mixed.npz"
        assert replay.digest(path) == published["input_sha256"]
        warmup, n = published["warmup"], published["n"]
        with np.load(path, allow_pickle=False) as dataset:
            waves = dataset["signals"][:warmup + n + 64]
        samples = run_timing(model, variant, waves, warmup)
        assert len(samples) == n + 64
        result = dict(milliseconds=samples, paper=summarize(samples[:n]), next=summarize(samples[n:]),
                      combined=summarize(samples), exact_records=len(waves), paper_n=n,
                      input_sha256=published["input_sha256"], warmup=warmup)
    path = Path(__file__)
    report = dict(result=result, model_sha256=published["model_sha256"], runner_sha256=replay.digest(path),
                  solver_sha256=replay.digest(path.with_name("check_frozen_solver_constants.py")),
                  original_sha256=replay.digest(Path(tied.__file__)), gpu=torch.cuda.get_device_name(),
                  device_uuid=os.environ["CUDA_VISIBLE_DEVICES"])
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("COMPLETE", args.out, flush=True)


if __name__ == "__main__":
    main()
