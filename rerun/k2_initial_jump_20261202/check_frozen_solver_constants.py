"""Screen reuse of coordinate-independent LM tensors against the frozen solver."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import frozen_inference_reuse as inference
from rerun.k2_initial_jump_20261202 import replay_frozen_paper as replay
from rerun.k2_initial_jump_20261202.check_layout_rank_qr import LayoutRankQR
from rerun.k2_initial_jump_20261202.axis_consistency_readout import predict_batch as frozen


class ConstantLMSolver(LayoutRankQR):
    """Precompute constant tensors, preserving the QR and update arithmetic."""

    def __init__(self, device):
        super().__init__(device=device)
        self.lower = torch.tensor([-32., -64.], device=device)
        self.upper = -self.lower
        self.caps = torch.tensor([1., 4.], device=device)
        self.factors = torch.stack((2j * torch.pi * self.t, 1j * torch.pi * self.t.square()), -1)
        self.regularizers = {k: torch.eye(2 * k, device=device, dtype=torch.float64)[None] * 1e-12
                             for k in range(1, 11)}

    def _state_jacobian(self, state):
        atoms, inverse, amplitude, residual = state
        derivative = (atoms[..., None] * self.factors[None, :, None, :]).flatten(2)
        projected = derivative - atoms @ (inverse @ derivative)
        jacobian = -projected * amplitude.repeat_interleave(2, dim=-1)[:, None, :]
        conjugate = (derivative.conj() * residual[..., None]).sum(1)
        jacobian -= inverse.mH.repeat_interleave(2, dim=-1) * conjugate[:, None, :]
        return jacobian

    def fit(self, x, initial, iterations=30):
        points = initial.clone()
        counts = torch.zeros(len(x), device=x.device, dtype=torch.int64)
        regularizer = self.regularizers[initial.shape[1]]
        damping = torch.full((len(x),), 1e-3, device=x.device, dtype=torch.float64)
        state = self._linear_state(x, points)
        for _ in range(iterations):
            residual = state[3]
            jacobian = self._state_jacobian(state)
            objective = residual.abs().square().sum(1)
            hessian = (jacobian.mH @ jacobian).real
            gradient = (jacobian.conj() * residual[..., None]).sum(1).real
            diagonal = hessian.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)
            system = hessian + damping[:, None, None] * torch.diag_embed(diagonal) + regularizer
            delta = torch.linalg.solve(system, -gradient).reshape_as(points)
            scale = torch.maximum((delta.abs() / self.caps).flatten(1).amax(1), torch.ones_like(objective))
            delta = delta / scale[:, None, None]
            candidate = (points + delta).maximum(self.lower).minimum(self.upper)
            trial = self._linear_state(x, candidate)
            accepted = trial[3].abs().square().sum(1) < objective
            points = torch.where(accepted[:, None, None], candidate, points)
            state = tuple(torch.where(accepted.reshape((len(accepted),) + (1,) * (old.ndim - 1)), new, old)
                          for old, new in zip(state, trial))
            damping = torch.where(accepted, (damping / 3).clamp_min(1e-9), (damping * 10).clamp_max(1e9))
            counts += 1
            if bool(((delta.abs().flatten(1).amax(1) < 1e-7) | (damping >= 1e9)).all()):
                break
        return points, state[2], state[3], counts


METHODS = ("frozen", "reuse", "reuse_constants")


def summarize(samples):
    mean = np.asarray(samples, dtype=float).mean(2)
    draws = np.random.default_rng(20261203).integers(0, len(mean), (5000, len(mean)))
    result = {}
    for compared, reference in ((1, 0), (2, 1)):
        ref, test = mean[:, reference], mean[:, compared]
        saved = ref - test
        tail = np.quantile(test[draws], .95, axis=1) - np.quantile(ref[draws], .95, axis=1)
        result[f"{METHODS[compared]}_vs_{METHODS[reference]}"] = dict(
            reference_median=float(np.median(ref)), comparison_median=float(np.median(test)),
            reference_p95=float(np.quantile(ref, .95)), comparison_p95=float(np.quantile(test, .95)),
            paired_median_saved=float(np.median(saved)),
            paired_median_saved_ci95=np.quantile(np.median(saved[draws], axis=1), [.025, .975]).tolist(),
            p95_difference_ci95=np.quantile(tail, [.025, .975]).tolist(),
            faster=int((saved > 0).sum()))
    return result


@torch.inference_mode()
def time_records(model, variant, waves, warmup):
    run = replay.frozen.run
    device = model[0][1].device
    samples = []
    for i, wave in enumerate(waves):
        rotation = i % len(METHODS)
        sequence = tuple(range(rotation, len(METHODS))) + tuple(range(rotation))
        measurements = [[] for _ in METHODS]
        reference = None
        for method in sequence + sequence[::-1]:
            torch.cuda.synchronize()
            start = perf_counter_ns()
            x = torch.as_tensor(wave[None], dtype=torch.complex128, device=device)
            if method == 0:
                output = frozen(run, model, x)
            else:
                output = inference.predict_batch(model if method == 1 else variant, x)
            cpu = tuple(value.cpu().numpy() for value in output)
            torch.cuda.synchronize()
            measurements[method].append((perf_counter_ns() - start) / 1e6)
            if reference is None:
                reference = cpu
            for expected, actual in zip(reference, cpu):
                np.testing.assert_array_equal(expected, actual, err_msg=f"record {i}, arm {method}")
        if i >= warmup:
            samples.append(measurements)
        if (i + 1) % 12 == 0:
            print("TIMED", i + 1, flush=True)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    archive = root / "results/axis_consistency_fix_20261203"
    identity = archive / "model.json"
    benchmark = replay.load(archive / "full/timing.json")
    path = root / "results/ojsp_selected_20261126/detection/mixed.npz"
    assert replay.digest(path) == benchmark["input_sha256"]
    assert replay.digest(identity) == benchmark["model_sha256"]
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = replay.frozen_model(identity, root)
    env, *heads = model
    assert type(env[1]) is LayoutRankQR
    variant = ((env[0], ConstantLMSolver(env[1].device), *env[2:]), *heads)
    with np.load(path, allow_pickle=False) as data:
        warmup = benchmark["warmup"]
        n = benchmark["n"]
        waves = data["signals"][:warmup + n + 64]
    samples = time_records(model, variant, waves, warmup)
    assert len(samples) == n + 64
    report = dict(methods=METHODS, milliseconds=samples, warmup=warmup, paper_n=n, extra_n=64,
                  paper=summarize(samples[:n]), next_records=summarize(samples[n:]),
                  combined=summarize(samples), identical_outputs=len(waves),
                  model_sha256=benchmark["model_sha256"], input_sha256=benchmark["input_sha256"],
                  optimized_sha256=replay.digest(Path(inference.__file__)),
                  runner_sha256=replay.digest(Path(__file__)), gpu=torch.cuda.get_device_name(),
                  device_uuid=os.environ["CUDA_VISIBLE_DEVICES"])
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("TIMING_COMPLETE", args.out, flush=True)


if __name__ == "__main__":
    main()
