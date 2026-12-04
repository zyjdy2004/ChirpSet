"""Capture a full LM iteration with guarded QR and persistent graph buffers."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import check_graph_lm_step as partial


class IterationGraph(partial.TrialGraph):
    def __init__(self, operation, tensors, setup):
        self.inputs = tuple(torch.empty_like(t) for t in tensors)
        self.load(tensors)
        current = torch.cuda.current_stream()
        setup.wait_stream(current)
        with torch.cuda.stream(setup):
            operation(*self.inputs)
        current.wait_stream(setup)
        self.load(tensors)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.status = operation(*self.inputs)


class IterationSolver(partial.GraphSolver):
    """Keep trial and accepted state on the device across successive replays."""

    def __init__(self, device):
        super().__init__(device)
        self.setup = torch.cuda.Stream(device=device)
        self.rank_fallbacks = 0
        self.identities = {k: torch.eye(k, device=device, dtype=torch.complex128) for k in range(1, 11)}

    def guarded_state(self, x, p):
        atoms = self.atoms(p)
        q, r = torch.linalg.qr(atoms, mode="reduced")
        diagonal = r.diagonal(dim1=-2, dim2=-1).abs()
        safe = diagonal.amin(1) > 1e-5*diagonal.amax(1)
        # Protect provisional arithmetic for a deficient row. The caller
        # discards this trajectory and replays it with the original QR/SVD.
        r = torch.where(safe[:, None, None], r, self.identities[p.shape[1]])
        triangular = r.transpose(-2, -1).contiguous().transpose(-2, -1)
        rhs = q.transpose(-2, -1).contiguous().conj()
        inverse = torch.linalg.solve_triangular(triangular, rhs, upper=True).contiguous()
        amplitude = (inverse @ x[..., None])[..., 0]
        residual = x-(atoms @ amplitude[..., None])[..., 0]
        return (atoms, inverse, amplitude, residual), ~safe

    def iterate(self, x, points, damping, *state):
        candidate, delta, objective, info = self.trial(points, damping, *state)
        trial, bad_rank = self.guarded_state(x, candidate)
        accepted = trial[3].abs().square().sum(1) < objective
        next_points = torch.where(accepted[:, None, None], candidate, points)
        next_state = partial.control.keep_state(state, trial, accepted)
        next_damping = torch.where(accepted, (damping/3).clamp_min(1e-9), (damping*10).clamp_max(1e9))
        stopped = ((delta.abs().flatten(1).amax(1)<1e-7) | (next_damping>=1e9)).all()
        points.copy_(next_points)
        damping.copy_(next_damping)
        for old, new in zip(state, next_state):
            old.copy_(new)
        return torch.stack((stopped, (info!=0).any(), bad_rank.any()))

    def eager(self, x, initial, iterations):
        return partial.control.ConstantLMSolver.fit(self, x, initial, iterations)

    def fit(self, x, initial, iterations=30):
        key = (len(x), initial.shape[1])
        if (len(x)>12 or iterations<=0 or x.dtype!=torch.complex128 or initial.dtype!=torch.float64
                or not x.is_contiguous() or not initial.is_contiguous()
                or torch.cuda.current_stream()!=self.stream or (not self.capture and key not in self.graphs)):
            self.eager_steps += 1
            return self.eager(x, initial, iterations)
        state = self._linear_state(x, initial)
        damping = initial.new_full((len(initial),), 1e-3)
        inputs = (x, initial, damping, *state)
        if any(t.is_conj() or t.is_neg() or not t.is_contiguous() for t in inputs):
            self.eager_steps += 1
            return self.eager(x, initial, iterations)
        graph = self.graphs.get(key)
        if graph is None:
            torch.cuda.synchronize()
            start = perf_counter_ns()
            graph = IterationGraph(self.iterate, inputs, self.setup)
            torch.cuda.synchronize()
            self.capture_ms.append((perf_counter_ns()-start)*1e-6)
            self.graphs[key] = graph
        graph.load(inputs)
        for step in range(iterations):
            graph.graph.replay()
            stop, failed_solve, failed_rank = graph.status.tolist()
            self.graph_steps += 1
            if failed_solve or failed_rank:
                self.failed += int(failed_solve)
                self.rank_fallbacks += int(failed_rank)
                return self.eager(x, initial, iterations)
            if stop:
                break
        _, points, _, _, _, amplitude, residual = graph.inputs
        # Result tensors outlive the mutable workspace for the next fit.
        counts = torch.full((len(x),), step+1, device=x.device, dtype=torch.int64)
        return points.clone(), amplitude.clone(), residual.clone(), counts


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--extra", type=int, default=0)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    eager = partial.control.ConstantLMSolver(device)
    newer = IterationSolver(device)
    if args.smoke:
        torch.manual_seed(20261204)
        for n, k in ((1, 1), (1, 2), (3, 2), (4, 2), (1, 10), (12, 2)):
            x = torch.randn(n, 128, device=device, dtype=torch.complex128)
            p = torch.rand(n, k, 2, device=device, dtype=torch.float64)*60-30
            for _ in range(3):
                for a, b in zip(eager.fit(x, p, 6), newer.fit(x, p, 6)):
                    assert torch.equal(a, b), (n, k, (a-b).abs().max().item())
                p = p+.03
        assert newer.graph_steps > 0 and newer.failed == 0
        initial = torch.zeros(1, 2, 2, device=device, dtype=torch.float64)
        x = torch.zeros(1, 128, device=device, dtype=torch.complex128)
        for a, b in zip(eager.fit(x, initial, 6), newer.fit(x, initial, 6)):
            assert torch.equal(a, b)
        assert newer.rank_fallbacks == 1
        receipt = dict(graph_steps=newer.graph_steps, rank_fallbacks=newer.rank_fallbacks, graphs=len(newer.graphs))
        args.out.write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
        print("SMOKE_OK", receipt, flush=True)
        return

    replay, inference = partial.control.replay, partial.control.inference
    root = Path(__file__).resolve().parents[2]
    area = root/"results/axis_consistency_fix_20261203"
    identity = area/"model.json"
    prior = replay.load(area/"full/timing.json")
    source = root/"results/ojsp_selected_20261126/detection/mixed.npz"
    assert replay.digest(source) == prior["input_sha256"]
    env, *heads = replay.frozen_model(identity, root)
    older = partial.GraphSolver(device)
    models = [((env[0], solver, *env[2:]), *heads) for solver in (older, newer)]
    warmup, n = prior["warmup"], prior["n"]
    with np.load(source, allow_pickle=False) as data:
        waves = data["signals"][:warmup+n+args.extra]
    capture_bytes = []
    for i, solver in enumerate((older, newer)):
        memory = torch.cuda.memory_allocated()
        for x in torch.as_tensor(waves[:warmup], device=device).split(1):
            inference.predict_batch(models[i], x)
        solver.capture = False
        capture_bytes.append(torch.cuda.memory_allocated()-memory)
        print("CAPTURED", i, len(solver.graphs), sum(solver.capture_ms), capture_bytes[-1], flush=True)
    samples = []
    for i, wave in enumerate(waves):
        ms, expected = [[], []], None
        for method in (i%2, 1-i%2, 1-i%2, i%2):
            torch.cuda.synchronize()
            start = perf_counter_ns()
            x = torch.as_tensor(wave[None], device=device)
            out = tuple(t.cpu().numpy() for t in inference.predict_batch(models[method], x))
            torch.cuda.synchronize()
            ms[method].append((perf_counter_ns()-start)*1e-6)
            expected = out if expected is None else expected
            for a, b in zip(expected, out):
                np.testing.assert_array_equal(a, b, err_msg=f"record {i} arm {method}")
        if i >= warmup:
            samples.append(ms)
        if (i+1)%16 == 0:
            print("TIMED", i+1, flush=True)
    assert len(samples) == n+args.extra and newer.graph_steps > 0 and newer.failed == 0
    receipt = dict(gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"], model_sha256=replay.digest(identity),
                   source_sha256=replay.digest(Path(__file__)), input_sha256=prior["input_sha256"],
                   prior_source_sha256=replay.digest(Path(partial.__file__)),
                   allocated_bytes=capture_bytes, capture_ms=[solver.capture_ms for solver in (older, newer)],
                   graph_steps=[older.graph_steps, newer.graph_steps], eager_fits=[older.eager_steps, newer.eager_steps],
                   failed_solves=[older.failed, newer.failed], rank_fallbacks=newer.rank_fallbacks,
                   records=len(samples), warmup=warmup, exact_records=len(waves),
                   milliseconds=samples, paper=partial.control.summarize(samples[:n]), all=partial.control.summarize(samples))
    args.out.write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
    print("COMPLETE", receipt["all"], flush=True)


if __name__ == "__main__":
    main()
