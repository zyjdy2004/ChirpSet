"""Replay the frozen LM trial as a CUDA graph while retaining the original QR."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import check_rejected_lm_reuse as control


class TrialGraph:
    def __init__(self, operation, tensors):
        self.inputs = tuple(torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device=x.device)
                            for x in tensors)
        self.load(tensors)
        # Initialize library handles on a non-capturing stream.
        current = torch.cuda.current_stream()
        setup = torch.cuda.Stream()
        setup.wait_stream(current)
        with torch.cuda.stream(setup):
            operation(*self.inputs)
        current.wait_stream(setup)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.result = operation(*self.inputs)
        self.graph = graph

    def load(self, tensors):
        for buffer, tensor in zip(self.inputs, tensors):
            buffer.copy_(tensor)

    def __call__(self, tensors):
        self.load(tensors)
        self.graph.replay()
        return self.result


class GraphSolver(control.ConstantLMSolver):
    """Cache fixed-shape trial kernels for serial, batch-one inference."""

    def __init__(self, device):
        super().__init__(device)
        self.graphs = {}
        self.capture = True
        self.stream = torch.cuda.current_stream()
        self.graph_steps = self.eager_steps = self.failed = 0
        self.capture_ms = []

    def trial(self, points, damping, atoms, inverse, amplitude, residual):
        objective = residual.abs().square().sum(1)
        state = (atoms, inverse, amplitude, residual)
        hessian, gradient, diagonal = control.normal_terms(self._state_jacobian(state), residual)
        system = hessian + damping[:, None, None] * torch.diag_embed(diagonal) + self.regularizers[points.shape[1]]
        step, info = torch.linalg.solve_ex(system, -gradient, check_errors=False)
        delta = step.masked_fill((info != 0)[:, None], 0.).reshape_as(points)
        scale = torch.maximum((delta.abs() / self.caps).flatten(1).amax(1), torch.ones_like(objective))
        delta = delta / scale[:, None, None]
        candidate = (points + delta).maximum(self.lower).minimum(self.upper)
        return candidate, delta, objective, info

    def fit(self, x, initial, iterations=30):
        points = initial.clone()
        counts = torch.zeros(len(x), device=x.device, dtype=torch.int64)
        damping = torch.full((len(x),), 1e-3, device=x.device, dtype=torch.float64)
        state = self._linear_state(x, points)
        # Shape and stride are fixed over a fit on this entry; other streams or
        # conjugate storage take the ordinary implementation.
        tensors = (points, damping, *state)
        if len(x) > 12 or torch.cuda.current_stream() != self.stream or any(t.is_conj() for t in tensors):
            self.eager_steps += 1
            return super().fit(x, initial, iterations)
        key = tuple((t.shape, t.stride(), t.dtype) for t in tensors)
        graph = self.graphs.get(key)
        if graph is None and self.capture:
            torch.cuda.synchronize()
            start = perf_counter_ns()
            graph = TrialGraph(self.trial, tensors)
            torch.cuda.synchronize()
            self.capture_ms.append((perf_counter_ns()-start)/1e6)
            self.graphs[key] = graph
        if graph is None:
            self.eager_steps += 1
            return super().fit(x, initial, iterations)
        for _ in range(iterations):
            candidate, delta, objective, info = graph((points, damping, *state))
            trial = self._linear_state(x, candidate)
            accepted = trial[3].abs().square().sum(1) < objective
            points = torch.where(accepted[:, None, None], candidate, points)
            state = control.keep_state(state, trial, accepted)
            damping = torch.where(accepted, (damping / 3).clamp_min(1e-9), (damping * 10).clamp_max(1e9))
            counts += 1
            self.graph_steps += 1
            done = ((delta.abs().flatten(1).amax(1) < 1e-7) | (damping >= 1e9)).all()
            stop, fail = torch.stack((done, (info != 0).any())).tolist()
            if fail:
                self.failed += 1
                return super().fit(x, initial, iterations)
            if stop:
                break
        return points, state[2], state[3], counts


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extra", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    eager, graph = control.ConstantLMSolver(device), GraphSolver(device)
    if args.smoke:
        torch.manual_seed(20261204)
        for n, k in ((1, 1), (1, 2), (1, 10), (4, 2), (12, 2), (4, 3)):
            x = torch.randn(n, 128, device=device, dtype=torch.complex128)
            p = torch.rand(n, k, 2, device=device, dtype=torch.float64)*40-20
            for a, b in zip(eager.fit(x, p, 6), graph.fit(x, p, 6)):
                assert torch.equal(a, b), (n, k)
        assert graph.graph_steps > 0
        args.out.write_text(json.dumps(dict(graph_steps=graph.graph_steps, captured=len(graph.graphs),
                                            gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"]), indent=2)+"\n")
        print("SMOKE_OK",graph.graph_steps,len(graph.graphs),flush=True)
        return
    replay = control.replay
    root = Path(__file__).resolve().parents[2]
    area = root/"results/axis_consistency_fix_20261203"
    identity = area/"model.json"
    paper = replay.load(area/"full/timing.json")
    source = root/"results/ojsp_selected_20261126/detection/mixed.npz"
    assert replay.digest(source) == paper["input_sha256"]
    env, *heads = replay.frozen_model(identity, root)
    models = [((env[0], solver, *env[2:]), *heads) for solver in (eager, graph)]
    warmup, n = paper["warmup"], paper["n"]
    with np.load(source, allow_pickle=False) as data:
        waves = data["signals"][:warmup+n+args.extra]
    outputs = []
    memory = torch.cuda.memory_allocated()
    cold = []
    for x in torch.as_tensor(waves[:warmup], device=device).split(1):
        torch.cuda.synchronize()
        start = perf_counter_ns()
        result = control.inference.predict_batch(models[1], x)
        torch.cuda.synchronize()
        cold.append((perf_counter_ns()-start)/1e6)
        outputs.append(tuple(v.cpu().numpy() for v in result))
    graph.capture = False
    graph_bytes = torch.cuda.memory_allocated()-memory
    print("CAPTURED", len(graph.graphs), graph_bytes, round(sum(graph.capture_ms), 2), flush=True)
    samples = []
    for i, wave in enumerate(waves):
        ms, expected = [[], []], outputs[i] if i < warmup else None
        for method in (i % 2, 1-i % 2, 1-i % 2, i % 2):
            torch.cuda.synchronize()
            start = perf_counter_ns()
            x = torch.as_tensor(wave[None], device=device)
            values = tuple(v.cpu().numpy() for v in control.inference.predict_batch(models[method], x))
            torch.cuda.synchronize()
            ms[method].append((perf_counter_ns()-start)*1e-6)
            expected = values if expected is None else expected
            for a, b in zip(expected, values):
                np.testing.assert_array_equal(a, b, err_msg=f"record {i} arm {method}")
        if i >= warmup:
            samples.append(ms)
        if (i+1) % 16 == 0:
            print("TIMED", i+1, flush=True)
    assert len(samples) == n+args.extra
    assert graph.graph_steps > 0 and graph.failed == 0
    receipt = dict(gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"], model_sha256=replay.digest(identity),
                   source_sha256=replay.digest(Path(__file__)), input_sha256=paper["input_sha256"],
                   captured_graphs=len(graph.graphs), cold_ms=cold, capture_ms=graph.capture_ms,
                   graph_memory_allocated_delta=graph_bytes, graph_steps=graph.graph_steps,
                   eager_fit_fallbacks=graph.eager_steps, failed_solves=graph.failed,
                   records=len(samples), warmup=warmup, exact_records=len(waves),
                   milliseconds=samples, paper=control.summarize(samples[:n]), all=control.summarize(samples))
    args.out.write_text(json.dumps(receipt,indent=2)+"\n", encoding="utf-8")
    print("COMPLETE",receipt["all"],flush=True)


if __name__ == "__main__":
    main()
