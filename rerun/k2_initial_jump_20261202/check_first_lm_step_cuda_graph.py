"""Fuse the initial QR state and first LM step in the frozen batch-one path."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import check_reference_subset_cuda_graph as subset


harness = subset.harness
terminal = subset.bank.terminal.feature


class InitialStepSolver(terminal.TerminalFeatureSolver):
    def __init__(self, device):
        super().__init__(device)
        self.start_enabled = True
        self.start_graphs = {}
        self.start_replays = self.start_fallbacks = 0
        self.start_capture_ms = []

    def start(self, graph):
        def operation():
            x, points, damping, *workspace = graph.inputs
            state, invalid = self.guarded_state(x, points)
            for dst, src in zip(workspace, state):
                dst.copy_(src)
            damping.fill_(1e-3)
            status = self.iterate(*graph.inputs)
            return torch.cat((status, invalid.any().reshape(1)))

        current = torch.cuda.current_stream()
        self.setup.wait_stream(current)
        with torch.cuda.stream(self.setup):
            operation()
        current.wait_stream(self.setup)
        initial = torch.cuda.CUDAGraph()
        with torch.cuda.graph(initial):
            status = operation()
        return initial, status

    def fit(self, x, initial, iterations=30):
        shared = 1 < len(x) <= 12 and x.stride() == (0, 1)
        if (not self.start_enabled or iterations <= 0 or not 1 <= len(x) <= 12
                or not (shared or x.is_contiguous()) or not initial.is_contiguous()
                or x.dtype != torch.complex128 or initial.dtype != torch.float64
                or x.is_conj() or x.is_neg() or initial.is_conj() or initial.is_neg()
                or torch.cuda.current_stream() != self.stream):
            return super().fit(x, initial, iterations)
        self._workspace = self._pending = self._ready = None
        self._used_eager = False
        shape = (len(x), initial.shape[1])
        key = (*shape, shared)
        first = self.start_graphs.get(key)
        if first is None and not self.capture:
            return super().fit(x, initial, iterations)
        registry = self.shared_graphs if shared else self.graphs
        graph = registry.get(shape)
        if first is None:
            start = perf_counter_ns()
            if graph is None:
                state = self._linear_state(x, initial)
                damping = initial.new_full((len(x),), 1e-3)
                tensors = (x, initial, damping, *state)
                cls = harness.broadcast.BroadcastGraph if shared else harness.broadcast.full.IterationGraph
                graph = cls(self.iterate, tensors, self.setup)
                registry[shape] = graph
            first = self.start(graph)
            self.start_graphs[key] = first
            torch.cuda.synchronize()
            self.start_capture_ms.append((perf_counter_ns() - start) / 1e6)

        workspace_x, points, _, atoms, inverse, amplitude, residual = graph.inputs
        if shared:
            workspace_x[:1].copy_(x[:1])
        else:
            workspace_x.copy_(x)
        points.copy_(initial)
        first_graph, first_status = first
        first_graph.replay()
        self.start_replays += 1
        stop, failed_solve, failed_rank, invalid_initial = first_status.tolist()
        if invalid_initial:
            self.start_fallbacks += 1
            return super().fit(x, initial, iterations)
        step = 1
        while step < iterations and not (stop or failed_solve or failed_rank):
            graph.graph.replay()
            stop, failed_solve, failed_rank = graph.status.tolist()
            step += 1
        self.graph_steps += step
        if shared:
            self.shared_steps += step
        if failed_solve or failed_rank:
            self.start_fallbacks += 1
            self.failed += int(failed_solve)
            self.rank_fallbacks += int(failed_rank)
            return self.eager(x, initial, iterations)
        result = points.clone()
        if self.reuse:
            self._workspace = (result, atoms)
            self._pending = inverse if self.use_dual else None
        counts = torch.full((len(x),), step, dtype=torch.int64, device=x.device)
        return result, amplitude.clone(), residual.clone(), counts


@torch.inference_mode()
def compare(args):
    root = Path(__file__).resolve().parents[2]
    replay = harness.replay
    identity = root / "results/axis_consistency_fix_20261203/model.json"
    benchmark = replay.load(identity.parent / "full/timing.json")
    source = root / "results/ojsp_selected_20261126"
    assert replay.digest(identity) == benchmark["model_sha256"]
    assert replay.digest(source / "detection/mixed.npz") == benchmark["input_sha256"]
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    env, *heads = replay.frozen_model(identity, root)
    device = env[1].device
    solver = harness.broadcast.SharedWaveSolver(device)
    model = ((env[0], solver, *env[2:]), *heads)
    tied = harness.TiedGraph(device)
    bank = subset.bank.BankEvidenceGraph(solver, device)
    readout = subset.ReferenceSubsetGraph(solver, env[2], heads[0][0], heads[0][1], device)

    def predict(wave, fast):
        solver.start_enabled = fast
        result = harness.combined.predict_batch(model, torch.as_tensor(wave[None], device=device))
        return tuple(t.cpu().numpy() for t in result)

    n, warmup = benchmark["n"], benchmark["warmup"]
    with np.load(source / "detection/mixed.npz", allow_pickle=False) as arrays:
        waves = arrays["signals"][:warmup+n+64]
    with ExitStack() as patches:
        patches.enter_context(patch.object(harness.probe, "tied_fit", tied))
        patches.enter_context(patch.object(subset.reference.reference, "evidence", bank))
        patches.enter_context(patch.object(subset.reference, "reference_output", readout))
        for wave in waves:
            predict(wave, True)
        solver.capture = tied.capture = bank.capture = readout.capture = False
        prior_replays, prior_fallbacks = solver.start_replays, solver.start_fallbacks
        if args.mode == "timing":
            samples = []
            for i, wave in enumerate(waves[warmup:]):
                times, expected = [[], []], None
                first = i % 2
                for arm in (first, 1-first, 1-first, first):
                    torch.cuda.synchronize()
                    start = perf_counter_ns()
                    actual = predict(wave, arm)
                    torch.cuda.synchronize()
                    times[arm].append((perf_counter_ns() - start) / 1e6)
                    if expected is None:
                        expected = actual
                    else:
                        harness.exact(expected, actual, f"record {i}, arm {arm}")
                samples.append(times)
                if (i+1) % 16 == 0:
                    print("TIMED", i+1, flush=True)
            summarize = harness.deferred.sparse.summarize
            result = dict(milliseconds=samples, paper=summarize(samples[:n]), expanded=summarize(samples))
        else:
            tasks = {row["relative_path"]: row for row in replay.load(root / "results/paper_state_20261127/manifest.json")["tasks"]}
            result = {}
            for name in harness.quality.SETS:
                path = source / name
                assert replay.digest(path) == tasks[name]["sha256"]
                with np.load(path, allow_pickle=False) as arrays:
                    indices = np.linspace(0, len(arrays["signals"])-1, 24, dtype=int)
                    group = arrays["signals"][indices]
                for i, wave in zip(indices, group):
                    harness.exact(predict(wave, False), predict(wave, True), f"{name}:{i}")
                result[name] = dict(records=len(group), indices=indices.tolist(), input_sha256=replay.digest(path))
                print("EXACT", name, flush=True)
    report = dict(result=result, start_graphs=len(solver.start_graphs), start_replays=solver.start_replays-prior_replays,
                  start_fallbacks=solver.start_fallbacks-prior_fallbacks, start_capture_ms=solver.start_capture_ms,
                  input_sha256=benchmark["input_sha256"], model_sha256=benchmark["model_sha256"],
                  runner_sha256=replay.digest(Path(__file__)), device=os.environ["CUDA_VISIBLE_DEVICES"])
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("timing", "groups"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with patch.object(terminal, "TerminalFeatureSolver", InitialStepSolver):
        with patch.object(harness, "main", lambda: compare(args)):
            subset.bank.terminal.main()


if __name__ == "__main__":
    main()
