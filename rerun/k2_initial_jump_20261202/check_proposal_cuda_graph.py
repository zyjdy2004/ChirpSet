"""Measure CUDA Graph capture of the frozen coherent proposal network."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import check_tied_fit_cuda_graph as harness


class ProposalGraphs:
    """Keep shape-specific graphs scoped to one frozen model and inference stream."""

    def __init__(self, network, solver):
        self.forward = network.forward
        self.raw_field = network.raw_field
        self.stream = solver.stream
        self.setup = solver.setup
        self.graphs = {}
        self.capture = True
        self.launches = 0
        self.fallbacks = 0
        self.capture_ms = []

    def replay(self, name, operation, tensors):
        supported = (torch.cuda.current_stream() == self.stream
                     and all(len(t) == 1 and t.is_contiguous() and not t.is_neg()
                             and not t.is_conj() for t in tensors))
        if not supported:
            self.fallbacks += 1
            return operation(*tensors)
        key = (name, tuple((t.shape, t.dtype) for t in tensors))
        graph = self.graphs.get(key)
        if graph is None:
            if not self.capture:
                self.fallbacks += 1
                return operation(*tensors)
            start = perf_counter_ns()
            graph = harness.broadcast.full.IterationGraph(operation, tensors, self.setup)
            torch.cuda.synchronize()
            self.graphs[key] = graph
            self.capture_ms.append((perf_counter_ns() - start) / 1e6)
        graph.load(tensors)
        graph.graph.replay()
        self.launches += 1
        # Each shape is replayed at most once per record. Its consumers run
        # on the same stream before the next record can overwrite the buffers.
        return graph.status

    def proposal(self, *tensors):
        return self.replay("forward", self.forward, tensors)

    def field(self, observation):
        return self.replay("raw", self.raw_field, (observation,))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("timing", "groups"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    replay = harness.replay
    root = Path(__file__).resolve().parents[2]
    identity = root / "results/axis_consistency_fix_20261203/model.json"
    benchmark = replay.load(identity.parent / "full/timing.json")
    source = root / "results/ojsp_selected_20261126"
    mixed = source / "detection/mixed.npz"
    assert replay.digest(identity) == benchmark["model_sha256"]
    assert replay.digest(mixed) == benchmark["input_sha256"]
    env, *heads = replay.frozen_model(identity, root)
    device = env[1].device
    solver = harness.broadcast.SharedWaveSolver(device)
    tied = harness.TiedGraph(device)
    network = env[0]
    model = ((network, solver, *env[2:]), *heads)
    proposals = ProposalGraphs(network, solver)

    def predict(optimized, signals, context=False):
        entry = harness.combined

        def output():
            if not context:
                return entry.predict_batch(model, signals)
            common, readers, _, _ = model
            return entry.context(common, *readers, signals)

        if optimized:
            with patch.object(network, "forward", proposals.proposal):
                with patch.object(network, "raw_field", proposals.field):
                    result = output()
        else:
            result = output()
        # Copy to host before another replay can reuse any static buffers.
        return tuple(v.cpu().numpy() if v is not None else np.empty(0) for v in result)

    warmup, n = benchmark["warmup"], benchmark["n"]
    with np.load(mixed, allow_pickle=False) as data:
        waves = data["signals"][:warmup + n + 64]
    with patch.object(harness.probe, "tied_fit", tied):
        for i, wave in enumerate(waves[:warmup]):
            signal = torch.as_tensor(wave[None], device=device)
            harness.exact(predict(False, signal, True), predict(True, signal, True), f"warmup {i}")
        solver.capture = tied.capture = proposals.capture = False
        assert len(proposals.graphs) == 11, len(proposals.graphs)
        if args.mode == "groups":
            manifest = replay.load(root / "results/paper_state_20261127/manifest.json")
            tasks = {item["relative_path"]: item for item in manifest["tasks"]}
            result = {}
            for tag in harness.quality.SETS:
                path = source / tag
                assert replay.digest(path) == tasks[tag]["sha256"]
                with np.load(path, allow_pickle=False) as data:
                    ids = np.linspace(0, len(data["signals"]) - 1, 24, dtype=int)
                    observations = data["signals"][ids]
                before = proposals.launches
                for i, wave in zip(ids, observations):
                    signal = torch.as_tensor(wave[None], device=device)
                    for context in (False, True):
                        harness.exact(predict(False, signal, context), predict(True, signal, context),
                                      f"{tag} {i} context={context}")
                result[tag] = dict(records=len(ids), indices=ids.tolist(), input_sha256=tasks[tag]["sha256"],
                                   replays=proposals.launches - before)
                print("EXACT", tag, flush=True)
        else:
            samples = []
            for i, wave in enumerate(waves[warmup:]):
                times, reference = [[], []], None
                first = i % 2
                for arm in (first, 1 - first, 1 - first, first):
                    torch.cuda.synchronize()
                    start = perf_counter_ns()
                    output = predict(arm, torch.as_tensor(wave[None], device=device))
                    torch.cuda.synchronize()
                    times[arm].append((perf_counter_ns() - start) / 1e6)
                    if reference is None:
                        reference = output
                    else:
                        harness.exact(reference, output, f"timing record {i}")
                samples.append(times)
                if (i + 1) % 12 == 0:
                    print("TIMED", i + 1, flush=True)
            summarize = harness.deferred.sparse.summarize
            result = dict(samples_ms=samples, paper=summarize(samples[:n]), expanded=summarize(samples),
                          exact_records=len(samples))
    report = dict(result=result, replays=proposals.launches, fallbacks=proposals.fallbacks,
                  captured_proposal_graphs=len(proposals.graphs), capture_ms=proposals.capture_ms,
                  model_sha256=benchmark["model_sha256"], timing_input_sha256=benchmark["input_sha256"],
                  runner_sha256=replay.digest(Path(__file__)), gpu=torch.cuda.get_device_name(),
                  device_uuid=os.environ["CUDA_VISIBLE_DEVICES"])
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
