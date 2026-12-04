"""Capture final bank evidence for each fixed batch-one order layout."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import time_terminal_feature_graph_vs_ls as terminal


harness = terminal.proposals.harness
original_evidence = harness.combined.reference.reference.evidence
original_gain = terminal.feature.qr.ORIGINAL_GAIN


class BankEvidenceGraph:
    def __init__(self, solver, device):
        self.solver = solver
        self.graphs = {}
        self.capture = True
        self.replays = 0
        self.rank_fallbacks = 0
        self.layout_fallbacks = 0
        self.scale = torch.tensor([1., 4.], dtype=torch.float64, device=device)
        kind = torch.tensor([0] + [1] * 22 + [2] * 2, device=device)
        self.ancestry = torch.nn.functional.one_hot(kind, num_classes=3).float()[None]

    def group_features(self, x, points):
        k = points.shape[1]
        (atoms, left, amplitude, residual), bad = self.solver.guarded_state(x, points)
        energy = x.abs().square().sum(1).clamp_min(1e-16)
        rss = residual.abs().square().sum(1).clamp_min(1e-16)
        gram = atoms.mH @ atoms
        conditional = original_gain(gram, amplitude)
        gain = (conditional * (128 - k) / rss[:, None]).log1p()
        magnitude = (amplitude.abs() * (128 / rss[:, None]).sqrt()).log1p()
        diagonal = torch.eye(k, device=x.device, dtype=torch.bool)
        coherence = ((gram.abs() / 128) - diagonal.to(rss)).abs().amax((1, 2))
        if k > 1:
            gaps = (points[:, :, None] - points[:, None]) / self.scale
            distance = gaps.square().sum(3).masked_fill(diagonal[None], torch.inf)
            closest = distance.amin((1, 2)).sqrt().log1p()
        else:
            closest = torch.zeros_like(rss)
        relative_rss = (rss / energy).log()
        physical = torch.stack((relative_rss, relative_rss, ((energy - rss).clamp_min(0) * 128 / rss).log1p(),
                                gain.amin(1), gain.amax(1), gain.mean(1),
                                magnitude.amin(1), magnitude.amax(1), magnitude.mean(1), coherence, closest), 1).float()
        leverage = (atoms * left.transpose(1, 2)).sum(2).real.clamp(0., 1.)
        press = (residual / (1 - leverage).clamp_min(1e-4)).abs().square().sum(1)
        loo = (press / energy).clamp_min(1e-16).log()
        auto = [(residual[:, lag:] * residual[:, :-lag].conj()).sum(1).abs() / rss for lag in (1, 2, 4, 8)]
        derived = torch.stack((loo, leverage.amax(1), leverage.std(1), *auto, (energy / 128).log()), 1)
        return torch.cat((physical, derived.float()), 1), bad.any()

    def make_graph(self, layout, inputs):
        device = inputs[0].device
        groups = [(size, torch.tensor([i for i, order in enumerate(layout) if order == size], device=device))
                  for size in sorted(set(layout) - {0})]

        def operation(waveform, sets, orders):
            features = torch.zeros(25, 19, dtype=torch.float32, device=device)
            points = sets[0]
            flags = []
            for size, use in groups:
                x, p = waveform[use // 25], points[use, :size]
                group, failed = self.group_features(x, p)
                features[use] = group
                flags.append(failed)
            features = features[None]
            result = torch.cat((features, features - features[:, :1], self.ancestry,
                                (orders.float() / 10)[..., None]), 2)
            return result, torch.stack(flags).any()

        graph = harness.broadcast.full.IterationGraph(operation, inputs, self.solver.setup)
        # The captured index kernels retain addresses, not Python references.
        graph.group_indices = groups
        return graph

    def __call__(self, solver, waveform, sets, orders):
        if waveform.shape != (1, 128) or orders.shape != (1, 25) or torch.cuda.current_stream() != self.solver.stream:
            self.layout_fallbacks += 1
            return original_evidence(solver, waveform, sets, orders)
        inputs = waveform, sets, orders
        layout = tuple(orders[0].tolist())
        graph = self.graphs.get(layout)
        if graph is None:
            if not self.capture:
                self.layout_fallbacks += 1
                return original_evidence(solver, *inputs)
            graph = self.make_graph(layout, inputs)
            self.graphs[layout] = graph
        graph.load(inputs)
        graph.graph.replay()
        self.replays += 1
        result, failed = graph.status
        if bool(failed):
            self.rank_fallbacks += 1
            return original_evidence(solver, *inputs)
        return result


@torch.inference_mode()
def compare(args):
    replay = harness.replay
    root = Path(__file__).resolve().parents[2]
    archive = root / "results/axis_consistency_fix_20261203"
    identity = archive / "model.json"
    baseline = replay.load(archive / "full/timing.json")
    source = root / "results/ojsp_selected_20261126"
    assert replay.digest(identity) == baseline["model_sha256"]
    assert replay.digest(source / "detection/mixed.npz") == baseline["input_sha256"]
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    env, *heads = replay.frozen_model(identity, root)
    device = env[1].device
    solver = harness.broadcast.SharedWaveSolver(device)
    model = ((env[0], solver, *env[2:]), *heads)
    tied = harness.TiedGraph(device)
    evidence = BankEvidenceGraph(solver, device)
    owner = harness.combined.reference.reference

    def predict(x, fast, compare_features=False):
        checked = []

        def verified(cache, waveform, bank, order):
            actual = evidence(cache, waveform, bank, order)
            expected = original_evidence(cache, waveform, bank, order)
            if not torch.equal(actual, expected):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            checked.append(len(order))
            return actual

        comparison = verified if compare_features else evidence
        context = patch.object(owner, "evidence", comparison) if fast else nullcontext()
        with context:
            result = harness.combined.predict_batch(model, x)
        return tuple(value.cpu().numpy() for value in result), sum(checked)

    warmup, n = baseline["warmup"], baseline["n"]
    with np.load(source / "detection/mixed.npz", allow_pickle=False) as mixed:
        waves = mixed["signals"][:warmup+n+64]
    samples = []
    with patch.object(harness.probe, "tied_fit", tied):
        for wave in waves:
            predict(torch.as_tensor(wave[None], device=device), True)
        solver.capture = tied.capture = evidence.capture = False
        replays_before = evidence.replays
        ranks_before, layouts_before = evidence.rank_fallbacks, evidence.layout_fallbacks
        if args.mode == "groups":
            tasks = {item["relative_path"]: item for item in replay.load(root / "results/paper_state_20261127/manifest.json")["tasks"]}
            result = {}
            for name in harness.quality.SETS:
                path = source / name
                assert replay.digest(path) == tasks[name]["sha256"]
                with np.load(path, allow_pickle=False) as data:
                    indices = np.linspace(0, len(data["signals"]) - 1, 24, dtype=int)
                    records = data["signals"][indices]
                features = 0
                for i, wave in zip(indices, records):
                    x = torch.as_tensor(wave[None], device=device)
                    expected, _ = predict(x, False)
                    actual, checked = predict(x, True, compare_features=True)
                    harness.exact(expected, actual, f"{name} record {i}")
                    features += checked
                result[name] = dict(records=len(records), admitted_feature_checks=features,
                                    input_sha256=replay.digest(path), indices=indices.tolist())
                print("EXACT", name, features, flush=True)
        else:
            for i, wave in enumerate(waves[warmup:]):
                times, expected = [[], []], None
                first = i % 2
                for arm in (first, 1-first, 1-first, first):
                    torch.cuda.synchronize()
                    start = perf_counter_ns()
                    actual, _ = predict(torch.as_tensor(wave[None], device=device), arm)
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
    report = dict(result=result, evidence_graphs=len(evidence.graphs), replays=evidence.replays-replays_before,
                  rank_fallbacks=evidence.rank_fallbacks-ranks_before,
                  layout_fallbacks=evidence.layout_fallbacks-layouts_before,
                  input_sha256=baseline["input_sha256"], model_sha256=replay.digest(identity),
                  runner_sha256=replay.digest(Path(__file__)), device=os.environ["CUDA_VISIBLE_DEVICES"])
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("groups", "timing"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with patch.object(harness, "main", lambda: compare(args)):
        terminal.main()


if __name__ == "__main__":
    main()
