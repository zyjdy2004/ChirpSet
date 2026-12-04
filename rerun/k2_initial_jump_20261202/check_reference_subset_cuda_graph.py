"""Replay fixed-size reference-subset selection with the frozen evidence and weights."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import check_final_evidence_cuda_graph as bank


harness = bank.harness
reference = harness.combined.reference
subset = reference.subset
original_reference = reference.reference_output


class ReferenceSubsetGraph:
    def __init__(self, solver, reader, subset_reader, subset_norm, device):
        self.solver, self.reader = solver, reader
        self.subset_reader, self.subset_norm = subset_reader, subset_norm
        self.capture = True
        self.graphs = {}
        self.replays = self.rank_fallbacks = self.layout_fallbacks = self.skip_subset = 0
        self.scale = torch.tensor([1., 4.], device=device, dtype=torch.float64)
        self.choices = {key: torch.as_tensor(value, device=device) for key, value in subset.CHOICES.items()}
        self.rows = torch.zeros(1, dtype=torch.long, device=device)
        self.orders = torch.arange(1, subset.LIMIT + 1, device=device)[None]

    def physical(self, solver, x, points, amplitude, residual, before, *unused):
        rss = residual.abs().square().sum(1).clamp_min(1e-16)
        energy = x.abs().square().sum(1).clamp_min(1e-16)
        k = points.shape[1]
        atoms = solver.atoms(points)
        gram = atoms.mH @ atoms
        conditional = bank.original_gain(gram, amplitude)
        gain = (conditional * (128 - k) / rss[:, None]).log1p()
        magnitude = (amplitude.abs() * (128 / rss[:, None]).sqrt()).log1p()
        diagonal = torch.eye(k, device=x.device, dtype=torch.bool)
        coherence = ((gram.abs() / 128) - diagonal.to(rss)).abs().amax((1, 2))
        if k > 1:
            delta = (points[:, :, None] - points[:, None]) / self.scale
            distance = delta.square().sum(3).masked_fill(diagonal[None], torch.inf)
            closest = distance.amin((1, 2)).sqrt().log1p()
        else:
            closest = torch.zeros_like(rss)
        relative = (rss / energy).log()
        return torch.stack((relative, relative, ((energy - rss).clamp_min(0) * 128 / rss).log1p(),
                            gain.amin(1), gain.amax(1), gain.mean(1), magnitude.amin(1), magnitude.amax(1),
                            magnitude.mean(1), coherence, closest), 1).float()

    def kernel(self, initial_order, x, packed, fields, tp, strict, utility, chosen, size):
        store, costs, evidence = [], [], []
        failed = []

        def safe(x, points):
            state, bad = self.solver.guarded_state(x, points)
            failed.append(bad.any())
            return state

        per_order = torch.stack([utility.masked_fill(self.reader.orders[None] != k, -torch.inf).amax(1)
                                 for k in range(1, 11)], dim=1)
        rows = self.rows
        value = utility[rows, chosen]
        pre = torch.cat((fields[rows, chosen], tp[rows, chosen].softmax(1), strict[rows, chosen, None].sigmoid(),
                         per_order - value[:, None], value[:, None], size[:, None] / 10), dim=1)
        position = packed[rows, chosen]
        points = position[:, :initial_order]
        guard = SimpleNamespace(_linear_state=safe, atoms=self.solver.atoms)
        for order in range(1, initial_order + 1):
            coordinates, cost, feature = subset.fitted_subset(guard, x, points, order, True)
            store.append(torch.nn.functional.pad(coordinates, (0, 0, 0, 10 - order)))
            costs.append(cost)
            evidence.append(feature)
        for _ in range(initial_order, subset.LIMIT):
            store.append(position.new_zeros(position.shape))
            costs.append(x.real.new_ones(1))
            evidence.append(fields.new_zeros(1, 16))
        candidates, cost, features = (torch.stack(values, 1) for values in (store, costs, evidence))
        power = x.abs().square()
        before = torch.cat((power.sum(1, keepdim=True), cost[:, :-1]), 1)
        step = ((before / cost).clamp_min(1e-16).log()).float()
        global_context = torch.cat((pre, power.mean(1, keepdim=True).log().float()), 1)
        relative_order = (self.orders - size[:, None]).float() / subset.LIMIT
        context = torch.cat((features, features - features[:, initial_order-1:initial_order], step[..., None],
                             relative_order[..., None], global_context[:, None].expand(-1, subset.LIMIT, -1)), 2)
        predictions = self.subset_reader(reference.transition.study.normalized(context, self.subset_norm))
        scores, proposal_order = subset.utility(predictions, size).max(1)
        chosen_size = torch.where(scores > 0, proposal_order + 1, size)
        take = chosen_size < size
        position = torch.where(take[:, None, None], candidates[rows, chosen_size - 1], position)
        return position, chosen_size, torch.stack(failed).any()

    def __call__(self, solver, reader, subset_reader, norm, x, active, coordinates, fields, prediction):
        fallback_args = (solver, reader, subset_reader, norm, x, active, coordinates, fields, prediction)
        if x.shape != (1, 128) or active.shape != (1,) or torch.cuda.current_stream() != self.solver.stream:
            self.layout_fallbacks += 1
            return original_reference(*fallback_args)
        chosen = prediction[2].argmax(1)
        size = reader.orders[chosen]
        initial_order = int(size[0])
        if not 2 <= initial_order <= subset.LIMIT:
            self.skip_subset += 1
            return coordinates[self.rows, chosen], size
        inputs = x, coordinates, fields, *prediction, chosen, size
        graph = self.graphs.get(initial_order)
        if graph is None:
            if not self.capture:
                self.layout_fallbacks += 1
                return original_reference(*fallback_args)

            def operation(*tensors):
                return self.kernel(initial_order, *tensors)

            with patch.object(subset, "CHOICES", self.choices), patch.object(subset.path, "evidence", self.physical):
                graph = harness.broadcast.full.IterationGraph(operation, inputs, self.solver.setup)
            self.graphs[initial_order] = graph
        graph.load(inputs)
        graph.graph.replay()
        self.replays += 1
        position, count, failed = graph.status
        if bool(failed):
            self.rank_fallbacks += 1
            return original_reference(*fallback_args)
        return position, count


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
    final = bank.BankEvidenceGraph(solver, device)
    variant = ReferenceSubsetGraph(solver, env[2], heads[0][0], heads[0][1], device)

    def predict(wave, method):
        implementation = variant if method else original_reference
        with patch.object(reference, "reference_output", implementation):
            result = harness.combined.predict_batch(model, torch.as_tensor(wave[None], device=device))
        return tuple(t.cpu().numpy() for t in result)

    n, warmup = benchmark["n"], benchmark["warmup"]
    with np.load(source / "detection/mixed.npz", allow_pickle=False) as arrays:
        waves = arrays["signals"][:warmup+n+64]
    with ExitStack() as patches:
        patches.enter_context(patch.object(harness.probe, "tied_fit", tied))
        patches.enter_context(patch.object(reference.reference, "evidence", final))
        for wave in waves:
            predict(wave, True)
        solver.capture = tied.capture = final.capture = variant.capture = False
        initial_replays = variant.replays
        initial_ranks = variant.rank_fallbacks
        initial_layouts = variant.layout_fallbacks
        initial_skipped = variant.skip_subset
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
                        harness.exact(expected, actual, f"record {i} arm {arm}")
                samples.append(times)
                if (i+1) % 16 == 0:
                    print("TIMED", i+1, flush=True)
            summarize = harness.deferred.sparse.summarize
            result = dict(milliseconds=samples, paper=summarize(samples[:n]), expanded=summarize(samples))
        else:
            tasks = {row["relative_path"]:row for row in replay.load(root / "results/paper_state_20261127/manifest.json")["tasks"]}
            result = {}
            for name in harness.quality.SETS:
                file = source / name
                assert replay.digest(file) == tasks[name]["sha256"]
                with np.load(file, allow_pickle=False) as arrays:
                    indices = np.linspace(0,len(arrays["signals"])-1,24,dtype=int)
                    inputs = arrays["signals"][indices]
                for i, wave in zip(indices, inputs):
                    harness.exact(predict(wave, False), predict(wave, True), f"{name}:{i}")
                result[name] = dict(records=len(inputs), indices=indices.tolist(), input_sha256=replay.digest(file))
                print("EXACT", name, flush=True)
    report = dict(result=result, reference_graphs=len(variant.graphs), replays=variant.replays-initial_replays,
                  rank_fallbacks=variant.rank_fallbacks-initial_ranks,
                  layout_fallbacks=variant.layout_fallbacks-initial_layouts,
                  skip_subset=variant.skip_subset-initial_skipped, model_sha256=benchmark["model_sha256"],
                  input_sha256=benchmark["input_sha256"], runner_sha256=replay.digest(Path(__file__)),
                  final_bank_sha256=replay.digest(Path(bank.__file__)), device=os.environ["CUDA_VISIBLE_DEVICES"])
    args.out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("timing", "groups"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with patch.object(harness, "main", lambda: compare(args)):
        bank.terminal.main()


if __name__ == "__main__":
    main()
