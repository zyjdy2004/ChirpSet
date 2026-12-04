"""Reuse accepted LM atoms for path features on the frozen graph inference path."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import check_proposal_cuda_graph as proposal


harness = proposal.harness
combined = harness.combined


class TerminalAtomsSolver(harness.broadcast.SharedWaveSolver):
    """Expose the accepted atoms to the immediate terminal feature calculation."""

    def __init__(self, device):
        super().__init__(device)
        self.reuse = False
        self.validate = False
        self._workspace = None
        self._used_eager = False
        self.operations = 0
        self.rows = 0

    def eager(self, x, initial, iterations):
        self._used_eager = True
        return super().eager(x, initial, iterations)

    def fit(self, x, initial, iterations=30):
        self._workspace = None
        if not self.reuse:
            return super().fit(x, initial, iterations)
        self._used_eager = False
        before = self.shared_steps
        result = super().fit(x, initial, iterations)
        if not self._used_eager:
            graphs = self.shared_graphs if self.shared_steps > before else self.graphs
            key = (len(x), initial.shape[1])
            self._workspace = (result[0], graphs[key].inputs[3])
        return result

    def atoms(self, points):
        workspace = self._workspace
        if workspace is not None and points is workspace[0]:
            # complete_path consumes the feature matrix before its next solve
            # can overwrite the accepted state, on the same inference stream.
            self._workspace = None
            self.operations += 1
            self.rows += len(points)
            atoms = workspace[1]
            if self.validate:
                assert torch.equal(atoms, super().atoms(points))
            return atoms
        return super().atoms(points)

    def end_path(self):
        self._workspace = None
        self.reuse = False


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
    solver = TerminalAtomsSolver(device)
    model = ((env[0], solver, *env[2:]), *heads)
    tied = harness.TiedGraph(device)
    proposals = proposal.ProposalGraphs(env[0], solver)
    path = combined.complete_path

    def reuse_path(network, same_solver, waveform, cutoff):
        assert same_solver is solver
        solver.reuse = True
        try:
            return path(network, solver, waveform, cutoff)
        finally:
            solver.end_path()

    def predict(arm, x, context=False):
        with patch.object(combined, "complete_path", reuse_path if arm else path):
            if context:
                env, readers, _, _ = model
                result = combined.context(env, *readers, x)
            else:
                result = combined.predict_batch(model, x)
        return tuple(v.cpu().numpy() if v is not None else np.empty(0) for v in result)

    warmup, n = benchmark["warmup"], benchmark["n"]
    with np.load(mixed, allow_pickle=False) as m:
        waves = m["signals"][:warmup + n + 64]
    with patch.object(harness.probe, "tied_fit", tied):
        with patch.object(env[0], "forward", proposals.proposal), patch.object(env[0], "raw_field", proposals.field):
            solver.validate = True
            for i, wave in enumerate(waves[:warmup]):
                x = torch.as_tensor(wave[None], device=device)
                harness.exact(predict(0, x, True), predict(1, x, True), f"warmup {i}")
            assert len(proposals.graphs) == 11
            solver.capture = tied.capture = proposals.capture = False
            solver.validate = args.mode == "groups"
            baseline_reuse = solver.operations, solver.rows
            if args.mode == "groups":
                tasks = {a["relative_path"]: a for a in replay.load(root / "results/paper_state_20261127/manifest.json")["tasks"]}
                result = {}
                for tag in harness.quality.SETS:
                    input_path = source / tag
                    assert replay.digest(input_path) == tasks[tag]["sha256"]
                    with np.load(input_path, allow_pickle=False) as m:
                        ids = np.linspace(0, len(m["signals"]) - 1, 24, dtype=int)
                        selected = m["signals"][ids]
                    before = solver.operations
                    for i, wave in zip(ids, selected):
                        x = torch.as_tensor(wave[None], device=device)
                        for context in (False, True):
                            harness.exact(predict(0, x, context), predict(1, x, context), f"{tag}:{i}")
                    result[tag] = dict(records=len(ids), indices=ids.tolist(), input_sha256=replay.digest(input_path),
                                       reuses=solver.operations - before)
                    print("EXACT", tag, flush=True)
            else:
                samples = []
                for i, wave in enumerate(waves[warmup:]):
                    first = i % 2
                    times, expected = [[], []], None
                    for arm in (first, 1 - first, 1 - first, first):
                        torch.cuda.synchronize()
                        clock = perf_counter_ns()
                        out = predict(arm, torch.as_tensor(wave[None], device=device))
                        torch.cuda.synchronize()
                        times[arm].append((perf_counter_ns() - clock) / 1e6)
                        if expected is None:
                            expected = out
                        else:
                            harness.exact(expected, out, f"timing {i}")
                    samples.append(times)
                    if (i + 1) % 12 == 0:
                        print("TIMED", i + 1, flush=True)
                summary = harness.deferred.sparse.summarize
                result = dict(milliseconds=samples, paper=summary(samples[:n]), expanded=summary(samples))
    assert solver.operations > baseline_reuse[0] and solver.rows > baseline_reuse[1]
    record = dict(result=result, operations=solver.operations - baseline_reuse[0], rows=solver.rows - baseline_reuse[1],
                  model_sha256=benchmark["model_sha256"], timing_input_sha256=benchmark["input_sha256"],
                  runner_sha256=replay.digest(Path(__file__)), device_uuid=os.environ["CUDA_VISIBLE_DEVICES"],
                  proposal_fallbacks=proposals.fallbacks, solver_fallbacks=solver.eager_steps)
    args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
