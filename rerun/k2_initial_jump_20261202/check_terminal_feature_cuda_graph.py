"""Capture terminal and multistart path features using accepted QR state."""

import json
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import torch

from rerun.k2_initial_jump_20261202 import check_qr_terminal_gain as qr


atoms, low = qr.atoms, qr.low
original_terminal = low.PATH.evidence
original_multistart = low.common_features


def compact_gain(gram, amplitude, dual):
    diag = (dual.real.square() + dual.imag.square()).sum(-1)
    valid = torch.isfinite(diag).all(1) & (diag > 0).all(1)
    valid &= diag.amax(1) <= gram.diagonal(dim1=-2, dim2=-1).real.amax(1).reciprocal() * 1e8
    denom = torch.where(valid[:, None], diag, torch.ones_like(diag))
    return torch.where(valid[:, None], amplitude.abs().square() / denom, 0.)


def geometry_statistics(matrix, dual, p, amp, r, scale):
    k = p.shape[1]
    rss = r.abs().square().sum(1).clamp_min(1e-16)
    gram = matrix.mH @ matrix
    conditional = compact_gain(gram, amp, dual)
    gain = (conditional * (128 - k) / rss[:, None]).log1p()
    diagonal = torch.eye(k, device=p.device, dtype=torch.bool)
    coherence = ((gram.abs() / 128) - diagonal.to(rss)).abs().amax((1, 2))
    if k > 1:
        delta = (p[:, :, None] - p[:, None]) / scale
        closest = delta.square().sum(3).masked_fill(diagonal[None], torch.inf).amin((1, 2)).sqrt().log1p()
    else:
        closest = torch.zeros_like(rss)
    return rss, gain.amin(1), gain.amax(1), gain.mean(1), closest, coherence


def terminal_kernel(matrix, dual, scale, x, p, amp, r, before, first, confidence, path_confidence, family):
    rss, gain_min, gain_max, gain_mean, closest, coherence = geometry_statistics(matrix, dual, p, amp, r, scale)
    raw = x.abs().square().sum(1).clamp_min(1e-16)
    previous = before.abs().square().sum(1).clamp_min(1e-16)
    magnitude = (amp.abs() * (128 / rss[:, None]).sqrt()).log1p()
    return torch.stack((
        (rss / raw).log(), (rss / previous).log(), ((previous - rss).clamp_min(0) * 128 / rss).log1p(),
        gain_min, gain_max, gain_mean, magnitude.amin(1), magnitude.amax(1), magnitude.mean(1),
        coherence, closest, first, confidence, path_confidence, torch.full_like(rss, p.shape[1] / 10), family,
    ), 1).float()


def multistart_kernel(matrix, dual, scale, p, amp, residual):
    return geometry_statistics(matrix, dual, p, amp, residual, scale)


class TerminalFeatureSolver(qr.TerminalDualSolver):
    def __init__(self, device):
        super().__init__(device)
        self.use_feature_graphs = False
        self.feature_graphs = {}
        self.feature_replays = {}
        self.feature_fallbacks = 0
        self.feature_capture_ms = []
        self.scale = torch.tensor([1., 4.], dtype=torch.float64, device=device)

    def compute_features(self, name, kernel, points, args, fallback):
        if (not self.use_feature_graphs or self._workspace is None
                or points is not self._workspace[0] or self._pending is None):
            if self.use_feature_graphs:
                self.feature_fallbacks += 1
            return fallback()
        if torch.cuda.current_stream() != self.stream:
            self.feature_fallbacks += 1
            return fallback()
        tensors = (self._workspace[1], self._pending, self.scale, *args)
        key = (name, tuple((t.shape, t.stride(), t.dtype) for t in tensors))
        graph = self.feature_graphs.get(key)
        if graph is None and not self.capture:
            self.feature_fallbacks += 1
            return fallback()
        # The accepted state is consumed only by this terminal feature call.
        self._workspace = self._pending = self._ready = None
        self.operations += 1
        self.rows += len(points)
        self.dual_calls += 1
        self.dual_rows += len(points)
        if graph is None:
            start = perf_counter_ns()
            graph = atoms.harness.broadcast.full.IterationGraph(kernel, tensors, self.setup)
            torch.cuda.synchronize()
            self.feature_graphs[key] = graph
            self.feature_capture_ms.append((perf_counter_ns() - start) / 1e6)
        graph.load(tensors)
        graph.graph.replay()
        self.feature_replays[name] = self.feature_replays.get(name, 0) + 1
        return graph.status


def main():
    models = []
    complete_path = atoms.combined.complete_path

    def factory(device):
        solver = TerminalFeatureSolver(device)
        models.append(solver)
        return solver

    def path(network, solver, x, cutoff):
        solver.use_feature_graphs = solver.reuse
        solver.use_dual = solver.reuse = True
        try:
            return complete_path(network, solver, x, cutoff)
        finally:
            solver.use_feature_graphs = solver.use_dual = False
            solver.end_path()

    def conditional(gram, amplitude):
        return models[-1].conditional_gain(gram, amplitude)

    def terminal(solver, x, p, amp, r, before, first, confidence, path_confidence, family):
        args = (x, p, amp, r, before, first, confidence, path_confidence, family)
        if not isinstance(solver, TerminalFeatureSolver):
            return original_terminal(solver, *args)
        return solver.compute_features("terminal", terminal_kernel, p, args,
                                       lambda: original_terminal(solver, *args))

    def multistart(p, amp, residual, solver):
        return solver.compute_features("multistart", multistart_kernel, p, (p, amp, residual),
                                       lambda: original_multistart(p, amp, residual, solver))

    with patch.object(atoms, "TerminalAtomsSolver", factory):
        with patch.object(atoms.combined, "complete_path", path), patch.object(low.PATH, "evidence", terminal):
            with patch.object(low, "CONDITIONAL_GAIN", conditional), patch.object(qr.COMPONENT, "conditional_gain", conditional):
                with patch.object(low, "common_features", multistart):
                    atoms.main()
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    report = json.loads(out.read_text(encoding="utf-8"))
    solver, = models
    assert solver.feature_replays and len(solver.feature_graphs) == 12
    report.update(feature_replays=solver.feature_replays, feature_fallbacks=solver.feature_fallbacks,
                  feature_graphs=len(solver.feature_graphs), feature_capture_ms=solver.feature_capture_ms,
                  feature_runner_sha256=atoms.harness.replay.digest(Path(__file__)))
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
