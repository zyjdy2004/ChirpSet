"""Test whether accepted QR dual vectors can replace terminal Gram solves."""

import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from rerun.k2_initial_jump_20261202 import check_shared_low_order_evidence as low
from rerun.k2_initial_jump_20261202 import check_terminal_atom_reuse as atoms


COMPONENT = low.PATH.base.control.whole.component
ORIGINAL_GAIN = COMPONENT.conditional_gain


class TerminalDualSolver(atoms.TerminalAtomsSolver):
    def __init__(self, device):
        super().__init__(device)
        self.use_dual = False
        self._pending = None
        self._ready = None
        self.dual_calls = 0
        self.dual_rows = 0
        self.maximum_relative_gain_error = 0.

    def fit(self, x, initial, iterations=30):
        self._pending = self._ready = None
        shared = self.shared_steps
        out = super().fit(x, initial, iterations)
        if self.use_dual and self._workspace is not None:
            groups = self.shared_graphs if self.shared_steps > shared else self.graphs
            self._pending = groups[(len(x), initial.shape[1])].inputs[4]
        return out

    def atoms(self, points):
        if self._workspace is not None and points is self._workspace[0]:
            self._ready = self._pending
            self._pending = None
        return super().atoms(points)

    def conditional_gain(self, gram, amplitude):
        dual, self._ready = self._ready, None
        if dual is None:
            return ORIGINAL_GAIN(gram, amplitude)
        # Each squared row norm of R^{-1}Q^H equals a diagonal element
        # of (A^H A)^{-1} on the full-rank graph path.
        diag = (dual.real.square() + dual.imag.square()).sum(-1)
        valid = torch.isfinite(diag).all(1) & (diag > 0).all(1)
        valid &= diag.amax(1) <= gram.diagonal(dim1=-2, dim2=-1).real.amax(1).reciprocal() * 1e8
        denom = torch.where(valid[:, None], diag, torch.ones_like(diag))
        self.dual_calls += 1
        self.dual_rows += len(diag)
        gain = torch.where(valid[:, None], amplitude.abs().square() / denom, 0.)
        if self.validate:
            expected = ORIGINAL_GAIN(gram, amplitude)
            error = ((gain - expected).abs() / expected.abs().clamp_min(1e-12)).max()
            self.maximum_relative_gain_error = max(self.maximum_relative_gain_error, float(error))
        return gain

    def end_path(self):
        self._pending = self._ready = None
        super().end_path()


def main():
    models = []
    existing_path = atoms.combined.complete_path

    def factory(device):
        solver = TerminalDualSolver(device)
        models.append(solver)
        return solver

    def path(network, solver, signal, cutoff):
        solver.use_dual = solver.reuse
        solver.reuse = True
        try:
            return existing_path(network, solver, signal, cutoff)
        finally:
            solver.use_dual = False
            solver.end_path()

    def conditional(gram, amplitude):
        if models:
            return models[-1].conditional_gain(gram, amplitude)
        return ORIGINAL_GAIN(gram, amplitude)

    with patch.object(atoms, "TerminalAtomsSolver", factory):
        with patch.object(atoms.combined, "complete_path", path):
            with patch.object(low, "CONDITIONAL_GAIN", conditional), patch.object(COMPONENT, "conditional_gain", conditional):
                atoms.main()
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    summary = json.loads(out.read_text(encoding="utf-8"))
    solver, = models
    assert solver.dual_calls > 0
    summary.update(dual_calls=solver.dual_calls, dual_rows=solver.dual_rows,
                   maximum_relative_gain_error=solver.maximum_relative_gain_error,
                   dual_runner_sha256=atoms.harness.replay.digest(Path(__file__)))
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
