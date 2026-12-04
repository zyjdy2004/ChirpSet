"""Time the fully captured frozen path against equivalently optimized LS."""

from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

from rerun.k2_initial_jump_20261202 import check_proposal_cuda_graph as proposals
from rerun.k2_initial_jump_20261202 import check_terminal_feature_cuda_graph as feature


def main():
    harness = proposals.harness
    regular_solver = harness.broadcast.SharedWaveSolver
    original_predict = harness.combined.predict_batch
    original_path = harness.combined.complete_path
    solver = None
    network_graphs = None

    def factory(device):
        nonlocal solver
        if solver is not None:
            return regular_solver(device)
        solver = feature.TerminalFeatureSolver(device)
        return solver

    def path(network, current, x, cutoff):
        assert current is solver
        solver.use_feature_graphs = solver.use_dual = solver.reuse = True
        try:
            return original_path(network, solver, x, cutoff)
        finally:
            solver.use_feature_graphs = solver.use_dual = False
            solver.end_path()

    def single(current, x, p, amp, r, before, first, confidence, path_confidence, family):
        args = (x, p, amp, r, before, first, confidence, path_confidence, family)
        if current is not solver:
            return feature.original_terminal(current, *args)
        return solver.compute_features("terminal", feature.terminal_kernel, p, args,
                                       lambda: feature.original_terminal(current, *args))

    def multi(p, amp, residual, current):
        assert current is solver
        return solver.compute_features("multistart", feature.multistart_kernel, p, (p, amp, residual),
                                       lambda: feature.original_multistart(p, amp, residual, current))

    def optimized(model, signals):
        nonlocal network_graphs
        network = model[0][0]
        if network_graphs is None:
            network_graphs = proposals.ProposalGraphs(network, solver)
        network_graphs.capture = solver.capture
        with ExitStack() as patches:
            patches.enter_context(patch.object(network, "forward", network_graphs.proposal))
            patches.enter_context(patch.object(network, "raw_field", network_graphs.field))
            patches.enter_context(patch.object(harness.combined, "complete_path", path))
            patches.enter_context(patch.object(feature.low.PATH, "evidence", single))
            patches.enter_context(patch.object(feature.low, "common_features", multi))
            patches.enter_context(patch.object(feature.low, "CONDITIONAL_GAIN", solver.conditional_gain))
            patches.enter_context(patch.object(feature.qr.COMPONENT, "conditional_gain", solver.conditional_gain))
            return original_predict(model, signals)

    labels = (*harness.ARMS[:2], "ChirpSet with terminal feature graphs", harness.ARMS[3])
    with patch.object(harness.broadcast, "SharedWaveSolver", factory):
        with patch.object(harness.combined, "predict_batch", optimized), patch.object(harness, "ARMS", labels):
            harness.main()
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(solver.feature_graphs) == 12 and len(network_graphs.graphs) == 11
    data.update(feature_replays=solver.feature_replays, feature_fallbacks=solver.feature_fallbacks,
                proposal_fallbacks=network_graphs.fallbacks, feature_graphs=len(solver.feature_graphs),
                feature_runner_sha256=harness.replay.digest(Path(feature.__file__)),
                matched_runner_sha256=harness.replay.digest(Path(__file__)))
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
