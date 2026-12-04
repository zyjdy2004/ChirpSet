"""Apply the current paper's frozen ChirpSet to complex IQ records, one at a time."""

import argparse
from contextlib import ExitStack
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np


def load_signals(path):
    source = path.read_bytes()
    data = np.load(io.BytesIO(source), allow_pickle=False)
    if isinstance(data, np.lib.npyio.NpzFile):
        with data:
            if "signals" not in data.files:
                raise ValueError("The .npz input must contain a signals array.")
            data = data["signals"]
    if data.shape == (128,):
        data = data[None]
    if data.ndim != 2 or data.shape[1] != 128 or not len(data) or not np.iscomplexobj(data):
        raise ValueError("Expected a complex array with shape (128,) or (records, 128).")
    if not np.isfinite(data).all():
        raise ValueError("All IQ samples must be finite.")
    return np.ascontiguousarray(data, dtype=np.complex128), hashlib.sha256(source).hexdigest()


def infer(signals):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The frozen accelerator requires a CUDA device.")
    from rerun.k2_initial_jump_20261202 import axis_profile_refinement as refinement
    from rerun.k2_initial_jump_20261202.check_final_evidence_cuda_graph import BankEvidenceGraph
    from rerun.k2_initial_jump_20261202.check_first_lm_step_cuda_graph import InitialStepSolver
    from rerun.k2_initial_jump_20261202.check_layout_rank_qr import LayoutRankQR
    from rerun.k2_initial_jump_20261202.check_reference_subset_cuda_graph import ReferenceSubsetGraph
    from rerun.k2_initial_jump_20261202 import check_proposal_cuda_graph as proposals
    from rerun.k2_initial_jump_20261202 import check_terminal_feature_cuda_graph as feature

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    harness = proposals.harness
    replay = harness.replay
    root = Path(__file__).resolve().parents[2]
    relative = Path("axis_consistency_fix_20261203/model.json")
    identity = root / "TSP_review" / relative
    if not identity.is_file():
        identity = root / "results" / relative
    sha = replay.digest(identity)
    if sha != replay.load(identity.parent / "full/timing.json")["model_sha256"]:
        raise ValueError("The model identity does not match the paper benchmark.")
    profile_identity = identity.parent.parent / "paired_spacing_check_20261204/model.json"
    profile_config = replay.load(profile_identity)
    if profile_config["base_model_sha256"] != sha:
        raise ValueError("The axis profile expects a different frozen model.")
    for name, expected in profile_config["source_sha256"].items():
        if replay.digest(Path(__file__).with_name(name)) != expected:
            raise ValueError(f"The profile implementation differs from the benchmark: {name}")

    with torch.inference_mode():
        env, *heads = replay.frozen_model(identity, root)
        network, device = env[0], env[1].device
        solver = InitialStepSolver(device)
        model = ((network, solver, *env[2:]), *heads)
        tied = harness.TiedGraph(device)
        graph = proposals.ProposalGraphs(network, solver)
        bank_evidence = BankEvidenceGraph(solver, device)
        subset_readout = ReferenceSubsetGraph(solver, env[2], heads[0][0], heads[0][1], device)
        profile = refinement.AxisProfileRefinement(LayoutRankQR(device))
        original_path = harness.combined.complete_path

        def path(net, current, waveform, cutoff):
            solver.use_feature_graphs = solver.use_dual = solver.reuse = True
            try:
                return original_path(net, current, waveform, cutoff)
            finally:
                solver.use_feature_graphs = solver.use_dual = False
                solver.end_path()

        def terminal(current, waveform, points, amplitude, residual, before, first, confidence, path_score, family):
            args = (waveform, points, amplitude, residual, before, first, confidence, path_score, family)
            return solver.compute_features("terminal", feature.terminal_kernel, points, args,
                                           lambda: feature.original_terminal(current, *args))

        def multistart(points, amplitude, residual, current):
            args = (points, amplitude, residual)
            return solver.compute_features("multistart", feature.multistart_kernel, points, args,
                                           lambda: feature.original_multistart(*args, current))

        def profile_tied_fit(_solver, waveforms, initial, axis):
            return tied(solver, waveforms, initial, axis)

        predictions = []
        with ExitStack() as patches:
            patches.enter_context(patch.object(harness.probe, "tied_fit", tied))
            patches.enter_context(patch.object(refinement, "tied_fit", profile_tied_fit))
            patches.enter_context(patch.object(network, "forward", graph.proposal))
            patches.enter_context(patch.object(network, "raw_field", graph.field))
            patches.enter_context(patch.object(harness.combined, "complete_path", path))
            patches.enter_context(patch.object(feature.low.PATH, "evidence", terminal))
            patches.enter_context(patch.object(feature.low, "common_features", multistart))
            patches.enter_context(patch.object(feature.low, "CONDITIONAL_GAIN", solver.conditional_gain))
            patches.enter_context(patch.object(feature.qr.COMPONENT, "conditional_gain", solver.conditional_gain))
            patches.enter_context(patch.object(harness.combined.reference.reference, "evidence", bank_evidence))
            patches.enter_context(patch.object(harness.combined.reference, "reference_output", subset_readout))
            for signal in signals:
                wave = torch.as_tensor(signal[None], device=device)
                _, position, count, selected, revised = harness.combined.predict_batch(model, wave)
                position, count, changed = profile(wave, position, count)
                revised = revised.masked_fill(changed, -1)
                predictions.append(tuple(value.cpu().numpy()
                                         for value in (position, count, selected, revised, changed)))
    arrays = tuple(np.concatenate(items) for items in zip(*predictions))
    keys = ("position", "count", "selected", "revised", "profile_refined")
    return dict(zip(keys, arrays)), replay.digest(profile_identity)


def main():
    parser = argparse.ArgumentParser(prog="reproduce.py frozen-detect", description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Complex IQ .npy or .npz with a signals array.")
    parser.add_argument("--out", type=Path, required=True, help="New .npz file for coordinates and estimated counts.")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".npz" or args.out.exists():
        parser.error("--out must be an unused .npz path.")
    try:
        signals, input_sha = load_signals(args.input)
        outputs, identity_sha = infer(signals)
        receipt = json.dumps(dict(model_sha256=identity_sha, input_sha256=input_sha, batch_size=1))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.out.parent) as temporary:
            staged = Path(temporary) / "predictions.npz"
            np.savez_compressed(staged, **outputs, receipt=receipt)
            os.link(staged, args.out)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Saved {len(signals)} frozen ChirpSet predictions to {args.out}")


if __name__ == "__main__":
    main()
