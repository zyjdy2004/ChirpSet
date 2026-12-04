"""Reuse the atom matrix already returned by each candidate evidence gain solve."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import frozen_inference_reuse as inference
from rerun.k2_initial_jump_20261202 import replay_frozen_paper as replay
from rerun.k2_initial_jump_20261202.check_frozen_solver_constants import ConstantLMSolver
from rerun.k2_initial_jump_20261202.check_sparse_tied_lm import summarize


class EvidenceAtoms:
    """Scope the atom cache to one final feature extraction call."""

    def __init__(self, solver):
        self.solver = solver
        self.last_points = None
        self.last_atoms = None
        self.reused_rows = 0

    def _linear_state(self, waveforms, points):
        state = self.solver._linear_state(waveforms, points)
        self.last_points = points
        self.last_atoms = state[0]
        return state

    def atoms(self, points):
        if points is not self.last_points:
            return self.solver.atoms(points)
        self.reused_rows += len(points)
        return self.last_atoms


@torch.inference_mode()
def context(env, subset_reader, subset_norm, predictive_reader, predictive_norm, x):
    position, count, active, bank, order = inference.proposal_bank(env, subset_reader, subset_norm, x)
    if not len(active):
        return position, count, active, bank, order, None, None
    cache = EvidenceAtoms(env[1])
    original = inference.reference.evidence(cache, x[active], bank, order)
    logits, _, mean, strict, rank = predictive_reader(inference.transition.study.normalized(original, predictive_norm), order)
    prob = logits.softmax(-1)
    buckets = torch.arange(prob.shape[2], device=x.device)
    std = (prob * (buckets - mean[..., None]).square()).sum(2).sqrt()
    confidence = torch.stack((mean / 10, strict, std / 4, (rank - rank[:, :1]) / 4), -1)
    f = torch.cat((original, prob, confidence, confidence[:, :1].expand_as(confidence)), dim=-1)
    return position, count, active, bank, order, f, rank


_TRANSITION = SimpleNamespace(context=context, study=inference.transition.study, criteria=inference.transition.criteria)


@torch.inference_mode()
def predict_batch(model, signals):
    return inference.finish_batch(_TRANSITION, model, signals)


def check_group(model, waves):
    env, readers, _, _ = model
    reused, admitted = 0, 0
    for lo in range(0, len(waves), 32):
        x = torch.as_tensor(waves[lo:lo + 32], dtype=torch.complex128, device=env[1].device)
        expected, actual = inference.context(env, *readers, x), context(env, *readers, x)
        for old, new in zip(expected, actual):
            assert (new is None) if old is None else torch.equal(old, new), lo
        if len(expected[2]):
            bank, orders = expected[3:5]
            cache = EvidenceAtoms(env[1])
            features = inference.reference.evidence(cache, x[expected[2]], bank, orders)
            assert torch.equal(features, expected[5][..., :42])
            assert cache.reused_rows == int((orders > 0).sum())
            reused += cache.reused_rows
            admitted += len(expected[2])
        before, after = inference.predict_batch(model, x), predict_batch(model, x)
        assert all(torch.equal(a, b) for a, b in zip(before, after)), lo
    return dict(records=len(waves), admitted=admitted, reused_atoms=reused, exact_outputs=True)


def elapsed(model, observations, warmup):
    device = model[0][1].device
    arms = (inference.predict_batch, predict_batch)
    tracked = []
    for i, wave in enumerate(observations):
        first = i % 2
        draws, reference = [[], []], None
        for method in (first, 1-first, 1-first, first):
            torch.cuda.synchronize()
            start = perf_counter_ns()
            x = torch.as_tensor(wave[None], dtype=torch.complex128, device=device)
            current = tuple(v.cpu().numpy() for v in arms[method](model, x))
            torch.cuda.synchronize()
            draws[method].append((perf_counter_ns() - start) * 1e-6)
            if reference is None:
                reference = current
            else:
                for a, b in zip(reference, current):
                    np.testing.assert_array_equal(a, b, err_msg=f"record {i}")
        if i >= warmup:
            tracked.append(draws)
        if (i + 1) % 16 == 0:
            print("TIMED", i + 1, flush=True)
    return tracked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--groups", nargs="+")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    archive = root / "results/axis_consistency_fix_20261203"
    identity = archive / "model.json"
    benchmark = replay.load(archive / "full/timing.json")
    manifest = replay.load(root / "results/paper_state_20261127/manifest.json")
    source = root / "results/ojsp_selected_20261126"
    assert replay.digest(identity) == benchmark["model_sha256"]
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    env, *heads = replay.frozen_model(identity, root)
    model = ((env[0], ConstantLMSolver(env[1].device), *env[2:]), *heads)
    if args.groups:
        tasks = {task["relative_path"]: task for task in manifest["tasks"]}
        result = {}
        for name in args.groups:
            path = source / name
            task = tasks[name]
            assert replay.digest(path) == task["sha256"]
            with np.load(path, allow_pickle=False) as data:
                assert len(data["signals"]) == task["n"]
                result[name] = dict(check_group(model, data["signals"]), input_sha256=task["sha256"])
            print("VERIFIED", name, result[name], flush=True)
    else:
        path = source / "detection/mixed.npz"
        assert replay.digest(path) == benchmark["input_sha256"]
        warmup, size = benchmark["warmup"], benchmark["n"]
        with np.load(path, allow_pickle=False) as data:
            waves = data["signals"][:warmup + size + 64]
        samples = elapsed(model, waves, warmup)
        assert len(samples) == size + 64
        result = dict(milliseconds=samples, paper=summarize(samples[:size]), combined=summarize(samples),
                      exact_records=len(waves), paper_n=size, warmup=warmup, input_sha256=benchmark["input_sha256"])
    report = dict(result=result, model_sha256=benchmark["model_sha256"], runner_sha256=replay.digest(Path(__file__)),
                  solver_sha256=replay.digest(Path(__file__).with_name("check_frozen_solver_constants.py")),
                  original_sha256=replay.digest(Path(inference.__file__)), gpu=torch.cuda.get_device_name(),
                  device_uuid=os.environ["CUDA_VISIBLE_DEVICES"])
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("COMPLETE", args.out, flush=True)


if __name__ == "__main__":
    main()
