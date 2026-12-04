"""Reuse identical Gram and conditional-gain statistics across low-order features."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from rerun.k2_initial_jump_20261202 import check_sparse_tied_lm as harness
from rerun.k2_initial_jump_20261202 import frozen_inference_reuse as inference


PATH = inference.path
ORIGINAL_PATH = inference.complete_path
CONDITIONAL_GAIN = PATH.base.control.whole.component.conditional_gain


def common_features(p, amplitude, residual, solver):
    """Compute the same physical inputs for both low-order feature vectors."""
    k = p.shape[1]
    rss = residual.abs().square().sum(1).clamp_min(1e-16)
    atoms = solver.atoms(p)
    gram = atoms.mH @ atoms
    conditional = CONDITIONAL_GAIN(gram, amplitude)
    gain = (conditional * (128 - k) / rss[:, None]).log1p()
    diagonal = torch.eye(k, device=p.device, dtype=torch.bool)
    delta = (p[:, :, None] - p[:, None]) / p.new_tensor([1., 4.])
    separation = delta.square().sum(3).masked_fill(diagonal[None], torch.inf).amin((1, 2)).sqrt().log1p()
    coherence = ((gram.abs() / 128) - diagonal.to(rss)).abs().amax((1, 2))
    return rss, gain.amin(1), gain.amax(1), gain.mean(1), separation, coherence


def low_order_bank(network, solver, proposal, wave, rear, prefix, first, confidence, path_confidence):
    n, depth = prefix.shape[:2]
    logits, reliability, offset, evidence = proposal
    rank = logits + F.logsigmoid(reliability)
    centers = network.centers.flatten(0, 1)
    rows = torch.arange(n, device=wave.device)
    starts, cues = [], []
    for _ in range(4):
        idx = rank.argmax(1)
        center = centers[idx]
        new = (center + network.cell_width * offset[rows, idx]).clamp(-network.limit, network.limit)
        starts.append(torch.cat((prefix, new[:, None].double()), 1))
        cues.append(torch.stack((logits[rows, idx], reliability[rows, idx], evidence[rows, idx]), -1))
        distance = ((centers[None] - center[:, None]) / (4 * network.cell_width)).square().sum(2)
        rank = rank.masked_fill(distance <= 1, -torch.inf)
    if depth == 1:
        for shift in wave.real.new_tensor([[.5, 0.], [0., 2.], [.5, 2.], [.5, -2.]]):
            seed = torch.cat((prefix - shift, prefix + shift), 1).clamp(-network.limit, network.limit)
            starts.append(seed)
            cues.append(cues[0])
    width = len(starts)
    k = depth + 1
    flat = torch.stack(starts, dim=1).flatten(0, 1)
    expanded = wave[:, None].expand(n, width, wave.shape[1]).flatten(0, 1)
    p, amplitude, residual, _ = solver.fit(expanded, flat, iterations=12 if depth == 1 else 6)
    rss, gain_min, gain_max, gain_mean, closest, coherence = common_features(p, amplitude, residual, solver)

    # Preserve the original reductions for raw and previous residual power.
    # Their batch shapes differ between the two consumers of these features.
    before = rear.abs().square().sum(1).clamp_min(1e-16).repeat_interleave(width)
    raw_power = wave.abs().square().sum(1).clamp_min(1e-16).repeat_interleave(width)
    displacement = (((p - flat) / p.new_tensor([1., 4.])).square().sum(2) + 1e-16).sqrt().mean(1)
    core = torch.stack(((rss / raw_power).log(), (rss / before).log(),
                        ((before - rss).clamp_min(0) / rss * 128).log1p(),
                        gain_min, gain_max, gain_mean, closest, displacement.log1p(), coherence), dim=1)
    geometry = ((p[:, 0] - p[:, 1]).abs() / p.new_tensor([1., 4.])).log1p()
    ordinal = torch.arange(width, device=wave.device, dtype=torch.float32).expand(n, -1)
    f = torch.cat((torch.stack(cues, dim=1), core.reshape(n, width, -1).float(),
                   geometry.reshape(n, width, 2).float(),
                   ordinal[:, :, None] / 8, (ordinal >= 4)[:, :, None],
                   torch.full_like(ordinal[:, :, None], depth / 3)), dim=2)
    side_context = torch.cat((f, f - f[:, :1]), 2)

    raw = expanded.abs().square().sum(1).clamp_min(1e-16)
    previous = rear.repeat_interleave(width, 0).abs().square().sum(1).clamp_min(1e-16)
    magnitude = (amplitude.abs() * (128 / rss[:, None]).sqrt()).log1p()
    repeated_confidence = confidence.repeat_interleave(width)
    terminal = torch.stack(((rss / raw).log(), (rss / previous).log(),
                            ((previous - rss).clamp_min(0) * 128 / rss).log1p(),
                            gain_min, gain_max, gain_mean, magnitude.amin(1), magnitude.amax(1),
                            magnitude.mean(1), coherence, closest, first.repeat_interleave(width),
                            repeated_confidence, path_confidence.repeat_interleave(width),
                            torch.full_like(rss, k / 10), torch.ones_like(repeated_confidence)), 1).float()
    combined = torch.cat((terminal.reshape(n, width, -1), side_context), 2)
    return p.reshape(n, width, k, 2), combined


@torch.inference_mode()
def complete_path(network, solver, x, cutoff):
    raw, power = network.raw_field(x.to(torch.complex64))
    seed, first = network.propose(raw, power, x.to(torch.complex64), x.real.new_empty(len(x), 0, 2),
                                 torch.zeros(len(x), device=x.device, dtype=torch.long))
    active = (first > cutoff).nonzero().flatten()
    if not len(active):
        return active, None, None
    x, raw, power, first, seed = x[active], raw[active], power[active], first[active], seed[active]
    n = len(active)
    rear = x
    prefix = x.real.new_empty((n, 0, 2))
    path_confidence = first
    features, alternatives, direct_points, extra_points = [], [], [], []
    for depth in range(PATH.base.MAX_ORDER):
        before = rear
        if depth:
            order = torch.full((n,), depth, device=x.device, dtype=torch.long)
            proposal = network(raw, power, rear.to(torch.complex64), prefix.float(), order)
            seed, confidence = inference.select_proposal(network, proposal)
            path_confidence = torch.minimum(path_confidence, confidence)
        else:
            confidence = first
        if depth in (1, 2):
            positions, alternative = low_order_bank(network, solver, proposal, x, rear, prefix,
                                                    first, confidence, path_confidence)
            alternatives.append(alternative)
            extra_points.append(F.pad(positions, (0, 0, 0, PATH.base.MAX_ORDER - positions.shape[2])))
        start = torch.cat((prefix, seed[:, None].double()), 1)
        prefix, amplitude, rear, _ = solver.fit(x, start, iterations=PATH.base.REFINEMENT_STEPS)
        terminal = PATH.evidence(solver, x, prefix, amplitude, rear, before, first, confidence,
                                 path_confidence, torch.zeros_like(confidence))
        features.append(F.pad(terminal, (0, 34)))
        direct_points.append(F.pad(prefix, (0, 0, 0, PATH.base.MAX_ORDER - prefix.shape[1])))
    points = torch.cat((torch.stack(direct_points, 1), *extra_points), dim=1)
    fields = torch.cat((torch.stack(features, 1), *alternatives), dim=1)
    return active, points, fields


@torch.inference_mode()
def verify(model, signals, batch):
    env, heads = model[:2]
    admitted, active_batches = 0, 0
    for offset in range(0, len(signals), batch):
        x = torch.as_tensor(signals[offset:offset + batch], device=env[1].device, dtype=torch.complex128)
        original = inference.context(env, *heads, x)
        with patch.object(inference, 'complete_path', complete_path):
            actual = inference.context(env, *heads, x)
        for item, (a, b) in enumerate(zip(original, actual)):
            assert (b is None) if a is None else torch.equal(a, b), (offset, item)
        for a, b in zip(harness.finish(original, model, x), harness.finish(actual, model, x)):
            assert torch.equal(a, b), offset
        admitted += len(original[2])
        active_batches += int(bool(len(original[2])))
    return dict(records=len(signals), admitted=admitted, saved_candidate_conditionals=12 * admitted,
                batched_conditional_calls_saved=2 * active_batches)


def timed(model, waves, warmup):
    device = model[0][1].device
    samples = []
    for i, wave in enumerate(waves):
        original = None
        timings = [[], []]
        first = i % 2
        for arm in (first, 1 - first, 1 - first, first):
            with patch.object(inference, 'complete_path', complete_path if arm else ORIGINAL_PATH):
                torch.cuda.synchronize()
                start = perf_counter_ns()
                x = torch.as_tensor(wave[None], device=device, dtype=torch.complex128)
                result = tuple(t.cpu().numpy() for t in inference.predict_batch(model, x))
                torch.cuda.synchronize()
                timings[arm].append((perf_counter_ns() - start) * 1e-6)
            if original is None:
                original = result
            else:
                for a, b in zip(original, result):
                    np.testing.assert_array_equal(a, b, err_msg=f'record {i}')
        if i >= warmup:
            samples.append(timings)
        if (i + 1) % 16 == 0:
            print('TIMED', i + 1, flush=True)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--groups', nargs='+')
    parser.add_argument('--batch', type=int, default=32)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    replay = harness.replay
    root = Path(__file__).resolve().parents[2]
    archive = root / 'results/axis_consistency_fix_20261203'
    identity = archive / 'model.json'
    source = root / 'results/ojsp_selected_20261126'
    timing = replay.load(archive / 'full/timing.json')
    assert replay.digest(identity) == timing['model_sha256']
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    env, *heads = replay.frozen_model(identity, root)
    model = ((env[0], harness.ConstantLMSolver(env[1].device), *env[2:]), *heads)
    if args.groups:
        tasks = {item['relative_path']: item for item in replay.load(root / 'results/paper_state_20261127/manifest.json')['tasks']}
        result = {}
        for name in args.groups:
            path = source / name
            sha = replay.digest(path)
            assert sha == tasks[name]['sha256']
            with np.load(path, allow_pickle=False) as z:
                result[name] = dict(verify(model, z['signals'], args.batch), input_sha256=sha, batch=args.batch)
            print('VERIFIED', name, result[name], flush=True)
    else:
        path = source / 'detection/mixed.npz'
        assert replay.digest(path) == timing['input_sha256']
        warmup, n = timing['warmup'], timing['n']
        with np.load(path, allow_pickle=False) as z:
            waves = z['signals'][:warmup + n + 64]
        samples = timed(model, waves, warmup)
        result = dict(milliseconds=samples, combined=harness.summarize(samples), paper=harness.summarize(samples[:n]),
                      warmup=warmup, exact_records=len(waves), input_sha256=timing['input_sha256'])
    report = dict(result=result, runner_sha256=replay.digest(Path(__file__)), model_sha256=timing['model_sha256'],
                  device_uuid=os.environ['CUDA_VISIBLE_DEVICES'], torch_version=torch.__version__)
    args.out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
