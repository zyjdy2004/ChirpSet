"""Train a residual proposal network and compare novel observations to iterative LS."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from rerun.k2_initial_jump_20261202 import paired_benefit_router as control
from rerun.k2_initial_jump_20261202.cached_detection_ls import CachedDetectionLS
from rerun.k2_initial_jump_20261202.residual_aperture_network import (
    MAX_ORDER, REFINEMENT_STEPS, ResidualApertureNetwork, estimate,
)


joint = control.joint
pursuit = control.pursuit
detection = joint.detection
TRAIN_SEED = 836570101
CALIBRATION_SEED = 836570201
TEST_SEED = 836570301
TIMING_SEED = 836570401
EPOCHS = 18
BATCH = 32
TRUTH_TOLERANCE = .05
CONTINUATION = math.log(detection.RATIO / (2 - detection.RATIO))
TRAIN = (
    dict(tag="fresh_pair", n=4096),
    dict(tag="K3_imbalance", n=3072, k=3, snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="K3_imbalance_mid", n=2048, k=3, snr=[0, 10], amp=[.1, 1.]),
    dict(tag="mixed", n=4096, k=[1, 10], snr=[-15, 30]),
    dict(tag="imbalance", n=3072, k=[1, 10], snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="noise", n=2048, k=0),
)
TEST = control.TEST
ARMS = ("LS", "network")


def path_identity():
    paths = (Path(__file__), Path(__file__).with_name("residual_aperture_network.py"))
    return {path.name: joint.data.digest(path) for path in paths}


def previous_hashes(area):
    seen = set()
    for name in ("whole_output_readout_gpu_v1", "ls_presence_router_gpu_v1",
                 "paired_benefit_router_gpu_v1", "ls_strength_gate_gpu_v1"):
        path = area / name
        train = path / "train_iq.txt"
        if train.is_file():
            seen.update(train.read_text().splitlines())
        for candidate in path.glob("*.npz"):
            with np.load(candidate) as z:
                if "iq" in z:
                    seen.update(z["iq"])
    return seen


def unresolved(truth, true_count, prefix, order):
    target = np.arange(MAX_ORDER)[None, :] < true_count[:, None]
    for i in np.flatnonzero((order > 0) & (true_count > 0)):
        delta = prefix[i, :order[i], None] - truth[i, None, :true_count[i]]
        distance = np.linalg.norm(delta / np.array([64., 256.]), axis=-1)
        row, col = linear_sum_assignment(distance)
        target[i, col[distance[row, col] < TRUTH_TOLERANCE]] = False
    return target


def prefix_orders(true_count, seed):
    """Use observation-only fitted prefixes spanning early and completed paths."""
    rng = np.random.default_rng(seed)
    high = np.minimum(true_count + 2, MAX_ORDER)
    depths = rng.integers(0, high)
    use_last = rng.random(len(high)) < .25
    depths[use_last] = np.minimum(true_count[use_last], MAX_ORDER - 1)
    depths[rng.random(len(high)) < .32] = 0
    return depths


@torch.inference_mode()
def prefixes(solver, signals, depth):
    prefix = np.zeros((len(signals), MAX_ORDER, 2), np.float32)
    remaining = signals.astype(np.complex64)
    for lo in range(0, len(signals), BATCH):
        end = min(len(signals), lo + BATCH)
        x = torch.as_tensor(signals[lo:end], device=solver.device, dtype=torch.complex128)
        steps = depth[lo:end]
        active = np.arange(len(steps))
        r = x
        for k in range(1, int(steps.max()) + 1):
            use = steps[active] >= k
            active = active[use]
            seed, _ = solver.coarse(r[use])
            p = torch.as_tensor(prefix[lo + active, :k - 1], device=x.device, dtype=x.real.dtype)
            start = torch.cat((p, seed[:, None]), dim=1)
            fit, _, r, _ = solver.fit(x[active], start, iterations=REFINEMENT_STEPS)
            prefix[lo + active, :k] = fit.float().cpu().numpy()
            remaining[lo + active] = r.to(torch.complex64).cpu().numpy()
    return prefix, remaining


def tensors(values, device):
    return tuple(torch.as_tensor(v, device=device) for v in values)


def training_arrays(solver, out, seen, specs):
    own_hashes = []
    chunks = []
    for idx, spec in enumerate(specs):
        seed = TRAIN_SEED + idx
        a = pursuit.population(spec, seed)
        iq = joint.check_split(a, seen)
        own_hashes.extend(iq)
        depth = prefix_orders(a["k"], seed + 1000)
        prefix, remaining = prefixes(solver, a["signals"], depth)
        missing = unresolved(a["truth"], a["k"], prefix, depth)
        chunks.append((a["signals"].astype(np.complex64), remaining, prefix, depth,
                       a["truth"].astype(np.float32), missing))
        print("training prefixes", spec["tag"], len(iq),
              "unfinished", int(missing.any(1).sum()), "maximum depth", int(depth.max()), flush=True)
    (out / "train_iq.txt").write_text("\n".join(own_hashes) + "\n")
    return tuple(np.concatenate(values) for values in zip(*chunks))


def train(model, solver, out, seen):
    arrays = training_arrays(solver, out, seen, TRAIN)
    data = tensors(arrays, solver.device)
    n = len(data[0])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.0001)
    history = []
    for epoch in range(EPOCHS):
        model.train()
        total = torch.zeros((), device=solver.device)
        permutation = torch.randperm(n, device=solver.device)
        for batch in permutation.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(*(v[batch] for v in data))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += loss.detach() * len(batch)
        average = float(total / n)
        if not math.isfinite(average):
            raise FloatingPointError(f"Training diverged at epoch {epoch + 1}")
        history.append(average)
        schedule.step()
        print("epoch", epoch + 1, "loss", average, flush=True)
    torch.save(model.state_dict(), out / "network.pt")
    meta = dict(records=n, seed=TRAIN_SEED, epochs=EPOCHS, loss=history, populations=TRAIN,
                parameters=sum(p.numel() for p in model.parameters()), batch=BATCH,
                sources=path_identity(), weight_sha256=joint.data.digest(out / "network.pt"))
    (out / "training.json").write_text(json.dumps(meta, indent=2))


@torch.inference_mode()
def calibrate(model, out, seen, device):
    spec = dict(tag="calibration_noise", n=4096, k=0)
    a = pursuit.population(spec, CALIBRATION_SEED)
    iq = joint.check_split(a, seen)
    scores = []
    for lo in range(0, len(iq), BATCH):
        signal = torch.as_tensor(a["signals"][lo:lo + BATCH], device=device, dtype=torch.complex64)
        raw, power = model.raw_field(signal)
        order = torch.zeros(len(signal), device=device, dtype=torch.long)
        _, confidence = model.propose(raw, power, signal, model.centers.new_empty(len(signal), 0, 2), order)
        scores.append(confidence.cpu().numpy())
    score = np.concatenate(scores)
    cutoff = detection.cutoff(score)
    np.savez_compressed(out / "calibration.npz", iq=iq, score=score)
    (out / "calibration.json").write_text(json.dumps(cutoff, indent=2))
    print("noise calibration", cutoff, flush=True)
    return cutoff


@torch.inference_mode()
def predict(model, solver, signals, cutoff):
    chunks = []
    for lo in range(0, len(signals), BATCH):
        x = torch.as_tensor(signals[lo:lo + BATCH], device=solver.device, dtype=torch.complex128)
        chunks.append(tuple(a.cpu().numpy() for a in estimate(model, solver, x, cutoff, CONTINUATION)))
    return tuple(np.concatenate(values) for values in zip(*chunks))


@torch.inference_mode()
def evaluate(model, solver, out, seen, cutoff, baseline_threshold):
    reports = {}
    for i, spec in enumerate(TEST):
        tag = spec["tag"]
        a = pursuit.population(spec, TEST_SEED + i)
        iq = joint.check_split(a, seen)
        p, k, first = predict(model, solver, a["signals"], cutoff)
        path, rss = joint.fresh_ls(solver, a["signals"])
        ls_k, _ = detection.ls_choices(rss, threshold=baseline_threshold)
        ls_p = np.nan_to_num(path[np.arange(len(ls_k)), (ls_k - 1).clip(0)])
        arrays = dict(iq=iq, truth=a["truth"], truth_count=a["k"], snr=a["snr"], first=first,
                      LS_position=ls_p, LS_count=ls_k, network_position=p, network_count=k)
        if tag == "fresh_pair":
            arrays["group"] = a["group"]
        counts = {}
        strict = {}
        for arm in ARMS:
            counts[arm], strict[arm] = pursuit.summarize(a, arrays[arm + "_position"],
                                                        arrays[arm + "_count"], tag)
            arrays[arm + "_counts"] = counts[arm]
            if strict[arm] is not None:
                arrays[arm + "_strict"] = strict[arm]
        report = {}
        groups = pursuit.groups(a, tag)
        if tag != "noise":
            groups.update({f"K{int(order)}": a["k"] == order for order in np.unique(a["k"])})
        for name, mask in groups.items():
            report[name] = {arm: detection.summarize(counts[arm][mask]) for arm in ARMS}
            if tag == "fresh_pair":
                for arm in ARMS:
                    report[name][arm]["strict"] = int(strict[arm][mask].sum())
        if tag != "noise":
            report["paired_ci"] = joint.paired(counts["network"], counts["LS"])
        reports[tag] = report
        np.savez_compressed(out / (tag + ".npz"), **arrays)
        print("evaluation", tag, report["all"], flush=True)
    return reports


@torch.inference_mode()
def benchmark(model, solver, seen, cutoff, baseline_threshold):
    original = joint.DetectionLS()
    timing = {}
    for i, spec in enumerate(TEST):
        a = pursuit.population(dict(spec, n=12), TIMING_SEED + i)
        hashes = joint.check_split(a, seen)
        elapsed = {arm: [] for arm in ARMS}
        for row, waveform in enumerate(a["signals"]):
            for arm in ARMS[::(-1 if row % 2 else 1)]:
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                x = torch.as_tensor(waveform[None], device=solver.device, dtype=torch.complex128)
                if arm == "LS":
                    parameters, rss = joint.fit_path(original, x, max_components=MAX_ORDER)
                    sizes, _ = detection.ls_choices(rss, threshold=baseline_threshold)
                    _ = parameters[0, max(int(sizes[0]) - 1, 0)]
                else:
                    _ = tuple(v.cpu().numpy() for v in estimate(model, solver, x, cutoff, CONTINUATION))
                torch.cuda.synchronize()
                if row >= 4:
                    elapsed[arm].append((time.perf_counter_ns() - start) * 1e-6)
        timing[spec["tag"]] = dict(iq=hashes[4:].tolist(), times_ms=elapsed)
        print("timing", spec["tag"], {arm: float(np.median(v)) for arm, v in elapsed.items()}, flush=True)
    return timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "score"))
    args = parser.parse_args()
    torch.manual_seed(836570)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    area = joint.base.AREA
    out = area / "residual_aperture_network_gpu_v1"
    solver = CachedDetectionLS()
    model = ResidualApertureNetwork().cuda()
    seen = previous_hashes(area)
    if args.stage == "train":
        out.mkdir(exist_ok=False)
        train(model, solver, out, seen)
        return
    summary = out / "summary.json"
    if summary.exists():
        raise FileExistsError(summary)
    training = json.loads((out / "training.json").read_text())
    assert training["sources"] == path_identity()
    assert joint.data.digest(out / "network.pt") == training["weight_sha256"]
    training_iq = set((out / "train_iq.txt").read_text().splitlines())
    assert len(training_iq) == training["records"] and seen.isdisjoint(training_iq)
    seen.update(training_iq)
    model.load_state_dict(torch.load(out / "network.pt", map_location="cuda", weights_only=True))
    model.eval()
    baseline = area / "pursuit_readout_gpu_v1" / "summary.json"
    threshold = json.loads(baseline.read_text())["cutoffs"]["LS"]
    calibration = calibrate(model, out, seen, solver.device)
    result = evaluate(model, solver, out, seen, calibration["cutoff"], threshold)
    timing = benchmark(model, solver, seen, calibration["cutoff"], threshold)
    summary.write_text(json.dumps(dict(
        test_seed=TEST_SEED, calibration_seed=CALIBRATION_SEED, timing_seed=TIMING_SEED,
        test_specs=TEST, results=result, calibration=calibration, timing=timing,
        continuation_cutoff=CONTINUATION, refits=REFINEMENT_STEPS, ls_cutoff=threshold,
        baseline_source=joint.data.digest(baseline), sources=path_identity(),
        weight_sha256=training["weight_sha256"], gpu=os.environ["CUDA_VISIBLE_DEVICES"]), indent=2))


if __name__ == "__main__":
    main()
