"""Predict the value of adding a component after fitting several residual proposals."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rerun.k2_initial_jump_20261202 import run_residual_aperture_network as base


joint = base.joint
detection = base.detection
pursuit = base.pursuit
HEAD_SEED = 836571001
TRAIN_SEED = 836571101
TEST_SEED = 836571201
TIMING_SEED = 836571301
STRICT_WEIGHT = .30
EPOCHS = 48
TRAIN = (
    dict(tag="fresh_pair", n=3072),
    dict(tag="K3_imbalance_mid", n=2048, k=3, snr=[0, 10], amp=[.1, 1.]),
    dict(tag="K3_imbalance", n=2048, k=3, snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="mixed", n=2048, k=[1, 10], snr=[-15, 30]),
    dict(tag="imbalance", n=2048, k=[1, 10], snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="noise", n=2048, k=0),
)
ARMS = ("LS", "direct", "rescored")


def model_head(width):
    return nn.Sequential(nn.Linear(width, 80), nn.LayerNorm(80), nn.SiLU(),
                         nn.Linear(80, 48), nn.SiLU(), nn.Linear(48, 2))


@torch.inference_mode()
def bank(net, solver, x, raw, power, r, prefix):
    """Apply the same fit at each start so learned utility can compare outcomes."""
    n, depth = prefix.shape[:2]
    order = torch.full((n,), depth, device=x.device, dtype=torch.long)
    logits, confidence, offset, evidence = net(raw, power, r.to(torch.complex64), prefix.float(), order)
    rank = logits + F.logsigmoid(confidence)
    centers = net.centers.flatten(0, 1)
    rows = torch.arange(n, device=x.device)
    starts, cue = [], []
    for _ in range(4):
        idx = rank.argmax(1)
        center = centers[idx]
        new = (center + net.cell_width * offset[rows, idx]).clamp(-net.limit, net.limit)
        starts.append(torch.cat((prefix, new[:, None].double()), 1))
        cue.append(torch.stack((logits[rows, idx], confidence[rows, idx], evidence[rows, idx]), -1))
        distance = ((centers[None] - center[:, None]) / (4 * net.cell_width)).square().sum(2)
        rank = rank.masked_fill(distance <= 1, -torch.inf)
    if depth == 1:
        shifts = x.real.new_tensor([[.5, 0.], [0., 2.], [.5, 2.], [.5, -2.]])
        for shift in shifts:
            seed = torch.cat((prefix - shift, prefix + shift), 1).clamp(-net.limit, net.limit)
            starts.append(seed)
            cue.append(cue[0])
    size = len(starts)
    guesses = torch.stack(starts, dim=1)
    flat = guesses.flatten(0, 1)
    x_repeat = x[:, None].expand(n, size, x.shape[1]).flatten(0, 1)
    p, amplitude, residual, _ = solver.fit(x_repeat, flat, iterations=12 if depth == 1 else 6)

    y = residual.abs().square().sum(1).clamp_min(1e-16)
    before = r.abs().square().sum(1).clamp_min(1e-16).repeat_interleave(size)
    raw_power = x.abs().square().sum(1).clamp_min(1e-16).repeat_interleave(size)
    atoms = solver.atoms(p)
    gram = atoms.mH @ atoms
    gain = base.control.whole.component.conditional_gain(gram, amplitude)
    scaled = (gain * (128 - depth - 1) / y[:, None]).log1p()
    separation = ((p[:, :, None] - p[:, None]) / p.new_tensor([1., 4.])).square().sum(3)
    diagonal = torch.eye(depth + 1, device=x.device, dtype=torch.bool)
    min_distance = separation.masked_fill(diagonal[None], torch.inf).amin((1, 2)).sqrt()
    displacement = (((p - flat) / p.new_tensor([1., 4.])).square().sum(2) + 1e-16).sqrt().mean(1)
    coherence = ((gram.abs() / 128) - diagonal.to(gram.real.dtype)).abs().amax((1, 2))
    core = torch.stack(((y / raw_power).log(), (y / before).log(),
                        ((before - y).clamp_min(0) / y * 128).log1p(),
                        scaled.amin(1), scaled.amax(1), scaled.mean(1),
                        min_distance.log1p(), displacement.log1p(), coherence), dim=1)
    geometry = ((p[:, 0] - p[:, 1]).abs() / p.new_tensor([1., 4.])).log1p()
    ordinal = torch.arange(size, device=x.device, dtype=torch.float32).expand(n, -1)
    f = torch.cat((torch.stack(cue, dim=1), core.reshape(n, size, -1).float(),
                   geometry.reshape(n, size, 2).float(),
                   ordinal[:, :, None] / 8, (ordinal >= 4)[:, :, None],
                   torch.full_like(ordinal[:, :, None], depth / 3)), dim=2)
    context = torch.cat((f, f - f[:, :1]), 2)
    return p.reshape(n, size, depth + 1, 2), residual.reshape(n, size, -1), context


def stage_labels(p, prefix, truth, order, depth):
    n, candidates = p.shape[:2]
    gain = np.empty((n, candidates), dtype=np.float32)
    strict = np.zeros_like(gain)
    for row, count in enumerate(order):
        t = truth[row, :count]
        prior = detection.match(prefix[row], t)[0]
        for j in range(candidates):
            gain[row, j] = detection.match(p[row, j], t)[0] - prior
    if depth == 1:
        is_pair = order == 2
        t = truth[is_pair, :2]
        if len(t):
            _, tol = joint.data.truth_labels(t)
            for j in range(candidates):
                strict[is_pair, j] = joint.base.score.strict_match(p[is_pair, j], t, tol)["success"]
    return gain, strict


def existing_observations(parent):
    seen = base.previous_hashes(parent.parent)
    seen.update((parent / "train_iq.txt").read_text().splitlines())
    for path in parent.glob("*.npz"):
        with np.load(path) as z:
            if "iq" in z:
                seen.update(z["iq"])
    return seen


@torch.inference_mode()
def build_training(net, solver, cutoff, out, seen):
    features, targets, valid_strict, iq = [], [], [], []
    rng = np.random.default_rng(TRAIN_SEED + 999)
    for offset, spec in enumerate(TRAIN):
        a = pursuit.population(spec, TRAIN_SEED + offset)
        iq.extend(joint.check_split(a, seen))
        eligible = 0
        for lo in range(0, len(a["signals"]), base.BATCH):
            ids = np.arange(lo, min(lo + base.BATCH, len(a["signals"])))
            x = torch.as_tensor(a["signals"][ids], device=solver.device, dtype=torch.complex128)
            raw, power = net.raw_field(x.to(torch.complex64))
            seed, score = net.propose(raw, power, x.to(torch.complex64), x.real.new_empty(len(x), 0, 2),
                                      torch.zeros(len(x), device=x.device, dtype=torch.long))
            # Add rejected first proposals as negative contexts so later stages see H0 tails.
            take = (score.cpu().numpy() > cutoff) | (rng.random(len(ids)) < .15)
            if not take.any():
                continue
            ids, x, raw, power, seed = ids[take], x[take], raw[take], power[take], seed[take]
            p, _, r, _ = solver.fit(x, seed[:, None].double(), iterations=base.REFINEMENT_STEPS)
            eligible += len(ids)
            for depth in (1, 2):
                candidates, after, context = bank(net, solver, x, raw, power, r, p)
                g, s = stage_labels(candidates.cpu().numpy(), p.cpu().numpy(),
                                    a["truth"][ids], a["k"][ids], depth)
                features.append(context.flatten(0, 1).cpu().numpy())
                targets.append(np.stack((g, s), -1).reshape(-1, 2))
                valid_strict.append(np.full(g.size, depth == 1, dtype=np.float32))
                if depth == 1:
                    rows = torch.arange(len(ids), device=x.device)
                    best_fit = after.abs().square().sum(-1).argmin(1)
                    use = torch.as_tensor(rng.random(len(ids)) < .5, device=x.device)
                    chosen = torch.where(use, best_fit, 0)
                    p, r = candidates[rows, chosen], after[rows, chosen]
        print("readout contexts", spec["tag"], eligible, "of", len(a["k"]), flush=True)
    (out / "train_iq.txt").write_text("\n".join(iq) + "\n")
    return tuple(np.concatenate(v) for v in (features, targets, valid_strict))


def train(net, solver, cutoff, out, seen, parent):
    f, y, k2 = build_training(net, solver, cutoff, out, seen)
    np.savez_compressed(out / "training_features.npz", features=f, targets=y, pair_rows=k2)
    x, y, k2 = base.tensors((f, y, k2), solver.device)
    mean = x.mean(0)
    scale = x.std(0).clamp_min(.001)
    x = (x - mean) / scale
    head = model_head(x.shape[1]).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.00005)
    history = []
    for i in range(EPOCHS):
        total = torch.zeros((), device=solver.device)
        for rows in torch.randperm(len(x), device=solver.device).split(256):
            pred = head(x[rows])
            rate = F.mse_loss(pred[:, 0], y[rows, 0])
            strict = F.binary_cross_entropy_with_logits(pred[:, 1], y[rows, 1], reduction="none")
            strict = (strict * k2[rows]).sum() / k2[rows].sum().clamp_min(1)
            loss = rate + .5 * strict
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * len(rows)
        schedule.step()
        history.append(float(total / len(x)))
        if (i + 1) % 4 == 0:
            print("epoch", i + 1, history[-1], flush=True)
        if not np.isfinite(history[-1]):
            raise FloatingPointError("Nonfinite training loss")
    torch.save(dict(state=head.state_dict(), mean=mean, scale=scale), out / "head.pt")
    (out / "training.json").write_text(json.dumps(dict(
        source_sha256=joint.data.digest(Path(__file__)), head_sha256=joint.data.digest(out / "head.pt"),
        parent_sha256=joint.data.digest(parent / "network.pt"), loss=history, candidates=len(x),
        populations=TRAIN, seed=TRAIN_SEED, records=sum(s["n"] for s in TRAIN)), indent=2))


@torch.inference_mode()
def choose(net, solver, head, normalization, x, cutoff):
    n = len(x)
    p = x.real.new_zeros(n, base.MAX_ORDER, 2)
    k = torch.zeros(n, dtype=torch.long, device=x.device)
    raw, power = net.raw_field(x.to(torch.complex64))
    r = x
    active = torch.arange(n, device=x.device)
    for depth in range(base.MAX_ORDER):
        prefix = p[active, :depth]
        if depth in (1, 2):
            candidates, residual, context = bank(net, solver, x[active], raw[active], power[active], r, prefix)
            pred = head((context - normalization["mean"]) / normalization["scale"])
            value = 2 * pred[:, :, 0] - detection.RATIO
            if depth == 1:
                value = value + STRICT_WEIGHT * pred[:, :, 1].sigmoid()
            best, idx = value.max(1)
            keep = best > 0
            rows = torch.arange(len(best), device=x.device)
            fit, r = candidates[rows[keep], idx[keep]], residual[rows[keep], idx[keep]]
            active = active[keep]
        else:
            order = torch.full((len(active),), depth, device=x.device, dtype=torch.long)
            seed, confidence = net.propose(raw[active], power[active], r.to(torch.complex64),
                                           prefix.float(), order)
            keep = confidence > (cutoff if depth == 0 else base.CONTINUATION)
            active = active[keep]
            if not len(active):
                break
            initial = torch.cat((prefix[keep], seed[keep, None].double()), 1)
            fit, _, r, _ = solver.fit(x[active], initial, iterations=base.REFINEMENT_STEPS)
        if not len(active):
            break
        p[active, :depth + 1] = fit
        k[active] = depth + 1
    return p, k


@torch.inference_mode()
def evaluate(out, parent, net, solver, cutoff, head, state, seen):
    reports, timings = {}, {}
    old_baseline = parent.parent / "pursuit_readout_gpu_v1" / "summary.json"
    ls_cut = json.loads(old_baseline.read_text())["cutoffs"]["LS"]
    for i, spec in enumerate(base.TEST):
        tag = spec["tag"]
        a = pursuit.population(spec, TEST_SEED + i)
        iq = joint.check_split(a, seen)
        direct, direct_count, _ = base.predict(net, solver, a["signals"], cutoff)
        chunks = []
        for lo in range(0, len(iq), base.BATCH):
            x = torch.as_tensor(a["signals"][lo:lo + base.BATCH], device=solver.device)
            chunks.append(tuple(v.cpu().numpy() for v in choose(net, solver, head, state, x, cutoff)))
        positions, n = (np.concatenate(v) for v in zip(*chunks))
        np.testing.assert_array_equal(n > 0, direct_count > 0)
        ls, rss = joint.fresh_ls(solver, a["signals"])
        k, _ = detection.ls_choices(rss, threshold=ls_cut)
        ls_position = np.nan_to_num(ls[np.arange(len(k)), (k - 1).clip(0)])
        arrays = dict(iq=iq, truth=a["truth"], truth_count=a["k"], snr=a["snr"],
                      LS_position=ls_position, LS_count=k, direct_position=direct, direct_count=direct_count,
                      rescored_position=positions, rescored_count=n)
        if tag == "fresh_pair":
            arrays["group"] = a["group"]
        metrics, scores, exact = {}, {}, {}
        for arm in ARMS:
            v, s = pursuit.summarize(a, arrays[arm + "_position"], arrays[arm + "_count"], tag)
            arrays[arm + "_counts"] = scores[arm] = v
            if s is not None:
                arrays[arm + "_strict"] = exact[arm] = s
        groups = pursuit.groups(a, tag)
        if tag != "noise":
            groups.update({f"K{int(k)}": a["k"] == k for k in np.unique(a["k"])})
        for label, mask in groups.items():
            metrics[label] = {arm: detection.summarize(v[mask]) for arm, v in scores.items()}
            for arm, s in exact.items():
                metrics[label][arm]["strict"] = int(s[mask].sum())
        if tag != "noise":
            metrics["paired_ci"] = {arm: joint.paired(scores["rescored"], scores[arm]) for arm in ARMS[:2]}
        reports[tag] = metrics
        np.savez_compressed(out / (tag + ".npz"), **arrays)
        print("evaluation", tag, metrics["all"], flush=True)
    original = joint.DetectionLS()
    for i, spec in enumerate(base.TEST):
        a = pursuit.population(dict(spec, n=12), TIMING_SEED + i)
        iq = joint.check_split(a, seen)
        elapsed = {name: [] for name in ARMS}
        for row, obs in enumerate(a["signals"]):
            for arm in np.roll(np.array(ARMS), row % 3):
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                signal = torch.as_tensor(obs[None], device=solver.device)
                if arm == "LS":
                    coords, rss = joint.fit_path(original, signal, max_components=base.MAX_ORDER)
                    count, _ = detection.ls_choices(rss, threshold=ls_cut)
                    _ = coords[0, max(int(count[0])-1, 0)]
                elif arm == "direct":
                    _ = tuple(v.cpu().numpy() for v in base.estimate(net, solver, signal, cutoff, base.CONTINUATION))
                else:
                    _ = tuple(v.cpu().numpy() for v in choose(net, solver, head, state, signal, cutoff))
                torch.cuda.synchronize()
                if row >= 4:
                    elapsed[arm].append((time.perf_counter_ns() - start) * 1e-6)
        timings[spec["tag"]] = dict(iq=iq[4:].tolist(), times_ms=elapsed)
        print("timing", spec["tag"], {k: float(np.median(v)) for k, v in elapsed.items()}, flush=True)
    return reports, timings, ls_cut


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "score"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(HEAD_SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    area = joint.base.AREA
    parent = area / "residual_aperture_network_gpu_v1"
    out = area / "residual_candidate_readout_gpu_v1"
    checkpoint = parent / "network.pt"
    parent_training = json.loads((parent / "training.json").read_text())
    assert parent_training["sources"] == base.path_identity()
    assert parent_training["weight_sha256"] == joint.data.digest(checkpoint)
    cutoff = json.loads((parent / "calibration.json").read_text())["cutoff"]
    solver = base.CachedDetectionLS()
    net = base.ResidualApertureNetwork().cuda().eval()
    net.load_state_dict(torch.load(checkpoint, map_location="cuda", weights_only=True))
    seen = existing_observations(parent)
    if args.stage == "train":
        out.mkdir(exist_ok=False)
        train(net, solver, cutoff, out, seen, parent)
        return
    path = out / "summary.json"
    if path.exists():
        raise FileExistsError(path)
    meta = json.loads((out / "training.json").read_text())
    assert meta["source_sha256"] == joint.data.digest(Path(__file__))
    assert meta["head_sha256"] == joint.data.digest(out / "head.pt")
    assert meta["parent_sha256"] == parent_training["weight_sha256"]
    hashes = (out / "train_iq.txt").read_text().splitlines()
    assert len(hashes) == len(set(hashes)) == meta["records"] and seen.isdisjoint(hashes)
    seen.update(hashes)
    state = torch.load(out / "head.pt", map_location="cuda", weights_only=True)
    head = model_head(len(state["mean"])).cuda().eval()
    head.load_state_dict(state["state"])
    results, timing, ls_cut = evaluate(out, parent, net, solver, cutoff, head, state, seen)
    path.write_text(json.dumps(dict(results=results, timing=timing, test_seed=TEST_SEED, test_specs=base.TEST,
        timing_seed=TIMING_SEED, ls_cutoff=ls_cut, cutoff=cutoff, gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        training=meta), indent=2))


if __name__ == "__main__":
    main()
