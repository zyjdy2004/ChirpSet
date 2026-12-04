"""Compare signal admission rules at the same calibrated noise exceedance rate."""
import argparse
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rerun.k2_initial_jump_20261202 import residual_path_readout as path


base, joint, detection, pursuit = path.base, path.joint, path.detection, path.pursuit
HEAD_SEED = 836573001
TRAIN_SEED = 836573101
CAL_SEED = 836573201
TEST_SEED = 836573301
TIME_SEED = 836573401
EPOCHS = 36
TRAIN = (
    dict(tag="fresh_pair", n=6144),
    dict(tag="imbalance", n=3072, k=[1, 10], snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="mixed", n=3072, k=[1, 10], snr=[-15, 30]),
    dict(tag="K3_imbalance", n=2048, k=3, snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="noise", n=6144, k=0),
)
ORDER = ("fresh_pair", "noise", "imbalance", "mixed", "K3_balanced", "K3_imbalance")
SIZE = {"fresh_pair": 1536, "noise": 1024}
TEST = tuple(dict(s, n=SIZE.get(tag, s["n"])) for tag in ORDER for s in base.TEST if s["tag"] == tag)
ARMS = ("LS", "original", "learned")


class Admission(nn.Module):
    def __init__(self, widths):
        super().__init__()
        one, pair = widths
        self.pair = nn.Sequential(nn.Linear(pair, 56), nn.LayerNorm(56), nn.SiLU(),
                                  nn.Linear(56, 40), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(80 + one, 64), nn.LayerNorm(64), nn.SiLU(),
                                  nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, single, pairs):
        h = self.pair(pairs)
        return self.head(torch.cat((single, h.mean(1), h.amax(1)), dim=1)).squeeze(1)


def amplitude_agreement(solver, x, p):
    """Evaluate amplitudes fitted on three interleaved folds in the fourth.

    Coordinates remain fixed at their whole-observation estimates. This is a
    feature of amplitude consistency, not a held-out coordinate fit.
    """
    atoms = solver.atoms(p)
    gram = atoms.mH @ atoms
    drive = atoms.mH @ x[..., None]
    load = torch.eye(p.shape[1], device=x.device, dtype=x.dtype) * .096
    scores = []
    for start in range(4):
        held = atoms[:, start::4]
        response = x[:, start::4]
        fit = torch.linalg.solve(gram - held.mH @ held + load,
                                 drive - held.mH @ response[..., None])
        predicted = (held @ fit)[..., 0]
        energy = response.abs().square().sum(1).clamp_min(1e-16)
        difference = energy - (response - predicted).abs().square().sum(1)
        scores.append((difference / energy).asinh())
    z = torch.stack(scores, 1)
    return torch.stack((z.mean(1), z.amin(1), z.amax(1), z.std(1, unbiased=False)), 1).float()


@torch.inference_mode()
def first_score(net, x):
    x = x.to(torch.complex64)
    field, power = net.raw_field(x)
    seed, score = net.propose(field, power, x, x.real.new_empty((len(x), 0, 2)),
                              torch.zeros(len(x), device=x.device, dtype=torch.long))
    return field, power, seed, score


@torch.inference_mode()
def proposals(net, solver, x):
    field, power, seed, score = first_score(net, x)
    p, a, r, _ = solver.fit(x, seed[:, None].double(), iterations=base.REFINEMENT_STEPS)
    pairs, _, feature = path.short.bank(net, solver, x, field, power, r, p)
    noise = r.abs().square().mean(1).clamp_min(1e-16)
    x1 = torch.stack((score, field.flatten(1).amax(1), (noise / power).log(),
                      (a[:, 0].abs().square() / noise).log1p()), dim=1).float()
    x1 = torch.cat((x1, amplitude_agreement(solver, x, p)), dim=1)
    xx = x[:, None].expand(-1, pairs.shape[1], -1).flatten(0, 1)
    consistency = amplitude_agreement(solver, xx, pairs.flatten(0, 1)).reshape(len(x), 8, 4)
    return x1, torch.cat((feature, consistency), dim=2), p, pairs, score


def matchable(single, pairs, truth, true_count):
    p = np.concatenate((single, pairs.reshape(len(pairs), -1, 2)), axis=1)
    distance = np.linalg.norm((p[:, :, None] - truth[:, None]) / [64., 256.], axis=-1)
    exists = np.arange(10) < true_count[:, None]
    return ((distance < .05) & exists[:, None]).any(axis=(1, 2)).astype(np.float32)


def batch_features(net, solver, a, target):
    x1, x2, labels, old = [], [], [], []
    for lo in range(0, len(a["signals"]), base.BATCH):
        rows = slice(lo, lo + base.BATCH)
        x = torch.as_tensor(a["signals"][rows], device=solver.device)
        one, pairs, p, candidate, score = proposals(net, solver, x)
        x1.append(one.cpu().numpy())
        x2.append(pairs.cpu().numpy())
        old.append(score.cpu().numpy())
        if target:
            labels.append(matchable(p.cpu().numpy(), candidate.cpu().numpy(), a["truth"][rows], a["k"][rows]))
    y = np.concatenate(labels) if target else None
    return np.concatenate(x1), np.concatenate(x2), np.concatenate(old), y


def learn(net, solver, out, seen, parent_hash, path_hash):
    arrays, hashes = [], []
    for i, spec in enumerate(TRAIN):
        a = pursuit.population(spec, TRAIN_SEED + i)
        hashes.extend(joint.check_split(a, seen))
        one, pairs, _, target = batch_features(net, solver, a, target=True)
        arrays.append((one, pairs, target))
        print("admission examples", spec["tag"], len(target), int(target.sum()), flush=True)
    (out / "train_iq.txt").write_text("\n".join(hashes) + "\n")
    one, pairs, target = (np.concatenate(v) for v in zip(*arrays))
    np.savez_compressed(out / "training_features.npz", single=one, pairs=pairs, matchable=target)
    x, q, y = base.tensors((one, pairs, target), solver.device)
    stats = dict(mean1=x.mean(0), scale1=x.std(0).clamp_min(.001),
                 mean2=q.mean((0, 1)), scale2=q.std((0, 1)).clamp_min(.001))
    x = (x - stats["mean1"]) / stats["scale1"]
    q = (q - stats["mean2"]) / stats["scale2"]
    head = Admission((x.shape[-1], q.shape[-1])).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.001)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.0001)
    loss = []
    for epoch in range(EPOCHS):
        total = torch.zeros((), device=x.device)
        for ids in torch.randperm(len(y), device=x.device).split(256):
            opt.zero_grad(set_to_none=True)
            err = F.binary_cross_entropy_with_logits(head(x[ids], q[ids]), y[ids])
            err.backward()
            opt.step()
            total += err.detach() * len(ids)
        decay.step()
        loss.append(float(total / len(y)))
        if not np.isfinite(loss[-1]):
            raise FloatingPointError("Nonfinite admission loss")
        if (epoch + 1) % 4 == 0:
            print("epoch", epoch + 1, loss[-1], flush=True)
    torch.save(dict(state=head.state_dict(), **stats), out / "head.pt")
    (out / "training.json").write_text(json.dumps(dict(
        source_sha256=joint.data.digest(Path(__file__)), parent_sha256=parent_hash, path_sha256=path_hash,
        head_sha256=joint.data.digest(out / "head.pt"), loss=loss, seed=TRAIN_SEED, records=len(y),
        populations=TRAIN, positive=int(target.sum()), parameters=sum(p.numel() for p in head.parameters())),
        indent=2))


@torch.inference_mode()
def classifier(model, state, one, pairs):
    return model((one - state["mean1"]) / state["scale1"], (pairs - state["mean2"]) / state["scale2"])


@torch.inference_mode()
def scores(net, solver, head, state, a):
    one, pairs, old, _ = batch_features(net, solver, a, target=False)
    values = []
    for i in range(0, len(old), 256):
        x, q = base.tensors((one[i:i + 256], pairs[i:i + 256]), solver.device)
        values.append(classifier(head, state, x, q).cpu().numpy())
    return old, np.concatenate(values)


@torch.inference_mode()
def calibrate(net, solver, head, state, out, seen):
    a = pursuit.population(dict(tag="calibration_noise", n=4096, k=0), CAL_SEED)
    iq = joint.check_split(a, seen)
    old, new = scores(net, solver, head, state, a)
    np.savez_compressed(out / "calibration.npz", iq=iq, original=old, learned=new)
    values = {"original": detection.cutoff(old), "learned": detection.cutoff(new)}
    print("equal nominal false alarm calibration", values, flush=True)
    return values


@torch.inference_mode()
def union_positions(a, mask, net, solver, reader, reader_state):
    position = np.zeros((len(mask), 10, 2))
    count = np.zeros(len(mask), dtype=np.int64)
    ids = np.flatnonzero(mask)
    for i in range(0, len(ids), base.BATCH):
        rows = ids[i:i + base.BATCH]
        x = torch.as_tensor(a["signals"][rows], device=solver.device)
        p, k, _ = path.select(net, solver, reader, reader_state, x, -np.inf)
        position[rows], count[rows] = p.cpu().numpy(), k.cpu().numpy()
    np.testing.assert_array_equal(mask, count > 0)
    return position, count


def evaluate(net, solver, head, state, reader, reader_state, threshold, ls_cut, out, seen):
    result = {}
    for i, spec in enumerate(TEST):
        tag = spec["tag"]
        a = pursuit.population(spec, TEST_SEED + i)
        iq = joint.check_split(a, seen)
        scores_old, scores_new = scores(net, solver, head, state, a)
        masks = {"original": scores_old > threshold["original"]["cutoff"],
                 "learned": scores_new > threshold["learned"]["cutoff"]}
        p, k = union_positions(a, masks["original"] | masks["learned"], net, solver, reader, reader_state)
        ls, rss = joint.fresh_ls(solver, a["signals"])
        ls_k, ls_score = detection.ls_choices(rss, threshold=ls_cut)
        arrays = dict(iq=iq, truth=a["truth"], truth_count=a["k"], snr=a["snr"],
                      original_score=scores_old, learned_score=scores_new, LS_score=ls_score,
                      LS_count=ls_k, LS_position=np.nan_to_num(ls[np.arange(len(ls_k)), (ls_k - 1).clip(0)]))
        for arm, mask in masks.items():
            arrays[f"{arm}_position"] = np.where(mask[:, None, None], p, 0.)
            arrays[f"{arm}_count"] = np.where(mask, k, 0)
        if tag == "fresh_pair":
            arrays["group"] = a["group"]
        rows, flags = {}, {}
        for arm in ARMS:
            rv, strict = pursuit.summarize(a, arrays[f"{arm}_position"], arrays[f"{arm}_count"], tag)
            arrays[f"{arm}_counts"] = rows[arm] = rv
            if strict is not None:
                arrays[f"{arm}_strict"] = flags[arm] = strict
        metrics = {}
        groups = pursuit.groups(a, tag)
        if tag != "noise":
            groups.update({f"K{int(k0)}": a["k"] == k0 for k0 in np.unique(a["k"])})
        for label, mask in groups.items():
            metrics[label] = {arm: detection.summarize(rv[mask]) for arm, rv in rows.items()}
            for arm, strict in flags.items():
                metrics[label][arm]["strict"] = int(strict[mask].sum())
        if tag != "noise":
            metrics["paired_ci"] = {arm: joint.paired(rows["learned"], rows[arm]) for arm in ARMS[:2]}
        result[tag] = metrics
        np.savez_compressed(out / f"{tag}.npz", **arrays)
        print("evaluation", tag, metrics["all"], flush=True)
    return result


@torch.inference_mode()
def time_arms(net, solver, head, state, reader, reader_state, thresholds, ls_cut, seen):
    original = joint.DetectionLS()
    result = {}
    permutations = tuple(itertools.permutations(ARMS))
    for i, spec in enumerate(TEST):
        a = pursuit.population(dict(spec, n=12), TIME_SEED + i)
        iq = joint.check_split(a, seen)
        timings = {arm: [] for arm in ARMS}
        for row, obs in enumerate(a["signals"]):
            for arm in permutations[row % len(permutations)]:
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                x = torch.as_tensor(obs[None], device=solver.device)
                if arm == "LS":
                    p, rss = joint.fit_path(original, x, max_components=base.MAX_ORDER)
                    k, _ = detection.ls_choices(rss, threshold=ls_cut)
                    _ = p[0, max(int(k[0])-1, 0)]
                elif arm == "original":
                    _ = tuple(t.cpu().numpy() for t in path.select(
                        net, solver, reader, reader_state, x, thresholds[arm]["cutoff"]))
                else:
                    one, pairs, _, _, _ = proposals(net, solver, x)
                    use = classifier(head, state, one, pairs) > thresholds[arm]["cutoff"]
                    if bool(use[0]):
                        _ = tuple(t.cpu().numpy() for t in path.select(net, solver, reader, reader_state, x, -np.inf))
                torch.cuda.synchronize()
                if row >= 4:
                    timings[arm].append((time.perf_counter_ns() - start) * 1e-6)
        result[spec["tag"]] = dict(iq=iq[4:].tolist(), times_ms=timings)
        print("timing", spec["tag"], {k: float(np.median(v)) for k, v in timings.items()}, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "score"))
    args = parser.parse_args()
    torch.manual_seed(HEAD_SEED)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = joint.base.AREA
    parent = root / "residual_aperture_network_gpu_v1"
    reader_path = root / "residual_path_readout_gpu_v1"
    out = root / "low_snr_presence_readout_gpu_v1"
    baseline = root / "pursuit_readout_gpu_v1" / "summary.json"
    parent_hash = joint.data.digest(parent / "network.pt")
    reader_hash = joint.data.digest(reader_path / "head.pt")
    pmeta = json.loads((parent / "training.json").read_text())
    rmeta = json.loads((reader_path / "training.json").read_text())
    assert pmeta["weight_sha256"] == rmeta["parent_sha256"] == parent_hash
    assert rmeta["head_sha256"] == reader_hash
    assert rmeta["source_sha256"] == joint.data.digest(Path(path.__file__))
    net = base.ResidualApertureNetwork().cuda().eval()
    net.load_state_dict(torch.load(parent / "network.pt", map_location="cuda", weights_only=True))
    solver = base.CachedDetectionLS()
    seen = path.all_seen(parent, root / "residual_candidate_readout_gpu_v1")
    seen.update((reader_path / "train_iq.txt").read_text().splitlines())
    if args.stage == "train":
        out.mkdir(exist_ok=False)
        learn(net, solver, out, seen, parent_hash, reader_hash)
        return
    summary = out / "summary.json"
    if summary.exists():
        raise FileExistsError(summary)
    prior_summary = json.loads((reader_path / "summary.json").read_text())
    for spec in prior_summary["test_specs"]:
        with np.load(reader_path / f"{spec['tag']}.npz") as z:
            seen.update(z["iq"])
    for arm in prior_summary["timing"].values():
        seen.update(arm["iq"])
    training = json.loads((out / "training.json").read_text())
    assert (training["parent_sha256"], training["path_sha256"]) == (parent_hash, reader_hash)
    assert training["source_sha256"] == joint.data.digest(Path(__file__))
    assert training["head_sha256"] == joint.data.digest(out / "head.pt")
    hashes = (out / "train_iq.txt").read_text().splitlines()
    assert len(hashes) == len(set(hashes)) == training["records"] and seen.isdisjoint(hashes)
    seen.update(hashes)
    state = torch.load(out / "head.pt", map_location="cuda", weights_only=True)
    head = Admission((len(state["mean1"]), len(state["mean2"]))).cuda().eval()
    head.load_state_dict(state["state"])
    rs = torch.load(reader_path / "head.pt", map_location="cuda", weights_only=True)
    reader = path.Readout(len(rs["mean"])).cuda().eval()
    reader.load_state_dict(rs["state"])
    threshold = calibrate(net, solver, head, state, out, seen)
    ls_cut = json.loads(baseline.read_text())["cutoffs"]["LS"]
    results = evaluate(net, solver, head, state, reader, rs, threshold, ls_cut, out, seen)
    timing = time_arms(net, solver, head, state, reader, rs, threshold, ls_cut, seen)
    summary.write_text(json.dumps(dict(training=training, calibration=threshold, results=results,
        timing=timing, test_specs=TEST, test_seed=TEST_SEED, calibration_seed=CAL_SEED,
        timing_seed=TIME_SEED, ls_cutoff=ls_cut, baseline_source=joint.data.digest(baseline),
        gpu=os.environ["CUDA_VISIBLE_DEVICES"]), indent=2))


if __name__=="__main__":
    main()
