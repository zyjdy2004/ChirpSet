"""Train and compare a residual-conditioned selector over frozen learned proposals."""
import argparse
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import path_subset_shrinkage as reference
from rerun.k2_initial_jump_20261202 import residual_set_selector as ranker
from rerun.k2_initial_jump_20261202 import run_parallel_chirp_set as source
from rerun.k2_initial_jump_20261202.cached_detection_ls import CachedDetectionLS


joint, detection, pursuit = source.joint, source.detection, source.pursuit
SEEDS = dict(init=836581001, train=836581101, test=836581201, timing=836581301)
TRAIN, TEST = reference.TRAIN, reference.TEST
ARMS = ("LS", "shrink", "direct", "fixed_count", "learned_count")
RUN_NAME = "residual_set_selector_gpu_v1"
EPOCHS = 26
BATCH = 32


def spans(coords, target, size):
    delta = np.abs(coords[:, :, None] - target[:, None])
    dr = np.linalg.norm(delta / [64., 256.], axis=-1)
    tol = np.tile([.5, 2.], (len(coords), 1))
    pairs = size == 2
    if pairs.any():
        _, tol[pairs] = joint.data.truth_labels(target[pairs, :2])
    wide = dr < .05
    tight = (delta < tol[:, None, None]).all(-1)
    return wide, tight


@torch.inference_mode()
def training_steps(net, solver, signal, truth, sizes, rng):
    _, _, p, native, _, _ = net(signal.to(torch.complex64))
    motion = ranker.Projection(solver, signal, p.double(), native)
    modes = rng.integers(0, 3, len(p))
    other = rng.random((len(p), ranker.STEPS - 1)).argsort(axis=1)[:, :2] + 1
    wide, tight = spans(p.cpu().numpy(), truth, sizes)
    history = np.empty((len(p), ranker.STEPS), dtype=int)
    parts = []
    for depth in range(ranker.STEPS):
        feature, valid, residual_power = motion.features(depth)
        keep = (depth == 0) | (other == depth).any(1)
        need = keep | (modes == 2)
        target = np.zeros((*p.shape[:2], 2), dtype=bool)
        for i in np.flatnonzero(need & (sizes > 0)):
            ids = history[i, :depth]
            ids = ids[ids >= 0]
            target[i, :, 0] = ranker.marginal_matches(wide[i, :, :sizes[i]], ids)
            target[i, :, 1] = ranker.marginal_matches(tight[i, :, :sizes[i]], ids)
        parts.append((feature[keep].cpu().numpy().astype(np.float16), valid[keep].cpu().numpy(), target[keep]))
        policy = torch.as_tensor(modes, device=signal.device)
        label = torch.as_tensor(target, device=signal.device).float()
        priority = torch.where(policy[:, None] == 0, residual_power, feature[..., 4] + feature[..., 2])
        priority = priority + (policy[:, None] == 2) * (6 * label[..., 0] + 2 * label[..., 1])
        j = priority.masked_fill(~valid, -torch.inf).argmax(1)
        _, accepted = motion.commit(j, valid)
        history[:, depth] = torch.where(accepted, j, -1).cpu().numpy()
    return tuple(np.concatenate(v) for v in zip(*parts))


def collect(net, solver, out, seen):
    rng = np.random.default_rng(SEEDS["train"])
    blocks, hashes = [], []
    for i, spec in enumerate(TRAIN):
        a = pursuit.population(spec, SEEDS["train"] + i)
        hashes.extend(joint.check_split(a, seen))
        for lo in range(0, len(a["k"]), BATCH):
            batch = slice(lo, lo + BATCH)
            x = torch.as_tensor(a["signals"][batch], device=solver.device)
            blocks.append(training_steps(net, solver, x, a["truth"][batch], a["k"][batch], rng))
        print("contexts", spec["tag"], len(a["k"]) * 3, flush=True)
    (out / "train_iq.txt").write_text("\n".join(hashes) + "\n")
    return tuple(np.concatenate(v) for v in zip(*blocks))


def train(net, solver, out, seen, provenance):
    x, mask, label = (torch.from_numpy(v).to(solver.device) for v in collect(net, solver, out, seen))
    model = ranker.ResidualSetSelector().to(solver.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00075, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.00008)
    history = []
    for epoch in range(EPOCHS):
        total = torch.zeros((), device=x.device)
        for ids in torch.randperm(len(x), device=x.device).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = ranker.objective(model, x[ids].float(), mask[ids], label[ids].float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach() * len(ids)
        schedule.step()
        history.append(float(total / len(x)))
        print("epoch", epoch + 1, history[-1], flush=True)
    model_path = out / "head.pt"
    torch.save(model.state_dict(), model_path)
    detection.dump(out / "training.json", dict(
        specs=TRAIN, contexts=len(x), candidates=x.shape[1], features=x.shape[2],
        losses=history, epochs=EPOCHS, seeds=SEEDS, params=sum(p.numel() for p in model.parameters()),
        provenance=provenance, head_sha256=joint.data.digest(model_path)))


@torch.inference_mode()
def predict(net, selector, solver, wave, threshold, arms):
    _, _, coords, native, rank, expected = net(wave.to(torch.complex64))
    ranks = net.ranks
    value, count = (2 * expected - detection.RATIO * ranks).max(1)
    count = (count + 1) * (value > threshold)
    outputs = {}
    if "direct" in arms:
        direct = coords.gather(1, rank[..., None].expand(-1, -1, 2))
        direct = direct.masked_fill(ranks[None, :, None] > count[:, None, None], 0.)
        outputs["direct"] = source.refine(solver, wave, direct, count), count
    active = (count > 0).nonzero().flatten()
    if any(a in arms for a in ("fixed_count", "learned_count")):
        if len(active):
            selected, fixed, learned = ranker.select(selector, solver, wave[active],
                                                    coords[active].double(), native[active],
                                                    count[active], detection.RATIO)
        for arm, k in (("fixed_count", fixed if len(active) else None),
                       ("learned_count", learned if len(active) else None)):
            if arm not in arms:
                continue
            p = wave.real.new_zeros(len(wave), len(ranks), 2)
            n = torch.zeros_like(count)
            if len(active):
                p[active] = selected.masked_fill(ranks[None, :, None] > k[:, None, None], 0.)
                n[active] = k
            outputs[arm] = source.refine(solver, wave, p, n), n
    return outputs


def score(data, pop, tag):
    events = {}
    for arm in ARMS:
        c, strict = pursuit.summarize(pop, data[f"{arm}_position"], data[f"{arm}_count"], tag)
        data[f"{arm}_counts"] = c
        if strict is not None:
            data[f"{arm}_strict"] = strict
        events[arm] = c, strict
    masks = pursuit.groups(pop, tag)
    if tag != "noise":
        masks.update({f"K{k}": pop["k"] == k for k in np.unique(pop["k"])})
    report = {}
    for group, mask in masks.items():
        report[group] = {}
        for arm, (counts, strict) in events.items():
            s = detection.summarize(counts[mask])
            if strict is not None:
                s["strict"] = int(strict[mask].sum())
            report[group][arm] = s
    if tag != "noise":
        report["paired_ci"] = {arm: {ref: joint.paired(events[arm][0], events[ref][0]) for ref in ARMS[:i]}
                               for i, arm in enumerate(ARMS) if i >= 2}
    return report


@torch.inference_mode()
def evaluate(net, selector, env, shrink_model, shrink_state, threshold, out, seen):
    solver, parent = env[1], env[-1]
    reports = {}
    for i, spec in enumerate(TEST):
        tag = spec["tag"]
        pop = pursuit.population(spec, SEEDS["test"] + i)
        iq = joint.check_split(pop, seen)
        p, rss = joint.fresh_ls(solver, pop["signals"])
        k, _ = detection.ls_choices(rss, threshold=parent["ls_cutoff"])
        data = dict(iq=iq, truth=pop["truth"], truth_count=pop["k"], snr=pop["snr"],
                    LS_position=np.nan_to_num(p[np.arange(len(k)), (k - 1).clip(0)]), LS_count=k)
        if tag == "fresh_pair":
            data["group"] = pop["group"]
        accum = {arm: [] for arm in ARMS[1:]}
        for x in torch.as_tensor(pop["signals"], device=solver.device).split(BATCH):
            parts = reference.predict(env, shrink_model, shrink_state, x, ("shrink",))
            parts.update(predict(net, selector, solver, x, threshold, ARMS[2:]))
            for arm, (pred, count) in parts.items():
                accum[arm].append((pred.cpu().numpy(), count.cpu().numpy()))
        for arm, items in accum.items():
            data[f"{arm}_position"], data[f"{arm}_count"] = [np.concatenate(v) for v in zip(*items)]
        for arm in ARMS[3:]:
            np.testing.assert_array_equal(data[f"{arm}_count"] > 0, data["direct_count"] > 0)
        np.testing.assert_array_equal(data["fixed_count_count"], data["direct_count"])
        reports[tag] = score(data, pop, tag)
        np.savez_compressed(out / f"{tag}.npz", **data)
        print("evaluation", tag, reports[tag]["all"], flush=True)
    return reports


@torch.inference_mode()
def benchmark(net, selector, env, shrink_model, shrink_state, threshold, seen):
    solver, parent = env[1], env[-1]
    raw = joint.DetectionLS()
    permutations = tuple(itertools.permutations(ARMS))
    timing = {}
    for i, spec in enumerate(TEST):
        a = pursuit.population(dict(spec, n=12), SEEDS["timing"] + i)
        iq = joint.check_split(a, seen)
        elapsed = {arm: [] for arm in ARMS}
        for j, observation in enumerate(a["signals"]):
            for arm in permutations[j % len(permutations)]:
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                x = torch.as_tensor(observation[None], device=solver.device)
                if arm == "LS":
                    reference.arbitration.ls_output(raw, x, parent["ls_cutoff"])
                elif arm == "shrink":
                    tuple(v.cpu().numpy() for v in reference.predict(env, shrink_model, shrink_state, x, (arm,))[arm])
                else:
                    tuple(v.cpu().numpy() for v in predict(net, selector, solver, x, threshold, (arm,))[arm])
                torch.cuda.synchronize()
                if j >= 4:
                    elapsed[arm].append((time.perf_counter_ns() - start) * 1e-6)
        timing[spec["tag"]] = dict(iq=iq[4:].tolist(), times_ms=elapsed)
        print("timing", spec["tag"], {arm: float(np.median(v)) for arm, v in elapsed.items()}, flush=True)
    return timing


def setup(root):
    seen = source.prior_splits(root)
    for name in (source.RUN_NAME, "parallel_chirp_canonical_gpu_v1", reference.RUN_NAME):
        folder = root / name
        seen.update((folder / "train_iq.txt").read_text().splitlines())
        m = json.loads((folder / "summary.json").read_text())
        for tag in m["results"]:
            with np.load(folder / f"{tag}.npz") as data:
                seen.update(data["iq"])
        for block in m["timing"].values():
            seen.update(block["iq"])
        if (folder / "calibration.npz").exists():
            with np.load(folder / "calibration.npz") as data:
                seen.update(data["iq"])
    folder = root / source.RUN_NAME
    meta = json.loads((folder / "summary.json").read_text())
    weight = folder / "network.pt"
    sha = joint.data.digest(weight)
    assert sha == meta["training"]["weight_sha256"]
    model = source.architecture.ParallelChirpSet().cuda().eval()
    model.load_state_dict(torch.load(weight, map_location="cuda", weights_only=True))
    return model, seen, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "score"))
    args = parser.parse_args()
    torch.manual_seed(SEEDS["init"])
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = joint.base.AREA
    out = root / RUN_NAME
    net, seen, meta = setup(root)
    provenance = {Path(__file__).name: joint.data.digest(Path(__file__)),
                  Path(ranker.__file__).name: joint.data.digest(Path(ranker.__file__)),
                  "network.pt": meta["training"]["weight_sha256"]}
    if args.stage == "train":
        out.mkdir(exist_ok=False)
        train(net, CachedDetectionLS(), out, seen, provenance)
        return
    output = out / "summary.json"
    if output.exists():
        raise FileExistsError(output)
    training = json.loads((out / "training.json").read_text())
    assert training["provenance"] == provenance
    weight = out / "head.pt"
    assert training["head_sha256"] == joint.data.digest(weight)
    *env, other = reference.study.setup(root)
    seen.update(other)
    hashes = (out / "train_iq.txt").read_text().splitlines()
    assert len(hashes) == len(set(hashes)) == sum(s["n"] for s in TRAIN) and seen.isdisjoint(hashes)
    seen.update(hashes)
    selector = ranker.ResidualSetSelector().cuda().eval()
    selector.load_state_dict(torch.load(weight, map_location="cuda", weights_only=True))
    shrink_folder = root / reference.RUN_NAME
    shrink_weight = shrink_folder / "head.pt"
    shrink_meta = json.loads((shrink_folder / "training.json").read_text())
    assert joint.data.digest(shrink_weight) == shrink_meta["head_sha256"]
    assert shrink_meta["path_sha256"] == env[-1]["training"]["head_sha256"]
    shrink_state = torch.load(shrink_weight, map_location="cuda", weights_only=True)
    shrink_model = reference.model_from_width(shrink_meta["width"]).cuda().eval()
    shrink_model.load_state_dict(shrink_state["state"])
    threshold = meta["calibration"]["cutoff"]
    results = evaluate(net, selector, env, shrink_model, shrink_state, threshold, out, seen)
    timing = benchmark(net, selector, env, shrink_model, shrink_state, threshold, seen)
    detection.dump(output, dict(training=training, results=results, timing=timing, specs=TEST,
                                cutoff=threshold, ls_cutoff=env[-1]["ls_cutoff"],
                                shrink_sha256=shrink_meta["head_sha256"], gpu=os.environ["CUDA_VISIBLE_DEVICES"]))


if __name__ == "__main__":
    main()
