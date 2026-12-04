"""Train and score the parallel chirp-set network on disjoint observations."""
import argparse
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import order_geometry_readout as study
from rerun.k2_initial_jump_20261202 import parallel_chirp_set as architecture


joint, pursuit, detection = study.joint, study.pursuit, study.detection
SEEDS = dict(init=836579001, train=836579101, calibration=836579201,
             test=836579301, timing=836579401)
TRAIN = (
    dict(tag="fresh_pair", n=12288),
    dict(tag="mixed", n=8192, k=[1, 10], snr=[-15, 30]),
    dict(tag="imbalance", n=8192, k=[1, 10], snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="K3_imbalance", n=4096, k=3, snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="K3_imbalance_mid", n=4096, k=3, snr=[0, 10], amp=[.1, 1.]),
    dict(tag="K3_balanced", n=4096, k=3, snr=[-15, 30]),
    dict(tag="singleton", n=4096, k=1, snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="noise", n=4096, k=0),
)
TEST = study.TEST
ARMS = ("LS", "path", "direct", "refined")
EPOCHS, BATCH, STEPS = 32, 64, 8
CALIBRATION = dict(tag="calibration_noise", n=4096, k=0)
RUN_NAME = "parallel_chirp_set_gpu_v1"


def prior_splits(root):
    seen = set()
    for name in ("residual_aperture_network", "residual_candidate_readout",
                 "residual_path_readout", "low_snr_presence_readout",
                 "order_geometry_readout", "fixed_order_geometry",
                 "path_ls_arbitration", "fold_stability_readout"):
        folder = root / f"{name}_gpu_v1"
        for text in folder.glob("*train_iq.txt"):
            seen.update(text.read_text().splitlines())
        summary = json.loads((folder / "summary.json").read_text())
        for tag in summary["results"]:
            with np.load(folder / f"{tag}.npz") as data:
                seen.update(data["iq"])
        for group in summary["timing"].values():
            seen.update(group["iq"])
        for archive in folder.glob("*calibration*.npz"):
            with np.load(archive) as data:
                seen.update(data["iq"])
    return seen


def sources():
    return {p.name: joint.data.digest(p) for p in (Path(__file__), Path(architecture.__file__))}


def train(model, output, seen):
    context, fingerprints = [], []
    for i, spec in enumerate(TRAIN):
        pop = pursuit.population(spec, SEEDS["train"] + i)
        fingerprints.extend(joint.check_split(pop, seen))
        context.append(tuple(pop[key] for key in ("signals", "truth", "k")))
        print("generated", spec["tag"], len(pop["k"]), flush=True)
    x, p, k = [torch.as_tensor(np.concatenate(v), device="cuda", dtype=dtype)
               for v, dtype in zip(zip(*context), (torch.complex64, torch.float32, torch.int64))]
    _, covered = architecture.dense_targets(p, k)
    dense_overflow = int(k.sum() - covered.sum())
    print("dense capacity", int(k.sum()), "overflow", dense_overflow, flush=True)
    (output / "train_iq.txt").write_text("\n".join(fingerprints) + "\n")
    params = sum(v.numel() for v in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008, weight_decay=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.00006)
    history = []
    for epoch in range(EPOCHS):
        total = torch.zeros((), device=x.device)
        for batch, rows in enumerate(torch.randperm(len(k), device=x.device).split(BATCH)):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = architecture.objective(model, x[rows], p[rows], k[rows])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach() * len(rows)
            if epoch == 0 and batch in (0, 31, 127):
                print("initial batch", batch, float(loss), flush=True)
        schedule.step()
        history.append(float(total / len(k)))
        print("epoch", epoch + 1, history[-1], flush=True)
    weight = output / "network.pt"
    torch.save(model.state_dict(), weight)
    detection.dump(output / "training.json", dict(
        records=len(k), specs=TRAIN, epochs=EPOCHS, batch=BATCH, params=params,
        dense_overflow=dense_overflow, loss=history, seeds=SEEDS, sources=sources(),
        weight_sha256=joint.data.digest(weight)))


@torch.inference_mode()
def calibrate(model, output, seen):
    pop = pursuit.population(CALIBRATION, SEEDS["calibration"])
    iq = joint.check_split(pop, seen)
    score = np.concatenate([model.estimate(x, 0.)[2].cpu().numpy()
                            for x in torch.as_tensor(pop["signals"], device="cuda",
                                                     dtype=torch.complex64).split(BATCH)])
    threshold = detection.cutoff(score)["cutoff"]
    np.savez_compressed(output / "calibration.npz", iq=iq, score=score)
    report = dict(cutoff=threshold, exceedances=int((score > threshold).sum()), n=len(iq))
    detection.dump(output / "calibration.json", report)
    return report


def refine(solver, x, direct, count):
    result = direct.to(x.real)
    for k in torch.unique(count).cpu().tolist():
        if k:
            mask = count == k
            result[mask, :k] = solver.fit(x[mask], result[mask, :k], iterations=STEPS)[0]
    return result


@torch.inference_mode()
def evaluate(model, frozen, output, seen, threshold):
    net, solver, reader, state, prior = frozen
    reports = {}
    for i, spec in enumerate(TEST):
        tag = spec["tag"]
        pop = pursuit.population(spec, SEEDS["test"] + i)
        iq = joint.check_split(pop, seen)
        accum = []
        oscillations = torch.as_tensor(pop["signals"], device=solver.device, dtype=torch.complex128)
        for x in oscillations.split(BATCH // 2):
            p, k, presence = model.estimate(x.to(torch.complex64), threshold)
            refined = refine(solver, x, p, k)
            control, control_k = study.path.select(net, solver, reader, state, x, prior["cutoff"])
            accum.append(tuple(v.cpu().numpy() for v in (p, k, presence, refined, control, control_k)))
        p, k, presence, fitted, path, path_k = [np.concatenate(v) for v in zip(*accum)]
        ls, rss = joint.fresh_ls(solver, pop["signals"])
        ls_k, _ = detection.ls_choices(rss, threshold=prior["ls_cutoff"])
        arrays = dict(iq=iq, truth=pop["truth"], truth_count=pop["k"], snr=pop["snr"],
                      presence=presence, direct_position=p, direct_count=k, refined_position=fitted,
                      refined_count=k, path_position=path, path_count=path_k, LS_count=ls_k,
                      LS_position=np.nan_to_num(ls[np.arange(len(ls_k)), (ls_k - 1).clip(0)]))
        if tag == "fresh_pair":
            arrays["group"] = pop["group"]
        cases = {}
        for arm in ARMS:
            rows, strict = pursuit.summarize(pop, arrays[f"{arm}_position"], arrays[f"{arm}_count"], tag)
            arrays[f"{arm}_counts"] = rows
            if strict is not None:
                arrays[f"{arm}_strict"] = strict
            cases[arm] = rows, strict
        masks = pursuit.groups(pop, tag)
        if tag != "noise":
            masks.update({f"K{n}": pop["k"] == n for n in np.unique(pop["k"])})
        result = {}
        for label, mask in masks.items():
            result[label] = {}
            for arm, (rows, strict) in cases.items():
                result[label][arm] = detection.summarize(rows[mask])
                if strict is not None:
                    result[label][arm]["strict"] = int(strict[mask].sum())
        if tag != "noise":
            result["paired_ci"] = {arm: {ref: joint.paired(cases[arm][0], cases[ref][0])
                                         for ref in ARMS[:ARMS.index(arm)]} for arm in ARMS[2:]}
        np.savez_compressed(output / f"{tag}.npz", **arrays)
        reports[tag] = result
        print("evaluation", tag, result["all"], flush=True)
    return reports


@torch.inference_mode()
def benchmark(model, frozen, seen, threshold):
    net, solver, reader, state, prior = frozen
    raw = joint.DetectionLS()
    permutations = list(itertools.permutations(ARMS))
    timing = {}
    for i, spec in enumerate(TEST):
        pop = pursuit.population(dict(spec, n=12), SEEDS["timing"] + i)
        iq = joint.check_split(pop, seen)
        elapsed = {arm: [] for arm in ARMS}
        for row, observation in enumerate(pop["signals"]):
            for arm in permutations[row % len(permutations)]:
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                x = torch.as_tensor(observation[None], device=solver.device, dtype=torch.complex128)
                if arm == "LS":
                    p, rss = joint.fit_path(raw, x, max_components=architecture.MAX_ORDER)
                    k, _ = detection.ls_choices(rss, threshold=prior["ls_cutoff"])
                    _ = p[0, max(0, int(k[0]) - 1)]
                elif arm == "path":
                    _ = tuple(v.cpu().numpy() for v in study.path.select(net, solver, reader, state, x, prior["cutoff"]))
                else:
                    p, k, _ = model.estimate(x.to(torch.complex64), threshold)
                    if arm == "refined":
                        p = refine(solver, x, p, k)
                    _ = p.cpu().numpy(), k.cpu().numpy()
                torch.cuda.synchronize()
                if row >= 4:
                    elapsed[arm].append((time.perf_counter_ns() - start) * 1e-6)
        timing[spec["tag"]] = dict(iq=iq[4:].tolist(), times_ms=elapsed)
        print("timing", spec["tag"], {arm: float(np.median(v)) for arm, v in elapsed.items()}, flush=True)
    return timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "score"))
    args = parser.parse_args()
    torch.manual_seed(SEEDS["init"])
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert architecture.F1_RATIO == detection.RATIO
    root = joint.base.AREA
    out = root / RUN_NAME
    seen = prior_splits(root)
    model = architecture.ParallelChirpSet().cuda()
    if args.stage == "train":
        out.mkdir(exist_ok=False)
        train(model, out, seen)
        return
    summary = out / "summary.json"
    if summary.exists():
        raise FileExistsError(summary)
    training = json.loads((out / "training.json").read_text())
    weight = out / "network.pt"
    assert training["sources"] == sources() and training["weight_sha256"] == joint.data.digest(weight)
    model.load_state_dict(torch.load(weight, map_location="cuda", weights_only=True))
    model.eval()
    *frozen, prior_seen = study.setup(root)
    seen.update(prior_seen)
    ids = (out / "train_iq.txt").read_text().splitlines()
    assert len(ids) == len(set(ids)) == training["records"] and seen.isdisjoint(ids)
    seen.update(ids)
    cal = calibrate(model, out, seen)
    results = evaluate(model, frozen, out, seen, cal["cutoff"])
    timing = benchmark(model, frozen, seen, cal["cutoff"])
    detection.dump(summary, dict(training=training, calibration=cal, specs=TEST, results=results,
                                 timing=timing, ls_cutoff=frozen[4]["ls_cutoff"], path_cutoff=frozen[4]["cutoff"],
                                 path_sha256=frozen[4]["training"]["head_sha256"], steps=STEPS,
                                 gpu=os.environ["CUDA_VISIBLE_DEVICES"]))


if __name__ == "__main__":
    main()
