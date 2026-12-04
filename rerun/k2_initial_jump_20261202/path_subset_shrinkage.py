"""Learn when a smaller subset of the frozen path preserves useful components."""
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

from rerun.k2_initial_jump_20261202 import path_ls_arbitration as arbitration
from rerun.k2_initial_jump_20261202 import run_parallel_chirp_set as parallel


study, path = arbitration.previous, arbitration.path
base, joint, pursuit, detection = arbitration.base, arbitration.joint, arbitration.pursuit, arbitration.detection
SEEDS = dict(init=836580001, train=836580101, test=836580201, timing=836580301)
TRAIN = (
    dict(tag="fresh_pair", n=6144),
    dict(tag="singleton", n=4096, k=1, snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="imbalance", n=3072, k=[1, 10], snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="mixed", n=3072, k=[1, 10], snr=[-15, 30]),
    dict(tag="K3_imbalance", n=1536, k=3, snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="K3_balanced", n=1536, k=3, snr=[-15, 30]),
    dict(tag="noise", n=1024, k=0),
)
TEST = study.TEST
ARMS = ("LS", "path", "fixed", "shrink")
EPOCHS = 36
LIMIT = 4
STRICT_WEIGHT = .30
RUN_NAME = "path_subset_shrinkage_gpu_v1"
CHOICES = {(size, order): list(itertools.combinations(range(size), order))
           for size in range(2, LIMIT + 1) for order in range(1, size + 1)}


def fitted_subset(solver, x, p, order, evidence):
    m, size = p.shape[:2]
    idx = torch.as_tensor(CHOICES[size, order], device=x.device)
    c = len(idx)
    subset = p[:, idx].reshape(m * c, order, 2)
    y = x[:, None].expand(-1, c, -1).reshape(m * c, 128)
    _, _, amp, residual = solver._linear_state(y, subset)
    rss = residual.abs().square().sum(1).reshape(m, c)
    winner = rss.argmin(1)
    row = torch.arange(m, device=x.device)
    best_rss = rss[row, winner].clamp_min(1e-16)
    chosen = c * row + winner
    coord = subset[chosen]
    if not evidence:
        return coord, best_rss, None
    r = residual[chosen]
    zeros = x.real.new_zeros(m)
    physics = path.evidence(solver, x, coord, amp[chosen], r, x,
                            zeros, zeros, zeros, zeros)[:, :11]
    centered = r - r.mean(1, keepdim=True)
    coherence = torch.stack([
        (centered[:, lag:] * centered[:, :-lag].conj()).sum(1).abs() / best_rss
        for lag in (1, 2, 4, 8)
    ], 1)
    runner = rss.topk(2, largest=False).values[:, 1] if c > 1 else best_rss
    gap = ((128 - order) * (runner - best_rss).clamp_min(0) / best_rss).log1p()
    return coord, best_rss, torch.cat((physics, coherence.float(), gap[:, None].float()), 1)


def bank(solver, x, p, k, pre=None, evidence=True):
    """Build the best fixed-coordinate subset separately for every admissible order."""
    n = len(x)
    coords = p.new_zeros(n, LIMIT, base.MAX_ORDER, 2)
    costs = x.real.new_full((n, LIMIT), 1.)
    fields = torch.zeros(n, LIMIT, 16, device=x.device) if evidence else None
    for size in range(2, LIMIT + 1):
        row = (k == size).nonzero().flatten()
        if not len(row):
            continue
        y, points = x[row], p[row, :size]
        for order in range(1, size + 1):
            chosen, cost, feature = fitted_subset(solver, y, points, order, evidence)
            coords[row, order - 1, :order] = chosen
            costs[row, order - 1] = cost
            if evidence:
                fields[row, order - 1] = feature
    if not evidence:
        return coords, costs, None
    orders = torch.arange(1, LIMIT + 1, device=x.device)
    row = torch.arange(n, device=x.device)
    full = fields[row, k - 1, None]
    before = torch.cat((x.abs().square().sum(1, keepdim=True), costs[:, :-1]), 1)
    step = ((before / costs).clamp_min(1e-16).log()).float()
    global_context = torch.cat((pre, x.abs().square().mean(1, keepdim=True).log().float()), 1)
    relative_order = (orders[None] - k[:, None]).float() / LIMIT
    context = torch.cat((fields, fields - full, step[..., None], relative_order[..., None],
                         global_context[:, None].expand(-1, LIMIT, -1)), 2)
    return coords, costs, context


def subset_orders(k):
    return torch.arange(1, LIMIT + 1, device=k.device)


def utility(pred, k):
    orders = subset_orders(k)
    gain = 2 * pred[..., 0] + detection.RATIO * (k[:, None] - orders)
    gain = gain + STRICT_WEIGHT * pred[..., 1]
    return gain.masked_fill(orders[None] >= k[:, None], -torch.inf)


def eligible(p, k):
    idx = ((k >= 2) & (k <= LIMIT)).nonzero().flatten()
    return idx, p[idx], k[idx]


def pre_output(env, x):
    net, solver, reader, state, prior = env
    active, p, k, pre = arbitration.pre_features(net, solver, reader, state, x, prior["cutoff"])
    full_position = x.real.new_zeros(len(x), base.MAX_ORDER, 2)
    full_count = torch.zeros(len(x), dtype=torch.long, device=x.device)
    if len(active):
        full_position[active], full_count[active] = p, k
    return full_position, full_count, active, pre


@torch.inference_mode()
def predict(env, model, norm, x, arms):
    if arms == ("path",):
        p, k, _ = path.select(*env[:4], x, env[-1]["cutoff"])
        return {"path": (p, k)}
    p, count, active, pre = pre_output(env, x)
    outputs = {arm: (p, count) for arm in arms}
    use, coords, k = eligible(p, count)
    if not len(use):
        return outputs
    valid_pre = pre[(count[active] >= 2) & (count[active] <= LIMIT)]
    cand, rss, features = bank(env[1], x[use], coords, k, valid_pre, "shrink" in arms)
    orders = subset_orders(k)
    for arm in (a for a in arms if a != "path"):
        if arm == "fixed":
            reference = x[use].abs().square().sum(1, keepdim=True)
            score = -256 * (rss / reference).clamp_min(1e-300).log()
            score -= env[-1]["ls_cutoff"] * 4 * np.log(256) * orders
            size = score.masked_fill(orders > k[:, None], -torch.inf).argmax(1) + 1
        else:
            proposals = model(study.normalized(features, norm))
            value, order = utility(proposals, k).max(1)
            size = torch.where(value > 0, order + 1, k)
        q, n = p.clone(), count.clone()
        drop = (size < k).nonzero().flatten()
        q[use[drop]] = cand[drop, size[drop] - 1]
        n[use[drop]] = size[drop]
        outputs[arm] = q, n
    return outputs


@torch.inference_mode()
def features_for_training(env, out, seen):
    batches, hashes = [], []
    device = env[1].device
    for i, spec in enumerate(TRAIN):
        pop = pursuit.population(spec, SEEDS["train"] + i)
        hashes.extend(joint.check_split(pop, seen))
        accepted = 0
        for lo in range(0, len(pop["k"]), base.BATCH):
            x = torch.as_tensor(pop["signals"][lo:lo + base.BATCH], device=device)
            p, count, active, pre = pre_output(env, x)
            idx, coords, k = eligible(p, count)
            if not len(idx):
                continue
            pre = pre[(count[active] >= 2) & (count[active] <= LIMIT)]
            cand, _, f = bank(env[1], x[idx], coords, k, pre)
            row = lo + idx.cpu().numpy()
            reference, size = pop["truth"][row], pop["k"][row]
            tp, exact = study.true_metrics(cand.cpu().numpy(), np.arange(1, LIMIT + 1), reference, size)
            order = k.cpu().numpy()
            take = np.arange(len(order))
            delta = np.stack((tp - tp[take, order - 1, None], exact - exact[take, order - 1, None]), -1)
            band = np.digitize(pop["snr"][row], [0., 10.])
            group = 0 if "group" not in pop else pop["group"][row] + 1
            stratum = 100 * size + 10 * group + band
            batches.append((f.cpu().numpy(), delta, order, stratum))
            accepted += len(row)
        print("training contexts", spec["tag"], accepted, "of", len(pop["k"]), flush=True)
    (out / "train_iq.txt").write_text("\n".join(hashes) + "\n")
    data = tuple(np.concatenate(v) for v in zip(*batches))
    np.savez_compressed(out / "training_features.npz", **dict(zip(("features", "delta", "order", "stratum"), data)))
    return data


def model_from_width(width):
    return nn.Sequential(nn.Linear(width, 96), nn.LayerNorm(96), nn.SiLU(),
                         nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 2))


def train(env, out, seen):
    x, delta, k, stratum = (torch.from_numpy(v).to(env[1].device) for v in features_for_training(env, out, seen))
    valid = subset_orders(k)[None] <= k[:, None]
    stats = dict(mean=x[valid].mean(0), scale=x[valid].std(0).clamp_min(.001))
    x = study.normalized(x, stats)
    labels, freq = torch.unique(stratum, return_counts=True)
    weight = freq.float().rsqrt()[torch.searchsorted(labels, stratum)]
    weight /= weight.mean()
    candidate = subset_orders(k)[None] < k[:, None]
    model = model_from_width(x.shape[-1]).to(env[1].device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.00008)
    target = F.pad(utility(delta, k).masked_fill(~candidate, -1e4), (1, 0)).softmax(1)
    history = []
    for epoch in range(EPOCHS):
        loss_sum = torch.zeros((), device=k.device)
        for row in torch.randperm(len(k), device=k.device).split(128):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x[row])
            errors = (prediction - delta[row]).square()
            reg = ((errors[..., 0] + .5 * errors[..., 1]) * candidate[row]).sum(1) / (k[row] - 1)
            score = utility(prediction, k[row]).masked_fill(~candidate[row], -1e4)
            ranking = -(target[row] * F.pad(score, (1, 0)).log_softmax(1)).sum(1)
            loss = (weight[row] * (reg + .25 * ranking)).mean()
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(row)
        schedule.step()
        history.append(float(loss_sum / len(k)))
        if not np.isfinite(history[-1]):
            raise FloatingPointError("Nonfinite subset objective")
        if (epoch + 1) % 6 == 0:
            print("epoch", epoch + 1, history[-1], flush=True)
    torch.save(dict(state=model.state_dict(), **stats), out / "head.pt")
    return dict(records=len(k), specs=TRAIN, loss=history, width=x.shape[-1],
                source=joint.data.digest(Path(__file__)), head_sha256=joint.data.digest(out / "head.pt"),
                path_sha256=env[-1]["training"]["head_sha256"])


def score_population(data, pop, tag):
    original = data["path_count"]
    records = {}
    for arm in ARMS:
        position, count = data[f"{arm}_position"], data[f"{arm}_count"]
        if arm in ARMS[2:]:
            np.testing.assert_array_equal(original > 0, count > 0)
            assert (count <= original).all() and not (count[original > LIMIT] != original[original > LIMIT]).any()
            for row in np.flatnonzero(count < original):
                for coord in position[row, :count[row]]:
                    assert (data["path_position"][row, :original[row]] == coord).all(1).any()
            np.testing.assert_array_equal(position[count == original], data["path_position"][count == original])
        counts, strict = pursuit.summarize(pop, position, count, tag)
        data[f"{arm}_counts"] = counts
        if strict is not None:
            data[f"{arm}_strict"] = strict
        records[arm] = counts, strict
    masks = pursuit.groups(pop, tag)
    if tag != "noise":
        masks.update({f"K{int(k)}": pop["k"] == k for k in np.unique(pop["k"])})
    result = {}
    for group, m in masks.items():
        result[group] = {arm: detection.summarize(r[m]) for arm, (r, _) in records.items()}
        for arm, (_, strict) in records.items():
            if strict is not None:
                result[group][arm]["strict"] = int(strict[m].sum())
    if tag != "noise":
        result["paired_ci"] = {arm: {ref: joint.paired(records[arm][0], records[ref][0]) for ref in ARMS[:i]}
                               for i, arm in enumerate(ARMS) if i >= 2}
    result["deletions"] = {arm: int((data[f"{arm}_count"] < original).sum()) for arm in ARMS[2:]}
    return result


@torch.inference_mode()
def compare(env, model, norm, out, seen):
    solver, prior = env[1], env[-1]
    scores, timing = {}, {}
    for i, spec in enumerate(TEST):
        tag = spec["tag"]
        pop = pursuit.population(spec, SEEDS["test"] + i)
        iq = joint.check_split(pop, seen)
        p, rss = joint.fresh_ls(solver, pop["signals"])
        k, _ = detection.ls_choices(rss, threshold=prior["ls_cutoff"])
        data = dict(iq=iq, truth=pop["truth"], truth_count=pop["k"], snr=pop["snr"],
                    LS_position=np.nan_to_num(p[np.arange(len(k)), (k - 1).clip(0)]), LS_count=k)
        if tag == "fresh_pair":
            data["group"] = pop["group"]
        chunks = {arm: [] for arm in ARMS[1:]}
        signals = torch.as_tensor(pop["signals"], device=solver.device)
        for x in signals.split(base.BATCH):
            for arm, result in predict(env, model, norm, x, ARMS[1:]).items():
                chunks[arm].append(tuple(v.cpu().numpy() for v in result))
        for arm, pieces in chunks.items():
            data[f"{arm}_position"], data[f"{arm}_count"] = (np.concatenate(v) for v in zip(*pieces))
        scores[tag] = score_population(data, pop, tag)
        np.savez_compressed(out / f"{tag}.npz", **data)
        print("evaluation", tag, scores[tag]["all"], flush=True)
    original = joint.DetectionLS()
    perms = tuple(itertools.permutations(ARMS))
    for i, spec in enumerate(TEST):
        pop = pursuit.population(dict(spec, n=12), SEEDS["timing"] + i)
        iq = joint.check_split(pop, seen)
        elapsed = {arm: [] for arm in ARMS}
        for row, obs in enumerate(pop["signals"]):
            for arm in perms[row % len(perms)]:
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                x = torch.as_tensor(obs[None], device=solver.device)
                if arm == "LS":
                    arbitration.ls_output(original, x, prior["ls_cutoff"])
                else:
                    for v in predict(env, model, norm, x, (arm,))[arm]:
                        v.cpu().numpy()
                torch.cuda.synchronize()
                if row >= 4:
                    elapsed[arm].append((time.perf_counter_ns() - start) * 1e-6)
        timing[spec["tag"]] = dict(iq=iq[4:].tolist(), times_ms=elapsed)
        print("timing", spec["tag"], {arm: float(np.median(values)) for arm, values in elapsed.items()}, flush=True)
    return scores, timing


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
    env = study.setup(root)
    *env, seen = env
    seen.update(parallel.prior_splits(root))
    for name in (parallel.RUN_NAME, "parallel_chirp_canonical_gpu_v1"):
        path_to_run = root / name
        ids = path_to_run / "train_iq.txt"
        if ids.is_file():
            seen.update(ids.read_text().splitlines())
        for file in path_to_run.glob("*.npz"):
            with np.load(file) as data:
                if "iq" in data:
                    seen.update(data["iq"])
    out = root / RUN_NAME
    if args.stage == "train":
        out.mkdir(exist_ok=False)
        detection.dump(out / "training.json", train(env, out, seen))
        return
    summary = out / "summary.json"
    if summary.exists():
        raise FileExistsError(summary)
    training = json.loads((out / "training.json").read_text())
    assert training["source"] == joint.data.digest(Path(__file__))
    assert training["path_sha256"] == env[-1]["training"]["head_sha256"]
    assert training["head_sha256"] == joint.data.digest(out / "head.pt")
    ids = (out / "train_iq.txt").read_text().splitlines()
    assert len(ids) == len(set(ids)) == sum(s["n"] for s in TRAIN) and seen.isdisjoint(ids)
    seen.update(ids)
    norm = torch.load(out / "head.pt", map_location=env[1].device, weights_only=True)
    model = model_from_width(training["width"]).to(env[1].device).eval()
    model.load_state_dict(norm["state"])
    results, timing = compare(env, model, norm, out, seen)
    detection.dump(summary, dict(
        training=training, results=results, timing=timing, specs=TEST, seeds=SEEDS,
        cutoff=env[-1]["cutoff"], ls_cutoff=env[-1]["ls_cutoff"], strict_weight=STRICT_WEIGHT,
        gpu=os.environ["CUDA_VISIBLE_DEVICES"]))


if __name__ == "__main__":
    main()
