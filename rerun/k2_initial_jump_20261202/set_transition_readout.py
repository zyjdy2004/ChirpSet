"""Predict the joint matching and strict-success changes from replacing a set."""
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

from rerun.k2_initial_jump_20261202 import set_predictive_readout as reference


base, probe, study = reference.base, reference.probe, reference.study
joint, detection, pursuit = reference.joint, reference.detection, reference.pursuit
RUN_NAME = "set_transition_readout_gpu_v1"
SEEDS = dict(init=836584001, train=836584101, test=836584201, timing=836584301)
TRAIN, TEST = reference.TRAIN, reference.TEST
ARMS = ("LS", "shrink", "predictive", "transition", "protected")
EPOCHS = 36
STRICT_WEIGHT = reference.STRICT_WEIGHT
HARM_WEIGHT = .25


class Head(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(width, 96), nn.LayerNorm(96), nn.SiLU(),
                                   nn.Linear(96, 64), nn.SiLU())
        self.pair = nn.Sequential(nn.Linear(64 * 3, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 63))
        self.register_buffer("tp_delta", torch.arange(-10, 11).repeat_interleave(3))
        self.register_buffer("strict_delta", torch.arange(-1, 2).repeat(21))

    def forward(self, features, k):
        c = self.local(features)
        valid = k > 0
        pool = (c * valid[..., None]).sum(1, keepdim=True) / valid.sum(1)[:, None, None].clamp_min(1)
        logits = self.pair(torch.cat((c, c[:, :1].expand_as(c), pool.expand_as(c)), -1))
        lo, hi = -k[:, :1, None], k[..., None]
        support = (self.tp_delta >= lo) & (self.tp_delta <= hi)
        support &= ((self.strict_delta >= 0) | (k[:, :1, None] == 2))
        support &= ((self.strict_delta <= 0) | (k[..., None] == 2))
        logit = logits.masked_fill(~support, -1e4)
        value = 2*self.tp_delta + STRICT_WEIGHT*self.strict_delta - detection.RATIO * (k - k[:, :1])[..., None]
        dist = logit.softmax(-1)
        expected = (value * dist).sum(-1)
        harm = (dist * (value < 0)).sum(-1)
        return logit, expected, harm


def criteria(k, mean, harm):
    accept = k > 0
    no_change = torch.arange(k.shape[1], device=k.device) == 0
    def rank(value):
        return value.masked_fill(no_change, 0.).masked_fill(~accept, -torch.inf)
    return rank(mean), rank(mean - HARM_WEIGHT*harm)


def objective(head, f, k, tp, strict, weight):
    z, expected, harm = head(f, k)
    dt, ds = tp - tp[:, :1], strict - strict[:, :1]
    index = (dt + 10) * 3 + (ds.long() + 1)
    alternative = (k > 0) & (torch.arange(k.shape[1], device=k.device) > 0)
    likelihood = F.cross_entropy(z.transpose(1, 2), index.long(), reduction="none")
    actual = 2*dt + STRICT_WEIGHT*ds - detection.RATIO*(k-k[:, :1])
    diff = F.smooth_l1_loss(expected, actual, beta=.5, reduction="none")
    balanced = ((likelihood + .4*diff) * alternative).sum(1) / alternative.sum(1).clamp_min(1)
    score, _ = criteria(k, expected, harm)
    ref = (actual / .7).masked_fill(k == 0, -1e4).softmax(1)
    rank = -(ref * score.masked_fill(k == 0, -1e4).log_softmax(1)).sum(1)
    return (weight * (balanced + .35*rank)).mean()


@torch.inference_mode()
def context(env, base_model, base_norm, old_model, old_norm, x):
    p, k, active, bank, order = reference.proposal_bank(env, base_model, base_norm, x)
    if not len(active):
        return p, k, active, bank, order, None, None
    original = reference.evidence(env[1], x[active], bank, order)
    logits, _, e, s, rank = old_model(study.normalized(original, old_norm), order)
    prob = logits.softmax(-1)
    buckets = torch.arange(prob.shape[2], device=x.device)
    std = (prob * (buckets - e[..., None]).square()).sum(2).sqrt()
    confidence = torch.stack((e / 10, s, std / 4, (rank - rank[:, :1]) / 4), -1)
    f = torch.cat((original, prob, confidence, confidence[:, :1].expand_as(confidence)), dim=-1)
    return p, k, active, bank, order, f, rank


def collect(env, old, out, seen):
    parts, hashes = [], []
    batch_size = base.base.BATCH
    for i, spec in enumerate(TRAIN):
        pop = pursuit.population(spec, SEEDS["train"]+i)
        hashes.extend(joint.check_split(pop, seen))
        for lo in range(0, len(pop["k"]), batch_size):
            x = torch.as_tensor(pop["signals"][lo:lo+batch_size], device=env[1].device)
            _, _, active, p, k, f, _ = context(env, *old, x)
            if len(active):
                idx = lo + active.cpu().numpy()
                truth = pop["k"][idx]
                order = k.cpu().numpy()
                tp, strict = study.true_metrics(p.cpu().numpy(), order, pop["truth"][idx], truth)
                geom = pop["group"][idx]+1 if "group" in pop else np.zeros_like(truth)
                label = truth*100 + geom*10 + np.digitize(pop["snr"][idx], (0, 10))
                parts.append((f.cpu().numpy(), order, tp.astype(np.int64), strict, label))
        print("contexts", spec["tag"], len(pop["k"]), flush=True)
    (out / "train_iq.txt").write_text("\n".join(hashes)+"\n")
    arrays = tuple(np.concatenate(v) for v in zip(*parts))
    np.savez_compressed(out / "training_features.npz", **dict(
        zip(("features", "order", "tp", "strict", "strata"), arrays)))
    return arrays


def train(env, old, out, seen, sources):
    x, k, tp, strict, g = (torch.from_numpy(v).to(env[1].device) for v in collect(env, old, out, seen))
    mask = k > 0
    norm = dict(mean=x[mask].mean(0), scale=x[mask].std(0).clamp_min(.001))
    x = study.normalized(x, norm)
    strata, freq = torch.unique(g, return_counts=True)
    w = freq.float().rsqrt()[torch.searchsorted(strata, g)]
    w /= w.mean()
    head = Head(x.shape[-1]).to(x.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0009, weight_decay=.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.00007)
    history = []
    for epoch in range(EPOCHS):
        total = torch.zeros((), device=x.device)
        for row in torch.randperm(len(x), device=x.device).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(head, x[row], k[row], tp[row], strict[row], w[row])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach()*len(row)
        scheduler.step()
        history.append(float(total / len(x)))
        print("epoch", epoch+1, history[-1], flush=True)
    torch.save(dict(state=head.state_dict(), **norm), out / "head.pt")
    return dict(records=len(x), width=x.shape[-1], specs=TRAIN, losses=history, epochs=EPOCHS,
                candidates=x.shape[1], sources=sources, head_sha256=joint.data.digest(out / "head.pt"))


@torch.inference_mode()
def predict(env, old, head, norm, x, arms):
    base_p, base_k, ids, bank, k, f, raw = context(env, *old, x)
    result = {"shrink": (base_p, base_k)} if "shrink" in arms else {}
    values = {}
    if len(ids):
        if "predictive" in arms:
            values["predictive"] = raw.masked_fill(k == 0, -torch.inf)
        if "transition" in arms or "protected" in arms:
            _, mean, risk = head(study.normalized(f, norm), k)
            values.update(zip(("transition", "protected"), criteria(k, mean, risk)))
    for arm in (name for name in arms if name != "shrink"):
        p, n = base_p.clone(), base_k.clone()
        if len(ids):
            choice = values[arm].argmax(1)
            row = torch.arange(len(ids), device=x.device)
            p[ids], n[ids] = bank[row, choice], k[row, choice]
        result[arm] = p, n
    return result


def summarize(z, a, tag):
    output = {}
    for arm in ARMS:
        if arm in ARMS[2:]:
            np.testing.assert_array_equal(z[f"{arm}_count"] > 0, z["shrink_count"] > 0)
        c, strict = pursuit.summarize(a, z[f"{arm}_position"], z[f"{arm}_count"], tag)
        z[f"{arm}_counts"] = c
        if strict is not None:
            z[f"{arm}_strict"] = strict
        output[arm] = c, strict
    masks = pursuit.groups(a, tag)
    if tag != "noise":
        masks.update({f"K{k}": a["k"] == k for k in np.unique(a["k"])})
    report = {}
    for label, m in masks.items():
        report[label] = {}
        for arm, (counts, strict) in output.items():
            row = detection.summarize(counts[m])
            if strict is not None:
                row["strict"] = int(strict[m].sum())
            report[label][arm] = row
    if tag != "noise":
        report["paired_ci"] = {a: {b: joint.paired(output[a][0], output[b][0]) for b in ARMS[:i]}
                               for i, a in enumerate(ARMS) if i >= 2}
    return report


@torch.inference_mode()
def evaluate(env, old, head, norm, out, seen):
    solver, parent = env[1], env[-1]
    results, times = {}, {}
    for i, spec in enumerate(TEST):
        tag = spec["tag"]
        a = pursuit.population(spec, SEEDS["test"] + i)
        iq = joint.check_split(a, seen)
        p, rss = joint.fresh_ls(solver, a["signals"])
        k, _ = detection.ls_choices(rss, threshold=parent["ls_cutoff"])
        position = np.nan_to_num(p[np.arange(len(k)), (k - 1).clip(0)])
        z = dict(iq=iq, truth=a["truth"], truth_count=a["k"], snr=a["snr"], LS_position=position, LS_count=k)
        if tag == "fresh_pair":
            z["group"] = a["group"]
        groups = {arm: [] for arm in ARMS[1:]}
        for x in torch.as_tensor(a["signals"], device=solver.device).split(base.base.BATCH):
            for arm, pair in predict(env, old, head, norm, x, ARMS[1:]).items():
                groups[arm].append(tuple(v.cpu().numpy() for v in pair))
        for arm, parts in groups.items():
            z[f"{arm}_position"], z[f"{arm}_count"] = (np.concatenate(v) for v in zip(*parts))
        results[tag] = summarize(z, a, tag)
        np.savez_compressed(out / f"{tag}.npz", **z)
        print("evaluation", tag, results[tag]["all"], flush=True)
    raw = joint.DetectionLS()
    perms = tuple(itertools.permutations(ARMS))
    for i, spec in enumerate(TEST):
        pop = pursuit.population(dict(spec, n=12), SEEDS["timing"] + i)
        iq = joint.check_split(pop, seen)
        elapsed = {arm: [] for arm in ARMS}
        for j, y in enumerate(pop["signals"]):
            for arm in perms[j % len(perms)]:
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                x = torch.as_tensor(y[None], device=solver.device)
                if arm == "LS":
                    base.arbitration.ls_output(raw, x, parent["ls_cutoff"])
                else:
                    if arm == "shrink":
                        value = base.predict(env, *old[:2], x, (arm,))[arm]
                    elif arm == "predictive":
                        value = reference.predict(env, *old, x)[arm][:2]
                    else:
                        value = predict(env, old, head, norm, x, (arm,))[arm]
                    tuple(v.cpu().numpy() for v in value)
                torch.cuda.synchronize()
                if j >= 4:
                    elapsed[arm].append((time.perf_counter_ns() - start) * 1e-6)
        times[spec["tag"]] = dict(iq=iq[4:].tolist(), times_ms=elapsed)
        print("timing", spec["tag"], {a: float(np.median(v)) for a, v in elapsed.items()}, flush=True)
    return results, times


def setup(root):
    *env, seen = study.setup(root)
    seen.update(probe.parallel.prior_splits(root))
    names = (probe.parallel.RUN_NAME, "parallel_chirp_canonical_gpu_v1", base.RUN_NAME,
             probe.run.RUN_NAME, probe.RUN_NAME, reference.RUN_NAME, "set_predictive_rss_control_gpu_v1")
    for name in names:
        folder = root / name
        manifest = json.loads((folder / "summary.json").read_text())
        if (folder / "train_iq.txt").is_file():
            seen.update((folder / "train_iq.txt").read_text().splitlines())
        for tag in manifest["results"]:
            with np.load(folder / f"{tag}.npz") as data:
                seen.update(data["iq"])
        for timing in manifest.get("timing", {}).values():
            seen.update(timing["iq"])
        if (folder / "calibration.npz").is_file():
            with np.load(folder / "calibration.npz") as data:
                seen.update(data["iq"])
    old, sources = [], {}
    for name, model in ((base.RUN_NAME, base.model_from_width), (reference.RUN_NAME, reference.Readout)):
        folder = root / name
        rec = json.loads((folder / "training.json").read_text())
        file = folder / "head.pt"
        sha = joint.data.digest(file)
        assert sha == rec["head_sha256"]
        norm = torch.load(file, map_location="cuda", weights_only=True)
        net = model(rec["width"]).cuda().eval()
        net.load_state_dict(norm["state"])
        old.extend((net, norm))
        sources[name] = sha
        if name == base.RUN_NAME:
            assert rec["path_sha256"] == env[-1]["training"]["head_sha256"]
        else:
            assert rec["shrink_sha256"] == sources[base.RUN_NAME]
    sources["script"] = joint.data.digest(Path(__file__))
    return env, old, seen, sources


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
    env, old, seen, sources = setup(root)
    if args.stage == "train":
        out.mkdir(exist_ok=False)
        detection.dump(out / "training.json", train(env, old, out, seen, sources))
        return
    report = out / "summary.json"
    if report.exists():
        raise FileExistsError(report)
    t = json.loads((out / "training.json").read_text())
    assert t["sources"] == sources and t["head_sha256"] == joint.data.digest(out / "head.pt")
    iq = (out / "train_iq.txt").read_text().splitlines()
    assert len(iq) == len(set(iq)) == sum(s["n"] for s in TRAIN) and seen.isdisjoint(iq)
    seen.update(iq)
    norm = torch.load(out / "head.pt", map_location="cuda", weights_only=True)
    readout = Head(t["width"]).cuda().eval()
    readout.load_state_dict(norm["state"])
    results, timing = evaluate(env, old, readout, norm, out, seen)
    detection.dump(report, dict(training=t, results=results, timing=timing, specs=TEST, seeds=SEEDS,
                               cutoff=env[-1]["cutoff"], ls_cutoff=env[-1]["ls_cutoff"],
                               strict_weight=STRICT_WEIGHT, harm_weight=HARM_WEIGHT,
                               gpu=os.environ["CUDA_VISIBLE_DEVICES"]))


if __name__ == "__main__":
    main()
