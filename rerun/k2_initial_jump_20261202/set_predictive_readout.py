"""Read out a complete chirp set from fitted and predictive residual evidence."""
import argparse
import itertools
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rerun.k2_initial_jump_20261202 import diagnose_selector_union as probe


base, study, path = probe.shrink, probe.study, probe.path
joint, detection, pursuit = probe.joint, probe.run.detection, probe.pursuit
SEEDS = dict(init=836583001, train=836583101, test=836583201, timing=836583301)
TRAIN, TEST = base.TRAIN, base.TEST
RUN_NAME = "set_predictive_readout_gpu_v1"
ARMS = ("LS", "shrink", "predictive")
EPOCHS = 32
STRICT_WEIGHT = .45
CANDIDATES = 25


@torch.inference_mode()
def proposal_bank(env, model, model_state, signal):
    net, solver, reader, state, old = env
    active, previous, prior = path.complete_path(net, solver, signal, old["cutoff"])
    with patch.object(path, "complete_path", return_value=(active, previous, prior)):
        p0, k0 = base.predict(env, model, model_state, signal, ("shrink",))["shrink"]
    if not len(active):
        return p0, k0, active, None, None
    y = signal[active]
    _, _, utility = reader(study.normalized(prior, state))
    valid_2 = torch.as_tensor(path.ORDERS == 2, device=y.device)
    best = utility.masked_fill(~valid_2[None], -torch.inf).argmax(1)
    r = torch.arange(len(y), device=y.device)
    start = previous[r, best, :2]
    allow = (k0[active] <= 4).nonzero().flatten()
    tied = y.real.new_zeros(len(y), 2, 10, 2)
    order_tied = torch.zeros(len(y), 2, dtype=torch.long, device=y.device)
    if len(allow):
        for axis in (0, 1):
            tied[allow, axis, :2] = probe.tied_fit(solver, y[allow], start[allow], axis)[0]
        order_tied[allow] = 2
    coords = torch.cat((p0[active, None], previous, tied), dim=1)
    known = torch.as_tensor(path.ORDERS, device=y.device).expand(len(y), -1)
    sizes = torch.cat((k0[active, None], known, order_tied), 1)
    return p0, k0, active, coords, sizes


@torch.inference_mode()
def evidence(solver, waveform, sets, orders):
    n, m = orders.shape
    flat_k = orders.flatten()
    p = sets.flatten(0, 1)
    features = torch.zeros(n*m, 19, dtype=torch.float32, device=waveform.device)
    for size in range(1, 11):
        use = (flat_k == size).nonzero().flatten()
        if not len(use):
            continue
        x, p_sel = waveform[use // m], p[use, :size]
        a, left, gain, res = solver._linear_state(x, p_sel)
        zeros = x.real.new_zeros(len(x))
        physical = path.evidence(solver, x, p_sel, gain, res, x, zeros, zeros, zeros, zeros)[:, :11]
        # For fixed coordinates, linear least squares has exact leave-one-out residuals.
        leverage = (a * left.transpose(1, 2)).sum(2).real.clamp(0., 1.)
        press = (res / (1 - leverage).clamp_min(1e-4)).abs().square().sum(1)
        energy = x.abs().square().sum(1).clamp_min(1e-16)
        rss = res.abs().square().sum(1).clamp_min(1e-16)
        loo = (press / energy).clamp_min(1e-16).log()
        auto = [(res[:, lag:] * res[:, :-lag].conj()).sum(1).abs() / rss for lag in (1, 2, 4, 8)]
        derived = torch.stack((loo, leverage.amax(1), leverage.std(1), *auto,
                               (energy/128).log()), dim=1)
        features[use] = torch.cat((physical, derived.float()), dim=1)
    features = features.reshape(n, m, -1)
    ancestry = torch.tensor([0] + [1] * 22 + [2] * 2, device=waveform.device)
    ancestry = F.one_hot(ancestry, num_classes=3).float()[None].expand(n, -1, -1)
    return torch.cat((features, features - features[:, :1], ancestry,
                      (orders.float()/10)[..., None]), 2)


class Readout(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.item = nn.Sequential(nn.Linear(width, 96), nn.LayerNorm(96), nn.SiLU(),
                                  nn.Linear(96, 64), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(3*64, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 12))

    def forward(self, x, order):
        embed = self.item(x)
        valid = order > 0
        mean = (embed*valid[..., None]).sum(1, keepdim=True) / valid.sum(1)[:, None, None].clamp_min(1)
        h = self.head(torch.cat((embed, embed[:, :1].expand_as(embed), mean.expand_as(embed)), 2))
        buckets = torch.arange(11, device=x.device)
        logits = h[..., :11].masked_fill(buckets > order[..., None], -1e4)
        expected = (logits.softmax(2) * buckets).sum(2)
        exact = h[..., 11].sigmoid() * (order == 2)
        score = 2*expected + STRICT_WEIGHT*exact - detection.RATIO*order
        return logits, h[..., 11], expected, exact, score


def objective(readout, x, order, tp, exact, weight):
    logits, strict_logit, mean, strict_mean, score = readout(x, order)
    mask = order > 0
    binary = F.binary_cross_entropy_with_logits(strict_logit, exact, reduction="none")
    absolute = F.cross_entropy(logits.transpose(1, 2), tp, reduction="none") + .75 * binary * (order == 2)
    delta = ((mean - mean[:, :1]) - (tp - tp[:, :1])).square()
    strict = ((strict_mean - strict_mean[:, :1]) - (exact - exact[:, :1])).square()
    utility = 2*tp + STRICT_WEIGHT*exact - detection.RATIO*order
    target = utility.masked_fill(~mask, -1e4).softmax(1)
    rank = -(target * score.masked_fill(~mask, -1e4).log_softmax(1)).sum(1)
    regression = ((absolute + .4*delta + .4*strict) * mask).sum(1) / mask.sum(1)
    return ((regression + .35*rank) * weight).mean()


def collect(env, basemodel, state, out, seen):
    chunks, fingerprints = [], []
    for i, spec in enumerate(TRAIN):
        pop = pursuit.population(spec, SEEDS["train"]+i)
        fingerprints.extend(joint.check_split(pop, seen))
        for lo in range(0, len(pop["k"]), base.base.BATCH):
            x = torch.as_tensor(pop["signals"][lo:lo+base.base.BATCH], device=env[1].device)
            _, _, active, coords, order = proposal_bank(env, basemodel, state, x)
            if not len(active):
                continue
            f = evidence(env[1], x[active], coords, order)
            rows = lo + active.cpu().numpy()
            k = order.cpu().numpy()
            truth_size = pop["k"][rows]
            y, s = study.true_metrics(coords.cpu().numpy(), k, pop["truth"][rows], truth_size)
            geom = pop["group"][rows]+1 if "group" in pop else np.zeros_like(truth_size)
            group = truth_size*100 + geom*10 + np.digitize(pop["snr"][rows], (0, 10))
            chunks.append((f.cpu().numpy(), k, y.astype(np.int64), s, group))
        print("contexts", spec["tag"], len(pop["k"]), flush=True)
    (out / "train_iq.txt").write_text("\n".join(fingerprints)+"\n")
    arrays = tuple(np.concatenate(items) for items in zip(*chunks))
    np.savez_compressed(out / "training_features.npz", features=arrays[0], order=arrays[1],
                        tp=arrays[2], strict=arrays[3], strata=arrays[4])
    return arrays


def train(env, basemodel, baseline, out, seen):
    x, order, tp, strict, group = (torch.from_numpy(v).to(env[1].device)
                                  for v in collect(env, basemodel, baseline, out, seen))
    valid = order > 0
    center = dict(mean=x[valid].mean(0), scale=x[valid].std(0).clamp_min(.001))
    x = study.normalized(x, center)
    strata, freq = torch.unique(group, return_counts=True)
    w = freq.float().rsqrt()[torch.searchsorted(strata, group)]
    w /= w.mean()
    readout = Readout(x.shape[2]).to(x.device)
    optimizer = torch.optim.AdamW(readout.parameters(), lr=.0009, weight_decay=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.00007)
    history = []
    for epoch in range(EPOCHS):
        losses = torch.zeros((), device=x.device)
        for r in torch.randperm(len(x), device=x.device).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(readout, x[r], order[r], tp[r], strict[r], w[r])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(readout.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            losses += loss.detach()*len(r)
        schedule.step()
        history.append(float(losses/len(x)))
        print("epoch", epoch+1, history[-1], flush=True)
    torch.save(dict(state=readout.state_dict(), **center), out / "head.pt")
    return dict(records=len(x), width=x.shape[2], losses=history, specs=TRAIN, epochs=EPOCHS,
                candidates=CANDIDATES, source_sha256=joint.data.digest(Path(__file__)),
                head_sha256=joint.data.digest(out / "head.pt"))


@torch.inference_mode()
def predict(env, basemodel, baseline, model, state, x):
    p0, k0, active, bank, orders = proposal_bank(env, basemodel, baseline, x)
    p, k = p0.clone(), k0.clone()
    choice = torch.zeros(len(x), dtype=torch.long, device=x.device)
    if len(active):
        feature = evidence(env[1], x[active], bank, orders)
        score = model(study.normalized(feature, state), orders)[-1]
        choice[active] = score.masked_fill(orders == 0, -torch.inf).argmax(1)
        row = torch.arange(len(active), device=x.device)
        p[active] = bank[row, choice[active]]
        k[active] = orders[row, choice[active]]
    return {"shrink": (p0, k0, torch.zeros_like(choice)), "predictive": (p, k, choice)}


def population_report(z, a, tag):
    events = {}
    np.testing.assert_array_equal(z["shrink_count"] > 0, z["predictive_count"] > 0)
    use = z["predictive_choice"] == 0
    np.testing.assert_array_equal(z["shrink_position"][use], z["predictive_position"][use])
    np.testing.assert_array_equal(z["shrink_count"][use], z["predictive_count"][use])
    for arm in ARMS:
        r, strict = pursuit.summarize(a, z[f"{arm}_position"], z[f"{arm}_count"], tag)
        z[f"{arm}_counts"] = r
        if strict is not None:
            z[f"{arm}_strict"] = strict
        events[arm] = r, strict
    rows = pursuit.groups(a, tag)
    if tag != "noise":
        rows.update({f"K{n}": a["k"] == n for n in np.unique(a["k"])})
    report = {}
    for label, m in rows.items():
        report[label] = {arm: detection.summarize(r[m]) for arm, (r, _) in events.items()}
        for arm, (_, strict) in events.items():
            if strict is not None:
                report[label][arm]["strict"] = int(strict[m].sum())
    if tag != "noise":
        report["paired_ci"] = {arm: joint.paired(events["predictive"][0], events[arm][0]) for arm in ARMS[:2]}
    report["switches"] = int((~use).sum())
    return report


@torch.inference_mode()
def compare(env, basemodel, baseline, model, norm, out, seen):
    solver, prior = env[1], env[-1]
    result, timing = {}, {}
    for i, spec in enumerate(TEST):
        tag = spec["tag"]
        pop = pursuit.population(spec, SEEDS["test"] + i)
        iq = joint.check_split(pop, seen)
        ls, rss = joint.fresh_ls(solver, pop["signals"])
        k, _ = detection.ls_choices(rss, threshold=prior["ls_cutoff"])
        p = np.nan_to_num(ls[np.arange(len(k)), (k-1).clip(0)])
        arrays = dict(iq=iq, truth=pop["truth"], truth_count=pop["k"], snr=pop["snr"],
                      LS_position=p, LS_count=k)
        if tag == "fresh_pair":
            arrays["group"] = pop["group"]
        arm_outputs = {name: [] for name in ARMS[1:]}
        for x in torch.as_tensor(pop["signals"], device=solver.device).split(base.base.BATCH):
            for arm, output in predict(env, basemodel, baseline, model, norm, x).items():
                arm_outputs[arm].append(tuple(v.cpu().numpy() for v in output))
        for arm, parts in arm_outputs.items():
            for name, values in zip(("position", "count", "choice"), zip(*parts)):
                arrays[f"{arm}_{name}"] = np.concatenate(values)
        result[tag] = population_report(arrays, pop, tag)
        np.savez_compressed(out / f"{tag}.npz", **arrays)
        print("evaluation", tag, result[tag]["all"], flush=True)
    raw = joint.DetectionLS()
    permutations = tuple(itertools.permutations(ARMS))
    for i, spec in enumerate(TEST):
        pop = pursuit.population(dict(spec, n=12), SEEDS["timing"] + i)
        iq = joint.check_split(pop, seen)
        elapsed = {arm: [] for arm in ARMS}
        for j, wave in enumerate(pop["signals"]):
            for arm in permutations[j % len(permutations)]:
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                x = torch.as_tensor(wave[None], device=solver.device)
                if arm == "LS":
                    base.arbitration.ls_output(raw, x, prior["ls_cutoff"])
                elif arm == "shrink":
                    tuple(v.cpu().numpy() for v in base.predict(env, basemodel, baseline, x, (arm,))[arm])
                else:
                    tuple(v.cpu().numpy() for v in predict(env, basemodel, baseline, model, norm, x)[arm][:2])
                torch.cuda.synchronize()
                if j >= 4:
                    elapsed[arm].append((time.perf_counter_ns() - start) * 1e-6)
        timing[spec["tag"]] = dict(iq=iq[4:].tolist(), times_ms=elapsed)
        print("timing", spec["tag"], {a: float(np.median(v)) for a, v in elapsed.items()}, flush=True)
    return result, timing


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
    *env, seen = study.setup(root)
    seen.update(probe.parallel.prior_splits(root))
    for name in (probe.parallel.RUN_NAME, "parallel_chirp_canonical_gpu_v1", base.RUN_NAME,
                 probe.run.RUN_NAME, probe.RUN_NAME):
        folder = root / name
        manifest = json.loads((folder / "summary.json").read_text())
        split = folder / "train_iq.txt"
        if split.is_file():
            seen.update(split.read_text().splitlines())
        for tag in manifest["results"]:
            with np.load(folder / f"{tag}.npz") as data:
                seen.update(data["iq"])
        for timing in manifest.get("timing", {}).values():
            seen.update(timing["iq"])
        archive = folder / "calibration.npz"
        if archive.is_file():
            with np.load(archive) as data:
                seen.update(data["iq"])
    source = root / base.RUN_NAME
    parent = json.loads((source / "training.json").read_text())
    assert joint.data.digest(source / "head.pt") == parent["head_sha256"]
    assert parent["path_sha256"] == env[-1]["training"]["head_sha256"]
    baseline = torch.load(source / "head.pt", map_location="cuda", weights_only=True)
    basemodel = base.model_from_width(parent["width"]).cuda().eval()
    basemodel.load_state_dict(baseline["state"])
    if args.stage == "train":
        out.mkdir(exist_ok=False)
        t = train(env, basemodel, baseline, out, seen)
        t["shrink_sha256"] = parent["head_sha256"]
        detection.dump(out / "training.json", t)
        return
    output = out / "summary.json"
    if output.exists():
        raise FileExistsError(output)
    t = json.loads((out / "training.json").read_text())
    assert t["source_sha256"] == joint.data.digest(Path(__file__))
    assert t["head_sha256"] == joint.data.digest(out / "head.pt")
    assert t["shrink_sha256"] == parent["head_sha256"]
    hashes = (out / "train_iq.txt").read_text().splitlines()
    assert len(hashes) == len(set(hashes)) == sum(s["n"] for s in TRAIN) and seen.isdisjoint(hashes)
    seen.update(hashes)
    norm = torch.load(out / "head.pt", map_location="cuda", weights_only=True)
    model = Readout(t["width"]).cuda().eval()
    model.load_state_dict(norm["state"])
    result, timing = compare(env, basemodel, baseline, model, norm, out, seen)
    detection.dump(output, dict(training=t, results=result, timing=timing, specs=TEST, seeds=SEEDS,
                                cutoff=env[-1]["cutoff"], ls_cutoff=env[-1]["ls_cutoff"],
                                strict_weight=STRICT_WEIGHT, gpu=os.environ["CUDA_VISIBLE_DEVICES"]))


if __name__ == "__main__":
    main()
