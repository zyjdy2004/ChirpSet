"""Learn when iterative LS improves a frozen full-path estimate."""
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

from rerun.k2_initial_jump_20261202 import low_snr_presence_readout as aperture
from rerun.k2_initial_jump_20261202 import order_geometry_readout as previous


path = previous.path
base, joint, detection, pursuit = path.base, path.joint, path.detection, path.pursuit
SEEDS = dict(head=836576001, train=836576101, test=836576201, timing=836576301)
TRAIN = (
    dict(tag="fresh_pair", n=3072),
    dict(tag="singleton", n=1024, k=1, snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="imbalance", n=2048, k=[1, 10], snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="mixed", n=1536, k=[1, 10], snr=[-15, 30]),
    dict(tag="K3_imbalance", n=1024, k=3, snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="noise", n=1024, k=0),
)
TEST = previous.TEST
ARMS = ("LS", "path", "full", "selective")
EPOCHS = 40
STRICT_WEIGHT = .30
TRAIN_CALL_QUANTILE = .50


def head(width, outputs):
    return nn.Sequential(nn.Linear(width, 96), nn.LayerNorm(96), nn.SiLU(),
                         nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, outputs))


@torch.inference_mode()
def pre_features(net, solver, reader, reader_state, x, cutoff):
    active, p, f = path.complete_path(net, solver, x, cutoff)
    if not len(active):
        return active, None, None, None
    tp, strict, value = reader(previous.normalized(f, reader_state))
    row = torch.arange(len(active), device=x.device)
    idx = value.argmax(1)
    order = reader.orders[idx]
    v = value[row, idx]
    per_order = torch.stack([value.masked_fill(reader.orders[None] != k, -torch.inf).amax(1)
                             for k in range(1, 11)], dim=1)
    x1 = torch.cat((f[row, idx], tp[row, idx].softmax(1), strict[row, idx, None].sigmoid(),
                    per_order - v[:, None], v[:, None], order[:, None] / 10), dim=1)
    return active, p[row, idx], order, x1


@torch.inference_mode()
def physical(solver, x, p, k):
    out = torch.zeros(len(x), 15, dtype=torch.float32, device=x.device)
    for order in range(1, 11):
        rows = (k == order).nonzero().flatten()
        if not len(rows):
            continue
        observed, coords = x[rows], p[rows, :order]
        _, _, amp, residual = solver._linear_state(observed, coords)
        dummy = observed.real.new_zeros(len(rows))
        f = path.evidence(solver, observed, coords, amp, residual, observed,
                          dummy, dummy, dummy, dummy)
        out[rows] = torch.cat((f[:, :11], aperture.amplitude_agreement(solver, observed, coords)), dim=1)
    return out


def paired_features(solver, x, prior, kp, ls, kl, s, pre):
    both = (kl > 0).nonzero().flatten()
    x, prior, kp, ls, kl, s, pre = (v[both] for v in (x, prior, kp, ls, kl, s, pre))
    a, b = physical(solver, x, prior, kp), physical(solver, x, ls, kl)
    ids = torch.arange(prior.shape[1], device=x.device)
    pvalid, lvalid = ids[None] < kp[:, None], ids[None] < kl[:, None]
    delta = (prior[:, :, None] - ls[:, None, :]) / prior.new_tensor([64., 256.])
    dist = delta.square().sum(-1).sqrt()
    toward_l = dist.masked_fill(~lvalid[:, None], torch.inf).amin(2)
    toward_p = dist.masked_fill(~pvalid[:, :, None], torch.inf).amin(1)
    aligned = torch.stack((((toward_l < .05) & pvalid).sum(1) / kp,
                           ((toward_p < .05) & lvalid).sum(1) / kl,
                           torch.where(pvalid, toward_l, 0.).sum(1) / kp,
                           torch.where(lvalid, toward_p, 0.).sum(1) / kl,
                           kl / 10, (kl - kp) / 10, s), dim=1).float()
    return both, torch.cat((pre, a, b, b - a, aligned), dim=1)


def ls_output(solver, x, cutoff):
    p, rss = joint.fit_path(solver, x, max_components=base.MAX_ORDER)
    k, confidence = detection.ls_choices(rss, threshold=cutoff)
    p = np.nan_to_num(p[np.arange(len(k)), (k - 1).clip(0)])
    return p, k, confidence - cutoff


def collect(net, solver, reader, rs, cutoff, ls_cut, seen, out):
    xp_parts, opportunity, xq_parts, counts, changes, iq = [], [], [], [], [], []
    for i, spec in enumerate(TRAIN):
        a = pursuit.population(spec, SEEDS["train"] + i)
        iq.extend(joint.check_split(a, seen))
        valid = 0
        for lo in range(0, len(a["signals"]), base.BATCH):
            x = torch.as_tensor(a["signals"][lo:lo + base.BATCH], device=solver.device)
            active, p, k, x1 = pre_features(net, solver, reader, rs, x, cutoff)
            if not len(active):
                continue
            x = x[active]
            idx = lo + active.cpu().numpy()
            pos, order, score = ls_output(solver, x, ls_cut)
            ls, kl, confidence = base.tensors((pos, order, score), solver.device)
            both, post = paired_features(solver, x, p, k, ls, kl, confidence, x1)
            good = np.zeros(len(k), dtype=np.float32)
            if len(both):
                j = both.cpu().numpy()
                candidates = torch.stack((p[both], ls[both]), dim=1).cpu().numpy()
                k2 = torch.stack((k[both], kl[both]), dim=1).cpu().numpy()
                tp, strict = previous.true_metrics(candidates, k2, a["truth"][idx[j]], a["k"][idx[j]])
                delta = np.column_stack((tp[:, 1] - tp[:, 0], strict[:, 1] - strict[:, 0]))
                good[j] = 2 * delta[:, 0] - detection.RATIO * (k2[:, 1] - k2[:, 0]) + STRICT_WEIGHT * delta[:, 1] > 0
                xq_parts.append(post.cpu().numpy())
                counts.append(k2)
                changes.append(delta.astype(np.int64))
                valid += len(j)
            xp_parts.append(x1.cpu().numpy())
            opportunity.append(good)
        print("comparison contexts", spec["tag"], valid, "of", len(a["signals"]), flush=True)
    (out / "train_iq.txt").write_text("\n".join(iq) + "\n")
    return tuple(np.concatenate(v) for v in (xp_parts, opportunity, xq_parts, counts, changes))


def post_logits(model, x, k):
    z = model(x)
    coordinate = torch.arange(-10, 11, device=x.device)
    valid = (coordinate >= -k[:, :1]) & (coordinate <= k[:, 1:])
    ordinary = z[:, :21].masked_fill(~valid, -torch.inf)
    strict_valid = torch.stack((k[:, 0] == 2, torch.ones_like(k[:, 0], dtype=torch.bool), k[:, 1] == 2), dim=1)
    exact = z[:, 21:].masked_fill(~strict_valid, -torch.inf)
    return ordinary, exact


def fit_models(data, out, device):
    f, y, q, k, delta = data
    np.savez_compressed(out / "training_features.npz", pre=f, opportunity=y, post=q, orders=k, delta=delta)
    pre, hit, post, k, delta = base.tensors(data, device)
    pm, qm = head(pre.shape[1], 1).to(device), head(post.shape[1], 24).to(device)
    ps = dict(mean=pre.mean(0), scale=pre.std(0).clamp_min(.001))
    qs = dict(mean=post.mean(0), scale=post.std(0).clamp_min(.001))
    pre, post = previous.normalized(pre, ps), previous.normalized(post, qs)
    opt = torch.optim.AdamW([*pm.parameters(), *qm.parameters()], lr=.001, weight_decay=.001)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.0001)
    history = []
    for epoch in range(EPOCHS):
        loss = torch.zeros((), device=device)
        for ids in torch.randperm(len(pre), device=device).split(128):
            opt.zero_grad(set_to_none=True)
            err = F.binary_cross_entropy_with_logits(pm(pre[ids]).flatten(), hit[ids])
            err.backward()
            opt.step()
            loss += err.detach() * len(ids) / len(pre)
        for ids in torch.randperm(len(post), device=device).split(128):
            opt.zero_grad(set_to_none=True)
            ordinary, exact = post_logits(qm, post[ids], k[ids])
            err = F.cross_entropy(ordinary, delta[ids, 0] + 10) + .6 * F.cross_entropy(exact, delta[ids, 1] + 1)
            err.backward()
            opt.step()
            loss += err.detach() * len(ids) / len(post)
        decay.step()
        history.append(float(loss))
        if not np.isfinite(history[-1]):
            raise FloatingPointError("Nonfinite comparison training loss")
        if (epoch + 1) % 8 == 0:
            print("epoch", epoch + 1, history[-1], flush=True)
    with torch.inference_mode():
        cutoff = float(torch.quantile(pm.eval()(pre).flatten(), TRAIN_CALL_QUANTILE))
    torch.save(dict(state=pm.state_dict(), **ps), out / "pre.pt")
    torch.save(dict(state=qm.state_dict(), **qs), out / "post.pt")
    return cutoff, history


@torch.inference_mode()
def choose_pair(solver, qm, qs, x, p0, k0, ls, kl, s, f):
    both, x2 = paired_features(solver, x, p0, k0, ls, kl, s, f)
    use = torch.zeros(len(k0), dtype=torch.bool, device=x.device)
    if len(both):
        k = torch.stack((k0[both], kl[both]), dim=1)
        ordinary, exact = post_logits(qm, previous.normalized(x2, qs), k)
        t = (ordinary.softmax(1) * torch.arange(-10, 11, device=x.device)).sum(1)
        strict = (exact.softmax(1) * torch.arange(-1, 2, device=x.device)).sum(1)
        use[both] = 2 * t - detection.RATIO * (k[:, 1] - k[:, 0]) + STRICT_WEIGHT * strict > 0
    return use


@torch.inference_mode()
def apply(env, x, mode, supplied=None):
    net, solver, reader, rs, pm, ps, qm, qs, gate, ls_cut, call_cut = env
    idx, base_p, base_k, f = pre_features(net, solver, reader, rs, x, gate)
    p = x.real.new_zeros(len(x), 10, 2)
    k = torch.zeros(len(x), device=x.device, dtype=torch.long)
    offered = torch.zeros(len(x), device=x.device, dtype=torch.bool)
    changed = offered.clone()
    if len(idx):
        p[idx], k[idx] = base_p, base_k
        if mode == "path":
            return p, k, offered, changed
        if mode == "selective":
            take = pm(previous.normalized(f, ps)).flatten() > call_cut
            idx, base_p, base_k, f = (v[take] for v in (idx, base_p, base_k, f))
        if len(idx):
            offered[idx] = True
            if supplied is None:
                values = ls_output(solver, x[idx], ls_cut)
                ls, kl, s = base.tensors(values, x.device)
            else:
                ls, kl, s = (v[idx] for v in supplied)
            use = choose_pair(solver, qm, qs, x[idx], base_p, base_k, ls, kl, s, f)
            p[idx[use]], k[idx[use]] = ls[use], kl[use]
            changed[idx[use]] = True
    return p, k, offered, changed


@torch.inference_mode()
def evaluation_arms(env, x, supplied):
    """Share computed features and decisions across paired evaluation arms."""
    net, solver, reader, rs, pm, ps, qm, qs, gate, _, cutoff = env
    idx, p0, k0, f = pre_features(net, solver, reader, rs, x, gate)
    p = x.real.new_zeros(len(x), 10, 2)
    k = torch.zeros(len(x), device=x.device, dtype=torch.long)
    flags = torch.zeros(len(x), device=x.device, dtype=torch.bool)
    arms = {arm: (p.clone(), k.clone(), flags.clone(), flags.clone()) for arm in ARMS[1:]}
    if not len(idx):
        return arms
    ls, kl, score = (v[idx] for v in supplied)
    switch = choose_pair(solver, qm, qs, x[idx], p0, k0, ls, kl, score, f)
    request = pm(previous.normalized(f, ps)).flatten() > cutoff
    for arm, condition in (("path", torch.zeros_like(request)), ("full", torch.ones_like(request)),
                           ("selective", request)):
        new_p, new_k, offered, changed = arms[arm]
        use = condition & switch
        new_p[idx] = torch.where(use[:, None, None], ls, p0)
        new_k[idx] = torch.where(use, kl, k0)
        offered[idx], changed[idx] = condition, use
    return arms


def compare(env, out, seen):
    solver = env[1]
    reports, timing = {}, {}
    for i, spec in enumerate(TEST):
        tag = spec["tag"]
        a = pursuit.population(spec, SEEDS["test"] + i)
        iq = joint.check_split(a, seen)
        ls, rss = joint.fresh_ls(solver, a["signals"])
        k, rating = detection.ls_choices(rss, threshold=env[-2])
        p = np.nan_to_num(ls[np.arange(len(k)), (k - 1).clip(0)])
        arrays = dict(iq=iq, truth=a["truth"], truth_count=a["k"], snr=a["snr"],
                      LS_position=p, LS_count=k)
        if tag == "fresh_pair":
            arrays["group"] = a["group"]
        chunks = {arm: [] for arm in ARMS[1:]}
        for lo in range(0, len(p), base.BATCH):
            s = slice(lo, lo + base.BATCH)
            x = torch.as_tensor(a["signals"][s], device=solver.device)
            supplied = base.tensors((p[s], k[s], rating[s] - env[-2]), solver.device)
            for arm, result in evaluation_arms(env, x, supplied).items():
                chunks[arm].append(tuple(v.cpu().numpy() for v in result))
        for arm, parts in chunks.items():
            for field, values in zip(("position", "count", "request", "switch"), zip(*parts)):
                arrays[f"{arm}_{field}"] = np.concatenate(values)
        reports[tag] = population_scores(arrays, a, tag)
        print("evaluation", tag, reports[tag]["all"], flush=True)
        np.savez_compressed(out / f"{tag}.npz", **arrays)
    original = joint.DetectionLS()
    perms = tuple(itertools.permutations(ARMS))
    for i, spec in enumerate(TEST):
        a = pursuit.population(dict(spec, n=12), SEEDS["timing"] + i)
        iq = joint.check_split(a, seen)
        elapsed = {arm: [] for arm in ARMS}
        for j, obs in enumerate(a["signals"]):
            for arm in perms[j % len(perms)]:
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                x = torch.as_tensor(obs[None], device=solver.device)
                if arm == "LS":
                    p, k, _ = ls_output(original, x, env[-2])
                else:
                    p, k, _, _ = (v.cpu().numpy() for v in apply(env, x, arm))
                torch.cuda.synchronize()
                if j >= 4:
                    elapsed[arm].append((time.perf_counter_ns() - start) * 1e-6)
        timing[spec["tag"]] = dict(iq=iq[4:].tolist(), times_ms=elapsed)
        print("timing", spec["tag"], {arm: float(np.median(v)) for arm, v in elapsed.items()}, flush=True)
    return reports, timing


def population_scores(arrays, a, tag):
    original = arrays["path_count"] > 0
    for mode in ("full", "selective"):
        np.testing.assert_array_equal(arrays[f"{mode}_count"] > 0, original)
    assert not (arrays["selective_switch"] & ~arrays["full_switch"]).any()
    counts, strict = {}, {}
    for arm in ARMS:
        r, s = pursuit.summarize(a, arrays[f"{arm}_position"], arrays[f"{arm}_count"], tag)
        arrays[f"{arm}_counts"] = counts[arm] = r
        if s is not None:
            arrays[f"{arm}_strict"] = strict[arm] = s
    report = {}
    groups = pursuit.groups(a, tag)
    if tag != "noise":
        groups.update({f"K{int(k)}": a["k"] == k for k in np.unique(a["k"])})
    for label, m in groups.items():
        report[label] = {arm: detection.summarize(r[m]) for arm, r in counts.items()}
        for arm, s in strict.items():
            report[label][arm]["strict"] = int(s[m].sum())
    if tag != "noise":
        report["paired_ci"] = {mode: {arm: joint.paired(counts[mode], counts[arm])
                              for arm in ARMS[:2]} for mode in ARMS[2:]}
    report["requests"] = {mode: int(arrays[f"{mode}_request"].sum()) for mode in ARMS[2:]}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "score"))
    args = parser.parse_args()
    torch.manual_seed(SEEDS["head"])
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = joint.base.AREA
    out = root / "path_ls_arbitration_gpu_v1"
    net, solver, reader, rs, prior, seen = previous.setup(root)
    cutoff, ls_cut = prior["cutoff"], prior["ls_cutoff"]
    dependency = (Path(__file__), Path(aperture.__file__), Path(previous.__file__), Path(path.__file__))
    sources = {p.name: joint.data.digest(p) for p in dependency}
    if args.stage == "train":
        out.mkdir(exist_ok=False)
        data = collect(net, solver, reader, rs, cutoff, ls_cut, seen, out)
        call_cut, loss = fit_models(data, out, solver.device)
        (out / "training.json").write_text(json.dumps(dict(sources=sources, loss=loss, specs=TRAIN,
            head_sha256=prior["training"]["head_sha256"], call_cut=call_cut,
            call_quantile=TRAIN_CALL_QUANTILE, pre_examples=len(data[0]), post_examples=len(data[2]),
            weights={k: joint.data.digest(out / f"{k}.pt") for k in ("pre", "post")}), indent=2))
        return
    report = out / "summary.json"
    if report.exists():
        raise FileExistsError(report)
    meta = json.loads((out / "training.json").read_text())
    assert meta["sources"] == sources and meta["head_sha256"] == prior["training"]["head_sha256"]
    train = (out / "train_iq.txt").read_text().splitlines()
    assert len(train) == len(set(train)) == sum(x["n"] for x in TRAIN)
    assert seen.isdisjoint(train)
    seen.update(train)
    models = []
    for kind, width in (("pre", 1), ("post", 24)):
        checkpoint = out / f"{kind}.pt"
        assert meta["weights"][kind] == joint.data.digest(checkpoint)
        state = torch.load(checkpoint, map_location="cuda", weights_only=True)
        model = head(len(state["mean"]), width).cuda().eval()
        model.load_state_dict(state["state"])
        models.extend((model, state))
    env = (net, solver, reader, rs, *models, cutoff, ls_cut, meta["call_cut"])
    results, timing = compare(env, out, seen)
    report.write_text(json.dumps(dict(results=results, timing=timing, specs=TEST, training=meta,
        seeds=SEEDS, cutoff=cutoff, ls_cutoff=ls_cut, gpu=os.environ["CUDA_VISIBLE_DEVICES"]), indent=2))


if __name__ == "__main__":
    main()
