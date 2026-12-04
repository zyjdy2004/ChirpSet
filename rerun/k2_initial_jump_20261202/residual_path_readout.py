"""Choose a complete chirp set from fitted paths spanning all candidate orders."""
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

from rerun.k2_initial_jump_20261202 import residual_candidate_readout as short


base = short.base
joint = base.joint
pursuit = base.pursuit
detection = base.detection
ORDERS = np.r_[np.arange(1, 11), np.full(8, 2), np.full(4, 3)].astype(np.int64)
HEAD_SEED = 836572001
TRAIN_SEED = 836572101
TEST_SEED = 836572201
TIMING_SEED = 836572301
EPOCHS = 40
TRAIN = (
    dict(tag="fresh_pair", n=3072),
    dict(tag="imbalance", n=3072, k=[1, 10], snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="mixed", n=3072, k=[1, 10], snr=[-15, 30]),
    dict(tag="K3_imbalance_mid", n=2048, k=3, snr=[0, 10], amp=[.1, 1.]),
    dict(tag="K3_imbalance", n=2048, k=3, snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="noise", n=2048, k=0),
)
ARMS = ("LS", "direct", "greedy", "path")


class Readout(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), nn.SiLU())
        block = nn.TransformerEncoderLayer(64, 4, dim_feedforward=128, dropout=0.,
                                           batch_first=True, activation="gelu")
        self.interaction = nn.TransformerEncoder(block, 2, enable_nested_tensor=False)
        self.count = nn.Linear(64, 11)
        self.strict = nn.Linear(64, 1)
        self.register_buffer("orders", torch.from_numpy(ORDERS))
        self.register_buffer("hits", torch.arange(11, dtype=torch.float32))

    def forward(self, f):
        z = self.interaction(self.project(f))
        count = self.count(z).masked_fill(self.hits[None, None] > self.orders[None, :, None], -torch.inf)
        strict = self.strict(z).squeeze(-1)
        expected = (count.softmax(-1) * self.hits).sum(-1)
        value = 2 * expected - detection.RATIO * self.orders
        value = value + short.STRICT_WEIGHT * strict.sigmoid() * (self.orders == 2)
        return count, strict, value


def evidence(solver, x, p, amp, r, before, first, confidence, path_confidence, family):
    """Statistics on the complete fitted set, in units invariant to overall gain."""
    k = p.shape[1]
    raw = x.abs().square().sum(1).clamp_min(1e-16)
    rss = r.abs().square().sum(1).clamp_min(1e-16)
    previous = before.abs().square().sum(1).clamp_min(1e-16)
    atoms = solver.atoms(p)
    gram = atoms.mH @ atoms
    conditional = base.control.whole.component.conditional_gain(gram, amp)
    gain = (conditional * (128 - k) / rss[:, None]).log1p()
    magnitude = (amp.abs() * (128 / rss[:, None]).sqrt()).log1p()
    diagonal = torch.eye(k, device=x.device, dtype=torch.bool)
    coherence = ((gram.abs() / 128) - diagonal.to(rss)).abs().amax((1, 2))
    if k > 1:
        delta = (p[:, :, None] - p[:, None]) / p.new_tensor([1., 4.])
        distance = delta.square().sum(3).masked_fill(diagonal[None], torch.inf)
        closest = distance.amin((1, 2)).sqrt().log1p()
    else:
        closest = torch.zeros_like(rss)
    return torch.stack((
        (rss / raw).log(), (rss / previous).log(),
        ((previous - rss).clamp_min(0) * 128 / rss).log1p(),
        gain.amin(1), gain.amax(1), gain.mean(1), magnitude.amin(1), magnitude.amax(1),
        magnitude.mean(1), coherence, closest, first, confidence, path_confidence,
        torch.full_like(rss, k / 10), family,
    ), 1).float()


@torch.inference_mode()
def complete_path(net, solver, x, cutoff):
    """Continue the direct path to order ten and retain independent low-order alternatives."""
    raw, power = net.raw_field(x.to(torch.complex64))
    first_seed, first = net.propose(raw, power, x.to(torch.complex64), x.real.new_empty(len(x), 0, 2),
                                   torch.zeros(len(x), device=x.device, dtype=torch.long))
    active = (first > cutoff).nonzero().flatten()
    if not len(active):
        return active, None, None
    x, raw, power, first, seed = x[active], raw[active], power[active], first[active], first_seed[active]
    n = len(active)
    r = x
    prefix = x.real.new_empty((n, 0, 2))
    path_confidence = first
    features, alternatives, direct_p, extra_p = [], [], [], []
    for depth in range(base.MAX_ORDER):
        before = r
        if depth:
            order = torch.full((n,), depth, device=x.device, dtype=torch.long)
            seed, confidence = net.propose(raw, power, r.to(torch.complex64), prefix.float(), order)
            path_confidence = torch.minimum(path_confidence, confidence)
        else:
            confidence = first
        if depth in (1, 2):
            pos, rr, context = short.bank(net, solver, x, raw, power, r, prefix)
            dim = pos.shape[1]
            xx = x[:, None].expand(-1, dim, -1).flatten(0, 1)
            pp = pos.flatten(0, 1)
            _, a_alt = solver.evaluate(xx, pp)
            direct_confidence = confidence.repeat_interleave(dim)
            terminal = evidence(solver, xx, pp, a_alt, rr.flatten(0, 1),
                                r.repeat_interleave(dim, 0), first.repeat_interleave(dim),
                                direct_confidence, path_confidence.repeat_interleave(dim),
                                torch.ones_like(direct_confidence))
            alternatives.append(torch.cat((terminal.reshape(n, dim, -1), context), 2))
            extra_p.append(F.pad(pos, (0, 0, 0, base.MAX_ORDER - pos.shape[2])))
        start = torch.cat((prefix, seed[:, None].double()), 1)
        prefix, a, r, _ = solver.fit(x, start, iterations=base.REFINEMENT_STEPS)
        terminal = evidence(solver, x, prefix, a, r, before, first, confidence, path_confidence,
                            torch.zeros_like(confidence))
        features.append(F.pad(terminal, (0, 34)))
        direct_p.append(F.pad(prefix, (0, 0, 0, base.MAX_ORDER - prefix.shape[1])))
    p = torch.cat((torch.stack(direct_p, 1), *extra_p), 1)
    f = torch.cat((torch.stack(features, 1), *alternatives), 1)
    return active, p, f


def labels(p, truth, count):
    tp = np.empty(p.shape[:2], dtype=np.int64)
    k2 = count == 2
    strict = np.zeros(p.shape[:2], dtype=np.float32)
    for j, order in enumerate(ORDERS):
        for row, k in enumerate(count):
            tp[row, j] = detection.match(p[row, j, :order], truth[row, :k])[0]
        if order == 2 and k2.any():
            two = truth[k2, :2]
            _, tolerance = joint.data.truth_labels(two)
            strict[k2, j] = joint.base.score.strict_match(p[k2, j, :2], two, tolerance)["success"]
    return tp, strict


def fit_head(readout, x, tp, exact):
    """Learn absolute quality and the ranking of all available exits jointly."""
    logits, strict, utility = readout(x)
    ordinary = F.cross_entropy(logits.flatten(0, 1), tp.flatten())
    pair = readout.orders == 2
    strict_loss = F.binary_cross_entropy_with_logits(strict[:, pair], exact[:, pair])
    realized = 2 * tp - detection.RATIO * readout.orders + short.STRICT_WEIGHT * exact
    # A nonzero temperature preserves information about near-tied actions.
    target = (realized / .6).softmax(1)
    rank = -(target * (utility / .6).log_softmax(1)).sum(1).mean()
    return ordinary + .5 * strict_loss + .35 * rank


def all_seen(folder, previous):
    seen = short.existing_observations(folder)
    path = previous / "train_iq.txt"
    if path.exists():
        seen.update(path.read_text().splitlines())
    for p in previous.glob("*.npz"):
        with np.load(p) as z:
            if "iq" in z:
                seen.update(z["iq"])
    return seen


def collect(net, solver, cutoff, out, seen):
    parts, ids = [], []
    for i, spec in enumerate(TRAIN):
        a = pursuit.population(spec, TRAIN_SEED + i)
        ids.extend(joint.check_split(a, seen))
        eligible = 0
        for lo in range(0, len(a["signals"]), base.BATCH):
            rows = slice(lo, lo + base.BATCH)
            x = torch.as_tensor(a["signals"][rows], device=solver.device)
            active, p, context = complete_path(net, solver, x, cutoff)
            if len(active):
                idx = active.cpu().numpy()
                tp, strict = labels(p.cpu().numpy(), a["truth"][rows][idx], a["k"][rows][idx])
                parts.append((context.cpu().numpy(), tp, strict))
                eligible += len(active)
        print("complete paths", spec["tag"], eligible, "of", len(a["k"]), flush=True)
    (out / "train_iq.txt").write_text("\n".join(ids) + "\n")
    return tuple(np.concatenate(v) for v in zip(*parts))


def train(net, solver, cutoff, out, seen, parent_sha, greedy_sha):
    f, y, s = collect(net, solver, cutoff, out, seen)
    np.savez_compressed(out / "training_features.npz", features=f, tp=y, strict=s, orders=ORDERS)
    x, tp, exact = base.tensors((f, y, s), solver.device)
    mean = x.mean((0, 1))
    scale = x.std((0, 1)).clamp_min(.001)
    x = (x - mean) / scale
    model = Readout(x.shape[-1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0007, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.00007)
    history = []
    for epoch in range(EPOCHS):
        report = torch.zeros((), device=x.device)
        for row in torch.randperm(len(x), device=x.device).split(128):
            opt.zero_grad(set_to_none=True)
            loss = fit_head(model, x[row], tp[row], exact[row])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            report += loss.detach() * len(row)
        schedule.step()
        history.append(float(report / len(x)))
        if not np.isfinite(history[-1]):
            raise FloatingPointError("Nonfinite training objective")
        if (epoch + 1) % 4 == 0:
            print("epoch", epoch + 1, history[-1], flush=True)
    torch.save(dict(state=model.state_dict(), mean=mean, scale=scale), out / "head.pt")
    (out / "training.json").write_text(json.dumps(dict(
        source_sha256=joint.data.digest(Path(__file__)), head_sha256=joint.data.digest(out / "head.pt"),
        parent_sha256=parent_sha, greedy_sha256=greedy_sha, loss=history, eligible=len(x),
        parameters=sum(p.numel() for p in model.parameters()), orders=ORDERS.tolist(),
        populations=TRAIN, seed=TRAIN_SEED, records=sum(s["n"] for s in TRAIN)), indent=2))


@torch.inference_mode()
def select(net, solver, model, state, x, cutoff):
    active, p, f = complete_path(net, solver, x, cutoff)
    position = x.real.new_zeros(len(x), base.MAX_ORDER, 2)
    count = torch.zeros(len(x), device=x.device, dtype=torch.long)
    selected = torch.full_like(count, -1)
    if len(active):
        _, _, value = model((f - state["mean"]) / state["scale"])
        idx = value.argmax(1)
        row = torch.arange(len(idx), device=x.device)
        position[active] = p[row, idx]
        count[active] = model.orders[idx]
        selected[active] = idx
    return position, count, selected


@torch.inference_mode()
def compare(out, net, solver, cutoff, model, state, greedy, old_state, seen):
    reports, timings = {}, {}
    baseline = joint.base.AREA / "pursuit_readout_gpu_v1" / "summary.json"
    ls_cut = json.loads(baseline.read_text())["cutoffs"]["LS"]
    for i, spec in enumerate(base.TEST):
        tag = spec["tag"]
        a = pursuit.population(spec, TEST_SEED + i)
        iq = joint.check_split(a, seen)
        p, n, _ = base.predict(net, solver, a["signals"], cutoff)
        arrays = dict(iq=iq, truth=a["truth"], truth_count=a["k"], snr=a["snr"],
                      direct_position=p, direct_count=n)
        greedy_chunks, path_chunks = [], []
        for lo in range(0, len(iq), base.BATCH):
            x = torch.as_tensor(a["signals"][lo:lo + base.BATCH], device=solver.device)
            greedy_chunks.append(tuple(v.cpu().numpy() for v in short.choose(net, solver, greedy, old_state, x, cutoff)))
            path_chunks.append(tuple(v.cpu().numpy() for v in select(net, solver, model, state, x, cutoff)))
        arrays["greedy_position"], arrays["greedy_count"] = (np.concatenate(v) for v in zip(*greedy_chunks))
        arrays["path_position"], arrays["path_count"], arrays["candidate_id"] = (
            np.concatenate(v) for v in zip(*path_chunks))
        np.testing.assert_array_equal(arrays["greedy_count"] > 0, n > 0)
        np.testing.assert_array_equal(arrays["path_count"] > 0, n > 0)
        ls, rss = joint.fresh_ls(solver, a["signals"])
        k, _ = detection.ls_choices(rss, threshold=ls_cut)
        arrays["LS_position"], arrays["LS_count"] = np.nan_to_num(ls[np.arange(len(k)), (k - 1).clip(0)]), k
        if tag == "fresh_pair":
            arrays["group"] = a["group"]
        counts, strict = {}, {}
        for arm in ARMS:
            x, s = pursuit.summarize(a, arrays[arm + "_position"], arrays[arm + "_count"], tag)
            arrays[arm + "_counts"] = counts[arm] = x
            if s is not None:
                arrays[arm + "_strict"] = strict[arm] = s
        groups = pursuit.groups(a, tag)
        if tag != "noise":
            groups.update({f"K{int(k)}": a["k"] == k for k in np.unique(a["k"])})
        report = {}
        for label, mask in groups.items():
            report[label] = {arm: detection.summarize(x[mask]) for arm, x in counts.items()}
            for arm, s in strict.items():
                report[label][arm]["strict"] = int(s[mask].sum())
        if tag != "noise":
            report["paired_ci"] = {arm: joint.paired(counts["path"], counts[arm]) for arm in ARMS[:-1]}
        reports[tag] = report
        np.savez_compressed(out / (tag + ".npz"), **arrays)
        print("evaluation", tag, report["all"], flush=True)
    original = joint.DetectionLS()
    permutations = tuple(itertools.permutations(ARMS))
    for i, spec in enumerate(base.TEST):
        a = pursuit.population(dict(spec, n=12), TIMING_SEED + i)
        iq = joint.check_split(a, seen)
        elapsed = {arm: [] for arm in ARMS}
        for row, obs in enumerate(a["signals"]):
            for arm in permutations[row % len(permutations)]:
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                x = torch.as_tensor(obs[None], device=solver.device)
                if arm == "LS":
                    p, rss = joint.fit_path(original, x, max_components=base.MAX_ORDER)
                    k, _ = detection.ls_choices(rss, threshold=ls_cut)
                    _ = p[0, max(int(k[0]) - 1, 0)]
                elif arm == "direct":
                    _ = tuple(v.cpu().numpy() for v in base.estimate(net, solver, x, cutoff, base.CONTINUATION))
                elif arm == "greedy":
                    _ = tuple(v.cpu().numpy() for v in short.choose(net, solver, greedy, old_state, x, cutoff))
                else:
                    _ = tuple(v.cpu().numpy() for v in select(net, solver, model, state, x, cutoff))
                torch.cuda.synchronize()
                if row >= 4:
                    elapsed[arm].append((time.perf_counter_ns() - start) * 1e-6)
        timings[spec["tag"]] = dict(iq=iq[4:].tolist(), times_ms=elapsed)
        print("timing", spec["tag"], {arm: float(np.median(t)) for arm, t in elapsed.items()}, flush=True)
    return reports, timings, ls_cut


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "score"))
    args = parser.parse_args()
    torch.manual_seed(HEAD_SEED)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    root = joint.base.AREA
    out = root / "residual_path_readout_gpu_v1"
    parent = root / "residual_aperture_network_gpu_v1"
    previous = root / "residual_candidate_readout_gpu_v1"
    p_train = json.loads((parent / "training.json").read_text())
    g_train = json.loads((previous / "training.json").read_text())
    assert p_train["sources"] == base.path_identity()
    assert g_train["source_sha256"] == joint.data.digest(Path(short.__file__))
    assert p_train["weight_sha256"] == joint.data.digest(parent / "network.pt")
    assert g_train["head_sha256"] == joint.data.digest(previous / "head.pt")
    cutoff = json.loads((parent / "calibration.json").read_text())["cutoff"]
    net = base.ResidualApertureNetwork().cuda().eval()
    net.load_state_dict(torch.load(parent / "network.pt", map_location="cuda", weights_only=True))
    solver = base.CachedDetectionLS()
    seen = all_seen(parent, previous)
    ids = p_train["weight_sha256"], g_train["head_sha256"]
    if args.stage == "train":
        out.mkdir(exist_ok=False)
        train(net, solver, cutoff, out, seen, *ids)
        return
    summary = out / "summary.json"
    if summary.exists():
        raise FileExistsError(summary)
    training = json.loads((out / "training.json").read_text())
    assert training["source_sha256"] == joint.data.digest(Path(__file__))
    assert training["head_sha256"] == joint.data.digest(out / "head.pt")
    assert (training["parent_sha256"], training["greedy_sha256"]) == ids
    archive = (out / "train_iq.txt").read_text().splitlines()
    assert len(archive) == len(set(archive)) == training["records"] and seen.isdisjoint(archive)
    seen.update(archive)
    state = torch.load(out / "head.pt", map_location="cuda", weights_only=True)
    model = Readout(len(state["mean"])).cuda().eval()
    model.load_state_dict(state["state"])
    old = torch.load(previous / "head.pt", map_location="cuda", weights_only=True)
    greedy = short.model_head(len(old["mean"])).cuda().eval()
    greedy.load_state_dict(old["state"])
    results, timing, ls_cut = compare(out, net, solver, cutoff, model, state, greedy, old, seen)
    summary.write_text(json.dumps(dict(training=training, results=results, timing=timing,
        test_seed=TEST_SEED, test_specs=base.TEST, timing_seed=TIMING_SEED, cutoff=cutoff,
        ls_cutoff=ls_cut, gpu=os.environ["CUDA_VISIBLE_DEVICES"]), indent=2))


if __name__ == "__main__":
    main()
