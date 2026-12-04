"""Select geometry within order two, then compare actual winners across orders."""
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

from rerun.k2_initial_jump_20261202 import diagnose_tied_pair_refinement as tied


path = tied.run
base, joint, pursuit, detection = path.base, path.joint, path.pursuit, path.detection
SEEDS = dict(head=836575001, geometry=836575101, order=836575201, test=836575301, timing=836575401)
GEOMETRY_TRAIN = (
    dict(tag="fresh_pair", n=4096),
    dict(tag="mixed", n=1024, k=[2, 10], snr=[-15, 30]),
    dict(tag="singleton", n=1024, k=1, snr=[-15, 30], amp=[.1, 1.]),
)
ORDER_TRAIN = (
    dict(tag="fresh_pair", n=2048),
    dict(tag="singleton", n=1024, k=1, snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="imbalance", n=2048, k=[1, 10], snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="mixed", n=1536, k=[1, 10], snr=[-15, 30]),
    dict(tag="K3_imbalance", n=1024, k=3, snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="noise", n=512, k=0),
)
TEST = tuple(dict(s, n=1024) if s["tag"] == "fresh_pair" else dict(s) for s in base.TEST)
ARMS = ("LS", "path", "two_stage")
EPOCHS = 36
GEOM_WEIGHT = .30
GEOMETRY_WIDTH = 14


class Geometry(nn.Module):
    def __init__(self):
        super().__init__()
        self.fit = nn.Sequential(nn.Linear(GEOMETRY_WIDTH, 64), nn.LayerNorm(64), nn.SiLU(),
                                 nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 2))

    def forward(self, x):
        y = self.fit(x)
        return 2 * y[..., 0].sigmoid(), y[..., 1]


class Order(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(width, 72), nn.LayerNorm(72), nn.SiLU(),
                                    nn.Linear(72, 56), nn.SiLU())
        self.value = nn.Sequential(nn.Linear(168, 64), nn.SiLU(), nn.Linear(64, 2))
        self.count = nn.Linear(112, 11)

    def forward(self, x):
        z = self.encode(x)
        context = torch.cat((z.mean(1), z.amax(1)), -1)
        broadcast = context[:, None].expand(-1, z.shape[1], -1)
        return self.value(torch.cat((z, broadcast), -1)), self.count(context)


@torch.inference_mode()
def geometry_bank(solver, x, p, first):
    f_pos, _ = tied.tied_fit(solver, x, p, 0)
    g_pos, _ = tied.tied_fit(solver, x, p, 1)
    pos = torch.stack((p, f_pos, g_pos), dim=1)
    obs = x.repeat_interleave(3, 0)
    flat = pos.flatten(0, 1)
    atoms, _, amp, residual = solver._linear_state(obs, flat)
    gram = atoms.mH @ atoms
    rss = residual.abs().square().sum(1).clamp_min(1e-16).reshape(len(x), 3)
    scale = (128 / rss.reshape(-1)).sqrt()
    mag = (amp.abs() * scale[:, None]).log1p()
    gap = ((flat[:, 0] - flat[:, 1]).abs() / flat.new_tensor([1., 4.])).log1p()
    gain = base.control.whole.component.conditional_gain(gram, amp)
    gain = (gain * scale[:, None].square()).log1p()
    raw = obs.abs().square().sum(1).clamp_min(1e-16)
    mode = torch.eye(3, device=x.device, dtype=raw.dtype).expand(len(x), -1, -1)
    continuous = torch.cat((
        (rss.reshape(-1) / raw).log()[:, None], (rss / rss[:, :1]).log().reshape(-1, 1),
        mag.amin(1, keepdim=True), mag.amax(1, keepdim=True), gap,
        gain.amin(1, keepdim=True), gain.amax(1, keepdim=True),
        (gram[:, 0, 1].abs() / 128)[:, None], first.repeat_interleave(3)[:, None],
        raw.log()[:, None],
    ), dim=1).reshape(len(x), 3, -1)
    return pos, torch.cat((continuous, mode), dim=2).float()


@torch.inference_mode()
def original(net, solver, reader, state, x, cutoff):
    active, p, f = path.complete_path(net, solver, x, cutoff)
    if not len(active):
        return active, None
    rows = torch.arange(len(active), device=x.device)
    _, _, utility = reader((f - state["mean"]) / state["scale"])
    orders = reader.orders
    final = utility.argmax(1)
    k = orders[final]
    best = torch.stack([utility.masked_fill(orders[None] != order, -torch.inf).argmax(1)
                        for order in range(1, 11)], dim=1)
    best_p = p[rows[:, None], best]
    best_f = f[rows[:, None], best]
    geo_p, geo_f = geometry_bank(solver, x[active], best_p[:, 1, :2], best_f[:, 1, 11])
    value = utility[rows[:, None], best] - utility[rows, final, None]
    return active, (p[rows, final], k, best_p, best_f, value, geo_p, geo_f)


def normalized(x, state):
    return (x - state["mean"]) / state["scale"]


@torch.inference_mode()
def shortlist(geo, geo_state, payload):
    p0, k0, p, f, value, geo_p, geo_f = payload
    rows = torch.arange(len(p), device=p.device)
    tp, strict = geo(normalized(geo_f, geo_state))
    idx = (2 * tp + GEOM_WEIGHT * strict.sigmoid()).argmax(1)
    pos = p.clone()
    pos[:, 1, :2] = geo_p[rows, idx]
    stamp = f.new_zeros(len(f), 10, GEOMETRY_WIDTH + 2)
    stamp[:, 1] = torch.cat((geo_f[rows, idx], tp[rows, idx, None], strict[rows, idx, None]), dim=1)
    policy = torch.cat((f, value[:, :, None], (k0 / 10)[:, None, None].expand(-1, 10, 1), stamp), dim=2)
    return pos, policy, idx


def true_metrics(p, orders, truth, cardinality):
    tp = np.empty(p.shape[:2], dtype=np.float32)
    strict = np.zeros_like(tp)
    order_by_row = np.broadcast_to(orders, tp.shape)
    half = cardinality == 2
    _, tol = joint.data.truth_labels(truth[half, :2])
    for col in range(p.shape[1]):
        for row, k in enumerate(order_by_row[:, col]):
            tp[row, col] = detection.match(p[row, col, :k], truth[row, :cardinality[row]])[0]
        valid = half & (order_by_row[:, col] == 2)
        if valid.any():
            strict[valid, col] = joint.base.score.strict_match(p[valid, col, :2], truth[valid, :2],
                tol[valid[half]])["success"]
    return tp, strict


def collect(net, solver, reader, state, cutoff, specs, seen, kind, out, geo=None, gs=None):
    features, labels, hashes = [], [], []
    for i, spec in enumerate(specs):
        a = pursuit.population(spec, SEEDS[kind] + i)
        hashes.extend(joint.check_split(a, seen))
        eligible = 0
        for lo in range(0, len(a["signals"]), base.BATCH):
            x = torch.as_tensor(a["signals"][lo:lo + base.BATCH], device=solver.device)
            active, payload = original(net, solver, reader, state, x, cutoff)
            if not len(active):
                continue
            idx = lo + active.cpu().numpy()
            truth, cardinality = a["truth"][idx], a["k"][idx]
            if kind == "geometry":
                p, context = payload[-2:]
                tp, strict = true_metrics(p.cpu().numpy(), np.array([2, 2, 2]), truth, cardinality)
            else:
                p, context, _ = shortlist(geo, gs, payload)
                tp, strict = true_metrics(p.cpu().numpy(), np.arange(1, 11), truth, cardinality)
                b0, b1 = true_metrics(payload[0][:, None].cpu().numpy(), payload[1][:, None].cpu().numpy(),
                                      truth, cardinality)
                tp, strict = tp - b0, strict - b1
            features.append(context.cpu().numpy())
            labels.append((tp, strict, cardinality))
            eligible += len(active)
        print(kind, spec["tag"], eligible, "of", len(a["k"]), flush=True)
    (out / f"{kind}_train_iq.txt").write_text("\n".join(hashes) + "\n")
    tp, strict, card = (np.concatenate(v) for v in zip(*labels))
    return np.concatenate(features), tp, strict, card


def learn(data, out, kind, device):
    f, tp, strict, card = data
    np.savez_compressed(out / f"{kind}_features.npz", features=f, tp=tp, strict=strict, true_order=card)
    x, y, z, k = base.tensors(data, device)
    k = k.long()
    state = dict(mean=x.mean((0, 1)), scale=x.std((0, 1)).clamp_min(.001))
    x = normalized(x, state)
    model = (Geometry() if kind == "geometry" else Order(f.shape[-1])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.0001)
    history = []
    for epoch in range(EPOCHS):
        value = torch.zeros((), device=device)
        for idx in torch.randperm(len(x), device=device).split(128):
            opt.zero_grad(set_to_none=True)
            if kind == "geometry":
                tp, strict = model(x[idx])
                loss = F.mse_loss(tp, y[idx]) + .5 * F.binary_cross_entropy_with_logits(strict, z[idx])
            else:
                pred, order = model(x[idx])
                loss = F.mse_loss(pred[..., 0], y[idx]) + F.mse_loss(pred[..., 1], z[idx])
                loss = loss + .15 * F.cross_entropy(order, k[idx])
            loss.backward()
            opt.step()
            value += loss.detach() * len(idx)
        schedule.step()
        history.append(float(value / len(x)))
        if not np.isfinite(history[-1]):
            raise FloatingPointError("Nonfinite training loss")
        if (epoch + 1) % 6 == 0:
            print(kind, "epoch", epoch + 1, history[-1], flush=True)
    torch.save(dict(state=model.state_dict(), **state), out / f"{kind}.pt")
    return model.eval(), state, dict(eligible=len(x), loss=history, sha256=joint.data.digest(out / f"{kind}.pt"))


@torch.inference_mode()
def estimate(net, solver, reader, rs, geo, gs, order, os_, x, cutoff):
    a, payload = original(net, solver, reader, rs, x, cutoff)
    position = x.real.new_zeros(len(x), 10, 2)
    count = torch.zeros(len(x), dtype=torch.long, device=x.device)
    old_position, old_count = position.clone(), count.clone()
    geometry = torch.full_like(count, -1)
    if len(a):
        p, features, mode = shortlist(geo, gs, payload)
        prediction, _ = order(normalized(features, os_))
        k = torch.arange(1, 11, device=x.device)[None]
        p0, k0 = payload[:2]
        actual_change = (k != k0[:, None]) | ((k == 2) & (mode[:, None] > 0))
        value = 2 * prediction[..., 0] - detection.RATIO * (k - k0[:, None])
        value = (value + GEOM_WEIGHT * prediction[..., 1]).masked_fill(~actual_change, -torch.inf)
        score, best = value.max(1)
        change = score > 0
        rows = torch.arange(len(a), device=x.device)
        position[a] = torch.where(change[:, None, None], p[rows, best], p0)
        count[a] = torch.where(change, best + 1, k0)
        old_position[a], old_count[a] = p0, k0
        geometry[a] = torch.where(change & (best == 1), mode, -1)
    return old_position, old_count, position, count, geometry


def compare(env, out, seen, ls_cut):
    net, solver, reader, rs, geo, gs, order, os_, cutoff = env
    reports, timings = {}, {}
    for i, spec in enumerate(TEST):
        tag = spec["tag"]
        a = pursuit.population(spec, SEEDS["test"] + i)
        iq = joint.check_split(a, seen)
        chunks = []
        for lo in range(0, len(iq), base.BATCH):
            x = torch.as_tensor(a["signals"][lo:lo + base.BATCH], device=solver.device)
            chunks.append(tuple(t.cpu().numpy() for t in estimate(net, solver, reader, rs, geo, gs, order, os_, x, cutoff)))
        old_p, old_k, p, k, mode = (np.concatenate(v) for v in zip(*chunks))
        ls, rss = joint.fresh_ls(solver, a["signals"])
        ls_k, _ = detection.ls_choices(rss, threshold=ls_cut)
        arrays = dict(iq=iq, truth=a["truth"], truth_count=a["k"], snr=a["snr"], geometry=mode,
                      LS_position=np.nan_to_num(ls[np.arange(len(ls_k)), (ls_k - 1).clip(0)]), LS_count=ls_k,
                      path_position=old_p, path_count=old_k, two_stage_position=p, two_stage_count=k)
        if tag == "fresh_pair":
            arrays["group"] = a["group"]
        reports[tag] = summarize(arrays, a, tag)
        np.savez_compressed(out / f"{tag}.npz", **arrays)
        print("evaluation", tag, reports[tag]["all"], flush=True)
    original_solver = joint.DetectionLS()
    perms = tuple(itertools.permutations(ARMS))
    for i, spec in enumerate(TEST):
        a = pursuit.population(dict(spec, n=12), SEEDS["timing"] + i)
        iq = joint.check_split(a, seen)
        elapsed = {arm: [] for arm in ARMS}
        for row, obs in enumerate(a["signals"]):
            for arm in perms[row % len(perms)]:
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                x = torch.as_tensor(obs[None], device=solver.device)
                if arm == "LS":
                    p, rss = joint.fit_path(original_solver, x, max_components=base.MAX_ORDER)
                    k, _ = detection.ls_choices(rss, threshold=ls_cut)
                    _ = p[0, max(int(k[0]) - 1, 0)]
                elif arm == "path":
                    _ = tuple(t.cpu().numpy() for t in path.select(net, solver, reader, rs, x, cutoff))
                else:
                    p = estimate(net, solver, reader, rs, geo, gs, order, os_, x, cutoff)
                    _ = tuple(t.cpu().numpy() for t in p[2:])
                torch.cuda.synchronize()
                if row >= 4:
                    elapsed[arm].append((time.perf_counter_ns() - start) * 1e-6)
        timings[spec["tag"]] = dict(iq=iq[4:].tolist(), times_ms=elapsed)
        print("timing", spec["tag"], {k: float(np.median(v)) for k, v in elapsed.items()}, flush=True)
    return reports, timings


def summarize(arrays, a, tag):
    counts, strict = {}, {}
    for arm in ARMS:
        c, s = pursuit.summarize(a, arrays[arm + "_position"], arrays[arm + "_count"], tag)
        arrays[arm + "_counts"] = counts[arm] = c
        if s is not None:
            arrays[arm + "_strict"] = strict[arm] = s
    groups = pursuit.groups(a, tag)
    if tag != "noise":
        groups.update({f"K{int(k)}": a["k"] == k for k in np.unique(a["k"])})
    report = {}
    for name, mask in groups.items():
        report[name] = {arm: detection.summarize(value[mask]) for arm, value in counts.items()}
        for arm, s in strict.items():
            report[name][arm]["strict"] = int(s[mask].sum())
    if tag != "noise":
        report["paired_ci"] = {arm: joint.paired(counts["two_stage"], counts[arm]) for arm in ARMS[:2]}
    return report


def setup(root):
    data = joint.data
    parent = root / "residual_aperture_network_gpu_v1"
    head = root / "residual_path_readout_gpu_v1"
    prior = json.loads((head / "summary.json").read_text())
    net_file, head_file = parent / "network.pt", head / "head.pt"
    assert prior["training"]["parent_sha256"] == data.digest(net_file)
    assert prior["training"]["head_sha256"] == data.digest(head_file)
    assert prior["training"]["source_sha256"] == data.digest(Path(path.__file__))
    net = base.ResidualApertureNetwork().cuda().eval()
    net.load_state_dict(torch.load(net_file, map_location="cuda", weights_only=True))
    rs = torch.load(head_file, map_location="cuda", weights_only=True)
    reader = path.Readout(len(rs["mean"])).cuda().eval()
    reader.load_state_dict(rs["state"])
    seen = path.all_seen(parent, root / "residual_candidate_readout_gpu_v1")
    for kind in ("residual_path_readout_gpu_v1", "low_snr_presence_readout_gpu_v1"):
        directory = root / kind
        ids = directory / "train_iq.txt"
        if ids.exists():
            seen.update(ids.read_text().splitlines())
        summary = directory / "summary.json"
        if summary.exists():
            meta = json.loads(summary.read_text())
            for s in meta["test_specs"]:
                with np.load(directory / f"{s['tag']}.npz") as z:
                    seen.update(z["iq"])
            for t in meta["timing"].values():
                seen.update(t["iq"])
    return net, base.CachedDetectionLS(), reader, rs, prior, seen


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
    out = root / "order_geometry_readout_gpu_v1"
    net, solver, reader, rs, prior, seen = setup(root)
    cutoff, ls_cut = prior["cutoff"], prior["ls_cutoff"]
    sources = {p.name: joint.data.digest(p) for p in (Path(__file__), Path(tied.__file__), Path(path.__file__))}
    if args.stage == "train":
        out.mkdir(exist_ok=False)
        geometry_data = collect(net, solver, reader, rs, cutoff, GEOMETRY_TRAIN, seen, "geometry", out)
        geo, gs, geom = learn(geometry_data, out, "geometry", solver.device)
        order_data = collect(net, solver, reader, rs, cutoff, ORDER_TRAIN, seen, "order", out, geo, gs)
        _, _, order = learn(order_data, out, "order", solver.device)
        (out / "training.json").write_text(json.dumps(dict(geometry=geom, order=order, sources=sources,
            geometry_specs=GEOMETRY_TRAIN, order_specs=ORDER_TRAIN, seeds=SEEDS,
            parent_head_sha256=prior["training"]["head_sha256"]), indent=2))
        return
    summary = out / "summary.json"
    if summary.exists():
        raise FileExistsError(summary)
    metadata = json.loads((out / "training.json").read_text())
    assert metadata["sources"] == sources and metadata["parent_head_sha256"] == prior["training"]["head_sha256"]
    models, states = [], []
    for kind in ("geometry", "order"):
        ids = (out / f"{kind}_train_iq.txt").read_text().splitlines()
        assert len(ids) == len(set(ids)) == sum(x["n"] for x in metadata[f"{kind}_specs"])
        assert seen.isdisjoint(ids)
        seen.update(ids)
        cp = out / f"{kind}.pt"
        assert metadata[kind]["sha256"] == joint.data.digest(cp)
        state = torch.load(cp, map_location="cuda", weights_only=True)
        model = (Geometry() if kind == "geometry" else Order(len(state["mean"]))).cuda().eval()
        model.load_state_dict(state["state"])
        models.append(model)
        states.append(state)
    environment = (net, solver, reader, rs, models[0], states[0], models[1], states[1], cutoff)
    results, timings = compare(environment, out, seen, ls_cut)
    summary.write_text(json.dumps(dict(results=results, timing=timings, training=metadata,
        cutoff=cutoff, ls_cutoff=ls_cut, test_specs=TEST, gpu=os.environ["CUDA_VISIBLE_DEVICES"]), indent=2))


if __name__ == "__main__":
    main()
