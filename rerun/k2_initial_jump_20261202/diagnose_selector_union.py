"""Determine whether the residual selector supplies complementary complete sets."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import run_residual_set_selector as run
from rerun.k2_initial_jump_20261202.diagnose_tied_pair_refinement import tied_fit


shrink, parallel, selector = run.reference, run.source, run.ranker
path, study, joint, pursuit = shrink.path, shrink.study, run.joint, run.pursuit
SPEC = (
    dict(tag="fresh_pair", n=1024),
    dict(tag="imbalance", n=1024, k=[1, 10], snr=[-15, 30], amp=[.1, 1.]),
    dict(tag="K4_imbalance", n=384, k=4, snr=[-15, 30], amp=[.1, 1.]),
)
SEED = 836582101
RUN_NAME = "residual_union_development_v1"


@torch.inference_mode()
def candidates(net, actor, env, model, shrink_state, x):
    source, solver, reader, state, prior = env
    active, p, f = path.complete_path(source, solver, x, prior["cutoff"])
    # Execute the frozen shrinkage entry with the same already-computed path.
    with patch.object(path, "complete_path", return_value=(active, p, f)):
        selected, count = shrink.predict(env, model, shrink_state, x, ("shrink",))["shrink"]
    _, _, geometry, native, _, expected = net(x.to(torch.complex64))
    seed_k = (2 * expected - run.detection.RATIO * net.ranks).argmax(1) + 1
    p1, _, learned_count = selector.select(actor, solver, x, geometry.double(), native,
                                            seed_k, run.detection.RATIO)
    bank = {"base": (selected[:, None], count[:, None])}
    complete = x.real.new_zeros(len(x), len(path.ORDERS), 10, 2)
    orders = torch.zeros((len(x), len(path.ORDERS)), dtype=torch.long, device=x.device)
    if len(active):
        complete[active] = p
        orders[active] = torch.as_tensor(path.ORDERS, device=x.device)
    bank["frozen_path"] = complete, orders
    admission = count > 0
    proposed = torch.stack((learned_count, count, (count - 1).clamp_min(1), (count + 1).clamp_max(10)), dim=1)
    proposed = proposed * admission[:, None]
    fits = []
    for k in proposed.T:
        start = p1.masked_fill(net.ranks[None, :, None] > k[:, None, None], 0.)
        fits.append(parallel.refine(solver, x, start, k))
    bank["residual"] = torch.stack(fits, dim=1), proposed
    tie_order = torch.zeros((len(x), 4), dtype=torch.long, device=x.device)
    tied = x.real.new_zeros(len(x), 4, 10, 2)
    consider = (count[active] >= 1) & (count[active] <= 4)
    if consider.any():
        ids = active[consider]
        _, _, utility = reader(study.normalized(f[consider], state))
        k2 = torch.as_tensor(path.ORDERS == 2, device=x.device)
        best = utility.masked_fill(~k2[None], -torch.inf).argmax(1)
        index = torch.arange(len(ids), device=x.device)
        starters = p[consider][index, best, :2]
        for pos, start in enumerate((starters, p1[ids, :2])):
            for axis in (0, 1):
                tied[ids, 2 * pos + axis, :2] = tied_fit(solver, x[ids], start, axis)[0]
        tie_order[ids] = 2
    bank["tied"] = tied, tie_order
    return {key: tuple(v.cpu().numpy() for v in pair) for key, pair in bank.items()}


def accumulated_bound(cases, allowed, truth_size):
    """Maximize micro-F1 across the candidate sets by fractional programming."""
    tp, order = cases
    total_truth = int(truth_size.sum())
    f1 = 0.
    row = np.arange(len(order))
    for _ in range(25):
        utility = np.where(allowed, 2 * tp - f1 * order, -np.inf)
        winner = utility.argmax(1)
        numerator = int(tp[row, winner].sum())
        output = int(order[row, winner].sum())
        update = 2 * numerator / max(total_truth + output, 1)
        if abs(update - f1) < 1e-14:
            return dict(f1=update, tp=numerator, outputs=output)
        f1 = update
    raise AssertionError("oracle fixed point did not converge")


def coverage(pop, tag, bank):
    keys = tuple(bank)
    coords = np.concatenate([bank[k][0] for k in keys], axis=1)
    order = np.concatenate([bank[k][1] for k in keys], axis=1)
    tp, strict = study.true_metrics(coords, order, pop["truth"], pop["k"])
    masks = pursuit.groups(pop, tag)
    masks.update({f"K{k}": pop["k"] == k for k in np.unique(pop["k"])})
    offset = np.r_[0, np.cumsum([bank[k][1].shape[1] for k in keys])]
    spans = {key: np.arange(offset[i], offset[i+1]) for i, key in enumerate(keys)}
    arms = dict(base=("base",), frozen=("base", "frozen_path"),
                residual=("base", "residual"), tied=("base", "frozen_path", "tied"), union=keys)
    report = {}
    for group, mask in masks.items():
        m = int(mask.sum())
        if not m:
            continue
        result = dict(n=m, admitted=int((order[mask, 0] > 0).sum()))
        for arm, members in arms.items():
            ids = np.concatenate([spans[key] for key in members])
            sizes = order[mask][:, ids]
            valid = sizes > 0
            valid[:, 0] = True
            metrics = accumulated_bound((tp[mask][:, ids], sizes), valid, pop["k"][mask])
            if tag == "fresh_pair":
                metrics["strict_upper"] = int(strict[mask][:, ids].max(1).sum())
                metrics["base_miss_covered"] = int(((strict[mask, 0] == 0)
                                                   & (strict[mask][:, ids].max(1) > 0)).sum())
            result[arm] = metrics
        report[group] = result
    return report


def main():
    root = joint.base.AREA
    out = root / RUN_NAME
    out.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net, seen, _ = run.setup(root)
    *env, earlier = study.setup(root)
    seen.update(earlier)
    model_dir = root / run.RUN_NAME
    seen.update((model_dir / "train_iq.txt").read_text().splitlines())
    actor = selector.ResidualSetSelector().cuda().eval()
    actor_file = model_dir / "head.pt"
    tm = json.loads((model_dir / "training.json").read_text())
    assert joint.data.digest(actor_file) == tm["head_sha256"]
    actor.load_state_dict(torch.load(actor_file, map_location="cuda", weights_only=True))
    folder = root / shrink.RUN_NAME
    sm = json.loads((folder / "training.json").read_text())
    assert joint.data.digest(folder / "head.pt") == sm["head_sha256"]
    assert env[-1]["training"]["head_sha256"] == sm["path_sha256"]
    state = torch.load(folder / "head.pt", map_location="cuda", weights_only=True)
    model = shrink.model_from_width(sm["width"]).cuda().eval()
    model.load_state_dict(state["state"])
    report = {}
    for i, spec in enumerate(SPEC):
        tag = spec["tag"]
        pop = pursuit.population(spec, SEED + i)
        iq = joint.check_split(pop, seen)
        blocks = {}
        for x in torch.as_tensor(pop["signals"], device=env[1].device).split(run.BATCH):
            for key, value in candidates(net, actor, env, model, state, x).items():
                blocks.setdefault(key, []).append(value)
        banks = {key: tuple(np.concatenate(v) for v in zip(*items)) for key, items in blocks.items()}
        report[tag] = coverage(pop, tag, banks)
        np.savez_compressed(out / f"{tag}.npz", iq=iq, truth=pop["truth"], truth_count=pop["k"], snr=pop["snr"],
                            **({"group": pop["group"]} if tag == "fresh_pair" else {}),
                            **{f"{key}_{field}": value for key, values in banks.items()
                               for field, value in zip(("positions", "counts"), values)})
        print(tag, report[tag]["all"], flush=True)
    run.detection.dump(out / "summary.json", dict(results=report, specs=SPEC, seed=SEED,
                       source_sha256=joint.data.digest(Path(__file__)),
                       residual_sha256=tm["head_sha256"], shrink_sha256=sm["head_sha256"],
                       scope="truth-assisted coverage on separate development observations"))


if __name__ == "__main__":
    main()
