"""Hold chosen counts fixed and compare tied-coordinate variable-projection fits."""
import json
from pathlib import Path

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import audit_residual_path_readout as audit
from rerun.k2_initial_jump_20261202 import residual_path_readout as run


SEED = 836574901
N = 512
STEPS = 12
ARMS = ("LS", "path", "free_refit", "tied_bic")
OUT = audit.direct.AREA / "tied_pair_refinement_v1"


def mapping(p, axis):
    basis = p.new_zeros((4, 3))
    other = 1 - axis
    basis[[axis, axis + 2], 0] = 1
    basis[other, 1] = 1
    basis[other + 2, 2] = 1
    return basis


@torch.inference_mode()
def tied_fit(solver, x, initial, axis):
    p = initial.clone()
    p[:, :, axis] = p[:, :, axis].mean(1, keepdim=True)
    other = 1 - axis
    near = (p[:, 0, other] - p[:, 1, other]).abs() < 1e-3
    p[near, :, other] = p[near, :, other].mean(1, keepdim=True) + p.new_tensor([-.25, .25]) * (4 ** other)
    limit = p.new_tensor([32., 64.])
    p = p.clamp(-limit, limit)
    initial_state = solver._linear_state(x, p)
    state = initial_state
    objective = state[3].abs().square().sum(1)
    design = mapping(p, axis)
    design_c = design.to(x)
    eye = torch.eye(3, dtype=p.dtype, device=p.device)
    cap = p.new_tensor([1., 4.])
    damping = p.new_full((len(p),), .001)
    for _ in range(STEPS):
        jacobian = solver._state_jacobian(state) @ design_c
        hessian = (jacobian.mH @ jacobian).real
        gradient = (jacobian.conj() * state[3][..., None]).sum(1).real
        diagonal = hessian.diagonal(dim1=1, dim2=2).clamp_min(1e-12)
        step = torch.linalg.solve(hessian + damping[:, None, None] * torch.diag_embed(diagonal) + 1e-12 * eye,
                                  -gradient)
        step = (step @ design.T).reshape_as(p)
        scale = (step.abs() / cap).flatten(1).amax(1).clamp_min(1.)
        candidate = (p + step / scale[:, None, None]).clamp(-limit, limit)
        proposal_state = solver._linear_state(x, candidate)
        proposal_rss = proposal_state[3].abs().square().sum(1)
        keep = proposal_rss < objective
        p = torch.where(keep[:, None, None], candidate, p)
        objective = torch.where(keep, proposal_rss, objective)
        state = tuple(torch.where(keep.reshape((len(p),) + (1,) * (before.ndim - 1)), after, before)
                      for before, after in zip(state, proposal_state))
        damping = torch.where(keep, damping / 3, damping * 10).clamp(1e-9, 1e9)
    assert torch.equal(p[:, 0, axis], p[:, 1, axis])
    assert bool((objective <= initial_state[3].abs().square().sum(1)).all())
    return p, objective


@torch.inference_mode()
def bank(solver, x, start):
    after, _, residual, _ = solver.fit(x, start, iterations=STEPS)
    shared_f, f_rss = tied_fit(solver, x, start, 0)
    shared_g, g_rss = tied_fit(solver, x, start, 1)
    values = torch.stack((residual.abs().square().sum(1), f_rss, g_rss), dim=1)
    coords = torch.stack((after, shared_f, shared_g), dim=1)
    bic = 256 * values.clamp_min(1e-16).log() + values.new_tensor([8., 7., 7.]) * np.log(256)
    pick = bic.argmin(1)
    return coords, pick


@torch.inference_mode()
def verify_jacobian(solver, x, start):
    p = start.clone()
    for axis in (0, 1):
        p_axis = p.clone()
        p_axis[:, :, axis] = p_axis[:, :, axis].mean(1, keepdim=True)
        design = mapping(p_axis, axis)
        res = solver._linear_state(x, p_axis)
        expected = solver._state_jacobian(res) @ design.to(x)
        dh = 1e-5
        for j in range(3):
            shift = dh * design[:, j].reshape(2, 2)
            plus, _ = solver.evaluate(x, p_axis + shift)
            minus, _ = solver.evaluate(x, p_axis - shift)
            torch.testing.assert_close(expected[:, :, j], (plus - minus) / (2 * dh),
                                       atol=1e-7, rtol=5e-6)


@torch.inference_mode()
def run_pop(net, reader, state, solver, a, cutoff, ls_cut):
    out = {arm: [] for arm in ARMS}
    k_ls, k_current, selection = [], [], []
    extra = []
    for lo in range(0, len(a["signals"]), 16):
        x = torch.as_tensor(a["signals"][lo:lo + 16])
        p, k, _ = run.select(net, solver, reader, state, x, cutoff)
        eligible = k == 2
        free, tied = p.clone(), p.clone()
        chosen = torch.full_like(k, -1)
        candidates = p[:, None, :2].expand(-1, 4, -1, -1).clone()
        if bool(eligible.any()):
            coords, pick = bank(solver, x[eligible], p[eligible, :2])
            chosen[eligible] = pick
            free[eligible, :2] = coords[:, 0]
            tied[eligible, :2] = coords[torch.arange(len(pick)), pick]
            candidates[eligible, 1:] = coords
        ls, rss = run.joint.fit_path(solver, x, max_components=run.base.MAX_ORDER)
        count, _ = run.detection.ls_choices(rss, threshold=ls_cut)
        out["LS"].append(np.nan_to_num(ls[np.arange(len(count)), (count - 1).clip(0)]))
        for arm, v in (("path", p), ("free_refit", free), ("tied_bic", tied)):
            out[arm].append(v.numpy())
        k_ls.extend(count)
        k_current.extend(k.numpy())
        selection.extend(chosen.numpy())
        extra.extend(candidates.numpy())
    arrays = {arm: np.concatenate(pos) for arm, pos in out.items()}
    truth = a["truth"][:, :2]
    k_current = np.asarray(k_current)
    _, tolerance = audit.direct.data.truth_labels(truth)
    support = np.stack([audit.direct.score.strict_match(np.asarray(extra)[:, j], truth, tolerance)["success"]
                        for j in range(4)], axis=1)
    support &= k_current[:, None] == 2
    arrays.update(LS_count=np.asarray(k_ls), path_count=k_current, choice=np.asarray(selection),
                  expanded_strict=support, truth=truth, group=a["group"], snr=a["snr"])
    report = {}
    for label, m in run.pursuit.groups(a, "fresh_pair").items():
        entry = {}
        for arm in ARMS:
            count = arrays["LS_count"] if arm == "LS" else k_current
            event, strict = run.pursuit.summarize(a, arrays[arm], count, "fresh_pair")
            entry[arm] = dict(**run.detection.summarize(event[m]), strict=int(strict[m].sum()))
        entry["expanded_strict_upper"] = int(support[m].any(1).sum())
        report[label] = entry
    return report, arrays


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=False)
    folder = audit.OUT
    summary = json.loads((folder / "summary.json").read_text())
    old = audit.direct.OUT / "network.pt"
    head = folder / "head.pt"
    assert summary["training"]["parent_sha256"] == audit.direct.data.digest(old)
    assert summary["training"]["head_sha256"] == audit.direct.data.digest(head)
    net = run.base.ResidualApertureNetwork().eval()
    net.load_state_dict(torch.load(old, map_location="cpu", weights_only=True))
    state = torch.load(head, map_location="cpu", weights_only=True)
    reader = run.Readout(len(state["mean"])).eval()
    reader.load_state_dict(state["state"])
    solver = run.base.CachedDetectionLS(device="cpu")
    generator = run.pursuit.population(dict(tag="fresh_pair", n=N), SEED)
    seen = audit.prior_hashes()
    for tag in summary["results"]:
        with np.load(folder / (tag + ".npz")) as z:
            seen.update(z["iq"])
    iq = run.joint.check_split(generator, seen)
    verify_jacobian(solver, torch.as_tensor(generator["signals"][:2]),
                    torch.as_tensor([[[-2., 1.], [4., 11.]], [[1., -18.], [5., 7.]]], dtype=torch.float64))
    groups, arrays = run_pop(net, reader, state, solver, generator, summary["cutoff"], summary["ls_cutoff"])
    np.savez_compressed(OUT / "records.npz", iq=iq, **arrays)
    meta = dict(results=groups, records=N, seed=SEED, refits=STEPS, scope="preserve frozen chosen counts",
                weight_sha256=summary["training"]["head_sha256"],
                source_sha256=audit.direct.data.digest(Path(__file__)))
    (OUT / "summary.json").write_text(json.dumps(meta, indent=2))
    for name in ("all", "high/g_close", "low/general"):
        print(name, groups[name], flush=True)


if __name__ == "__main__":
    main()
