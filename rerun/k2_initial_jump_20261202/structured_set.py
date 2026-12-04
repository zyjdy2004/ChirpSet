"""Known-K2 geometry-constrained, bounded-amplitude experiment on fresh observations."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rerun.k2_initial_jump_20261202 import demod_set as base
from rerun.k2_initial_jump_20261202 import data
from rerun.k2_initial_jump_20261202.ls_shortlist_core import fit_prefix
sys.path.insert(0, str(base.ROOT / "rerun/gidlund_20261124"))
from ls_detection import DetectionLS

CONFIG = Path(__file__).with_name("structured_set_protocol.json")
NAMES = ("LS", "demod", "shared_f", "shared_g", "free")


def unpack(z, active):
    gap = z[:, 2:4] * active
    return torch.stack((z[:, :2] - gap, z[:, :2] + gap), 1)


def synthesis(z, active, t, gradient=False):
    p = unpack(z, active)
    phase = 2 * torch.pi * (p[:, :, :1] * t + 0.5 * p[:, :, 1:] * t.square())
    phasor = torch.exp(1j * (phase + z[:, 6:8, None]))
    y = phasor * z[:, 4:6, None]
    total = y.sum(1)
    if not gradient:
        return total
    difference = y[:, 1] - y[:, 0]
    a = 2j * torch.pi * t
    b = 1j * torch.pi * t.square()
    J = torch.stack((total*a, total*b, difference*a*active[:, :1], difference*b*active[:, 1:],
                     phasor[:, 0], phasor[:, 1], 1j*y[:, 0], 1j*y[:, 1]), dim=2)
    return total, J


def bounded_fits(solver, x, seeds, *, free_starts=False, coordinate_limits=(28., 56.)):
    # Flatten record, geometry, initialization axes for batched LM.
    n, starts = seeds.shape[:2]
    active = x.real.new_tensor([[1, 1]] if free_starts else [[0, 1], [1, 0], [1, 1]])
    geometries = len(active)
    active = active[None, :, None].expand(n, -1, starts, -1).reshape(-1, 2)
    p = seeds[:, None].expand(-1, geometries, -1, -1, -1).reshape(-1, 2, 2)
    obs = x[:, None].expand(-1, geometries*starts, -1).reshape(-1, 128)
    mid = p.mean(1)
    gap = (p[:, 1] - p[:, 0]) / 2
    floor = gap.new_tensor([.125, .5])
    gap = torch.where(gap.abs() < floor, torch.where(gap < 0, -floor, floor), gap) * active
    p = torch.stack((mid-gap, mid+gap), 1)
    _, gain = solver.evaluate(obs, p)
    z = torch.cat((mid, gap, gain.abs().clamp(.7, 1.), gain.angle()), 1)
    damping = z.new_full((len(z), 1), .01)
    step_cap = z.new_tensor([1., 4., 1., 4., .3, .3, 1., 1.])
    box = z.new_tensor(coordinate_limits)
    for _ in range(24):
        signal, jac = synthesis(z, active, solver.t, True)
        residual = obs - signal
        H = (jac.mH @ jac).real
        rhs = (jac.conj() * residual[:, :, None]).sum(1).real
        diagonal = damping * H.diagonal(dim1=1, dim2=2).clamp_min(1.) + 1e-9
        step = torch.linalg.solve(H + torch.diag_embed(diagonal), rhs.unsqueeze(-1)).squeeze(-1)
        step = step / (step.abs()/step_cap).amax(1, keepdim=True).clamp_min(1.)
        trial = z + step
        bounded = unpack(trial, active).clamp(-box, box)
        trial[:, :2] = bounded.mean(1)
        trial[:, 2:4] = (bounded[:, 1] - bounded[:, 0]) / 2
        trial[:, 4:6].clamp_(.7, 1.)
        improved = (obs - synthesis(trial, active, solver.t)).abs().square().sum(1) < residual.abs().square().sum(1)
        z = torch.where(improved[:, None], trial, z)
        damping = torch.where(improved[:, None], damping/3, damping*5).clamp(1e-8, 1e8)
    rss = (obs - synthesis(z, active, solver.t)).abs().square().sum(1).reshape(n, geometries, starts)
    winner = rss.argmin(2)
    coords = unpack(z, active).reshape(n,geometries,starts,2,2)
    if free_starts:
        return coords[:,0], rss[:,0]
    return torch.gather(coords, 2, winner[:, :, None, None, None].expand(-1,-1,1,2,2)).squeeze(2), rss.amin(2)


def evidence(solver, x, candidates, bounded_rss, logit):
    n, count = candidates.shape[:2]
    p = candidates.reshape(-1,2,2)
    obs = x[:,None].expand(-1,count,-1).reshape(-1,128)
    residual, amp = solver.evaluate(obs, p)
    gap = (p[:,1]-p[:,0]).abs()
    energy = obs.abs().square().sum(1)
    rss = residual.abs().square().sum(1).clamp_min(1e-14)
    sorted_amp = amp.abs().sort(1).values
    fields = torch.column_stack((
        (rss/energy).log(), sorted_amp.log1p(), (gap/gap.new_tensor([1.,4.])).log1p(),
        (amp[:,0]*amp[:,1].conj()).real / amp.abs().prod(1).clamp_min(1e-12),
        p.mean(1).abs()/gap.new_tensor([28.,56.])))
    return torch.cat((fields.reshape(n,-1), (bounded_rss/energy.reshape(n,count)[:,:1]).clamp_min(1e-14).log(),
                      x.abs().square().mean(1,keepdim=True).log(), logit[:,None]), 1).float()


@torch.inference_mode()
def generate_bank(a, net, device):
    solver = DetectionLS(device)
    xs, coords = base.encode(a["signals"])
    features, pairs = [], []
    for i in range(0, len(xs), 32):
        x = torch.from_numpy(a["signals"][i:i+32]).to(device)
        prefix, _ = fit_prefix(solver, x)
        ls, *_ = solver.refine_pair_multistart(x, prefix)
        near, far, logit = net(xs[i:i+32], coords[i:i+32])
        near, far, logit = (v.to(device=device, dtype=torch.float64) for v in (near, far, logit))
        learned = torch.where(logit[:,None,None] >= 0, near, far)
        fitted, rss = bounded_fits(solver, x, torch.stack((ls,near,far), 1))
        candidates = torch.cat((ls[:,None], learned[:,None], fitted), 1)
        features.append(evidence(solver, x, candidates, rss, logit).cpu())
        pairs.append(candidates.cpu().numpy())
        if (i+32)%1024 == 0:
            print("fitted", i+32, "/", len(xs), flush=True)
    return torch.cat(features), np.concatenate(pairs)


def per_pair(a, p):
    return np.stack([base.events(v, a["truth"], a["tolerance"]) for v in p.transpose(1,0,2,3)], 1)


def summarize(a, events, selected):
    pred = events[np.arange(len(events)), selected]
    ls = events[:,0]
    cells = {}
    for pop, snr in (("all", np.ones(len(ls), bool)), ("low", a["snr"]<0), ("high", a["snr"]>=10)):
        for key, mask in [("overall",snr)] + [(k,snr & (a["group"]==i)) for i,k in enumerate(data.GROUP_NAMES)]:
            val, ref = pred[mask].sum(0), ls[mask].sum(0)
            cells[pop+"/"+key] = dict(n=int(mask.sum()), learned=val.tolist(), LS=ref.tolist(),
                oracle=events[mask].max(1).sum(0).tolist(), passed=bool((val>=ref).all()))
    delta = (pred-ls)*[100,50]
    draws = np.random.default_rng(2612114).integers(len(ls),size=(2000,len(ls)))
    return dict(cells=cells, delta_pp=delta.mean(0).tolist(), paired_ci_pp=np.percentile(delta[draws].mean(1),
                [2.5,97.5], axis=0).T.tolist(), selected=np.bincount(selected,minlength=len(NAMES)).tolist())


def main():
    cfg = json.loads(CONFIG.read_text())
    study = base.AREA
    parent = study/"demod_set_gpu_v1/final.pt"
    if data.digest(parent) != cfg["base_network_sha"]:
        raise ValueError("frozen parent mismatch")
    out = study/"structured_set_gpu_v1"
    out.mkdir(exist_ok=False)
    device = "cuda"
    torch.set_num_threads(4)
    torch.manual_seed(cfg["network"]["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    net = base.PairNet().eval()
    net.load_state_dict(torch.load(parent, map_location="cpu",weights_only=True))
    a, _ = data.generate(**cfg["training"])
    fit_hashes = {k:set(a[k].tolist()) for k in ("record_c64_sha256","truth_sha256")}
    x, pairs = generate_bank(a,net,device)
    labels = torch.tensor(per_pair(a,pairs),device=device,dtype=torch.float32)
    labels[:,:,1] /= 2
    mu, sd = x.mean(0), x.std(0).clamp_min(.001)
    x = ((x-mu)/sd).to(device)
    head = nn.Sequential(nn.Linear(x.shape[1],96), nn.LayerNorm(96), nn.SiLU(),
                         nn.Linear(96,64), nn.SiLU(), nn.Linear(64,len(NAMES)*2)).to(device)
    fit = cfg["network"]
    opt = torch.optim.AdamW(head.parameters(),lr=fit["lr"],weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,fit["epochs"],eta_min=.00005)
    for epoch in range(fit["epochs"]):
        for idx in torch.randperm(len(x)).split(fit["batch"]):
            logits = head(x[idx]).reshape(-1,len(NAMES),2)
            loss = F.binary_cross_entropy_with_logits(logits,labels[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
    head.eval()
    torch.save(dict(head=head.state_dict(), mean=mu, sd=sd),out/"final.pt")
    a, _ = data.generate(**cfg["development"])
    for k, hashes in fit_hashes.items():
        if not hashes.isdisjoint(a[k].tolist()):
            raise ValueError("train/development overlap")
    x, pairs = generate_bank(a,net,device)
    with torch.inference_mode():
        values = head(((x-mu)/sd).to(device)).reshape(-1,len(NAMES),2).sigmoid().sum(-1).cpu().numpy()
    sel = values.argmax(1)
    ev = per_pair(a,pairs)
    np.savez_compressed(out/"records.npz", ids=a["record_c64_sha256"], truth=a["truth"], tolerance=a["tolerance"],
                        group=a["group"], snr=a["snr"], pairs=pairs, selected=sel, values=values, events=ev)
    report = summarize(a,ev,sel)
    report.update(protocol_sha256=data.digest(CONFIG),source_sha256=data.digest(Path(__file__)),
                  checkpoint_sha256=data.digest(out/"final.pt"), names=NAMES,
                  parent_checkpoint_sha256=cfg["base_network_sha"], gpu=os.environ["CUDA_VISIBLE_DEVICES"])
    (out/"summary.json").write_text(json.dumps(report,indent=2))
    print("development",report["cells"]["all/overall"],flush=True)


if __name__=="__main__":
    main()
