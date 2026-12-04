"""Separate the contributions of neural starts and a simulator amplitude prior."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from rerun.k2_initial_jump_20261202.structured_set import (DetectionLS, base, bounded_fits,
                                                           data, fit_prefix, per_pair, summarize)

CONFIG = Path(__file__).with_name("bounded_origin_protocol.json")
ARMS = ("LS", "bounded_LS", "bounded_neural", "bounded_all")


@torch.inference_mode()
def evaluate(out, split, a, net, solver, saved_ls=None):
    x,p = base.encode(a["signals"])
    pairs, costs = [], []
    for start in range(0,len(x),32):
        s = slice(start,start+32)
        raw = torch.from_numpy(a["signals"][s]).cuda()
        if saved_ls is None:
            prefix,_ = fit_prefix(solver,raw)
            ls,*_ = solver.refine_pair_multistart(raw,prefix)
        else:
            ls = torch.from_numpy(saved_ls[s]).cuda()
        near,far,_ = net(x[s],p[s])
        seeds = torch.stack((ls,near.to(ls),far.to(ls)),1)
        coords,rss = bounded_fits(solver,raw,seeds,free_starts=True)
        rows = torch.arange(len(ls),device=ls.device)
        learned = coords[rows,1+rss[:,1:].argmin(1)]
        all_three = coords[rows,rss.argmin(1)]
        pairs.append(torch.stack((ls,coords[:,0],learned,all_three),1).cpu().numpy())
        costs.append(rss.cpu().numpy())
        if (start+32)%1024 == 0:
            print(split,start+32,flush=True)
    coords = np.concatenate(pairs)
    events = per_pair(a,coords)
    np.savez_compressed(out/(split+".npz"), ids=a["record_c64_sha256"],pairs=coords,events=events,
                        rss=np.concatenate(costs),truth=a["truth"],tolerance=a["tolerance"],
                        snr=a["snr"],group=a["group"])
    report = {}
    for i,name in enumerate(ARMS[1:],start=1):
        selected = np.full(len(x),i,dtype=int)
        arm = summarize(a,events,selected)
        arm.pop("selected")
        for cell in arm["cells"].values():
            cell.pop("oracle")
        arm["protected_passes"] = sum(v["passed"] for v in arm["cells"].values())
        diff = (events[:,i]-events[:,1])*[100,50]
        draws = np.random.default_rng(2612116).integers(len(x),size=(2000,len(x)))
        arm["minus_equal_prior_LS_pp"] = diff.mean(0).tolist()
        arm["minus_equal_prior_LS_95ci_pp"] = np.percentile(diff[draws].mean(1),[2.5,97.5],axis=0).T.tolist()
        report[name] = arm
    return report


def subset(z,ids):
    return {k:z[k][ids] for k in ("record_c64_sha256","signals","truth","tolerance","group","snr")}


def main():
    cfg = json.loads(CONFIG.read_text())
    parent = base.AREA/"demod_set_gpu_v1/final.pt"
    if data.digest(parent)!="00442552bd3b73377cc5735d53cf9e572570df909124519c9b1acbb9a1127c8f":
        raise ValueError("frozen parent mismatch")
    out = base.AREA/"bounded_origin_gpu_v1"
    out.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    net=base.PairNet().eval()
    net.load_state_dict(torch.load(parent,map_location="cpu",weights_only=True))
    solver=DetectionLS()
    a,_=data.generate(**cfg["population"])
    result={"fresh":evaluate(out,"fresh",a,net,solver)}
    if result["fresh"]["bounded_all"]["protected_passes"]==15:
        ids,ls=base.gate_reference()
        with np.load(base.AREA/"data/train.npz") as z:
            result["gate"]=evaluate(out,"gate",subset(z,ids),net,solver,ls)
        cells=result["gate"]["bounded_all"]["cells"]
        if all(v["passed"] for k,v in cells.items() if not k.startswith("all/")):
            with np.load(base.AREA/"data/validation.npz") as z, np.load(base.AREA/"qr_entry_development_v1/score/records.npz") as ref:
                ids=ref["record_index"]
                assert np.array_equal(ids,np.arange(512)) and np.array_equal(z["truth"],ref["truth"])
                result["validation"]=evaluate(out,"validation",subset(z,ids),net,solver,ref["fullLS/parameters"])
    result.update(protocol_sha256=data.digest(CONFIG), source_sha256=data.digest(Path(__file__)),
                  solver_sha256=data.digest(Path(__file__).with_name("structured_set.py")),
                  parent_sha256=data.digest(parent), gpu=os.environ["CUDA_VISIBLE_DEVICES"])
    (out/"summary.json").write_text(json.dumps(result,indent=2))
    for k,v in result["fresh"].items():
        print(k,v["cells"]["all/overall"],v["protected_passes"],flush=True)


if __name__=="__main__":
    main()
