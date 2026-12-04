"""Frozen unknown-count interface transfer on archived development benchmarks.

Keep the 32422-parameter detector's counts/cutoff and all non-K2 outputs.
Only a predicted count of two triggers the frozen three-start estimator.
Use the original same-observation K2 LS path as its physical start. Report
all 36 pair cells, 21 detection cells and test H0. No confirmation or training.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch

from rerun.core_module_deletions_20261201 import score as detection
from rerun.k2_initial_jump_20261202.bounded_origin import base, bounded_fits, data, DetectionLS
from rerun.paper_rerun_20261201.pair_vs_ls import final_sets, success

RESULTS=base.AREA.parent
TAGS=tuple("snr%+d"%s if s>=0 else "snr%d"%s for s in range(-15,31,5))+tuple(
    "count%d"%k for k in range(2,11))+("froc","mixed","test_noise")


def refine(net,solver,signals,ls,chosen):
    ids=np.flatnonzero(chosen==2)
    predictions=[]
    for ix in np.array_split(ids,max(1,(len(ids)+31)//32)):
        if not len(ix):
            continue
        raw=torch.from_numpy(signals[ix]).to(device="cuda",dtype=torch.complex128)
        near,far,_=net(*base.encode(signals[ix]))
        starts=torch.stack((torch.from_numpy(ls[ix,1,:2]).to(raw.real),near.to(raw.real),far.to(raw.real)),1)
        p,r=bounded_fits(solver,raw,starts,free_starts=True)
        predictions.append(p[torch.arange(len(ix),device=raw.device),r.argmin(1)].cpu().numpy())
    return ids,np.concatenate(predictions) if predictions else np.empty((0,2,2))


def compare(net,solver,out,tag,raw_path,pred_path,cutoffs,pair):
    with np.load(raw_path) as z:
        signals,ls,rss=z["signals"],z["ls_path"],z["ls_rss"]
        truth,k=z["truth"],z["k"]
        if pair:
            old,mu=z["final|parameters"],z["final|mu"]
    if not pair:
        with np.load(pred_path) as z:
            old,mu=z["parameters"],z["mu"]
    count,_=detection.decide(mu,cutoff=cutoffs[0])
    ls_count,_=detection.ls_choices(rss,threshold=cutoffs[1])
    ids,p=refine(net,solver,signals,ls,count)
    new=old.astype(np.float64)
    new[ids,1,:2]=p
    report=dict(n=len(k),predicted_two=len(ids))
    arrays=dict(predicted_two_ids=ids,refined=p,original_count=count,ls_count=ls_count)
    for name,params,choices in (("compact",old,count),("augmented",new,count),("LS",ls,ls_count)):
        rows=detection.count_rows(params,choices,truth,k)
        arrays[name+"_counts"]=rows
        report[name]=detection.summarize(rows)
        if pair:
            axis,gap=tag.split("_")[:2]
            recovered=np.array([success(est,t[:2],float(gap),axis)
                                for est,t in zip(final_sets(params,choices),truth)])
            strict=recovered & (choices==2)
            arrays[name+"_strict"]=strict
            arrays[name+"_allow_extra"]=recovered
            report[name].update(strict=int(strict.sum()),allow_extra=int(recovered.sum()),
                                count_two=int((choices==2).sum()))
    report["raw_sha256"]=data.digest(raw_path)
    if not pair: report["cached_detector_sha256"]=data.digest(pred_path)
    np.savez_compressed(out/(tag+".npz"),**arrays)
    return report


@torch.inference_mode()
def main():
    ref=RESULTS/"ojsp_selected_20261126/detection"
    predictions=RESULTS/"core_improve_20261201/evaluation/heads_realloc/detection"
    pair_dir=RESULTS/"paper_rerun_20261201/pair"
    paths=sorted(pair_dir.glob("*.npz"))
    if len(paths)!=36:
        raise ValueError("36 pair files required")
    cut=float(json.loads((RESULTS/"core_improve_20261201/heads_realloc_score.json").read_text())["cutoff"])
    with np.load(ref/"calibration_noise.npz") as z:
        ls_cut=float(detection.cutoff(detection.ls_choices(z["ls_rss"])[1])["cutoff"])
    parent=base.AREA/"demod_set_gpu_v1/final.pt"
    assert data.digest(parent)=="00442552bd3b73377cc5735d53cf9e572570df909124519c9b1acbb9a1127c8f"
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    net=base.PairNet().eval()
    net.load_state_dict(torch.load(parent,map_location="cpu",weights_only=True))
    solver=DetectionLS()
    out=base.AREA/"bounded_unknown_gpu_v1"
    out.mkdir(exist_ok=False)
    result=dict(pair={},detection={},cutoffs=[cut,ls_cut],gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                source_sha256=data.digest(Path(__file__)),parent_sha256=data.digest(parent))
    for path in paths:
        result["pair"][path.stem]=compare(net,solver,out,path.stem,path,None,(cut,ls_cut),True)
    print("pair 36 done",flush=True)
    for tag in TAGS:
        result["detection"][tag]=compare(net,solver,out,tag,ref/(tag+".npz"),predictions/(tag+".npz"),
                                         (cut,ls_cut),False)
    (out/"summary.json").write_text(json.dumps(result,indent=2,default=float))
    print("mixed",result["detection"]["mixed"]["augmented"],flush=True)


if __name__=="__main__":
    main()
