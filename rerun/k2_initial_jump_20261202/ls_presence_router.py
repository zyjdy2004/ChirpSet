"""Validate the frozen whole-output router with an iterative-LS presence gate."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from rerun.k2_initial_jump_20261202 import whole_output_readout as whole

joint=whole.joint
pursuit=whole.pursuit
SEED=836555201
TEST=[dict(s,n=n) for s,n in zip(whole.TEST,(2048,768,768,512))]


def select_active(a,ls,rss,base_pos,base_n,models,router,cutoff):
    p=base_pos.copy()
    n=base_n.copy()
    idx=np.flatnonzero(base_n)
    which=np.full(len(base_n),-1,dtype=np.int64)
    if len(idx)==0:
        return p,n,which
    batch={key:value[idx] for key,value in a.items()}
    x,candidates,counts=whole.produce(batch,models,archive_ls=(ls[idx],rss[idx]))
    np.testing.assert_array_equal(counts[:,0],base_n[idx])
    q,s=whole.infer(router,x)
    branch,size,_=whole.choose(q,s,counts,cutoff)
    adopt=size>0
    rows=np.flatnonzero(adopt)
    p[idx[adopt]]=candidates[rows,branch[adopt]]
    n[idx[adopt]]=size[adopt]
    which[idx]=np.where(adopt,branch,0)
    np.testing.assert_array_equal(n>0,base_n>0)
    return p,n,which


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    area=joint.base.AREA
    frozen=area/"whole_output_readout_gpu_v1"
    meta=json.loads((frozen/"summary.json").read_text())
    model_path=frozen/"router.pt"
    assert joint.data.digest(model_path)==meta["router_sha256"]
    d=torch.load(model_path,map_location="cuda",weights_only=True)
    head=whole.network(len(d["mean"])).cuda().eval()
    head.load_state_dict(d["state"])
    models=whole.load_models()
    cutoff=meta["calibration"]["cutoff"]
    out=area/"ls_presence_router_gpu_v1"
    out.mkdir(exist_ok=False)
    seen=set((frozen/"train_iq.txt").read_text().splitlines())
    with np.load(frozen/"calibration.npz") as z:
        seen.update(z["iq"])
    for spec in whole.TEST:
        with np.load(frozen/(spec["tag"]+".npz")) as z:
            seen.update(z["iq"])
    summary={}
    for i,spec in enumerate(TEST):
        tag=spec["tag"]
        a=pursuit.population(spec,SEED+i)
        iq=joint.check_split(a,seen)
        ls,rss=joint.fresh_ls(models[0][1],a["signals"])
        k,_=joint.detection.ls_choices(rss,threshold=models[-1])
        p=np.nan_to_num(ls[np.arange(len(k)),(k-1).clip(0)])
        estimate,n,branch=select_active(a,ls,rss,p,k,models,(head,d),cutoff)
        rc,rs=pursuit.summarize(a,estimate,n,tag)
        lc,ls_strict=pursuit.summarize(a,p,k,tag)
        record={}
        for key,mask in pursuit.groups(a,tag).items():
            record[key]=dict(routed=joint.detection.summarize(rc[mask]),
                             LS=joint.detection.summarize(lc[mask]))
            if tag=="fresh_pair":
                record[key]["routed"]["strict"]=int(rs[mask].sum())
                record[key]["LS"]["strict"]=int(ls_strict[mask].sum())
        if tag!="noise":
            record["paired_F1_CI"]=joint.paired(rc,lc)
        extras={}
        if tag=="fresh_pair":
            extras.update(group=a["group"],routed_strict=rs,LS_strict=ls_strict)
        np.savez_compressed(out/(tag+".npz"),iq=iq,truth=a["truth"],truth_count=a["k"],
                            snr=a["snr"],LS_count=k,LS_position=p,LS_counts=lc,
                            routed_count=n,routed_position=estimate,routed_counts=rc,branch=branch,**extras)
        summary[tag]=dict(groups=record,learned_runs=int((k>0).sum()),learned_chosen=int((branch==1).sum()))
        print(tag,record["all"],flush=True)
    (out/"summary.json").write_text(json.dumps(dict(results=summary,seed=SEED,
        source_sha256=joint.data.digest(Path(__file__)),parent_router=meta["router_sha256"],
        gpu=os.environ["CUDA_VISIBLE_DEVICES"]),indent=2))


if __name__=="__main__":
    main()
