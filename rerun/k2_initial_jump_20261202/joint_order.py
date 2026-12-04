"""Estimate matched TP for the coordinate sets available at each model order."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rerun.core_combo_deletions_20261201.fresh_verify import forward
from rerun.core_improve_20261201.fresh_verify import load_model
from rerun.f1_core_confirmation_20261201.run import generate_group
from rerun.k2_initial_jump_20261202.bounded_unknown import (
    RESULTS, TAGS, base, bounded_fits, data, detection, DetectionLS, final_sets, success)
from ls_detection import fit_path

CONFIG=Path(__file__).with_name("joint_order_protocol.json")
REF=RESULTS/"ojsp_selected_20261126/detection"
PRED=RESULTS/"core_improve_20261201/evaluation/heads_realloc/detection"
PAIR=RESULTS/"paper_rerun_20261201/pair"
ORDERS=np.r_[np.arange(1,11),2]
PARENT="00442552bd3b73377cc5735d53cf9e572570df909124519c9b1acbb9a1127c8f"
COMPACT="57b5206f8317df7768fed89af41fadf37eeb3cc8208aa84d47043318b98ccf0b"


class Readout(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(width,96),nn.LayerNorm(96),nn.SiLU(),
                                  nn.Linear(96,96),nn.SiLU())
        self.readout=nn.Linear(96,13)

    def forward(self,x):
        result=self.readout(self.encode(x))
        return result[:,:11], result[:,11:]


@torch.inference_mode()
def encode_bank(pairnet,solver,signals,parameters,mu):
    features,pairs=[],[]
    for start in range(0,len(signals),32):
        sl=slice(start,start+32)
        obs=torch.from_numpy(signals[sl]).to(device="cuda",dtype=torch.complex128)
        normal=obs.abs().square().mean(1).clamp_min(1e-18)[:,None]
        p=torch.from_numpy(parameters[sl]).to(obs.real)
        near,wide,logit=pairnet(*base.encode(signals[sl]))
        seeds=torch.stack((p[:,1,:2],near.to(obs.real),wide.to(obs.real)),1)
        fit,rss=bounded_fits(solver,obs,seeds,free_starts=True,coordinate_limits=(32.,64.))
        refined=fit[torch.arange(len(obs),device=obs.device),rss.argmin(1)]
        compact=torch.from_numpy(mu[sl]).to(obs.real)
        blocks=[compact,normal.log(),logit[:,None].to(obs.real)]
        for coords in (p[:,0,:1],p[:,1,:2],refined,p[:,2,:3],p[:,3,:4]):
            residual,gain=solver.evaluate(obs,coords)
            amplitudes=gain.abs().sort(1).values
            energy=residual.abs().square().mean(1,keepdim=True)
            blocks.extend(((energy/normal).clamp_min(1e-18).log(),
                           (amplitudes/normal.sqrt()).log1p()))
        for coords in (p[:,1,:2],refined):
            blocks.append(((coords[:,0]-coords[:,1]).abs()/coords.new_tensor([1.,4.])).log1p())
        blocks.append((rss.min(1).values[:,None]/(128*normal)).clamp_min(1e-18).log())
        features.append(torch.cat(blocks,1).float().cpu().numpy())
        pairs.append(refined.cpu().numpy())
    return np.concatenate(features),np.concatenate(pairs)


def labels(a,parameters,pair):
    truth,k=a["truth"],a["k"]
    tp=[]
    for j in range(10):
        ids=np.full(len(k),j+1)
        tp.append(detection.count_rows(parameters,ids,truth,k)[:,0])
    tp.append(np.array([detection.match(p,t[:n])[0] for p,t,n in zip(pair,truth,k)]))
    exact=k==2
    strict=np.zeros((len(k),2),dtype=np.float32)
    _,tol=data.truth_labels(truth[exact,:2])
    for j,p in enumerate((parameters[:,1,:2],pair)):
        strict[exact,j]=base.score.strict_match(p[exact],truth[exact,:2],tol)["success"]
    return np.column_stack(tp)/ORDERS,strict


def noise_or_signal(spec,seed):
    spec=dict(spec,close=.7 if spec["tag"]=="pair" else .3)
    return generate_group(spec,seed)


def iq_hashes(signal):
    return [hashlib.sha256(row.tobytes()).hexdigest()
            for row in np.ascontiguousarray(signal,dtype="<c8")]


def check_split(a,seen):
    hashes=iq_hashes(a["signals"])
    if len(set(hashes))!=len(hashes) or not seen.isdisjoint(hashes):
        raise ValueError("observation split overlap")
    seen.update(hashes)
    return np.asarray(hashes)


def train(out,cfg,compact,pairnet,solver,seen):
    inputs,targets,strict=[],[],[]
    for i,spec in enumerate(cfg["train_populations"]):
        a=noise_or_signal(spec,cfg["train_seed"]+i)
        check_split(a,seen)
        z=forward(compact,a["signals"])
        x,pair=encode_bank(pairnet,solver,a["signals"],z["parameters"],z["mu"])
        tp,s=labels(a,z["parameters"],pair)
        inputs.append(x)
        targets.append(tp)
        strict.append(s)
        print("features",spec["tag"],len(x),flush=True)
    x=torch.as_tensor(np.concatenate(inputs),dtype=torch.float32,device="cuda")
    tp,s=(torch.as_tensor(np.concatenate(v),dtype=torch.float32,device="cuda") for v in (targets,strict))
    center=x.mean(0)
    scale=x.std(0).clamp_min(.001)
    x=(x-center)/scale
    head=Readout(x.shape[1]).cuda()
    opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0005)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg["epochs"],eta_min=.00005)
    history=[]
    for _ in range(cfg["epochs"]):
        losses=torch.zeros((),device="cuda")
        for idx in torch.randperm(len(x),device="cuda").split(cfg["batch"]):
            order,pair=head(x[idx])
            loss=F.binary_cross_entropy_with_logits(order,tp[idx])+.15*F.binary_cross_entropy_with_logits(pair,s[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses+=loss.detach()*len(idx)
        schedule.step()
        history.append(float(losses/len(x)))
    torch.save(dict(head=head.state_dict(),center=center,scale=scale),out/"final.pt")
    (out/"train.json").write_text(json.dumps(dict(loss=history,n=len(x),head_parameters=sum(
        p.numel() for p in head.parameters()), protocol=data.digest(CONFIG)),indent=2))
    (out/"fit_iq_hashes.txt").write_text("\n".join(sorted(seen)))


def load_head(out):
    saved=torch.load(out/"final.pt",weights_only=True)
    net=Readout(len(saved["center"])).cuda().eval()
    net.load_state_dict(saved["head"])
    return net,saved["center"],saved["scale"]


@torch.inference_mode()
def infer(head,features):
    net,center,scale=head
    x=torch.from_numpy(features).cuda()
    order,_=net((x-center)/scale)
    return order.sigmoid().cpu().numpy()*ORDERS


def decision(expected_tp, cutoff):
    utility=2*expected_tp-detection.RATIO*ORDERS
    action=utility.argmax(1)
    score=utility.max(1)
    action=np.where(score>cutoff,action,-1)
    return action,score


def paired(a,b):
    rng=np.random.default_rng(2612119)
    diffs=[]
    for _ in range(20):
        draws=rng.integers(len(a),size=(100,len(a)))
        x,y=a[draws].sum(1),b[draws].sum(1)
        diffs.extend(2*x[:,0]/(2*x[:,0]+x[:,1]+x[:,2])-2*y[:,0]/(2*y[:,0]+y[:,1]+y[:,2]))
    return np.percentile(diffs,[2.5,97.5]).tolist()


def metrics(a,z,ls,rss,pair,expected,cuts,pair_tag=None):
    action,_=decision(expected,cuts["joint"])
    count=np.where(action==10,2,action+1)
    compact,_=detection.decide(z["mu"],cutoff=cuts["compact"])
    ls_count,_=detection.ls_choices(rss,threshold=cuts["LS"])
    params=z["parameters"].astype(np.float64)
    params[action==10,1,:2]=pair[action==10]
    arrays=dict(joint_action=action,compact_count=compact,LS_count=ls_count,
                expected_tp=expected,refined_pair=pair)
    report={}
    for key,p,c in (("joint",params,count),("compact",z["parameters"],compact),("LS",ls,ls_count)):
        row=detection.count_rows(p,c,a["truth"],a["k"])
        arrays[key+"_counts"]=row
        report[key]=detection.summarize(row)
        if pair_tag is not None:
            if pair_tag=="fresh_pair":
                _,tol=data.truth_labels(a["truth"][:,:2])
                strict=base.score.strict_match(p[:,1,:2],a["truth"][:,:2],tol)["success"] & (c==2)
            else:
                ax,gap=pair_tag.split("_")[:2]
                strict=np.array([len(est)==2 and success(est,t[:2],float(gap),ax)
                                 for est,t in zip(final_sets(p,c),a["truth"])])
            arrays[key+"_strict"]=strict
            report[key]["strict"]=int(strict.sum())
    report["to_refined_pair"]=int((action==10).sum())
    if a["k"].any():
        report["f1_delta_95ci"]=paired(arrays["joint_counts"],arrays["LS_counts"])
    return report,arrays


def load_archive(tag,pair_file=None):
    path=pair_file or REF/(tag+".npz")
    with np.load(path,allow_pickle=False) as f:
        a={k:f[k] for k in ("signals","truth","k")}
        ls,rss=f["ls_path"],f["ls_rss"]
        if pair_file:
            z={k:f["final|"+k] for k in ("parameters","mu")}
    if not pair_file:
        with np.load(PRED/(tag+".npz"),allow_pickle=False) as f:
            z={k:f[k] for k in ("parameters","mu")}
    return a,z,ls,rss


def calibrate(pairnet,solver,head):
    a,z,_,rss=load_archive("calibration_noise")
    x,_=encode_bank(pairnet,solver,a["signals"],z["parameters"],z["mu"])
    return {k:detection.cutoff(v)["cutoff"] for k,v in dict(
        joint=decision(infer(head,x),0.)[1],compact=detection.decide(z["mu"])[1],
        LS=detection.ls_choices(rss)[1]).items()}


@torch.inference_mode()
def fresh_ls(solver,signals):
    params,cost=[],[]
    for batch in np.array_split(signals,len(signals)//32):
        x=torch.tensor(batch,device="cuda",dtype=torch.complex128)
        p,r=fit_path(solver,x,max_components=10)
        params.append(p)
        cost.append(r)
    return np.concatenate(params),np.concatenate(cost)


def fresh_population(cfg,tag,i):
    spec=next(s for s in cfg["train_populations"] if s["tag"]==tag.removeprefix("fresh_"))
    return noise_or_signal(dict(spec,n=1024),836542001+i)


def run(out,stage):
    cfg=json.loads(CONFIG.read_text())
    torch.manual_seed(cfg["fit_seed"])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    solver=DetectionLS()
    if stage=="fresh_reference":
        reference=out/"fresh_reference"
        reference.mkdir(exist_ok=False)
        for i,tag in enumerate(("fresh_mixed","fresh_pair","fresh_imbalance","fresh_noise")):
            a=fresh_population(cfg,tag,i)
            ls,rss=fresh_ls(solver,a["signals"])
            partial=reference/(tag+".partial.npz")
            np.savez_compressed(partial,ls=ls,rss=rss,iq_sha=iq_hashes(a["signals"]))
            partial.rename(reference/(tag+".npz"))
            print(stage,tag,len(ls),flush=True)
        return
    pth=base.AREA/"demod_set_gpu_v1/final.pt"
    if data.digest(pth)!=PARENT or data.digest(RESULTS/"core_improve_20261201/heads_realloc/selected_state.pth")!=COMPACT:
        raise ValueError("checkpoint identity")
    pairnet=base.PairNet().eval()
    pairnet.load_state_dict(torch.load(pth,map_location="cpu",weights_only=True))
    compact,_=load_model()
    if stage=="fit":
        out.mkdir(exist_ok=False)
        copyfile(CONFIG,out/"protocol.json")
        train(out,cfg,compact,pairnet,solver,set())
        return
    if (out/"protocol.json").read_bytes()!=CONFIG.read_bytes():
        raise ValueError("protocol changed")
    head=load_head(out)
    cuts_file=out/"cutoffs.json"
    if stage=="archive":
        cuts=calibrate(pairnet,solver,head)
        cuts_file.write_text(json.dumps(cuts,indent=2))
        jobs=[(p.stem,p) for p in sorted(PAIR.glob("*.npz"))]
        jobs += [(t,None) for t in (*TAGS,"amplitude0.1","amplitude0.3","amplitude0.5","amplitude0.7")]
    else:
        cuts=json.loads(cuts_file.read_text())
        jobs=[("fresh_"+s,None) for s in ("mixed","pair","imbalance","noise")]
    dest=out/stage
    dest.mkdir(exist_ok=False)
    seen=set((out/"fit_iq_hashes.txt").read_text().splitlines())
    summary={}
    for i,(tag,pair_file) in enumerate(jobs):
        if stage=="archive":
            a,z,ls,rss=load_archive(tag,pair_file)
        else:
            a=fresh_population(cfg,tag,i)
            ids=check_split(a,seen)
            z=forward(compact,a["signals"])
            cached=out/"fresh_reference"/(tag+".npz")
            if cached.exists():
                with np.load(cached,allow_pickle=False) as r:
                    np.testing.assert_array_equal(ids,r["iq_sha"])
                    ls,rss= r["ls"],r["rss"]
            else:
                ls,rss=fresh_ls(solver,a["signals"])
        features,pair=encode_bank(pairnet,solver,a["signals"],z["parameters"],z["mu"])
        expected=infer(head,features)
        summary[tag],arrays=metrics(a,z,ls,rss,pair,expected,cuts,tag if pair_file or tag=="fresh_pair" else None)
        np.savez_compressed(dest/(tag+".npz"),**arrays,iq_sha=iq_hashes(a["signals"]))
        print(stage,tag,summary[tag]["joint"]["f1"],summary[tag]["LS"]["f1"],flush=True)
    (dest/"summary.json").write_text(json.dumps(dict(results=summary,cutoffs=cuts,
        gpu=os.environ["CUDA_VISIBLE_DEVICES"],model_sha256=data.digest(out/"final.pt"),
        source_sha256=data.digest(Path(__file__)),protocol_sha256=data.digest(CONFIG),
        solver_sha256=data.digest(Path(__file__).with_name("structured_set.py")),
        compact_sha256=COMPACT,pairnet_sha256=PARENT),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","archive","fresh","fresh_reference"))
    args=parser.parse_args()
    run(base.AREA/"joint_order_gpu_v1",args.stage)
