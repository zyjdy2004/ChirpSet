"""Compare matched observation-only readouts with and without residual pursuits."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rerun.k2_initial_jump_20261202 import factor_order as factor, joint_order as joint
from rerun.k2_initial_jump_20261202.audit_joint_order import best_possible_f1
from rerun.k2_initial_jump_20261202.imbalance_coverage import proposals

TRAIN_SEED = 836546101
TEST_SEED = 836546201
TRAIN = [
    dict(tag="mixed", n=2048, k=[2,10], snr=[-15,30]),
    dict(tag="imbalance", n=3072, k=[1,10], snr=[-15,30], amp=[.1,1.]),
    dict(tag="single", n=1024, k=1, snr=[-15,30]),
    dict(tag="noise", n=1024, k=0),
    dict(tag="fresh_pair", n=2048),
]
TEST = [
    dict(tag="imbalance", n=512, k=[1,10], snr=[-15,30], amp=[.1,1.]),
    dict(tag="mixed", n=512, k=[2,10], snr=[-15,30]),
    dict(tag="fresh_pair", n=1024),
    dict(tag="noise", n=512, k=0),
]
ORDERS = np.r_[joint.ORDERS, np.arange(2,11)]
BASE = len(joint.ORDERS)
ARMS = {"base": BASE, "pursuit": len(ORDERS)}
EPOCHS = 64


def population(spec,seed):
    if spec["tag"]=="fresh_pair":
        return factor.close_population(spec["n"],seed)
    return joint.noise_or_signal(spec,seed)


@torch.inference_mode()
def evidence(solver,signals,candidates):
    """Per-action evidence, in units invariant to an overall complex gain."""
    result=[]
    for first in range(0,len(signals),32):
        sl=slice(first,first+32)
        x=torch.as_tensor(signals[sl],device="cuda",dtype=torch.complex128)
        power=x.abs().square().mean(1).clamp_min(1e-18)
        rows=[]
        for col,k in enumerate(ORDERS):
            p=torch.as_tensor(candidates[sl,col,:k],device=x.device,dtype=x.real.dtype)
            res,amp=solver.evaluate(x,p)
            noise=res.abs().square().mean(1).clamp_min(1e-18)
            amplitude=amp.abs()/noise.sqrt()[:,None]
            atoms=solver.atoms(p)
            gram=(atoms.mH@atoms)/x.shape[1]
            gram-=torch.eye(k,device=x.device,dtype=gram.dtype)
            interference=gram.abs().square().sum(2).add(1.).sqrt()
            contribution=amplitude/interference
            rows.append(torch.stack(((noise/power).log(),amplitude.amin(1).log1p(),
                amplitude.amax(1).log1p(), amplitude.mean(1).log1p(),
                contribution.amin(1).log1p(), contribution.mean(1).log1p(),
                interference.amax(1).log(), torch.full_like(noise,k/10),
                torch.full_like(noise,col==10), torch.full_like(noise,col>=BASE)),1))
        result.append(torch.stack(rows,1).float().cpu().numpy())
    return np.concatenate(result)


@torch.inference_mode()
def bank(compact,solver,pairnet,a):
    z,context,pair=factor.predict(compact,solver,pairnet,a)
    _,pursued=proposals(solver,a["signals"],z["parameters"])
    count=len(context)
    padded=np.zeros((count,1,10,2))
    padded[:,0,:2]=pair
    candidates=np.concatenate((z["parameters"],padded,pursued[:,1:]),1)
    feature=evidence(solver,a["signals"],candidates)
    anchor=feature[:,ORDERS-1,:7]
    feature=np.concatenate((feature,feature[:,:,:7]-anchor),axis=2)
    return context,feature,candidates,z


def targets(a,candidates):
    tp=[]
    for j,k in enumerate(ORDERS):
        p=candidates[:,j,:k]
        tp.append([joint.detection.match(pred,t[:n])[0] for pred,t,n in zip(p,a["truth"],a["k"])])
    exact=a["k"]==2
    strict=np.zeros((len(exact),len(ORDERS)),dtype=np.float32)
    if exact.any():
        truth=a["truth"][exact,:2]
        _,tol=joint.data.truth_labels(truth)
        for j in np.flatnonzero(ORDERS==2):
            strict[exact,j]=joint.base.score.strict_match(candidates[exact,j,:2],truth,tol)["success"]
    return np.column_stack(tp)/ORDERS,strict


class Readout(nn.Module):
    def __init__(self,context_width,feature_width):
        super().__init__()
        self.context=nn.Sequential(nn.Linear(context_width,80),nn.LayerNorm(80),nn.SiLU(),
                                   nn.Linear(80,64),nn.SiLU())
        self.count=nn.Linear(64,11)
        self.action=nn.Sequential(nn.Linear(64+feature_width,80),nn.LayerNorm(80),nn.SiLU(),
                                  nn.Linear(80,48),nn.SiLU(),nn.Linear(48,2))

    def forward(self,context,features):
        x=self.context(context)
        b=x[:,None].expand(-1,features.shape[1],-1)
        raw=self.action(torch.cat((features,b),2))
        return raw[:,:,0],raw[:,:,1],self.count(x)


def to_gpu(a):
    return torch.as_tensor(a,dtype=torch.float32,device="cuda")


def fit_one(context,features,tp,strict,classes,width,path):
    torch.manual_seed(836546)
    x,f,y,s=map(to_gpu,(context,features[:,:width],tp[:,:width],strict[:,:width]))
    k=torch.as_tensor(classes,device="cuda")
    xc,xd=x.mean(0),x.std(0).clamp_min(.001)
    fc,fd=f.mean((0,1)),f.std((0,1)).clamp_min(.001)
    x,f=(x-xc)/xd,(f-fc)/fd
    net=Readout(x.shape[1],f.shape[2]).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0005)
    rate=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00005)
    pair_actions=torch.tensor(ORDERS[:width]==2,device="cuda")
    losses=[]
    for _ in range(EPOCHS):
        total=torch.zeros((),device="cuda")
        for idx in torch.randperm(len(k),device="cuda").split(128):
            ord_log,strict_log,count_log=net(x[idx],f[idx])
            loss=(F.binary_cross_entropy_with_logits(ord_log,y[idx])
                  +.5*F.binary_cross_entropy_with_logits(strict_log[:,pair_actions],s[idx][:,pair_actions])
                  +.5*F.cross_entropy(count_log,k[idx]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total+=loss.detach()*len(idx)
        losses.append(float(total/len(k)))
        rate.step()
    torch.save(dict(state=net.state_dict(),xc=xc,xd=xd,fc=fc,fd=fd),path)
    return losses


def load_head(path):
    d=torch.load(path,map_location="cuda",weights_only=True)
    model=Readout(len(d["xc"]),len(d["fc"])).cuda().eval()
    model.load_state_dict(d["state"])
    return model,d


@torch.inference_mode()
def utility(model,context,features,width):
    net,d=model
    ord_log,strict_log,count_log=net((to_gpu(context)-d["xc"])/d["xd"],
                                    (to_gpu(features[:,:width])-d["fc"])/d["fd"])
    orders=ORDERS[:width]
    mass=count_log.softmax(1).cpu().numpy()
    scores=(2*ord_log.sigmoid().cpu().numpy()-joint.detection.RATIO)*orders+factor.COUNT_WEIGHT*mass[:,orders]
    pair=np.flatnonzero(orders==2)
    best=(scores[:,pair]+factor.STRICT_WEIGHT*strict_log.sigmoid().cpu().numpy()[:,pair]).argmax(1)
    top=scores[:,pair].max(1)
    scores[:,pair]=-np.inf
    scores[np.arange(len(scores)),pair[best]]=top
    return scores


def counts(p,c,a):
    return np.asarray([joint.detection.match(row[:k],truth[:n])
                       for row,k,truth,n in zip(p,c,a["truth"],a["k"])])


def strict_event(p,c,a):
    t=a["truth"][:,:2]
    _,tol=joint.data.truth_labels(t)
    return joint.base.score.strict_match(p[:,:2],t,tol)["success"] & (c==2)


def summarize(a,p,c,tag):
    rows=counts(p,c,a)
    strict=strict_event(p,c,a) if tag=="fresh_pair" else None
    return rows,strict


def groups(a,tag):
    if tag=="noise":
        return {"all":np.ones(len(a["k"]),dtype=bool)}
    strata=dict(all=np.ones(len(a["k"]),dtype=bool),low=a["snr"]<0,mid=(a["snr"]>=0)&(a["snr"]<10),
                high=a["snr"]>=10)
    if tag=="fresh_pair":
        strata.update({label+"/"+name:mask&(a["group"]==g)
                       for label,mask in tuple(strata.items())
                       for g,name in enumerate(joint.data.GROUP_NAMES)})
    if tag=="imbalance":
        strata.update({label+"/K3plus":mask&(a["k"]>=3) for label,mask in tuple(strata.items())})
    return strata


def control_models():
    compact_path=joint.RESULTS/"core_improve_20261201/heads_realloc/selected_state.pth"
    pair_path=joint.base.AREA/"demod_set_gpu_v1/final.pt"
    assert joint.data.digest(compact_path)==joint.COMPACT and joint.data.digest(pair_path)==joint.PARENT
    compact,_=joint.load_model()
    pairnet=joint.base.PairNet().eval()
    pairnet.load_state_dict(torch.load(pair_path,map_location="cpu",weights_only=True))
    return compact,joint.DetectionLS(),pairnet


def calibrate(out,models,heads):
    a,_,_,rss=joint.load_archive("calibration_noise")
    x,f,_,_=bank(*models,a)
    result={key:joint.detection.cutoff(utility(heads[key],x,f,width).max(1))["cutoff"]
            for key,width in ARMS.items()}
    result["LS"]=joint.detection.cutoff(joint.detection.ls_choices(rss)[1])["cutoff"]
    np.save(out/"calibration_iq.npy",joint.iq_hashes(a["signals"]))
    (out/"cutoffs.json").write_text(json.dumps(result,indent=2))
    return result


def evaluate(out,tag,a,models,heads,cuts):
    x,f,p,_=bank(*models,a)
    cache=out/"reference"/(tag+".npz")
    if cache.exists():
        with np.load(cache) as z:
            np.testing.assert_array_equal(z["iq"],joint.iq_hashes(a["signals"]))
            ls,rss=z["ls"],z["rss"]
    else:
        ls,rss=joint.fresh_ls(models[1],a["signals"])
    ls_count,_=joint.detection.ls_choices(rss,threshold=cuts["LS"])
    ls_position=ls[np.arange(len(ls)),(ls_count-1).clip(0)]
    result={"LS":summarize(a,np.nan_to_num(ls_position),ls_count,tag)}
    arrays=dict(iq=joint.iq_hashes(a["signals"]),truth_count=a["k"],snr=a["snr"],LS_count=ls_count,
                LS_position=ls_position,truth=a["truth"])
    for key,width in ARMS.items():
        scores=utility(heads[key],x,f,width)
        action=scores.argmax(1)
        count=np.where(scores.max(1)>cuts[key],ORDERS[action],0)
        position=p[np.arange(len(scores)),action]
        result[key]=summarize(a,position,count,tag)
        arrays.update({key+"_action":action,key+"_count":count,key+"_scores":scores,
                       key+"_position":position})
    for key,(rows,s) in result.items():
        arrays[key+"_counts"]=rows
        if s is not None:
            arrays[key+"_strict"]=s
    title=out/(tag+".npz")
    np.savez_compressed(title,**arrays)
    aggregate={}
    tp,_=targets(a,p)
    tp*=ORDERS
    for label,mask in groups(a,tag).items():
        metrics={k:joint.detection.summarize(v[0][mask]) for k,v in result.items()}
        if tag!="noise":
            for k,width in ARMS.items():
                metrics[k]["oracle_f1"]=best_possible_f1(tp[mask,:width],a["k"][mask],ORDERS[:width])
        if tag=="fresh_pair":
            for k,v in result.items():
                metrics[k]["strict"]=int(v[1][mask].sum())
        aggregate[label]=metrics
    if tag!="noise":
        aggregate["paired_ci"]={
            "pursuit_minus_LS":joint.paired(result["pursuit"][0],result["LS"][0]),
            "pursuit_minus_base":joint.paired(result["pursuit"][0],result["base"][0])}
    print(tag,aggregate["all"],flush=True)
    return aggregate


def main(stage):
    out=joint.base.AREA/"pursuit_readout_gpu_v1"
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    if stage=="reference":
        reference=out/"reference"
        reference.mkdir(exist_ok=False)
        solver=joint.DetectionLS()
        for i,spec in enumerate(TEST):
            a=population(spec,TEST_SEED+i)
            ls,rss=joint.fresh_ls(solver,a["signals"])
            path=reference/(spec["tag"]+".partial.npz")
            np.savez_compressed(path,iq=joint.iq_hashes(a["signals"]),ls=ls,rss=rss)
            path.rename(reference/(spec["tag"]+".npz"))
            print("reference",spec["tag"],len(ls),flush=True)
        return
    models=control_models()
    if stage=="train":
        out.mkdir(exist_ok=False)
        seen=set()
        chunks=[]
        for i,spec in enumerate(TRAIN):
            a=population(spec,TRAIN_SEED+i)
            joint.check_split(a,seen)
            x,f,p,_=bank(*models,a)
            t,s=targets(a,p)
            chunks.append((x,f,t,s,a["k"]))
            print("trained bank",spec["tag"],len(x),flush=True)
        arrays=[np.concatenate(v) for v in zip(*chunks)]
        histories={key:fit_one(*arrays,width,out/(key+".pt")) for key,width in ARMS.items()}
        (out/"train_iq.txt").write_text("\n".join(sorted(seen)))
        (out/"training.json").write_text(json.dumps(dict(n=len(seen),seed=TRAIN_SEED,
            populations=TRAIN,epoch=EPOCHS,source=joint.data.digest(Path(__file__)),losses=histories,
            gpu=os.environ["CUDA_VISIBLE_DEVICES"]),indent=2))
        return
    heads={key:load_head(out/(key+".pt")) for key in ARMS}
    cuts=calibrate(out,models,heads)
    seen=set((out/"train_iq.txt").read_text().splitlines())
    calibration=np.load(out/"calibration_iq.npy").tolist()
    assert seen.isdisjoint(calibration)
    seen.update(calibration)
    report={}
    for i,spec in enumerate(TEST):
        a=population(spec,TEST_SEED+i)
        joint.check_split(a,seen)
        tag=spec["tag"]
        report[tag]=evaluate(out,tag,a,models,heads,cuts)
    (out/"summary.json").write_text(json.dumps(dict(results=report,test_seed=TEST_SEED,cutoffs=cuts,
        checkpoints={k:joint.data.digest(out/(k+".pt")) for k in ARMS},
        gpu=os.environ["CUDA_VISIBLE_DEVICES"],source=joint.data.digest(Path(__file__))),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("train","reference","score"))
    args=parser.parse_args()
    main(args.stage)
